"""Registration preflight for the Qwen3.5-4B GSM8K GRPO experiment directory (CPU, no TPU, no network)."""
import hashlib
import json
import py_compile
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WORKER = HERE / 'worker'
P = json.loads((WORKER / 'protocol.json').read_text())
sys.path.insert(0, str(WORKER))
# Identifiers of the DeepScaleR run this directory was ported from (paths, experiment, units, data, bucket prefix).
LEFTOVERS = ('deepscaler-grpo/', 'qwen35-4b-base-deepscaler', 'mnoukhov/', "'/home/rebecca/qwen35-grpo'", 'qwen35-grpo/run',
             'qwen35-agent-', 'qwen35-coordinator-', 'qwen35-setup-', "prefix=f'qwen35-deepscaler", 'scorer-venv')


def test_protocol_is_current():
  out = subprocess.run([sys.executable, str(HERE / 'make_protocol.py')], capture_output=True, text=True, check=True,
                       cwd=HERE).stdout.strip()
  assert out == P['protocol_hash'], 'worker sources changed: rerun make_protocol.py and commit'
  for name, digest in P['sources'].items():
    assert hashlib.sha256((WORKER / name).read_bytes()).hexdigest() == digest, name


def test_order_is_the_gemma_batches():
  order = json.loads((WORKER / 'data/gsm8k-order.json').read_text())
  batches = order['batches']
  assert len(batches) == P['training']['training_steps'] == 233 and all(len(b) == 32 for b in batches)
  flat = [i for b in batches for i in b]
  assert len(set(flat)) == len(flat) == 233 * 32 and 3331 not in flat and max(flat) < order['rows'] == 7473
  assert all(all(v['repeat'] for v in [c]) for c in order['prompt_hash_checks'].values())


def test_recipe_matches_gemma_resolved_trainer():
  gemma = Path('/home/rebecca/grpo-gsm8k-20260912/stopturn4096-fp32-v5p64-20261001/provenance/5aeae43030ed/resolved-trainer.json')
  if not gemma.exists():
    return
  g = json.loads(gemma.read_text())
  t, s, r = P['training'], P['sampling'], P['reward']['config']
  assert (g['rl']['num_generations'], g['batch_size'], g['rl']['grpo_beta'], g['rl']['grpo_epsilon'], g['rl']['loss_agg_mode']) == \
         (t['completions_per_prompt'], t['prompts_per_step'], t['kl_beta'], t['epsilon'], 'sequence-mean-token-mean')
  assert (g['learning_rate'], g['warmup_steps_fraction'], g['adam_b1'], g['adam_b2'], g['adam_weight_decay'], g['gradient_clipping_threshold']) == \
         (t['lr'], t['warmup_steps_fraction'], t['betas'][0], t['betas'][1], t['weight_decay'], t['gradient_clipping_threshold'])
  assert (g['decode_sampling_temperature'], g['decode_sampling_top_k'], g['decode_sampling_nucleus_p']) == (s['temperature'], s['top_k'], s['top_p'])
  assert (g['max_prefill_predict_length'], g['max_target_length']) == (P['max_prompt_tokens'], P['max_model_len'])
  assert g['max_target_length'] - g['max_prefill_predict_length'] == s['max_tokens'] == P['max_new_tokens']
  for k in ('reward_exact_answer', 'reward_white_space_format_match', 'reward_exact_format_match', 'reward_partial_format_match',
            'penalty_incorrect_format', 'penalty_incorrect_answer', 'reasoning_start_token', 'reasoning_end_token',
            'solution_start_token', 'solution_end_token'):
    assert g[k] == r[k], k
  assert g['weight_dtype'] == g['mu_dtype'] == 'float32' and g['dtype'] == 'bfloat16'


def test_topologies_resolve():
  import topology  # pylint: disable=import-outside-toplevel
  for accelerator, microbatches in (('v5p-64', 4), ('v6e-32', 16), ('v5p-32', 8), ('v6e-64', 8)):
    layout = topology.topology(accelerator)
    p = topology.resolved_protocol(P, layout)
    assert topology.SEQUENCES // int(layout['devices'] * layout['per_device_batch_size']) == microbatches
    assert layout['fsdp'] * layout['tensor'] * layout['data'] == layout['devices'] == 4 * layout['workers']
    import launch  # pylint: disable=import-outside-toplevel
    assert launch.HOSTS_BY_ACCELERATOR[accelerator] == layout['workers']
    assert p['trainer']['per_device_batch_size'] == layout['per_device_batch_size']


def test_sources_compile_and_no_deepscaler_leftovers():
  for f in list(WORKER.glob('*.py')) + [HERE / 'launch.py', HERE / 'supervisor.py', HERE / 'make_protocol.py']:
    py_compile.compile(str(f), doraise=True)
    text = f.read_text()
    assert not [x for x in LEFTOVERS if x in text], (f, [x for x in LEFTOVERS if x in text])
  text = (HERE / 'runtime/host_setup.sh').read_text()
  assert not [x for x in LEFTOVERS if x in text]


def test_checkpoint_policy():
  import checkpoint_policy as c  # pylint: disable=import-outside-toplevel
  assert c.TOTAL_STEPS == 233 and c.BUCKET_INTERVAL == 1
  assert c.bucket_due(1) and c.bucket_due(5) and c.bucket_due(233) and not c.bucket_due(0)
  assert c.next_bucket_step(88) == 89 and c.next_bucket_step(232) == 233 and c.next_bucket_step(233) is None
  assert c.prunable_steps([4, 8, 12, 16, 233]) == [4, 8, 12]


def test_every_protocol_source_is_committed():
  """Hosts receive `git archive HEAD`: an ignored or untracked worker file is missing there (2026-10-13: the
  repo .gitignore `data/` kept worker/data/gsm8k-order.json out of the bundle and every rollout failed)."""
  import subprocess
  tracked = set(subprocess.run(['git', 'ls-files', '--', 'worker'], cwd=HERE, capture_output=True, text=True,
                               check=True).stdout.split())
  missing = [n for n in P['sources'] if f'worker/{n}' not in tracked]
  assert not missing, missing


def test_from_pretrained_return_convention():
  """MaxText from_pretrained returns (model, mesh) without a mesh argument and the model alone with one."""
  import ast
  tree = ast.parse((WORKER / 'update.py').read_text())
  for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(node.value.func, 'attr', '') == 'from_pretrained':
      has_mesh = any(k.arg == 'mesh' for k in node.value.keywords)
      unpacks = isinstance(node.targets[0], ast.Tuple)
      assert unpacks != has_mesh, ast.unparse(node)
