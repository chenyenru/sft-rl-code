"""Registration preflight for the Qwen3.5-4B GSM8K CoT SFT directory (CPU, no TPU, no network)."""
import ast
import hashlib
import json
import py_compile
import shlex
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RECIPE = json.loads((HERE / 'recipe.json').read_text())
GEMMA = Path.home() / 'gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/production.sh'
INSTRUMENTATION = Path.home() / 'gsm8k-budget-metrics-20261012/instrumentation'
ARGS = dict(a.split('=', 1) for a in RECIPE['maxtext_args'])
# Placement/accumulation mechanics that differ by design (recipe.json cross_family_differences); the global
# batch (0.5 x 32 devices x 2 microbatches = 32 = 1 x 16 x 2) and the LR schedule length (233 updates) are equal.
LAYOUT = {'model_name', 'ici_fsdp_parallelism', 'ici_tensor_parallelism', 'per_device_batch_size', 'gradient_accumulation_steps',
          'steps', 'checkpoint_period', 'tokenizer_path', 'chat_template_path', 'hf_train_files', 'load_parameters_path',
          'run_name', 'base_output_directory', 'convert_checkpoint_if_possible'}


def gemma_args():
  words = shlex.split(GEMMA.read_text().splitlines()[-1])
  return dict(w.split('=', 1) for w in words if '=' in w and not w.startswith('/'))


def test_hyperparameters_equal_the_gemma_production_run():
  if not GEMMA.exists():
    return
  g = gemma_args()
  for key, value in g.items():
    if key in LAYOUT:
      continue
    assert key in ARGS, f'{key} missing from the Qwen recipe'
    assert ARGS[key] == value, (key, ARGS[key], value)
  for layout in RECIPE['layouts'].values():
    assert layout['per_device_batch_size'] * layout['devices'] * RECIPE['microbatches_per_update'] == \
           float(g['per_device_batch_size']) * 16 * int(g['gradient_accumulation_steps']) == RECIPE['global_batch_size']
  assert int(ARGS['steps']) == RECIPE['trainer_steps'] == RECIPE['optimizer_updates'] * RECIPE['microbatches_per_update']
  assert ARGS['learning_rate_schedule_steps'] == g['learning_rate_schedule_steps'] == str(RECIPE['optimizer_updates'])
  assert int(ARGS['checkpoint_period']) == int(g['checkpoint_period']) * RECIPE['microbatches_per_update']


def test_run_train_checks_match_recipe_args():
  tree = ast.parse((HERE / 'worker/run_train.py').read_text())
  call = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'EXPECTED').value
  for kw in call.keywords:
    if isinstance(kw.value, ast.Constant) and kw.arg in ARGS:
      assert str(kw.value.value).lower() == ARGS[kw.arg].lower() or float(kw.value.value) == float(ARGS[kw.arg]), kw.arg


def test_data_and_shared_files():
  data = Path(RECIPE['train_jsonl']).expanduser()
  if data.exists():
    assert hashlib.sha256(data.read_bytes()).hexdigest() == RECIPE['train_jsonl_sha256']
    assert sum(1 for _ in data.open()) == RECIPE['training_rows']
  assert (HERE / 'worker/chat-template.jinja').read_bytes() == (HERE.parent / 'gsm8k-grpo/worker/chat-template.jinja').read_bytes()
  for name in ('budget_metrics.py', 'maxtext_sft_budget.py'):
    if INSTRUMENTATION.exists():
      assert (HERE / 'worker' / name).read_bytes() == (INSTRUMENTATION / name).read_bytes(), name
  assert 'budget_metrics' in (HERE / 'worker/tracked_entry.py').read_text()


def test_sources_compile():
  for f in [HERE / 'launch.py', HERE / 'supervisor.py'] + list((HERE / 'worker').glob('*.py')):
    py_compile.compile(str(f), doraise=True)


def test_output_is_regional_and_never_hugging_face():
  out = RECIPE['output']
  assert out['base_output_directory'].startswith('gs://rebecca_east5/') and RECIPE['base_checkpoint'].startswith('gs://rebecca_east5/')
  for f in [HERE / 'launch.py', HERE / 'supervisor.py', HERE / 'worker/run_train.py', HERE / 'worker/token_stats.py']:
    text = f.read_text()
    assert 'huggingface_hub' not in text and 'HfApi' not in text, f


def test_layouts():
  assert list(RECIPE['layouts']) == ['v6e-64', 'v6e-32', 'v6e-16']  # us-east5: v6e-64, v6e-32 fallback; europe-west4 site: v6e-16
  for name, t in RECIPE['layouts'].items():
    assert t['accelerator'] == name and t['devices'] == t['processes'] * 4
    assert t['ici_fsdp_parallelism'] * t['ici_tensor_parallelism'] == t['devices']
    assert t['per_device_batch_size'] * t['devices'] == RECIPE['microbatch_rows'] == 16
    assert ('sharding_tolerance' in t) == (t['ici_tensor_parallelism'] > 1) and t.get('sharding_tolerance', 0) <= 0.2
  assert not [a for a in RECIPE['maxtext_args'] if a.split('=', 1)[0] in ('ici_fsdp_parallelism', 'ici_tensor_parallelism', 'per_device_batch_size', 'sharding_tolerance')]


def test_launcher_candidates_and_token_distribution():
  text = (HERE / 'launch.py').read_text()
  assert "CANDIDATES = ['us-east5-b-v6e64-one-20261012:0', 'us-east5-v6e-64-machine:0']" in text
  assert "FALLBACK_OWNER = 'qwen35-4b-base-deepscaler-grpo-20261009'" in text and "== 'PAUSED'" in text
  run_train = (HERE / 'worker/run_train.py').read_text()
  assert run_train.index('token_stats.install(') < run_train.index('maxtext_sft_budget.install(')


def test_sites_override_placement_only():
  import sys
  sys.path.insert(0, str(HERE / 'worker'))
  import site_config
  base = site_config.load(HERE / 'recipe.json', '')
  assert 'site' not in base and base['output']['bucket'] == 'rebecca_east5'
  for name, overrides in RECIPE['sites'].items():
    assert set(overrides) <= site_config.SITE_KEYS
    site = site_config.load(HERE / 'recipe.json', name)
    region = overrides['region']
    bucket = site['output']['bucket']
    assert site['base_checkpoint'].startswith(f'gs://{bucket}/') and site['output']['base_output_directory'].startswith(f'gs://{bucket}/')
    assert bucket.replace('_', '-').endswith(region.replace('us-', '')) or region.replace('-', '_') in bucket
    assert site['output']['run_name'] != base['output']['run_name'] and site['experiment'] != 'qwen35-4b-base-gsm8k-cot6144-sft-20261012'
    assert site['base_checkpoint'].endswith('/base-maxtext-1001bb4d/0/items')  # same HF revision as us-east5
    for key in set(base) - site_config.SITE_KEYS - {'output', 'tracking', 'sites'}:
      assert site[key] == base[key], key
    assert site['tracking']['wandb_project'] == base['tracking']['wandb_project']


def test_europe_site_launcher():
  text = (HERE / 'launch.py').read_text()
  assert "SFT_SITE=SITE or ''" in text and 'def ensure_base_checkpoint' in text
  assert RECIPE['sites']['europe-west4']['candidates'] == ['europe-west4-v6e16-extra-20260915:0']
  assert 'ensure_base_checkpoint' in (HERE / 'supervisor.py').read_text()
  assert 'import site_config' in (HERE / 'worker/run_train.py').read_text()


def test_loop_ends_at_trainer_steps_on_every_host():
  run_train = (HERE / 'worker/run_train.py').read_text()
  body = run_train[run_train.index('def resumed_load'):run_train.index('BaseDataHooks.load_next_train_batch = resumed_load')]
  assert "if ctx.train_steps >= RECIPE['trainer_steps']:" in body and body.index('>= RECIPE') < body.rindex('return original_load')


def test_restored_step_reaches_tracked_status():
  import re
  pattern = re.compile(r"\boptimizer_step[=: ]+(\d+)\b", re.I)  # tracked_entry.py
  assert pattern.pattern in (HERE / 'worker/tracked_entry.py').read_text().replace('\\\\', '\\')
  line = 'SFT_SETUP_COMPLETE restored_microbatches=466 restored optimizer_step=233 recipe_hash=ab'
  assert pattern.search(line).group(1) == '233'
  assert "restored optimizer_step={trainer.train_steps // MPU}" in (HERE / 'worker/run_train.py').read_text()


def test_completion_passes_checksum_and_survives_a_lost_claim():
  sup = (HERE / 'supervisor.py').read_text()
  assert "output_checksum=state['completion_ready']['checksum']" in sup
  assert sup.index("state['completion_ready'] = dict(") < sup.index("launch.jobman('SUCCEEDED'")
  assert "if state.get('completion_ready') and not held:" in sup
  assert '"output_checksum":q["checksum"]' in (HERE / 'launch.py').read_text()
