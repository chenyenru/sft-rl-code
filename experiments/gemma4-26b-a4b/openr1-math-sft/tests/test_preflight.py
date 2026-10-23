"""Registration preflight for the Gemma 4 26B-A4B OpenR1-Math-220k full-data SFT (CPU, no TPU, no network)."""
import ast
import hashlib
import json
import py_compile
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
RECIPE = json.loads((HERE / 'recipe.json').read_text())
SOURCE = json.loads((REPO / 'experiments/gemma4-26b-a4b/posttraining98k-sft/recipe.json').read_text())
BUILD = REPO / 'experiments/openr1-math-sft-data'
MANIFEST_PATH = BUILD / RECIPE['data_build']['manifest']
MANIFEST = json.loads(MANIFEST_PATH.read_text())
ARGS = dict(a.split('=', 1) for a in RECIPE['maxtext_args'])
SOURCE_ARGS = dict(a.split('=', 1) for a in SOURCE['maxtext_args'])
MPU = RECIPE['microbatches_per_update']
U = RECIPE['optimizer_updates']
# Keys that differ from the PostTraining9.8k SFT by design (recipe.json differences_from_source_recipe).
DIFFERS = {'max_target_length': '16384', 'steps': str(2 * U), 'learning_rate_schedule_steps': str(U), 'num_epoch': '1',
           'checkpoint_period': '78', 'enable_data_shuffling': 'false', 'lr_schedule_type': 'wsd', 'warmup_steps_fraction': '0.03',
           'learning_rate_final_fraction': '0.0'}
ADDED = {'wsd_decay_steps_fraction': '0.97', 'wsd_decay_style': 'linear'}
REMOVED = {'data_shuffle_seed'}  # no shuffling: the file order is the training order


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


def test_recipe_arithmetic():
  r = RECIPE
  assert r['training_rows'] % r['global_batch_size'] == 0 and r['training_rows'] == MANIFEST['training_rows']
  assert U == r['training_rows'] // r['global_batch_size'] and r['epochs'] == 1  # one pass, no partial update
  assert r['trainer_steps'] == U * MPU == int(ARGS['steps'])
  assert r['microbatch_rows'] * MPU == r['global_batch_size'] == 32
  ck = r['checkpoints']
  assert int(ARGS['checkpoint_period']) == ck['every_updates'] * MPU
  assert all(u % ck['every_updates'] == 0 and u < U for u in ck['pinned_updates'])  # every pinned point is a save
  assert [u * r['global_batch_size'] for u in ck['pinned_updates']] == ck['pinned_rows'] == MANIFEST['checkpoint_rows']
  assert ck['grid_sft_updates'] == {str(n): n // 32 for n in MANIFEST['grid_sft']} == {'2496': 78, '4992': 156, '9984': 312}
  assert ARGS['save_checkpoint_on_completion'] == 'true'  # the final update is always saved
  assert ARGS['max_target_length'] == str(r['max_length']) == str(MANIFEST['max_length'])


def test_hyperparameters_equal_the_posttraining98k_sft_except_documented():
  for key, value in SOURCE_ARGS.items():
    if key in REMOVED:
      assert key not in ARGS, key
    elif key in DIFFERS:
      assert ARGS[key] == DIFFERS[key], (key, ARGS[key])
    else:
      assert ARGS.get(key) == value, (key, ARGS.get(key), value)
  assert {k: ARGS[k] for k in ADDED} == ADDED
  assert set(ARGS) == (set(SOURCE_ARGS) - REMOVED) | set(ADDED)
  for k in ('model', 'model_revision', 'base_checkpoint', 'tokenizer_json_sha256', 'learning_rate', 'adam', 'gradient_clipping_threshold',
            'precision', 'global_batch_size', 'microbatch_rows', 'microbatches_per_update', 'packing', 'assistant_only_loss'):
    assert RECIPE[k] == SOURCE[k], k


def test_lr_schedule_is_linear_warmup_then_linear_decay_to_zero():
  # MaxText create_learning_rate_schedule, WSD branch: warmup int(U*0.03), stable U-warmup-decay, linear decay to 0.
  warm, decay = int(U * 0.03), int(U * 0.97)
  assert 0 <= U - warm - decay <= 1  # at most one rounding update at peak
  assert float(ARGS['warmup_steps_fraction']) + float(ARGS['wsd_decay_steps_fraction']) <= 1.0  # MaxText's validation
  src = (REPO / 'third_party/maxtext/src/maxtext/utils/maxtext_utils.py').read_text()
  assert 'decay_schedule = optax.linear_schedule(init_value=lr, end_value=final_lr, transition_steps=decay_steps - 1)' in src
  assert RECIPE['lr_schedule_detail']['warmup_updates'] == warm and RECIPE['lr_schedule_detail']['decay_updates'] == decay


def test_layouts():
  assert list(RECIPE['layouts']) == ['v5p-64', 'v5p-32', 'v6e-32']
  for name, t in RECIPE['layouts'].items():
    assert t['accelerator'] == name and t['devices'] == t['processes'] * 4
    assert t['ici_fsdp_parallelism'] * t['ici_tensor_parallelism'] == t['devices']
    assert t['per_device_batch_size'] * t['devices'] == RECIPE['microbatch_rows']
    assert t['ici_fsdp_parallelism'] == 16  # one 16,384-token row per fsdp shard on every layout
    assert RECIPE['microbatch_rows'] % t['processes'] == 0  # round-robin rows split evenly over loading hosts
    # extra args may only change placement, never the training (2026-10-23: v6e-32 needs split physical axes)
    assert set(a.split('=', 1)[0] for a in t.get('extra_args', [])) <= {'allow_split_physical_axes'}, t.get('extra_args')
  # v6e-32 is a 4x8 torus: fsdp16 is no product of {4, 8}, so its mesh must split physical axes
  assert RECIPE['layouts']['v6e-32']['extra_args'] == ['allow_split_physical_axes=true']
  assert not RECIPE['layouts']['v5p-64'].get('extra_args') and not RECIPE['layouts']['v5p-32'].get('extra_args')


def test_maxtext_keys_exist():
  base = (REPO / 'third_party/maxtext/src/maxtext/configs/base.yml').read_text()
  types = (REPO / 'third_party/maxtext/src/maxtext/configs/types.py').read_text()
  keys = set(re.findall(r'^([a-z_0-9]+):', base, re.M)) | set(re.findall(r'^  ([a-z_0-9]+): .*Field\(', types, re.M))
  for key in list(ARGS) + ['ici_fsdp_parallelism', 'ici_tensor_parallelism', 'per_device_batch_size', 'jax_cache_dir']:
    assert key in keys or key in ('hf_path', 'hf_train_files', 'train_split'), key
  assert (REPO / 'third_party/maxtext/src/maxtext/configs/models/gemma4-26b.yml').exists()


def test_run_train_checks_match_recipe_args():
  tree = ast.parse((HERE / 'worker/run_train.py').read_text())
  call = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'EXPECTED').value
  checked = set()
  for kw in call.keywords:
    if isinstance(kw.value, ast.Constant) and kw.arg in ARGS:
      checked.add(kw.arg)
      assert str(kw.value.value).lower() == ARGS[kw.arg].lower() or float(kw.value.value) == float(ARGS[kw.arg]), kw.arg
  assert {'num_epoch', 'enable_data_shuffling', 'packing', 'adam_b2', 'warmup_steps_fraction', 'wsd_decay_steps_fraction',
          'learning_rate_final_fraction'} <= checked


def test_data_manifest_and_files():
  m = MANIFEST
  assert sha256(MANIFEST_PATH) == RECIPE['data_build']['manifest_sha256']
  assert m['dataset'] == RECIPE['dataset'] == 'open-r1/OpenR1-Math-220k' and m['config'] == 'default'
  assert m['revision'] == RECIPE['dataset_revision']
  assert m['train_jsonl_sha256'] == RECIPE['train_jsonl_sha256'] and m['order_jsonl_sha256'] == RECIPE['order_jsonl_sha256']
  assert m['grid_pool_sha256'] == RECIPE['grid_pool_sha256'] and m['heldout_sha256'] == RECIPE['heldout_sha256']
  assert m['tokenizers'][RECIPE['data_tokenizer_key']]['tokenizer_json_sha256'] == RECIPE['tokenizer_json_sha256']
  assert m['code_sha256'] == sha256(BUILD / 'build_data.py')  # the committed build code produced this manifest
  assert m['token_lengths'][RECIPE['data_tokenizer_key']]['selected_all']['max'] <= RECIPE['max_length']
  assert m['stats']['decontamination_removed_by_eval_set'].get('aime2026', 0) <= 3  # postdates the data: looseness check
  assert int(m['prefixes'][str(m['grid_sft'][-1])]['rows']) == 9984 and m['pool'] == 10000
  for name, key in (('train.jsonl', 'train_jsonl_sha256'), ('order.jsonl', 'order_jsonl_sha256')):
    local = Path(RECIPE['data_dir']) / name
    if local.exists():  # the controller copy; hosts check the bucket copy against the same hash
      assert sha256(local) == RECIPE[key], name
  assert RECIPE['train_jsonl_bucket'].startswith('gs://rebecca_east5/') and RECIPE['train_jsonl_sha256'][:16] in RECIPE['train_jsonl_bucket']
  template = HERE / 'worker/chat-template.jinja'
  src_template = REPO / 'experiments/gemma4-26b-a4b/posttraining98k-sft/worker/chat-template.jinja'
  assert template.read_bytes() == src_template.read_bytes()  # the proven Gemma SFT markup
  assert m['templates'][RECIPE['data_tokenizer_key']] == dict(prompt='<bos><|turn>user\n{q}<turn|>\n<|turn>model\n', end='<turn|>\n')
  tok = Path(RECIPE['tokenizer_source']) / 'tokenizer.json'
  if tok.exists():
    assert sha256(tok) == RECIPE['tokenizer_json_sha256']


def test_order_check_inputs():
  order = Path(RECIPE['order_jsonl'])
  if not order.exists():
    return
  rows = [json.loads(line) for line in order.open()]
  assert len(rows) == RECIPE['training_rows'] and [r['position'] for r in rows[:5]] == list(range(5))
  assert all(r['tokens'][RECIPE['data_tokenizer_key']] <= RECIPE['max_length'] for r in rows)
  assert [r['grid_sft_tier'] for r in rows[:1]] == [2496] and rows[9984]['grid_sft_tier'] == 'pool-rl-only'


def test_sources_compile_and_setup_parses():
  for f in [HERE / 'launch.py', HERE / 'supervisor.py', BUILD / 'build_data.py'] + list((HERE / 'worker').glob('*.py')):
    py_compile.compile(str(f), doraise=True)
  subprocess.run(['bash', '-n', str(HERE / 'runtime/host_setup.sh')], check=True)
  unit = (HERE / 'gemma4-openr1-math-sft-supervisor.service').read_text()
  assert str(HERE / 'supervisor.py') in unit and RECIPE['run_dir'] in unit


def test_regional_outputs_and_never_hugging_face():
  out = RECIPE['output']
  assert RECIPE['region'] == out['region'] == 'us-east5'
  assert out['base_output_directory'].startswith('gs://rebecca_east5/') and RECIPE['base_checkpoint'].startswith('gs://rebecca_east5/')
  for f in [HERE / 'launch.py', HERE / 'supervisor.py', HERE / 'runtime/host_setup.sh'] + list((HERE / 'worker').glob('*.py')):
    text = f.read_text()
    for banned in ('huggingface_hub', 'HfApi', 'upload_folder', 'push_to_hub', 'hf_hub_download', 'snapshot_download'):
      assert banned not in text, (f, banned)


def test_tunix_has_the_sft_restore_fix():
  src = (REPO / 'third_party/tunix/tunix/sft/checkpoint_manager.py').read_text()
  assert 'NamedSharding' in src  # 496759e: keep live optimizer-state shardings, replicate only unsharded leaves
  head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO / 'third_party/tunix', capture_output=True, text=True).stdout.strip()
  assert head == '496759ed44752d7125927329c5408828dfb09d45', head


def test_trainer_keeps_every_checkpoint_and_the_supervisor_applies_the_retention_rule():
  src = (HERE / 'worker/run_train.py').read_text()
  assert 'tunix_checkpoint_options.resolve_checkpointing_defaults = keep_every_checkpoint' in src
  assert 'LatestN(n=KEEP_CHECKPOINTS)' in src and "getattr(policy, 'n', None) != KEEP_CHECKPOINTS" in src
  sup = (HERE / 'supervisor.py').read_text()
  assert "keep = {u * MPU for u in PINNED} | set(sorted(committed)[-2:]) | set(verified[-2:])" in sup
  assert 'c < sorted(committed)[-2]' in sup  # nothing at or after the second-newest committed checkpoint is deleted
  ret = RECIPE['checkpoints']['retention']
  assert ret['delete_prefix'] == f"{RECIPE['output']['base_output_directory']}/{RECIPE['output']['run_name']}/checkpoints/"
  assert set(RECIPE['checkpoints']['pinned_updates']) <= set(range(0, RECIPE['optimizer_updates'], RECIPE['checkpoints']['every_updates']))


def test_lifecycle_gates_claims_and_is_never_set_by_a_claim():
  src = (HERE / 'launch.py').read_text()
  claim = src[src.index('def jobman_claim'):src.index('def jobman(')]
  assert 'set_experiment_lifecycle' not in claim and "life['lifecycle'] != 'ACTIVE'" in claim
  sup = (HERE / 'supervisor.py').read_text()
  assert "life = launch.lifecycle()" in sup and "if life != 'ACTIVE':" in sup
