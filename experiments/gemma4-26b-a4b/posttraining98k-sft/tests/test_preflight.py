"""Registration preflight for the Gemma 4 26B-A4B PostTraining9.8k SFT (CPU, no TPU, no network)."""
import ast
import hashlib
import json
import py_compile
import re
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
RECIPE = json.loads((HERE / 'recipe.json').read_text())
SOURCE = Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/production.sh')
ARGS = dict(a.split('=', 1) for a in RECIPE['maxtext_args'])
MPU = RECIPE['microbatches_per_update']
# Keys that differ from the cot6144 production run by design (recipe.json differences_from_source_recipe) or are
# placement/paths set by the launcher.
DIFFERS = {'max_target_length': '8192', 'steps': '1236', 'learning_rate_schedule_steps': '618', 'num_epoch': '2',
           'checkpoint_period': '206', 'gradient_accumulation_steps': '1'}
LAUNCHER = {'ici_fsdp_parallelism', 'ici_tensor_parallelism', 'per_device_batch_size', 'tokenizer_path', 'chat_template_path',
            'hf_train_files', 'load_parameters_path', 'run_name', 'base_output_directory'}


def source_args():
  words = shlex.split(SOURCE.read_text().splitlines()[-1])
  return dict(w.split('=', 1) for w in words if '=' in w and not w.startswith('/'))


def test_recipe_arithmetic():
  r = RECIPE
  assert r['training_rows'] == r['source_rows'] == 9888 and r['batch_padding_duplicates'] == 0
  assert r['updates_per_epoch'] * r['global_batch_size'] == r['training_rows']  # 309 x 32, no tail dropped or padded
  assert r['optimizer_updates'] == r['epochs'] * r['updates_per_epoch'] == 618
  assert r['trainer_steps'] == r['optimizer_updates'] * MPU == int(ARGS['steps'])
  assert r['microbatch_rows'] * MPU == r['global_batch_size']
  assert int(ARGS['learning_rate_schedule_steps']) == r['optimizer_updates']
  ck = r['checkpoints']
  assert int(ARGS['checkpoint_period']) == ck['every_updates'] * MPU
  assert ck['updates'] == list(range(ck['every_updates'], r['optimizer_updates'] + 1, ck['every_updates']))
  assert ck['trainer_steps'] == [u * MPU for u in ck['updates']]
  assert r['updates_per_epoch'] in ck['updates'] and r['optimizer_updates'] in ck['updates']  # epoch end and final
  assert set(ck['evaluation_steps']) <= set(ck['updates'])
  assert r['shuffle_buffer_rows'] == r['training_rows'] and r['epoch_shuffle_seeds'] == [42, 43]
  assert ARGS['max_target_length'] == str(r['max_length']) and ARGS['num_epoch'] == str(r['epochs'])


def test_hyperparameters_equal_the_cot6144_production_run():
  if not SOURCE.exists():
    return
  g = source_args()
  for key, value in g.items():
    if key in LAUNCHER or key in ('model_name', 'convert_checkpoint_if_possible'):
      continue
    if key in DIFFERS:
      assert ARGS[key] == DIFFERS[key], key
      continue
    assert ARGS.get(key) == value, (key, ARGS.get(key), value)
  assert ARGS['model_name'] == g['model_name'] == 'gemma4-26b'
  # Global batch: cot6144 had 1 row x 16 chips x 2 accumulation steps = 32, here 16-row microbatches x 2.
  assert float(g['per_device_batch_size']) * 16 * int(g['gradient_accumulation_steps']) == RECIPE['global_batch_size']


def test_layouts():
  assert list(RECIPE['layouts']) == ['v5p-64', 'v6e-32', 'v5p-32']
  for name, t in RECIPE['layouts'].items():
    assert t['accelerator'] == name and t['devices'] == t['processes'] * 4
    assert t['ici_fsdp_parallelism'] * t['ici_tensor_parallelism'] == t['devices']
    assert t['per_device_batch_size'] * t['devices'] == RECIPE['microbatch_rows']
    assert t['ici_fsdp_parallelism'] == 16  # one 8192-token row per fsdp shard on every layout
    assert t['processes'] >= 4  # 2-epoch data order needs >= 3 data-loading hosts (worker/run_train.py)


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
  assert {'num_epoch', 'data_shuffle_seed', 'packing', 'adam_b2'} <= checked


def test_data_and_template():
  data = Path(RECIPE['train_jsonl'])
  if data.exists():
    assert hashlib.sha256(data.read_bytes()).hexdigest() == RECIPE['train_jsonl_sha256']
    assert sum(1 for _ in data.open()) == RECIPE['training_rows']
  manifest = json.loads((HERE / 'data-manifest.json').read_text())
  assert manifest['train_jsonl_sha256'] == RECIPE['train_jsonl_sha256'] and manifest['rows_over_max_length'] == 0
  assert manifest['tokens']['total']['max'] <= RECIPE['max_length']
  assert manifest['parquet_sha256'] == RECIPE['dataset_parquet_sha256']
  template = HERE / 'worker/chat-template.jinja'
  assert manifest['chat_template_sha256'] == hashlib.sha256(template.read_bytes()).hexdigest()
  cot6144 = Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/chat_template.jinja')
  if cot6144.exists():
    assert template.read_bytes() == cot6144.read_bytes()  # the proven Gemma SFT markup
  tok = Path(RECIPE['tokenizer_source']) / 'tokenizer.json'
  if tok.exists():
    assert hashlib.sha256(tok.read_bytes()).hexdigest() == RECIPE['tokenizer_json_sha256']


def test_sources_compile_and_setup_parses():
  for f in [HERE / 'launch.py', HERE / 'supervisor.py', HERE / 'prepare_data.py'] + list((HERE / 'worker').glob('*.py')):
    py_compile.compile(str(f), doraise=True)
  subprocess.run(['bash', '-n', str(HERE / 'runtime/host_setup.sh')], check=True)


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


def test_checkpoint_retention_keeps_everything():
  # tunix's default LatestN(3) deleted the production run's update-103/206/309 checkpoints (2026-10-20).
  src = (HERE / 'worker/run_train.py').read_text()
  assert 'tunix_checkpoint_options.resolve_checkpointing_defaults = keep_every_checkpoint' in src
  assert 'LatestN(n=KEEP_CHECKPOINTS)' in src and "getattr(policy, 'n', None) != KEEP_CHECKPOINTS" in src
  keep = int(re.search(r'^KEEP_CHECKPOINTS = ([0-9_]+)$', src, re.M).group(1).replace('_', ''))
  assert keep >= len(RECIPE['checkpoints']['updates'])


def test_regen309_variant_is_the_same_training_stopped_early():
  import sys
  sys.path.insert(0, str(HERE / 'worker'))
  import variant  # pylint: disable=import-outside-toplevel
  base = variant.load(HERE / 'recipe.json', name='')
  regen = variant.load(HERE / 'recipe.json', name='regen309')
  assert base['target']['updates'] == 618 and base['target']['shard'] == 'production'
  t = regen['target']
  assert t['updates'] == 309 and t['shard'] == 'regen309' and t['host_run'] != 'run'
  assert regen['output']['run_name'] != base['output']['run_name'] and regen['output']['bucket'] == base['output']['bucket']
  assert regen['tracking']['wandb_run_name'] != base['tracking']['wandb_run_name']
  # Everything that defines the training is identical; only the stop and the names differ.
  for k in ('maxtext_args', 'layouts', 'learning_rate', 'optimizer_updates', 'trainer_steps', 'train_jsonl_sha256', 'data_shuffle_seed',
            'base_checkpoint', 'microbatches_per_update', 'checkpoints'):
    assert regen[k] == base[k], k
  assert {103, 309} <= set(range(regen['checkpoints']['every_updates'], t['updates'] + 1, regen['checkpoints']['every_updates']))
