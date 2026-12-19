"""run_sft.py restores a checkpoint only under the layout it was written with (Codex c20261213-052842, c20261213-053627,
c20261213-060101).

The real worker is imported with stand-ins for jax, MaxText, tunix and orbax (none is installed on the controller); the
stand-in checkpoint manager keeps each step's _CHECKPOINT_METADATA as a file, as orbax does. A checkpoint saved at
microbatch 40 under 32 rows per microbatch (v6e-32 fsdp32-pdbs1: MPU 4, update 10) restores under the same layout and
under v5p-64's identical layout, and is refused under 16 rows per microbatch (v5p-32 fsdp16-pdbs1: MPU 8), where
40 % 8 == 0 passes the update-boundary check and the resume would replay 640 rows instead of 1,280.
Run: cd sft && python3 -I -m pytest -q tests/test_resume_layout.py
"""
import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import sys
import types

import pytest

SFT = Path(__file__).resolve().parents[1]
WORKER = SFT / 'worker' / 'run_sft.py'
RECIPE = json.loads((SFT / 'recipe.json').read_text())
LAYOUTS = json.loads((SFT / 'sweep.json').read_text())['layouts']
GLOBAL = RECIPE['global_batch_size']
ROWS = GLOBAL * 12
KEEP = 2
NAMES = itertools.count()


def layout(acc, name):
  return next(x for x in LAYOUTS[acc] if x['name'] == name)


V6E32 = ('v6e-32', layout('v6e-32', 'fsdp32-pdbs1'))     # 32 rows per microbatch, MPU 4, 8 hosts
V5P64 = ('v5p-64', layout('v5p-64', 'fsdp32-pdbs1'))     # the same layout on another accelerator (OLMicro compatible())
V5P32 = ('v5p-32', layout('v5p-32', 'fsdp16-pdbs1'))     # 16 rows per microbatch, MPU 8, 4 hosts
V6E8H = ('v6e-8', layout('v6e-8', 'fsdp8-pdbs0.5'))      # trains 4 rows per microbatch but loads 8, 1 host
V5P8 = ('v5p-8', layout('v5p-8', 'fsdp4-pdbs1'))         # trains and loads 4 rows per microbatch, 1 host


class LatestN:
  def __init__(self, n):
    self.n = n


def put(bucket, step, custom_metadata):
  """A committed checkpoint step as orbax leaves it: its _CHECKPOINT_METADATA (other files do not matter here)."""
  (bucket / str(step)).mkdir(parents=True, exist_ok=True)
  (bucket / str(step) / '_CHECKPOINT_METADATA').write_text(json.dumps(dict(commit_timestamp_nsecs=1, custom_metadata=custom_metadata)))


def saved(bucket, step):
  return json.loads((bucket / str(step) / '_CHECKPOINT_METADATA').read_text())['custom_metadata']


@pytest.fixture
def bucket(tmp_path):
  """The run's checkpoint directory."""
  (tmp_path / 'checkpoints').mkdir()
  return tmp_path / 'checkpoints'


@pytest.fixture
def env(tmp_path, monkeypatch):
  recipe = dict(RECIPE, train_jsonl_sha256=None, training_rows=None, max_epochs=None)
  (tmp_path / 'recipe.json').write_text(json.dumps(recipe))
  (tmp_path / 'train.jsonl').write_text(''.join('{"messages": []}\n' for _ in range(ROWS)))
  (tmp_path / 'chat_template.jinja').write_text('{{ messages }}')
  (tmp_path / 'run').mkdir()
  for k, v in dict(SFT_RECIPE_PATH=tmp_path / 'recipe.json', SFT_DATA=tmp_path / 'train.jsonl', SFT_RUN_DIR=tmp_path / 'run',
                   SFT_WORKER=0, SFT_LR=3e-5, SFT_EPOCHS=1, SFT_TRAIN_ROWS=ROWS, SFT_CHECKPOINT_EVERY=5, SFT_KEEP=KEEP,
                   SFT_SAVE_STEPS='', SFT_MAXTEXT_OVERRIDES='{}', SFT_RUN_NAME='layout-test', SFT_WANDB_PROJECT='test',
                   WANDB_MODE='offline').items():
    monkeypatch.setenv(k, str(v))
  for k in ('SFT_MODEL_NAME', 'SFT_PACKED_ROWS', 'SFT_ACCELERATOR'):
    monkeypatch.delenv(k, raising=False)
  monkeypatch.setitem(sys.modules, 'flax', None)   # checked_setup's parameter-dtype probe reports "unavailable"
  return tmp_path


def load_worker(monkeypatch, bucket, placement, restore_calls_tunix=True, orbax_read_fails=False, peers=None):
  """A fresh run_sft.py process on this placement (accelerator, layout), over stand-in libraries that keep checkpoints
  in bucket. Its trainer setup restores the newest step the way tunix's PeftTrainer.__init__ does. orbax_read_fails:
  tunix's restore gets empty custom metadata, as orbax returns when its read of _CHECKPOINT_METADATA fails. peers: the
  values the other hosts submit to each assert_equal, in call order (default: the same as this host's), compared as
  jax 0.11's assert_equal does (every host raises when any value differs)."""
  acc, lay = placement
  monkeypatch.setenv('SFT_LAYOUT', json.dumps(lay))
  monkeypatch.setenv('SFT_ACCELERATOR', acc)
  loads, submitted, peers = [], [], list(peers or [])

  def assert_equal(value, message):
    submitted.append(value.tolist())
    other = peers.pop(0) if peers else value.tolist()
    if other != value.tolist():
      raise AssertionError(message)

  class CheckpointManager:   # tunix.sft.checkpoint_manager.CheckpointManager, signatures as at the pinned tunix 02fd222
    def __init__(self):
      steps = sorted(int(d.name) for d in bucket.iterdir())
      # orbax v1 training.Checkpointer.checkpoints: CheckpointMetadata with step and path, ascending
      self._checkpointer = types.SimpleNamespace(directory=bucket,
                                                 checkpoints=[types.SimpleNamespace(step=s, path=bucket / str(s)) for s in steps])
      self._options = types.SimpleNamespace(preservation_policy=LatestN(KEEP))

    def save(self, step, model, optimizer=None, save_only_lora_params=False, force=False, custom_metadata=None):
      put(bucket, step, json.loads(json.dumps(custom_metadata)))   # orbax writes it as JSON in _CHECKPOINT_METADATA
      return True

    def maybe_restore(self, model, optimizer=None, step=None, restore_only_lora_params=False):
      if step is None:
        if not self._checkpointer.checkpoints:
          return 0, {}
        step = self._checkpointer.checkpoints[-1].step
      loads.append(step)   # tensors would be loaded here
      return step, ({} if orbax_read_fails else saved(bucket, step))

  def setup_trainer_state(mt_config, *args, **kwargs):
    manager = CheckpointManager()
    if restore_calls_tunix:
      step = manager.maybe_restore(None, None, restore_only_lora_params=False)[0]
    else:
      step = max((c.step for c in manager._checkpointer.checkpoints), default=0)  # pylint: disable=protected-access
    return types.SimpleNamespace(train_steps=step, checkpoint_manager=manager, model=None), 'mesh'

  def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, m)
    return m

  mod('optax')
  mod('absl', app=types.SimpleNamespace(run=lambda main: None))
  mod('batch_checks', check_sft_batch=lambda batch: 0, check_sft_batch_packed=lambda batch: 0)
  mod('jax', process_count=lambda: lay['processes'], process_index=lambda: 0, device_count=lambda: lay['devices'],
      default_backend=lambda: 'tpu')
  mod('jax.experimental', multihost_utils=types.SimpleNamespace(assert_equal=assert_equal))
  for name in ('maxtext', 'maxtext.trainers', 'maxtext.trainers.post_train'):
    mod(name)
  mod('maxtext.trainers.post_train.hooks',
      BaseDataHooks=type('BaseDataHooks', (), dict(load_next_train_batch=lambda self, ctx: None)),
      BaseTrainingHooks=type('BaseTrainingHooks', (), dict(on_train_step_end=lambda self, *a: None)))
  train_sft = types.SimpleNamespace(optimizers=types.SimpleNamespace(get_optimizer=lambda *a: None),
                                    metrics_logger=types.SimpleNamespace(MetricsLoggerOptions=lambda **k: k),
                                    setup_trainer_state=setup_trainer_state, main=None)
  mod('maxtext.trainers.post_train.sft', train_sft=train_sft)
  policies = types.SimpleNamespace(LatestN=LatestN)
  mod('orbax')
  mod('orbax.checkpoint', v1=types.SimpleNamespace(training=types.SimpleNamespace(save_decision_policies=policies,
                                                                                    preservation_policies=policies)),
      checkpoint_manager=types.SimpleNamespace(CheckpointManager=type('OrbaxManager', (), dict(_load_checkpoint_infos=None))))
  mod('tunix')
  mod('tunix.sft', checkpoint_options=types.SimpleNamespace(resolve_checkpointing_defaults=lambda options=None: options),
      checkpoint_manager=types.SimpleNamespace(_fix_sharding=lambda state: state, CheckpointManager=CheckpointManager))
  spec = importlib.util.spec_from_file_location(f'run_sft_layout_test_{next(NAMES)}', WORKER)
  worker = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(worker)
  worker.test_manager, worker.test_loads, worker.test_submitted = CheckpointManager, loads, submitted
  return worker


def build_trainer(worker, env):
  """checked_setup on a MaxText config that passes every recipe check, as the trainer would call it."""
  cfg = types.SimpleNamespace(**dict(worker.EXPECTED, lr_schedule_type=worker.ARGS['lr_schedule_type']), **worker.DTYPES,
                              model_name='gemma4-e4b', chat_template_path=str(env / 'chat_template.jinja'),
                              micro_batch_size_to_train_on=worker.MICRO, model_dump=lambda: {})
  return worker.checked_setup(cfg)


def restore_record(env):
  return json.loads((env / 'run' / 'restore-worker-0.json').read_text())


def train_and_save(monkeypatch, bucket, env, placement=V6E32, microbatch=40):
  """A fresh launch, then its periodic save (microbatch 40 on v6e-32 is update 10): the save before the lost slice."""
  worker = load_worker(monkeypatch, bucket, placement)
  trainer, _ = build_trainer(worker, env)
  assert trainer.train_steps == 0 and restore_record(env)['layout_check'] == 'fresh'
  trainer.checkpoint_manager.save(microbatch, None, None, save_only_lora_params=False, custom_metadata={})
  return worker


def test_every_save_records_the_layout(monkeypatch, bucket, env):
  worker = train_and_save(monkeypatch, bucket, env)
  manager = worker.test_manager()
  manager.save(44, None, None, force=True)                          # the trainer's last save on close: no custom_metadata
  manager.save(48, None, None, False, False, {'global_step': 12})   # custom_metadata passed positionally is kept
  want = dict(rows_per_microbatch=32, rows_loaded_per_microbatch=32, microbatches_per_update=4, hosts=8, global_batch=GLOBAL,
              layout='fsdp32-pdbs1', devices=32, accelerator='v6e-32')
  assert saved(bucket, 40) == saved(bucket, 44) == dict(sft_layout=want)
  assert saved(bucket, 48) == dict(global_step=12, sft_layout=want)


@pytest.mark.parametrize('placement', [V6E32, V5P64], ids=['same-layout', 'identical-layout-on-v5p-64'])
def test_restore_under_the_same_layout(monkeypatch, bucket, env, placement):
  train_and_save(monkeypatch, bucket, env)
  trainer, _ = build_trainer(load_worker(monkeypatch, bucket, placement), env)
  rec = restore_record(env)
  assert trainer.train_steps == 40
  assert (rec['layout_check'], rec['restored_optimizer_step']) == ('match', 10)


def test_restore_under_another_microbatch_is_refused_before_loading(monkeypatch, bucket, env):
  train_and_save(monkeypatch, bucket, env)
  worker = load_worker(monkeypatch, bucket, V5P32)
  assert (worker.MICRO, worker.MPU, 40 % worker.MPU) == (16, 8, 0)   # the old update-boundary check would pass
  with pytest.raises(RuntimeError, match='SFT_LAYOUT_MISMATCH'):
    build_trainer(worker, env)
  assert worker.test_loads == []   # refused before any tensor is loaded
  rec = restore_record(env)
  assert rec['refused'] == 'layout' and 'restored_optimizer_step' not in rec   # the supervisor counts no progress
  assert rec['checkpoint_layout']['accelerator'] == 'v6e-32' and rec['checkpoint_layout']['layout'] == 'fsdp32-pdbs1'
  assert rec['differ'] == dict(rows_per_microbatch=[32, 16], rows_loaded_per_microbatch=[32, 16],
                               microbatches_per_update=[4, 8], hosts=[8, 4])


def test_restore_that_loads_other_rows_is_refused(monkeypatch, bucket, env):
  """v6e-8 pdbs0.5 and v5p-8 pdbs1 both train 4 rows per microbatch on one host, but the iterator yields 8 and 4."""
  worker = train_and_save(monkeypatch, bucket, env, placement=V6E8H, microbatch=32)
  assert (worker.MICRO, worker.LOADED, worker.EXPECTED['global_batch_size_to_load']) == (4, 8, 8)
  with pytest.raises(RuntimeError, match='SFT_LAYOUT_MISMATCH'):
    build_trainer(load_worker(monkeypatch, bucket, V5P8), env)
  assert restore_record(env)['differ'] == dict(rows_loaded_per_microbatch=[8, 4])


def test_a_failed_orbax_metadata_read_does_not_pass_as_unrecorded(monkeypatch, bucket, env):
  train_and_save(monkeypatch, bucket, env)
  with pytest.raises(RuntimeError, match='SFT_LAYOUT_MISMATCH'):
    build_trainer(load_worker(monkeypatch, bucket, V5P32, orbax_read_fails=True), env)


def test_an_unreadable_metadata_file_raises(monkeypatch, bucket, env):
  (bucket / '40' / '_CHECKPOINT_METADATA').mkdir(parents=True)   # reading it fails every time
  worker = load_worker(monkeypatch, bucket, V6E32)
  monkeypatch.setattr(worker.time, 'sleep', lambda s: None)
  with pytest.raises(OSError):
    build_trainer(worker, env)
  assert worker.test_loads == [] and not (env / 'run' / 'restore-worker-0.json').exists()


def test_malformed_record_is_refused(monkeypatch, bucket, env):
  put(bucket, 40, dict(sft_layout='fsdp32-pdbs1'))
  with pytest.raises(RuntimeError, match='SFT_LAYOUT_MISMATCH'):
    build_trainer(load_worker(monkeypatch, bucket, V6E32), env)
  assert restore_record(env)['checkpoint_layout'] is None


def test_checkpoint_without_a_record_still_restores(monkeypatch, bucket, env):
  """Checkpoints saved before this change carry custom_metadata {}: only the update-boundary check applies to them, so
  their first resume under another layout is not caught (the supervisor's pin on the first observed step still is)."""
  put(bucket, 40, {})
  build_trainer(load_worker(monkeypatch, bucket, V5P32), env)
  assert restore_record(env)['layout_check'] == 'unrecorded'


def test_a_restore_that_skipped_the_check_is_refused(monkeypatch, bucket, env):
  train_and_save(monkeypatch, bucket, env)
  with pytest.raises(RuntimeError, match='was not layout-checked'):
    build_trainer(load_worker(monkeypatch, bucket, V6E32, restore_calls_tunix=False), env)


def run_record(bucket):
  return json.loads((bucket.parent / 'sft_layout.json').read_text())


def test_a_step_whose_record_orbax_dropped_is_checked_against_the_runs(monkeypatch, bucket, env):
  """Orbax's commit rewrites _CHECKPOINT_METADATA from {} when its own read of it fails: the step's record is gone, but
  the run's record, written before the first save, still names the layout."""
  worker = train_and_save(monkeypatch, bucket, env)
  assert run_record(bucket) == dict(worker.LAYOUT_RECORD, from_step=0)
  put(bucket, 40, None)   # only commit_timestamp_nsecs survived the commit
  with pytest.raises(RuntimeError, match='SFT_LAYOUT_MISMATCH'):
    build_trainer(load_worker(monkeypatch, bucket, V5P32), env)
  assert restore_record(env)['record_source'] == 'run'
  build_trainer(load_worker(monkeypatch, bucket, V6E32), env)
  assert restore_record(env)['layout_check'] == 'match'


def test_an_unrecorded_checkpoint_gives_the_run_no_record(monkeypatch, bucket, env):
  """Codex c20261213-063542: a legacy checkpoint at microbatch 20 (32 rows, MPU 4). A retry at 16 rows (MPU 8) passes the
  layout check as unrecorded, then fails the update-boundary check (20 % 8); had it recorded its layout for the run, the
  next attempt on the checkpoint's own layout would be refused."""
  put(bucket, 20, {})
  with pytest.raises(RuntimeError, match='Restored mid-update'):
    build_trainer(load_worker(monkeypatch, bucket, V5P32), env)
  assert not (bucket.parent / 'sft_layout.json').exists()
  worker = load_worker(monkeypatch, bucket, V6E32)
  trainer, _ = build_trainer(worker, env)
  assert restore_record(env)['layout_check'] == 'unrecorded' and restore_record(env)['restored_optimizer_step'] == 5
  assert not (bucket.parent / 'sft_layout.json').exists()
  trainer.checkpoint_manager.save(40, None, None, save_only_lora_params=False, custom_metadata={})
  build_trainer(load_worker(monkeypatch, bucket, V6E32), env)   # its next save carries the record; then the run gets one
  assert restore_record(env)['layout_check'] == 'match' and run_record(bucket) == dict(worker.LAYOUT_RECORD, from_step=40)
  shutil.rmtree(bucket / '40')   # the newest step lost (say incomplete): the older, unrecorded step 20 is restored again
  build_trainer(load_worker(monkeypatch, bucket, V6E32), env)
  assert restore_record(env)['layout_check'] == 'unrecorded'   # the run's record, from step 40 on, does not vouch for it


def test_a_refusal_does_not_rewrite_the_runs_record(monkeypatch, bucket, env):
  worker = train_and_save(monkeypatch, bucket, env)
  with pytest.raises(RuntimeError, match='SFT_LAYOUT_MISMATCH'):
    build_trainer(load_worker(monkeypatch, bucket, V5P32), env)
  assert run_record(bucket) == dict(worker.LAYOUT_RECORD, from_step=0)


def test_hosts_that_read_differently_all_raise_before_loading(monkeypatch, bucket, env):
  """Host A reads the checkpoint's record; host B's read fails. Each submits its decision, and both raise."""
  train_and_save(monkeypatch, bucket, env)
  host_a = load_worker(monkeypatch, bucket, V6E32)
  build_trainer(host_a, env)
  listing, decision_a = host_a.test_submitted[0], host_a.test_submitted[1]
  (bucket / '40' / '_CHECKPOINT_METADATA').rename(bucket / '40' / 'moved')
  (bucket / '40' / '_CHECKPOINT_METADATA').mkdir()   # every read fails on host B
  host_b = load_worker(monkeypatch, bucket, V6E32, peers=[listing, decision_a])
  monkeypatch.setattr(host_b.time, 'sleep', lambda s: None)
  with pytest.raises(AssertionError, match='layout decisions'):
    build_trainer(host_b, env)
  decision_b = host_b.test_submitted[1]
  (bucket / '40' / '_CHECKPOINT_METADATA').rmdir()
  (bucket / '40' / 'moved').rename(bucket / '40' / '_CHECKPOINT_METADATA')
  host_a = load_worker(monkeypatch, bucket, V6E32, peers=[listing, decision_b])
  with pytest.raises(AssertionError, match='layout decisions'):
    build_trainer(host_a, env)
  assert host_a.test_loads == host_b.test_loads == []


def test_a_failed_run_record_write_on_host_0_stops_every_host(monkeypatch, bucket, env):
  train_and_save(monkeypatch, bucket, env)
  peer = load_worker(monkeypatch, bucket, V6E32)
  build_trainer(peer, env)
  host_0 = load_worker(monkeypatch, bucket, V6E32, peers=peer.test_submitted)
  monkeypatch.setattr(host_0.time, 'sleep', lambda s: None)
  monkeypatch.setattr(host_0, 'write_text_retried', lambda path, text: (_ for _ in ()).throw(OSError('bucket write failed')))
  with pytest.raises(AssertionError, match='writing'):
    build_trainer(host_0, env)
  assert host_0.test_loads == []


def test_a_match_through_the_runs_record_keeps_it_covering_that_step(monkeypatch, bucket, env):
  """Codex c20261213-070026: step 40 lost its own record; a matching retry (through the run's record) that saves nothing
  must leave step 40 covered, so a later retry on another layout is still refused."""
  worker = train_and_save(monkeypatch, bucket, env)
  put(bucket, 40, None)
  build_trainer(load_worker(monkeypatch, bucket, V6E32), env)
  assert restore_record(env)['layout_check'] == 'match' and run_record(bucket) == dict(worker.LAYOUT_RECORD, from_step=0)
  with pytest.raises(RuntimeError, match='SFT_LAYOUT_MISMATCH'):
    build_trainer(load_worker(monkeypatch, bucket, V5P32), env)


def test_an_unreadable_run_record_is_replaced_when_the_step_has_its_own(monkeypatch, bucket, env):
  worker = train_and_save(monkeypatch, bucket, env)
  (bucket.parent / 'sft_layout.json').write_text('{not json')
  build_trainer(load_worker(monkeypatch, bucket, V6E32), env)
  assert restore_record(env)['layout_check'] == 'match' and run_record(bucket) == dict(worker.LAYOUT_RECORD, from_step=40)


def test_a_match_through_the_runs_record_does_not_reread_it(monkeypatch, bucket, env):
  """c20261213-072343: host 0's second read of the run's record failing must not move its boundary past the step."""
  worker = train_and_save(monkeypatch, bucket, env)
  put(bucket, 40, None)
  retry = load_worker(monkeypatch, bucket, V6E32)
  monkeypatch.setattr(retry, 'read_json', lambda path, required, real=retry.read_json:
                      real(path, required) if path.name == '_CHECKPOINT_METADATA' or not hasattr(retry, 'decided')
                      else (_ for _ in ()).throw(OSError('read failed')))
  real_decision = retry.layout_decision

  def decide(*a):
    out = real_decision(*a)
    retry.decided = True   # every later read of the run's record fails
    return out
  monkeypatch.setattr(retry, 'layout_decision', decide)
  build_trainer(retry, env)
  assert run_record(bucket) == dict(worker.LAYOUT_RECORD, from_step=0)
