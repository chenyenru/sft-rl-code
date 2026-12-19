"""Gemma 4 E4B base OpenR1-Math SFT: MaxText train_sft with the mechanics of the 26B OpenR1-Math SFT
(branch openr1-math-full-sft, experiments/gemma4-26b-a4b/openr1-math-sft/worker/run_train.py, 1,955 updates):
Optax MultiSteps accumulation (gradient mean) with global-norm clipping inside it, a data-position skip on resume
(the file order is fixed and MaxText shuffling is off; an epochs_in_file recipe writes each epoch's order into the
file), checkpoint retention set here, every config value checked
against the recipe before training, progress written for the supervisor.

One script serves the LR sweep and the full run; the launcher passes what differs:
  SFT_LR, SFT_EPOCHS, SFT_TRAIN_ROWS, SFT_LAYOUT (json: devices, processes, fsdp, tp, per_device_batch_size, extra_args),
  SFT_CHECKPOINT_EVERY (optimizer updates), SFT_KEEP (checkpoints kept), SFT_RUN_NAME, SFT_DATA, SFT_RUN_DIR, SFT_WORKER,
  SFT_RECIPE_PATH (optional, an alternate recipe staged on the worker),
  SFT_SAVE_STEPS (optional, comma-separated optimizer updates that are also saved and never deleted: the epoch ends),
  SFT_PACKED_ROWS (packed recipes only: packed rows per epoch, measured with MaxText's own packer on this data),
  SFT_ACCELERATOR (optional, e.g. v6e-32: recorded with each checkpoint's layout for the supervisor).
A recipe with "packing": true trains on packed rows (several examples per row, isolated by segment ids); then the
global batch counts packed rows and updates per epoch come from SFT_PACKED_ROWS. Unpacked recipes are unchanged.
Every checkpoint records the layout it was written under (LAYOUT_RECORD), and a restore under another layout is refused.
"""
from collections.abc import Mapping
import dataclasses
import datetime
import functools
import hashlib
import inspect
import json
import math
import os
import time
import zlib
from pathlib import Path

import optax

ROOT = Path(__file__).resolve().parent
RECIPE_PATH = Path(os.environ.get('SFT_RECIPE_PATH', ROOT.parent / 'recipe.json'))
RECIPE = json.loads(RECIPE_PATH.read_text())
RECIPE_HASH = hashlib.sha256(RECIPE_PATH.read_bytes()).hexdigest()
ARGS = dict(a.split('=', 1) for a in RECIPE['maxtext_args'])
DATA = Path(os.environ['SFT_DATA'])
RUN = Path(os.environ['SFT_RUN_DIR'])
WORKER = int(os.environ['SFT_WORKER'])
LR = float(os.environ['SFT_LR'])
EPOCHS = int(os.environ['SFT_EPOCHS'])
ROWS = int(os.environ['SFT_TRAIN_ROWS'])
LAYOUT = json.loads(os.environ['SFT_LAYOUT'])
GLOBAL = RECIPE['global_batch_size']
MICRO = int(LAYOUT['per_device_batch_size'] * LAYOUT['devices'])   # rows per microbatch
assert GLOBAL % MICRO == 0, (GLOBAL, MICRO)
MPU = GLOBAL // MICRO                                               # microbatches per optimizer update
# Rows the data iterator yields per microbatch, as MaxText sizes it (configs/types.py calculate_global_batch_sizes): a
# per-device batch below 1 loads a full row per device and trains on the fraction (checked_setup compares).
_EXPANSION = float(ARGS.get('expansion_factor_real_data', '-1'))
LOADED = int(LAYOUT['devices'] * (1 if LAYOUT['per_device_batch_size'] < 1 else LAYOUT['per_device_batch_size'])
             * (_EXPANSION if _EXPANSION > 0 else 1))
# Checkpoint steps count microbatches, and a resume replays that many microbatches of this launch's size, so a checkpoint
# is restored only under the rows trained and loaded per microbatch, MPU, host count and global batch it was written
# with (Codex c20261213-052842, c20261213-053627: a save at microbatch 40 written at 32 rows and resumed at 16 would
# replay 640 rows, not 1,280; c20261213-060101: v6e-8 pdbs0.5 and v5p-8 pdbs1 both train 4 rows, but load 8 and 4).
# Each save stores this record in its _CHECKPOINT_METADATA custom_metadata ('sft_layout'); the rest is for the
# supervisor (a refused restore names the layout to pin the run to).
LAYOUT_RECORD = dict(rows_per_microbatch=MICRO, rows_loaded_per_microbatch=LOADED, microbatches_per_update=MPU,
                     hosts=int(LAYOUT['processes']), global_batch=GLOBAL, layout=LAYOUT.get('name'),
                     devices=int(LAYOUT['devices']), accelerator=os.environ.get('SFT_ACCELERATOR') or None)
LAYOUT_KEYS = ('rows_per_microbatch', 'rows_loaded_per_microbatch', 'microbatches_per_update', 'hosts', 'global_batch')
PACKING = bool(RECIPE.get('packing'))
assert ARGS.get('packing', 'false') == str(PACKING).lower(), ('recipe packing and maxtext_args disagree', ARGS.get('packing'))
if PACKING:
  PACKED_ROWS = int(os.environ['SFT_PACKED_ROWS'])                   # packed rows per epoch (the launcher measured them)
  UPDATES_PER_EPOCH = PACKED_ROWS // GLOBAL
else:
  UPDATES_PER_EPOCH = ROWS // GLOBAL                                # the last partial batch (< 128 rows) is not trained
UPDATES = UPDATES_PER_EPOCH * EPOCHS
STOP_STEPS = UPDATES * MPU
# A recipe with "epochs_in_file": true carries its epoch orders in the data file (olmicro label-budget/data/
# build_reshuffled_sft.py: a new full permutation of the ROWS rows every epoch, user 2026-12-13 "Reshuffle every epoch").
# Each epoch trains the first EPOCH_ROWS (whole batches) of its own permutation, like a reshuffling loader with drop_last;
# the file holds those EPOCHS blocks back to back, then the ROWS - EPOCH_ROWS rows the last epoch dropped (never trained:
# the run stops at UPDATES). MaxText reads it once (num_epoch=1, shuffling off), so the resume skip below replays the same
# rows and every epoch save falls on a block end. MaxText's enable_data_shuffling is not used for this: it streams the
# JSONL, and IterableDataset.shuffle only mixes rows within a 1,000-row buffer.
EPOCHS_IN_FILE = bool(RECIPE.get('epochs_in_file'))
if EPOCHS_IN_FILE:
  assert not PACKING, 'epochs_in_file is for unpacked recipes'
  assert EPOCHS == RECIPE['epochs'], ('the data file holds the recipe epoch count of orders', EPOCHS, RECIPE['epochs'])
EPOCH_ROWS = UPDATES_PER_EPOCH * GLOBAL
FILE_ROWS = EPOCHS * EPOCH_ROWS + ROWS - EPOCH_ROWS if EPOCHS_IN_FILE else ROWS
MAXTEXT_EPOCHS = 1 if EPOCHS_IN_FILE else EPOCHS
CHECKPOINT_EVERY = int(os.environ['SFT_CHECKPOINT_EVERY'])
KEEP = int(os.environ['SFT_KEEP'])
SAVE_STEPS = sorted(int(x) for x in os.environ.get('SFT_SAVE_STEPS', '').split(',') if x)   # optimizer updates
assert all(0 < x <= UPDATES for x in SAVE_STEPS), (SAVE_STEPS, UPDATES)
# Per-run MaxText overrides of recipe values (sweep.json "fp32_weights": weight_dtype; "constant_lr": learning_rate_final_fraction).
# Only these keys may differ; num_epoch only as 1, for an epochs_in_file recipe (the launcher's num_epoch=EPOCHS replaced).
OVERRIDES = json.loads(os.environ.get('SFT_MAXTEXT_OVERRIDES') or '{}')
assert set(OVERRIDES) <= {'weight_dtype', 'learning_rate_final_fraction'} | ({'num_epoch'} if EPOCHS_IN_FILE else set()), OVERRIDES
assert OVERRIDES.get('num_epoch', MAXTEXT_EPOCHS) == MAXTEXT_EPOCHS, OVERRIDES
assert OVERRIDES.get('weight_dtype', 'float32') in ('float32', 'bfloat16'), OVERRIDES
assert 0 < float(OVERRIDES.get('learning_rate_final_fraction', 1.0)) <= 1.0, OVERRIDES
FINAL_FRACTION = float(OVERRIDES.get('learning_rate_final_fraction', ARGS['learning_rate_final_fraction']))
DTYPES = dict(RECIPE['precision'], **{k: v for k, v in OVERRIDES.items() if k == 'weight_dtype'})   # recipe.json "precision"
assert all(ARGS[k] == RECIPE['precision'][k] for k in ('dtype', 'weight_dtype', 'mu_dtype')), (RECIPE['precision'], ARGS)
assert DTYPES['dtype'] == 'bfloat16' and DTYPES['mu_dtype'] == 'bfloat16' and DTYPES['weight_dtype'] in ('float32', 'bfloat16'), DTYPES


def file_sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


assert sum(1 for _ in open(DATA, 'rb')) == FILE_ROWS, 'training rows differ from SFT_TRAIN_ROWS (epochs_in_file layout)'
if EPOCHS_IN_FILE:   # EPOCHS blocks of EPOCH_ROWS distinct rows, then the tail; the last block plus the tail are ROWS rows
  blocks = [set() for _ in range(EPOCHS + 1)]
  with open(DATA, 'rb') as f:
    for i, line in enumerate(f):
      blocks[min(i // EPOCH_ROWS, EPOCHS)].add(hashlib.sha256(line.rstrip(b'\n')).digest())
  rows = blocks[EPOCHS - 1] | blocks[EPOCHS]
  assert (all(len(b) == EPOCH_ROWS and b <= rows for b in blocks[:EPOCHS]) and len(rows) == ROWS
          and not blocks[EPOCHS - 1] & blocks[EPOCHS]), 'the epoch blocks in the data file are not orders of the same rows'
  del blocks, rows
if RECIPE.get('train_jsonl_sha256'):
  assert ROWS == RECIPE['training_rows'], 'training rows differ from the recipe'
  assert file_sha256(DATA) == RECIPE['train_jsonl_sha256'], 'training data checksum differs from the recipe'
if RECIPE.get('max_epochs') is not None:
  assert 0 < EPOCHS <= RECIPE['max_epochs'], 'epoch count exceeds the recipe limit'
assert UPDATES > 0

from absl import app  # noqa: E402
from batch_checks import check_sft_batch, check_sft_batch_packed  # noqa: E402
import jax  # noqa: E402
from maxtext.trainers.post_train.hooks import BaseDataHooks, BaseTrainingHooks  # noqa: E402
from maxtext.trainers.post_train.sft import train_sft  # noqa: E402
from orbax.checkpoint import v1 as ocp_v1  # noqa: E402
from tunix.sft import checkpoint_options as tunix_checkpoint_options  # noqa: E402

original_resolve = tunix_checkpoint_options.resolve_checkpointing_defaults


SAVE_POLICIES = ocp_v1.training.save_decision_policies
KEEP_POLICIES = ocp_v1.training.preservation_policies


def keep_latest(options=None):
  """Save every CHECKPOINT_EVERY updates (resume points) plus SAVE_STEPS; keep the latest KEEP plus SAVE_STEPS.
  Checkpoint steps count microbatches (the trainer's train_steps)."""
  resolved = original_resolve(options)
  if not SAVE_STEPS:
    return dataclasses.replace(resolved, preservation_policy=KEEP_POLICIES.LatestN(n=KEEP))
  steps = [x * MPU for x in SAVE_STEPS]
  return dataclasses.replace(
      resolved,
      save_decision_policy=SAVE_POLICIES.AnySavePolicy([SAVE_POLICIES.FixedIntervalPolicy(CHECKPOINT_EVERY * MPU),
                                                        SAVE_POLICIES.SpecificStepsPolicy(steps)]),
      preservation_policy=KEEP_POLICIES.AnyPreservationPolicy([KEEP_POLICIES.LatestN(n=KEEP), KEEP_POLICIES.CustomSteps(steps)]))


tunix_checkpoint_options.resolve_checkpointing_defaults = keep_latest

# Resume skips a checkpoint step whose commit is incomplete (2026-12-06, olmicro27b-sft-sciencefull lr 3e-5: every resume
# failed in orbax Checkpointer.latest at info.time.timestamp(); the user chose "fix restore in code" over deleting the step).
# orbax lists a step once its commit marker exists (commit_success.txt on GCS, the final name locally), and tunix's v1 step
# names give each listed step the commit time from its _CHECKPOINT_METADATA, or None when that file is missing, unreadable
# or has no commit time. Steps with None are dropped here, so the newest complete step is restored. A dropped step stays
# on disk, unlisted: never restored, never counted or deleted by retention; a later save of the same step replaces it
# (orbax saves with force=True). The listing runs when the checkpointer is built; steps this process saves are appended
# to the list without it, and a step still being written has no commit marker, so orbax does not list it at all.
from orbax.checkpoint import checkpoint_manager as ocp_checkpoint_manager  # noqa: E402
original_load_checkpoint_infos = ocp_checkpoint_manager.CheckpointManager._load_checkpoint_infos  # pylint: disable=protected-access


def step_commit_nsecs(step_dir):
  """commit_timestamp_nsecs in the step's _CHECKPOINT_METADATA; None when the file is missing, not JSON or has none.
  A failed read raises (after retries) instead of returning None: one host must not drop a step the others keep."""
  path = step_dir / '_CHECKPOINT_METADATA'
  for attempt in range(4):
    try:
      raw = path.read_text() if path.exists() else None
      break
    except Exception:  # pylint: disable=broad-except
      if attempt == 3:
        raise
      time.sleep(2 ** attempt)
  try:
    value = json.loads(raw).get('commit_timestamp_nsecs') if raw is not None else None
  except (ValueError, AttributeError):
    return None
  return value if isinstance(value, int) and not isinstance(value, bool) else None


def complete_checkpoint_infos(self, *args, **kwargs):
  infos = original_load_checkpoint_infos(self, *args, **kwargs)
  if all(info.time is not None for info in infos):
    return infos   # every listed step has a commit time: the listing is returned unchanged
  kept, skipped = [], []
  for info in infos:
    if info.time is None:
      nsecs = step_commit_nsecs(self.directory / self._step_name_format.build_name(info.step))  # pylint: disable=protected-access
      if nsecs is None:
        skipped.append(info.step)
        continue
      # orbax's own read of the file failed (it logs and returns None) but this one found the commit time
      info = dataclasses.replace(info, time=datetime.datetime.fromtimestamp(nsecs / 1e9, tz=datetime.timezone.utc))
    kept.append(info)
  if skipped:
    newest = kept[-1].step if kept else None
    print(f'SFT_RESTORE_SKIP incomplete checkpoint step(s) {skipped} (optimizer updates {[s // MPU for s in skipped]}): '
          f'no commit time in _CHECKPOINT_METADATA; left in place under {self.directory}; newest complete step {newest}',
          flush=True)
    if not kept:   # restarting from the base model would silently discard the run's progress
      raise RuntimeError(f'every checkpoint step under {self.directory} is incomplete: {skipped}')
  return kept


ocp_checkpoint_manager.CheckpointManager._load_checkpoint_infos = complete_checkpoint_infos  # pylint: disable=protected-access

# tunix's restore target for the optimizer state recomputes every leaf's sharding from its logical-axis metadata
# (nnx.get_named_sharding), only to give unsharded scalars a replicated sharding. On the OLMicro NNX decoder that maps
# a kernel's two dimensions to the same mesh axis (fsdp_transpose) and resume fails with DuplicateSpecError (2026-12-04,
# olmicro27b-sft-b20k lr 4e-5, 3 attempts). Fallback only on that error, so other models keep tunix's own targets: each
# leaf keeps the NamedSharding it has in the live (training) optimizer state, and anything else is replicated.
from tunix.sft import checkpoint_manager as tunix_checkpoint_manager  # noqa: E402
original_fix_sharding = tunix_checkpoint_manager._fix_sharding  # pylint: disable=protected-access


def live_sharding_targets(state):
  leaves = jax.tree_util.tree_leaves(state)
  mesh = next((x.sharding.mesh for x in leaves if isinstance(getattr(x, 'sharding', None), jax.sharding.NamedSharding)),
              None)
  if mesh is None:
    return state
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

  def target(path, x):
    shd, shape = getattr(x, 'sharding', None), getattr(x, 'shape', ())
    if not isinstance(shd, jax.sharding.NamedSharding):
      if shape:   # only scalars may be replicated (Codex 2026-12-04): a full tensor would land unsharded
        raise ValueError(f'optimizer-state leaf {jax.tree_util.keystr(path)} {shape} has no NamedSharding')
      shd = replicated
    return jax.ShapeDtypeStruct(shape, getattr(x, 'dtype', jax.numpy.asarray(x).dtype), sharding=shd)
  return jax.tree_util.tree_map_with_path(target, state)


def size_one_duplicates(e):
  """True when every mesh axis the rejected spec repeats has size 1 (a no-op for placement)."""
  pspec, mesh = getattr(e, 'pspec', None), getattr(e, 'mesh', None)
  if pspec is None or mesh is None:
    return False
  axes = [a for d in pspec if d is not None for a in (d if isinstance(d, tuple) else (d,))]
  dups = {a for a in axes if axes.count(a) > 1}
  return bool(dups) and all(dict(mesh.shape).get(a) == 1 for a in dups)


def fix_sharding(state):
  try:
    return original_fix_sharding(state)
  except Exception as e:  # pylint: disable=broad-except
    if type(e).__name__ != 'DuplicateSpecError' or not size_one_duplicates(e):
      raise
    print(f'SFT_RESTORE optimizer-state targets from live shardings (tunix metadata: {str(e)[:160]})', flush=True)
    return live_sharding_targets(state)


tunix_checkpoint_manager._fix_sharding = fix_sharding  # pylint: disable=protected-access
original_maybe_restore = tunix_checkpoint_manager.CheckpointManager.maybe_restore


def agreed_maybe_restore(self, *args, **kwargs):
  """Each host lists the checkpoints itself (complete_checkpoint_infos above): before any host starts loading, all must
  hold the same listed steps (the newest is the one restored; the rest feed retention). Every host builds the trainer,
  so every host reaches this collective."""
  if jax.process_count() > 1 and self._checkpointer is not None:  # pylint: disable=protected-access
    steps = [c.step for c in self._checkpointer.checkpoints]  # pylint: disable=protected-access
    from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
    import numpy as np  # pylint: disable=import-outside-toplevel
    text = json.dumps(steps).encode()   # two 31-bit digests (int32: jax without x64); step numbers are far below 2**31
    digests = [zlib.crc32(text) & 0x7FFFFFFF, zlib.adler32(text) & 0x7FFFFFFF]
    multihost_utils.assert_equal(np.asarray([len(steps), steps[-1] if steps else -1] + digests, dtype=np.int32),
                                 f'hosts listed different checkpoint steps (here {steps})')
  # The step tunix restores (the latest listed unless one is named) is layout-checked before any tensor is loaded, so a
  # restore that would fail on this slice (memory) still leaves the refusal for the supervisor (Codex c20261213-060101).
  # Every host decides from its own reads, then all must hold the same decision before any acts on it (c20261213-061919).
  infos = list(self._checkpointer.checkpoints) if self._checkpointer is not None else []  # pylint: disable=protected-access
  step = MAYBE_RESTORE_SIGNATURE.bind(self, *args, **kwargs).arguments.get('step')
  if step is None and infos:
    step = infos[-1].step
  run_file = self._checkpointer.directory.parent / RUN_LAYOUT_FILE if self._checkpointer is not None else None  # pylint: disable=protected-access
  error = None
  try:
    decision = dict(step=0, result='fresh')
    if step:
      info = next((c for c in infos if c.step == step), None)
      if info is None:
        raise RuntimeError(f'checkpoint step {step} is not among the listed steps {[c.step for c in infos]}')
      decision = layout_decision(step, read_json(info.path / '_CHECKPOINT_METADATA', required=True), run_file)
  except Exception as e:  # pylint: disable=broad-except   (raised below, once every host knows)
    decision, error = dict(step=step, result='error', error=type(e).__name__), e
  hosts_agree(decision, f'layout decisions for checkpoint step {step}')
  if error is not None:
    raise error
  if decision['result'] in ('fresh', 'match') and run_file is not None:
    # the run's record, for a later step whose own record orbax drops: written after every host has read it, and before
    # any save (saves need host 0 too). Not for an unrecorded checkpoint: nothing shows it was written under this layout,
    # and a launch that adopted it and then failed (say at the update-boundary check) would strand it (c20261213-063542).
    wrote = True
    if jax.process_index() == 0:
      try:
        write_text_retried(run_file, json.dumps(dict(LAYOUT_RECORD, from_step=run_record_from(decision, run_file))))
      except Exception as e:  # pylint: disable=broad-except
        wrote, error = False, e
    hosts_agree(dict(wrote=wrote), f'writing {run_file} on host 0')
    if error is not None:
      raise error
  if decision['result'] == 'refused':
    saved = decision['saved']
    write_restore_record(dict(run_name=os.environ['SFT_RUN_NAME'], worker=WORKER, refused='layout', restored_microbatches=step,
                              checkpoint_layout=saved if isinstance(saved, dict) else None, record_source=decision['source'],
                              layout=LAYOUT_RECORD, differ=decision['differ'], recipe_hash=RECIPE_HASH, at=time.time()))
    raise RuntimeError(f'SFT_LAYOUT_MISMATCH checkpoint step {step} was written under {saved} ({decision["source"]} '
                       f'record), not under this launch\'s {LAYOUT_RECORD} (differ: {decision["differ"]}); resuming here '
                       f'would replay the wrong rows')
  if decision['result'] == 'unrecorded':
    print(f'SFT_LAYOUT_UNRECORDED checkpoint step {step} carries no layout record and the run has none; restoring under '
          f'{LAYOUT_RECORD}', flush=True)
  LAYOUT_CHECK.update(step=decision['step'], result=decision['result'])
  out = original_maybe_restore(self, *args, **kwargs)
  if out[0] != LAYOUT_CHECK['step']:   # tunix returns (restored step or 0, custom_metadata)
    raise RuntimeError(f'restored step {out[0]}, but the layout check read step {LAYOUT_CHECK["step"]}')
  return out


MAYBE_RESTORE_SIGNATURE = inspect.signature(original_maybe_restore)
assert 'step' in MAYBE_RESTORE_SIGNATURE.parameters, MAYBE_RESTORE_SIGNATURE
tunix_checkpoint_manager.CheckpointManager.maybe_restore = agreed_maybe_restore
LAYOUT_CHECK = {}   # the step the trainer restores and how its layout compared; checked_setup requires it to be set
RUN_LAYOUT_FILE = 'sft_layout.json'   # next to the run's checkpoints/ directory: the layout its checkpoints are written under


def hosts_agree(value, what):
  """Raises on every host unless every host holds the same value: jax's assert_equal gathers every host's value and
  compares on each host, so all raise or none does. One host alone: nothing to agree."""
  if jax.process_count() == 1:
    return
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel
  text = json.dumps(value, sort_keys=True, default=str).encode()
  multihost_utils.assert_equal(np.asarray([zlib.crc32(text) & 0x7FFFFFFF, zlib.adler32(text) & 0x7FFFFFFF], dtype=np.int32),
                               f'hosts differ on {what} (here {value})')


def write_restore_record(record):
  tmp = RUN / f'restore-worker-{WORKER}.tmp'
  tmp.write_text(json.dumps(record))
  tmp.replace(RUN / f'restore-worker-{WORKER}.json')


def retried(fn, what):
  for attempt in range(4):
    try:
      return fn()
    except Exception:  # pylint: disable=broad-except
      if attempt == 3:
        raise
      print(f'SFT_LAYOUT_IO retrying {what}', flush=True)
      time.sleep(2 ** attempt)


def read_json(path, required):
  """path parsed as a JSON object, read here (not through orbax, whose reader turns a failed read into empty metadata,
  which would pass for a checkpoint without a record; Codex c20261213-060101). A failed read is retried, then raises;
  so does a file that is not a JSON object. A missing file is None, or raises when required (a listed step was listed
  with its commit time from its _CHECKPOINT_METADATA)."""
  raw = retried(lambda: path.read_text() if path.exists() else None, f'read {path}')
  if raw is None:
    if required:
      raise FileNotFoundError(path)
    return None
  value = json.loads(raw)
  if not isinstance(value, dict):
    raise ValueError(f'{path} holds {type(value).__name__}, not a JSON object')
  return value


def write_text_retried(path, text):
  retried(lambda: path.write_text(text), f'write {path}')


def layout_decision(step, metadata, run_file):
  """How checkpoint step (its _CHECKPOINT_METADATA is metadata) may be restored here: result 'match', 'refused' (another
  layout, or a record that is not a mapping) or 'unrecorded' (no record: a checkpoint saved before checkpoints carried
  LAYOUT_RECORD, so only checked_setup's update-boundary check applies). The record is the step's own
  (custom_metadata.sft_layout) or, when that is missing, the run's (run_file): orbax's commit rewrites
  _CHECKPOINT_METADATA from {} when its own read of it fails, and the step's record is lost (Codex c20261213-061919).
  The run's record is rewritten only by a launch that starts fresh or matches its checkpoint's record, before its first
  save, so it names the layout of every checkpoint the run saves after that step (from_step), and applies only to those
  (an older, unrecorded step may be restored again when a newer one is incomplete; c20261213-064816). Not covered: two
  attempts of one run training at once, which the supervisors keep apart."""
  custom = metadata.get('custom_metadata')
  saved, source = (custom.get('sft_layout') if isinstance(custom, Mapping) else None), 'checkpoint'
  if saved is None and run_file is not None:
    run_record = read_json(run_file, required=False)
    if run_record is not None and isinstance(run_record.get('from_step'), int) and step > run_record['from_step']:
      saved, source = run_record, 'run'
  if saved is None:
    return dict(step=step, result='unrecorded')
  if isinstance(saved, Mapping):
    differ = {k: [saved.get(k), LAYOUT_RECORD[k]] for k in LAYOUT_KEYS if saved.get(k) != LAYOUT_RECORD[k]}
  else:
    differ = {'sft_layout': [saved, 'a mapping']}
  return dict(step=step, result='refused' if differ else 'match', source=source, saved=saved, differ=differ)


def run_record_from(decision, run_file):
  """from_step for the run's record a passing launch writes: 0 when it starts fresh; else the restored step, or the
  existing record's from_step when that is earlier and names this layout, so a step vouched for only by the existing
  record (orbax dropped its own) stays covered (Codex c20261213-070026). Read on host 0 after every host has read; an
  unreadable existing record is replaced (the decision did not rest on it, or every host would have failed to read it)."""
  if decision['result'] == 'fresh':
    return 0
  if decision.get('source') == 'run':   # matched through that record: it keeps its boundary (no second read to fail)
    return decision['saved']['from_step']
  try:
    old = read_json(run_file, required=False)
  except Exception as e:  # pylint: disable=broad-except
    print(f'SFT_LAYOUT_IO replacing an unreadable {run_file}: {type(e).__name__}', flush=True)
    old = None
  if (old is not None and isinstance(old.get('from_step'), int) and old['from_step'] < decision['step']
      and all(old.get(k) == LAYOUT_RECORD[k] for k in LAYOUT_KEYS)):
    return old['from_step']
  return decision['step']


original_save = tunix_checkpoint_manager.CheckpointManager.save
SAVE_SIGNATURE = inspect.signature(original_save)
assert 'custom_metadata' in SAVE_SIGNATURE.parameters, SAVE_SIGNATURE


def recorded_save(self, *args, **kwargs):
  """Every save carries LAYOUT_RECORD: the trainer's periodic saves (custom_metadata={}) and its last one on close
  (no custom_metadata)."""
  bound = SAVE_SIGNATURE.bind(self, *args, **kwargs)
  bound.apply_defaults()
  bound.arguments['custom_metadata'] = dict(bound.arguments['custom_metadata'] or {}, sft_layout=LAYOUT_RECORD)
  return original_save(*bound.args, **bound.kwargs)


tunix_checkpoint_manager.CheckpointManager.save = recorded_save
original_get_optimizer = train_sft.optimizers.get_optimizer


def accumulated_optimizer(mt_config, learning_rate_schedule, model=None):
  base = original_get_optimizer(mt_config, learning_rate_schedule, model)
  clipped = optax.chain(optax.clip_by_global_norm(RECIPE['gradient_clipping_threshold']), base)
  return optax.MultiSteps(clipped, every_k_schedule=MPU, use_grad_mean=True)


train_sft.optimizers.get_optimizer = accumulated_optimizer
options = train_sft.metrics_logger.MetricsLoggerOptions
train_sft.metrics_logger.MetricsLoggerOptions = functools.partial(
    options, project_name=os.environ['SFT_WANDB_PROJECT'], run_name=os.environ['SFT_RUN_NAME'])

# tunix does not restore the data iterator when MaxText's data hooks feed it: skip the microbatches a restored
# checkpoint already consumed (the trainer counts microbatches, so iter_steps == train_steps).
original_load = BaseDataHooks.load_next_train_batch


def resumed_load(self, ctx):
  if not getattr(self, '_sft_resume_done', False):
    if ctx.iter_steps != ctx.train_steps:
      raise ValueError('Restored optimizer/data counters disagree')
    for _ in range(ctx.iter_steps):
      if original_load(self, ctx) is None:
        raise RuntimeError('Dataset exhausted before the restored data position')
    print(f'SFT_DATA_RESUMED skipped_microbatches={ctx.iter_steps}', flush=True)
    self._sft_resume_done = True
  # tunix loads the next batch before its max_steps check; end the loop on every host at the same point so the final
  # checkpoint barrier is reached together.
  if ctx.train_steps >= STOP_STEPS:
    print(f'SFT_DATA_END trainer_steps={ctx.train_steps}', flush=True)
    return None
  batch = original_load(self, ctx)
  # The first optimizer update's microbatches after every start or resume: the rows MaxText built must end in a trained
  # <eos> with one leading <bos> (batch_checks.py). Fails the run before the first update instead of training on them.
  done = getattr(self, '_sft_eos_checked', 0)
  if batch is not None and done < MPU:
    rows = check_sft_batch_packed(batch) if PACKING else check_sft_batch(batch)
    self._sft_eos_checked = done + 1
    print(f'SFT_EOS_CHECK ok microbatch={done + 1}/{MPU} rows={rows}', flush=True)
  return batch


BaseDataHooks.load_next_train_batch = resumed_load

EXPECTED = dict(
    enable_data_shuffling=False, num_epoch=MAXTEXT_EPOCHS, gradient_accumulation_steps=1, gradient_clipping_threshold=0.0,
    max_target_length=RECIPE['max_length'], enable_dropout=False, dropout_rate=0.0, steps=STOP_STEPS,
    learning_rate_schedule_steps=UPDATES, packing=PACKING, sft_train_on_completion_only=True,
    per_device_batch_size=LAYOUT['per_device_batch_size'], ici_fsdp_parallelism=LAYOUT['ici_fsdp_parallelism'],
    ici_tensor_parallelism=LAYOUT['ici_tensor_parallelism'], learning_rate=LR,
    lr_schedule_type=ARGS['lr_schedule_type'],
    warmup_steps_fraction=float(ARGS['warmup_steps_fraction']),
    learning_rate_final_fraction=FINAL_FRACTION,
    adam_b1=RECIPE['adam']['b1'], adam_b2=RECIPE['adam']['b2'], adam_eps=RECIPE['adam']['eps'],
    adam_weight_decay=RECIPE['adam']['weight_decay'], checkpoint_period=CHECKPOINT_EVERY * MPU, scan_layers=False,
    global_batch_size_to_load=LOADED)   # the iterator's rows per microbatch, recorded in LAYOUT_RECORD
original_setup = train_sft.setup_trainer_state


def checked_setup(mt_config, *args, **kwargs):
  for key, expected in EXPECTED.items():
    actual = getattr(mt_config, key)
    if not (math.isclose(actual, expected) if isinstance(expected, float) else actual == expected):
      raise ValueError(f'{key}={actual!r}, expected {expected!r}')
  for key, want in DTYPES.items():
    got = str(getattr(mt_config, key)).lower()
    assert want in got and not (want == 'float32' and 'bfloat16' in got), (key, getattr(mt_config, key), want)
  assert str(mt_config.lr_schedule_type).lower().endswith(ARGS['lr_schedule_type']), mt_config.lr_schedule_type
  # gemma4-e4b unless the launcher names another model (SFT_MODEL_NAME, e.g. olmicro-2.7b)
  assert mt_config.model_name == os.environ.get('SFT_MODEL_NAME', 'gemma4-e4b'), mt_config.model_name
  # MaxText silently falls back to the tokenizer's own template when chat_template_path is missing.
  template = Path(str(mt_config.chat_template_path))
  assert template.is_file() and template.name == 'chat_template.jinja', template
  assert jax.default_backend() == 'tpu' and jax.device_count() == LAYOUT['devices'], jax.device_count()
  assert jax.process_count() == LAYOUT['processes'], jax.process_count()
  assert mt_config.micro_batch_size_to_train_on == MICRO, (mt_config.micro_batch_size_to_train_on, MICRO)
  values = mt_config.model_dump() if hasattr(mt_config, 'model_dump') else dict(mt_config.get_keys())
  (RUN / f'resolved-config-worker-{WORKER}.json').write_text(json.dumps(values, default=str, indent=1) + '\n')
  if os.environ.get('WANDB_MODE') != 'offline':
    raise RuntimeError('W&B runs offline on the hosts; the controller syncs it')
  trainer, mesh = original_setup(mt_config, *args, **kwargs)
  try:   # the parameters as built, not just the config: the bulk of the weights must be in weight_dtype
    from flax import nnx  # pylint: disable=import-outside-toplevel
    leaves = [x for x in jax.tree.leaves(nnx.state(trainer.model, nnx.Param)) if hasattr(x, 'dtype') and hasattr(x, 'size')]
    by_dtype = {}
    for x in leaves:
      by_dtype[str(x.dtype)] = by_dtype.get(str(x.dtype), 0) + int(x.size)
  except Exception as e:  # pylint: disable=broad-except
    by_dtype = None
    print(f'SFT_PARAM_DTYPES unavailable: {e!r}', flush=True)
  if by_dtype:
    print(f'SFT_PARAM_DTYPES {json.dumps(by_dtype, sort_keys=True)}', flush=True)
    if max(by_dtype, key=by_dtype.get) != DTYPES['weight_dtype']:
      raise RuntimeError(f'parameters are {by_dtype}, expected mostly {DTYPES["weight_dtype"]}')
  policy =trainer.checkpoint_manager._options.preservation_policy  # pylint: disable=protected-access
  expected = 'LatestN' if not SAVE_STEPS else 'AnyPreservationPolicy'
  if type(policy).__name__ != expected or (not SAVE_STEPS and getattr(policy, 'n', None) != KEEP):
    raise RuntimeError(f'checkpoint preservation policy {policy!r}, expected {expected} (keep {KEEP}, save steps {SAVE_STEPS})')
  if LAYOUT_CHECK.get('step') != trainer.train_steps:   # the layout check ran on the step the trainer restored
    raise RuntimeError(f'restored step {trainer.train_steps} was not layout-checked ({LAYOUT_CHECK})')
  if trainer.train_steps % MPU:
    raise RuntimeError('Restored mid-update; checkpoints are at update boundaries only')
  restored = trainer.train_steps // MPU
  write_restore_record(dict(run_name=os.environ['SFT_RUN_NAME'], worker=WORKER, restored_microbatches=trainer.train_steps,
                            restored_optimizer_step=restored, updates=UPDATES, save_steps=SAVE_STEPS, recipe_hash=RECIPE_HASH,
                            layout_check=LAYOUT_CHECK['result'], layout=LAYOUT_RECORD, at=time.time()))
  print(f'SFT_SETUP_COMPLETE restored_optimizer_step={restored} updates={UPDATES} mpu={MPU} lr={LR} '
        f'layout_check={LAYOUT_CHECK["result"]} recipe_hash={RECIPE_HASH}', flush=True)
  return trainer, mesh


train_sft.setup_trainer_state = checked_setup
original_end = BaseTrainingHooks.on_train_step_end


def progress(self, ctx, train_step, train_loss, step_time=0.0):
  result = original_end(self, ctx, train_step, train_loss, step_time)
  microbatches = int(ctx.train_steps)
  if microbatches % MPU == 0:
    loss = float(train_loss)
    if not math.isfinite(loss):
      raise RuntimeError('Nonfinite SFT loss')
    record = dict(phase='TRAINING', optimizer_step=microbatches // MPU, total_optimizer_steps=UPDATES, loss=loss,
                  observed_at=time.time())
    tmp = RUN / f'progress-worker-{WORKER}.tmp'
    tmp.write_text(json.dumps(record))
    tmp.replace(RUN / f'progress-worker-{WORKER}.json')
    with open(RUN / f'loss-worker-{WORKER}.jsonl', 'a') as f:   # per-update loss curve (epoch 1 = held-out loss)
      f.write(json.dumps(dict(step=record['optimizer_step'], loss=loss, at=record['observed_at'])) + '\n')
    print(f"optimizer_step={record['optimizer_step']}/{UPDATES} loss={loss}", flush=True)
  return result


BaseTrainingHooks.on_train_step_end = progress

if __name__ == '__main__':
  app.run(train_sft.main)
