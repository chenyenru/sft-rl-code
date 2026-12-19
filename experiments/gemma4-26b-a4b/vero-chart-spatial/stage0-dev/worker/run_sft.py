# Stage-0 overlay copy (Gemma 4 26B-A4B image SFT gate; staged as worker/run_sft.py, started by host/sft_run.py).
# Source: experiments/gemma4-e4b/openr1-sftrl/sft/worker/run_sft.py
#         (sha256 008b7892da28d2f86cf189c020930da58783ec8b6c068c586183d2a2fcd27ae9, last commit db9d8b85).
# The E4B worker is used by live runs and is not touched. Every change here is opt-in through an environment variable
# that the E4B launchers do not set; without them this file behaves as its source. Each is marked "stage0:" below.
#   1. SFT_PARQUET_REPORT=<report.json of data/build_sft_parquet.py>: SFT_DATA is then the directory holding the
#      report's train-NNNNN.parquet shards. Rows are counted from the parquet metadata instead of newlines, must equal
#      SFT_TRAIN_ROWS and the report's rows_out, and every shard must have the SHA-256 the report lists. MaxText's
#      hf_train_files must be exactly those shards (checked after the config is built).
#   2. SFT_MAX_UPDATES=<n>: train at most n optimizer updates (the plain count is rows // global batch x epochs).
#   3. SFT_LOG_HBM=1: at every update boundary print this host's chips' memory (SFT_HBM update= in_use_gb= peak_gb=
#      limit_gb=, one value per local chip) from jax's device.memory_stats(); a failure to read it only prints a note.
#      (Not among the changes the task listed: added so the gate can report peak HBM, which nothing else logs.)
#   4. SFT_REQUIRE_IMAGES=<height>x<width>: EVERY loaded batch must carry an `images` array of (rows, 1, height, width,
#      3) float32 with a non-zero image on every real row (one SFT_IMAGE_CHECK ok line per microbatch), else the run
#      fails before that batch is trained. Without it MaxText's loss would run without images if the pipeline dropped
#      them (review 2026-12-06; every batch, not only the first update's: second review 2026-12-06).
#   5. SFT_BATCH_DIGEST=1: for every loaded microbatch one line SFT_BATCH_DIGEST microbatch= rows= weights= images=
#      sha256= over THIS host's inputs, targets, positions, segmentation and images; the launcher compares the
#      microbatches loaded both before the deliberate stop and after the resume (review 2026-12-06).
#   6. SFT_VISION_ENCODER=frozen|trained: the recipe's freeze_vision_encoder_params must say the same, and so must
#      MaxText's resolved config; for trained, remat_policy_for_vit must be the recipe's (full or minimal) and the
#      MaxText tree must have the per-block vision remat (gemma4_vision.vit_remat_policy), so a trained encoder never
#      runs on a tree that keeps every block's activations, and a run never trains frozen by mistake (2026-12-13).
#   7. SFT_WANDB_ALLOW_ONLINE=1 (a profile's psft, host/sft_run.py --wandb-project; user 2026-12-13 'remember to have
#      wandb logging'): W&B may run online, with WANDB_RUN_ID and WANDB_RESUME=allow set and never under the gate's
#      project vero26b-stage0; JAX process 0 keeps the key host/sft_run.py put into its environment, any other process
#      (or one without a key) runs offline without it, and every process prints one SFT_WANDB line (never the key).
#      Without it W&B must run offline, as in the source (stage0_wandb_mode).
"""Gemma 4 E4B base OpenR1-Math SFT: MaxText train_sft with the mechanics of the 26B OpenR1-Math SFT
(branch openr1-math-full-sft, experiments/gemma4-26b-a4b/openr1-math-sft/worker/run_train.py, 1,955 updates):
Optax MultiSteps accumulation (gradient mean) with global-norm clipping inside it, a data-position skip on resume
(the file order is fixed and MaxText shuffling is off), checkpoint retention set here, every config value checked
against the recipe before training, progress written for the supervisor.

One script serves the LR sweep and the full run; the launcher passes what differs:
  SFT_LR, SFT_EPOCHS, SFT_TRAIN_ROWS, SFT_LAYOUT (json: devices, processes, fsdp, tp, per_device_batch_size, extra_args),
  SFT_CHECKPOINT_EVERY (optimizer updates), SFT_KEEP (checkpoints kept), SFT_RUN_NAME, SFT_DATA, SFT_RUN_DIR, SFT_WORKER,
  SFT_RECIPE_PATH (optional, an alternate recipe staged on the worker),
  SFT_SAVE_STEPS (optional, comma-separated optimizer updates that are also saved and never deleted: the epoch ends),
  SFT_PACKED_ROWS (packed recipes only: packed rows per epoch, measured with MaxText's own packer on this data).
A recipe with "packing": true trains on packed rows (several examples per row, isolated by segment ids); then the
global batch counts packed rows and updates per epoch come from SFT_PACKED_ROWS. Unpacked recipes are unchanged.
"""
import dataclasses
import functools
import hashlib
import json
import math
import os
import time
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
PACKING = bool(RECIPE.get('packing'))
assert ARGS.get('packing', 'false') == str(PACKING).lower(), ('recipe packing and maxtext_args disagree', ARGS.get('packing'))
if PACKING:
  PACKED_ROWS = int(os.environ['SFT_PACKED_ROWS'])                   # packed rows per epoch (the launcher measured them)
  UPDATES_PER_EPOCH = PACKED_ROWS // GLOBAL
else:
  UPDATES_PER_EPOCH = ROWS // GLOBAL                                # the last partial batch (< 128 rows) is not trained
UPDATES = UPDATES_PER_EPOCH * EPOCHS
if os.environ.get('SFT_MAX_UPDATES'):                               # stage0: an upper limit on the optimizer updates
  assert int(os.environ['SFT_MAX_UPDATES']) > 0, os.environ['SFT_MAX_UPDATES']
  UPDATES = min(UPDATES, int(os.environ['SFT_MAX_UPDATES']))
STOP_STEPS = UPDATES * MPU
CHECKPOINT_EVERY = int(os.environ['SFT_CHECKPOINT_EVERY'])
KEEP = int(os.environ['SFT_KEEP'])
SAVE_STEPS = sorted(int(x) for x in os.environ.get('SFT_SAVE_STEPS', '').split(',') if x)   # optimizer updates
assert all(0 < x <= UPDATES for x in SAVE_STEPS), (SAVE_STEPS, UPDATES)
# Per-run MaxText overrides of recipe values (sweep.json "fp32_weights": weight_dtype; "constant_lr": learning_rate_final_fraction).
# Only these keys may differ.
OVERRIDES = json.loads(os.environ.get('SFT_MAXTEXT_OVERRIDES') or '{}')
assert set(OVERRIDES) <= {'weight_dtype', 'learning_rate_final_fraction'}, OVERRIDES
assert OVERRIDES.get('weight_dtype', 'float32') in ('float32', 'bfloat16'), OVERRIDES
assert 0 < float(OVERRIDES.get('learning_rate_final_fraction', 1.0)) <= 1.0, OVERRIDES
FINAL_FRACTION = float(OVERRIDES.get('learning_rate_final_fraction', ARGS['learning_rate_final_fraction']))
DTYPES = dict(RECIPE['precision'], **{k: v for k, v in OVERRIDES.items() if k == 'weight_dtype'})   # recipe.json "precision"
assert all(ARGS[k] == RECIPE['precision'][k] for k in ('dtype', 'weight_dtype', 'mu_dtype')), (RECIPE['precision'], ARGS)
assert DTYPES['dtype'] == 'bfloat16' and DTYPES['mu_dtype'] == 'bfloat16' and DTYPES['weight_dtype'] in ('float32', 'bfloat16'), DTYPES
VISION_ENCODER = os.environ.get('SFT_VISION_ENCODER')               # stage0: frozen|trained, what the recipe says
if VISION_ENCODER:
  assert VISION_ENCODER in ('frozen', 'trained'), VISION_ENCODER
  assert ARGS.get('freeze_vision_encoder_params') == ('true' if VISION_ENCODER == 'frozen' else 'false'), \
      ('SFT_VISION_ENCODER and the recipe disagree', VISION_ENCODER, ARGS.get('freeze_vision_encoder_params'))
  assert VISION_ENCODER == 'frozen' or ARGS.get('remat_policy_for_vit') in ('full', 'minimal'), \
      ('a trained vision encoder needs its per-block remat', ARGS.get('remat_policy_for_vit'))


def file_sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


PARQUET_REPORT = os.environ.get('SFT_PARQUET_REPORT')              # stage0: parquet shards listed in a build report
PARQUET_SHARDS = None
if PARQUET_REPORT:
  import pyarrow.parquet as pq  # noqa: E402  pylint: disable=wrong-import-position
  _report = json.loads(Path(PARQUET_REPORT).read_text())
  PARQUET_SHARDS = [DATA / s['path'] for s in _report['shards']]
  assert PARQUET_SHARDS and sorted(p.name for p in DATA.glob('train-*.parquet')) == sorted(p.name for p in PARQUET_SHARDS), \
      'the parquet shards in SFT_DATA are not exactly the ones the report lists'
  for _path, _shard in zip(PARQUET_SHARDS, _report['shards']):
    assert pq.ParquetFile(str(_path)).metadata.num_rows == _shard['rows'], f'{_path.name}: rows differ from the report'
    assert file_sha256(_path) == _shard['sha256'], f'{_path.name}: checksum differs from the report'
  assert sum(s['rows'] for s in _report['shards']) == _report['rows_out'] == ROWS, 'training rows differ from SFT_TRAIN_ROWS'
else:
  assert sum(1 for _ in open(DATA, 'rb')) == ROWS, 'training rows differ from SFT_TRAIN_ROWS'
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
REQUIRE_IMAGES = os.environ.get('SFT_REQUIRE_IMAGES')              # stage0: "<height>x<width>" of the image every row carries
BATCH_DIGEST = os.environ.get('SFT_BATCH_DIGEST') == '1'           # stage0: a digest line per loaded microbatch


def stage0_host_array(x):
  """stage0: the part of a global array (sharded along its first axis only) that this process holds, as numpy."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  if not hasattr(x, 'addressable_shards'):
    return np.asarray(x)
  pieces = {}
  for s in x.addressable_shards:
    if any((i.start or 0) != 0 or (i.stop is not None and i.stop != x.shape[d + 1]) for d, i in enumerate(s.index[1:])):
      raise ValueError(f'SFT images check: an array of shape {x.shape} is split along an axis other than the batch')
    pieces.setdefault(s.index[0].start or 0, np.asarray(s.data))
  return np.concatenate([pieces[k] for k in sorted(pieces)], axis=0)


STAGE0_DIGEST_KEYS = ('inputs', 'targets', 'inputs_position', 'inputs_segmentation', 'targets_position', 'targets_segmentation')


def stage0_batch_report(batch, microbatch):
  """stage0 (SFT_REQUIRE_IMAGES, SFT_BATCH_DIGEST). EVERY batch must carry an `images` array of (rows, 1, height,
  width, 3) float32 whose real rows (the ones with a loss-counted target; a placeholder row of a host that loads no
  data has none) are not all zero: MaxText's loss runs without an image when the array is absent, so the run fails here
  instead. For every microbatch, one line with a SHA-256 over this host's inputs, targets, positions, segmentation and
  images, which the launcher compares across the deliberate resume."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  from batch_checks import host_rows  # pylint: disable=import-outside-toplevel
  weight = host_rows(batch['targets_segmentation'])
  real = (weight > 0).any(axis=1)
  images = stage0_host_array(batch['images']) if 'images' in batch else None
  if REQUIRE_IMAGES:
    height, width = (int(v) for v in REQUIRE_IMAGES.split('x'))
    if images is None:
      raise ValueError(f'SFT images check: the batch has no images array (keys {sorted(batch)})')
    if images.shape != (weight.shape[0], 1, height, width, 3) or str(images.dtype) != 'float32':
      raise ValueError(f'SFT images check: images are {images.shape} {images.dtype}, expected '
                       f'({weight.shape[0]}, 1, {height}, {width}, 3) float32')
    blank = [i for i in range(weight.shape[0]) if real[i] and not images[i].any()]
    if blank:
      raise ValueError(f'SFT images check: real rows {blank[:4]} carry an all-zero image')
    print(f"SFT_IMAGE_CHECK ok microbatch={microbatch} rows={weight.shape[0]} real={int(real.sum())} "
          f"shape={'x'.join(map(str, images.shape))}", flush=True)
  if BATCH_DIGEST:
    digest = hashlib.sha256()
    for key in STAGE0_DIGEST_KEYS:   # what the loss sees besides the pixels: tokens, the mask, positions and segments
      if key in batch:
        digest.update(key.encode() + np.ascontiguousarray(host_rows(batch[key])).tobytes())
    if images is not None:
      digest.update(np.ascontiguousarray(images).tobytes())
    print(f'SFT_BATCH_DIGEST microbatch={microbatch} rows={int(real.sum())} weights={int((weight > 0).sum())} '
          f'images={0 if images is None else images.shape[0]} sha256={digest.hexdigest()}', flush=True)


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
  if batch is not None and (REQUIRE_IMAGES or BATCH_DIGEST):        # stage0: the images are there; what this host loaded
    stage0_batch_report(batch, int(ctx.train_steps) + 1)
  return batch


BaseDataHooks.load_next_train_batch = resumed_load

STAGE0_GATE_WANDB_PROJECT = 'vero26b-stage0'


def stage0_wandb_mode(environ, process_index):
  """stage0 (SFT_WANDB_ALLOW_ONLINE=1: a profile's psft, host/sft_run.py --wandb-project): W&B's mode for this process,
  'online' or 'offline', after checking the launcher's settings; may change `environ`. The mode is online or offline,
  the project is not the gate's, and WANDB_RUN_ID with WANDB_RESUME=allow make every launch continue one W&B run;
  otherwise this raises. Tunix creates its W&B run on JAX process 0 only: any other process, and one without a key, runs
  offline, and an offline process keeps no key. (Without the opt-in, checked_setup keeps the source's check: offline.)"""
  mode = environ.get('WANDB_MODE')
  if environ.get('SFT_WANDB_ALLOW_ONLINE') != '1':
    raise RuntimeError('W&B online needs a launcher that allowed it (SFT_WANDB_ALLOW_ONLINE=1)')
  project = environ.get('SFT_WANDB_PROJECT')
  if mode not in ('offline', 'online') or not project or project == STAGE0_GATE_WANDB_PROJECT:
    raise RuntimeError(f'W&B mode {mode!r} under project {project!r}: a profile run is online or offline, never under the '
                       f'gate\'s project {STAGE0_GATE_WANDB_PROJECT}')
  if not environ.get('WANDB_RUN_ID') or environ.get('WANDB_RESUME') != 'allow':
    raise RuntimeError('a profile run names its W&B run (WANDB_RUN_ID) and resumes it (WANDB_RESUME=allow)')
  if mode == 'online' and (process_index != 0 or not environ.get('WANDB_API_KEY')):
    mode = environ['WANDB_MODE'] = 'offline'
  if mode == 'offline':
    environ.pop('WANDB_API_KEY', None)
  return mode


EXPECTED = dict(
    enable_data_shuffling=False, num_epoch=EPOCHS, gradient_accumulation_steps=1, gradient_clipping_threshold=0.0,
    max_target_length=RECIPE['max_length'], enable_dropout=False, dropout_rate=0.0, steps=STOP_STEPS,
    learning_rate_schedule_steps=UPDATES, packing=PACKING, sft_train_on_completion_only=True,
    per_device_batch_size=LAYOUT['per_device_batch_size'], ici_fsdp_parallelism=LAYOUT['ici_fsdp_parallelism'],
    ici_tensor_parallelism=LAYOUT['ici_tensor_parallelism'], learning_rate=LR,
    lr_schedule_type=ARGS['lr_schedule_type'],
    warmup_steps_fraction=float(ARGS['warmup_steps_fraction']),
    learning_rate_final_fraction=FINAL_FRACTION,
    adam_b1=RECIPE['adam']['b1'], adam_b2=RECIPE['adam']['b2'], adam_eps=RECIPE['adam']['eps'],
    adam_weight_decay=RECIPE['adam']['weight_decay'], checkpoint_period=CHECKPOINT_EVERY * MPU, scan_layers=False)
original_setup = train_sft.setup_trainer_state


def checked_setup(mt_config, *args, **kwargs):
  for key, expected in EXPECTED.items():
    actual = getattr(mt_config, key)
    if not (math.isclose(actual, expected) if isinstance(expected, float) else actual == expected):
      raise ValueError(f'{key}={actual!r}, expected {expected!r}')
  for key, want in DTYPES.items():
    got = str(getattr(mt_config, key)).lower()
    assert want in got and not (want == 'float32' and 'bfloat16' in got), (key, getattr(mt_config, key), want)
  if VISION_ENCODER:   # stage0: the encoder trains (or not) as the recipe says, never silently frozen
    if mt_config.freeze_vision_encoder_params is not (VISION_ENCODER == 'frozen'):
      raise ValueError(f'freeze_vision_encoder_params={mt_config.freeze_vision_encoder_params!r}, SFT_VISION_ENCODER={VISION_ENCODER}')
    if VISION_ENCODER == 'trained':
      from maxtext.models import gemma4_vision  # pylint: disable=import-outside-toplevel
      if mt_config.remat_policy_for_vit != ARGS['remat_policy_for_vit']:
        raise ValueError(f"remat_policy_for_vit={mt_config.remat_policy_for_vit!r}, expected {ARGS['remat_policy_for_vit']!r}")
      if not hasattr(gemma4_vision, 'vit_remat_policy'):   # the gate's bundle reads no remat_policy_for_vit at all
        raise RuntimeError('this MaxText tree has no per-block vision-encoder remat (gemma4_vision.vit_remat_policy): '
                           'a trained encoder needs the 2a training bundle')
      gemma4_vision.vit_remat_policy(mt_config.remat_policy_for_vit)   # a name it does not know raises here, not mid-trace
  assert str(mt_config.lr_schedule_type).lower().endswith(ARGS['lr_schedule_type']), mt_config.lr_schedule_type
  # gemma4-e4b unless the launcher names another model (SFT_MODEL_NAME, e.g. olmicro-2.7b)
  assert mt_config.model_name == os.environ.get('SFT_MODEL_NAME', 'gemma4-e4b'), mt_config.model_name
  # MaxText silently falls back to the tokenizer's own template when chat_template_path is missing.
  template = Path(str(mt_config.chat_template_path))
  assert template.is_file() and template.name == 'chat_template.jinja', template
  if PARQUET_SHARDS:                                                # stage0: MaxText reads exactly the checked shards
    import glob  # pylint: disable=import-outside-toplevel
    reads = mt_config.hf_train_files
    reads = sorted(str(Path(p).resolve()) for pattern in ([reads] if isinstance(reads, str) else list(reads))
                   for p in glob.glob(str(pattern)))
    assert reads == sorted(str(p.resolve()) for p in PARQUET_SHARDS), (mt_config.hf_train_files, reads)
  assert jax.default_backend() == 'tpu' and jax.device_count() == LAYOUT['devices'], jax.device_count()
  assert jax.process_count() == LAYOUT['processes'], jax.process_count()
  assert mt_config.micro_batch_size_to_train_on == MICRO, (mt_config.micro_batch_size_to_train_on, MICRO)
  values = mt_config.model_dump() if hasattr(mt_config, 'model_dump') else dict(mt_config.get_keys())
  (RUN / f'resolved-config-worker-{WORKER}.json').write_text(json.dumps(values, default=str, indent=1) + '\n')
  if os.environ.get('SFT_WANDB_ALLOW_ONLINE') == '1':   # stage0: a profile's psft may run W&B online (stage0_wandb_mode)
    import importlib.util  # pylint: disable=import-outside-toplevel
    wandb_mode = stage0_wandb_mode(os.environ, jax.process_index())
    print(f"SFT_WANDB mode={wandb_mode} project={os.environ['SFT_WANDB_PROJECT']} run_id={os.environ['WANDB_RUN_ID']} "
          f"process={jax.process_index()} package={'yes' if importlib.util.find_spec('wandb') else 'missing'}", flush=True)
  else:  # pylint: disable=else-if-used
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
  if trainer.train_steps % MPU:
    raise RuntimeError('Restored mid-update; checkpoints are at update boundaries only')
  restored = trainer.train_steps // MPU
  record = dict(run_name=os.environ['SFT_RUN_NAME'], worker=WORKER, restored_microbatches=trainer.train_steps,
                restored_optimizer_step=restored, updates=UPDATES, save_steps=SAVE_STEPS, recipe_hash=RECIPE_HASH, at=time.time())
  tmp = RUN / f'restore-worker-{WORKER}.tmp'
  tmp.write_text(json.dumps(record))
  tmp.replace(RUN / f'restore-worker-{WORKER}.json')
  print(f'SFT_SETUP_COMPLETE restored_optimizer_step={restored} updates={UPDATES} mpu={MPU} lr={LR} '
        f'recipe_hash={RECIPE_HASH}', flush=True)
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
    if os.environ.get('SFT_LOG_HBM') == '1':                        # stage0: this host's chips' memory, per update
      try:
        stats = [d.memory_stats() or {} for d in jax.local_devices()]
        gb = lambda key: '/'.join(f"{s[key] / 2**30:.2f}" if key in s else 'na' for s in stats)  # noqa: E731
        print(f"SFT_HBM update={record['optimizer_step']} in_use_gb={gb('bytes_in_use')} "
              f"peak_gb={gb('peak_bytes_in_use')} limit_gb={gb('bytes_limit')}", flush=True)
      except Exception as e:  # pylint: disable=broad-except
        print(f'SFT_HBM unavailable: {e!r}', flush=True)
  return result


BaseTrainingHooks.on_train_step_end = progress

if __name__ == '__main__':
  app.run(train_sft.main)
