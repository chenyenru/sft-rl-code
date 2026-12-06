"""bigsft copy (controller/cooldown_bigsft.py): the 26K cooldown worker below with packed rows and a partial-epoch branch
(PLAN 'extra_updates'); changes are marked "bigsft:". Everything else is unchanged.

Cooldown branch worker (controller/cooldown.py stages this file over the clone's sft/worker/run_sft.py, in that
experiment's own clone only). It is sft/worker/run_sft.py with six additions, each marked "cooldown:":
  1. the recipe's "cooldown" block (cooldown_schedule.plan) fixes the epochs, updates and peak LR; the launcher's must match;
  2. the optimizer's LR schedule is cooldown_schedule's (the source run's schedule through update start_update, then a cosine
     decay to final_fraction of the peak), replacing MaxText's; everything else in the optimizer is unchanged;
  3. after setup the trainer must hold the restored source train state: at least start_update updates restored (never the
     base model) and an optimizer state whose counts equal the restored updates (cooldown_schedule.verify_opt_state);
     a failure prints SFT_COOLDOWN_FATAL, which makes the controller hold the run instead of retrying;
  4. every update's LR (the schedule at the count that update used) goes into the progress record and the loss log, and
     MaxText's metric logger (TensorBoard / W&B learning/current_learning_rate) gets the same schedule by microbatch step;
  5. a missing batch before the last microbatch fails the attempt instead of ending training early;
  6. the worker exits at startup if the controller has cancelled the run on this host (RUN/cancelled).

Gemma 4 E4B base OpenR1-Math SFT: MaxText train_sft with the mechanics of the 26B OpenR1-Math SFT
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
# cooldown: the controller touches RUN/cancelled when it stops this run on this host and removes it (in an earlier SSH) before
# each launch; a launch whose SSH timed out can still start this unit after the stop, which must then do nothing.
if (RUN / 'cancelled').exists():
  raise SystemExit(f'SFT_CANCELLED {RUN}/cancelled exists: the controller stopped this run on this host after sending this launch')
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
# cooldown: the recipe's cooldown block is the one place the branch's numbers are set; the launcher must agree with it.
import cooldown_schedule  # noqa: E402
PLAN = cooldown_schedule.plan(RECIPE)
# bigsft: the source run trains packed rows; updates per epoch come from its packed-row count (the same SFT_PACKED_ROWS), and
# the branch stops at start + extra_updates, inside the data stream of PLAN['epochs'] passes (the launcher passes
# steps = total x MPU and learning_rate_schedule_steps = total; num_epoch = PLAN['epochs'] only sizes the stream).
assert PACKING and PLAN['packed'], 'the bigsft cooldown branch trains packed rows, as its source run'
assert UPDATES_PER_EPOCH == PLAN['per_epoch'], (UPDATES_PER_EPOCH, PLAN['per_epoch'])
assert ROWS == RECIPE['training_rows'] and EPOCHS == PLAN['epochs'], (ROWS, EPOCHS, PLAN)
UPDATES = PLAN['total_updates']
STOP_STEPS = UPDATES * MPU
assert 0 < UPDATES <= UPDATES_PER_EPOCH * EPOCHS and all(0 < x <= UPDATES for x in SAVE_STEPS), (UPDATES, SAVE_STEPS)
assert math.isclose(LR, PLAN['peak']), (LR, PLAN['peak'])
assert OVERRIDES == {}, OVERRIDES   # the source run had none (fp32 weights and final fraction 1.0 are in the recipe's args)


def file_sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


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
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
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
original_get_optimizer = train_sft.optimizers.get_optimizer


COOLDOWN_SCHEDULE_IN_USE = []   # cooldown: set when the optimizer is built, checked after setup


def cooldown_learning_rate(count):
  """cooldown: the LR optax applies at optimizer count `count` (scale_by_schedule's count of updates already applied)."""
  return cooldown_schedule.lr_array(count, PLAN, jnp)


def metrics_learning_rate(step):
  """cooldown: what MaxText's metric logger records as learning/current_learning_rate. setup_trainer_state hands it the
  schedule from create_learning_rate_schedule and it calls that with tunix's microbatch step i (1-based), which belongs to
  update ceil(i / MPU), applied at count (i - 1) // MPU."""
  return cooldown_schedule.lr_array(jnp.maximum(jnp.asarray(step) - 1, 0) // MPU, PLAN, jnp)


train_sft.maxtext_utils.create_learning_rate_schedule = lambda mt_config: metrics_learning_rate


def accumulated_optimizer(mt_config, learning_rate_schedule, model=None):
  # cooldown: MaxText's schedule (warmup, then constant: the source run's config) is replaced by the cooldown schedule, which
  # equals it below PLAN['decay_start']. The schedule passed in is metrics_learning_rate (microbatch-indexed, for the
  # logger) and is not used; the applied LR of each update is also in the progress record and loss log.
  del learning_rate_schedule
  base = original_get_optimizer(mt_config, cooldown_learning_rate, model)
  clipped = optax.chain(optax.clip_by_global_norm(RECIPE['gradient_clipping_threshold']), base)
  COOLDOWN_SCHEDULE_IN_USE.append(True)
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
  # cooldown: MaxText's loader returns None on any exception, which tunix takes as the end of the data and then exits 0 with a
  # final checkpoint short of STOP_STEPS. The branch's data never ends before STOP_STEPS, so that is a failed attempt.
  if batch is None:
    raise RuntimeError(f'no training batch at microbatch {ctx.train_steps} before {STOP_STEPS} (MaxText loader error or end of data)')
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
  assert str(mt_config.lr_schedule_type).lower().endswith(ARGS['lr_schedule_type']), mt_config.lr_schedule_type
  assert mt_config.model_name == 'gemma4-e4b', mt_config.model_name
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
  if trainer.train_steps % MPU:
    raise RuntimeError('Restored mid-update; checkpoints are at update boundaries only')
  restored = trainer.train_steps // MPU
  summary = cooldown_restore_check(trainer, restored)   # cooldown
  record = dict(run_name=os.environ['SFT_RUN_NAME'], worker=WORKER, restored_microbatches=trainer.train_steps,
                restored_optimizer_step=restored, updates=UPDATES, save_steps=SAVE_STEPS, recipe_hash=RECIPE_HASH, at=time.time())
  tmp = RUN / f'restore-worker-{WORKER}.tmp'
  tmp.write_text(json.dumps(record))
  tmp.replace(RUN / f'restore-worker-{WORKER}.json')
  print(f'SFT_SETUP_COMPLETE restored_optimizer_step={restored} updates={UPDATES} mpu={MPU} lr={LR} '
        f'recipe_hash={RECIPE_HASH}', flush=True)
  print(f'SFT_COOLDOWN_RESTORE restored_update={restored} next_lr={cooldown_schedule.lr_value(restored, PLAN)!r} '
        f'last_lr={cooldown_schedule.lr_value(UPDATES - 1, PLAN)!r} {json.dumps(summary, sort_keys=True)}', flush=True)
  return trainer, mesh


def optimizer_leaves(trainer):
  """cooldown: (integer scalars this host can read, nu summary) of the trainer's optimizer state. Scalars are read from this
  host's first shard (the restored counts are replicated). nu: every second-moment leaf is counted, and this host's shards are
  checked on their own devices (no collective) until one holds a nonzero value; single leaves can be legitimately zero."""
  from flax import nnx  # pylint: disable=import-outside-toplevel
  state = nnx.state(trainer.optimizer, nnx.optimizer.OptState)
  scalars, nu = {}, dict(leaves=0, nonzero=False, finite=True)
  for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
    names = cooldown_schedule.path_names(path)
    if not (hasattr(leaf, 'dtype') and hasattr(leaf, 'shape')):
      continue
    shards = getattr(leaf, 'addressable_shards', None) or []
    if int(np.prod(leaf.shape)) == 1 and np.issubdtype(np.dtype(leaf.dtype), np.integer):
      if shards:
        scalars['/'.join(names)] = int(np.asarray(shards[0].data).reshape(()))
    elif 'nu' in names:
      nu['leaves'] += 1
      if not nu['nonzero']:
        nu['nonzero'] = any(bool(jnp.any(s.data != 0)) for s in shards)
      if nu['finite']:   # a NaN/inf update (saved before tunix flushes its loss) leaves nonfinite moments behind
        nu['finite'] = all(bool(jnp.all(jnp.isfinite(s.data))) for s in shards)
  return scalars, nu


def cooldown_restore_check(trainer, restored):
  """cooldown: the branch continues the source run's train state, so the trainer must have restored at least start_update
  updates, from a checkpoint that held the optimizer state (tunix restores the optimizer only when the checkpoint has one, and
  silently starts a fresh one otherwise), with the cooldown schedule in the optimizer."""
  if restored < PLAN['start_update']:
    raise RuntimeError(f'SFT_COOLDOWN_FATAL restored update {restored} < {PLAN["start_update"]}: the branch starts only from the '
                       'source run\'s train state copied into its checkpoint directory, never from the base model')
  if not COOLDOWN_SCHEDULE_IN_USE:
    raise RuntimeError('SFT_COOLDOWN_FATAL the optimizer was built without the cooldown schedule')
  scalars, nu = optimizer_leaves(trainer)
  try:
    return cooldown_schedule.verify_opt_state(scalars, nu, restored, trainer.train_steps)
  except ValueError as e:
    raise RuntimeError(str(e)) from None


train_sft.setup_trainer_state = checked_setup
original_end = BaseTrainingHooks.on_train_step_end


def progress(self, ctx, train_step, train_loss, step_time=0.0):
  result = original_end(self, ctx, train_step, train_loss, step_time)
  microbatches = int(ctx.train_steps)
  if microbatches % MPU == 0:
    loss = float(train_loss)
    if not math.isfinite(loss):
      raise RuntimeError('Nonfinite SFT loss')
    # cooldown: update u (1-based) ran at the schedule's value for count u - 1. tunix calls this hook one microbatch late
    # (train_step = ctx.train_steps - 1, with that microbatch's loss), so `loss` is the update's first microbatch, as in the
    # source run's log (same worker code); loss_microbatch records which one.
    lr = cooldown_schedule.lr_value(microbatches // MPU - 1, PLAN)
    record = dict(phase='TRAINING', optimizer_step=microbatches // MPU, total_optimizer_steps=UPDATES, loss=loss, lr=lr,
                  loss_microbatch=int(train_step), observed_at=time.time())
    tmp = RUN / f'progress-worker-{WORKER}.tmp'
    tmp.write_text(json.dumps(record))
    tmp.replace(RUN / f'progress-worker-{WORKER}.json')
    with open(RUN / f'loss-worker-{WORKER}.jsonl', 'a') as f:   # per-update loss curve (epoch 1 = held-out loss)
      f.write(json.dumps(dict(step=record['optimizer_step'], loss=loss, lr=lr, loss_microbatch=int(train_step),
                              at=record['observed_at'])) + '\n')
    print(f"optimizer_step={record['optimizer_step']}/{UPDATES} loss={loss} lr={lr!r}", flush=True)
  return result


BaseTrainingHooks.on_train_step_end = progress

if __name__ == '__main__':
  app.run(train_sft.main)
