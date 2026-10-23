"""Gemma 4 26B-A4B base OpenR1-Math-220k full-data SFT: MaxText train_sft with the PostTraining9.8k SFT mechanics.

Same mechanics as experiments/gemma4-26b-a4b/posttraining98k-sft/worker/run_train.py: Optax MultiSteps accumulation of
two 16-row microbatches with the gradient mean, global-norm clipping inside it, data-position skip on resume, every
checkpoint kept by the trainer (the supervisor applies the user's retention rule), every config value checked against
recipe.json before training. Differences: the data order is the file order (MaxText shuffling off, one epoch), because
the file puts the grid's nested subsets first; the LR schedule is linear warmup then linear decay to 0.
"""
import dataclasses
import functools
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import optax

ROOT = Path(__file__).resolve().parent
RECIPE = json.loads((ROOT.parent / 'recipe.json').read_text())
RECIPE_HASH = hashlib.sha256((ROOT.parent / 'recipe.json').read_bytes()).hexdigest()
DATA = Path(os.environ['SFT_DATA'])
RUN = Path(os.environ['SFT_RUN_DIR'])
WORKER = int(os.environ['SFT_WORKER'])


def file_sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


assert file_sha256(DATA) == RECIPE['train_jsonl_sha256'], 'training data hash mismatch'
TEMPLATE = ROOT / 'chat-template.jinja'
assert TEMPLATE.is_file()  # MaxText silently falls back to the tokenizer's template when the path is missing
MPU = RECIPE['microbatches_per_update']
LAYOUT = RECIPE['layouts'][os.environ['SFT_ACCELERATOR']]  # set by the launcher from the claimed slice
UPDATES = RECIPE['optimizer_updates']
STOP_STEPS = RECIPE['trainer_steps']

from absl import app  # noqa: E402
import jax  # noqa: E402
from maxtext.trainers.post_train.hooks import BaseDataHooks, BaseTrainingHooks  # noqa: E402
from maxtext.trainers.post_train.sft import train_sft  # noqa: E402
from maxtext.input_pipeline import input_pipeline_interface  # noqa: E402
from orbax.checkpoint import v1 as ocp_v1  # noqa: E402
from tunix.sft import checkpoint_options as tunix_checkpoint_options  # noqa: E402

original_loading = input_pipeline_interface.get_process_loading_real_data


def checked_loading(*args, **kwargs):
  # One unshuffled json file is a 1-shard stream. HFDataSource gives every loading host the whole stream split
  # round-robin by row (1 shard < hosts), so microbatch k is rows 16k..16k+15 of the file on every layout when the
  # host count divides 16 (simulated with datasets 5.0.1 in tests/test_data_order.py).
  hosts = original_loading(*args, **kwargs)
  if RECIPE['microbatch_rows'] % len(hosts):
    raise RuntimeError(f'{len(hosts)} data-loading hosts do not divide {RECIPE["microbatch_rows"]}-row microbatches')
  print(f'SFT_DATA_LOADING_HOSTS {sorted(hosts)}', flush=True)
  return hosts


input_pipeline_interface.get_process_loading_real_data = checked_loading
# tunix's default preservation policy is LatestN(3); it deleted the PostTraining9.8k run's update-103/206/309
# checkpoints. The trainer keeps every checkpoint; the controller supervisor deletes only what the user's retention rule
# allows (recipe.json checkpoints.retention), after a newer checkpoint commits.
KEEP_CHECKPOINTS = 1_000_000
original_resolve = tunix_checkpoint_options.resolve_checkpointing_defaults


def keep_every_checkpoint(options=None):
  resolved = original_resolve(options)
  return dataclasses.replace(resolved, preservation_policy=ocp_v1.training.preservation_policies.LatestN(n=KEEP_CHECKPOINTS))


tunix_checkpoint_options.resolve_checkpointing_defaults = keep_every_checkpoint

original_get_optimizer = train_sft.optimizers.get_optimizer


def accumulated_optimizer(mt_config, learning_rate_schedule, model=None):
  base = original_get_optimizer(mt_config, learning_rate_schedule, model)
  clipped = optax.chain(optax.clip_by_global_norm(RECIPE['gradient_clipping_threshold']), base)
  return optax.MultiSteps(clipped, every_k_schedule=MPU, use_grad_mean=True)


train_sft.optimizers.get_optimizer = accumulated_optimizer
options = train_sft.metrics_logger.MetricsLoggerOptions
train_sft.metrics_logger.MetricsLoggerOptions = functools.partial(
    options, project_name=RECIPE['tracking']['wandb_project'], run_name=RECIPE['tracking']['wandb_run_name'])

# tunix does not restore the data iterator when MaxText's data hooks feed it: skip the microbatches a
# restored checkpoint already consumed (the trainer counts microbatches, so iter_steps == train_steps).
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
  # tunix loads the next batch before its max_steps check. With per_device_batch_size < 1 only some hosts read real
  # data; end the loop on every host at the same point so the final checkpoint barrier is reached together.
  if ctx.train_steps >= STOP_STEPS:
    print(f'SFT_DATA_END trainer_steps={ctx.train_steps}', flush=True)
    return None
  return original_load(self, ctx)


BaseDataHooks.load_next_train_batch = resumed_load

EXPECTED = dict(enable_data_shuffling=False, num_epoch=1, gradient_accumulation_steps=1,
                gradient_clipping_threshold=0.0, max_target_length=RECIPE['max_length'], enable_dropout=False,
                dropout_rate=0.0, steps=RECIPE['trainer_steps'], learning_rate_schedule_steps=UPDATES, packing=False,
                sft_train_on_completion_only=True, per_device_batch_size=LAYOUT['per_device_batch_size'],
                ici_fsdp_parallelism=LAYOUT['ici_fsdp_parallelism'], ici_tensor_parallelism=LAYOUT['ici_tensor_parallelism'],
                num_vocab_tiling=16, learning_rate=RECIPE['learning_rate'], warmup_steps_fraction=0.03,
                wsd_decay_steps_fraction=0.97, learning_rate_final_fraction=0.0, adam_b1=0.9, adam_b2=0.95, adam_eps=1e-8,
                adam_weight_decay=0.1, checkpoint_period=RECIPE['checkpoints']['every_updates'] * MPU, scan_layers=False)
original_setup = train_sft.setup_trainer_state


def checked_setup(mt_config, *args, **kwargs):
  for key, expected in EXPECTED.items():
    actual = getattr(mt_config, key)
    if not (math.isclose(actual, expected) if isinstance(expected, float) else actual == expected):
      raise ValueError(f'{key}={actual!r}, recipe {expected!r}')
  split = 'allow_split_physical_axes=true' in LAYOUT.get('extra_args', [])  # v6e-32: placement only
  assert bool(mt_config.allow_split_physical_axes) == split, (mt_config.allow_split_physical_axes, split)
  for key in ('dtype', 'weight_dtype', 'mu_dtype'):
    assert 'bfloat16' in str(getattr(mt_config, key)).lower(), (key, getattr(mt_config, key))  # str(DType.BFLOAT16) is upper case
  # Linear warmup then linear decay to 0: MaxText's WSD schedule with a 3% warmup and a 97% linear decay.
  assert str(mt_config.lr_schedule_type).lower().endswith('wsd'), mt_config.lr_schedule_type
  assert str(mt_config.wsd_decay_style).lower().endswith('linear'), mt_config.wsd_decay_style
  assert getattr(mt_config, 'max_seq_token_per_tpu', None) is None
  assert mt_config.model_name == 'gemma4-26b', mt_config.model_name
  assert jax.default_backend() == 'tpu' and jax.device_count() == LAYOUT['devices']
  assert jax.process_count() == LAYOUT['processes']
  assert int(mt_config.per_device_batch_size * jax.device_count()) == RECIPE['microbatch_rows']
  # MaxText's loss_fn trains on exactly these rows (filler rows follow when per_device_batch_size < 1).
  assert mt_config.micro_batch_size_to_train_on == RECIPE['microbatch_rows'], mt_config.micro_batch_size_to_train_on
  values = mt_config.model_dump() if hasattr(mt_config, 'model_dump') else dict(mt_config.get_keys())
  (RUN / f'resolved-config-worker-{WORKER}.json').write_text(json.dumps(values, default=str, indent=1) + '\n')
  if os.environ.get('WANDB_MODE') != 'offline':
    raise RuntimeError('W&B runs offline on the hosts; the controller supervisor syncs it')
  trainer, mesh = original_setup(mt_config, *args, **kwargs)
  policy = trainer.checkpoint_manager._options.preservation_policy  # pylint: disable=protected-access
  if getattr(policy, 'n', None) != KEEP_CHECKPOINTS:
    raise RuntimeError(f'checkpoint preservation policy {policy!r} would delete checkpoints')
  if trainer.train_steps % MPU:
    raise RuntimeError('Restored mid-update; checkpoints are at update boundaries only')
  restored = trainer.train_steps // MPU
  record = dict(run_id=os.environ.get('SFT_RUN_ID'), worker=WORKER, restored_microbatches=trainer.train_steps,
                restored_optimizer_step=restored, recipe_hash=RECIPE_HASH, at=time.time())
  tmp = RUN / f'restore-worker-{WORKER}.tmp'
  tmp.write_text(json.dumps(record))
  tmp.replace(RUN / f'restore-worker-{WORKER}.json')
  # The restored optimizer step is checkpointed progress: the tracked status reports it, so an attempt that restores
  # the final checkpoint (nothing left to train) completes instead of looking like a run with no progress.
  print(f'SFT_SETUP_COMPLETE restored_microbatches={trainer.train_steps} restored optimizer_step={restored} '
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
    record = dict(phase='TRAINING', optimizer_step=microbatches // MPU, microbatches=microbatches,
                  total_optimizer_steps=UPDATES, loss=loss, observed_at=time.time())
    tmp = RUN / f'progress-worker-{WORKER}.tmp'
    tmp.write_text(json.dumps(record))
    tmp.replace(RUN / f'progress-worker-{WORKER}.json')
    print(f"optimizer_step={record['optimizer_step']} loss={loss}", flush=True)
  return result


BaseTrainingHooks.on_train_step_end = progress

if __name__ == '__main__':
  app.run(train_sft.main)
