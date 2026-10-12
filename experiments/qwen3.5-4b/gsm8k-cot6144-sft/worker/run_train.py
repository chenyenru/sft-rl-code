"""Qwen3.5-4B-Base GSM8K synthetic-CoT SFT: MaxText train_sft with the Gemma 4 cot6144 recipe (mirror).

Semantics carried over from the Gemma run's run_train.py (europe-v6e16-production): Optax MultiSteps
accumulation of two 16-row microbatches with the gradient mean, global-norm clipping inside it, full
shuffle buffer, data-position skip on resume. Memory-only Gemma patches (native-accumulator removal,
model-buffer donation) are not needed: the trainer counts microbatches, so tunix never accumulates.
Every config value is checked against recipe.json before training; budget hooks are installed last.
"""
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
sys.path.insert(0, str(ROOT))
import site_config  # noqa: E402
RECIPE = site_config.load(ROOT.parent / 'recipe.json')  # env SFT_SITE selects the placement site
RECIPE_HASH = hashlib.sha256((ROOT.parent / 'recipe.json').read_bytes()).hexdigest()
DATA = Path(os.environ['SFT_DATA'])
RUN = Path(os.environ['SFT_RUN_DIR'])
WORKER = int(os.environ['SFT_WORKER'])
assert hashlib.sha256(DATA.read_bytes()).hexdigest() == RECIPE['train_jsonl_sha256'], 'training data hash mismatch'
TEMPLATE = ROOT / 'chat-template.jinja'
assert TEMPLATE.is_file()  # MaxText silently falls back to the tokenizer's template when the path is missing
MPU = RECIPE['microbatches_per_update']
LAYOUT = RECIPE['layouts'][os.environ['SFT_ACCELERATOR']]  # set by the launcher from the claimed slice
UPDATES = RECIPE['optimizer_updates']

from absl import app  # noqa: E402
import datasets  # noqa: E402
import jax  # noqa: E402
from maxtext.trainers.post_train.hooks import BaseDataHooks, BaseTrainingHooks  # noqa: E402
from maxtext.trainers.post_train.sft import train_sft  # noqa: E402
import budget_metrics  # noqa: E402
import maxtext_sft_budget  # noqa: E402
import token_stats  # noqa: E402

original_get_optimizer = train_sft.optimizers.get_optimizer


def accumulated_optimizer(mt_config, learning_rate_schedule, model=None):
  base = original_get_optimizer(mt_config, learning_rate_schedule, model)
  clipped = optax.chain(optax.clip_by_global_norm(RECIPE['gradient_clipping_threshold']), base)
  return optax.MultiSteps(clipped, every_k_schedule=MPU, use_grad_mean=True)


train_sft.optimizers.get_optimizer = accumulated_optimizer

original_shuffle = datasets.IterableDataset.shuffle


def full_shuffle(self, seed=None, generator=None, buffer_size=1000):
  del buffer_size
  return original_shuffle(self, seed=seed, generator=generator, buffer_size=RECIPE['shuffle_buffer_rows'])


datasets.IterableDataset.shuffle = full_shuffle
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
  # tunix loads the next batch before its max_steps check. With per_device_batch_size < 1 only some hosts read
  # real data: after the last step they hit StopIteration while the filler hosts load one more batch (device
  # work the others never issue), and the final checkpoint barrier then aborted the slice
  # (SLICE_FAILURE_SW_INJECT_ERROR, twice on 2026-10-12). End the loop on every host at the same point instead.
  if ctx.train_steps >= RECIPE['trainer_steps']:
    print(f'SFT_DATA_END trainer_steps={ctx.train_steps}', flush=True)
    return None
  return original_load(self, ctx)


BaseDataHooks.load_next_train_batch = resumed_load

EXPECTED = dict(enable_data_shuffling=True, data_shuffle_seed=42, num_epoch=1, gradient_accumulation_steps=1,
                gradient_clipping_threshold=0.0, max_target_length=RECIPE['max_length'], enable_dropout=False,
                dropout_rate=0.0, steps=RECIPE['trainer_steps'], learning_rate_schedule_steps=UPDATES, packing=False,
                sft_train_on_completion_only=True, per_device_batch_size=LAYOUT['per_device_batch_size'],
                ici_fsdp_parallelism=LAYOUT['ici_fsdp_parallelism'], ici_tensor_parallelism=LAYOUT['ici_tensor_parallelism'], num_vocab_tiling=16, learning_rate=RECIPE['learning_rate'],
                warmup_steps_fraction=0.05, learning_rate_final_fraction=0.1, adam_b1=0.9, adam_b2=0.95, adam_eps=1e-8,
                adam_weight_decay=0.1)
original_setup = train_sft.setup_trainer_state


def checked_setup(mt_config, *args, **kwargs):
  for key, expected in EXPECTED.items():
    actual = getattr(mt_config, key)
    if not (math.isclose(actual, expected) if isinstance(expected, float) else actual == expected):
      raise ValueError(f'{key}={actual!r}, recipe {expected!r}')
  for key in ('dtype', 'weight_dtype', 'mu_dtype'):
    assert 'bfloat16' in str(getattr(mt_config, key)).lower(), (key, getattr(mt_config, key))  # str(DType.BFLOAT16) is upper case
  assert str(getattr(mt_config, 'lr_schedule_type', 'cosine')).lower().endswith('cosine')
  assert getattr(mt_config, 'max_seq_token_per_tpu', None) is None
  assert jax.default_backend() == 'tpu' and jax.device_count() == LAYOUT['devices']
  assert jax.process_count() == LAYOUT['processes']
  assert int(mt_config.per_device_batch_size * jax.device_count()) == RECIPE['microbatch_rows']
  # token_stats and the budget count only these rows, as MaxText's loss_fn does (filler rows follow when pdbs < 1).
  assert mt_config.micro_batch_size_to_train_on == RECIPE['microbatch_rows'], mt_config.micro_batch_size_to_train_on
  values = mt_config.model_dump() if hasattr(mt_config, 'model_dump') else dict(mt_config.get_keys())
  (RUN / f'resolved-config-worker-{WORKER}.json').write_text(json.dumps(values, default=str, indent=1) + '\n')
  if os.environ.get('WANDB_MODE') != 'offline':
    raise RuntimeError('W&B runs offline on the hosts; the controller supervisor syncs it')
  trainer, mesh = original_setup(mt_config, *args, **kwargs)
  if trainer.train_steps % MPU:
    raise RuntimeError('Restored mid-update; checkpoints are at update boundaries only')
  # The restored optimizer step is checkpointed progress: the tracked status reports it, so an attempt that restores
  # the final checkpoint (nothing left to train) completes at 233 instead of looking like a run with no progress.
  print(f'SFT_SETUP_COMPLETE restored_microbatches={trainer.train_steps} restored optimizer_step={trainer.train_steps // MPU} '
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

# Compute budget (gsm8k-budget-metrics-20261012), installed after every other patch: one record per optimizer
# update (two microbatches), tokens from MaxText's segmentation masks, FLOPs 6N per token with N = 4.21e9.
_budget = budget_metrics.StepBudget(
    run_id=os.environ.get('SFT_RUN_ID', 'unknown'), arm='sft', accelerator=LAYOUT['accelerator'],
    chips=LAYOUT['devices'], n_active=RECIPE['budget']['n_active'], output_dir=RUN, total_steps=UPDATES,
    state_path=RUN / f'budget-cumulative-worker-{WORKER}.json')
_budget.cumulative['run_id'] = os.environ.get('SFT_RUN_ID', 'unknown')
_budget.start_attempt()
# Token distribution per update (user 2026-10-12): installed before the budget wrapper so its extra forward pass
# is timed as the budget 'scoring' phase inside the step.
_uploader = token_stats.install(
    train_sft.MaxTextPeftTrainer, output_dir=RUN, num_tiles=16, microbatches_per_update=MPU, budget=_budget,
    n_active=RECIPE['budget']['n_active'], bucket=RECIPE['output']['bucket'],
    bucket_prefix=RECIPE['output']['base_output_directory'].removeprefix(f"gs://{RECIPE['output']['bucket']}/") + '/'
                  + RECIPE['output']['run_name'] + '/token-distribution', train_rows=RECIPE['microbatch_rows'])
maxtext_sft_budget.install(train_sft.MaxTextPeftTrainer, _budget, microbatches_per_update=MPU,
                           train_rows=RECIPE['microbatch_rows'])
original_train_model = train_sft.train_model


def train_and_drain(mt_config, trainer, mesh):
  result = original_train_model(mt_config, trainer, mesh)
  if _uploader:
    _uploader.drain()
    print('TOKEN_STATS_UPLOADS_DRAINED', flush=True)
  return result


train_sft.train_model = train_and_drain

if __name__ == '__main__':
  app.run(train_sft.main)
