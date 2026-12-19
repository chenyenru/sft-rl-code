"""Qwen3.5-0.8B SFT worker (TRACK-T.md, "SFT"): the E4B / OLMicro SFT worker (experiments/gemma4-e4b/openr1-sftrl/sft/
worker/run_sft.py with batch_checks.py, staged next to this file) run unchanged, with two changes:

  - the first-update batch check for Qwen's chat layout: the prompt itself holds <|im_end|> (one per earlier turn), so
    run_sft's "inputs hold exactly one <eos>" rule cannot hold. Kept: the last target the loss counts is <|im_end|>
    (248046), counted exactly once. Added: the loss covers at least one token before the <|im_end|>, and every real
    row (inputs_segmentation > 0 anywhere) has trained targets, so a batch with no supervised token fails (Codex
    c20261218-120441).
  - the completion text of a training row is the assistant message as written (sft_data_q35.py writes the target
    pre-rendered): MaxText's _get_completion_in_chat_template decodes the tail of a joint tokenization, which shifts a
    token when the prompt/target boundary merges; with the passthrough template the assistant content is exactly the
    completion the template would render.
  - one measurement line per optimizer update: the update's wall time and every chip's peak HBM since the process
    started (Q35_SFT update=N update_s=... peak_hbm_max=...GiB limit=...GiB).
run_sft.py does all its setup at import (patches, recipe and config checks; SFT_* environment, see its docstring) and
leaves app.run to its __main__ block, which is run here instead.
  python sft_q35.py MAXTEXT_SFT_YML key=value ...     (the same argv as run_sft.py)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sft  # noqa: E402  (patches tunix/MaxText and checks the recipe at import)
import batch_checks  # noqa: E402
import jax  # noqa: E402
from absl import app  # noqa: E402

EOT_ID = 248046


def check_qwen_batch(batch):
  """Raises ValueError naming the first bad rows; returns the number of non-padding rows checked."""
  inputs, targets, weight, segs = (batch_checks.host_rows(batch[k]) for k in
                                    ('inputs', 'targets', 'targets_segmentation', 'inputs_segmentation'))
  assert inputs.shape == targets.shape == weight.shape == segs.shape, (inputs.shape, targets.shape, weight.shape, segs.shape)
  checked, bad = 0, []
  for i in range(inputs.shape[0]):
    w = weight[i] > 0
    if not (segs[i] > 0).any():
      continue   # a padding row (a host past the end of its data)
    if not w.any():
      bad.append(f'row {i}: real inputs but no trained target')
      continue
    checked += 1
    trained = targets[i][w]
    why = []
    if trained[-1] != EOT_ID:
      why.append(f'last trained target {int(trained[-1])}, not <|im_end|>')
    if int((trained == EOT_ID).sum()) != 1:
      why.append(f'<|im_end|> trained {int((trained == EOT_ID).sum())} times')
    if trained.size < 2:
      why.append('nothing trained before <|im_end|>')
    if why:
      bad.append(f'row {i}: ' + '; '.join(why))
  if bad:
    raise ValueError(f'{len(bad)} of {checked} SFT rows break the Qwen target layout: ' + ' | '.join(bad[:4]))
  return checked


from maxtext.input_pipeline import input_pipeline_utils  # noqa: E402


def completion_as_written(tokenizer_model, round_msgs):
  del tokenizer_model
  if round_msgs[-1]['role'] != 'assistant':
    raise ValueError('the last message of a round is not the assistant turn')
  return round_msgs[-1]['content']


input_pipeline_utils._get_completion_in_chat_template = completion_as_written  # pylint: disable=protected-access
run_sft.check_sft_batch = check_qwen_batch   # resumed_load looks the name up in run_sft's globals at call time
_progress = run_sft.BaseTrainingHooks.on_train_step_end
_last = {'t': None, 'update': None}


def measured(self, ctx, train_step, train_loss, step_time=0.0):
  result = _progress(self, ctx, train_step, train_loss, step_time)
  update = int(ctx.train_steps) // run_sft.MPU
  if int(ctx.train_steps) % run_sft.MPU == 0 and update != _last['update']:
    _last['update'] = update
    now = time.time()
    try:
      stats = [d.memory_stats() or {} for d in jax.local_devices()]
      peak = max(s.get('peak_bytes_in_use', 0) for s in stats) / 2**30
      limit = min(s.get('bytes_limit', 0) for s in stats) / 2**30
      hbm = f'peak_hbm_max={peak:.2f}GiB limit={limit:.2f}GiB'
    except Exception as e:  # pylint: disable=broad-except
      hbm = f'peak_hbm unavailable {e!r}'[:120]
    took = f'{now - _last["t"]:.1f}s' if _last['t'] is not None else 'first'
    _last['t'] = now
    print(f'Q35_SFT update={update} update_s={took} loss={float(np.asarray(train_loss)):.4f} {hbm}', flush=True)
  return result


run_sft.BaseTrainingHooks.on_train_step_end = measured

if __name__ == '__main__':
  if os.environ.get('SFT_MODEL_NAME') != 'qwen3.5-0.8b':
    raise SystemExit('SFT_MODEL_NAME must be qwen3.5-0.8b')
  app.run(run_sft.train_sft.main)
