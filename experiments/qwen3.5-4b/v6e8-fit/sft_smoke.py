"""Qwen3.5-4B v6e-8 fit smoke, SFT phase: the E4B SFT worker (experiments/gemma4-e4b/openr1-sftrl/sft/worker/run_sft.py,
staged next to this file with batch_checks.py) run unchanged, plus one measurement per optimizer update: every chip's
peak HBM since the process started and the update's wall time (QWEN_SMOKE sft ...), printed after run_sft's own
progress line. run_sft.py does all its setup at import (patches, recipe and config checks; SFT_* environment, see its
docstring) and leaves app.run to its __main__ block, which is run here instead.
  python sft_smoke.py MAXTEXT_SFT_YML key=value ...     (the same argv as run_sft.py)
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sft  # noqa: E402  (patches tunix/MaxText and checks the recipe at import)
import jax  # noqa: E402
from absl import app  # noqa: E402

_progress = run_sft.BaseTrainingHooks.on_train_step_end
_last = {'t': None}


def measured(self, ctx, train_step, train_loss, step_time=0.0):
  result = _progress(self, ctx, train_step, train_loss, step_time)
  update = int(ctx.train_steps) // run_sft.MPU
  # once per update: tunix can call the hook again for the same step when it flushes buffered metrics at close
  if int(ctx.train_steps) % run_sft.MPU == 0 and update != _last.get('update'):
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
    print(f'QWEN_SMOKE sft update={update} update_s={took} {hbm}', flush=True)
  return result


run_sft.BaseTrainingHooks.on_train_step_end = measured

if __name__ == '__main__':
  if os.environ.get('SFT_MODEL_NAME') != 'qwen3.5-4b':
    raise SystemExit('SFT_MODEL_NAME must be qwen3.5-4b')
  app.run(run_sft.train_sft.main)
