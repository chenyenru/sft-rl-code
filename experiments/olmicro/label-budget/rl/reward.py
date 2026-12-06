"""MaxText reward (config `reward_functions_path`, `reward_functions: "shared_format_math"`) for the OLMicro RL arms.

The E4B RL arm's reward (experiments/gemma4-e4b/openr1-sftrl/rl/reward.py): 0.8 * correct + 0.2 * format valid,
scored independently by shared_format.grade_math in CPU-only spawned workers with a batch deadline, here with OLMicro's
end-of-sequence text (<|endoftext|>), which ends a finished completion as tunix decodes it (special tokens kept). A
truncated completion has no EOS, so it is format-invalid; its answer still counts if correct (as in the E4B arm).
"""
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get('OLMICRO_PROMPTS_DIR') or str(Path(__file__).resolve().parents[4] / 'data' / 'prompts'))
import shared_format  # noqa: E402  pylint: disable=wrong-import-position

EOS = shared_format.OLMICRO.eos
WORKERS = 32
SECONDS_PER_ITEM = 15.0
_POOL = None
LAST_GRADES = []


def _pool():
  global _POOL
  if _POOL is None:
    saved = {k: os.environ.get(k) for k in ('JAX_PLATFORMS', 'TPU_VISIBLE_DEVICES')}
    os.environ.update(JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')   # spawned children must not grab the TPU
    try:
      _POOL = concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context('spawn'),
                                                     initializer=shared_format.init_grading_worker)
    finally:
      for k, v in saved.items():
        if v is None:
          os.environ.pop(k, None)
        else:
          os.environ[k] = v
  return _POOL


def _reset_pool():
  global _POOL
  if _POOL is not None:
    for p in list(getattr(_POOL, '_processes', {}).values()):
      p.kill()
    _POOL.shutdown(wait=False, cancel_futures=True)
  _POOL = None


def grade_all(completions, answers):
  pool = _pool()
  futures = [pool.submit(shared_format.grade_math, c, a, EOS) for c, a in zip(completions, answers)]
  deadline = time.monotonic() + SECONDS_PER_ITEM * (len(futures) / WORKERS + 1)
  grades, stuck = [], False
  for f in futures:
    try:
      grades.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
    except concurrent.futures.TimeoutError:
      stuck = True
      grades.append(dict(reward=0.0, correct=None, valid=None, reason='timeout', predicted=None))
    except Exception as e:  # pylint: disable=broad-except
      grades.append(dict(reward=0.0, correct=None, valid=None, reason=f'grader error: {type(e).__name__}: {e}'[:300],
                         predicted=None))
  if stuck:
    _reset_pool()
  return grades


def shared_format_math(prompts, completions, answer, **kwargs):
  """0.8 * correct + 0.2 * format valid, per completion."""
  del prompts, kwargs
  golds = [json.loads(a) if isinstance(a, str) else list(a) for a in answer]
  grades = grade_all(list(completions), golds)
  LAST_GRADES[:] = grades
  return [float(g['reward']) for g in grades]
