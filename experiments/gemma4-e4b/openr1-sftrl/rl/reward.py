"""MaxText reward (config `reward_functions_path`, `reward_functions: "shared_format_math"`) for the OpenR1-Math RL arm.

Reward = 0.8 * correct + 0.2 * format valid, scored independently (shared_format.grade_math, SHARED_FORMAT.md):
1.0 correct in format, 0.8 correct out of format, 0.2 wrong in format, 0 otherwise. Grading runs in CPU-only spawned worker processes, because Math-Verify's time limits
are signal-based and sympy can hang. A completion still unfinished at the batch deadline scores 0, and the pool is
replaced. MaxText loads this file under a synthetic module name that spawned workers cannot import, so everything
the workers run (initializer and grade_math) lives in shared_format; spawn copies sys.path, so they find data/prompts.
"""
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

PROMPTS = str(Path(__file__).resolve().parents[4] / "data" / "prompts")
sys.path.insert(0, PROMPTS)
import shared_format  # noqa: E402  pylint: disable=wrong-import-position

WORKERS = 32
SECONDS_PER_ITEM = 15.0   # Math-Verify limits parsing and verification to 5 s each; this is the outer safety net
_POOL = None
LAST_GRADES = []          # per completion, for audit logging by the caller


def _pool():
  global _POOL
  if _POOL is None:
    saved = {k: os.environ.get(k) for k in ("JAX_PLATFORMS", "TPU_VISIBLE_DEVICES")}
    os.environ.update(JAX_PLATFORMS="cpu", TPU_VISIBLE_DEVICES="")  # spawned children must not grab the TPU
    try:
      _POOL = concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"),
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
    for p in list(getattr(_POOL, "_processes", {}).values()):
      p.kill()
    _POOL.shutdown(wait=False, cancel_futures=True)
  _POOL = None


def grade_all(completions, answers):
  """shared_format.grade_math for every completion; one still running at the batch deadline scores 0."""
  pool = _pool()
  futures = [pool.submit(shared_format.grade_math, c, a) for c, a in zip(completions, answers)]
  deadline = time.monotonic() + SECONDS_PER_ITEM * (len(futures) / WORKERS + 1)
  grades, stuck = [], False
  for f in futures:
    try:
      grades.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
    except concurrent.futures.TimeoutError:
      stuck = True
      grades.append(dict(reward=0.0, correct=None, valid=None, reason="timeout", predicted=None))
    except Exception as e:  # pylint: disable=broad-except
      grades.append(dict(reward=0.0, correct=None, valid=None, reason=f"grader error: {type(e).__name__}: {e}"[:300], predicted=None))
  if stuck:
    _reset_pool()
  return grades


def shared_format_math(prompts, completions, answer, **kwargs):
  """0.8 * correct + 0.2 * format valid, per completion."""
  del prompts, kwargs
  golds = [json.loads(a) if isinstance(a, str) else list(a) for a in answer]
  grades = grade_all(list(completions), golds)
  LAST_GRADES[:] = grades
  return [float(g["reward"]) for g in grades]
