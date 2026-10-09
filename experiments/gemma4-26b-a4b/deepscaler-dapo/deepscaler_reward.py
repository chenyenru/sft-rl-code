"""DeepScaleR correctness reward for MaxText (reward_functions_path).

`deepscaler_correct` returns +1 for a correct completion and -1 otherwise
(DAPO's rule reward). Grading is the vendored DeepScaleR grader: the last
\\boxed{} of the text after </think> if present, accepted when
grade_answer_mathd or grade_answer_sympy matches any ground truth.

Each completion is graded in a CPU-only worker process with a 10 s limit
(sympy can hang); a timeout counts as incorrect. DAPOLearner takes process 0's
rewards on every host, so a timeout that differs between hosts cannot make
hosts select different groups. Overlong shaping is added by the learner from
token counts, not here.
"""
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

CORRECT = 1.0
INCORRECT = -1.0
TIMEOUT_SECONDS = 10.0
THINK_END = "</think>"
_WORKERS = 32
_POOL = None
LAST_GRADES = []  # per completion, for audit logging by the caller


def _init_worker():
  os.environ.update(JAX_PLATFORMS="cpu", TPU_VISIBLE_DEVICES="")
  sys.path.insert(0, str(Path(__file__).parent))
  import deepscaler_grader  # pylint: disable=import-outside-toplevel,unused-import


class _Timeout(Exception):
  pass


def _alarm(signum, frame):
  raise _Timeout()


def _grade(text, answers):
  """Grades one completion in a worker, with a per-item SIGALRM limit."""
  import signal  # pylint: disable=import-outside-toplevel

  signal.signal(signal.SIGALRM, _alarm)
  signal.setitimer(signal.ITIMER_REAL, TIMEOUT_SECONDS)
  try:
    return _grade_unlimited(text, answers)
  except _Timeout:
    return dict(predicted=None, correct=False, extraction_failure=False, timeout=True)
  finally:
    signal.setitimer(signal.ITIMER_REAL, 0)


def _grade_unlimited(text, answers):
  import deepscaler_grader as g  # pylint: disable=import-outside-toplevel

  solution = text.split(THINK_END, 1)[1] if THINK_END in text else text
  pred = g.extract_answer(solution)
  if pred is None:
    return dict(predicted=None, correct=False, extraction_failure=True)
  truths = []
  for t in answers:
    t = str(t)
    if "\\boxed" in t:
      e = g.extract_answer(t)
      if e is not None:
        truths.append(e)
    else:
      truths.append(t)
  ok = any(g.grade_answer_mathd(pred, t) or g.grade_answer_sympy(pred, t) for t in truths)
  return dict(predicted=pred, correct=bool(ok), extraction_failure=False)


def _pool():
  global _POOL
  if _POOL is None:
    # spawn re-imports __main__ in each child; hide accelerators while the pool starts.
    saved = {k: os.environ.get(k) for k in ("JAX_PLATFORMS", "TPU_VISIBLE_DEVICES")}
    os.environ.update(JAX_PLATFORMS="cpu", TPU_VISIBLE_DEVICES="")
    try:
      _POOL = concurrent.futures.ProcessPoolExecutor(
          max_workers=_WORKERS,
          mp_context=multiprocessing.get_context("spawn"),
          initializer=_init_worker,
      )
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
  """Grades every completion; a completion still running at its deadline is a timeout."""
  pool = _pool()
  futures = [pool.submit(_grade, c, a) for c, a in zip(completions, answers)]
  # Safety net for workers stuck in native code that ignores SIGALRM: every
  # item may use its full limit once per worker slot; items past it time out.
  deadline = time.monotonic() + TIMEOUT_SECONDS * (len(futures) / _WORKERS + 1)
  grades, stuck = [], False
  for f in futures:
    try:
      grades.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
    except concurrent.futures.TimeoutError:
      stuck = True
      grades.append(dict(predicted=None, correct=False, extraction_failure=False, timeout=True))
  if stuck:
    _reset_pool()
  return grades


def deepscaler_correct(prompts, completions, answer, **kwargs):
  """+1 if the completion's final \\boxed{} answer is correct, else -1."""
  del prompts, kwargs
  truths = [json.loads(a) if isinstance(a, str) else list(a) for a in answer]
  grades = grade_all(list(completions), truths)
  LAST_GRADES[:] = grades
  return [CORRECT if g["correct"] else INCORRECT for g in grades]
