"""MaxText reward for the OLMicro full-science RL-Zero arm, open and multiple-choice questions (recipe from
science_recipe.py science-full: `reward_functions_path` reward_science_full.py, `reward_functions:
"shared_format_science_full"`; user 2026-12-06 "also do full science sft and rl-zero").

reward_science.py with science_full_grade.grade_science_full in place of the open-only grader: 0.8 * correct (the
rules that selected the full-science SFT data, verify_rules_full.py) + 0.2 * format valid, scored independently in
CPU-only spawned workers with a batch deadline. reward.py, reward_science.py and their recipes are not touched; this file
is staged and selected only by `remote.sh rl ... science-full` (rl_driver.py --task science-full).

MaxText loads this file by path (not on sys.path), so the per-item grader lives in science_full_grade.py, a module the
spawned workers import by name from this directory (entry.py also puts it on sys.path).
"""
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import science_full_grade  # noqa: E402  pylint: disable=wrong-import-position

EOS = science_full_grade.shared_format.OLMICRO.eos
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
                                                     initializer=science_full_grade.init_worker)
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
  futures = [pool.submit(science_full_grade.grade_science_full, c, a, EOS) for c, a in zip(completions, answers)]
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


def shared_format_science_full(prompts, completions, answer, **kwargs):
  """0.8 * correct + 0.2 * format valid, per completion."""
  del prompts, kwargs
  golds = [json.loads(a) if isinstance(a, str) else list(a) for a in answer]
  grades = grade_all(list(completions), golds)
  LAST_GRADES[:] = grades
  return [float(g['reward']) for g in grades]
