"""MaxText reward (config `reward_functions_path`, `reward_functions: "q35_reward"`) for the Qwen3.5-0.8B per-domain RL
arms (TRACK-T.md, "RL"): track D's graders.grade (data/graders.py), the same scoring as the stage-0 / arm evals, for
every domain: reward = 0.8 x correct + 0.2 x format_ok, 0 for an unfinished sample.

tunix hands the completion as decoded text with special tokens kept: a finished sample ends in <|im_end|> (the stop
token); the text before it goes to the grader with finish_reason 'stop'. Without it the sample was cut at the response
cap ('length'). Graded in CPU-only spawned workers (Math-Verify's signal timeouts need a main thread) with a batch
deadline, as the OLMicro reward (experiments/olmicro/label-budget/rl/reward.py) does; a stuck batch scores its
unfinished items 0 and the pool is replaced.
Env: Q35_MODE (thinking | nonthinking), Q35_DATA_DIR (track D's data/ folder, staged), SQALE_DB_ROOT (SQL domains).
"""
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time

EOT = '<|im_end|>'
WORKERS = 32
SECONDS_PER_ITEM = 15.0
_POOL = None
LAST_GRADES = []
# the graded function lives in an importable module (q35_grade.py, beside this file): spawned workers unpickle it by
# module name, and they start with this process's sys.path
for _p in (os.path.dirname(os.path.abspath(__file__)), os.environ.get('Q35_DATA_DIR', '')):
  if _p and _p not in sys.path:
    sys.path.insert(0, _p)
import q35_grade  # noqa: E402  pylint: disable=wrong-import-position


def _pool():
  global _POOL
  if _POOL is None:
    saved = {k: os.environ.get(k) for k in ('JAX_PLATFORMS', 'TPU_VISIBLE_DEVICES')}
    os.environ.update(JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')   # spawned children must not grab the TPU
    try:
      _POOL = concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context('spawn'),
                                                     initializer=q35_grade.init_worker)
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


def q35_reward(prompts, completions, answer, **kwargs):
  """0.8 x correct + 0.2 x format_ok per completion (graders.grade)."""
  del prompts, kwargs
  mode = os.environ['Q35_MODE']
  if mode not in ('thinking', 'nonthinking'):
    raise ValueError(f'Q35_MODE={mode!r}')
  thinking = mode == 'thinking'
  db_root = os.environ.get('SQALE_DB_ROOT')
  pool = _pool()
  futures = [pool.submit(q35_grade.grade_one, a if isinstance(a, str) else json.dumps(a), c, thinking, db_root)
             for c, a in zip(completions, answer)]
  deadline = time.monotonic() + SECONDS_PER_ITEM * (len(futures) / WORKERS + 1)
  grades, stuck = [], False
  for f in futures:
    try:
      grades.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
    except concurrent.futures.TimeoutError:
      stuck = True
      grades.append(dict(reward=0.0, correct=None, format_ok=None, finished=None, detail='timeout'))
    except FileNotFoundError:
      raise   # a missing SQL database is an infrastructure fault, not a model failure: stop the run
    except Exception as e:  # pylint: disable=broad-except
      grades.append(dict(reward=0.0, correct=None, format_ok=None, finished=None,
                         detail=f'grader error: {type(e).__name__}: {e}'[:200]))
  if stuck:
    _reset_pool()
  LAST_GRADES[:] = grades
  return [float(g['reward']) for g in grades]
