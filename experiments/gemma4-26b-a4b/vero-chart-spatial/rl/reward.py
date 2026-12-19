"""MaxText reward (config `reward_functions_path`, `reward_functions: "shared_format_vero"`) for RL on Vero prompts.

Reward = 0.8 * correct + 0.2 * format valid (vero_grading.grade): 1.0 correct in format, 0.8 correct out of format,
0.2 wrong in format, 0 otherwise. The E4B reward's process pool (experiments/gemma4-e4b/openr1-sftrl/rl/reward.py):
grading runs in CPU-only spawned workers because Math-Verify's time limits are signal-based; a completion still
unfinished at the batch deadline scores 0 and the pool is replaced.
"""
import concurrent.futures
import concurrent.futures.process
import multiprocessing
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), os.environ.get('VERO_PROMPTS_DIR') or str(HERE.parents[3] / 'data' / 'prompts'),
           os.environ.get('VERO_REWARD_DIR') or str(Path.home() / 'jobman-controller/experiments/'
                                                    'qwen38-27b-vero-sft-traces-20261024/code')):
  if _p not in sys.path:
    sys.path.insert(0, _p)   # spawn copies sys.path: workers find vero_grading, shared_format and vero_reward
import vero_grading  # noqa: E402  pylint: disable=wrong-import-position

WORKERS = 32
SECONDS_PER_ITEM = 15.0   # Vero limits parsing and verification to 3 s each; this is the outer safety net
_POOL = None
LAST_GRADES = []          # per completion, for audit logging by the caller


def _pool():
  global _POOL
  if _POOL is None:
    saved = {k: os.environ.get(k) for k in ('JAX_PLATFORMS', 'TPU_VISIBLE_DEVICES')}
    os.environ.update(JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')  # spawned children must not grab the TPU
    try:
      _POOL = concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context('spawn'),
                                                     initializer=vero_grading.init_worker)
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


def _failed(reason, completion):
  """The grade when the answer could not be graded: correctness unknown (scored as wrong), format still scored.

  The format check is pure text (shared_format.parse) and runs here, so a grader failure does not also take away the
  format part of the reward.
  """
  valid = vero_grading.shared_format.parse(completion, 'boxed').valid
  return dict(reward=vero_grading.shared_format.FORMAT_WEIGHT * valid, correct=None, valid=valid, reason=reason,
              predicted=None, accuracy=None, reward_type=None)


def grade_all(completions, answers):
  """vero_grading.grade for every completion; one still running at the batch deadline is scored as ungraded."""
  completions, answers = list(completions), list(answers)
  if len(completions) != len(answers):
    raise ValueError(f'{len(completions)} completions for {len(answers)} answers')
  futures = None
  for _ in range(2):   # a worker that died earlier breaks the pool at submission: replace it once and submit again
    pool = _pool()
    try:
      futures = [pool.submit(vero_grading.grade, c, a) for c, a in zip(completions, answers)]
      break
    except concurrent.futures.process.BrokenProcessPool:
      _reset_pool()
  if futures is None:   # the fresh pool broke too: nothing was graded, the format part is still scored
    grades = [_failed('worker pool could not start', c) for c in completions]
    print(f'VERO_RL_REWARD ungraded={len(grades)} of {len(grades)} first={grades[0]["reason"]!r}', flush=True)
    return grades
  deadline = time.monotonic() + SECONDS_PER_ITEM * (len(futures) / WORKERS + 1)
  grades, replace = [], False
  for f, completion in zip(futures, completions, strict=True):
    try:
      grades.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
    except concurrent.futures.TimeoutError:
      replace = True
      grades.append(_failed('timeout', completion))
    except concurrent.futures.process.BrokenProcessPool as e:   # a worker died: this pool can take no more work
      replace = True
      grades.append(_failed(f'worker died: {e}'[:300], completion))
    except Exception as e:  # pylint: disable=broad-except
      grades.append(_failed(f'grader error: {type(e).__name__}: {e}'[:300], completion))
  if replace:
    _reset_pool()
  ungraded = [g['reason'] for g in grades if g['correct'] is None]
  if ungraded:   # visible in the run log: these rows trained as "wrong"
    print(f'VERO_RL_REWARD ungraded={len(ungraded)} of {len(grades)} first={ungraded[0][:120]!r}', flush=True)
  return grades


def shared_format_vero(prompts, completions, answer, **kwargs):
  """0.8 * correct + 0.2 * format valid, per completion."""
  del prompts, kwargs
  grades = grade_all([str(c) for c in completions], [str(a) for a in answer])
  LAST_GRADES[:] = grades
  return [float(g['reward']) for g in grades]
