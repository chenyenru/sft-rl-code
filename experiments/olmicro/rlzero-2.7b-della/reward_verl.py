"""verl reward for the OLMicro RL-Zero on GPU: 0.8 * correct + 0.2 * format valid (DESIGN.md "Recipe").

This is the TPU reward (../label-budget/rl/reward.py) moved into verl. The grading is the same function,
shared_format.grade_math, with OLMicro's end-of-sequence text "<|endoftext|>".

What changes from verl's stock reward managers:
- They decode responses with skip_special_tokens=True. That drops <|endoftext|>, and then shared_format.parse would
  call every completion truncated, so the format reward would always be 0.
- This manager decodes the valid response ids with special tokens kept, as tunix does on TPU. A finished completion
  ends with <|endoftext|>; a truncated one has no EOS, so it is format-invalid, but a correct answer still counts.
- Math-Verify's time limits use signals, which only work in a process's main thread, while verl calls run_single from
  executor threads. Grading therefore runs in a spawned process pool, as on TPU:
  - At most WORKERS items are in flight; the time limit starts once an item has a worker.
  - A timeout kills the pool, as the TPU reward does, because the stuck process would otherwise keep a worker.
  - Items that were in flight on a killed or crashed pool are graded once more on a fresh pool.
  - Timeouts and grader errors score 0 and are counted in grader_failed, apart from wrong answers.
- It also checks the prompt verl actually built: the valid prompt ids must equal
  shared_format.prompt_ids(question), given extra_info.question (prepare_data.py writes it). The result goes to
  prompt_ok, and each check is appended to $RLGPU_PROMPT_CHECK_FILE when that is set (stage 0's tiny run).

Gold answers: prepare_data.py stores reward_model.ground_truth as a list of strings. A plain string is one answer and
is never parsed as JSON (the TPU's JSON-list encoding isn't used here; "[1, 2]" can be a real interval answer).

Configure verl (recipe.py does this) with:
  reward.reward_manager.source=importlib
  reward.reward_manager.name=OlmicroSharedRewardManager
  reward.reward_manager.module.path=<bundle>/reward_verl.py
"""
import asyncio
import concurrent.futures
import concurrent.futures.process
import json
import multiprocessing
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PROMPTS = os.environ.get('OLMICRO_PROMPTS_DIR') or str(_HERE / 'prompts')
if _PROMPTS not in sys.path:
  sys.path.insert(0, _PROMPTS)   # spawned graders inherit sys.path, so they import shared_format the same way
import shared_format  # noqa: E402  pylint: disable=wrong-import-position

EOS_TEXT = shared_format.OLMICRO.eos      # "<|endoftext|>"
EOS_ID = shared_format.OLMICRO.eos_id     # 100257
WORKERS = int(os.environ.get('RLGPU_REWARD_PROCS', '8'))
SECONDS_PER_ITEM = float(os.environ.get('RLGPU_REWARD_TIMEOUT', '30'))
_POOL = None
_SLOTS = {}   # event loop -> semaphore bounding in-flight items to WORKERS


def _pool():
  global _POOL
  if _POOL is None:
    _POOL = concurrent.futures.ProcessPoolExecutor(
        max_workers=WORKERS, mp_context=multiprocessing.get_context('spawn'),
        initializer=shared_format.init_grading_worker)
  return _POOL


def _kill_pool(pool):
  """Kill a pool's processes and forget it (TPU reward.py _reset_pool). Items in flight on it fail with
  BrokenProcessPool and are retried by grade()."""
  global _POOL
  if _POOL is pool:
    _POOL = None
  for p in list((getattr(pool, '_processes', None) or {}).values()):
    p.kill()
  pool.shutdown(wait=False, cancel_futures=True)


def _slots():
  loop = asyncio.get_running_loop()
  if loop not in _SLOTS:
    _SLOTS[loop] = asyncio.Semaphore(WORKERS)
  return _SLOTS[loop]


def _failed(reason):
  return dict(reward=0.0, correct=None, valid=None, reason=reason[:300], predicted=None, failed=True)


def response_text(tokenizer, valid_response_ids):
  """The completion as the TPU reward sees it: valid ids only (no padding), special tokens kept."""
  return tokenizer.decode([int(i) for i in valid_response_ids], skip_special_tokens=False)


async def grade(completion, answers):
  """shared_format.grade_math in the process pool, bounded by SECONDS_PER_ITEM once a worker is free."""
  async with _slots():
    for attempt in range(2):
      pool = _pool()
      try:
        fut = pool.submit(shared_format.grade_math, completion, list(answers), EOS_TEXT)
        return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=SECONDS_PER_ITEM)
      except asyncio.TimeoutError:
        _kill_pool(pool)
        return _failed('timeout')
      except concurrent.futures.process.BrokenProcessPool as e:
        _kill_pool(pool)
        if attempt:
          return _failed(f'grader error: {type(e).__name__}: {e}')
      except Exception as e:  # pylint: disable=broad-except
        return _failed(f'grader error: {type(e).__name__}: {e}')
  raise AssertionError('unreachable')


def gold_answers(ground_truth):
  """reward_model.ground_truth as a list of strings (a list, tuple or numpy array; a plain string is one answer)."""
  if isinstance(ground_truth, str):
    return [ground_truth]
  return [str(a) for a in list(ground_truth)]


def _summary(g):
  return {'score': float(g['reward']), 'acc': float(bool(g['correct'])), 'format_valid': float(bool(g['valid'])),
          'grader_failed': float(bool(g.get('failed'))), 'grade_reason': str(g['reason'])}


def check_prompt(tokenizer, question, valid_prompt_ids):
  """1.0 when verl's prompt ids equal shared_format's rendering of the question, 0.0 when not, None without one."""
  if not question:
    return None
  want = shared_format.prompt_ids(question, tokenizer, tokens=shared_format.OLMICRO)
  return float([int(i) for i in valid_prompt_ids] == list(want))


def _log_item(problem_id, ok, n_ids, info):
  """One JSON line per scored item in $RLGPU_PROMPT_CHECK_FILE (stage 0's tiny run reads it)."""
  path = os.environ.get('RLGPU_PROMPT_CHECK_FILE')
  if path:
    line = json.dumps(dict(problem_id=problem_id, ok=ok, prompt_tokens=n_ids, score=info['score'],
                           grader_failed=info['grader_failed'], reason=info['grade_reason'])) + '\n'
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
      os.write(fd, line.encode())
    finally:
      os.close(fd)


try:
  from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
except ImportError:   # local tests and stage 0's reward check run without verl
  RewardManagerBase = None

if RewardManagerBase is not None:

  class OlmicroSharedRewardManager(RewardManagerBase):
    """verl 0.10 reward-loop manager. Mirrors verl's NaiveRewardManager.run_single except for decoding, grading and
    the prompt check."""

    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
      super().__init__(config, tokenizer, compute_score)
      del reward_router_address, reward_model_tokenizer

    async def run_single(self, data):
      data = data[-1:]
      item = data[0]
      response_ids = item.batch['responses']
      response_length = response_ids.shape[-1]
      mask = item.batch['attention_mask']
      valid_len = int(mask[-response_length:].sum())
      text = await self.loop.run_in_executor(None, response_text, self.tokenizer, response_ids[:valid_len].tolist())
      g = await grade(text, gold_answers(item.non_tensor_batch['reward_model']['ground_truth']))
      info = _summary(g)
      extra = item.non_tensor_batch.get('extra_info', None) or {}
      ok, n_prompt = None, None
      if 'prompts' in item.batch.keys():
        prompt_ids = item.batch['prompts']
        n_prompt = int(mask[:prompt_ids.shape[-1]].sum())
        valid_prompt = prompt_ids[prompt_ids.shape[-1] - n_prompt:].tolist()
        ok = await self.loop.run_in_executor(None, check_prompt, self.tokenizer, extra.get('question'), valid_prompt)
        if ok is not None:
          info['prompt_ok'] = ok
      _log_item(extra.get('problem_id'), ok, n_prompt, info)
      return {'reward_score': info['score'], 'reward_extra_info': info}


CASES = [
    # (name, completion text before EOS, append EOS?, gold, expected reward)
    ('correct, finished', 'Add the numbers: 40 + 2 = 42.\n</think>\n<answer>\\boxed{42}</answer>', True, '42', 1.0),
    ('correct, truncated (no EOS)', 'Add the numbers: 40 + 2 = 42.\n</think>\n<answer>\\boxed{42}</answer>', False,
     '42', 0.8),
    ('wrong, finished', 'Add the numbers: 40 + 3 = 43.\n</think>\n<answer>\\boxed{43}</answer>', True, '42', 0.2),
    ('empty', '', False, '42', 0.0),
    ('correct, two boxes in the answer', 'So 42.\n</think>\n<answer>\\boxed{42} or \\boxed{41}</answer>', True,
     '42', 0.0),
    ('correct, second gold answer', 'So 7.\n</think>\n<answer>\\boxed{7}</answer>', True, ['42', '7'], 1.0),
]


def self_test(tokenizer):
  """Scores CASES through the same path as the manager (ids -> text -> grade). Returns (ok, rows)."""
  async def run():
    rows = []
    for name, text, eos, gold, want in CASES:
      ids = list(tokenizer.encode(text, add_special_tokens=False)) if text else []
      if eos:
        ids.append(EOS_ID)
      g = await grade(response_text(tokenizer, ids), gold_answers(gold))
      rows.append(dict(case=name, want=want, got=float(g['reward']), reason=g['reason'],
                       ok=abs(float(g['reward']) - want) < 1e-9))
    return rows
  rows = asyncio.run(run())
  return all(r['ok'] for r in rows), rows
