"""Local CPU tests for reward_verl.py, without verl or the real tokenizer. Run from the repo root:
  uv run --no-project --with 'math-verify[antlr4_9_3]==0.9.0' --with jinja2 --with pytest \
    python -I -m pytest -q experiments/olmicro/rlzero-2.7b-della/test_reward_verl.py
"""
import asyncio
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('OLMICRO_PROMPTS_DIR', str(HERE.parents[2] / 'data' / 'prompts'))
sys.path.insert(0, str(HERE))
import reward_verl  # noqa: E402  pylint: disable=wrong-import-position


class CharTokenizer:
  """One id per character; EOS_ID decodes to <|endoftext|> unless special tokens are skipped."""

  def encode(self, text, add_special_tokens=False):
    del add_special_tokens
    return [ord(c) + 1000 for c in text]

  def decode(self, ids, skip_special_tokens=False):
    out = []
    for i in ids:
      if i == reward_verl.EOS_ID:
        if not skip_special_tokens:
          out.append(reward_verl.EOS_TEXT)
      else:
        out.append(chr(i - 1000))
    return ''.join(out)


def test_self_test_cases():
  ok, rows = reward_verl.self_test(CharTokenizer())
  assert ok, rows


def test_skipping_special_tokens_would_lose_format_reward():
  tok = CharTokenizer()
  ids = tok.encode('2 + 2 = 4\n</think>\n<answer>\\boxed{4}</answer>') + [reward_verl.EOS_ID]
  kept = asyncio.run(reward_verl.grade(reward_verl.response_text(tok, ids), ['4']))
  skipped = asyncio.run(reward_verl.grade(tok.decode(ids, skip_special_tokens=True), ['4']))
  assert kept['reward'] == 1.0 and kept['valid']
  assert skipped['reward'] == 0.8 and not skipped['valid']   # what verl's stock managers would score


def test_gold_answers_and_summary():
  assert reward_verl.gold_answers('7') == ['7']
  assert reward_verl.gold_answers(['7', 7]) == ['7', '7']
  s = reward_verl._summary(dict(reward=0.8, correct=True, valid=False, reason='no <eos> at the end'))  # pylint: disable=protected-access
  assert s == {'score': 0.8, 'acc': 1.0, 'format_valid': 0.0, 'grader_failed': 0.0, 'grade_reason': 'no <eos> at the end'}
  assert reward_verl._summary(reward_verl._failed('timeout'))['grader_failed'] == 1.0  # pylint: disable=protected-access


def test_check_prompt():
  tok = CharTokenizer()
  q = 'What is 2 + 2?'
  ids = tok.encode(reward_verl.shared_format.render(q, tokens=reward_verl.shared_format.OLMICRO))
  assert reward_verl.check_prompt(tok, q, ids) == 1.0
  assert reward_verl.check_prompt(tok, q, ids[1:]) == 0.0
  assert reward_verl.check_prompt(tok, None, ids) is None


def test_broken_pool_is_replaced(monkeypatch):
  import concurrent.futures.process  # pylint: disable=import-outside-toplevel

  class Broken:
    def submit(self, *a, **k):
      raise concurrent.futures.process.BrokenProcessPool('a grader died')

    def shutdown(self, **k):
      pass

  monkeypatch.setattr(reward_verl, '_POOL', Broken())
  g = asyncio.run(reward_verl.grade('2 + 2 = 4\n</think>\n<answer>\\boxed{4}</answer>' + reward_verl.EOS_TEXT, ['4']))
  assert g['reward'] == 1.0, g                       # retried on a fresh pool
  assert not isinstance(reward_verl._POOL, Broken)  # pylint: disable=protected-access


def test_timeout_scores_zero(monkeypatch):
  monkeypatch.setattr(reward_verl, 'SECONDS_PER_ITEM', 1e-6)
  g = asyncio.run(reward_verl.grade('x' * 10 + reward_verl.EOS_TEXT, ['1']))
  assert g['reward'] == 0.0 and g['reason'] == 'timeout'
