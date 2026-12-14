"""Per-completion grading for the OLMicro full-science RL-Zero arm: open and multiple-choice SCP-116K questions (user
2026-12-06 "also do full science sft and rl-zero (which uses both free-response and multiple choice)"; pool
experiments/scp116k-science/runs/sft-full-olmicro-v5/pool.parquet).

    grade_science_full(completion, answers, eos)  reward 0.8 * correct + 0.2 * format valid, scored independently

As science_grade.grade_science (the open-only science arm), with the rules that selected the full-science SFT data:
verify_rules_full.py, a frozen copy of experiments/scp116k-science/verify_rules.py at sha256 RULES_SHA256 (checked at
import), the version with multiple-choice letters. A gold that is a bare option letter (verify_rules.option_letter: "C",
"\\text{C}", "(c)", ...) is graded by letter for a bare-letter answer, and boxes naming different answers are a mismatch
(judge_inner); every other gold takes the open rules. The gold is the pool's `answer` string as is (process_data.py sends
it as a one-element JSON list); `answer_letter` is not needed, since option_letter(answer) gives it.

The answer region and its two readings are science_grade's (tags outside boxes as '#' lines, and tags deleted; both
must be judged correct), copied here so this arm does not import the open-only arm's rules; science_grade.py itself is
not changed, so the open-only run grades exactly as before.
Math-Verify's time limits are signal based: call grade_science_full in a process's main thread (a process pool worker).
"""
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RULES = HERE / 'verify_rules_full.py'
RULES_SHA256 = 'ad5e338e1a9e7ab4e1c8f69cfe959d18ec12784c3cc0c6507910b5f3fbd3c47c'
_got = hashlib.sha256(RULES.read_bytes()).hexdigest()
if _got != RULES_SHA256:
  raise RuntimeError(f'{RULES} is {_got[:12]}, not the rules that selected the full-science SFT data ({RULES_SHA256[:12]})')
sys.path.insert(0, os.environ.get('OLMICRO_PROMPTS_DIR') or str(HERE.parents[3] / 'data' / 'prompts'))
sys.path.insert(0, str(HERE))
import shared_format  # noqa: E402  pylint: disable=wrong-import-position
import verify_rules_full as verify_rules  # noqa: E402  pylint: disable=wrong-import-position


def init_worker():
  """Initializer for a spawned grading process: CPU only, Math-Verify imported up front, the rules' Decimal precision."""
  shared_format.init_grading_worker()
  verify_rules.getcontext().prec = 60


UNTAG = '\n#\n'   # not whitespace: a tag between \boxed and { must not complete a box (\boxed\s*\{) in this reading


def _untag(text):
  return text.replace(shared_format.ANSWER_OPEN, UNTAG).replace(shared_format.ANSWER_CLOSE, UNTAG)


def answer_region(completion, eos=shared_format.EOS):
  """After the last </think> (all of it without one), without the EOS, <answer>/</answer> tags outside a \\boxed{}
  replaced by UNTAG (science_grade.answer_region)."""
  text = completion[:-len(eos)] if completion.endswith(eos) else completion
  region = text.rsplit(shared_format.THINK_END, 1)[1] if shared_format.THINK_END in text else text
  out, pos = [], 0
  for m in shared_format.BOXED.finditer(region):
    if m.start() < pos:
      continue   # nested in the previous box
    depth, i = 1, m.end()
    while i < len(region) and depth:
      depth += {'{': 1, '}': -1}.get(region[i], 0)
      i += 1
    out.append(_untag(region[pos:m.start()]) + region[m.start():i])   # an unclosed box runs to the end, as written
    pos = i
  out.append(_untag(region[pos:]))
  return ''.join(out)


def tagless_region(completion, eos=shared_format.EOS):
  """answer_region's text with every <answer> and </answer> tag deleted (inside boxes too)."""
  text = completion[:-len(eos)] if completion.endswith(eos) else completion
  region = text.rsplit(shared_format.THINK_END, 1)[1] if shared_format.THINK_END in text else text
  return region.replace(shared_format.ANSWER_OPEN, '').replace(shared_format.ANSWER_CLOSE, '')


def grade_science_full(completion, answers, eos=shared_format.EOS):
  """reward = CORRECT_WEIGHT * correct + FORMAT_WEIGHT * format_valid. Returns a dict.

  correct: verify_rules.judge() matches a gold answer (format not required) in both readings of the answer region.
  """
  p = shared_format.parse(completion, 'boxed', eos)
  regions = list(dict.fromkeys((answer_region(completion, eos), tagless_region(completion, eos))))
  correct, method, status, pred = False, None, None, None
  for gold in answers:
    outs = [verify_rules.judge(dict(key='', shard='', row=-1, gold=str(gold).strip(), r1_response=r)) for r in regions]
    miss = next((o for o in outs if o['status'] != 'match'), None)
    status, pred = (miss or outs[0])['status'], (miss or outs[0]).get('pred')
    if miss is None:
      correct, method = True, outs[0]['method']
      break
  reward = shared_format.CORRECT_WEIGHT * correct + shared_format.FORMAT_WEIGHT * p.valid
  return dict(reward=reward, correct=correct, valid=p.valid, reason=p.reason, predicted=pred, method=method,
              status=status)
