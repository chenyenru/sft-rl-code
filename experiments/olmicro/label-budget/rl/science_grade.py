"""Per-completion grading for the OLMicro science RL-Zero arm (user 2026-12-06 "Mirror the science SFT").

    grade_science(completion, answers, eos)  reward 0.8 * correct + 0.2 * format valid, scored independently

As shared_format.grade_math, with the correctness rule swapped for the one that selected the science SFT data:
experiments/scp116k-science/verify_rules.py judge() (exact; number + unit within 1% or to the key's significant figures,
units equal when both sides give one; Math-Verify 0.9.0 for expressions; multi-part keys part by part). judge() reads
R1's response; here it reads the completion's answer region instead (answer_region): the text after the last </think>
without the trailing EOS (the whole completion when there is no </think>), the region shared_format.extract_answer
searches, with its <answer> tags outside boxes replaced by a '#' line (and, separately, deleted: both must pass). A format-valid completion's box judged is the one the format
check found; an unclosed \\boxed{ after the last closed box is wrong, as in the SFT selection.
format_valid: shared_format.parse(completion, "boxed", eos), as the math reward.

Known difference from the SFT selection: that ran Math-Verify with ANTLR 4.13.2; the TPU host venv has ANTLR 4.9.3
(remote.sh installs math-verify[antlr4_9_3]; MaxText's omegaconf needs ANTLR 4.9), under which Math-Verify fails to
parse a few expressions 4.13.2 parses. On the SFT targets themselves: 2 of 3,900 rows that the selection accepted by
math_verify are judged wrong here (serial run, 2026-12-06).

Multiple-choice keys (the "full science" pool, user 2026-12-06 "uses both free-response and multiple choice";
verify_rules.py has no MC grading, so this is a minimal addition). A gold that is the JSON object mc_payload() writes,
{"kind": "mc", "letter": "B", "options": {"A": "...", "B": "...", ...}}, is graded by judge_mc(); any other gold
(every row of the open-only pool) goes to verify_rules.judge() exactly as before. judge_mc reads the last top-level box
of the region (unclosed, missing or empty box: wrong, as judge()): a bare letter ("B", "(B)", "B.", "\text{B}",
"Option B") must be the key's letter; a box written exactly as an option's text, or "B) text", or any text that
verify_rules.part_match (exact, number + unit, Math-Verify) accepts for exactly one option, must point at the key's
option and at no other (judge_mc). Any empty box is wrong, as in judge().

The rules are verify_rules_v6.py beside this file: a frozen copy of experiments/scp116k-science/verify_rules.py as it
was when it selected the science SFT data (rules-v6, sha256 RULES_SHA256, checked at import), imported under the name
verify_rules. The original keeps changing (another session added multiple-choice letters to part_match on 2026-12-06), so
the RL reward does not read it: the open-only run grades with exactly the rules that chose its data.
Math-Verify's time limits are signal based: call grade_science in a process's main thread (a process pool worker).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RULES = HERE / 'verify_rules_v6.py'
RULES_SHA256 = '4f9359f0ef750bbc72494573b75faa5aed7258f9c1f860b8485ec9f3a7beed86'
_got = hashlib.sha256(RULES.read_bytes()).hexdigest()
if _got != RULES_SHA256:
  raise RuntimeError(f'{RULES} is {_got[:12]}, not the rules that selected the science SFT data ({RULES_SHA256[:12]})')
sys.path.insert(0, os.environ.get('OLMICRO_PROMPTS_DIR') or str(HERE.parents[3] / 'data' / 'prompts'))
sys.path.insert(0, str(HERE))
import shared_format  # noqa: E402  pylint: disable=wrong-import-position
import verify_rules_v6 as verify_rules  # noqa: E402  pylint: disable=wrong-import-position


def init_worker():
  """Initializer for a spawned grading process: CPU only, Math-Verify imported up front, the rules' Decimal precision
  (verify_rules.init_worker without its os.nice: the math graders run at normal priority, so these do too)."""
  shared_format.init_grading_worker()
  verify_rules.getcontext().prec = 60


def answer_region(completion, eos=shared_format.EOS):
  """The text judge() reads in place of R1's response: after the last </think> (all of it without one; the math
  reward's region, shared_format.extract_answer), without the EOS, every <answer> and </answer> tag outside a \\boxed{}
  replaced by UNTAG, a line holding '#'. A tag would hide an (a)/(b) label right after it from verify_rules.LABEL, which needs a start,
  space, ; or , before it (Codex c20261206-001728); every tag, not only an enclosing pair, so repeated or nested tags
  cannot hide one (-002708); tags inside a box stay as written, so they cannot change how its content reads (-003454).
  For the SFT targets ("<answer>\\n" + r1_response.strip() + "\\n</answer>") this is R1's response padded with
  whitespace only."""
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


UNTAG = '\n#\n'   # not whitespace: a tag between \boxed and { must not complete a box (\boxed\s*\{) in this reading


def _untag(text):
  return text.replace(shared_format.ANSWER_OPEN, UNTAG).replace(shared_format.ANSWER_CLOSE, UNTAG)


def tagless_region(completion, eos=shared_format.EOS):
  """answer_region's text with every <answer> and </answer> tag deleted (inside boxes too)."""
  text = completion[:-len(eos)] if completion.endswith(eos) else completion
  region = text.rsplit(shared_format.THINK_END, 1)[1] if shared_format.THINK_END in text else text
  return region.replace(shared_format.ANSWER_OPEN, '').replace(shared_format.ANSWER_CLOSE, '')


LETTERS = 'ABCDEFGHIJ'
_LETTER = re.compile(r'\(([A-Ja-j])\)[.:]?|([A-Ja-j])[.):]?')   # B, B., B), B:, (B), (B).  Not (B, B)), answerB
_LETTER_TEXT = re.compile(r'(?:\(([A-Ja-j])\)|([A-Ja-j])[.):])\s*(\S.*)', re.S)
_LEAD = re.compile(r'(?i)^(?:the\s+)?(?:correct\s+)?(?:option|choice|answer)(?:\s+is)?(?:\s*:\s*|\s+)')


def mc_payload(letter, options):
  """The pool's `answer` string for a multiple-choice row: letter A-J, options {letter: text} holding it."""
  key = dict(kind='mc', letter=letter, options=dict(options))
  _check_mc(key)
  return json.dumps(key, ensure_ascii=False, sort_keys=True)


def _check_mc(key):
  opts, letter = key.get('options'), key.get('letter')
  if (not isinstance(opts, dict) or len(opts) < 2 or not all(isinstance(k, str) and len(k) == 1 and k in LETTERS for k in opts)
      or not all(isinstance(v, str) and verify_rules.compact(v) for v in opts.values()) or not isinstance(letter, str)
      or letter not in opts or len({verify_rules.compact(v) for v in opts.values()}) != len(opts)):
    raise ValueError(f'malformed multiple-choice key: {key!r}'[:300])


def _no_duplicates(pairs):
  keys = [k for k, _ in pairs]
  if len(set(keys)) != len(keys):
    raise ValueError(f'duplicate keys in a multiple-choice key: {keys}')
  return dict(pairs)


def mc_key(gold):
  """The multiple-choice key when `gold` is an mc_payload() string, else None (an open answer). A gold that looks like
  one but does not parse, or parses to a malformed key, raises (the row is broken, not an open answer)."""
  if not isinstance(gold, str) or not gold.lstrip().startswith('{'):
    return None
  looks_mc = re.search(r'"kind"\s*:\s*"mc"', gold) is not None
  try:   # a gold that mentions kind "mc" must parse with no repeated key anywhere (a repeated "kind" or option label)
    key = json.loads(gold, object_pairs_hook=_no_duplicates) if looks_mc else json.loads(gold)
  except ValueError:
    if looks_mc:   # a broken MC row, not an open answer
      raise
    return None
  if not isinstance(key, dict) or key.get('kind') != 'mc':   # only a top-level kind "mc" makes a key
    return None
  _check_mc(key)
  return key


def _unique_hit(key, text):
  """True when verify_rules.part_match accepts `text` for the key's option and for no other. The key's own match must
  come from the exact or number + unit rules: Math-Verify reads a fragment such as "\\frac{1}{2} +" as 1/2; a
  Math-Verify match to a distractor still counts against (Codex c20261206-010854, -011549)."""
  methods = {letter: verify_rules.part_match(option, text) for letter, option in key['options'].items()}
  hits = {letter for letter, method in methods.items() if method}
  return hits == {key['letter']} and methods[key['letter']] != 'math_verify'


def judge_mc(key, region):
  """dict(status, method, pred) for a multiple-choice key, as verify_rules.judge returns for an open one. In order:
  the box written exactly as one option's text decides by that option; a bare letter decides by the letter; "B) text"
  needs the key's letter and a text that matches the key's option and no other; else the whole box must match exactly
  one option, the key's (Codex c20261206-010002: no tolerant match may win over an exact distractor)."""
  found, unclosed = verify_rules.boxed(region)
  pred = found[-1][0] if found else None
  out = dict(status='mismatch', method=None, pred=pred)
  if unclosed:
    return dict(out, status='unclosed_box')
  if not found:
    return dict(out, status='no_box')
  if not all(verify_rules.compact(content) for content, _ in found):   # any empty box (\\text{} too), as verify_rules.judge
    return dict(out, status='empty_box')
  said = verify_rules.compact(pred)
  exact = [letter for letter, option in key['options'].items() if verify_rules.compact(option) == said]
  if exact:   # written exactly as one option (case kept: 10 mW and 10 MW differ)
    return dict(out, status='match', method='mc_text_exact') if exact == [key['letter']] else out
  text = _LEAD.sub('', verify_rules.clean(pred)).strip()
  if any(verify_rules.compact(option).casefold() in (said.casefold(), verify_rules.compact(text).casefold())
         for letter, option in key['options'].items() if letter != key['letter']):
    return out   # a distractor, in other case or after "The answer is", is never read as a letter answer
  m = _LETTER.fullmatch(text)
  if m:
    return dict(out, status='match', method='mc_letter') if (m[1] or m[2]).upper() == key['letter'] else out
  m = _LETTER_TEXT.fullmatch(text)
  if m:
    ok = (m[1] or m[2]).upper() == key['letter'] and _unique_hit(key, m[3])
    return dict(out, status='match', method='mc_letter_text') if ok else out
  return dict(out, status='match', method='mc_text') if _unique_hit(key, pred) else out


def _judge(gold, region):
  key = mc_key(gold)
  if key is not None:
    return judge_mc(key, region)
  return verify_rules.judge(dict(key='', shard='', row=-1, gold=str(gold).strip(), r1_response=region))


def grade_science(completion, answers, eos=shared_format.EOS):
  """reward = CORRECT_WEIGHT * correct + FORMAT_WEIGHT * format_valid. Returns a dict.

  correct: verify_rules.judge() matches a gold answer (format not required) in both readings of the answer region,
  answer_region (tags outside boxes as '#' lines) and tagless_region (tags deleted). Requiring both keeps a tag from
  creating a box, joining or splitting a box's content, or bringing a label into view that either reading alone would
  not have (Codex c20261206-004224); for the SFT targets both readings are R1's response padded with whitespace.
  """
  p = shared_format.parse(completion, 'boxed', eos)
  regions = list(dict.fromkeys((answer_region(completion, eos), tagless_region(completion, eos))))
  correct, method, status, pred = False, None, None, None
  for gold in answers:
    outs = [_judge(gold, r) for r in regions]
    miss = next((o for o in outs if o['status'] != 'match'), None)
    status, pred = (miss or outs[0])['status'], (miss or outs[0]).get('pred')
    if miss is None:
      correct, method = True, outs[0]['method']
      break
  reward = shared_format.CORRECT_WEIGHT * correct + shared_format.FORMAT_WEIGHT * p.valid
  return dict(reward=reward, correct=correct, valid=p.valid, reason=p.reason, predicted=pred, method=method,
              status=status)
