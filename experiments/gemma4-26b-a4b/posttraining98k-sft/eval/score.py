"""Scoring, diagnostics and the paired comparison of the PostTraining9.8k SFT eval (manifest v1 protocol).

Per completion (score_row):
- scored_text: the completion after the last </think> if one is present, otherwise the whole completion.
- primary: eval/inputs/answers.py extract_final_answer(scored_text, problem=question); correct when it parses and
  answers_equivalent(parsed.normalized, gold, problem=question).
- secondary: strict Math-Verify 0.9.0 through eval/inputs/mathverify_scoring_worker.py (LatexExtraction +
  ExprExtraction, no fallback, first match) on the same scored_text, gold wrapped as $\\boxed{gold}$.
- AIME cross-check: integer exact match of the last \\boxed{} of scored_text against int(gold).
- diagnostics: truncated, extraction_failure, format, repetition, language mixing, stray braces, length.
Aggregates (summarize) and the exact McNemar test (mcnemar) work on the scored rows.

Sensitivity (manifest v6, user decision 2026-10-21; disclosed post-hoc analysis, primary scoring unchanged): turn_cut()
re-scores each completion cut before its first <|turn> token (id 105), from the recorded tokens.
"""
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

INPUTS = Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/inputs')
TURN_OPEN = 105  # <|turn>: the base model opens a fake next user turn with it; not a stop in the fixed protocol
SCRIPTS = {
    'Thai': [(0x0E00, 0x0E7F)],
    'CJK': [(0x3040, 0x30FF), (0x3100, 0x312F), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF), (0xF900, 0xFAFF)],
    'Cyrillic': [(0x0400, 0x04FF)],
    'Arabic': [(0x0600, 0x06FF), (0x0750, 0x077F)],
    'Devanagari': [(0x0900, 0x097F)],
}


def answers_module():
  sys.path.insert(0, str(INPUTS))
  import answers  # pylint: disable=import-outside-toplevel
  return answers


class MathVerify:
  """The pinned strict Math-Verify worker as a line-protocol subprocess (one per scoring pass)."""

  def __init__(self, python=sys.executable):
    self.p = subprocess.Popen([python, str(INPUTS / 'mathverify_scoring_worker.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True)

  def request(self, q):
    self.p.stdin.write(json.dumps(q) + '\n')
    self.p.stdin.flush()
    line = self.p.stdout.readline()
    if not line:
      raise RuntimeError('Math-Verify worker exited')
    r = json.loads(line)
    return r  # {'value': ...} or {'error': ...}

  def close(self):
    self.p.stdin.close()
    self.p.wait(timeout=30)


def balanced_boxed(text):
  """[(content, start, end)] of every \\boxed{...} with balanced braces; end=None marks an unclosed final box."""
  out = []
  pos = 0
  while True:
    i = text.find('\\boxed', pos)
    if i < 0:
      return out
    j = i + len('\\boxed')
    while j < len(text) and text[j].isspace():
      j += 1
    if j >= len(text) or text[j] != '{':
      pos = j
      continue
    depth = 0
    for k in range(j, len(text)):
      if text[k] == '{':
        depth += 1
      elif text[k] == '}':
        depth -= 1
        if depth == 0:
          out.append((text[j + 1:k], i, k + 1))
          pos = k + 1
          break
    else:
      out.append((text[j + 1:], i, None))
      return out


def scored_text(text):
  return text.rsplit('</think>', 1)[1] if '</think>' in text else text


def repetitive(text, span=50, times=5, window=2000):
  """A 50-character span repeated >= 5 times (non-overlapping) within the last 2,000 characters."""
  tail = text[-window:]
  seen = set()
  for i in range(0, len(tail) - span + 1):
    s = tail[i:i + span]
    if s in seen:
      continue
    seen.add(s)
    if tail.count(s) >= times:
      return True
  return False


def scripts_present(text):
  found = set()
  for ch in text:
    o = ord(ch)
    if o < 0x0400:
      continue
    for name, ranges in SCRIPTS.items():
      if any(a <= o <= b for a, b in ranges):
        found.add(name)
  return sorted(found)


def score_row(row, question, gold, dataset, mv, answers):
  text = row['text']
  st = scored_text(text)
  parsed = answers.extract_final_answer(st, problem=question)
  primary = bool(parsed.parse_success and answers.answers_equivalent(parsed.normalized, gold, problem=question))
  pred = mv.request(dict(op='parse', text=st))
  ver = mv.request(dict(op='verify', gold='$\\boxed{' + gold + '}$', pred=st))
  secondary = bool(ver.get('value')) if 'error' not in ver else False
  boxes = balanced_boxed(st)
  last = boxes[-1] if boxes else None
  aime_int = None
  if dataset.startswith('aime'):
    content = (last[0].strip() if last else '')
    aime_int = bool(re.fullmatch(r'\d+', content) and int(content) == int(gold))
  post = text.rsplit('</think>', 1)[1] if '</think>' in text else None
  post_boxes = balanced_boxed(post) if post is not None else []
  stray = None
  if last is not None:
    stray = last[2] is None or bool(st[last[2]:].strip())
  langs = scripts_present(text)
  return dict(
      row, gold=gold, scored_text_chars=len(st),
      primary=dict(correct=primary, parse_success=bool(parsed.parse_success), raw=parsed.raw, normalized=parsed.normalized,
                   method=parsed.method, extraction_version=getattr(answers, 'ANSWER_EXTRACTION_VERSION', None)),
      secondary=dict(correct=secondary, parsed=pred.get('value'), parse_error=pred.get('error'), verify_error=ver.get('error')),
      aime_int_correct=aime_int,
      diagnostics=dict(
          truncated=row['finish_reason'] == 'length', extraction_failure=not parsed.parse_success,
          has_think_open='<think>' in text, has_think_close='</think>' in text,
          boxed_after_think=len(post_boxes) if post is not None else None,
          format_ok=('<think>' in text and '</think>' in text and len(post_boxes) == 1 and post_boxes[0][2] is not None),
          repetition=repetitive(text), language_mixing=bool(langs), scripts=langs,
          stray_braces=stray, trailing_after_box=(st[last[2]:].strip()[:80] if last and last[2] is not None else None),
          no_boxed=last is None))


def turn_cut(scored, question, gold, dataset, mv, answers, tok):
  """Sensitivity score of one scored row: the completion cut before its first <|turn> (id 105) in completion_token_ids.
  The kept tokens are decoded with tokenizer.json (skip_special_tokens); a completion without <|turn> keeps its recorded
  text. Both graders and the AIME check run exactly as in score_row; a cut completion counts as stopped, not truncated."""
  ids = scored['completion_token_ids']
  k = ids.index(TURN_OPEN) if TURN_OPEN in ids else None
  if k is None:
    text, finish, n = scored['text'], scored['finish_reason'], scored['generated_tokens']
  else:
    text, finish, n = tok.decode(ids[:k], skip_special_tokens=True), 'turn', k
  base = {key: scored[key] for key in ('label', 'dataset', 'index', 'id', 'prompt_sha256', 'prompt_tokens', 'stop_token_id', 'logprob_sum')
          if key in scored}
  r = score_row(dict(base, completion_token_ids=ids[:k] if k is not None else ids, generated_tokens=n, finish_reason=finish, text=text),
                question, gold, dataset, mv, answers)
  return dict(rule='cut before the first <|turn> (105)', cut_at=k, generated_tokens=n, finish_reason=finish,
              primary=dict(correct=r['primary']['correct'], parse_success=r['primary']['parse_success'], normalized=r['primary']['normalized'],
                           method=r['primary']['method']),
              secondary=dict(correct=r['secondary']['correct'], parsed=r['secondary']['parsed']), aime_int_correct=r['aime_int_correct'],
              truncated=r['diagnostics']['truncated'], extraction_failure=r['diagnostics']['extraction_failure'])


def pct(values, q):
  if not values:
    return None
  s = sorted(values)
  k = (len(s) - 1) * q
  f, c = math.floor(k), math.ceil(k)
  return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def summarize(rows):
  """Counts per dataset for one checkpoint's scored rows."""
  out = {}
  for ds in sorted({r['dataset'] for r in rows}):
    rs = [r for r in rows if r['dataset'] == ds]
    lengths = [r['generated_tokens'] for r in rs]
    d = [r['diagnostics'] for r in rs]
    out[ds] = dict(
        total=len(rs), correct_primary=sum(r['primary']['correct'] for r in rs), correct_secondary=sum(r['secondary']['correct'] for r in rs),
        aime_int_correct=(sum(bool(r['aime_int_correct']) for r in rs) if ds.startswith('aime') else None),
        truncated=sum(x['truncated'] for x in d), extraction_failure=sum(x['extraction_failure'] for x in d),
        format_ok=sum(x['format_ok'] for x in d), has_think_close=sum(x['has_think_close'] for x in d),
        repetition=sum(x['repetition'] for x in d), language_mixing=sum(x['language_mixing'] for x in d),
        scripts={s: sum(s in x['scripts'] for x in d) for s in SCRIPTS},
        stray_braces=sum(bool(x['stray_braces']) for x in d), no_boxed=sum(x['no_boxed'] for x in d),
        turn_cut=(dict(rows_with_turn=sum(r['turn_cut']['cut_at'] is not None for r in rs),
                       correct_primary=sum(r['turn_cut']['primary']['correct'] for r in rs),
                       correct_secondary=sum(r['turn_cut']['secondary']['correct'] for r in rs),
                       aime_int_correct=(sum(bool(r['turn_cut']['aime_int_correct']) for r in rs) if ds.startswith('aime') else None),
                       truncated=sum(r['turn_cut']['truncated'] for r in rs), extraction_failure=sum(r['turn_cut']['extraction_failure'] for r in rs))
                  if all('turn_cut' in r for r in rs) else None),
        length=dict(mean=round(statistics.fmean(lengths), 1) if lengths else None, median=pct(lengths, 0.5), p95=pct(lengths, 0.95),
                    max=max(lengths) if lengths else None))
  return out


def mcnemar(base, other, key='primary', scoring=None):
  """Exact two-sided McNemar test on paired rows (same dataset/index). b = base right only, c = other right only.
  scoring='turn_cut' uses the sensitivity scores (row['turn_cut'][key])."""
  pick = (lambda r: r[key]['correct']) if scoring is None else (lambda r: r[scoring][key]['correct'])
  a = {(r['dataset'], r['index']): pick(r) for r in base}
  o = {(r['dataset'], r['index']): pick(r) for r in other}
  assert set(a) == set(o), 'paired test needs the same questions'
  b = sum(1 for k in a if a[k] and not o[k])
  c = sum(1 for k in a if o[k] and not a[k])
  n = b + c
  p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
  return dict(n=len(a), base_correct=sum(a.values()), other_correct=sum(o.values()), b_base_only=b, c_other_only=c, p_two_sided=p)


def inspection_checks(rows, prompts, budget, stops=(106, 1)):
  """Checks on the first held-out outputs before the full run: prompt rendering, slicing at the stop token,
  finish reasons, and scorer consistency. Returns (blocking problems, notes)."""
  import hashlib  # pylint: disable=import-outside-toplevel
  import protocol  # pylint: disable=import-outside-toplevel
  tok = protocol.tokenizer()
  problems, notes = [], []
  by_index = {p['index']: p for p in prompts}
  for r in rows:
    p = by_index[r['index']]
    if r['prompt_sha256'] != hashlib.sha256(protocol.render(r['question']).encode()).hexdigest() or p['prompt'] != protocol.render(r['question']):
      problems.append(f'{r["index"]}: the generated prompt is not the manifest rendering of the question')
    if any(t in stops for t in r['completion_token_ids']):
      problems.append(f'{r["index"]}: stop token inside the sliced completion')
    if r['finish_reason'] == 'stop' and r['stop_token_id'] not in stops:
      problems.append(f'{r["index"]}: finish_reason stop without a stop token')
    if r['finish_reason'] == 'length' and r['generated_tokens'] != budget:
      problems.append(f'{r["index"]}: no stop token but {r["generated_tokens"]} tokens, not the {budget} budget')
    if r['finish_reason'] == 'stop' and r['generated_tokens'] >= budget:
      problems.append(f'{r["index"]}: stopped at or beyond the budget')
    if r['primary']['parse_success'] == r['diagnostics']['extraction_failure']:
      problems.append(f'{r["index"]}: extraction flags inconsistent')
    if tok.decode(r['completion_token_ids'], skip_special_tokens=True) != r['text']:
      notes.append(f'{r["index"]}: the tokenizers-library decode differs from the runtime transformers decode')
  return problems, notes
