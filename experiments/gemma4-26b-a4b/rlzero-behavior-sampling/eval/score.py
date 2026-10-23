"""Scoring of the RL-Zero step-233 behavior sampling (eval/manifest-v1.json): the v6 / step-153 rules, per sample.

- gsm8k, gsm8k_rl: numeric exact match (numeric(), verbatim from the KL-on eval worker: '####', then a numeric \\boxed{},
  then the last number), gold = numeric() of the reference solution, compared as Decimal.
- math500: strict Math-Verify 0.9.0 (pinned worker sha 4ecfefae) on the whole completion; math500_rl: on the last
  <answer>...</answer> block wrapped as $\\boxed{...}$ (the whole completion when there is none). Correct when it parses and
  verify($\\boxed{gold}$, scored) is true. A worker error is recorded and scored wrong.
Diagnostics (disclosed, never the metric): truncation, the training reward's format, the <answer> value, repetition.
"""
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

MATHVERIFY_WORKER = Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/inputs/mathverify_scoring_worker.py')

NUMERIC_RULE = '#### then numeric boxed answer then last number'


def numeric(text):
  """Verbatim from gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003/worker.py (KL-on RL-Zero step-233 eval)."""
  matches = (re.findall(r'####\s*(-?[\d,]+(?:\.\d+)?)', text) or re.findall(r'\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}', text)
             or re.findall(r'-?\d[\d,]*(?:\.\d+)?', text))
  try:
    return str(Decimal(matches[-1].replace(',', ''))) if matches else None
  except InvalidOperation:
    return None


def method(text):
  if re.findall(r'####\s*(-?[\d,]+(?:\.\d+)?)', text):
    return 'hash'
  if re.findall(r'\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}', text):
    return 'boxed'
  return 'last_number' if re.findall(r'-?\d[\d,]*(?:\.\d+)?', text) else None


class MathVerify:
  """The pinned strict Math-Verify worker as a line-protocol subprocess (one per scoring pass)."""

  def __init__(self, python=sys.executable):
    self.p = subprocess.Popen([python, str(MATHVERIFY_WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

  def request(self, q):
    self.p.stdin.write(json.dumps(q) + '\n')
    self.p.stdin.flush()
    line = self.p.stdout.readline()
    if not line:
      raise RuntimeError('Math-Verify worker exited')
    return json.loads(line)  # {'value': ...} or {'error': ...}

  def close(self):
    self.p.stdin.close()
    self.p.wait(timeout=30)


def math_scored_text(text):
  """The RL-prompt MATH rule: the last <answer> block wrapped as boxed, else the whole completion."""
  tags = re.findall(r'<answer>(.*?)</answer>', text, flags=re.S)
  return ('$\\boxed{' + tags[-1].strip() + '}$') if tags else text


FORMAT = re.compile(r'<reasoning>.*?</reasoning>\s*<answer>(.*?)</answer>', re.S)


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


def score_row(row, gold, mv=None):
  text = row['text']
  m = FORMAT.search(text)
  tag = m.group(1).strip() if m else None
  if row.get('dataset', '').startswith('math500'):
    scored = math_scored_text(text) if row['dataset'].endswith('_rl') else text
    p = mv.request(dict(op='parse', text=scored))
    v = mv.request(dict(op='verify', gold='$\\boxed{' + gold + '}$', pred=scored)) if p.get('value') else dict(value=False)
    pred = p.get('value')
    correct = bool(pred) and bool(v.get('value')) and 'error' not in v
    primary = dict(correct=correct, predicted=pred, method='answer_tag' if scored != text else 'text',
                   rule='Math-Verify 0.9.0 strict on the last <answer> block as boxed (else the text)',
                   scorer_error=p.get('error') or v.get('error'))
    tag_correct = correct if tag is not None and scored != text else False
  else:
    gold = numeric(gold)  # the reference solution's '####' answer
    assert gold is not None
    pred = numeric(text)
    correct = pred is not None and Decimal(pred) == Decimal(gold)
    primary = dict(correct=bool(correct), predicted=pred, method=method(text), rule=NUMERIC_RULE)
    tag_num = numeric(tag) if tag else None
    tag_correct = (tag_num is not None and Decimal(tag_num) == Decimal(gold)) if tag else False
  return dict(row, gold=gold, primary=primary,
              diagnostics=dict(truncated=row['finish_reason'] == 'length', extraction_failure=pred is None,
                               format_ok=m is not None, answer_tag=tag[:80] if tag else None,
                               answer_tag_correct=tag_correct, repetition=repetitive(text)))


def pct(values, q):
  if not values:
    return None
  s = sorted(values)
  k = (len(s) - 1) * q
  f, c = math.floor(k), math.ceil(k)
  return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def summarize(rows):
  """Counts per dataset (prompt variant) for one checkpoint's scored rows."""
  out = {}
  for ds in sorted({r['dataset'] for r in rows}):
    rs = [r for r in rows if r['dataset'] == ds]
    lengths = [r['generated_tokens'] for r in rs]
    d = [r['diagnostics'] for r in rs]
    out[ds] = dict(
        total=len(rs), correct=sum(r['primary']['correct'] for r in rs),
        accuracy=round(sum(r['primary']['correct'] for r in rs) / len(rs), 4) if rs else None,
        truncated=sum(x['truncated'] for x in d), extraction_failures=sum(x['extraction_failure'] for x in d),
        methods={str(k): sum(r['primary']['method'] == k for r in rs) for k in ('hash', 'boxed', 'last_number', 'answer_tag', 'text', None)},
        scorer_errors=sum(bool(r['primary'].get('scorer_error')) for r in rs),
        format_ok=sum(x['format_ok'] for x in d), answer_tag_correct=sum(x['answer_tag_correct'] for x in d),
        repetition=sum(x['repetition'] for x in d),
        length=dict(mean=round(statistics.fmean(lengths), 1) if lengths else None, median=pct(lengths, 0.5), p95=pct(lengths, 0.95),
                    max=max(lengths) if lengths else None))
  return out


def inspection_checks(rows, prompts, budget, stops=(106, 1)):
  """Checks on the first outputs of a prompt variant before its full run: prompt rendering, slicing at the stop token,
  finish reasons and scorer consistency. Returns (blocking problems, notes)."""
  import hashlib  # pylint: disable=import-outside-toplevel
  import protocol  # pylint: disable=import-outside-toplevel
  tok = protocol.tokenizer()
  problems, notes = [], []
  by_index = {p['index']: p for p in prompts}
  for r in rows:
    p = by_index[r['index']]
    want = protocol.render(protocol.user_content(r['dataset'], r['question']))
    if r['prompt_sha256'] != hashlib.sha256(want.encode()).hexdigest() or p['prompt'] != want:
      problems.append(f'{r["index"]}: the generated prompt is not the manifest rendering of the question')
    if any(t in stops for t in r['completion_token_ids']):
      problems.append(f'{r["index"]}: stop token inside the sliced completion')
    if r['finish_reason'] == 'stop' and r['stop_token_id'] not in stops:
      problems.append(f'{r["index"]}: finish_reason stop without a stop token')
    if r['finish_reason'] == 'length' and r['generated_tokens'] != budget:
      problems.append(f'{r["index"]}: no stop token but {r["generated_tokens"]} tokens, not the {budget} budget')
    if r['finish_reason'] == 'stop' and r['generated_tokens'] >= budget:
      problems.append(f'{r["index"]}: stopped at or beyond the budget')
    if (r['primary']['predicted'] is None) != r['diagnostics']['extraction_failure']:
      problems.append(f'{r["index"]}: extraction flags inconsistent')
    if tok.decode(r['completion_token_ids'], skip_special_tokens=True) != r['text']:
      notes.append(f'{r["index"]}: the tokenizers-library decode differs from the runtime transformers decode')
  return problems, notes


def sampling_summary(rows):
  """Per stream (one checkpoint x key): pass@1 = mean correctness over all samples, pass@8 = questions with at least one
  correct sample, the per-question correct-count histogram, truncation, lengths and per-sample means of the token stats."""
  by_q = {}
  for r in rows:
    by_q.setdefault(r['index'], []).append(r)
  counts = {q: sum(x['primary']['correct'] for x in v) for q, v in by_q.items()}
  lengths = [r['generated_tokens'] for r in rows]
  ent = [r['mean_entropy'] for r in rows if r.get('mean_entropy') is not None]
  return dict(questions=len(by_q), samples=len(rows), samples_per_question=sorted({len(v) for v in by_q.values()}),
              pass_at_1=round(sum(counts.values()) / max(1, len(rows)), 4), pass_at_8=sum(c > 0 for c in counts.values()),
              all_correct=sum(c == len(by_q[q]) for q, c in counts.items()),
              correct_count_histogram={str(k): sum(c == k for c in counts.values()) for k in range(0, max([len(v) for v in by_q.values()] or [0]) + 1)},
              truncated=sum(r['finish_reason'] == 'length' for r in rows), extraction_failures=sum(r['primary']['predicted'] is None for r in rows),
              median_tokens=pct(lengths, 0.5), mean_tokens=round(statistics.fmean(lengths), 1) if lengths else None,
              mean_entropy=round(statistics.fmean(ent), 4) if ent else None)
