"""Scoring and diagnostics of the KL-off RL-Zero GSM8K held-out eval (eval/manifest-v1.json).

Primary metric (identical to every earlier Gemma 4 GSM8K held-out eval, numeric() of the KL-on eval's worker.py):
the completion's numeric answer is the last '####' number, else the last numeric \\boxed{}, else the last number in the
text; commas removed and compared to the gold as Decimal. No parse -> extraction failure (scored wrong).

Diagnostics (disclosed, never the metric): truncation, the training reward's format (<reasoning>...</reasoning> then
<answer>...</answer>), the number inside <answer> and whether it matches the gold, repetition, length.
"""
from decimal import Decimal, InvalidOperation
import math
import re
import statistics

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


def score_row(row, gold):
  text = row['text']
  pred = numeric(text)
  correct = pred is not None and Decimal(pred) == Decimal(gold)
  m = FORMAT.search(text)
  tag = m.group(1).strip() if m else None
  tag_num = numeric(tag) if tag else None
  return dict(row, gold=gold,
              primary=dict(correct=bool(correct), predicted=pred, method=method(text), rule=NUMERIC_RULE),
              diagnostics=dict(truncated=row['finish_reason'] == 'length', extraction_failure=pred is None,
                               format_ok=m is not None, answer_tag=tag[:80] if tag else None,
                               answer_tag_correct=(tag_num is not None and Decimal(tag_num) == Decimal(gold)) if tag else False,
                               repetition=repetitive(text)))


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
        methods={k: sum(r['primary']['method'] == k for r in rs) for k in ('hash', 'boxed', 'last_number', None)},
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
