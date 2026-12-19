"""Step `serve`: which ChartQA questions are asked, what the engine's prompt ids must be, and the scoring (pure Python;
host/serve_run.py imports it on the worker, the tests on the controller).

    serve_score.py score GENERATIONS.jsonl META.json VERO_DIR PROMPTS_DIR OUT_PREFIX
        -> OUT_PREFIX.scored.jsonl, OUT_PREFIX.summary.json, and the result tokens on stdout

Questions: the ChartQA test split has `type` human_test or augmented_test per row. Within each type the rows are
ordered by sha256 of the row index (as decimal text) and the first 32 are taken: 32 human + 32 augmented, the same 64
for the base and the trained model, and for both regions. A row of any other type (a null, a typo) is never asked.

Image evidence (distribution_gap, image_evidence): the engine expands the prompt ids before the model runs, so matching
prompt ids do not show that the model USED the image. serve_run.py therefore decodes a few questions greedily with
top-20 log-probabilities three times: with the real image, with the real image again (control: what a repeat alone
changes), and with another question's different image under the same prompt ids, the three in a slot order that
rotates from question to question. The other image must move the output distribution by at least 0.01 in
log-probability and at least 4 times what the repeat moved it, over tokens both top-20 lists hold; top-20 lists with
no token in common are no evidence and fail.

Scoring, per completion (the text generated after the prompt's "<think>\\n", special tokens kept, so a completion that
stopped by itself ends in "<eos>"):
  correct       Vero's ChartQA rule, the vendored lmms-eval files under vero/ (source and hashes: vero/SOURCE.json):
                chartqa_process_results = extract_final_answer (the <answer>...</answer> content if present, the text
                after </think>, the last \\boxed{}) then relaxed_correctness (5 % numeric tolerance through math_verify,
                percent and ratio variants, else exact match ignoring case). The closing "<eos>" is taken off first:
                Vero scores decoded text without special tokens.
  format_valid  data/prompts/shared_format.parse (the shared format's own rule, "<eos>" included), and only when the
                generation's last token is the end token (ended_with_eos: the token, never finish_reason / stop_reason;
                a row without ended_with_eos, e.g. scored on its own, gets no format credit)
  truncated     the engine stopped at the token limit (finish_reason "length")
The import stub for lmms-eval's answer_parsing and the score_row / aggregate logic follow
~/jobman-controller/experiments/qwen38-27b-vero-chartqa-20261023/code/score.py (sha256 c4b8f612...); that run's lenient
secondary metric is not carried over.
"""
import hashlib
import json
import math
from pathlib import Path
import sys
import types

IMAGE_ID, BEGIN_ID, END_ID, SOFT = 258880, 255999, 258882, 280   # maxtext processor_gemma4 constants
EOS = '<eos>'
HUMAN, AUGMENTED = 'human_test', 'augmented_test'
GAP = 0.01           # log-probability difference that counts as "another distribution"
NOISE_FACTOR = 4     # ... and it must be this many times what repeating the identical request changes


def select(row_types, n_each=32):
  """Row indexes to ask, sorted: n_each of type human_test and n_each of type augmented_test (exactly those two
  values; any other type is left out), each group the first n_each by sha256 of the row index. Raises ValueError when
  a group is too small."""
  order = lambda i: hashlib.sha256(str(i).encode()).hexdigest()  # noqa: E731
  human = sorted((i for i, t in enumerate(row_types) if t == HUMAN), key=order)[:n_each]
  augmented = sorted((i for i, t in enumerate(row_types) if t == AUGMENTED), key=order)[:n_each]
  if len(human) < n_each or len(augmented) < n_each:
    raise ValueError(f'{len(human)} human and {len(augmented)} augmented rows; {n_each} of each are needed')
  return sorted(human + augmented)


def expand(ids):
  """MaxText's expansion of the image placeholder: <|image|> -> begin, 280 soft tokens, end (282 tokens, no newlines).
  The engine's prompt token ids must equal this."""
  out = []
  for t in ids:
    out.extend([BEGIN_ID] + [IMAGE_ID] * SOFT + [END_ID] if t == IMAGE_ID else [t])
  return out


def vero(vero_dir):
  """Vero's (chartqa utils module, extract_final_answer). chartqa/utils.py imports answer_parsing (the CoT / LLM-judge
  path, never called by chartqa_process_results), so a stub that raises on use stands in for it, as in score.py."""
  if str(vero_dir) not in sys.path:
    sys.path.insert(0, str(vero_dir))
  stub = types.ModuleType('lmms_eval.tasks._task_utils.answer_parsing')

  def not_used(*_a, **_k):
    raise RuntimeError('extract_answer_from_response is the CoT path; chartqa_reasoning does not use it')
  stub.extract_answer_from_response = not_used
  sys.modules['lmms_eval.tasks._task_utils.answer_parsing'] = stub
  from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer  # pylint: disable=import-outside-toplevel,import-error
  from lmms_eval.tasks.chartqa import utils  # pylint: disable=import-outside-toplevel,import-error
  return utils, extract_final_answer


def ended_with_eos(token_ids, eos_id):
  """True only when the last generated token is the end token. vLLM keeps a stop token in the output's token_ids (only
  the decoded text may leave it out), so a generation stopped for any other reason, or cut at the length limit, ends
  on some other token and gets no format credit, whatever finish_reason / stop_reason say."""
  return bool(token_ids) and int(token_ids[-1]) == int(eos_id)


def score_row(row, fmt, chartqa, extract):
  """row: type, answer, question, text, finish_reason. Returns pred, correct, format_valid, truncated."""
  text = row.get('text') or ''
  plain = text[:-len(EOS)] if text.endswith(EOS) else text
  metrics = chartqa.chartqa_process_results(dict(type=row['type'], answer=row['answer'], question=row['question']), [plain])
  ended = row.get('ended_with_eos') is True   # the engine's last token, as serve_run.py recorded it; unrecorded: no credit
  return dict(pred=extract(plain), correct=metrics['relaxed_overall'] == 1.0, format_valid=ended and bool(fmt.parse(text).valid),
              truncated=row.get('finish_reason') == 'length')


def other_index(digests, i):
  """An index whose image differs from image i's (several ChartQA questions share one chart), starting half the list
  away; None when every image is the same."""
  n = len(digests)
  for step in range(n // 2, n // 2 + n):
    j = (i + step) % n
    if digests[j] != digests[i]:
      return j
  return None


def distribution_gap(a, b):
  """How far apart two greedy decodes of the SAME prompt ids are. a, b: {'token_ids': [...], 'top': [[(token id,
  log-prob), ...] per position]}. Returns {'gap', 'positions', 'same_tokens'}.

  Positions are compared while both decodes have chosen the same tokens so far (their context is then identical), the
  first position where they choose differently included. gap is the largest absolute log-prob difference there, over
  the tokens both top-k lists hold with a FINITE log-probability (a -inf or NaN candidate is dropped before anything is
  subtracted: -inf minus -inf would read as no difference; a token at the edge of the top-k may be in one list only:
  that alone is no difference); inf when a compared position shares no such token. ValueError when log-probabilities
  are missing, or a chosen token's is not a finite number."""
  finite_top = []
  for d in (a, b):
    if not d['token_ids'] or len(d['top']) != len(d['token_ids']) or not all(d['top']):
      raise ValueError('a decode without log-probabilities for every generated token')
    lists = [{int(t): float(v) for t, v in pos if math.isfinite(float(v))} for pos in d['top']]
    if any(int(t) not in kept for t, kept in zip(d['token_ids'], lists)):
      raise ValueError('a decode whose chosen token has no finite log-probability')
    finite_top.append(lists)
  gap, positions, same = 0.0, 0, len(a['token_ids']) == len(b['token_ids'])
  for j, (ta, tb) in enumerate(zip(a['token_ids'], b['token_ids'])):
    da, db = finite_top[0][j], finite_top[1][j]
    common = set(da) & set(db)
    positions += 1
    gap = max(gap, max(abs(da[t] - db[t]) for t in common)) if common else float('inf')
    if ta != tb:
      same = False
      break
  return dict(gap=gap, positions=positions, same_tokens=same)


SLOT_ORDERS = (('real', 'control', 'other'), ('other', 'real', 'control'), ('control', 'other', 'real'))


def evidence_slots(i):
  """The order of the three requests of evidence question i (real image, real image again, other image): it rotates
  from question to question, so the other image never always sits in the same slot of the batch."""
  return SLOT_ORDERS[i % len(SLOT_ORDERS)]


def image_evidence(real, control, other, threshold=GAP, factor=NOISE_FACTOR):
  """{'control', 'other' (gaps), 'control_same_tokens', 'other_same_tokens', 'positions', 'consumed', 'why'}.

  real / control: the same request twice (what a repeat alone changes: 0 on a deterministic engine). other: the same
  prompt ids with another image. The image counts as consumed when the other image moves the output distribution by at
  least `threshold` AND by at least `factor` times what the repeat moved it, measured over tokens both top-k lists hold.
  A pair of decodes whose top-k lists share no token at a compared position (gap inf) allows no conclusion: for the
  repeat, and also for the other image, where it looks more like a request routed to the wrong slot or a broken
  log-probability than like an image the model read."""
  try:
    c, o = distribution_gap(real, control), distribution_gap(real, other)
  except ValueError as e:   # e.g. a chosen token without a finite log-probability: no evidence
    return dict(control=None, other=None, control_same_tokens=None, other_same_tokens=None, positions=0, consumed=False,
                why=f'no comparison possible: {e}')
  if c['gap'] == float('inf'):
    why = 'the same image twice gave unrelated outputs: no conclusion possible'
  elif o['gap'] == float('inf'):
    why = 'the other image gave top-k lists with no token in common with the real image\'s: no conclusion possible'
  elif o['gap'] < max(threshold, factor * c['gap']):
    why = (f"another image moved the output distribution by {o['gap']:.3g}, a repeat of the same image by {c['gap']:.3g}: "
           'the model did not demonstrably use the image')
  else:
    why = 'ok'
  return dict(control=c['gap'], other=o['gap'], control_same_tokens=c['same_tokens'], other_same_tokens=o['same_tokens'],
              positions=o['positions'], consumed=why == 'ok', why=why)


def finite(value):
  """A gap for JSON and result tokens: the number, or the text 'inf'."""
  return value if value != float('inf') else 'inf'


def aggregate(rows, seconds):
  """rows: generation rows with their 'score'. Counts, means and the tokens for the result line (without a prefix)."""
  n = len(rows)
  human = [r for r in rows if r['type'] == HUMAN]
  aug = [r for r in rows if r['type'] == AUGMENTED]
  count = lambda xs, k: sum(1 for r in xs if r['score'][k])  # noqa: E731
  tokens = sum(r['completion_tokens'] for r in rows)
  out = dict(total=n, correct=count(rows, 'correct'), human=len(human), human_correct=count(human, 'correct'),
             augmented=len(aug), augmented_correct=count(aug, 'correct'), truncated=count(rows, 'truncated'),
             format_valid=count(rows, 'format_valid'), completion_tokens=tokens,
             mean_completion_tokens=tokens / n if n else None, seconds=seconds,
             tokens_per_second=tokens / seconds if seconds else None)
  out['tokens'] = [f"acc={out['correct']}/{n}", f"human={out['human_correct']}/{out['human']}",
                   f"aug={out['augmented_correct']}/{out['augmented']}", f"trunc={out['truncated']}",
                   f"valid={out['format_valid']}", f"tokens_mean={out['mean_completion_tokens']:.0f}" if n else 'tokens_mean=na',
                   f"tok_s={out['tokens_per_second']:.0f}" if seconds else 'tok_s=na']
  return out


def main(argv):
  if len(argv) != 7 or argv[1] != 'score':
    print(__doc__, file=sys.stderr)
    return 2
  gen, meta, vero_dir, prompts, prefix = argv[2:7]
  sys.path.insert(0, prompts)
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  chartqa, extract = vero(vero_dir)
  rows = [json.loads(l) for l in Path(gen).read_text().splitlines() if l.strip()]
  for r in rows:
    r['score'] = score_row(r, fmt, chartqa, extract)
  summary = aggregate(rows, json.loads(Path(meta).read_text())['generate_seconds'])
  Path(f'{prefix}.scored.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
  Path(f'{prefix}.summary.json').write_text(json.dumps(summary, indent=1) + '\n')
  print(' '.join(summary['tokens']))
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
