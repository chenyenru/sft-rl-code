#!/usr/bin/env python3
"""Response metrics of one finished OLMicro eval, from its graded records (user 2026-12-13: 'for the eval, record these
metrics also': self-BLEU, distinct-4, format ok, truncated, loops, tokens right / wrong, tokens per correct, after first
right answer, switch, rescued / lost, first answer at; entropy, opening entropy, self-perplexity and KL from base need a
scoring pass and are not computed here).

Runs on a TPU host in the eval's region (the controller makes no Cloud Storage call): it copies PREFIX/records.jsonl.gz
(olmicro_eval.cmd_grade's rows: id, benchmark, problem_id, sample, finished, new_tokens, text, format_valid, correct),
computes the metrics, writes OUT/metrics.json (create-once: an existing one is left as it is; OUT is a separate
prefix, so the eval's own prefix never changes) and prints one line
  METRICS label=<label> {benchmark: {...short...}}
Definitions (all per benchmark; '≈' = token positions estimated as new_tokens x char offset / len(text)):
  self_bleu         mean over problems with >= 2 samples of the mean BLEU-4 of each sample against that problem's other
                    samples (word tokens, first SELF_BLEU_WORDS words, clipped multi-reference counts, add-one smoothing
                    for n > 1, brevity penalty against the closest reference length); None for n = 1
  distinct4         mean over samples of unique word 4-grams / word 4-grams in that sample (samples under 4 words
                    are left out; a hypothesis under 4 words gets self-BLEU 0)
  format_ok         % samples with format_valid; truncated: % samples not finished
  loops             % samples whose last LOOP_TAIL_WORDS words (at least LOOP_MIN_WORDS) have distinct-4 below LOOP_DISTINCT
  loops_in_truncated % of the truncated samples that loop
  tokens_right / tokens_wrong   mean new_tokens of correct / incorrect samples
  tokens_per_correct            all new_tokens of the benchmark / its correct samples
  candidates        every \\boxed{...} in the completion, in order (shared_format.boxed_contents), each graded alone with
                    shared_format.grade_math('\\boxed{c}', [gold]) (Math-Verify, as the final answer is)
  answered          % samples with at least one candidate
  first_answer_at   ≈ mean token position where the first candidate starts (samples with one)
  after_first_right ≈ mean tokens generated after the end of the first correct candidate, over correct samples that
                    have one
  switch            % samples (with >= 2 candidates) whose candidates hold >= 2 different answers (by normalized text)
  rescued / lost    % samples whose first candidate is wrong and the graded answer right / first candidate right and
                    the graded answer wrong (over all samples; a truncated sample scores wrong, as in the protocol, so a
                    truncated sample whose first box was right counts as lost). A candidate whose grading raises counts
                    as wrong; a nested box is graded as Math-Verify extracts it.

  eval_metrics.py all --prefix PREFIX --out OUT --label LABEL --data DIR [--workers 4]     (host)
OUT must be PREFIX with '/olmicro-label-budget/eval/' replaced by '/olmicro-label-budget/eval-metrics/' (same bucket).
  eval_metrics.py local RECORDS.jsonl.gz --data DIR                              (tests, local files)
DIR holds shared_format.py and answers.json ({problem_id: gold answer}).
"""
import argparse
import collections
import gzip
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile

SELF_BLEU_WORDS, LOOP_TAIL_WORDS, LOOP_MIN_WORDS, LOOP_DISTINCT = 1000, 1000, 200, 0.25
EOS_TEXT = '<|endoftext|>'


def ngrams(ws, n):
  return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def distinct(ws, n=4):
  g = ngrams(ws, n)
  return len(set(g)) / len(g) if g else None


def loops(text):
  ws = text.split()[-LOOP_TAIL_WORDS:]
  if len(ws) < LOOP_MIN_WORDS:
    return False
  d = distinct(ws, 4)
  return d is not None and d < LOOP_DISTINCT


def bleu(hyp, refs, n_max=4):
  """BLEU-4 of word list hyp against word lists refs (clipped counts over refs, add-one smoothing for n > 1)."""
  if not hyp or not refs:
    return 0.0
  logs = []
  for n in range(1, n_max + 1):
    h = collections.Counter(ngrams(hyp, n))
    total = sum(h.values())
    if total == 0:
      return 0.0
    best = collections.Counter()
    for r in refs:
      for g, c in collections.Counter(ngrams(r, n)).items():
        if c > best[g]:
          best[g] = c
    match = sum(min(c, best[g]) for g, c in h.items())
    if n == 1:
      if match == 0:
        return 0.0
      logs.append(math.log(match / total))
    else:
      logs.append(math.log((match + 1) / (total + 1)))
  ref_len = min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]
  bp = 1.0 if len(hyp) > ref_len else math.exp(1 - ref_len / max(1, len(hyp)))
  return bp * math.exp(sum(logs) / n_max)


def self_bleu(texts):
  if len(texts) < 2:
    return None
  ws = [t.split()[:SELF_BLEU_WORDS] for t in texts]
  return sum(bleu(ws[i], ws[:i] + ws[i + 1:]) for i in range(len(ws))) / len(ws)


def norm_answer(s):
  s = re.sub(r'\\(?:left|right)(?![A-Za-z])|\\[!,;:]', '', s)   # \left( but not \leftarrow (Codex c20261213-084521)
  s = re.sub(r'\s+', '', s).rstrip('.')
  return s.replace('dfrac', 'frac').replace('tfrac', 'frac')


def candidates(text, fmt):
  """[(start, end, content)] of every closed \\boxed{...} in text, in order."""
  out = []
  for m in fmt.BOXED.finditer(text):
    depth, i = 1, m.end()
    while i < len(text) and depth:
      depth += {'{': 1, '}': -1}.get(text[i], 0)
      i += 1
    if depth == 0:
      out.append((m.start(), i, text[m.end():i - 1]))
  return out


def tok_at(rec, char_pos):
  n = len(rec['text'])
  return round(rec['new_tokens'] * char_pos / n) if n else 0


def mean(xs):
  xs = [x for x in xs if x is not None]
  return sum(xs) / len(xs) if xs else None


def pct(flags):
  flags = list(flags)
  return 100.0 * sum(1 for f in flags if f) / len(flags) if flags else None


def compute(recs, answers, fmt, grade_many):
  """{benchmark: metrics}. grade_many([(content, gold)]) -> [bool] (Math-Verify, in worker processes on the host)."""
  cands = {r['id']: candidates(r['text'], fmt) for r in recs}
  keys = sorted({(c[2], answers[r['problem_id']]) for r in recs for c in cands[r['id']]})
  right = dict(zip(keys, grade_many(keys))) if keys else {}
  out = {}
  for b in sorted({r['benchmark'] for r in recs}):
    rs = [r for r in recs if r['benchmark'] == b]
    by_pid = collections.defaultdict(list)
    for r in rs:
      by_pid[r['problem_id']].append(r)
    first_at, after_right, switch, rescued, lost, answered = [], [], [], [], [], []
    for r in rs:
      cs = cands[r['id']]
      ok = [right[(c[2], answers[r['problem_id']])] for c in cs]
      answered.append(bool(cs))
      rescued.append(bool(cs) and not ok[0] and r['correct'])
      lost.append(bool(cs) and ok[0] and not r['correct'])
      if cs:
        first_at.append(tok_at(r, cs[0][0]))
      if len(cs) >= 2:
        switch.append(len({norm_answer(c[2]) for c in cs}) >= 2)
      if r['correct'] and any(ok):
        after_right.append(r['new_tokens'] - tok_at(r, cs[ok.index(True)][1]))
    trunc = [r for r in rs if not r['finished']]
    n_correct = sum(1 for r in rs if r['correct'])
    sb = [self_bleu([x['text'] for x in v]) for v in by_pid.values()]
    out[b] = dict(
        samples=len(rs), correct=n_correct,
        self_bleu=mean(sb), distinct4=mean(distinct(r['text'].split()) for r in rs),
        format_ok=pct(r['format_valid'] for r in rs), truncated=pct(not r['finished'] for r in rs),
        loops=pct(loops(r['text']) for r in rs), loops_in_truncated=pct(loops(r['text']) for r in trunc),
        tokens_right=mean(r['new_tokens'] for r in rs if r['correct']),
        tokens_wrong=mean(r['new_tokens'] for r in rs if not r['correct']),
        tokens_per_correct=(sum(r['new_tokens'] for r in rs) / n_correct) if n_correct else None,
        answered=pct(answered), first_answer_at=mean(first_at), after_first_right=mean(after_right),
        switch=pct(switch) if switch else None, switch_samples=len(switch),
        rescued=pct(rescued), lost=pct(lost))
  return out


SHORT = (('self_bleu', 3), ('distinct4', 3), ('format_ok', 1), ('truncated', 1), ('loops', 1), ('tokens_right', 0),
         ('tokens_wrong', 0), ('tokens_per_correct', 0), ('after_first_right', 0), ('switch', 1), ('rescued', 1),
         ('lost', 1), ('first_answer_at', 0))


def short(m):
  return {b: {k: (None if v.get(k) is None else round(v[k], d) if d else int(round(v[k]))) for k, d in SHORT}
          for b, v in m.items()}


def _grade_init(data):
  sys.path.insert(0, str(data))
  import shared_format as fmt  # pylint: disable=import-outside-toplevel
  fmt.init_grading_worker()


def _grade_one(task):
  import shared_format as fmt  # pylint: disable=import-outside-toplevel
  content, gold = task
  try:
    return bool(fmt.grade_math('\\boxed{' + content + '}', [gold], eos=EOS_TEXT)['correct'])
  except Exception:  # pylint: disable=broad-except
    return False


def grader(data, workers):
  def grade_many(tasks):
    from concurrent.futures import ProcessPoolExecutor  # pylint: disable=import-outside-toplevel
    import multiprocessing as mp  # pylint: disable=import-outside-toplevel
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=_grade_init,
                             initargs=(str(data),)) as ex:
      return list(ex.map(_grade_one, tasks, chunksize=16))
  return grade_many


def load(records, data):
  sys.path.insert(0, str(data))
  import shared_format as fmt  # pylint: disable=import-outside-toplevel
  with gzip.open(records, 'rt') as f:
    recs = [json.loads(l) for l in f if l.strip()]
  answers = json.loads((pathlib.Path(data) / 'answers.json').read_text())
  missing = {r['problem_id'] for r in recs} - set(answers)
  if missing:
    raise RuntimeError(f'no gold answer for {len(missing)} problems, e.g. {sorted(missing)[:3]}')
  if not recs:
    raise RuntimeError('no records')
  return recs, answers, fmt


def sibling(prefix):
  head, sep, tail = prefix.rstrip('/').rpartition('/olmicro-label-budget/eval/')
  if not sep or not head or not tail:
    raise RuntimeError(f'not an eval prefix: {prefix}')
  return f'{head}/olmicro-label-budget/eval-metrics/{tail}'


def gs(*cmd):
  return subprocess.run(['gcloud', 'storage', *cmd], capture_output=True, text=True, timeout=600)


def cmd_all(a):
  prefix, dest = a.prefix.rstrip('/'), a.out.rstrip('/')
  if dest != sibling(prefix):
    raise RuntimeError(f'OUT must be {sibling(prefix)}')

  def stored():   # the object in the bucket is the result, whoever wrote it (Codex c20261213-084521)
    r = gs('cat', f'{dest}/metrics.json')
    if r.returncode != 0:
      raise RuntimeError(f'metrics.json cannot be read: {r.stderr[-200:]}')
    m = json.loads(r.stdout)
    if m.get('prefix') != prefix or not isinstance(m.get('metrics'), dict) or not m['metrics']:
      raise RuntimeError(f'stored metrics.json is not for {prefix}')
    return m['metrics']
  if gs('ls', f'{dest}/metrics.json').returncode == 0:   # create-once: report the stored one
    print(f"METRICS label={a.label} " + json.dumps(short(stored()), separators=(',', ':')), flush=True)
    return 0
  with tempfile.TemporaryDirectory() as td:
    rec = pathlib.Path(td) / 'records.jsonl.gz'
    r = gs('cp', '-q', f'{prefix}/records.jsonl.gz', str(rec))
    if r.returncode != 0:
      raise RuntimeError(f'cannot copy records: {r.stderr[-300:]}')
    recs, answers, fmt = load(rec, a.data)
    m = compute(recs, answers, fmt, grader(a.data, a.workers))
    out = pathlib.Path(td) / 'metrics.json'
    out.write_text(json.dumps(dict(label=a.label, prefix=prefix, metrics=m,
                                   definitions='eval_metrics.py docstring', version=1), indent=1))
    r = gs('cp', '-q', '--no-clobber', str(out), f'{dest}/metrics.json')
    if r.returncode != 0:
      raise RuntimeError(f'cannot write metrics.json: {r.stderr[-300:]}')
  print(f"METRICS label={a.label} " + json.dumps(short(stored()), separators=(',', ':')), flush=True)
  return 0


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  s = sub.add_parser('all')
  s.add_argument('--prefix', required=True)
  s.add_argument('--out', required=True)
  s.add_argument('--label', required=True)
  s.add_argument('--data', required=True)
  s.add_argument('--workers', type=int, default=4)
  s = sub.add_parser('local')
  s.add_argument('records')
  s.add_argument('--data', required=True)
  s.add_argument('--workers', type=int, default=4)
  a = ap.parse_args()
  os.environ.setdefault('JAX_PLATFORMS', 'cpu')
  try:
    if a.cmd == 'all':
      return cmd_all(a)
    recs, answers, fmt = load(a.records, a.data)
    print(json.dumps(compute(recs, answers, fmt, grader(a.data, a.workers)), indent=1))
    return 0
  except Exception as e:  # pylint: disable=broad-except
    print(f'METRICS_FAIL {type(e).__name__}: {str(e)[:300]}', flush=True)
    return 1


if __name__ == '__main__':
  sys.exit(main())
