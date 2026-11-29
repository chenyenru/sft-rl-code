"""Combine one label's Codeforces chunk summaries into its result (TPU host, plain python3; the controller reads only the
printed line, a few KB). Reads <out>/chunk-*.json and <out>/conversion-*.json with one gcloud call each (or from a local
directory), writes <out>/summary.json and prints SUMMARY <json>, or INCOMPLETE / GRADER_ERRORS / INVALID / PROTOCOL_MISMATCH
<json> (the launcher fails the attempt on any line but SUMMARY). INVALID: a chunk summary of another label, a repeated chunk,
a chunk holding other problems than idx % chunks puts there, or counts that do not reconcile.

  python3 aggregate_code.py <out> <label> <protocol.json> <problems.jsonl> <checkpoint>

Every chunk summary and every conversion record must name <checkpoint> (the label's), and every chunk's samples file
(chunk-NN.<sha12>.jsonl.gz, named in its summary) must be in <out>; otherwise INVALID, and no summary.json is written.

pass@1 = mean over samples of passing every official test (= mean over problems of passes/n), standard error over problems;
pass@k for k = 1..n (unbiased estimator; pass@n = share of problems with a passing sample); format-valid and truncation
rates; per-status counts; pass@1 and pass@n by rating band (rating // 400 * 400, as split.py's strata). The "benchmarks"
block repeats the headline numbers under the math aggregate's keys (accuracy, pass_at_n, ...).
"""
import glob
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

STATUSES = ('passed', 'wrong_output', 'timeout', 'execution_error', 'no_program')


def cat(pattern):
  """Every JSON object in the files matching pattern (gs:// through one gcloud call, else the local filesystem)."""
  if pattern.startswith('gs://'):
    r = subprocess.run(['gcloud', 'storage', 'cat', pattern], capture_output=True, text=True, timeout=600)
    if r.returncode:
      return []
    s = r.stdout
  else:
    s = '\n'.join(Path(f).read_text() for f in sorted(glob.glob(pattern)))
  dec, i, objs = json.JSONDecoder(), 0, []
  while i < len(s):
    while i < len(s) and s[i].isspace():
      i += 1
    if i < len(s):
      o, i = dec.raw_decode(s, i)
      objs.append(o)
  return objs


def put(text, dest):
  if dest.startswith('gs://'):
    subprocess.run(['gcloud', 'storage', 'cp', '-q', '-', dest], input=text, text=True, timeout=300, check=True)
  else:
    Path(dest).write_text(text)


def pass_at_k(n, c, k):
  """Unbiased pass@k from n samples with c passing (Chen et al. 2021)."""
  return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_se(xs):
  m = sum(xs) / len(xs)
  se = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) if len(xs) > 1 else 0.0
  return m, se


def band(rating):
  return str(rating // 400 * 400) if isinstance(rating, int) else 'unrated'


def chunk_problem(p, c, problems, protocol):
  """Why chunk c's summary is inconsistent (its problems are not idx % chunks == c, a problem lacks n samples, or its counts do
  not reconcile with its per-problem rows and statuses), or None."""
  n = protocol['n']
  pp = p['per_problem']
  if set(pp) != {pid for pid, r in problems.items() if r['idx'] % protocol['chunks'] == c}:
    return 'other problems than idx % chunks'
  if any(len(v) != 4 or v[2] != n or not 0 <= v[0] <= n or not 0 <= v[1] <= n or not 0 <= v[3] <= n for v in pp.values()):
    return f'a problem without {n} samples or with counts out of range'
  sums = [sum(v[i] for v in pp.values()) for i in range(4)]   # passed, valid, samples, truncated
  st = p['statuses']
  if any(not isinstance(st.get(k, 0), int) or st.get(k, 0) < 0 for k in STATUSES):
    return f'status counts that are not counts: {st}'
  if not (p['samples'] == sums[2] == sum(st.get(k, 0) for k in STATUSES) == n * len(pp) and p['passed'] == st.get('passed') == sums[0]
          and p['valid'] == sums[1] and p['truncated'] == sums[3] and 0 <= p['passed_and_valid'] <= min(p['passed'], p['valid'])):
    return f'counts do not reconcile: samples {p["samples"]}, passed {p["passed"]}, statuses {st}, per-problem sums {sums}'
  return None


def summarize(label, parts, protocol, problems, conversion=(), checkpoint=None, samples_files=None):
  """(kind, summary): kind is SUMMARY, INCOMPLETE, GRADER_ERRORS or INVALID. parts = the chunk summaries; checkpoint, when
  given, must be the one every chunk and conversion record names; samples_files, when given, the names of the samples files
  in the output, which must hold every chunk's."""
  chunks = {p['chunk']: p for p in parts}
  others = sorted({str(p.get('label')) for p in parts} - {label})
  if others or len(chunks) != len(parts) or set(chunks) - set(range(protocol['chunks'])):
    return 'INVALID', dict(label=label, other_labels=others, chunk_summaries=len(parts), distinct_chunks=sorted(chunks))
  missing = sorted(set(range(protocol['chunks'])) - set(chunks))
  if missing:
    return 'INCOMPLETE', dict(label=label, missing_chunks=missing)
  errors = sum(p.get('grader_errors', 0) for p in chunks.values())
  if errors:
    return 'GRADER_ERRORS', dict(label=label, grader_errors=errors, chunks=sorted(c for c, p in chunks.items() if p.get('grader_errors')))
  per_problem = {pid: v for p in chunks.values() for pid, v in p['per_problem'].items()}
  n = protocol['n']
  short = sorted(pid for pid in problems if per_problem.get(pid, [0, 0, 0])[2] != n)
  extra = sorted(set(per_problem) - set(problems))
  if short or extra:
    return 'INCOMPLETE', dict(label=label, problems_without_n_samples=short[:10], unknown_problems=extra[:10])
  if checkpoint is not None:
    others = sorted(({str(p.get('checkpoint')) for p in chunks.values()} | {str(c.get('checkpoint')) for c in conversion}) - {checkpoint})
    metadata = sorted({str(c.get('checkpoint_metadata_sha256')) for c in conversion})   # one checkpoint, not one replaced in place
    if others or not conversion or len(metadata) != 1:
      return 'INVALID', dict(label=label, expected_checkpoint=checkpoint, other_checkpoints=others, conversions=len(conversion),
                             checkpoint_metadata_sha256=metadata)
  if samples_files is not None:
    lost = sorted(c for c, p in chunks.items() if p.get('jsonl_gz') not in samples_files)
    if lost:
      return 'INVALID', dict(label=label, chunks_without_their_samples_file=lost)
  bad = sorted(c for c, p in chunks.items() if chunk_problem(p, c, problems, protocol))
  if bad:
    return 'INVALID', dict(label=label, chunks_that_do_not_reconcile=bad, why={c: chunk_problem(chunks[c], c, problems, protocol)
                                                                               for c in bad[:3]})
  keys = ('samples', 'passed', 'valid', 'passed_and_valid', 'truncated', 'eos_appended', 'completion_tokens')
  tot = {k: sum(p.get(k, 0) for p in chunks.values()) for k in keys}
  statuses = {k: sum(p['statuses'].get(k, 0) for p in chunks.values()) for k in STATUSES}
  pids = list(problems)   # problems.jsonl order
  p1, p1_se = mean_se([per_problem[pid][0] / n for pid in pids])
  pass_at = {}
  for k in range(1, n + 1):
    m, se = mean_se([pass_at_k(n, per_problem[pid][0], k) for pid in pids])
    pass_at[str(k)] = dict(mean=m, se=se)
  bands = {}
  for pid in pids:
    bands.setdefault(band(problems[pid]['rating']), []).append(per_problem[pid][0])
  by_rating = {b: dict(problems=len(cs), pass_at_1=sum(cs) / (n * len(cs)), pass_at_n=sum(1 for c in cs if c) / len(cs))
               for b, cs in sorted(bands.items(), key=lambda kv: (kv[0] == 'unrated', int(kv[0]) if kv[0] != 'unrated' else 0))}
  s = tot['samples']
  reasons = {}
  for p in chunks.values():
    for r, c in p.get('invalid_reasons', {}).items():
      reasons[r] = reasons.get(r, 0) + c
  source = sorted({r['source'] for r in problems.values()})
  headline = dict(problems=len(pids), samples=s, samples_per_problem=n, accuracy=p1, accuracy_se=p1_se,
                  pass_at_n=pass_at[str(n)]['mean'], pass_at_n_se=pass_at[str(n)]['se'],
                  all_n_correct=sum(1 for pid in pids if per_problem[pid][0] == n) / len(pids),
                  format_valid=tot['valid'] / s, truncated=tot['truncated'] / s, mean_completion_tokens=tot['completion_tokens'] / s)
  return 'SUMMARY', dict(
      label=label, problems=len(pids), samples=s, samples_per_problem=n,
      pass_at_1=p1, pass_at_1_se=p1_se, pass_at=pass_at, format_valid=tot['valid'] / s, truncated=tot['truncated'] / s,
      passed_and_valid=tot['passed_and_valid'] / s, mean_completion_tokens=tot['completion_tokens'] / s,
      eos_appended=tot['eos_appended'], statuses=statuses, by_rating=by_rating,
      benchmarks={'+'.join(source): headline},
      invalid_reasons=dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]),
      protocol_sha256=sorted({p['protocol_sha256'] for p in chunks.values()}),
      commits=sorted({str(p.get('commit')) for p in chunks.values()}),
      judge=sorted({json.dumps(p.get('judge'), sort_keys=True) for p in chunks.values()}),
      conversion=[{k: c.get(k) for k in ('checkpoint', 'checkpoint_metadata_sha256', 'converted', 'kept_prefixes', 'max_abs_diff',
                                         'tensors_differing')} for c in conversion][:1],
      conversion_checkpoints=sorted({str(c.get('checkpoint')) for c in conversion}),
      per_problem=per_problem)


def names(pattern):
  """Base names of the objects or files matching pattern."""
  if pattern.startswith('gs://'):
    r = subprocess.run(['gcloud', 'storage', 'ls', pattern], capture_output=True, text=True, timeout=600)
    return {line.rsplit('/', 1)[-1] for line in r.stdout.splitlines() if line.strip()} if r.returncode == 0 else set()
  return {Path(f).name for f in glob.glob(pattern)}


def main():
  out, label, protocol_path, problems_path, checkpoint = sys.argv[1:6]
  protocol_bytes = Path(protocol_path).read_bytes()
  protocol = json.loads(protocol_bytes)
  problems = {}
  for line in Path(problems_path).read_text().split('\n'):
    if line.strip():
      r = json.loads(line)
      problems[r['problem_id']] = r
  kind, summary = summarize(label, cat(f'{out}/chunk-*.json'), protocol, problems, cat(f'{out}/conversion-*.json'), checkpoint,
                            names(f'{out}/chunk-*.jsonl.gz'))
  if kind == 'SUMMARY':
    summary['protocol_sha256_expected'] = hashlib.sha256(protocol_bytes).hexdigest()
    if summary['protocol_sha256'] != [summary['protocol_sha256_expected']]:
      kind = 'PROTOCOL_MISMATCH'
      summary = dict(label=label, chunks=summary['protocol_sha256'], expected=summary['protocol_sha256_expected'])
    else:
      put(json.dumps(summary), f'{out}/summary.json')
  print(f'{kind} ' + json.dumps(summary))


if __name__ == '__main__':
  main()
