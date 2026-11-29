"""Combine one label's chunk summaries into its result (run on a TPU host with plain python3; the controller only reads the
printed line, a few KB). Reads <out>/chunk-*.json and <out>/conversion-*.json with one gcloud call each, writes
<out>/summary.json and prints SUMMARY <json> (or INCOMPLETE <json> when chunks are missing).

Per benchmark (eval/protocol.json "benchmarks"): accuracy = mean over samples (AIME 2026: avg@16), its standard error over
problems, pass@n, all-n-correct, format-valid and truncation rates, mean completion tokens.
"""
import json
import math
import subprocess
import sys

out, label, chunks = sys.argv[1], sys.argv[2], int(sys.argv[3])
PREFIX = {'aime26': 'aime26', 'math500': 'math500', 'gsm8kp': 'gsm8k_platinum', 'omega500': 'omega500'}


def cat(pattern):
  r = subprocess.run(['gcloud', 'storage', 'cat', pattern], capture_output=True, text=True, timeout=600)
  if r.returncode:
    return []
  dec, s, i, objs = json.JSONDecoder(), r.stdout, 0, []
  while i < len(s):
    while i < len(s) and s[i].isspace():
      i += 1
    if i < len(s):
      o, i = dec.raw_decode(s, i)
      objs.append(o)
  return objs


parts = {o['chunk']: o for o in cat(f'{out}/chunk-*.json')}
missing = sorted(set(range(chunks)) - set(parts))
if missing:
  print('INCOMPLETE ' + json.dumps(dict(label=label, missing_chunks=missing)))
  sys.exit(0)
keys = ('samples', 'correct', 'valid', 'correct_and_valid', 'truncated', 'eos_appended', 'timeouts', 'grader_errors', 'completion_tokens')
tot = {k: sum(p.get(k, 0) for p in parts.values()) for k in keys}
if tot['grader_errors']:   # the supervisor fails the attempt on any line but SUMMARY
  bad = sorted(c for c, p in parts.items() if p.get('grader_errors'))
  print('GRADER_ERRORS ' + json.dumps(dict(label=label, grader_errors=tot['grader_errors'], chunks=bad)))
  sys.exit(0)
per_problem = {pid: v for p in parts.values() for pid, v in p['per_problem'].items()}
counts = {}
for p in parts.values():
  for src, c in p['per_source'].items():
    x = counts.setdefault(src, dict.fromkeys(c, 0))
    for k, v in c.items():
      x[k] += v
benchmarks = {}
for src, c in sorted(counts.items()):
  pp = [v for pid, v in per_problem.items() if PREFIX[pid.split('-', 1)[0]] == src]
  acc = [v[0] / v[2] for v in pp]
  mean = sum(acc) / len(acc)
  se = math.sqrt(sum((a - mean) ** 2 for a in acc) / (len(acc) - 1) / len(acc)) if len(acc) > 1 else 0.0
  benchmarks[src] = dict(problems=len(pp), samples=c['samples'], samples_per_problem=c['samples'] // max(len(pp), 1),
                         accuracy=c['correct'] / c['samples'], accuracy_se=se,
                         pass_at_n=sum(1 for v in pp if v[0]) / len(pp), all_n_correct=sum(1 for v in pp if v[0] == v[2]) / len(pp),
                         format_valid=c['valid'] / c['samples'], truncated=c['truncated'] / c['samples'],
                         mean_completion_tokens=c['completion_tokens'] / c['samples'])
reasons = {}
for p in parts.values():
  for r, n in p['invalid_reasons'].items():
    reasons[r] = reasons.get(r, 0) + n
conv = cat(f'{out}/conversion-*.json')
s = tot['samples']
summary = dict(
    label=label, problems=len(per_problem), samples=s, protocol_sha256=sorted({p['protocol_sha256'] for p in parts.values()}),
    benchmarks=benchmarks, format_valid=tot['valid'] / s, truncated=tot['truncated'] / s,
    mean_completion_tokens=tot['completion_tokens'] / s, timeouts=tot['timeouts'], grader_errors=tot['grader_errors'],
    eos_appended=tot['eos_appended'], invalid_reasons=dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]),
    conversion=[{k: c.get(k) for k in ('checkpoint', 'checkpoint_metadata_sha256', 'converted', 'kept_prefixes', 'max_abs_diff',
                                       'tensors_differing')} for c in conv][:1],
    per_problem=per_problem)
p = subprocess.run(['gcloud', 'storage', 'cp', '-q', '-', f'{out}/summary.json'], input=json.dumps(summary), text=True, timeout=300)
small = {k: v for k, v in summary.items() if k != 'per_problem'}
print('SUMMARY ' + json.dumps(small))
