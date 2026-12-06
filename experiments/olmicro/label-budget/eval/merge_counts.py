#!/usr/bin/env python3
"""Merge the per-region results of a cross-region split OLMicro eval (split_eval.py counts, saved by split_driver.py as
OUT/counts.json; user 2026-12-04 'Yes, merge results') into the protocol's per-benchmark scores, as
olmicro_eval.cmd_grade computes them for a single-prefix eval: accuracy = mean over problems of the per-problem fraction
correct, SE = sample std (ddof 1) over problems / sqrt(problems), plus correct/samples, truncation %, format-valid % and
mean new tokens.

Each shard is taken from exactly one region: the first OUT given that has it. Both inputs must agree on label,
protocol (schema and sha256), benchmark file, revision and shard count, and a shard present in both must have the same
request ids (ids_sha256). The merged shards must be every shard, with each benchmark's problems and samples complete.

  merge_counts.py OUT_A OUT_B MERGE_DIR [--protocol FILE]   -> MERGE_DIR/result.json, MERGE_DIR/result.txt (one
                                                              EVAL_DONE-style line)
--protocol: the protocol the counts were made under (default protocol.json beside this file, the OLMicro one; the
Qwen2.5-7B-Instruct split eval passes protocol-qwen25-7b-instruct.json).
"""
import hashlib
import json
import os
import pathlib
import sys

import numpy as np

AGREE = ('schema', 'label', 'protocol', 'protocol_sha256', 'benchmark_file_sha256', 'revision', 'shards_total')
PROTO = pathlib.Path(__file__).resolve().parent / 'protocol.json'   # must be the protocol the counts were made under
if len(sys.argv) == 6 and sys.argv[4] == '--protocol':
  PROTO = pathlib.Path(sys.argv[5]).resolve()
  del sys.argv[4:]
_P = json.loads(PROTO.read_text())
BENCH = {b: (v['problems'], v['n']) for b, v in _P['benchmarks'].items()}
PROTO_SHA = hashlib.sha256(PROTO.read_bytes()).hexdigest()


def load(d):
  p = pathlib.Path(d) / 'counts.json'
  return json.loads(p.read_text()) if p.exists() else None


def merge(inputs):
  inputs = [(d, c) for d, c in inputs if c is not None]
  if not inputs:
    raise SystemExit('no counts.json in either OUT')
  base = inputs[0][1]
  for d, c in inputs[1:]:
    bad = [k for k in AGREE if c.get(k) != base.get(k)]
    if bad:
      raise SystemExit(f'{d}: counts disagree with {inputs[0][0]} on {bad}')
  if base['protocol_sha256'] != PROTO_SHA or base['shards_total'] != _P['shards']:
    raise SystemExit(f'counts were made under protocol {base["protocol_sha256"][:12]}, not {PROTO} ({PROTO_SHA[:12]})')
  # the same checkpoint object in each region's own bucket: equal paths after 'gs://BUCKET/'
  ck = {c['checkpoint'].split('/', 3)[3] if c['checkpoint'].count('/') >= 3 else c['checkpoint'] for _, c in inputs}
  if len(ck) != 1:
    raise SystemExit(f'checkpoints differ beyond their regional bucket: {sorted(ck)}')
  n = base['shards_total']
  chosen = {}
  for d, c in inputs:
    for s, sh in c['shards'].items():
      s = int(s)
      if s in chosen:
        if chosen[s][2]['ids_sha256'] != sh['ids_sha256']:
          raise SystemExit(f'shard {s}: request ids differ between {chosen[s][0]} and {d}')
        continue
      chosen[s] = (d, c, sh)
  if sorted(chosen) != list(range(n)):
    raise SystemExit(f'shards {sorted(chosen)} do not cover all {n}')
  per = {}
  for s in range(n):
    for b, probs in chosen[s][2]['per'].items():
      for pid, v in probs.items():
        acc = per.setdefault(b, {}).setdefault(pid, [0, 0, 0, 0, 0])
        for i in range(5):
          acc[i] += v[i]
  summary = {}
  for b, (problems, k) in BENCH.items():
    rows = per.get(b, {})
    if len(rows) != problems or any(v[1] != k for v in rows.values()):
      raise SystemExit(f'{b}: {len(rows)} problems (want {problems}) or not {k} samples each')
    vals = list(rows.values())
    samples = sum(v[1] for v in vals)
    # olmicro_eval.cmd_grade's arithmetic (numpy mean/std of per-problem fractions; percentages as 100 * fraction), so
    # the same samples round the same (up to the order of the per-problem values inside numpy's sum)
    acc = np.array([v[0] / v[1] for v in vals])
    summary[b] = dict(accuracy=round(100 * float(acc.mean()), 2),
                      se=round(100 * float(acc.std(ddof=1) / np.sqrt(len(acc))), 2),
                      correct=int(sum(v[0] for v in vals)), samples=samples, problems=len(acc),
                      truncated=round(100 * float(sum(v[2] for v in vals) / samples), 1),
                      format_valid=round(100 * float(sum(v[3] for v in vals) / samples), 1),
                      mean_new_tokens=round(float(sum(v[4] for v in vals) / samples)))
  if set(per) != set(BENCH):
    raise SystemExit(f'unexpected benchmarks {sorted(set(per) - set(BENCH))}')
  sources = {}
  for s in range(n):
    d, c, sh = chosen[s]
    src = sources.setdefault(d, dict(prefix=c['prefix'], checkpoint=c['checkpoint'], key=c['key'], shards=[]))
    src['shards'].append(s)
  return dict(label=base['label'], protocol=base['protocol'], protocol_sha256=base['protocol_sha256'],
              revision=base['revision'], merged_from=sources, summary=summary,
              gen=dict(new_tokens=sum(chosen[s][2]['meta']['new_tokens'] for s in range(n)), shards=n,
                       tp=sorted({chosen[s][2]['meta']['tp'] for s in range(n)})))


def main():
  if len(sys.argv) != 4:
    raise SystemExit(__doc__)
  a, b, out = sys.argv[1:]
  r = merge([(a, load(a)), (b, load(b))])
  od = pathlib.Path(out)
  od.mkdir(parents=True, exist_ok=True)
  tag = f'.tmp{os.getpid()}'   # two drivers may merge at once: each writes its own temp file, then renames
  (od / f'result.json{tag}').write_text(json.dumps(r, indent=1))
  (od / f'result.json{tag}').rename(od / 'result.json')
  short = {k: f"{v['accuracy']}+-{v['se']} ({v['correct']}/{v['samples']}) trunc {v['truncated']}%"
           for k, v in r['summary'].items()}
  line = f"EVAL_DONE label={r['label']} merged " + json.dumps(short, separators=(',', ':'))
  (od / f'result.txt{tag}').write_text(line + '\n')
  (od / f'result.txt{tag}').rename(od / 'result.txt')
  print(line)


if __name__ == '__main__':
  main()
