#!/usr/bin/env python3
"""Per-problem outcomes of the base-difficulty evals (build_difficulty_protocol.py), packed for a capped read-back.

Runs on a TPU VM in the bucket's region (the controller makes no Cloud Storage call). Two steps, each one SSH read:
  python3 difficulty_summary.py pack --schema S --n 4 --max-new 16384 --out FILE LABEL=PREFIX [LABEL=PREFIX ...]
      reads PREFIX/result.json and PREFIX/records.jsonl.gz of every partition (olmicro_eval.cmd_grade's output; mh_eval
      grades the same way) with `gcloud storage cat`, checks them, writes FILE (base64 of the gzipped table) and prints
        DIFFSUM <sha256 of the table> <base64 length> <chunks>
      else DIFFSUM_FAIL <why>.
  python3 difficulty_summary.py chunk FILE I
      prints DIFFCHUNK I <characters I*CHUNK .. (I+1)*CHUNK of FILE>, under the harness's 64 KB per SSH read, else
      DIFFCHUNK_FAIL <why> (a failed read is simply repeated; only DIFFSUM lines are pack statuses).
difficulty_merge.py (controller) reassembles the chunks, checks the length and sha256, and joins with the pool.

The table is tab-separated: a first line '#meta {json}' with each label's checkpoint and protocol_sha256 from its
result.json (the merge checks them against the build manifest), a header line, then one row per problem:
  problem_id  label  correct  finished  format_valid  new_tokens
correct / finished / format_valid hold one 0/1 character per sample in sample order (e.g. 1001); new_tokens the
samples' completion lengths, comma-joined. Python 3 standard library only.
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
import math
import pathlib
import subprocess
import sys

HEADER = ('problem_id', 'label', 'correct', 'finished', 'format_valid', 'new_tokens')
CHUNK = 60000   # characters per DIFFCHUNK line (the harness caps an SSH read at 64 KB)


def cat(url):
  r = subprocess.run(['gcloud', 'storage', 'cat', url], capture_output=True, timeout=1800, check=False)
  if r.returncode:
    raise RuntimeError(f'cat {url}: rc {r.returncode} {r.stderr.decode(errors="replace")[-300:]}')
  return r.stdout


def strict_bool(x, what):
  if not isinstance(x, bool):
    raise RuntimeError(f'{what}: {x!r} is not a bool')
  return x


def strict_int(x, what):
  if isinstance(x, bool) or not isinstance(x, int):
    raise RuntimeError(f'{what}: {x!r} is not an int')
  return x


def partition_rows(label, prefix, schema, n, max_new):
  """(rows, identity) of one partition, every record checked against the grader's own invariants and its result.json."""
  res = json.loads(cat(f'{prefix}/result.json'))
  if res.get('label') != label or res.get('protocol') != schema:
    raise RuntimeError(f'{prefix}/result.json: label {res.get("label")!r} protocol {res.get("protocol")!r}')
  summ = res['summary']
  if len(summ) != 1:
    raise RuntimeError(f'{label}: {len(summ)} benchmarks in result.json, want 1')
  bench, want = next(iter(summ.items()))
  per = {}
  with gzip.open(io.BytesIO(cat(f'{prefix}/records.jsonl.gz')), 'rt') as f:
    for line in f:
      if not line.strip():
        continue
      r = json.loads(line)
      pid = r['problem_id']
      k = strict_int(r['sample'], f'{label} sample')
      if not (isinstance(pid, str) and pid) or r['id'] != f'{pid}#{k}' or r['benchmark'] != bench:
        raise RuntimeError(f'{label}: record {r.get("id")!r} has another id, problem or benchmark')
      if not 0 <= k < n or k in per.setdefault(pid, {}):
        raise RuntimeError(f'{label}: sample {k} of {pid} out of range or repeated')
      fin = strict_bool(r['finished'], f'{label} finished')
      cor = strict_bool(r['correct'], f'{label} correct')
      fv = strict_bool(r['format_valid'], f'{label} format_valid')
      nt = strict_int(r['new_tokens'], f'{label} new_tokens')
      # olmicro_eval: correct and format_valid need a finished sample; a finished one has 1..max_new tokens, a truncated
      # one exactly max_new
      if (cor or fv) and not fin or not (1 <= nt <= max_new) or (not fin and nt != max_new):
        raise RuntimeError(f'{label}: {r["id"]} finished={fin} correct={cor} format_valid={fv} new_tokens={nt}')
      per[pid][k] = (cor, fin, fv, nt)
  samples = [s for v in per.values() for s in v.values()]
  strict_int(want.get('problems'), f'{label} result.json problems')
  strict_int(want.get('samples'), f'{label} result.json samples')
  if len(per) != want['problems'] or len(samples) != want['samples'] or any(len(v) != n for v in per.values()):
    raise RuntimeError(f'{label}: {len(per)} problems / {len(samples)} samples, result.json says '
                       f"{want['problems']} / {want['samples']}, or a problem lacks one of its {n} samples")
  mean = lambda xs: sum(xs) / len(xs)   # noqa: E731
  got = dict(correct=sum(s[0] for s in samples), truncated=round(100 * mean([not s[1] for s in samples]), 1),
             format_valid=round(100 * mean([s[2] for s in samples]), 1),
             mean_new_tokens=round(mean([s[3] for s in samples])))
  # the grader rounds numpy means: allow one unit in the last place it kept
  tol = dict(correct=0, truncated=0.11, format_valid=0.11, mean_new_tokens=1)
  num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)  # noqa: E731
  if any(not num(want.get(k)) or abs(got[k] - want[k]) > tol[k] for k in got):
    raise RuntimeError(f'{label}: records give {got}, result.json {[want.get(k) for k in got]}')
  rows = []
  for pid in sorted(per):
    s = [per[pid][k] for k in range(n)]
    rows.append('\t'.join((pid, label, ''.join('01'[x[0]] for x in s), ''.join('01'[x[1]] for x in s),
                           ''.join('01'[x[2]] for x in s), ','.join(str(x[3]) for x in s))))
  return rows, dict(checkpoint=res.get('checkpoint'), protocol_sha256=res.get('protocol_sha256'), prefix=prefix)


def cmd_pack(a):
  meta, rows = {}, []
  for spec in a.parts:
    label, prefix = spec.split('=', 1)
    if label in meta:
      raise RuntimeError(f'label {label} given twice')
    r, meta[label] = partition_rows(label, prefix.rstrip('/'), a.schema, a.n, a.max_new)
    rows += r
  pids = [l.split('\t', 1)[0] for l in rows]
  if len(set(pids)) != len(pids):
    raise RuntimeError('a problem appears in two partitions')
  table = ('#meta ' + json.dumps(meta, sort_keys=True) + '\n' + '\t'.join(HEADER) + '\n' + '\n'.join(rows) + '\n').encode()
  b64 = base64.b64encode(gzip.compress(table, 9)).decode()
  tmp = pathlib.Path(str(a.out) + '.tmp')
  tmp.write_text(b64)
  tmp.rename(a.out)
  print(f'DIFFSUM {hashlib.sha256(table).hexdigest()} {len(b64)} {(len(b64) + CHUNK - 1) // CHUNK}', flush=True)


def cmd_chunk(a):
  b64 = pathlib.Path(a.file).read_text()
  if not 0 <= a.index < (len(b64) + CHUNK - 1) // CHUNK:
    raise RuntimeError(f'no chunk {a.index}')
  print(f'DIFFCHUNK {a.index} {b64[a.index * CHUNK:(a.index + 1) * CHUNK]}', flush=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('pack')
  p.add_argument('--schema', required=True)
  p.add_argument('--n', type=int, required=True)
  p.add_argument('--max-new', type=int, required=True)
  p.add_argument('--out', type=pathlib.Path, required=True)
  p.add_argument('parts', nargs='+', help='LABEL=PREFIX')
  c = sub.add_parser('chunk')
  c.add_argument('file')
  c.add_argument('index', type=int)
  a = ap.parse_args()
  try:
    {'pack': cmd_pack, 'chunk': cmd_chunk}[a.cmd](a)
  except Exception as e:  # pylint: disable=broad-except
    tag = 'DIFFSUM_FAIL' if a.cmd == 'pack' else 'DIFFCHUNK_FAIL'
    print(f'{tag} {type(e).__name__}: {str(e)[-400:]}', flush=True)
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main())
