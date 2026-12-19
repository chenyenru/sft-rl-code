"""Full-pool OLMicro SFT data: every olmicro-pool-v1 problem with its R1 trace, in pool (nested-budget) order, trimmed to a
multiple of the 128-row global batch (user 2026-12-06 'do both': an SFT run on the full ~57.8K pool as an extra point
beyond the design's largest budget, B=20K).

build_pool.py wrote sft-b{B}-r1.jsonl only for B in 2K/5K/10K/20K. This writes the same rows for the whole pool:
  - pool order and membership from POOL/pool.parquet (uuid), the trace lines from the pool's source
    (data/openr1-math-sft-gemma-16384-seed0/sft/train.jsonl, row-aligned with its selection.parquet, as build_pool.py
    reads them), unchanged;
  - check: the first 20,000 lines are byte-identical to POOL/sft-b20000-r1.jsonl (so B=20K is a prefix of this file);
  - trim the tail to a multiple of 128 (MaxText repeats the data before batching; epoch ends stay exact).
Writes OUT/sft-full-r1.jsonl (refuses to overwrite) and OUT/summary.json.

  python3 -I build_full_sft.py POOL_DIR OUT_DIR      (needs pyarrow)
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / 'data/openr1-math-sft-gemma-16384-seed0'
BATCH = 128


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('pool')
  ap.add_argument('out')
  a = ap.parse_args()
  pool_dir = Path(a.pool)
  manifest = json.loads((pool_dir / 'manifest.json').read_text())
  for name in ('pool.parquet', 'sft-b20000-r1.jsonl'):
    if sha256(pool_dir / name) != manifest['files'][name]:
      raise RuntimeError(f'{name} differs from the pool manifest')
  if sha256(SRC / 'sft/train.jsonl') != manifest['source_sha256']:   # traces after row 20,000 must be the pool's source
    raise RuntimeError('the source train.jsonl differs from the pool manifest')
  order = pq.read_table(pool_dir / 'pool.parquet', columns=['uuid', 'problem']).to_pylist()
  sel = pq.read_table(SRC / 'selection.parquet', columns=['uuid', 'problem']).to_pylist()
  lines = (SRC / 'sft/train.jsonl').read_text().splitlines()
  if len(lines) != len(sel):
    raise RuntimeError(f'{len(lines)} source lines vs {len(sel)} selection rows')
  # key: (uuid, problem); some source rows have no uuid (NaN), so the problem text disambiguates. A key that maps to two
  # different source lines is ambiguous and stops the build; identical duplicate lines are interchangeable.
  by_key = {}
  for s, line in zip(sel, lines):
    if json.loads(line)['messages'][1]['content'] != s['problem']:
      raise RuntimeError(f"row order differs from selection.parquet at {s['uuid']}")
    key = (str(s['uuid']), s['problem'])
    if key in by_key and by_key[key] != line:
      raise RuntimeError(f'ambiguous source key {key[0]} / {key[1][:60]!r}')
    by_key[key] = line
  keys = [(str(r['uuid']), r['problem']) for r in order]
  if len(set(keys)) != len(keys):
    raise RuntimeError('pool rows repeat a (uuid, problem) key')
  rows = [by_key[k] for k in keys]
  prefix = (pool_dir / 'sft-b20000-r1.jsonl').read_text().splitlines()
  if rows[:len(prefix)] != prefix:
    raise RuntimeError('the first 20,000 rows are not sft-b20000-r1.jsonl')
  n = len(rows) - len(rows) % BATCH
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  dst = out / 'sft-full-r1.jsonl'
  with open(dst, 'x') as f:   # never overwrite a built file
    f.write('\n'.join(rows[:n]) + '\n')
  summary = dict(pool=str(pool_dir), pool_rows=len(rows), pool_sha256=manifest['files']['pool.parquet'],
                 b20000_prefix_identical=True, trimmed_to_batch_multiple=len(rows) - n, rows=n,
                 updates_per_epoch=n // BATCH, train_jsonl_sha256=sha256(dst))
  (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
  print(json.dumps(summary))


if __name__ == '__main__':
  main()
