#!/usr/bin/env python3
"""Upgrade a built domain folder from schema v1 to v2 in place: add the non-thinking "trace" SFT variant
(sft_target_nothink_trace, target_tokens_nothink_trace; user 2026-12-18 "we need to try both") to every parquet, rows,
order, sizes and halves unchanged, and update manifest.json (file sha256s, schema, variants, lengths). Runs on the
us-east5 VM on a copy of the bucket folder (host_build.sh step `variant`).

  add_trace_variant.py DOMAIN_DIR TOKENIZER_JSON

Every row is checked first: its existing targets must equal schema.targets(trace, final), so the new column is built
from the same trace and final the v1 targets were. Prints one VARIANT line (rows, mean target tokens per variant on the
largest size's full.parquet).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schema  # noqa: E402
import common  # noqa: E402

V1_ONLY = [c for c in schema.COLUMNS if c not in ('sft_target_nothink_trace', 'target_tokens_nothink_trace')]


def upgrade_file(path, tok):
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  rows = pq.read_table(path).to_pylist()
  for r in rows:
    if set(r) == set(schema.COLUMNS):   # already v2: recompute and compare below
      pass
    elif set(r) != set(V1_ONLY):
      raise SystemExit(f'{path}: columns {sorted(set(r) ^ set(V1_ONLY))} differ from schema v1')
    think, nothink = schema.targets(r['trace'], r['final'])
    if (r['sft_target_think'], r['sft_target_nothink']) != (think, nothink):
      raise SystemExit(f"{path}: row {r['id']}: targets differ from schema.targets(trace, final)")
    t = schema.target_nothink_trace(r['trace'], r['final'])
    if 'sft_target_nothink_trace' in r and r['sft_target_nothink_trace'] != t:
      raise SystemExit(f"{path}: row {r['id']}: existing trace variant differs")
    r['sft_target_nothink_trace'] = t
  lens = tok.n_batch([r['sft_target_nothink_trace'] for r in rows]) if rows else []
  for r, n in zip(rows, lens):
    r['target_tokens_nothink_trace'] = n
  return rows, schema.write_parquet(path, rows)


def main(argv=None):
  argv = argv if argv is not None else sys.argv[1:]
  d, tok = Path(argv[0]), schema.Tok(argv[1])
  man = json.loads((d / 'manifest.json').read_text())
  files = sorted(p for p in d.rglob('*.parquet'))
  if sorted(str(p.relative_to(d)) for p in files) != sorted(man['files']):
    raise SystemExit(f'{d}: parquet files differ from the manifest')
  big, total = None, 0
  for p in files:
    rel = str(p.relative_to(d))
    if common.sha256_file(p) != man['files'][rel]['sha256'] and man.get('schema') != schema.SCHEMA:
      raise SystemExit(f'{d}: {rel} does not match its manifest sha256')
    rows, sha = upgrade_file(p, tok)
    if len(rows) != man['files'][rel]['rows']:
      raise SystemExit(f'{d}: {rel} row count changed')
    man['files'][rel] = dict(sha256=sha, rows=len(rows))
    total += len(rows)
    if rel.startswith('train/') and rel.endswith('/full.parquet'):
      n = int(rel.split('/')[1][1:])
      if big is None or n > big[0]:
        big = (n, rows)
  rows = big[1]
  man['lengths'] = dict(man.get('lengths') or {}, target_think=schema.lengths(rows, 'target_tokens_think'),
                        target_nothink=schema.lengths(rows, 'target_tokens_nothink'),
                        target_nothink_trace=schema.lengths(rows, 'target_tokens_nothink_trace'))
  man['lengths_of'] = f'train/n{big[0]}/full.parquet'
  man['schema'] = schema.SCHEMA
  man['variants'] = schema.VARIANTS
  common.write_json(d / 'manifest.json', man)
  L = man['lengths']
  print('VARIANT ' + json.dumps(dict(domain=man['domain'], files=len(files), rows=total, of=man['lengths_of'],
                                     mean_think=L['target_think'].get('mean'), mean_nothink_final=L['target_nothink'].get('mean'),
                                     mean_nothink_trace=L['target_nothink_trace'].get('mean'),
                                     max_nothink_trace=L['target_nothink_trace'].get('max')), sort_keys=True))


if __name__ == '__main__':
  main()
