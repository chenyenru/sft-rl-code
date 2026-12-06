#!/usr/bin/env python3
"""RL-Zero training pool for Gemma 4 E4B: every eligible problem of the RL half, not just the 512 census problems.

Eligible = the census rules (rl/census/build_census.py build(), run unchanged): RL-half problem ids, integer answer, a
unique R1 median (R1-length stratum), SFT prompt <= the census prompt limit, no edge whitespace, and not blocked by the
census decontamination against AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500 and the hard-math dev set. build() then
samples 128 per stratum for the census; this script keeps the whole eligible list instead (captured from build()'s
contamination step, so the rules have one source), and also drops prompts longer than MAX_PREFILL Gemma tokens
(train_rl silently drops longer prompts).

Writes pool.parquet (problem, answer, problem_id, stratum, sft_prompt_tokens; rows in sha256("rlzero:0:<id>") order)
and pool.json (counts, sha256s). --check rebuilds in memory and compares bytes.
  uv run --no-project --with tokenizers --with pyarrow==26.0.1 --with jinja2 python -I build_pool.py [--check]
(pool.parquet bytes depend on the pyarrow version; 26.0.1 wrote the saved one)
"""
import argparse
import hashlib
import importlib.util
import io
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
MAX_PREFILL = 1024     # recipe.yml max_prefill_predict_length
SEED_KEY = 'rlzero:0:'


def load_census():
  spec = importlib.util.spec_from_file_location('build_census', HERE.parent / 'census' / 'build_census.py')
  mod = importlib.util.module_from_spec(spec)
  sys.modules['build_census'] = mod
  spec.loader.exec_module(mod)
  return mod


def build():
  bc = load_census()
  captured = {}
  original = bc.contamination

  def capture(pool, *args):
    hits = original(pool, *args)
    if 'kept' in captured:
      raise RuntimeError('build_census.contamination called twice')
    captured.update(kept=list(pool), hits=hits)
    return hits
  bc.contamination = capture
  files = bc.build()
  census = json.loads(files['selection.json'])
  clean = [r for i, r in enumerate(captured['kept']) if i not in captured['hits']]
  if len(clean) != census['stats']['eligible']:
    raise SystemExit(f"captured {len(clean)} eligible problems, census says {census['stats']['eligible']}")
  # the census output must still match the committed census files (same rules, same inputs)
  differ = [n for n, data in files.items() if (HERE.parent / 'census' / n).read_bytes() != data]
  if differ:
    raise SystemExit(f'census rebuild differs from rl/census: {differ}')
  long = [r for r in clean if r['sft_prompt_tokens'] > MAX_PREFILL]
  rows = sorted((r for r in clean if r['sft_prompt_tokens'] <= MAX_PREFILL),
                key=lambda r: hashlib.sha256((SEED_KEY + r['problem_id']).encode()).hexdigest())
  table = pa.table({'problem': [r['problem'] for r in rows], 'answer': [str(r['answer']) for r in rows],
                    'problem_id': [r['problem_id'] for r in rows], 'stratum': [int(r['stratum']) for r in rows],
                    'sft_prompt_tokens': [int(r['sft_prompt_tokens']) for r in rows]})
  buf = io.BytesIO()
  pq.write_table(table, buf, compression='zstd')
  data = buf.getvalue()
  toks = sorted(r['sft_prompt_tokens'] for r in rows)
  stats = dict(
      design='rl/zero/DESIGN-RL-ZERO.md', rule='census eligibility (rl/census/build_census.py) + SFT prompt <= '
      f'{MAX_PREFILL} Gemma tokens; order sha256("{SEED_KEY}<problem_id>")', census_eligible=len(clean),
      dropped_prompt_over_prefill=len(long), rows=len(rows),
      by_stratum={f'Q{k}': n for k, n in sorted(Counter(r['stratum'] for r in rows).items())},
      prompt_tokens=dict(min=toks[0], median=toks[len(toks) // 2], max=toks[-1]),
      census_problems_in_pool=len({c['problem_id'] for c in census['chosen']} & {r['problem_id'] for r in rows}),
      pool_parquet_sha256=hashlib.sha256(data).hexdigest(),
      problem_ids_sha256=hashlib.sha256(''.join(f"{r['problem_id']}\n" for r in rows).encode()).hexdigest(),
      census_benchmarks_sha256=census['benchmarks_sha256'])
  return {'pool.parquet': data, 'pool.json': (json.dumps(stats, indent=1) + '\n').encode()}


def main(argv):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--check', action='store_true')
  a = ap.parse_args(argv)
  files = build()
  if a.check:
    differ = [n for n, d in files.items() if not (HERE / n).exists() or (HERE / n).read_bytes() != d]
    print('identical' if not differ else f'differ: {differ}')
    return 1 if differ else 0
  for n, d in files.items():
    (HERE / n).write_bytes(d)
  print(files['pool.json'].decode())
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
