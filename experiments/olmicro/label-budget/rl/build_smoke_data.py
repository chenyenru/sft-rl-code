#!/usr/bin/env python3
"""Smoke-test RL data: the 512 E4B RL-census problems (decontaminated OpenR1 RL-half problems with integer answers,
experiments/gemma4-e4b/openr1-sftrl/rl/census/benchmarks.jsonl) as a parquet with problem/answer columns, after
checking every shared-format prompt fits max_prefill_predict_length (train_rl silently drops longer prompts).
The run's real data comes from the olmicro-pool build.
  build_smoke_data.py TOKENIZER_JSON OUT.parquet
"""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / 'data/prompts'))
import shared_format as fmt  # noqa: E402

MAX_PREFILL = 1024
rows = [json.loads(l) for l in (REPO / 'experiments/gemma4-e4b/openr1-sftrl/rl/census/benchmarks.jsonl').read_text().splitlines()]
tok = Tokenizer.from_file(sys.argv[1])
lens = [len(fmt.prompt_ids(r['problem'], tok, tokens=fmt.OLMICRO)) for r in rows]
assert max(lens) <= MAX_PREFILL, max(lens)
pq.write_table(pa.table({'problem': [r['problem'] for r in rows], 'answer': [str(r['answer']) for r in rows],
                         'problem_id': [r['problem_id'] for r in rows]}), sys.argv[2])
print(f'SMOKE_DATA rows={len(rows)} prompt_tokens min={min(lens)} max={max(lens)} -> {sys.argv[2]}')
