#!/usr/bin/env python3
"""The smoke tests' math source sample (TRACK-T.md, "Smoke"), from local files only: OpenR1-Math rows of
data/openr1-math-sft-gemma-16384-seed0 (the 60K set olmicro-pool-v1 was built from), as {id, problem, answer, r1}.
smoke_data.py turns it into track D's schema on the TPU host (it needs the pinned tokenizer, which only the host has).

Rows are taken in file order (written long ones first): the first 240 whose R1 output is under 16,000 characters (~5K tokens), then the first 16
between 22,000 and 26,000 characters (~7-8K tokens, near the 8,192-token response cap, so the SFT smoke measures memory
at about the longest sequences the runs train on). Smoke data only: not a training set.

  python3 make_smoke_sample.py OUT_JSONL
"""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / 'data/openr1-math-sft-gemma-16384-seed0'


def main():
  out = Path(sys.argv[1])
  sel = pq.read_table(SRC / 'selection.parquet', columns=['uuid', 'problem', 'answer']).to_pylist()
  short, long_ = [], []
  with open(SRC / 'sft/train.jsonl') as f:
    for s, line in zip(sel, f):
      m = json.loads(line)['messages']
      if m[1]['content'] != s['problem']:
        raise SystemExit(f"row order differs from selection.parquet at {s['uuid']}")
      r1 = m[2]['content']
      row = dict(id=hashlib.sha256(s['problem'].encode()).hexdigest()[:16], problem=s['problem'],
                 answer=str(s['answer']), r1=r1)
      if len(r1) < 16000 and len(short) < 240:
        short.append(row)
      elif 22000 <= len(r1) <= 26000 and len(long_) < 16:
        long_.append(row)
      if len(short) == 240 and len(long_) == 16:
        break
  rows = long_ + short   # long rows first: a smoke that takes the first rows still pads to ~8K tokens
  out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
  print(f'SMOKE_SAMPLE {out} rows={len(rows)} short={len(short)} long={len(long_)}')


if __name__ == '__main__':
  main()
