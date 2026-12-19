#!/usr/bin/env python3
"""Converts an OLMicro RL pool parquet (problem, answer, problem_id) to the parquet verl 0.10's RLHFDataset reads.

Each output row:
  prompt        [system, user] chat messages from shared_format.messages(problem). verl renders them with the
                tokenizer's chat template, which setup_env.sh sets to data/prompts/chat_template.jinja. The reward
                manager checks the result against shared_format.prompt_ids.
  data_source   "olmicro_math"
  reward_model  {"style": "rule", "ground_truth": [answer]}
  extra_info    {"problem_id": ..., "question": problem, "index": i}

  python prepare_data.py IN.parquet OUT.parquet [--limit N]
Prints: PREPARED <rows> <out> <sha256 prefix>.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get('OLMICRO_PROMPTS_DIR') or str(HERE / 'prompts'))
import shared_format  # noqa: E402  pylint: disable=wrong-import-position

DATA_SOURCE = 'olmicro_math'


def rows(table_rows):
  out = []
  for i, r in enumerate(table_rows):
    problem, answer = str(r['problem']), str(r['answer'])
    if not problem.strip() or not answer.strip():
      raise ValueError(f'row {i} ({r.get("problem_id")}): empty problem or answer')
    out.append(dict(prompt=shared_format.messages(problem), data_source=DATA_SOURCE,
                    reward_model=dict(style='rule', ground_truth=[answer]),
                    extra_info=dict(problem_id=str(r['problem_id']), question=problem, index=i)))
  return out


def main():
  import pyarrow as pa  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('src', type=Path)
  ap.add_argument('out', type=Path)
  ap.add_argument('--limit', type=int)
  args = ap.parse_args()
  src = pq.read_table(args.src).to_pylist()
  if args.limit:
    src = src[:args.limit]
  out = rows(src)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  pq.write_table(pa.Table.from_pylist(out), args.out)
  print(f'PREPARED {len(out)} {args.out} {hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]}')


if __name__ == '__main__':
  main()
