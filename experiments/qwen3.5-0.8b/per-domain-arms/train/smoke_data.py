#!/usr/bin/env python3
"""Smoke-test data in track D's schema (data/schema.py), built on the TPU host from make_smoke_sample.py's sample with
track D's own row builder, prompt text (stage0 prompts.math_content) and tokenizer counts, so the smokes run the real
data interface. Rows whose final answer has no closed \\boxed{}, whose prompt is over schema.PROMPT_CAP or whose thinking
target is over schema.RESPONSE_CAP are dropped (as build_math.py does). Smoke data only.

  smoke_data.py SAMPLE_JSONL TOKENIZER_JSON OUT_PARQUET
Prints SMOKE_DATA rows=N ...
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'data'))
import schema  # noqa: E402  (track D; puts stage0 on the path)
import prompts  # noqa: E402
import score  # noqa: E402


def main():
  sample, tok_path, out = sys.argv[1:4]
  tok = schema.Tok(tok_path)
  rows, drops = [], {}
  for line in open(sample):
    s = json.loads(line)
    try:
      trace, final = schema.split_r1(s['r1'])
    except ValueError as e:
      drops[str(e)] = drops.get(str(e), 0) + 1
      continue
    if score.last_boxed(final) is None:
      drops['no boxed'] = drops.get('no boxed', 0) + 1
      continue
    item = schema.stage0_item(prompts.math_content(s['problem']))
    r = schema.row(item, id=s['id'], domain='math', split='train', order=len(rows), group=s['id'], half=0,
                   answer=s['answer'], grade=dict(kind='math', answer=s['answer']), trace=trace, final=final,
                   source='openr1-math smoke', tok=tok)
    if r['prompt_tokens'] > schema.PROMPT_CAP or r['target_tokens_think'] > schema.RESPONSE_CAP:
      drops['over cap'] = drops.get('over cap', 0) + 1
      continue
    rows.append(r)
  schema.assign_halves(rows)
  schema.write_parquet(out, rows)
  print(f"SMOKE_DATA rows={len(rows)} drops={json.dumps(drops)} think_tokens={schema.lengths(rows, 'target_tokens_think')}",
        flush=True)


if __name__ == '__main__':
  main()
