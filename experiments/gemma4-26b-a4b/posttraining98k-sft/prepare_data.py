"""Build train.jsonl for the Gemma 4 26B-A4B PostTraining9.8k SFT from the pinned parquet (controller, CPU).

  prepare_data.py --parquet <train-00000-of-00001.parquet> --tokenizer <dir> --out <dir>

Each row's two turns become {"question": user content, "answer": assistant content}, in source order (MaxText
shuffles with the recipe seed). Token counts follow MaxText's SFT path exactly: the experiment chat template
renders the prompt with the generation prompt, the completion is the rest of the rendered conversation
(input_pipeline_utils._get_completion_in_chat_template), and both are tokenized without added BOS/EOS
(the template writes <bos>). Fails if any row exceeds the recipe's max length: truncation would cut the answer.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import transformers

HERE = Path(__file__).resolve().parent
RECIPE = json.loads((HERE / 'recipe.json').read_text())


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--parquet', required=True)
  parser.add_argument('--tokenizer', required=True)
  parser.add_argument('--out', required=True)
  args = parser.parse_args()
  assert sha256(args.parquet) == RECIPE['dataset_parquet_sha256'], 'dataset parquet hash mismatch'
  rows = pq.read_table(args.parquet, columns=['id', 'dataset', 'messages']).to_pylist()
  assert len(rows) == RECIPE['source_rows'], len(rows)
  tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer, add_bos_token=False, add_eos_token=False, legacy=False,
                                                   extra_special_tokens={})
  template = (HERE / 'worker/chat-template.jinja').read_text()
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  records, prompt_n, completion_n, by_source = [], [], [], {}
  for r in rows:
    roles = [m['role'] for m in r['messages']]
    assert roles == ['user', 'assistant'], (r['id'], roles)
    question, answer = (m['content'] for m in r['messages'])
    assert question.strip() and answer.strip(), r['id']
    assert answer.startswith('<think>') and '</think>\n\\boxed{' in answer, r['id']  # the dataset's target contract
    user = [dict(role='user', content=question)]
    prompt = tok.apply_chat_template(user, chat_template=template, add_generation_prompt=True, tokenize=False)
    full = tok.apply_chat_template(user + [dict(role='assistant', content=answer)], chat_template=template, tokenize=False)
    assert full.startswith(prompt)
    p = len(tok(prompt)['input_ids'])
    c = len(tok(full[len(prompt):])['input_ids'])
    prompt_n.append(p)
    completion_n.append(c)
    by_source.setdefault(r['dataset'], []).append(p + c)
    records.append(dict(question=question, answer=answer))
  total = np.array(prompt_n) + np.array(completion_n)
  over = int((total > RECIPE['max_length']).sum())
  if over:
    raise SystemExit(f'{over} rows exceed {RECIPE["max_length"]} tokens')
  jsonl = out / 'train.jsonl'
  with jsonl.open('w') as f:
    for rec in records:
      f.write(json.dumps(rec, ensure_ascii=False) + '\n')
  q = lambda x, k: int(np.percentile(x, k))  # noqa: E731
  manifest = dict(
      dataset=RECIPE['dataset'], dataset_revision=RECIPE['dataset_revision'], parquet_sha256=sha256(args.parquet),
      source_rows=len(rows), training_rows=len(records), batch_padding_duplicates=0,
      train_jsonl_sha256=sha256(jsonl), chat_template_sha256=sha256(HERE / 'worker/chat-template.jinja'),
      tokenizer_json_sha256=sha256(Path(args.tokenizer) / 'tokenizer.json'), max_length=RECIPE['max_length'],
      rows_over_max_length=over,
      tokens=dict(total=dict(p50=q(total, 50), p90=q(total, 90), p99=q(total, 99), max=int(total.max()),
                             mean=round(float(total.mean()), 1), sum=int(total.sum())),
                  completion=dict(p50=q(completion_n, 50), p99=q(completion_n, 99), max=int(max(completion_n)),
                                  sum=int(sum(completion_n))),
                  prompt=dict(p50=q(prompt_n, 50), max=int(max(prompt_n)), sum=int(sum(prompt_n))),
                  rows_over={str(n): int((total > n).sum()) for n in (2048, 4096, 6144)},
                  by_source={k: dict(rows=len(v), p50=q(v, 50), p90=q(v, 90), max=int(max(v))) for k, v in sorted(by_source.items())}),
      padded_tokens_per_epoch=len(records) * RECIPE['max_length'],
      note='token counts follow MaxText SFT (chat template with <bos>, completion = rest of the rendered conversation incl. <turn|>\\n)')
  (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
  print(json.dumps(manifest, indent=1))


if __name__ == '__main__':
  main()
