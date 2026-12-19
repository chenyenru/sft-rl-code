#!/usr/bin/env python3
"""SFT inputs for one Qwen3.5-0.8B run, on the TPU host (TRACK-T.md, "SFT"): track D's parquet (data/schema.py) -> the
JSONL that MaxText train_sft reads through run_sft.py, plus the run's recipe.json.

Rows: every row of the parquet in `order` (track D writes one file per domain, size and arm part, so the file is the
run's data), or the first --rows of them (smokes). Each becomes
  {"messages": [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": TARGET}]}
with PROMPT = prompt_think / prompt_nothink and TARGET = sft_target_think / sft_target_nothink by --mode: the strings
Qwen3.5's own template renders (schema.py), TARGET ending in <|im_end|>. The run's chat template
(sft_template/chat_template.jinja) only concatenates message contents, so MaxText's prompt/completion split
(input_pipeline_utils.apply_chat_template) is exactly PROMPT | TARGET and the loss covers TARGET only.
sft_q35.py makes MaxText take TARGET as the completion text as given (its stock split decodes the difference of a joint
tokenization, which moves a token when the boundary merges, e.g. a thinking prompt's "\n" and an answer-only target's
"\n</think>"; Codex c20261218-120441); PROMPT and TARGET are then tokenized apart, as vLLM sees a prompt and then
samples. Each row is checked: TARGET ends in the <|im_end|> id and holds it once, and the row fits --max-length. Rows
whose boundary merges when tokenized together are counted (boundary_merges=), not refused.
A row that breaks any of these stops the build (exit 1), so a run never trains on fewer rows than its size says.

Epoch order (recipe "epochs_in_file", run_sft.py): EPOCHS blocks, each the first EPOCH_ROWS = (ROWS // GLOBAL) * GLOBAL
rows of a fresh permutation of all ROWS rows (seed + epoch), then the rows the last block left out. MaxText reads the
file once without shuffling; every epoch save falls on a block end.

  sft_data_q35.py PARQUET TOKENIZER_JSON OUT_DIR --mode nonthinking --epochs 3 --global-batch 64 --lr 1e-5
                  --max-length 12288 --model qwen3.5-0.8b [--rows N] [--seed 42]
Writes OUT_DIR/train.jsonl and OUT_DIR/recipe.json; prints SFT_DATA rows=... updates=... sha256=...
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

EOT, EOT_ID = '<|im_end|>', 248046


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('parquet')
  ap.add_argument('tokenizer')
  ap.add_argument('out_dir')
  ap.add_argument('--mode', choices=('thinking', 'nonthinking'), required=True)
  ap.add_argument('--epochs', type=int, required=True)
  ap.add_argument('--global-batch', type=int, required=True)
  ap.add_argument('--lr', type=float, required=True)
  # rows are padded to it (no packing), so 'auto' takes the longest row rounded up to 512 (the same data gives the same
  # value, so a resume gets the recipe it started with); a number is a hard limit
  ap.add_argument('--max-length', required=True)
  ap.add_argument('--model', default='qwen3.5-0.8b')
  ap.add_argument('--rows', type=int, default=0)
  # non-thinking SFT target variant (user 2026-12-18 "we need to try both"; TRAINING-PLAN.md decision 3): final =
  # sft_target_nothink (the teacher's text after </think>), trace = sft_target_nothink_trace (the full reasoning as the
  # visible answer, then the final answer). Thinking mode has one target (sft_target_think).
  ap.add_argument('--variant', choices=('final', 'trace'), default='final')
  ap.add_argument('--seed', type=int, default=42)
  a = ap.parse_args()
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  tok = Tokenizer.from_file(a.tokenizer)
  if tok.token_to_id(EOT) != EOT_ID:
    raise SystemExit(f'tokenizer maps {EOT} to {tok.token_to_id(EOT)}, not {EOT_ID}')
  suffix = 'think' if a.mode == 'thinking' else 'nothink'
  if a.mode == 'thinking' and a.variant != 'final':
    raise SystemExit('the trace variant is a non-thinking target')
  target_col = f'sft_target_{suffix}' + ('_trace' if a.variant == 'trace' else '')
  t = pq.read_table(a.parquet, columns=['id', 'order', f'prompt_{suffix}', target_col])
  rows = sorted(t.to_pylist(), key=lambda r: r['order'])
  if [r['order'] for r in rows] != list(range(len(rows))):
    raise SystemExit('parquet order column is not 0..N-1')
  if a.rows:
    rows = rows[:a.rows]
  limit = 4096 + 8192 if a.max_length == 'auto' else int(a.max_length)   # auto: the prompt cap plus the response cap
  bad, out_rows, lengths, merges = [], [], [], 0
  for r in rows:
    p, c = r[f'prompt_{suffix}'], r[target_col]
    pi = tok.encode(p, add_special_tokens=False).ids
    ci = tok.encode(c, add_special_tokens=False).ids
    joint = tok.encode(p + c, add_special_tokens=False).ids
    why = []
    merges += pi + ci != joint
    if not ci or ci[-1] != EOT_ID or ci.count(EOT_ID) != 1 or not c.endswith(EOT):
      why.append('target does not end in exactly one <|im_end|>')
    if len(pi) + len(ci) > limit:
      why.append(f'{len(pi) + len(ci)} tokens > {limit}')
    if why:
      bad.append(f"{r['id']}: {'; '.join(why)}")
      continue
    lengths.append(len(pi) + len(ci))
    out_rows.append(json.dumps({'messages': [{'role': 'user', 'content': p}, {'role': 'assistant', 'content': c}]},
                               ensure_ascii=False))
  if bad:
    raise SystemExit(f'{len(bad)} rows refused: ' + ' | '.join(bad[:5]))
  n = len(out_rows)
  max_length = -(-max(lengths) // 512) * 512 if a.max_length == 'auto' else limit
  per_epoch = n // a.global_batch
  if per_epoch < 1:
    raise SystemExit(f'{n} rows < one global batch of {a.global_batch}')
  epoch_rows = per_epoch * a.global_batch
  lines = []
  for e in range(a.epochs):
    order = list(range(n))
    random.Random(a.seed + e).shuffle(order)
    block = order[:epoch_rows]
    lines += [out_rows[i] for i in block]
    if e == a.epochs - 1:
      left = sorted(set(range(n)) - set(block))
      lines += [out_rows[i] for i in left]
  out = Path(a.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  data = ''.join(x + '\n' for x in lines).encode()
  (out / 'train.jsonl').write_bytes(data)
  sha = hashlib.sha256(data).hexdigest()
  updates = per_epoch * a.epochs
  recipe = {
      'schema_version': 1,
      'experiment': 'qwen35-08b-per-domain-sft',
      'status': 'Generated by train/sft_data_q35.py for one run (TRACK-T.md).',
      'model': 'Qwen/Qwen3.5-0.8B', 'model_revision': '2fc06364715b967f1860aea9cf38778875588b17',
      'maxtext_model_name': a.model,
      'tokens': {'bos': None, 'eos': EOT, 'eos_id': EOT_ID, 'pad': '<|fim_pad|>'},
      'mode': a.mode, 'data_parquet': str(a.parquet),
      'train_jsonl_name': 'train.jsonl', 'train_jsonl_sha256': sha, 'training_rows': n,
      'epochs': a.epochs, 'max_epochs': a.epochs, 'epochs_in_file': True, 'data_shuffle_seed': a.seed,
      'max_length': max_length, 'packing': False, 'assistant_only_loss': True,
      'global_batch_size': a.global_batch, 'learning_rate': a.lr,
      'lr_schedule': 'cosine, warmup 3% of updates, final fraction 0.1, over all optimizer updates',
      'adam': {'b1': 0.9, 'b2': 0.95, 'eps': 1e-08, 'weight_decay': 0.0},
      'gradient_clipping_threshold': 1.0,
      'precision': {'dtype': 'bfloat16', 'weight_dtype': 'float32', 'mu_dtype': 'bfloat16'},
      'chat_template': 'train/sft_template/chat_template.jinja (concatenates the pre-rendered prompt and target)',
      'maxtext_args': [
          f'model_name={a.model}', 'use_multimodal=false', f'learning_rate={a.lr}', f'num_epoch=1', 'scan_layers=false',
          'dtype=bfloat16', 'weight_dtype=float32', 'mu_dtype=bfloat16', 'attention=flash', 'remat_policy=full',
          'num_vocab_tiling=16', 'enable_dropout=false', 'dropout_rate=0.0', 'lr_schedule_type=cosine',
          'learning_rate_final_fraction=0.1', 'warmup_steps_fraction=0.03', 'opt_type=adamw', 'adam_b1=0.9',
          'adam_b2=0.95', 'adam_eps=1e-8', 'adam_weight_decay=0.0', f'max_target_length={max_length}',
          'hf_path=json', 'train_split=train', 'train_data_columns=[messages]', 'use_sft=true',
          'sft_train_on_completion_only=true', 'packing=false', 'enable_data_shuffling=false',
          f'data_shuffle_seed={a.seed}', 'eval_interval=-1', 'save_checkpoint_on_completion=true'],
  }
  if a.variant == 'trace':   # only then: a final / thinking recipe keeps the bytes (and JOB.json identity) it had before
    recipe.update(sft_variant='trace', target_column=target_col)
  (out / 'recipe.json').write_text(json.dumps(recipe, indent=1) + '\n')
  lengths.sort()
  print(f'SFT_DATA rows={n} per_epoch={per_epoch} updates={updates} file_rows={len(lines)} sha256={sha[:16]} '
        f'tokens_p50={lengths[len(lengths) // 2]} tokens_max={lengths[-1]} max_length={max_length} boundary_merges={merges}', flush=True)


if __name__ == '__main__':
  main()
