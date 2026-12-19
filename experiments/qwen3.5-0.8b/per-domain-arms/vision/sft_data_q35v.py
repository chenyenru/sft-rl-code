#!/usr/bin/env python3
"""SFT inputs for one Qwen3.5-0.8B run with images, on the TPU host (TRACK-V.md): track D's parquet (data/schema.py) ->
the JSONL that the vision data iterator (q35v_iter.py) reads, plus the run's recipe.json for run_sft.py (via
sft_q35v.py). The text rules are train/sft_data_q35.py's (TRACK-T.md): PROMPT = prompt_think / prompt_nothink, TARGET =
sft_target_think / sft_target_nothink, loss on TARGET, TARGET ends in one <|im_end|>, epochs written into the file
(fresh permutation per epoch, seed + epoch), the rows a last partial batch leaves out appended after the last epoch.

Images: the row's `images` (gs:// paths in rebecca_east5) are read from IMAGES_DIR/<path without gs://rebecca_east5/>
(the host copies them there first). Each image's size after the eval protocol's cap and grid fit gives its tokens
((W/32)(H/32)) without decoding the pixels. A row's length counts them; the prompt must hold exactly one <|image_pad|>
per image. The run's static image shapes come from the data: slots = the most images in a row, slot_patches = the
largest image's patches rounded up to a multiple of 128 (both recorded in the recipe; the same data gives the same
values, so a resume compiles the same shapes).

  sft_data_q35v.py PARQUET TOKENIZER_JSON IMAGES_DIR OUT_DIR --mode nonthinking --epochs 3 --global-batch 64 --lr 1e-5
                   --max-length auto [--rows N] [--seed 42] [--vit-remat full] [--variant final|trace]
Writes OUT_DIR/train.jsonl and OUT_DIR/recipe.json; prints SFT_DATA rows=... (one line).
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q35v_data as D  # noqa: E402

EOT, EOT_ID = '<|im_end|>', 248046
BUCKET = 'gs://rebecca_east5/'


def local_image(images_dir, gs_path):
  if not gs_path.startswith(BUCKET) or '..' in gs_path:
    raise ValueError(f'image path {gs_path!r} is not in {BUCKET}')
  return Path(images_dir) / gs_path[len(BUCKET):]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('parquet')
  ap.add_argument('tokenizer')
  ap.add_argument('images_dir')
  ap.add_argument('out_dir')
  ap.add_argument('--mode', choices=('thinking', 'nonthinking'), required=True)
  ap.add_argument('--epochs', type=int, required=True)
  ap.add_argument('--global-batch', type=int, required=True)
  ap.add_argument('--lr', type=float, required=True)
  ap.add_argument('--max-length', required=True)
  ap.add_argument('--model', default='qwen3.5-0.8b')
  ap.add_argument('--rows', type=int, default=0)
  ap.add_argument('--seed', type=int, default=42)
  ap.add_argument('--vit-remat', choices=('full', 'minimal'), default='full')
  # non-thinking SFT target variant (user 2026-12-18 "we need to try both"; TRAINING-PLAN.md decision 3; track T's
  # train/sft_data_q35.py --variant): final = sft_target_nothink (the answer after </think>), trace =
  # sft_target_nothink_trace (track D schema v2: the full reasoning as visible text, a blank line, the answer).
  # The run name must carry -final / -trace (train/driver.py job_spec checks it), so the checkpoints differ.
  ap.add_argument('--variant', choices=('final', 'trace'), default='final')
  a = ap.parse_args()
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  tok = Tokenizer.from_file(a.tokenizer)
  if tok.token_to_id(EOT) != EOT_ID or tok.token_to_id('<|image_pad|>') != D.IMAGE_PAD_ID:
    raise SystemExit('tokenizer special ids differ from Qwen3.5-0.8B')
  rule = D.load_protocol_image_rule()
  suffix = 'think' if a.mode == 'thinking' else 'nothink'
  if a.mode == 'thinking' and a.variant != 'final':
    raise SystemExit('the trace variant is a non-thinking target')
  target_col = f'sft_target_{suffix}' + ('_trace' if a.variant == 'trace' else '')
  t = pq.read_table(a.parquet, columns=['id', 'order', 'images', f'prompt_{suffix}', target_col])
  rows = sorted(t.to_pylist(), key=lambda r: r['order'])
  if [r['order'] for r in rows] != list(range(len(rows))):
    raise SystemExit('parquet order column is not 0..N-1')
  if a.rows:
    rows = rows[:a.rows]
  limit = 24576 + 4096 if a.max_length == 'auto' else int(a.max_length)
  bad, out_rows, lengths, merges, slots, patches, n_images = [], [], [], 0, 0, 0, 0
  for r in rows:
    p, c = r[f'prompt_{suffix}'], r[target_col]
    files = [local_image(a.images_dir, g) for g in (r['images'] or [])]
    pi = tok.encode(p, add_special_tokens=False).ids
    ci = tok.encode(c, add_special_tokens=False).ids
    joint = tok.encode(p + c, add_special_tokens=False).ids
    merges += pi + ci != joint
    why = []
    if pi.count(D.IMAGE_PAD_ID) != len(files) or ci.count(D.IMAGE_PAD_ID):
      why.append(f'{pi.count(D.IMAGE_PAD_ID)} <|image_pad|> in the prompt for {len(files)} images')
    img_tokens, shas = 0, []
    for f in files:
      if not f.is_file():
        why.append(f'missing image {f}')
        continue
      shas.append(hashlib.sha256(f.read_bytes()).hexdigest())
      with Image.open(f) as im:
        w, h = im.size
      tk, pt = D.image_tokens_of_size(w, h, rule)
      img_tokens += tk
      patches = max(patches, pt)
    slots = max(slots, len(files))
    n_images += len(files)
    if not ci or ci[-1] != EOT_ID or ci.count(EOT_ID) != 1 or not c.endswith(EOT):
      why.append('target does not end in exactly one <|im_end|>')
    n = len(pi) - len(files) + img_tokens + len(ci)
    if n > limit:
      why.append(f'{n} tokens > {limit}')
    if why:
      bad.append(f"{r['id']}: {'; '.join(why)}")
      continue
    lengths.append(n)
    # ASCII-only JSON (no raw U+2028 etc. that a line splitter could break on); image bytes bound by sha256
    out_rows.append(json.dumps({'id': r['id'], 'prompt': p, 'completion': c, 'images': [str(f) for f in files],
                                'image_sha256': shas}, ensure_ascii=True))
  if bad:
    raise SystemExit(f'{len(bad)} rows refused: ' + ' | '.join(bad[:5]))
  if not slots:
    raise SystemExit('no images in this data: use train/sft_data_q35.py (text path)')
  n = len(out_rows)
  max_length = -(-max(lengths) // 512) * 512 if a.max_length == 'auto' else limit
  slot_patches = -(-patches // 128) * 128
  chunk = 512 if slot_patches % 512 == 0 else (256 if slot_patches % 256 == 0 else 128)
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
      lines += [out_rows[i] for i in sorted(set(range(n)) - set(block))]
  out = Path(a.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  data = ''.join(x + '\n' for x in lines).encode()
  (out / 'train.jsonl').write_bytes(data)
  sha = hashlib.sha256(data).hexdigest()
  recipe = {
      'schema_version': 1,
      'experiment': 'qwen35-08b-per-domain-sft',
      'status': 'Generated by vision/sft_data_q35v.py for one run with images (TRACK-V.md).',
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
      'precision': {'dtype': 'bfloat16', 'weight_dtype': 'float32', 'mu_dtype': 'bfloat16', 'dtype_mm': 'bfloat16'},
      'images': {'rule': 'stage0/protocol.json image (cap, fixed grid)', 'rule_values': rule,
                 'slots': slots, 'slot_patches': slot_patches,
                 'images': n_images, 'vision_tower': 'trained (freeze_vision_encoder_params=false)'},
      'chat_template': 'train/sft_template/chat_template.jinja (concatenates the pre-rendered prompt and target)',
      'maxtext_args': [
          f'model_name={a.model}', 'use_multimodal=true', 'use_mrope=true', 'freeze_vision_encoder_params=false',
          'dtype_mm=bfloat16', f'remat_policy_for_vit={a.vit_remat}', f'vision_attention_query_chunk={chunk}',
          f'learning_rate={a.lr}', 'num_epoch=1', 'scan_layers=false',
          'dtype=bfloat16', 'weight_dtype=float32', 'mu_dtype=bfloat16', 'attention=flash', 'remat_policy=full',
          'num_vocab_tiling=16', 'enable_dropout=false', 'dropout_rate=0.0', 'lr_schedule_type=cosine',
          'learning_rate_final_fraction=0.1', 'warmup_steps_fraction=0.03', 'opt_type=adamw', 'adam_b1=0.9',
          'adam_b2=0.95', 'adam_eps=1e-8', 'adam_weight_decay=0.0', f'max_target_length={max_length}',
          'hf_path=json', 'train_split=train', 'train_data_columns=[messages]', 'use_sft=true',
          'sft_train_on_completion_only=true', 'packing=false', 'enable_data_shuffling=false',
          f'data_shuffle_seed={a.seed}', 'eval_interval=-1', 'save_checkpoint_on_completion=true'],
  }
  if a.variant == 'trace':   # as track T's: a final / thinking recipe keeps the bytes (and run identity) it had before
    recipe.update(sft_variant='trace', target_column=target_col)
  (out / 'recipe.json').write_text(json.dumps(recipe, indent=1) + '\n')
  lengths.sort()
  print(f'SFT_DATA rows={n} per_epoch={per_epoch} updates={per_epoch * a.epochs} file_rows={len(lines)} '
        f'sha256={sha[:16]} tokens_p50={lengths[len(lengths) // 2]} tokens_max={lengths[-1]} max_length={max_length} '
        f'images={n_images} slots={slots} slot_patches={slot_patches} boundary_merges={merges}', flush=True)


if __name__ == '__main__':
  main()
