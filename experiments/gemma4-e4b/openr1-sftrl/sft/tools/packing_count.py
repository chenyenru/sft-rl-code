"""Count the packed rows MaxText builds from one host's share of an SFT file (count only; no model, no TPU, no bucket).

MaxText's HF pipeline gives host w of H the rows i % H == w (split_dataset_by_node on a one-shard stream) and packs them
with grain's PackAndBatchOperation in batches of the host's microbatch rows. This script takes that shard of the staged
training file and runs MaxText's own pipeline (create_data_iterator + DataLoader.load_next_batch, as in packing_test.py)
on CPU with --batch emulated devices and per_device_batch_size 1, so the packer sees the same batch size as on the TPU host.
The controller runs it on every host of the slice at once and trains on 98% of H x the smallest shard's rows.

Usage (on the host, runtime venv, from the pinned src clone):
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
    python packing_count.py <src> <runtime> <recipe.json> <train.jsonl> --shard W --shards H --batch 8 --len 17408 --out DIR
Last line: PACKING_COUNT {json}
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('src', type=Path)
ap.add_argument('runtime', type=Path)
ap.add_argument('recipe', type=Path)
ap.add_argument('data', type=Path)
ap.add_argument('--shard', type=int, required=True)
ap.add_argument('--shards', type=int, required=True)
ap.add_argument('--batch', type=int, required=True)
ap.add_argument('--len', type=int, required=True)
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()
assert 0 <= a.shard < a.shards and a.batch >= 1 and a.len > 0, a

t0 = time.time()
exp = a.src / 'experiments/gemma4-e4b/openr1-sftrl'
RECIPE = json.loads(a.recipe.read_text())
SWEEP = json.loads((exp / 'sft/sweep.json').read_text())
tok_dir = a.runtime / f'tokenizer-{SWEEP["model_revision"]}'
a.out.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('HF_HUB_OFFLINE', '1')

shard_file = a.out / f'shard-{a.shard}-of-{a.shards}.jsonl'
n_rows = 0
with open(a.data, encoding='utf-8') as f, open(shard_file.with_suffix('.tmp'), 'w', encoding='utf-8') as g:
  for i, line in enumerate(f):
    if i % a.shards == a.shard:
      g.write(line)
      n_rows += 1
shard_file.with_suffix('.tmp').replace(shard_file)

import jax  # noqa: E402
import numpy as np  # noqa: E402
from maxtext.configs import pyconfig  # noqa: E402
from maxtext.utils import maxtext_utils  # noqa: E402
from maxtext.input_pipeline.input_pipeline_interface import create_data_iterator  # noqa: E402
from maxtext.common.data_loader import DataLoader  # noqa: E402

assert jax.devices()[0].platform == 'cpu' and jax.device_count() == a.batch, (jax.devices()[:2], jax.device_count(), a.batch)
override = dict(learning_rate=3e-5, num_epoch=1, steps=100, learning_rate_schedule_steps=100, checkpoint_period=1000,
                gradient_clipping_threshold=0.0, gradient_accumulation_steps=1, ici_fsdp_parallelism=a.batch,
                ici_tensor_parallelism=1, per_device_batch_size=1.0, tokenizer_path=str(tok_dir), tokenizer_type='huggingface',
                chat_template_path=str(a.src / 'data/prompts/chat_template.jinja'), hf_train_files=str(shard_file),
                base_output_directory=str(a.out / 'out'), run_name=f'count-{a.shard}', async_checkpointing='false',
                grain_worker_count=0, jax_cache_dir=str(a.out / 'jax-cache'), enable_checkpointing='false',
                max_target_length=a.len, packing='true', hardware='cpu', skip_jax_distributed_system='true',
                attention='dot_product', dtype='float32', weight_dtype='float32', remat_policy='full', num_vocab_tiling=1)
base = [x for x in RECIPE['maxtext_args'] if x.split('=', 1)[0] not in override]
assert 'packing=true' in RECIPE['maxtext_args'] and 'enable_data_shuffling=false' in RECIPE['maxtext_args'], 'not the packed recipe'
argv = ['packing_count', str(a.src / 'third_party/maxtext/src/maxtext/configs/post_train/sft.yml')] + base + \
       [f'{k}={v}' for k, v in override.items()]
cfg = pyconfig.initialize_pydantic(argv)
mesh = maxtext_utils.get_mesh_from_config(cfg)
loader = DataLoader(cfg, mesh, create_data_iterator(cfg, mesh)[0], goodput_recorder=None)
rows = examples = batches = 0
stop = None
while True:
  try:
    with jax.set_mesh(mesh):
      b = loader.load_next_batch()
  except Exception as e:  # pylint: disable=broad-except   the iterator ends with an exception at the end of the data
    stop = f'{type(e).__name__}: {str(e)[:160]}'
    break
  seg = np.asarray(jax.device_get(b['inputs_segmentation']))
  assert seg.shape == (a.batch, a.len), seg.shape
  live = (seg > 0).any(axis=1)
  if not live.any():
    stop = 'empty batch'
    break
  batches += 1
  rows += int(live.sum())
  examples += int(sum(len(set(r[r > 0].tolist())) for r in seg))
  if batches % 500 == 0:
    print(f'batches {batches} rows {rows} examples {examples} ({time.time() - t0:.0f}s)', flush=True)

# End of data is either an all-padding batch (generate_padding_batch) or MaxText's StopTraining for StopIteration
# (data_loader.loader_exception_guard: "You may have run out of training data"). Any other stop is an error, not a count.
eof = stop == 'empty batch' or (stop or '').startswith('StopTraining: You may have run out of training data')
if not eof or rows <= 0:
  print(f'PACKING_COUNT_ERROR shard {a.shard}: stopped after {batches} batches ({rows} rows) without reaching the end of the '
        f'data: {stop}', flush=True)
  sys.exit(1)
out = dict(shard=a.shard, shards=a.shards, batch=a.batch, count_len=a.len, data_rows=n_rows, packed_rows=rows,
           packed_examples=examples, batches=batches, stop=stop, eof=eof, seconds=round(time.time() - t0))
print(f'shard {a.shard}/{a.shards}: {rows} packed rows holding {examples} of {n_rows} examples '
      f'({examples / max(rows, 1):.2f} per row), stop: {stop}')
print('PACKING_COUNT ' + json.dumps(out, sort_keys=True), flush=True)
