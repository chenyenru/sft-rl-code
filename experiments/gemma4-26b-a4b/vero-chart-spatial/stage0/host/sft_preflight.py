"""CPU preflight of the image SFT data path (TPU worker 0, runtime venv, JAX_PLATFORMS=cpu; no accelerator is touched).
host/sft.sh runs it before any trainer starts.

    python sft_preflight.py --data-dir DATA --report DATA/report.json --snapshot HF_DIR --recipe sft_recipe.json
        --plan plan.json --maxtext MAXTEXT_TREE --worker-dir FILES/worker --prompts FILES/prompts --work DIR --out preflight.json

Two parts.
  A. Without MaxText's pipeline (pyarrow, tokenizers, PIL and MaxText's own processor_gemma4):
     - how many dataset shards `datasets` sees for the parquet (streaming, as MaxText loads it). With fewer shards than
       hosts that load data, MaxText gives host h the examples h, h+H, h+2H, ...; microbatch k is then rows
       [k*micro, (k+1)*micro) of the file;
     - for every row: one <|image|> token and one leading <bos> in the prompt, one closing <eos> in the response, and
       the prompt's expansion (<|image|> -> begin, 280 soft tokens, end: 282 tokens) plus the response within the
       training length;
     - the image array MaxText's preprocessing builds for one image: (1, 1, 672, 960, 3) float32 in [0, 1];
     - expected_total_weights: for each microbatch the trainer will run, the number of loss-counted targets its rows
       carry (their response tokens). host/sft_run.py compares MaxText's logged learning/total_weights with these.
  B. MaxText's vision_sft_preprocessing_pipeline itself, on CPU, as worker 0 will run it (host index 0 of the hosts
     that load real data, this worker's rows per microbatch): one batch, which must hold images of shape
     (rows, 1, 672, 960, 3), inputs equal to part A's expansion of the same rows, exactly one <bos> / one <eos> per row
     (the overlay worker's own batch check), and as many loss-counted targets as part A expects.
A mismatch in content fails (PREFLIGHT_FAIL, exit 1), and so does anything that goes wrong once a batch exists: a
batch without `images`, with another shape or dtype, or one that cannot be read. Only when part B cannot be SET UP on
this host's CPU (the config or the loader raises before a batch exists) is that reported as pipeline=unavailable with
the error, and the step goes on: the trainer runs the same pipeline on every host and asserts on its first batches both
the <bos>/<eos> layout (SFT_EOS_CHECK) and a real image on every real row (SFT_IMAGE_CHECK).
Prints PREFLIGHT_PHASE lines and one PREFLIGHT line; writes --out (the result tokens and expected_total_weights).
"""
import argparse
import glob
import io
import json
import os
from pathlib import Path
import sys
import traceback

IMAGE_ID, BEGIN_ID, END_ID, SOFT = 258880, 255999, 258882, 280   # maxtext processor_gemma4 constants (setup.sh checks them)
BOS_ID, EOS_ID, PAD_ID = 2, 1, 0
HEIGHT, WIDTH = 672, 960


class Mismatch(Exception):
  pass


def log(msg):
  print(msg, flush=True)


def expand(ids):
  """MaxText's expansion of the image placeholder (processor_gemma4.add_extra_tokens_for_images_gemma4)."""
  out = []
  for t in ids:
    out.extend([BEGIN_ID] + [IMAGE_ID] * SOFT + [END_ID] if t == IMAGE_ID else [t])
  return out


def expected_total_weights(response_lengths, micro, steps):
  """Loss-counted targets per microbatch when microbatch k is rows [k*micro, (k+1)*micro) of the file."""
  return [sum(response_lengths[k * micro:(k + 1) * micro]) for k in range(steps) if (k + 1) * micro <= len(response_lengths)]


def part_a(a, plan):
  import numpy as np  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  import datasets  # pylint: disable=import-outside-toplevel
  from maxtext.multimodal import processor_gemma4  # pylint: disable=import-outside-toplevel
  report = json.loads(Path(a.report).read_text())
  shards = [str(Path(a.data_dir) / s['path']) for s in report['shards']]
  if sorted(shards) != sorted(glob.glob(str(Path(a.data_dir) / 'train-*.parquet'))):
    raise Mismatch('the parquet shards in the data directory are not exactly the ones report.json lists')
  tok = Tokenizer.from_file(str(Path(a.snapshot) / 'tokenizer.json'))
  ids = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731
  rows, first_image = [], None
  for shard in shards:
    table = pq.read_table(shard, columns=['id', 'prompt', 'response'])
    for r in table.to_pylist():
      p, q = ids(r['prompt']), ids(r['response'])
      bad = []
      if p[:1] != [BOS_ID] or p.count(BOS_ID) != 1 or BOS_ID in q:
        bad.append('<bos>')
      if q[-1:] != [EOS_ID] or q.count(EOS_ID) != 1 or EOS_ID in p:
        bad.append('<eos>')
      if p.count(IMAGE_ID) != 1 or IMAGE_ID in q:
        bad.append('<|image|>')
      if len(p) + SOFT + 1 + len(q) > plan['max_length']:
        bad.append(f"length {len(p) + SOFT + 1 + len(q)} > {plan['max_length']}")
      if bad:
        raise Mismatch(f"row {r['id']}: {', '.join(bad)}")
      rows.append(dict(id=r['id'], prompt=expand(p), response=q))
  if len(rows) != plan['rows']:
    raise Mismatch(f"{len(rows)} rows in the shards, the plan has {plan['rows']}")
  raw = pq.read_table(shards[0], columns=['image']).slice(0, 1).to_pylist()[0]['image']['bytes']
  with Image.open(io.BytesIO(raw)) as im:
    first_image = processor_gemma4.preprocess_mm_data_gemma4(np.asarray(im.convert('RGB'))).pixel_values
  if first_image.shape != (1, 1, HEIGHT, WIDTH, 3) or str(first_image.dtype) != 'float32' \
      or not 0.0 <= float(first_image.min()) <= float(first_image.max()) <= 1.0:
    raise Mismatch(f'one preprocessed image is {first_image.shape} {first_image.dtype}, not (1, 1, {HEIGHT}, {WIDTH}, 3) float32 in [0, 1]')
  ds = datasets.load_dataset('parquet', data_files=str(Path(a.data_dir) / 'train-*.parquet'), split='train', streaming=True)
  n_shards = int(getattr(ds, 'n_shards', 1))
  expected = None
  if n_shards < plan['real_hosts']:   # MaxText then splits by example index: microbatches are consecutive file rows
    expected = expected_total_weights([len(r['response']) for r in rows], plan['micro'], plan['steps'])
  return rows, n_shards, expected


def part_b(a, plan, rows, recipe, by_index):
  """One batch of MaxText's own pipeline on CPU. Returns the image shape; raises Mismatch on wrong content and any
  other exception when the pipeline cannot be set up here."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  import jax  # pylint: disable=import-outside-toplevel
  import datasets  # pylint: disable=import-outside-toplevel
  from jax.sharding import Mesh  # pylint: disable=import-outside-toplevel
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.input_pipeline import hf_data_processing  # pylint: disable=import-outside-toplevel
  n = plan['rows_per_host']
  over = dict(per_device_batch_size=n, ici_fsdp_parallelism=1, ici_tensor_parallelism=1, tokenizer_path=a.snapshot,
              tokenizer_type='huggingface', chat_template_path=str(Path(a.prompts) / 'chat_template.jinja'),
              hf_train_files=str(Path(a.data_dir) / 'train-*.parquet'), base_output_directory=str(Path(a.work) / 'preflight-out'),
              run_name='preflight', skip_jax_distributed_system='true', enable_checkpointing='false', steps=2,
              gradient_accumulation_steps=1, grain_worker_count=0, jax_cache_dir=str(Path(a.work) / 'jax-cache'))
  argv = ([sys.argv[0], f'{a.maxtext}/src/maxtext/configs/post_train/sft.yml']
          + [x for x in recipe['maxtext_args'] if x.split('=', 1)[0] not in over] + [f'{k}={v}' for k, v in over.items()])
  config = pyconfig.initialize_pydantic(argv)
  ds = datasets.load_dataset(config.hf_path, data_files=config.hf_train_files, split=config.train_split, streaming=True)
  mesh = Mesh(np.array(jax.devices()[:1]), ('data',))
  it = hf_data_processing.vision_sft_preprocessing_pipeline(
      dataset=ds, config=config, dataloading_host_index=0, dataloading_host_count=plan['real_hosts'], global_mesh=mesh,
      text_columns=config.train_data_columns, image_column=config.train_image_column,
      global_batch_size=config.global_batch_size_to_load)
  raw = next(iter(it))
  # ---- from here on a batch exists: whatever is wrong with it is a finding (PREFLIGHT_FAIL), never "unavailable"
  try:
    return check_batch({k: np.asarray(v) for k, v in raw.items()}, plan, rows, by_index, a.worker_dir)
  except Mismatch:
    raise
  except Exception as e:  # pylint: disable=broad-except
    raise Mismatch(f'the pipeline batch could not be checked: {type(e).__name__}: {str(e)[:200]}') from e


def check_batch(batch, plan, rows, by_index, worker_dir):
  """One materialized pipeline batch (numpy arrays) of worker 0. Returns (image shape, rows checked); Mismatch for a
  batch without `images`, with another image shape or dtype, an all-zero image, other tokens than the file rows', a
  wrong target count, or a broken <bos>/<eos> layout."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  n = plan['rows_per_host']
  if 'images' not in batch:
    raise Mismatch(f'the pipeline batch has no images array (keys {sorted(batch)}): training would run without images')
  images, inputs = batch['images'], batch['inputs']
  if images.shape != (n, 1, HEIGHT, WIDTH, 3) or str(images.dtype) != 'float32':
    raise Mismatch(f'pipeline images are {images.shape} {images.dtype}, not ({n}, 1, {HEIGHT}, {WIDTH}, 3) float32')
  if not 0.0 <= float(images.min()) <= float(images.max()) <= 1.0:
    raise Mismatch(f'pipeline images span {images.min()}..{images.max()}, not [0, 1]')
  blank = [j for j in range(n) if not images[j].any()]
  if blank:
    raise Mismatch(f'pipeline rows {blank} carry an all-zero image')
  if inputs.shape != (n, plan['max_length']):
    raise Mismatch(f"pipeline inputs are {inputs.shape}, not ({n}, {plan['max_length']})")
  weights = 0
  for j in range(n):
    got = inputs[j].tolist()
    if got.count(IMAGE_ID) != SOFT or got.count(BEGIN_ID) != 1 or got.count(END_ID) != 1 \
        or got[got.index(BEGIN_ID):got.index(END_ID) + 1] != [BEGIN_ID] + [IMAGE_ID] * SOFT + [END_ID]:
      raise Mismatch(f'pipeline row {j}: {got.count(IMAGE_ID)} soft tokens, {got.count(BEGIN_ID)} begin, {got.count(END_ID)} '
                     'end, or not one contiguous run of 282')
    if by_index:   # host 0 of H loading hosts holds file rows 0, H, 2H, ...
      row = rows[j * plan['real_hosts']]
      want = row['prompt'] + row['response']
      if got[:len(want)] != want or any(t != PAD_ID for t in got[len(want):]):
        d = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
        raise Mismatch(f"pipeline row {j} is not file row {j * plan['real_hosts']} ({row['id']}) tokenized and expanded: "
                       f'first difference at token {d}')
      weights += len(row['response'])
  counted = int((batch['targets_segmentation'] != 0).sum())
  if by_index and counted != weights:
    raise Mismatch(f'the pipeline batch counts {counted} targets, its rows have {weights} response tokens')
  if worker_dir not in sys.path:
    sys.path.insert(0, worker_dir)
  import batch_checks  # pylint: disable=import-outside-toplevel,import-error
  try:
    checked = batch_checks.check_sft_batch(batch)   # raises ValueError naming the rows that break the <bos>/<eos> layout
  except ValueError as e:
    raise Mismatch(str(e)) from e
  if checked != n:
    raise Mismatch(f'the batch check saw {checked} rows, not {n}')
  return 'x'.join(map(str, images.shape)), n


def main(argv=None):
  ap = argparse.ArgumentParser()
  for name in ('data-dir', 'report', 'snapshot', 'recipe', 'plan', 'maxtext', 'worker-dir', 'prompts', 'work', 'out'):
    ap.add_argument(f'--{name}', required=True)
  a = ap.parse_args(argv)
  plan, recipe = json.loads(Path(a.plan).read_text()), json.loads(Path(a.recipe).read_text())
  os.makedirs(a.work, exist_ok=True)
  try:
    log('PREFLIGHT_PHASE rows')
    rows, n_shards, expected = part_a(a, plan)
    log(f'PREFLIGHT_PHASE pipeline n_shards={n_shards} rows={len(rows)}')
    try:
      shape, checked = part_b(a, plan, rows, recipe, expected is not None)
      pipeline, bos_eos = 'ok', f'{checked}/{checked}'
    except Mismatch:
      raise
    except Exception as e:  # pylint: disable=broad-except
      traceback.print_exc()
      shape, bos_eos = f'1x1x{HEIGHT}x{WIDTH}x3', f'{len(rows)}/{len(rows)}_by_tokenizer'
      pipeline = f'unavailable:{type(e).__name__}:{str(e)[:120]}'
  except Mismatch as e:
    log(f'PREFLIGHT_FAIL {e}')
    return 1
  tokens = [f"preflight={'ok' if pipeline == 'ok' else 'pipeline_unavailable'}", f'n_shards={n_shards}', f'image_shape={shape}',
            f'image_tokens={SOFT + 2}', f'bos_eos={bos_eos}']
  Path(a.out).write_text(json.dumps(dict(tokens=tokens, pipeline=pipeline, n_shards=n_shards, rows=len(rows),
                                         expected_total_weights=expected), indent=1) + '\n')
  log('PREFLIGHT ' + ' '.join(tokens) + ('' if pipeline == 'ok' else f' pipeline={pipeline}'))
  return 0


if __name__ == '__main__':
  sys.exit(main())
