"""Hugging Face golden logits on image prompts for the stage-0 logit check (TPU worker 0, runtime venv, CPU only).

    python logits_golden.py --snapshot HF_DIR --data-dir DATA_DIR --test-image MAXTEXT/tests/assets/test_image.jpg
        --out golden.pickle --meta golden.json [--max-len 2048] [--test-prompt '<bos>Describe image <|image|>']

Three prompts, in this order:
  0  MaxText's own test prompt and image (tests/end_to_end/tpu/gemma4/26b/convert_gemma4_pt.sh, USE_MULTIMODAL=true),
     with a leading <bos> (upstream has none; every training row and reformat_prompt_gemma4 have one), no response;
  1, 2  two rows of the gate set from the `data` step's parquet (only the shards report.json lists), each a full
     training example: the row's `prompt` and its `response` (the shared format, <bos> ... <|image|>question ...
     <think>\\n | reasoning </think> <answer> ... <eos>) with the row's own image. One row per domain (the first by id
     whose prompt leaves room for 128 response tokens); ids beyond --max-len are cut (the logits before the cut do not
     depend on them).

Same token ids as training, on both sides. The ids are built the way MaxText's SFT pipeline builds them
(vision_sft_preprocessing_pipeline): the prompt and the response are tokenized separately by the pipeline's own
tokenizer and tokenization function (AutoTokenizer with add_bos_token=False and add_eos_token=False, no truncation),
the prompt's image placeholder is expanded by MaxText (begin, 280 soft tokens, end), and the two id lists are
concatenated. Those ids go to Hugging Face here and, through the pickle, to MaxText in the checker. Nothing is
tokenized as one joined string. Any of these differences is a failure, not a note:
  - the pipeline's tokenizer and the tokenizers library (which the data builder counted with) disagree on a column;
  - the Hugging Face processor, given the prompt alone, returns other ids than the expanded training prompt (what a
    served model would see for this prompt differs from what training fed).

Same pixels on both sides. MaxText resizes every image to 672x960 ignoring the aspect ratio (PIL bicubic,
processor_gemma4.preprocess_mm_data_gemma4), while the Hugging Face processor keeps the aspect ratio unless the image
already has that size. So, as the upstream script does, each image is first resized to 960x672 with PIL bicubic. Then:
  - the processor must return exactly 2,520 patches (280 soft tokens), or this fails;
  - its pixel values, put back into an image the way the checker does, must equal MaxText's own preprocessing of the
    ORIGINAL image within --pix-tol (default 1.5/255), or this fails: the checker feeds the Hugging Face pixels to
    MaxText, so this is what ties the logit check to the pixels training will use.
These checks run for every prompt before the 26B weights are loaded.

Otherwise it follows the Gemma 4 branch of MaxText's tests/assets/logits_generation/generate_hf_golden_logits.py
(AutoModelForCausalLM in float32, pixel_values in float32, one pickle of {prompt, formatted_prompt, image_path, tokens,
pixel_values, logits, ...} per prompt, which tests/utils/forward_pass_logit_checker.py reads). That script is not
called: it tokenizes the joined text through the processor, loads the processor with token=True (no token is used
here), splits prompts on ';' and rewrites '<img>' / '<image>' inside the text.

For the checker's log-only image-path comparison (its S0EMB line), each point also carries image_features (the
Hugging Face vision tower + projector output, get_image_features: the 280 vectors that replace the soft tokens, as
the forward returns them in image_hidden_states),
inputs_embeds (what the language model received at every position: the scaled token embeddings with the image
features scattered in, taken from a forward pre-hook) and pix_maxdiff. Getting them never fails the golden: the meta
file's per-prompt `emb` note says why one is missing.

Prints GOLDEN_PHASE lines and ends with one GOLDEN line (or GOLDEN_FAIL <why>, exit 1).
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sys
import time

IMAGE_PLACEHOLDER = '<|image|>'
HEIGHT, WIDTH, PATCH = 672, 960, 16      # maxtext processor_gemma4 GEMMA4_IMAGE_HEIGHT / _WIDTH / _PATCH_SIZE
SOFT_TOKENS = 280
SOFT_TOKEN_ID = 258880                   # processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER
MIN_RESPONSE_TOKENS = 128
TEST_PROMPT = '<bos>Describe image <|image|>'


class GoldenError(Exception):
  pass


def log(msg):
  print(msg, flush=True)


def pick_rows(rows, max_len, n=2, min_response=MIN_RESPONSE_TOKENS):
  """n rows for the check from [{id, domain, n_prompt}]: by id, the first row of each domain whose prompt (image tokens
  included) leaves room for min_response tokens under max_len; if there are fewer domains than n, further rows by id."""
  fits = sorted((r for r in rows if r['n_prompt'] + min_response <= max_len), key=lambda r: r['id'])
  picked, seen = [], set()
  for r in fits:
    if r['domain'] not in seen:
      seen.add(r['domain'])
      picked.append(r)
  for r in fits:
    if len(picked) >= n:
      break
    if r not in picked:
      picked.append(r)
  picked = sorted(picked[:n], key=lambda r: r['id'])
  if len(picked) < n:
    raise GoldenError(f'only {len(picked)} of {len(rows)} rows have a prompt that fits {max_len} tokens with {min_response} to spare')
  return picked


def unpatchify(pv, height=HEIGHT, width=WIDTH, patch=PATCH):
  """Hugging Face pixel_values of one image as (height, width, channels), exactly as
  forward_pass_logit_checker.get_data reshapes them for MaxText."""
  if pv.ndim == 2:
    if pv.shape[0] != (height // patch) * (width // patch):
      raise GoldenError(f'the processor returned {pv.shape[0]} patches, not {(height // patch) * (width // patch)}: '
                        'it resized the image again')
    c = pv.shape[-1] // (patch * patch)
    return pv.reshape(height // patch, width // patch, patch, patch, c).transpose(0, 2, 1, 3, 4).reshape(height, width, c)
  if pv.ndim == 3:
    if pv.shape[1:] != (height, width):
      raise GoldenError(f'the processor returned pixel values of shape {pv.shape}, not (c, {height}, {width})')
    return pv.transpose(1, 2, 0)
  raise GoldenError(f'pixel values with {pv.ndim} dimensions')


def listed_shards(data_dir):
  """The shard files report.json lists, and nothing else that happens to match train-*.parquet in the directory."""
  d = Path(data_dir)
  try:
    names = [s['path'] for s in json.loads((d / 'report.json').read_text())['shards']]
  except (OSError, ValueError, KeyError, TypeError) as e:
    raise GoldenError(f'no usable report.json in {d}: {type(e).__name__}') from e
  shards = [d / n for n in names]
  missing = [p.name for p in shards if not p.is_file()]
  if not shards or missing:
    raise GoldenError(f'shards listed in report.json are missing in {d}: {missing or "none listed"}')
  return shards


def first_difference(a, b):
  """'equal', or where two id lists first differ (for the failure line)."""
  if list(a) == list(b):
    return 'equal'
  n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
  return f'lengths {len(a)} and {len(b)}, first difference at {n}: {list(a[n:n + 4])} against {list(b[n:n + 4])}'


def training_ids(sft_tok, lib_tok, name, prompt, response, expand, tokenize):
  """(prompt ids with the image tokens expanded, response ids): what MaxText's SFT pipeline feeds the model for a row.
  sft_tok is the pipeline's tokenizer, `tokenize` its tokenization function (each column on its own, no truncation) and
  `expand` MaxText's image-token expansion; lib_tok is the tokenizers library the data builder counted with."""
  columns = {'prompt': prompt}
  if response:
    columns['response'] = response
  ids = tokenize(dict(columns), sft_tok, False, None, list(columns))
  for column, text in columns.items():
    how = first_difference(ids[column], lib_tok.encode(text, add_special_tokens=False).ids)
    if how != 'equal':
      raise GoldenError(f'{name}: {column}_ids_differ between the SFT pipeline tokenizer and the tokenizers library ({how})')
  prompt_ids = [int(x) for x in expand(list(ids['prompt']))]
  if sum(1 for x in prompt_ids if x == SOFT_TOKEN_ID) != SOFT_TOKENS:
    raise GoldenError(f'{name}: the expanded prompt does not hold exactly {SOFT_TOKENS} image soft tokens')
  return prompt_ids, [int(x) for x in ids.get('response', [])]


def load_prompts(args, tok):
  """[(name, prompt text, response text, PIL image, image sha256)]: the upstream test prompt, then the gate rows."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  rows = []
  for shard in listed_shards(args.data_dir):
    for r in pq.read_table(shard, columns=['id', 'domain', 'prompt', 'response']).to_pylist():
      n_prompt = len(tok.encode(r['prompt'], add_special_tokens=False).ids) + SOFT_TOKENS + 1
      rows.append(dict(id=r['id'], domain=r['domain'], n_prompt=n_prompt, prompt=r['prompt'], response=r['response'], shard=shard))
  picked = pick_rows(rows, args.max_len)
  test_bytes = Path(args.test_image).read_bytes()
  prompts = [('maxtext_test', args.test_prompt, '', Image.open(io.BytesIO(test_bytes)), hashlib.sha256(test_bytes).hexdigest())]
  for r in picked:
    got = pq.read_table(r['shard'], columns=['id', 'image'], filters=[('id', '=', r['id'])]).to_pylist()
    if len(got) != 1 or not got[0]['image'] or not got[0]['image'].get('bytes'):
      raise GoldenError(f"row {r['id']}: no image bytes in {r['shard'].name}")
    raw = got[0]['image']['bytes']
    prompts.append((r['id'], r['prompt'], r['response'], Image.open(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()))
  return prompts


def prepare(processor, name, prompt, prompt_ids, response_ids, image, args):
  """Model inputs for one example and its record: the Hugging Face processor's image tensors with the training ids
  (cut to max_len), after the pixel check and the check that the processor's own prompt ids are the training ones."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  import torch  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  from maxtext.multimodal import processor_gemma4  # pylint: disable=import-outside-toplevel
  if prompt.count(IMAGE_PLACEHOLDER) != 1:
    raise GoldenError(f'{name}: {prompt.count(IMAGE_PLACEHOLDER)} image placeholders in the prompt')
  rgb = image.convert('RGB')
  # PIL resize takes (width, height); with exactly MaxText's size the processor has nothing left to resize or pad
  resized = rgb.resize((WIDTH, HEIGHT), resample=Image.Resampling.BICUBIC)
  hf_prompt = prompt.replace(IMAGE_PLACEHOLDER, getattr(processor, 'image_token', IMAGE_PLACEHOLDER))
  inputs = processor(text=hf_prompt, images=resized, return_tensors='pt', add_special_tokens=False)
  inputs['pixel_values'] = inputs['pixel_values'].to(torch.float32)
  # what the Hugging Face processor (and a server built on it) makes of this prompt must be what training fed
  served = inputs['input_ids'][0].tolist()
  how = first_difference(served, prompt_ids)
  if how != 'equal':
    raise GoldenError(f'{name}: prompt_ids_differ between the Hugging Face processor and the SFT pipeline ({how})')
  if len(prompt_ids) > args.max_len:
    raise GoldenError(f'{name}: the prompt has {len(prompt_ids)} tokens, more than max_len {args.max_len}')
  # pixels: Hugging Face's processor on the pre-resized image against MaxText's own preprocessing of the original
  hf_image = unpatchify(inputs['pixel_values'][0].numpy())
  mt_image = processor_gemma4.preprocess_mm_data_gemma4(np.asarray(rgb)).pixel_values[0, 0]
  if hf_image.shape != mt_image.shape:
    raise GoldenError(f'{name}: pixel shapes differ, Hugging Face {hf_image.shape}, MaxText {mt_image.shape}')
  pix = float(np.abs(hf_image.astype(np.float64) - mt_image.astype(np.float64)).max())
  if not pix <= args.pix_tol:
    raise GoldenError(f'{name}: pixels_differ max_abs={pix:.4g} (tolerance {args.pix_tol:.4g}; Hugging Face range '
                      f'{hf_image.min():.3g}..{hf_image.max():.3g}, MaxText {mt_image.min():.3g}..{mt_image.max():.3g})')
  # the training example: prompt ids + response ids, as SFTPromptMaskingVision concatenates them
  full = len(prompt_ids) + len(response_ids)
  ids = (prompt_ids + response_ids)[:args.max_len]
  n_prompt = len(prompt_ids)
  for key in list(inputs.keys()):
    value = inputs[key]
    if key == 'pixel_values' or getattr(value, 'ndim', 0) != 2 or value.shape[1] != n_prompt:
      continue   # image tensors stay as the processor made them
    if key == 'input_ids':
      inputs[key] = torch.tensor([ids], dtype=value.dtype)
    elif key == 'attention_mask':
      inputs[key] = torch.ones((1, len(ids)), dtype=value.dtype)
    else:        # a per-token mask of the prompt (image-token types): the response tokens are text, 0
      inputs[key] = torch.cat([value, torch.zeros((1, len(ids) - n_prompt), dtype=value.dtype)], dim=1)
  if inputs['input_ids'][0].tolist() != ids:
    raise GoldenError(f'{name}: the model inputs do not carry the training ids')
  record = dict(name=name, tokens=len(ids), full_tokens=full, prompt_tokens=n_prompt, truncated=full > args.max_len,
                ids='sft_pipeline', pix_maxdiff=pix, image_size=list(image.size))
  return hf_prompt, inputs, record


def image_embeddings(features, embeds, tokens):
  """(image_features, inputs_embeds, note) for one point, log only: the forward's own image features (its output's
  image_hidden_states: get_image_features' pooler output, the vectors it scattered into the soft-token rows) and the
  language model's input embeddings caught by the forward pre-hook, as float32 numpy (num soft tokens, hidden) and
  (tokens, hidden), or (None, None, why). Never raises: a missing comparison must not fail the golden."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  import torch  # pylint: disable=import-outside-toplevel
  try:
    if embeds is None or features is None:
      return None, None, 'no_inputs_embeds' if embeds is None else 'no_image_hidden_states'
    feats = torch.cat(list(features), dim=0) if isinstance(features, (list, tuple)) else features
    feats = feats.detach().to(torch.float32).cpu().numpy().reshape(-1, feats.shape[-1])
    emb = embeds[0].detach().to(torch.float32).cpu().numpy()
    soft = np.asarray(tokens) == SOFT_TOKEN_ID
    if emb.shape[0] != soft.size or feats.shape != (int(soft.sum()), emb.shape[-1]):
      return None, None, f"shapes_features_{'x'.join(map(str, feats.shape))}_embeds_{'x'.join(map(str, emb.shape))}"
    residual = float(np.abs(emb[soft] - feats).max())   # 0 unless the soft-token rows are not these features
    return feats, emb, 'ok' if residual == 0 else f'features_vs_embeds_maxabs={residual:.3g}'
  except Exception as e:  # pylint: disable=broad-exception-caught
    return None, None, f'error_{type(e).__name__}'


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument('--snapshot', required=True)
  ap.add_argument('--data-dir', required=True)
  ap.add_argument('--test-image', required=True)
  ap.add_argument('--test-prompt', default=TEST_PROMPT)
  ap.add_argument('--max-len', type=int, default=2048)
  ap.add_argument('--pix-tol', type=float, default=1.5 / 255)
  ap.add_argument('--out', required=True)
  ap.add_argument('--meta', required=True)
  args = ap.parse_args(argv)
  t0 = time.time()
  try:
    import numpy as np  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel
    import transformers  # pylint: disable=import-outside-toplevel
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer  # pylint: disable=import-outside-toplevel
    from maxtext.input_pipeline import input_pipeline_utils  # pylint: disable=import-outside-toplevel
    from maxtext.multimodal import processor_gemma4  # pylint: disable=import-outside-toplevel
    torch.set_num_threads(max(1, (os.cpu_count() or 8) - 4))
    tok = Tokenizer.from_file(str(Path(args.snapshot) / 'tokenizer.json'))
    if tok.encode(IMAGE_PLACEHOLDER, add_special_tokens=False).ids != [SOFT_TOKEN_ID]:
      raise GoldenError(f'tokenizer: {IMAGE_PLACEHOLDER} is not token {SOFT_TOKEN_ID}')
    # the SFT pipeline's own tokenizer, tokenization function and image-token expansion
    # (hf_data_processing.vision_sft_preprocessing_pipeline; one image per example)
    sft_tok = AutoTokenizer.from_pretrained(args.snapshot, add_bos_token=False, add_eos_token=False, legacy=False,
                                            extra_special_tokens={})
    expand = lambda ids: np.asarray(processor_gemma4.add_extra_tokens_for_images_gemma4(np.asarray(ids), max_num_images=1)).tolist()
    log('GOLDEN_PHASE prompts')
    prompts = load_prompts(args, tok)
    processor = AutoProcessor.from_pretrained(args.snapshot)
    prepared = []
    for name, prompt, response, image, image_sha in prompts:
      prompt_ids, response_ids = training_ids(sft_tok, tok, name, prompt, response, expand, input_pipeline_utils.tokenization)
      hf_text, inputs, record = prepare(processor, name, prompt, prompt_ids, response_ids, image, args)
      record['image_sha256'] = image_sha
      prepared.append((hf_text, inputs, record))
      log(f"GOLDEN_PHASE checked {name} tokens={record['tokens']} of {record['full_tokens']} "
          f"(prompt {record['prompt_tokens']}) pix_maxdiff={record['pix_maxdiff']:.3g} ids=sft_pipeline")
    log('GOLDEN_PHASE load_model')
    model = AutoModelForCausalLM.from_pretrained(args.snapshot, dtype=torch.float32)
    model.eval()
    log(f'GOLDEN_PHASE forward load_s={round(time.time() - t0)}')
    # what the language model receives (Gemma4Model.forward passes inputs_embeds by keyword), for the S0EMB comparison
    caught = {}
    try:
      model.model.language_model.register_forward_pre_hook(
          lambda _m, _a, kw: caught.__setitem__('embeds', kw.get('inputs_embeds')), with_kwargs=True)
    except Exception:  # pylint: disable=broad-exception-caught
      pass   # no hook: every point's emb note says no_inputs_embeds
    data = []
    for hf_text, inputs, record in prepared:
      caught.clear()
      with torch.no_grad():
        out = model(**inputs)
        logits = out.logits.cpu().to(torch.float32).numpy()
      point = dict(prompt=hf_text, formatted_prompt=hf_text, image_path=record['name'])
      for key, value in inputs.items():
        value = value.cpu().numpy()
        point['tokens' if key == 'input_ids' else key] = value[0] if value.ndim > 0 else value
      point['logits'] = logits[0]
      if point['logits'].shape[0] != record['tokens'] or not np.isfinite(point['logits']).all():
        raise GoldenError(f"{record['name']}: logits of shape {point['logits'].shape} for {record['tokens']} tokens, or not finite")
      feats, embeds, record['emb'] = image_embeddings(getattr(out, 'image_hidden_states', None), caught.get('embeds'),
                                                      point['tokens'])
      del out
      if feats is not None:
        point['image_features'], point['inputs_embeds'] = feats, embeds
      point['pix_maxdiff'] = record['pix_maxdiff']
      data.append(point)
      log(f"GOLDEN_PHASE forward_done {record['name']} logits={list(point['logits'].shape)} emb={record['emb']}")
    with open(args.out, 'wb') as f:
      pickle.dump(data, f)
    digest = hashlib.sha256()
    with open(args.out, 'rb') as f:
      for block in iter(lambda: f.read(1 << 24), b''):
        digest.update(block)
    meta = dict(prompts=[r for _, _, r in prepared], max_len=args.max_len, pix_tol=args.pix_tol,
                pickle_sha256=digest.hexdigest(), pickle_bytes=os.path.getsize(args.out), seconds=round(time.time() - t0),
                versions=dict(transformers=transformers.__version__, torch=torch.__version__), dtype='float32')
    Path(args.meta).write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
  except GoldenError as e:
    log(f'GOLDEN_FAIL {e}')
    return 1
  log(f"GOLDEN n={len(data)} tokens={'/'.join(str(r['tokens']) for _, _, r in prepared)} seconds={meta['seconds']}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
