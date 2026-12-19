"""Host-side image preprocessing for Qwen3.5-0.8B training with images (TRACK-V.md): what Hugging Face's
Qwen3.5 processor and `Qwen3_5Model.get_rope_index` compute, in numpy, laid out for MaxText's slot-packed vision
tower (models/qwen3_5_vision.py in the qwen35-08b-vision fork branch).

One training row is a rendered prompt (Qwen3.5's own chat template; one `<|vision_start|><|image_pad|><|vision_end|>`
per image) plus its SFT completion, and the row's images. Each image is first fitted with the stage-0 eval protocol's
rule (stage0/images.py: pixel cap, then one of the fixed grids), so training sees exactly the pixels the evals do; the
fixed grids are fixed points of smart_resize, so the processor would not resize them again.

Batch arrays (MaxText SFT names; S = max_target_length, N = image slots per row, P = patches per slot):
  inputs, targets               int32 [S]        targets[i] = inputs[i + 1]
  inputs_segmentation           int32 [S]        1 on real tokens, 0 on padding
  targets_segmentation          int32 [S]        1 where targets[i] is a completion token (the loss mask)
  inputs_position               int32 [S, 3]     M-RoPE (t, h, w) positions, get_rope_index's rule
  targets_position              int32 [S]        0..S-1 (unused by the loss)
  images                        uint8 [N, P, 3, 16, 16]   each slot one image's patches, Hugging Face order
  image_grid                    int32 [N, 3]     (t, h, w) per slot in patches; 0 for an empty slot
"""
import numpy as np

PATCH = 16
MERGE = 2
TEMPORAL = 2
IMAGE_PAD_ID = 248056      # <|image_pad|>
VISION_START_ID = 248053   # <|vision_start|>
VISION_END_ID = 248054     # <|vision_end|>


def image_grid(height, width):
  """(t, h, w) in patches of an image already at a smart_resize fixed point (sides multiples of 32)."""
  if height % (PATCH * MERGE) or width % (PATCH * MERGE):
    raise ValueError(f'image {width}x{height} is not a multiple of {PATCH * MERGE} px; fit it to the grid first')
  return (1, height // PATCH, width // PATCH)


def patchify(img):
  """uint8 [H, W, 3] -> uint8 [h * w, 3, 16, 16]: Hugging Face Qwen2-VL processor patch order (spatial-merge blocks
  row-major, then the 2 x 2 patches of a block row-major; per patch channel-major), without the temporal copy (a still
  image's two frames are identical; the encoder rebuilds them)."""
  img = np.asarray(img)
  if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
    raise ValueError(f'expected uint8 [H, W, 3], got {img.dtype} {img.shape}')
  _, gh, gw = image_grid(img.shape[0], img.shape[1])
  x = img.transpose(2, 0, 1)  # C, H, W
  x = x.reshape(3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
  x = x.transpose(1, 4, 2, 5, 0, 3, 6)  # bh, bw, mh, mw, C, ph, pw
  return np.ascontiguousarray(x.reshape(gh * gw, 3, PATCH, PATCH))


def hf_pixel_values(img):
  """The processor's pixel_values for one image, float32 [h * w, 3 * 2 * 16 * 16] (for tests and the parity check):
  (x - 127.5) / 127.5 with the frame repeated over the temporal patch."""
  p = patchify(img).astype(np.float32)
  p = (p - 127.5) / 127.5
  p = np.repeat(p[:, :, None], TEMPORAL, axis=2)  # n, C, T, ph, pw
  return p.reshape(p.shape[0], -1)


def expand_image_pads(ids, grids):
  """Replace the k-th single <|image_pad|> by (h / 2) * (w / 2) copies for image k's grid."""
  ids = list(ids)
  pads = [i for i, t in enumerate(ids) if t == IMAGE_PAD_ID]
  if len(pads) != len(grids):
    raise ValueError(f'{len(pads)} <|image_pad|> tokens for {len(grids)} images')
  out, k = [], 0
  for t in ids:
    if t == IMAGE_PAD_ID:
      gt, gh, gw = grids[k]
      out.extend([IMAGE_PAD_ID] * (gt * gh * gw // (MERGE * MERGE)))
      k += 1
    else:
      out.append(t)
  return out


def mrope_positions(ids, grids):
  """int32 [len(ids), 3]: Qwen3_5Model.get_rope_index (transformers 5.15.1) for one sequence without padding.

  Text tokens (the vision start/end markers included) advance all three axes together. A run of image k's tokens
  gets t = start, h = start + row, w = start + col over its merged (h / 2, w / 2) grid; the next position is then
  start + max(h, w) / 2."""
  ids = np.asarray(ids)
  is_img = ids == IMAGE_PAD_ID
  pos = np.zeros((len(ids), 3), np.int64)
  cur, i, k = 0, 0, 0
  while i < len(ids):
    if not is_img[i]:
      j = i
      while j < len(ids) and not is_img[j]:
        j += 1
      pos[i:j] = (cur + np.arange(j - i))[:, None]
      cur += j - i
      i = j
      continue
    gt, gh, gw = grids[k]
    lh, lw = gh // MERGE, gw // MERGE
    n = gt * lh * lw
    if i + n > len(ids) or not is_img[i:i + n].all():
      raise ValueError(f'image {k}: expected {n} image tokens at {i}')
    tt, hh, ww = np.meshgrid(np.arange(gt), np.arange(lh), np.arange(lw), indexing='ij')
    pos[i:i + n, 0] = tt.reshape(-1) + cur
    pos[i:i + n, 1] = hh.reshape(-1) + cur
    pos[i:i + n, 2] = ww.reshape(-1) + cur
    cur += max(gh, gw) // MERGE
    i += n
    k += 1
  if k != len(grids):
    raise ValueError(f'{k} image runs for {len(grids)} images')
  return pos.astype(np.int32)


def build_row(prompt_ids, completion_ids, images, max_len, n_slots, slot_patches, pad_id):
  """One SFT row. prompt_ids has one <|image_pad|> per image (in image order); images are uint8 [H, W, 3] arrays
  already fitted to the protocol grid. Raises if the row does not fit (the caller drops it and counts it).

  Returns the dict of batch arrays (module docstring) and the row's sequence length."""
  if len(images) > n_slots:
    raise ValueError(f'{len(images)} images > {n_slots} slots')
  grids = [image_grid(im.shape[0], im.shape[1]) for im in images]
  prompt = expand_image_pads(prompt_ids, grids)
  seq = prompt + list(completion_ids)
  if len(seq) > max_len:
    raise ValueError(f'row is {len(seq)} tokens > max_target_length {max_len}')
  n = len(seq)
  pos = mrope_positions(seq, grids)
  out = {
      'inputs': np.full(max_len, pad_id, np.int32),
      'targets': np.full(max_len, pad_id, np.int32),
      'inputs_segmentation': np.zeros(max_len, np.int32),
      'targets_segmentation': np.zeros(max_len, np.int32),
      'inputs_position': np.zeros((max_len, 3), np.int32),
      'targets_position': np.arange(max_len, dtype=np.int32),
      'images': np.zeros((n_slots, slot_patches, 3, PATCH, PATCH), np.uint8),
      'image_grid': np.zeros((n_slots, 3), np.int32),
  }
  out['inputs'][:n] = seq
  out['targets'][:n - 1] = seq[1:]
  out['inputs_segmentation'][:n] = 1
  out['targets_segmentation'][len(prompt) - 1:n - 1] = 1  # predicting completion tokens
  out['inputs_position'][:n] = pos
  for k, im in enumerate(images):
    p = patchify(im)
    if p.shape[0] > slot_patches:
      raise ValueError(f'image {k} has {p.shape[0]} patches > slot size {slot_patches}')
    out['images'][k, :p.shape[0]] = p
    out['image_grid'][k] = grids[k]
  return out, n


def collate(rows):
  return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


# ---- images as the eval protocol sees them (stage0/images.py: pixel cap, then the fixed grid) ----

def _stage0():
  import sys  # pylint: disable=import-outside-toplevel
  from pathlib import Path  # pylint: disable=import-outside-toplevel
  d = Path(__file__).resolve().parent.parent / 'stage0'
  if str(d) not in sys.path:
    sys.path.insert(0, str(d))
  import images  # pylint: disable=import-outside-toplevel
  return images


def load_protocol_image_rule():
  import json  # pylint: disable=import-outside-toplevel
  from pathlib import Path  # pylint: disable=import-outside-toplevel
  p = json.loads((Path(__file__).resolve().parent.parent / 'stage0' / 'protocol.json').read_text())
  return p['image']


def fitted_size(width, height, rule):
  """(W, H) the protocol turns a width x height image into (cap, then grid), without decoding it."""
  im = _stage0()
  w, h = im.capped_size(width, height, rule['max_pixels'])
  g = im.grid_size(w, h, rule.get('grid'))
  return g if g is not None else (w, h)


def fit_image(raw, rule):
  """uint8 [H, W, 3] of an encoded image (bytes) after the protocol's cap and grid fit (Resolver for Vero rows,
  ChartQA parquet images and PaperScorer pages: the same two steps)."""
  im = _stage0()
  out = im.to_grid(im.cap_pixels(im._open(raw), rule['max_pixels']), rule.get('grid'))  # pylint: disable=protected-access
  if im.smart_resize(out.size[1], out.size[0]) != (out.size[1], out.size[0]):
    raise ValueError(f'grid {out.size} is not a fixed point of smart_resize')
  return np.asarray(out, dtype=np.uint8)


def image_tokens_of_size(width, height, rule):
  w, h = fitted_size(width, height, rule)
  return (w // (PATCH * MERGE)) * (h // (PATCH * MERGE)), (h // PATCH) * (w // PATCH)
