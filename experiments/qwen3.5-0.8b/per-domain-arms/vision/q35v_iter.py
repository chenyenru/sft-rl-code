"""The SFT data iterator for Qwen3.5-0.8B runs with images (TRACK-V.md): reads sft_data_q35v.py's train.jsonl in file
order and yields MaxText SFT batches with slot-packed images (q35v_data.build_row), global_batch_size_to_load rows at a
time, as numpy arrays (MaxText's DataLoader places them on the mesh, batch axis sharded).

Installed in place of MaxText's create_data_iterator by sft_q35v.py. Prompt and completion are tokenized apart (as
sft_q35.py makes MaxText do for text rows); images are decoded and fitted (protocol cap + grid) in a process pool a few
batches ahead. The order is the file's, so run_sft.py's resume (skip the microbatches a checkpoint consumed) replays
the same rows.
"""
import concurrent.futures as cf
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

import q35v_data as D

PREFETCH_BATCHES = 3


def _fit_file(path, sha):
  raw = Path(path).read_bytes()
  if hashlib.sha256(raw).hexdigest() != sha:
    raise ValueError(f'{path}: bytes differ from the ones the run was built with')
  return D.fit_image(raw, _RULE)


_RULE = None


def _init(rule):
  global _RULE  # pylint: disable=global-statement
  _RULE = rule


class VisionSFTIterator:

  def __init__(self, train_jsonl, recipe, tokenizer_json, rows_per_batch, pad_id, workers=None):
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
    # records are newline-delimited ASCII JSON (sft_data_q35v.py); only '\n' separates them
    self.lines = [l for l in Path(train_jsonl).read_text().split('\n') if l]
    self.tok = Tokenizer.from_file(str(tokenizer_json))
    self.max_len = int(recipe['max_length'])
    self.slots = int(recipe['images']['slots'])
    self.slot_patches = int(recipe['images']['slot_patches'])
    self.rows = int(rows_per_batch)
    self.pad_id = int(pad_id)
    self.pos = 0
    rule = D.load_protocol_image_rule()
    if recipe['images'].get('rule_values') not in (None, rule):
      raise ValueError('the protocol image rule changed since the run data was built')
    # spawn, not fork: the parent has initialized JAX and its threads
    self.pool = cf.ProcessPoolExecutor(max_workers=workers or max(2, min(16, (os.cpu_count() or 4) // 2)),
                                       mp_context=multiprocessing.get_context('spawn'), initializer=_init,
                                       initargs=(rule,))
    self.pending = []

  def __iter__(self):
    return self

  def _submit(self):
    if self.pos >= len(self.lines):
      return False
    rows = [json.loads(l) for l in self.lines[self.pos:self.pos + self.rows]]
    self.pos += len(rows)
    futs = [[self.pool.submit(_fit_file, f, h) for f, h in zip(r['images'], r['image_sha256'], strict=True)]
            for r in rows]
    self.pending.append((rows, futs))
    return True

  def __next__(self):
    while len(self.pending) < PREFETCH_BATCHES and self._submit():
      pass
    if not self.pending:
      raise StopIteration
    rows, futs = self.pending.pop(0)
    built = []
    for r, fs in zip(rows, futs):
      try:
        images = [f.result() for f in fs]
      except Exception as e:  # pylint: disable=broad-except
        # MaxText's data hook turns an exception into "no more data" (a silent early end); a SystemExit is not caught
        raise SystemExit(f'Q35V_DATA_ERROR row {r.get("id")}: {e!r}') from e
      pi = self.tok.encode(r['prompt'], add_special_tokens=False).ids
      ci = self.tok.encode(r['completion'], add_special_tokens=False).ids
      row, _ = D.build_row(pi, ci, images, self.max_len, self.slots, self.slot_patches, self.pad_id)
      built.append(row)
    while len(built) < self.rows:   # the file's tail: padding rows (no inputs, no loss)
      built.append(_empty_row(self.max_len, self.slots, self.slot_patches, self.pad_id))
    return D.collate(built)

  def close(self):
    self.pool.shutdown(wait=False, cancel_futures=True)


def _empty_row(max_len, slots, slot_patches, pad_id):
  return {
      'inputs': np.full(max_len, pad_id, np.int32), 'targets': np.full(max_len, pad_id, np.int32),
      'inputs_segmentation': np.zeros(max_len, np.int32), 'targets_segmentation': np.zeros(max_len, np.int32),
      'inputs_position': np.zeros((max_len, 3), np.int32), 'targets_position': np.arange(max_len, dtype=np.int32),
      'images': np.zeros((slots, slot_patches, 3, D.PATCH, D.PATCH), np.uint8),
      'image_grid': np.zeros((slots, 3), np.int32)}


def create_data_iterator(config, mesh):
  """MaxText's create_data_iterator(config, mesh) -> (train, eval) for a run with images (eval: none)."""
  del mesh
  import jax  # pylint: disable=import-outside-toplevel
  if jax.process_count() != 1:
    raise NotImplementedError('the vision SFT iterator is single-host (one v6e-8)')
  if config.global_batch_size_to_load != config.micro_batch_size_to_train_on:
    # loss_fn trains on the first micro_batch_size_to_train_on rows of what is loaded: the rest would be skipped
    raise ValueError(f'rows loaded {config.global_batch_size_to_load} != rows trained '
                     f'{config.micro_batch_size_to_train_on} (per_device_batch_size < 1 is not supported with images)')
  train = Path(str(config.hf_train_files))
  recipe = json.loads((train.parent / 'recipe.json').read_text())
  tok_dir = Path(str(config.tokenizer_path))
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  tj = tok_dir / 'tokenizer.json'
  pad = Tokenizer.from_file(str(tj)).token_to_id('<|fim_pad|>')
  if pad is None:
    raise ValueError('tokenizer has no <|fim_pad|>')
  it = VisionSFTIterator(train, recipe, tj, config.global_batch_size_to_load, pad)
  print(f'Q35V_ITER rows_per_batch={it.rows} file_rows={len(it.lines)} max_length={it.max_len} slots={it.slots} '
        f'slot_patches={it.slot_patches} pad_id={pad}', flush=True)
  return it, None
