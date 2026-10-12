"""Token distribution of every SFT update (user 2026-10-12), saved per optimizer update.

(A) per-sequence token counts: prompt (non-loss) tokens, completion (loss) tokens, padded length.
(B) the model's next-token distribution on every completion token it trains on, from the parameters the
    update starts from (both microbatches of an update see the same parameters under optax.MultiSteps):
    log-probability of the target token, entropy, and the top-5 token ids with their log-probabilities.

The forward pass and logits are the loss's own: MaxText's NNX model call in train mode with dropout off,
the sown final hidden states, and the output head applied in num_vocab_tiling chunks
(`logits_from_hidden_states_for_vocab_tiling`, as `vocab_tiling_nnx_loss`), so no full-vocabulary logits
tensor is materialized. Outputs are replicated (small) and written by JAX process 0 as one compressed .npz
per update, uploaded create-once to the run's regional bucket prefix in a background thread.
This pass is extra compute: it is timed as the budget 'scoring' phase and its FLOPs are recorded under
'tokenstats_forward' (2N per padded token), kept out of the SFT training FLOP totals.
"""
from __future__ import annotations

import functools
import io
import json
import queue
import threading
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec as P

TOP_K = 5


def _get(example, key):
  return example.get(key) if isinstance(example, dict) else getattr(example, key, None)


def make_stats_fn(num_tiles, train_rows=None):
  def stats(graphdef, state, inputs, positions, segments, targets, target_segments):
    # Only the rows MaxText's loss_fn trains on (per_device_batch_size < 1 loads filler rows with targets -1).
    inputs, positions, segments, targets, target_segments = (
        x[:train_rows] for x in (inputs, positions, segments, targets, target_segments))
    model = nnx.merge(graphdef, state, copy=True)
    model(decoder_input_tokens=inputs, decoder_positions=positions, decoder_segment_ids=segments, enable_dropout=False,
          decoder_target_tokens=targets, decoder_target_mask=target_segments)
    hidden = nnx.pop(model, nnx.Intermediate).to_pure_dict()['decoder']['hidden_states'][0]
    rows, length, width = hidden.shape
    tile = rows * length // num_tiles

    def body(_, chunk):
      h, t = chunk
      logits = model.logits_from_hidden_states_for_vocab_tiling(h, True, 'train').astype(jnp.float32)
      logp = jax.nn.log_softmax(logits, axis=-1)
      target = jnp.take_along_axis(logp, t[:, None], axis=-1)[:, 0]
      entropy = -jnp.sum(jnp.exp(logp) * logp, axis=-1)
      top_logp, top_ids = jax.lax.top_k(logp, TOP_K)
      return None, (target, entropy, top_ids.astype(jnp.int32), top_logp)

    _, (target, entropy, top_ids, top_logp) = jax.lax.scan(
        body, None, (hidden.reshape(num_tiles, tile, width), targets.reshape(num_tiles, tile)))
    shape = (rows, length)
    loss_mask = target_segments != 0
    # Unpacked MaxText SFT rows keep segmentation 1 over the padding: a row ends where its last loss target ends.
    last = jnp.max(jnp.where(loss_mask, jnp.arange(length)[None, :], -1), axis=-1)
    real = jnp.where(last >= 0, jnp.minimum(jnp.sum(segments != 0, axis=-1), jnp.minimum(last + 2, length)), 0)
    completion = jnp.sum(loss_mask, axis=-1)
    return dict(target_logp=target.reshape(shape), entropy=entropy.reshape(shape), top_ids=top_ids.reshape(shape + (TOP_K,)),
                top_logp=top_logp.reshape(shape + (TOP_K,)), targets=targets, loss_mask=loss_mask,
                prompt_tokens=real - completion, completion_tokens=completion, real_tokens=real)
  return stats


class Uploader:
  """Create-once uploads in a background thread; failures are logged, never raised into training."""

  def __init__(self, bucket, prefix):
    self.bucket_name, self.prefix, self.queue = bucket, prefix.rstrip('/'), queue.Queue()
    threading.Thread(target=self._run, daemon=True).start()

  def _run(self):
    from google.cloud import storage  # pylint: disable=import-outside-toplevel
    bucket = storage.Client().bucket(self.bucket_name)
    while True:
      path = self.queue.get()
      try:
        bucket.blob(f'{self.prefix}/{path.name}').upload_from_filename(str(path), if_generation_match=0, timeout=300)
      except Exception as error:  # 412: an earlier attempt already uploaded this update
        print(f'TOKEN_STATS_UPLOAD {path.name}: {type(error).__name__}: {str(error)[:200]}', flush=True)
      self.queue.task_done()

  def put(self, path):
    self.queue.put(path)

  def drain(self, timeout=600):
    end = time.time() + timeout
    while self.queue.unfinished_tasks and time.time() < end:
      time.sleep(1)


def install(trainer_cls, *, output_dir, num_tiles, microbatches_per_update, budget=None, n_active=None,
            bucket=None, bucket_prefix=None, is_writer=None, train_rows=None):
  output_dir = Path(output_dir)
  # Resolved at the first training step: no JAX call may run at install (import) time, because MaxText calls
  # jax.distributed.initialize() later and fails if the backend was already initialised.
  lazy = dict(writer=None, uploader=None)
  handle = _Handle(lazy)

  def writer():
    if lazy['writer'] is None:
      lazy['writer'] = jax.process_index() == 0 if is_writer is None else is_writer
      if lazy['writer'] and bucket:
        lazy['uploader'] = Uploader(bucket, bucket_prefix)
    return lazy['writer']

  pending = []
  compiled = {}
  failures = {'count': 0}

  def run(trainer, example):
    graphdef, state = nnx.split(trainer.model)
    arrays = [_get(example, k) for k in ('inputs', 'inputs_position', 'inputs_segmentation', 'targets', 'targets_segmentation')]
    if any(a is None for a in arrays):
      raise ValueError('MaxText SFT example fields missing')
    if 'fn' not in compiled:
      mesh = getattr(arrays[0].sharding, 'mesh', None)  # multi-host TPU: NamedSharding; replicate the small outputs
      # The model structure (GraphDef) is fixed for the run: close over it. It is not hashable in flax 0.12, so it
      # cannot be a static jit argument.
      stats = make_stats_fn(num_tiles, train_rows)
      compiled['fn'] = jax.jit(functools.partial(stats, graphdef),
                               out_shardings=NamedSharding(mesh, P()) if mesh is not None else None)
    with jax.transfer_guard('allow'):
      out = jax.device_get(compiled['fn'](state, *arrays))
    rows = min(train_rows or arrays[0].shape[0], arrays[0].shape[0])
    return out, rows * int(np.prod(arrays[0].shape[1:]))

  def flush(update):
    rows = {k: np.concatenate([p[k] for p in pending]) for k in pending[0]}
    pending.clear()
    mask = rows['loss_mask']
    row, pos = np.nonzero(mask)
    record = dict(update=np.int32(update), row=row.astype(np.int16), position=pos.astype(np.int16),
                  target_id=rows['targets'][mask].astype(np.int32), target_logp=rows['target_logp'][mask].astype(np.float32),
                  entropy=rows['entropy'][mask].astype(np.float32), top_ids=rows['top_ids'][mask].astype(np.int32),
                  top_logp=rows['top_logp'][mask].astype(np.float16),
                  prompt_tokens=rows['prompt_tokens'].astype(np.int32), completion_tokens=rows['completion_tokens'].astype(np.int32),
                  real_tokens=rows['real_tokens'].astype(np.int32), padded_length=np.int32(mask.shape[1]))
    directory = output_dir / 'token-distribution'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'update-{update:05d}.npz'
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **record)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(buffer.getvalue())
    tmp.replace(path)
    summary = dict(update=update, sequences=int(len(record['completion_tokens'])),
                   prompt_tokens=record['prompt_tokens'].tolist(), completion_tokens=record['completion_tokens'].tolist(),
                   mean_target_logp=float(record['target_logp'].mean()), mean_entropy=float(record['entropy'].mean()),
                   top1_accuracy=float((record['top_ids'][:, 0] == record['target_id']).mean()), at=time.time())
    with (output_dir / 'token-counts.jsonl').open('a') as handle:
      handle.write(json.dumps(summary) + '\n')
    print('TOKEN_STATS ' + json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}), flush=True)
    if lazy['uploader']:
      lazy['uploader'].put(path)

  jit_steps = trainer_cls.jit_train_and_eval_step

  @functools.wraps(jit_steps)
  def jit_with_stats(self, *args, **kwargs):
    train_step, eval_step = jit_steps(self, *args, **kwargs)

    @functools.wraps(train_step)
    def step_with_stats(*a, **k):
      began = time.time()
      completes = (int(self._train_steps) + 1) % microbatches_per_update == 0
      try:
        phase = budget.phase('scoring') if budget is not None else _null()
        with phase:
          out, padded = run(self, a[0] if a else k['inputs'])
        if budget is not None and n_active:
          budget.add_flops(tokenstats_forward=2.0 * n_active * padded)
          budget.count(tokenstats_microbatches=1)
        if writer():
          pending.append(out)
          # The update completes with this microbatch when the trainer's counter reaches a multiple.
          if completes:
            flush((int(self._train_steps) + 1) // microbatches_per_update)
        print(f'TOKEN_STATS_PASS seconds={time.time() - began:.2f}', flush=True)
      except Exception as error:  # recorded loudly; training continues and the update's partial data is dropped
        failures['count'] += 1
        pending.clear()
        print(f'TOKEN_STATS_ERROR {type(error).__name__}: {str(error)[:500]}', flush=True)
      return train_step(*a, **k)

    for attr in ('func',):
      if hasattr(train_step, attr):
        setattr(step_with_stats, attr, getattr(train_step, attr))
    return step_with_stats, eval_step

  trainer_cls.jit_train_and_eval_step = jit_with_stats
  return handle


class _Handle:
  """Returned by install(): drain() waits for the uploads of the process that writes (a no-op elsewhere)."""

  def __init__(self, lazy):
    self.lazy = lazy

  def drain(self, timeout=600):
    if self.lazy['uploader']:
      self.lazy['uploader'].drain(timeout)


class _null:
  def __enter__(self):
    return self

  def __exit__(self, *exc):
    return False
