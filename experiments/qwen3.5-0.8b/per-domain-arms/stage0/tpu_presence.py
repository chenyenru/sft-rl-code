"""Presence penalty for vLLM on TPU (tpu-inference 0.35.0), which otherwise ignores it.

tpu-inference carries only temperature, top_p and top_k into its sampler (runner/input_batch.py,
layers/jax/sample/sampling.py at v0.35.0 and main, checked 2026-12-18); presence_penalty, frequency_penalty,
repetition_penalty and min_p are accepted by vLLM and silently dropped. User 2026-12-18: "Yes, build the patch".

What this does, in the engine's own process (gen.py and serving_check.py run vLLM in-process:
VLLM_ENABLE_V1_MULTIPROCESSING=0, so the patch is installed where the sampler runs):
  install() wraps TPUModelRunner._sample_from_logits. Before the original samples, for every request row it reads the
  request's own presence_penalty (runner.requests[req_id].sampling_params) and the request's generated tokens so far
  (input_batch.token_ids_cpu[row, num_prompt_tokens:num_tokens_no_spec]), and applies vLLM's rule
      logits[row, t] -= presence_penalty   for every token t the request has generated
  (vllm/v1/sample/ops/penalties.py: logits -= presence_penalties * (output_bin_counts > 0)), before temperature,
  top_k and top_p, as vLLM does. Nothing is kept between steps, so request reordering, removal and preemption cannot
  leave stale state.
It refuses, loudly, what it cannot do exactly: a non-zero presence penalty with async scheduling (the last sampled token
may not yet be in token_ids_cpu; gen.make_engine turns async scheduling off), speculative decoding, or a logits row
selector (data parallelism); and any frequency_penalty, repetition_penalty or min_p other than their no-op values.
"""
import functools
import inspect

_STATE = {}


def penalize(logits, ids, pen):
  """logits [B, V] minus pen[b] at every token id in ids[b] (ids padded with V, which is dropped). jnp only."""
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  b, v = logits.shape
  rows = jnp.broadcast_to(jnp.arange(b)[:, None], ids.shape)
  seen = jnp.zeros((b, v), dtype=jnp.bool_).at[rows, ids].set(True, mode='drop')
  return logits - pen[:, None].astype(logits.dtype) * seen.astype(logits.dtype)


@functools.lru_cache(maxsize=None)
def _jitted():
  import jax  # pylint: disable=import-outside-toplevel
  return jax.jit(penalize)


def bucket(n):
  """The padded width for n generated tokens: a power of two, at least 64 (few distinct compiled shapes)."""
  w = 64
  while w < n:
    w *= 2
  return w


def row_penalties(runner, n_rows):
  """(penalties [n_rows] float32, rows) for the batch's live rows; None when every penalty is 0. Raises on settings
  this patch cannot honour."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  ib = runner.input_batch
  pen = np.zeros(n_rows, dtype=np.float32)
  live = []
  for row, req_id in enumerate(ib.req_ids[:ib.num_reqs]):
    if req_id is None:
      continue
    sp = runner.requests[req_id].sampling_params
    if sp is None:
      continue
    if (getattr(sp, 'frequency_penalty', 0.0) or 0.0) != 0.0 or (getattr(sp, 'repetition_penalty', 1.0) or 1.0) != 1.0:
      raise RuntimeError('tpu_presence: frequency/repetition penalties are not implemented on TPU')
    if (getattr(sp, 'min_p', 0.0) or 0.0) != 0.0:
      raise RuntimeError('tpu_presence: min_p is not implemented on TPU')
    p = float(getattr(sp, 'presence_penalty', 0.0) or 0.0)
    if p != 0.0:
      if row >= n_rows:
        raise RuntimeError(f'tpu_presence: request row {row} outside the {n_rows} logits rows')
      pen[row] = p
      live.append(row)
  return (pen, live) if live else (None, [])


def output_ids(runner, n_rows, rows, vocab):
  """[n_rows, W] int32: each penalised row's generated token ids so far, padded with `vocab` (dropped)."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  ib = runner.input_batch
  spans = {r: (int(ib.num_prompt_tokens[r]), int(ib.num_tokens_no_spec[r])) for r in rows}
  width = bucket(max([e - s for s, e in spans.values()] + [1]))
  ids = np.full((n_rows, width), vocab, dtype=np.int32)
  for r, (s, e) in spans.items():
    if e > s:
      ids[r, :e - s] = ib.token_ids_cpu[r, s:e]
  return ids


def install():
  """Wrap TPUModelRunner._sample_from_logits once (idempotent)."""
  if _STATE.get('installed'):
    return
  from tpu_inference.runner import tpu_runner as tr  # pylint: disable=import-outside-toplevel
  orig = tr.TPUModelRunner._sample_from_logits
  sig = inspect.signature(orig)

  @functools.wraps(orig)
  def _sample_from_logits(self, *args, **kwargs):
    bound = sig.bind(self, *args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    logits = a['logits']
    pen, rows = row_penalties(self, logits.shape[0])
    if pen is not None:
      if getattr(self.scheduler_config, 'async_scheduling', False):
        raise RuntimeError('tpu_presence: presence_penalty needs async_scheduling=False')
      if a.get('spec_decode_metadata') is not None or a.get('logits_indices_selector') is not None:
        raise RuntimeError('tpu_presence: speculative decoding / logits row selection is not supported')
      ids = output_ids(self, logits.shape[0], rows, logits.shape[1])
      a['logits'] = _jitted()(logits, ids, pen)
      _STATE['applied_steps'] = _STATE.get('applied_steps', 0) + 1
    return orig(*bound.args, **bound.kwargs)

  tr.TPUModelRunner._sample_from_logits = _sample_from_logits
  _STATE['installed'] = True


def installed():
  return bool(_STATE.get('installed'))


def applied_steps():
  return _STATE.get('applied_steps', 0)
