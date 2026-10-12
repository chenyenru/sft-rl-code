"""token_stats.py on CPU with a tiny NNX model exposing MaxText's vocab-tiling interface."""
import json
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'worker'))
import token_stats  # noqa: E402

V, E = 11, 6


class Decoder(nnx.Module):
  def __init__(self, rngs):
    self.embed = nnx.Embed(V, E, rngs=rngs)
    self.head = nnx.Linear(E, V, rngs=rngs)

  def __call__(self, tokens):
    hidden = jnp.tanh(self.embed(tokens))
    self.sow(nnx.Intermediate, 'hidden_states', hidden)
    return hidden


class Model(nnx.Module):
  def __init__(self):
    self.decoder = Decoder(nnx.Rngs(0))

  def __call__(self, decoder_input_tokens, decoder_positions, decoder_segment_ids, enable_dropout, **_):
    self.decoder(decoder_input_tokens)
    return None  # vocab tiling in train mode: no logits

  def logits_from_hidden_states_for_vocab_tiling(self, hidden, deterministic, model_mode):
    return self.decoder.head(hidden)


def batch(seed=0, rows=4, length=8):
  rng = np.random.default_rng(seed)
  ids = rng.integers(0, V, (rows, length)).astype(np.int32)
  seg = (np.arange(length)[None] < np.array([8, 6, 7, 5])[:, None]).astype(np.int32)
  tseg = seg * (np.arange(length)[None] >= np.array([2, 1, 3, 2])[:, None])
  return dict(inputs=jnp.asarray(ids), inputs_position=jnp.broadcast_to(jnp.arange(length), (rows, length)),
              inputs_segmentation=jnp.asarray(seg), targets=jnp.asarray(np.roll(ids, -1, axis=1)), targets_segmentation=jnp.asarray(tseg))


def test_tiled_stats_equal_full_softmax():
  model, b = Model(), batch()
  graphdef, state = nnx.split(model)
  out = token_stats.make_stats_fn(4)(graphdef, state, *(b[k] for k in ('inputs', 'inputs_position', 'inputs_segmentation', 'targets', 'targets_segmentation')))
  logp = jax.nn.log_softmax(model.decoder.head(jnp.tanh(model.decoder.embed(b['inputs']))), axis=-1)
  np.testing.assert_allclose(out['target_logp'], jnp.take_along_axis(logp, b['targets'][..., None], -1)[..., 0], rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(out['entropy'], -(jnp.exp(logp) * logp).sum(-1), rtol=1e-5, atol=1e-6)
  np.testing.assert_array_equal(out['top_ids'][..., 0], logp.argmax(-1))
  assert out['completion_tokens'].tolist() == [6, 5, 4, 3] and out['prompt_tokens'].tolist() == [2, 1, 3, 2]


def test_one_npz_per_update_with_completion_tokens_only(tmp_path):
  class Trainer:
    def __init__(self):
      self.model, self._train_steps = Model(), 0

    def jit_train_and_eval_step(self):
      def train_step(example, is_update_step=None):
        return 'loss'
      return train_step, None

  token_stats.install(Trainer, output_dir=tmp_path, num_tiles=4, microbatches_per_update=2, is_writer=True)
  trainer = Trainer()
  step, _ = trainer.jit_train_and_eval_step()
  for m in range(4):
    assert step(batch(m)) == 'loss'
    trainer._train_steps += 1
  files = sorted((tmp_path / 'token-distribution').glob('*.npz'))
  assert [f.name for f in files] == ['update-00001.npz', 'update-00002.npz']
  z = np.load(files[0])
  assert z['completion_tokens'].tolist() == [6, 5, 4, 3] * 2 and len(z['target_logp']) == 36 == z['top_ids'].shape[0]
  assert z['top_ids'].shape[1] == 5 and z['row'].max() == 7
  lines = [json.loads(l) for l in (tmp_path / 'token-counts.jsonl').read_text().splitlines()]
  assert [l['update'] for l in lines] == [1, 2] and lines[0]['sequences'] == 8


def test_install_makes_no_jax_call(monkeypatch):
  """MaxText calls jax.distributed.initialize() after the patches are installed; install must not touch the backend."""
  class Trainer:
    def jit_train_and_eval_step(self):
      return None, None

  def forbidden(*_):
    raise AssertionError('JAX backend touched at install time')
  for name in ('process_index', 'process_count', 'devices', 'device_count', 'default_backend'):
    monkeypatch.setattr(jax, name, forbidden)
  handle = token_stats.install(Trainer, output_dir='/nonexistent', num_tiles=4, microbatches_per_update=2, bucket='b', bucket_prefix='p')
  handle.drain()


def test_graphdef_is_not_a_static_argument():
  """flax 0.12.8 (the TPU runtime) GraphDefs are unhashable; the jitted stats function must close over it."""
  src = (Path(__file__).resolve().parents[1] / 'worker' / 'token_stats.py').read_text()
  assert 'static_argnums' not in src and 'functools.partial(stats, graphdef)' in src


def maxtext_padded_batch():
  """MaxText's layout with per_device_batch_size < 1: segmentation 1 over every position (no packing), loss
  mask only on completions, and filler rows (targets -1, all positions marked) after the trained rows."""
  b = batch()
  rows, length = b['inputs'].shape
  ones = jnp.ones((rows, length), jnp.int32)
  filler = dict(inputs=jnp.zeros((2, length), jnp.int32), inputs_position=jnp.broadcast_to(jnp.arange(length), (2, length)),
                inputs_segmentation=jnp.ones((2, length), jnp.int32), targets=-jnp.ones((2, length), jnp.int32),
                targets_segmentation=jnp.ones((2, length), jnp.int32))
  real = dict(b, inputs_segmentation=ones)
  return {k: jnp.concatenate([real[k], filler[k]]) for k in real}


def test_only_trained_rows_and_true_lengths():
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'worker'))
  import maxtext_sft_budget
  model, b = Model(), maxtext_padded_batch()
  graphdef, state = nnx.split(model)
  out = token_stats.make_stats_fn(4, train_rows=4)(graphdef, state, *(b[k] for k in ('inputs', 'inputs_position', 'inputs_segmentation', 'targets', 'targets_segmentation')))
  assert out['target_logp'].shape == (4, 8)
  # last loss position + 2 (inputs are tokens[:-1]); rows 0 and 2 run to the end of the 8-token row
  assert out['real_tokens'].tolist() == [8, 7, 8, 6] and out['completion_tokens'].tolist() == [6, 5, 4, 3]
  assert out['prompt_tokens'].tolist() == [2, 2, 4, 3]
  for arrays in (b, {k: np.asarray(v) for k, v in b.items()}):
    counts = maxtext_sft_budget.batch_tokens(arrays, train_rows=4)
    assert counts == dict(real=29, output=18, input=11, padded=32, sequences=4), counts
