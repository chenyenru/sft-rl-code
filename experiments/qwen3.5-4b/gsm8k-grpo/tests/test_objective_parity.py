"""objective.py against tunix c4ec573d's own functions (CPU).

Set TUNIX_C4EC573 to an extracted `git archive c4ec573d tunix` tree. Optional tunix dependencies that
these pure functions never touch (metrics/tokenizer/profiling packages) are stubbed.
"""
import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'worker'))
import objective  # noqa: E402

TUNIX = os.environ.get('TUNIX_C4EC573')
pytestmark = pytest.mark.skipif(not TUNIX, reason='set TUNIX_C4EC573 to the pinned tunix source tree')
STUBBED = {'metrax', 'jaxtyping', 'tqdm', 'huggingface_hub', 'sentencepiece', 'safetensors', 'PIL', 'perfetto', 'pandas'}


class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
  def find_spec(self, name, path, target=None):
    return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split('.')[0] in STUBBED else None

  def create_module(self, spec):
    m = mock.MagicMock()
    m.__path__, m.__name__, m.__spec__ = [], spec.name, spec
    return m

  def exec_module(self, module):
    pass


@pytest.fixture(scope='module')
def tunix():
  sys.path.insert(0, TUNIX)
  sys.meta_path.insert(0, _Stub())
  from tunix.rl import algo_core, common  # pylint: disable=import-outside-toplevel
  return SimpleNamespace(algo_core=algo_core, common=common)


def test_advantages_match_tunix_grpo(tunix):
  rng = np.random.default_rng(0)
  rewards = rng.choice([0.0, 0.1, 1.0, 1.1], size=256)
  rewards[:8] = 1.1  # an all-equal group: std 0 -> advantage 0
  np.testing.assert_allclose(objective.advantages(rewards, 8), tunix.algo_core.compute_advantages(rewards, 8), rtol=1e-6, atol=1e-6)


def test_temperature_logps_match_tunix(tunix):
  rng = np.random.default_rng(1)
  logits = jnp.asarray(rng.normal(size=(4, 7, 11)), jnp.float32)
  targets = jnp.asarray(rng.integers(0, 11, size=(4, 7)))
  ours = objective.token_logps(logits, targets, 0.9)
  theirs = tunix.common.selective_log_softmax(logits / 0.9, targets)
  np.testing.assert_allclose(ours, theirs, rtol=1e-6, atol=1e-6)


def _batch(seed, rows=16, length=12):
  rng = np.random.default_rng(seed)
  logps = jnp.asarray(-rng.random((rows, length)) * 3, jnp.float32)
  ref = logps + jnp.asarray(rng.normal(scale=0.05, size=(rows, length)), jnp.float32)
  lengths = rng.integers(1, length + 1, size=rows)
  mask = jnp.asarray(np.arange(length)[None, :] < lengths[:, None], jnp.float32)
  adv = jnp.asarray(objective.advantages(rng.choice([0.0, 1.0, 1.1], size=rows), 8))
  return logps, ref, adv, mask


def _tunix_loss(tunix, logps, ref, adv, mask):
  config = SimpleNamespace(beta=0.05, epsilon=0.2, loss_algo='grpo', epsilon_high=0.2, loss_agg_mode='sequence-mean-token-mean',
                           temperature=0.9, kl_loss_mode='kl', kl_clamp_value=None)
  example = SimpleNamespace(completion_ids=jnp.zeros(mask.shape, jnp.int32), completion_mask=mask, prompt_ids=jnp.zeros((mask.shape[0], 3), jnp.int32),
                            advantages=adv, old_per_token_logps=None, ref_per_token_logps=ref, sampler_is_weights=None)
  with mock.patch.object(tunix.common, 'compute_per_token_logps', lambda *a, **k: (logps, jnp.zeros_like(logps))), \
       mock.patch.object(tunix.algo_core.nnx, 'split', lambda model: (None, None)):
    out = tunix.algo_core.grpo_loss_fn(None, example, config, pad_id=0, eos_id=1)
  m = out.primary_loss
  return m.unreduced_sum / jnp.maximum(m.denominator, 1.0)


def test_loss_value_and_gradient_match_tunix(tunix):
  logps, ref, adv, mask = _batch(2)
  ours = objective.loss(logps, ref, adv, mask, total_sequences=logps.shape[0])
  theirs = _tunix_loss(tunix, logps, ref, adv, mask)
  np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-6)
  g_ours = jax.grad(lambda x: objective.loss(x, ref, adv, mask, total_sequences=x.shape[0]))(logps)
  g_theirs = jax.grad(lambda x: _tunix_loss(tunix, x, ref, adv, mask))(logps)
  np.testing.assert_allclose(g_ours, g_theirs, rtol=1e-5, atol=1e-7)


def test_microbatch_sum_equals_global_loss():
  logps, ref, adv, mask = _batch(3, rows=16)
  whole = objective.loss(logps, ref, adv, mask, total_sequences=16)
  parts = sum(objective.loss(logps[i:i + 4], ref[i:i + 4], adv[i:i + 4], mask[i:i + 4], total_sequences=16) for i in range(0, 16, 4))
  np.testing.assert_allclose(whole, parts, rtol=1e-5, atol=1e-7)  # float32 summation order; advantages sum to ~0
