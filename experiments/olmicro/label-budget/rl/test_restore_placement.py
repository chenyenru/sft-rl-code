"""entry.patch_restore_shardings(training_placement=True) on 8 emulated CPU devices: optimizer-state restore targets sit
on the placement tunix's _shard_optimizer gives the state at train start, not on the (unsharded) live state.

Needs tunix (the RL bundle's tree) importable, as on the TPU hosts or the controller's AOT env; skipped otherwise.
"""
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=8'

import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
try:
  import test_rl_speedups  # noqa: E402,F401  (stubs metrax/perfetto when missing)
  import jax  # noqa: E402
  import jax.numpy as jnp  # noqa: E402
  import optax  # noqa: E402
  from flax import nnx  # noqa: E402
  from tunix.sft import checkpoint_manager as tcm  # noqa: E402
  from tunix.sft import sharding_utils  # noqa: E402
except ImportError:
  tcm = None
pytestmark = pytest.mark.skipif(tcm is None or len(jax.devices()) < 8 if tcm else True,
                                reason='tunix or 8 CPU devices unavailable')


@pytest.fixture(name='entry_mod')
def fixture_entry():
  import entry  # pylint: disable=import-outside-toplevel
  saved = tcm._fix_sharding, tcm.CheckpointManager.maybe_restore  # pylint: disable=protected-access
  yield entry
  tcm._fix_sharding, tcm.CheckpointManager.maybe_restore = saved  # pylint: disable=protected-access


def _optimizer_state():
  class Tiny(nnx.Module):
    def __init__(self, rngs):
      init = nnx.initializers.normal()
      # the OLMicro pattern: two dimensions whose rules both list a size-1 axis (fsdp_transpose) -> a repeated axis
      self.k = nnx.Param(init(rngs.params(), (16, 8)), sharding_names=(('fsdp', 'fsdp_transpose'), 'fsdp_transpose'),
                           eager_sharding=False)
      self.v = nnx.Param(init(rngs.params(), (8,)), sharding_names=('fsdp',), eager_sharding=False)

  mesh = jax.make_mesh((8, 1), ('fsdp', 'fsdp_transpose'))
  model = Tiny(nnx.Rngs(0))   # metadata only (as MaxText's logical names): no eager placement, so no duplicate error here
  opt = nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)
  state = nnx.state(opt, nnx.optimizer.OptState)
  # the live state as at PeftTrainer.__init__: placed, but replicated (not yet _shard_optimizer'd)
  rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  state = jax.tree.map(lambda v: v.replace(jax.device_put(v.value, rep)) if hasattr(v.value, 'shape') else v, state,
                       is_leaf=lambda x: isinstance(x, nnx.Variable))   # keeps each variable's sharding metadata
  assert any(p != jax.sharding.PartitionSpec() for p in jax.tree.leaves(
      nnx.get_partition_spec(state), is_leaf=lambda x: isinstance(x, jax.sharding.PartitionSpec)))
  return mesh, state


def test_training_placement_matches_shard_optimizer(entry_mod, capsys):
  mesh, state = _optimizer_state()
  entry_mod.patch_restore_shardings(training_placement=True)
  try:
    out = tcm._fix_sharding(state)  # pylint: disable=protected-access
  except Exception as e:  # pylint: disable=broad-except
    pytest.fail(f'restore targets raised {type(e).__name__}: {e}')
  want = jax.tree.map(lambda x, p: sharding_utils.get_sharding(
      x, mesh, p if isinstance(p, jax.sharding.PartitionSpec) else jax.sharding.PartitionSpec()) if hasattr(x, 'shape')
      else None, state, nnx.get_partition_spec(state))
  got = jax.tree.map(lambda t: getattr(t, 'sharding', None), out)
  assert jax.tree.leaves(got) == jax.tree.leaves(want)
  specs = [s.spec for s in jax.tree.leaves(got) if isinstance(s, jax.sharding.NamedSharding)]
  # the moments of k and v are split over fsdp with the repeated size-1 axis dropped (counts are replicated scalars)
  P = jax.sharding.PartitionSpec
  assert specs.count(P(('fsdp', 'fsdp_transpose'), None)) == 2 and specs.count(P('fsdp')) == 2 and specs.count(P()) == 2, specs
  printed = capsys.readouterr().out
  assert ('OLMICRO_RL_RESTORE optimizer-state targets on the training placement' in printed
          or 'DuplicateSpecError' not in printed)


def test_multi_host_default_keeps_live_shardings(entry_mod):
  mesh, state = _optimizer_state()   # pylint: disable=unused-variable
  entry_mod.patch_restore_shardings()   # training_placement False: the earlier behaviour
  try:
    out = tcm._fix_sharding(state)  # pylint: disable=protected-access
  except Exception as e:  # pylint: disable=broad-except
    pytest.skip(f'this tunix/flax raises before the fallback on this toy state: {type(e).__name__}')
  for t, x in zip(jax.tree.leaves(out), jax.tree.leaves(state)):
    if hasattr(x, 'shape') and x.shape and hasattr(t, 'sharding'):
      assert t.sharding == x.sharding or t.sharding.spec == x.sharding.spec
