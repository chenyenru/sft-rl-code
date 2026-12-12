"""entry.install_gdn_cache_placement on 8 emulated CPU devices, against stub tpu-inference modules whose run_model jit is
the 0.0.0.post2 source (entry.RUN_MODEL_JIT_SOURCE): tpu-inference's single KV out_sharding costs 2 all-to-alls per GDN
layer in the steady state; the re-jitted run_model none, with the same outputs; a reallocation reuses the re-jitted
function; any other loader source leaves everything alone.

Needs jax (the controller's AOT env, or a TPU host).
  cd experiments/olmicro/label-budget/rl && <aotenv>/bin/python -I -m pytest -q test_gdn_placement.py
"""
import importlib.util
import os
import sys
import textwrap
import types

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=8'

import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
jax = pytest.importorskip('jax')
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import NamedSharding, PartitionSpec as P  # noqa: E402
import entry  # noqa: E402  pylint: disable=wrong-import-position

pytestmark = pytest.mark.skipif(len(jax.devices()) < 8, reason='8 CPU devices unavailable')

N_GDN = 3

LOADER = '''
import jax
from jax.sharding import NamedSharding, PartitionSpec
from tpu_inference.layers.common.sharding import ShardingAxisName


def get_step_fn_compiler_options():
    return {}


def make(mesh, model):
    kv_cache_sharding = NamedSharding(
        mesh,
        PartitionSpec(ShardingAxisName.BATCH, ShardingAxisName.KV_CONTEXT,
                      ShardingAxisName.KV_HEAD))
    hidden_states_sharding = NamedSharding(mesh,
                                           PartitionSpec(
                                               ShardingAxisName.ATTN_DATA,
                                               None))  # (T, D)

''' + '''{jit}        state = state_leaves
        return model(*args)

    jitted_model_fn = run_model
    model_supports_spec_step = False

''' + '''{wrapper}
    return wrapped_model_fn
'''


def model(kv, x, metadata, embeds, positions, layer_index, lora, inter, first, last):
  """Each GDN tuple goes through a shard_map with the kernel's specs (as run_jax_gdn_attention); attention caches +1.
  The returned list is a tuple when TUPLE_OUT (an output tree the placement's out_shardings do not match)."""
  del metadata, embeds, positions, layer_index, lora, inter, first, last
  mesh = MESH
  out = []
  for c in kv:
    if isinstance(c, tuple):
      f = jax.shard_map(lambda conv, rec, t: (conv + 1, rec * 0.5 + t.sum()), mesh=mesh,
                        in_specs=(P('data', None, 'model'), P('data', 'model', None, None), P()),
                        out_specs=(P('data', None, 'model'), P('data', 'model', None, None)), check_vma=False)
      out.append(f(c[0], c[1], x))
    else:
      out.append(c + 1)
  h = jnp.zeros((8, 16)) + x.sum()
  if DROP_LAST:
    out = out[:-1]
  if NONE_LEAF:
    out[-1] = (out[-1][0], None)
  return (tuple(out) if TUPLE_OUT else out), h, h, None


MESH = None
TUPLE_OUT = False
DROP_LAST = False
NONE_LEAF = False


@pytest.fixture(name='stubs')
def fixture_stubs(tmp_path, monkeypatch):
  global MESH, TUPLE_OUT, DROP_LAST, NONE_LEAF  # pylint: disable=global-statement
  TUPLE_OUT = DROP_LAST = NONE_LEAF = False
  MESH = jax.sharding.Mesh(np.array(jax.devices()[:8]).reshape(1, 8), ('data', 'model'))
  axis = types.SimpleNamespace(BATCH='data', KV_CONTEXT=None, KV_HEAD='model', ATTN_DATA='data')
  sharding_mod = types.ModuleType('tpu_inference.layers.common.sharding')
  sharding_mod.ShardingAxisName = axis
  monkeypatch.setitem(sys.modules, 'tpu_inference.layers.common.sharding', sharding_mod)
  src = tmp_path / 'stub_model_loader.py'
  jit = textwrap.indent(textwrap.dedent(entry.RUN_MODEL_JIT_SOURCE), '    ')
  src.write_text(LOADER.replace('{jit}', jit).replace('{wrapper}', entry.MODEL_FN_WRAPPER_SOURCE))
  spec = importlib.util.spec_from_file_location('tpu_inference.models.common.model_loader', src)
  loader = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, 'tpu_inference.models.common.model_loader', loader)
  spec.loader.exec_module(loader)
  common = types.ModuleType('tpu_inference.models.common')
  common.model_loader = loader
  monkeypatch.setitem(sys.modules, 'tpu_inference.models.common', common)

  conv_sh = NamedSharding(MESH, P('data', None, 'model'))
  rec_sh = NamedSharding(MESH, P('data', 'model', None, None))
  kv_sh = NamedSharding(MESH, P('data', None, 'model'))

  class KVCacheManager:
    def __init__(self, runner):
      self.runner = runner

    def initialize_kv_cache(self, config=None):
      del config
      self.runner.kv_caches = [jax.device_put(jnp.zeros((16, 4, 32)), kv_sh)] + [
          (jax.device_put(jnp.zeros((9, 3, 64), jnp.bfloat16), conv_sh),
           jax.device_put(jnp.ones((9, 16, 8, 8)), rec_sh)) for _ in range(N_GDN)]

    def reinitialize_kv_cache(self):
      self.initialize_kv_cache(None)

  kvm = types.ModuleType('tpu_inference.runner.kv_cache_manager')
  kvm.KVCacheManager = KVCacheManager
  monkeypatch.setitem(sys.modules, 'tpu_inference.runner.kv_cache_manager', kvm)
  runner_pkg = types.ModuleType('tpu_inference.runner')
  runner_pkg.kv_cache_manager = kvm
  monkeypatch.setitem(sys.modules, 'tpu_inference.runner', runner_pkg)
  runner = types.SimpleNamespace(mesh=MESH, model_fn=loader.make(MESH, model), kv_caches=[])
  return loader, KVCacheManager, runner


def args(kv):
  return ((), kv, jnp.ones(()), None, None, None, (('l0', 0),), None, None, True, True)


def jitted(fn):
  """The jit behind a model_fn: the placed function's, or the one tpu-inference's wrapped_model_fn closes over."""
  if hasattr(fn, 'jitted'):
    return fn.jitted
  return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))['jitted_model_fn']


def all_to_all(fn, kv):
  return jitted(fn).lower(*args(kv)).compile().as_text().count('all-to-all(')


def test_placement_removes_the_all_to_alls(stubs, capsys):
  _, manager, runner = stubs
  orig = runner.model_fn
  entry.install_gdn_cache_placement()
  mgr = manager(runner)
  mgr.initialize_kv_cache()
  placed = runner.model_fn
  assert placed is not orig and runner._olmicro_gdn['orig'] is orig  # pylint: disable=protected-access
  assert 'OLMICRO_RL gdn cache placement: run_model re-jitted; 3 GDN caches keep' in capsys.readouterr().out
  # tpu-inference's run_model: its output (the next step's input) has the recurrent states split on d_k
  out_orig = orig(*args(runner.kv_caches))[0]
  assert out_orig[1][1].sharding.spec == P('data', None, 'model')
  assert all_to_all(orig, out_orig) == 2 * N_GDN   # steady state: into the kernel's layout and back out, per GDN layer
  mgr.initialize_kv_cache()
  out_placed = placed(*args(runner.kv_caches))[0]
  assert out_placed[1][1].sharding.spec == P('data', 'model', None, None)
  assert all_to_all(placed, out_placed) == 0
  # the runner's keywords, which wrapped_model_fn drops, reach the placed function too
  mgr.initialize_kv_cache()
  out_kw = placed(*args(runner.kv_caches), shared_attention_metadata={'x': 1}, spec_step_idx=0)[0]
  assert out_kw[1][1].sharding.spec == P('data', 'model', None, None)
  # same values either way
  for a, b in zip(jax.tree.leaves(out_orig), jax.tree.leaves(out_placed)):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
  # a reallocation (weight sync, KV free) reuses the re-jitted function and so its compiled programs
  mgr.reinitialize_kv_cache()
  assert runner.model_fn is placed and len(runner._olmicro_gdn['fns']) == 1  # pylint: disable=protected-access
  # a caller that puts the original back for a moment (a decode-profile A/B): the next allocation finds the placed one
  runner.model_fn = orig
  mgr.initialize_kv_cache()
  assert runner.model_fn is placed


def test_other_loader_source_leaves_it_off(stubs, monkeypatch, capsys):
  loader, manager, runner = stubs
  monkeypatch.setattr(entry, 'RUN_MODEL_JIT_SOURCE', entry.RUN_MODEL_JIT_SOURCE.replace('6, 9, 10', '6, 9'))
  orig = runner.model_fn
  entry.install_gdn_cache_placement()   # the hook still goes in (so every host joins the vote), switching nothing
  manager(runner).initialize_kv_cache()
  assert runner.model_fn is orig
  printed = capsys.readouterr().out
  assert 'gdn cache placement off: tpu-inference model_loader is not the expected source' in printed
  assert 'run_model unchanged (tpu-inference model_loader is not the expected source)' in printed
  del loader


def test_no_gdn_cache_leaves_run_model(stubs, capsys):
  _, manager, runner = stubs
  orig = runner.model_fn
  manager.initialize_kv_cache = lambda self, c=None: setattr(self.runner, 'kv_caches', [jnp.zeros(4)])   # attention only
  entry.install_gdn_cache_placement()
  manager(runner).initialize_kv_cache()
  assert runner.model_fn is orig
  assert 'no GDN cache tuples' in capsys.readouterr().out


def test_out_shardings_tree():
  default = object()
  s = types.SimpleNamespace(sharding='S')
  assert entry.gdn_cache_out_shardings([1, (s, s), 2], default) == [default, ('S', 'S'), default]
  assert entry.gdn_cache_out_shardings([1, 2], default) is None
  assert entry.gdn_cache_out_shardings([(s, object())], default) is None
  assert entry.gdn_cache_out_shardings(((s, s),), default) is None   # not a list: leave run_model alone


def test_tuple_of_caches_is_normalized(stubs):
  global TUPLE_OUT  # pylint: disable=global-statement
  _, manager, runner = stubs
  orig = runner.model_fn
  entry.install_gdn_cache_placement()
  mgr = manager(runner)
  mgr.initialize_kv_cache()
  placed = runner.model_fn
  TUPLE_OUT = True   # the model returns a tuple of caches: rebuilt as the allocation's list, the placement stays
  out = placed(*args(runner.kv_caches))
  assert isinstance(out[0], list) and runner.model_fn is placed and placed is not orig
  assert out[0][1][1].sharding.spec == P('data', 'model', None, None)


def test_mismatch_falls_back_before_donation(stubs, capsys):
  global DROP_LAST  # pylint: disable=global-statement
  _, manager, runner = stubs
  orig = runner.model_fn
  entry.install_gdn_cache_placement()
  mgr = manager(runner)
  mgr.initialize_kv_cache()
  placed = runner.model_fn
  assert placed is not orig
  DROP_LAST = True   # the model returns one cache fewer than allocated
  kv = runner.kv_caches
  out = placed(*args(kv))   # the original then runs on the same, not yet donated, buffers
  assert len(out[0]) == N_GDN and runner.model_fn is orig
  assert ('gdn cache placement dropped, back to tpu-inference run_model: run_model returned tuple of 4, caches 3 for 4 '
          'allocated') in capsys.readouterr().out
  mgr.initialize_kv_cache()   # and it stays dropped on the next allocation
  assert runner.model_fn is orig
  assert 'run_model unchanged (dropped earlier)' in capsys.readouterr().out


def test_not_the_wrapper_leaves_it_alone(stubs, capsys):
  _, manager, runner = stubs
  inner = jitted(runner.model_fn)
  runner.model_fn = inner   # a model_fn that is not tpu-inference's wrapped_model_fn
  entry.install_gdn_cache_placement()
  manager(runner).initialize_kv_cache()
  assert runner.model_fn is inner
  assert "not tpu-inference's wrapped_model_fn" in capsys.readouterr().out


def test_missing_gdn_leaf_falls_back(stubs, capsys):
  global NONE_LEAF  # pylint: disable=global-statement
  _, manager, runner = stubs
  orig = runner.model_fn
  entry.install_gdn_cache_placement()
  mgr = manager(runner)
  mgr.initialize_kv_cache()
  NONE_LEAF = True   # a GDN pair with a missing recurrent state: not accepted as an empty subtree
  out = runner.model_fn(*args(runner.kv_caches))   # tpu-inference's run_model then handles that output as it would
  assert out[0][-1][1] is None and runner.model_fn is orig
  assert 'not a GDN pair of 2 arrays' in capsys.readouterr().out


def test_multi_host_mismatch_raises_instead_of_switching(stubs, monkeypatch):
  global DROP_LAST  # pylint: disable=global-statement
  _, manager, runner = stubs
  entry.install_gdn_cache_placement()
  mgr = manager(runner)
  mgr.initialize_kv_cache()
  placed = runner.model_fn
  monkeypatch.setattr(jax, 'process_count', lambda: 2)
  DROP_LAST = True
  with pytest.raises(entry.GdnPlacementMismatch):
    placed(*args(runner.kv_caches))
  assert runner.model_fn is placed and not runner._olmicro_gdn.get('broken')  # pylint: disable=protected-access
