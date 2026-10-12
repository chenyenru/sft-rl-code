"""tunix fork checkpoint_manager._fix_sharding keeps live optimizer-state shardings (Qwen3.5 restore fix)."""
import ast
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from absl import logging
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

SRC = Path(__file__).resolve().parents[4] / 'third_party/tunix/tunix/sft/checkpoint_manager.py'


def fix_sharding(nnx):
  """The function as written in the fork, without importing the rest of tunix/orbax."""
  tree = ast.parse(SRC.read_text())
  node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_fix_sharding')
  namespace = dict(jax=jax, nnx=nnx, logging=logging, Any=Any)
  exec(compile(ast.Module(body=[node], type_ignores=[]), str(SRC), 'exec'), namespace)
  return namespace['_fix_sharding']


def test_live_shardings_kept_and_scalars_replicated():
  def forbidden(*_):
    raise AssertionError('recomputed shardings from nnx metadata')
  fix = fix_sharding(types.SimpleNamespace(get_named_sharding=forbidden))
  mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ('fsdp', 'fsdp_transpose'))
  weight = jax.device_put(jnp.ones((4, 2)), NamedSharding(mesh, P('fsdp', 'fsdp_transpose')))
  out = fix({'mu': weight, 'count': jnp.zeros((), jnp.int32)})
  assert out['mu'].sharding == weight.sharding and out['mu'].shape == (4, 2)
  assert out['count'].sharding == NamedSharding(mesh, P()) and out['count'].dtype == jnp.int32
