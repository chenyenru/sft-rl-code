"""Read the vision projector's kernel out of a MaxText / tunix checkpoint AS IT IS STORED (TPU worker 0, runtime venv, CPU).

    python export_projector.py CHECKPOINT_ITEM OUT.safetensors [--ocdbt true|false] [--zarr3 true|false] [--require float32]

CHECKPOINT_ITEM is what to_huggingface gets as load_parameters_path: a tunix SFT checkpoint's .../<step>/model_params,
or the multimodal base's .../0/items (saved with ocdbt and zarr3 off).
Only the one leaf is restored (Gemma4VisionProjector_0 / projection / kernel, 1152 x 2816), with the calls MaxText's own
loader uses (checkpoint_conversion/utils/utils.py load_orbax_checkpoint: the checkpoint's metadata tree, PyTreeRestore
with partial_restore). The dtype is the STORED one, taken from the checkpoint's metadata for that leaf, and the read is
asked for in exactly that dtype: nothing is cast, so a bf16-stored projector cannot pass for a float32 one. --require
makes another stored dtype a failure (the trained checkpoint must hold float32 master weights).
It is written in Hugging Face orientation (the transpose, 2816 x 1152, which is what MaxText's reshape_kernel hook
produces for a 2-D kernel) as model.embed_vision.embedding_projection.weight, dtype F32 or BF16 as stored.
host/export_check.py `projector` compares the trained and the base checkpoint's projector with the exported ones.
Prints PROJECTOR shape= stored_dtype= or PROJECTOR_FAIL <why> (exit 1).
"""
import argparse
import os
from pathlib import Path
import sys

os.environ['JAX_PLATFORMS'] = 'cpu'   # never a TPU backend: on a multi-host slice it would wait for the other workers
NAME = 'model.embed_vision.embedding_projection.weight'
WANT = ('Gemma4VisionProjector_0', 'projection', 'kernel')
SAFETENSORS = {'float32': 'F32', 'bfloat16': 'BF16'}


def find(tree, path=()):
  """Paths (tuples of keys) of the array leaves whose path holds WANT in order."""
  if hasattr(tree, 'shape'):
    keys = [str(k) for k in path]
    at = [keys.index(w) if w in keys else -1 for w in WANT]
    return [path] if -1 not in at and at == sorted(at) else []
  if isinstance(tree, dict):
    return [p for k, v in tree.items() for p in find(v, path + (k,))]
  return []


def nest(path, leaf):
  for key in reversed(path):
    leaf = {key: leaf}
  return leaf


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument('item')
  ap.add_argument('out')
  ap.add_argument('--ocdbt', default='true')
  ap.add_argument('--zarr3', default='true')
  ap.add_argument('--require', default='')
  a = ap.parse_args(argv)
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel
  from etils import epath  # pylint: disable=import-outside-toplevel
  from orbax import checkpoint as ocp  # pylint: disable=import-outside-toplevel
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  import export_check  # pylint: disable=import-outside-toplevel
  ckptr = ocp.Checkpointer(ocp.PyTreeCheckpointHandler(use_ocdbt=a.ocdbt == 'true', use_zarr3=a.zarr3 == 'true'))
  path = epath.Path(a.item)
  tree = ckptr.metadata(path).item_metadata.tree
  found = find(tree)
  if len(found) != 1:
    print(f'PROJECTOR_FAIL {len(found)} leaves match {"/".join(WANT)} in {a.item}: {found[:3]}')
    return 1
  leaf = tree
  for key in found[0]:
    leaf = leaf[key]
  try:
    stored = jnp.dtype(leaf.dtype)       # the dtype of the stored leaf, from the checkpoint's own metadata
  except (TypeError, AttributeError) as e:
    print(f'PROJECTOR_FAIL the stored dtype of the leaf is not readable from the metadata: {e!r}')
    return 1
  if stored.name not in SAFETENSORS:
    print(f'PROJECTOR_FAIL the projector is stored as {stored.name}')
    return 1
  if a.require and stored.name != a.require:
    print(f'PROJECTOR_FAIL the projector is stored as {stored.name}, not {a.require}')
    return 1
  mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape((-1,)), ('x',))
  restore = ocp.ArrayRestoreArgs(sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()), dtype=stored)
  got = ckptr.restore(path, args=ocp.args.PyTreeRestore(item=nest(found[0], leaf), restore_args=nest(found[0], restore),
                                                        partial_restore=True))
  for key in found[0]:
    got = got[key]
  kernel = np.asarray(got)
  if kernel.dtype.name != stored.name or kernel.ndim != 2:
    print(f'PROJECTOR_FAIL the kernel came back as {kernel.dtype} {kernel.shape}, stored as {stored.name}')
    return 1
  weight = np.ascontiguousarray(kernel.T)
  export_check.write_safetensors(a.out, {NAME: (SAFETENSORS[stored.name], weight.shape, weight.tobytes())})
  print(f"PROJECTOR shape={'x'.join(map(str, weight.shape))} stored_dtype={stored.name} path={'/'.join(map(str, found[0]))}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
