"""Read the vision projector's kernel (and, with --tower, the whole vision tower) out of a MaxText / tunix checkpoint AS
IT IS STORED (TPU worker 0, runtime venv, CPU).

    python export_projector.py CHECKPOINT_ITEM OUT.safetensors [--ocdbt true|false] [--zarr3 true|false] [--require float32]
                               [--tower TOWER.safetensors --index SNAPSHOT_INDEX.json]

CHECKPOINT_ITEM is what to_huggingface gets as load_parameters_path: a tunix SFT checkpoint's .../<step>/model_params,
or the multimodal base's .../0/items (saved with ocdbt and zarr3 off).
Only the leaves asked for are restored (Gemma4VisionProjector_0 / projection / kernel, 1152 x 2816; with --tower also
every leaf under Gemma4VisionEncoderLayer_0 that export_check.tower_map names), with the calls MaxText's own loader uses
(checkpoint_conversion/utils/utils.py load_orbax_checkpoint: the checkpoint's metadata tree, PyTreeRestore with
partial_restore). The dtype is the STORED one, taken from the checkpoint's metadata for each leaf, and the read is asked
for in exactly that dtype: nothing is cast, so a bf16-stored leaf cannot pass for a float32 one. --require makes another
stored dtype a failure (the trained checkpoint must hold float32 master weights), for the tower's leaves too.
The projector is written in Hugging Face orientation (the transpose, 2816 x 1152, which is what MaxText's reshape_kernel
hook produces for a 2-D kernel) as model.embed_vision.embedding_projection.weight, dtype F32 or BF16 as stored.
--tower writes the vision tower the same way: each leaf under its Hugging Face name, in HF orientation and the snapshot's
shape (export_check.tower_to_hf, with the shapes from --index, the snapshot index export_check.py `index` wrote), dtype
as stored. Exactly the snapshot's vision-tower tensors must be found, each once; checkpoint leaves under the encoder
that map to none (e.g. NNX bookkeeping) are counted, not written.
host/export_check.py `projector` compares the trained and the base checkpoint's projector with the exported ones;
`tower-fingerprint`, `shard ... TOWER` and `verdict vision` use the tower.
Prints PROJECTOR shape= stored_dtype= [TOWER tensors= stored_dtype= unmapped=] or PROJECTOR_FAIL / TOWER_FAIL <why> (exit 1).
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ['JAX_PLATFORMS'] = 'cpu'   # never a TPU backend: on a multi-host slice it would wait for the other workers
NAME = 'model.embed_vision.embedding_projection.weight'
WANT = ('Gemma4VisionProjector_0', 'projection', 'kernel')
SAFETENSORS = {'float32': 'F32', 'bfloat16': 'BF16'}


def leaves(tree, path=()):
  """(path, leaf) of every array leaf (anything with a shape) of a nested dict, path as a tuple of keys."""
  if hasattr(tree, 'shape'):
    return [(path, tree)]
  if isinstance(tree, dict):
    return [x for k, v in tree.items() for x in leaves(v, path + (k,))]
  return []


def find(tree, path=()):
  """Paths (tuples of keys) of the array leaves whose path holds WANT in order."""
  out = []
  for p, _ in leaves(tree, path):
    keys = [str(k) for k in p]
    at = [keys.index(w) if w in keys else -1 for w in WANT]
    if -1 not in at and at == sorted(at):
      out.append(p)
  return out


def nest(path, leaf):
  for key in reversed(path):
    leaf = {key: leaf}
  return leaf


def merge(a, b):
  """Two nested dicts as one (the partial-restore item of several leaves)."""
  out = dict(a)
  for k, v in b.items():
    out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
  return out


def main(argv=None):  # pylint: disable=too-many-locals,too-many-return-statements,too-many-branches,too-many-statements
  ap = argparse.ArgumentParser()
  ap.add_argument('item')
  ap.add_argument('out')
  ap.add_argument('--ocdbt', default='true')
  ap.add_argument('--zarr3', default='true')
  ap.add_argument('--require', default='')
  ap.add_argument('--tower', default='')
  ap.add_argument('--index', default='')
  a = ap.parse_args(argv)
  if bool(a.tower) != bool(a.index):
    print('TOWER_FAIL --tower and --index go together')
    return 1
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
  wanted = {found[0]: ('projector', None)}
  unmapped = 0
  if a.tower:
    index = json.loads(Path(a.index).read_text())
    hf_names = {}
    for p, _ in leaves(tree):
      hit = export_check.tower_map(p)
      if hit is None:
        unmapped += export_check.TOWER_ENCODER in [str(k) for k in p]
        continue
      if hit[0] in hf_names:
        print(f'TOWER_FAIL {hit[0]} is named by two checkpoint leaves: {"/".join(map(str, hf_names[hit[0]]))} and {"/".join(map(str, p))}')
        return 1
      hf_names[hit[0]] = p
      wanted[p] = ('tower', hit)
    want = sorted(n for n in index if export_check.group(n) == 'vision')
    if sorted(hf_names) != want:
      missing, extra = sorted(set(want) - set(hf_names)), sorted(set(hf_names) - set(want))
      print(f'TOWER_FAIL the checkpoint tower maps to {len(hf_names)} snapshot names, the snapshot has {len(want)} vision-tower tensors: '
            f'missing {missing[:2]}, not in the snapshot {extra[:2]}')
      return 1
  item, restore, stored_of = {}, {}, {}
  mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape((-1,)), ('x',))
  for p, (role, _) in wanted.items():
    leaf = tree
    for key in p:
      leaf = leaf[key]
    tag = 'PROJECTOR_FAIL' if role == 'projector' else 'TOWER_FAIL'
    try:
      stored = jnp.dtype(leaf.dtype)       # the dtype of the stored leaf, from the checkpoint's own metadata
    except (TypeError, AttributeError) as e:
      print(f'{tag} the stored dtype of {"/".join(map(str, p))} is not readable from the metadata: {e!r}')
      return 1
    if stored.name not in SAFETENSORS:
      print(f'{tag} {"/".join(map(str, p))} is stored as {stored.name}')
      return 1
    if a.require and stored.name != a.require:
      print(f'{tag} {"/".join(map(str, p))} is stored as {stored.name}, not {a.require}')
      return 1
    stored_of[p] = stored
    item = merge(item, nest(p, leaf))
    restore = merge(restore, nest(p, ocp.ArrayRestoreArgs(sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
                                                          dtype=stored)))
  got = ckptr.restore(path, args=ocp.args.PyTreeRestore(item=item, restore_args=restore, partial_restore=True))
  tensors, projector_shape = {}, None
  for p, (role, hit) in wanted.items():
    value = got
    for key in p:
      value = value[key]
    array = np.asarray(value)
    tag = 'PROJECTOR_FAIL' if role == 'projector' else 'TOWER_FAIL'
    if array.dtype.name != stored_of[p].name:
      print(f'{tag} {"/".join(map(str, p))} came back as {array.dtype} {array.shape}, stored as {stored_of[p].name}')
      return 1
    bits = array.view(np.uint16) if array.dtype.name == 'bfloat16' else array   # safetensors BF16: the raw 16 bits
    if role == 'projector':
      if array.ndim != 2:
        print(f'PROJECTOR_FAIL the kernel came back as {array.dtype} {array.shape}')
        return 1
      weight = np.ascontiguousarray(bits.T)
      export_check.write_safetensors(a.out, {NAME: (SAFETENSORS[stored_of[p].name], weight.shape, weight.tobytes())})
      projector_shape = weight.shape
    else:
      try:
        weight = export_check.tower_to_hf(hit[1], bits, index[hit[0]]['shape'], hit[0])
      except export_check.Problem as e:
        print(f'TOWER_FAIL {e.detail}')
        return 1
      tensors[hit[0]] = (SAFETENSORS[stored_of[p].name], weight.shape, weight.tobytes())
  print(f"PROJECTOR shape={'x'.join(map(str, projector_shape))} stored_dtype={stored_of[found[0]].name} "
        f"path={'/'.join(map(str, found[0]))}")
  if a.tower:
    export_check.write_safetensors(a.tower, tensors)
    kinds = sorted({stored_of[p].name for p, (role, _) in wanted.items() if role == 'tower'})
    print(f"TOWER tensors={len(tensors)} stored_dtype={'/'.join(kinds)} unmapped={unmapped}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
