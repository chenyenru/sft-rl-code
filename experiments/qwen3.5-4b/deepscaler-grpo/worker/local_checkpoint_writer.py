"""Write a complete per-worker snapshot without joining the TPU process group."""
import sys,pickle
from pathlib import Path
import jax,numpy as np,ml_dtypes,orbax.checkpoint as ocp
from flax import nnx
assert jax.default_backend()=='cpu' and jax.process_count()==1
source,destination=map(Path,sys.argv[1:])
with source.open('rb') as f:full=pickle.load(f)
pure=jax.tree.map(lambda v:{'value':np.asarray(v[...],dtype=ml_dtypes.bfloat16)},full['params'],is_leaf=lambda x:isinstance(x,nnx.Variable))
with ocp.StandardCheckpointer(use_ocdbt=False) as c:
 c.save(destination/'weights',pure);c.wait_until_finished()
 c.save(destination/'training',full);c.wait_until_finished()
print('CPU_LOCAL_CHECKPOINT_COMPLETE',destination,flush=True)
