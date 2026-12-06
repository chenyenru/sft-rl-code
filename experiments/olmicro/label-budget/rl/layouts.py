"""Hardware layouts for the OLMicro-2.7B RL recipe, read from src/sftrl/hw/layouts/olmicro-2.7b-rl.json.

That file holds the layouts, the reasoning that used to be this module's comments (each layout's "notes"), and the
recipe settings they inherit. Edit it, not this module (src/sftrl/hw/SWITCH_PLAN.md step 2). This module keeps the old
interface for entry.py, rl_host.sh and the tpu-parity drivers: LAYOUTS[acc] is the same dict as before, and
command_args(acc) returns the same arguments. tpu-parity remote.sh stages the JSON file beside this module on every
worker. Step 3 replaces this module with src/sftrl/hw.
"""
import json
from pathlib import Path

_MODEL, _FILE, _UP = 'olmicro-2.7b', 'olmicro-2.7b-rl.json', 3
_HERE = Path(__file__).resolve().parent


def _path():
  """On a TPU host the launch script stages the layout file beside this module; in the repo it is under src/."""
  if (_HERE / _FILE).exists():
    return _HERE / _FILE
  parents = _HERE.parents
  repo_copy = parents[_UP] / 'src' / 'sftrl' / 'hw' / 'layouts' / _FILE if len(parents) > _UP else None
  if repo_copy is None or not repo_copy.exists():
    raise FileNotFoundError(f'{_FILE}: not beside {_HERE} (staged) and not in the repo ({repo_copy})')
  return repo_copy


_PATH = _path()

# Keys every old LAYOUTS dict carried. The old dicts left out a setting the recipe (recipe_settings) or MaxText's
# default already gave, so these appear only when the layout's value differs: old key -> (file key, MaxText key,
# MaxText default).
_ALWAYS = ('hosts', 'devices', 'micro', 'fsdp', 'tp', 'rollout_dp', 'rollout_tp', 'max_num_seqs', 'offload')
_INHERITED = {'rollout_ep': ('rollout_ep', 'rollout_expert_parallelism', 1),
              'dp_attention': ('dp_attention', 'enable_dp_attention', False),
              'split_axes': ('split_axes', 'allow_split_physical_axes', False),
              'hbm': ('hbm_vllm', 'hbm_utilization_vllm', None),
              'kv_blocks': ('kv_blocks', 'vllm_num_gpu_blocks_override', None)}
_OPTIONAL = ('block_size',)
# Settings this experiment's launcher cannot apply per layout (command_args() does not pass it): a layout that sets one to a value other than
# the inherited one is refused, rather than accepted and dropped. Step 3's shared translator passes them.
_UNSUPPORTED = ('kv_blocks',)


def _load():
  doc = json.loads(_PATH.read_text())
  if doc.get('schema_version') != 1 or doc.get('model') != _MODEL or doc.get('kind') != 'rl':
    raise ValueError(f'{_PATH}: not a schema 1 rl layout file for {_MODEL}')
  settings = doc.get('recipe_settings', {})
  out = {}
  for acc, entries in doc['layouts'].items():
    e = entries[0]   # these launchers have no OOM fallback: the first layout per accelerator
    d = {k: e[k] for k in _ALWAYS}
    for old, (key, maxtext_key, default) in _INHERITED.items():
      if old not in d and key in e and e[key] != settings.get(maxtext_key, default):
        d[old] = e[key]
    d.update({k: e[k] for k in _OPTIONAL if k in e})
    refused = sorted(k for k in _UNSUPPORTED if k in d)
    if refused:
      raise ValueError(f'{_PATH} {acc}: per-layout {refused} not supported by this launcher until step 3')
    out[acc] = d
  return out


LAYOUTS = _load()


def command_args(acc):
  l = LAYOUTS[acc]
  return ['train_micro_batch_size=%d' % l['micro'], 'ici_fsdp_parallelism=%d' % l['fsdp'],
          'ici_tensor_parallelism=%d' % l['tp'], 'rollout_data_parallelism=%d' % l['rollout_dp'],
          'rollout_tensor_parallelism=%d' % l['rollout_tp'], 'max_num_seqs=%d' % l['max_num_seqs'],
          'rl_offload_to_cpu=%s' % str(l['offload']).lower()] + (
              ['enable_dp_attention=true'] if l.get('dp_attention') else []) + (
              ['rollout_expert_parallelism=%d' % l['rollout_ep']] if 'rollout_ep' in l else []) + (
              ['skip_jax_distributed_system=false'] if l['hosts'] > 1 else []) + (
              ['hbm_utilization_vllm=%s' % l['hbm']] if 'hbm' in l else []) + (
              ['allow_split_physical_axes=true'] if l.get('split_axes') else [])
