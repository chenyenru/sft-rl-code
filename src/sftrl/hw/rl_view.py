"""What the RL launchers read from a layout file (SWITCH_PLAN.md step 3).

The E4B and OLMicro RL entries (and rl_host.sh, and the drivers) index LAYOUTS[acc] as the dicts the old layouts.py
tables held, so tables() returns those dicts next to the Layout objects that maxtext.maxtext_args() turns into
arguments. Runs on TPU workers under their system python3: standard library only.
"""
from __future__ import annotations

from pathlib import Path

from . import store

# Keys every old dict carried. The old dicts left out a setting that the recipe (recipe_settings) or MaxText's default
# already gave, so these appear only when the layout's value differs: old key -> (file key, MaxText key, default).
ALWAYS = ('hosts', 'devices', 'micro', 'fsdp', 'tp', 'rollout_dp', 'rollout_tp', 'max_num_seqs', 'offload')
INHERITED = {'rollout_ep': ('rollout_ep', 'rollout_expert_parallelism', 1),
             'dp_attention': ('dp_attention', 'enable_dp_attention', False),
             'split_axes': ('split_axes', 'allow_split_physical_axes', False),
             'hbm': ('hbm_vllm', 'hbm_utilization_vllm', None),
             'kv_blocks': ('kv_blocks', 'vllm_num_gpu_blocks_override', None)}
OPTIONAL = ('block_size',)
# Key order of the old dicts: the same head in both experiments, then a tail each launcher states.
HEAD = ('hosts', 'devices', 'micro', 'fsdp', 'tp', 'rollout_dp', 'rollout_tp', 'rollout_ep', 'max_num_seqs', 'offload',
        'dp_attention')
FILE_KEY = {old: key for old, (key, _, _) in INHERITED.items()}


def tables(path, model, always=(), unsupported=(), tail=('split_axes', 'hbm', 'block_size', 'kv_blocks')):
  """({acc: Layout}, {acc: old-format dict}) for the first layout per accelerator of an rl layout file.

  always: inherited keys this launcher reads unconditionally, so they stay in its dicts even at their default.
  unsupported: keys this launcher cannot apply per layout; a layout that sets one to a non-inherited value is refused.
  tail: the order of the keys after HEAD in this launcher's old dicts.
  """
  order = HEAD + tuple(k for k in tail if k not in HEAD)
  path = Path(path)
  doc = store.decode(path.read_text(), where=path.name)
  layouts, facts, _ = store.parse(doc, where=path.name)
  if doc['kind'] != 'rl' or facts.name != model:
    raise ValueError(f'{path}: not an rl layout file for {model}')
  settings = doc.get('recipe_settings', {})
  objs, dicts = {}, {}
  for x in layouts:
    if x.accelerator in objs:
      continue   # these launchers have no OOM fallback: the first layout per accelerator
    e = doc['layouts'][x.accelerator][0]
    d = {k: e[FILE_KEY.get(k, k)] for k in ALWAYS + tuple(always)}
    for old, (key, maxtext_key, default) in INHERITED.items():
      if old not in d and key in e and e[key] != settings.get(maxtext_key, default):
        d[old] = e[key]
    d.update({k: e[k] for k in OPTIONAL if k in e})
    refused = sorted(k for k in unsupported if k in d)
    if refused:
      raise ValueError(f'{path} {x.accelerator}: this launcher cannot apply a per-layout {refused}')
    rank = {k: i for i, k in enumerate(order)}
    d = dict(sorted(d.items(), key=lambda kv: rank.get(kv[0], len(rank))))
    objs[x.accelerator], dicts[x.accelerator] = x, d
  return objs, dicts
