"""Run variants of the recipe, selected by env SFT_VARIANT (unset = the production run).

A variant runs the identical training (data, seed and order, batch, optimizer, LR schedule over all 618 updates,
precision, layouts) and may only stop it at an earlier checkpoint update and write under other names, so its
checkpoints reproduce the production run's checkpoints at those updates up to TPU numerics.
"""
import json
import os
from pathlib import Path

ALLOWED = {'requested', 'purpose', 'stop_after_updates', 'run_name', 'wandb_run_name', 'shard', 'run_dir', 'host_run'}


def load(recipe_path, name=None):
  recipe = json.loads(Path(recipe_path).read_text())
  name = os.environ.get('SFT_VARIANT') if name is None else name
  if not name:
    recipe['target'] = dict(variant=None, updates=recipe['optimizer_updates'], shard='production', host_run='run', run_dir=None)
    return recipe
  v = recipe['variants'][name]
  unknown = set(v) - ALLOWED
  if unknown:
    raise ValueError(f'variant {name} may not set {sorted(unknown)}')
  stop = v['stop_after_updates']
  if not (0 < stop <= recipe['optimizer_updates'] and stop in recipe['checkpoints']['updates']):
    raise ValueError(f'variant {name} must stop at a checkpoint update, got {stop}')
  if v['run_name'] == recipe['output']['run_name'] or v['shard'] == 'production':
    raise ValueError(f'variant {name} must not write over the production run')
  recipe = dict(recipe, output=dict(recipe['output'], run_name=v['run_name']),
                tracking=dict(recipe['tracking'], wandb_run_name=v['wandb_run_name']))
  recipe['target'] = dict(variant=name, updates=stop, shard=v['shard'], host_run=v['host_run'], run_dir=v['run_dir'])
  return recipe
