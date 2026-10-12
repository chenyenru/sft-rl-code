"""Recipe for one placement site (env SFT_SITE; unset = the original us-east5 run).

A site overrides only where and under which record the run executes: Jobman experiment, candidate slots, the
region-local base checkpoint, the output bucket/run name and the W&B run name. The training recipe (data,
batch, optimizer, schedule, precision, checkpoint cadence, layouts) is shared and must not appear in a site.
"""
import json
import os
from pathlib import Path

SITE_KEYS = {'region', 'experiment', 'title', 'candidates', 'run_dir', 'base_checkpoint', 'output', 'tracking', 'note'}


def load(recipe_path, site=None):
  recipe = json.loads(Path(recipe_path).read_text())
  site = os.environ.get('SFT_SITE') if site is None else site
  if not site:
    return recipe
  overrides = recipe['sites'][site]
  unknown = set(overrides) - SITE_KEYS
  if unknown:
    raise ValueError(f'site {site} may not override {sorted(unknown)}')
  merged = dict(recipe, **{k: v for k, v in overrides.items() if k not in ('output', 'tracking')})
  merged['output'] = dict(recipe['output'], **overrides.get('output', {}))
  merged['tracking'] = dict(recipe['tracking'], **overrides.get('tracking', {}))
  merged['site'] = site
  return merged
