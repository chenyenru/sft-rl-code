"""Read-only loaders for today's layout tables, so the validator and translator can be tried on them unchanged.

The tables stay where they are (running supervisors read them from the working tree). Each loader returns
(Layout list, model, recipe, legacy command_args or None, the recipe's top-level settings). RL recipes are read from
each experiment's recipe.yml. Hardware settings a table leaves to the recipe (enable_dp_attention, split axes, vLLM HBM
share, KV block override, rollout DP) come from the recipe, so each Layout holds the effective values.
"""
import importlib.util
import json
from pathlib import Path

import yaml

from .layout import Layout, RlRecipe, SftRecipe
from .models import MODELS

REPO = Path(__file__).resolve().parents[3]
E4B = REPO / 'experiments/gemma4-e4b/openr1-sftrl'
OLMICRO = REPO / 'experiments/olmicro/label-budget'
DEEPSCALER = REPO / 'experiments/gemma4-26b-a4b/deepscaler-dapo'


def _module(path, name):
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)   # these files define dicts and functions only (deepscaler imports os)
  return mod


def _rl_recipe(path):
  """(RlRecipe, top-level settings) from a MaxText RL recipe.yml."""
  y = yaml.safe_load(open(path))
  rl = y['rl']
  return (RlRecipe(prompts_per_update=rl['mini_batch_size'], generations=rl['num_generations'],
                   extra_prompts=rl.get('dynamic_sampling_extra_prompts', 0)),
          {k: v for k, v in y.items() if not isinstance(v, dict)})


def _rl_layout(acc, d, source, top, rollout_tp=None):
  return Layout(
      name=f'{acc}-rl', accelerator=acc, kind='rl', hosts=d['hosts'], devices=d['devices'], fsdp=d['fsdp'],
      tp=d.get('tp', 1), micro=d['micro'], rollout_dp=d.get('rollout_dp', top.get('rollout_data_parallelism', 1)),
      rollout_tp=d.get('rollout_tp', rollout_tp), rollout_ep=d.get('rollout_ep', 1),
      max_num_seqs=d.get('max_num_seqs'), offload=d['offload'],
      dp_attention=bool(d.get('dp_attention', top.get('enable_dp_attention', False))),
      split_axes=bool(d.get('split_axes', top.get('allow_split_physical_axes', False))),
      hbm_vllm=d.get('hbm', top.get('hbm_utilization_vllm')), block_size=d.get('block_size'),
      kv_blocks=d.get('kv_blocks', top.get('vllm_num_gpu_blocks_override')), zones=tuple(d.get('zones', ())),
      source=source)


def e4b_sft():
  """E4B sft/sweep.json layouts; global batch 128 from sft/recipe.json (OLMicro's SFT recipe uses the same 128)."""
  path = E4B / 'sft/sweep.json'
  table = json.load(open(path))['layouts']
  out = [Layout(name=x['name'], accelerator=acc, kind='sft', hosts=x['processes'], devices=x['devices'],
                fsdp=x['ici_fsdp_parallelism'], tp=x['ici_tensor_parallelism'],
                per_device_batch=x['per_device_batch_size'], extra_args=tuple(x['extra_args']),
                source=str(path.relative_to(REPO)))
         for acc, lays in table.items() for x in lays]
  recipe = json.load(open(E4B / 'sft/recipe.json'))
  return out, MODELS['gemma4-e4b'], SftRecipe(recipe['global_batch_size']), None, {}


def _rl_table(exp, layouts_rel, recipe_rel, modname, model, rollout_tp=None, wrap_command_args=None):
  path = exp / layouts_rel
  mod = _module(path, modname)
  recipe, top = _rl_recipe(exp / recipe_rel)
  src = str(path.relative_to(REPO))
  lays = [_rl_layout(acc, d, src, top, rollout_tp=rollout_tp) for acc, d in mod.LAYOUTS.items()]
  command_args = wrap_command_args(mod) if wrap_command_args else mod.command_args
  return lays, MODELS[model], recipe, command_args, top


def e4b_rl():
  return _rl_table(E4B, 'rl/zero/layouts.py', 'rl/zero/recipe.yml', '_legacy_e4b_rl_layouts', 'gemma4-e4b')


def olmicro_rl():
  return _rl_table(OLMICRO, 'rl/layouts.py', 'rl/recipe.yml', '_legacy_olmicro_rl_layouts', 'olmicro-2.7b')


def deepscaler_rl():
  """Its command_args takes a layout dict and hard-codes rollout TP 2, which the loader moves into the layout;
  enable_dp_attention comes from the recipe."""
  return _rl_table(DEEPSCALER, 'runtime/layouts.py', 'recipe.yml', '_legacy_deepscaler_layouts', 'gemma4-26b-a4b',
                   rollout_tp=2, wrap_command_args=lambda mod: (lambda acc: mod.command_args(mod.LAYOUTS[acc])))


TABLES = {'e4b-sft': e4b_sft, 'e4b-rl': e4b_rl, 'olmicro-rl': olmicro_rl, 'deepscaler-rl': deepscaler_rl}
