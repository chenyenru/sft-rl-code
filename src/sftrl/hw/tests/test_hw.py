"""Tests for the hardware layer. Run: PYTHONPATH=src python3 -m pytest -q src/sftrl/hw/tests"""
from dataclasses import replace

import pytest

from sftrl.hw import accelerators, legacy, maxtext, validate
from sftrl.hw.layout import Layout, RlRecipe, SftRecipe, resume_key
from sftrl.hw.models import MODELS

E4B = MODELS['gemma4-e4b']
RL = RlRecipe(prompts_per_update=32, generations=8, extra_prompts=16)
SFT = SftRecipe(128)


@pytest.mark.parametrize('name,chips,devices,hosts,topology', [
    ('v5p-8', 4, 4, 1, (2, 2, 1)), ('v5p-32', 16, 16, 4, (2, 2, 4)), ('v5p-64', 32, 32, 8, (2, 4, 4)),
    ('v5p-128', 64, 64, 16, (4, 4, 4)), ('v6e-8', 8, 8, 1, (2, 4)), ('v6e-32', 32, 32, 8, (4, 8)),
    ('v6e-64', 64, 64, 16, (8, 8)),
])
def test_catalog(name, chips, devices, hosts, topology):
  a = accelerators.get(name)
  assert (a.chips, a.devices, a.hosts, a.topology) == (chips, devices, hosts, topology)
  assert a.hbm_gib == {'v5p': 95.74, 'v6e': 31.25}[a.family]


@pytest.mark.parametrize('bad', ['v4-32', 'v6e-24', 'v6e', 'tpu-8'])
def test_catalog_unknown(bad):
  with pytest.raises(KeyError):
    accelerators.get(bad)


@pytest.mark.parametrize('topology,mesh,expected', [
    ((4, 8), (32, 1), False), ((4, 8), (8, 4), False), ((4, 8), (16, 2), True),   # E4B v6e-32 sets split axes
    ((8, 8), (16, 4), True), ((8, 8), (64, 1), False), ((2, 2, 4), (16, 1), False), ((2, 2, 4), (8, 2), False),
])
def test_needs_split_axes(topology, mesh, expected):
  assert validate.needs_split_axes(topology, mesh) is expected


@pytest.mark.parametrize('table', list(legacy.TABLES))
def test_current_tables_have_no_errors(table):
  layouts, model, recipe, _, _ = legacy.TABLES[table]()
  assert layouts
  for lay in layouts:
    errors = [f for f in validate.check(lay, model, recipe) if f.level == 'error']
    assert not errors, (lay.accelerator, lay.name, errors)


def _parse(args):
  out = {}
  for a in args:
    k, v = a.split('=', 1)
    out[k] = v.lower()
  return out


def _norm(v):
  if v is None:
    return None
  v = str(v).lower()
  try:
    return float(v)
  except ValueError:
    return v


# Pinned MaxText rl.yml defaults (Codex c20261205-193128), for keys neither the recipe nor legacy args set. The
# translator writes these explicitly; rollout_data_parallelism's default is -1 (auto), so a layout must not rely on it.
MAXTEXT_DEFAULTS = {'enable_dp_attention': 'false', 'rollout_expert_parallelism': '1', 'allow_split_physical_axes': 'false'}
# Not a layout setting: E4B's entry initializes jax.distributed itself, OLMicro passes this per host count; the
# caller keeps passing it.
NOT_LAYOUT = {'skip_jax_distributed_system'}


@pytest.mark.parametrize('table', ['e4b-rl', 'olmicro-rl', 'deepscaler-rl'])
def test_translator_matches_legacy_effective_config(table):
  """Effective value = CLI argument if given, else the recipe's top-level setting, else MaxText's default."""
  layouts, _, _, command_args, top = legacy.TABLES[table]()
  for lay in layouts:
    old_args = {k: v for k, v in _parse(command_args(lay.accelerator)).items() if k not in NOT_LAYOUT}
    new_args = _parse(maxtext.maxtext_args(lay))
    for k in set(old_args) | set(new_args):
      def effective(args):
        return _norm(args.get(k, top.get(k, MAXTEXT_DEFAULTS.get(k))))
      assert effective(old_args) is not None, (lay.accelerator, k, 'no recipe value or known default')
      assert effective(new_args) == effective(old_args), (lay.accelerator, k, effective(new_args), effective(old_args))


def test_translator_matches_e4b_supervisor_sft_args():
  """supervisor.py passes ici_fsdp_parallelism, ici_tensor_parallelism and per_device_batch_size, then extra_args."""
  layouts = legacy.e4b_sft()[0]
  for lay in layouts:
    args = maxtext.maxtext_args(lay)
    new = _parse(args)
    assert set(new) == {'ici_fsdp_parallelism', 'ici_tensor_parallelism', 'per_device_batch_size',
                        'allow_split_physical_axes'}
    assert new['allow_split_physical_axes'] == 'false'                # MaxText's default, written explicitly
    assert _norm(new['ici_fsdp_parallelism']) == lay.fsdp
    assert _norm(new['ici_tensor_parallelism']) == lay.tp
    assert _norm(new['per_device_batch_size']) == lay.per_device_batch
  lay = replace(layouts[0], extra_args=('remat_policy=minimal',))
  assert maxtext.maxtext_args(lay)[-1] == 'remat_policy=minimal'     # appended last, as supervisor.py does


def test_block_size_is_an_engine_override():
  lay = next(x for x in legacy.olmicro_rl()[0] if x.accelerator == 'v6e-8')
  assert not lay.dp_attention
  assert maxtext.vllm_engine_overrides(lay) == {'block_size': 256}
  assert not any(a.startswith('block_size') for a in maxtext.maxtext_args(lay))


def _rl(**kw):
  base = dict(name='t', accelerator='v5p-32', kind='rl', hosts=4, devices=16, fsdp=16, tp=1, micro=2, rollout_tp=2,
              rollout_ep=8, max_num_seqs=48, dp_attention=True)
  base.update(kw)
  return Layout(**base)


def _codes(lay, model=E4B, recipe=RL, level='error'):
  return {f.code for f in validate.check(lay, model, recipe) if f.level == level}


def test_good_rl_layout():
  assert _codes(_rl()) == set()


@pytest.mark.parametrize('change,code', [
    (dict(hosts=2), 'hosts'),
    (dict(devices=8), 'devices'),
    (dict(fsdp=8), 'trainer_mesh'),
    (dict(micro=3), 'microbatch'),
    (dict(accelerator='v5p-64', hosts=8, devices=32, fsdp=32, rollout_ep=16, max_num_seqs=24), 'flash_fsdp'),  # 16 / 32
    (dict(rollout_ep=4), 'rollout_mesh'),
    (dict(rollout_dp=2, rollout_ep=4), 'rollout_dp'),
    (dict(micro=0), 'positive'),
    (dict(micro=1.5), 'positive'),
    (dict(max_num_seqs=24.5), 'positive'),
    (dict(kv_blocks=float('nan')), 'positive'),
    (dict(hbm_vllm=float('nan')), 'hbm_vllm'),
    (dict(fsdp=0), 'positive'),
    (dict(extra_args=('ici_tensor_parallelism=2',)), 'extra_args'),
    (dict(extra_args=('allow_split_physical_axes=true',)), 'extra_args'),   # owned even when the field is unset
    (dict(extra_args=('hbm_utilization_vllm=0.1',)), 'extra_args'),
    (dict(max_num_seqs=0), 'positive'),
    (dict(kv_blocks=0), 'positive'),
    (dict(block_size=-1), 'positive'),
    (dict(hbm_vllm=1.1), 'hbm_vllm'),
    (dict(accelerator='v6e-32', hosts=8, devices=32, fsdp=16, tp=2, rollout_tp=8, rollout_ep=4, max_num_seqs=24),
     'split_axes'),
    (dict(accelerator='v7x-8'), 'accelerator'),
])
def test_rl_rule_errors(change, code):
  assert code in _codes(_rl(**change))


def test_capacity_short_is_a_warning():
  assert 'capacity' in _codes(_rl(max_num_seqs=40), level='warn')     # 8 ranks x 40 = 320 < 384: the rest queue
  assert 'capacity' not in _codes(_rl(max_num_seqs=40))


def test_attention_ranks_only_where_derivable():
  assert validate.attention_ranks(_rl(), E4B) == 8                    # TP 2 = KV heads, EP 8 as attention DP
  assert validate.attention_ranks(_rl(rollout_tp=1, rollout_ep=16), E4B) is None   # below the KV head count
  moe = replace(E4B, moe=True)                                       # KV heads known: only the MoE guard applies
  assert validate.attention_ranks(_rl(), moe) is None                 # MoE splits EP between attn_dp_expert/expert
  assert validate.attention_ranks(_rl(dp_attention=False), E4B) == 1


def test_multihost_offload_warns():
  assert 'offload' in _codes(_rl(offload=True), level='warn')


def test_offload_keeps_sampler_in_estimate():
  def mem(lay):
    return next(f.message for f in validate.check(lay, E4B, RL) if f.code == 'memory')
  assert mem(_rl(offload=True)) == mem(_rl(offload=False))           # offload moves trainer state, not vLLM


def test_bad_recipes():
  assert 'recipe' in _codes(_rl(), recipe=RlRecipe(32, 8, extra_prompts=-1))
  assert 'recipe' in _codes(_rl(), recipe=RlRecipe(32, 8, extra_prompts=0.5))
  ok = Layout(name='s', accelerator='v6e-8', kind='sft', hosts=1, devices=8, fsdp=8, per_device_batch=1.0)
  assert 'recipe' in _codes(ok, recipe=SftRecipe(0))


def test_loaded_layouts_hold_recipe_values():
  """Settings the tables leave to recipe.yml show up in the Layout, so the validator and resume_key see them."""
  ds = legacy.deepscaler_rl()[0][0]
  assert (ds.split_axes, ds.hbm_vllm, ds.kv_blocks, ds.rollout_dp) == (True, 0.6, 18944, 1)
  assert 'allow_split_physical_axes=true' in maxtext.maxtext_args(ds)
  assert 'allow_split_physical_axes=false' in maxtext.maxtext_args(replace(ds, split_axes=False))
  e4b = {x.accelerator: x for x in legacy.e4b_rl()[0]}
  assert all(x.kv_blocks == 108000 for x in e4b.values())
  assert (e4b['v5p-32'].hbm_vllm, e4b['v6e-32'].hbm_vllm) == (0.4, 0.5)
  olm = {x.accelerator: x for x in legacy.olmicro_rl()[0]}
  assert (olm['v6e-8'].hbm_vllm, olm['v6e-32'].hbm_vllm) == (0.35, 0.30)


def test_deepscaler_dp_attention_from_recipe():
  lays, _, _, _, top = legacy.deepscaler_rl()
  assert top['enable_dp_attention'] is True and all(x.dp_attention for x in lays)


def test_rl_recipes_read_from_yaml():
  assert legacy.olmicro_rl()[2] == RlRecipe(prompts_per_update=32, generations=8, extra_prompts=16)
  assert legacy.e4b_rl()[2] == RlRecipe(prompts_per_update=32, generations=8, extra_prompts=16)
  assert legacy.deepscaler_rl()[2] == RlRecipe(prompts_per_update=8, generations=16, extra_prompts=8)


def test_rollout_tp_must_divide_query_heads():
  lay = _rl(accelerator='v6e-32', hosts=8, devices=32, fsdp=16, tp=2, split_axes=True, rollout_tp=16, rollout_ep=2,
            max_num_seqs=48)
  assert 'rollout_tp_heads' in _codes(lay)                # E4B has 8 query heads


def test_vllm_budget_and_memory():
  assert 'vllm_budget' in _codes(level='warn', lay=_rl(accelerator='v6e-32', hosts=8, devices=32, fsdp=16, tp=2, split_axes=True,
                                     rollout_tp=8, rollout_ep=4, max_num_seqs=24, hbm_vllm=0.1))
  big = replace(E4B, params=200e9)
  assert 'memory' in _codes(_rl(), model=big)


def test_sft_rules():
  ok = Layout(name='s', accelerator='v6e-8', kind='sft', hosts=1, devices=8, fsdp=8, per_device_batch=1.0)
  assert _codes(ok, recipe=SFT) == set()
  assert 'microbatch' in _codes(replace(ok, per_device_batch=3.0), recipe=SFT)    # 24 does not divide 128
  assert 'microbatch' in _codes(replace(ok, per_device_batch=0.1), recipe=SFT)    # 0.8 sequences
  warns = {f.code for f in validate.check(replace(ok, per_device_batch=0.5), E4B, SFT) if f.level == 'warn'}
  assert 'fractional_batch' in warns


def test_resume_key_trainer_shape():
  """v6e-32 and v5p-64 both run fsdp32-pdbs1 on 8 hosts (user 2026-12-04). Equal keys are necessary for a move, not
  sufficient: OLMicro also checks the pin's host count and which accelerators the run may use."""
  lays = {(x.accelerator, x.name): x for x in legacy.e4b_sft()[0]}
  assert resume_key(lays['v6e-32', 'fsdp32-pdbs1']) == resume_key(lays['v5p-64', 'fsdp32-pdbs1'])
  assert resume_key(lays['v6e-32', 'fsdp32-pdbs1']) != resume_key(lays['v5p-64', 'fsdp32-pdbs2'])
  assert resume_key(lays['v6e-64', 'fsdp64-pdbs1']) == resume_key(lays['v5p-128', 'fsdp64-pdbs1'])  # 16 hosts each
  assert resume_key(lays['v6e-8', 'fsdp8-pdbs1']) != resume_key(lays['v5p-16', 'fsdp8-pdbs1'])      # 1 host vs 2
  base = lays['v6e-32', 'fsdp32-pdbs1']
  assert resume_key(replace(base, split_axes=True)) != resume_key(base)
  assert resume_key(replace(base, name='other')) == resume_key(base)    # the name is not part of the shape
