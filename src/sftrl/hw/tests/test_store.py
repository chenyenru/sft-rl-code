"""Tests for the JSON layout files. Run: PYTHONPATH=src python3 -m pytest -q src/sftrl/hw/tests"""
import copy
import json
import re

import pytest

from sftrl.hw import convert_legacy, legacy, maxtext, store, validate
from sftrl.hw.layout import ROLLOUT_FIELDS, TRAINER_FIELDS

FILES = {'gemma4-e4b-sft': legacy.e4b_sft, 'gemma4-e4b-rl': legacy.e4b_rl, 'olmicro-2.7b-rl': legacy.olmicro_rl,
         'gemma4-26b-a4b-rl': legacy.deepscaler_rl}


def _shape(x):
  return (x.accelerator, x.zones) + tuple(getattr(x, f) for f in TRAINER_FIELDS + ROLLOUT_FIELDS)


RL_MODULES = {'gemma4-e4b-rl': legacy.E4B / 'rl/zero/layouts.py', 'olmicro-2.7b-rl': legacy.OLMICRO / 'rl/layouts.py',
              'gemma4-26b-a4b-rl': legacy.DEEPSCALER / 'runtime/layouts.py'}
RAW_KEY = {'hbm': 'hbm_vllm'}     # legacy dict key -> layout file key, where they differ


@pytest.mark.parametrize('stem', sorted(RL_MODULES))
def test_every_legacy_key_reaches_the_file(stem):
  """Read the legacy dicts directly (not through legacy.py), so a key the adapter forgets fails here."""
  raw = legacy._module(RL_MODULES[stem], f'_raw_{stem.replace("-", "_").replace(".", "_")}').LAYOUTS
  doc = json.load(open(store.DIR / f'{stem}.json'))
  for acc, d in raw.items():
    entry = doc['layouts'][acc][0]
    for k, v in d.items():
      key = RAW_KEY.get(k, k)
      assert key in entry, (stem, acc, k)
      assert (list(v) if isinstance(v, tuple) else v) == entry[key], (stem, acc, k)


def test_every_table_has_a_file():
  assert store.names() == sorted(FILES)


def test_files_are_current():
  """The JSON files match what convert_legacy builds from today's tables (rerun it after editing a table)."""
  for stem, doc in convert_legacy.build().items():
    assert (store.DIR / f'{stem}.json').read_text() == convert_legacy.render(doc), stem


@pytest.mark.parametrize('stem', sorted(FILES))
def test_file_matches_legacy_table(stem):
  """Same layouts, same order (the fallback order), same values; SFT names unchanged, since run pins name them."""
  new, model, recipe = store.load(stem)
  old, old_model, old_recipe, _, _ = FILES[stem]()
  assert [_shape(x) for x in new] == [_shape(x) for x in old]
  assert (model, recipe) == (old_model, old_recipe)
  if new[0].kind == 'sft':
    assert [x.name for x in new] == [x.name for x in old]
  assert [maxtext.maxtext_args(x) for x in new] == [maxtext.maxtext_args(x) for x in old]
  assert [maxtext.vllm_engine_overrides(x) for x in new] == [maxtext.vllm_engine_overrides(x) for x in old]


@pytest.mark.parametrize('stem', sorted(FILES))
def test_files_validate(stem):
  layouts, model, recipe = store.load(stem)
  for x in layouts:
    errors = [f for f in validate.check(x, model, recipe) if f.level == 'error']
    assert not errors, (x.accelerator, x.name, errors)


def test_sized_for_matches_experiment_recipes():
  doc = json.load(open(store.DIR / 'gemma4-e4b-sft.json'))
  sft = json.load(open(legacy.E4B / 'sft/recipe.json'))
  assert doc['sized_for'] == dict(global_batch=sft['global_batch_size'], max_length=sft['max_length'],
                                  weight_dtype=sft['precision']['weight_dtype'])
  olm = json.load(open(legacy.OLMICRO / 'sft/recipe-olmicro27b-sft-b20k.json'))
  assert olm['global_batch_size'] == doc['sized_for']['global_batch']      # OLMicro SFT reads the same table
  ds = legacy._module(legacy.DEEPSCALER / 'runtime/layouts.py', '_t_ds')
  assert store.sized_for('gemma4-26b-a4b-rl')['max_target_length'] == ds.TOTAL_TOKENS
  # E4B's driver passes --max-target 17408 to every attempt; OLMicro's rl_driver defaults to 33792
  assert "'--max-target', '17408'" in (legacy.E4B / 'rl/zero/driver.py').read_text()
  assert store.sized_for('gemma4-e4b-rl')['max_target_length'] == 17408
  olm_driver = (legacy.REPO / 'experiments/olmicro/tpu-parity/tools/rl_driver.py').read_text()
  # --max-target defaults to None and falls back to the math default (science runs take science_recipe.MAX_TARGET)
  assert re.search(r"add_argument\('--max-target', type=int, default=None\b", olm_driver)
  # at main()'s own indentation, so a fallback moved under the science branch fails
  default = re.search(r"^  if a\.max_target is None:\n    a\.max_target = (\d+) +# the math default", olm_driver, re.M)
  assert default and store.sized_for('olmicro-2.7b-rl')['max_target_length'] == int(default.group(1))


def test_notes_and_verified_carried():
  e4b = {x.accelerator: x for x in store.load('gemma4-e4b-rl')[0]}
  assert 'v6e-32' in e4b['v6e-32'].notes and "'one v6e-32 has become available'" in e4b['v6e-32'].notes
  sft = {(x.accelerator, x.name): x for x in store.load('gemma4-e4b-sft')[0]}
  assert [v['run'] for v in sft['v6e-32', 'fsdp32-pdbs1'].verified][0] == 'full-fp32w-lr6e-5'
  assert not sft['v6e-64', 'fsdp64-pdbs1'].verified
  assert all(not x.verified for x in store.load('olmicro-2.7b-rl')[0])    # no RL update has completed (journal)


def test_fallback_order():
  layouts = store.load('gemma4-e4b-sft')[0]
  assert [x.name for x in store.fallbacks(layouts, 'v6e-8')] == ['fsdp8-pdbs1', 'fsdp8-pdbs0.5']


def _doc():
  return json.load(open(store.DIR / 'gemma4-e4b-rl.json'))


def _first(doc):
  return doc['layouts']['v5p-32'][0]


@pytest.mark.parametrize('mutate,match', [
    (lambda d: d.update(schema_version=2), 'schema_version'),
    (lambda d: d.update(kind='dpo'), 'kind'),
    (lambda d: d.update(model='llama'), 'unknown model'),
    (lambda d: d.update(extra=1), 'unknown'),
    (lambda d: d['sized_for'].pop('generations'), 'missing'),
    (lambda d: _first(d).pop('hbm_vllm'), 'missing'),                    # no silent default
    (lambda d: _first(d).update(hbm=0.4), 'unknown'),                     # a typo is an error
    (lambda d: _first(d).update(per_device_batch=1.0), 'unknown'),        # an sft key in an rl file
    (lambda d: _first(d).update(verified=[{'run': 'x'}]), 'missing'),
    (lambda d: d['layouts'].update({'v5p-32': []}), 'non-empty'),
    (lambda d: d['layouts']['v5p-32'].append(copy.deepcopy(_first(d))), 'duplicate'),
    (lambda d: d['layouts'].update({'v6e32': d['layouts']['v5p-32']}), 'unknown accelerator'),
    (lambda d: d['layouts'].update({'v5p-' + '9' * 5000: d['layouts']['v5p-32']}), 'unknown accelerator'),
    (lambda d: d.update(schema_version=True), 'wrong type'),
    (lambda d: d.update(schema_version=1.0), 'wrong type'),
    (lambda d: d.update(layouts={}), 'wrong type'),
    (lambda d: d.update(layouts=[]), 'wrong type'),
    (lambda d: d['layouts'].update({'v5p-32': [None]}), 'must be an object'),
    (lambda d: _first(d).update(offload='false'), 'wrong type'),
    (lambda d: _first(d).update(hbm_vllm=None), 'wrong type'),
    (lambda d: _first(d).update(max_num_seqs=None), 'wrong type'),
    (lambda d: _first(d).update(extra_args='abc'), 'wrong type'),
    (lambda d: _first(d).update(zones='us-east5-a'), 'wrong type'),
    (lambda d: _first(d).update(verified=['run', 'evidence', 'differs']), 'must be an object'),
    (lambda d: _first(d).update(fsdp=16.0), 'wrong type'),
    (lambda d: d['sized_for'].update(generations='8'), 'wrong type'),
])
def test_strict_schema(mutate, match):
  doc = _doc()
  mutate(doc)
  with pytest.raises(store.LayoutFileError, match=match):
    store.parse(doc)


@pytest.mark.parametrize('key,value', [('hbm_vllm', 10 ** 400), ('fsdp', 10 ** 400), ('devices', 10 ** 7),
                                       ('hbm_vllm', 1e308)])
def test_out_of_bound_numbers_rejected_at_load(key, value):
  doc = _doc()
  _first(doc)[key] = value
  with pytest.raises(store.LayoutFileError, match='wrong type'):
    store.parse(doc)


def test_out_of_range_share_is_a_validator_error():
  doc = _doc()
  _first(doc)['hbm_vllm'] = 5.0
  layouts, model, recipe = store.parse(doc)
  assert 'hbm_vllm' in {f.code for f in validate.check(layouts[0], model, recipe) if f.level == 'error'}


@pytest.mark.parametrize('text,match', [
    ('{"a": 1, "a": 2}', 'duplicate JSON keys'),
    ('{"a": NaN}', 'NaN'),
    ('{"a": 1e309}', 'overflows'),
    ('{"a": ', 'not valid JSON'),
    ('{"a": ' + '9' * 5000 + '}', 'not valid JSON'),
])
def test_decoder_rejects(text, match):
  with pytest.raises(store.LayoutFileError, match=match):
    store.decode(text)


def test_convert_check_mode(tmp_path, monkeypatch):
  out = tmp_path / 'layouts'
  monkeypatch.setattr(store, 'DIR', out)
  assert convert_legacy.main(['--check']) == 1                            # nothing written yet: all stale
  assert not out.exists()                                                 # --check creates nothing
  assert convert_legacy.main([]) == 0
  assert convert_legacy.main(['--check']) == 0


def test_sweep_table_is_the_old_table_exactly():
  """Step 1 of SWITCH_PLAN.md: supervisor.py's LAYOUTS from the JSON equals sweep.json's, down to key order, types and
  the SFT_LAYOUT string workers receive."""
  old = json.load(open(legacy.E4B / 'sft/sweep.json'))['layouts']
  new = store.sweep_table('gemma4-e4b-sft')
  assert new == old
  assert list(new) == list(old)                                           # accelerator order (PREFERENCE is separate)
  for acc in old:
    assert [json.dumps(x) for x in new[acc]] == [json.dumps(x) for x in old[acc]]
    for a, b in zip(new[acc], old[acc]):
      assert {k: type(v) for k, v in a.items()} == {k: type(v) for k, v in b.items()}


def test_sweep_table_returns_fresh_copies():
  a = store.sweep_table()
  a['v6e-8'].pop()
  a['v5p-8'][0]['extra_args'].append('x=1')
  b = store.sweep_table()
  assert len(b['v6e-8']) == 2 and b['v5p-8'][0]['extra_args'] == []


def test_sweep_entry_refuses_rl():
  with pytest.raises(ValueError):
    store.sweep_entry(store.load('gemma4-e4b-rl')[0][0])


@pytest.mark.parametrize('stem,recipe', [
    ('gemma4-e4b-rl', 'experiments/gemma4-e4b/openr1-sftrl/rl/zero/recipe.yml'),
    ('olmicro-2.7b-rl', 'experiments/olmicro/label-budget/rl/recipe.yml'),
    ('gemma4-26b-a4b-rl', 'experiments/gemma4-26b-a4b/deepscaler-dapo/recipe.yml')])
def test_recipe_settings_match_the_recipe(stem, recipe):
  """SWITCH_PLAN.md step 2: recipe_settings records the hardware settings recipe.yml sets at top level."""
  import yaml  # pylint: disable=import-outside-toplevel
  top = {k: v for k, v in yaml.safe_load(open(legacy.REPO / recipe)).items() if not isinstance(v, dict)}
  doc = json.load(open(store.DIR / f'{stem}.json'))
  assert doc['recipe_settings'] == {k: top[k] for k in store.RECIPE_SETTINGS if k in top}


def test_recipe_settings_only_in_rl_files():
  doc = json.load(open(store.DIR / 'gemma4-e4b-sft.json'))
  doc['recipe_settings'] = {'hbm_utilization_vllm': 0.4}
  with pytest.raises(store.LayoutFileError, match='rl files only'):
    store.parse(doc)
  rl = _doc()
  rl['recipe_settings'] = {'hbm_utilization_vllm': '0.4'}
  with pytest.raises(store.LayoutFileError, match='wrong type'):
    store.parse(rl)


@pytest.mark.parametrize('script,stem,var', [
    ('experiments/gemma4-e4b/openr1-sftrl/rl/zero/remote_rl.sh', 'gemma4-e4b-rl', 'zero'),
    ('experiments/olmicro/tpu-parity/tools/remote.sh', 'olmicro-2.7b-rl', 'lb/rl'),
])
def test_staging_ships_the_file_in_hash_order(script, stem, var):
  """SWITCH_PLAN.md step 2 phase A: the JSON follows layouts.py both in the files copied to each worker and in the
  names the worker hashes, so the two hashes match."""
  text = (legacy.REPO / script).read_text()
  # the rl case arm only: from its label (alone or with aliases, rl|rl-stage|...) to the arm's ';;'
  parts = re.split(r'^  rl[)|].*$', text, flags=re.M)
  assert len(parts) <= 2
  block = re.split(r'^ *;;', parts[1], maxsplit=1, flags=re.M)[0] if len(parts) == 2 else text
  files = re.search(r'files=\(([^)]*)\)', block).group(1).split()
  names = re.search(r'\bnames="([^"]*)"', block).group(1).split()   # not extra_names=""
  assert files[files.index(f'"${var}/layouts.py"') + 1] == f'"$repo/src/sftrl/hw/layouts/{stem}.json"'
  assert names[names.index('layouts.py') + 1] == f'{stem}.json'
