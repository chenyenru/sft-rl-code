"""SWITCH_PLAN.md step 2: the E4B and OLMicro RL layouts.py modules read the JSON files and must behave exactly as the
tables they replaced. Run: PYTHONPATH=src python3 -m pytest -q src/sftrl/hw/tests"""
import importlib.util
import json
import shutil
import subprocess
import types

import pytest

from sftrl.hw import legacy, store

BEFORE = '44671ee2'   # the commit before step 2: its layouts.py files are the old tables
BASELINE = json.load(open(store.DIR.parent / 'tests' / 'fixtures' / 'step2_baseline.json'))['tables']
SHIMS = {'gemma4-e4b-rl': ('experiments/gemma4-e4b/openr1-sftrl/rl/zero/layouts.py',
                           'experiments/gemma4-e4b/openr1-sftrl/rl/zero/recipe.yml'),
         'olmicro-2.7b-rl': ('experiments/olmicro/label-budget/rl/layouts.py',
                             'experiments/olmicro/label-budget/rl/recipe.yml')}
# Accelerators added after step 2, appended after the old table's (whose entries and order stay as they were): OLMicro
# v5p-32 and v5p-64 (2026-12-08, user 'build the v5p layout for olmicro rl-zero'; tpu-parity/tools/test_v5p_layouts.py)
# and v5p-16 (2026-12-12, user 'Use it for the profile')
ADDED = {'olmicro-2.7b-rl': ['v5p-32', 'v5p-64', 'v5p-16']}


def _load(path, name):
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def _old(rel):
  try:
    src = subprocess.check_output(['git', 'show', f'{BEFORE}:{rel}'], cwd=legacy.REPO, text=True,
                                  stderr=subprocess.DEVNULL)
  except (OSError, subprocess.CalledProcessError):
    pytest.skip(f'git object {BEFORE}:{rel} not available')
  mod = types.ModuleType('old_layouts')
  exec(compile(src, rel, 'exec'), mod.__dict__)  # pylint: disable=exec-used
  return mod


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_shim_equals_the_old_table(stem):
  """Against the frozen fixture (never skipped): same dicts, order, value types and argv string for string."""
  base = BASELINE[stem]
  new = _load(legacy.REPO / SHIMS[stem][0], f'_shim_{stem.replace("-", "_").replace(".", "_")}')
  assert list(new.LAYOUTS) == list(base) + ADDED.get(stem, [])            # accelerator order; additions only at the end
  for acc, want in base.items():
    assert new.LAYOUTS[acc] == want['layout'], acc
    assert {k: type(v) for k, v in new.LAYOUTS[acc].items()} == {k: type(v) for k, v in want['layout'].items()}
    assert new.command_args(acc) == want['argv'], acc


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_fixture_is_the_old_table(stem):
  """The fixture itself matches the old modules in git (skipped only where that commit is absent)."""
  old = _old(SHIMS[stem][0])
  assert {acc: {'layout': old.LAYOUTS[acc], 'argv': old.command_args(acc)} for acc in old.LAYOUTS} == BASELINE[stem]


@pytest.mark.parametrize('stem,acc,key,value', [
    ('gemma4-e4b-rl', 'v6e-32', 'kv_blocks', 110000), ('gemma4-e4b-rl', 'v5p-32', 'block_size', 256),
    ('olmicro-2.7b-rl', 'v6e-32', 'kv_blocks', 50000)])
def test_shim_refuses_a_setting_its_launcher_cannot_pass(stem, acc, key, value, tmp_path):
  doc = json.load(open(store.DIR / f'{stem}.json'))
  doc['layouts'][acc][0][key] = value
  shutil.copy(legacy.REPO / SHIMS[stem][0], tmp_path / 'layouts.py')
  (tmp_path / f'{stem}.json').write_text(json.dumps(doc))
  with pytest.raises(ValueError, match='not supported by this launcher'):
    _load(tmp_path / 'layouts.py', f'_refuse_{stem.replace("-", "_").replace(".", "_")}_{key}')


def test_inherited_kv_blocks_is_not_refused():
  """E4B's layouts all carry the recipe's 108000, which the recipe applies; only a different value is refused."""
  doc = json.load(open(store.DIR / 'gemma4-e4b-rl.json'))
  assert all(x[0]['kv_blocks'] == doc['recipe_settings']['vllm_num_gpu_blocks_override'] for x in doc['layouts'].values())


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_staged_copy_reads_the_file_beside_it(stem, tmp_path):
  """On a host the module and the JSON sit flat in one folder, far from any repo; it must read that copy."""
  rel = SHIMS[stem][0]
  shutil.copy(legacy.REPO / rel, tmp_path / 'layouts.py')
  shutil.copy(store.DIR / f'{stem}.json', tmp_path / f'{stem}.json')
  staged = _load(tmp_path / 'layouts.py', f'_staged_{stem.replace("-", "_").replace(".", "_")}')
  assert staged._PATH == tmp_path / f'{stem}.json'                        # pylint: disable=protected-access
  repo = _load(legacy.REPO / rel, f'_repo_{stem.replace("-", "_").replace(".", "_")}')
  assert staged.LAYOUTS == repo.LAYOUTS
  (tmp_path / f'{stem}.json').unlink()                                    # without the staged copy: no silent fallback
  with pytest.raises(OSError):
    _load(tmp_path / 'layouts.py', f'_bare_{stem.replace("-", "_").replace(".", "_")}')


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_shim_refuses_another_models_file(stem, tmp_path):
  other = next(s for s in SHIMS if s != stem)
  shutil.copy(legacy.REPO / SHIMS[stem][0], tmp_path / 'layouts.py')
  shutil.copy(store.DIR / f'{other}.json', tmp_path / f'{stem}.json')    # right name, wrong content
  with pytest.raises(ValueError, match='not a schema 1 rl layout file'):
    _load(tmp_path / 'layouts.py', f'_wrong_{stem.replace("-", "_").replace(".", "_")}')


def test_driver_host_tables_unchanged():
  tools = legacy.REPO / 'experiments/olmicro/tpu-parity/tools'
  rl_src = (tools / 'rl_driver.py').read_text()
  assert "HOSTS = {'v6e-8'" not in rl_src                                 # derived now, not hard-coded
  olm = _load(legacy.OLMICRO / 'rl/layouts.py', '_olm_hosts')
  e4b = _load(legacy.E4B / 'rl/zero/layouts.py', '_e4b_hosts')
  assert {a: l['hosts'] for a, l in olm.LAYOUTS.items()} == {'v6e-8': 1, 'v5p-8': 1, 'v6e-32': 8, 'v6e-64': 16,
                                                             'v5p-32': 4, 'v5p-64': 8, 'v5p-16': 2}
  assert {a: l['hosts'] for a, l in e4b.LAYOUTS.items()} == {'v5p-32': 4, 'v5p-64': 8, 'v6e-32': 8}


def test_e4b_keeps_keys_its_builder_needs(tmp_path):
  """E4B's command_args() reads rollout_ep and dp_attention unconditionally, so a default value must still appear."""
  doc = json.load(open(store.DIR / 'gemma4-e4b-rl.json'))
  doc['layouts']['v5p-32'][0]['dp_attention'] = False
  shutil.copy(legacy.REPO / SHIMS['gemma4-e4b-rl'][0], tmp_path / 'layouts.py')
  (tmp_path / 'gemma4-e4b-rl.json').write_text(json.dumps(doc))
  mod = _load(tmp_path / 'layouts.py', '_e4b_defaults')
  assert mod.LAYOUTS['v5p-32']['dp_attention'] is False and mod.LAYOUTS['v5p-32']['rollout_ep'] == 8
  assert 'enable_dp_attention=false' in mod.command_args('v5p-32')
