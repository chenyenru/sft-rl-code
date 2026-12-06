"""SWITCH_PLAN.md steps 2 and 3: the E4B and OLMicro RL layouts.py read the JSON files through sftrl.hw and must give
their launchers what the old tables gave: the same LAYOUTS dicts, and arguments with the same effective config.
Run: PYTHONPATH=src python3 -m pytest -q src/sftrl/hw/tests"""
import importlib.util
import json
import re
import shutil
import subprocess
import types

import pytest
import yaml

from sftrl.hw import legacy, store

BEFORE = '44671ee2'   # the commit before step 2: its layouts.py files are the old tables
BASELINE = json.load(open(store.DIR.parent / 'tests' / 'fixtures' / 'step2_baseline.json'))['tables']
SHIMS = {'gemma4-e4b-rl': ('experiments/gemma4-e4b/openr1-sftrl/rl/zero/layouts.py',
                           'experiments/gemma4-e4b/openr1-sftrl/rl/zero/recipe.yml'),
         'olmicro-2.7b-rl': ('experiments/olmicro/label-budget/rl/layouts.py',
                             'experiments/olmicro/label-budget/rl/recipe.yml')}
# MaxText rl.yml defaults (pinned fork; Codex c20261205-193128) for keys neither a recipe nor an old argv set
MAXTEXT_DEFAULTS = {'enable_dp_attention': 'false', 'rollout_expert_parallelism': '1', 'allow_split_physical_axes': 'false'}
PACKAGE = ['__init__.py', 'accelerators.py', 'layout.py', 'maxtext.py', 'models.py', 'rl_view.py', 'store.py',
           'validate.py']   # what the staging scripts copy to sftrl/hw/ on each worker


def _name(*parts):
  return '_'.join(p.replace('-', '_').replace('.', '_') for p in parts)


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


def _norm(v):
  v = str(v).lower()
  try:
    return float(v)
  except ValueError:
    return v


def _effective(argv, top, keys):
  """Each key's value as MaxText resolves it: the CLI argument, else the recipe's top-level value, else the default."""
  args = dict(a.split('=', 1) for a in argv)
  return {k: _norm(args.get(k, top.get(k, MAXTEXT_DEFAULTS.get(k)))) for k in keys}


def _stage(tmp_path, stem, with_json=True, with_package=True):
  """A worker's run folder: layouts.py, the layout file and the sftrl package, as the staging scripts lay them out."""
  shutil.copy(legacy.REPO / SHIMS[stem][0], tmp_path / 'layouts.py')
  if with_json:
    shutil.copy(store.DIR / f'{stem}.json', tmp_path / f'{stem}.json')
  if with_package:
    (tmp_path / 'sftrl' / 'hw').mkdir(parents=True)
    shutil.copy(store.DIR.parent.parent / '__init__.py', tmp_path / 'sftrl' / '__init__.py')
    for f in PACKAGE:
      shutil.copy(store.DIR.parent / f, tmp_path / 'sftrl' / 'hw' / f)
  return tmp_path / 'layouts.py'


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_layouts_dicts_equal_the_old_table(stem):
  """LAYOUTS[acc] (what entry.py, rl_host.sh and the drivers read) is the old dict: values, order and types."""
  base = BASELINE[stem]
  new = _load(legacy.REPO / SHIMS[stem][0], _name('shim', stem))
  assert list(new.LAYOUTS) == list(base)
  for acc, want in base.items():
    assert new.LAYOUTS[acc] == want['layout'], acc
    assert list(new.LAYOUTS[acc]) == list(want['layout']), acc           # key order
    assert {k: type(v) for k, v in new.LAYOUTS[acc].items()} == {k: type(v) for k, v in want['layout'].items()}


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_arguments_have_the_old_effective_config(stem):
  """Step 3's translator writes defaults out explicitly; each key resolves to the value the old argv gave (CLI
  argument, else the recipe's top-level value, else MaxText's default), and no old argument is lost."""
  top = {k: v for k, v in yaml.safe_load(open(legacy.REPO / SHIMS[stem][1])).items() if not isinstance(v, dict)}
  new = _load(legacy.REPO / SHIMS[stem][0], _name('eff', stem))
  for acc, want in BASELINE[stem].items():
    argv = new.command_args(acc)
    assert set(want['argv']) <= set(argv), (acc, sorted(set(want['argv']) - set(argv)))
    keys = {a.split('=', 1)[0] for a in argv + want['argv']} | set(MAXTEXT_DEFAULTS)
    assert _effective(argv, top, keys) == _effective(want['argv'], top, keys), acc


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_fixture_is_the_old_table(stem):
  """The fixture matches the old modules in git (skipped only where that commit is absent)."""
  old = _old(SHIMS[stem][0])
  assert {acc: {'layout': old.LAYOUTS[acc], 'argv': old.command_args(acc)} for acc in old.LAYOUTS} == BASELINE[stem]


OLMICRO_VALUES = dict(TOKENIZER='/t', BASE_CKPT='gs://rebecca_east5/olmicro/base/0/items', PROMPTS='/p',
                      DATA='/d/train.parquet', RLDIR='/r', NUM_BATCHES='2', MAX_TARGET='33792',
                      OUTPUT='gs://rebecca_east5/olmicro/rl', RUN_NAME='x', BUCKET='rebecca_east5')


def _resolved(entry, recipe_path, args, values):
  """The recipe as MaxText would see it: filled yaml, then the key=value overrides (as test_zero.py does)."""
  cfg = yaml.safe_load(entry.fill(recipe_path.read_text(), values))
  for arg in args:
    k, v = arg.split('=', 1)
    cfg[k] = {'true': True, 'false': False}.get(v, int(v) if v.isdigit() else float(v) if v.replace('.', '', 1).isdigit()
                                                   else v)
  cfg['pure_nnx_decoder'] = True   # rl.yml default in the fork
  return cfg


@pytest.mark.parametrize('acc', list(BASELINE['olmicro-2.7b-rl']))
def test_olmicro_entry_check_passes_with_the_new_arguments(acc):
  """OLMicro's own pre-launch check (entry.check) accepts the recipe plus the new arguments; E4B's is in test_zero.py."""
  rl = legacy.OLMICRO / 'rl'
  entry = _load(rl / 'entry.py', 'olmicro_entry')
  shim = _load(rl / 'layouts.py', _name('olm_check', acc))
  placeholders = set(re.findall(r'\$\{([A-Z_]+)\}', (rl / 'recipe.yml').read_text()))
  values = {k: OLMICRO_VALUES.get(k, f'gs://rebecca_east5/x/{k.lower()}') for k in placeholders | set(OLMICRO_VALUES)}
  entry.check(_resolved(entry, rl / 'recipe.yml', shim.command_args(acc), values), shim.LAYOUTS[acc], values)


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_staged_copy_uses_the_staged_package_and_file(stem, tmp_path):
  staged = _load(_stage(tmp_path, stem), _name('staged', stem))
  assert staged._SRC == tmp_path and staged._PATH == tmp_path / f'{stem}.json'   # pylint: disable=protected-access
  repo = _load(legacy.REPO / SHIMS[stem][0], _name('repo', stem))
  assert staged.LAYOUTS == repo.LAYOUTS
  assert all(staged.command_args(a) == repo.command_args(a) for a in repo.LAYOUTS)


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_staged_copy_without_the_package_fails_loudly(stem, tmp_path):
  layouts = _stage(tmp_path, stem, with_package=False)
  if len(tmp_path.parents) > 4 and (tmp_path.parents[4] / 'src' / 'sftrl' / 'hw').is_dir():
    pytest.skip('tmp folder happens to sit where the repo fallback finds a package')
  with pytest.raises(ImportError):
    _load(layouts, _name('nopkg', stem))


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_staged_copy_imports_under_the_system_python(stem, tmp_path):
  """rl_host.sh imports layouts with the worker's system python3, isolated from this repo."""
  layouts = _stage(tmp_path, stem)
  for py in ('/usr/bin/python3', '/usr/local/bin/python3.8'):
    if not shutil.which(py):
      continue
    code = 'import sys; sys.path.insert(0, sys.argv[1]); import layouts; print(sorted(layouts.LAYOUTS))'
    out = subprocess.run([py, '-I', '-c', code, str(layouts.parent)], cwd='/', capture_output=True, text=True)
    assert out.returncode == 0, (py, out.stderr[-500:])
    assert out.stdout.strip() == str(sorted(BASELINE[stem])), py


@pytest.mark.parametrize('stem', sorted(SHIMS))
def test_shim_refuses_another_models_file(stem, tmp_path):
  other = next(s for s in SHIMS if s != stem)
  layouts = _stage(tmp_path, stem, with_json=False)
  shutil.copy(store.DIR / f'{other}.json', tmp_path / f'{stem}.json')    # right name, wrong content
  with pytest.raises(ValueError, match='not an rl layout file for'):
    _load(layouts, _name('wrong', stem))


def _edited(tmp_path, stem, acc, **change):
  doc = json.load(open(store.DIR / f'{stem}.json'))
  doc['layouts'][acc][0].update(change)
  layouts = _stage(tmp_path, stem, with_json=False)
  (tmp_path / f'{stem}.json').write_text(json.dumps(doc))
  return layouts


def test_e4b_refuses_a_per_layout_block_size(tmp_path):
  """E4B's entry applies no vLLM engine overrides, so a block_size would be dropped: refused instead."""
  with pytest.raises(ValueError, match='cannot apply a per-layout'):
    _load(_edited(tmp_path, 'gemma4-e4b-rl', 'v5p-32', block_size=256), 'e4b_block')


def test_e4b_refuses_a_per_layout_kv_block_count(tmp_path):
  """E4B's entry check requires the recipe's 108000 KV blocks, so a different per-layout value would fail on the
  worker: refused here instead (Codex c20261205-214537)."""
  with pytest.raises(ValueError, match='cannot apply a per-layout'):
    _load(_edited(tmp_path, 'gemma4-e4b-rl', 'v6e-32', kv_blocks=110000), 'e4b_kv')


def test_olmicro_kv_override_reaches_the_arguments(tmp_path):
  """Step 3: the translator passes a per-layout KV block count where the launcher can take it (step 2 refused it)."""
  mod = _load(_edited(tmp_path, 'olmicro-2.7b-rl', 'v6e-32', kv_blocks=50000), 'olm_kv')
  assert 'vllm_num_gpu_blocks_override=50000' in mod.command_args('v6e-32')
  assert list(mod.LAYOUTS['v6e-32'])[-1] == 'kv_blocks'


def test_e4b_keeps_keys_its_builder_needs(tmp_path):
  """E4B's entry reads rollout_ep and dp_attention unconditionally, so a default value must still appear."""
  mod = _load(_edited(tmp_path, 'gemma4-e4b-rl', 'v5p-32', dp_attention=False), 'e4b_defaults')
  assert mod.LAYOUTS['v5p-32']['dp_attention'] is False and mod.LAYOUTS['v5p-32']['rollout_ep'] == 8
  assert 'enable_dp_attention=false' in mod.command_args('v5p-32')


def test_olmicro_keeps_its_multihost_argument():
  mod = _load(legacy.OLMICRO / 'rl' / 'layouts.py', 'olm_multi')
  assert 'skip_jax_distributed_system=false' in mod.command_args('v6e-32')
  assert not any(a.startswith('skip_jax_distributed_system') for a in mod.command_args('v6e-8'))


def test_driver_host_tables_unchanged():
  olm = _load(legacy.OLMICRO / 'rl/layouts.py', '_olm_hosts')
  e4b = _load(legacy.E4B / 'rl/zero/layouts.py', '_e4b_hosts')
  assert {a: l['hosts'] for a, l in olm.LAYOUTS.items()} == {'v6e-8': 1, 'v5p-8': 1, 'v6e-32': 8, 'v6e-64': 16}
  assert {a: l['hosts'] for a, l in e4b.LAYOUTS.items()} == {'v5p-32': 4, 'v5p-64': 8, 'v6e-32': 8}


@pytest.mark.parametrize('script,block', [('experiments/gemma4-e4b/openr1-sftrl/rl/zero/remote_rl.sh', None),
                                          ('experiments/olmicro/tpu-parity/tools/remote.sh', '  rl)')])
def test_staging_ships_the_package_in_hash_order(script, block):
  """The staged package matches PACKAGE, and its names follow the same order in the hash on both sides."""
  text = (legacy.REPO / script).read_text()
  if block:
    text = text.split(block)[-1].split('    ;;')[0]
  hw = re.findall(r'"\$repo/src/sftrl/hw/([a-z_]+\.py)"', re.search(r'hw=\(([^)]*)\)', text).group(1))
  assert hw == PACKAGE
  assert re.search(r'h=\$\(cat "\$\{files\[@\]\}" "\$\{pkg\[@\]\}" "\$\{hw\[@\]\}" "\$\{prompts\[@\]\}"', text)
  names = re.search(r'names="([^"]*)"', text).group(1).replace('\\\n', ' ').split()
  pkg = ['sftrl/__init__.py'] + [f'sftrl/hw/{f}' for f in PACKAGE]
  i = names.index(pkg[0])
  assert names[i:i + len(pkg)] == pkg
  assert not any(n.startswith('prompts/') for n in names[:i])            # after the files, before the prompts
