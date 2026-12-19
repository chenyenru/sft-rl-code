"""rl/driver.py: the two things that kept it from claiming. It still stops without the user's ready mark for stage 3b,
and its claims go under this run's own Jobman experiment (JOBMAN_EXPERIMENT in driver.py), never the E4B supervisor's
and never one given on the command line. No TPU, no Jobman: the E4B driver's main() or the claim helper's subprocess
is replaced, so nothing is claimed or launched.
  uv run --no-project --with pytest python -I -m pytest -q test_driver.py
Loading driver.py changes the shared rl_driver / probe_driver modules (the E4B and Vero wrappers set their accelerators,
region and launch on them). The module fixture loads it and puts every one of those settings back afterwards, so tests
collected after this file (tpu-parity/tools/test_claims.py in one pytest run) see the shared modules unchanged.
"""
import importlib.util
import json
from pathlib import Path
import signal
import sys

import pytest

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[3] / 'experiments/olmicro/tpu-parity/tools'
READY = ('VERO_RL_STAGE3B_READY', 'user-ready-mark-given')
BASE = ['stage', 'out', '--run', 'r', '--num-batches', '1', '--data', 'launch.json', '--max-target', '17664', '--cap', '100']
E4B_EXPERIMENT = json.loads((HERE.parents[3] / 'experiments/gemma4-e4b/openr1-sftrl/sft/sweep.json').read_text())['experiment']
VERO_ID = 'gemma4-26b-a4b-vero-rl-test'
SHARED = {'rl_driver': ('BUCKETS', 'RL_ACCS', 'HOSTS', 'CLAIM_PREFIX', 'remote', 'drive', 'KILL', 'kill_remote'),
          'probe_driver': ('CHIPS', 'CLAIM_EXPERIMENT', 'release', 'OUT', 'AN')}


@pytest.fixture(scope='module')
def driver():
  path, term = list(sys.path), signal.getsignal(signal.SIGTERM)
  sys.path.insert(0, str(TOOLS))
  mods = {name: importlib.import_module(name) for name in SHARED}
  saved = {(name, attr): getattr(mods[name], attr) for name, attrs in SHARED.items() for attr in attrs}
  copies = {k: (dict(v) if isinstance(v, dict) else v) for k, v in saved.items()}   # HOSTS and CHIPS are updated in place
  spec = importlib.util.spec_from_file_location('vero_rl_driver', HERE / 'driver.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  yield mod
  for (name, attr), value in saved.items():
    if isinstance(value, dict):
      value.clear()
      value.update(copies[(name, attr)])
    setattr(mods[name], attr, value)
  sys.path[:] = path
  signal.signal(signal.SIGTERM, term)   # rl_driver.main installs its own


@pytest.fixture
def launched(driver, monkeypatch):
  """argv as the E4B driver's main() would receive it; nothing below it runs."""
  seen = []
  monkeypatch.setattr(driver.e4b, 'main', lambda: seen.append(list(sys.argv[1:])) or 0)
  monkeypatch.setattr(driver.pd, 'CLAIM_EXPERIMENT', None)
  monkeypatch.setattr(driver, 'JOBMAN_EXPERIMENT', VERO_ID)
  return seen


def run(driver, monkeypatch, *extra, ready=True):
  if ready:
    monkeypatch.setenv(*READY)
  else:
    monkeypatch.delenv(READY[0], raising=False)
  monkeypatch.setattr(sys, 'argv', ['driver.py', *BASE, *extra])
  return driver.main()


def test_it_stops_without_the_ready_mark(driver, monkeypatch, launched):
  with pytest.raises(SystemExit, match='ready mark'):
    run(driver, monkeypatch, ready=False)
  monkeypatch.setenv('VERO_RL_CLAIMS_SETTLED', 'stage-3b-ready-and-own-jobman-experiment')   # the old switch opens nothing
  with pytest.raises(SystemExit, match='ready mark'):
    run(driver, monkeypatch, ready=False)
  assert not launched


def test_it_stops_until_a_jobman_experiment_is_registered(driver, monkeypatch, launched):
  assert driver.JOBMAN_EXPERIMENT == VERO_ID   # the fixture's; the file itself has none yet
  monkeypatch.setattr(driver, 'JOBMAN_EXPERIMENT', None)
  with pytest.raises(SystemExit, match='register one'):
    run(driver, monkeypatch)
  assert not launched


def test_the_file_names_no_experiment_yet():
  assert 'JOBMAN_EXPERIMENT = None\n' in (HERE / 'driver.py').read_text()


@pytest.mark.parametrize('pinned', [E4B_EXPERIMENT, 'olmicro27b-sft-full-us-central1'])
def test_a_pinned_experiment_that_is_not_a_vero_one_is_refused(driver, monkeypatch, launched, pinned):
  monkeypatch.setattr(driver, 'JOBMAN_EXPERIMENT', pinned)
  with pytest.raises(SystemExit, match='not a Vero experiment'):
    run(driver, monkeypatch)
  assert not launched


@pytest.mark.parametrize('extra', [
    ('--jobman-experiment', VERO_ID), (f'--jobman-experiment={E4B_EXPERIMENT}',), ('--jobman-exp', 'x'), ('--job', 'x'),
    ('--jobman-experiment',),
])
def test_an_experiment_on_the_command_line_is_refused(driver, monkeypatch, launched, extra):
  with pytest.raises(SystemExit, match='do not pass --jobman-experiment'):
    run(driver, monkeypatch, *extra)
  assert not launched


def test_the_pinned_experiment_reaches_the_shared_driver(driver, monkeypatch, launched):
  assert run(driver, monkeypatch) == 0
  (argv,) = launched
  assert argv == [*BASE, '--jobman-experiment', VERO_ID, '--region', 'us-east5', '--accs', 'v5p-32']


def test_the_shared_driver_files_the_claims_under_the_pinned_experiment(driver, monkeypatch, tmp_path):
  """The same argv through the real E4B main() and rl_driver.main(), stopped at the claim helper's refusal."""
  monkeypatch.setattr(driver, 'JOBMAN_EXPERIMENT', VERO_ID)
  monkeypatch.setattr(driver.pd, 'CLAIM_EXPERIMENT', None)
  monkeypatch.setattr(driver.pd, '_LOCKS', {})
  monkeypatch.setattr(driver.rl_driver, 'CLAIM_PREFIX', driver.rl_driver.CLAIM_PREFIX)
  an = tmp_path / 'an'
  an.mkdir()
  (an / 'claim_slot.py').write_text('')
  monkeypatch.setattr(driver.pd, 'AN', an)
  cmds = []
  monkeypatch.setattr(driver.pd, 'run', lambda cmd, timeout: cmds.append(cmd) or (4, '', 'not ACTIVE'))
  launch = tmp_path / 'launch.json'
  launch.write_text('{}')
  monkeypatch.setenv(*READY)
  monkeypatch.setattr(sys, 'argv', ['driver.py', str(tmp_path), str(tmp_path / 'out'), '--run', 'r', '--num-batches', '1',
                                    '--data', str(launch), '--max-target', '17664', '--cap', '100'])
  assert driver.main() == 2            # the helper refused before any claim (the experiment is not ACTIVE): stop
  (cmd,) = cmds   # claim_slot.py claim2 NONCE REGION NAME ACCS --experiment ID
  assert cmd[2] == 'claim2' and cmd[4] == 'us-east5' and cmd[6:] == ['v5p-32', '--experiment', VERO_ID]
  assert cmd[5].startswith('vero-rl-2')
