"""rl_driver.py --yield-to (user 2026-12-12 'prioritize B=20K from SFT over Math full 60K and Math B=20K'): a driver
claims nothing while the priority run's driver is alive and holds no claim; it claims as before once that run holds a
claim, stops, or has an unreadable state. No TPU, no Jobman: claim_one and /proc are stubbed.
  python3 -I -m pytest -q test_rl_yield.py
"""
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position

HAVE_CLAIM_SLOT = (pd.AN / 'claim_slot.py').exists()


@pytest.fixture(autouse=True)
def _restore_claim_prefix(monkeypatch):
  monkeypatch.setattr(rl_driver, 'CLAIM_PREFIX', rl_driver.CLAIM_PREFIX)
  monkeypatch.setattr(pd, 'OUT', pd.OUT)   # main() sets the global OUT_DIR; a RETIRE left there stops later waits


def _other(tmp_path, state):
  d = tmp_path / 'prio'
  d.mkdir(exist_ok=True)
  if state is not None:
    (d / 'state.json').write_text(state if isinstance(state, str) else json.dumps(state))
  return d


@pytest.mark.parametrize('state,drivers,want', [
    ({'chip_hours': 0, 'claims': 0, 'open': None}, [4242], True),         # alive and waiting: yield
    ({'chip_hours': 0, 'claims': 0, 'open': None}, [], False),            # no live driver: never block
    ({'chip_hours': 1, 'claims': 1, 'open': {'name': 'c'}}, [4242], False),   # holds a claim: claim the next slice
    (None, [4242], False),                                                # no state file
    ('{not json', [4242], False),                                         # unreadable state
    ('[]', [4242], False),                                                # not a state dict
])
def test_yields_to(monkeypatch, tmp_path, state, drivers, want):
  d = _other(tmp_path, state)
  monkeypatch.setattr(pd, 'other_drivers', lambda out: drivers)
  assert rl_driver.yields_to(d) is want


def test_yields_to_never_takes_the_other_lock(monkeypatch, tmp_path):
  d = _other(tmp_path, {'open': None})
  monkeypatch.setattr(pd, 'other_drivers', lambda out: [1])
  monkeypatch.setattr(rl_driver.pd.fcntl, 'flock', lambda *a: pytest.fail('must not lock'))
  assert rl_driver.yields_to(d) is True


def _argv(monkeypatch, tmp_path, yield_to):
  data = tmp_path / 'p.parquet'
  data.write_bytes(b'')
  monkeypatch.setattr(sys, 'argv', ['rl_driver.py', str(tmp_path), str(tmp_path / 'out'), '--run', 'olmicro27b-rlzero-x',
                                    '--num-batches', '1', '--data', str(data), '--accs', 'v6e-32', '--cap', 'inf',
                                    '--yield-to', str(yield_to)])


@pytest.mark.parametrize('which', ['missing', 'self'])
def test_bad_yield_to_refused(monkeypatch, tmp_path, which):
  target = tmp_path / 'nope' if which == 'missing' else tmp_path / 'out'
  if which == 'self':
    target.mkdir()
  _argv(monkeypatch, tmp_path, target)
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
def test_waits_while_the_priority_run_waits_then_claims(monkeypatch, tmp_path):
  d = _other(tmp_path, {'open': None})
  _argv(monkeypatch, tmp_path, d)
  answers = iter([True, True, False])
  monkeypatch.setattr(rl_driver, 'yields_to', lambda other: next(answers))
  monkeypatch.setattr(rl_driver, 'ready_candidates', lambda region, accs: {})
  sleeps, claims, logs = [], [], []
  monkeypatch.setattr(rl_driver.time, 'sleep', sleeps.append)
  monkeypatch.setattr(pd, 'log', logs.append)

  def claim_one(name, region, accs):
    claims.append(name)
    raise RuntimeError('stop here')
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  assert rl_driver.main() == 3
  assert sleeps == [rl_driver.YIELD_POLL_S] * 2 and len(claims) == 1
  assert sum(l.startswith('yield: ') for l in logs) == 1 and sum(l.startswith('yield over') for l in logs) == 1


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
def test_without_yield_to_nothing_changes(monkeypatch, tmp_path):
  _argv(monkeypatch, tmp_path, tmp_path)
  monkeypatch.setattr(sys, 'argv', sys.argv[:-2])   # drop --yield-to
  monkeypatch.setattr(rl_driver, 'yields_to', lambda other: pytest.fail('must not check'))
  monkeypatch.setattr(pd, 'claim_one', lambda *a: (_ for _ in ()).throw(RuntimeError('stop here')))
  assert rl_driver.main() == 3


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
def test_retire_file_stops_before_a_claim(monkeypatch, tmp_path):
  """OUT_DIR/RETIRE (mh_auto_eval --move-after-h): the driver stops at the top of a claim attempt, holding no claim,
  with exit 7 and a 'STOP retire' line; no claim is attempted."""
  _argv(monkeypatch, tmp_path, tmp_path)
  monkeypatch.setattr(sys, 'argv', sys.argv[:-2])
  (tmp_path / 'out').mkdir()
  (tmp_path / 'out' / rl_driver.RETIRE).write_text('1797170000 test\n')
  logs = []
  monkeypatch.setattr(pd, 'log', logs.append)
  monkeypatch.setattr(rl_driver, 'ready_candidates', lambda region, accs: {})
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  assert rl_driver.main() == rl_driver.RETIRED
  assert logs[-1].startswith('STOP retire: 1797170000 ')


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
def test_retire_ends_the_wait_between_attempts(monkeypatch, tmp_path):
  _argv(monkeypatch, tmp_path, tmp_path)
  monkeypatch.setattr(sys, 'argv', sys.argv[:-2])
  logs, claims = [], []
  monkeypatch.setattr(pd, 'log', logs.append)
  monkeypatch.setattr(rl_driver, 'ready_candidates', lambda region, accs: {})
  monkeypatch.setattr(rl_driver.time, 'sleep', lambda s: None)

  def claim_one(name, region, accs):   # no slot; the retire request arrives while the driver waits for one
    claims.append(name)
    (tmp_path / 'out' / rl_driver.RETIRE).write_text('1797170000 test\n')
    return None
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  assert rl_driver.main() == rl_driver.RETIRED and len(claims) == 1



def test_empty_retire_file_is_no_request(monkeypatch, tmp_path):
  """A file caught mid-write (or emptied) is not a request: the driver goes on to claim."""
  monkeypatch.setattr(pd, 'OUT', tmp_path)
  (tmp_path / rl_driver.RETIRE).write_text('')
  assert rl_driver.retire_token() is None and not rl_driver.retire_requested()
  (tmp_path / rl_driver.RETIRE).write_text('42 x')
  assert rl_driver.retire_token() == '42'
