"""rl_driver.ready_candidates / wait_for_slot: the no-slot wait wakes early on a newly READY slot (user 2026-12-09).

  cd experiments/olmicro/tpu-parity/tools && python3 -I -m pytest -q test_wake.py
"""
import json
import pathlib
import sqlite3
import sys
import time

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe_driver as pd  # noqa: E402
import rl_driver  # noqa: E402

P = 'vision-mix'
QUEUES = {'qa': ('us-east5-a', 'v6e-32'), 'qb': ('us-east5-b', 'v6e-32'), 'qc': ('us-central1-b', 'v6e-32'),
          'q8': ('us-east5-b', 'v6e-8'), 'qp': ('us-east5-a', 'v5p-64')}
A, B = (P, 'us-east5-a'), (P, 'us-east5-b')


@pytest.fixture
def state(tmp_path, monkeypatch):
  monkeypatch.setenv('JOBMAN_STATE_DIR', str(tmp_path))
  con = sqlite3.connect(tmp_path / 'jobman.db')
  con.execute('CREATE TABLE queues (name TEXT PRIMARY KEY, config_json TEXT NOT NULL)')
  con.execute('CREATE TABLE resources (id TEXT PRIMARY KEY, queue_name TEXT, tpu_name TEXT)')
  for q, (zone, acc) in QUEUES.items():
    con.execute('INSERT INTO queues VALUES (?, ?)',
                (q, json.dumps({'tpu': {'project': P, 'zone': zone, 'accelerator': acc}})))
    con.execute('INSERT INTO resources VALUES (?, ?, ?)', (f'{q}:0', q, f'node-{q}'))
  con.commit()
  con.close()
  (tmp_path / 'zone-listings').mkdir()

  def listing(zone, vm=None, age=0, error=None):
    d = dict(observed_at=time.time() - age, **({'error': error} if error else {'vm': vm, 'qr': {}}))
    (tmp_path / 'zone-listings' / f'{P}_{zone}.json').write_text(json.dumps(d))
  return listing


def test_region_accelerator_zone_and_state_filter(state):
  # node-qc READY in an east5 listing must not count: a name counts only in its own queue's zone listing
  state('us-east5-a', {'node-qa': 'READY', 'node-qp': 'CREATING', 'someone-else': 'READY', 'node-qc': 'READY'})
  state('us-east5-b', {'node-qb': 'READY', 'node-q8': 'READY'})
  state('us-central1-b', {'node-qc': 'READY'})
  assert rl_driver.ready_candidates('us-east5', 'v6e-32,v5p-64,v5p-32') == {A: {'node-qa'}, B: {'node-qb'}}
  assert rl_driver.ready_candidates('us-central1', 'v6e-32') == {(P, 'us-central1-b'): {'node-qc'}}
  assert rl_driver.ready_candidates('us-central', 'v6e-32') == {}   # 'us-central' is not 'us-central1'


@pytest.mark.parametrize('kw', [dict(vm={'node-qa': 'READY'}, age=rl_driver.LISTING_MAX_AGE_S + 10),
                                dict(error='gcloud list failed')])
def test_stale_or_error_listing_is_unknown_not_empty(state, kw):
  state('us-east5-a', **kw)
  state('us-east5-b', {'node-qb': 'READY'})
  assert rl_driver.ready_candidates('us-east5', 'v6e-32') == {B: {'node-qb'}}   # zone a absent, not empty


def test_unreadable_db_is_none(tmp_path, monkeypatch):
  monkeypatch.setenv('JOBMAN_STATE_DIR', str(tmp_path / 'missing'))
  assert rl_driver.ready_candidates('us-east5', 'v6e-32') is None


def test_state_dir_rules(tmp_path, monkeypatch):
  monkeypatch.delenv('JOBMAN_STATE_DIR', raising=False)
  monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path))
  assert rl_driver.jobman_state_dir() == (tmp_path / 'jobman').resolve()


class Clock:
  def __init__(self):
    self.t = 1000.0

  def now(self):
    return self.t

  def sleep(self, s):
    self.t += s


def run_wait(monkeypatch, reads, seen):
  clock, logs = Clock(), []
  monkeypatch.setattr(pd, 'OUT', None)   # no OUT_DIR, so no retire request ends the wait
  it = iter(reads)
  monkeypatch.setattr(rl_driver.time, 'monotonic', clock.now)
  monkeypatch.setattr(rl_driver.time, 'sleep', clock.sleep)
  monkeypatch.setattr(rl_driver, 'ready_candidates', lambda region, accs: next(it, None))
  monkeypatch.setattr(pd, 'log', logs.append)
  t0 = clock.t
  woke = rl_driver.wait_for_slot('us-east5', 'v6e-32', seen, t0)
  return woke, clock.t - t0, logs


W = rl_driver.WAKE_CHECK_S


def test_wakes_on_newly_ready_after_min_gap(monkeypatch):
  # new at the first check (30 s) but the early retry waits for MIN_EARLY_RETRY_S (90 s)
  woke, waited, logs = run_wait(monkeypatch, [{A: {'busy', 'new'}}] * 10, {A: {'busy'}})
  assert woke and waited == 3 * W and 'new' in logs[0]


def test_busy_ready_slot_never_wakes(monkeypatch):
  woke, waited, logs = run_wait(monkeypatch, [{A: {'busy'}}] * 100, {A: {'busy'}})
  assert not woke and waited == pd.NO_SLOT_SLEEP_S and logs == []


def test_listing_outage_does_not_wake(monkeypatch):
  # zone a unknown for two reads (error file), then back with the same READY slot: no wake
  woke, waited, _ = run_wait(monkeypatch, [{A: {'busy'}}, {}, {}, {A: {'busy'}}] + [{A: {'busy'}}] * 20, {A: {'busy'}})
  assert not woke and waited == pd.NO_SLOT_SLEEP_S


def test_zone_unknown_at_attempt_takes_first_read_as_baseline(monkeypatch):
  woke, waited, _ = run_wait(monkeypatch, [{A: {'busy'}}, {A: {'busy'}}, {A: {'busy', 'new'}}] + [None] * 20, {})
  assert woke and waited == 3 * W


def test_unreadable_reads_fall_back_to_full_wait(monkeypatch):
  woke, waited, _ = run_wait(monkeypatch, [None] * 100, None)
  assert not woke and waited == pd.NO_SLOT_SLEEP_S


def test_slot_gone_then_back_wakes(monkeypatch):
  # READY (busy) at the attempt, lost, READY again under the same name (a flex slot): wakes
  woke, waited, _ = run_wait(monkeypatch, [{A: {'a'}}, {A: set()}, {A: {'a'}}] + [{A: {'a'}}] * 20, {A: {'a'}})
  assert woke and waited == 3 * W


def test_new_slot_that_vanishes_before_the_gap_does_not_wake(monkeypatch):
  woke, waited, _ = run_wait(monkeypatch, [{A: {'x'}}, {A: set()}] + [{A: set()}] * 20, {A: set()})
  assert not woke and waited == pd.NO_SLOT_SLEEP_S


def test_pending_kept_while_zone_unknown(monkeypatch):
  woke, waited, _ = run_wait(monkeypatch, [{A: {'x'}}, {}, {}] + [None] * 20, {A: set()})
  assert woke and waited == 3 * W


def test_log_failure_does_not_stop(monkeypatch):
  def bad_log(msg):
    raise OSError('disk full')
  clock = Clock()
  monkeypatch.setattr(rl_driver.time, 'monotonic', clock.now)
  monkeypatch.setattr(rl_driver.time, 'sleep', clock.sleep)
  monkeypatch.setattr(rl_driver, 'ready_candidates', lambda region, accs: {A: {'new'}})
  monkeypatch.setattr(pd, 'log', bad_log)
  monkeypatch.setattr(pd, 'OUT', None)
  assert rl_driver.wait_for_slot('us-east5', 'v6e-32', {A: set()}, clock.t) is True
