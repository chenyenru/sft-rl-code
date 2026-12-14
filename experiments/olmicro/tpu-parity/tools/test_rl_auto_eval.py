"""rl_auto_eval.py (user 2026-12-13 'Every 50 steps + final'): which RL checkpoints get an eval, with which protocol and
prefix, and how the ledger moves (launch, running, done, retry, failed, per-region limit). No TPU, no SSH, no bucket:
the pin listing, driver liveness and launches are stubbed.
  python3 -I -m pytest -q test_rl_auto_eval.py
"""
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rl_auto_eval as ra  # noqa: E402  pylint: disable=wrong-import-position

GS = 'gs:' + '//'
B20K = ra.RUNS['b20k-e5'][0]
SCI = ra.RUNS['sftinit-science-c1'][0]


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
  monkeypatch.setattr(ra, 'ROOT', tmp_path / 'autoeval')
  monkeypatch.setattr(ra, 'AN', tmp_path)
  launched, running = [], set()
  monkeypatch.setattr(ra, 'launch', lambda key, step, ckpt, dry=False, **kw: launched.append((key, step, ckpt)) or 1234)
  monkeypatch.setattr(ra, 'protocol', lambda task: ('aaaaaaaaaaaa', '') if task == 'math' else ('bbbbbbbbbbbb', '/sci'))
  monkeypatch.setattr(ra, 'is_running', lambda key, step: (key, step) in running)
  monkeypatch.setattr(ra, 'SNAPSHOT', tmp_path / 'no-snapshot.json')   # no spare slices unless a test says so
  return tmp_path, launched, running


def test_parse_pins_both_forms():
  text = (f'{GS}rebecca_east5/olmicro-label-budget/rl-eval-pins/{B20K}/140/PINNED\n'
          f'{SCI}:10 junk {GS}x/y:5 bad:abc')
  assert ra.parse_pins(text) == {(B20K, 140), (SCI, 10)}


def test_targets_every_50_and_final(sandbox):
  tmp, _, _ = sandbox
  pins = {'us-east5': {(B20K, 140), (B20K, 150), (B20K, 200), (B20K, 210)}, 'us-central1': set()}
  t = ra.targets(pins)
  assert [(k, s) for k, s, _ in t] == [('b20k-e5', 150), ('b20k-e5', 200)]   # not 140/210
  assert t[0][2] == f'{GS}rebecca_east5/olmicro-label-budget/rl-eval-pins/{B20K}/150/model_params'
  (tmp / 'olmicro-rlzero-b20k-east5').mkdir()
  (tmp / 'olmicro-rlzero-b20k-east5' / 'driver.log').write_text('x rl DONE: RL_FAIL something\n')
  assert len(ra.targets(pins)) == 2   # 'rl DONE' alone is not a validated finish
  (tmp / 'olmicro-rlzero-b20k-east5' / 'driver.log').write_text(f'x rl DONE: RL_DONE run={B20K} 1 config-ok\n')
  t = ra.targets(pins)
  assert t[-1] == ('b20k-e5', 400, f'{GS}rebecca_east5/olmicro-label-budget/rl/{B20K}/checkpoints/actor/400/model_params')
  pins['us-east5'].add((B20K, 400))   # a pinned final step: one target, from the pin
  t = [x for x in ra.targets(pins) if x[1] == 400]
  assert len(t) == 1 and '/rl-eval-pins/' in t[0][2]


def test_protocols_by_task():
  if not (ra.SCIENCE_DATA / 'protocol.json').exists():
    pytest.skip('science protocol (git-ignored run artifact) not here')
  m_sha, m_data = ra.protocol('math')
  s_sha, s_data = ra.protocol('science-full')
  assert m_data == '' and s_data.endswith('science-data') and m_sha != s_sha and len(m_sha) == 12


def test_poll_launches_respects_region_limit_and_order(sandbox):
  _, launched, running = sandbox
  pins = {'us-east5': {(B20K, 50), (B20K, 100), (B20K, 150)}, 'us-central1': {(SCI, 50)}}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])
  assert sorted((k, s) for k, s, _ in launched) == [('b20k-e5', 50), ('b20k-e5', 100), ('sftinit-science-c1', 50)]
  assert [s for k, s, _ in launched if k == 'b20k-e5'] == [50, 100]   # oldest steps first within a region
  assert ledger['rl-b20k-e5-s150']['status'] == 'pending' and ledger['rl-b20k-e5-s50']['launches'] == 1


def test_done_retry_and_failed(sandbox, monkeypatch):
  _, launched, running = sandbox
  pins = {'us-east5': {(B20K, 50)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])
  assert ledger['rl-b20k-e5-s50']['status'] == 'running'
  for n in range(2, ra.MAX_LAUNCHES + 1):   # the driver exits without EVAL_DONE: relaunched
    ra.poll_once(ledger, pins_fn=lambda r: pins[r])
    assert ledger['rl-b20k-e5-s50']['launches'] == n
  ra.poll_once(ledger, pins_fn=lambda r: pins[r])
  assert ledger['rl-b20k-e5-s50']['status'] == 'failed' and len(launched) == ra.MAX_LAUNCHES
  # a done label is never relaunched
  o = ra.out_dir('b20k-e5', 100)
  o.mkdir(parents=True)
  (o / 'result.txt').write_text('EVAL_DONE label=rl-b20k-e5-s100 {}\n')
  pins['us-east5'].add((B20K, 100))
  n = len(launched)
  ra.poll_once(ledger, pins_fn=lambda r: pins[r])
  assert ledger['rl-b20k-e5-s100']['status'] == 'done' and len(launched) == n


def test_running_driver_is_not_relaunched(sandbox):
  _, launched, running = sandbox
  pins = {'us-east5': {(B20K, 50)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])
  running.add(('b20k-e5', 50))
  ra.poll_once(ledger, pins_fn=lambda r: pins[r])
  assert len(launched) == 1 and ledger['rl-b20k-e5-s50']['status'] == 'running'


def test_no_listing_launches_nothing_new(sandbox):
  _, launched, _ = sandbox
  ledger = ra.poll_once({}, pins_fn=lambda r: None)
  assert ledger == {} and launched == []


def test_live_host_from_open_claim(sandbox, monkeypatch):
  tmp, _, _ = sandbox
  monkeypatch.setattr(ra.pd, 'other_drivers', lambda out: [1] if str(out).endswith('olmicro-rlzero-b20k-east5') else [])
  d = tmp / 'olmicro-rlzero-b20k-east5'
  d.mkdir()
  (d / 'state.json').write_text(json.dumps({'open': {'name': 'olmicro-rl-x'}}))
  (tmp / 'claim-olmicro-rl-x.json').write_text(json.dumps({'tpu': 't1', 'zone': 'us-east5-a'}))
  assert ra.live_host('us-east5') == ('t1', 'us-east5-a') and ra.live_host('us-central1') is None


def test_result_of_another_label_is_not_done(sandbox):
  _, launched, _ = sandbox
  o = ra.out_dir('b20k-e5', 50)
  o.mkdir(parents=True)
  (o / 'result.txt').write_text('EVAL_DONE label=rl-b20k-e5-s500 {}\n')
  ledger = ra.poll_once({}, pins_fn=lambda r: {(B20K, 50)} if r == 'us-east5' else set())
  assert ledger['rl-b20k-e5-s50']['status'] == 'running' and len(launched) == 1


def test_live_driver_with_result_stays_running(sandbox):
  _, launched, running = sandbox
  o = ra.out_dir('b20k-e5', 50)
  o.mkdir(parents=True)
  (o / 'result.txt').write_text('EVAL_DONE label=rl-b20k-e5-s50 {}\n')
  running.add(('b20k-e5', 50))
  ledger = ra.poll_once({}, pins_fn=lambda r: {(B20K, 50)} if r == 'us-east5' else set())
  assert ledger['rl-b20k-e5-s50']['status'] == 'running' and launched == []   # releasing its claim still


def test_exit_with_open_claim_is_stuck_and_counts(sandbox):
  _, launched, running = sandbox
  pins = {'us-east5': {(B20K, 50), (B20K, 100), (B20K, 150)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])   # launches 50 and 100
  o = ra.out_dir('b20k-e5', 50)
  o.mkdir(parents=True, exist_ok=True)
  (o / 'state.json').write_text(json.dumps({'open': {'name': 'x'}}))
  running.add(('b20k-e5', 100))
  ra.poll_once(ledger, pins_fn=lambda r: pins[r])
  assert ledger['rl-b20k-e5-s50']['status'] == 'stuck' and ledger['rl-b20k-e5-s150']['status'] == 'pending'
  assert len(launched) == 2   # stuck + running fill the region limit


def test_protocol_and_prefix_bound_at_first_launch(sandbox, monkeypatch):
  _, launched, _ = sandbox
  seen = []
  monkeypatch.setattr(ra, 'launch', lambda key, step, ckpt, dry=False, sha=None, data=None, prefix=None:
                      seen.append((sha, prefix)) or 1)
  pins = {'us-east5': {(B20K, 50)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])
  monkeypatch.setattr(ra, 'protocol', lambda task: ('cccccccccccc', ''))   # the protocol file changed
  ra.poll_once(ledger, pins_fn=lambda r: pins[r])   # driver exited: retry
  assert seen[0] == seen[1] and seen[0][0] == 'aaaaaaaaaaaa'


def test_ledger_saved_before_and_after_each_launch(sandbox):
  saves = []
  ra.poll_once({}, pins_fn=lambda r: {(B20K, 50)} if r == 'us-east5' else set(), save=lambda l: saves.append(json.loads(json.dumps(l))))
  assert len(saves) >= 2 and saves[0]['rl-b20k-e5-s50']['launches'] == 1


def test_list_pins_tries_the_next_host_and_rejects_errors(monkeypatch):
  monkeypatch.setattr(ra, 'live_hosts', lambda region: [('a', 'us-east5-a'), ('b', 'us-east5-b'), ('c', 'us-east5-a')])
  calls = []

  class R:
    def __init__(self, rc, out):
      self.returncode, self.stdout = rc, out

  def fake(cmd, **k):
    calls.append(cmd[5])
    return {'a': R(255, ''), 'b': R(0, 'PINS_ERR\n'), 'c': R(0, f'noise\nPINS {B20K}:50 {SCI}:10\n')}[cmd[5]]
  assert ra.list_pins('us-east5', run_cmd=fake) == {(B20K, 50), (SCI, 10)} and calls == ['a', 'b', 'c']
  monkeypatch.setattr(ra, 'live_hosts', lambda region: [])
  assert ra.list_pins('us-east5', run_cmd=fake) is None


def test_dead_driver_or_wrong_region_receipt_is_not_a_host(sandbox, monkeypatch):
  tmp, _, _ = sandbox
  d = tmp / 'olmicro-rlzero-b20k-east5'
  d.mkdir()
  (d / 'state.json').write_text(json.dumps({'open': {'name': 'olmicro-rl-x'}}))
  (tmp / 'claim-olmicro-rl-x.json').write_text(json.dumps({'tpu': 't1', 'zone': 'us-central1-b'}))
  monkeypatch.setattr(ra.pd, 'other_drivers', lambda out: [1])
  assert ra.live_hosts('us-east5') == []   # receipt in another region
  (tmp / 'claim-olmicro-rl-x.json').write_text(json.dumps({'tpu': 't1', 'zone': 'us-east5-a'}))
  monkeypatch.setattr(ra.pd, 'other_drivers', lambda out: [])
  assert ra.live_hosts('us-east5') == []   # no live driver


def test_reconcile_runs_without_a_listing(sandbox):
  _, launched, running = sandbox
  pins = {'us-east5': {(B20K, 50)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])   # launched
  ra.poll_once(ledger, pins_fn=lambda r: None)   # listing lost; its driver exited: still reconciled and relaunched
  assert ledger['rl-b20k-e5-s50']['launches'] == 2


def test_done_with_open_claim_is_stuck_not_done(sandbox):
  _, launched, _ = sandbox
  pins = {'us-east5': {(B20K, 50)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])
  o = ra.out_dir('b20k-e5', 50)
  o.mkdir(parents=True, exist_ok=True)
  (o / 'result.txt').write_text('EVAL_DONE label=rl-b20k-e5-s50 {}\n')
  (o / 'state.json').write_text(json.dumps({'open': {'name': 'x'}}))
  ra.poll_once(ledger, pins_fn=lambda r: pins[r])
  assert ledger['rl-b20k-e5-s50']['status'] == 'stuck'


def test_unclear_claim_stop_is_stuck(sandbox):
  _, launched, _ = sandbox
  pins = {'us-east5': {(B20K, 50)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])
  o = ra.out_dir('b20k-e5', 50)
  o.mkdir(parents=True, exist_ok=True)
  (o / 'driver.log').write_text('2026 STOP claim outcome unknown; check Jobman for a claim named x\n')
  ra.poll_once(ledger, pins_fn=lambda r: pins[r])
  assert ledger['rl-b20k-e5-s50']['status'] == 'stuck' and len(launched) == 1


def test_launch_error_takes_its_slot(sandbox, monkeypatch):
  def boom(*a, **k):
    raise OSError('spawn failed')
  monkeypatch.setattr(ra, 'launch', boom)
  pins = {'us-east5': {(B20K, 50), (B20K, 100), (B20K, 150)}, 'us-central1': set()}
  ledger = ra.poll_once({}, pins_fn=lambda r: pins[r])
  tried = [l for l, e in ledger.items() if e['launches']]
  assert len(tried) == ra.MAX_RUNNING   # no burst past the region limit


def test_queued_final_switches_to_its_pin(sandbox):
  tmp, launched, running = sandbox
  d = tmp / 'olmicro-rlzero-b20k-east5'
  d.mkdir()
  (d / 'driver.log').write_text(f'x rl DONE: RL_DONE run={B20K} 1 config-ok\n')
  running.update({('b20k-e5', 50), ('b20k-e5', 100)})   # the region is full: the final waits
  ledger = {'rl-b20k-e5-s50': dict(key='b20k-e5', step=50, ckpt='c', launches=1, status='running'),
            'rl-b20k-e5-s100': dict(key='b20k-e5', step=100, ckpt='c', launches=1, status='running')}
  ra.poll_once(ledger, pins_fn=lambda r: None)
  assert '/checkpoints/actor/400/' in ledger['rl-b20k-e5-s400']['ckpt']
  ra.poll_once(ledger, pins_fn=lambda r: {(B20K, 400)} if r == 'us-east5' else set())
  assert '/rl-eval-pins/' in ledger['rl-b20k-e5-s400']['ckpt']



# ---- fill mode (user 2026-12-13: spare slots after training run evals) ----

def test_targets_fill_is_every_10_not_50(sandbox):
  run = ra.RUNS['b20k-e5'][0]
  pins = {'us-east5': {(run, 0), (run, 10), (run, 20), (run, 50), (run, 60), (run, 65)}}
  assert sorted(s for k, s, _ in ra.targets(pins, fill=True) if k == 'b20k-e5') == [10, 20, 60]
  assert sorted(s for k, s, _ in ra.targets(pins) if k == 'b20k-e5') == [50]


def test_fill_launches_only_onto_spare_in_order(sandbox, monkeypatch):
  _, launched, running = sandbox
  run = ra.RUNS['b20k-e5'][0]
  waits = []
  monkeypatch.setattr(ra, 'launch', lambda key, step, ckpt, dry=False, **kw: launched.append((key, step)) or
                      waits.append(kw.get('max_wait_h')) or 99)
  pins = {(run, s) for s in (10, 20, 30, 40, 50)}
  monkeypatch.setattr(ra, 'FILL_PER_POLL', 3)
  led = {}
  ra.poll_once(led, pins_fn=lambda r: pins if r == 'us-east5' else set(), spare_fn=lambda r, acc='v6e-32': 0)
  assert launched == [('b20k-e5', 50)]                    # the regular label only
  running.add(('b20k-e5', 50))
  assert all(led[f'rl-b20k-e5-s{s}']['fill'] and led[f'rl-b20k-e5-s{s}']['status'] == 'pending' for s in (10, 20, 30, 40))
  launched.clear()
  ra.poll_once(led, pins_fn=lambda r: pins if r == 'us-east5' else set(), spare_fn=lambda r, acc='v6e-32': 3 if r == 'us-east5' and acc == 'v6e-32' else 0)
  assert launched == [('b20k-e5', 20), ('b20k-e5', 40), ('b20k-e5', 10)]   # multiples of 20 first, oldest first
  assert waits[-3:] == [ra.FILL_WAIT_H] * 3 and waits[0] is None
  running.update(launched)
  launched.clear()
  monkeypatch.setattr(ra, 'FILL_MAX', 3)                  # 3 fill drivers live: no room whatever the spare count
  ra.poll_once(led, pins_fn=lambda r: pins if r == 'us-east5' else set(), spare_fn=lambda r, acc='v6e-32': 9)
  assert launched == []


def test_fill_gave_up_goes_back_to_pending_uncounted(sandbox):
  tmp, launched, running = sandbox
  e = dict(key='b20k-e5', step=10, ckpt='c', launches=1, status='running', fill=True)
  o = ra.out_dir('b20k-e5', 10)
  o.mkdir(parents=True)
  (o / 'driver.log').write_text('2026-12-13T00:00:00Z start\n2026-12-13T00:30:00Z STOP waited 0.5 h\n')
  ra.reconcile(e, 'rl-b20k-e5-s10')
  assert e['status'] == 'pending' and e['launches'] == 0
  e2 = dict(e, launches=1, status='running', fill=False)   # a regular label: a plain retry
  ra.reconcile(e2, 'rl-b20k-e5-s10')
  assert e2['status'] == 'retry' and e2['launches'] == 1


def test_spare_from_snapshot(tmp_path, monkeypatch):
  snap = tmp_path / 's.json'
  rows = [dict(r, health='HEALTHY') for r in [dict(zone='us-central1-b', accelerator='v6e-32', use='idle')] * 4 + [
      dict(zone='us-central1-b', accelerator='v6e-32', use='busy'), dict(zone='us-central1-b', accelerator='v6e-64', use='idle'),
      dict(zone='us-east5-b', accelerator='v6e-32', use='idle')]]
  import time as _t
  listed = _t.time()
  snap.write_text(json.dumps(dict(fleet=dict(rows=rows, errors={}, listed_at=listed), errors={})))
  now = snap.stat().st_mtime + 60
  assert ra.spare('us-central1', snap, now, waiting=lambda r, a: 0) == 4 - ra.FILL_RESERVE
  assert ra.spare('us-central1', snap, now, waiting=lambda r, a: 1) == 0   # a waiter goes first: no fill
  assert ra.spare('us-central1', snap, now, waiting=lambda r, a: 9) == 0
  assert ra.spare('us-east5', snap, now, waiting=lambda r, a: 0) == 0      # 1 idle, less the reserve
  assert ra.spare('us-central1', snap, now + ra.SNAPSHOT_MAX_AGE_S, waiting=lambda r, a: 0) == 0   # stale
  snap.write_text(json.dumps(dict(fleet=dict(rows=rows, errors={'us-central1-b': 'boom'}, listed_at=listed))))
  assert ra.spare('us-central1', snap, snap.stat().st_mtime, waiting=lambda r, a: 0) == 0   # listing failed there
  snap.write_text(json.dumps(dict(fleet=dict(rows=rows, errors={}, listed_at=listed), errors={'board': 'x'})))
  assert ra.spare('us-central1', snap, snap.stat().st_mtime, waiting=lambda r, a: 0) == 0   # board fell back
  snap.write_text(json.dumps(dict(fleet=dict(rows=rows, errors={}, listed_at=listed - 3600), errors={})))
  assert ra.spare('us-central1', snap, snap.stat().st_mtime, waiting=lambda r, a: 0) == 0   # old listing, fresh file
  owned = [dict(r, owner='other-exp') for r in rows[:2]] + [dict(r, health='UNHEALTHY_MAINTENANCE') for r in rows[2:3]] + rows[3:]
  snap.write_text(json.dumps(dict(fleet=dict(rows=owned, errors={}, listed_at=listed), errors={})))
  owned.append(dict(rows[3], health=None))
  # only one row is eligible (owned, unhealthy and unknown-health rows are not), less the reserve
  assert ra.spare('us-central1', snap, snap.stat().st_mtime, waiting=lambda r, a: 0) == max(0, 1 - ra.FILL_RESERVE)
  assert ra.spare('us-central1', tmp_path / 'missing.json', now, waiting=lambda r, a: 0) == 0


def test_waiting_for_counts_live_unclaimed_drivers_and_supervisors(tmp_path):
  import subprocess, sys as _sys, time as _time
  script = tmp_path / 'rl_driver.py'
  script.write_text('import time\ntime.sleep(60)\n')
  wait_out, held_out = tmp_path / 'w', tmp_path / 'h'
  wait_out.mkdir(); held_out.mkdir()
  (wait_out / 'state.json').write_text(json.dumps(dict(open=None)))
  (held_out / 'state.json').write_text(json.dumps(dict(open=dict(name='c'))))
  procs = [subprocess.Popen([_sys.executable, str(script), 'S', str(o), '--region', 'us-central1', '--accs', 'v6e-32,v6e-64'])
           for o in (wait_out, held_out)]
  try:
    _time.sleep(0.3)
    pids = [str(p.pid) for p in procs]
    assert ra.driver_waits(pids[0]) == ('us-central1', {'v6e-32', 'v6e-64'})
    assert ra.driver_waits(pids[1]) is None
    sup = tmp_path / 'x-us-central1' / 'supervisor-status.json'
    sup.parent.mkdir()
    sup.write_text(json.dumps(dict(phase='PENDING_CAPACITY')))
    assert ra.waiting_for('us-central1', 'v6e-32', pids=pids, status_files=[sup]) == 2
    sup.write_text(json.dumps(dict(phase='PENDING_CAPACITY', pool='holding 0 slot(s); not asking for more')))
    assert ra.waiting_for('us-central1', 'v6e-32', pids=pids, status_files=[sup]) == 1
    assert ra.waiting_for('us-east5', 'v6e-32', pids=pids, status_files=[]) == 0
    assert ra.waiting_for('us-central1', 'v6e-8', pids=pids, status_files=[]) == 0
  finally:
    for p in procs:
      p.kill()



def test_fill_never_takes_a_regular_slot(sandbox):
  _, launched, running = sandbox
  run = ra.RUNS['b20k-e5'][0]
  led = {f'rl-b20k-e5-s{s}': dict(key='b20k-e5', step=s, ckpt='c', launches=1, status='stuck', fill=True) for s in (10, 20)}
  for s in (10, 20):
    o = ra.out_dir('b20k-e5', s)
    o.mkdir(parents=True)
    (o / 'state.json').write_text(json.dumps(dict(open=dict(name='x'))))
  ra.poll_once(led, pins_fn=lambda r: {(run, 50)} if r == 'us-east5' else set(), spare_fn=lambda r, acc='v6e-32': 0)
  assert ('b20k-e5', 50, ra.targets({'us-east5': {(run, 50)}})[0][2]) in launched


def test_an_old_stop_does_not_refund_a_new_launch(sandbox):
  e = dict(key='b20k-e5', step=10, ckpt='c', launches=2, status='running', fill=True)
  o = ra.out_dir('b20k-e5', 10)
  o.mkdir(parents=True)
  (o / 'driver.log').write_text('2026-12-13T00:30:00Z STOP waited 0.5 h\n')
  e['log_off'] = ra.log_size('b20k-e5', 10)   # the new launch wrote nothing after it
  ra.reconcile(e, 'rl-b20k-e5-s10')
  assert e['status'] == 'retry' and e['launches'] == 2
  e2 = dict(e, status='running', log_off=0)
  ra.reconcile(e2, 'rl-b20k-e5-s10')
  assert e2['status'] == 'pending' and e2['launches'] == 1


def test_driver_waits_argv_forms(tmp_path):
  import subprocess, sys as _sys, time as _time
  (tmp_path / 'mh_eval_driver.py').write_text('import time\ntime.sleep(60)\n')
  out = tmp_path / 'o'
  out.mkdir()
  procs = {
      'eq': subprocess.Popen([_sys.executable, '-u', str(tmp_path / 'mh_eval_driver.py'), 'S', str(out), '--region=us-east5',
                              '--region', 'us-central1']),
      'not': subprocess.Popen([_sys.executable, '-c', 'import time; time.sleep(60)', 'mh_eval_driver.py', 'S', str(out)]),
  }
  try:
    _time.sleep(0.3)
    assert ra.driver_waits(str(procs['eq'].pid)) == ('us-central1', {'v6e-32'})   # last value wins
    assert ra.driver_waits(str(procs['not'].pid)) is None
  finally:
    for p in procs.values():
      p.kill()



def test_unreadable_fill_label_does_not_block_the_queue(sandbox, monkeypatch):
  _, launched, _ = sandbox
  run = ra.RUNS['b20k-e5'][0]
  def proto(task):
    raise OSError('gone')
  led = {'rl-b20k-e5-s20': dict(key='b20k-e5', step=20, ckpt='c', launches=0, status='pending', fill=True),
         'rl-b20k-e5-s10': dict(key='b20k-e5', step=10, ckpt='c', launches=0, status='pending', fill=True,
                                sha='aaaaaaaaaaaa', data='', prefix='p')}
  monkeypatch.setattr(ra, 'protocol', proto)   # s20 (first in order) cannot bind; s10 is already bound
  ra.poll_once(led, pins_fn=lambda r: set(), spare_fn=lambda r, acc='v6e-32': 5 if r == 'us-east5' and acc == 'v6e-32' else 0)
  assert [s for k, s, *_ in launched] == [10]



def test_fill_v6e8_backend_binds_its_own_prefix(sandbox, monkeypatch):
  _, launched, running = sandbox
  monkeypatch.setattr(ra, 'FILL_BACKENDS', ra.ALL_FILL_BACKENDS)
  run, srun = ra.RUNS['sciencefull-c1'][0], ra.RUNS['sftinit-science-c1'][0]
  got = []
  monkeypatch.setattr(ra, 'launch', lambda key, step, ckpt, dry=False, **kw: got.append((key, step, kw)) or 77)
  led = {}
  pins = {(run, 10), (run, 20), (srun, 20)}
  ra.poll_once(led, pins_fn=lambda r: pins if r == 'us-central1' else set(),
               spare_fn=lambda r, acc='v6e-32': 1 if (r, acc) == ('us-central1', 'v6e-8') else 0)
  assert [(k, s) for k, s, _ in got] == [('sciencefull-c1', 20)]   # sftinit labels never go to v6e-8
  kw = got[0][2]
  assert kw['backend'] == 'v6e8' and kw['max_wait_h'] == ra.FILL_WAIT_H
  assert kw['prefix'].endswith('/olmicro-label-budget/eval/bbbbbbbbbbbb/rl-sciencefull-c1-s20') and kw['data'] == '/sci'
  assert led['rl-sciencefull-c1-s20']['backend'] == 'v6e8'
  got.clear()
  running.add(('sciencefull-c1', 20))
  led['rl-sciencefull-c1-s20']['status'] = 'retry'
  running.discard(('sciencefull-c1', 20))
  ra.poll_once(led, pins_fn=lambda r: set(), spare_fn=lambda r, acc='v6e-32': 1 if (r, acc) == ('us-central1', 'v6e-32') else 0)
  assert ('sciencefull-c1', 20) not in [(k, s) for k, s, _ in got]   # bound to v6e-8: never relaunched on v6e-32
  got.clear()
  ra.poll_once(led, pins_fn=lambda r: set(), spare_fn=lambda r, acc='v6e-32': 1 if r == 'us-central1' else 0)
  assert len(got) == 1   # one fill launch per region per poll over both backends


def test_a_manual_label_is_never_relaunched(sandbox, monkeypatch):
  """A label launched by hand on a user-named slot (manual): the watcher's fill path, where that slot is not allowed,
  leaves it alone after its driver ends, also with a claim left open (a recovery driver would go on to claim another
  slot; Codex c20261213-215623, -215923)."""
  _, launched, running = sandbox
  monkeypatch.setattr(ra, 'FILL_BACKENDS', ra.ALL_FILL_BACKENDS)
  run = ra.RUNS['sciencefull-c1'][0]
  got = []
  monkeypatch.setattr(ra, 'launch', lambda key, step, ckpt, dry=False, **kw: got.append((key, step)) or 77)
  led = {}
  spare = lambda r, acc='v6e-32': 1 if (r, acc) == ('us-central1', 'v6e-8') else 0
  ra.poll_once(led, pins_fn=lambda r: {(run, 20)} if r == 'us-central1' else set(), spare_fn=spare, dry=True)
  e = led['rl-sciencefull-c1-s20']
  ra.bind(e, 'v6e8')
  e.update(status='retry', launches=1, manual='user test, slot x')
  got.clear()   # the dry setup poll above records its would-be launch too
  ra.poll_once(led, pins_fn=lambda r: set(), spare_fn=spare)
  assert got == [] and e['status'] == 'retry'
  monkeypatch.setattr(ra, 'claim_open', lambda key, step: True)   # a claim left open: still not relaunched
  ra.poll_once(led, pins_fn=lambda r: set(), spare_fn=spare)
  assert got == []


def test_v6e8_launch_command(tmp_path, monkeypatch):
  seen = {}
  monkeypatch.setattr(ra, 'ROOT', tmp_path)
  monkeypatch.setattr(ra.subprocess, 'Popen', lambda cmd, **kw: seen.update(cmd=cmd, env=kw['env']) or type('P', (), {'pid': 5})())
  sha, data = ra.protocol('science-full')
  pre = ra.GS + f'rebecca_central1/olmicro-label-budget/eval/{sha}/rl-sciencefull-c1-s20'
  ra.launch('sciencefull-c1', 20, 'ck', sha=sha, data=data, prefix=pre, max_wait_h=0.5, backend='v6e8')
  c = seen['cmd']
  assert c[1].endswith('eval_driver.py') and c[c.index('--accs') + 1] == 'v6e-8' and c[c.index('--max-wait-h') + 1] == '0.5'
  assert c[c.index('--region') + 1] == 'us-central1' and seen['env']['OLMICRO_EVAL_DATA'] == data
  assert float(c[c.index('--cap') + 1]) == ra.FILL_V6E8_CAP   # finite: bounds a stuck status loop
  with pytest.raises(ValueError):   # the prefix must name the protocol
    ra.launch('sciencefull-c1', 20, 'ck', sha='cccccccccccc', data=data, prefix=pre, backend='v6e8')
  with pytest.raises(ValueError):   # the protocol staged now must be the bound one
    ra.launch('sciencefull-c1', 20, 'ck', sha=sha, data='', prefix=pre, backend='v6e8')


def test_a_persons_retry_on_a_stuck_fill_label_recovers_its_claim(sandbox):
  _, launched, running = sandbox
  e = dict(key='b20k-e5', step=10, ckpt='c', launches=1, status='retry', fill=True, sha='aaaaaaaaaaaa', data='', prefix='p')
  o = ra.out_dir('b20k-e5', 10)
  o.mkdir(parents=True)
  (o / 'state.json').write_text(json.dumps(dict(open=dict(name='x'))))
  led = {'rl-b20k-e5-s10': e}
  ra.poll_once(led, pins_fn=lambda r: set(), spare_fn=lambda r, acc='v6e-32': 0)   # no spare slice at all
  assert [(k, s) for k, s, _ in launched] == [('b20k-e5', 10)] and e['status'] == 'running'
  e['status'] = 'running'
  ra.reconcile(e, 'rl-b20k-e5-s10')   # its driver exits again with the claim open: stuck
  assert e['status'] == 'stuck'


def test_v6e8_cap_adds_to_what_the_out_dir_spent(tmp_path, monkeypatch):
  seen = {}
  monkeypatch.setattr(ra, 'ROOT', tmp_path)
  monkeypatch.setattr(ra.subprocess, 'Popen', lambda cmd, **kw: seen.update(cmd=cmd) or type('P', (), {'pid': 5})())
  sha, data = ra.protocol('science-full')
  o = ra.out_dir('sciencefull-c1', 30)
  o.mkdir(parents=True)
  (o / 'state.json').write_text(json.dumps(dict(chip_hours=40.25, open=None)))
  pre = ra.GS + f'rebecca_central1/olmicro-label-budget/eval/{sha}/rl-sciencefull-c1-s30'
  ra.launch('sciencefull-c1', 30, 'ck', sha=sha, data=data, prefix=pre, max_wait_h=0.5, backend='v6e8')
  assert seen['cmd'][seen['cmd'].index('--cap') + 1] == str(round(40.25 + ra.FILL_V6E8_CAP, 2))


def test_v6e8_recovery_is_not_starved_by_a_v6e32_launch(sandbox, monkeypatch):
  _, launched, _ = sandbox
  monkeypatch.setattr(ra, 'FILL_BACKENDS', ra.ALL_FILL_BACKENDS)
  got = []
  monkeypatch.setattr(ra, 'launch', lambda key, step, ckpt, dry=False, **kw: got.append((key, step, kw['backend'])) or 9)
  rec = dict(key='sciencefull-c1', step=30, ckpt='c', launches=1, status='retry', fill=True, sha='bbbbbbbbbbbb',
             data='/sci', prefix='p', backend='v6e8')
  o = ra.out_dir('sciencefull-c1', 30)
  o.mkdir(parents=True)
  (o / 'state.json').write_text(json.dumps(dict(open=dict(name='x'))))
  new = dict(key='sciencefull-c1', step=40, ckpt='c', launches=0, status='pending', fill=True)
  led = {'rl-sciencefull-c1-s30': rec, 'rl-sciencefull-c1-s40': new}
  ra.poll_once(led, pins_fn=lambda r: set(), spare_fn=lambda r, acc='v6e-32': 1 if (r, acc) == ('us-central1', 'v6e-32') else 0)
  assert ('sciencefull-c1', 30, 'v6e8') in got and ('sciencefull-c1', 40, 'v6e32') in got


def test_retry_with_open_claim_is_not_marked_done(sandbox):
  e = dict(key='b20k-e5', step=10, ckpt='c', launches=1, status='retry', fill=True)
  o = ra.out_dir('b20k-e5', 10)
  o.mkdir(parents=True)
  (o / 'state.json').write_text(json.dumps(dict(open=dict(name='x'))))
  (o / 'result.txt').write_text('EVAL_DONE label=rl-b20k-e5-s10 {}\n')
  ra.reconcile(e, 'rl-b20k-e5-s10')
  assert e['status'] == 'retry'


def test_a_launch_that_claimed_is_not_refunded(sandbox):
  e = dict(key='b20k-e5', step=10, ckpt='c', launches=1, status='running', fill=True, log_off=0)
  o = ra.out_dir('b20k-e5', 10)
  o.mkdir(parents=True)
  (o / 'driver.log').write_text('t claimed olmicro-evalmh-x v6e-32 n; used 0\nt x ended: lost\nt STOP waited 0.5 h\n')
  ra.reconcile(e, 'rl-b20k-e5-s10')
  assert e['status'] == 'retry' and e['launches'] == 1



def test_spare_counts_rows_owned_by_our_experiment(tmp_path):
  import time as _t
  snap = tmp_path / 's.json'
  rows = [dict(zone='us-east5-b', accelerator='v6e-8', use='idle', health='HEALTHY', owner=o)
          for o in ('gemma4-e4b-openr1-sftrl-20261112', None, None, 'vero-exp')]
  snap.write_text(json.dumps(dict(fleet=dict(rows=rows, errors={}, listed_at=_t.time()), errors={})))
  # only the two unowned rows: assigned slots need an approved OLMICRO_CLAIM_ALLOW (Codex c20261213-114258)
  assert ra.spare('us-east5', snap, snap.stat().st_mtime, waiting=lambda r, a: 0, acc='v6e-8') == 2   # no v6e-8 reserve
  assert ra.spare('us-east5', snap, snap.stat().st_mtime, waiting=lambda r, a: 1, acc='v6e-8') == 0   # a waiter first



def test_supervisor_counts_only_for_its_accelerators(tmp_path, monkeypatch):
  import os as _os
  sup = tmp_path / 'x-us-east5' / 'supervisor-status.json'
  sup.parent.mkdir()
  sup.write_text(json.dumps(dict(phase='PENDING_CAPACITY', pool='waiting')))
  monkeypatch.setattr(ra, 'supervisor_accs', lambda: {_os.path.realpath(sup): {'v6e-32', 'v5p-64'}})
  assert ra.waiting_for('us-east5', 'v6e-32', pids=[], status_files=[sup]) == 1
  assert ra.waiting_for('us-east5', 'v6e-8', pids=[], status_files=[sup]) == 0
  monkeypatch.setattr(ra, 'supervisor_accs', lambda: {})
  assert ra.waiting_for('us-east5', 'v6e-8', pids=[], status_files=[sup]) == 1   # unknown: counts everywhere
