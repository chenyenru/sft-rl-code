"""mh_auto_eval.py without TPUs or drivers: epoch checkpoints from a supervisor record, labels / prefixes / protocols,
the ledger's idempotence, relaunch after a driver exit, the failure limit and the concurrency cap. Nothing is launched
(popen and the pid check are stubbed); the run folders are temporary.
  cd experiments/olmicro/tpu-parity/tools && uv run --no-project --with pytest python -I -m pytest -q test_mh_auto_eval.py
"""
import argparse
import json
import pathlib
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mh_auto_eval as ma  # noqa: E402  pylint: disable=wrong-import-position

CK = 'gs://rebecca_central1/olmicro-label-budget/sft/olmicro27b-sft-science-lr3e-05/checkpoints/248/model_params'
OUT8 = 'gs://rebecca_central1/olmicro-label-budget/eval/399d0bafa4c3/sft-science-lr3e-05-ep2'


def test_saved_epochs_rule():
  run = dict(save_steps='31,62,93,124,155,186', mpu=4, step=115, updates=186, status='PLACED')
  assert ma.saved_epochs(run) == [(1, 31, 124), (2, 62, 248), (3, 93, 372)]
  assert ma.saved_epochs(dict(run, step=63)) == [(1, 31, 124)]           # 62 needs step >= 64
  assert ma.saved_epochs(dict(run, step=186)) == ma.saved_epochs(dict(run, step=186))[:5]
  assert len(ma.saved_epochs(dict(run, step=186))) == 5                   # the final one needs DONE
  assert len(ma.saved_epochs(dict(run, step=186, status='DONE'))) == 6
  assert ma.saved_epochs(dict(status='PENDING', step=0, updates=None)) == []


@pytest.fixture
def world(tmp_path, monkeypatch):
  runs = tmp_path / 'runs'
  for exp, rs in {'olmicro27b-sft-science': {'olmicro27b-sft-science-lr3e-05': dict(
                      lr=3e-05, save_steps='31,62,93', mpu=4, step=64, updates=186, status='PLACED', output='sft')},
                  'olmicro27b-sft-b20k': {'olmicro27b-sft-b20k-lr0.0001': dict(
                      lr=1e-4, save_steps='156,312,468', mpu=4, step=100, updates=468, status='PLACED', output='sft')}}.items():
    d = runs / f'{exp}-us-central1'
    d.mkdir(parents=True)
    (d / 'supervisor-status.json').write_text(json.dumps(dict(runs=rs)))
  (runs / 'olmicro27b-sft-b20k-us-east5').mkdir()   # other regions are never read
  (runs / 'olmicro27b-sft-b20k-us-east5' / 'supervisor-status.json').write_text(json.dumps(dict(runs={
      'olmicro27b-sft-b20k-lr4e-05': dict(lr=4e-5, save_steps='156', mpu=4, step=468, updates=468, status='DONE')})))
  monkeypatch.setattr(ma, 'LB', tmp_path)
  monkeypatch.setattr(ma, 'BASE', tmp_path / 'evalmh')
  monkeypatch.setattr(ma, 'training_waiting', lambda region: 0)   # no live training on the test machine
  monkeypatch.setattr(ma, 'long_idle_v6e32', lambda region: [])
  (tmp_path / 'evalmh').mkdir()
  return tmp_path, runs


def args(**kw):
  """Old tests pass max_concurrent (the v6e-32 limit) and get no v6e-8 places, so they see the v6e-32-only behaviour."""
  d = dict(max_concurrent_v6e32=kw.pop('max_concurrent', 2), max_concurrent_v6e8=0, prefer='v6e32,v6e8', max_launches=2,
           skip='', dry_run=False)
  d.update(kw)
  return argparse.Namespace(**d)


def test_candidates_labels_and_protocols(world):
  _, runs = world
  c = {x['label']: x for x in ma.candidates(runs)}
  assert sorted(c) == ['sft-science-lr3e-05-ep1', 'sft-science-lr3e-05-ep2']
  e = c['sft-science-lr3e-05-ep2']
  assert e['ckpt'] == 'gs://rebecca_central1/olmicro-label-budget/sft/olmicro27b-sft-science-lr3e-05/checkpoints/248/model_params'
  sci = ma.proto_sha12(ma.SCIENCE_DATA / 'protocol.json')
  assert e['sha12'] == sci == '399d0bafa4c3'
  assert ma.prefix('v6e32', sci, e['label']) == f"gs://rebecca_central1/olmicro-label-budget/eval/{sci}-v6e32/sft-science-lr3e-05-ep2"
  assert ma.prefix('v6e8', sci, e['label']) == f"gs://rebecca_central1/olmicro-label-budget/eval/{sci}/sft-science-lr3e-05-ep2"
  assert e['data'] == str(ma.SCIENCE_DATA)
  st = runs / 'olmicro27b-sft-b20k-us-central1' / 'supervisor-status.json'
  st.write_text(json.dumps(dict(runs={'olmicro27b-sft-b20k-lr0.0001': dict(
      lr=1e-4, save_steps='156,312,468', mpu=4, step=158, updates=468, status='PLACED')})))
  b = {x['label']: x for x in ma.candidates(runs)}['sft-b20k-lr1e-04-ep1']
  assert b['data'] == '' and b['sha12'] == ma.proto_sha12(ma.MATH_PROTO) == 'bfa94f857fc4'
  assert b['ckpt'].endswith('/olmicro27b-sft-b20k-lr0.0001/checkpoints/624/model_params')


def test_tick_launch_cap_retry_done_fail(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  ma.tick.children = {}
  launched, alive = [], set()

  def popen(e, out_dir):
    launched.append(e['label'])
    p = types.SimpleNamespace(pid=1000 + len(launched), poll=lambda: None)
    alive.add(str(out_dir))
    return p
  is_alive = lambda out_dir: str(out_dir) in alive
  led = ma.Ledger(world[0] / 'evalmh' / 'ledger.json')
  ma.tick(led, args(max_concurrent=1), popen, is_alive)
  assert launched == ['sft-science-lr3e-05-ep1']                       # the cap: one at a time
  ma.tick(led, args(max_concurrent=1), popen, is_alive)
  assert launched == ['sft-science-lr3e-05-ep1']                       # idempotent while it runs
  # restart: a new ledger object from the file sees the same state
  led = ma.Ledger(world[0] / 'evalmh' / 'ledger.json')
  assert led.d['sft-science-lr3e-05-ep1']['status'] == 'running'
  # ep1's driver exits without a result: relaunched (retries first), ep2 still waits for the slot
  alive.clear()
  ma.tick(led, args(max_concurrent=1), popen, is_alive)
  assert launched == ['sft-science-lr3e-05-ep1'] * 2
  # it exits again: the limit (2 launches) marks it failed and ep2 gets the slot
  alive.clear()
  ma.tick(led, args(max_concurrent=1), popen, is_alive)
  assert led.d['sft-science-lr3e-05-ep1']['status'] == 'failed' and launched[-1] == 'sft-science-lr3e-05-ep2'
  # ep2 finishes
  out = pathlib.Path(led.d['sft-science-lr3e-05-ep2']['out_dir'])
  out.mkdir(parents=True, exist_ok=True)
  (out / 'result.txt').write_text('EVAL_DONE label=sft-science-lr3e-05-ep2 {"gpqa_diamond":"1"}\n')
  alive.clear()
  ma.tick(led, args(max_concurrent=1), popen, is_alive)
  assert led.d['sft-science-lr3e-05-ep2']['status'] == 'done' and len(launched) == 3


def test_skip_and_dry_run(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  ma.tick(led, args(skip='sft-science-lr3e-05-ep1', dry_run=True), lambda e, o: pytest.fail('launched'), lambda o: False)
  assert 'sft-science-lr3e-05-ep1' not in led.d and led.d['sft-science-lr3e-05-ep2']['status'] == 'pending'


def test_driver_running_is_the_lock(tmp_path):
  import fcntl
  assert not ma.driver_running(tmp_path)
  with open(tmp_path / ma.DRIVER_LOCK, 'w') as f:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert ma.driver_running(tmp_path)
  assert not ma.driver_running(tmp_path)


def test_open_claim_or_unknown_claim_makes_stuck(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  ma.tick.children = {}
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  pop = lambda e, o: types.SimpleNamespace(pid=1, poll=lambda: None)
  ma.tick(led, args(max_concurrent=2), pop, lambda o: True)
  e1, e2 = led.d['sft-science-lr3e-05-ep1'], led.d['sft-science-lr3e-05-ep2']
  o1, o2 = pathlib.Path(e1['out_dir']), pathlib.Path(e2['out_dir'])
  for o in (o1, o2):
    o.mkdir(parents=True, exist_ok=True)
  (o1 / 'result.txt').write_text('EVAL_DONE label=sft-science-lr3e-05-ep1 {}\n')
  (o1 / 'state.json').write_text(json.dumps(dict(open=dict(name='olmicro-evalmh-x'))))
  (o2 / 'driver.log').write_text('x STOP claim outcome unknown (exit 3); check Jobman for a claim named olmicro-evalmh-y\n')
  ma.tick(led, args(max_concurrent=2), lambda e, o: pytest.fail('launched'), lambda o: False)
  assert e1['status'] == 'stuck' and e2['status'] == 'stuck'   # both keep their slots: nothing else launches


def test_launch_rotates_an_old_result(tmp_path, monkeypatch):
  monkeypatch.setattr(ma.subprocess, 'Popen', lambda *a, **k: types.SimpleNamespace(pid=7))
  (tmp_path / 'result.txt').write_text('EVAL_DONE label=L old\n')
  ma.launch(dict(label='L', ckpt='c', out='o', data='', backend='v6e32'), tmp_path)
  assert not (tmp_path / 'result.txt').exists() and list(tmp_path.glob('result.txt.prev-*'))


def test_label_collision_is_not_conflated(world, monkeypatch):
  msgs = []
  monkeypatch.setattr(ma, 'log', msgs.append)
  ma.tick.children = {}
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  led.d['sft-science-lr3e-05-ep1'] = dict(label='sft-science-lr3e-05-ep1', ckpt='other', out='o', data='', status='done',
                                         launches=1, out_dir='d', backend='v6e32')
  ma.tick(led, args(dry_run=True), lambda e, o: pytest.fail('launched'), lambda o: False)
  assert led.d['sft-science-lr3e-05-ep1']['ckpt'] == 'other' and any('already names' in m for m in msgs)


def test_fresh_launch_without_lock_is_not_settled(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  n = []
  pop = lambda e, o: n.append(1) or types.SimpleNamespace(pid=1, poll=lambda: None)
  ma.tick(led, args(max_concurrent=1, max_launches=1), pop, lambda o: False)
  ma.tick(led, args(max_concurrent=1, max_launches=1), pop, lambda o: False)   # restart right after the start
  assert len(n) == 1 and led.d['sft-science-lr3e-05-ep1']['status'] == 'running'


def test_launch_passes_the_protocol_hash(tmp_path, monkeypatch):
  seen = {}
  monkeypatch.setattr(ma.subprocess, 'Popen', lambda cmd, **k: seen.update(cmd=cmd, env=k['env']) or types.SimpleNamespace(pid=7))
  ma.launch(dict(label='L', ckpt='c', out='o', data='/d', sha12='0123456789ab', backend='v6e32'), tmp_path)
  assert seen['cmd'][-2:] == ['--protocol-sha12', '0123456789ab'] and seen['env']['OLMICRO_EVAL_DATA'] == '/d'



def popen_rec(rec):
  def popen(e, out_dir):
    rec.append((e['label'], e['backend'], e['out'], str(out_dir)))
    return types.SimpleNamespace(pid=2000 + len(rec), poll=lambda: None)
  return popen


def science_world(world, n=5):
  st = world[1] / 'olmicro27b-sft-science-us-central1' / 'supervisor-status.json'
  st.write_text(json.dumps(dict(runs={'olmicro27b-sft-science-lr3e-05': dict(
      lr=3e-05, save_steps='31,62,93,124,155,186', mpu=4, step=31 * n + 2, updates=186, status='PLACED', output='sft')})))


def test_backends_fill_separately_and_stick(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  ma.tick.children = {}
  science_world(world)
  rec, alive = [], set()
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  pop = popen_rec(rec)

  def popen(e, out_dir):
    alive.add(str(out_dir))
    return pop(e, out_dir)
  is_alive = lambda o: str(o) in alive
  a = args(max_concurrent=2, max_concurrent_v6e8=2)
  ma.tick(led, a, popen, is_alive)
  assert [(l[-3:], b) for l, b, _, _ in rec] == [('ep1', 'v6e32'), ('ep2', 'v6e32'), ('ep3', 'v6e8'), ('ep4', 'v6e8')]
  lbl, b, out, od = rec[2]
  assert out.endswith('/eval/399d0bafa4c3/sft-science-lr3e-05-ep3') and od.endswith('/v6e8/sft-science-lr3e-05-ep3')
  assert rec[0][2].endswith('/eval/399d0bafa4c3-v6e32/sft-science-lr3e-05-ep1')
  assert led.d['sft-science-lr3e-05-ep5']['status'] == 'pending' and led.d['sft-science-lr3e-05-ep5']['backend'] is None
  # the v6e-8 ep3 driver exits without a result: its retry waits for a v6e-8 place and never moves to v6e-32; when a
  # v6e-32 place frees, the pending ep5 takes it (the waiting retry does not block it)
  alive.discard(od)
  alive.discard(rec[0][3])
  (pathlib.Path(rec[0][3])).mkdir(parents=True, exist_ok=True)
  (pathlib.Path(rec[0][3]) / 'result.txt').write_text('EVAL_DONE label=sft-science-lr3e-05-ep1 {}\n')
  n = len(rec)
  ma.tick(led, a, popen, is_alive)
  new = rec[n:]
  assert ('sft-science-lr3e-05-ep3', 'v6e8') in [(l, b) for l, b, _, _ in new]          # relaunched on its own backend
  assert [x for x in new if x[0] == 'sft-science-lr3e-05-ep3'][0][2:] == (out, od)     # same prefix and out dir
  assert ('sft-science-lr3e-05-ep5', 'v6e32') in [(l, b) for l, b, _, _ in new]
  assert led.d['sft-science-lr3e-05-ep1']['status'] == 'done'


def test_full_backend_does_not_block_the_other(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  science_world(world, n=3)
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  # a retry bound to v6e-8 (full) comes first in the queue; the pending labels still go to v6e-32
  led.d['sft-x-ep9'] = dict(label='sft-x-ep9', ckpt='c', out='o8', data='', sha12='bfa94f857fc4', status='retry',
                            launches=1, backend='v6e8', out_dir=str(world[0] / 'x'), found=0)
  led.d['sft-y-ep9'] = dict(label='sft-y-ep9', ckpt='c', out='o8', data='', sha12='bfa94f857fc4', status='running',
                            launches=1, backend='v6e8', out_dir=str(world[0] / 'y'), found=0, launched=1e18)
  rec = []
  ma.tick(led, args(max_concurrent=1, max_concurrent_v6e8=1), popen_rec(rec), lambda o: False)
  assert [(l, b) for l, b, _, _ in rec] == [('sft-science-lr3e-05-ep1', 'v6e32')]
  assert led.d['sft-x-ep9']['status'] == 'retry'


def test_adopts_the_live_ledger(world, monkeypatch):
  """A ledger written by the v6e-32-only watcher: two running v6e-32 drivers (alive), pending labels without a backend."""
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  science_world(world, n=5)
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  base = world[0] / 'evalmh'
  for k, st in ((1, 'running'), (2, 'pending'), (3, 'pending')):
    lbl = f'sft-science-lr3e-05-ep{k}'
    led.d[lbl] = dict(label=lbl, run='olmicro27b-sft-science-lr3e-05', epoch=k, ckpt=f'ck{k}', data=str(ma.SCIENCE_DATA),
                      sha12='399d0bafa4c3', out=f'old-v6e32-prefix-{k}', out_dir=str(base / lbl), status=st,
                      launches=1 if st == 'running' else 0, found=k, **({'launched': 1, 'pid': 5} if st == 'running' else {}))
  led.save()
  rec = []
  live = str(base / 'sft-science-lr3e-05-ep1')
  ma.tick(led, args(max_concurrent=2, max_concurrent_v6e8=3), popen_rec(rec), lambda o: str(o) == live)
  e1 = led.d['sft-science-lr3e-05-ep1']
  assert e1['backend'] == 'v6e32' and e1['status'] == 'running' and e1['out'] == 'old-v6e32-prefix-1'   # untouched
  got = {l: (b, out, od) for l, b, out, od in rec}
  assert got['sft-science-lr3e-05-ep2'][0] == 'v6e32'                       # the one free v6e-32 place
  assert got['sft-science-lr3e-05-ep3'][0] == 'v6e8'
  assert got['sft-science-lr3e-05-ep3'][2] == str(base / 'v6e8' / 'sft-science-lr3e-05-ep3')   # not the legacy dir
  assert got['sft-science-lr3e-05-ep3'][1].endswith('/eval/399d0bafa4c3/sft-science-lr3e-05-ep3')


def test_v6e8_launch_command(tmp_path, monkeypatch):
  seen = {}
  monkeypatch.setattr(ma.subprocess, 'Popen', lambda cmd, **k: seen.update(cmd=cmd, env=k['env']) or types.SimpleNamespace(pid=7))
  ma.launch(dict(label='sft-science-lr3e-05-ep3', ckpt='CK', out='OUT8', data='/sci', sha12='399d0bafa4c3',
                 backend='v6e8'), tmp_path)
  c = seen['cmd']
  assert c[1].endswith('mh_auto_eval.py') and c[2:4] == ['--locked-exec', str(tmp_path / ma.DRIVER_LOCK)] and c[4] == '--'
  assert c[6].endswith('eval_driver.py') and c[7:9] == [str(ma.STAGE), str(tmp_path)]
  i = c.index
  assert c[i('--eval-out') + 1] == 'OUT8' and c[i('--region') + 1] == 'us-central1' and c[i('--accs') + 1] == 'v6e-8'
  assert c[i('--cap') + 1] == 'inf' and '--protocol-sha12' not in c and seen['env']['OLMICRO_EVAL_DATA'] == '/sci'


def test_locked_exec_holds_the_lock_for_the_exec_process(tmp_path):
  import subprocess as sp
  import time as t
  lock = tmp_path / ma.DRIVER_LOCK
  cmd = [sys.executable, str(HERE / 'mh_auto_eval.py'), '--locked-exec', str(lock), '--', sys.executable, '-c',
         'import time; time.sleep(30)']
  p = sp.Popen(cmd, start_new_session=True)
  try:
    for _ in range(50):
      if ma.driver_running(tmp_path):
        break
      t.sleep(0.1)
    assert ma.driver_running(tmp_path)
    r = sp.run(cmd, capture_output=True, text=True, timeout=30)
    assert r.returncode == 75 and 'another driver holds' in r.stderr
  finally:
    p.kill()
    p.wait()
  assert not ma.driver_running(tmp_path)


def test_eval_driver_accepts_a_science_label_on_central1_v6e8(tmp_path, monkeypatch):
  """The v6e8 backend runs eval_driver.py with a label such as sft-science-lr3e-05-ep2: rl_driver.main must get past its
  argument checks (its science run-name guard applies only to rl_driver's own launch) up to the first claim attempt."""
  import eval_driver as ed
  import probe_driver as pd
  import rl_driver as rd

  class Claimed(Exception):
    pass
  seen = {}

  def claim_one(name, region, accs):
    seen.update(name=name, region=region, accs=accs)
    raise Claimed()
  for mod, attr in ((rd, 'drive'), (rd, 'KILL'), (rd, 'time'), (rd, 'kill_remote'), (pd, 'release'), (pd, 'OUT')):
    monkeypatch.setattr(mod, attr, getattr(mod, attr))
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(pd, 'log', lambda m: None)
  monkeypatch.setattr(sys, 'argv', ['eval_driver.py', str(tmp_path), str(tmp_path / 'o'), '--label', 'sft-science-lr3e-05-ep2',
                                    '--ckpt', CK, '--eval-out', OUT8, '--region', 'us-central1', '--accs', 'v6e-8',
                                    '--cap', 'inf', '--max-wait-h', 'inf'])
  with pytest.raises(Claimed):
    ed.main()
  assert seen['region'] == 'us-central1' and seen['accs'] == 'v6e-8'


def test_launch_error_counts_and_does_not_stop_the_tick(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  science_world(world, n=3)
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  rec = []

  def popen(e, out_dir):
    if e['label'].endswith('ep1'):
      raise OSError('disk full')
    return popen_rec(rec)(e, out_dir)
  ma.tick(led, args(max_concurrent=1, max_concurrent_v6e8=1, max_launches=1), popen, lambda o: False)
  assert led.d['sft-science-lr3e-05-ep1']['status'] == 'failed'            # 1 launch allowed, used by the error
  assert [l for l, _, _, _ in rec] == ['sft-science-lr3e-05-ep2', 'sft-science-lr3e-05-ep3']   # both places still used


def test_protocol_change_after_binding_makes_stuck(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  science_world(world, n=1)
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  led.d['sft-science-lr3e-05-ep1'] = dict(label='sft-science-lr3e-05-ep1', ckpt='c', out='OLD', data='/d', sha12='aaaaaaaaaaaa',
                                         status='retry', launches=1, backend='v6e8', out_dir=str(world[0] / 'x'), found=0)
  ma.tick(led, args(max_concurrent=1, max_concurrent_v6e8=1), lambda e, o: pytest.fail('launched'), lambda o: False)
  e = led.d['sft-science-lr3e-05-ep1']
  assert e['status'] == 'stuck' and e['out'] == 'OLD'


def test_driver_pid_write_failure_keeps_the_launch(tmp_path, monkeypatch):
  monkeypatch.setattr(ma.subprocess, 'Popen', lambda *a, **k: types.SimpleNamespace(pid=7))
  (tmp_path / '.driver-pid').mkdir()                                     # the write fails
  assert ma.launch(dict(label='L', ckpt='c', out='o', data='', backend='v6e8'), tmp_path).pid == 7


def test_dry_run_reads_the_live_ledger_read_only(world, monkeypatch, tmp_path):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  science_world(world, n=2)
  path = world[0] / 'evalmh' / 'live.json'
  path.write_text(json.dumps({'sft-science-lr3e-05-ep1': dict(label='sft-science-lr3e-05-ep1', ckpt='c', out='o32', data='/d',
      sha12='399d0bafa4c3', status='running', launches=1, backend='v6e32', out_dir=str(tmp_path / 'r'), found=0, launched=1)}))
  before = path.read_text()
  led = ma.Ledger(path, read_only=True)
  ma.tick(led, args(max_concurrent=1, max_concurrent_v6e8=1, dry_run=True), lambda e, o: pytest.fail('launched'),
          lambda o: True)
  assert path.read_text() == before and led.d['sft-science-lr3e-05-ep1']['backend'] == 'v6e32'


def test_bound_retry_checks_the_protocol_on_disk(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  # a checkpoint the supervisor scan no longer lists, bound to the math protocol under an old hash
  led.d['sft-gone-ep1'] = dict(label='sft-gone-ep1', ckpt='c', out='OLD', data='', sha12='aaaaaaaaaaaa', status='retry',
                               launches=1, backend='v6e8', out_dir=str(world[0] / 'g'), found=0)
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=1), lambda e, o: pytest.fail('launched'), lambda o: False)
  assert led.d['sft-gone-ep1']['status'] == 'stuck'


def test_retry_at_a_lowered_limit_is_not_relaunched(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  led.d['sft-z-ep1'] = dict(label='sft-z-ep1', ckpt='c', out='o', data='', sha12=ma.proto_sha12(ma.MATH_PROTO),
                            status='retry', launches=2, backend='v6e8', out_dir=str(world[0] / 'z'), found=0)
  rec = []
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=1, max_launches=2), popen_rec(rec), lambda o: False)
  assert led.d['sft-z-ep1']['status'] == 'failed'
  assert [l for l, _, _, _ in rec] == ['sft-science-lr3e-05-ep1']    # z is not relaunched; its place goes to the next


def test_failed_relaunch_with_an_open_claim_keeps_the_place(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  ma.tick.children = {}
  science_world(world, n=1)
  od = world[0] / 'r'
  od.mkdir()
  (od / 'state.json').write_text(json.dumps(dict(open=dict(name='olmicro-rl-x'))))
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  led.d['sft-r-ep1'] = dict(label='sft-r-ep1', ckpt='c', out='o', data='', sha12=ma.proto_sha12(ma.MATH_PROTO),
                            status='retry', launches=1, backend='v6e8', out_dir=str(od), found=0)
  rec = []

  def popen(e, out_dir):
    if e['label'] == 'sft-r-ep1':
      raise OSError('boom')
    return popen_rec(rec)(e, out_dir)
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=1, max_launches=4), popen, lambda o: False)
  assert led.d['sft-r-ep1']['status'] == 'stuck' and rec == []       # the science label did not take its v6e-8 place


def test_yield_to_rl_zero_holds_v6e32_only(world, monkeypatch):
  """--yield-to: while an RL-Zero driver waits for a slice, no new v6e-32 eval starts; v6e-8 evals still do, and once
  the driver holds a claim again v6e-32 launches resume (user 2026-12-07 'finish rl-zero for olmicro 2.7b first')."""
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  ma.tick.children = {}
  science_world(world)
  rec, alive = [], set()
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  pop = popen_rec(rec)

  def popen(e, out_dir):
    alive.add(str(out_dir))
    return pop(e, out_dir)
  is_alive = lambda o: str(o) in alive
  waiting, seen = [True], []
  rl_wait = lambda outs: seen.append(outs) or waiting[0]
  a = args(max_concurrent=2, max_concurrent_v6e8=1, yield_to='/x/rl-a, /x/rl-b')
  ma.tick(led, a, popen, is_alive, rl_wait)
  assert seen[-1] == ['/x/rl-a', '/x/rl-b']
  assert [b for _, b, _, _ in rec] == ['v6e8']            # v6e-32 held for RL-Zero; one v6e-8 place used
  waiting[0] = False
  ma.tick(led, a, popen, is_alive, rl_wait)
  assert [b for _, b, _, _ in rec[1:]] == ['v6e32', 'v6e32']
  # no --yield-to: the RL check is never called
  ma.tick.children = {}
  led2 = ma.Ledger(world[0] / 'evalmh' / 'l2.json')
  ma.tick(led2, args(max_concurrent=1, dry_run=True), lambda e, o: pytest.fail('launched'), lambda o: False,
          lambda outs: pytest.fail('rl check without --yield-to'))


def test_rl_waiting_reads_state_and_proc(tmp_path, monkeypatch):
  out = tmp_path / 'rl'
  out.mkdir()
  monkeypatch.setattr(ma, 'rl_driver_out', lambda pid: str(out))
  (out / 'state.json').write_text(json.dumps(dict(open=None)))
  assert ma.rl_waiting([str(out)])                         # live and no claim: waiting
  (out / 'state.json').write_text(json.dumps(dict(open=dict(name='c'))))
  assert not ma.rl_waiting([str(out)])                     # holds a claim
  (out / 'state.json').write_text('not json')
  assert not ma.rl_waiting([str(out)])                     # unreadable: not waiting
  (out / 'state.json').unlink()
  assert ma.rl_waiting([str(out)])                         # fresh driver, no state yet: waiting if live
  monkeypatch.setattr(ma, 'rl_driver_out', lambda pid: None)
  assert not ma.rl_waiting([str(out)])                     # no live driver


def test_yield_still_recovers_claims_and_settles_retries(world, monkeypatch):
  """While yielding (Codex c20261206-182104): a v6e-32 retry whose driver left a claim open is relaunched (that recovers
  the claim's slice); a v6e-32 retry at the launch limit still becomes failed instead of waiting in the queue."""
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  ma.tick.children = {}
  science_world(world)
  rec = []
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  a = args(max_concurrent=2, max_concurrent_v6e8=0, max_launches=3, yield_to='/x/rl')
  ma.tick(led, args(max_concurrent=2, max_concurrent_v6e8=0, max_launches=3), popen_rec(rec), lambda o: True)
  first, second = rec[0][0], rec[1][0]
  for lab in (first, second):   # both drivers exit without a result
    led.d[lab]['status'] = 'retry'
  pathlib.Path(led.d[first]['out_dir']).mkdir(parents=True, exist_ok=True)
  (pathlib.Path(led.d[first]['out_dir']) / 'state.json').write_text(json.dumps(dict(open=dict(name='c1'))))
  led.d[second]['launches'] = 3
  rec.clear()
  ma.tick(led, a, popen_rec(rec), lambda o: True, lambda outs: True)
  assert [l for l, *_ in rec] == [first]                     # the open claim is recovered despite the yield
  assert led.d[second]['status'] == 'failed'                 # settled, not held in the queue
  assert all(led.d[l]['status'] == 'pending' for l in led.d if l not in (first, second))   # new labels wait


def test_region_us_east5_reads_east5_supervisors_and_paths(world, monkeypatch):
  tmp, runs = world
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'REGION', ma.REGION)
  monkeypatch.setattr(ma, 'BUCKET', ma.BUCKET)
  monkeypatch.setattr(ma, 'REGIONS', {'us-central1': ('rebecca_central1', tmp / 'evalmh'),
                                      'us-east5': ('rebecca_east5', tmp / 'evalmh' / 'east5')})
  d = runs / 'olmicro27b-sft-b20k-r075-us-east5'
  d.mkdir()
  (d / 'supervisor-status.json').write_text(json.dumps(dict(runs={'olmicro27b-sft-b20k-r075-lr4e-05': dict(
      lr=4e-5, save_steps='117,234,351', mpu=4, step=119, updates=351, status='PLACED', output='sft')})))
  ma.set_region('us-east5')
  assert (ma.REGION, ma.BUCKET, ma.BASE) == ('us-east5', 'rebecca_east5', tmp / 'evalmh' / 'east5')
  c = {x['label']: x for x in ma.candidates(runs)}
  # the old us-east5 r=1 supervisor (DONE, one save) and the r075 one; central1 runs are never read
  assert sorted(c) == ['sft-b20k-lr4e-05-ep1', 'sft-b20k-r075-lr4e-05-ep1']
  assert c['sft-b20k-r075-lr4e-05-ep1']['ckpt'] == \
      'gs://rebecca_east5/olmicro-label-budget/sft/olmicro27b-sft-b20k-r075-lr4e-05/checkpoints/468/model_params'
  assert [x['label'] for x in ma.candidates(runs, {'b20k-r075'})] == ['sft-b20k-r075-lr4e-05-ep1']
  sha = c['sft-b20k-r075-lr4e-05-ep1']['sha12']
  assert ma.prefix('v6e32', sha, 'x') == f'gs://rebecca_east5/olmicro-label-budget/eval/{sha}-v6e32/x'
  assert ma.out_dir_for('v6e32', 'x') == tmp / 'evalmh' / 'east5' / 'x'
  ma.BASE.mkdir()
  monkeypatch.setattr(ma.tick, 'children', {}, raising=False)
  rec = []
  led = ma.Ledger(ma.BASE / 'auto-ledger.json')
  ma.tick(led, args(families='b20k-r075'), popen_rec(rec), lambda o: True, lambda outs: False)
  assert [l for l, *_ in rec] == ['sft-b20k-r075-lr4e-05-ep1']
  e = led.d['sft-b20k-r075-lr4e-05-ep1']
  assert e['out'].startswith('gs://rebecca_east5/') and e['out_dir'] == str(tmp / 'evalmh' / 'east5' / 'sft-b20k-r075-lr4e-05-ep1')
  assert 'sft-b20k-lr4e-05-ep1' not in led.d   # outside --families: never registered
  # an entry left by an earlier, wider scan is not launched under a narrower --families
  led.d['sft-b20k-lr4e-05-ep1'] = dict(c['sft-b20k-lr4e-05-ep1'], status='pending', launches=0, backend=None, out=None,
                                       out_dir=None, found=0)
  rec.clear()
  ma.tick(led, args(families='b20k-r075', max_concurrent=4), popen_rec(rec), lambda o: True, lambda outs: False)
  assert rec == [] and led.d['sft-b20k-lr4e-05-ep1']['status'] == 'pending'
  # ... unless its last driver left a claim open: the relaunch recovers it (Codex c20261213-081851)
  od = tmp / 'evalmh' / 'east5' / 'old'
  od.mkdir()
  (od / 'state.json').write_text(json.dumps(dict(open=dict(name='c9'))))
  led.d['sft-b20k-lr4e-05-ep1'].update(status='retry', backend='v6e32', out='o', out_dir=str(od), launches=1,
                                       sha12=c['sft-b20k-lr4e-05-ep1']['sha12'], data='')
  ma.tick(led, args(families='b20k-r075', max_concurrent=4), popen_rec(rec), lambda o: True, lambda outs: False)
  assert [l for l, *_ in rec] == ['sft-b20k-lr4e-05-ep1']


def test_east5_needs_families(monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['mh_auto_eval.py', '--region', 'us-east5', '--families', ',', '--once'])
  with pytest.raises(SystemExit):
    ma.main()


def test_launch_passes_the_region(tmp_path, monkeypatch):
  seen = {}
  monkeypatch.setattr(ma.subprocess, 'Popen', lambda cmd, **kw: seen.update(cmd=cmd) or types.SimpleNamespace(pid=1))
  monkeypatch.setattr(ma, 'REGION', 'us-east5')
  e = dict(label='sft-b20k-r075-lr4e-05-ep1', ckpt='gs://rebecca_east5/c', out='gs://rebecca_east5/o', data='',
           backend='v6e32', sha12='bfa94f857fc4')
  ma.launch(e, tmp_path / 'o')
  i = seen['cmd'].index('--region')
  assert seen['cmd'][i + 1] == 'us-east5'



IDLE = lambda region: ['rebecca-x-v6e32']  # noqa: E731
NONE_IDLE = lambda region: []  # noqa: E731


def stranded_v6e8(world, monkeypatch, launched_ago=3 * 3600):
  """One science label running on v6e-8 for launched_ago seconds, its driver alive with no claim (state says so)."""
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  monkeypatch.setattr(ma.tick, 'children', {}, raising=False)
  science_world(world, n=1)
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  rec = []
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=1, prefer='v6e8'), popen_rec(rec), lambda o: True)
  (label,) = [l for l, *_ in rec]
  e = led.d[label]
  assert e['backend'] == 'v6e8' and e['status'] == 'running'
  e['launched'] = ma.time.time() - launched_ago
  pathlib.Path(e['out_dir']).mkdir(parents=True, exist_ok=True)
  (pathlib.Path(e['out_dir']) / 'state.json').write_text(json.dumps(dict(open=None)))
  return led, label, e


def move_args(**kw):
  return args(**dict(dict(max_concurrent=1, max_concurrent_v6e8=1, move_after_h=2), **kw))


def test_stranded_v6e8_label_retires_then_moves_to_v6e32(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  old_out, out8 = e['out'], pathlib.Path(e['out_dir'])
  alive = {e['out_dir']}
  rec = []
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  assert (out8 / ma.RETIRE).exists() and led.d[label]['retiring'] and rec == []   # asked, not killed
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  assert rec == [] and led.d[label]['backend'] == 'v6e8'                            # still running: wait
  # the driver stops itself at its safe point
  token = f"{led.d[label]['retiring']:.0f}"
  assert (out8 / ma.RETIRE).read_text().split()[0] == token
  (out8 / 'driver.log').write_text(f'2026-12-13T16:00:00Z STOP retire: {token} (RETIRE asks this driver to stop)\n')
  alive.clear()
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  e = led.d[label]
  assert e['backend'] == 'v6e32' and e['moved_from'] == old_out and e['launches'] == 2 and 'retiring' not in e
  assert rec[0][:2] == (label, 'v6e32') and '-v6e32/' in rec[0][2] and rec[0][3] == str(ma.out_dir_for('v6e32', label))
  assert not (out8 / ma.RETIRE).exists()


def test_stranded_v6e8_not_asked_when_it_should_wait(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  out8 = pathlib.Path(e['out_dir'])
  def run(a, idle=IDLE, yielding=False):
    ma.tick(led, a, popen_rec([]), lambda o: True, lambda outs: yielding, idle)
    assert not (out8 / ma.RETIRE).exists() and led.d[label]['backend'] == 'v6e8', a
  run(move_args(move_after_h=0))                      # off
  run(move_args(move_after_h=5))                      # not waiting that long yet
  run(move_args(max_concurrent=0))                    # no v6e-32 place in the ledger
  run(move_args(), idle=NONE_IDLE)                    # no idle v6e-32 TPU in the region
  run(move_args(yield_to='/x/rl'), yielding=True)     # v6e-32 goes to RL-Zero first
  run(move_args(skip=label))                          # its relaunch would be skipped
  run(move_args(families='b20k'))                     # outside --families
  run(move_args(max_launches=1))                      # at the launch limit
  (out8 / 'state.json').write_text('{partial')
  run(move_args())                                    # state unreadable: claim not known to be free
  (out8 / 'state.json').write_text(json.dumps(dict(open=dict(name='c1'))))
  run(move_args())                                    # holds a claim


def test_recent_release_restarts_the_wait(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  t = ma.time.gmtime(ma.time.time() - 600)
  (pathlib.Path(e['out_dir']) / 'driver.log').write_text(
      ma.time.strftime('%Y-%m-%dT%H:%M:%SZ', t) + ' released x (LOST)\n')
  assert ma.time.time() - ma.waiting_since(led.d[label]) < 700
  ma.tick(led, move_args(), popen_rec([]), lambda o: True, lambda outs: False, IDLE)
  assert 'retiring' not in led.d[label]
  # an older driver's release line on a reused out dir never predates the latest launch
  (pathlib.Path(e['out_dir']) / 'driver.log').write_text('2020-01-01T00:00:00Z x ended: lost\n')
  assert ma.waiting_since(led.d[label]) == led.d[label]['launched']


def test_driver_that_stops_otherwise_is_settled_as_usual(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  out8 = pathlib.Path(e['out_dir'])
  alive = {e['out_dir']}
  rec = []
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label]['retiring']
  # it claimed a slice before reaching the safe point, then lost it, and exited with the claim open
  (out8 / 'driver.log').write_text('2026-12-13T16:00:00Z STOP: remote work not confirmed stopped; claim left open\n')
  (out8 / 'state.json').write_text(json.dumps(dict(open=dict(name='c9'))))
  alive.clear()
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label]['backend'] == 'v6e8' and [r[:2] for r in rec] == [(label, 'v6e8')]   # relaunched: recovers c9
  assert not (out8 / ma.RETIRE).exists() and 'retiring' not in led.d[label]


def test_retire_request_withdrawn_after_the_limit(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  ma.tick(led, move_args(), popen_rec([]), lambda o: True, lambda outs: False, IDLE)
  led.d[label]['retiring'] -= ma.RETIRE_MAX_S + 1
  ma.tick(led, move_args(), popen_rec([]), lambda o: True, lambda outs: False, IDLE)
  assert 'retiring' not in led.d[label] and not (pathlib.Path(e['out_dir']) / ma.RETIRE).exists()
  assert led.d[label]['retire_withdrawn']                           # not asked again in the same tick
  ma.tick(led, move_args(), popen_rec([]), lambda o: True, lambda outs: False, IDLE)
  assert 'retiring' not in led.d[label]                             # nor later, until it is relaunched


def test_idle_v6e32_reads_a_fresh_snapshot_only(tmp_path, monkeypatch):
  sd = tmp_path / 'state'
  sd.mkdir()
  cfg = tmp_path / 'config.json'
  cfg.write_text(json.dumps(dict(state_dir=str(sd))))
  monkeypatch.setenv('HARNESS_CONFIG', str(cfg))
  monkeypatch.setenv('HARNESS_STATE_DIR', str(sd))
  rows = [dict(name='a', accelerator='v6e-32', zone='us-central1-b', use='idle', health='HEALTHY'),
          dict(name='b', accelerator='v6e-32', zone='us-central1-b', use='busy'),
          dict(name='c', accelerator='v6e-32', zone='us-central1-b', use='idle', owner='x'),
          dict(name='d', accelerator='v6e-8', zone='us-central1-b', use='idle'),
          dict(name='e', accelerator='v6e-32', zone='us-east5-b', use='idle'),
          dict(name='f', accelerator='v6e-32', zone='us-central1-b', use='idle', health='UNHEALTHY_MAINTENANCE')]
  now = ma.time.time()
  (sd / 'snapshot.json').write_text(json.dumps(dict(at=now, fleet=dict(rows=rows, errors={}, listed_at=now))))
  assert ma.idle_v6e32('us-central1') == ['a']
  assert ma.long_idle_v6e32('us-central1') == []                  # no idle_since: not known to be idle long
  rows2 = rows + [dict(name='g', accelerator='v6e-32', zone='us-central1-b', use='idle', idle_since=now - 3600),
                  dict(name='h', accelerator='v6e-32', zone='us-central1-b', use='idle', idle_since=now - 60)]
  (sd / 'snapshot.json').write_text(json.dumps(dict(at=now, fleet=dict(rows=rows2, errors={}, listed_at=now))))
  assert ma.long_idle_v6e32('us-central1') == ['g'] and ma.idle_v6e32('us-central1') == ['a', 'g', 'h']
  (sd / 'snapshot.json').write_text(json.dumps(dict(at=now - 7200, fleet=dict(rows=rows, errors={}, listed_at=now))))
  assert ma.idle_v6e32('us-central1') == []                       # an old snapshot is no evidence


def test_launch_clears_a_leftover_retire_request(tmp_path, monkeypatch):
  monkeypatch.setattr(ma.subprocess, 'Popen', lambda cmd, **kw: types.SimpleNamespace(pid=1))
  (tmp_path / 'o').mkdir()
  (tmp_path / 'o' / ma.RETIRE).write_text('x')
  ma.launch(dict(label='L', ckpt='c', out='o', data='', backend='v6e32', sha12='bfa94f857fc4'), tmp_path / 'o')
  assert not (tmp_path / 'o' / ma.RETIRE).exists()



def test_old_stop_line_does_not_rebind(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  out8 = pathlib.Path(e['out_dir'])
  alive = {e['out_dir']}
  ma.tick(led, move_args(), popen_rec([]), lambda o: o in alive, lambda outs: False, IDLE)
  (out8 / 'driver.log').write_text('2026-12-13T15:00:00Z STOP retire: 12345 (an earlier request)\n')
  alive.clear()
  rec = []
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label]['backend'] == 'v6e8'                            # not this request's answer: settled as usual


def test_answer_with_changed_settings_is_not_rebound(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  out8 = pathlib.Path(e['out_dir'])
  alive = {e['out_dir']}
  ma.tick(led, move_args(), popen_rec([]), lambda o: o in alive, lambda outs: False, IDLE)
  token = f"{led.d[label]['retiring']:.0f}"
  (out8 / 'driver.log').write_text(f'2026-12-13T16:00:00Z STOP retire: {token} (x)\n')
  alive.clear()
  ma.tick(led, move_args(skip=label), popen_rec([]), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label]['backend'] == 'v6e8' and 'moved_from' not in led.d[label]


def test_fresh_driver_without_state_file_can_retire(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  (pathlib.Path(e['out_dir']) / 'state.json').unlink()
  ma.tick(led, move_args(), popen_rec([]), lambda o: True, lambda outs: False, IDLE)
  assert led.d[label].get('retiring')


def test_claim_recovery_goes_first_within_the_limit(world, monkeypatch):
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  monkeypatch.setattr(ma.tick, 'children', {}, raising=False)
  science_world(world, n=3)
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  rec = []
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=3, prefer='v6e8'), popen_rec(rec), lambda o: True)
  a, b, c = sorted(led.d)
  for l in (a, b):
    led.d[l]['status'] = 'retry'
  pathlib.Path(led.d[b]['out_dir']).mkdir(parents=True, exist_ok=True)
  (pathlib.Path(led.d[b]['out_dir']) / 'state.json').write_text(json.dumps(dict(open=dict(name='c1'))))
  led.d[c]['status'] = 'done'
  rec.clear()
  # one v6e-8 place free: b (claim open) takes it before the older retry a
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=1, prefer='v6e8'), popen_rec(rec), lambda o: True,
          lambda outs: False, IDLE)
  assert [r[0] for r in rec] == [b] and led.d[a]['status'] == 'retry'
  # no place free: the limit holds for a recovery too
  led.d[a]['status'] = 'running'
  led.d[b]['status'] = 'retry'
  rec.clear()
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=1, prefer='v6e8'), popen_rec(rec), lambda o: True,
          lambda outs: False, IDLE)
  assert rec == []


def test_idle_v6e32_needs_a_fresh_listing_and_board(tmp_path, monkeypatch):
  sd = tmp_path / 'state'
  sd.mkdir()
  (tmp_path / 'config.json').write_text(json.dumps(dict(state_dir=str(sd))))
  monkeypatch.setenv('HARNESS_CONFIG', str(tmp_path / 'config.json'))
  monkeypatch.setenv('HARNESS_STATE_DIR', str(sd))
  rows = [dict(name='a', accelerator='v6e-32', zone='us-central1-b', use='idle', health='HEALTHY')]
  now = ma.time.time()
  def snap(**kw):
    d = dict(at=now, fleet=dict(rows=rows, errors={}, listed_at=now), errors={})
    d.update(kw)
    (sd / 'snapshot.json').write_text(json.dumps(d))
  snap()
  assert ma.idle_v6e32('us-central1') == ['a']
  snap(fleet=dict(rows=rows, errors={}, listed_at=now - 7200))
  assert ma.idle_v6e32('us-central1') == []                       # an old listing
  snap(errors=dict(board='jobman down'))
  assert ma.idle_v6e32('us-central1') == []                       # claims unknown
  (sd / 'snapshot.json').write_text('[]')
  assert ma.idle_v6e32('us-central1') == []                       # wrong shape: no move, no crash



def test_outstanding_retire_holds_a_v6e32_place(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  science_world(world, n=2)   # a second checkpoint appears: a new v6e-32 label
  rec = []
  ma.tick(led, move_args(prefer='v6e32'), popen_rec(rec), lambda o: True, lambda outs: False, IDLE)
  assert led.d[label].get('retiring') and rec == []   # the only v6e-32 place waits for the label being moved
  assert (pathlib.Path(e['out_dir']) / ma.RETIRE).read_text().split()[0] == f"{led.d[label]['retiring']:.0f}"
  assert not (pathlib.Path(e['out_dir']) / (ma.RETIRE + '.tmp')).exists()



def test_acknowledged_request_is_never_withdrawn(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  out8 = pathlib.Path(e['out_dir'])
  alive = {e['out_dir']}
  ma.tick(led, move_args(), popen_rec([]), lambda o: o in alive, lambda outs: False, IDLE)
  led.d[label]['retiring'] -= ma.RETIRE_MAX_S + 1   # past the limit, but already answered and still exiting
  token = f"{led.d[label]['retiring']:.0f}"
  (out8 / 'driver.log').write_text(f'2026-12-13T16:00:00Z STOP retire: {token} (x)\n')
  ma.tick(led, move_args(), popen_rec([]), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label].get('retiring') and 'retire_withdrawn' not in led.d[label]
  alive.clear()
  rec = []
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label]['backend'] == 'v6e32' and [r[:2] for r in rec] == [(label, 'v6e32')]


def test_no_retire_request_while_a_claim_recovery_waits(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  science_world(world, n=2)
  ma.tick(led, args(max_concurrent=0, max_concurrent_v6e8=1, prefer='v6e32'), popen_rec([]), lambda o: True,
          lambda outs: False, NONE_IDLE)      # registers the second label without launching it
  other = [l for l in led.d if l != label][0]
  led.d[other].update(status='retry', backend='v6e32', out='o', sha12=led.d[label]['sha12'], data=led.d[label]['data'],
                      out_dir=str(world[0] / 'evalmh' / 'other'), launches=1)
  pathlib.Path(led.d[other]['out_dir']).mkdir(parents=True)
  (pathlib.Path(led.d[other]['out_dir']) / 'state.json').write_text(json.dumps(dict(open=dict(name='c1'))))
  rec = []
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o == e['out_dir'], lambda outs: False, IDLE)
  assert 'retiring' not in led.d[label] and [r[0] for r in rec] == [other]


def test_late_answer_to_a_withdrawn_request_still_moves(world, monkeypatch):
  led, label, e = stranded_v6e8(world, monkeypatch)
  out8 = pathlib.Path(e['out_dir'])
  alive = {e['out_dir']}
  ma.tick(led, move_args(), popen_rec([]), lambda o: o in alive, lambda outs: False, IDLE)
  led.d[label]['retiring'] -= ma.RETIRE_MAX_S + 1
  token = f"{led.d[label]['retiring']:.0f}"
  ma.tick(led, move_args(), popen_rec([]), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label]['retire_withdrawn']                       # withdrawn: no answer yet
  # the driver had read the token just before: it answers it and exits
  (out8 / 'driver.log').write_text(f'2026-12-13T16:00:00Z STOP retire: {token} (x)\n')
  alive.clear()
  rec = []
  ma.tick(led, move_args(), popen_rec(rec), lambda o: o in alive, lambda outs: False, IDLE)
  assert led.d[label]['backend'] == 'v6e32' and [r[:2] for r in rec] == [(label, 'v6e32')]


@pytest.mark.parametrize('withdrawn', [False, True])
def test_exit_between_the_two_checks_is_still_a_move(world, monkeypatch, withdrawn):
  led, label, e = stranded_v6e8(world, monkeypatch)
  out8 = pathlib.Path(e['out_dir'])
  ma.tick(led, move_args(), popen_rec([]), lambda o: True, lambda outs: False, IDLE)
  if withdrawn:
    led.d[label]['retiring'] -= ma.RETIRE_MAX_S + 1
    token = f"{led.d[label]['retiring']:.0f}"
    ma.tick(led, move_args(), popen_rec([]), lambda o: True, lambda outs: False, IDLE)
    assert led.d[label]['retire_withdrawn']
  else:
    token = f"{led.d[label]['retiring']:.0f}"
  (out8 / 'driver.log').write_text(f'2026-12-13T16:00:00Z STOP retire: {token} (x)\n')
  calls = []
  def alive(o):   # alive at the retire check, dead by the ordinary settlement in the same tick
    calls.append(o)
    return len(calls) == 1
  rec = []
  ma.tick(led, move_args(), popen_rec(rec), alive, lambda outs: False, IDLE)
  assert led.d[label]['backend'] == 'v6e8' and led.d[label]['status'] == 'running' and rec == []   # left for next tick
  ma.tick(led, move_args(), popen_rec(rec), lambda o: False, lambda outs: False, IDLE)
  assert led.d[label]['backend'] == 'v6e32' and [r[:2] for r in rec] == [(label, 'v6e32')]


def test_waiting_training_holds_new_v6e32_evals(world, monkeypatch):
  """User 2026-12-13: evals take the slots left after training. A waiting SFT/RL job in the region stops new v6e-32
  launches (v6e-8 still starts); with nothing waiting the next tick launches on v6e-32."""
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  ma.tick.children = {}
  science_world(world)
  rec, alive, seen = [], set(), []
  led = ma.Ledger(world[0] / 'evalmh' / 'l.json')
  pop = popen_rec(rec)

  def popen(e, out_dir):
    alive.add(str(out_dir))
    return pop(e, out_dir)
  is_alive = lambda o: str(o) in alive
  waiting = [2]
  monkeypatch.setattr(ma, 'training_waiting', lambda region: seen.append(region) or waiting[0])
  a = args(max_concurrent=2, max_concurrent_v6e8=1)
  ma.tick(led, a, popen, is_alive, lambda outs: False)
  assert seen == [ma.REGION] and [b for _, b, _, _ in rec] == ['v6e8']
  waiting[0] = 0
  ma.tick(led, a, popen, is_alive, lambda outs: False)
  assert [b for _, b, _, _ in rec[1:]] == ['v6e32', 'v6e32']
  # a failing check never blocks evals
  ma.tick.children = {}
  rec2 = []
  led2 = ma.Ledger(world[0] / 'evalmh' / 'l2.json')

  def boom(region):
    raise OSError('proc')
  ma.tick(led2, args(max_concurrent=1), popen_rec(rec2), lambda o: False, lambda outs: False, train_wait=boom)
  assert [b for _, b, _, _ in rec2] == ['v6e32']
  # a v6e-32 idle 30+ min while training "waits": the waiter is not claiming, so evals may take it
  ma.tick.children = {}
  rec3 = []
  led3 = ma.Ledger(world[0] / 'evalmh' / 'l3.json')
  ma.tick(led3, args(max_concurrent=3), popen_rec(rec3), lambda o: False, lambda outs: False,
          train_wait=lambda r: 3, idle_long=lambda r: ['tpu-a'])
  assert [b for _, b, _, _ in rec3] == ['v6e32']                   # one long-idle slice: one launch, not three


def test_training_waiting_counts_only_rl_drivers(monkeypatch):
  import rl_auto_eval as ra  # pylint: disable=import-outside-toplevel
  scripts = {'1': 'rl_driver.py', '2': 'mh_eval_driver.py', '3': 'eval_driver.py', '4': None}
  monkeypatch.setattr(ma, '_script', scripts.get)
  got = {}
  monkeypatch.setattr(ra, 'waiting_for', lambda region, acc, pids=None: got.update(r=region, a=acc, p=pids) or 1)

  class P:   # a fake /proc listing
    def __init__(self, n):
      self.name = n
  monkeypatch.setattr(ma.pathlib.Path, 'iterdir', lambda self: iter([P(k) for k in scripts] + [P('self')]))
  assert ma.training_waiting('us-central1') == 1
  assert got == dict(r='us-central1', a='v6e-32', p=['1'])


def waiting_v6e32(world, monkeypatch):
  """One science label running on v6e-32, its driver alive with no claim (state says so)."""
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'LOCK_GRACE_S', -1)
  monkeypatch.setattr(ma.tick, 'children', {}, raising=False)
  science_world(world, n=1)
  led = ma.Ledger(world[0] / 'evalmh' / 'p.json')
  rec = []
  ma.tick(led, args(max_concurrent=1), popen_rec(rec), lambda o: True)
  (label,) = [l for l, *_ in rec]
  e = led.d[label]
  assert e['backend'] == 'v6e32' and e['status'] == 'running' and e['launches'] == 1
  pathlib.Path(e['out_dir']).mkdir(parents=True, exist_ok=True)
  (pathlib.Path(e['out_dir']) / 'state.json').write_text(json.dumps(dict(open=None)))
  return led, label, e


def test_waiting_eval_driver_is_parked_while_training_waits(world, monkeypatch):
  """Training first: a v6e-32 eval driver holding no claim is asked to stop at its safe point; its exit becomes a
  retry on the same prefix with the launch refunded, held while training waits, relaunched once nothing waits."""
  led, label, e = waiting_v6e32(world, monkeypatch)
  out, out_dir = e['out'], pathlib.Path(e['out_dir'])
  alive, rec, waiting = {e['out_dir']}, [], [1]
  tick = lambda: ma.tick(led, args(max_concurrent=1), popen_rec(rec), lambda o: o in alive, lambda outs: False,
                         train_wait=lambda r: waiting[0])
  tick()
  e = led.d[label]
  assert (out_dir / ma.RETIRE).exists() and e['retire_kind'] == 'park' and rec == []
  token = f"{e['retiring']:.0f}"
  (out_dir / 'driver.log').write_text(f'2026-12-13T22:00:00Z STOP retire: {token} (RETIRE asks this driver to stop)\n')
  alive.clear()
  tick()
  e = led.d[label]
  assert e['status'] == 'retry' and e['launches'] == 0 and e['backend'] == 'v6e32' and e['out'] == out
  assert 'retiring' not in e and 'retire_kind' not in e and rec == []          # held: training still waits
  waiting[0] = 0
  tick()
  assert rec == []                                                            # cooldown after a park
  led.d[label]['parked_at'] -= ma.PARK_COOLDOWN_S
  tick()
  assert rec and rec[0][:3] == (label, 'v6e32', out) and led.d[label]['launches'] == 1


def test_park_republishes_a_lost_marker_and_holds_no_extra_place(world, monkeypatch):
  led, label, e = waiting_v6e32(world, monkeypatch)
  out_dir = pathlib.Path(e['out_dir'])
  a = args(max_concurrent=2)
  ma.tick(led, a, popen_rec([]), lambda o: True, lambda outs: False, train_wait=lambda r: 1)
  assert led.d[label]['retire_kind'] == 'park'
  (out_dir / ma.RETIRE).unlink()                                               # a write cut short
  ma.tick(led, a, popen_rec([]), lambda o: True, lambda outs: False, train_wait=lambda r: 1)
  assert (out_dir / ma.RETIRE).read_text().split()[0] == f"{led.d[label]['retiring']:.0f}"
  # training no longer waits: the other free v6e-32 place is usable (the park reserves none)
  science_world(world, n=2)                                                    # a second checkpoint to evaluate
  rec = []
  ma.tick(led, a, popen_rec(rec), lambda o: True, lambda outs: False, train_wait=lambda r: 0)
  assert [b for _, b, _, _ in rec] == ['v6e32'] and rec[0][0] != label


def test_eval_driver_with_a_claim_is_never_parked(world, monkeypatch):
  led, label, e = waiting_v6e32(world, monkeypatch)
  out_dir = pathlib.Path(e['out_dir'])
  (out_dir / 'state.json').write_text(json.dumps(dict(open=dict(name='c1'))))
  ma.tick(led, args(max_concurrent=1), popen_rec([]), lambda o: True, lambda outs: False, train_wait=lambda r: 2)
  assert not (out_dir / ma.RETIRE).exists() and 'retiring' not in led.d[label]
  # nor with a long-idle slice in the region (the valve), nor when nothing waits
  (out_dir / 'state.json').write_text(json.dumps(dict(open=None)))
  ma.tick(led, args(max_concurrent=1), popen_rec([]), lambda o: True, lambda outs: False, train_wait=lambda r: 2,
          idle_long=lambda r: ['t'])
  ma.tick(led, args(max_concurrent=1), popen_rec([]), lambda o: True, lambda outs: False, train_wait=lambda r: 0)
  assert not (out_dir / ma.RETIRE).exists() and 'retiring' not in led.d[label]


def test_park_cooldown_never_delays_a_claim_recovery(world, monkeypatch):
  led, label, e = waiting_v6e32(world, monkeypatch)
  e.update(status='retry', parked_at=ma.time.time())
  (pathlib.Path(e['out_dir']) / 'state.json').write_text(json.dumps(dict(open=dict(name='c1'))))
  rec = []
  ma.tick(led, args(max_concurrent=1), popen_rec(rec), lambda o: False, lambda outs: False, train_wait=lambda r: 1)
  assert [l for l, *_ in rec] == [label] and 'parked_at' not in led.d[label]


def labels_world(world, monkeypatch, n=2):
  """A --labels-file with n labels in us-east5, each with its own protocol dir; BASE is a separate ledger dir."""
  tmp, _ = world
  monkeypatch.setattr(ma, 'log', lambda m: None)
  monkeypatch.setattr(ma, 'REGION', 'us-east5')
  monkeypatch.setattr(ma, 'BUCKET', 'rebecca_east5')
  labels = []
  for k in range(n):
    d = tmp / 'diff' / f'p{k}'
    d.mkdir(parents=True)
    (d / 'protocol.json').write_text(json.dumps(dict(schema='x', partition=k)))
    (d / 'benchmarks.jsonl').write_text('{}\n')
    labels.append(dict(label=f'base-difficulty-b20k-p{k}', ckpt='gs://rebecca_east5/base/0/items', data=str(d)))
  f = tmp / 'diff' / 'labels.json'
  f.write_text(json.dumps(dict(labels=labels)))
  monkeypatch.setattr(ma, 'LABELS_FILE', f)
  monkeypatch.setattr(ma, 'BASE', tmp / 'diffbase')
  (tmp / 'diffbase').mkdir()
  return tmp, f, labels


def test_labels_file_candidates_and_launch(world, monkeypatch):
  tmp, f, labels = labels_world(world, monkeypatch)
  c = {x['label']: x for x in ma.candidates(tmp / 'runs')}   # the supervisors are not read in this mode
  assert sorted(c) == ['base-difficulty-b20k-p0', 'base-difficulty-b20k-p1']
  p0 = c['base-difficulty-b20k-p0']
  assert p0['data'] == labels[0]['data'] and p0['sha12'] == ma.proto_sha12(pathlib.Path(labels[0]['data']) / 'protocol.json')
  assert p0['sha12'] != c['base-difficulty-b20k-p1']['sha12']
  led = ma.Ledger(tmp / 'diffbase' / 'auto-ledger.json')
  rec = []
  ma.tick(led, args(max_concurrent=1, max_concurrent_v6e8=1), popen_rec(rec), lambda o: True, lambda outs: False)
  assert [(l, b) for l, b, *_ in rec] == [('base-difficulty-b20k-p0', 'v6e32'), ('base-difficulty-b20k-p1', 'v6e8')]
  assert rec[0][2] == f"gs://rebecca_east5/olmicro-label-budget/eval/{p0['sha12']}-v6e32/base-difficulty-b20k-p0"
  assert rec[0][3] == str(tmp / 'diffbase' / 'base-difficulty-b20k-p0')
  assert rec[1][3] == str(tmp / 'diffbase' / 'v6e8' / 'base-difficulty-b20k-p1')
  assert led.d['base-difficulty-b20k-p0']['data'] == labels[0]['data']
  # a relaunch checks the protocol on disk like any other label
  assert ma.relaunchable(led.d['base-difficulty-b20k-p0'], 'base-difficulty-b20k-p0', args(), set(), set())


def test_labels_file_launch_sets_the_eval_data(tmp_path, monkeypatch):
  seen = {}
  monkeypatch.setattr(ma.subprocess, 'Popen', lambda cmd, env=None, **kw: seen.update(cmd=cmd, env=env) or
                      types.SimpleNamespace(pid=1))
  e = dict(label='base-difficulty-b20k-p0', ckpt='gs://rebecca_east5/c', out='gs://rebecca_east5/o',
           data=str(tmp_path / 'p0'), backend='v6e32', sha12='3f6be6838717')
  ma.launch(e, tmp_path / 'o')
  assert seen['env']['OLMICRO_EVAL_DATA'] == str(tmp_path / 'p0')
  assert seen['cmd'][seen['cmd'].index('--protocol-sha12') + 1] == '3f6be6838717'


@pytest.mark.parametrize('bad', [
    dict(label='a b'), dict(ckpt='gs://rebecca_central1/base/0/items'), dict(data='/nonexistent'), 'repeat'])
def test_labels_file_rejects_bad_entries(world, monkeypatch, bad):
  _, f, labels = labels_world(world, monkeypatch)
  if bad == 'repeat':
    labels[1]['label'] = labels[0]['label']
  else:
    labels[0].update(bad)
  f.write_text(json.dumps(dict(labels=labels)))
  with pytest.raises(ValueError):
    ma.file_candidates(f)


@pytest.mark.parametrize('argv', [
    ['--labels-file', 'x.json'],                                   # without --base
    ['--base', 'd'],                                               # without --labels-file
    ['--labels-file', 'x.json', '--base', 'd', '--families', 'b20k']])
def test_labels_file_argument_checks(monkeypatch, argv):
  monkeypatch.setattr(sys, 'argv', ['mh_auto_eval.py', '--region', 'us-east5', *argv, '--once'])
  with pytest.raises(SystemExit):
    ma.main()


def test_labels_file_refuses_a_region_default_base(world, monkeypatch):
  tmp, f, _ = labels_world(world, monkeypatch)
  monkeypatch.setattr(ma, 'REGIONS', {'us-central1': ('rebecca_central1', tmp / 'evalmh'),
                                      'us-east5': ('rebecca_east5', tmp / 'evalmh' / 'east5')})
  monkeypatch.setattr(sys, 'argv', ['mh_auto_eval.py', '--region', 'us-east5', '--labels-file', str(f),
                                    '--base', str(tmp / 'evalmh' / 'east5'), '--once'])
  with pytest.raises(SystemExit):
    ma.main()


def test_bound_label_keeps_its_data_and_hash_when_the_file_changes(world, monkeypatch):
  tmp, f, labels = labels_world(world, monkeypatch, n=1)
  led = ma.Ledger(tmp / 'diffbase' / 'auto-ledger.json')
  rec = []
  ma.tick(led, args(max_concurrent=1), popen_rec(rec), lambda o: True, lambda outs: False)
  e = led.d['base-difficulty-b20k-p0']
  old = (e['data'], e['sha12'], e['out'])
  nd = tmp / 'diff' / 'other'
  nd.mkdir()
  (nd / 'protocol.json').write_text(json.dumps(dict(schema='y')))
  (nd / 'benchmarks.jsonl').write_text('{}\n')
  labels[0]['data'] = str(nd)
  f.write_text(json.dumps(dict(labels=labels)))
  e.update(status='retry')
  ma.tick(led, args(max_concurrent=1), popen_rec(rec), lambda o: False, lambda outs: False)
  assert len(rec) == 2 and (e['data'], e['sha12'], e['out']) == old
