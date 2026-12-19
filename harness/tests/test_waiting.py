"""Waiting drivers and supervisors, idle-TPU fits for them, and the stranded_wait event. No /proc of this machine is
read: a fake /proc tree is built under tmp_path."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hxlib import monitor, store, waiting  # noqa: E402
from test_monitor import env, snap  # noqa: E402,F401  pylint: disable=unused-import

PY = '/usr/bin/python3.10'


def test_parse_driver_forms():
  p = waiting.parse_driver([PY, 'rl_driver.py', '/s', 'out/rl', '--run', 'r1', '--region', 'us-east5', '--accs', 'v6e-32,v5p-64'], '/w')
  assert p == ('rl', '/w/out/rl', 'us-east5', ['v5p-64', 'v6e-32'], 'r1')
  # interpreter options, absolute OUT, script defaults (eval_driver: us-east5, v6e-8 and v5p-8)
  p = waiting.parse_driver([PY, '-u', '/t/eval_driver.py', '/s', '/a/o', '--label', 'L'], '/w')
  assert p == ('eval', '/a/o', 'us-east5', ['v5p-8', 'v6e-8'], 'L')
  # the multi-host eval runs on v6e-32 whatever --accs says; --region=... form
  p = waiting.parse_driver([PY, 'mh_eval_driver.py', '/s', '/o', '--label', 'M', '--region=us-central1', '--accs', 'v6e-8'], '/w')
  assert p == ('mh_eval', '/o', 'us-central1', ['v6e-32'], 'M')
  assert waiting.parse_driver(['/bin/bash', 'rl_driver.py', '/s', '/o'], '/w') is None         # not an interpreter
  assert waiting.parse_driver([PY, 'other.py', 'rl_driver.py', '/s', '/o'], '/w') is None      # another script first
  assert waiting.parse_driver([PY, 'rl_driver.py', '/s'], '/w') is None                        # no OUT
  assert waiting.parse_driver([PY, 'rl_driver.py', '/s', '--run', 'x'], '/w') is None          # OUT missing
  assert waiting.parse_driver([PY, 'mh_auto_eval.py', '--region', 'us-east5'], '/w') is None   # the watcher itself


def fake_proc(tmp_path, procs, btime=1_000_000.0, hz=None):
  """procs: {pid: (argv, cwd, start_ticks)}."""
  hz = hz or os.sysconf('SC_CLK_TCK')
  proc = tmp_path / 'proc'
  proc.mkdir()
  (proc / 'stat').write_text(f'cpu 1 2 3\nbtime {int(btime)}\n')
  for pid, (argv, cwd, ticks) in procs.items():
    d = proc / str(pid)
    d.mkdir()
    (d / 'cmdline').write_bytes(('\0'.join(argv) + '\0').encode())
    os.symlink(cwd, d / 'cwd')
    fields = ['S'] + ['0'] * 18 + [str(ticks)] + ['0'] * 10   # field 22 (start time) is fields[19] after ') '
    (d / 'stat').write_text(f'{pid} (python3 (x)) ' + ' '.join(fields) + '\n')
  return proc, btime, hz


def test_drivers_from_a_fake_proc(tmp_path):
  outs = {k: tmp_path / k for k in ('a', 'b', 'c', 'd')}
  for o in outs.values():
    o.mkdir()
  (outs['a'] / 'state.json').write_text(json.dumps(dict(open=None)))
  (outs['a'] / 'driver.log').write_text('2026-12-13T12:00:00Z claimed x\n2026-12-13T12:51:57Z released x (LOST)\n'
                                        '2026-12-13T12:51:57Z x ended: lost; released=True\n2026-12-13T13:00:00Z wake: y\n')
  (outs['b'] / 'state.json').write_text(json.dumps(dict(open=dict(name='c1'))))   # holds a claim: busy
  (outs['c'] / 'state.json').write_text('{not json')                               # being rewritten: skipped this poll
  # d: no state.json and no log yet: waiting since the earliest of its processes started
  hz = os.sysconf('SC_CLK_TCK')
  proc, btime, _ = fake_proc(tmp_path, {
      11: ([PY, 'eval_driver.py', '/s', str(outs['a']), '--label', 'A', '--region', 'us-central1', '--accs', 'v6e-8'], '/', 5 * hz),
      12: ([PY, 'rl_driver.py', '/s', str(outs['b']), '--run', 'B'], '/', 5 * hz),
      13: ([PY, 'rl_driver.py', '/s', str(outs['c']), '--run', 'C'], '/', 5 * hz),
      14: ([PY, 'mh_eval_driver.py', '/s', 'd', '--label', 'D', '--region', 'us-east5'], str(tmp_path), 200 * hz),
      15: ([PY, '-u', 'mh_eval_driver.py', '/s', 'd', '--label', 'D', '--region', 'us-east5'], str(tmp_path), 100 * hz),
      16: (['/bin/sleep', '100'], '/', 1)})
  got = {j['name']: j for j in waiting.drivers(proc, now=2_000_000_000.0)}
  assert sorted(got) == ['A', 'D']
  assert got['A']['waiting_since'] == 1_797_166_317.0   # 2026-12-13T12:51:57Z, the last release/end line
  assert got['A']['accs'] == ['v6e-8'] and got['A']['region'] == 'us-central1'
  assert got['D']['pids'] == [14, 15] and got['D']['waiting_since'] == btime + 100   # one job per OUT
  assert got['D']['accs'] == ['v6e-32']


def test_waiting_since_never_in_the_future(tmp_path):
  o = tmp_path / 'o'
  o.mkdir()
  (o / 'driver.log').write_text('2030-01-01T00:00:00Z x ended: lost\n')
  proc, _, hz = fake_proc(tmp_path, {21: ([PY, 'rl_driver.py', '/s', str(o), '--run', 'R'], '/', 1)})
  (j,) = waiting.drivers(proc, now=1_800_000_000.0)
  assert j['waiting_since'] == 1_800_000_000.0


def row(name, acc, zone='us-central1-b', use='idle', idle_since=0.0, owner=None):
  return dict(name=name, accelerator=acc, zone=zone, use=use, idle_since=idle_since, owner=owner, resource_id=f'q:{name}')


def drv(name='ev', accs=('v6e-8',), region='us-central1', since=0.0, kind='eval'):
  return dict(kind=kind, out=f'/o/{name}', name=name, region=region, accs=list(accs), pids=[1], waiting_since=since)


def test_stranded_rules():
  now, wait_s, idle_s = 10_000.0, 1800, 600
  rows = [row('t32', 'v6e-32'), row('t4', 'v4-8', zone='us-central1-b'), row('e32', 'v6e-32', zone='us-east5-b')]
  (j, idle), = waiting.stranded([drv()], rows, now, wait_s, idle_s, ignore_acc=('v4-8',))
  assert j['name'] == 'ev' and idle == {'v6e-32': ['t32']}                               # same region only; v4-8 ignored
  assert waiting.stranded([drv(since=now - 60)], rows, now, wait_s, idle_s) == []        # not waiting long enough
  assert waiting.stranded([drv(accs=('v6e-8', 'v6e-32'))], rows, now, wait_s, idle_s) == []   # a type of its own is idle
  assert waiting.stranded([drv(accs=())], rows, now, wait_s, idle_s) == []               # takes any type
  young = [row('t32', 'v6e-32', idle_since=now - 60)]
  assert waiting.stranded([drv()], young, now, wait_s, idle_s) == []                      # idle only a minute
  owned = [row('t32', 'v6e-32', owner='other-exp')]
  assert waiting.stranded([drv()], owned, now, wait_s, idle_s) == []                      # someone else's ACTIVE slot
  busy = [row('t32', 'v6e-32', use='busy')]
  assert waiting.stranded([drv()], busy, now, wait_s, idle_s) == []


def test_fits_and_supervisors():
  ok, why = waiting.fits(drv(), row('t8', 'v6e-8'))
  assert ok and why == 'fits'
  ok, why = waiting.fits(drv(), row('t32', 'v6e-32'))
  assert not ok and 'accelerator v6e-32' in why
  ok, why = waiting.fits(drv(), row('t8', 'v6e-8', owner='x'))
  assert not ok and 'ACTIVE experiment x' in why
  reg = {'s': dict(placement=dict(zones=['us-east5-b'], accelerators=['v6e-32']), expect_running=True),
         'g': dict(placement={}, expect_running=True)}
  runs = {'s': dict(phase='PENDING_CAPACITY', pool='waiting: no slice', age=60),
          'g': dict(phase='PENDING_CAPACITY', pool='gated: x', age=60)}
  dead = dict(runs, s=dict(runs['s'], age=10 * 86400))
  assert waiting.supervisors(reg, dead, {}, now=100.0) == []        # a supervisor that stopped long ago is not waiting
  state = {'old': 5.0}
  (j,) = waiting.supervisors(reg, runs, state, now=100.0)
  assert j['kind'] == 'supervisor' and j['regions'] == ['us-east5'] and j['waiting_since'] == 100.0
  assert state == {'s': 100.0}                                     # started now; a key no longer waiting is dropped
  (j,) = waiting.supervisors(reg, runs, state, now=200.0)
  assert j['waiting_since'] == 100.0                               # keeps its start while it waits


def fleet_snap(at, rows, drivers, errors=None):
  s = snap(at)
  s['fleet'] = dict(rows=rows, errors=errors or {}, listed_at=at)
  s['waiting_drivers'] = drivers
  return s


def test_watch_lists_drivers_in_idle_events_and_fires_stranded_once(env):  # noqa: F811
  t = 1_800_000_000.0
  rows = [row('t32', 'v6e-32', idle_since=t - 3600)]
  d8, d32, far = drv('ev8', since=t - 7200), drv('ev32', accs=('v6e-32',), since=t - 7200), drv('far', region='us-east5')
  _, ev = monitor.watch_once(now=t, snap=fleet_snap(t, rows, [d8, d32, far]))
  (idle,) = [e for e in ev if e['kind'] == 'idle_tpu']
  assert idle['data']['fits'] == ['driver:ev32'] and idle['data']['excluded'] == ['driver:ev8']   # other regions left out
  assert 'accelerator v6e-32' in idle['data']['reasons']['driver:ev8']
  (st,) = [e for e in ev if e['kind'] == 'stranded_wait']
  assert st['sev'] == 'action' and st['data']['job'] == 'ev8' and st['data']['idle'] == {'v6e-32': ['t32']}
  assert 'eval driver' in st['msg'] and 'Stranded waits' in st['msg']
  _, ev = monitor.watch_once(now=t + 600, snap=fleet_snap(t + 600, rows, [d8, d32, far]))
  assert not [e for e in ev if e['kind'] == 'stranded_wait']       # level-triggered: once while it lasts
  # a poll whose fleet listing failed keeps the condition instead of clearing it
  for k in range(3):
    _, ev = monitor.watch_once(now=t + 1200 + 600 * k, snap=fleet_snap(t + 1200 + 600 * k, rows, [d8], errors={'us-central1-b': 'x'}))
    assert not [e for e in ev if e['kind'] == 'cleared' and e['key'].startswith('stranded_wait:')]
  # the driver claims (no longer waiting): cleared after the debounce
  cleared = []
  for k in range(3):
    _, ev = monitor.watch_once(now=t + 3600 + 600 * k, snap=fleet_snap(t + 3600 + 600 * k, rows, []))
    cleared += [e for e in ev if e['kind'] == 'cleared' and e['key'].startswith('stranded_wait:')]
  assert len(cleared) == 1


def test_rl_driver_strands_with_notify_only_guidance(env):  # noqa: F811
  t = 1_800_000_000.0
  rl = drv('run1', accs=('v5p-64',), region='us-east5', kind='rl', since=t - 7200)
  _, ev = monitor.watch_once(now=t, snap=fleet_snap(t, [row('e32', 'v6e-32', zone='us-east5-b', idle_since=t - 3600)], [rl]))
  (st,) = [e for e in ev if e['kind'] == 'stranded_wait']
  assert 'never move it to another type' in st['msg']


def test_registered_supervisor_strands(env, tmp_path):  # noqa: F811
  t = 1_800_000_000.0
  reg_path = os.environ['HARNESS_EXPERIMENTS']
  reg = json.load(open(reg_path))
  reg['experiments']['e']['placement'] = dict(zones=['us-central1-b'], accelerators=['v6e-8'])
  json.dump(reg, open(reg_path, 'w'))
  def s(at):
    x = fleet_snap(at, [row('t32', 'v6e-32', idle_since=t - 7200)], [])
    x['runs']['e'].update(phase='PENDING_CAPACITY', pool='waiting: no v6e-8')
    return x
  _, ev = monitor.watch_once(now=t, snap=s(t))
  assert not [e for e in ev if e['kind'] == 'stranded_wait']       # its wait starts at the first poll that sees it
  _, ev = monitor.watch_once(now=t + 1800, snap=s(t + 1800))
  (st,) = [e for e in ev if e['kind'] == 'stranded_wait']
  assert st['data']['kind'] == 'supervisor' and st['data']['job'] == 'e'
  assert store.load_json(store.state_dir() / 'waiting-state.json') == {'e': t}



def test_release_line_without_ended_and_reused_out(tmp_path):
  o = tmp_path / 'o'
  o.mkdir()
  (o / 'driver.log').write_text('2026-12-13T12:00:00Z claimed x\n2026-12-13T15:47:29Z released x (LOST)\n')
  hz = os.sysconf('SC_CLK_TCK')
  proc, btime, _ = fake_proc(tmp_path, {31: ([PY, 'rl_driver.py', '/s', str(o), '--run', 'R'], '/', 10 * hz)},
                             btime=1_797_000_000.0)
  (j,) = waiting.drivers(proc, now=1_800_000_000.0)
  assert j['waiting_since'] == 1_797_176_849.0   # 15:47:29Z, a release line with no 'ended:' after it
  # a driver restarted on that OUT after those lines: its wait starts at its own start
  p2 = tmp_path / 'p2'
  p2.mkdir()
  proc2, _, _ = fake_proc(p2, {32: ([PY, 'rl_driver.py', '/s', str(o), '--run', 'R'], '/', 10 * hz)}, btime=1_797_500_000.0)
  (j,) = waiting.drivers(proc2, now=1_800_000_000.0)
  assert j['waiting_since'] == 1_797_500_010.0


def test_unreadable_proc_raises(tmp_path):
  import pytest  # pylint: disable=import-outside-toplevel
  with pytest.raises(OSError):
    waiting.drivers(tmp_path / 'no-proc')


def test_supervisor_own_slot_and_unhealthy_rows():
  now = 10_000.0
  sup = dict(kind='supervisor', out='s', name='s', regions=['us-east5'], zones=[], accs=['v6e-32'], waiting_since=0.0,
             jobman_experiment='mine')
  own = row('o32', 'v6e-32', zone='us-east5-b', owner='mine')
  other8 = row('o8', 'v6e-8', zone='us-east5-b')
  assert waiting.fits(sup, own)[0] and not waiting.fits(dict(sup, jobman_experiment='x'), own)[0]
  assert waiting.stranded([sup], [own, other8], now, 60, 60) == []          # its own slot fits: not stranded
  sick = dict(row('s32', 'v6e-32'), health='UNHEALTHY_MAINTENANCE')
  assert waiting.stranded([drv()], [sick], now, 60, 60) == []               # an unhealthy node is no alternative
  state = {'s': 'garbage'}
  reg = {'s': dict(placement=dict(zones=['us-east5-b'], accelerators=['v6e-32']), expect_running=True)}
  (j,) = waiting.supervisors(reg, {'s': dict(phase='PENDING_CAPACITY', pool='waiting: x', age=1)}, state, now=5.0)
  assert j['waiting_since'] == 5.0 and state == {'s': 5.0}                  # a bad stored value restarts the wait


def test_failed_zone_listing_neither_alerts_nor_clears(env):  # noqa: F811
  t = 1_800_000_000.0
  rows = [row('t32', 'v6e-32', idle_since=t - 3600)]
  d8 = drv('ev8', since=t - 7200)
  failed = {'us-central1-a': 'timeout'}
  _, ev = monitor.watch_once(now=t, snap=fleet_snap(t, rows, [d8], errors=failed))
  assert not [e for e in ev if e['kind'] == 'stranded_wait']               # its region's listing failed: not judged
  _, ev = monitor.watch_once(now=t + 600, snap=fleet_snap(t + 600, rows, [d8]))
  assert [e['kind'] for e in ev if e['kind'] == 'stranded_wait'] == ['stranded_wait']
  for k in range(3):   # region listing fails while it still waits: kept
    _, ev = monitor.watch_once(now=t + 1200 + 600 * k, snap=fleet_snap(t + 1200 + 600 * k, rows, [d8], errors=failed))
    assert not [e for e in ev if e['kind'] == 'cleared']
  cleared = []
  for k in range(3):   # a failure in another region does not hold a job that stopped waiting
    _, ev = monitor.watch_once(now=t + 4000 + 600 * k, snap=fleet_snap(t + 4000 + 600 * k, rows, [],
                                                                         errors={'us-east5-b': 'timeout'}))
    cleared += [e for e in ev if e['kind'] == 'cleared' and e['key'].startswith('stranded_wait:')]
  assert len(cleared) == 1


def test_v4_8_is_never_an_idle_alert(env):  # noqa: F811
  t = 1_800_000_000.0
  _, ev = monitor.watch_once(now=t, snap=fleet_snap(t, [row('v4', 'v4-8', zone='us-central2-b', idle_since=t - 7200)], []))
  assert not [e for e in ev if e['kind'] == 'idle_tpu']
