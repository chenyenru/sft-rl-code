import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hxlib import discovery, fleet, monitor, progress, store  # noqa: E402
from test_monitor import env, snap  # noqa: E402,F401  pylint: disable=unused-import


# ---- fleet

def tpu(name, zone='us-east5-b', acc='v6e-8', state='READY'):
  return dict(name=name, zone=zone, accelerator=acc, state=state, health='HEALTHY')


SLOTS = dict(tpu_resource={'rebecca-a': 'q:0', 'rebecca-b': 'q:1', 'rebecca-c': 'q:2'}, claimed={'q:0': 'exp-x'})


def test_classify_busy_idle_unmanaged_not_ready():
  listing = dict(at=1.0, tpus=[tpu('rebecca-a'), tpu('rebecca-b'), tpu('rebecca-z'), tpu('rebecca-c', state='CREATING')])
  idle = {}
  out = fleet.classify(listing, SLOTS, now=100.0, idle_state=idle)
  use = {r['name']: r['use'] for r in out['rows']}
  assert use == {'rebecca-a': 'busy', 'rebecca-b': 'idle', 'rebecca-z': 'unmanaged', 'rebecca-c': 'not_ready'}
  assert (out['live'], out['busy'], out['idle'], out['unmanaged'], out['not_ready']) == (3, 1, 1, 1, 1)
  assert idle == {'rebecca-b': dict(since=100.0, zone='us-east5-b', seen=1.0)}   # from the poll, not the old listing
  fleet.classify(listing, SLOTS, now=700.0, idle_state=idle)
  assert idle['rebecca-b']['since'] == 100.0   # idle since the first poll that saw it unclaimed
  fleet.classify(dict(at=2.0, tpus=[tpu('rebecca-a')]), SLOTS, now=800.0, idle_state=idle)
  assert idle == {}                     # gone: forgotten


def test_refresh_lists_only_your_tpus_and_caches(env):  # noqa: F811
  calls = []
  def lister(zone):
    calls.append(zone)
    return [tpu('rebecca-x', zone), tpu('someone-else', zone)]
  cfg = dict(store.config(), user='rebecca', fleet_poll_minutes=30)
  a = fleet.refresh(cfg, now=1000.0, lister=lister, zones=['z1', 'z2'])
  assert sorted(t['zone'] for t in a['tpus']) == ['z1', 'z2'] and all(t['name'].startswith('rebecca-') for t in a['tpus'])
  fleet.refresh(cfg, now=1000.0 + 600, lister=lister, zones=['z1', 'z2'])
  assert len(calls) == 2                # cached for 30 minutes
  fleet.refresh(cfg, now=1000.0 + 1900, lister=lister, zones=['z1', 'z2'])
  assert len(calls) == 4


def test_refresh_records_zone_errors(env):  # noqa: F811
  def lister(zone):
    if zone == 'bad':
      raise RuntimeError('denied')
    return [tpu('rebecca-x', zone)]
  out = fleet.refresh(dict(store.config(), fleet_poll_minutes=0), now=5.0, lister=lister, zones=['good', 'bad'])
  assert list(out['errors']) == ['bad'] and len(out['tpus']) == 1


def test_could_use_names_fitting_and_excluded_waiters():
  reg = {'a': dict(placement=dict(zones=['us-east5-b'], accelerators=['v6e-8'])),
         'b': dict(placement=dict(zones=['europe-west4-a'], accelerators=['v6e-8'])),
         'c': dict(placement=dict(zones=['us-east5-b'], accelerators=['v6e-8'])),
         'd': dict(placement=dict(accelerators=['v6e-32']))}
  w = 'waiting: 0 pool + 0 non-pool READY unclaimed slot(s), none launchable'
  runs = {'a': dict(phase='PENDING_CAPACITY', pool=w), 'b': dict(phase='PENDING_CAPACITY', pool=w), 'c': dict(phase='TRAIN'),
          'd': dict(phase='PENDING_CAPACITY', pool=w)}
  assert fleet.could_use(tpu('rebecca-b'), reg, runs) == (['a'], ['b', 'd'])


def test_idle_tpu_event_after_ten_minutes(env):  # noqa: F811
  t = 1_800_000_000.0
  def with_fleet(at, idle_since):
    s = snap(at)
    s['fleet'] = dict(rows=[dict(tpu('rebecca-b'), use='idle', idle_since=idle_since, resource_id='q:1')], errors={})
    return s
  _, ev = monitor.watch_once(now=t, snap=with_fleet(t, t - 300))
  assert not [e for e in ev if e['kind'] == 'idle_tpu']
  _, ev = monitor.watch_once(now=t + 600, snap=with_fleet(t + 600, t - 300))
  idle = [e for e in ev if e['kind'] == 'idle_tpu']
  assert len(idle) == 1 and idle[0]['sev'] == 'action' and 'rebecca-b' in idle[0]['msg']


def test_unmonitored_active_experiment_is_reported(env):  # noqa: F811
  t = 1_800_000_000.0
  s = snap(t)
  s['board'] = {'exp1': dict(lifecycle='ACTIVE', title='followed'), 'new-exp': dict(lifecycle='ACTIVE', title='someone started this'),
                'old-exp': dict(lifecycle='COMPLETED', title='done')}
  _, ev = monitor.watch_once(now=t, snap=s)
  um = [e for e in ev if e['kind'] == 'unmonitored']
  assert [e['key'] for e in um] == ['unmonitored:new-exp'] and um[0]['sev'] == 'user'


# ---- discovery

def test_launcher_matches_script_and_arguments():
  cmd = '{ path=/usr/bin/python3 ; argv[]=/usr/bin/python3 -u /r/x/packing_test_job.py run --zone us-east5-b ; ignore_errors=no }'
  assert discovery.launcher_matches(cmd, '/r/x/packing_test_job.py run --zone us-east5-b')
  assert not discovery.launcher_matches(cmd, '/r/x/packing_test_job.py run --zone us-east5-a')
  assert not discovery.launcher_matches(cmd, '/r/x/other.py run')
  assert not discovery.launcher_matches('{ argv[]=/bin/echo /r/x/packing_test_job.py run --zone us-east5-b ; }',
                                        '/r/x/packing_test_job.py run --zone us-east5-b')        # not a python run
  assert not discovery.launcher_matches('{ argv[]=/usr/bin/python3 /r/x/packing_test_job.py run --zone us-east5-b --extra ; }',
                                        '/r/x/packing_test_job.py run --zone us-east5-b')        # different arguments


def test_find_renames_needs_one_running_match_and_an_advancing_status():
  reg = {'e': dict(unit='old.service', launcher='/r/sup.py run')}
  prev = dict(runs={'e': dict(at=900.0)})
  snap_ = dict(units={'old.service': 'inactive'}, runs={'e': dict(age=60, at=1000.0)})
  units = {'new.service': '{ argv[]=/usr/bin/python3 -u /r/sup.py run ; }', 'x.service': '{ argv[]=/usr/bin/python3 /r/other.py ; }'}
  assert discovery.find_renames(reg, snap_, units, 1800, prev=prev) == [('e', 'old.service', 'new.service')]
  assert discovery.find_renames(reg, dict(snap_, runs={'e': dict(age=7200, at=1000.0)}), units, 1800, prev=prev) == []  # stale
  frozen = dict(snap_, runs={'e': dict(age=60, at=900.0)})   # crashed: fresh but not advancing
  assert discovery.find_renames(reg, frozen, units, 1800, prev=prev) == []
  two = dict(units, **{'dup.service': '{ argv[]=/usr/bin/python3 -u /r/sup.py run ; }'})
  assert discovery.find_renames(reg, snap_, two, 1800, prev=prev) == []                          # ambiguous


def test_apply_renames_updates_the_registry(env):  # noqa: F811
  tmp, _ = env
  p = tmp / 'experiments.json'
  discovery.apply_renames([('e', 'e.service', 'e2.service')], path=str(p))
  assert json.loads(p.read_text())['experiments']['e']['unit'] == 'e2.service'


# ---- progress

def samples(points, run='r', updates=1000):
  return [dict(at=a, run=run, step=s, updates=updates, placed=pl, done=False) for a, s, pl in points]


def test_progress_rate_share_preemptions_eta():
  t0 = 1_000_000.0
  pts = []
  for i in range(13):                   # 2 h placed at 60 steps/h, then 1 h waiting, then 1 h placed
    pts.append((t0 + 600 * i, 20 * i // 2, True))
  pts += [(t0 + 600 * (13 + i), 120, False) for i in range(6)]          # waiting: no steps
  pts += [(t0 + 600 * (19 + i), 120 + 10 * i, True) for i in range(7)]   # placed again: 60 more steps
  st = progress.stats(samples(pts), 'r', now=pts[-1][0])
  assert st['preemptions'] == 1
  # an interval counts as placed when its first sample is placed: 12 + 1 (the one that ends in the preemption) + 6
  assert st['placed_share'] == pytest.approx(19 / 25, abs=0.01)
  assert st['steps_per_hour'] == pytest.approx(180 / (19 * 600 / 3600), rel=0.02)
  assert st['eta_hours'] == pytest.approx((1000 - 180) / (st['steps_per_hour'] * st['placed_share']), rel=0.02)
  assert 'ETA' in progress.describe(st, 180, 1000)


def test_progress_needs_history_and_ignores_gaps():
  t0 = 1_000_000.0
  assert progress.stats(samples([(t0, 0, True)]), 'r', now=t0)['eta_hours'] is None
  st = progress.stats(samples([(t0, 0, True), (t0 + 7200, 100, True)]), 'r', now=t0 + 7200)   # 2 h gap: not counted
  assert st['covered_hours'] == 0 and st['steps_per_hour'] is None


def test_append_writes_and_prunes(env):  # noqa: F811
  t = 1_800_000_000.0
  reg = store.registry()
  progress.append(store.config(), snap(t - 4 * 86400), reg, now=t - 4 * 86400)
  progress.append(store.config(), snap(t), reg, now=t)
  rows = progress.read(store.config(), 'e')
  assert len(rows) == 1 and rows[0]['at'] == t        # the 4-day-old line is pruned


def test_apply_renames_never_overwrites_a_correction(env):  # noqa: F811
  tmp, _ = env
  p = tmp / 'experiments.json'
  d = json.loads(p.read_text()); d['experiments']['e']['unit'] = 'fixed-by-hand.service'; p.write_text(json.dumps(d))
  assert discovery.apply_renames([('e', 'e.service', 'e2.service')], path=str(p)) == []
  assert json.loads(p.read_text())['experiments']['e']['unit'] == 'fixed-by-hand.service'


# ---- Codex review findings

def test_malformed_progress_lines_are_skipped(env):  # noqa: F811
  t = 1_800_000_000.0
  p = progress.path(store.config(), 'e')
  p.write_text('null\n{"at": null}\n{}\nnot json\n' + json.dumps(dict(at=t - 60, run='r', step=1, placed=True)) + '\n')
  assert len(progress.read(store.config(), 'e')) == 1
  progress.append(store.config(), snap(t), store.registry(), now=t)   # must not raise
  assert len(progress.read(store.config(), 'e')) == 2
  assert progress.stats([{}, None, {'at': None}], 'r', now=t)['eta_hours'] is None


def test_stale_supervisor_is_not_sampled(env):  # noqa: F811
  t = 1_800_000_000.0
  progress.append(store.config(), snap(t, age=7200), store.registry(), now=t, stale_s=1800)
  assert progress.read(store.config(), 'e') == []


def test_unknown_total_gives_no_eta():
  t0 = 1_000_000.0
  xs = [dict(at=t0 + 600 * i, run='r', step=10 * i, updates=None, placed=True, done=False) for i in range(8)]
  st = progress.stats(xs, 'r', now=xs[-1]['at'])
  assert st['steps_per_hour'] is not None and st['eta_hours'] is None


def test_window_boundary_interval_is_counted():
  now = 1_000_000.0
  start = now - progress.WINDOW_S
  xs = [dict(at=start - 300, run='r', step=0, updates=100, placed=True, done=False),
        dict(at=start + 300, run='r', step=10, updates=100, placed=False, done=False)]
  xs += [dict(at=start + 300 + 600 * i, run='r', step=10, updates=100, placed=False, done=False) for i in range(1, 6)]
  st = progress.stats(xs, 'r', now=now)
  assert st['preemptions'] == 1                       # the transition right after the window start is seen


def test_native_jobs_and_workload_reservations_count_as_busy():
  data = dict(resources=[dict(resource_id='q:0', reservation=dict(kind='WORKLOAD', experiment_id=None), job_id='rebecca-j-1'),
                         dict(resource_id='q:1', reservation=dict(kind='NONE')),
                         dict(resource_id='q:2', reservation=dict(kind='CAPACITY_HOLD'), job_status='RETRY_WAIT')],
              experiments=[dict(experiment_id='exp', external_runs=[dict(resource_id='q:3', state='RUNNING')])])
  assert monitor.claimed_map(data) == {'q:0': 'rebecca-j-1', 'q:3': 'exp'}


def test_idle_timer_survives_a_failed_zone_listing():
  idle = {}
  fleet.classify(dict(tpus=[tpu('rebecca-b')], errors={}), SLOTS, now=100.0, idle_state=idle)
  fleet.classify(dict(tpus=[], errors={'us-east5-b': 'timeout'}), SLOTS, now=700.0, idle_state=idle)
  assert idle['rebecca-b']['since'] == 100.0
  fleet.classify(dict(tpus=[], errors={}), SLOTS, now=1300.0, idle_state=idle)
  assert idle == {}


def test_gated_runs_are_not_offered_an_idle_tpu():
  reg = {'packed': dict(placement=dict(zones=['us-east5-b'], accelerators=['v6e-8']))}
  runs = {'packed': dict(phase='PENDING_CAPACITY', pool='waiting for the packing isolation test')}
  assert fleet.could_use(tpu('rebecca-b'), reg, runs) == ([], [])


def test_board_failure_does_not_mature_a_new_idle_alert(env):  # noqa: F811
  t = 1_800_000_000.0
  s = snap(t)
  s['errors'] = {'board': 'timeout'}
  s['fleet'] = dict(rows=[dict(tpu('rebecca-b'), use='idle', idle_since=t - 3600, resource_id='q:1')], errors={})
  _, ev = monitor.watch_once(now=t, snap=s)
  assert not [e for e in ev if e['kind'] == 'idle_tpu']


# ---- Codex second review

def test_capacity_hold_with_a_running_keepalive_is_not_busy():
  data = dict(resources=[dict(resource_id='h:0', reservation=dict(kind='CAPACITY_HOLD'), job_status='RUNNING', job_id='hold-1'),
                         dict(resource_id='n:0', job_status='RUNNING', job_id='native-1')], experiments=[])
  assert monitor.claimed_map(data) == {'n:0': 'native-1'}   # status fallback only without reservation metadata


def test_idle_tpu_owned_by_another_active_experiment_fits_only_its_runs():
  w = 'waiting: 0 pool + 0 non-pool READY unclaimed slot(s), none launchable'
  reg = {'mine': dict(jobman_experiment='exp-a', placement=dict(zones=['us-east5-b'])),
         'other': dict(jobman_experiment='exp-b', placement=dict(zones=['us-east5-b']))}
  runs = {k: dict(phase='PENDING_CAPACITY', pool=w) for k in reg}
  assert fleet.could_use(dict(tpu('rebecca-b'), owner='exp-a'), reg, runs) == (['mine'], ['other'])
  assert fleet.could_use(dict(tpu('rebecca-b'), owner=None), reg, runs) == (['mine', 'other'], [])


def test_idle_timer_restarts_after_an_evidence_gap():
  idle = {}
  fleet.classify(dict(at=100.0, tpus=[tpu('rebecca-b')], errors={}), SLOTS, now=100.0, idle_state=idle, gap_s=1800)
  fleet.classify(dict(at=2000.0, tpus=[], errors={'us-east5-b': 'timeout'}), SLOTS, now=2000.0, idle_state=idle, gap_s=1800)
  out = fleet.classify(dict(at=4000.0, tpus=[tpu('rebecca-b')], errors={}), SLOTS, now=4000.0, idle_state=idle, gap_s=1800)
  assert [r['idle_since'] for r in out['rows'] if r['name'] == 'rebecca-b'] == [4000.0]


def test_claim_closing_under_an_old_listing_starts_the_idle_time_now():
  """2026-11-29: a run's claim closed at 09:17 while the cached listing was from 08:56; the TPU alerted as 'idle 26 min'
  at once. The idle time must start when the claim is first seen gone."""
  idle, listing = {}, dict(at=1.0, tpus=[tpu('rebecca-b')], errors={})
  busy = dict(SLOTS, claimed={'q:0': 'exp-x', 'q:1': 'exp-y'})
  for now in (100.0, 700.0):
    assert fleet.classify(listing, busy, now=now, idle_state=idle)['busy'] == 1
  out = fleet.classify(listing, SLOTS, now=1300.0, idle_state=idle)
  assert [r['idle_since'] for r in out['rows'] if r['name'] == 'rebecca-b'] == [1300.0]


def test_cached_listing_is_not_fresh_evidence():
  idle = {}
  listing = dict(at=100.0, tpus=[tpu('rebecca-b')], errors={})
  for now in (100.0, 700.0, 1300.0, 6100.0):   # the same old listing reused for 100 minutes
    out = fleet.classify(listing, SLOTS, now=now, idle_state=idle, gap_s=1800)
  assert idle['rebecca-b']['seen'] == 100.0
  fresh = fleet.classify(dict(at=6100.0, tpus=[tpu('rebecca-b')], errors={}), SLOTS, now=6100.0, idle_state=idle, gap_s=1800)
  assert fresh['rows'][0]['idle_since'] == 6100.0   # 100 minutes without a fresh listing: counted afresh


def test_reservation_owner_and_unverified_holds():
  data = dict(experiments=[dict(experiment_id='exp-a', lifecycle='ACTIVE'), dict(experiment_id='old', lifecycle='COMPLETED')],
              resources=[dict(resource_id='r:0', reservation=dict(kind='CAPACITY_HOLD', experiment_id='exp-a', confirmed=True)),
                         dict(resource_id='r:1', reservation=dict(kind='CAPACITY_HOLD', experiment_id='old', confirmed=True)),
                         dict(resource_id='r:2', reservation=dict(kind='CAPACITY_HOLD', confirmed=False))])
  assert monitor.active_owners(data, {}) == {'r:0': 'exp-a'}
  assert monitor.claimed_map(data) == {'r:2': 'unverified capacity hold'}


def test_frozen_status_file_counts_as_not_placed(env):  # noqa: F811
  t = 1_800_000_000.0
  s = snap(t)                                  # status written at t, run PLACED
  progress.append(store.config(), s, store.registry(), now=t)
  progress.append(store.config(), dict(s, at=t + 600), store.registry(), now=t + 600)   # same status 'at': frozen
  rows = progress.read(store.config(), 'e')
  assert [r['placed'] for r in rows] == [True, False] and rows[1]['frozen'] is True
  st = progress.stats(rows + [dict(rows[1], at=t + 1200)], 'r', now=t + 1200)
  assert st['preemptions'] == 0                # a stopped supervisor is not an interruption of the run


def test_implausible_numbers_are_rejected():
  ok = dict(at=1_000_000.0, run='r', step=5, placed=True)
  assert progress.valid(ok)
  assert not progress.valid(dict(ok, step=float('inf')))
  assert not progress.valid(dict(ok, step=10 ** 400))
  assert not progress.valid(dict(ok, at=-1))
  assert not progress.valid(dict(ok, step=True))
  assert progress.stats([dict(ok, step=10 ** 400), dict(ok, at=1_000_600.0, step=10 ** 401)], 'r', now=1_000_600.0)['eta_hours'] is None


def test_launcher_match_resolves_home_aliases(tmp_path):
  real = tmp_path / 'real'; (real / 'x').mkdir(parents=True); (real / 'x' / 'sup.py').write_text('')
  alias = tmp_path / 'alias'; alias.symlink_to(real)
  assert discovery.launcher_matches(f'{{ argv[]=/usr/bin/python3 -u {alias}/x/sup.py run ; }}', f'{real}/x/sup.py run')


def test_registry_busy_means_retry_next_poll(env):  # noqa: F811
  tmp, _ = env
  held = store.try_lock('registry')
  try:
    assert discovery.apply_renames([('e', 'e.service', 'e2.service')], path=str(tmp / 'experiments.json')) == []
  finally:
    held.close()


def test_codex_cli_keeps_the_protected_files_warning(env, monkeypatch, capsys):  # noqa: F811
  from hxlib import cli, codexw  # pylint: disable=import-outside-toplevel
  monkeypatch.setattr(codexw, 'run', lambda *a, **k: dict(id='c1', exit=0, seconds=1, answer='x', protected_changed=['harness/hx.py']))
  d = store.state_dir() / 'codex'; d.mkdir(parents=True, exist_ok=True); (d / 'c1.last.txt').write_text('full answer')
  cli.main(['codex', 'task'])
  out = capsys.readouterr().out
  assert 'WARNING' in out and 'harness/hx.py' in out and 'full answer' in out


# ---- auto-start evals and questions (user 2026-11-29)

def _plan(tmp_path, items, **budget):
  (tmp_path / 'plan.json').write_text(json.dumps({'budget': dict(chip_hours=500, **budget), 'items': items}))


def _reg_eval(tmp_path):
  (tmp_path / 'experiments.json').write_text(json.dumps({'experiments': {'cf-eval': dict(
      title='t', kind='eval', unit='x.service', status_path=str(tmp_path / 's.json'), jobman_experiment='x')}}))


def test_auto_eval_starts_inside_the_caps_and_records_it(env):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  _reg_eval(tmp)
  _plan(tmp, [], auto_chip_hours=40, auto_item_max_chip_hours=24)
  pl.propose('cf-eval', 'eval', 'launch it', 20, [], 'cf-eval', 'why', kind='eval', auto=True, question='OK protocol?')
  it = pl.start('cf-eval', 'auto')
  assert it['status'] == 'running' and it['auto_started'] and it['history'][-1]['auto_started']
  assert [q['id'] for q in pl.questions(pl.load())] == ['cf-eval']
  pl.propose('cf-eval-2', 'eval', 'launch', 24, [], 'cf-eval', 'why', kind='eval', auto=True, question='q')
  with pytest.raises(SystemExit, match='auto cap reached'):
    pl.start('cf-eval-2', 'auto')


@pytest.mark.parametrize('kw,budget,match', [
    (dict(kind='eval', auto=True, question=None), dict(auto_chip_hours=40, auto_item_max_chip_hours=24), 'needs a question'),
    (dict(kind='eval', auto=True, question='q'), dict(auto_chip_hours=40, auto_item_max_chip_hours=10), 'per-item cap'),
    (dict(kind='eval', auto=True, question='q'), {}, 'auto-start is off'),
    (dict(), dict(auto_chip_hours=40, auto_item_max_chip_hours=24), 'only the user moves an item to ready'),
])
def test_auto_start_refusals(env, kw, budget, match):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  _reg_eval(tmp)
  _plan(tmp, [], **budget)
  pl.propose('i', 'eval', 'launch', 20, [], 'cf-eval', 'why', **kw)
  with pytest.raises(SystemExit, match=match):
    pl.start('i', 'note')


def test_auto_kinds_training_only_from_a_user_session_and_answers_only_by_the_user(env, monkeypatch):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  _plan(tmp, [])
  with pytest.raises(SystemExit, match='only for kinds'):
    pl.propose('a', 'analysis', 'launch', 20, [], 'x', 'why', kind='analysis', auto=True)
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')
  with pytest.raises(SystemExit, match='only a user session marks a training item auto'):
    pl.propose('t', 'train', 'launch', 20, [], 'x', 'why', kind='training', auto=True, question='q')
  pl.propose('t', 'train', 'launch', 20, [], 'x', 'why', kind='training')   # proposing without --auto is fine
  with pytest.raises(SystemExit, match='only a user session marks a training item auto'):
    pl.make_auto('t', 'training', 'q')
  assert not pl.load()['items'][0].get('auto')
  monkeypatch.delenv('HARNESS_ORCHESTRATOR')
  pl.make_auto('t', 'training', 'started on its own: stop it?')
  assert pl.load()['items'][0]['auto'] and pl.load()['items'][0]['kind'] == 'training'
  _plan(tmp, [])
  pl.propose('e', 'eval', 'launch', 20, [], 'x', 'why')
  pl.make_auto('e', 'eval', 'which checkpoints?')
  assert pl.load()['items'][0]['auto'] and pl.load()['items'][0]['question'] == 'which checkpoints?'
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')
  with pytest.raises(SystemExit, match='only the user answers'):
    pl.answer('e', 'all of them')
  monkeypatch.delenv('HARNESS_ORCHESTRATOR')
  pl.answer('e', 'all of them')
  assert 'question' not in pl.load()['items'][0] and pl.questions(pl.load()) == []


# ---- idle alerts: reasons, and a fresh listing before alerting

def test_could_use_reports_why_each_waiting_run_fits_or_not():
  reg = {'a': dict(placement=dict(zones=['europe-west4-a'], accelerators=['v6e-8'])), 'b': dict(placement=dict(zones=['us-east5-b']))}
  runs = {k: dict(phase='PENDING_CAPACITY', pool='waiting: 0 READY') for k in reg}
  reasons = {}
  fits, excluded = fleet.could_use(tpu('rebecca-b'), reg, runs, reasons)
  assert (fits, excluded) == (['b'], ['a'])
  assert reasons == {'a': "zone us-east5-b not in placement ['europe-west4-a']", 'b': 'fits'}


def _idle_setup(tmp, monkeypatch, forced_tpus):
  cfg = json.loads((tmp / 'config.json').read_text())
  cfg['fleet_enabled'] = True
  (tmp / 'config.json').write_text(json.dumps(cfg))
  now = 10_000.0
  sd = tmp / 'state'
  sd.mkdir(exist_ok=True)
  (sd / 'fleet-state.json').write_text(json.dumps({'rebecca-b': dict(since=now - 3600, zone='us-east5-b', seen=now - 1500)}))
  calls = []

  def fake_refresh(cfg, now=None, lister=None, zones=None, force=False):
    calls.append(force)
    return dict(at=now if force else now - 1500, tpus=forced_tpus if force else [tpu('rebecca-b')], errors={})
  monkeypatch.setattr(fleet, 'refresh', fake_refresh)
  return now, calls


def test_idle_alert_relists_first_and_drops_a_tpu_that_is_gone(env, monkeypatch):  # noqa: F811
  tmp, _ = env
  now, calls = _idle_setup(tmp, monkeypatch, forced_tpus=[])
  s = snap(now)
  s['slots'] = dict(tpu_resource={'rebecca-b': 'q:1'}, claimed={}, owner={})
  s.pop('fleet', None)
  _, ev = monitor.watch_once(now=now, snap=s)
  assert calls == [False, True]
  assert not [e for e in ev if e['kind'] == 'idle_tpu']


def test_idle_alert_after_a_fresh_listing_carries_reasons(env, monkeypatch):  # noqa: F811
  tmp, _ = env
  now, calls = _idle_setup(tmp, monkeypatch, forced_tpus=[tpu('rebecca-b')])
  s = snap(now)
  s['slots'] = dict(tpu_resource={'rebecca-b': 'q:1'}, claimed={}, owner={})
  s.pop('fleet', None)
  _, ev = monitor.watch_once(now=now, snap=s)
  idle = [e for e in ev if e['kind'] == 'idle_tpu']
  assert calls == [False, True] and len(idle) == 1
  assert 'reasons' in idle[0]['data'] and idle[0]['data']['listed_at'] == now


def test_auto_start_refuses_training_bad_estimates_and_counts_restarts(env, monkeypatch):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  (tmp / 'experiments.json').write_text(json.dumps({'experiments': {
      'train': dict(title='t', kind='training', regions={'us-east5': 'rebecca_east5'}, unit='x', status_path='s', jobman_experiment='x'),
      'cf-eval': dict(title='t', kind='eval', unit='y', status_path='s', jobman_experiment='y')}}))
  _plan(tmp, [], auto_chip_hours=40, auto_item_max_chip_hours=24)
  pl.propose('sneaky', 'eval', 'launch', 10, [], 'train', 'why', kind='eval', auto=True, question='q')
  with pytest.raises(SystemExit, match="with the item's kind"):
    pl.start('sneaky', 'n')
  for bad in (-5, float('nan'), 0):
    with pytest.raises(SystemExit, match='positive'):
      pl.propose(f'bad{bad}', 'eval', 'launch', bad, [], 'cf-eval', 'why', kind='eval', auto=True, question='q')
  with pytest.raises(SystemExit, match='blank'):
    pl.propose('blank', 'eval', 'launch', 5, [], 'cf-eval', 'why', kind='eval', auto=True, question='  ')
  pl.propose('e', 'eval', 'launch', 15, [], 'cf-eval', 'why', kind='eval', auto=True, question='q')
  pl.start('e', 'first')
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')
  with pytest.raises(SystemExit, match='goes back to proposed'):
    pl.set_status('e', 'proposed', 'retry')
  monkeypatch.delenv('HARNESS_ORCHESTRATOR')
  pl.set_status('e', 'proposed', 'user resets it')   # a user may; the restart then counts again
  pl.start('e', 'second')
  assert pl.auto_used(pl.load()) == 30
  pl.set_status('e', 'done', 'finished')
  assert [q['id'] for q in pl.questions(pl.load())] == ['e', 'sneaky']   # still asked after it finished; auto-started first
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')
  for legacy_status in ('running', 'done', 'dropped'):   # items whose history has no 'running' entry
    _plan(tmp, [dict(id='old', status=legacy_status, history=[])])
    with pytest.raises(SystemExit, match='goes back to proposed'):
      pl.set_status('old', 'proposed', 'reset')
  _plan(tmp, [dict(id='old', status='running', history=[], kind='eval', auto=True, question='q', experiment='cf-eval',
                   est_chip_hours=5)], auto_chip_hours=40, auto_item_max_chip_hours=24)
  pl.set_status('old', 'blocked', 'stuck')
  with pytest.raises(SystemExit, match='goes back to proposed'):
    pl.set_status('old', 'proposed', 'reset via blocked')


def test_forced_relist_only_for_a_new_idle_alert(env, monkeypatch):  # noqa: F811
  tmp, _ = env
  now, calls = _idle_setup(tmp, monkeypatch, forced_tpus=[tpu('rebecca-b')])
  (tmp / 'state' / 'conditions.json').write_text(json.dumps({'idle_tpu:us-east5-b/rebecca-b': dict(since=now - 600)}))
  s = snap(now)
  s['slots'] = dict(tpu_resource={'rebecca-b': 'q:1'}, claimed={}, owner={})
  s.pop('fleet', None)
  monitor.watch_once(now=now, snap=s)
  assert calls == [False]   # already alerted: no second listing


def test_user_released_training_item_auto_starts_inside_the_caps_and_raises_plan_ready(env, monkeypatch):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  (tmp / 'experiments.json').write_text(json.dumps({'experiments': {
      'train': dict(title='t', kind='training', regions={'us-east5': 'rebecca_east5'}, unit='x', status_path='s', jobman_experiment='x'),
      'cf-eval': dict(title='t', kind='eval', unit='y', status_path='s', jobman_experiment='y')}}))
  cfg = json.loads((tmp / 'config.json').read_text())
  cfg['buckets'] = {'rebecca_east5': 'us-east5'}
  (tmp / 'config.json').write_text(json.dumps(cfg))
  _plan(tmp, [], auto_chip_hours=100, auto_item_max_chip_hours=80)
  pl.propose('big', 'train', 'launch', 90, [], 'train', 'why', kind='training', auto=True, question='q')
  pl.propose('mistyped', 'train', 'launch', 10, [], 'cf-eval', 'why', kind='training', auto=True, question='q')
  pl.propose('plain', 'train', 'launch', 10, [], 'train', 'why', kind='training')
  pl.propose('it', 'train', 'launch', 70, [], 'train', 'why', kind='training', auto=True, question='started on its own: stop it?')
  ledger = {'total': 0.0}
  assert [i['id'] for i in pl.auto_launchable(pl.load(), ledger)] == ['it']   # big: over the item cap; mistyped: eval experiment
  with pytest.raises(SystemExit, match='per-item cap'):
    pl.start('big', 'n')
  with pytest.raises(SystemExit, match="with the item's kind"):
    pl.start('mistyped', 'n')
  with pytest.raises(SystemExit, match='only the user moves an item to ready'):
    pl.start('plain', 'n')
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')   # the orchestrator starts it
  it = pl.start('it', 'auto start')
  assert it['status'] == 'running' and it['auto_started'] and pl.auto_used(pl.load()) == 70
  pl.set_status('it', 'blocked', 'preempted')
  assert pl.auto_launchable(pl.load(), ledger) == []   # never offered again once it ran
  monkeypatch.delenv('HARNESS_ORCHESTRATOR')
  pl.set_status('it', 'proposed', 'user resets it')
  assert pl.auto_launchable(pl.load(), ledger) == []   # has run: a restart needs the user's ready


def _train_env(tmp):
  cfg = json.loads((tmp / 'config.json').read_text())
  cfg['buckets'] = {'rebecca_east5': 'us-east5'}
  (tmp / 'config.json').write_text(json.dumps(cfg))
  (tmp / 'experiments.json').write_text(json.dumps({'experiments': {
      'train': dict(title='t', kind='training', regions={'us-east5': 'rebecca_east5'}, unit='x', status_path='s', jobman_experiment='x')}}))


def test_training_auto_needs_a_user_session_mark_and_bad_budget_data_never_breaks_the_poll(env):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  _train_env(tmp)
  base = dict(status='proposed', kind='training', auto=True, question='q', experiment='train', est_chip_hours=10, history=[])
  # e.g. an eval the orchestrator marked auto, whose kind was later flipped to training by a direct edit
  _plan(tmp, [dict(base, id='flipped', auto_by='orchestrator:w1'), dict(base, id='unmarked')],
        auto_chip_hours=100, auto_item_max_chip_hours=80)
  for i in ('flipped', 'unmarked'):
    with pytest.raises(SystemExit, match='user session marked it auto'):
      pl.start(i, 'n')
  assert pl.auto_launchable(pl.load(), {'total': 0.0}) == []
  ok = dict(base, id='ok', auto_by='user-session')
  for budget in (dict(auto_chip_hours='100', auto_item_max_chip_hours=80), dict(auto_chip_hours=float('nan'), auto_item_max_chip_hours=80)):
    _plan(tmp, [ok], **budget)
    assert pl.auto_launchable(pl.load(), {'total': 0.0}) == []
    with pytest.raises(SystemExit, match='positive numbers'):
      pl.start('ok', 'n')
  _plan(tmp, [ok, dict(id='r', status='running', experiment='train', est_chip_hours='5', history=[])],
        auto_chip_hours=100, auto_item_max_chip_hours=80)
  assert pl.auto_launchable(pl.load(), {'total': 0.0}) == []
  with pytest.raises(SystemExit, match="'r' has est_chip_hours '5'"):   # refused with the field named, not hidden
    pl.start('ok', 'n')
  _plan(tmp, [ok, dict(id='old', status='done', est_chip_hours='24', history=[dict(auto_started=True)])],
        auto_chip_hours=100, auto_item_max_chip_hours=80)
  with pytest.raises(SystemExit, match="'old' was auto-started but has est_chip_hours '24'"):   # would undercount the auto cap
    pl.start('ok', 'n')
  _plan(tmp, [ok], auto_chip_hours=100, auto_item_max_chip_hours=80)
  plan = pl.load()
  plan['budget']['chip_hours'] = float('nan')
  pl.save(plan)
  with pytest.raises(SystemExit, match='chip_hours must be a positive number'):
    pl.start('ok', 'n')
  _plan(tmp, [dict(ok, id='first'), dict(ok, id='huge', est_chip_hours=10 ** 400), dict(ok, id='second')],
        auto_chip_hours=100, auto_item_max_chip_hours=80)
  assert [i['id'] for i in pl.auto_launchable(pl.load(), {'total': 0.0})] == ['first', 'second']   # huge: refused, no crash
  t = 1_800_000_000.0
  _, ev = monitor.watch_once(now=t, snap=snap(t))
  assert sorted(e['key'] for e in ev if e['kind'] == 'plan_ready') == ['plan_auto:first', 'plan_auto:second']
  assert pl.start('first', 'advertised, so it starts')['status'] == 'running'
  for bad, why in ((dict(total=float('nan')), 'ledger total'), (dict(total=0.0, by_experiment={'train': float('inf')}), 'by_experiment')):
    assert pl.auto_launchable(pl.load(), bad) == []
    (tmp / 'state' / 'ledger.json').write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match=why):
      pl.start('second', 'n')
  (tmp / 'state' / 'ledger.json').write_text(json.dumps({'total': 0.0}))
  plan = pl.load()
  plan['items'][0]['chip_hours_at_start'] = -5.0   # first is running now
  pl.save(plan)
  with pytest.raises(SystemExit, match='chip_hours_at_start'):
    pl.start('second', 'n')
  # a hand-broken plan.json (null item, id-less item, lost auto-start history): nothing starts, the poll completes
  for broken, why in (([None], 'item #0'), ([dict(status='ready')], 'item #0'),
                      ([dict(id='spent', status='done', est_chip_hours=95, auto_started=True)], 'auto cap would undercount'),
                      ([dict(id='h', status='done', history={'a': 1})], 'history that is not a list'),
                      ([dict(id='next', status='done')], 'two items with id'),
                      ([dict(id='typo', status='runnning')], "status 'runnning'"),
                      ([dict(id='s', status='done', auto='false')], 'boolean auto'),
                      ([dict(id='d', status='done', depends_on=False)], 'depends_on that is not a list')):
    _plan(tmp, broken + [dict(ok, id='next'), dict(ok, id='rdy2', status='ready', auto=False)],
          auto_chip_hours=100, auto_item_max_chip_hours=80)
    assert pl.launchable(pl.load()) == [] and pl.auto_launchable(pl.load(), {'total': 0.0}) == []
    for i in ('next', 'rdy2'):
      with pytest.raises(SystemExit, match=why):
        pl.start(i, 'n')
    t += 600
    _, ev = monitor.watch_once(now=t, snap=snap(t))
    assert not [e for e in ev if e['kind'] == 'plan_ready']
  # a done auto item with a bad estimate blocks auto starts but not a user-approved ready one
  _plan(tmp, [dict(ok, id='rdy', status='ready', auto=False), dict(ok, id='prop'),
              dict(id='old', status='done', est_chip_hours=None, history=[dict(auto_started=True)])],
        auto_chip_hours=100, auto_item_max_chip_hours=80)
  with pytest.raises(SystemExit, match='was auto-started but has est_chip_hours None'):
    pl.start('prop', 'n')
  assert pl.start('rdy', 'user approved')['status'] == 'running'


def test_watcher_raises_one_plan_ready_for_an_auto_item_and_a_fresh_one_when_it_becomes_ready(env):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  _train_env(tmp)
  _plan(tmp, [], auto_chip_hours=100, auto_item_max_chip_hours=80)
  pl.propose('it', 'train', 'launch', 70, [], 'train', 'why', kind='training', auto=True, question='q')
  t = 1_800_000_000.0
  _, ev = monitor.watch_once(now=t, snap=snap(t))
  first = [e for e in ev if e['kind'] == 'plan_ready']
  assert len(first) == 1 and first[0]['key'] == 'plan_auto:it' and first[0]['sev'] == 'action'
  _, ev = monitor.watch_once(now=t + 600, snap=snap(t + 600))
  assert not [e for e in ev if e['kind'] == 'plan_ready']   # no repeat while it stays eligible
  plan = pl.load()
  plan['items'][0]['status'] = 'ready'
  pl.save(plan)
  _, ev = monitor.watch_once(now=t + 1200, snap=snap(t + 1200))
  assert [e['key'] for e in ev if e['kind'] == 'plan_ready'] == ['plan_ready:it']


def test_propose_refuses_an_empty_id(env):  # noqa: F811
  from hxlib import plan as pl
  tmp, _ = env
  _plan(tmp, [])
  for bad in ('', '  ', ' x'):
    with pytest.raises(SystemExit, match='non-empty string'):
      pl.propose(bad, 't', 'launch', 5, [], 'x', 'why')
  assert pl.load()['items'] == []
