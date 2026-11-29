import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hxlib import hooks  # pylint: disable=wrong-import-position
from hxlib import monitor  # pylint: disable=wrong-import-position
from hxlib import plan as planlib  # pylint: disable=wrong-import-position
from hxlib import store  # pylint: disable=wrong-import-position
from hxlib import wake  # pylint: disable=wrong-import-position


@pytest.fixture
def env(tmp_path, monkeypatch):
  monkeypatch.setenv('HARNESS_STATE_DIR', str(tmp_path / 'state'))
  cfg = dict(poll_minutes=10, thresholds=dict(disk_free_gb=0, status_stale_min=30, stall_min=120),
             wake=dict(enabled=True, min_interval_min=30, max_per_day=12, daily_review_hour=None), protected_units=[])
  (tmp_path / 'config.json').write_text(json.dumps(cfg))
  monkeypatch.setenv('HARNESS_CONFIG', str(tmp_path / 'config.json'))
  status = tmp_path / 'supervisor-status.json'
  (tmp_path / 'experiments.json').write_text(json.dumps({'experiments': {'e': dict(
      title='t', unit='e.service', expect_running=True, status_path=str(status), jobman_experiment='exp1')}}))
  monkeypatch.setenv('HARNESS_EXPERIMENTS', str(tmp_path / 'experiments.json'))
  (tmp_path / 'plan.json').write_text(json.dumps({'budget': {'chip_hours': 100}, 'items': []}))
  monkeypatch.setenv('HARNESS_PLAN', str(tmp_path / 'plan.json'))
  monkeypatch.delenv('HARNESS_ORCHESTRATOR', raising=False)
  return tmp_path, status


def snap(at, step=10, status='PLACED', unit='active', evals=None, progress_at=None, live=True, disk=50.0):
  return dict(at=at, disk_free_gb=disk, errors={}, units={'e.service': unit}, board={}, runs={'e': dict(
      at=at, age=0, phase='TRAIN', prepare='READY',
      runs={'r': dict(status=status, step=step, updates=1404, loss=0.6, progress_at=progress_at or at, save_steps='468,936,1404')},
      evals=evals or {}, live=[dict(session='s1', accelerator='v6e-32', phase='TRAIN', run='r')] if live else [])})


def test_chips():
  assert monitor.chips('v6e-32') == 32 and monitor.chips('v5p-64') == 32 and monitor.chips('v4-8') == 4
  assert monitor.chips(None) == 0


def test_transitions_and_conditions(env):
  t = 1_800_000_000.0
  _, ev = monitor.watch_once(now=t, snap=snap(t))
  assert [e['kind'] for e in ev] == ['harness_started']
  _, ev = monitor.watch_once(now=t + 600, snap=snap(t + 600, step=470))
  kinds = [e['kind'] for e in ev]
  assert 'checkpoint' in kinds
  assert store.load_json(store.state_dir() / 'ledger.json')['total'] == pytest.approx(32 * 600 / 3600)
  # unit goes down: one action event, not repeated while it stays down, auto-acked when it clears
  _, ev = monitor.watch_once(now=t + 1200, snap=snap(t + 1200, step=480, unit='failed'))
  down = [e for e in ev if e['kind'] == 'unit_down']
  assert len(down) == 1 and down[0]['sev'] == 'action'
  _, ev = monitor.watch_once(now=t + 1800, snap=snap(t + 1800, step=490, unit='failed'))
  assert not [e for e in ev if e['kind'] == 'unit_down']
  assert any(e['id'] == down[0]['id'] for e in store.pending())
  _, ev = monitor.watch_once(now=t + 2400, snap=snap(t + 2400, step=500))
  assert any(e['kind'] == 'cleared' for e in ev)
  assert not any(e['id'] == down[0]['id'] for e in store.pending())


def test_stall_done_and_eval(env):
  t = 1_800_000_000.0
  monitor.watch_once(now=t, snap=snap(t, step=100))
  _, ev = monitor.watch_once(now=t + 3 * 3600, snap=snap(t + 3 * 3600, step=100, progress_at=t))
  assert any(e['kind'] == 'stalled' for e in ev)
  _, ev = monitor.watch_once(now=t + 4 * 3600, snap=snap(t + 4 * 3600, step=1404, status='DONE', live=False,
                                                         evals={'ep1': dict(status='DONE', failures=0)}))
  kinds = {e['kind'] for e in ev}
  assert {'run_done', 'cleared'} <= kinds
  assert 'checkpoint' in kinds  # crossed 468 and 936 (not 1404, the final step)


def test_plan_budget(env, monkeypatch):
  tmp, _ = env
  p = {'budget': {'chip_hours': 100}, 'items': [
      dict(id='a', status='done'), dict(id='b', status='ready', depends_on=['a'], est_chip_hours=60, experiment='e'),
      dict(id='c', status='ready', depends_on=['b'], est_chip_hours=10, experiment='e')]}
  planlib.save(p)
  assert [i['id'] for i in planlib.launchable(planlib.load())] == ['b']
  planlib.start('b', 'go')
  p = planlib.load()
  p['items'].append(dict(id='d', status='ready', est_chip_hours=50, experiment='e'))
  planlib.save(p)
  with pytest.raises(SystemExit, match='over budget'):
    planlib.start('d', 'go')  # 60 still expected from b + 50 > 100
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')
  with pytest.raises(SystemExit, match='only the user'):
    planlib.set_status('c', 'ready', 'x')
  planlib.propose('e2', 'eval', 'run eval', 5, [], 'e', 'because')
  assert planlib.item(planlib.load(), 'e2')['status'] == 'proposed'


def test_wake_policy(env):
  t = time.time()
  ok, why = wake.should_wake(store.config(), now=t)
  assert not ok and 'no pending' in why
  store.append_events([store.make_event('run_done', 'action', 'k', 'm', at=t)])
  assert wake.should_wake(store.config(), now=t)[0]
  wake.save_wakes(store.config(), [dict(id='w1', at=t, status='failed')])
  ok, why = wake.should_wake(store.config(), now=t + 60)
  assert not ok and 'waiting' in why
  assert wake.should_wake(store.config(), now=t + 2 * 30 * 60 + 1)[0]  # one failure doubles the interval


def test_stop_hook_requires_ack_and_journal(env, monkeypatch):
  e = store.make_event('run_done', 'action', 'k', 'm')
  store.append_events([e])
  store.save_json(store.state_dir() / 'wakes' / 'w1.json', dict(id='w1', events=[e['id']]))
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')
  monkeypatch.setenv('HARNESS_WAKE_ID', 'w1')
  r = hooks.stop({}, store.config())
  assert r['decision'] == 'block' and 'not acked' in r['reason'] and 'journal' in r['reason']
  store.ack([e['id']], 'done', 'test')
  w = store.load_json(store.state_dir() / 'wakes' / 'w1.json')
  w['journaled'] = True
  store.save_json(store.state_dir() / 'wakes' / 'w1.json', w)
  assert hooks.stop({}, store.config()) is None
  monkeypatch.delenv('HARNESS_ORCHESTRATOR')
  assert hooks.stop({}, store.config()) is None


def test_user_prompt_hook_shows_new_events_once(env):
  cfg = store.config()
  store.save_json(store.state_dir() / 'cursors.json', {'s': time.time() - 5})
  store.append_events([store.make_event('eval_done', 'action', 'k', 'eval ep1 finished')])
  r = hooks.user_prompt({'session_id': 's'}, cfg)
  assert 'eval ep1 finished' in r['hookSpecificOutput']['additionalContext']
  assert hooks.user_prompt({'session_id': 's'}, cfg) is None


def test_pre_tool_hook_output_shape(env):
  r = hooks.pre_tool({'tool_name': 'Bash', 'tool_input': {'command': 'printenv'}, 'cwd': str(store.REPO)}, store.config())
  assert r['hookSpecificOutput']['permissionDecision'] == 'deny'
  assert hooks.pre_tool({'tool_name': 'Bash', 'tool_input': {'command': 'ls'}}, store.config()) is None


BOARD = {
    'experiments': [
        dict(experiment_id='live', lifecycle='ACTIVE', assigned_resources=['q1:0']),
        dict(experiment_id='old', lifecycle='COMPLETED', assigned_resources=['q1:1']),
        dict(experiment_id='gone', lifecycle='ABANDONED', assigned_resources=[{'resource_id': 'q2:0'}]),
        dict(experiment_id='nap', lifecycle='PAUSED', assigned_resources=['q2:1']),
    ],
    'resources': [dict(resource_id=r, region='us-east5', zone='us-east5-b', accelerator='v6e-32', tpu_name=f'tpu-{r}')
                  for r in ('q1:0', 'q1:1', 'q2:0', 'q2:1', 'q3:0')],
}


def test_slot_ownership_only_active_owns():
  from hxlib import tpus  # pylint: disable=import-outside-toplevel
  own = tpus.ownership(BOARD)
  assert set(tpus.stale(own)) == {'q1:1', 'q2:0', 'q2:1'}  # completed, abandoned and paused own nothing
  assert dict(tpus.summary(own)[('us-east5', 'v6e-32')]) == {'active': 1, 'stale': 3, 'free': 1}


def test_stale_assignment_event_fires_once(env):
  t = 1_800_000_000.0
  s = snap(t)
  s['slots'] = dict(stale={'q1:1': dict(owner='old', lifecycle='COMPLETED', region='us-east5', accelerator='v6e-32')})
  _, ev = monitor.watch_once(now=t, snap=s)
  assert [e['kind'] for e in ev if e['sev'] == 'action'] == ['stale_assignment']
  s2 = dict(s, at=t + 600)
  _, ev = monitor.watch_once(now=t + 600, snap=s2)
  assert not [e for e in ev if e['kind'] == 'stale_assignment']


def test_training_must_run_in_its_buckets_region(env, monkeypatch):
  tmp, status = env
  cfg = store.load_json(tmp / 'config.json')
  cfg['buckets'] = {'rebecca_east5': 'us-east5', 'rebecca_europe_west4': 'europe-west4'}
  (tmp / 'config.json').write_text(json.dumps(cfg))
  (tmp / 'experiments.json').write_text(json.dumps({'experiments': {'e': dict(
      title='t', kind='training', regions={'us-east5': 'rebecca_east5'}, unit='e.service', expect_running=True,
      status_path=str(status), jobman_experiment='exp1')}}))
  t = 1_800_000_000.0
  s = snap(t)
  s['runs']['e']['live'][0]['tpu_name'] = 'rebecca-v6e-32-eu'
  s['slots'] = dict(zones={'rebecca-v6e-32-eu': 'europe-west4-a'})
  _, ev = monitor.watch_once(now=t, snap=s)
  bad = [e for e in ev if e['kind'] == 'training_region']
  assert len(bad) == 1 and 'rebecca_europe_west4' in bad[0]['msg']
  s['slots'] = dict(zones={'rebecca-v6e-32-eu': 'us-east5-b'})
  _, ev = monitor.watch_once(now=t + 600, snap=dict(s, at=t + 600))
  assert any(e['kind'] == 'cleared' and e['key'].startswith('training_region') for e in ev)


def test_training_region_registry_rules():
  cfg = dict(buckets={'rebecca_east5': 'us-east5', 'rebecca_europe_west4': 'europe-west4'})
  assert 'no "regions"' in monitor.training_region_problem(dict(kind='training'), cfg)
  assert 'own bucket' in monitor.training_region_problem(dict(regions={'europe-west4': 'rebecca_east5'}), cfg)
  assert monitor.training_region_problem(dict(regions={'europe-west4': 'rebecca_europe_west4'}), cfg) is None


def test_plan_start_refuses_training_without_regional_bucket(env):
  tmp, status = env
  (tmp / 'experiments.json').write_text(json.dumps({'experiments': {'t': dict(title='t', kind='training', status_path=str(status))}}))
  planlib.save({'budget': {'chip_hours': 100}, 'items': [dict(id='a', status='ready', est_chip_hours=5, experiment='t'),
                                                          dict(id='b', status='ready', est_chip_hours=5, experiment='nope')]})
  with pytest.raises(SystemExit, match='regions'):
    planlib.start('a', 'go')
  with pytest.raises(SystemExit, match='register'):
    planlib.start('b', 'go')
