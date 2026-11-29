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
  cfg = dict(poll_minutes=10, fleet_enabled=False, thresholds=dict(disk_free_gb=0, status_stale_min=30, stall_min=120, idle_tpu_min=10),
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


def snap(at, step=10, status='PLACED', unit='active', evals=None, progress_at=None, live=True, disk=50.0, age=0, phase_at=None):
  return dict(at=at, disk_free_gb=disk, errors={}, units={'e.service': unit}, board={}, runs={'e': dict(
      at=at - age, age=age, phase='TRAIN', prepare='READY',
      runs={'r': dict(status=status, step=step, updates=1404, loss=0.6, progress_at=progress_at or at, save_steps='468,936,1404')},
      evals=evals or {}, live=[dict(session='s1', accelerator='v6e-32', phase='TRAIN', run='r', phase_at=phase_at)] if live else [])})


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
  # unit down with a stale status file: one action event, not repeated while it stays down, auto-acked once it has
  # been gone for two polls (debounce)
  _, ev = monitor.watch_once(now=t + 1200, snap=snap(t + 1200, step=480, unit='failed', age=3600))
  down = [e for e in ev if e['kind'] == 'unit_down']
  assert len(down) == 1 and down[0]['sev'] == 'action'
  _, ev = monitor.watch_once(now=t + 1800, snap=snap(t + 1800, step=490, unit='failed', age=3600))
  assert not [e for e in ev if e['kind'] == 'unit_down']
  assert any(e['id'] == down[0]['id'] for e in store.pending())
  _, ev = monitor.watch_once(now=t + 2400, snap=snap(t + 2400, step=500))
  assert not any(e['kind'] == 'cleared' for e in ev)  # first poll without it: not yet
  _, ev = monitor.watch_once(now=t + 3000, snap=snap(t + 3000, step=510))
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
  assert 'run_done' in kinds
  assert 'checkpoint' in kinds  # crossed 468 and 936 (not 1404, the final step)
  _, ev = monitor.watch_once(now=t + 4 * 3600 + 600, snap=snap(t + 4 * 3600 + 600, step=1404, status='DONE', live=False,
                                                               evals={'ep1': dict(status='DONE', failures=0)}))
  assert any(e['kind'] == 'cleared' and e['key'].startswith('stalled') for e in ev)  # gone for two polls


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
  monitor.watch_once(now=t + 600, snap=dict(s, at=t + 600))
  _, ev = monitor.watch_once(now=t + 1200, snap=dict(s, at=t + 1200))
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


def test_codex_roles_match_claude_agents():
  from hxlib import agents  # pylint: disable=import-outside-toplevel
  names = [a['name'] for a in agents.claude_agents()]
  assert set(names) >= {'run-diagnoser', 'capacity-scout', 'eval-reporter'}
  assert agents.drift() == [], 'run `python3 harness/hx.py agents --sync`'


def test_post_tool_reminds_after_codex_patch(env, monkeypatch):
  tmp, status = env
  (tmp / 'experiments.json').write_text(json.dumps({'experiments': {'e': dict(
      title='t', unit='e.service', status_path=str(status), code_paths=[str(tmp / 'sup')], host_paths=[])}}))
  inp = {'tool_name': 'apply_patch', 'cwd': str(tmp), 'tool_input': {'command': '*** Begin Patch\n*** Update File: sup/x.py\n*** End Patch'}}
  r = hooks.post_tool(inp, store.config())
  assert 'Restart' in r['hookSpecificOutput']['additionalContext']


# ---- review findings (Fable, 2026-11-28)

def test_renamed_unit_with_fresh_status_is_not_down(env):
  t = 1_800_000_000.0
  _, ev = monitor.watch_once(now=t, snap=snap(t, unit='inactive', age=30))
  assert not [e for e in ev if e['kind'] == 'unit_down']
  assert [e['sev'] for e in ev if e['kind'] == 'unit_mismatch'] == ['user']


def test_unreadable_poll_neither_storms_nor_hides(env):
  t = 1_800_000_000.0
  done = {f'ep{i}': dict(status='DONE', failures=0) for i in range(5)}
  monitor.watch_once(now=t, snap=snap(t, evals=done))
  bad = snap(t + 600)
  bad['runs']['e'] = dict(error='unreadable')
  bad['errors'] = {'status:e': 'unreadable'}
  monitor.watch_once(now=t + 600, snap=bad)
  _, ev = monitor.watch_once(now=t + 1200, snap=snap(t + 1200, step=1404, status='DONE', live=False, evals=done))
  kinds = [e['kind'] for e in ev]
  assert 'eval_done' not in kinds  # no re-fire of the five finished evals
  assert 'run_done' in kinds  # the run that finished during the gap is seen


def test_first_seen_experiment_does_not_storm(env):
  t = 1_800_000_000.0
  s = snap(t, evals={f'ep{i}': dict(status='DONE') for i in range(3)})
  monitor.watch_once(now=t, snap=dict(s, runs={}))
  _, ev = monitor.watch_once(now=t + 600, snap=dict(s, at=t + 600))
  assert not [e for e in ev if e['kind'] == 'eval_done']
  failed = snap(t + 1200, status='FAILED')
  failed['runs']['f'] = failed['runs'].pop('e')
  _, ev = monitor.watch_once(now=t + 1200, snap=failed)
  assert [e['kind'] for e in ev if e['sev'] == 'action' and e['kind'] == 'run_failed']


def test_board_error_keeps_board_conditions(env):
  t = 1_800_000_000.0
  s = snap(t)
  s['slots'] = dict(stale={'q1:1': dict(owner='old', lifecycle='COMPLETED', region='us-east5', accelerator='v6e-32')})
  _, ev = monitor.watch_once(now=t, snap=s)
  first = [e for e in ev if e['kind'] == 'stale_assignment']
  broken = snap(t + 600)
  broken['errors'] = {'board': 'timeout'}
  for i in range(3):
    _, ev = monitor.watch_once(now=t + 600 * (i + 1), snap=dict(broken, at=t + 600 * (i + 1)))
    assert not [e for e in ev if e['kind'] in ('cleared', 'stale_assignment')]
  assert any(e['id'] == first[0]['id'] for e in store.pending())


def test_flapping_condition_does_not_refire(env):
  t = 1_800_000_000.0
  def with_label(at, label):
    s = snap(at)
    s['board'] = {'exp1': dict(label=label, lifecycle='ACTIVE', reason='r')}
    return s
  fired = 0
  for i, label in enumerate(['Assignment mismatch', 'Waiting', 'Assignment mismatch', 'Waiting', 'Assignment mismatch']):
    _, ev = monitor.watch_once(now=t + 600 * i, snap=with_label(t + 600 * i, label))
    fired += len([e for e in ev if e['kind'] == 'board_mismatch'])
  assert fired == 1


def test_ledger_skips_dead_supervisor_and_caps_gaps(env):
  t = 1_800_000_000.0
  monitor.watch_once(now=t, snap=snap(t))
  monitor.watch_once(now=t + 600, snap=snap(t + 600, age=7200))  # status file 2 h old: supervisor not alive
  assert store.load_json(store.state_dir() / 'ledger.json')['total'] == 0
  monitor.watch_once(now=t + 1200, snap=snap(t + 1200))
  monitor.watch_once(now=t + 1200 + 7200, snap=snap(t + 1200 + 7200))  # 2 h gap: billed as 30 min
  assert store.load_json(store.state_dir() / 'ledger.json')['total'] == pytest.approx(32 * (600 + 1800) / 3600)


def test_committed_shares_experiment_use():
  plan = {'items': [dict(id='a', status='running', experiment='e', est_chip_hours=100, started_at=1, chip_hours_at_start=0),
                    dict(id='b', status='running', experiment='e', est_chip_hours=100, started_at=2, chip_hours_at_start=0)]}
  assert planlib.committed(plan, {'by_experiment': {'e': 60}}) == pytest.approx(140)  # not 80


def test_stall_measured_from_this_placement(env):
  t = 1_800_000_000.0
  old_step = t - 5 * 3600
  monitor.watch_once(now=t, snap=snap(t, progress_at=old_step, phase_at=t - 60))
  _, ev = monitor.watch_once(now=t + 600, snap=snap(t + 600, progress_at=old_step, phase_at=t - 60))
  assert not [e for e in ev if e['kind'] == 'stalled']  # re-placed a minute ago: not a stall
  _, ev = monitor.watch_once(now=t + 3 * 3600, snap=snap(t + 3 * 3600, progress_at=old_step, phase_at=t - 60))
  assert [e for e in ev if e['kind'] == 'stalled']  # training for 3 h with no step: a stall


def test_headless_ack_rules(env, monkeypatch):
  from hxlib import cli  # pylint: disable=import-outside-toplevel
  a = store.make_event('run_done', 'action', 'k', 'm')
  u = store.make_event('wake_failed', 'user', 'w', 'auth')
  store.append_events([a, u])
  monkeypatch.setenv('HARNESS_ORCHESTRATOR', '1')
  with pytest.raises(SystemExit, match='messages for the user'):
    cli.main(['ack', u['id'], '--note', 'x'])
  cli.main(['ack', 'all-pending', '--note', 'x'])
  assert [e['id'] for e in store.pending()] == [u['id']]


def test_incomplete_wakes_back_off_and_only_urgent_events_cut_the_wait(env):
  t = time.time()
  store.append_events([store.make_event('daily_review', 'action', 'd', 'm', at=t)])
  wake.save_wakes(store.config(), [dict(id='w1', at=t, status='incomplete')])
  assert not wake.should_wake(store.config(), now=t + 31 * 60)[0]  # doubled to 60 min
  assert wake.should_wake(store.config(), now=t + 61 * 60)[0]
  wake.save_wakes(store.config(), [dict(id='w2', at=t, status='done')])
  store.append_events([store.make_event('board_mismatch', 'action', 'b', 'm', at=t + 60)])
  assert not wake.should_wake(store.config(), now=t + 11 * 60)[0]  # not urgent: waits the full interval
  store.append_events([store.make_event('run_failed', 'action', 'r', 'm', at=t + 120)])
  assert wake.should_wake(store.config(), now=t + 11 * 60)[0]


def test_crashed_supervisor_is_down_not_renamed(env):
  t = 1_800_000_000.0
  monitor.watch_once(now=t, snap=snap(t, age=60))
  frozen = snap(t + 600, unit='failed', age=660)  # status at t-60, not advancing
  frozen['runs']['e']['at'] = t - 60
  _, ev = monitor.watch_once(now=t + 600, snap=frozen)
  assert [e['sev'] for e in ev if e['kind'] == 'unit_down'] == ['action']
  assert not [e for e in ev if e['kind'] == 'unit_mismatch']


def test_relaunched_supervisor_is_renamed_not_down(env):
  t = 1_800_000_000.0
  monitor.watch_once(now=t, snap=snap(t, unit='failed', age=30))
  _, ev = monitor.watch_once(now=t + 600, snap=snap(t + 600, unit='failed', age=30))
  assert not [e for e in ev if e['kind'] == 'unit_down']


def test_no_stall_from_a_stale_status_file(env):
  t = 1_800_000_000.0
  _, ev = monitor.watch_once(now=t, snap=snap(t, progress_at=t - 5 * 3600, age=4 * 3600))
  assert not [e for e in ev if e['kind'] == 'stalled']


def test_single_read_error_does_not_wake(env):
  t = 1_800_000_000.0
  monitor.watch_once(now=t, snap=snap(t))
  bad = snap(t + 600)
  bad['errors'] = {'board': 'timeout'}
  _, ev = monitor.watch_once(now=t + 600, snap=bad)
  assert not [e for e in ev if e['kind'] == 'watch_error']
  _, ev = monitor.watch_once(now=t + 1200, snap=dict(bad, at=t + 1200))
  assert [e for e in ev if e['kind'] == 'watch_error']


def test_board_flap_with_longer_gaps_does_not_refire(env):
  t = 1_800_000_000.0
  pattern = ['Assignment mismatch', 'Waiting', 'Waiting', 'Assignment mismatch', 'Waiting', 'Waiting', 'Waiting', 'Assignment mismatch']
  fired = 0
  for i, label in enumerate(pattern):
    s = snap(t + 600 * i)
    s['board'] = {'exp1': dict(label=label, lifecycle='ACTIVE', reason='r')}
    _, ev = monitor.watch_once(now=t + 600 * i, snap=s)
    fired += len([e for e in ev if e['kind'] == 'board_mismatch'])
  assert fired == 1


def test_codex_roles_read_only_where_tools_have_no_edit():
  from hxlib import agents  # pylint: disable=import-outside-toplevel
  roles = {a['name']: agents.codex_role(a) for a in agents.claude_agents()}
  assert 'sandbox_mode = "read-only"' in roles['run-diagnoser'] and 'sandbox_mode' not in roles['eval-reporter']
  assert agents.toml_str('a "b"\nc') == '"a \\"b\\"\\nc"'


def test_env_file_vars_parses_like_systemd(tmp_path):
  from hxlib import wake
  f = tmp_path / 'env'
  f.write_text('# comment\nCLAUDE_CODE_OAUTH_TOKEN=sk-test-123\nQUOTED="a b"\nexport SKIPPED=1\nSINGLE=\'x\'\nbad line\n1BAD=x\n\n')
  assert wake.env_file_vars(f) == {'CLAUDE_CODE_OAUTH_TOKEN': 'sk-test-123', 'QUOTED': 'a b', 'SINGLE': 'x'}
  assert wake.env_file_vars(tmp_path / 'missing') == {}


def test_redact_hides_known_values_and_token_shapes():
  from hxlib import wake
  text = 'auth failed for sk-ant-oat01-ABCDEFGHijkl_mn and secret-value-42 here'
  assert wake.redact(text, ['secret-value-42']) == 'auth failed for [redacted] and [redacted] here'


def test_forced_wake_with_pending_events_starts_the_unit(env, monkeypatch, capsys):  # noqa: F811
  from hxlib import cli, wake, store as st
  calls = []
  monkeypatch.setattr(wake, 'should_wake', lambda cfg: (False, 'backoff'))
  monkeypatch.setattr(wake, 'trigger', lambda cfg: calls.append('trigger') or 'started unit')
  monkeypatch.setattr(wake, 'orchestrate', lambda cfg, force=False: calls.append('orchestrate') or 0)
  monkeypatch.setattr(st, 'pending', lambda cfg, sevs=None: [dict(id='e1')])
  cli.cmd_wake(type('A', (), dict(force=True))(), {})
  monkeypatch.setattr(st, 'pending', lambda cfg, sevs=None: [])
  cli.cmd_wake(type('A', (), dict(force=True))(), {})
  assert calls == ['trigger', 'orchestrate']
