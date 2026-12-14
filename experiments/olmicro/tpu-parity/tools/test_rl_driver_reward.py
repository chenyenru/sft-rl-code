"""rl_driver.py --task: math (the default) launches remote.sh rl with exactly the old arguments, science adds the task.
No TPU, no ssh: remote(), the TPU state and the result read are stubbed.
  uv run --no-project --with pytest python -I -m pytest -q test_rl_driver_reward.py
"""
import argparse
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position


@pytest.fixture(autouse=True)
def _restore_claim_prefix(monkeypatch):
  monkeypatch.setattr(rl_driver, 'CLAIM_PREFIX', rl_driver.CLAIM_PREFIX)   # main() appends the task to it


def run_drive(monkeypatch, tmp_path, **extra):
  calls = []

  def remote(op, cj, *args, hosts=1, timeout=600):
    calls.append((op, args, hosts))
    return {'stage': (0, 'STAGED 1G abcdefabcdef', ''), 'pipe': (0, 'started pipeline on 8 workers', ''),
            'status': (0, 'DONE: all 8 workers; ok', ''), 'rl': (0, 'started rl 0123456789abcdef on 8 workers', ''),
            'rl-stage': (0, 'PRESTAGED 0123456789abcdef', ''),
            'rl-staged': (0, 'started rl 0123456789abcdef on 8 workers', '')}[op]
  monkeypatch.setattr(rl_driver, 'remote', remote)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: 'READY')
  monkeypatch.setattr(pd, 'remote', lambda op, cj, cmd, timeout=600: (0, 'RL_DONE run=R 1 config-ok', ''))
  monkeypatch.setattr(pd, 'log', lambda msg: None)
  monkeypatch.setattr(pd, 'OUT', tmp_path)
  monkeypatch.setattr(rl_driver.time, 'sleep', lambda s: None)
  st = pd.State(tmp_path / 'state.json')
  a = argparse.Namespace(run='R', num_batches=121, region='us-central1', data=pathlib.Path('/x/pool.parquet'),
                         max_target=17408, **extra)
  claim = dict(accelerator='v6e-32', tpu='t', zone='us-central1-b')
  assert rl_driver.drive(tmp_path, st, float('inf'), claim, 'c', a, 0.0) == 'done'
  ops = [c[0] for c in calls]
  # the run's files are pre-staged once, right after the setup pipeline starts, with exactly the launch's arguments
  stage = [c for c in calls if c[0] == 'rl-stage']
  assert ops.index('pipe') + 1 == ops.index('rl-stage') < ops.index('status') and len(stage) == 1
  launch = [c for c in calls if c[0] in ('rl', 'rl-staged')]
  assert [c[0] for c in launch] == ['rl-staged'] and stage[0][1:] == launch[0][1:]   # verified pre-stage: no second copy
  return [('rl',) + c[1:] for c in launch]


OLD_ARGS = ('R', '121', 'rebecca_central1', '/x/pool.parquet', '17408', 'v6e-32')


def test_math_default_launch_is_unchanged(monkeypatch, tmp_path):
  assert run_drive(monkeypatch, tmp_path) == [('rl', OLD_ARGS, 8)]                 # a caller's namespace without task
  assert run_drive(monkeypatch, tmp_path, task='math') == [('rl', OLD_ARGS, 8)]


def test_science_adds_the_task(monkeypatch, tmp_path):
  assert run_drive(monkeypatch, tmp_path, task='science') == [('rl', OLD_ARGS + ('science',), 8)]


def test_science_refused_under_a_wrapper_launch(monkeypatch, tmp_path):
  monkeypatch.setattr(rl_driver, 'remote', lambda *a, **k: None)   # as gemma4-e4b rl/zero and rlzero-1.4b do
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-test')   # a valid science name: only the wrapper is wrong
  monkeypatch.setattr(rl_driver.argparse.ArgumentParser, 'error', lambda self, msg: pytest.fail(msg) if 'wrapper' not in msg else sys.exit(2))
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


def _science_argv(monkeypatch, tmp_path, run, task='science'):
  data = tmp_path / 'p.parquet'
  data.write_bytes(b'')
  monkeypatch.setattr(sys, 'argv', ['rl_driver.py', str(tmp_path), str(tmp_path / 'out'), '--run', run, '--num-batches',
                                    '1', '--data', str(data), '--accs', 'v6e-32', '--task', task])


def test_science_needs_a_science_run_name(monkeypatch, tmp_path):
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-60k-c1-16k-20261206')
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


def test_science_refuses_a_math_state_dir(monkeypatch, tmp_path):
  if not (pd.AN / 'claim_slot.py').exists():
    pytest.skip('no claim_slot.py here')
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-test')
  (tmp_path / 'out').mkdir()
  state = '{"chip_hours": 3.0, "claims": 2, "open": {"name": "olmicro-rl-x", "chips": 32, "t0": 0}}'
  (tmp_path / 'out' / 'state.json').write_text(state)
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda *a: pytest.fail('must not touch the open claim'))
  assert rl_driver.main() == 2
  assert (tmp_path / 'out' / 'state.json').read_text() == state


def test_math_refuses_a_science_state_dir(monkeypatch, tmp_path):
  if not (pd.AN / 'claim_slot.py').exists():
    pytest.skip('no claim_slot.py here')
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-60k-x', task='math')
  (tmp_path / 'out').mkdir()
  state = '{"chip_hours": 1.0, "claims": 1, "open": {"name": "olmicro-rl-science-x", "chips": 32, "t0": 0}, "task": "science"}'
  (tmp_path / 'out' / 'state.json').write_text(state)
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda *a: pytest.fail('must not touch the open claim'))
  assert rl_driver.main() == 2
  assert (tmp_path / 'out' / 'state.json').read_text() == state


def test_science_claims_under_its_own_prefix(monkeypatch, tmp_path):
  if not (pd.AN / 'claim_slot.py').exists():
    pytest.skip('no claim_slot.py here')
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-test')
  names = []

  def claim_one(name, region, accs):
    names.append(name)
    raise RuntimeError('stop here')
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(sys, 'argv', sys.argv + ['--cap', 'inf'])
  assert rl_driver.main() == 3
  assert names and names[0].startswith('olmicro-rl-science-')
  assert json.loads((tmp_path / 'out' / 'state.json').read_text())['task'] == 'science'


def test_math_refuses_a_science_run_name(monkeypatch, tmp_path):
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-test', task='math')
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


def test_science_leaves_the_module_claim_prefix_alone(monkeypatch, tmp_path):
  test_science_claims_under_its_own_prefix(monkeypatch, tmp_path)
  assert rl_driver.CLAIM_PREFIX == 'olmicro-rl'


def test_science_max_target_must_leave_a_response(monkeypatch, tmp_path):
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-test')
  monkeypatch.setattr(sys, 'argv', sys.argv + ['--max-target', '2048'])
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


def test_a_wrapper_may_forward_a_science_label_as_math(monkeypatch, tmp_path):
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-base-science', task='math')   # as eval_driver.py forwards --label
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: 'done')
  monkeypatch.setattr(rl_driver.argparse.ArgumentParser, 'error', lambda self, msg: pytest.fail(msg))
  monkeypatch.setattr(pd, 'claim_one', lambda *a: (_ for _ in ()).throw(RuntimeError('stop here')))
  monkeypatch.setattr(sys, 'argv', sys.argv + ['--cap', 'inf'])
  if (pd.AN / 'claim_slot.py').exists():
    assert rl_driver.main() == 3


@pytest.mark.parametrize('max_target,ok', [(None, True), ('18432', True), ('9216', True), ('33792', False), ('18433', False)])
def test_science_max_target_defaults_to_and_caps_at_18432(monkeypatch, tmp_path, max_target, ok):
  if not (pd.AN / 'claim_slot.py').exists():
    pytest.skip('no claim_slot.py here')
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-test')
  monkeypatch.setattr(sys, 'argv', sys.argv + ['--cap', 'inf'] + (['--max-target', max_target] if max_target else []))
  seen = []
  monkeypatch.setattr(pd, 'claim_one', lambda *a: (_ for _ in ()).throw(RuntimeError('stop here')))
  real_state = pd.State

  def state(path):
    seen.append(True)
    return real_state(path)
  monkeypatch.setattr(pd, 'State', state)
  if ok:
    assert rl_driver.main() == 3 and seen
  else:
    with pytest.raises(SystemExit) as e:
      rl_driver.main()
    assert e.value.code == 2 and not seen


def test_science_full_task_launch_args(monkeypatch, tmp_path):
  assert run_drive(monkeypatch, tmp_path, task='science-full') == [('rl', OLD_ARGS + ('science-full',), 8)]


def test_science_full_task(monkeypatch, tmp_path):
  if not (pd.AN / 'claim_slot.py').exists():
    pytest.skip('no claim_slot.py here')
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-full-test', task='science-full')
  names = []
  monkeypatch.setattr(pd, 'claim_one', lambda name, *a: (names.append(name), (_ for _ in ()).throw(RuntimeError('stop')))[1])
  monkeypatch.setattr(sys, 'argv', sys.argv + ['--cap', 'inf'])
  assert rl_driver.main() == 3 and names[0].startswith('olmicro-rl-science-full-')
  assert json.loads((tmp_path / 'out' / 'state.json').read_text())['task'] == 'science-full'


@pytest.mark.parametrize('task,run', [('science', 'olmicro27b-rlzero-science-full-x'),      # the open arm on a full run
                                      ('science-full', 'olmicro27b-rlzero-science-x'),       # the full arm on an open run
                                      ('math', 'olmicro27b-rlzero-science-full-x')])
def test_tasks_never_share_a_run_name(monkeypatch, tmp_path, task, run):
  _science_argv(monkeypatch, tmp_path, run, task=task)
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


def test_a_task_never_adopts_another_tasks_fresh_out_dir(monkeypatch, tmp_path):
  if not (pd.AN / 'claim_slot.py').exists():
    pytest.skip('no claim_slot.py here')
  _science_argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-science-full-test', task='science-full')
  (tmp_path / 'out').mkdir()
  state = '{"chip_hours": 0.0, "claims": 0, "open": null, "task": "science"}'   # the waiting science arm's state
  (tmp_path / 'out' / 'state.json').write_text(state)
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  assert rl_driver.main() == 2
  assert (tmp_path / 'out' / 'state.json').read_text() == state


def test_wrappers_keep_no_prestage_and_60s_polls(monkeypatch, tmp_path):
  """drive() reused by a wrapper (another CLAIM_PREFIX): no rl-stage call and the old 60 s setup polls; OLMicro's own
  runs pre-stage and poll every SETUP_POLL_S while the setup pipeline runs."""
  for prefix, stage_calls, first_sleep in (('e4b-rlzero', 0, 60), ('olmicro-rl', 1, rl_driver.SETUP_POLL_S)):
    calls, sleeps = [], []

    def remote(op, cj, *args, hosts=1, timeout=600):
      calls.append(op)
      return {'stage': (0, 'STAGED 1G abcdefabcdef', ''), 'pipe': (0, 'started pipeline on 8 workers', ''),
              'status': (0, 'DONE: all 8 workers; ok', ''), 'rl': (0, 'started rl 0123456789abcdef on 8 workers', ''),
              'rl-stage': (0, 'PRESTAGED 0123456789abcdef', ''),
              'rl-staged': (0, 'started rl 0123456789abcdef on 8 workers', ''), 'sh': (1, '', '')}[op]
    monkeypatch.setattr(rl_driver, 'CLAIM_PREFIX', prefix)
    monkeypatch.setattr(rl_driver, 'remote', remote)
    monkeypatch.setattr(pd, 'tpu_state', lambda claim: 'READY')
    monkeypatch.setattr(pd, 'remote', lambda op, cj, cmd, timeout=600: (0, 'RL_DONE run=R 1 config-ok', ''))
    monkeypatch.setattr(pd, 'log', lambda msg: None)
    monkeypatch.setattr(pd, 'OUT', tmp_path)
    monkeypatch.setattr(rl_driver.time, 'sleep', sleeps.append)
    st = pd.State(tmp_path / f'state-{prefix}.json')
    a = argparse.Namespace(run='R', num_batches=121, region='us-central1', data=pathlib.Path('/x/pool.parquet'),
                           max_target=17408)
    claim = dict(accelerator='v6e-32', tpu='t', zone='us-central1-b')
    assert rl_driver.drive(tmp_path, st, float('inf'), claim, 'c', a, 0.0) == 'done'
    assert calls.count('rl-stage') == stage_calls and sleeps[0] == first_sleep and sleeps[-1] == pd.POLL_S


def test_unknown_state_tolerance_is_time_based(monkeypatch, tmp_path):
  """Five minutes of UNKNOWN TPU state in a row end the claim, at 15 s polls as at 60 s ones (not 5 quick polls)."""
  states = iter(['UNKNOWN'] * 18 + ['READY'] * 50)
  monkeypatch.setattr(rl_driver, 'CLAIM_PREFIX', 'olmicro-rl')
  clock = [0.0]   # wall clock: each sleep advances it by its length, each status call by 1 s
  monkeypatch.setattr(rl_driver.time, 'monotonic', lambda: clock[0])

  def remote(op, cj, *args, hosts=1, timeout=600):
    return {'stage': (0, 'STAGED 1G abcdefabcdef', ''), 'pipe': (0, 'started pipeline on 8 workers', ''),
            'status': (0, 'DONE: all 8 workers; ok', ''), 'rl': (0, 'started rl 0123456789abcdef on 8 workers', ''),
            'rl-stage': (0, 'PRESTAGED 0123456789abcdef', ''),
            'rl-staged': (0, 'started rl 0123456789abcdef on 8 workers', ''), 'sh': (1, '', '')}[op]
  monkeypatch.setattr(rl_driver, 'remote', remote)
  def state(claim, it=None):
    clock[0] += 1
    return next(it or states)
  monkeypatch.setattr(pd, 'tpu_state', state)
  monkeypatch.setattr(pd, 'remote', lambda op, cj, cmd, timeout=600: (0, 'RL_DONE run=R 1 config-ok', ''))
  monkeypatch.setattr(pd, 'log', lambda msg: None)
  monkeypatch.setattr(pd, 'OUT', tmp_path)
  monkeypatch.setattr(rl_driver.time, 'sleep', lambda s: clock.__setitem__(0, clock[0] + s))
  st = pd.State(tmp_path / 'state.json')
  a = argparse.Namespace(run='R', num_batches=121, region='us-central1', data=pathlib.Path('/x/pool.parquet'),
                         max_target=17408)
  claim = dict(accelerator='v6e-32', tpu='t', zone='us-central1-b')
  assert rl_driver.drive(tmp_path, st, float('inf'), claim, 'c', a, 0.0) == 'done'   # 18 UNKNOWN polls: 15 + 17 x 16 = 287 s < 300 s
  states2 = iter(['UNKNOWN'] * 40)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: state(claim, states2))
  assert rl_driver.drive(tmp_path, pd.State(tmp_path / 'state2.json'), float('inf'), claim, 'c', a, 0.0) == 'lost'
  slow = iter(['UNKNOWN'] * 40)   # status calls that each take 120 s: lost after ~5 min of wall clock, not 20 polls

  def slow_state(claim):
    clock[0] += 120
    return next(slow)
  monkeypatch.setattr(pd, 'tpu_state', slow_state)
  t0 = clock[0]
  assert rl_driver.drive(tmp_path, pd.State(tmp_path / 'state3.json'), float('inf'), claim, 'c', a, 0.0) == 'lost'
  assert clock[0] - t0 < 5 * 60 + 2 * (15 + 120)   # ~5 min of UNKNOWN plus one slow poll, not 20 polls (45 min)
