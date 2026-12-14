"""The three claim-safety fixes of 2026-12-14 (Codex c20261213-202836), without hosts, Jobman or buckets:
1. a claim stays open after an unconfirmed kill on a READY slice, one host or many (rl_driver, probe_driver);
2. a claim attempt is recorded and TERM held until its outcome is, and the next start reconciles a recorded attempt
   before any recovery, claim or RETIRE;
3. an open record names its workload, and recovery never sends one workload's kill to another's claim.
  cd experiments/olmicro/tpu-parity/tools && python3 -I -m pytest -q test_claim_safety.py
"""
import json
import os
import pathlib
import signal
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_driver  # noqa: E402  pylint: disable=wrong-import-position
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position
import score_driver  # noqa: E402  pylint: disable=wrong-import-position
import mh_eval_driver  # noqa: E402  pylint: disable=wrong-import-position
import split_driver  # noqa: E402  pylint: disable=wrong-import-position
from test_claims import (RECEIPT, an, log_text, open_state, recovery_stubs,  # noqa: E402,F401  pylint: disable=unused-import
                         rl_argv)

EVAL_ARGV = ['--label', 'l', '--ckpt', 'gs://rebecca_east5/c', '--eval-out', 'gs://rebecca_east5/o', '--accs', 'v6e-8']


@pytest.fixture(autouse=True)
def _signals():
  """Every test ends with TERM/INT/HUP unblocked and the TERM handler restored, whatever main() did."""
  handler = signal.getsignal(signal.SIGTERM)
  yield
  signal.pthread_sigmask(signal.SIG_UNBLOCK, pd.HELD)
  signal.signal(signal.SIGTERM, handler)


def blocked():
  return signal.SIGTERM in signal.pthread_sigmask(signal.SIG_BLOCK, [])


def state():
  return json.loads((pd.OUT / 'state.json').read_text())


def run_eval(monkeypatch, tmp_path):
  (pd.AN / 'claim_slot.py').write_text('')
  monkeypatch.setattr(eval_driver, 'ORIG_RELEASE', pd.release)   # the eval's release wraps the (stubbed) shared one
  monkeypatch.setitem(eval_driver.LAST_KILL, 'ok', True)
  monkeypatch.setattr(sys, 'argv', ['eval_driver.py', str(tmp_path), str(pd.OUT), *EVAL_ARGV, '--cap', '0.001'])
  saved = {k: getattr(rl_driver, k) for k in ('drive', 'KILL', 'time', 'kill_remote')}
  saved_release = pd.release
  try:
    return eval_driver.main()
  finally:   # eval_driver.main installs its own launch, kill and release on the shared modules
    for k, v in saved.items():
      setattr(rl_driver, k, v)
    pd.release = saved_release


# ---------------------------------------------------------------- 1. no release after an unconfirmed kill

def one_attempt(monkeypatch, tmp_path, acc, kill_ok, tpu_after='READY'):
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name, accelerator=acc))
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: 'fail')
  monkeypatch.setattr(rl_driver, 'kill_remote',
                      lambda cj, hosts, cmd: sent.append(('kill', hosts)) or (kill_ok, 'KILLED' if kill_ok else 'STILL_RUNNING'))
  states = iter(['READY'] + [tpu_after] * 10)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: sent.append(('tpu_state',)) or next(states))
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf', '--accs', acc)
  return rl_driver.main(), sent


@pytest.mark.parametrize('acc,hosts', [('v6e-8', 1), ('v6e-32', 8)])
def test_a_claim_stays_open_after_an_unconfirmed_kill_on_a_ready_slice(an, monkeypatch, tmp_path, acc, hosts):
  rc, sent = one_attempt(monkeypatch, tmp_path, acc, kill_ok=False)
  assert rc == 6 and not any(x[0] == 'release' for x in sent)
  assert sent.count(('kill', hosts)) == 3
  assert state()['open'] is not None and 'left claimed' in log_text()


@pytest.mark.parametrize('acc', ['v6e-8', 'v6e-32'])
def test_a_confirmed_kill_or_a_gone_tpu_still_releases(an, monkeypatch, tmp_path, acc):
  rc, sent = one_attempt(monkeypatch, tmp_path, acc, kill_ok=True)
  assert rc == 1 and sent[-1][0] == 'release' and state()['open'] is None
  (pd.OUT / 'state.json').unlink()
  rc, sent = one_attempt(monkeypatch, tmp_path, acc, kill_ok=False, tpu_after='PREEMPTED')
  assert rc == 1 and sent[-1][0] == 'release' and state()['open'] is None


def test_probe_cleanup_keeps_the_claim_after_an_unconfirmed_kill(an, monkeypatch, tmp_path):
  (an / 'claim_slot.py').write_text('')
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'remote', lambda *a, **k: sent.append(('remote',)) or (0, 'STILL_RUNNING', ''))
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name, accelerator='v6e-8'))
  monkeypatch.setattr(pd, 'drive', lambda *a, **k: 'fail')
  monkeypatch.setattr(sys, 'argv', ['probe_driver.py', str(tmp_path), str(pd.OUT), '--cap', 'inf'])
  assert pd.main() == 6 and sent.count(('remote',)) == 3 and not any(x[0] == 'release' for x in sent)
  assert state()['open']['workload'] == pd.PROBE_WORKLOAD


@pytest.mark.parametrize('tpu,want_rc,released', [('READY', 6, False), ('PREEMPTED', 4, True)])
def test_probe_recovery_releases_only_after_a_confirmed_kill_or_with_the_tpu_gone(an, monkeypatch, tmp_path, tpu,
                                                                                  want_rc, released):
  name = open_state(an, name='olmicro-probe-20261206T000000Z', chips=8)
  (an / 'claim_slot.py').write_text('')
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'remote', lambda *a, **k: sent.append(('remote',)) or (0, 'STILL_RUNNING', ''))
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: tpu)
  monkeypatch.setattr(sys, 'argv', ['probe_driver.py', str(tmp_path), str(pd.OUT), '--cap', '0.001'])
  assert pd.main() == want_rc and sent.count(('remote',)) == 3
  assert (('release', name) in sent) == released and (state()['open'] is None) == released


# ---------------------------------------------------------------- 2. claim attempts

def test_a_term_during_the_claim_is_held_until_the_claim_is_recorded_then_cleaned_up(an, monkeypatch, tmp_path):
  sent = recovery_stubs(monkeypatch, 'active')
  seen = {}

  def claim_one(name, region, accs):   # Jobman accepts the claim; the TERM arrives before the driver records it
    seen['claiming'] = state().get('claiming')
    os.kill(os.getpid(), signal.SIGTERM)
    seen['still_here'] = True          # held: the claim call is not cut short
    return dict(RECEIPT, name=name)

  def release(name, t0):
    seen['open_at_release'] = state()['open']
    sent.append(('release', name))
    return True
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(pd, 'release', release)
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: pytest.fail('the TERM lands before any work starts'))
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  with pytest.raises(SystemExit) as ei:
    rl_driver.main()
  assert ei.value.code == 143 and seen['still_here'] and not blocked()
  assert seen['claiming']['name'].startswith('olmicro-rl-') and seen['claiming']['workload'] == 'rl'
  assert seen['open_at_release']['name'] == seen['claiming']['name']        # recorded, then released
  assert seen['open_at_release']['stopped'] is True                         # no work started on it
  assert not any(x[0] == 'kill' for x in sent) and sent[-1][0] == 'release'  # nothing sent to the slice
  assert state()['open'] is None and 'claiming' not in state()


def test_no_slot_and_a_refusal_end_the_attempt_and_an_unknown_outcome_keeps_it(an, monkeypatch, tmp_path):
  recovery_stubs(monkeypatch, 'active')
  calls = []

  def claim_one(name, region, accs):
    calls.append(name)
    if len(calls) == 1:
      return None                       # no slot: the attempt ends, the driver waits
    raise RuntimeError('claim outcome unknown (exit 3)')
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(rl_driver, 'wait_for_slot', lambda *a: (state().get('claiming') is None and not blocked())
                      or pytest.fail('the no-slot wait runs with the attempt ended and signals free'))
  monkeypatch.setattr(rl_driver, 'ready_candidates', lambda region, accs: {})
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == 3 and not blocked()
  assert state()['claiming']['name'] == calls[1]                             # kept for the next start
  monkeypatch.setattr(pd, 'claim_one', lambda *a: (_ for _ in ()).throw(pd.ClaimConfigError('refused')))
  (pd.OUT / 'state.json').unlink()
  assert rl_driver.main() == 2 and 'claiming' not in state() and not blocked()


NONCE = '0123456789abcdef'
ATTEMPT = 'olmicro-rl-20261214T000000Z-1-abcdef'


def claiming_state(an, name=ATTEMPT, receipt=None, spare=False, nonce=NONCE):
  c = dict(name=name, t0=5.0, workload='rl', **({'nonce': nonce} if nonce else {}))
  (pd.OUT / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=None, claiming=c)))
  if receipt is not None:
    (an / f'claim-{name}.json').write_text(json.dumps(receipt))
  if spare:
    (an / f'claim-{name}-dup-0123abcd.json').write_text(json.dumps(dict(RECEIPT, name=f'{name}-dup-0123abcd')))
  return name


def test_a_recorded_attempt_with_its_receipt_is_recovered_as_an_open_claim(an, monkeypatch, tmp_path):
  name = claiming_state(an, receipt=dict(RECEIPT, name=ATTEMPT, nonce=NONCE))
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, '_claim_helper_running', lambda n: False)
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 4                                              # recovered, then too little cap left
  assert sent == [('release', name)]                                        # no work was started: nothing sent
  s = state()
  assert s['open'] is None and 'claiming' not in s and s['claims'] == 2 and 'recovering it as an open claim' in log_text()


def test_a_recorded_attempt_is_recovered_before_retire_is_honoured(an, monkeypatch, tmp_path):
  name = claiming_state(an, receipt=dict(RECEIPT, name=ATTEMPT, nonce=NONCE))
  (pd.OUT / rl_driver.RETIRE).write_text('1797170000 test\n')
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, '_claim_helper_running', lambda n: False)
  monkeypatch.setattr(rl_driver, 'ready_candidates', lambda region, accs: {})
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == rl_driver.RETIRED
  assert sent == [('release', name)] and state()['open'] is None               # released first, then retired


def test_an_attempt_whose_helper_never_started_is_dropped(an, monkeypatch, tmp_path):
  claiming_state(an, nonce=None)                                            # no nonce: claim_slot.py never ran
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, '_claim_helper_running', lambda n: pytest.fail('no helper to wait for'))
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 4 and sent == [] and 'claiming' not in state() and 'never started' in log_text()


@pytest.mark.parametrize('case', ['no_receipt', 'spare', 'not_claim2', 'other_nonce', 'no_nonce_receipt', 'unreadable',
                                  'helper_runs'])
def test_an_attempt_this_driver_cannot_settle_stops_with_nothing_sent(an, monkeypatch, tmp_path, case):
  """Its helper started, and no receipt carries the attempt's nonce: Jobman may hold a claim nobody recorded."""
  name = claiming_state(an, receipt={'not_claim2': dict(tpu='t'), 'unreadable': None,
                                     'other_nonce': dict(RECEIPT, name=ATTEMPT, nonce='f' * 16),
                                     'no_nonce_receipt': dict(RECEIPT, name=ATTEMPT),
                                     'helper_runs': dict(RECEIPT, name=ATTEMPT, nonce=NONCE)}.get(case),
                        spare=case == 'spare')
  if case == 'unreadable':
    (an / f'claim-{name}.json').write_text('{not json')
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, '_claim_helper_running', lambda n: case == 'helper_runs')
  monkeypatch.setattr(pd, 'CLAIM_HELPER_WAIT_S', 0)
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 6 and sent == []
  assert state()['claiming']['name'] == name and state()['open'] is None and 'STOP' in log_text()
  if case != 'helper_runs':
    assert f'--clear-claim-attempt {name} {pd.OUT}' in log_text()


def test_the_helper_check_matches_only_a_claim_slot_process_for_that_name(tmp_path):
  assert not pd._claim_helper_running('olmicro-rl-no-such-claim-0-000000')   # pylint: disable=protected-access


# ---------------------------------------------------------------- 3. workloads

def test_each_kill_names_its_workload():
  assert rl_driver.workload_of(rl_driver.KILL, 'tools/rl_driver.py') == 'rl'
  assert rl_driver.workload_of(rl_driver.KILL, '/r/experiments/gemma4-e4b/openr1-sftrl/rl/zero/driver.py') == 'rl@zero'
  assert rl_driver.workload_of(rl_driver.KILL, '/r/experiments/olmicro/rlzero-1.4b/driver.py') == 'rl@rlzero-1.4b'
  assert rl_driver.workload_of(eval_driver.EVAL_KILL, '/r/rlzero-1.4b/driver.py') == 'eval'   # the kill's own sid wins
  assert rl_driver.workload_of(eval_driver.EVAL_KILL) == 'eval'
  assert rl_driver.workload_of(split_driver.SPLIT_KILL) == 'evalsplit'
  assert rl_driver.workload_of(score_driver.SCORE_KILL) == 'score'
  assert rl_driver.workload_of(mh_eval_driver.MH_KILL) == 'evalmh'
  assert eval_driver.RL_KILL == rl_driver.KILL


def test_the_open_record_names_its_workload(an, monkeypatch, tmp_path):
  seen = {}
  recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  monkeypatch.setattr(pd, 'release', lambda name, t0: seen.setdefault('open', state()['open']) and False)
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: 'done')
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == 6 and seen['open']['workload'] == 'rl'


def test_rl_recovery_never_kills_another_workloads_claim(an, monkeypatch, tmp_path):
  name = open_state(an)
  s = state()
  s['open']['workload'] = 'eval'
  (pd.OUT / 'state.json').write_text(json.dumps(s))
  sent = recovery_stubs(monkeypatch, 'active')
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 6 and sent == [] and state()['open']['name'] == name and 'runs eval work' in log_text()


def test_eval_recovery_never_kills_an_rl_claim(an, monkeypatch, tmp_path):
  name = open_state(an, name='olmicro-rl-20261206T000000Z-e0a1b2c', chips=8)
  s = state()
  s['open']['workload'] = 'rl'
  (pd.OUT / 'state.json').write_text(json.dumps(s))
  sent = recovery_stubs(monkeypatch, 'active')
  assert run_eval(monkeypatch, tmp_path) == 6 and sent == []
  assert state()['open']['name'] == name and 'runs rl work' in log_text()


def eval_open_state(an, **o):
  name = open_state(an, name='olmicro-rl-20261206T000000Z-e0a1b2c', chips=8)
  (an / f'claim-{name}.json').write_text(json.dumps(dict(RECEIPT, accelerator='v6e-8')))
  s = state()
  s['open'].update(o)
  (pd.OUT / 'state.json').write_text(json.dumps(s))
  return name


def test_eval_recovery_of_a_record_without_a_workload_stops_rl_work_too(an, monkeypatch, tmp_path):
  name = eval_open_state(an)
  sent = recovery_stubs(monkeypatch, 'active')
  kills = []
  monkeypatch.setattr(eval_driver, 'kill_remote', lambda cj, hosts, cmd: kills.append(cmd) or (True, 'KILLED'))
  assert run_eval(monkeypatch, tmp_path) == 4                                 # recovered, then too little cap left
  assert kills == [eval_driver.EVAL_KILL, eval_driver._SPLIT_KILL, eval_driver.RL_KILL] and ('release', name) in sent


def test_eval_recovery_of_its_own_record_sends_only_its_kill(an, monkeypatch, tmp_path):
  name = eval_open_state(an, workload='eval')
  sent = recovery_stubs(monkeypatch, 'active')
  kills = []
  monkeypatch.setattr(eval_driver, 'kill_remote', lambda cj, hosts, cmd: kills.append(cmd) or (True, 'KILLED'))
  assert run_eval(monkeypatch, tmp_path) == 4
  assert kills == [eval_driver.EVAL_KILL]                                     # no second kill from rl_driver.main
  assert ('release', name) in sent


def test_eval_recovery_refuses_a_claim_on_several_hosts(an, monkeypatch, tmp_path):
  name = open_state(an, name='olmicro-rl-20261206T000000Z-e0a1b2c', chips=32)   # a v6e-32 receipt: no eval's
  sent = recovery_stubs(monkeypatch, 'active')
  assert run_eval(monkeypatch, tmp_path) == 6 and sent == [] and 'not a single-host slice' in log_text()
  assert state()['open']['name'] == name


# ---------------------------------------------------------------- review follow-ups (Codex c20261213-210347)

def test_a_failed_save_never_leaves_the_signals_blocked(an, monkeypatch):
  st = pd.State(pd.OUT / 'state.json')
  monkeypatch.setattr(pd.State, 'save', lambda self: (_ for _ in ()).throw(OSError('disk full')))
  with pytest.raises(OSError):
    pd.begin_claim(st, 'n', 0.0)
  assert not blocked()
  pd._ATTEMPT.update(mask=signal.pthread_sigmask(signal.SIG_BLOCK, pd.HELD))   # pylint: disable=protected-access
  st.s['claiming'] = dict(name='n')
  with pytest.raises(OSError):
    pd.end_claim(st)
  assert not blocked()


def test_a_term_held_while_the_record_fails_to_save_lands_after_the_cleanup(an, monkeypatch, tmp_path):
  sent = recovery_stubs(monkeypatch, 'active')
  real_open = pd.State.open

  def failing_open(self, *a, **k):   # the claim was made; recording it fails once
    monkeypatch.setattr(pd.State, 'open', real_open)
    raise OSError('disk full')

  def claim_one(name, region, accs):
    os.kill(os.getpid(), signal.SIGTERM)
    return dict(RECEIPT, name=name)
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(pd.State, 'open', failing_open)
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: pytest.fail('nothing runs on an unrecorded claim'))
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  with pytest.raises((SystemExit, OSError)):
    rl_driver.main()
  assert sent[-1][0] == 'release' and not blocked()                          # cleaned up before the TERM landed


@pytest.mark.parametrize('rc,out,want', [(0, 'KILLED', True), (0, 'x\nKILLED\n', True), (0, 'NOT_KILLED', False),
                                         (255, 'KILLED', False), (0, 'KILLED\nSTILL_RUNNING', False), (0, '', False)])
def test_a_kill_is_confirmed_only_by_exit_0_and_an_exact_last_line(monkeypatch, rc, out, want):
  assert pd.kill_confirmed(rc, out) is want
  monkeypatch.setattr(pd, 'remote', lambda *a, **k: (rc, out, ''))
  assert rl_driver.kill_remote('cj', 1, 'k')[0] is want


def test_several_hosts_need_exactly_killed_from_each(monkeypatch):
  monkeypatch.setattr(rl_driver, 'remote', lambda *a, **k: (0, '@@W 0 KILLED\n@@W 1 NOT_KILLED', ''))
  assert rl_driver.kill_remote('cj', 2, 'k')[0] is False
  monkeypatch.setattr(rl_driver, 'remote', lambda *a, **k: (0, '@@W 0 KILLED\n@@W 1 KILLED', ''))
  assert rl_driver.kill_remote('cj', 2, 'k')[0] is True


def test_the_attempt_record_has_the_nonce_before_the_helper_starts(an, monkeypatch):
  st = pd.State(pd.OUT / 'state.json')
  seen = {}

  def run(cmd, timeout):
    seen['nonce'], seen['recorded'] = cmd[3], json.loads((pd.OUT / 'state.json').read_text())['claiming'].get('nonce')
    return 0, json.dumps(dict(reply='claim2', nonce=cmd[3], claimed=False)), ''
  monkeypatch.setattr(pd, 'run', run)
  pd.begin_claim(st, 'olmicro-rl-x-1-aaaaaa', 0.0, workload='rl')
  try:
    assert pd.claim_one('olmicro-rl-x-1-aaaaaa', 'us-east5', 'v6e-8') is None
  finally:
    pd.end_claim(st)
  assert seen['nonce'] == seen['recorded'] and 'claiming' not in state() and not blocked()


def test_the_watchers_count_an_unsettled_attempt(tmp_path, monkeypatch):
  import mh_auto_eval  # pylint: disable=import-outside-toplevel
  import rl_auto_eval  # pylint: disable=import-outside-toplevel
  d = tmp_path / 'o'
  d.mkdir()
  for claiming, want in ((dict(name='n', nonce=NONCE), True), (dict(name='n'), False), (None, False)):
    (d / 'state.json').write_text(json.dumps(dict(open=None, **({'claiming': claiming} if claiming else {}))))
    assert mh_auto_eval.claim_unknown(d) is want
    monkeypatch.setattr(rl_auto_eval, 'out_dir', lambda key, step: d)
    assert rl_auto_eval.claim_open('k', 1) is want


# ---------------------------------------------------------------- second review (Codex c20261213-211251)

def test_a_wrapper_kill_never_reaches_a_slice_when_the_term_came_during_the_claim(an, monkeypatch, tmp_path):
  """E4B arms its broad kill before its idle probe: a TERM held during the claim must not trigger it."""
  sent = recovery_stubs(monkeypatch, 'active')

  def claim_one(name, region, accs):
    os.kill(os.getpid(), signal.SIGTERM)
    return dict(RECEIPT, name=name)
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda *a: pytest.fail('no kill for a claim with nothing started'))
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: pytest.fail('no work after a TERM'))
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  with pytest.raises(SystemExit):
    rl_driver.main()
  assert sent[-1][0] == 'release' and not blocked()


def test_a_failed_release_with_a_held_term_still_exits_6(an, monkeypatch, tmp_path):
  sent = recovery_stubs(monkeypatch, 'active')

  def claim_one(name, region, accs):
    os.kill(os.getpid(), signal.SIGTERM)
    return dict(RECEIPT, name=name)
  real_open = pd.State.open

  def failing_open(self, *a, **k):
    monkeypatch.setattr(pd.State, 'open', real_open)
    raise OSError('disk full')
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(pd.State, 'open', failing_open)
  monkeypatch.setattr(pd, 'release', lambda name, t0: sent.append(('release', name)) and False)
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: pytest.fail('nothing runs'))
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  try:
    rc = rl_driver.main()
  except OSError:
    rc = 'oserror'
  assert rc in (6, 'oserror') and not blocked()                              # never 143 with the claim left open
  assert state()['claiming']['nonce'] if 'nonce' in (state().get('claiming') or {}) else True


def test_probe_recovery_releases_a_stopped_claim_without_sending_anything(an, monkeypatch, tmp_path):
  name = open_state(an, name='olmicro-probe-20261206T000000Z', chips=8)
  s = state()
  s['open'].update(stopped=True, workload=pd.PROBE_WORKLOAD)
  (pd.OUT / 'state.json').write_text(json.dumps(s))
  (an / 'claim_slot.py').write_text('')
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'remote', lambda *a, **k: pytest.fail('nothing to kill on a stopped claim'))
  monkeypatch.setattr(sys, 'argv', ['probe_driver.py', str(tmp_path), str(pd.OUT), '--cap', '0.001'])
  assert pd.main() == 4 and ('release', name) in sent and state()['open'] is None


def test_eval_release_after_the_tpu_was_seen_gone_does_not_ask_again(an, monkeypatch, tmp_path):
  name = eval_open_state(an, workload='eval')
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(eval_driver, 'kill_remote', lambda cj, hosts, cmd: eval_driver.LAST_KILL.update(ok=False) or (False, ''))
  states = iter(['PREEMPTED'])
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: next(states, 'UNKNOWN'))
  assert run_eval(monkeypatch, tmp_path) == 4 and ('release', name) in sent


def test_the_manual_clear_refuses_while_the_helper_runs(an, monkeypatch, capsys):
  claiming_state(an)
  monkeypatch.setattr(pd, '_claim_helper_running', lambda n: True)
  assert pd.clear_claim_attempt(ATTEMPT, pd.OUT) == 6 and state()['claiming']['name'] == ATTEMPT
  monkeypatch.setattr(pd, '_claim_helper_running', lambda n: False)
  assert pd.clear_claim_attempt(ATTEMPT, pd.OUT) == 0 and 'claiming' not in state()


def test_hup_is_not_held():
  assert signal.SIGHUP not in pd.HELD and set(pd.HELD) == {signal.SIGTERM, signal.SIGINT}


@pytest.mark.parametrize('pgrep_rc,want', [(1, 'KILLED'), (0, 'STILL_RUNNING'), (2, 'STILL_RUNNING'), (3, 'STILL_RUNNING')])
def test_the_probe_kill_says_killed_only_when_pgrep_finds_nothing(tmp_path, pgrep_rc, want):
  import subprocess  # pylint: disable=import-outside-toplevel
  for tool, rc in (('pkill', 0), ('pgrep', pgrep_rc), ('sleep', 0)):
    (tmp_path / tool).write_text(f'#!/bin/sh\nexit {rc}\n')
    (tmp_path / tool).chmod(0o755)
  out = subprocess.run(['bash', '-c', pd.KILL], capture_output=True, text=True, env={'PATH': f'{tmp_path}:/usr/bin:/bin'},
                       check=False).stdout.strip()
  assert out == want


# ---------------------------------------------------------------- third review (Codex c20261213-212127)

def test_an_ignored_int_is_no_stop_request_and_work_runs_unmarked(an, monkeypatch, tmp_path):
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: os.kill(os.getpid(), signal.SIGINT) or dict(RECEIPT, name=name))
  seen = {}
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: seen.setdefault('open', state()['open']) and 'fail')
  old = signal.signal(signal.SIGINT, signal.SIG_IGN)
  try:
    rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
    assert rl_driver.main() == 1
  finally:
    signal.signal(signal.SIGINT, old)
  assert 'stopped' not in seen['open'] and ('kill', 8) in sent          # work ran: cleanup kills it, as for any run


def test_a_term_between_the_check_and_the_unmask_sends_no_kill(an, monkeypatch, tmp_path):
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  real = pd.signals_pending

  def late_term():   # the check sees nothing; a TERM arrives right after, while still held
    r = real()
    os.kill(os.getpid(), signal.SIGTERM)
    return r
  monkeypatch.setattr(pd, 'signals_pending', late_term)
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda *a: pytest.fail('nothing of this run reached the slice'))
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: pytest.fail('no work after a TERM'))
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  with pytest.raises(SystemExit):
    rl_driver.main()
  assert sent[-1][0] == 'release' and not blocked()


@pytest.mark.parametrize('entry', ['rl', 'probe'])
def test_a_held_term_and_a_failed_release_exit_6_after_a_successful_save(an, monkeypatch, tmp_path, entry):
  sent = recovery_stubs(monkeypatch, 'active')
  receipt = dict(RECEIPT, accelerator='v6e-8') if entry == 'probe' else RECEIPT
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: os.kill(os.getpid(), signal.SIGTERM) or dict(receipt, name=name))
  monkeypatch.setattr(pd, 'release', lambda name, t0: sent.append(('release', name)) and False)
  if entry == 'rl':
    monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: pytest.fail('nothing runs'))
    rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
    rc = rl_driver.main()
  else:
    (an / 'claim_slot.py').write_text('')
    monkeypatch.setattr(pd, 'drive', lambda *a, **k: pytest.fail('nothing runs'))
    monkeypatch.setattr(sys, 'argv', ['probe_driver.py', str(tmp_path), str(pd.OUT), '--cap', 'inf'])
    rc = pd.main()
  assert rc == 6 and not blocked()                                         # never 143 with the claim still held
  assert state()['open']['stopped'] is True                                 # the next recovery releases it, no kill


def test_the_manual_clear_refuses_while_a_jobman_call_runs(an, monkeypatch):
  claiming_state(an)
  monkeypatch.setattr(pd, '_claim_helper_running', lambda n: False)
  monkeypatch.setattr(pd, '_jobman_call_running', lambda: True)
  assert pd.clear_claim_attempt(ATTEMPT, pd.OUT) == 6 and state()['claiming']['name'] == ATTEMPT


def test_a_wrapper_run_records_its_own_workload(an, monkeypatch, tmp_path):
  seen = {}
  recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  monkeypatch.setattr(pd, 'release', lambda name, t0: seen.setdefault('open', state()['open']) and False)
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: 'done')
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  monkeypatch.setattr(sys, 'argv', ['/r/experiments/olmicro/rlzero-1.4b/driver.py', *sys.argv[1:]])
  assert rl_driver.main() == 6 and seen['open']['workload'] == 'rl@rlzero-1.4b'


# ---------------------------------------------------------------- fourth review (Codex c20261213-212711)

def test_a_new_claim_is_recorded_stopped_until_right_before_drive(an, monkeypatch, tmp_path):
  recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  seen = {}
  real_log = pd.log

  def log(m):
    if m.startswith('claimed '):
      seen['at_claim'] = dict(state()['open'])
    real_log(m)
  monkeypatch.setattr(pd, 'log', log)
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: seen.setdefault('in_drive', dict(state()['open'])) and 'done')
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == 0
  assert seen['at_claim']['stopped'] is True and 'stopped' not in seen['in_drive']


def test_a_restart_after_a_crash_before_drive_releases_without_a_kill(an, monkeypatch, tmp_path):
  """What a driver killed outright between recording the claim and drive() leaves behind."""
  name = open_state(an, fp=pd.claim_fingerprint(RECEIPT))
  s = state()
  s['open'].update(stopped=True, workload='rl')
  (pd.OUT / 'state.json').write_text(json.dumps(s))
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda *a: pytest.fail('nothing of this run reached the slice'))
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 4 and sent == [('release', name)]


def test_an_earlier_claims_unconfirmed_kill_does_not_hold_up_this_release(an, monkeypatch):
  released = []
  monkeypatch.setattr(eval_driver, 'ORIG_RELEASE', lambda n, t0: released.append(n) or True)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: pytest.fail('another claim\'s TPU is not asked about'))
  monkeypatch.setitem(eval_driver.LAST_KILL, 'ok', False)
  monkeypatch.setitem(eval_driver.LAST_KILL, 'claim_json', str(pd.AN / 'claim-old.json'))
  assert eval_driver.release('new', 0.0) is True and released == ['new']


# ---------------------------------------------------------------- fifth review (Codex c20261213-213236)

def test_a_wrapper_that_probes_first_keeps_the_record_stopped_until_the_shared_drive(an, monkeypatch, tmp_path):
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  seen = {}

  def wrapper_drive(stage, st, cap, claim, name, a, t0):   # an idle probe that fails: the shared drive is never called
    seen['during_probe'] = dict(state()['open'])
    return 'fail'
  wrapper_drive.marks_start = True
  monkeypatch.setattr(rl_driver, 'drive', wrapper_drive)
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda *a: pytest.fail('nothing of this run reached the slice'))
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == 1
  assert seen['during_probe']['stopped'] is True and sent[-1][0] == 'release'


def test_the_shared_drive_clears_the_stopped_mark_first(an, monkeypatch):
  st = pd.State(pd.OUT / 'state.json')
  st.open('n', 32, 0.0, stopped=True)
  monkeypatch.setattr(pd, 'CHIPS', dict(pd.CHIPS))
  with pytest.raises(Exception):   # stops at its first remote step, after the mark is cleared
    monkeypatch.setattr(rl_driver, 'remote', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('stop')))
    monkeypatch.setattr(pd, 'remote', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('stop')))
    rl_driver.drive(pathlib.Path('.'), st, float('inf'), dict(RECEIPT, name='n'), 'n', None, 0.0)
  assert 'stopped' not in state()['open']


def test_eval_recovery_never_takes_a_legacy_probe_claim(an, monkeypatch, tmp_path):
  name = open_state(an, name='olmicro-probe-20261206T000000Z-1-abcdef', chips=8)
  (an / f'claim-{name}.json').write_text(json.dumps(dict(RECEIPT, accelerator='v6e-8')))
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(eval_driver, 'kill_remote', lambda *a: pytest.fail('no eval kill for a probe claim'))
  assert run_eval(monkeypatch, tmp_path) == 6 and not any(x[0] == 'release' for x in sent)
  assert "not an eval's" in log_text()


# ---------------------------------------------------------------- sixth review (Codex c20261213-213559)

@pytest.mark.parametrize('name,prefix,eval_family,want', [
    ('olmicro-rl-20261206T000000Z-1-abcdef', 'olmicro-rl', False, True),
    ('olmicro-rl-20261206T000000Z-e0a1b2c-1-abcdef', 'olmicro-rl', False, False),    # an eval's, under the RL prefix
    ('olmicro-rl-20261206T000000Z-e0a1b2c-1-abcdef', 'olmicro-rl', True, True),
    ('olmicro-probe-20261206T000000Z-1-abcdef', 'olmicro-rl', False, False),
    ('olmicro-probe-20261206T000000Z-1-abcdef', 'olmicro-rl', True, False),
    ('olmicro14b-rlzero-20261206T000000Z-1-abcdef', 'olmicro-rl', True, False),
    ('olmicro-evalmh-20261206T000000Z-e0a1b2c-1-abcdef', 'olmicro-evalmh', True, True)])
def test_a_legacy_record_is_recovered_only_by_its_own_family(name, prefix, eval_family, want):
  assert rl_driver.legacy_claim_ok(name, prefix, eval_family) is want


def test_rl_recovery_refuses_a_legacy_probe_claim(an, monkeypatch, tmp_path):
  name = open_state(an, name='olmicro-probe-20261206T000000Z-1-abcdef', chips=8)
  sent = recovery_stubs(monkeypatch, 'active')
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 6 and sent == [] and state()['open']['name'] == name


def test_eval_recovery_refuses_a_legacy_1_4b_claim(an, monkeypatch, tmp_path):
  name = open_state(an, name='olmicro14b-rlzero-20261206T000000Z-1-abcdef', chips=8)
  (an / f'claim-{name}.json').write_text(json.dumps(dict(RECEIPT, accelerator='v6e-8')))
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(eval_driver, 'kill_remote', lambda *a: pytest.fail('no eval kill for a 1.4B claim'))
  assert run_eval(monkeypatch, tmp_path) == 6 and sent == [] and 'not an eval' in log_text()
