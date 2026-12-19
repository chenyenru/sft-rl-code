"""Claims of the shared drivers: which Jobman experiment a claim is filed under, receipts that are never shared between
two claims, and the open-claim recovery and cleanup that ask Jobman before they send anything to a slice.
No TPU, no ssh, no Jobman: the supervisor module, the board, gcloud and the claim helper's subprocess are stubbed.
  uv run --no-project --with pytest python -I -m pytest -q test_claims.py
The claim_slot.py tests are skipped where the E4B run folder (git-ignored) has no claim_slot.py.
"""
import importlib.util
import io
import json
import pathlib
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_driver  # noqa: E402  pylint: disable=wrong-import-position
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position

HELPER = pd.AN / 'claim_slot.py'
needs_helper = pytest.mark.skipif(not HELPER.exists(), reason='no claim_slot.py here')
E4B = 'e4b-exp'
RID, TPU, ZONE = 'us-east5-b-v6e32-x:0', 'tpu-x', 'us-east5-b'
NONCE = '0123456789abcdef'
BUCKET_URI = 'gs://rebecca_east5/'   # only an argument eval_driver.py checks; nothing reaches a bucket


# ---------------------------------------------------------------- claim_slot.py

def load_helper():
  spec = importlib.util.spec_from_file_location('claim_slot_under_test', HELPER)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)   # no supervisor, no Jobman: main() loads them, and the tests pass their own
  return mod


class Sup:
  """The supervisor module as claim_slot.py uses it: EXPERIMENT_ID, BOARD, jobman(op, **q)."""
  EXPERIMENT_ID, BOARD = E4B, 'http://board.invalid/snapshot'

  def __init__(self, active=(), lifecycles=None, claim_error=None, on_claim=None):
    self.calls, self.active = [], list(active)
    self.lifecycles = {E4B: 'ACTIVE'} if lifecycles is None else lifecycles
    self.claim_error, self.on_claim = claim_error, on_claim

  def jobman(self, op, **q):
    self.calls.append((op, q))
    if op == 'active_claims':
      return list(self.active)
    if op == 'lifecycles':
      if isinstance(self.lifecycles, Exception):
        raise self.lifecycles
      return {e: self.lifecycles.get(e) for e in q['experiments']}
    if op == 'identities':
      return {r: dict(tpu_name=TPU, zone=ZONE) for r in q['resource_ids']}
    if op == 'claim':
      if self.claim_error:
        raise RuntimeError(self.claim_error)
      if self.on_claim:
        self.on_claim()
      return dict(run_id='run-new', claim_token='token-new')
    if op == 'observe':
      return dict(state='LOST')
    raise AssertionError(op)

  def ops(self, op):
    return [q for o, q in self.calls if o == op]


@pytest.fixture
def cs(monkeypatch):
  mod = load_helper()
  mod.board = dict(resources=[dict(resource_id=RID, region='us-east5', accelerator='v6e-32')])
  monkeypatch.setattr(mod.urllib.request, 'urlopen', lambda url, timeout=0: io.StringIO(json.dumps(mod.board)))
  nodes = [dict(name=f'projects/p/locations/{ZONE}/nodes/{TPU}', state='READY', health='HEALTHY', networkEndpoints=[1] * 8)]
  monkeypatch.setattr(mod.subprocess, 'run',
                      lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=json.dumps(nodes), stderr=''))
  monkeypatch.delenv('OLMICRO_CLAIM_ALLOW', raising=False)
  monkeypatch.delenv('OLMICRO_CLAIM_ONLY', raising=False)
  return mod


def old_claim(cs, m, here, name='job-1'):
  """The call drivers started before 2026-12-06 make."""
  return cs.main(['claim_slot.py', 'claim', 'us-east5', name, 'v6e-32'], m=m, here=here)


def claim2(cs, m, here, *extra, name='job-1', nonce=NONCE):
  return cs.main(['claim_slot.py', 'claim2', nonce, 'us-east5', name, 'v6e-32', *extra], m=m, here=here)


def receipt(here, name='job-1', run_id='run-old', resource=RID, **extra):
  rec = dict(resource_id=resource, tpu=TPU, zone=ZONE, accelerator='v6e-32', hosts=8,
             claim=dict(run_id=run_id, claim_token='token-old'), **extra)
  (here / f'claim-{name}.json').write_text(json.dumps(rec))
  return rec


OLD_RECEIPT = dict(resource_id=RID, tpu=TPU, zone=ZONE, accelerator='v6e-32', hosts=8,
                   claim=dict(run_id='run-new', claim_token='token-new'))


@needs_helper
def test_the_old_claim_call_is_unchanged_for_running_drivers(cs, tmp_path, capsys):
  m = Sup()
  assert old_claim(cs, m, tmp_path) == 0
  (q,) = m.ops('claim')
  assert q['experiment'] == E4B and q['resource_id'] == RID and q['tpu_name'] == TPU and q['pool_experiments'] == []
  assert q['shard'].startswith('job-1-') and not m.ops('lifecycles')
  rec = json.loads((tmp_path / 'claim-job-1.json').read_text())
  assert rec == OLD_RECEIPT == json.loads(capsys.readouterr().out.strip())   # the old fields, the old stdout line
  # it still writes over a receipt of the same name, open claim or not (callers started before 2026-12-06 read the
  # file whatever the exit code, so refusing here would hand them the other claim's slice)
  receipt(tmp_path, name='job-2')
  m = Sup(active=[dict(experiment_id=E4B, resource_id='other-slot', state='RUNNING', run_id='run-old')])
  assert old_claim(cs, m, tmp_path, name='job-2') == 0
  assert json.loads((tmp_path / 'claim-job-2.json').read_text()) == OLD_RECEIPT
  capsys.readouterr()
  # no slot free: exit 0, nothing written, nothing printed
  m = Sup(active=[dict(experiment_id='x', resource_id=RID, state='RUNNING', run_id='r')])
  assert old_claim(cs, m, tmp_path, name='job-3') == 0 and not (tmp_path / 'claim-job-3.json').exists()
  assert capsys.readouterr().out == '' and not m.ops('claim')


@needs_helper
def test_the_old_claim_call_keeps_its_outcomes(cs, tmp_path):
  m = Sup(claim_error='jobman claim failed: Active claim on the slot: other RUNNING')
  assert old_claim(cs, m, tmp_path) == 0 and len(m.ops('claim')) == 1 and not list(tmp_path.iterdir())
  m = Sup(claim_error='timed out')
  assert old_claim(cs, m, tmp_path) == 3 and not list(tmp_path.iterdir())


@needs_helper
def test_the_allow_list_still_opens_a_slot_of_the_supervisors_experiment(cs, tmp_path, monkeypatch):
  approved = sorted(cs.APPROVED)[0]
  cs.board['resources'] = [dict(resource_id=approved, region='us-east5', accelerator='v6e-32', assigned_experiment_id=E4B)]
  assert old_claim(cs, Sup(), tmp_path) == 0 and not list(tmp_path.iterdir())          # assigned: not free
  assert claim2(cs, Sup(), tmp_path) == 0 and not list(tmp_path.iterdir())
  monkeypatch.setenv('OLMICRO_CLAIM_ALLOW', approved)
  m = Sup()
  assert old_claim(cs, m, tmp_path) == 0 and m.ops('claim')[0]['resource_id'] == approved   # the user named it: free
  m = Sup()
  assert claim2(cs, m, tmp_path, name='job-2') == 0 and m.ops('claim')[0]['resource_id'] == approved
  m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE'})                                       # never for another experiment
  assert claim2(cs, m, tmp_path, '--experiment', 'vero-rl-exp', name='job-3') == 4 and not m.ops('claim')
  monkeypatch.setenv('OLMICRO_CLAIM_ALLOW', 'some-other-slot')
  with pytest.raises(SystemExit):                                                     # as before: exit 1 with a message
    old_claim(cs, Sup(), tmp_path, name='job-4')


@needs_helper
def test_claim2_answers_the_call_and_files_under_the_default_experiment(cs, tmp_path, capsys):
  m = Sup()
  assert claim2(cs, m, tmp_path) == 0
  assert m.ops('claim')[0]['experiment'] == E4B and not m.ops('lifecycles')
  reply = json.loads(capsys.readouterr().out.strip())
  rec = json.loads((tmp_path / 'claim-job-1.json').read_text())
  assert reply == dict(reply='claim2', nonce=NONCE, claimed=True, receipt=rec)
  assert rec == dict(OLD_RECEIPT, name='job-1', experiment=E4B, nonce=NONCE)
  assert not [p for p in tmp_path.iterdir() if p.name.startswith('.')]   # no temp file left
  # no slot free: an answer all the same, so the caller can tell it from a helper that does not know claim2
  m = Sup(active=[dict(experiment_id='x', resource_id=RID, state='RUNNING', run_id='r')])
  assert claim2(cs, m, tmp_path, name='job-2') == 0 and not m.ops('claim')
  assert json.loads(capsys.readouterr().out.strip()) == dict(reply='claim2', nonce=NONCE, claimed=False)
  assert not (tmp_path / 'claim-job-2.json').exists()


@needs_helper
def test_claim2_files_under_a_named_experiment_only_when_it_is_active(cs, tmp_path):
  m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE'})
  assert claim2(cs, m, tmp_path, '--experiment', 'vero-rl-exp') == 0
  assert m.ops('lifecycles') == [dict(experiments=['vero-rl-exp'])]
  assert m.ops('claim')[0]['experiment'] == 'vero-rl-exp'
  assert json.loads((tmp_path / 'claim-job-1.json').read_text())['experiment'] == 'vero-rl-exp'
  for lifecycles in ({}, {'vero-rl-exp': 'PAUSED'}, RuntimeError('jobman down')):
    m = Sup(lifecycles=lifecycles)
    assert claim2(cs, m, tmp_path, '--experiment', 'vero-rl-exp', name='job-2') == 4
    assert not m.ops('claim') and not (tmp_path / 'claim-job-2.json').exists()


@needs_helper
@pytest.mark.parametrize('owner', [dict(assigned_experiment_id='vero-rl-exp'),
                                   dict(reservation=dict(experiment_id='vero-rl-exp', kind='WORKLOAD')),
                                   dict(assigned_experiment_id='other-exp'), dict(assigned_experiment_id=E4B)])
def test_claim2_takes_only_slots_nobody_owns_whatever_the_experiment(cs, tmp_path, owner):
  """The old rule for a free slot: no reservation and no assignment, even to the claiming experiment itself (a
  reservation can be a native Jobman workload that is still setting up)."""
  cs.board['resources'] = [dict(resource_id=RID, region='us-east5', accelerator='v6e-32', **owner)]
  for i, extra in enumerate(([], ['--experiment', 'vero-rl-exp'], ['--experiment', E4B])):
    m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE', E4B: 'ACTIVE'})
    assert claim2(cs, m, tmp_path, *extra, name=f'job-{i}') == 0 and not m.ops('claim')
  assert not list(tmp_path.iterdir())


@needs_helper
def test_claim2_takes_an_idle_assignment_to_its_own_named_experiment(cs, tmp_path):
  """Jobman's ASSIGNMENT reservation (no job, no external run) to the named experiment is that experiment's own idle slot:
  claim2 --experiment takes it; the supervisor's own claims and other experiments do not, and a job on it blocks it."""
  idle = dict(assigned_experiment_id='vero-rl-exp',
              reservation=dict(kind='ASSIGNMENT', experiment_id='vero-rl-exp', job_id=None, run_id=None))
  cs.board['resources'] = [dict(resource_id=RID, region='us-east5', accelerator='v6e-32', **idle)]
  for i, extra in enumerate(([], ['--experiment', E4B])):
    m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE', E4B: 'ACTIVE'})
    assert claim2(cs, m, tmp_path, *extra, name=f'job-{i}') == 0 and not m.ops('claim')
  m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE'})
  assert claim2(cs, m, tmp_path, '--experiment', 'vero-rl-exp', name='job-own') == 0
  assert m.ops('claim')[0]['experiment'] == 'vero-rl-exp' and m.ops('claim')[0]['resource_id'] == RID
  for kind, job, run in (('WORKLOAD', 'j1', None), ('UNKNOWN', 'j1', None), ('CAPACITY_HOLD', 'j1', None),
                        ('ASSIGNMENT', 'j1', None), ('ASSIGNMENT', None, 'r1'), ('EXTERNAL_RUN', None, 'r1'),
                        ('WORKLOAD', None, None), ('UNKNOWN', None, None), ('NONE', None, None)):
    busy = dict(idle, reservation=dict(idle['reservation'], kind=kind, job_id=job, run_id=run))
    cs.board['resources'] = [dict(resource_id=RID, region='us-east5', accelerator='v6e-32', **busy)]
    m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE'})
    assert claim2(cs, m, tmp_path, '--experiment', 'vero-rl-exp', name=f'job-{kind.lower()}-{job}-{run}') == 0 and not m.ops('claim')


@needs_helper
@pytest.mark.parametrize('rv', [dict(kind='UNKNOWN', job_id='j1'), dict(kind='CAPACITY_HOLD', job_id='j1'),
                                dict(kind='WORKLOAD', job_id='j1'), dict(kind='EXTERNAL_RUN', run_id='r1'),
                                dict(kind='NONE', job_id='j1'), dict(kind='NONE', run_id='r1'), dict(kind='SOMETHING_NEW')])
def test_claim2_never_takes_a_slot_with_a_job_even_without_an_owner(cs, tmp_path, rv):
  """A native job or capacity hold not linked to any experiment has no owner but a job_id: never free, for any claimer."""
  res = dict(dict(experiment_id=None, job_id=None, run_id=None, confirmed=True), **rv)
  cs.board['resources'] = [dict(resource_id=RID, region='us-east5', accelerator='v6e-32', reservation=res)]
  for i, extra in enumerate(([], ['--experiment', 'vero-rl-exp'])):
    m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE'})
    assert claim2(cs, m, tmp_path, *extra, name=f'job-{i}') == 0 and not m.ops('claim')


@needs_helper
def test_claim2_takes_an_unreserved_slot(cs, tmp_path):
  cs.board['resources'] = [dict(resource_id=RID, region='us-east5', accelerator='v6e-32',
                                reservation=dict(kind='NONE', experiment_id=None, job_id=None, run_id=None, confirmed=True))]
  m = Sup(lifecycles={'vero-rl-exp': 'ACTIVE'})
  assert claim2(cs, m, tmp_path, '--experiment', 'vero-rl-exp') == 0 and m.ops('claim')[0]['resource_id'] == RID


@needs_helper
@pytest.mark.parametrize('argv', [
    ['claim', 'us-east5', 'job-1'], ['claim', 'us-east5', 'job-1', 'v6e-32', '--experiment', 'x'],   # the old call takes none
    ['claim2', NONCE, 'us-east5', 'job-1'], ['claim2', 'us-east5', 'job-1', 'v6e-32'],               # no nonce
    ['claim2', 'NOT-HEX-NOT-HEX-', 'us-east5', 'job-1', 'v6e-32'], ['claim2', NONCE, 'us-east5', '../job', 'v6e-32'],
    ['claim2', NONCE, 'us-east5', 'job-1', 'v6e-32', '--experiment'],
    ['claim2', NONCE, 'us-east5', 'job-1', 'v6e-32', '--exp', 'x'],
    ['claim2', NONCE, 'us-east5', 'job-1', 'v6e-32', '--experiment', 'bad id'],
    ['take', 'us-east5', 'job-1', 'v6e-32'], ['release'], ['status', 'a', 'b'], []])
def test_bad_arguments_claim_nothing(cs, tmp_path, argv):
  m = Sup()
  assert cs.main(['claim_slot.py', *argv], m=m, here=tmp_path) == 4
  assert not m.calls and not list(tmp_path.iterdir())


@needs_helper
@pytest.mark.parametrize('content', [json.dumps(dict(resource_id='other', claim=dict(run_id='r', claim_token='t'))),
                                     '{"resource_id": ', ''])
def test_claim2_never_replaces_or_removes_a_receipt(cs, tmp_path, content):
  (tmp_path / 'claim-job-1.json').write_text(content)   # an open claim's, a closed claim's, a broken one: all the same
  m = Sup()
  assert claim2(cs, m, tmp_path) == 4
  assert not m.calls and (tmp_path / 'claim-job-1.json').read_text() == content


@needs_helper
def test_a_name_taken_during_claim2_is_not_overwritten_and_the_claim_stays_releasable(cs, tmp_path, capsys):
  other = dict(resource_id='other-slot', claim=dict(run_id='run-peer', claim_token='token-peer'))
  m = Sup(on_claim=lambda: (tmp_path / 'claim-job-1.json').write_text(json.dumps(other)))   # a peer with the same name
  assert claim2(cs, m, tmp_path) == 3   # the caller must stop: its claim exists, but not under its name
  assert json.loads((tmp_path / 'claim-job-1.json').read_text()) == other
  out, err = capsys.readouterr()
  assert out == ''                      # no answer: the caller is not told that it holds claim-job-1.json
  (spare,) = [p for p in tmp_path.iterdir() if p.name.startswith('claim-job-1-dup-')]
  assert json.loads(spare.read_text())['claim']['claim_token'] == 'token-new' and spare.name in err
  assert 'token-new' not in err
  assert cs.main(['claim_slot.py', 'release', spare.name[len('claim-'):-len('.json')]], m=m, here=tmp_path) == 0
  assert m.ops('observe')[0]['token'] == 'token-new'
  assert not [p for p in tmp_path.iterdir() if p.name.startswith('.')]


@needs_helper
def test_claim2_jobman_refusals_move_on_and_other_errors_stop(cs, tmp_path, capsys):
  m = Sup(claim_error='jobman claim failed: Active claim on the slot: other RUNNING')
  assert claim2(cs, m, tmp_path) == 0 and len(m.ops('claim')) == 1 and not list(tmp_path.iterdir())
  assert json.loads(capsys.readouterr().out.strip())['claimed'] is False
  m = Sup(claim_error='timed out')
  assert claim2(cs, m, tmp_path) == 3 and not list(tmp_path.iterdir()) and capsys.readouterr().out == ''


@needs_helper
def test_release_fenced_asks_jobman_to_close_at_once(cs, tmp_path, capsys):
  receipt(tmp_path)
  m = Sup()
  assert cs.main(['claim_slot.py', 'release', 'job-1', '--fenced'], m=m, here=tmp_path) == 0
  (q,) = m.ops('observe')
  assert q['state'] == 'ABSENT' and q['fenced'] is True and q['detail']['fenced'] is True
  for bad in (['release', 'job-1', '--force'], ['release', 'job-1', '--fenced', 'x']):
    assert cs.main(['claim_slot.py', *bad], m=Sup(), here=tmp_path) == 4


def test_release_observes_absent_with_the_receipts_token(cs, tmp_path, capsys):
  receipt(tmp_path)
  m = Sup()
  assert cs.main(['claim_slot.py', 'release', 'job-1'], m=m, here=tmp_path) == 0
  (q,) = m.ops('observe')
  assert q['token'] == 'token-old' and q['state'] == 'ABSENT' and q['detail'] == dict(phase='RELEASED', reason='job-1 done')
  assert 'fenced' not in q
  assert json.loads(capsys.readouterr().out.strip()) == dict(state='LOST')
  assert [o for o, _ in m.calls] == ['observe']


@needs_helper
@pytest.mark.parametrize('active,want', [
    ([dict(experiment_id=E4B, resource_id=RID, state='LAUNCHING', run_id='run-old')], dict(claim='active', other_claims=[])),
    ([], dict(claim='closed', other_claims=[])),
    ([dict(experiment_id='vero-rl-exp', resource_id=RID, state='RUNNING', run_id='run-theirs')],
     dict(claim='closed', other_claims=['vero-rl-exp'])),
    # the same run id on another slot is not this receipt's claim
    ([dict(experiment_id=E4B, resource_id='elsewhere', state='RUNNING', run_id='run-old')], dict(claim='closed', other_claims=[])),
])
def test_status_says_whether_the_receipts_claim_is_still_open_on_its_slot(cs, tmp_path, capsys, active, want):
  receipt(tmp_path)
  m = Sup(active=active)
  assert cs.main(['claim_slot.py', 'status', 'job-1'], m=m, here=tmp_path) == 0
  out = capsys.readouterr().out
  assert json.loads(out.strip()) == dict(want, resource_id=RID)
  assert 'run-old' not in out and 'token-old' not in out   # the run id is the claim token
  assert not m.ops('claim') and not m.ops('observe')        # read-only


@needs_helper
def test_status_says_foreign_for_a_claim_open_under_another_experiment(cs, tmp_path, capsys):
  receipt(tmp_path)
  rows = [dict(experiment_id='vero-rl-exp', resource_id=RID, state='RUNNING', run_id='run-old')]
  for argv, want in ((['status', 'job-1'], 'foreign'), (['status', 'job-1', '--experiment', 'vero-rl-exp'], 'active'),
                     (['status', 'job-1', '--experiment', E4B], 'foreign')):
    assert cs.main(['claim_slot.py', *argv], m=Sup(active=rows), here=tmp_path) == 0
    assert json.loads(capsys.readouterr().out.strip())['claim'] == want
  for argv in (['status', 'job-1', '--exp', 'x'], ['status', 'job-1', '--experiment'], ['status', 'job-1', 'x', 'y', 'z']):
    assert cs.main(['claim_slot.py', *argv], m=Sup(active=rows), here=tmp_path) == 4


@needs_helper
def test_status_without_an_answer(cs, tmp_path, capsys):
  assert cs.main(['claim_slot.py', 'status', 'job-1'], m=Sup(), here=tmp_path) == 2   # no receipt
  for broken in (dict(resource_id=RID), [1, 2], 'text'):                              # no claim record, not a record
    (tmp_path / 'claim-job-1.json').write_text(json.dumps(broken))
    assert cs.main(['claim_slot.py', 'status', 'job-1'], m=Sup(), here=tmp_path) == 2
  receipt(tmp_path)
  m = Sup()
  m.jobman = lambda op, **q: (_ for _ in ()).throw(RuntimeError('jobman active_claims failed'))
  assert cs.main(['claim_slot.py', 'status', 'job-1'], m=m, here=tmp_path) == 3
  # a Jobman that does not know the claim's experiment (another or an empty state folder) lists nothing: not 'closed'
  assert cs.main(['claim_slot.py', 'status', 'job-1'], m=Sup(lifecycles={}), here=tmp_path) == 3
  receipt(tmp_path, experiment='vero-rl-exp')
  assert cs.main(['claim_slot.py', 'status', 'job-1'], m=Sup(), here=tmp_path) == 3
  assert capsys.readouterr().out == ''
  assert cs.main(['claim_slot.py', 'status', 'job-1'], m=Sup(lifecycles={'vero-rl-exp': 'COMPLETED'}), here=tmp_path) == 0
  assert json.loads(capsys.readouterr().out.strip())['claim'] == 'closed'


# ---------------------------------------------------------------- probe_driver: claim_one, names, status

@pytest.fixture
def an(monkeypatch, tmp_path):
  """A claim folder and OUT_DIR of the test's own; nothing reaches the real helper."""
  folder = tmp_path / 'an'
  folder.mkdir()
  out = tmp_path / 'out'
  out.mkdir()
  monkeypatch.setattr(pd, 'AN', folder)
  monkeypatch.setattr(pd, 'OUT', out)
  monkeypatch.setattr(pd, 'CLAIM_EXPERIMENT', None)
  monkeypatch.setattr(pd, '_LOCKS', {})
  monkeypatch.setattr(pd.time, 'sleep', lambda s: None)
  monkeypatch.setattr(rl_driver, 'CLAIM_PREFIX', rl_driver.CLAIM_PREFIX)
  return folder


def helper_stub(monkeypatch, rc=0, write=None, err='', claimed=None, own=True):
  """The helper's subprocess. write: the receipt it leaves under the claim's name (own: with the call's nonce).
  claimed: the answer it prints (True, False, or None for no answer)."""
  calls = []

  def run(cmd, timeout):
    calls.append(cmd)
    nonce, name = cmd[3], cmd[5]
    rec = None
    if write is not None:
      rec = dict(write, nonce=nonce) if own else dict(write)
      (pd.AN / f'claim-{name}.json').write_text(json.dumps(rec))
    out = '' if claimed is None else json.dumps(dict(reply='claim2', nonce=nonce, claimed=claimed, **({'receipt': rec} if claimed else {})))
    return rc, out, err
  monkeypatch.setattr(pd, 'run', run)
  return calls


def test_claim_one_passes_the_experiment_only_when_one_is_set(an, monkeypatch):
  calls = helper_stub(monkeypatch, write=dict(tpu='t'), claimed=True)
  got = pd.claim_one('n1', 'us-east5', 'v6e-8')
  assert got['tpu'] == 't' and got['nonce'] == calls[0][3]
  assert calls[0][1:3] == [str(an / 'claim_slot.py'), 'claim2'] and calls[0][4:] == ['us-east5', 'n1', 'v6e-8']
  monkeypatch.setattr(pd, 'CLAIM_EXPERIMENT', 'vero-rl-exp')
  pd.claim_one('n2', 'us-east5', 'v6e-8')
  assert calls[1][4:] == ['us-east5', 'n2', 'v6e-8', '--experiment', 'vero-rl-exp']
  assert calls[0][3] != calls[1][3] and all(len(c[3]) == 16 for c in calls)   # a fresh nonce for each call


def test_claim_one_never_takes_another_claims_receipt(an, monkeypatch):
  (an / 'claim-n1.json').write_text(json.dumps(dict(tpu='someone-elses')))
  calls = helper_stub(monkeypatch)
  with pytest.raises(pd.ClaimConfigError):   # the name is in use before the helper runs
    pd.claim_one('n1', 'us-east5', 'v6e-8')
  assert not calls
  # a receipt without this call's nonce is not this claim's, whatever the helper's exit code or answer
  for i, (rc, claimed, exc) in enumerate(((4, None, pd.ClaimConfigError), (3, None, RuntimeError), (0, None, RuntimeError),
                                          (0, False, None), (0, True, RuntimeError), (124, None, RuntimeError),
                                          (1, None, RuntimeError))):
    helper_stub(monkeypatch, rc=rc, write=dict(tpu='someone-elses'), claimed=claimed, own=False)
    if exc is None:
      assert pd.claim_one(f'peer-{i}', 'us-east5', 'v6e-8') is None
      continue
    with pytest.raises(exc) as e:
      pd.claim_one(f'peer-{i}', 'us-east5', 'v6e-8')
    assert (rc == 4) == isinstance(e.value, pd.ClaimConfigError)


def test_claim_one_outcomes(an, monkeypatch):
  helper_stub(monkeypatch, rc=0, claimed=False)
  assert pd.claim_one('a', 'us-east5', 'v6e-8') is None                    # no slot free
  helper_stub(monkeypatch, rc=2, err="python3: can't open file")
  with pytest.raises(pd.ClaimConfigError):                                 # the helper could not be run: stop, not wait
    pd.claim_one('b', 'us-east5', 'v6e-8')
  for i, rc in enumerate((124, 1)):                                        # timed out or failed after creating its receipt
    helper_stub(monkeypatch, rc=rc, write=dict(tpu='t'))
    assert pd.claim_one(f'c{i}', 'us-east5', 'v6e-8')['tpu'] == 't'
  for i, (rc, claimed, err) in enumerate(((1, None, 'Traceback'), (124, None, 'timeout'), (3, None, 'claim outcome unknown x'),
                                          (0, True, ''))):                 # says claimed, but no receipt of this call
    helper_stub(monkeypatch, rc=rc, claimed=claimed, err=err)
    with pytest.raises(RuntimeError) as e:
      pd.claim_one(f'd{i}', 'us-east5', 'v6e-8')
    assert not isinstance(e.value, pd.ClaimConfigError)


def test_a_helper_from_before_claim2_stops_the_driver(an, monkeypatch):
  """The old helper reads `claim2 NONCE REGION NAME ACCS` as a claim in region NONCE: it finds no slot, exits 0 and
  prints nothing. With --experiment it would have filed under the E4B experiment had it understood the call."""
  monkeypatch.setattr(pd, 'CLAIM_EXPERIMENT', 'vero-rl-exp')
  helper_stub(monkeypatch, rc=0)
  with pytest.raises(RuntimeError, match='older than 2026-12-06') as e:
    pd.claim_one('n1', 'us-east5', 'v6e-8')
  assert not isinstance(e.value, pd.ClaimConfigError)


def test_claim_status_asks_about_the_experiment_this_process_claims_under(an, monkeypatch):
  cmds = []
  monkeypatch.setattr(pd, 'run', lambda cmd, timeout: cmds.append(cmd) or (0, json.dumps(dict(claim='active')), ''))
  pd.claim_status('n')
  monkeypatch.setattr(pd, 'CLAIM_EXPERIMENT', 'vero-rl-exp')
  pd.claim_status('n')
  assert cmds[0][2:] == ['status', 'n'] and cmds[1][2:] == ['status', 'n', '--experiment', 'vero-rl-exp']


def test_unique_names_differ_within_one_second():
  names = {pd.unique_name('olmicro-rl-20261206T101500Z') for _ in range(50)}
  assert len(names) == 50 and all(n.startswith('olmicro-rl-20261206T101500Z-') for n in names)


@pytest.mark.parametrize('rc,out,want', [
    (0, json.dumps(dict(claim='active', resource_id='r', other_claims=[])), 'active'),
    (0, 'noise\n' + json.dumps(dict(claim='closed', resource_id='r', other_claims=['x'])), 'closed'),
    (0, json.dumps(dict(claim='foreign', resource_id='r')), 'foreign'),
    (0, json.dumps(dict(claim='maybe')), 'unknown'), (0, 'not json', 'unknown'), (0, '', 'unknown'), (0, '[]', 'unknown'),
    (3, json.dumps(dict(claim='active')), 'unknown'), (2, '', 'unknown'), (124, '', 'unknown')])
def test_claim_status_reads_only_a_clear_answer(an, monkeypatch, rc, out, want):
  monkeypatch.setattr(pd, 'run', lambda cmd, timeout: (rc, out, 'err'))
  state, detail = pd.claim_status('n')
  assert state == want and isinstance(detail, str)
  if want == 'closed':
    assert 'x' in detail


# ---------------------------------------------------------------- open-claim recovery and cleanup

RECEIPT = dict(resource_id=RID, tpu=TPU, zone=ZONE, accelerator='v6e-32', claim=dict(run_id='r', claim_token='t'))


def open_state(an, name='olmicro-rl-20261206T000000Z', with_receipt=True, chips=32, fp=None):
  o = dict(name=name, chips=chips, t0=0.0, **({'fp': fp} if fp else {}))
  (pd.OUT / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=o)))
  if with_receipt:
    (an / f'claim-{name}.json').write_text(json.dumps(RECEIPT))
  return name


def recovery_stubs(monkeypatch, status):
  """Jobman's answer for the open claim; every way of touching the slice or the claim is recorded."""
  sent = []
  monkeypatch.setattr(pd, 'claim_status', lambda name, timeout=0: (status, 'detail'))
  monkeypatch.setattr(pd, 'remote', lambda *a, **k: sent.append(('remote', a)) or (0, 'KILLED', ''))
  monkeypatch.setattr(rl_driver, 'remote', lambda *a, **k: sent.append(('remote', a)) or (0, '', ''))
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda cj, hosts, cmd: sent.append(('kill', hosts)) or (True, 'KILLED'))
  monkeypatch.setattr(eval_driver, 'kill_remote', lambda cj, hosts, cmd: sent.append(('kill', hosts)) or (True, 'KILLED'))
  monkeypatch.setattr(pd, 'release', lambda name, t0: sent.append(('release', name)) or True)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: sent.append(('tpu_state',)) or 'READY')
  monkeypatch.setattr(pd, 'claim_one', lambda *a: (_ for _ in ()).throw(AssertionError('no new claim in these tests')))
  return sent


def rl_argv(monkeypatch, tmp_path, *extra):
  data = tmp_path / 'p.parquet'
  data.write_bytes(b'')
  (pd.AN / 'claim_slot.py').write_text('')   # main() only checks that the helper exists
  monkeypatch.setattr(sys, 'argv', ['rl_driver.py', str(tmp_path), str(pd.OUT), '--run', 'r', '--num-batches', '1',
                                    '--data', str(data), '--accs', 'v6e-32', '--region', 'us-central1', *extra])


def log_text():
  return (pd.OUT / 'driver.log').read_text()


@pytest.mark.parametrize('status', ['closed', 'unknown', 'foreign'])
def test_rl_recovery_sends_nothing_when_the_claim_is_not_this_runs(an, monkeypatch, tmp_path, status):
  name = open_state(an)
  sent = recovery_stubs(monkeypatch, status)
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 6
  assert sent == []                                                     # no kill, no release, not even a TPU lookup
  assert json.loads((pd.OUT / 'state.json').read_text())['open']['name'] == name   # still open, still metered
  assert 'STOP' in log_text() and f'open claim {name}' in log_text()
  if status == 'closed':
    assert f'--clear-closed-claim {name} {pd.OUT}' in log_text()


def test_rl_recovery_without_a_receipt_stops_at_once(an, monkeypatch, tmp_path):
  open_state(an, with_receipt=False)
  sent = recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_status', lambda name, timeout=0: pytest.fail('nothing to ask about without a receipt'))
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 6 and sent == [] and 'has no receipt' in log_text()


def test_rl_recovery_of_a_claim_that_is_still_this_runs_goes_on_as_before(an, monkeypatch, tmp_path):
  for fp in (None, pd.claim_fingerprint(RECEIPT)):                      # records from before and since 2026-12-06
    name = open_state(an, fp=fp)
    sent = recovery_stubs(monkeypatch, 'active')
    rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
    assert rl_driver.main() == 4                                        # recovered, then too little cap for a new claim
    assert sent == [('kill', 8), ('release', name)]                     # every worker of the v6e-32, then the release
    assert json.loads((pd.OUT / 'state.json').read_text())['open'] is None


def test_recovery_refuses_a_receipt_that_is_not_the_recorded_claim(an, monkeypatch, tmp_path):
  """The name was used again (the old claim call overwrites): the receipt is some other claim's, open or not."""
  name = open_state(an, fp=pd.claim_fingerprint(RECEIPT))
  for other in (dict(RECEIPT, claim=dict(run_id='r2', claim_token='t2')), dict(RECEIPT, resource_id='other-slot'),
                dict(RECEIPT, tpu='other-tpu'), dict(RECEIPT, zone='us-east5-a'), dict(tpu='t'), 'text', [1]):
    (an / f'claim-{name}.json').write_text(json.dumps(other))
    sent = recovery_stubs(monkeypatch, 'active')
    monkeypatch.setattr(pd, 'claim_status', lambda name, timeout=0: pytest.fail('not this claim: nothing to ask'))
    rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
    assert rl_driver.main() == 6 and sent == []
    assert json.loads((pd.OUT / 'state.json').read_text())['open']['name'] == name
  assert 'is not the claim that open claim' in log_text() and 't2' not in log_text()


def test_recovery_stops_when_the_receipt_changes_while_jobman_is_asked(an, monkeypatch, tmp_path):
  name = open_state(an, fp=pd.claim_fingerprint(RECEIPT))
  sent = recovery_stubs(monkeypatch, 'active')

  def status(n, timeout=0):   # the answer is about the file as it was; meanwhile it was replaced
    (an / f'claim-{n}.json').write_text(json.dumps(dict(RECEIPT, claim=dict(run_id='r2', claim_token='t2'))))
    return 'active', 'detail'
  monkeypatch.setattr(pd, 'claim_status', status)
  rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
  assert rl_driver.main() == 6 and sent == [] and 'is not the claim that open claim' in log_text()
  assert json.loads((pd.OUT / 'state.json').read_text())['open']['name'] == name


def test_the_fingerprint_names_the_slice_and_never_holds_the_token():
  fp = pd.claim_fingerprint(dict(resource_id=RID, tpu=TPU, zone=ZONE, claim=dict(run_id='secret-token', claim_token='secret-token')))
  assert (fp['resource_id'], fp['tpu'], fp['zone']) == (RID, TPU, ZONE)
  assert 'secret-token' not in json.dumps(fp) and len(fp['token_sha']) == 16
  assert pd.claim_fp(dict(tpu='t')) is None and pd.claim_fp(None) is None   # a wrapper's own claim dict: name only


def test_probe_recovery_asks_jobman_first(an, monkeypatch, tmp_path):
  name = 'olmicro-probe-20261206T000000Z'
  (an / 'claim_slot.py').write_text('')
  for status, want_rc, want_sent in (('closed', 6, []), ('unknown', 6, []),
                                     ('active', 4, [('remote', ('sh', an / f'claim-{name}.json', pd.KILL)), ('release', name)])):
    open_state(an, name=name, chips=8)
    sent = recovery_stubs(monkeypatch, status)
    monkeypatch.setattr(sys, 'argv', ['probe_driver.py', str(tmp_path), str(pd.OUT), '--cap', '0.001'])
    assert pd.main() == want_rc and sent == want_sent, status


def test_eval_recovery_asks_jobman_before_its_own_kill(an, monkeypatch, tmp_path):
  name = open_state(an, name='olmicro-rl-20261206T000000Z-e0a1b2c', chips=8)
  (an / 'claim_slot.py').write_text('')
  sent = recovery_stubs(monkeypatch, 'closed')
  monkeypatch.setattr(sys, 'argv', ['eval_driver.py', str(tmp_path), str(pd.OUT), '--label', 'l', '--ckpt',
                                    'gs://rebecca_east5/c', '--eval-out', 'gs://rebecca_east5/o', '--accs', 'v6e-8'])
  saved = {k: getattr(rl_driver, k) for k in ('drive', 'KILL', 'time', 'kill_remote')}
  try:
    assert eval_driver.main() == 6
  finally:   # eval_driver.main installs its own launch on the shared module
    for k, v in saved.items():
      setattr(rl_driver, k, v)
  assert sent == [] and f'--clear-closed-claim {name}' in log_text()


def test_clear_closed_claim_only_clears_what_jobman_lists_as_closed(an, monkeypatch, capsys):
  name = open_state(an)
  out = pd.OUT
  for status in ('active', 'unknown'):
    monkeypatch.setattr(pd, 'claim_status', lambda n, s=status: (s, 'detail'))
    assert pd.clear_closed_claim(name, out) == 6
    assert json.loads((out / 'state.json').read_text())['open']['name'] == name
  monkeypatch.setattr(pd, 'claim_status', lambda n: ('closed', 'detail'))
  assert pd.clear_closed_claim('another-name', out) == 2
  assert pd.clear_closed_claim(name, out) == 0
  s = json.loads((out / 'state.json').read_text())
  assert s['open'] is None and s['chip_hours'] > 1.0 and s['claims'] == 1   # metered up to now, nothing dropped
  assert pd.clear_closed_claim(name, out) == 2                               # nothing open any more
  capsys.readouterr()


def test_clear_closed_claim_refuses_while_a_driver_runs_or_the_receipt_is_another_claims(an, monkeypatch, capsys):
  import fcntl  # pylint: disable=import-outside-toplevel
  name = open_state(an, fp=pd.claim_fingerprint(RECEIPT))
  monkeypatch.setattr(pd, 'claim_status', lambda n: ('closed', 'detail'))
  held = open(pd.OUT / 'claims.lock', 'a')
  fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
  assert pd.clear_closed_claim(name, pd.OUT) == 2
  held.close()
  (an / f'claim-{name}.json').write_text(json.dumps(dict(RECEIPT, claim=dict(run_id='r2', claim_token='t2'))))
  assert pd.clear_closed_claim(name, pd.OUT) == 6
  assert json.loads((pd.OUT / 'state.json').read_text())['open']['name'] == name
  (an / f'claim-{name}.json').write_text(json.dumps(RECEIPT))
  assert pd.clear_closed_claim(name, pd.OUT) == 0
  monkeypatch.setattr(pd, 'claim_status', lambda n: ('foreign', 'detail'))
  name = open_state(an, name='other-claim')
  assert pd.clear_closed_claim(name, pd.OUT) == 6   # open under another experiment: not cleared
  capsys.readouterr()


def test_clear_closed_claim_checks_the_receipt_after_jobman_answers_and_touches_only_local_state(an, monkeypatch, capsys):
  name = open_state(an, fp=pd.claim_fingerprint(RECEIPT))

  def answer(n):   # the answer was about a replacement receipt
    (an / f'claim-{n}.json').write_text(json.dumps(dict(RECEIPT, claim=dict(run_id='r2', claim_token='t2'))))
    return 'closed', 'detail'
  monkeypatch.setattr(pd, 'claim_status', answer)
  cmds = []
  monkeypatch.setattr(pd, 'run', lambda cmd, timeout: cmds.append(cmd) or (0, '{"state": "CLOSED"}', ''))
  assert pd.clear_closed_claim(name, pd.OUT) == 6 and not cmds
  (an / f'claim-{name}.json').write_text(json.dumps(RECEIPT))
  monkeypatch.setattr(pd, 'claim_status', lambda n: ('closed', 'detail'))
  assert pd.clear_closed_claim(name, pd.OUT) == 0
  assert cmds == []   # no Jobman call: an observation by name could reach a newer claim
  capsys.readouterr()


def test_a_driver_started_before_the_lock_is_seen_by_its_command_line(an, monkeypatch, tmp_path):
  import subprocess  # pylint: disable=import-outside-toplevel
  out = tmp_path / 'busy'
  out.mkdir()
  p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', str(out)])
  try:
    assert pd.other_drivers(out) == [p.pid]
    assert not pd.lock_out_dir(out)
  finally:
    p.kill()
    p.wait()
  assert pd.other_drivers(out) == [] and pd.lock_out_dir(out)
  rel = tmp_path / 'rel'
  rel.mkdir()
  p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', 'rel'], cwd=tmp_path)   # a relative OUT_DIR
  try:
    assert pd.other_drivers(rel) == [p.pid]
  finally:
    p.kill()
    p.wait()
  sep = tmp_path / 'sep'
  sep.mkdir()
  p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', 'stage', '--', str(sep)])   # argparse's --
  try:
    assert pd.other_drivers(sep) == [p.pid]
  finally:
    p.kill()
    p.wait()
  peer = tmp_path / 'peer'
  peer.mkdir()
  p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', 'x', '--peer-out', str(peer)])
  try:   # split_driver.py: the other region's driver names this OUT_DIR as --peer-out, which does not count
    assert pd.other_drivers(peer) == [] and pd.lock_out_dir(peer)
  finally:
    p.kill()
    p.wait()


def test_clear_closed_claim_does_not_write_over_a_record_that_changed_meanwhile(an, monkeypatch, capsys):
  name = open_state(an)
  newer = dict(chip_hours=2.5, claims=2, open=dict(name=name, chips=32, t0=123.0))

  def answer(n):   # a driver writes state.json while Jobman is being asked
    (pd.OUT / 'state.json').write_text(json.dumps(newer))
    return 'closed', 'detail'
  monkeypatch.setattr(pd, 'claim_status', answer)
  assert pd.clear_closed_claim(name, pd.OUT) == 6
  assert json.loads((pd.OUT / 'state.json').read_text()) == newer
  capsys.readouterr()


# ---------------------------------------------------------------- one attempt, claim to release

def attempt(monkeypatch, tmp_path, status, result='fail'):
  """rl_driver.main through one claim whose drive() returns `result`; Jobman's answer about the claim at cleanup."""
  sent = recovery_stubs(monkeypatch, status)
  claims = []

  def claim_one(name, region, accs):
    claims.append(name)
    return dict(RECEIPT, name=name)
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: result)
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  rc = rl_driver.main()
  return rc, sent, claims


def test_the_open_record_says_which_claim_it_is(an, monkeypatch, tmp_path):
  seen = {}

  def release(name, t0):
    seen['open'] = json.loads((pd.OUT / 'state.json').read_text())['open']
    return False                                                        # stays open: exit 6
  recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: 'done')
  monkeypatch.setattr(pd, 'release', release)
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == 6
  assert seen['open']['fp'] == pd.claim_fingerprint(RECEIPT) and seen['open']['chips'] == 32
  assert seen['open']['name'].startswith('olmicro-rl-2')


def test_the_fingerprint_is_in_the_first_write_of_the_record(an, monkeypatch, tmp_path):
  """One write: a driver that dies right after recording the claim leaves a record its successor can check."""
  writes = []
  real_save = pd.State.save

  def save(self):
    writes.append(json.loads(json.dumps(self.s.get('open'))))
    real_save(self)
  monkeypatch.setattr(pd.State, 'save', save)
  recovery_stubs(monkeypatch, 'active')
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: 'done')
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == 0
  opened = [w for w in writes if w]
  assert opened and all(w.get('fp') == pd.claim_fingerprint(RECEIPT) for w in opened)


@pytest.mark.parametrize('entry', ['rl', 'probe', 'eval'])
def test_a_second_driver_on_a_live_drivers_out_dir_stops_before_anything(an, monkeypatch, tmp_path, entry):
  import fcntl  # pylint: disable=import-outside-toplevel
  name = open_state(an, fp=pd.claim_fingerprint(RECEIPT))
  sent = recovery_stubs(monkeypatch, 'active')   # the live driver's claim IS this OUT_DIR's: Jobman says active
  held = open(pd.OUT / 'claims.lock', 'a')
  fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)   # the live driver
  (an / 'claim_slot.py').write_text('')
  if entry == 'rl':
    rl_argv(monkeypatch, tmp_path, '--cap', '0.001')
    assert rl_driver.main() == 2
  elif entry == 'probe':
    monkeypatch.setattr(sys, 'argv', ['probe_driver.py', str(tmp_path), str(pd.OUT), '--cap', '0.001'])
    assert pd.main() == 2
  else:
    monkeypatch.setattr(sys, 'argv', ['eval_driver.py', str(tmp_path), str(pd.OUT), '--label', 'l', '--ckpt',
                                      BUCKET_URI + 'c', '--eval-out', BUCKET_URI + 'o', '--accs', 'v6e-8'])
    saved = {k: getattr(rl_driver, k) for k in ('drive', 'KILL', 'time', 'kill_remote')}
    try:
      assert eval_driver.main() == 2
    finally:
      for k, v in saved.items():
        setattr(rl_driver, k, v)
  assert sent == [] and 'another driver holds' in log_text()
  assert json.loads((pd.OUT / 'state.json').read_text())['open']['name'] == name
  held.close()
  assert pd.clear_closed_claim(name, pd.OUT) in (0, 6)   # the lock is free again once the live driver is gone


@pytest.mark.parametrize('status', ['active', 'unknown'])
def test_cleanup_after_an_attempt_kills_as_before_unless_jobman_says_closed(an, monkeypatch, tmp_path, status):
  rc, sent, claims = attempt(monkeypatch, tmp_path, status)
  assert rc == 1 and sent == [('tpu_state',), ('kill', 8), ('release', claims[0])]
  assert 'ALERT' not in log_text().replace('(ALERT: not confirmed)', '')


@pytest.mark.parametrize('result,status', [('fail', 'closed'), ('lost', 'closed'), ('cap', 'closed'), ('fail', 'foreign')])
def test_cleanup_sends_nothing_and_stops_once_jobman_lists_the_claim_as_closed(an, monkeypatch, tmp_path, result, status):
  rc, sent, claims = attempt(monkeypatch, tmp_path, status, result=result)
  # no kill, no release, and no second claim ('lost' would otherwise claim again while the run's work may still be there)
  assert rc == 6 and sent == [('tpu_state',)] and len(claims) == 1
  assert json.loads((pd.OUT / 'state.json').read_text())['open']['name'] == claims[0]   # open until a person clears it
  assert f"STOP: {claims[0]} is no longer this run's claim" in log_text()
  assert f'--clear-closed-claim {claims[0]} {pd.OUT}' in log_text()


def test_cleanup_after_a_finished_attempt_asks_nothing(an, monkeypatch, tmp_path):
  recovery_stubs(monkeypatch, 'closed')
  monkeypatch.setattr(pd, 'claim_status', lambda name, timeout=0: pytest.fail('a finished attempt has nothing to stop'))
  monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name))
  monkeypatch.setattr(rl_driver, 'drive', lambda *a, **k: 'done')
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf')
  assert rl_driver.main() == 0


def test_probe_cleanup_asks_jobman_too(an, monkeypatch, tmp_path):
  (an / 'claim_slot.py').write_text('')
  for status, killed in (('closed', False), ('unknown', True), ('active', True)):
    sent = recovery_stubs(monkeypatch, status)
    monkeypatch.setattr(pd, 'claim_one', lambda name, region, accs: dict(RECEIPT, name=name, accelerator='v6e-8'))
    monkeypatch.setattr(pd, 'drive', lambda *a, **k: 'fail')
    monkeypatch.setattr(sys, 'argv', ['probe_driver.py', str(tmp_path), str(pd.OUT), '--cap', 'inf'])
    assert pd.main() == (1 if killed else 6), status
    assert any(x[0] == 'remote' for x in sent) == killed, status
    assert (sent[-1][0] == 'release') == killed                # closed under the driver: the record stays open
    assert (json.loads((pd.OUT / 'state.json').read_text())['open'] is None) == killed
    (pd.OUT / 'state.json').unlink()


# ---------------------------------------------------------------- rl_driver.main: names, experiment, refusals

def claim_names(monkeypatch, tmp_path, *extra, stop=RuntimeError('stop here')):
  seen = []

  def claim_one(name, region, accs):
    seen.append((name, pd.CLAIM_EXPERIMENT))
    raise stop
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf', *extra)
  return seen, rl_driver.main()


def test_two_drivers_in_one_second_get_different_claim_names(an, monkeypatch, tmp_path):
  monkeypatch.setattr(rl_driver.time, 'strftime', lambda fmt, t=None: '20261206T101500Z')
  a, rc_a = claim_names(monkeypatch, tmp_path)
  b, rc_b = claim_names(monkeypatch, tmp_path)
  assert rc_a == rc_b == 3
  assert a[0][0] != b[0][0] and all(n.startswith('olmicro-rl-20261206T101500Z-') for n in (a[0][0], b[0][0]))


def test_claims_keep_the_default_experiment_unless_one_is_named(an, monkeypatch, tmp_path):
  seen, rc = claim_names(monkeypatch, tmp_path)
  assert rc == 3 and seen[0][1] is None                       # E4B and OLMicro drivers: claim_slot.py's default, as before
  seen, rc = claim_names(monkeypatch, tmp_path, '--jobman-experiment', 'vero-rl-exp')
  assert rc == 3 and seen[0][1] == 'vero-rl-exp'
  assert 'check Jobman for a claim named' in log_text()       # the unknown outcome keeps its line (mh_auto_eval reads it)
  seen, rc = claim_names(monkeypatch, tmp_path)               # a later main() in the same process: not left over
  assert rc == 3 and seen[0][1] is None


def test_a_bad_experiment_name_is_refused_before_anything(an, monkeypatch, tmp_path):
  rl_argv(monkeypatch, tmp_path, '--cap', 'inf', '--jobman-experiment', 'bad id')
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2 and pd.CLAIM_EXPERIMENT is None


def test_a_refused_claim_stops_without_pointing_at_a_claim_that_does_not_exist(an, monkeypatch, tmp_path):
  seen, rc = claim_names(monkeypatch, tmp_path, stop=pd.ClaimConfigError('claim refused, nothing claimed: not ACTIVE'))
  assert rc == 2 and len(seen) == 1
  assert 'nothing claimed' in log_text() and 'check Jobman for a claim named' not in log_text()
