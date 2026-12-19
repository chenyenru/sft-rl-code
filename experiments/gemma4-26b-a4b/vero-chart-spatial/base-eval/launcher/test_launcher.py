"""CPU tests of the base-eval launcher: Europe-only capacity, claims, collection without double counting, resume, worker.

Run: python3 -m pytest -q base-eval/launcher/test_launcher.py   (no TPU, no Jobman, no gcloud: every outside call is faked)
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import io
import time

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import supervisor as S  # noqa: E402

SUITE = S.load_suite('math')
EXP = 'test-exp'


def row(rid, zone='europe-west4-a', acc='v6e-8', tpu=None, owner=None, assigned=None, region=None):
  return dict(resource_id=rid, region=region or zone.rsplit('-', 1)[0], zone=zone, accelerator=acc, tpu_name=tpu or f'rebecca-{rid}',
              reservation=dict(experiment_id=owner), assigned_experiment_id=assigned)


def node(name, acc='v6e-8', state='READY', hosts=1, nid=7):
  return dict(name=f'projects/p/locations/z/nodes/{name}', acceleratorType=acc, state=state, health='HEALTHY', id=nid,
              networkEndpoints=[{}] * hosts)


# ------------------------------------------------------------------------------------------------------ capacity filter
def test_eligible_rows_only_unowned_europe_west4_a_v6e8():
  rows = [row('ok:0'), row('east:0', zone='us-east5-a'), row('b:0', zone='europe-west4-b'), row('v32:0', acc='v6e-32'),
          row('own:0', owner='other-exp'), row('asg:0', assigned='other-exp'), row('mine:0', assigned=EXP),
          row('notreb:0', tpu='someone-else-v6e8'), row('c1:0', zone='us-central1-a')]
  assert [r['resource_id'] for r in S.eligible_rows(rows, EXP)] == ['mine:0', 'ok:0']


def test_node_ok_needs_identity_ready_one_host_in_zone():
  ident = dict(tpu_name='rebecca-x', zone='europe-west4-a', accelerator='v6e-8')
  assert S.node_ok(node('rebecca-x'), ident)
  assert not S.node_ok(node('rebecca-y'), ident)
  assert not S.node_ok(node('rebecca-x', state='CREATING'), ident)
  assert not S.node_ok(node('rebecca-x', acc='v6e-16'), ident)
  assert not S.node_ok(node('rebecca-x', hosts=2), ident)
  assert not S.node_ok(node('rebecca-x'), dict(ident, zone='us-east5-a'))
  assert not S.node_ok(None, ident)


def test_ssh_and_describe_refuse_other_zones(monkeypatch):
  monkeypatch.setattr(S.subprocess, 'run', lambda *a, **k: pytest.fail('no call may be made'))
  with pytest.raises(RuntimeError):
    S.ssh(dict(tpu_name='rebecca-x', zone='us-east5-a'), 'true')
  with pytest.raises(RuntimeError):
    S.describe('rebecca-x', 'europe-west4-b', S.SITES['euw4-v6e8'])


def test_chip_env_halves():
  a, b = S.chip_env([0, 1, 2, 3], 0), S.chip_env([4, 5, 6, 7], 1)   # default site: europe v6e-8, unchanged
  assert a['TPU_VISIBLE_CHIPS'] == '0,1,2,3' and b['TPU_VISIBLE_CHIPS'] == '4,5,6,7'
  assert a['TPU_CHIPS_PER_PROCESS_BOUNDS'] == b['TPU_CHIPS_PER_PROCESS_BOUNDS'] == '2,2,1'
  assert a['TPU_PROCESS_PORT'] != b['TPU_PROCESS_PORT']
  assert S.chip_env(list(range(8)), 0) == {}


def test_controller_code_makes_no_cloud_storage_call():
  """The controller side (supervisor.py, suite.py) never runs gcloud storage / gsutil; every gcloud call is compute tpus."""
  for path in (HERE / 'supervisor.py', S.BASE_EVAL / 'math' / 'suite.py'):
    text = path.read_text()
    for bad in ('gcloud storage', 'gsutil', "'storage'", 'storage.googleapis', 'google.cloud'):
      assert bad not in text, (path.name, bad)
    for m in re.finditer(r"\['gcloud', ([^\]]*)", text):
      assert m.group(1).startswith("'compute', 'tpus', 'tpu-vm'"), (path.name, m.group(0))


# --------------------------------------------------------------------------------------------------- supervisor (faked)
class Fake:
  """Jobman, gcloud and SSH stand-ins; records every call."""

  def __init__(self, board, nodes, idents, claims=()):
    self.board, self.nodes, self.idents, self.claims = board, nodes, idents, list(claims)
    self.calls, self.claimed, self.observed, self.ssh_cmds = [], [], [], []
    self.claim_error = None
    self.claim_commits = True     # with claim_error set: whether Jobman wrote the claim before the error reached us
    self.tokens = {}
    self.central = {}
    self.units_stop = True        # the VM answers that every unit stopped
    self.find_error = None
    self.extra_rows = []
    self.zone = 'europe-west4-a'
    self.ssh_calls, self.idle_by_host, self.setup_by_host, self.units_stuck_hosts = [], {}, {}, set()
    self.unit_state = None

  def jobman(self, op, **q):
    self.calls.append((op, q))
    if op == 'active_claims':
      return [dict(resource_id=r, experiment_id='other', state='RUNNING', run_id='x') for r in self.claims]
    if op == 'identities':
      return {r: self.idents.get(r) for r in q['resource_ids']}
    if op == 'lifecycles':
      return {e: 'ACTIVE' for e in q['experiments']}
    if op == 'central_reservations':
      return dict(self.central)
    if op == 'claim':
      if self.claim_error and not self.claim_commits:
        raise RuntimeError(self.claim_error)
      self.claimed.append(q['resource_id'])
      self.claims.append(q['resource_id'])
      self.tokens['tok-' + q['shard']] = (q['resource_id'], q['shard'])
      if self.claim_error:
        raise RuntimeError(self.claim_error)
      return dict(run_id='run-' + q['shard'], claim_token='tok-' + q['shard'])
    if op == 'observe':
      self.observed.append(q['state'])
      rid = (self.tokens.get(q['token']) or (None,))[0]
      if q['state'] == 'ABSENT' and rid in self.claims:
        self.claims.remove(rid)
      return dict(state='LOST' if q['state'] == 'ABSENT' else q['state'])
    raise ValueError(op)

  def find(self, experiment, shard):
    if self.find_error:
      raise RuntimeError(self.find_error)
    return [dict(run_id=t, claim_token=t, resource_id=rid, tpu_name='x', state='RUNNING' if rid in self.claims else 'LOST')
            for t, (rid, sh) in self.tokens.items() if sh == shard]

  def open_rows(self, experiments):
    """Jobman's open claims of those experiments, with shards (ours and any self.extra_rows)."""
    rows = [dict(experiment_id=EXP, shard_id=sh, resource_id=rid, state='RUNNING') for t, (rid, sh) in self.tokens.items() if rid in self.claims]
    return rows + [r for r in self.extra_rows if r['experiment_id'] in experiments]

  def claim_call(self, on_start, **q):
    on_start(4 * 10 ** 6 + 17)   # a pid that runs nothing
    return self.jobman('claim', **q)

  def gcloud_json(self, args, zone, timeout=120):
    assert args == ['list'] or args[0] == 'describe'
    assert zone == self.zone, (zone, self.zone)   # never another site's zone
    if args[0] == 'describe':
      n = next((n for n in self.nodes if n['name'].endswith('/' + args[1])), None)
      return (0, n) if n else (1, 'NOT_FOUND')
    return 0, self.nodes

  def ssh(self, p, command, timeout=300, stdin=None, check=True, worker=0):
    site = S.site_of(p)
    assert p['zone'] == site['zone'] == self.zone and 0 <= worker < site['hosts'], (p['zone'], worker)
    self.ssh_cmds.append(command)
    self.ssh_calls.append((worker, command))
    m = re.search(r'echo (\S+)$', command)
    if command == S.IDLE_PROBE:
      out = self.idle_by_host.get(worker, 'IDLE')
    elif 'UNIT_STATE' in command:
      out = f'UNIT_STATE={self.unit_state}' if self.unit_state else ''   # fail_group's stop check (None: no answer)
    elif 'ACTIVE_UNITS' in command:
      out = 'ACTIVE_UNITS=0' if self.units_stop and worker not in self.units_stuck_hosts else 'ACTIVE_UNITS=1'
    elif 'SETUP_PHASE' in command:
      out = self.setup_by_host.get(worker, 'READY')
    else:
      out = m.group(1) if m else ''
    return subprocess.CompletedProcess([], 0, stdout=out, stderr='')


@pytest.fixture
def sup(tmp_path, monkeypatch):
  def make(board, nodes, idents, claims=(), max_slices=3, suite=None, site=S.DEFAULT_SITE, layout=None, resources=None):
    f = Fake(board, nodes, idents, claims)
    f.zone = S.SITES[site]['zone']
    monkeypatch.setattr(S, 'jobman', f.jobman)
    monkeypatch.setattr(S, 'gcloud_json', f.gcloud_json)
    monkeypatch.setattr(S, 'ssh', f.ssh)
    monkeypatch.setattr(S, 'jobman_find', f.find)
    monkeypatch.setattr(S, 'jobman_open', f.open_rows)
    monkeypatch.setattr(S, 'jobman_claim', f.claim_call)
    s = S.Supervisor(suite or SUITE, EXP, max_slices=max_slices, run_dir=tmp_path, intents=tmp_path / 'intents', site=site, layout=layout,
                     resources=resources)
    s.state = dict(placements={}, done={}, job_errors={}, node_failures={}, slot_wait={}, infra_streak=0, blocker=None, final=None,
                   finalize_attempts=0, seqs_disabled=[], claim_pending=None)
    wire(s, f)
    return s, f
  return make


def wire(s, f):
  s.board = s.fresh_board = lambda: f.board
  s.lifecycle = 'ACTIVE'


def world(n):
  board = [row(f'eu:{i}') for i in range(n)] + [row('east:0', zone='us-east5-a'), row('owned:0', assigned='other')]
  nodes = [node(f'rebecca-eu:{i}', nid=100 + i) for i in range(n)] + [node('rebecca-east:0'), node('rebecca-owned:0')]
  idents = {r['resource_id']: dict(tpu_name=r['tpu_name'], zone=r['zone'], accelerator=r['accelerator']) for r in board}
  return board, nodes, idents


def test_capacity_claims_only_europe_and_at_most_three(sup):
  s, f = sup(*world(5))
  for _ in range(6):
    s.capacity()
  assert f.claimed == ['eu:0', 'eu:1', 'eu:2']
  assert len(s.placements()) == 3
  # a CLOSING placement still holds its claim: it counts toward the three
  p = s.placements()[0]
  p['phase'] = 'CLOSING'
  s.capacity()
  assert f.claimed == ['eu:0', 'eu:1', 'eu:2']


def test_capacity_skips_claimed_and_respects_max_slices(sup):
  s, f = sup(*world(3), claims=['eu:0'], max_slices=1)
  s.capacity()
  s.capacity()
  assert f.claimed == ['eu:1']


def test_claim_refusal_moves_on(sup):
  s, f = sup(*world(3))
  f.claim_error, f.claim_commits = 'jobman claim failed: Resource assigned to [\'x\']', False
  s.capacity()
  assert f.claimed == [] and s.state['blocker'] is None and s.state['claim_pending'] is None


def test_unknown_claim_outcome_is_found_and_released_before_any_new_claim(sup):
  s, f = sup(*world(3))
  f.claim_error = 'jobman claim failed: subprocess timed out'   # Jobman wrote the claim, the answer was lost
  s.capacity()
  assert f.claimed == ['eu:0'] and s.state['claim_pending']['resource_id'] == 'eu:0' and not s.placements()
  f.claim_error = None
  f.find_error = 'jobman unreachable'
  s.recover_pending_claim()
  s.capacity()
  assert f.claimed == ['eu:0'] and s.state['claim_pending']   # Jobman unreachable: still no new claim
  f.find_error = None
  s.recover_pending_claim()
  assert s.state['claim_pending'] is None and 'eu:0' not in f.claims and f.observed[-1] == 'ABSENT'
  s.capacity()
  assert f.claimed == ['eu:0', 'eu:0'] and len(s.placements()) == 1


def test_restart_recovers_a_claim_saved_only_as_pending(sup, tmp_path):
  s, f = sup(*world(1))
  f.claim_error = 'killed'
  s.capacity()
  s.save()   # the process dies here
  f.claim_error = None
  s2 = S.Supervisor(SUITE, EXP, run_dir=tmp_path, intents=tmp_path / 'intents')
  wire(s2, f)
  assert s2.state['claim_pending']
  s2.capacity()
  assert f.claimed == ['eu:0']   # nothing new before the pending claim is resolved
  s2.recover_pending_claim()
  assert s2.state['claim_pending'] is None and f.claims == []


def test_capacity_skips_central_reservations_and_unproven_idle(sup, monkeypatch):
  s, f = sup(*world(2))
  f.central = {'rebecca-eu:0': 'someone-else'}
  orig = f.ssh
  monkeypatch.setattr(S, 'ssh', lambda p, c, **k: subprocess.CompletedProcess([], 0, stdout='NODEV 0', stderr='')
                      if c == S.IDLE_PROBE else orig(p, c, **k))
  s.capacity()
  assert f.claimed == [] and 'central reservation' in s.verdicts['eu:0'] and 'NODEV' in s.verdicts['eu:1']


def test_idle_probe_needs_positive_evidence():
  r = subprocess.run(['bash', '-c', S.IDLE_PROBE], capture_output=True, text=True)
  assert r.stdout.strip() != 'IDLE'   # this machine has no /dev/vfio chips: never reads as idle


def test_board_filter_skips_workload_reservations():
  r = row('w:0')
  r['reservation'] = dict(experiment_id=None, kind='JOB', job_id='j1')
  r2 = row('w:1')
  r2['job_id'] = 'native'
  assert S.eligible_rows([r, r2, row('ok:0')], EXP) == [row('ok:0')]


def running_placement(s, f):
  s.capacity()
  p = s.placements()[0]
  p.update(phase='RUNNING', src='/src', setup_unit='u')
  for k, g in p['groups'].items():
    g.update(phase='RUNNING', root=f'/run/g{k}', unit=f'unit{k}', productive=False, started_at=time.time(), max_num_seqs=64)
  return p


def test_dispatch_collect_no_double_count(sup, monkeypatch):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  s.dispatch(p, 0)
  s.dispatch(p, 1)
  j0 = next(iter(p['groups']['0']['jobs'].items()))
  j1 = next(iter(p['groups']['1']['jobs'].items()))
  assert j0[1]['job_id'] != j1[1]['job_id']   # never the same job on two groups
  assert j0[1]['job_id'] not in {j['job_id'] for j in s.pending()}

  def result(job, lease=None):
    per = {}
    for i in job['idxs']:
      src = SUITE.ROWS[i]['source']
      per.setdefault(src, dict(samples=0))['samples'] += SUITE.ROWS[i]['n']
    return dict(op='gen', chunk=job['chunk'], part=job['part'], uri=f'{SUITE.OUT_PREFIX}/raw/chunk-{job["chunk"]:02d}.part-{job["part"]}-of-2.raw.jsonl',
                problems=len(job['idxs']), samples=SUITE.expected_samples(job['idxs']), sha256='a' * 64, per_source=per,
                completion_tokens=5, truncated=0, job_id=job['job_id'], lease=lease or job['lease'], error=None, seconds=1)
  seq, job = j0
  with pytest.raises(RuntimeError):   # a result for another lease is never collected
    s.collect(p, 0, seq, result(job, lease='stale'))
  assert job['job_id'] not in s.state['done']
  s.collect(p, 0, seq, result(job))
  assert job['job_id'] in s.state['done'] and not p['groups']['0']['jobs']
  # the same job dispatched again (e.g. after a lost slice) and finished twice: the first result is kept
  first = dict(s.state['done'][job['job_id']])
  p['groups']['0']['jobs']['0009'] = dict(job, lease='second')
  s.collect(p, 0, '0009', result(dict(job, lease='second')))
  assert s.state['done'][job['job_id']] == first
  assert len([i for i in s.state['done'] if i == job['job_id']]) == 1


def test_failed_group_returns_jobs_and_failed_job_is_retried_then_blocks(sup):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  s.dispatch(p, 0)
  jid = next(iter(p['groups']['0']['jobs'].values()))['job_id']
  s.fail_group(p, 0, 'worker exited')
  assert jid in {j['job_id'] for j in s.pending()} and p['groups']['0']['phase'] == 'FAILED'
  for i in range(S.JOB_ERROR_LIMIT):
    s.job_failed(jid, f'boom {i}')
  assert s.state['blocker'] and jid not in {j['job_id'] for j in s.pending()}


def test_oom_lowers_max_num_seqs_once(sup, monkeypatch):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  monkeypatch.setattr(f, 'ssh', lambda *a, **k: subprocess.CompletedProcess([], 0, stdout='OOM=3\nRESOURCE_EXHAUSTED', stderr=''))
  monkeypatch.setattr(S, 'ssh', f.ssh)
  s.fail_group(p, 0, 'worker exited')
  assert s.seqs_for() == 32
  p['groups']['1']['max_num_seqs'] = 32
  s.fail_group(p, 1, 'worker exited')
  assert s.seqs_for() == 32 and s.state['seqs_disabled'] == [64]


def test_lost_slice_is_retried_without_limit_and_infra_failures_are_bounded(sup):
  s, f = sup(*world(1))
  for _ in range(10):
    p = running_placement(s, f)
    s.fail_placement(p, 'slice gone (NOT_FOUND)', lost=True)
    s.state['slot_wait'] = {}
  assert s.state['blocker'] is None and s.state['infra_streak'] == 0
  for _ in range(S.INFRA_LIMIT):
    p = running_placement(s, f)
    s.fail_placement(p, 'host setup stopped', lost=False)
    s.state['slot_wait'] = {}
  assert s.state['blocker']
  assert all(st in ('RUNNING', 'ABSENT') for st in f.observed)
  assert all(p['phase'] == 'CLOSED' for p in s.state['placements'].values())


def test_state_survives_restart(sup, tmp_path):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  s.dispatch(p, 0)
  s.save()
  st = json.loads((tmp_path / 'supervisor-state.json').read_text())
  assert st['placements'][p['session']]['groups']['0']['jobs']


def test_bundle_is_deterministic_and_carries_protocol_bytes():
  files = {rel: (S.BASE_EVAL / rel).read_bytes() for rel in S.HOST_FILES}
  files.update(SUITE.host_files())
  a, b = S.build_bundle(files), S.build_bundle(dict(files))
  assert a['sha256'] == b['sha256']
  with tarfile.open(fileobj=io.BytesIO(a['tar'])) as t:
    for rel, want in SUITE.MANIFEST['protocol']['files'].items():
      import hashlib  # pylint: disable=import-outside-toplevel
      assert hashlib.sha256(t.extractfile(f'proto/{rel}').read()).hexdigest() == want


# ------------------------------------------------------------------------------------------------------------- worker
KIND = '''
import json, time
class JobError(Exception): pass
SEEN = []
def setup(task, progress):
  progress(phase='SETUP', note='kind setup')
def run(job, ctx):
  if job.get('fail'):
    raise JobError('asked to fail')
  return dict(echo=job['x'])
'''


def test_worker_contract(tmp_path):
  src = tmp_path / 'src'
  (src / 'kinds').mkdir(parents=True)
  (src / 'kinds' / 'k.py').write_text(KIND)
  root = tmp_path / 'root'
  (root / 'jobs').mkdir(parents=True)
  task = dict(root=str(root), src=str(src), session='s', group=0, kind_module='kinds/k.py', kind_config={})
  (root / 'task.json').write_text(json.dumps(task))
  for i, job in enumerate([dict(job_id='a', lease='L1', x=1), dict(job_id='b', lease='L2', x=2, fail=True)]):
    (root / 'jobs' / f'{i:04d}.json').write_text(json.dumps(job))
  (root / 'jobs' / 'STOP').write_text('')
  r = subprocess.run([sys.executable, str(HERE / 'host' / 'worker.py')], env=dict(os.environ, EVAL_TASK=str(root / 'task.json')),
                     capture_output=True, text=True, timeout=60)
  assert r.returncode == 0, r.stdout + r.stderr
  a = json.loads((root / 'out' / '0000.json').read_text())
  b = json.loads((root / 'out' / '0001.json').read_text())
  assert a['echo'] == 1 and a['lease'] == 'L1' and a['error'] is None
  assert b['lease'] == 'L2' and 'asked to fail' in b['error']
  assert json.loads((root / 'progress.json').read_text())['phase'] == 'STOPPED'


# ------------------------------------------------------------------------------------------------- several suites at once
def test_visual_suite_yields_while_a_text_suite_waits(sup, tmp_path, monkeypatch):
  s, f = sup(*world(3))
  s.capacity()   # math (text) wants slices: its intent says waiting
  assert f.claimed == ['eu:0']
  intent = json.loads((tmp_path / 'intents' / 'math.json').read_text())
  assert intent['waiting'] and intent['priority'] == 'text' and intent['pid'] == os.getpid()
  visual = type(SUITE)('visual_stub')
  visual.__dict__.update({k: v for k, v in vars(SUITE).items() if not k.startswith('__')})
  visual.NAME, visual.PRIORITY = 'visual', 'visual'
  v = S.Supervisor(visual, EXP, run_dir=tmp_path / 'v', intents=tmp_path / 'intents')
  wire(v, f)
  v.state['placements'] = {}
  v.capacity()
  assert f.claimed == ['eu:0'] and 'yielding' in v.verdicts['*']
  # the text suite stops waiting (or its process is gone, or its intent is stale): the visual suite may claim
  S.write_intent('math', 'text', False, tmp_path / 'intents')
  v.capacity()
  assert f.claimed == ['eu:0', 'eu:1']
  S.atomic(tmp_path / 'intents' / 'math.json', dict(suite='math', priority='text', waiting=True, pid=2 ** 22 + 12345, at=time.time()))
  assert S.text_suites_waiting('visual', tmp_path / 'intents') == []
  S.atomic(tmp_path / 'intents' / 'math.json', dict(suite='math', priority='text', waiting=True, pid=os.getpid(), at=time.time() - 3600))
  assert S.text_suites_waiting('visual', tmp_path / 'intents') == []
  (tmp_path / 'intents' / 'math.json').write_text('{broken')
  assert S.text_suites_waiting('visual', tmp_path / 'intents') == ['math']   # fails closed


def test_two_suites_never_share_state_or_lock(tmp_path):
  a = S.Supervisor(SUITE, EXP, intents=tmp_path)
  visual = type(SUITE)('visual_stub2')
  visual.__dict__.update({k: v for k, v in vars(SUITE).items() if not k.startswith('__')})
  visual.NAME = 'visual'
  b = S.Supervisor(visual, EXP, intents=tmp_path)
  assert a.run_dir != b.run_dir and a.run_dir.parent.parent.name == 'math' and b.run_dir.parent.parent.name == 'visual'
  lock = S.run_lock(tmp_path / 'one')
  with pytest.raises(SystemExit):
    S.run_lock(tmp_path / 'one')
  S.run_lock(tmp_path / 'two')
  lock.close()


def test_broken_chip_group_is_disabled_and_the_other_keeps_working(sup):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  s.dispatch(p, 0)   # group 0 is busy with its first job (no job collected yet on this slice)
  for _ in range(S.GROUP_FAILURES):
    s.fail_group(p, 1, 'engine start failed on chips 4-7')
    p['groups']['1']['failed_at'] = 0
    assert p['phase'] == 'RUNNING'
  s.run_groups(p)
  assert p['groups']['1']['phase'] == 'DISABLED' and p['phase'] == 'RUNNING' and p['groups']['0']['jobs']
  for _ in range(S.GROUP_FAILURES):
    s.fail_group(p, 0, 'also broken')
    p['groups']['0']['failed_at'] = 0
  s.run_groups(p)
  assert p['phase'] == 'CLOSED'   # every group disabled: the slice is given up


def test_placement_text_names_the_layout(sup):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  s.state['done']['gen-c00-p0of2'] = dict(session=p['session'])
  assert s.placement_text() == 'tp4x2 (E4B rows: one engine per chip)'


def test_lost_dispatch_ack_replays_the_same_lease(sup, monkeypatch):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  orig = f.ssh
  monkeypatch.setattr(S, 'ssh', lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired('ssh', 120)))
  with pytest.raises(subprocess.TimeoutExpired):
    s.dispatch(p, 0)
  (seq, rec), = p['groups']['0']['jobs'].items()
  assert rec['acked'] is False
  saved = json.loads((s.state_path).read_text())['placements'][p['session']]['groups']['0']['jobs']
  assert saved[seq]['lease'] == rec['lease']   # saved before it was sent
  sent = []
  monkeypatch.setattr(S, 'ssh', lambda p_, c, **k: (sent.append((c, k.get('stdin'))), orig(p_, c, **k))[1])
  s.dispatch(p, 0)
  assert len(p['groups']['0']['jobs']) == 1 and p['groups']['0']['jobs'][seq]['acked']
  assert f'/jobs/{seq}.json' in sent[0][0] and json.loads(sent[0][1])['lease'] == rec['lease']
  s.dispatch(p, 0)
  assert len(sent) == 1   # acknowledged: not sent again, and no second job on the group


def test_release_waits_for_verified_stop_unless_the_slice_is_gone(sup):
  s, f = sup(*world(2))
  p = running_placement(s, f)
  f.units_stop = False
  s.close(p, 'test')
  assert p['phase'] == 'CLOSING' and 'ABSENT' not in f.observed   # the VM is READY and did not confirm: claim kept
  s.close_step(p)
  assert p['phase'] == 'CLOSING'
  f.units_stop = True
  s.close_step(p)
  assert p['phase'] == 'CLOSED' and f.observed[-1] == 'ABSENT'
  s.state['slot_wait'] = {}
  q = running_placement(s, f)
  f.units_stop = False
  f.nodes = [n for n in f.nodes if not n['name'].endswith('/' + q['tpu_name'])]   # the VM is gone
  s.close(q, 'test')
  assert q['phase'] == 'CLOSED'


def test_restart_after_final_releases_open_slices(sup):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  s.state['final'] = dict(at=time.time(), line='x')
  s.trim()
  assert p['phase'] == 'CLOSED'


def test_text_suites_share_three_slices(sup, tmp_path):
  s, f = sup(*world(5))
  S.write_intent('science', 'text', True, tmp_path / 'intents', held=0, experiment='other-exp')
  # science's two open claims count even though its intent says it holds none (e.g. its supervisor died holding them)
  f.extra_rows = [dict(experiment_id='other-exp', shard_id=f'science-{i}', resource_id=f'x:{i}', state='RUNNING') for i in range(2)]
  for _ in range(3):
    s.capacity()
  assert f.claimed == ['eu:0'] and 'text suites hold 3 of 3' in s.verdicts['*']
  f.extra_rows = f.extra_rows[:1]   # one science claim closes
  s.capacity()
  assert f.claimed == ['eu:0', 'eu:1']


def test_clean_worker_exit_with_an_outstanding_job_requeues_it(sup, monkeypatch):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  s.dispatch(p, 0)
  jid = next(iter(p['groups']['0']['jobs'].values()))['job_id']
  monkeypatch.setattr(s, 'poll', lambda p_, gs: ({str(g): dict(tracked=dict(phase='EXITED', heartbeat=time.time()), progress=dict(phase='STOPPED'),
                                                               active=False, summaries={}) for g in gs}, []))
  s.run_groups(p)
  assert p['groups']['0']['phase'] in ('FAILED', 'STARTING') and jid not in {j['job_id'] for j in p['groups']['0']['jobs'].values()} | set(s.state['done'])


def test_text_suite_at_the_shared_ceiling_does_not_hold_back_visual(sup, tmp_path):
  s, f = sup(*world(5))
  S.write_intent('science', 'text', True, tmp_path / 'intents', experiment=EXP)
  f.extra_rows = [dict(experiment_id=EXP, shard_id=f'science-{i}', resource_id=f'x:{i}', state='RUNNING') for i in range(3)]
  s.capacity()
  assert f.claimed == [] and json.loads((tmp_path / 'intents' / 'math.json').read_text())['waiting'] is False


def test_recovery_waits_while_the_claim_call_may_still_commit(sup, tmp_path):
  s, f = sup(*world(1))
  child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', S.E4B_JOBMAN_OPS.name])
  for _ in range(100):   # until /proc shows the child's own command line
    if S.pid_runs(child.pid, S.E4B_JOBMAN_OPS.name):
      break
    time.sleep(0.05)
  try:
    s.state['claim_pending'] = dict(session='abc', shard='math-abc', resource_id='eu:0', at=time.time(), child_pid=child.pid)
    s.recover_pending_claim()
    assert s.state['claim_pending'] and 'still running' in s.state['claim_pending_error']
  finally:
    child.kill()
    child.wait()
  s.recover_pending_claim()
  assert s.state['claim_pending'] is None   # the call is over and Jobman has no claim for the shard


def test_stop_list_covers_units_never_recorded(sup):
  s, f = sup(*world(1))
  s.capacity()
  p = s.placements()[0]   # STAGING: no unit recorded yet
  assert s.stop_units(p)
  cmd = f.ssh_cmds[-1]
  for name in (s.unit_name(p, 0), s.unit_name(p, 1), s.setup_unit_name()):
    assert f'systemctl stop {name}' in cmd and f'--value {name}' in cmd


def run_probe(tmp_path, fuser_rc, devices=2, fuser_err='', sudo_ok=True):
  vfio = tmp_path / 'vfio'
  vfio.mkdir(exist_ok=True)
  for i in range(devices):
    (vfio / str(i)).write_text('')
  bin_dir = tmp_path / 'pbin'
  bin_dir.mkdir(exist_ok=True)
  (bin_dir / 'sudo').write_text('#!/bin/bash\n[ "$1" = -n ] && shift\nexec "$@"\n' if sudo_ok else
                               '#!/bin/bash\necho "sudo: a password is required" >&2\nexit 1\n')
  (bin_dir / 'fuser').write_text(f'#!/bin/bash\n' + (f'echo "{fuser_err}" >&2\n' if fuser_err else '') + f'exit {fuser_rc}\n')
  for x in ('sudo', 'fuser'):
    (bin_dir / x).chmod(0o755)
  probe = S.IDLE_PROBE.replace('/dev/vfio', str(vfio))
  return subprocess.run(['bash', '-c', probe], capture_output=True, text=True, env=dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}')).stdout.strip()


def test_idle_probe_reads_fuser_exit_codes(tmp_path):
  assert run_probe(tmp_path, 1) == 'IDLE'
  assert run_probe(tmp_path, 0, fuser_err='/dev/vfio/0:') == 'BUSY'
  assert run_probe(tmp_path, 127).startswith('NO_EVIDENCE rc=127')
  assert run_probe(tmp_path, 1, fuser_err='Cannot stat file /dev/vfio/1').startswith('NO_EVIDENCE rc=1')
  assert run_probe(tmp_path, 1, sudo_ok=False).startswith('NO_EVIDENCE rc=1')
  for f in (tmp_path / 'vfio').iterdir():
    f.unlink()
  assert run_probe(tmp_path, 1, devices=0).startswith('NODEV')


def test_release_command_waits_for_jobmans_second_observation(sup, monkeypatch):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  seen = {}
  orig = f.jobman

  def jobman(op, **q):   # Jobman: the first ABSENT only marks the claim UNKNOWN, the second closes it
    if op == 'observe' and q['state'] == 'ABSENT':
      seen[q['token']] = seen.get(q['token'], 0) + 1
      if seen[q['token']] == 1:
        return dict(state='UNKNOWN')
    return orig(op, **q)
  monkeypatch.setattr(S, 'jobman', jobman)
  S.cmd_release(s, wait_s=60, every=0)
  assert p['phase'] == 'CLOSED' and seen[p['claim']['claim_token']] == 2


def test_finalize_attempts_count_timeouts_but_not_lost_connections(sup, monkeypatch):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  monkeypatch.setattr(SUITE, 'complete', lambda done: True)
  monkeypatch.setattr(SUITE, 'finalize_input', lambda done: '{}')
  monkeypatch.setattr(S, 'ssh', lambda *a, **k: subprocess.CompletedProcess([], 255, stdout='', stderr='Connection refused'))
  s.finalize_step()
  assert s.state['finalize_attempts'] == 0
  monkeypatch.setattr(S, 'ssh', lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired('ssh', 3600)))
  s.finalize_step()
  monkeypatch.setattr(S, 'ssh', lambda *a, **k: subprocess.CompletedProcess([], 3, stdout='FINAL_FAILED {"error": "x"}', stderr=''))
  s.finalize_step()
  assert s.state['finalize_attempts'] == 2 and not s.state['final']


def test_board_filter_allows_capacity_holds_and_stale_owners():
  hold = row('h:0')
  hold['reservation'] = dict(experiment_id=None, kind='CAPACITY_HOLD', confirmed=True, job_id='hold-1')
  hold['job_id'] = 'hold-1'
  stale = row('s:0', assigned='paused-exp')
  live = row('l:0', assigned='active-exp')
  got = [r['resource_id'] for r in S.eligible_rows([hold, stale, live], EXP, stale={'paused-exp'})]
  assert got == ['h:0', 's:0']


def test_too_many_text_slices_refused():
  with pytest.raises(SystemExit):
    S.Supervisor(SUITE, EXP, max_text_slices=4)


def test_pending_claim_is_announced_before_jobman_is_called(sup, tmp_path, monkeypatch):
  s, f = sup(*world(2))
  seen = {}

  def claim_call(on_start, **q):
    seen['intent'] = json.loads((tmp_path / 'intents' / 'math.json').read_text())
    return f.claim_call(on_start, **q)
  monkeypatch.setattr(S, 'jobman_claim', claim_call)
  s.capacity()
  assert seen['intent']['claim_pending'] is True and seen['intent']['experiment'] == EXP
  assert json.loads((tmp_path / 'intents' / 'math.json').read_text())['claim_pending'] is False
  # another text suite counts this suite's announced pending claim against the shared ceiling
  S.write_intent('math', 'text', False, tmp_path / 'intents', experiment=EXP, claim_pending=True)
  assert S.text_slices_held('science', 'text', EXP, tmp_path / 'intents', open_rows=lambda e: []) == 1


def test_stop_list_keeps_the_saved_setup_unit(sup):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  p['setup_unit'] = 'g426be-math-setup-oldkey00'
  assert s.stop_units(p)
  assert 'systemctl stop g426be-math-setup-oldkey00' in f.ssh_cmds[-1] and f'systemctl stop {s.setup_unit_name()}' in f.ssh_cmds[-1]


def test_refused_slot_waits_so_others_are_tried(sup):
  s, f = sup(*world(3))
  f.claim_error, f.claim_commits = "jobman claim failed: Resource assigned to ['x']", False
  s.capacity()
  f.claim_error = None
  s.capacity()
  assert f.claimed == ['eu:1'] and 'eu:0' in s.state['slot_wait']


def test_a_failure_during_a_preemption_is_a_loss(sup):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  f.nodes = [n for n in f.nodes if not n['name'].endswith('/' + p['tpu_name'])]
  s.fail_placement(p, 'staging failed: ssh rc 255', lost=False)
  assert s.state['infra_streak'] == 0 and p['phase'] == 'CLOSED'


def test_finalize_without_ssh_gives_the_slice_up_after_a_while(sup, monkeypatch):
  s, f = sup(*world(1))
  p = running_placement(s, f)
  monkeypatch.setattr(SUITE, 'complete', lambda done: True)
  monkeypatch.setattr(SUITE, 'finalize_input', lambda done: '{}')
  monkeypatch.setattr(S, 'ssh', lambda *a, **k: subprocess.CompletedProcess([], 255, stdout='', stderr='refused'))
  s.finalize_step()
  assert p['finalize_unreachable_since'] and p['phase'] == 'RUNNING'
  p['finalize_unreachable_since'] -= S.UNREACHABLE + 1
  monkeypatch.setattr(s, 'stop_units', lambda p_: True)
  s.finalize_step()
  assert p['phase'] in ('CLOSING', 'CLOSED') and s.state['finalize_attempts'] == 0


def test_release_reports_claims_still_open(sup, monkeypatch):
  s, f = sup(*world(1))
  running_placement(s, f)
  f.units_stop = False
  assert S.cmd_release(s, wait_s=0, every=0) == 2


def test_run_refuses_while_an_earlier_manifest_holds_claims(tmp_path, monkeypatch):
  monkeypatch.setattr(S, 'suite_lock_dir', lambda name: tmp_path)
  old = tmp_path / 'gemma-4-26B-A4B-base-000000000000'
  old.mkdir()
  (old / 'supervisor-state.json').write_text(json.dumps(dict(placements={'a': dict(phase='RUNNING')})))
  assert S.open_elsewhere(SUITE, tmp_path / 'current') == [str(old)]
  (old / 'supervisor-state.json').write_text(json.dumps(dict(placements={'a': dict(phase='CLOSED')})))
  assert S.open_elsewhere(SUITE, tmp_path / 'current') == []


def test_every_setup_unit_name_used_is_stopped(sup):
  s, f = sup(*world(1))
  s.capacity()
  p = s.placements()[0]
  p['setup_units'] = ['g426be-math-setup-first000']   # staged once with an earlier setup script, then staged again
  s.stage(p)
  assert 'g426be-math-setup-first000' in p['setup_units'] and s.setup_unit_name() in p['setup_units']
  assert s.stop_units(p) and 'systemctl stop g426be-math-setup-first000' in f.ssh_cmds[-1]


def test_release_run_dir_must_belong_to_the_suite(tmp_path):
  with pytest.raises(SystemExit, match='not a run dir of suite math'):
    S.main(['release', '--suite', 'math', '--run-dir', str(S.BASE_EVAL / 'science' / 'runs' / 'x')])


# --------------------------------------------------------------------------------------------------------------- sites
USE5 = S.SITES['use5-v5p16']


def east_suite(name='visual', priority='visual'):
  """The math suite's machinery under another name, writing to the east5 bucket (as a suite's configure(site) would set)."""
  import types  # pylint: disable=import-outside-toplevel
  m = types.ModuleType(f'stub_{name}')
  m.__dict__.update({k: v for k, v in vars(SUITE).items() if not k.startswith('__')})
  m.NAME, m.PRIORITY = name, priority
  m.OUT_PREFIX = 'gs://rebecca_east5/gemma4-26b-a4b-vero-chart-spatial/base-eval/stub'
  return m


def east_world(n=1):
  board = [row(f'v5:{i}', zone='us-east5-a', acc='v5p-16') for i in range(n)] + [row('eu:0'), row('e6:0', zone='us-east5-a', acc='v6e-8')]
  nodes = [node(f'rebecca-v5:{i}', acc='v5p-16', hosts=2, nid=500 + i) for i in range(n)] + [node('rebecca-eu:0')]
  idents = {r['resource_id']: dict(tpu_name=r['tpu_name'], zone=r['zone'], accelerator=r['accelerator']) for r in board}
  return board, nodes, idents


def s0_split_env():
  """S0_SPLIT_ENV from stage0-dev/host/common.sh, parsed (the env the stage-0 serve step gives 4-chip workers of multi-host slices)."""
  text = (S.BASE_EVAL.parent / 'stage0-dev' / 'host' / 'common.sh').read_text()
  body = re.search(r'^S0_SPLIT_ENV=\(([^)]*)\)', text, re.M).group(1)
  return dict(tok.split('=', 1) for tok in body.split())


def test_site_filter_and_node_check_follow_the_site():
  board, nodes, _ = east_world(2)
  assert [r['resource_id'] for r in S.eligible_rows(board, EXP, site=USE5)] == ['v5:0', 'v5:1']
  assert [r['resource_id'] for r in S.eligible_rows(board, EXP)] == ['eu:0']   # default site unchanged
  ident = dict(tpu_name='rebecca-v5:0', zone='us-east5-a', accelerator='v5p-16')
  assert S.node_ok(node('rebecca-v5:0', acc='v5p-16', hosts=2), ident, USE5)
  assert not S.node_ok(node('rebecca-v5:0', acc='v5p-16', hosts=1), ident, USE5)
  assert not S.node_ok(node('rebecca-v5:0', acc='v5p-16', hosts=2), ident)   # the europe check refuses it


def test_region_guards_never_cross_sites(monkeypatch):
  monkeypatch.setattr(S.subprocess, 'run', lambda *a, **k: pytest.fail('no call may be made'))
  with pytest.raises(RuntimeError):   # a us-east5 placement whose zone reads europe
    S.ssh(dict(tpu_name='rebecca-x', zone='europe-west4-a', site='use5-v5p16'), 'true')
  with pytest.raises(RuntimeError):   # a europe placement whose zone reads us-east5
    S.ssh(dict(tpu_name='rebecca-x', zone='us-east5-a'), 'true')
  with pytest.raises(RuntimeError):   # worker 1 does not exist on a v6e-8
    S.ssh(dict(tpu_name='rebecca-x', zone='europe-west4-a'), 'true', worker=1)
  with pytest.raises(RuntimeError):
    S.ssh(dict(tpu_name='rebecca-x', zone='us-east5-a', site='use5-v5p16'), 'true', worker=2)
  with pytest.raises(RuntimeError):
    S.describe('rebecca-x', 'europe-west4-a', USE5)
  # a suite whose outputs are in another site's bucket is refused before anything runs
  with pytest.raises(SystemExit, match='rebecca_east5'):
    S.Supervisor(SUITE, EXP, site='use5-v5p16')            # math writes to gs://rebecca_europe_west4
  with pytest.raises(SystemExit, match='rebecca_europe_west4'):
    S.Supervisor(east_suite(), EXP)                         # an east5 suite on the europe site
  with pytest.raises(SystemExit):
    S.Supervisor(east_suite(), EXP, site='use5-v5p16', layout='tp4x2')   # a europe layout on the v5p site


def test_multihost_claim_needs_every_host_idle(sup):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  f.idle_by_host = {1: 'BUSY'}
  s.capacity()
  assert f.claimed == [] and 'host 1: BUSY' in s.verdicts['v5:0']
  assert {w for w, c in f.ssh_calls if c == S.IDLE_PROBE} == {0, 1}
  f.idle_by_host = {}
  s.state['slot_wait'] = {}
  s.capacity()
  assert f.claimed == ['v5:0']
  p = s.placements()[0]
  assert p['site'] == 'use5-v5p16' and p['hosts'] == 2 and p['layout']['name'] == 'tp4xhosts'
  assert [(g['host'], g['chips'], g['slot']) for g in p['groups'].values()] == [(0, [0, 1, 2, 3], 0), (1, [0, 1, 2, 3], 0)]


def test_multihost_stage_setup_start_poll_and_stop(sup):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  s.capacity()
  p = s.placements()[0]
  f.ssh_calls.clear()
  s.stage(p)
  staged = {w for w, c in f.ssh_calls if 'echo STAGED' in c and 'mktemp' in c}
  setup = {w for w, c in f.ssh_calls if 'systemd-run' in c and 'setup' in c}
  assert staged == {0, 1} and setup == {0, 1} and p['phase'] == 'SETUP'
  f.setup_by_host = {0: 'READY', 1: 'RUNNING SETUP_PHASE=model'}
  assert s.setup_status(p).startswith('RUNNING SETUP_PHASE=model (host 1)')
  f.setup_by_host = {0: 'READY', 1: 'STOPPED SETUP_FAILED disk'}
  assert s.setup_status(p).startswith('STOPPED host 1')
  f.setup_by_host = {}
  assert s.setup_status(p) == 'READY'
  p['phase'] = 'RUNNING'
  f.ssh_calls.clear()
  s.start_group(p, 1)
  (w, cmd), = [(w, c) for w, c in f.ssh_calls if 'systemd-run' in c]
  assert w == 1 and p['groups']['1']['host'] == 1
  env = dict(m.group(1).split('=', 1) for m in re.finditer(r"--setenv=(TPU_[A-Z_]+=[^ ']+|CLOUD_TPU_TASK_ID=\d+)", cmd))
  assert env == s0_split_env()   # exactly stage 0's single-host split env on a 4-chip worker of a multi-host slice
  s.start_group(p, 0)
  f.ssh_calls.clear()
  s.poll(p, [0, 1])   # the fake answers no JSON (None); what matters is one SSH per host
  assert sorted(w for w, c in f.ssh_calls if 'python3 -c' in c) == [0, 1]
  s.dispatch(p, 1)
  assert [w for w, c in f.ssh_calls if 'echo QUEUED' in c] == [1]
  f.ssh_calls.clear()
  f.units_stuck_hosts = {1}   # host 1 does not confirm its units stopped: the claim is kept
  s.close(p, 'test')
  assert p['phase'] == 'CLOSING' and 'ABSENT' not in f.observed
  assert {w for w, c in f.ssh_calls if 'ACTIVE_UNITS' in c} == {0, 1}
  f.units_stuck_hosts = set()
  s.close_step(p)
  assert p['phase'] == 'CLOSED' and f.observed[-1] == 'ABSENT'


def test_host1_group_failures_leave_host0_running(sup):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  p = running_placement(s, f)
  s.dispatch(p, 0)
  for _ in range(S.GROUP_FAILURES):
    s.fail_group(p, 1, 'engine start failed on host 1 (topology)')
    p['groups']['1']['failed_at'] = 0
  s.run_groups(p)
  assert p['groups']['1']['phase'] == 'DISABLED' and p['phase'] == 'RUNNING' and p['groups']['0']['jobs']
  assert {w for w, c in f.ssh_calls if 'systemctl stop unit1' in c} == {1}   # host 1's worker is stopped on host 1


def test_priority_and_ceiling_are_per_site(sup, tmp_path):
  s, f = sup(*east_world(2), suite=east_suite(), site='use5-v5p16')
  S.write_intent('science', 'text', True, tmp_path / 'intents', experiment=EXP, site='euw4-v6e8')   # waiting in europe
  s.capacity()
  assert f.claimed == ['v5:0']   # a europe text suite does not hold back the us-east5 visual suite
  S.write_intent('science', 'text', True, tmp_path / 'intents', experiment=EXP, site='use5-v5p16')
  s.capacity()
  assert f.claimed == ['v5:0'] and 'yielding' in s.verdicts['*']
  # text ceiling: europe claims do not count against a us-east5 text suite, us-east5 ones do
  rows = [dict(experiment_id=EXP, shard_id=f'science-{i}', zone='europe-west4-a', state='RUNNING') for i in range(3)]
  assert S.text_slices_held('math', 'text', EXP, tmp_path / 'intents', open_rows=lambda e: rows, site=USE5) == 0
  assert S.text_slices_held('math', 'text', EXP, tmp_path / 'intents', open_rows=lambda e: rows, site=S.SITES['euw4-v6e8']) == 3
  rows[0]['zone'] = 'us-east5-a'
  assert S.text_slices_held('math', 'text', EXP, tmp_path / 'intents', open_rows=lambda e: rows, site=USE5) == 1


def test_an_intent_without_a_site_is_the_default_sites():
  assert S.intent_site({}) == 'euw4-v6e8' and S.intent_site({'site': 'use5-v5p16'}) == 'use5-v5p16'


def test_resources_option_claims_only_the_named_slot(sup):
  s, f = sup(*east_world(3), suite=east_suite(), site='use5-v5p16', resources=['v5:2'])
  s.capacity()
  assert f.claimed == ['v5:2']


def test_group_config_sees_the_site_and_each_groups_host(sup, monkeypatch):
  seen = []
  st = east_suite()
  st.group_config = lambda placement, group, seqs: seen.append((placement['site']['name'], placement['site']['bucket'],
                                                                placement['groups'][str(group)]['host'])) or {}
  s, f = sup(*east_world(1), suite=st, site='use5-v5p16')
  p = running_placement(s, f)
  s.start_group(p, 0)
  s.start_group(p, 1)
  assert seen == [('use5-v5p16', 'rebecca_east5', 0), ('use5-v5p16', 'rebecca_east5', 1)]
  assert 'site' in json.loads(json.dumps(s.state['placements'][p['session']])) and s.state['placements'][p['session']]['site'] == 'use5-v5p16'


def test_prepare_suite_configures_before_outputs_are_read(tmp_path, monkeypatch):
  d = tmp_path / 'stubsuite'
  d.mkdir()
  (d / 'suite.py').write_text("SEEN = []\nOUT_PREFIX = None\n"
                              "def configure(site):\n  global OUT_PREFIX\n  SEEN.append(site['name'])\n"
                              "  OUT_PREFIX = f\"gs://{site['bucket']}/x\"\n")
  monkeypatch.setattr(S, 'BASE_EVAL', tmp_path)
  m = S.prepare_suite('stubsuite', 'use5-v5p16')
  assert m.SEEN == ['use5-v5p16'] and m.OUT_PREFIX == 'gs://rebecca_east5/x'
  monkeypatch.setattr(S, 'BASE_EVAL', HERE.parent)
  assert not hasattr(S.prepare_suite('math', 'euw4-v6e8'), 'configure')   # a suite without configure() loads as before


def test_europe_default_is_unchanged(sup):
  s, f = sup(*world(1))
  assert s.site['name'] == 'euw4-v6e8' and s.layout['name'] == 'tp4x2'
  assert s.layout['groups'] == [[0, 1, 2, 3], [4, 5, 6, 7]] and s.layout['tp'] == 4   # what suites compare
  p = running_placement(s, f)
  s.start_group(p, 0)
  s.start_group(p, 1)
  ports = [re.search(r'TPU_PROCESS_PORT=(\d+)', c).group(1) for w, c in f.ssh_calls if 'systemd-run' in c and 'TPU_PROCESS_PORT' in c]
  assert ports[-2:] == ['8476', '8477'] and {w for w, c in f.ssh_calls} == {0}
  old = dict(p, site=None)   # a placement saved before sites existed
  old.pop('site')
  assert S.site_of(old)['name'] == 'euw4-v6e8'


def test_placement_text_names_another_site(sup):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  p = running_placement(s, f)
  s.state['done']['gen-c00-p0of2'] = dict(session=p['session'], engine=dict(tensor_parallel_size=4))
  assert s.placement_text().startswith('use5-v5p16:tp4xhosts (')


def test_poll_merges_one_answer_per_host(sup, monkeypatch):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  p = running_placement(s, f)

  def fake(p_, cmd, **k):
    gs = json.loads(shlex.split(cmd)[-1])
    return subprocess.CompletedProcess([], 0, stdout=json.dumps({str(g['g']): dict(host=k.get('worker', 0)) for g in gs}), stderr='')
  import shlex  # pylint: disable=import-outside-toplevel
  monkeypatch.setattr(S, 'ssh', fake)
  assert s.poll(p, [0, 1]) == ({'0': dict(host=0), '1': dict(host=1)}, [])
  monkeypatch.setattr(S, 'ssh', lambda p_, cmd, **k: fake(p_, cmd, **k) if k.get('worker', 0) == 0 else
                      subprocess.CompletedProcess([], 255, stdout='', stderr='timeout'))
  assert s.poll(p, [0, 1]) == ({'0': dict(host=0)}, [1])   # one host silent: the other's answer is kept


def test_a_silent_host_does_not_stop_the_other(sup, monkeypatch):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  p = running_placement(s, f)
  answer = {'0': dict(tracked=dict(phase='RUNNING_JOB', heartbeat=time.time()), progress=dict(phase='IDLE'), active=True, summaries={})}
  monkeypatch.setattr(s, 'poll', lambda p_, gs: ({k: v for k, v in answer.items() if int(k) in gs}, [1]))
  s.run_groups(p)
  assert p['groups']['0']['jobs'] and p['phase'] == 'RUNNING' and 'unreachable_since' not in p   # host 0 got work
  assert p['groups']['1']['phase'] == 'RUNNING' and not p['groups']['1']['jobs']
  p['host_unreachable_since']['1'] -= S.UNREACHABLE + 1
  s.run_groups(p)
  assert p['groups']['1']['phase'] == 'FAILED' and p['groups']['0']['phase'] == 'RUNNING' and p['phase'] == 'RUNNING'


def test_stopping_or_deleting_is_not_proof_that_nothing_runs(sup):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  p = running_placement(s, f)
  for state in ('STOPPING', 'DELETING', 'REPAIRING'):
    f.nodes[0]['state'] = state
    assert not s.vm_gone(p), state
  f.nodes[0]['state'] = 'STOPPED'
  assert s.vm_gone(p)


def test_an_empty_resources_option_is_refused():
  for v in ('', ',', ' , '):
    with pytest.raises(SystemExit, match='names no resource'):
      S.main(['run', '--suite', 'math', '--resources', v])


def test_a_run_dir_is_driven_only_with_its_own_site(tmp_path, monkeypatch):
  monkeypatch.setattr(S, 'suite_lock_dir', lambda name: tmp_path)
  d = tmp_path / 'some-run'
  d.mkdir()
  (d / 'supervisor-state.json').write_text(json.dumps(dict(placements={'a': dict(site='use5-v5p16', phase='CLOSING')})))
  with pytest.raises(SystemExit, match='pass --site use5-v5p16'):
    S.main(['release', '--suite', 'math', '--run-dir', str(d)])


def test_finalize_runs_on_another_host_when_host0_is_silent(sup, monkeypatch):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  p = running_placement(s, f)
  st = s.suite
  st.complete = lambda done: True
  st.finalize_input = lambda done: '{}'
  st.finalize = lambda line, done: (_ for _ in ()).throw(ValueError(f'parsed {line}')) if line != 'FINAL ok' else dict(benchmarks={})
  st.summary_line = lambda r: 'stub'
  calls = []

  def ssh(p_, cmd, **k):
    calls.append(k.get('worker', 0))
    if k.get('worker', 0) == 0:
      return subprocess.CompletedProcess([], 255, stdout='', stderr='refused')
    return subprocess.CompletedProcess([], 0, stdout='FINAL ok', stderr='')
  monkeypatch.setattr(S, 'ssh', ssh)
  monkeypatch.setattr(s, 'close', lambda p_, reason, gone=False: None)
  s.finalize_step()
  assert calls == [0, 1] and s.state['final'] and s.state['finalize_attempts'] == 0


def test_vm_gone_needs_an_instance_id_to_prove_a_replacement(sup):
  s, f = sup(*east_world(1), suite=east_suite(), site='use5-v5p16')
  p = running_placement(s, f)
  f.nodes[0]['state'] = 'STOPPING'
  del f.nodes[0]['id']
  assert not s.vm_gone(p)


# -------------------------------------------------------------------------------------------- shared ledger (visual suite)
USE5B = S.SITES['use5b-v6e8']


def test_external_waiting_counts_live_drivers_without_a_claim(tmp_path):
  root = tmp_path / 'olmicro-eval'
  proc = tmp_path / 'proc'
  tools = tmp_path / 'tools'
  tools.mkdir()

  def driver(pid, out, *flags, state=None, cwd=None, script='eval_driver.py', bundle=None, link=True):
    d = proc / str(pid)
    d.mkdir(parents=True)
    argv = ['python3', '-u', script, str(bundle or tmp_path / 'bundle'), *flags[:2], str(out), *flags[2:]]   # options anywhere
    (d / 'cmdline').write_bytes(b'\0'.join(x.encode() for x in argv) + b'\0')
    if link:
      os.symlink(cwd or tools, d / 'cwd')
    if state is not None:
      od = out if Path(out).is_absolute() else (cwd or tools) / out
      od.mkdir(parents=True, exist_ok=True)
      (od / 'state.json').write_text(state)
  east = ('--region', 'us-east5', '--accs', 'v6e-8,v5p-8')
  free = json.dumps(dict(open=None))
  driver(11, root / 'a', *east, state=free)                                                      # waiting
  driver(12, root / 'b', *east, state=json.dumps(dict(open=dict(name='c', fp={}))))              # holds a claim
  driver(13, root / 'c', '--region', 'us-central1', '--accs', 'v6e-8', state=free)               # another region
  driver(14, root / 'd', '--region', 'us-east5', '--accs', 'v5p-8', state=free)                  # no v6e-8
  driver(15, root / 'e', *east, state='{not json')                                               # unreadable: waiting
  driver(16, Path('../olmicro-eval/f'), *east, state=free, cwd=tools)                            # relative out dir
  driver(17, root / 'g', *east, state=free, script='rl_driver.py')                               # not an eval driver
  driver(18, tmp_path / 'elsewhere' / 'h', *east, state=free, bundle=root / 'x')                 # out dir not under the roots
  driver(19, root / 'i', '--label', 'l', state=free)                                             # defaults: us-east5, v6e-8,v5p-8
  driver(20, root / 'j', '--region=us-east5', '--accs=v6e-8', state=free)                        # --name=value
  driver(21, Path('rel/k'), *east, state=None, link=False)                                       # relative, cwd unreadable
  (proc / 'self').mkdir()
  got = S.external_waiting(USE5B, roots=[root], proc=proc)
  assert got == sorted(['21:rel/k (cwd unreadable)', *(str(root / x) for x in 'aefij')])
  assert S.external_waiting(S.SITES['euw4-v6e8'], roots=[root], proc=proc) == []   # a site without leave_free_for
  assert S.external_waiting(USE5, roots=[root], proc=proc) == []


def b_world(n):
  board = [row(f'b:{i}', zone='us-east5-b') for i in range(n)] + [row('eu:0'), row('v5:0', zone='us-east5-a', acc='v5p-16')]
  nodes = [node(f'rebecca-b:{i}', nid=700 + i) for i in range(n)]
  idents = {r['resource_id']: dict(tpu_name=r['tpu_name'], zone=r['zone'], accelerator=r['accelerator']) for r in board}
  return board, nodes, idents


def test_use5b_leaves_a_free_slot_to_each_waiting_driver(sup, monkeypatch):
  s, f = sup(*b_world(1), suite=east_suite(), site='use5b-v6e8')
  monkeypatch.setattr(S, 'external_waiting', lambda site: ['/x/olmicro-eval/lr1e-4'] if site['name'] == 'use5b-v6e8' else [])
  s.capacity()
  assert f.claimed == [] and 'leaving 1 free v6e-8' in s.verdicts['*']
  s, f = sup(*b_world(3), suite=east_suite(), site='use5b-v6e8', claims=['b:0'])   # b:0 held by a driver: never a candidate
  s.capacity()
  assert f.claimed == ['b:2'] and 'claimed by' in s.verdicts['b:0'] and [c[0] for c in s.spare] == ['b:1']
  # the spare's VM is replaced between the probe and the claim (CREATING, another id): it no longer counts for the drivers
  s, f = sup(*b_world(3), suite=east_suite(), site='use5b-v6e8', claims=['b:0'])
  lists = []

  def listing(args, zone, timeout=120):
    if args == ['list']:
      lists.append(1)
      if len(lists) > 1:
        return 0, [dict(n, state='CREATING', id=999) if n['name'].endswith('/rebecca-b:1') else n for n in f.nodes]
    return f.gcloud_json(args, zone, timeout)
  monkeypatch.setattr(S, 'gcloud_json', listing)
  s.capacity()
  assert f.claimed == [] and len(lists) == 2 and 'leaving this one' in s.verdicts['b:2']
  # a slot the drivers cannot claim (assigned to this experiment) is taken first, the one they can claim is left to them
  board, nodes, idents = b_world(2)
  board[0]['assigned_experiment_id'] = EXP
  s, f = sup(board, nodes, idents, suite=east_suite(), site='use5b-v6e8')
  s.capacity()
  assert f.claimed == ['b:0'] and s.pick_theirs is False
  # only a slot the drivers cannot claim: leaving it free gains them nothing, so it is taken
  board, nodes, idents = b_world(1)
  board[0]['assigned_experiment_id'] = EXP
  s, f = sup(board, nodes, idents, suite=east_suite(), site='use5b-v6e8')
  s.capacity()
  assert f.claimed == ['b:0'] and s.pick_theirs is False
  # a driver starts waiting between the probe and the claim: the check inside the claims lock leaves the slot
  calls = iter([[], ['/x/olmicro-eval/lr1e-4']])
  monkeypatch.setattr(S, 'external_waiting', lambda site: next(calls, ['/x/olmicro-eval/lr1e-4']))
  s, f = sup(*b_world(1), suite=east_suite(), site='use5b-v6e8')
  s.capacity()
  assert f.claimed == [] and 'leaving this one' in s.verdicts['b:0']
  monkeypatch.setattr(S, 'external_waiting', lambda site: [])
  s, f = sup(*b_world(1), suite=east_suite(), site='use5b-v6e8')
  s.capacity()
  assert f.claimed == ['b:0']


def visual_pair(tmp_path, monkeypatch, sites=('use5-v5p16', 'use5b-v6e8')):
  """The real visual suite loaded once per site (separate module objects), every run dir under tmp_path."""
  monkeypatch.setattr(S, 'ledger_lock_path', lambda suite: tmp_path / 'ledger.lock')
  mods = []
  for site in sites:
    m = S.prepare_suite('visual', site)
    m.RUNS = tmp_path / 'runs'
    m.protocol_current = lambda now=None: (True, [])
    mods.append(m)
  return mods


def smoke_done(m):
  return {i: dict(prefix=f'{m.OUT_PREFIX}/smoke/smoke/{i}-x', session='s0') for i in m.SMOKE_IDS}


def test_two_sites_never_take_the_same_job(sup, tmp_path, monkeypatch):
  a_mod, b_mod = visual_pair(tmp_path, monkeypatch)
  a, fa = sup(*east_world(1), suite=a_mod, site='use5-v5p16')
  a.run_dir, a.state_path = a_mod.run_dir_of(a_mod.MANIFEST_SHA), a_mod.run_dir_of(a_mod.MANIFEST_SHA) / 'supervisor-state.json'
  a.state['done'] = smoke_done(a_mod)
  pa = running_placement(a, fa)
  a.dispatch(pa, 0)
  a.dispatch(pa, 1)
  taken = {j['job_id'] for g in pa['groups'].values() for j in g['jobs'].values()}
  assert taken == {'gen-single-p00of64', 'gen-single-p01of64'}
  # the other us-east5 site sees them outstanding (from a's saved state) and takes the next parts of the area its region holds
  b, fb = sup(*b_world(1), suite=b_mod, site='use5b-v6e8')
  b.run_dir, b.state_path = b_mod.run_dir_of(b_mod.MANIFEST_SHA), b_mod.run_dir_of(b_mod.MANIFEST_SHA) / 'supervisor-state.json'
  monkeypatch.setattr(S, 'external_waiting', lambda site: [])
  b.state['done'] = smoke_done(b_mod)
  pb = running_placement(b, fb)
  assert list(pb['groups']) == ['0']   # use5b-v6e8 runs tp8x1: one TP8 engine, one group
  b.dispatch(pb, 0)
  got = {j['job_id'] for g in pb['groups'].values() for j in g['jobs'].values()}
  assert got == {'gen-single-p02of64'} and not got & taken
  assert not taken & {j['job_id'] for j in b.pending()} and not got & {j['job_id'] for j in a.pending()}
  monkeypatch.setattr(S, 'ssh', lambda p, c, **k: (fa if p['zone'] == 'us-east5-a' else fb).ssh(p, c, **k))
  # a's group 0 fails and its host gives no stop answer: the job stays held (outstanding), b may not take it
  a.fail_group(pa, 0, 'heartbeat stale')
  j0 = 'gen-single-p00of64'
  assert pa['held'] == {j0: dict(group=0, lease=pa['held'][j0]['lease'], at=pa['held'][j0]['at'])}
  assert j0 in a.outstanding() and j0 not in {j['job_id'] for j in b.pending()} and j0 not in {j['job_id'] for j in a.pending()}
  # group 0 starts again under its unit name (so the earlier worker is gone): the job goes back to the ledger
  a.start_group(pa, 0)
  assert not pa['held'] and j0 in {j['job_id'] for j in b.pending()}
  # a failed group whose stop is confirmed returns its job at once
  fa.unit_state = 'inactive'
  a.fail_group(pa, 1, 'worker exited')
  assert not pa['held'] and 'gen-single-p01of64' in {j['job_id'] for j in b.pending()}
  # closing a slice whose units are not verified stopped holds its jobs until they are
  pa['groups']['0']['jobs'] = {'0007': dict(job_id=j0, lease='l7')}
  fa.units_stop = False
  a.close(pa, 'test')
  assert j0 in pa['held'] and j0 not in {j['job_id'] for j in b.pending()}
  fa.units_stop = True
  a.close_step(pa)
  assert not pa['held'] and j0 in {j['job_id'] for j in b.pending()}
  # the ledger lock is held by another supervisor: no pick is made, the next tick tries again
  monkeypatch.setattr(S, 'LEDGER_LOCK_TIMEOUT', 0)
  pb['groups']['0']['jobs'] = {}
  with S.claims_lock(path=tmp_path / 'ledger.lock'):
    with pytest.raises(TimeoutError):
      b.dispatch(pb, 0)
  assert pb['groups']['0']['jobs'] == {}


def test_a_shared_ledger_site_finalizes_on_the_controller_and_keeps_no_idle_slice(sup, tmp_path, monkeypatch):
  (b_mod,) = visual_pair(tmp_path, monkeypatch, sites=('use5b-v6e8',))
  monkeypatch.setattr(S, 'external_waiting', lambda site: [])
  b, fb = sup(*b_world(2), suite=b_mod, site='use5b-v6e8')
  b.run_dir, b.state_path = b_mod.run_dir_of(b_mod.MANIFEST_SHA), b_mod.run_dir_of(b_mod.MANIFEST_SHA) / 'supervisor-state.json'
  p = running_placement(b, fb)
  monkeypatch.setattr(b, 'pending', lambda: [])
  monkeypatch.setattr(b, 'close', lambda p_, reason, gone=False: p_.update(phase='CLOSING', close_reason=reason))
  b.trim()
  assert p['phase'] == 'CLOSING' and p['close_reason'] == 'no work left for this slice'   # no idle slice kept
  monkeypatch.setattr(b_mod, 'complete', lambda done, busy=(): True)
  assert not b.wants_capacity()                                                            # no slice for the final step
  monkeypatch.setattr(b_mod, 'finalize_local', lambda done, busy=(): dict(label='L', protocol=dict(sha256='0' * 64), benchmarks={},
                                                                    placement='use5b-v6e8:tp4x2 (x)', placements=[dict(site='euw4-v6e8')]))
  monkeypatch.setattr(S, 'ssh', lambda *a, **k: pytest.fail('no SSH for a controller-side final'))
  b.finalize_step()
  res = json.loads((b.run_dir / 'results' / 'summary.json').read_text())
  assert b.state['final'] and res['placement'] == 'use5b-v6e8:tp4x2 (x)' and res['placements'] == [dict(site='euw4-v6e8')]


def test_shared_ledger_locks_intents_and_open_claims_are_per_site(tmp_path, monkeypatch):
  (v,) = visual_pair(tmp_path, monkeypatch, sites=('euw4-v6e8',))
  assert (S.run_lock_name(v, 'use5b-v6e8'), S.intent_name(v, 'use5b-v6e8')) == ('run-use5b-v6e8.lock', 'visual@use5b-v6e8')
  assert (S.run_lock_name(SUITE, 'use5-v5p16'), S.intent_name(SUITE, 'use5-v5p16')) == ('run.lock', 'math')
  one = S.run_lock(tmp_path / 'l', name=S.run_lock_name(v, 'euw4-v6e8'))   # noqa: F841
  S.run_lock(tmp_path / 'l', name=S.run_lock_name(v, 'use5b-v6e8'))         # another site of the suite: its own lock
  with pytest.raises(SystemExit):
    S.run_lock(tmp_path / 'l', name=S.run_lock_name(v, 'euw4-v6e8'))
  # another site's current run dir with an open placement is its own supervisor's; an earlier manifest's is not
  monkeypatch.setattr(S, 'suite_lock_dir', lambda name: tmp_path / 'runs')
  for d in [*v.peer_run_dirs().values(), tmp_path / 'runs' / 'gemma-4-26B-A4B-base-000000000000']:
    d.mkdir(parents=True, exist_ok=True)
    (d / 'supervisor-state.json').write_text(json.dumps(dict(placements={'a': dict(phase='RUNNING')})))
  assert S.open_elsewhere(v, v.run_dir_of(v.MANIFEST_SHA)) == [str(tmp_path / 'runs' / 'gemma-4-26B-A4B-base-000000000000')]
  # a shared-ledger suite must finalize on the controller and must not be a text suite
  bad = east_suite()
  bad.LEDGER = True
  with pytest.raises(SystemExit, match='shared ledger'):
    S.Supervisor(bad, EXP, site='use5b-v6e8', run_dir=tmp_path / 'x', intents=tmp_path / 'i')


def test_ledger_worker_starts_get_their_own_root_and_the_claim_recheck_reads_the_fresh_board(sup, tmp_path, monkeypatch):
  (b_mod,) = visual_pair(tmp_path, monkeypatch, sites=('use5b-v6e8',))
  monkeypatch.setattr(S, 'external_waiting', lambda site: [])
  b, fb = sup(*b_world(1), suite=b_mod, site='use5b-v6e8')
  b.run_dir, b.state_path = b_mod.run_dir_of(b_mod.MANIFEST_SHA), b_mod.run_dir_of(b_mod.MANIFEST_SHA) / 'supervisor-state.json'
  p = running_placement(b, fb)
  b.start_group(p, 0)
  first = p['groups']['0']['root']
  b.start_group(p, 0)
  assert first.endswith('/g0/w000') and p['groups']['0']['root'].endswith('/g0/w001')   # a delayed enqueue to w000 is never read
  s, f = sup(*world(1))
  q = running_placement(s, f)
  s.start_group(q, 0)
  assert q['groups']['0']['root'] == f'{q["run"]}/g0'                                   # non-ledger suites: unchanged
  # the recheck decides from the fresh board: a spare that gained an assignment no longer counts for the drivers
  monkeypatch.setattr(S, 'external_waiting', lambda site: ['/x/olmicro-eval/d'])
  board, nodes, idents = b_world(3)
  s, f = sup(board, nodes, idents, suite=east_suite(), site='use5b-v6e8')
  orig = s.fresh_board

  def fresh():
    rows = [dict(r) for r in orig()]
    for r in rows:
      if r['resource_id'] == 'b:0':
        r['assigned_experiment_id'] = 'olmo-other'   # the spare left to the driver is assigned elsewhere meanwhile
    return rows
  s.board = lambda: board
  s.fresh_board = fresh
  s.capacity()
  assert f.claimed == [] and 'leaving this one' in s.verdicts.get('b:1', '') + s.verdicts.get('b:2', '')
  # a pick that was not the drivers' at probe time but is now: the reserve is checked for it
  board, nodes, idents = b_world(1)
  board[0]['assigned_experiment_id'] = EXP
  s, f = sup(board, nodes, idents, suite=east_suite(), site='use5b-v6e8')
  s.board = lambda: board
  s.fresh_board = lambda: [dict(r, assigned_experiment_id=None) if r['resource_id'] == 'b:0' else r for r in board]
  s.capacity()
  assert f.claimed == [] and 'leaving this one' in s.verdicts['b:0']


def test_run_refuses_a_layout_the_suite_cannot_run_before_any_claim(monkeypatch):
  """use5b-v6e8 runs only tp8x1 (one TP8 engine): `run --layout tp4x2` stops in main() before a lock, state or claim;
  release with that layout is not refused by this guard."""
  import supervisor as S2  # pylint: disable=import-outside-toplevel
  reached = []
  monkeypatch.setattr(S2, 'run_lock', lambda *a, **k: reached.append('lock') or (_ for _ in ()).throw(RuntimeError('past the guard')))
  with pytest.raises(SystemExit, match='does not run layout tp4x2'):
    S2.main(['run', '--suite', 'visual', '--site', 'use5b-v6e8', '--layout', 'tp4x2'])
  assert not reached
  with pytest.raises(RuntimeError, match='past the guard'):
    S2.main(['release', '--suite', 'visual', '--site', 'use5b-v6e8', '--layout', 'tp4x2'])
  assert reached == ['lock']
