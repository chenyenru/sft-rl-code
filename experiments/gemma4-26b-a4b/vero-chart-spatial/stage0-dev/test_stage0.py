"""Local checks for the stage-0 launcher (controller only: no TPU, no network, no JAX; system python3):

    python3 -m unittest -v test_stage0          (from this directory; about a minute and a half)

DriverCase     driver.main() run for real against a fake world: a clock that only time.sleep moves, a fake Jobman and
               TPU API behind probe_driver.run (the claim helper, the release, jobman_check.py, the TPU state lookup)
               and a fake slice that answers every remote_s0.sh call the driver would have issued. No command runs.
PureCase       the driver's parsing, folding, planning, key and state functions; `bash -n` on every shell script.
HostHelperCase the hosts' Python helpers (KL log reading, data and base markers, the golden prompts and their ids).
HostDispatchCase, HostStepsCase   the staged s0_host.sh and host/*.sh run for real on this machine, with stand-ins on
               PATH for curl (the metadata server), hostname, gcloud (a directory as the bucket), and stand-ins in the
               staged bundle for the runtime setup and the runtime's python.
RemoteHelperCase, RemoteSixteenCase   remote_s0.sh run for real, its ssh and scp replaced by a local stand-in with one
               directory per worker (2, and 16 as on a v6e-64), including slice_stop.sh really ending the stand-in steps
               it started, and nothing else.
The steps sft, export and serve have their own file, test_stage0_steps.py.
Nothing here reaches a TPU, a bucket, Jobman or the network.
"""
import contextlib
import fcntl
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time as real_time
import types
import inspect
import unittest
from unittest import mock

sys.dont_write_bytecode = True   # no __pycache__ beside the staged host/ files
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import driver as d  # noqa: E402  pylint: disable=wrong-import-position

pd, rl_driver = d.pd, d.rl_driver
SH = ([HERE / n for n in ('build_bundle.sh', 'remote_s0.sh', 's0_host.sh', 'slice_probe.sh', 'slice_stop.sh')]
      + sorted((HERE / 'host').glob('*.sh')))


def load(name, folder='host'):
  path = HERE / folder / f'{name}.py' if folder else HERE / f'{name}.py'
  spec = importlib.util.spec_from_file_location(f's0_{name}', path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def tar_gz(path, members):
  """A small .tar.gz at `path` holding {name: text}."""
  with tarfile.open(path, 'w:gz') as t:
    for name, text in sorted(members.items()):
      info = tarfile.TarInfo(name)
      info.size = len(text.encode())
      t.addfile(info, io.BytesIO(text.encode()))


# The MaxText tree's files the steps look for, as the stand-in maxtext-patched.tar.gz holds them.
TREE = {rel: ('sft_multimodal_preformatted: false\n' if rel.endswith('base.yml') else rel + '\n')
        for rel in ('src/maxtext/configs/base.yml', 'src/maxtext/configs/models/gemma4-26b.yml',
                    'src/maxtext/multimodal/processor_gemma4.py', 'src/maxtext/input_pipeline/input_pipeline_utils.py',
                    'src/maxtext/checkpoint_conversion/to_maxtext.py', 'tests/unit/sft_multimodal_preformatted_test.py',
                    'tests/utils/forward_pass_logit_checker.py', 'tests/assets/test_image.jpg')}
# Stands in for tpu-parity's pipeline.sh: "builds" the runtime by putting the stand-in python where the venv's would be.
FAKE_PIPELINE = r'''#!/usr/bin/env bash
B=${OLMICRO_BASE:?}
mkdir -p "$B/logs" "$B/rt/venv/bin"
echo "$*" >> "$B/logs/pipeline.calls"
if [ "${FAKE_PIPELINE_RC:-0}" != 0 ]; then
  echo "${FAKE_PIPELINE_MSG:-AssertionError: the runtime check failed}" > "$B/logs/setup-base.log"
  touch "$B/logs/setup-base.fail"
  exit "$FAKE_PIPELINE_RC"
fi
cp "$FAKE_PYTHON_SRC" "$B/rt/venv/bin/python" && chmod +x "$B/rt/venv/bin/python"
touch "$B/logs/setup-base.done" "$B/logs/setup-vllm.done"
'''


def fake_bundle(directory):
  """A stand-in runtime bundle with every file build_bundle.sh would leave; returns the MaxText tarball's sha256."""
  directory = Path(directory)
  if not d.bundle_sha(directory):
    (directory / 'tools').mkdir(parents=True, exist_ok=True)
    (directory / 'patches').mkdir(parents=True, exist_ok=True)
    tar_gz(directory / 'maxtext-patched.tar.gz', TREE)
    tar_gz(directory / 'olmicro-plugin.tar.gz', {'plugin.py': 'plugin\n'})
    tar_gz(directory / 'tunix.tar.gz', {'tunix/__init__.py': 'tunix\n'})
    (directory / 'tpu_inference-0.0.0.post2.tar.gz').write_bytes(b'tpu-inference')
    (directory / 'tools' / 'host_setup.sh').write_text('#!/usr/bin/env bash\necho "the stand-in pipeline never calls this"\n')
    (directory / 'tools' / 'pipeline.sh').write_text(FAKE_PIPELINE)
    (directory / 'patches' / 'tpu_inference.py').write_text('patch\n')
  return d.bundle_sha(directory)


class World:   # pylint: disable=too-many-instance-attributes
  """The fake clock, Jobman, TPU API and slice of the driver tests.

  Jobman and the TPU API sit behind probe_driver.run (run): the claim helper writes its receipt into the stand-in
  analysis folder as the real one does, the release closes the claim, jobman_check.py (which must be the driver's own
  copy under OUT/helpers/) says whether a receipt's claim is still open or whether a claim was made under a name, the
  describe call gives the TPU's state. The slice sits behind rl_driver.run_group (remote): every remote_s0.sh call
  (again the driver's own copy) is answered and recorded in `remote` with the number of the claim whose receipt it
  carried. `calls` keeps the order of everything: ('jobman', n), ('remote', n, op).

  durations   {step: seconds a launch runs before its status turns DONE} (default 120)
  fail        {step: (worker index, reason)}: that worker's final line is an S0_FAIL, the others have none
  peer_fail   {step: (worker index, reason)}: worker 0 reports S0_DONE, that other worker S0_FAIL
  fail_infra  {step: how many of its first launches end in an S0_FAIL marked infra=1 on worker 0}
  late_fail   {step: (worker index, reason, k)}: that worker's S0_FAIL shows only from the k-th result read of a launch
  silent      {step: 'all' or the claim numbers during which its status poll gets no answer (SSH lost, TPU READY)}
  partial     {step: 'all' or claim numbers}: its status poll is answered by all workers but one
  dead        {step: claim numbers}: a minute into the launch the status says a dispatcher is gone without a result
  preempt     {claim number: seconds after the claim the slice is gone}
  unknown     {claim number: seconds after the claim from which the TPU API gives no answer}
  notready    {claim number: (seconds after the claim, state)}: from then on the TPU is in that state (REPAIRING)
  revoked     {claim number: seconds after the claim at which Jobman closes it (an operator, a reassignment)}
  close_when  called at every ownership question; True: Jobman has closed the claim from now on
  mute_when   called at every ownership question; True: Jobman gives no answer this time (jobman_down: never any)
  named_open  claim names for which Jobman lists an open claim although no receipt was written
  helper_alive, on_helper_end   an earlier driver's claim helper is seen running that many times, then on_helper_end runs
  probe       {claim number: {worker index: line}} for the idle probe, or 'ssh' (one worker does not answer)
  zones       the zone of claim 1, 2, ... (the last repeats);  claim_hosts {claim number: workers in its receipt}
  no_slot     how many claim calls find no free slice first, with no_slot_reason on the helper's stderr
  stop_unconfirmed   claim numbers whose workers do not all confirm a stop
  stage_fail  {claim number: a staging sub-operation (stage-check, -send, -upload, -pull) that fails on that claim}
  The zone's bucket holds the staged parts uploaded on any earlier claim (stage_objs); a part there is not sent again."""

  def __init__(self, an, hosts=4, acc='v5p-32', zones=('us-east5-a',), bucket=None, **opts):
    self.an = Path(an)
    self.now = 1_800_000_000.0
    self.hosts, self.acc, self.zones = hosts, acc, list(zones)
    self.bucket = dict(bucket or {})          # '<step>-<key>' -> the stored S0_DONE line
    known = dict(durations={}, fail={}, peer_fail={}, fail_infra={}, late_fail={}, silent={}, partial={}, dead={}, preempt={},
                 unknown={}, notready={}, revoked={}, close_when=None, mute_when=None, named_open=(), helper_alive=0,
                 on_helper_end=None, probe={}, claim_hosts={}, no_slot=0, no_slot_reason='', stop_unconfirmed=(),
                 jobman_down=False, stage_fail={})
    assert set(opts) <= set(known), set(opts) - set(known)
    for k, v in known.items():
      setattr(self, k, opts.get(k, v))
    self.claims, self.active, self.releases = [], set(), []   # [{n, name, receipt, t_claim, t_release}]; open run ids
    self.launched = []                        # (claim number, step, scope, attempt, env dict)
    self.remote = []                          # (claim number, op, args): every remote_s0.sh call
    self.calls, self.stops = [], []           # the order of all calls; (claim number, the attempts a stop named)
    self.current, self.helper_calls, self.open_chips, self.out = {}, [], [], None
    self.stage_objs, self.stage_attempts = set(), []   # (part, hash) in the zone's bucket; (claim, attempt) of uploads, pulls

  # -- clock
  def time(self):
    return self.now

  def sleep(self, seconds):
    self.now += seconds

  # -- Jobman and the TPU API (probe_driver.run)
  def run(self, cmd, timeout):   # pylint: disable=unused-argument,too-many-return-statements,too-many-branches
    self.now += 1
    if cmd[0] == 'gcloud':                    # compute tpus tpu-vm describe TPU ...
      n = int(cmd[5].split('-')[-1])
      self.calls.append(('tpu', n))
      age = self.now - self.claims[n - 1]['t_claim']
      if self.out is not None and (self.out / 'state.json').exists():   # what state.json meters while the claim is open
        o = json.loads((self.out / 'state.json').read_text())['open']
        self.open_chips.append(o['chips'] if o else None)
      if n in self.unknown and age >= self.unknown[n]:
        return 1, '', 'ERROR: (gcloud) deadline exceeded'
      if n in self.preempt and age >= self.preempt[n]:
        return 0, 'PREEMPTED', ''
      if n in self.notready and age >= self.notready[n][0]:
        return 0, self.notready[n][1], ''
      return 0, 'READY', ''
    if cmd[0] == 'pgrep':                     # is an earlier driver's claim helper still running
      self.helper_calls.append(('pgrep', cmd[-1]))
      if self.helper_alive > 0:
        self.helper_alive -= 1
        if self.helper_alive == 0 and self.on_helper_end:
          self.on_helper_end(self)
        return 0, '4242', ''
      return 1, '', ''
    script = Path(cmd[1]).name
    if script == 'jobman_check.py':
      assert Path(cmd[1]).parent.parent == self.out / 'helpers', f'not the driver\'s own copy: {cmd[1]}'
      assert cmd[2:4] == ['--supervisor', str(d.SUPERVISOR)], cmd
      if cmd[4] == '--named':
        self.helper_calls.append((script, 'named', cmd[5]))
        if self.jobman_down:
          return 3, '', 'Jobman could not be asked: TimeoutError'
        return 0, json.dumps(dict(named='open' if cmd[5] in self.named_open else 'none')), ''
      run_id = json.loads(Path(cmd[4]).read_text())['claim']['run_id']
      n = int(run_id.split('-')[1])
      self.helper_calls.append((script, 'claim', cmd[4]))
      self.calls.append(('jobman', n))
      if self.jobman_down or (self.mute_when and self.mute_when(self)):
        return 3, '', 'Jobman could not be asked: TimeoutError'
      if n in self.revoked and self.now - self.claims[n - 1]['t_claim'] >= self.revoked[n]:
        self.active.discard(run_id)
      if self.close_when and self.close_when(self):
        self.active.discard(run_id)
      return 0, json.dumps(dict(claim='active' if run_id in self.active else 'closed')), ''   # one word, nothing else
    op = cmd[2]
    self.helper_calls.append((script, *cmd[2:]))
    if script == 'claim_slot.py' and op == 'claim':
      region, name, acc = cmd[3:6]
      assert acc == self.acc, acc
      if self.no_slot > 0:
        self.no_slot -= 1
        return 0, '', self.no_slot_reason
      self.make_claim(region, name, acc)
      return 0, json.dumps(self.claims[-1]['receipt']), ''
    if script == 'claim_slot.py' and op == 'release':
      receipt = json.loads((self.an / f'claim-{cmd[3]}.json').read_text())
      n = int(receipt['claim']['run_id'].split('-')[1])
      self.now += 20
      self.claims[n - 1]['t_release'] = self.claims[n - 1]['t_release'] or self.now
      self.active.discard(receipt['claim']['run_id'])
      self.releases.append(n)
      return 0, json.dumps(dict(state='LOST')), ''
    raise AssertionError(f'unexpected command {cmd}')

  def make_claim(self, region, name, acc, receipt=True):
    """Jobman commits a claim for the helper; with receipt=False the helper dies before it writes its receipt."""
    n = len(self.claims) + 1
    rec = dict(resource_id=f'{region}-slot:{n}', tpu=f'tpu-{n}', zone=self.zones[min(n, len(self.zones)) - 1],
               accelerator=acc, hosts=self.claim_hosts.get(n, self.hosts), claim=dict(run_id=f'run-{n}', claim_token=f'token-{n}'))
    if receipt:
      (self.an / f'claim-{name}.json').write_text(json.dumps(rec))
    self.claims.append(dict(n=n, name=name, receipt=rec, t_claim=self.now, t_release=None))
    self.active.add(f'run-{n}')
    return rec

  def seconds_held(self):
    return sum((c['t_release'] or self.now) - c['t_claim'] for c in self.claims)

  # -- the slice (rl_driver.run_group)
  def workers(self, n):
    return [f't1v-n-{n:04d}-w-{i}' for i in range(self.hosts)]

  def launches(self, step, n=None):
    return [l for l in self.launched if l[1] == step and (n is None or l[0] == n)]

  def failing(self, step, reads=10 ** 9):
    """None, or {worker index: line} of the S0_FAIL lines of the step's current launch (as its reads-th read shows them)."""
    out = {}
    if len(self.launches(step)) <= self.fail_infra.get(step, 0):
      out[0] = f'S0_FAIL step={step} reason=snapshot_download infra=1 detail=download_of_the_snapshot:_ReadTimeout'
    for table in (self.fail, self.peer_fail):
      if step in table:
        out[table[step][0]] = f'S0_FAIL step={step} reason={table[step][1]}'
    late = self.late_fail.get(step)
    if late and reads >= late[2]:
      out[late[0]] = f'S0_FAIL step={step} reason={late[1]}'
    return out or None

  def run_group(self, cmd, timeout, env=None):   # pylint: disable=unused-argument,too-many-return-statements,too-many-branches
    assert Path(cmd[1]).name == 'remote_s0.sh' and Path(cmd[1]).parent.parent == self.out / 'helpers', \
        f'not the driver\'s own copy of the helper: {cmd[1]}'
    op, cj, args = cmd[2], Path(cmd[3]), cmd[4:]
    assert cj.parent.name == 'claims' and cj.parent.parent == self.out, f'not this run\'s own receipt: {cj}'
    receipt = json.loads(cj.read_text())
    n = int(receipt['tpu'].split('-')[1])
    assert f'run-{n}' in self.active, f'{op} was sent on claim {n}, which Jobman had closed'
    assert self.calls and self.calls[-1][0] in ('jobman', 'remote'), self.calls[-3:]
    assert ((env or {}).get('S0_EXPECT_TPU'), (env or {}).get('S0_EXPECT_ZONE')) == (receipt['tpu'], receipt['zone']), env
    hosts = int((env or {}).get('S0_HOSTS', 0))
    assert hosts == self.hosts, (op, hosts)
    self.remote.append((n, op, tuple(args)))
    self.calls.append(('remote', n, op))
    self.now += 2
    if n in self.notready and self.now - self.claims[n - 1]['t_claim'] >= self.notready[n][0]:
      return 255, '', 'ssh: connect to host port 22: Connection refused'   # a TPU under repair does not answer
    ws = self.workers(n)
    tag = lambda text: '\n'.join(f'@@W {w} {text}' for w in ws)
    if op == 'probe':
      answer = self.probe.get(n, {})
      if answer == 'ssh':
        return 255, '\n'.join(f'@@W {w} CHIPS_IDLE' for w in ws[:-1]), 'ssh: connect to host port 22: timed out'
      return 0, '\n'.join(f'@@W {w} {answer.get(i, "CHIPS_IDLE")}' for i, w in enumerate(ws)), ''
    if op == 'stop':
      self.stops.append((n, tuple(args[1:])))
      if n in self.stop_unconfirmed:
        return 0, '\n'.join(f'@@W {w} {"STILL_RUNNING 2" if i == 1 else "KILLED"}' for i, w in enumerate(ws)), ''
      return 0, tag('KILLED'), ''
    if op.startswith('stage-') and self.stage_fail.get(n) == op:
      return 1, f'S0_STAGE_FAIL {op} on claim {n} (stand-in)', ''
    if op == 'stage-check':                   # the zone's bucket holds the parts uploaded on any earlier claim
      part, _, h, _ = args
      return 0, 'S0_OBJ_HAVE' if (part, h) in self.stage_objs else 'S0_OBJ_MISSING', ''
    if op == 'stage-send':
      return 0, f'S0_SENT {args[0]} {args[2]}', ''
    if op == 'stage-upload':
      part, _, h, _, run, attempt = args
      self.stage_objs.add((part, h))
      self.stage_attempts.append((n, attempt))
      return 0, f'S0_UPLOADED {part} {h}', ''
    if op == 'stage-pull':
      _, ch, _, bh, _, run, attempt = args
      self.stage_attempts.append((n, attempt))
      if not {('code', ch), ('bundle', bh)} <= self.stage_objs:
        return 1, '@@W x S0_STAGE_FAIL pull: the object is not in the bucket', ''
      return 0, f'S0_STAGED {ch} on {hosts} workers', ''
    if op == 'state':
      if len(args) == 4:
        return 0, self.bucket[args[3]], ''
      return 0, f"S0_STATE run={args[1]} objs={','.join(sorted(self.bucket))}", ''
    if op == 'run':
      step, scope, h, attempt = args[:4]
      env_d = dict(kv.split('=', 1) for kv in args[4:])
      self.launched.append((n, step, scope, attempt, env_d))
      self.current[step] = dict(n=n, t0=self.now, attempt=attempt, env=env_d, reads=0)
      return 0, f'started {step} {h} {attempt}' + (f' on {hosts} workers' if scope == 'all' else ''), ''
    if op in ('status', 'lines'):
      step, scope, _, attempt = args
      cur = self.current[step]
      assert (cur['n'], cur['attempt']) == (n, attempt), 'a status or result read for another launch'
      if op == 'status':
        quiet, part, dead = self.silent.get(step), self.partial.get(step), self.dead.get(step)
        if quiet and (quiet == 'all' or n in quiet):
          return 255, '', 'ssh: connect to host port 22: Connection timed out'
        if part and (part == 'all' or n in part):
          return 0, f'running: {hosts - 1} of {hosts} workers answered (0 done)', ''
        if dead and n in dead and self.now - cur['t0'] >= 60:
          return 0, f'DEAD: worker {ws[-1]}: S0_PHASE step={step} phase=work', ''
        if self.now - cur['t0'] < self.durations.get(step, 120):
          return 0, f'running: S0_PHASE step={step} phase=work', ''
        bad = self.failing(step)
        if bad:
          return 0, f'FAIL: worker w: {sorted(bad.items())[0][1]}', ''
        return 0, f'DONE: S0_DONE step={step}', ''
      cur['reads'] += 1
      bad = self.failing(step, cur['reads'])
      out = []
      for i, w in enumerate(ws if scope == 'all' else ws[:1]):
        if bad and i in bad:
          out.append(f'@@W {w} {bad[i]}')
        elif bad and step not in self.peer_fail:
          out.append(f'@@W {w} S0_NONE')
        elif i == 0:
          out.append(f"@@W {w} S0_DONE step={step} n=1 key={cur['env']['S0_STEP_KEY']}")
        else:
          out.append(f'@@W {w} S0_DONE step={step} role=peer')
      return 0, '\n'.join(out), ''
    if op == 'record':                        # only this puts a result into the bucket
      _, _, _, step, key, attempt = args
      assert self.current[step]['attempt'] == attempt
      self.bucket.setdefault(f'{step}-{key}', f'S0_DONE step={step} n=1 key={key}')
      return 0, f'S0_RECORDED step={step} key={key} state=recorded', ''
    raise AssertionError(f'unexpected remote op {op}')

  def ops(self, n, *names):
    """The remote ops sent on claim n's receipt, in order (only `names`, when given)."""
    return [op for c, op, _ in self.remote if c == n and (not names or op in names)]

  def last_op(self):
    """(op, its first argument) of the last remote call, or (None, None)."""
    return (self.remote[-1][1], (self.remote[-1][2] or (None,))[0]) if self.remote else (None, None)


def die(*_args, **_kw):
  """Stands in for a driver process that is killed at this point (a fresh exception each time: one kept instance would
  keep the dead driver's frames, and with them its lock files, alive inside the test process)."""
  raise SystemExit(137)


class DriverCase(unittest.TestCase):   # pylint: disable=too-many-public-methods
  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0test-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    self.rows = self.tmp / 'rows.parquet'
    self.rows.write_bytes(b'not a real parquet; the driver only hashes it')
    self.an = self.tmp / 'analysis'
    self.an.mkdir()
    (self.an / 'claim_slot.py').write_text('raise SystemExit("the tests never run this")\n')
    self.saved = (sys.argv[:], pd.OUT, d.CTX)
    self.addCleanup(self.restore)
    self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))   # the driver installs its own

  def restore(self):
    sys.argv[:], pd.OUT, d.CTX = self.saved

  def world(self, **kw):
    return World(self.an, **kw)

  def keys(self, out, acc='v5p-32', dtype='float32'):
    mt = fake_bundle(out / 'bundle')
    _, _, shas = d.manifest(d.stage_files(self.rows, out / 'bundle'))
    return d.step_keys(shas, mt, f'mt{mt[:12]}', acc, dtype, 0.03, 2048)

  def drive(self, world, out, *args, extra=()):
    """driver.main() in the fake world; returns its exit code (a SystemExit's code, if one ends it)."""
    world.out = out
    gc.collect()   # an earlier driver.main() of this process must have let go of its lock files, as a dead process has

    def bundle(directory, rebuild=False, tree=None):   # pylint: disable=unused-argument
      return fake_bundle(directory)
    no_shell = mock.Mock(side_effect=AssertionError('a real command was issued'))
    with contextlib.ExitStack() as stack:
      for target, new in [('time.time', world.time), ('time.sleep', world.sleep), ('subprocess.Popen', no_shell),
                          ('subprocess.run', no_shell), ('subprocess.call', no_shell), ('os.system', no_shell)]:
        stack.enter_context(mock.patch(target, new))
      for obj, name, new in [(pd, 'AN', self.an), (pd, 'run', world.run), (rl_driver, 'run_group', world.run_group),
                             (d, 'build_bundle', bundle), (d, 'LOCK_DIR', self.tmp / 'locks'), *extra]:
        stack.enter_context(mock.patch.object(obj, name, new))
      stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
      try:
        return d.main([str(out), '--rows', str(self.rows), *args])
      except SystemExit as e:
        return e.code

  def results(self, out):
    path = out / 'result.txt'
    return path.read_text().splitlines() if path.exists() else []

  def state(self, out):
    return json.loads((out / 'state.json').read_text())

  def log(self, out):
    return (out / 'driver.log').read_text()

  def assert_metered(self, out, world, chips=16):
    """state.json's chip-hours are the chips times the time the claims were held (within the fake calls' few seconds)."""
    state = self.state(out)
    self.assertIsNone(state['open'])
    self.assertAlmostEqual(state['chip_hours'], chips * world.seconds_held() / 3600, delta=chips * 6 * len(world.claims) / 3600)
    return state

  UNCAPPED = ('--cap', 'inf', '--max-wait-h', 'inf')

  # ---- refusals and the dry run -------------------------------------------------------------------------------------
  def test_refuses_to_run_without_cap(self):
    out = self.tmp / 'out'
    err = io.StringIO()
    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
      d.main([str(out), '--rows', str(self.rows)])
    self.assertEqual(e.exception.code, 2)
    self.assertIn('--cap', err.getvalue())
    for bad in (['--cap', '0'], ['--cap', '-5'], ['--cap', 'nan'], ['--cap', '80', '--region', 'us-central1'],
                ['--cap', '80', '--logit-max-len', '100'], ['--cap', '80', '--steps', 'train']):
      with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
        d.main([str(out), '--rows', str(self.rows), *bad])   # us-central1 has no approved v5p-32 zone
    self.assertFalse(out.exists())

  def test_dry_run_issues_no_command_and_touches_nothing(self):
    out = self.tmp / 'out'
    boom = mock.Mock(side_effect=AssertionError('a command was issued in --dry-run'))
    before = sorted(p.name for p in self.tmp.iterdir())
    buf = io.StringIO()
    with mock.patch('subprocess.Popen', boom), mock.patch('subprocess.run', boom), mock.patch('subprocess.call', boom), \
         mock.patch('os.system', boom), mock.patch.object(rl_driver, 'run_group', boom), mock.patch.object(pd, 'run', boom), \
         mock.patch.object(d, 'build_bundle', boom), mock.patch.object(d, 'build_stage', boom), \
         mock.patch.object(d, 'LOCK_DIR', self.tmp / 'locks'), contextlib.redirect_stdout(buf):
      rc = d.main([str(out), '--rows', str(self.rows), '--cap', '80', '--dry-run', '--steps', 'setup,base,logits'])
    self.assertEqual(rc, 0)
    boom.assert_not_called()
    self.assertFalse(out.exists())
    self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), before)   # no lock directory either
    text = buf.getvalue()
    self.assertIn('steps: setup, base, data, logits (added as prerequisites: data)', text)
    self.assertIn('v5p-32 (4 workers, 16 chips) in us-east5, bucket rebecca_east5, zones us-east5-a', text)
    for needle in ("claim_slot.py claim us-east5 'vero-s0-us-east5-v5p-32-<UTC time>-<pid>-<random>' v5p-32", 'jobman_check.py',
                   'remote_s0.sh probe', 'remote_s0.sh stage', 'remote_s0.sh state', 'remote_s0.sh stop', 'S0_BUCKET=rebecca_east5',
                   'S0_HOSTS=4', 'S0_CHIPS=16', 'S0_STEP_LIMIT_S=10800', 'S0_LOGIT_MAX_LEN=2048', 'claim_slot.py release',
                   'build_bundle.sh'):
      self.assertIn(needle, text)
    for step in ('setup', 'base', 'data', 'logits'):
      self.assertRegex(text, rf"remote_s0\.sh run '[^']+' {step} (all|w0) ")
    self.assertNotRegex(text, r"remote_s0\.sh run '[^']+' sft ")
    self.assertRegex(text, r"remote_s0\.sh record '[^']+' '[^']+' s0-us-east5-v5p-32 rebecca_east5 logits ")
    self.assertNotRegex(text, r"remote_s0\.sh record .* rebecca_east5 (setup|base|data) ")   # never recorded
    self.assertNotIn('remote.sh ', text.replace('remote_s0.sh', ''))                          # tpu-parity's helper is not used

  def test_dry_run_of_the_central1_launch(self):
    def plan(*args):
      buf = io.StringIO()
      with contextlib.redirect_stdout(buf), mock.patch.object(d, 'LOCK_DIR', self.tmp / 'locks'):
        rc = d.main([str(self.tmp / 'c1'), '--rows', str(self.rows), '--cap', 'inf', '--max-wait-h', 'inf', '--dry-run', *args])
      self.assertEqual(rc, 0)
      return buf.getvalue()
    text = plan('--acc', 'v6e-64', '--region', 'us-central1')                  # the us-central1 run: a v6e-64
    self.assertIn('run s0-us-central1-v6e-64: v6e-64 (16 workers, 64 chips) in us-central1, bucket rebecca_central1, '
                  'zones us-central1-b', text)
    for needle in ('on worker 0\'s CPU, weight dtype float32', 'S0_HOSTS=16', 'S0_CHIPS=64', 'S0_ACC=v6e-64',
                   'S0_LOGIT_WEIGHT_DTYPE=float32', 'S0_LOGIT_DEVICE=cpu', 'no cap',
                   'chip-hours = 64 x hours claimed', "claim_slot.py claim us-central1 'vero-s0-us-central1-v6e-64-<UTC time>-<pid>-<random>' v6e-64",
                   'remote_s0.sh probe', 'waits for capacity up to inf h'):
      self.assertIn(needle, text)
    self.assertRegex(text, r"S0_HOSTS=16 bash \S+remote_s0\.sh probe '[^']+' 4\n")   # 4 chips on each of the 16 workers
    self.assertNotIn('rebecca_east5', text)
    self.assertNotIn('us-east5', text)
    text = plan('--acc', 'v6e-32', '--region', 'us-central1')                  # still supported: 8 workers, 32 chips
    self.assertIn('run s0-us-central1-v6e-32: v6e-32 (8 workers, 32 chips) in us-central1, bucket rebecca_central1, '
                  'zones us-central1-b', text)
    for needle in ('on worker 0\'s CPU, weight dtype float32', 'S0_HOSTS=8', 'S0_LOGIT_WEIGHT_DTYPE=float32',
                   'S0_LOGIT_DEVICE=cpu', 'no cap'):
      self.assertIn(needle, text)
    self.assertNotIn('rebecca_east5', text)

  def test_the_readme_launch_commands_are_the_first_launch_and_the_full_run(self):
    """README.md shows the first launch (--steps setup,base,data,logits) and the full command for each run, and the
    driver accepts every one of them as written."""
    text = (HERE / 'README.md').read_text().replace('\\\n', ' ')
    cmds = [shlex.split(l.split('>')[0]) for l in text.splitlines() if l.startswith('nohup python3 $S0/stage0/driver.py ')]
    found = {}
    for cmd in cmds:
      args = cmd[cmd.index('$S0/stage0/driver.py') + 1:]
      run = Path(args[0]).name
      buf = io.StringIO()
      with contextlib.redirect_stdout(buf), mock.patch.object(d, 'LOCK_DIR', self.tmp / 'locks'):
        rc = d.main([str(self.tmp / run), *args[1:], '--rows', str(self.rows), '--dry-run'])
      self.assertEqual(rc, 0, cmd)
      self.assertIn(f'run {run}: ', buf.getvalue())
      self.assertEqual(args[args.index('--cap') + 1:args.index('--cap') + 2] + args[args.index('--max-wait-h') + 1:][:1],
                       ['inf', 'inf'], cmd)                          # the runs are uncapped
      steps = re.search(r'^steps: (.*?)(?: \(added|$)', buf.getvalue(), re.M).group(1)
      found.setdefault(run, []).append(('--steps' in args and args[args.index('--steps') + 1], steps))
    self.assertEqual(found, {r: [('setup,base,data,logits', 'setup, base, data, logits'), (False, ', '.join(d.STEPS))]
                             for r in ('s0-us-east5-v5p-32', 's0-us-central1-v6e-64')})

  # ---- chip-hours -------------------------------------------------------------------------------------------------
  def test_chip_hours_count_16_chips_and_the_cap_holds_across_attempts(self):
    out = self.tmp / 'out'
    world = self.world(durations={'base': 10 ** 9}, preempt={1: 3600, 2: 3600})   # base never ends; two preemptions
    rc = self.drive(world, out, '--cap', '60', '--steps', 'base')
    self.assertEqual(rc, 4)                                                   # stopped at the cap
    state = self.assert_metered(out, world)
    self.assertEqual((state['claims'], len(world.claims)), (3, 3))
    self.assertTrue(world.open_chips and set(world.open_chips) == {16})        # metered as 16 chips while claimed
    self.assertLessEqual(state['chip_hours'], 60)
    # the third attempt stopped itself with room for a worst-case release
    self.assertLess(world.claims[2]['t_release'] - world.claims[2]['t_claim'], 3600)
    self.assertGreater(60 - state['chip_hours'], 16 * 1600 / 3600)
    lines = self.results(out)
    self.assertEqual([d.parse_result(l)['step'] for l in lines], ['setup', 'setup', 'setup', 'base'])
    last = d.parse_result(lines[-1])
    self.assertEqual((last['status'], last['reason'], last['by']), ('FAIL', 'chip_hour_cap', 'driver'))
    self.assertEqual(world.ops(3, 'stop'), ['stop'])                           # the run's work stopped before the release
    self.assertEqual(world.ops(1, 'stop') + world.ops(2, 'stop'), [])          # a gone slice is sent nothing
    # a rerun does not claim again: too little is left for another claim
    again = self.world(durations={'base': 10 ** 9})
    self.assertEqual(self.drive(again, out, '--cap', '60', '--steps', 'base'), 4)
    self.assertEqual(again.claims, [])
    self.assertGreater(d.claim_gate_chip_hours(16), 60 - state['chip_hours'])
    self.assertEqual(d.claim_gate_chip_hours(32), 2 * d.claim_gate_chip_hours(16))

  def test_v6e32_central1_counts_32_chips_8_workers_and_its_own_bucket(self):
    out = self.tmp / 'c1'
    world = self.world(hosts=8, acc='v6e-32', zones=('us-central1-b',))
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'logits', '--acc', 'v6e-32', '--region', 'us-central1')
    self.assertEqual(rc, 0)
    self.assert_metered(out, world, chips=32)
    self.assertEqual(set(world.open_chips), {32})
    self.assertTrue(world.claims[0]['name'].startswith('vero-s0-us-central1-v6e-32-'))
    self.assertEqual([s for _, s, _, _, _ in world.launched], ['setup', 'base', 'data', 'logits'])
    for _, _, _, _, env in world.launched:
      self.assertEqual((env['S0_RUN'], env['S0_BUCKET'], env['S0_ACC'], env['S0_HOSTS'], env['S0_CHIPS']),
                       ('s0-us-central1-v6e-32', 'rebecca_central1', 'v6e-32', '8', '32'))
    env = world.launches('logits')[0][4]
    self.assertEqual((env['S0_LOGIT_WEIGHT_DTYPE'], env['S0_LOGIT_DEVICE'], env['S0_KL_GATE'], env['S0_LOGIT_MAX_LEN']),
                     ('float32', 'cpu', '0.03', '2048'))
    self.assertIn('workers=8', self.results(out)[0])
    self.assertEqual(json.loads((out / 'run.json').read_text())['bucket'], 'rebecca_central1')
    self.assertNotIn('rebecca_east5', json.dumps(world.remote))
    self.assertIn(('probe', ('4',)), [(op, a) for _, op, a in world.remote])   # 32 chips over 8 workers
    # the same OUT_DIR cannot be reused for the other run
    self.assertEqual(self.drive(self.world(), out, '--cap', '80'), 2)

  def test_v6e64_counts_64_chips_and_16_workers(self):
    out = self.tmp / 'c64'
    world = self.world(hosts=16, acc='v6e-64', zones=('us-central1-a', 'us-central1-b'))
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'logits', '--acc', 'v6e-64', '--region', 'us-central1')
    self.assertEqual(rc, 0)
    # the first claim came back in us-central1-a, which is not approved for this slice type: released untouched
    self.assertEqual((world.ops(1), world.releases), ([], [1, 2]))
    self.assert_metered(out, world, chips=64)
    self.assertEqual(set(world.open_chips), {64})                              # chip-hours = 64 x hours claimed
    self.assertTrue(world.claims[1]['name'].startswith('vero-s0-us-central1-v6e-64-'))
    self.assertEqual([s for _, s, _, _, _ in world.launched], ['setup', 'base', 'data', 'logits'])
    for _, _, _, _, env in world.launched:
      self.assertEqual((env['S0_RUN'], env['S0_BUCKET'], env['S0_ACC'], env['S0_HOSTS'], env['S0_CHIPS']),
                       ('s0-us-central1-v6e-64', 'rebecca_central1', 'v6e-64', '16', '64'))
    self.assertEqual({k: world.launches('logits')[0][4][k] for k in ('S0_LOGIT_WEIGHT_DTYPE', 'S0_LOGIT_DEVICE')},
                     {'S0_LOGIT_WEIGHT_DTYPE': 'float32', 'S0_LOGIT_DEVICE': 'cpu'})   # as on v6e-32
    self.assertEqual([l.split()[-1] for l in self.results(out)[:3]], ['workers=16'] * 3)    # all 16 workers folded
    self.assertIn(('probe', ('4',)), [(op, a) for _, op, a in world.remote])   # 64 chips over 16 workers
    self.assertEqual(d.claim_gate_chip_hours(64), 4 * d.claim_gate_chip_hours(16))
    # one worker of the sixteen failing is the step's failure
    out2 = self.tmp / 'c64b'
    bad = self.world(hosts=16, acc='v6e-64', zones=('us-central1-b',), peer_fail={'data': (13, 'data_marker')})
    self.assertEqual(self.drive(bad, out2, *self.UNCAPPED, '--steps', 'logits', '--acc', 'v6e-64', '--region', 'us-central1'), 1)
    self.assertEqual(self.results(out2)[-1], 'S0_FAIL step=data reason=data_marker worker=t1v-n-0001-w-13')
    # in us-east5 the same slice type is placed in us-east5-b; the three default run names differ
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), mock.patch.object(d, 'LOCK_DIR', self.tmp / 'locks'):
      self.assertEqual(d.main([str(self.tmp / 'e64'), '--rows', str(self.rows), '--cap', 'inf', '--dry-run', '--acc', 'v6e-64']), 0)
    self.assertIn('run s0-us-east5-v6e-64: v6e-64 (16 workers, 64 chips) in us-east5, bucket rebecca_east5, zones us-east5-b',
                  buf.getvalue())
    self.assertEqual(len({d.default_run(r, a) for r, a in d.ZONES}), len(d.ZONES))

  def test_two_runs_cannot_share_a_run_name_and_claims_never_share_a_name(self):
    out = self.tmp / 'east'
    (self.tmp / 'locks').mkdir()
    with open(self.tmp / 'locks' / 'gate.lock', 'w') as held:               # another driver is running the run "gate"
      fcntl.flock(held, fcntl.LOCK_EX)
      world = self.world()
      self.assertEqual(self.drive(world, out, '--cap', '80', '--run', 'gate'), 2)
      self.assertEqual((world.claims, out.exists()), ([], False))
    self.assertEqual(self.drive(self.world(), out, '--cap', '80', '--run', 'gate', '--steps', 'setup'), 0)
    with mock.patch('time.strftime', lambda *a: '20261206T000000Z'):          # the same second, the same region and slice
      names = {d.claim_name('us-east5', 'v5p-32') for _ in range(50)}
    self.assertEqual(len(names), 50)
    self.assertTrue(all(n.startswith(f'vero-s0-us-east5-v5p-32-20261206T000000Z-{os.getpid()}-') for n in names))
    self.assertNotEqual(d.new_attempt(), d.new_attempt())

  # ---- placement and the idle probe ----------------------------------------------------------------------------------
  def test_a_claim_in_another_zone_or_shape_is_released_untouched_and_the_driver_keeps_waiting(self):
    out = self.tmp / 'out'
    world = self.world(zones=('us-east5-b', 'us-east5-a', 'us-east5-a'), claim_hosts={2: 3})
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'setup')
    self.assertEqual(rc, 0)
    self.assertEqual(len(world.claims), 3)
    self.assertEqual(world.ops(1) + world.ops(2), [])                # wrong zone, then a slice with 3 workers: nothing sent
    self.assertEqual(world.releases, [1, 2, 3])
    self.assertEqual(world.ops(3)[:9], ['probe', 'stage-check', 'stage-send', 'stage-upload', 'stage-check', 'stage-send',
                                        'stage-upload', 'stage-pull', 'state'])
    self.assertGreaterEqual(world.claims[1]['t_claim'] - world.claims[0]['t_release'], d.UNFIT_SLEEP_S)
    self.assert_metered(out, world)
    self.assertIn('cannot be used', self.log(out))

  def test_a_slice_that_is_not_idle_is_released_without_asking_its_workers(self):
    for i, probe in enumerate([{2: 'CHIPS_BUSY holders=1'}, {0: 'PROBE_ERROR scan_incomplete unreadable=3'}, 'ssh',
                               {3: 'CHIPS_BUSY setup_or_job_processes=2'}]):
      out = self.tmp / f'out{i}'
      world = self.world(probe={1: probe})                           # the first slice; the second is idle
      rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'setup')
      self.assertEqual(rc, 0, probe)
      self.assertEqual(world.ops(1), ['probe'])                      # no staging, no launch, and no stop was asked for
      self.assertEqual(world.releases, [1, 2])
      self.assertEqual(self.state(out)['claims'], 2)
      self.assertGreaterEqual(world.claims[1]['t_claim'] - world.claims[0]['t_release'], d.INFRA_BACKOFF_S)
    out = self.tmp / 'never'
    world = self.world(probe={n: {1: 'CHIPS_BUSY holders=4'} for n in range(1, 9)})   # every slice is in use
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'setup')
    self.assertEqual(rc, 1)
    self.assertEqual(len(world.claims), 1 + d.MAX_INFRA_RETRIES)     # bounded with both limits at inf
    self.assertEqual(world.releases, [1, 2, 3, 4])
    self.assertEqual([op for _, op, _ in world.remote], ['probe'] * 4)
    last = d.parse_result(self.results(out)[-1])
    self.assertEqual((last['reason'], last['by']), ('infrastructure_retries_exhausted', 'driver'))
    self.assertIsNone(self.state(out)['open'])

  # ---- the claim's life -------------------------------------------------------------------------------------------------
  def test_receipts_are_private_and_the_release_uses_the_kept_copy(self):
    out = self.tmp / 'out'
    (out / 'claims').mkdir(parents=True)
    old = out / 'claims' / 'vero-s0-from-an-earlier-driver.json'   # a copy an earlier version kept with default permissions
    old.write_text('{}')
    old.chmod(0o664)
    (out / 'claims').chmod(0o775)
    world = self.world()
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0)
    name = world.claims[0]['name']
    kept = out / 'claims' / f'{name}.json'
    self.assertEqual(json.loads(kept.read_text()), world.claims[0]['receipt'])
    self.assertEqual(world.releases, [1])
    # a receipt holds the release token: both files are the owner's only, and nothing of it is in the log or the state
    self.assertEqual((stat.S_IMODE(kept.stat().st_mode), stat.S_IMODE(kept.parent.stat().st_mode)), (0o600, 0o700))
    self.assertEqual(stat.S_IMODE((self.an / f'claim-{name}.json').stat().st_mode), 0o600)
    self.assertEqual(stat.S_IMODE(old.stat().st_mode), 0o600)
    for text in (self.log(out), (out / 'state.json').read_text(), (out / 'launch.json').read_text(), '\n'.join(self.results(out))):
      self.assertNotIn('token-1', text)
      self.assertNotIn('run-1', text)
    # the helper's receipt file replaced after the claim (another driver's, say): the release does not use it. The kept
    # copy is put in its place right before the helper is called, so this run's own claim is the one released
    out2 = self.tmp / 'out2'
    world2 = self.world()
    orig = world2.run_group

    def tamper(cmd, timeout, env=None):
      if cmd[2] == 'stage-pull':
        f = self.an / f"claim-{world2.claims[0]['name']}.json"
        f.write_text(json.dumps(dict(json.loads(f.read_text()), claim=dict(run_id='run-99', claim_token='someone-elses'))))
      return orig(cmd, timeout, env)
    world2.run_group = tamper
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'setup'), 0)
    self.assertEqual(world2.releases, [1])
    self.assertIsNone(self.state(out2)['open'])
    # the file changed while the helper ran: whether this claim was released is not known, so the claim stays open
    out3 = self.tmp / 'out3'
    world3 = self.world()
    release = world3.run

    def swap_during_release(cmd, timeout):
      if cmd[2:3] == ['release']:
        (self.an / f'claim-{cmd[3]}.json').write_text(json.dumps(dict(world3.claims[0]['receipt'], hosts=99)))
        return 0, json.dumps(dict(state='LOST')), ''
      return release(cmd, timeout)
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'setup', extra=[(pd, 'run', swap_during_release)]), 6)
    self.assertEqual(self.state(out3)['open']['name'], world3.claims[0]['name'])
    self.assertIn('changed while the release ran', self.log(out3))

  def test_a_changed_kept_receipt_stops_everything_on_that_claim(self):
    """The kept receipt is checked against what state.json recorded at claim time (sha256, TPU, zone, workers) before
    every call: a copy that names another TPU is never used, whatever Jobman says about its ids."""
    out = self.tmp / 'out'
    world = self.world()
    orig = world.run_group

    def retarget(cmd, timeout, env=None):
      answer = orig(cmd, timeout, env)
      if cmd[2] == 'stage-send':   # after the first copy: the kept copy now names another TPU, with the same Jobman ids
        f = Path(cmd[3])
        f.chmod(0o600)
        f.write_text(json.dumps(dict(json.loads(f.read_text()), tpu='tpu-77')))
      return answer
    world.run_group = retarget
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'base'), 6)
    self.assertEqual(world.ops(1), ['probe', 'stage-check', 'stage-send'])   # nothing after the change: no upload, no launch
    self.assertEqual((world.releases, self.state(out)['open']['phase']), ([], 'claimed'))   # and no release on it
    self.assertIn('is not the one recorded at claim time', self.log(out))
    # the same when state.json's record and the copy disagree about the TPU although the sha256 was kept in step
    out2 = self.tmp / 'out2'
    world2 = self.world()
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'base', extra=[(d, 'finish', die)]), 137)
    state = self.state(out2)
    state['open']['tpu'] = 'tpu-77'
    (out2 / 'state.json').write_text(json.dumps(state))
    sent = len(world2.remote)
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'base'), 6)
    self.assertEqual((len(world2.remote), world2.releases), (sent, []))

  def test_ownership_is_asked_before_every_operation_on_the_slice(self):
    out = self.tmp / 'out'
    world = self.world(fail_infra={'base': 1})                       # one rerun in place, so an in-place stop too
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'logits'), 0)
    seen = set()
    for i, call in enumerate(world.calls):
      if call[0] != 'remote':
        continue
      op = call[2]
      seen.add(op)
      self.assertEqual(world.calls[i - 1], ('jobman', 1), f'{op} (call {i}) was sent without asking Jobman right before')
    self.assertEqual(seen, {'probe', 'stage-check', 'stage-send', 'stage-upload', 'stage-pull', 'state', 'run', 'status', 'lines',
                            'record', 'stop'})
    # the same in the final cleanup of a claim whose stop is not confirmed at once (three stops, each after a TPU lookup)
    out3 = self.tmp / 'out3'
    world3 = self.world(stop_unconfirmed={1})
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'setup'), 6)
    stops = [i for i, c in enumerate(world3.calls) if c[0] == 'remote' and c[2] == 'stop']
    self.assertEqual(len(stops), 3)
    self.assertTrue(all(world3.calls[i - 1] == ('jobman', 1) and world3.calls[i - 2] == ('tpu', 1) for i in stops), world3.calls[-12:])
    self.assertEqual(self.state(out)['open'], None)
    # the last time Jobman listed the claim as open is kept while it runs (a recovered claim is metered up to it)
    out2 = self.tmp / 'out2'
    world2 = self.world(durations={'base': 10 ** 9})
    self.assertEqual(self.drive(world2, out2, '--cap', '80', '--steps', 'base', '--step-max-h', 'base=0.5',
                                extra=[(d, 'finish', die)]), 137)
    o = self.state(out2)['open']
    self.assertAlmostEqual(o['seen'], world2.now, delta=400)
    self.assertEqual(len(o['attempts']), 3)                          # the staging call's, setup's launch and base's
    world2.active.discard('run-1')                                   # Jobman closed it some time after that
    world2.now += 6 * 3600                                           # and the next driver starts six hours later
    world2.durations = {}
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'base'), 0)
    first = (o['seen'] - o['t0']) / 3600 * 16
    self.assertIn('Metered until Jobman last listed it as open', self.log(out2))
    self.assertLess(self.state(out2)['chip_hours'], first + 16 * 1.0)   # not the six hours nobody held it

  def test_a_claim_closed_at_any_point_gets_nothing_more(self):
    """Jobman closes the claim (an operator, a reassignment) right before a given operation: that operation and
    everything after it is never sent, nothing is released on the old token, and the run goes on with a new claim."""
    cases = {
        'staging': lambda w: w.last_op()[0] == 'probe',
        'an upload': lambda w: w.last_op() == ('stage-send', 'bundle'),        # between two staging sub-operations
        'a part\'s bucket check': lambda w: w.last_op() == ('stage-upload', 'bundle'),
        'the pull': lambda w: w.last_op() == ('stage-upload', 'code'),
        'a launch': lambda w: w.last_op() == ('lines', 'setup'),
        'a status poll': lambda w: w.last_op() == ('status', 'base'),
        'a record': lambda w: w.last_op() == ('lines', 'logits'),
        'an in-place stop': lambda w: (w.last_op() == ('lines', 'data') and len(w.launches('data')) == 1
                                       and len([c for c in w.remote if c[1] == 'lines' and c[2][0] == 'data']) == 1 + d.SETTLE_READS),
    }
    for i, (what, when) in enumerate(cases.items()):
      out = self.tmp / f'out{i}'
      closed = []

      def close_when(w, when=when, closed=closed):
        if w.claims and len(w.claims) == 1 and when(w):
          closed.append(len(w.remote))
        return bool(closed) and len(w.claims) == 1
      world = self.world(close_when=close_when, fail_infra={'data': 1})
      rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'logits')
      self.assertEqual(rc, 0, what)
      self.assertTrue(closed, what)
      on_first = [c for c in world.remote if c[0] == 1]
      self.assertEqual(len(on_first), closed[0], f'{what}: something was sent on the closed claim')
      self.assertEqual(world.releases, [2], what)
      self.assertIn('no longer lists this claim as open', self.log(out))
      self.assertEqual(self.state(out)['claims'], 2)
      if what == 'a record':
        self.assertEqual([c for c, op, _ in world.remote if op == 'record'], [2])
      if what == 'an in-place stop':
        self.assertEqual([c for c, _ in world.stops], [2])           # only the second claim was ever sent a stop

  def test_jobman_without_an_answer_neither_strands_a_claim_nor_loops(self):
    # 1. no answer before the first operation: asked three times, nothing sent, the untouched claim released, counted
    out = self.tmp / 'out'
    world = self.world(mute_when=lambda w: len(w.claims) == 1)
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0)
    self.assertEqual((world.ops(1), world.releases), ([], [1, 2]))
    self.assertEqual(world.calls[:d.JOBMAN_TRIES], [('jobman', 1)] * d.JOBMAN_TRIES)
    self.assertIn('infrastructure failure 1 of 3', self.log(out))
    # 2. never an answer: every claim ends that way, the retries run out, nothing is left claimed
    out2 = self.tmp / 'out2'
    world2 = self.world(jobman_down=True)
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'setup'), 1)
    self.assertEqual((len(world2.claims), world2.remote, world2.releases), (1 + d.MAX_INFRA_RETRIES, [], [1, 2, 3, 4]))
    self.assertIsNone(self.state(out2)['open'])
    self.assertEqual(d.parse_result(self.results(out2)[-1])['reason'], 'infrastructure_retries_exhausted')
    # 3. a few status polls without an answer: nothing is sent in those rounds, and the step goes on to its end
    out3 = self.tmp / 'out3'
    quiet = []

    def a_while(w):
      if w.last_op() == ('status', 'base') and len(quiet) < 5:
        quiet.append(len(w.remote))
      return bool(quiet) and len(quiet) < 5 and w.last_op() == ('status', 'base')
    world3 = self.world(durations={'base': 900}, mute_when=a_while)
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'base'), 0)
    self.assertEqual(len(set(quiet)), 1)                             # the remote calls stood still while Jobman was silent
    self.assertEqual((len(world3.claims), world3.releases), (1, [1]))
    # 4. no answer for good while a step runs: the claim is given up as an infrastructure failure; at its end the
    #    question is asked a bounded number of times, then the claim is left open (it cannot be stopped without
    #    knowing it is still this run's, nor released without a confirmed stop), and the next start ends it
    out4 = self.tmp / 'out4'
    world4 = self.world(durations={'base': 10 ** 9}, mute_when=lambda w: w.last_op() == ('status', 'base'))
    self.assertEqual(self.drive(world4, out4, *self.UNCAPPED, '--steps', 'base', '--step-max-h', 'base=inf'), 6)
    asked = sum(1 for c in world4.calls if c[0] == 'jobman')
    self.assertLess(asked, 20 + d.JOBMAN_SILENT_POLLS + d.JOBMAN_END_TRIES)   # bounded, with every limit at inf
    self.assertEqual((world4.ops(1, 'stop'), world4.releases, self.state(out4)['open']['phase']), ([], [], 'started'))
    self.assertIn('Start again when Jobman answers', self.log(out4))
    world4.mute_when, world4.durations = None, {}
    self.assertEqual(self.drive(world4, out4, *self.UNCAPPED, '--steps', 'base'), 0)
    self.assertEqual((world4.ops(1, 'stop'), world4.releases), (['stop'], [1, 2]))

  def test_a_finished_run_is_not_released_after_an_unconfirmed_stop(self):
    out = self.tmp / 'out'
    world = self.world(stop_unconfirmed={1})
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'logits')
    self.assertEqual(rc, 6)                                          # every step finished, and the claim stays open
    self.assertEqual([d.parse_result(l)['status'] for l in self.results(out)], ['DONE'] * 4)
    self.assertEqual((world.releases, world.ops(1, 'stop'), self.state(out)['open']['phase']), ([], ['stop'] * 3, 'started'))
    self.assertIn('left claimed', self.log(out))
    # every stop names the staging call and all four launches of the claim, so that none of them can start late on any
    # worker
    staging = sorted({a for _, a in world.stage_attempts})
    self.assertEqual(len(staging), 1)
    attempts = tuple(staging + [a for _, _, _, a, _ in world.launched])
    self.assertEqual(len(set(attempts)), 5)
    self.assertEqual(world.stops, [(1, attempts)] * 3)
    self.assertEqual(self.state(out)['open']['attempts'], list(attempts))
    # the next start (another process: it knows those launches from state.json) confirms the stop and releases
    world.stop_unconfirmed = ()
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'logits'), 0)
    self.assertEqual(world.stops[3], (1, attempts))
    self.assertEqual(world.releases, [1, 2])
    self.assertEqual([s for n, s, _, _, _ in world.launched if n == 2], ['setup', 'base', 'data'])   # logits was recorded
    # a rerun in place stops the failed launch by its own id; the new launch has another
    out2 = self.tmp / 'out2'
    again = self.world(fail_infra={'base': 1})
    self.assertEqual(self.drive(again, out2, *self.UNCAPPED, '--steps', 'base'), 0)
    base = [a for _, s, _, a, _ in again.launched if s == 'base']
    self.assertEqual(again.stops[0], (1, (base[0],)))
    self.assertEqual(len(again.stops[-1][1]), 4)                     # the final stop: staging, setup's launch, both of base's

  def test_staging_that_starts_nothing_is_released_like_an_untouched_claim(self):
    """The bucket checks and the copies to worker 0 start nothing on the slice: a staging that fails there leaves the
    claim 'claimed' and it is released without a stop. From the first upload or the pull on (worker processes that can
    outlive the call, in sessions the stop finds), the staging call is recorded and the stop must be confirmed."""
    for op, started in (('stage-check', False), ('stage-send', False), ('stage-upload', True), ('stage-pull', True)):
      out = self.tmp / f'out-{op}'
      world = self.world(stage_fail={1: op})
      self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0, op)
      self.assertEqual(world.releases, [1, 2], op)
      self.assertEqual(world.ops(1, 'run'), [], op)                  # nothing was launched on the first slice
      if started:   # the stop names the three staging calls (one per try) and no launch; then the claim is released
        self.assertEqual((world.stops[0][0], len(world.stops[0][1])), (1, 3), op)
        self.assertEqual(self.state(out)['open'], None)
      else:
        self.assertEqual([c for c, _ in world.stops], [2], op)       # no stop asked of the first slice's workers
    # a code change re-sends only the code part: the bundle part is already in the zone's bucket
    out = self.tmp / 'again'
    world = self.world()
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0)
    sends = lambda w, n: [a[0] for c, op, a in w.remote if c == n and op == 'stage-send']
    self.assertEqual(sends(world, 1), ['bundle', 'code'])
    world.preempt = {}
    world.stage_objs = {o for o in world.stage_objs if o[0] == 'bundle'}   # as if the code part were new
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0)
    self.assertEqual(sends(world, 2), ['code'])

  def test_a_driver_that_dies_while_claiming_is_reconciled_on_restart(self):
    # 1. the helper claimed and wrote its receipt; the driver died before keeping it
    out = self.tmp / 'out'
    world = self.world()
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup', extra=[(d, 'keep_receipt', die)]), 137)
    name = world.claims[0]['name']
    state = self.state(out)
    self.assertEqual((state['open']['name'], state['open']['phase'], state['claims']), (name, 'claiming', 0))
    self.assertEqual((world.remote, world.releases, world.active), ([], [], {'run-1'}))   # an open claim nobody recorded
    self.assertFalse((out / 'claims' / f'{name}.json').exists())
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'setup')
    self.assertEqual(rc, 0)
    self.assertEqual(world.releases, [1, 2])                         # the orphan was found, metered and released first
    self.assertEqual(world.ops(1), [])                               # nothing was started on it, so nothing was sent to it
    self.assertTrue((out / 'claims' / f'{name}.json').exists())
    self.assertEqual(self.state(out)['claims'], 2)
    self.assert_metered(out, world)
    self.assertIn(('jobman_check.py', 'claim', str(out / 'claims' / f'{name}.json')), world.helper_calls)
    # 2. the driver died after keeping the receipt and before recording the claim in state.json
    out2 = self.tmp / 'out2'
    world2 = self.world()
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'setup', extra=[(d.State, 'claimed', die)]), 137)
    name2 = world2.claims[0]['name']
    self.assertTrue((out2 / 'claims' / f'{name2}.json').exists())
    self.assertEqual((self.state(out2)['open']['phase'], self.state(out2)['open']['receipt_sha']), ('claiming', None))
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'setup'), 0)
    self.assertEqual((world2.releases, world2.ops(1)), ([1, 2], []))  # recorded now, metered from the claim call, released
    self.assert_metered(out2, world2)
    # 3. the driver died before the helper claimed anything: no receipt, no claim of that name in Jobman: cleared
    out3 = self.tmp / 'out3'
    world3 = self.world()
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'setup', extra=[(d, 'helper_claim', die)]), 137)
    self.assertEqual((self.state(out3)['open']['phase'], world3.claims), ('claiming', []))
    intent = self.state(out3)['open']['name']
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'setup'), 0)
    self.assertEqual(world3.releases, [1])
    self.assertIn(('jobman_check.py', 'named', intent), world3.helper_calls)   # Jobman was asked by the claim's name
    self.assertIn('no claim was made', self.log(out3))
    self.assert_metered(out3, world3)
    # 4. the helper's outcome is not known: the driver stops, and the intent stays for the next start to reconcile
    out4 = self.tmp / 'out4'
    world4 = self.world()
    unknown = lambda cmd, timeout: (3, '', 'claim outcome unknown r1 TimeoutError') if cmd[2:3] == ['claim'] else world4.run(cmd, timeout)
    self.assertEqual(self.drive(world4, out4, *self.UNCAPPED, '--steps', 'setup', extra=[(pd, 'run', unknown)]), 3)
    self.assertEqual(self.state(out4)['open']['phase'], 'claiming')

  def test_a_claim_made_without_a_receipt_is_found_by_its_name(self):
    """The claim helper died after Jobman committed the claim and before it wrote its receipt: the claim is open and
    nobody holds its token. The next driver finds it by the claim name, does not claim a second slice, and says so."""
    out = self.tmp / 'out'
    world = self.world()

    def helper_dies(name, region, acc):
      world.make_claim(region, name, acc, receipt=False)   # Jobman has it; no receipt anywhere
      raise SystemExit(137)
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup', extra=[(d, 'helper_claim', helper_dies)]), 137)
    name = world.claims[0]['name']
    self.assertEqual(self.state(out)['open']['phase'], 'claiming')
    world.named_open = {name}
    world.now += 3600
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 6)
    self.assertEqual((len(world.claims), world.remote, world.releases), (1, [], []))   # no second slice, nothing sent
    self.assertEqual(self.state(out)['open']['phase'], 'orphan')
    self.assertIn('close that claim in Jobman by hand', self.log(out))
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 6)    # as long as it is open
    self.assertEqual(len(world.claims), 1)
    # Jobman cannot be asked: the entry is kept and nothing is claimed either
    world.jobman_down = True
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 3)
    world.jobman_down = False
    # someone closed it: its time is counted, and the run goes on
    world.named_open = set()
    world.claims[0]['t_release'] = world.now
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0)
    self.assertEqual((len(world.claims), world.releases, self.state(out)['claims']), (2, [2], 2))
    self.assert_metered(out, world)
    self.assertGreater(self.state(out)['chip_hours'], 16.0)          # the hour and more the orphan was open
    # an earlier driver's helper is still running when the next driver starts: it is waited for, and the receipt it
    # writes meanwhile is the claim's
    out2 = self.tmp / 'out2'
    world2 = self.world()
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'setup', extra=[(d, 'helper_claim', die)]), 137)
    intent = self.state(out2)['open']['name']
    world2.helper_alive = 3
    world2.on_helper_end = lambda w: w.make_claim('us-east5', intent, 'v5p-32')
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'setup'), 0)
    self.assertEqual((world2.claims[0]['name'], world2.releases, world2.ops(1)), (intent, [1, 2], []))
    self.assertIsNone(self.state(out2)['open'])
    # a helper that never ends: the driver stops with the outcome unknown instead of deciding
    out3 = self.tmp / 'out3'
    world3 = self.world()
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'setup', extra=[(d, 'helper_claim', die)]), 137)
    world3.helper_alive = 10 ** 6
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'setup'), 3)
    self.assertEqual((world3.claims, self.state(out3)['open']['phase']), ([], 'claiming'))

  def test_an_open_claim_is_ended_before_the_inputs_are_checked(self):
    out = self.tmp / 'out'
    world = self.world(durations={'base': 10 ** 9})
    self.assertEqual(self.drive(world, out, '--cap', '80', '--steps', 'base', '--step-max-h', 'base=0.5',
                                extra=[(d, 'finish', die)]), 137)
    self.assertEqual(self.state(out)['open']['phase'], 'started')
    self.rows.unlink()                                               # an input file is gone when the next driver starts
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'base'), 2)
    self.assertEqual((world.ops(1, 'stop'), world.releases), (['stop'], [1]))   # the old claim was stopped and released first
    self.assertIsNone(self.state(out)['open'])
    self.assertEqual(len(world.claims), 1)                           # and nothing new was claimed

  def test_a_running_driver_calls_only_its_own_copies_of_the_helpers(self):
    out = self.tmp / 'out'
    world = self.world()                                             # the fake world refuses any other helper path
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0)
    shas, h = d.helper_set()
    copies = out / 'helpers' / h
    self.assertEqual(sorted(p.name for p in copies.iterdir()), sorted(d.HELPERS))
    self.assertEqual({n: d.sha256_file(copies / n) for n in d.HELPERS}, shas)
    launch = json.loads((out / 'launch.json').read_text())
    self.assertEqual((launch['helpers']['directory'], launch['helpers']['files']), (str(copies), shas))
    # the working tree changes while a driver waits: what the driver calls does not
    tree = self.tmp / 'tree'
    tree.mkdir()
    for n in d.HELPERS:
      shutil.copy(HERE / n, tree / n)
    out2 = self.tmp / 'out2'
    with mock.patch.object(d, 'HERE', tree), mock.patch.object(d, 'CTX', d.Context(out=out2)):
      first = d.copy_helpers(out2)
      d.CTX.helpers = first
      before = d.s0_cmd('stop', 'receipt.json', 'run')
      (tree / 'slice_stop.sh').write_text('#!/usr/bin/env bash\necho KILLED   # an edit made while the driver waits\n')
      (tree / 'remote_s0.sh').write_text('echo edited\n')
      self.assertEqual(d.s0_cmd('stop', 'receipt.json', 'run'), before)
      self.assertEqual(before[1], str(first / 'remote_s0.sh'))
      self.assertEqual({n: d.sha256_file(first / n) for n in d.HELPERS}, shas)   # the copies are what was there at start
      self.assertEqual((first / 'slice_stop.sh').read_bytes(), (HERE / 'slice_stop.sh').read_bytes())
      second = d.copy_helpers(out2)                                  # a driver started after the edit gets its own set
      self.assertNotEqual(second, first)
      self.assertEqual((second / 'remote_s0.sh').read_text(), 'echo edited\n')
      (first / 'jobman_check.py').write_text('tampered\n')           # a copy that lost its content is made again
      self.assertNotEqual(d.sha256_file(first / 'jobman_check.py'), shas['jobman_check.py'])
    with mock.patch.object(d, 'CTX', d.Context(out=out2)):
      self.assertEqual(d.copy_helpers(out2), first)
      self.assertEqual(d.sha256_file(first / 'jobman_check.py'), shas['jobman_check.py'])
    # remote_s0.sh takes the probe and the stop script from beside itself, so the copy sends the copied scripts
    self.assertIn('here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)', (first / 'remote_s0.sh').read_text())
    self.assertRegex((first / 'remote_s0.sh').read_text(), r'base64 -w0 "\$here/\$f"')

  def test_slices_that_do_not_stay_ready_or_answer_in_part_are_counted(self):
    # a TPU that keeps going into REPAIRING is not a preemption: it counts toward the infrastructure limit
    out = self.tmp / 'out'
    world = self.world(durations={'base': 10 ** 9}, notready={n: (400, 'REPAIRING') for n in range(1, 9)})
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'base', '--step-max-h', 'base=inf'), 6)
    # the first such slice never comes back and cannot confirm a stop: the claim is kept, the wait for it was bounded
    self.assertEqual((len(world.claims), world.releases), (1, []))
    self.assertIn('state REPAIRING for 10 polls in a row', self.log(out))
    self.assertIn('infrastructure failure 1 of 3', self.log(out))
    waited = world.now - world.claims[0]['t_claim']
    self.assertLess(waited, 400 + d.NOT_READY_POLLS * 70 + d.NOT_READY_WAIT_S + 3 * 400)
    # one worker of four never answers the status poll: bounded with an infinite step limit, counted, a new claim
    out2 = self.tmp / 'out2'
    world2 = self.world(partial={'base': {1}})
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'base', '--step-max-h', 'base=inf'), 0)
    self.assertEqual(len([c for c in world2.remote if c[:2] == (1, 'status') and c[2][0] == 'base']), d.PARTIAL_POLLS)
    self.assertEqual((world2.ops(1, 'stop'), world2.releases), (['stop'], [1, 2]))
    self.assertIn('infrastructure failure 1 of 3', self.log(out2))
    # a dispatcher that is gone without a result (killed, or the worker restarted) is an infrastructure failure too
    out3 = self.tmp / 'out3'
    world3 = self.world(dead={'base': {1}}, durations={'base': 600})
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'base'), 0)
    self.assertEqual([(n, s) for n, s, _, _, _ in world3.launched], [(1, 'setup'), (1, 'base'), (2, 'setup'), (2, 'base')])
    self.assertIn('a dispatcher is gone without a result', self.log(out3))

  def test_a_real_failure_arriving_after_an_infra_result_wins(self):
    out = self.tmp / 'out'
    # worker 0 reports a failed download at once; worker 2's failure, which no rerun fixes, shows two reads later
    world = self.world(fail_infra={'base': 10 ** 6}, late_fail={'base': (2, 'bundle_mismatch', 3)})
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'base'), 1)
    self.assertEqual(self.results(out)[-1], 'S0_FAIL step=base reason=bundle_mismatch worker=t1v-n-0001-w-2')
    self.assertEqual(len(world.launches('base')), 1)                 # not rerun
    self.assertGreaterEqual(len([c for c in world.remote if c[1] == 'lines' and c[2][0] == 'base']), 3)
    # with no later failure the infra result stands after the extra reads, and the step is rerun in place
    out2 = self.tmp / 'out2'
    plain = self.world(fail_infra={'base': 1})
    self.assertEqual(self.drive(plain, out2, *self.UNCAPPED, '--steps', 'base'), 0)
    first = plain.launches('base')[0][3]
    reads = [c for c in plain.remote if c[1] == 'lines' and c[2][0] == 'base' and c[2][3] == first]
    self.assertEqual(len(reads), 1 + d.SETTLE_READS)

  def test_recovery_sends_nothing_to_a_slice_whose_claim_is_closed_or_reassigned(self):
    out = self.tmp / 'out'
    world = self.world(durations={'base': 10 ** 9})
    # the driver is killed outright while base runs: its claim stays open in state.json, phase started
    self.assertEqual(self.drive(world, out, '--cap', '80', '--steps', 'base', '--step-max-h', 'base=0.5',
                                extra=[(d, 'finish', die)]), 137)
    state = self.state(out)
    self.assertEqual((state['open']['phase'], state['open']['name']), ('started', world.claims[0]['name']))
    sent = len(world.remote)
    # meanwhile an operator closed the claim and Jobman gave the same live TPU to another experiment
    world.active.discard('run-1')
    world.durations = {}
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'base')
    self.assertEqual(rc, 0)
    self.assertEqual([c for c in world.remote[sent:] if c[0] == 1], [])   # not one more command on the old receipt: no stop
    self.assertEqual(world.releases, [2])                            # and no release with the old token either
    self.assertIn('nothing was sent to the slice', self.log(out))
    self.assertEqual(self.state(out)['claims'], 2)
    # Jobman cannot be asked: stop, send nothing, keep the record
    out2 = self.tmp / 'out2'
    world2 = self.world(durations={'base': 10 ** 9})
    self.assertEqual(self.drive(world2, out2, '--cap', '80', '--steps', 'base', '--step-max-h', 'base=0.5',
                                extra=[(d, 'finish', die)]), 137)
    sent = len(world2.remote)
    world2.jobman_down = True
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'base'), 6)
    self.assertEqual((len(world2.remote), world2.releases), (sent, []))
    self.assertEqual(self.state(out2)['open']['phase'], 'started')
    # Jobman answers again and the claim is still this run's: its work is stopped (confirmed), then it is released
    world2.jobman_down, world2.durations = False, {}
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'base'), 0)
    self.assertEqual(world2.remote[sent][:2], (1, 'stop'))
    self.assertEqual(world2.releases, [1, 2])

  def test_a_started_slice_that_does_not_confirm_the_stop_stays_claimed(self):
    out = self.tmp / 'out'
    world = self.world(fail={'base': (0, 'convert')}, stop_unconfirmed={1})
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'base')
    self.assertEqual(rc, 6)                                          # the failed step's processes may still be there
    self.assertEqual((world.releases, world.ops(1, 'stop')), ([], ['stop'] * 3))
    self.assertEqual(self.state(out)['open']['phase'], 'started')
    self.assertEqual(d.parse_result(self.results(out)[-1])['reason'], 'convert')
    world.stop_unconfirmed, world.fail = (), {}
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'base'), 0)
    self.assertEqual(world.releases, [1, 2])
    self.assert_metered(out, world)

  def test_a_claim_closed_under_a_running_driver_gets_nothing_more(self):
    out = self.tmp / 'out'
    world = self.world(revoked={1: 300})                             # Jobman closes claim 1 while its data step runs
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'logits')
    self.assertEqual(rc, 0)
    self.assertEqual(len(world.launches('data', 1)), 1)
    self.assertEqual(world.launches('logits', 1), [])                # the launch after the closing never happened
    self.assertNotIn('stop', world.ops(1))                           # and nothing else was sent on that receipt
    self.assertEqual(len(world.launches('logits', 2)), 1)
    self.assertEqual(world.releases, [2])
    self.assertIn('no longer lists this claim as open', self.log(out))

  def test_sigterm_ends_the_claim_before_the_driver_exits(self):
    term = lambda: signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)      # what the driver does on a SIGTERM
    # 1. while a step runs: the run's work is stopped on the slice (confirmed), the claim released, exit 143
    out = self.tmp / 'out'
    world = self.world(durations={'base': 10 ** 9})
    orig = world.run_group

    def during_base(cmd, timeout, env=None):
      if cmd[2] == 'status' and cmd[4] == 'base':
        term()
      return orig(cmd, timeout, env)
    world.run_group = during_base
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'base'), 143)
    self.assertEqual((world.ops(1, 'stop'), world.releases), (['stop'], [1]))
    self.assert_metered(out, world)
    self.assertEqual([d.parse_result(l)['step'] for l in self.results(out)], ['setup'])   # an interrupted step leaves no line
    # 2. while the claim is being made: the claim call finishes, is recorded, and is released untouched
    out2 = self.tmp / 'out2'
    world2 = self.world()
    claim = world2.run

    def during_claim(cmd, timeout):
      if cmd[2:3] == ['claim']:
        term()
      return claim(cmd, timeout)
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'base', extra=[(pd, 'run', during_claim)]), 143)
    self.assertEqual((len(world2.claims), world2.remote, world2.releases), (1, [], [1]))
    self.assert_metered(out2, world2)
    # 3. while waiting for a free slice: nothing is claimed, nothing is left open
    out3 = self.tmp / 'out3'
    world3 = self.world(no_slot=10 ** 6)

    def sleeping(seconds):
      world3.sleep(seconds)
      if seconds == pd.NO_SLOT_SLEEP_S and world3.now > 1_800_003_000:
        term()
    self.assertEqual(self.drive(world3, out3, *self.UNCAPPED, '--steps', 'base', extra=[(real_time, 'sleep', sleeping)]), 143)
    self.assertEqual((world3.claims, self.state(out3)['open'], self.state(out3)['chip_hours']), ([], None, 0.0))

  def test_waiting_logs_the_helpers_reason_now_and_then(self):
    out = self.tmp / 'out'
    world = self.world(no_slot=30, no_slot_reason='claim refused us-east5-slot:1 Jobman lifecycle is COMPLETED, not ACTIVE: not claiming')
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'setup'), 0)
    waits = [l for l in self.log(out).splitlines() if 'no free v5p-32 in us-east5 yet' in l]
    self.assertEqual(len(waits), 3)                                  # tries 0, 12 and 24: hourly at 5 minutes a try
    self.assertTrue(all('not ACTIVE: not claiming' in l for l in waits))
    self.assertLess(self.assert_metered(out, world)['chip_hours'], 16 * 0.5)   # 2.5 h of waiting cost nothing

  # ---- retries ----------------------------------------------------------------------------------------------------
  def test_retry_after_preemption_reruns_the_per_claim_steps_and_skips_recorded_ones(self):
    out = self.tmp / 'out'
    world = self.world(durations={'sft': 3000}, preempt={1: 2500})   # claim 1: logits done and recorded, sft cut short
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'sft')
    self.assertEqual(rc, 0)
    # claim 2: the steps that leave files on the workers run again, the recorded logits is skipped, sft runs again
    self.assertEqual([(n, s) for n, s, _, _, _ in world.launched],
                     [(1, 'setup'), (1, 'base'), (1, 'data'), (1, 'logits'), (1, 'sft'),
                      (2, 'setup'), (2, 'base'), (2, 'data'), (2, 'sft')])
    k = self.keys(out)
    self.assertEqual(sorted(world.bucket), [f"logits-{k['logits']}", f"sft-{k['sft']}"])
    self.assertEqual((world.ops(1, 'record'), world.ops(2, 'record')), (['record'], ['record']))
    self.assertEqual(world.ops(1, 'stop'), [])                       # a gone slice is sent nothing
    self.assertEqual([(r['status'], r['step']) for r in map(d.parse_result, self.results(out))],
                     [('DONE', s) for s in ('setup', 'base', 'data', 'logits', 'setup', 'base', 'data', 'sft')])
    self.assertEqual(world.releases, [1, 2])
    self.assert_metered(out, world)

  def test_a_new_start_skips_only_what_is_recorded(self):
    out = self.tmp / 'out'
    world = self.world()
    self.assertEqual(self.drive(world, out, *self.UNCAPPED, '--steps', 'logits'), 0)
    self.assertEqual([s for _, s, _, _, _ in world.launched], ['setup', 'base', 'data', 'logits'])
    steps = [(r['status'], r['step']) for r in map(d.parse_result, self.results(out))]
    self.assertEqual(steps, [('DONE', 'setup'), ('DONE', 'base'), ('DONE', 'data'), ('DONE', 'logits')])
    self.assertEqual(world.ops(1, 'stop', 'record'), ['record', 'stop'])   # a best-effort stop after a clean finish
    more = self.world(bucket=world.bucket)
    self.assertEqual(self.drive(more, out, *self.UNCAPPED, '--steps', 'logits'), 0)
    self.assertEqual([s for _, s, _, _, _ in more.launched], ['setup', 'base', 'data'])   # they leave files on the workers
    self.assertEqual(len(self.results(out)), 7)                      # the logits line is not written twice
    self.assertEqual(more.ops(1, 'record'), [])

  def test_a_recorded_step_without_a_local_line_gets_its_stored_line(self):
    out = self.tmp / 'out'
    k = self.keys(out)
    stored = {f"logits-{k['logits']}": f"S0_DONE step=logits kl_dot=0.001 key={k['logits']}",
              f"base-{k['base']}": f"S0_DONE step=base role=converter key={k['base']}",     # never honoured: base runs
              'sft-0123456789ab': 'S0_DONE step=sft loss=1 key=0123456789ab'}             # another key: not reused
    world = self.world(bucket=stored)
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'sft')
    self.assertEqual(rc, 0)
    self.assertEqual([s for _, s, _, _, _ in world.launched], ['setup', 'base', 'data', 'sft'])
    lines = self.results(out)
    self.assertEqual(lines[3], stored[f"logits-{k['logits']}"])
    self.assertEqual(d.parse_result(lines[4])['key'], k['sft'])
    self.assertIn(f"sft-{k['sft']}", world.bucket)

  def test_a_failed_step_is_never_retried_even_uncapped(self):
    """A step that ends in S0_FAIL (a failed gate, out of memory, a code error): one line, the run's work stopped,
    the claim released, exit 1. No second launch and no second claim, with or without a cap."""
    for i, (step, worker, reason, cap) in enumerate([('sft', 2, 'out_of_memory', ['--cap', '80']),
                                                    ('logits', 0, 'kl_gate', list(self.UNCAPPED)),
                                                    ('base', 0, 'convert', list(self.UNCAPPED))]):
      out = self.tmp / f'out{i}'
      world = self.world(fail={step: (worker, reason)})
      rc = self.drive(world, out, *cap, '--steps', step)
      self.assertEqual(rc, 1, step)
      self.assertEqual((len(world.launches(step)), len(world.claims)), (1, 1))
      self.assertEqual(world.launched[-1][1], step)
      last = self.results(out)[-1]
      self.assertEqual(last, f'S0_FAIL step={step} reason={reason} worker=t1v-n-0001-w-{worker}')
      self.assertEqual(sum(l.startswith(f'S0_FAIL step={step}') for l in self.results(out)), 1)
      self.assertEqual(world.ops(1, 'stop', 'record'), ['record', 'stop'] if step == 'sft' else ['stop'])   # sft: after logits
      self.assertEqual(world.releases, [1])
      self.assert_metered(out, world)

  def test_the_logit_gate_stands_before_sft_export_and_serve(self):
    for i, target in enumerate(('sft', 'export', 'serve')):
      w = self.world(fail={'logits': (0, 'kl_gate')})
      self.assertEqual(self.drive(w, self.tmp / f'gate{i}', *self.UNCAPPED, '--steps', target), 1)
      self.assertEqual([s for _, s, _, _, _ in w.launched], ['setup', 'base', 'data', 'logits'])   # nothing past the gate
      self.assertEqual(w.bucket, {})

  def test_a_peer_worker_failing_after_worker_0_succeeded_fails_the_step_and_records_nothing(self):
    out = self.tmp / 'out'
    world = self.world(peer_fail={'sft': (3, 'out_of_memory')})        # worker 0 says S0_DONE, worker 3 S0_FAIL
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'sft')
    self.assertEqual(rc, 1)
    self.assertEqual(self.results(out)[-1], 'S0_FAIL step=sft reason=out_of_memory worker=t1v-n-0001-w-3')
    self.assertEqual([k.split('-')[0] for k in world.bucket], ['logits'])   # sft was never recorded: a later claim runs it
    self.assertEqual([a[3] for _, op, a in world.remote if op == 'record'], ['logits'])
    self.assertEqual(len(world.launches('sft')), 1)
    # the same for a step every worker runs on each claim: worker 0's success alone is not the step's
    out2 = self.tmp / 'out2'
    world2 = self.world(peer_fail={'data': (2, 'data_marker')})
    self.assertEqual(self.drive(world2, out2, *self.UNCAPPED, '--steps', 'logits'), 1)
    self.assertEqual(self.results(out2)[-1], 'S0_FAIL step=data reason=data_marker worker=t1v-n-0001-w-2')
    self.assertEqual((world2.launches('logits'), world2.bucket), ([], {}))

  def test_a_download_failure_is_rerun_in_place_but_not_forever(self):
    out = self.tmp / 'out'
    world = self.world(fail_infra={'base': 2})                       # two launches lose a download, the third works
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'base')
    self.assertEqual(rc, 0)
    self.assertEqual([s for _, s, _, _, _ in world.launched], ['setup', 'base', 'base', 'base'])
    self.assertEqual(len({a for _, s, _, a, _ in world.launched if s == 'base'}), 3)   # each launch has its own attempt id
    self.assertEqual((len(world.claims), world.ops(1, 'stop')), (1, ['stop'] * 3))     # the failed launch stopped first
    self.assertEqual([(r['status'], r['step']) for r in map(d.parse_result, self.results(out))],
                     [('DONE', 'setup'), ('DONE', 'base')])          # a rerun step leaves no line until it ends
    # a download that never arrives: MAX_INFRA_RETRIES reruns, then the driver stops, releases and reports
    out2 = self.tmp / 'out2'
    stuck = self.world(fail_infra={'base': 10 ** 6})
    rc = self.drive(stuck, out2, *self.UNCAPPED, '--steps', 'base')
    self.assertEqual(rc, 1)
    self.assertEqual((len(stuck.launches('base')), len(stuck.claims)), (1 + d.MAX_INFRA_RETRIES, 1))
    last = self.results(out2)[-1]
    self.assertTrue(last.startswith('S0_FAIL step=base reason=snapshot_download infra=1'), last)
    self.assertTrue(last.endswith(f'retries={d.MAX_INFRA_RETRIES}'), last)
    self.assertEqual((len(self.results(out2)), stuck.releases), (2, [1]))
    # a download failure on one worker does not hide a real failure on another
    out3 = self.tmp / 'out3'
    both = self.world(fail_infra={'base': 10 ** 6}, peer_fail={'base': (2, 'bundle_mismatch')})
    self.assertEqual(self.drive(both, out3, *self.UNCAPPED, '--steps', 'base'), 1)
    self.assertEqual((len(both.launches('base')), self.results(out3)[-1]),
                     (1, 'S0_FAIL step=base reason=bundle_mismatch worker=t1v-n-0001-w-2'))

  def test_lost_ssh_and_an_unknown_tpu_state_get_a_new_claim_but_not_forever(self):
    out = self.tmp / 'out'
    world = self.world(silent={'base': {1}})                         # the first slice stops answering, the TPU reads READY
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'base')
    self.assertEqual(rc, 0)
    self.assertEqual([(n, s) for n, s, _, _, _ in world.launched], [(1, 'setup'), (1, 'base'), (2, 'setup'), (2, 'base')])
    self.assertEqual(world.ops(1, 'stop'), ['stop'])                 # stopped and confirmed before the release
    self.assertGreaterEqual(world.claims[1]['t_claim'] - world.claims[0]['t_release'], d.INFRA_BACKOFF_S)
    for i, opts in enumerate([dict(silent={'base': 'all'}),
                              dict(unknown={n: 300 for n in range(1, 9)}, durations={'base': 3000})]):
      out2 = self.tmp / f'dead{i}'
      dead = self.world(**opts)                                      # every slice: no SSH answer / the API says UNKNOWN
      rc = self.drive(dead, out2, *self.UNCAPPED, '--steps', 'base')
      self.assertEqual(rc, 1, opts)
      self.assertEqual(len(dead.claims), 1 + d.MAX_INFRA_RETRIES)    # bounded, with both limits at inf
      last = d.parse_result(self.results(out2)[-1])
      self.assertEqual((last['status'], last['step'], last['reason'], last['by']),
                       ('FAIL', 'base', 'infrastructure_retries_exhausted', 'driver'))
      self.assertIsNone(self.state(out2)['open'])
      gaps = [b['t_claim'] - a['t_release'] for a, b in zip(dead.claims, dead.claims[1:])]
      self.assertEqual([g >= d.INFRA_BACKOFF_S * (k + 1) for k, g in enumerate(gaps)], [True] * 3)   # a growing pause

  def test_cap_inf_never_trips_the_cap_or_the_wait(self):
    out = self.tmp / 'out'
    hours = dict.fromkeys(range(1, 13), 3600)                        # twelve preemptions, an hour into each claim
    world = self.world(durations={'base': 9000}, preempt=hours, no_slot=400)   # and 400 x 5 min without a free slice first
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'base')
    self.assertEqual(rc, 0)
    self.assertEqual(len(world.claims), 13)
    state = self.assert_metered(out, world)                          # still counted
    self.assertGreater(state['chip_hours'], 200)
    self.assertFalse(any('chip_hour_cap' in l for l in self.results(out)))
    self.assertEqual(self.results(out)[-1].split()[:2], ['S0_DONE', 'step=base'])
    self.assertEqual(json.loads((out / 'launch.json').read_text())['cap'], 'inf')
    # the same world under a finite cap, and under the default wait, does stop
    capped = self.world(durations={'base': 9000}, preempt=hours)
    self.assertEqual(self.drive(capped, self.tmp / 'capped', '--cap', '100', '--steps', 'base'), 4)
    self.assertLessEqual(self.state(self.tmp / 'capped')['chip_hours'], 100)
    waiting = self.world(no_slot=400)
    self.assertEqual(self.drive(waiting, self.tmp / 'waiting', '--cap', 'inf', '--steps', 'base'), 5)
    self.assertEqual(waiting.claims, [])

  def test_step_time_limits_count_from_the_launch_and_go_to_the_worker(self):
    self.assertEqual(d.parse_step_max(''), d.STEP_MAX_S)
    got = d.parse_step_max('sft=12,logits=inf')
    self.assertEqual((got['sft'], got['logits'], got['base']), (12 * 3600, float('inf'), d.STEP_MAX_S['base']))
    for bad in ('train=1', 'sft', 'sft=0', 'sft=-1', 'sft=nan', 'sft=x'):
      with self.assertRaises(ValueError):
        d.parse_step_max(bad)
    out = self.tmp / 'out'
    world = self.world(durations={'base': 10 ** 9})                  # a hang
    rc = self.drive(world, out, *self.UNCAPPED, '--steps', 'base', '--step-max-h', 'base=0.5,setup=inf')
    self.assertEqual(rc, 1)
    last = d.parse_result(self.results(out)[-1])
    self.assertEqual((last['step'], last['reason'], last['by']), ('base', 'driver_timeout', 'driver'))
    self.assertEqual((len(world.claims), len(world.launches('base'))), (1, 1))
    envs = {s: e for _, s, _, _, e in world.launched}
    self.assertEqual(envs['base']['S0_STEP_LIMIT_S'], '1800')        # the worker ends the step itself at the limit
    self.assertNotIn('S0_STEP_LIMIT_S', envs['setup'])               # inf: no limit anywhere
    ran = world.claims[0]['t_release'] - world.current['base']['t0']
    self.assertLess(ran, 1800 + d.LIMIT_GRACE_S + 400)               # the driver gave up a little after the worker's limit
    self.assertGreater(ran, 1800)


FAKE_MT = 'ab' * 32
# Stand-ins for the three programs slice_probe.sh asks (the chips, root's scan of open files, the process list).
PROBE_BIN = {
    'ls': 'if [ "$*" = /dev/vfio ]; then seq 0 $(( ${FAKE_CHIPS:-4} - 1 )); else exec /bin/ls "$@"; fi',
    'sudo': '[ "${FAKE_SUDO:-ok}" = none ] && exit 1\n[ "$2" = true ] && exit 0\n'
            'if [ -n "${FAKE_SCAN:-}" ]; then echo "$FAKE_SCAN"; exit 0; fi\n'
            'shift; exec "$@"   # the real scan, as this user: other users\' processes cannot be read',
    'pgrep': 'echo "${FAKE_PGREP_N:-0}"; exit "${FAKE_PGREP_RC:-1}"',
}


def start_time(pid):
  """Field 22 of /proc/<pid>/stat: the process's start time in clock ticks since boot. With the number it names one process."""
  return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]


def write_scripts(directory, scripts):
  directory = Path(directory)
  directory.mkdir(parents=True, exist_ok=True)
  for name, body in scripts.items():
    (directory / name).write_text(f'#!/usr/bin/env bash\n{body}\n')
    (directory / name).chmod(0o755)
  return directory


class PureCase(unittest.TestCase):   # pylint: disable=too-many-public-methods
  def test_result_line_parsing(self):
    items = 'gs' + '://b/x/0/items'
    r = d.parse_result(f'S0_DONE step=base role=converter items={items} rss_peak_gb=161.2 key=0123456789ab')
    self.assertEqual((r['status'], r['step'], r['role'], r['items'], r['rss_peak_gb'], r['key']),
                     ('DONE', 'base', 'converter', items, '161.2', '0123456789ab'))
    r = d.parse_result('S0_FAIL step=sft reason=out_of_memory\n')
    self.assertEqual(r, dict(status='FAIL', step='sft', reason='out_of_memory'))
    self.assertEqual(d.parse_result('S0_FAIL step=logits reason=kl_gate detail=attention=dot_product_gate=0.03')['detail'],
                     'attention=dot_product_gate=0.03')
    for bad in ('', 'S0_NONE', 'S0_PHASE step=base phase=convert', 'S0_DONE base', 'S0_DONE step=base free text',
                'xS0_DONE step=base', 'S0_DONE step=Base', 'S0_DONE step=base a=1 b'):
      self.assertIsNone(d.parse_result(bad), bad)
    made = d.fail_line('sft', 'driver timeout', 'limit=1s FAIL: worker x\n')
    self.assertEqual(d.parse_result(made), dict(status='FAIL', step='sft', reason='driver_timeout',
                                                detail='limit=1s_FAIL:_worker_x', by='driver'))

  def test_folding_the_workers_lines(self):
    ok = '\n'.join(['@@W s-w-1 S0_DONE step=data role=reader', '@@W s-w-0 S0_DONE step=data role=builder rows_out=697',
                    '@@W s-w-2 S0_DONE step=data role=reader', '@@W s-w-3 S0_DONE step=data role=reader'])
    self.assertEqual(d.fold_result('data', ok, 4), 'S0_DONE step=data role=builder rows_out=697 workers=4')
    self.assertIsNone(d.fold_result('data', ok, 8))                       # 4 of 8 workers answered
    self.assertIsNone(d.fold_result('base', ok, 4))                       # another step's lines
    bad = ok.replace('@@W s-w-2 S0_DONE step=data role=reader', '@@W s-w-2 S0_FAIL step=data reason=data_wait')
    self.assertEqual(d.fold_result('data', bad, 4), 'S0_FAIL step=data reason=data_wait worker=s-w-2')
    self.assertIsNone(d.fold_result('data', ok.replace('s-w-0', 's-w-4'), 4))   # no worker 0 among them
    self.assertIsNone(d.fold_result('data', ok.replace('S0_DONE step=data role=builder rows_out=697', 'S0_NONE'), 4))
    self.assertEqual(d.fold_result('logits', '@@W s-w-0 S0_DONE step=logits kl_dot=0.001', 1), 'S0_DONE step=logits kl_dot=0.001')
    self.assertIsNone(d.fold_result('logits', 'ssh: connect to host failed', 1))
    # worker 0 finished and another worker failed: the failure is the step's result
    self.assertEqual(d.fold_result('data', bad.replace('s-w-2 S0_FAIL', 's-w-3 S0_FAIL').replace('s-w-3 S0_DONE', 's-w-2 S0_DONE', 1), 4)
                     .split()[:3], ['S0_FAIL', 'step=data', 'reason=data_wait'])
    # a failure a rerun cannot fix wins over one marked infra=1, whichever worker comes first by name
    mixed = '\n'.join(['@@W s-w-0 S0_FAIL step=base reason=snapshot_download infra=1 detail=ReadTimeout',
                       '@@W s-w-1 S0_DONE step=base role=waiter', '@@W s-w-2 S0_FAIL step=base reason=bundle_mismatch',
                       '@@W s-w-3 S0_FAIL step=base reason=snapshot_download infra=1'])
    self.assertEqual(d.fold_result('base', mixed, 4), 'S0_FAIL step=base reason=bundle_mismatch worker=s-w-2')
    only_infra = mixed.replace('S0_FAIL step=base reason=bundle_mismatch', 'S0_DONE step=base role=waiter')
    self.assertEqual(d.parse_result(d.fold_result('base', only_infra, 4))['infra'], '1')

  def test_state_line(self):
    self.assertEqual(d.parse_state('S0_STATE run=r1 objs=base-0123456789ab,data-ba9876543210', 'r1'),
                     {'base-0123456789ab', 'data-ba9876543210'})
    self.assertEqual(d.parse_state('S0_STATE run=r1 objs=', 'r1'), set())
    for bad in ('S0_STATE run=r2 objs=', 'S0_STATE_FAIL zone', 'S0_STATE run=r1 objs=base', ''):
      self.assertIsNone(d.parse_state(bad, 'r1'), bad)

  def test_plan_adds_prerequisites_and_the_logit_gate(self):
    self.assertEqual(d.plan_steps(['setup', 'base', 'logits']), ['setup', 'base', 'data', 'logits'])
    self.assertEqual(d.plan_steps(['sft']), ['setup', 'base', 'data', 'logits', 'sft'])
    self.assertEqual(d.plan_steps(['export']), ['setup', 'base', 'data', 'logits', 'sft', 'export'])
    self.assertEqual(d.plan_steps(['serve']), list(d.STEPS))
    self.assertEqual(d.plan_steps(list(d.STEPS)), list(d.STEPS))
    self.assertEqual(d.plan_steps(['data']), ['setup', 'data'])
    for step in ('sft', 'export', 'serve'):
      self.assertIn('logits', d.DEPS[step])
    with self.assertRaises(ValueError):
      d.plan_steps(['train'])

  def test_step_keys(self):
    shas = {'s0_host.sh': 'a', 'snapshot.json': 'b', 'host/common.sh': 'c', 'host/measure.py': 'm', 'host/base.sh': 'd',
            'host/base_marker.py': 'e', 'host/data.sh': 'f', 'host/logits.sh': 'g', 'host/sft.sh': 'h',
            'host/export.sh': 'i', 'host/serve.sh': 'j', 'host/setup.sh': 'k', 'build_sft_parquet.py': 'l',
            'prompts/shared_format.py': 'n', 'rows/gate-rows.parquet': 'o', 'worker/run_sft.py': 'p',
            'vero/lmms_eval/x.py': 'q', 'bundle/maxtext-patched.tar.gz': 'r', 'bundle/tunix.tar.gz': 's',
            'bundle/tools/pipeline.sh': 't', 'bundle/tools/host_setup.sh': 'u'}
    args = (FAKE_MT, 'mt-x', 'v5p-32', 'float32', 0.03, 2048)
    base = d.step_keys(shas, *args)
    self.assertTrue(all(len(v) == 12 and int(v, 16) >= 0 for v in base.values()))
    self.assertEqual(base, d.step_keys(shas, *args[:5]))                       # 2,048 tokens is the default length
    changed = lambda other: {s for s in d.STEPS if base[s] != other[s]}
    after_logits = {'logits', 'sft', 'export', 'serve'}
    self.assertEqual(changed(d.step_keys(dict(shas, **{'host/sft.sh': 'x'}), *args)), {'sft', 'export', 'serve'})
    self.assertEqual(changed(d.step_keys(dict(shas, **{'host/sft_entry.py': 'x'}), *args)), {'sft', 'export', 'serve'})
    self.assertEqual(changed(d.step_keys(dict(shas, **{'worker/run_sft.py': 'x'}), *args)), {'sft', 'export', 'serve'})
    self.assertEqual(changed(d.step_keys(dict(shas, **{'vero/lmms_eval/x.py': 'x'}), *args)), {'serve'})
    self.assertEqual(changed(d.step_keys(dict(shas, **{'host/base_marker.py': 'x'}), *args)), {'base'} | after_logits)
    self.assertEqual(changed(d.step_keys(dict(shas, **{'rows/gate-rows.parquet': 'x'}), *args)), {'data'} | after_logits)
    self.assertEqual(changed(d.step_keys(dict(shas, **{'host/common.sh': 'x'}), *args)), set(d.STEPS))
    # the shared scripts and tarballs of the runtime bundle are part of every key
    for name in ('bundle/tools/pipeline.sh', 'bundle/tools/host_setup.sh', 'bundle/tunix.tar.gz', 'bundle/maxtext-patched.tar.gz'):
      self.assertEqual(changed(d.step_keys(dict(shas, **{name: 'x'}), *args)), set(d.STEPS), name)
    self.assertEqual(changed(d.step_keys(shas, 'cd' * 32, *args[1:])), set(d.STEPS))
    # the logit check's settings: its own key, and with it everything behind the gate
    self.assertEqual(changed(d.step_keys(shas, FAKE_MT, 'mt-x', 'v6e-32', 'float32', 0.03, 2048)), after_logits)
    self.assertEqual(changed(d.step_keys(shas, FAKE_MT, 'mt-x', 'v5p-32', 'bfloat16', 0.03, 2048)), after_logits)
    self.assertEqual(changed(d.step_keys(shas, FAKE_MT, 'mt-x', 'v5p-32', 'float32', 0.1, 2048)), after_logits)
    self.assertEqual(changed(d.step_keys(shas, FAKE_MT, 'mt-x', 'v5p-32', 'float32', 0.03, 1024)), after_logits)
    self.assertEqual(changed(d.step_keys(dict(shas, **{'host/logits_golden.py': 'x'}), *args)), after_logits)
    self.assertEqual(changed(d.step_keys(shas, FAKE_MT, 'mt-y', 'v5p-32', 'float32', 0.03, 2048)), {'base'} | after_logits)

  def test_yield_to_rl_zero(self):
    """user 2026-12-07 'rl-zero should come ahead of Vero': v6e runs yield to the two OLMicro RL-Zero out dirs."""
    ns = lambda y=None: types.SimpleNamespace(yield_to=y)
    self.assertEqual([Path(o).name for o in d.yield_outs(ns(), 'v6e-64')], list(d.YIELD_TO))
    self.assertEqual([Path(o).name for o in d.yield_outs(ns(), 'v6e-32')], list(d.YIELD_TO))
    self.assertEqual(d.yield_outs(ns(), 'v5p-32'), [])                 # the us-east5 v5p-32 run does not yield
    self.assertEqual(d.yield_outs(ns(''), 'v6e-64'), [])               # --yield-to '' turns it off
    self.assertEqual([Path(o).name for o in d.yield_outs(ns('a,b'), 'v6e-64')], ['a', 'b'])
    with tempfile.TemporaryDirectory() as t:
      held, free, missing = Path(t, 'held'), Path(t, 'free'), Path(t, 'missing')
      held.mkdir(); free.mkdir()
      (held / 'state.json').write_text(json.dumps({'open': {'name': 'x'}}))
      (free / 'state.json').write_text(json.dumps({'open': None}))
      # no live rl_driver.py has these out dirs, so nothing waits, whatever the state files say
      self.assertFalse(d.rl_waiting([str(held), str(free), str(missing)]))
      with mock.patch.object(d, 'rl_driver_out', side_effect=lambda pid: str(free)):
        self.assertTrue(d.rl_waiting([str(free)]))                     # live and no claim: wait
        self.assertTrue(d.rl_waiting([str(missing)]) is False)          # not live under that path
      with mock.patch.object(d, 'rl_driver_out', side_effect=lambda pid: str(held)):
        self.assertFalse(d.rl_waiting([str(held)]))                    # live but holding a claim: no wait
      # an unreadable state file of a live RL-Zero driver counts as waiting (fail closed)
      bad = Path(t, 'bad'); bad.mkdir(); (bad / 'state.json').write_text('{not json')
      with mock.patch.object(d, 'rl_driver_out', side_effect=lambda pid: str(bad)):
        self.assertTrue(d.rl_waiting([str(bad)]))
      # a real process named rl_driver.py started with a relative OUT from another cwd is found under the absolute path
      script = Path(t, 'bin', 'rl_driver.py'); script.parent.mkdir(); script.write_text('import time\ntime.sleep(60)\n')
      work = Path(t, 'work'); (work / 'outs' / 'rlz').mkdir(parents=True)
      proc = subprocess.Popen([sys.executable, str(script), 'STAGE', 'outs/rlz'], cwd=work)
      try:
        real_time.sleep(0.5)
        self.assertEqual(d.rl_driver_out(str(proc.pid)), os.path.realpath(work / 'outs' / 'rlz'))
        self.assertTrue(d.rl_waiting([str(work / 'outs' / 'rlz')]))            # live, no state.json yet: waits
        (work / 'outs' / 'rlz' / 'state.json').write_text(json.dumps({'open': {'name': 'c'}}))
        self.assertFalse(d.rl_waiting([str(work / 'outs' / 'rlz')]))           # holds a claim: no wait
      finally:
        proc.kill(); proc.wait()
    # the yield comes before any claim attempt in the claim loop
    src = inspect.getsource(d.run)
    self.assertLess(src.index('rl_waiting(outs)'), src.index('helper_claim('))

  def test_tables(self):
    self.assertEqual({a: (s['hosts'], s['chips'], s['logit_weight_dtype'], s['logit_device']) for a, s in d.ACCELERATORS.items()},
                     {'v5p-32': (4, 16, 'float32', 'tpu'), 'v6e-32': (8, 32, 'float32', 'cpu'), 'v6e-64': (16, 64, 'float32', 'cpu')})
    self.assertTrue(all(s['chips'] == 4 * s['hosts'] for s in d.ACCELERATORS.values()))    # 4 chips on every worker
    self.assertEqual(d.BUCKETS, {'us-east5': 'rebecca_east5', 'us-central1': 'rebecca_central1'})
    # the approved placements: one zone per region and accelerator, in that region; nothing else can be launched
    self.assertEqual(d.ZONES, {('us-east5', 'v5p-32'): ('us-east5-a',),
                               ('us-east5', 'v6e-32'): ('us-east5-b',), ('us-east5', 'v6e-64'): ('us-east5-b',),
                               ('us-central1', 'v6e-32'): ('us-central1-b',), ('us-central1', 'v6e-64'): ('us-central1-b',)})
    self.assertNotIn(('us-central1', 'v5p-32'), d.ZONES)
    for (region, acc), zones in d.ZONES.items():
      self.assertIn(acc, d.ACCELERATORS)
      self.assertTrue(zones and all(z.startswith(region + '-') for z in zones))
    self.assertEqual(d.default_run('us-east5', 'v5p-32'), 's0-us-east5-v5p-32')
    self.assertNotEqual(d.default_run('us-east5', 'v5p-32'), d.default_run('us-central1', 'v6e-32'))
    self.assertEqual(set(d.SCOPE), set(d.STEPS))
    self.assertEqual(set(d.STEP_MAX_S), set(d.STEPS))
    self.assertEqual(set(d.DEPS), set(d.STEPS))
    self.assertEqual(d.PER_CLAIM, ('setup', 'base', 'data'))
    # every staged name is a plain path; the staged set carries the whole host folder, the steps' own folders and,
    # with a bundle, every bundle file
    names = [n for n, _ in d.stage_files(d.DEFAULT_ROWS, '/nonexistent/bundle')]
    for must in ('s0_host.sh', 'snapshot.json', 'host/common.sh', 'host/sft.sh', 'host/export.sh', 'host/serve.sh',
                 'build_sft_parquet.py', 'prompts/shared_format.py', 'rows/gate-rows.parquet',
                 *(f'bundle/{f}' for f in d.BUNDLE_FILES)):
      self.assertIn(must, names)
    self.assertEqual(len(names), len(set(names)))
    self.assertFalse(any(n.startswith('bundle/') for n, _ in d.stage_files(d.DEFAULT_ROWS)))
    for folders in d.STEP_DIRS.values():
      for folder in folders:
        self.assertTrue(any(n.startswith(folder) for n in names), folder)
    self.assertFalse(any('__pycache__' in n or n.endswith('.pyc') for n in names))
    # neither probe nor stop names a process by its command; the controller's helper does not use tpu-parity's remote.sh
    stop = (HERE / 'slice_stop.sh').read_text()
    self.assertNotIn('pkill', stop)
    self.assertNotIn('pgrep -f', stop)
    self.assertNotIn('cmdline', stop)                       # no command line is read: only sessions, start times, directories
    self.assertNotRegex((HERE / 'remote_s0.sh').read_text(), r'(?m)^[^#\n]*\bremote\.sh\b')

  def test_no_step_starts_a_session_of_its_own(self):
    """slice_stop.sh finds a run's processes by the session each launch recorded (and by the run's directory). A step
    that started another session would have to record it in the run's logs as <name>.sid; none does."""
    files = [p for folder in ('host', 'worker', 'vero') for p in sorted((HERE / folder).rglob('*')) if p.suffix in ('.sh', '.py')]
    files += [d.TOOLS / 'pipeline.sh', d.TOOLS / 'host_setup.sh']               # the runtime setup the setup step runs
    self.assertGreater(len(files), 10)
    for path in files:
      found = re.findall(r'\bsetsid\b|start_new_session|\bnohup\b|\bdisown\b|\bdaemonize', path.read_text(errors='replace'))
      self.assertEqual(found, [], path)

  def test_claim_state_phases(self):
    tmp = Path(tempfile.mkdtemp(prefix='s0state-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    st = d.State(tmp / 'state.json')
    self.assertEqual((st.used(now=5000.0), st.open), (0.0, None))
    st.intend('claim-a', 16, 1000.0)                      # the name is on disk before the claim helper runs
    self.assertEqual(json.loads((tmp / 'state.json').read_text())['open'],
                     dict(name='claim-a', chips=16, t0=1000.0, phase='claiming', receipt_sha=None))
    self.assertEqual((st.used(now=4600.0), st.s['claims']), (0.0, 0))   # nothing is metered for an intent
    st.claimed('ab' * 32, dict(tpu='tpu-1', zone='us-east5-a', hosts=4, claim=dict(run_id='r', claim_token='t')))
    self.assertEqual((st.used(now=4600.0), st.s['claims'], st.open['phase']), (16.0, 1, 'claimed'))
    self.assertEqual((st.open['tpu'], st.open['zone'], st.open['hosts'], st.open['attempts']), ('tpu-1', 'us-east5-a', 4, []))
    self.assertNotIn('token', json.dumps(st.s))            # the state file never holds the receipt's content
    st.launching('att-1')
    st.launching('att-2')
    saved = d.State(tmp / 'state.json').open
    self.assertEqual((saved['phase'], saved['attempts']), ('started', ['att-1', 'att-2']))
    st.seen(4000.0)
    self.assertEqual(d.State(tmp / 'state.json').open['seen'], 4000.0)
    with mock.patch('time.time', lambda: 8200.0):
      st.close()
    self.assertEqual((st.s['chip_hours'], st.open), (32.0, None))
    st.intend('claim-b', 32, 9000.0)
    st.clear()                                            # the claim was never made: nothing is added
    self.assertEqual((d.State(tmp / 'state.json').s['chip_hours'], st.open), (32.0, None))
    (tmp / 'old.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=dict(name='x', chips=16, t0=0.0))))
    self.assertEqual(d.State(tmp / 'old.json').used(now=3600.0), 17.0)   # a file from before phases: metered
    st.intend('claim-c', 16, 9000.0)
    st.orphan()                                           # a claim Jobman holds without a receipt: metered
    self.assertEqual(st.used(now=12600.0), 32.0 + 16.0)
    with mock.patch('time.time', lambda: 20000.0):
      st.close(until=12600.0)                             # metered up to a given time, not to now
    self.assertEqual(st.s['chip_hours'], 48.0)

  def test_jobman_answer(self):
    jc = load('jobman_check', folder=None)
    receipt = dict(resource_id='us-east5-slot:3', tpu='t', zone='us-east5-a', claim=dict(run_id='run-7', claim_token='run-7'))
    rows = [dict(experiment_id='e', resource_id='us-east5-slot:3', state='RUNNING', run_id='run-7'),
            dict(experiment_id='e', resource_id='us-east5-slot:4', state='RUNNING', run_id='run-8')]
    self.assertEqual(jc.status(rows, receipt), 'active')
    self.assertEqual(jc.status(rows[1:], receipt), 'closed')                                   # released or lost
    self.assertEqual(jc.status([dict(rows[0], run_id='run-9')], receipt), 'closed')            # the slot is someone else's now
    self.assertEqual(jc.status([dict(rows[0], resource_id='us-east5-slot:5')], receipt), 'closed')
    self.assertEqual(jc.status([], receipt), 'closed')
    with contextlib.redirect_stderr(io.StringIO()):
      self.assertEqual(jc.main(['jobman_check.py', '/nonexistent/receipt.json']), 2)           # no supervisor named
      self.assertEqual(jc.main(['jobman_check.py', '--supervisor', '/nonexistent/sup.py', '/nonexistent/receipt.json']), 2)
      self.assertEqual(jc.main(['jobman_check.py']), 2)

  def test_jobman_check_runs_from_a_copy_and_prints_one_word(self):
    """The file as a driver calls it: a copy outside the working tree, the supervisor named on the command line. A
    stand-in supervisor and a stand-in Jobman Python answer; Jobman itself is not touched. Jobman uses one value as a
    claim's run id and as its release token, so neither may appear on either stream."""
    tmp = Path(tempfile.mkdtemp(prefix='s0jobman-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    copy = tmp / 'helpers' / 'abc' / 'jobman_check.py'
    copy.parent.mkdir(parents=True)
    shutil.copy(HERE / 'jobman_check.py', copy)
    token = 'c0ffee0123456789c0ffee0123456789'
    (tmp / 'sup.py').write_text(
        'import json, os\nEXPERIMENT_ID = "e4b-sweep"\nJOBMAN_PY = os.environ["FAKE_JOBMAN_PY"]\n'
        'def jobman(op, **q):\n'
        '  assert op == "active_claims"\n'
        '  if os.environ.get("FAKE_DOWN"):\n'
        '    raise RuntimeError("jobman active_claims failed: database is locked " + os.environ["FAKE_TOKEN"])\n'
        '  return json.load(open(os.environ["FAKE_ROWS"]))\n')
    fake_py = write_scripts(tmp / 'bin', {'jobman-python': 'cat > "$FAKE_REQUEST"; [ "$1" = -c ] || exit 9\n'
                                          'if [ -n "${FAKE_DOWN:-}" ]; then echo "sqlite3.OperationalError $FAKE_TOKEN" >&2; exit 1; fi\n'
                                          'if grep -q "\\"name\\": \\"$FAKE_NAMED\\"" "$FAKE_REQUEST"; then echo \'{"named": "open"}\'; '
                                          'else echo \'{"named": "none"}\'; fi'}) / 'jobman-python'
    receipt = tmp / 'receipt.json'
    receipt.write_text(json.dumps(dict(resource_id='us-central1-slot:2', tpu='t', zone='us-central1-b', hosts=16,
                                       claim=dict(run_id=token, claim_token=token))))
    rows = tmp / 'rows.json'
    env = dict(os.environ, FAKE_JOBMAN_PY=str(fake_py), FAKE_ROWS=str(rows), FAKE_TOKEN=token, FAKE_REQUEST=str(tmp / 'request.json'),
               FAKE_NAMED='vero-s0-us-central1-v6e-64-20261206T102400Z-4242-0a1b2c3d')

    def ask(*args, **more):
      p = subprocess.run([sys.executable, '-B', str(copy), '--supervisor', str(tmp / 'sup.py'), *args], capture_output=True, text=True,
                         env=dict(env, **more), cwd='/', timeout=60, check=False)
      self.assertNotIn(token, p.stdout + p.stderr)                 # never, whatever happened
      self.assertNotIn('slot:', p.stdout + p.stderr)
      return p.returncode, p.stdout.strip()
    rows.write_text(json.dumps([dict(experiment_id='e4b-sweep', resource_id='us-central1-slot:2', state='RUNNING', run_id=token),
                                dict(experiment_id='other', resource_id='us-east5-slot:1', state='RUNNING', run_id='f' * 32)]))
    self.assertEqual(ask(str(receipt)), (0, '{"claim": "active"}'))   # the whole of its output
    rows.write_text(json.dumps([dict(experiment_id='other', resource_id='us-central1-slot:2', state='RUNNING', run_id='f' * 32)]))
    self.assertEqual(ask(str(receipt)), (0, '{"claim": "closed"}'))   # the slot carries someone else's claim now
    self.assertEqual(ask(str(receipt), FAKE_DOWN='1'), (3, ''))        # no answer: nothing printed, and no error text
    # a claim made under a name, whose receipt was never written
    self.assertEqual(ask('--named', env['FAKE_NAMED']), (0, '{"named": "open"}'))
    request = json.loads((tmp / 'request.json').read_text())
    self.assertEqual((request['experiment'], request['name'], request['open']), ('e4b-sweep', env['FAKE_NAMED'], ['LAUNCHING', 'RUNNING', 'UNKNOWN']))
    self.assertEqual(ask('--named', 'vero-s0-us-east5-v5p-32-20261206T102400Z-4242-ffffffff'), (0, '{"named": "none"}'))
    self.assertEqual(ask('--named', env['FAKE_NAMED'], FAKE_DOWN='1'), (3, ''))
    # the form a driver of the earlier version calls, `jobman_check.py RECEIPT` from the working tree, with the
    # supervisor where the tree keeps it (here a stand-in tree): the same answer, read as that driver reads it
    tree = tmp / 'tree' / 'experiments'
    old = tree / 'gemma4-26b-a4b' / 'vero-chart-spatial' / 'stage0' / 'jobman_check.py'
    old.parent.mkdir(parents=True)
    shutil.copy(HERE / 'jobman_check.py', old)
    (tree / 'gemma4-e4b' / 'openr1-sftrl').mkdir(parents=True)
    shutil.copy(tmp / 'sup.py', tree / 'gemma4-e4b' / 'openr1-sftrl' / 'supervisor.py')
    for rows_now, want in (([dict(experiment_id='e4b-sweep', resource_id='us-central1-slot:2', state='RUNNING', run_id=token)], 'active'),
                           ([], 'closed')):
      rows.write_text(json.dumps(rows_now))
      p = subprocess.run([sys.executable, '-B', str(old), str(receipt)], capture_output=True, text=True, env=env, cwd='/',
                         timeout=60, check=False)
      self.assertNotIn(token, p.stdout + p.stderr)
      self.assertEqual(p.returncode, 0, p.stderr)
      self.assertEqual(json.loads(p.stdout.splitlines()[-1]).get('claim'), want)   # the earlier driver's own parse
    p = subprocess.run([sys.executable, '-B', str(old), str(receipt)], capture_output=True, text=True, env=dict(env, FAKE_DOWN='1'),
                       cwd='/', timeout=60, check=False)
    self.assertEqual((p.returncode, p.stdout.strip()), (3, ''))
    self.assertEqual(ask('--named', 'bad name; rm -rf')[0], 2)
    self.assertEqual(ask(str(tmp / 'missing.json'))[0], 2)
    # the query that runs under Jobman's Python prints the status word and nothing else
    jc = load('jobman_check', folder=None)
    self.assertEqual([l for l in jc.NAMED.splitlines() if 'print' in l], ['print(json.dumps({"named": "open" if hit else "none"}))'])

  def test_the_host_zone_table_matches_the_driver(self):
    for region, bucket in d.BUCKETS.items():
      got = subprocess.run(['bash', '-c', f'S0_ROOT=/nonexistent . "{HERE}/host/common.sh"; s0_bucket_of_zone {region}-b'],
                           capture_output=True, text=True, check=False)
      self.assertEqual((got.returncode, got.stdout.strip()), (0, bucket), got.stderr)
    got = subprocess.run(['bash', '-c', f'S0_ROOT=/nonexistent . "{HERE}/host/common.sh"; s0_bucket_of_zone europe-west4-a'],
                         capture_output=True, text=True, check=False)
    self.assertNotEqual(got.returncode, 0)

  def test_host_steps_drop_inherited_overrides_and_tokens(self):
    other = 'gs' + '://rebecca_europe_west4/somewhere'
    env = dict(os.environ, S0_ROOT='/nonexistent', M_JAX_CACHE_DIR=other, M_BASE_OUTPUT_DIRECTORY=other, M_DATASET_PATH=other,
               HF_TOKEN='hf_secret', HUGGING_FACE_HUB_TOKEN='hf_secret', MY_SETTING='kept')
    show = ('echo "${M_JAX_CACHE_DIR:-unset} ${M_BASE_OUTPUT_DIRECTORY:-unset} ${M_DATASET_PATH:-unset} ${HF_TOKEN:-unset} '
            '${HUGGING_FACE_HUB_TOKEN:-unset} $HF_HUB_DISABLE_IMPLICIT_TOKEN $MY_SETTING $S0_JAX_CACHE"; env | grep -c "^M_" || true')
    got = subprocess.run(['bash', '-c', f'. "{HERE}/host/common.sh"; {show}'], capture_output=True, text=True, env=env, check=False)
    self.assertEqual(got.stdout.split(), ['unset'] * 5 + ['1', 'kept', '/nonexistent/runs/RUN-NOT-SET/work/jax-cache', '0'], got.stderr)
    # every step that starts MaxText names the compile cache itself
    for script in ('base.sh', 'logits.sh'):
      self.assertIn('jax_cache_dir=$S0_JAX_CACHE', (HERE / 'host' / script).read_text(), script)

  def test_shell_scripts_parse(self):
    for script in SH + [HERE / 'host' / 'common.sh']:
      p = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True, check=False)
      self.assertEqual(p.returncode, 0, f'{script.name}: {p.stderr}')

  def test_the_idle_probe_fails_closed(self):
    tmp = Path(tempfile.mkdtemp(prefix='s0probe-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    fake = write_scripts(tmp / 'bin', PROBE_BIN)

    def probe(*args, path=fake, **env):
      full = dict(os.environ, PATH=f"{path}:{os.environ['PATH']}" if path else os.environ['PATH'], **env)
      p = subprocess.run(['bash', str(HERE / 'slice_probe.sh'), *args], capture_output=True, text=True, env=full, timeout=60, check=False)
      return p.stdout.strip()
    self.assertEqual(probe('4', FAKE_SCAN='SCAN 0 0'), 'CHIPS_IDLE')                   # the only way to "idle"
    self.assertEqual(probe('4', FAKE_SCAN='SCAN 2 0'), 'CHIPS_BUSY holders=2')
    self.assertEqual(probe('4', FAKE_SCAN='SCAN 0 3'), 'PROBE_ERROR scan_incomplete unreadable=3')
    self.assertEqual(probe('4', FAKE_SCAN='sh: 1: ls: Permission denied'), 'PROBE_ERROR scan_failed')
    self.assertEqual(probe('4', FAKE_SUDO='none'), 'PROBE_ERROR no_sudo')
    self.assertEqual(probe('4', FAKE_CHIPS='3', FAKE_SCAN='SCAN 0 0'), 'PROBE_ERROR chips=3 wanted=4')
    self.assertEqual(probe('8', FAKE_SCAN='SCAN 0 0'), 'PROBE_ERROR chips=4 wanted=8')
    self.assertEqual(probe('4', FAKE_SCAN='SCAN 0 0', FAKE_PGREP_RC='0', FAKE_PGREP_N='2'), 'CHIPS_BUSY setup_or_job_processes=2')
    self.assertEqual(probe('4', FAKE_SCAN='SCAN 0 0', FAKE_PGREP_RC='3'), 'PROBE_ERROR process_scan_failed')
    if os.geteuid() != 0:
      # the scan itself, without root: other users' processes cannot be read, so the answer is "not known", never "idle"
      self.assertRegex(probe('4'), r'^PROBE_ERROR scan_incomplete unreadable=[1-9]\d*$')
    if not Path('/dev/vfio').exists():
      self.assertEqual(probe('4', path=None), 'PROBE_ERROR chips=0 wanted=4')          # this machine has no TPU chips


class HostHelperCase(unittest.TestCase):
  def test_checker_log_kl(self):
    kl = load('logits_kl')
    log = '\n'.join([
        'I0101 --- Comparing forward pass for golden data index: 0 ---',
        '[KL divergence]', ' max KL divergence = 0.00012 at index 5, the corresponding token id is 7',
        'I0101 --- Comparing forward pass for golden data index: 1 ---',
        ' max KL divergence = 1.5e-05 at index 900, the corresponding token id is 9',
        ' max KL divergence = 1.5e-05 at index 900, the corresponding token id is 9',     # a repeated log line
        'I0101 --- Comparing forward pass for golden data index: 2 ---',
        ' max KL divergence = 0.02 at index 2047, the corresponding token id is 1'])
    values = kl.parse(log)
    self.assertEqual(values, {0: 0.00012, 1: 1.5e-05, 2: 0.02})
    self.assertEqual(kl.summarize(values, 3, 0.03), ('max=0.02 each=0.00012/1.5e-05/0.02 n=3 finite=1 pass=1', True))
    self.assertEqual(kl.summarize(values, 3, 0.01)[0].split()[-2:], ['finite=1', 'pass=0'])
    self.assertEqual(kl.summarize({0: 0.001, 1: 0.5}, 3, 0.03), ('max=0.5 each=0.001/0.5 n=2 finite=0 pass=0', False))
    # a value that is not a finite number never counts, whatever the threshold
    for bad in ('nan', 'inf', '-inf', 'garbage'):
      line, complete = kl.summarize(kl.parse(log.replace('= 0.02 at', f'= {bad} at')), 3, 1e9)
      self.assertTrue(complete)
      self.assertEqual(line.split()[-2:], ['finite=0', 'pass=0'], bad)
    self.assertIn('max=nan', kl.summarize(kl.parse(log.replace('= 0.02 at', '= nan at')), 3, 1e9)[0])
    self.assertEqual(kl.summarize({0: 3.0, 1: 4.0, 2: 5.0}, 3, 1e9)[0], 'max=5 each=3/4/5 n=3 finite=1 pass=1')   # large but finite
    self.assertEqual(kl.summarize({}, 3), ('max=nan each=none n=0 finite=0 pass=0', False))
    meta = dict(seconds=600, prompts=[dict(name='maxtext_test', tokens=288, pix_maxdiff=0.0, ids='sft_pipeline'),
                                      dict(name='row_a', tokens=900, pix_maxdiff=1e-7, ids='sft_pipeline'),
                                      dict(name='row_b', tokens=2048, pix_maxdiff=0.0, ids='sft_pipeline')])
    self.assertEqual(kl.meta_tokens(meta), 'prompts=3 tokens=288/900/2048 pix_maxdiff=1e-07 ids=sft_pipeline rows=row_a,row_b hf_s=600')
    for prompts in ([dict(meta['prompts'][0], ids='joined_text')] + meta['prompts'][1:], [{k: v for k, v in p.items() if k != 'ids'}
                                                                                           for p in meta['prompts']], []):
      with self.assertRaises(ValueError):
        kl.meta_tokens(dict(meta, prompts=prompts))    # golden logits made from other ids are not a check of training

  def test_a_stored_kl_row_is_judged_by_its_values_not_its_flags(self):
    kl = load('logits_kl')
    good = 'max=0.2 each=0.01/0.2/0.05 n=3 finite=1 pass=1'
    self.assertEqual(kl.from_row(good, 3, 1e9), (good, True))
    self.assertEqual(kl.from_row(good, 3, 0.03), ('max=0.2 each=0.01/0.2/0.05 n=3 finite=1 pass=0', False))   # over this run's gate
    for bad in ('max=nan each=0.01/nan/0.05 n=3 finite=1 pass=1',     # flags that say fine over a value that is not a number
                'max=0.2 each=0.01/inf/0.05 n=3 finite=1 pass=1', 'max=0.2 each=0.01/0.2 n=3 finite=1 pass=1',
                'max=0.2 each=0.01/0.2/0.05/0.07 n=3 finite=1 pass=1', 'max=0.2 each=none n=3 finite=1 pass=1',
                'max=0.2 each=a/b/c n=3 finite=1 pass=1', 'finite=1 n=3 pass=1', ''):
      line, usable = kl.from_row(bad, 3, 1e9)
      self.assertFalse(usable, bad)
      self.assertIn('pass=0', line)
    p = subprocess.run([sys.executable, '-I', str(HERE / 'host' / 'logits_kl.py'), 'cached', good, '3', '1e9'], capture_output=True,
                       text=True, check=False)
    self.assertEqual((p.returncode, p.stdout.strip()), (0, good))
    p = subprocess.run([sys.executable, '-I', str(HERE / 'host' / 'logits_kl.py'), 'cached', 'max=nan each=0.01/nan/0.05 n=3 finite=1 pass=1',
                        '3', '1e9'], capture_output=True, text=True, check=False)
    self.assertEqual(p.returncode, 1)

  def test_data_checks(self):
    dc = load('data_check')
    tmp = Path(tempfile.mkdtemp(prefix='s0data-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    (tmp / 'train-00000.parquet').write_bytes(b'shard')
    rows_sha = 'aa' * 32
    report = dict(rows_in=704, rows_out=697, rows_sha256=rows_sha, caps=dict(prompt=3072, response=16384), text_only=False,
                  max_prompt_tokens=3001, max_response_tokens=16000, max_total_tokens=17000, dropped={'prompt over the token cap': 6},
                  shards=[dict(path='train-00000.parquet', rows=697, sha256=dc.sha256_file(tmp / 'train-00000.parquet'))])
    (tmp / 'report.json').write_text(json.dumps(report))
    dc.check_report(report, rows_sha, 640, 3072, 16384)
    dc.check_shards(report, tmp)
    self.assertEqual(dc.summary(report), 'rows_in=704 rows_out=697 max_prompt_tokens=3001 max_response_tokens=16000 '
                                         'max_total_tokens=17000 shards=1')
    for change, why in [(dict(rows_out=639, shards=[dict(report['shards'][0], rows=639)]), 'fewer than 640'),
                        (dict(rows_sha256='bb' * 32), 'rows file'), (dict(caps=dict(prompt=2048, response=16384)), 'caps'),
                        (dict(text_only=True), 'text-only'), (dict(shards=[]), 'no shards'), (dict(rows_out=700), 'sum')]:
      with self.assertRaisesRegex(ValueError, why):
        dc.check_report(dict(report, **change), rows_sha, 640, 3072, 16384)
    # a train-*.parquet beside the listed shards that report.json does not list (an earlier build's leftover)
    (tmp / 'train-00007.parquet').write_bytes(b'stale shard')
    with self.assertRaisesRegex(ValueError, 'not listed'):
      dc.check_shards(report, tmp)
    (tmp / 'train-00007.parquet').unlink()
    (tmp / 'notes.txt').write_text('other files do not matter')
    dc.check_shards(report, tmp)
    (tmp / 'train-00000.parquet').write_bytes(b'changed')
    with self.assertRaisesRegex(ValueError, 'sha256'):
      dc.check_shards(report, tmp)
    root = 'gs' + '://bucket/exp/data/gate-k'
    marker = dict(dir=root + '/a-slice-20261206T000000Z', report=report, report_sha256='cc' * 32)
    self.assertEqual(dc.check_marker(marker, rows_sha, root, 640, 3072, 16384), marker['dir'])
    for bad in (root + '/a/b', root + '-other/a', root + '/../x', 'gs' + '://other/exp/data/gate-k/a'):
      with self.assertRaises(ValueError):
        dc.check_marker(dict(marker, dir=bad), rows_sha, root, 640, 3072, 16384)

  def test_base_marker(self):
    bm = load('base_marker')
    pin = json.loads((HERE / 'snapshot-24548b62.json').read_text())
    self.assertEqual(pin['revision'], d.MODEL_REVISION)
    self.assertEqual(sorted(n for n in pin['files'] if n.endswith('.safetensors')),
                     ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'])
    root = 'gs' + '://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-multimodal-mtabc'
    items = root + '/a-t1v-n-1-20261206T000000Z/0/items'
    measure = dict(wall_s=540, rss_peak_gb=161.2, host_used_peak_gb=170.0, mem_total_gb=440.0)
    settings = 'model_name=gemma4-26b use_multimodal=true scan_layers=false save_dtype=bfloat16 lazy_load_tensors=false'
    marker = bm.make(pin, items, FAKE_MT, measure, 'host-w-0', settings, ['use_multimodal=true'])
    self.assertEqual(bm.check(marker, pin, root, settings), items)
    self.assertEqual((marker['use_multimodal'], marker['rss_peak_gb'], marker['convert_s']), (True, 161.2, 540))
    self.assertEqual(marker['settings'], dict(model_name='gemma4-26b', use_multimodal='true', scan_layers='false',
                                              save_dtype='bfloat16', lazy_load_tensors='false'))
    for change in (dict(use_multimodal=False), dict(revision='0' * 40), dict(items=root + '/0/items'),
                   dict(items=root.replace('multimodal-mtabc', 'v5p16-a2') + '/a/0/items'),
                   dict(snapshot_files=dict(pin['files'], **{'config.json': '0' * 64})),
                   dict(settings=dict(marker['settings'], scan_layers='true')),          # another kind of conversion
                   dict(settings=None)):                                                # a marker from before settings
      with self.assertRaises(ValueError):
        bm.check(dict(marker, **change), pin, root, settings)
    # the reuse check compares the settings: a base converted another way is refused whatever --base-tag names it
    for other in (settings.replace('save_dtype=bfloat16', 'save_dtype=float32'), settings + ' checkpoint_storage_use_ocdbt=false'):
      with self.assertRaisesRegex(ValueError, 'other settings'):
        bm.check(marker, pin, root, other)
    for bad in ('model_name=gemma4-26b use_multimodal=false', 'use_multimodal=true', 'model_name=gemma4-26b use_multimodal=true x'):
      with self.assertRaises(ValueError):
        bm.parse_settings(bad)
    # host/common.sh's settings are a multimodal conversion and name what base.sh passes to the converter
    got = subprocess.run(['bash', '-c', f'S0_ROOT=/nonexistent . "{HERE}/host/common.sh"; echo "$S0_BASE_SETTINGS"'],
                         capture_output=True, text=True, check=False).stdout.strip()
    parsed = bm.parse_settings(got)
    self.assertEqual((parsed['use_multimodal'], parsed['scan_layers'], parsed['save_dtype'], parsed['lazy_load_tensors'],
                      parsed['eager_load_method']), ('true', 'false', 'bfloat16', 'false', 'safetensors'))
    snap = load('snapshot')
    self.assertEqual(len(snap.mode_files(pin, 'full')), 8)
    self.assertEqual(sorted(snap.mode_files(pin, 'small')), ['config.json', 'generation_config.json', 'model.safetensors.index.json',
                                                             'processor_config.json', 'tokenizer.json', 'tokenizer_config.json'])

  def test_snapshot_fast_path_still_hashes_the_small_files(self):
    snap = load('snapshot')
    tmp = Path(tempfile.mkdtemp(prefix='s0snap-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    content = {'tokenizer.json': b'tokenizer', 'config.json': b'config', 'model-00001-of-00002.safetensors': b'weights-1'}
    for name, data in content.items():
      (tmp / name).write_bytes(data)
    files = {name: snap.sha256_file(tmp / name) for name in content}
    record = {n: dict(sha256=h, size=(tmp / n).stat().st_size, mtime_ns=(tmp / n).stat().st_mtime_ns) for n, h in files.items()}
    (tmp / '.complete-full').write_text(json.dumps(record))
    self.assertTrue(snap.complete(tmp, files, 'full'))
    self.assertFalse(snap.complete(tmp, dict(files, **{'config.json': '0' * 64}), 'full'))      # another pin

    def swap(name, data):   # the same size, the recorded mtime kept
      stat = (tmp / name).stat()
      (tmp / name).write_bytes(data)
      os.utime(tmp / name, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    swap('tokenizer.json', b'tokenizeR')
    self.assertFalse(snap.complete(tmp, files, 'full'))            # a small file is hashed on every call
    swap('tokenizer.json', b'tokenizer')
    self.assertTrue(snap.complete(tmp, files, 'full'))
    (tmp / 'config.json').write_bytes(b'config, longer')
    self.assertFalse(snap.complete(tmp, files, 'full'))            # size or mtime changed: everything is hashed again
    (tmp / 'config.json').write_bytes(b'config')
    (tmp / 'model-00001-of-00002.safetensors').unlink()
    self.assertFalse(snap.complete(tmp, files, 'full'))

  def test_golden_prompt_choice_and_pixel_layout(self):
    g = load('logits_golden')
    rows = [dict(id='c2', domain='chart_ocr', n_prompt=500), dict(id='c1', domain='chart_ocr', n_prompt=3000),
            dict(id='s1', domain='spatial_action', n_prompt=700), dict(id='c0', domain='chart_ocr', n_prompt=1900)]
    self.assertEqual([r['id'] for r in g.pick_rows(rows, 2048)], ['c0', 's1'])               # one per domain, first by id
    self.assertEqual([r['id'] for r in g.pick_rows(rows[:1] + rows[3:], 2048)], ['c0', 'c2'])  # one domain: two rows of it
    with self.assertRaises(g.GoldenError):
      g.pick_rows(rows[1:2], 2048)
    try:
      import numpy as np  # pylint: disable=import-outside-toplevel
    except ImportError:
      self.skipTest('numpy is not installed for the system python3')
    h, w, p = 32, 48, 16
    image = np.arange(h * w * 3, dtype=np.float32).reshape(h, w, 3)
    patches = image.reshape(h // p, p, w // p, p, 3).transpose(0, 2, 1, 3, 4).reshape((h // p) * (w // p), p * p * 3)
    np.testing.assert_array_equal(g.unpatchify(patches, h, w, p), image)           # the checker's own reshape
    np.testing.assert_array_equal(g.unpatchify(image.transpose(2, 0, 1), h, w, p), image)
    with self.assertRaises(g.GoldenError):
      g.unpatchify(patches[:-1], h, w, p)                                          # the processor resized again

  def test_golden_token_ids_are_built_as_training_builds_them(self):
    g = load('logits_golden')
    words = {'<bos>': 2, 'user': 10, 'question': 11, g.IMAGE_PLACEHOLDER: g.SOFT_TOKEN_ID, 'think': 20, 'answer': 21, '<eos>': 1}
    ids_of = lambda text: [words[w] for w in text.split()]

    class Lib:   # the tokenizers library, as the data builder used it
      def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return mock.Mock(ids=ids_of(text))
    calls = []

    def tokenize(example, tok, truncation, max_length, columns):   # input_pipeline_utils.tokenization's signature
      calls.append((dict(example), tok, truncation, max_length, list(columns)))
      return {c: ids_of(example[c]) for c in columns}

    def expand(ids):   # MaxText: the placeholder becomes begin, 280 soft tokens, end
      out = []
      for i in ids:
        out += [255999] + [g.SOFT_TOKEN_ID] * g.SOFT_TOKENS + [258882] if i == g.SOFT_TOKEN_ID else [i]
      return out
    prompt, response = f'<bos> user {g.IMAGE_PLACEHOLDER} question', 'think answer <eos>'
    p_ids, r_ids = g.training_ids('SFT', Lib(), 'row', prompt, response, expand, tokenize)
    self.assertEqual(r_ids, [20, 21, 1])
    self.assertEqual((p_ids[:3], p_ids[-2:], len(p_ids)), ([2, 10, 255999], [258882, 11], 3 + g.SOFT_TOKENS + 2))
    # the two columns went through the pipeline's own function, each on its own, untruncated: never one joined string
    self.assertEqual(calls, [(dict(prompt=prompt, response=response), 'SFT', False, None, ['prompt', 'response'])])
    # a prompt without a response (MaxText's test prompt) is a prompt only
    self.assertEqual(g.training_ids('SFT', Lib(), 'test', f'user {g.IMAGE_PLACEHOLDER}', '', expand, tokenize)[1], [])
    self.assertEqual(calls[-1][4], ['prompt'])
    # any difference is a failure: the two tokenizers disagree on a column, or the expansion is not 280 soft tokens
    shifted = lambda example, tok, truncation, max_length, columns: {c: ids_of(example[c]) + ([99] if c == 'response' else [])
                                                                    for c in columns}
    with self.assertRaisesRegex(g.GoldenError, 'response_ids_differ'):
      g.training_ids('SFT', Lib(), 'row', prompt, response, expand, shifted)
    with self.assertRaisesRegex(g.GoldenError, 'prompt_ids_differ'):
      g.training_ids('SFT', Lib(), 'row', prompt, response, expand,
                     lambda example, tok, t, m, columns: {c: [2] + ids_of(example[c]) for c in columns})
    with self.assertRaisesRegex(g.GoldenError, '280 image soft tokens'):
      g.training_ids('SFT', Lib(), 'row', prompt, response, lambda ids: list(ids), tokenize)
    self.assertEqual(g.first_difference([1, 2, 3], [1, 2, 3]), 'equal')
    self.assertIn('first difference at 2', g.first_difference([1, 2, 3, 4], [1, 2, 9, 4]))
    self.assertIn('lengths 2 and 3, first difference at 2', g.first_difference([1, 2], [1, 2, 3]))

  def test_golden_rows_come_only_from_listed_shards(self):
    g = load('logits_golden')
    tmp = Path(tempfile.mkdtemp(prefix='s0golden-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    for name in ('train-00000.parquet', 'train-00001.parquet', 'train-00009.parquet'):   # the last one is a leftover
      (tmp / name).write_bytes(b'x')
    (tmp / 'report.json').write_text(json.dumps(dict(shards=[dict(path='train-00000.parquet'), dict(path='train-00001.parquet')])))
    self.assertEqual([p.name for p in g.listed_shards(tmp)], ['train-00000.parquet', 'train-00001.parquet'])
    (tmp / 'train-00001.parquet').unlink()
    with self.assertRaisesRegex(g.GoldenError, 'missing'):
      g.listed_shards(tmp)
    (tmp / 'report.json').unlink()
    with self.assertRaisesRegex(g.GoldenError, 'report.json'):
      g.listed_shards(tmp)


def stand_in_step(path, body):
  """A stand-in host step script: sources the staged common.sh as the real steps do, then runs `body`."""
  Path(path).write_text('#!/usr/bin/env bash\n. "$(dirname "${BASH_SOURCE[0]}")/common.sh"\n' + body + '\n')
  return Path(path)


def unpack(tar, dest):
  dest.mkdir(parents=True, exist_ok=True)
  with tarfile.open(tar) as t:
    t.extractall(dest)
  return dest


class HostDispatchCase(unittest.TestCase):
  """The staged s0_host.sh end to end, with stand-ins for the metadata server, hostname and gcloud, and stand-in steps
  where a step's own work is not the subject (test_stage0_steps.py covers sft, export and serve)."""
  RUN = 's0-us-east5-v5p-32'
  KEY = '0123456789ab'

  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0host-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    rows = self.tmp / 'rows.parquet'
    rows.write_bytes(b'rows')
    self.files = d.stage_files(rows)
    self.bin = write_scripts(self.tmp / 'bin', {
        'curl': 'echo "projects/1/zones/${FAKE_ZONE:-us-east5-a}"',
        'hostname': 'echo "${FAKE_HOST:-t1v-n-abcd1234-w-0}"',
        'gcloud': 'echo "$*" >> "$FAKE_GCLOUD_LOG"\n'
                  'case "$1 $2" in\n'
                  '  "storage ls") if [ -n "${FAKE_LS:-}" ]; then printf "%s\\n" $FAKE_LS; else echo "ERROR: One or more URLs matched no objects." >&2; exit 1; fi;;\n'
                  '  "storage cp") if [ -n "${FAKE_EXISTS:-}" ]; then echo "ERROR: HTTPError 412: At least one of the pre-conditions you specified did not hold." >&2; exit 1; fi\n'
                  '                cat "$4" > "$FAKE_GCLOUD_LOG.put" 2> /dev/null; exit 0;;\n'
                  '  *) echo "ERROR: not found: 404" >&2; exit 1;;\n'
                  'esac'})
    self.logs = self.tmp / 'vero-s0' / 'runs' / self.RUN / 'logs'

  def staged(self, replace=None):
    """Unpack the driver's own stage tar (optionally with some files replaced) as a worker would hold it."""
    files = [(n, replace[n] if replace and n in replace else p) for n, p in self.files]
    text, h, _ = d.manifest(files)
    tar = d.build_stage(self.tmp / f'out-{h}', files, text, h)
    return unpack(tar, self.tmp / 'vero-s0' / 'files' / h)

  def run_host(self, dest, *args, **env):
    full = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", S0_ROOT=str(self.tmp / 'vero-s0'),
                FAKE_GCLOUD_LOG=str(self.tmp / 'gcloud.log'), S0_RUN=self.RUN, S0_BUCKET='rebecca_east5', S0_ACC='v5p-32',
                S0_HOSTS='4', S0_CHIPS='16')
    full.update(env)
    p = subprocess.run(['bash', str(dest / 's0_host.sh'), *args], capture_output=True, text=True, env=full, timeout=60, check=False)
    return p.returncode, p.stdout.strip().splitlines()

  def test_sft_export_serve_refuse_a_worker_without_the_runtime(self):
    # the three steps are written (test_stage0_steps.py covers their logic); here, with no runtime venv on the
    # stand-in worker, each must end in one S0_FAIL line before any bucket call
    dest = self.staged()
    for step in ('sft', 'export', 'serve'):
      rc, lines = self.run_host(dest, step, S0_STEP_KEY=self.KEY)
      self.assertEqual(rc, 1)
      self.assertTrue(lines[-1].startswith(f'S0_FAIL step={step} reason=no_runtime detail='), lines[-1])
      self.assertEqual(sum(l.startswith(('S0_DONE', 'S0_FAIL')) for l in lines), 1)       # exactly one final line
      self.assertTrue(lines[0].startswith(f'S0_PHASE step={step} phase=check worker=0 of=4 acc=v5p-32 bucket=rebecca_east5'))
      # the markers carry the launch's id ("manual" when no driver gave one)
      self.assertTrue((self.logs / f'{step}.manual.fail').exists() and not (self.logs / f'{step}.manual.done').exists())
    self.assertFalse((self.tmp / 'gcloud.log').exists())                                 # a failed step records nothing

  def test_the_worker_checks(self):
    dest = self.staged()
    cases = [(dict(FAKE_ZONE='europe-west4-a'), 'zone'), (dict(S0_BUCKET='rebecca_central1'), 'zone'),
             (dict(FAKE_ZONE='us-central1-b'), 'zone'), (dict(FAKE_HOST='controller'), 'hostname'),
             (dict(FAKE_HOST='t1v-n-abcd1234-w-5'), 'hostname'), (dict(S0_HOSTS='', S0_CHIPS=''), 'no_placement'),
             (dict(S0_CHIPS='18'), 'no_placement'), (dict(S0_STEP_KEY='xyz'), 'bad_key'), (dict(S0_RUN=''), 'no_run'),
             (dict(S0_RUN='../x'), 'no_run'), (dict(S0_STEP_LIMIT_S='soon'), 'bad_limit'), (dict(S0_ATTEMPT='a b'), 'bad_attempt'),
             (dict(S0_ACC='v6e-64', S0_HOSTS='16', S0_CHIPS='64', FAKE_HOST='t1v-n-abcd1234-w-16'), 'hostname')]
    for env, reason in cases:
      rc, lines = self.run_host(dest, 'sft', **env)
      self.assertEqual(rc, 1, env)
      self.assertTrue(lines[-1].startswith(f'S0_FAIL step=sft reason={reason}'), (env, lines[-1]))
    # the other slices pass the checks (and stop at the missing runtime): 8 workers, and worker 15 of 16
    for env in (dict(S0_ACC='v6e-32', S0_HOSTS='8', S0_CHIPS='32', FAKE_HOST='t1v-n-abcd1234-w-7'),
                dict(S0_ACC='v6e-64', S0_HOSTS='16', S0_CHIPS='64', FAKE_HOST='t1v-n-abcd1234-w-15')):
      rc, lines = self.run_host(dest, 'sft', FAKE_ZONE='us-central1-b', S0_BUCKET='rebecca_central1', **env)
      self.assertTrue(lines[-1].startswith('S0_FAIL step=sft reason=no_runtime'), lines[-1])
      self.assertIn(f"worker={env['FAKE_HOST'].rsplit('-', 1)[1]} of={env['S0_HOSTS']} acc={env['S0_ACC']}", lines[0])
    rc, lines = self.run_host(dest, 'train')
    self.assertEqual((rc, lines[-1]), (1, 'S0_FAIL step=train reason=unknown_step'))
    (dest / 'host' / 'sft.sh').write_text('#!/usr/bin/env bash\necho tampered\n')
    rc, lines = self.run_host(dest, 'sft')
    self.assertTrue(lines[-1].startswith('S0_FAIL step=sft reason=staged_files'))

  def test_a_step_never_records_itself_and_a_record_is_tied_to_its_attempt(self):
    done = stand_in_step(self.tmp / 'sft-done.sh', 's0_phase phase=train update=20\n'
                         's0_done loss_first=2.5 "loss_last=1.9 with space" micro_batch=1')
    dest = self.staged({'host/sft.sh': done})
    rc, lines = self.run_host(dest, 'sft', S0_STEP_KEY=self.KEY, S0_ATTEMPT='att1')
    self.assertEqual(rc, 0, lines)
    self.assertIn('S0_PHASE step=sft phase=train update=20', lines)
    line = f'S0_DONE step=sft loss_first=2.5 loss_last=1.9_with_space micro_batch=1 key={self.KEY}'
    self.assertEqual(lines[-1], line)                                    # worker 0's line carries the key, and no "recorded"
    self.assertEqual(d.parse_result(lines[-1])['loss_last'], '1.9_with_space')
    self.assertEqual(sorted(p.name for p in self.logs.glob('sft.*')),
                     ['sft.att1.checks', 'sft.att1.done', 'sft.att1.final', 'sft.att1.result'])
    self.assertFalse((self.tmp / 'gcloud.log').exists())                 # worker 0 finishing wrote nothing to the bucket
    # the driver's separate record call (after every worker reported S0_DONE): worker 0 stores that attempt's line once
    self.assertEqual(self.run_host(dest, 'record', 'sft', self.KEY, 'att1'), (0, [f'S0_RECORDED step=sft key={self.KEY} state=recorded']))
    log = (self.tmp / 'gcloud.log').read_text()
    self.assertIn('storage cp --if-generation-match=0', log)
    self.assertIn(f'rebecca_east5/gemma4-26b-a4b-vero-chart-spatial/stage0/{self.RUN}/state/sft-{self.KEY}.line', log)
    self.assertEqual((self.tmp / 'gcloud.log.put').read_text().strip(), line)
    self.assertEqual(self.run_host(dest, 'record', 'sft', self.KEY, 'att1', FAKE_EXISTS='1'),
                     (0, [f'S0_RECORDED step=sft key={self.KEY} state=kept']))
    # refused: another worker, an attempt that left no S0_DONE line here, another key, a wrong region, a bad step
    for args, env in [(('sft', self.KEY, 'att1'), dict(FAKE_HOST='t1v-n-abcd1234-w-2')), (('sft', self.KEY, 'att9'), {}),
                      (('sft', 'ba9876543210', 'att1'), {}), (('sft', self.KEY, 'att1'), dict(FAKE_ZONE='us-central1-b')),
                      (('train', self.KEY, 'att1'), {}), (('sft', 'xyz', 'att1'), {})]:
      rc, lines = self.run_host(dest, 'record', *args, **env)
      self.assertEqual((rc, lines[-1].split()[0]), (1, 'S0_RECORD_FAIL'), (args, env))
    # another worker's line has no key; without a key from the driver nobody's has
    rc, lines = self.run_host(dest, 'sft', S0_STEP_KEY=self.KEY, S0_ATTEMPT='att2', FAKE_HOST='t1v-n-abcd1234-w-2')
    self.assertEqual((rc, lines[-1]), (0, 'S0_DONE step=sft loss_first=2.5 loss_last=1.9_with_space micro_batch=1'))
    # a later launch that fails leaves its own markers; the earlier launch's .done does not stand in for it
    bad = self.staged({'host/sft.sh': stand_in_step(self.tmp / 'sft-oom.sh', 's0_fail out_of_memory "RESOURCE_EXHAUSTED on chip 2"')})
    rc, lines = self.run_host(bad, 'sft', S0_STEP_KEY=self.KEY, S0_ATTEMPT='att3')
    self.assertEqual((rc, lines[-1]), (1, 'S0_FAIL step=sft reason=out_of_memory detail=RESOURCE_EXHAUSTED_on_chip_2'))
    markers = sorted(p.name for p in self.logs.glob('sft.*') if p.suffix in ('.done', '.fail', '.final'))
    self.assertEqual(markers, ['sft.att1.done', 'sft.att1.final', 'sft.att2.done', 'sft.att2.final', 'sft.att3.fail'])
    self.assertEqual(self.run_host(bad, 'record', 'sft', self.KEY, 'att3')[0], 1)        # a failed launch is never recorded

  def test_the_worker_ends_a_step_and_its_checks_at_the_limit(self):
    hang = stand_in_step(self.tmp / 'sft-hang.sh', 's0_phase phase=train update=1\nsleep 60 & wait\ns0_done never=1')
    dest = self.staged({'host/sft.sh': hang})
    t0 = real_time.time()
    rc, lines = self.run_host(dest, 'sft', S0_STEP_LIMIT_S='3', S0_ATTEMPT='att1')
    self.assertLess(real_time.time() - t0, 30)            # the step ended on the worker; no controller was needed
    self.assertEqual((rc, lines[-1]), (1, 'S0_FAIL step=sft reason=host_deadline detail=ended_on_the_worker_after_its_limit_of_3s'))
    self.assertTrue((self.logs / 'sft.att1.fail').exists() and not (self.logs / 'sft.att1.done').exists())
    self.assertNotIn('infra', d.parse_result(lines[-1]))  # the driver does not rerun it
    quick = self.staged({'host/sft.sh': stand_in_step(self.tmp / 'sft-quick.sh', 's0_done ok=1')})
    rc, lines = self.run_host(quick, 'sft', S0_STEP_LIMIT_S='30', S0_ATTEMPT='att2')
    self.assertEqual((rc, lines[-1]), (0, 'S0_DONE step=sft ok=1'))      # under its limit nothing changes
    # the checks before the step are under the same limit: a metadata server that never answers does not hold the
    # dispatcher past it (the stand-in curl ignores its own timeout)
    write_scripts(self.tmp / 'slow', {'curl': 'sleep 60; echo "projects/1/zones/us-east5-a"'})
    t0 = real_time.time()
    rc, lines = self.run_host(quick, 'sft', S0_STEP_LIMIT_S='2', S0_ATTEMPT='att3', PATH=f"{self.tmp / 'slow'}:{self.bin}:{os.environ['PATH']}")
    self.assertLess(real_time.time() - t0, 30)
    self.assertEqual((rc, lines[-1]), (1, 'S0_FAIL step=sft reason=host_deadline detail=the_worker_checks_did_not_end_within_the_limit_of_2s'))
    self.assertTrue((self.logs / 'sft.att3.fail').exists())
    # the checks alone, as the dispatcher calls them
    p = subprocess.run(['bash', str(quick / 's0_host.sh'), 'sft', 'checks'], capture_output=True, text=True, timeout=60, check=False,
                       env=dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", S0_ROOT=str(self.tmp / 'vero-s0'), S0_RUN=self.RUN,
                                S0_BUCKET='rebecca_east5', S0_ACC='v5p-32', S0_HOSTS='4', S0_CHIPS='16', FAKE_ZONE='us-central1-b'))
    self.assertEqual((p.returncode, p.stdout.split()[0]), (1, 'zone'))

  def test_a_launch_the_driver_stopped_does_not_start(self):
    ran = self.tmp / 'ran'
    dest = self.staged({'host/sft.sh': stand_in_step(self.tmp / 'sft-mark.sh', f'touch {ran}\ns0_done ok=1')})
    self.logs.mkdir(parents=True)
    (self.logs / 'stop.att1').write_text('')              # slice_stop.sh wrote this before the launch got here
    rc, lines = self.run_host(dest, 'sft', S0_ATTEMPT='att1')
    self.assertEqual((rc, lines[-1]), (1, 'S0_FAIL step=sft reason=stopped detail=the_driver_stopped_this_launch_before_it_started'))
    self.assertFalse(ran.exists())                        # the step never ran
    self.assertTrue((self.logs / 'sft.att1.fail').exists())
    rc, lines = self.run_host(dest, 'sft', S0_ATTEMPT='att2')   # another launch of the run is not held back
    self.assertEqual((rc, lines[-1], ran.exists()), (0, 'S0_DONE step=sft ok=1', True))
    # the marker is looked at once more right before the step starts: a stop that lands while the checks run
    ran.unlink()
    write_scripts(self.tmp / 'stopping', {'curl': f'touch {self.logs}/stop.att3; echo "projects/1/zones/us-east5-a"'})
    rc, lines = self.run_host(dest, 'sft', S0_ATTEMPT='att3', PATH=f"{self.tmp / 'stopping'}:{self.bin}:{os.environ['PATH']}")
    self.assertEqual((rc, d.parse_result(lines[-1])['reason'], ran.exists()), (1, 'stopped', False))

  def test_a_step_sees_no_inherited_overrides_or_tokens(self):
    other = 'gs' + '://rebecca_europe_west4/x'
    show = stand_in_step(self.tmp / 'sft-env.sh', 's0_done "cache=${M_JAX_CACHE_DIR:-unset}" "out=${M_BASE_OUTPUT_DIRECTORY:-unset}" '
                         '"hf=${HF_TOKEN:-unset}" "implicit=${HF_HUB_DISABLE_IMPLICIT_TOKEN:-unset}" "local=${S0_JAX_CACHE##*/runs/}" '
                         '"attempt=$S0_ATTEMPT"')
    dest = self.staged({'host/sft.sh': show})
    rc, lines = self.run_host(dest, 'sft', M_JAX_CACHE_DIR=other, M_BASE_OUTPUT_DIRECTORY=other, HF_TOKEN='hf_secret', S0_ATTEMPT='att1')
    self.assertEqual((rc, lines[-1]), (0, f'S0_DONE step=sft cache=unset out=unset hf=unset implicit=1 local={self.RUN}/work/jax-cache attempt=att1'))

  def test_state_reads_one_line(self):
    dest = self.staged()
    rc, lines = self.run_host(dest, 'state')
    self.assertEqual((rc, lines), (0, [f'S0_STATE run={self.RUN} objs=']))
    prefix = 'gs' + f'://rebecca_east5/gemma4-26b-a4b-vero-chart-spatial/stage0/{self.RUN}/state/'
    listing = f'{prefix}sft-ba9876543210.line {prefix}logits-0123456789ab.line {prefix}notes.txt'
    rc, lines = self.run_host(dest, 'state', FAKE_LS=listing)
    self.assertEqual((rc, lines), (0, [f'S0_STATE run={self.RUN} objs=logits-0123456789ab,sft-ba9876543210']))
    self.assertEqual(d.parse_state(lines[0], self.RUN), {'logits-0123456789ab', 'sft-ba9876543210'})
    self.assertIn(f'storage ls {prefix}', (self.tmp / 'gcloud.log').read_text())
    rc, lines = self.run_host(dest, 'state', FAKE_ZONE='us-central1-b')
    self.assertEqual(rc, 1)
    self.assertTrue(lines[-1].startswith('S0_STATE_FAIL'))


# A stand-in for gcloud: `compute tpus tpu-vm ssh|scp` run the same command or copy locally, once per worker, each
# worker in its own directory (its HOME; the remote root in the command is rewritten to it), and `storage` works on a
# directory with create-once semantics. Nothing leaves this machine.
FAKE_GCLOUD = r'''
set -u
if [ "${1:-} ${2:-} ${3:-}" = "compute tpus tpu-vm" ]; then
  sub=$4; shift 4
  worker=all; cmd=''; paths=()
  for a in "$@"; do
    case $a in --worker=*) worker=${a#--worker=};; --command=*) cmd=${a#--command=};; --*) ;; *) paths+=("$a");; esac
  done
  if [ "$worker" = all ]; then ws=$(seq 0 $((FAKE_WORKERS - 1))); else ws=$worker; fi
  rc=0
  for w in $ws; do
    root=$FAKE_ROOT/w$w
    mkdir -p "$root"
    if [ "$sub" = ssh ]; then
      FAKE_HOST=t1v-n-fake0001-w-$w HOME=$root bash -c "${cmd//$S0_REMOTE_ROOT/$root/vero-s0}" || rc=$?
    else
      n=${#paths[@]}; dest=${paths[$((n - 1))]#*:}; dest=${dest//$S0_REMOTE_ROOT/$root/vero-s0}
      cp "${paths[@]:0:$((n - 1))}" "$dest" || rc=$?
    fi
  done
  exit $rc
fi
if [ "${1:-}" = storage ]; then
  loc() { echo "$FAKE_BUCKETS/${1#gs://}"; }
  case $2 in
    ls) p=$(loc "$3"); p=${p%/}
        if compgen -G "$p/*" > /dev/null; then for f in "$p"/*; do echo "gs://${f#"$FAKE_BUCKETS"/}"; done
        else echo "ERROR: (gcloud.storage.ls) One or more URLs matched no objects." >&2; exit 1; fi;;
    objects) if [ -n "${FAKE_DESCRIBE_ERR:-}" ]; then echo "ERROR: (gcloud.storage.objects.describe) $FAKE_DESCRIBE_ERR" >&2; exit 1; fi
             if [ -f "$(loc "$4")" ]; then echo "$4"; else echo "ERROR: (gcloud.storage.objects.describe) $4 not found: 404." >&2; exit 1; fi;;
    cat) cat "$(loc "$3")";;
    cp) shift 2; once=0
        if [ "$1" = --if-generation-match=0 ]; then once=1; shift; fi
        n=$#; dst=${@:n:1}
        for s in "${@:1:n-1}"; do   # each source: a local file, an object, or every object under a prefix (.../*)
          case $s in gs://*/\*) found=("$(loc "${s%/\*}")"/*);; gs://*) found=("$(loc "$s")");; *) found=("$s");; esac
          for f in "${found[@]}"; do
            if [ ! -f "$f" ]; then echo "ERROR: (gcloud.storage.cp) The following URLs matched no objects or files: $s" >&2; exit 1; fi
            case $dst in gs://*/) t=$(loc "$dst")$(basename "$f");; gs://*) t=$(loc "$dst");; */) t=$dst$(basename "$f");; *) t=$dst;; esac
            if [ $once = 1 ] && [ -e "$t" ]; then
              echo "ERROR: HTTPError 412: At least one of the pre-conditions you specified did not hold." >&2; exit 1
            fi
            mkdir -p "$(dirname "$t")"; cp "$f" "$t"
          done
        done;;
    *) echo "unsupported: $*" >&2; exit 2;;
  esac
  exit 0
fi
echo "unsupported: $*" >&2; exit 2
'''


# A stand-in for the runtime venv's python (the stand-in pipeline.sh puts it where the venv's python would be): each
# caller is recognised by its arguments and gets the files and lines the real program would leave (a snapshot, a
# converted checkpoint's commit record, a built parquet with its report, golden logits with their meta, a checker log).
# FAKE_* variables bend one answer for a test.
FAKE_PYTHON = r'''
echo "$*" >> "$FAKE_PY_LOG"
case " $* " in
  *" -c "*importlib.metadata*) echo 5.15.1;;
  *snapshot.py*)   # -I snapshot.py PIN DIR MODE
    mkdir -p "$4"; echo tokenizer > "$4/tokenizer.json"
    if [ "${FAKE_SNAPSHOT_RC:-0}" != 0 ]; then echo "SNAPSHOT_FAIL download of the repo: ReadTimeout"; exit "$FAKE_SNAPSHOT_RC"; fi
    echo "SNAPSHOT_READY mode=$5 stand-in";;
  *maxtext.checkpoint_conversion.to_maxtext*)
    for a in "$@"; do case $a in base_output_directory=*) out=${a#base_output_directory=};; esac; done
    d=$FAKE_BUCKETS/${out#gs://}/0
    mkdir -p "$d/items"; echo ok > "$d/commit_success.txt"; echo meta > "$d/items/_CHECKPOINT_METADATA"
    echo "Conversion complete";;
  *build_sft_parquet.py*)   # -I builder ROWS PROMPTS TOKENIZER OUT --max-prompt-tokens P --max-response-tokens R --min-rows M
    mkdir -p "$6"; echo shard > "$6/train-00000.parquet"
    python3 - "$3" "$6" "$8" "${10}" "${FAKE_ROWS_OUT:-697}" << 'PY'
import hashlib, json, sys
rows, out, p, r, kept = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
report = dict(rows_in=704, rows_out=kept, text_only=False, dropped={'prompt over the token cap': 704 - kept}, kept_by_source={},
              max_prompt_tokens=p - 5, max_response_tokens=r - 9, max_total_tokens=p + r - 100, caps=dict(prompt=p, response=r),
              rows_sha256=sha(rows), system_prompt_sha256='0' * 64,
              shards=[dict(path='train-00000.parquet', rows=kept, sha256=sha(out + '/train-00000.parquet'))])
json.dump(report, open(out + '/report.json', 'w'))
print(json.dumps({k: v for k, v in report.items() if k != 'shards'}))
PY
    [ "${FAKE_ROWS_OUT:-697}" -ge "${12}" ] || exit 2;;
  *logits_golden.py*)
    while [ $# -gt 0 ]; do case $1 in --out) o=$2;; --meta) me=$2;; --max-len) ml=$2;; esac; shift; done
    echo golden-logits > "$o"
    python3 - "$o" "$me" "$ml" "${FAKE_GOLDEN_IDS:-sft_pipeline}" << 'PY'
import hashlib, json, sys
o, me, ml, ids = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ps = [dict(name='maxtext_test', tokens=288, full_tokens=288, prompt_tokens=288, truncated=False, ids=ids, pix_maxdiff=0.0),
      dict(name='chart_row', tokens=930, full_tokens=930, prompt_tokens=610, truncated=False, ids=ids, pix_maxdiff=1e-07),
      dict(name='spatial_row', tokens=ml, full_tokens=5000, prompt_tokens=700, truncated=True, ids=ids, pix_maxdiff=0.0)]
json.dump(dict(prompts=ps, max_len=ml, pickle_sha256=hashlib.sha256(open(o, 'rb').read()).hexdigest(), seconds=600), open(me, 'w'))
PY
    echo "GOLDEN n=3";;
  *tests.utils.forward_pass_logit_checker*|*host/logits_check.py*)
    att=$(printf '%s\n' "$@" | sed -n 's/^attention=//p'); thr=$(printf '%s\n' "$@" | sed -n 's/^--max_kl_div=//p')
    if [ "${FAKE_CRASH:-}" = "$att" ]; then echo "jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: out of memory on chip 2"; exit 1; fi
    if [ "$att" = dot_product ]; then vals=${FAKE_KL_DOT:-0.001 0.002 0.004}; else vals=${FAKE_KL_FLASH:-0.01 0.2 0.05}; fi
    i=0
    for v in $vals; do
      echo "--- Comparing forward pass for golden data index: $i ---"
      echo " max KL divergence = $v at index 7, the corresponding token id is 9"
      echo "I1207 checker.py:1] S0KL index=$i n_text=300 n_image=281 text_max=$v text_mean=${FAKE_TEXT_MEAN:-0.0001} text_top1=0.9900 image_max=17.5 argmax_pos=7 argmax_tok=9 finite_all=1 pre_image_max=${FAKE_PRE:-0.0002} eoi_kl=0.0003"
      case " ${FAKE_EMB_MISSING:-} " in *" $i "*) emb="$i:error_JaxRuntimeError";; *) emb="$i:cos0.99999$i/rel0.00$((i + 1))/nr1.0000/in0.00$((i + 1))/txt0.002";; esac
      echo "I1207 checker.py:1] S0EMB index=$i n_soft=280 pix_maxdiff=0 feat_maxabs=0.002 embedding_scale=1 embedding_norm=0 summary=$emb"
      if ! python3 -c "import sys; sys.exit(0 if float('$v') < float('$thr') else 1)"; then
        echo "AssertionError: KL divergence values exceed the specified threshold of $thr. Max divergence: $v"; exit 1
      fi
      i=$((i + 1))
    done;;
  *" - "*)   # a script on stdin: setup's package check (no argument) and its import check (the MaxText tree)
    cat > /dev/null
    if [ $# -ge 2 ]; then
      echo "jax=0.11.0 jaxlib=0.11.0 libtpu=0.0.40 flax=0.12.8 torch=2.9.0 transformers=5.15.1 tokenizers=0.22.1 datasets=4.0.0 pyarrow=21.0.0 pillow=11.0.0 huggingface_hub=1.0.0 safetensors=0.6.0"
    else echo "${FAKE_MISSING:-}"; fi;;
  *) echo "stand-in python: unexpected $*" >&2; exit 97;;
esac
'''


class HostStepsCase(unittest.TestCase):
  """The four launcher steps (setup, base, data, logits) end to end on one stand-in worker: the real s0_host.sh and
  host/*.sh from the driver's own staged file set (with a stand-in runtime bundle), FAKE_PYTHON as the runtime's python
  and FAKE_GCLOUD's directory as the bucket."""
  RUN = 's0-us-east5-v5p-32'
  KEY = '0123456789ab'
  EXP = 'gemma4-26b-a4b-vero-chart-spatial'

  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0steps-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    rows = self.tmp / 'rows.parquet'
    rows.write_bytes(b'gate rows')
    self.mt_sha = fake_bundle(self.tmp / 'bundle')
    files = d.stage_files(rows, self.tmp / 'bundle')
    text, h, _ = d.manifest(files)
    self.home = self.tmp / 'home'
    self.root = self.home / 'vero-s0'
    self.staged = unpack(d.build_stage(self.tmp / 'out', files, text, h), self.root / 'files' / h)
    self.rt = self.root / 'runtime'
    bin_dir = write_scripts(self.tmp / 'bin', {
        'curl': 'echo "projects/1/zones/${FAKE_ZONE:-us-east5-a}"', 'hostname': 'echo "${FAKE_HOST:-t1v-n-fake0001-w-0}"',
        'ls': 'if [ "$*" = /dev/vfio ]; then printf "%s\\n" 0 1 2 3; else exec /bin/ls "$@"; fi', 'gcloud': FAKE_GCLOUD})
    write_scripts(self.home / '.local' / 'bin', {'uv': 'echo "$*" >> "$FAKE_UV_LOG"; echo "${FAKE_UV_MSG:-}"; exit "${FAKE_UV_RC:-0}"'})
    write_scripts(self.tmp / 'py', {'python': FAKE_PYTHON})
    self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(self.home), S0_RT_BASE=str(self.rt),
                    FAKE_PYTHON_SRC=str(self.tmp / 'py' / 'python'), FAKE_BUCKETS=str(self.tmp / 'buckets'),
                    FAKE_PY_LOG=str(self.tmp / 'python.log'), FAKE_UV_LOG=str(self.tmp / 'uv.log'), S0_RUN=self.RUN,
                    S0_BUCKET='rebecca_east5', S0_ACC='v5p-32', S0_HOSTS='4', S0_CHIPS='16', S0_MT_SHA=self.mt_sha,
                    S0_BASE_TAG='mt-test', S0_LOGIT_WEIGHT_DTYPE='float32', S0_KL_GATE='0.03')
    self.bucket = self.tmp / 'buckets' / 'rebecca_east5'
    self.base_root = self.bucket / 'afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-multimodal-mt-test'

  def step(self, name, **env):
    p = subprocess.run(['bash', str(self.staged / 's0_host.sh'), name], capture_output=True, text=True,
                       env=dict(self.env, **env), timeout=120, check=False)
    lines = p.stdout.strip().splitlines()
    self.assertEqual(sum(l.startswith(('S0_DONE', 'S0_FAIL')) for l in lines), 1, p.stdout + p.stderr)
    return d.parse_result(lines[-1]), lines

  def runtime(self):
    r, lines = self.step('setup')
    self.assertEqual(r['status'], 'DONE', lines)

  def calls(self, needle):
    log = self.tmp / 'python.log'
    return [l for l in log.read_text().splitlines() if needle in l] if log.exists() else []

  def test_setup_builds_its_own_runtime_from_the_staged_bundle(self):
    self.assertEqual(self.step('base')[0]['reason'], 'no_runtime')       # nothing runs before the setup step
    r, lines = self.step('setup')
    self.assertEqual((r['status'], r['worker'], r['acc'], r['chips'], r['runtime'], r['installed'], r['tokenizers']),
                     ('DONE', '0', 'v5p-32', '4', 'built', 'none', '0.22.1'), lines)
    self.assertTrue(int(r['mem_total_gb']) > 0 and int(r['cpus']) > 0)
    # stage 0's own directory, laid out from the staged bundle and built by tpu-parity's pipeline as a child of the step
    calls = self.rt / 'logs' / 'pipeline.calls'
    self.assertEqual(calls.read_text().splitlines(), ['setup-base setup-vllm'])
    for rel in ('src/maxtext/src/maxtext/configs/base.yml', 'src/maxtext/tests/utils/forward_pass_logit_checker.py',
                'src/olmicro-plugin/plugin.py', 'src/tunix/tunix/__init__.py', 'src/tpu_inference-0.0.0.post2.tar.gz',
                'src/patches/tpu_inference.py', 'tools/host_setup.sh', 'tools/pipeline.sh', '.bundle'):
      self.assertTrue((self.rt / rel).is_file(), rel)
    self.assertFalse((self.home / 'olmicro-parity').exists())            # another workload's runtime directory is not used
    self.assertFalse((self.tmp / 'uv.log').exists())
    # again, as on every later launch: the trees are kept, and the pipeline (quick by its own .done files) is asked again
    (self.rt / 'src' / 'maxtext' / 'left-by-the-first-run').write_text('x')
    r, _ = self.step('setup')
    self.assertEqual((r['status'], r['runtime']), ('DONE', 'kept'))
    self.assertTrue((self.rt / 'src' / 'maxtext' / 'left-by-the-first-run').exists())
    self.assertEqual(len(calls.read_text().splitlines()), 2)
    # a runtime built from another bundle is laid out again
    (self.rt / '.bundle').write_text('0' * 16 + '\n')
    r, _ = self.step('setup')
    self.assertEqual((r['status'], r['runtime']), ('DONE', 'built'))
    self.assertFalse((self.rt / 'src' / 'maxtext' / 'left-by-the-first-run').exists())
    r, _ = self.step('setup', FAKE_MISSING='tokenizers>=0.22')          # the builder's requirement, transformers kept in place
    self.assertEqual((r['status'], r['installed']), ('DONE', 'tokenizers>=0.22'))
    self.assertIn('tokenizers>=0.22 transformers==5.15.1', (self.tmp / 'uv.log').read_text())
    # a package install that fails on the network is marked for a rerun; one that cannot be resolved is not
    r, _ = self.step('setup', FAKE_MISSING='datasets', FAKE_UV_RC='1',
                     FAKE_UV_MSG='error: Failed to fetch `https://pypi.org/simple/datasets/`: connection reset by peer')
    self.assertEqual((r['status'], r['reason'], r['infra']), ('FAIL', 'deps_download', '1'))
    r, _ = self.step('setup', FAKE_MISSING='datasets', FAKE_UV_RC='1',
                     FAKE_UV_MSG='No solution found when resolving dependencies: datasets needs transformers>=6 and you require transformers==5.15.1')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'deps_install'))
    self.assertNotIn('infra', r)
    r, _ = self.step('setup', FAKE_MISSING='datasets', FAKE_UV_RC='1')   # no reason given: not rerun either
    self.assertEqual((r['status'], r['reason'], r.get('infra')), ('FAIL', 'deps_install', None))
    # the runtime build itself: a download error is marked for a rerun, anything else is a plain failure
    r, _ = self.step('setup', FAKE_PIPELINE_RC='1', FAKE_PIPELINE_MSG='error: Failed to download `jax==0.11.0`')
    self.assertEqual((r['status'], r['reason'], r['infra']), ('FAIL', 'runtime_download', '1'))
    r, _ = self.step('setup', FAKE_PIPELINE_RC='1')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'runtime_setup'))
    self.assertNotIn('infra', r)
    self.assertIn('AssertionError', r['detail'])
    r, _ = self.step('setup', S0_MT_SHA='0' * 64)
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'bundle_mismatch'))
    self.assertNotIn('infra', r)
    r, _ = self.step('setup', S0_ACC='v6e-32', S0_HOSTS='8', S0_CHIPS='24')   # 3 chips per worker expected, 4 found
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'chips'))
    r, _ = self.step('setup', S0_ACC='v6e-64', S0_HOSTS='16', S0_CHIPS='64', FAKE_HOST='t1v-n-fake0001-w-15')
    self.assertEqual((r['status'], r['worker'], r['acc'], r['chips']), ('DONE', '15', 'v6e-64', '4'))   # worker 15 of 16
    self.assertFalse(self.bucket.exists())                               # setup never touches the bucket

  def test_base_converts_once_and_is_verified_on_every_launch(self):
    self.runtime()
    r, lines = self.step('base', S0_STEP_KEY=self.KEY)
    root = 'gs' + '://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-multimodal-mt-test'
    self.assertEqual((r['status'], r['role'], r['key'], r['maxtext']), ('DONE', 'converter', self.KEY, self.mt_sha[:12]), lines)
    self.assertNotIn('state', r)                                         # the step records nothing about itself
    self.assertRegex(r['items'], '^' + root + r'/a-t1v-n-fake0001-\d{8}T\d{6}Z-[0-9a-f]{8}/0/items$')
    for field in ('convert_s', 'rss_peak_gb', 'host_used_peak_gb', 'mem_total_gb', 'download_s', 'wall_s'):
      self.assertRegex(r[field], r'^\d+(\.\d+)?$', field)                # host RAM peak and wall time are in the line
    self.assertTrue(any(l.startswith('S0_PHASE step=base phase=convert attempt=a-') for l in lines))
    call = self.calls('to_maxtext')
    self.assertEqual(len(call), 1)
    for arg in ('model_name=gemma4-26b', 'use_multimodal=true', 'scan_layers=false', '--lazy_load_tensors=false',
                '--eager_load_method=safetensors', '--save_dtype=bfloat16', '--simulated_cpu_devices_count=16',
                'checkpoint_storage_use_ocdbt=false', 'checkpoint_storage_use_zarr3=false', f"base_output_directory={r['items'][:-8]}",
                f'jax_cache_dir={self.root}/runs/{self.RUN}/work/jax-cache', '/snapshot/gemma-4-26B-A4B-24548b62'):
      self.assertIn(arg, call[0])
    marker_path = self.base_root / 'CONVERTED.json'
    marker = json.loads(marker_path.read_text())
    pin = json.loads((HERE / 'snapshot-24548b62.json').read_text())
    self.assertEqual((marker['items'], marker['use_multimodal'], marker['snapshot_files'], marker['maxtext_tarball_sha256']),
                     (r['items'], True, pin['files'], self.mt_sha))
    self.assertIn('use_multimodal=true', marker['converter_args'])
    self.assertEqual((marker['settings']['save_dtype'], marker['settings']['scan_layers'], marker['settings']['use_multimodal']),
                     ('bfloat16', 'false', 'true'))                      # how it was converted is in the marker
    # only the multimodal base's prefix was written: no text-only base, and no state of the run
    self.assertEqual(sorted(p.name for p in (self.bucket / 'afterpretraining/gemma4-26b-a4b').iterdir()),
                     ['base-maxtext-24548b62-multimodal-mt-test'])
    self.assertFalse((self.bucket / self.EXP).exists())
    # every later launch (a new claim, another worker): the finished conversion is checked and used, never redone
    again, _ = self.step('base', S0_STEP_KEY='ba9876543210')
    self.assertEqual((again['role'], again['items'], again['rss_peak_gb']), ('existing', r['items'], r['rss_peak_gb']))
    other, _ = self.step('base', FAKE_HOST='t1v-n-fake0001-w-3', S0_ROOT=str(self.tmp / 'worker3'))
    self.assertEqual((other['role'], other['items']), ('existing', r['items']))
    self.assertNotIn('key', other)
    self.assertTrue((self.tmp / 'worker3' / 'runs' / self.RUN / 'work' / 'snapshot' / 'gemma-4-26B-A4B-24548b62' / 'tokenizer.json').is_file())
    self.assertEqual(len(self.calls('to_maxtext')), 1)
    # a marker of a text-only conversion, or of one made with other settings (a --base-tag naming another kind of
    # conversion), is refused, not used and not replaced
    for change, why in [(dict(use_multimodal=False), 'not_a_multimodal'),
                        (dict(settings=dict(marker['settings'], scan_layers='true')), 'converted_with_other_settings')]:
      marker_path.write_text(json.dumps(dict(marker, **change)))
      bad, _ = self.step('base', S0_ROOT=str(self.tmp / 'worker4'))
      self.assertEqual((bad['status'], bad['reason']), ('FAIL', 'base_marker'))
      self.assertIn(why, bad['detail'])
    # a marker whose checkpoint is no longer there is not honoured either
    marker_path.write_text(json.dumps(marker))
    self.assertEqual(self.step('base', S0_ROOT=str(self.tmp / 'worker5'))[0]['status'], 'DONE')
    # the commit record alone is not enough: the checkpoint's own metadata must be there, as for a fresh conversion
    meta = next(self.base_root.glob('a-*/0/items/_CHECKPOINT_METADATA'))
    meta.rename(meta.with_name('moved'))
    emptied, _ = self.step('base', S0_ROOT=str(self.tmp / 'worker6'))
    self.assertEqual((emptied['status'], emptied['reason']), ('FAIL', 'base_marker'))
    self.assertIn('HOLD:_no_checkpoint_metadata', emptied['detail'])
    meta.with_name('moved').rename(meta)
    self.assertEqual(self.step('base', S0_ROOT=str(self.tmp / 'worker6'))[0]['status'], 'DONE')
    next(self.base_root.glob('a-*/0/commit_success.txt')).unlink()
    gone, _ = self.step('base', S0_ROOT=str(self.tmp / 'worker7'))
    self.assertEqual((gone['status'], gone['reason']), ('FAIL', 'base_marker'))
    self.assertIn('HOLD:_no_commit_record', gone['detail'])
    self.assertEqual(len(self.calls('to_maxtext')), 1)

  def test_base_download_failure_is_marked_infra(self):
    self.runtime()
    r, _ = self.step('base', FAKE_SNAPSHOT_RC='4')
    self.assertEqual((r['status'], r['reason'], r['infra']), ('FAIL', 'snapshot_download', '1'))
    r, _ = self.step('base', FAKE_SNAPSHOT_RC='3')                       # a hash mismatch or a short disk: not rerun
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'snapshot'))
    self.assertNotIn('infra', r)
    r, _ = self.step('base', S0_BUCKET='rebecca_central1')               # the wrong region's bucket never gets this far
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'zone'))
    self.assertFalse((self.tmp / 'buckets').exists())

  def test_data_builds_once_and_every_worker_keeps_exactly_the_listed_shards(self):
    self.runtime()
    r, _ = self.step('data', S0_STEP_KEY=self.KEY)
    self.assertEqual((r['status'], r['role'], r['rows_in'], r['rows_out'], r['shards']), ('DONE', 'builder', '704', '697', '1'))
    self.assertEqual((r['max_prompt_tokens'], r['max_response_tokens'], r['max_total_tokens']), ('3067', '16375', '19356'))
    self.assertRegex(r['dir'], r'^gs://rebecca_east5/gemma4-26b-a4b-vero-chart-spatial/data/gate-[0-9a-f]{12}-[0-9a-f]{12}/a-t1v-n-fake0001-')
    call = self.calls('build_sft_parquet.py')
    self.assertEqual(len(call), 1)
    self.assertIn('--max-prompt-tokens 3072 --max-response-tokens 16384 --min-rows 640', call[0])
    self.assertIn('/tokenizer.json ', call[0])
    key = r['dir'].split('/data/')[1].split('/')[0]
    self.assertTrue(key.startswith('gate-' + d.sha256_file(self.staged / 'rows' / 'gate-rows.parquet')[:12] + '-'))
    self.assertTrue((self.bucket / self.EXP / 'data' / key / 'DATA.json').is_file())
    self.assertFalse((self.bucket / self.EXP / 'stage0').exists())      # the step records nothing about itself
    # another worker downloads it in-region and checks the shard against report.json; nothing is built twice
    other, _ = self.step('data', FAKE_HOST='t1v-n-fake0001-w-2', S0_ROOT=str(self.tmp / 'worker2'))
    self.assertEqual((other['status'], other['role'], other['rows_out'], other['dir']), ('DONE', 'existing', '697', r['dir']))
    local = self.tmp / 'worker2' / 'runs' / self.RUN / 'work' / 'data' / key
    self.assertEqual(sorted(p.name for p in local.iterdir()), ['DATA.json', 'report.json', 'train-00000.parquet'])
    self.assertEqual(len(self.calls('build_sft_parquet.py')), 1)
    # a shard report.json does not list (left in the directory by something else) does not survive the next launch
    (local / 'train-00009.parquet').write_text('stale')
    again, _ = self.step('data', FAKE_HOST='t1v-n-fake0001-w-2', S0_ROOT=str(self.tmp / 'worker2'))
    self.assertEqual((again['status'], again['role']), ('DONE', 'existing'))
    self.assertEqual(sorted(p.name for p in local.iterdir()), ['DATA.json', 'report.json', 'train-00000.parquet'])
    # a shard that changed in the bucket is refused
    shard = next((self.bucket / self.EXP / 'data' / key).glob('a-*/train-00000.parquet'))
    shard.write_text('tampered')
    bad, _ = self.step('data', FAKE_HOST='t1v-n-fake0001-w-1', S0_ROOT=str(self.tmp / 'worker1'))
    self.assertEqual((bad['status'], bad['reason']), ('FAIL', 'data_marker'))
    self.assertIn('hash_check', bad['detail'])

  def test_data_fails_below_640_rows(self):
    self.runtime()
    r, _ = self.step('data', FAKE_ROWS_OUT='639')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'too_few_rows'))
    self.assertNotIn('infra', r)
    self.assertEqual(list((self.tmp / 'buckets').rglob('DATA.json')), [])     # nothing was uploaded or marked

  def test_logits_gate_flash_and_measurement(self):
    self.assertEqual(self.step('logits')[0]['reason'], 'no_runtime')
    self.runtime()
    self.assertEqual(self.step('logits')[0]['reason'], 'base_missing')         # needs the base and the data first
    self.assertEqual(self.step('base')[0]['status'], 'DONE')
    self.assertEqual(self.step('logits')[0]['reason'], 'data_missing')
    self.assertEqual(self.step('data')[0]['status'], 'DONE')
    base_items = self.step('base')[0]['items']
    r, lines = self.step('logits', S0_STEP_KEY=self.KEY)
    self.assertEqual(r['status'], 'DONE', lines)
    self.assertEqual((r['prompts'], r['tokens'], r['rows'], r['golden'], r['weight_dtype'], r['kl_gate'], r['max_len'], r['acc']),
                     ('3', '288/930/2048', 'chart_row,spatial_row', 'generated', 'float32', '0.03', '2048', 'v5p-32'))
    self.assertEqual((r['kl_dot'], r['kl_dot_each'], r['kl_flash'], r['kl_flash_each']),
                     ('0.004', '0.001/0.002/0.004', '0.2', '0.01/0.2/0.05'))   # max KL per configuration; flash is reported
    self.assertEqual((r['pix_maxdiff'], r['ids'], r['key']), ('1e-07', 'sft_pipeline', self.KEY))
    self.assertNotIn('state', r)
    dot, flash = self.calls('logits_check.py')
    cache_dir = f'jax_cache_dir={self.root}/runs/{self.RUN}/work/jax-cache'
    # both runs measure every prompt (the checker's own threshold is 1e9); the gate is applied to the parsed values,
    # and the text-position statistics of host/logits_check.py reach the result line
    self.assertEqual(r['kl_text'], '0:0.9900/0.0001/0.001/img17.5/n300/at7/pre0.0002/eoi0.0003,'
                                   '1:0.9900/0.0001/0.002/img17.5/n300/at7/pre0.0002/eoi0.0003,'
                                   '2:0.9900/0.0001/0.004/img17.5/n300/at7/pre0.0002/eoi0.0003')
    # and its log-only image-embedding summary (the dot-product run's)
    self.assertEqual(r['kl_emb'], ','.join(f'{i}:cos0.99999{i}/rel0.00{i + 1}/nr1.0000/in0.00{i + 1}/txt0.002' for i in range(3)))
    for call, att, thr in ((dot, 'dot_product', '1e9'), (flash, 'flash', '1e9')):
      for arg in (f'attention={att}', f'--max_kl_div={thr}', 'dtype=float32', 'weight_dtype=float32', 'matmul_precision=highest',
                  'use_multimodal=true', 'scan_layers=false', 'model_name=gemma4-26b', 'per_device_batch_size=1', cache_dir,
                  f'load_parameters_path={base_items}', 'max_target_length=2048', '--golden_logits_path=', 'image_path=tests/assets/test_image.jpg'):
        self.assertIn(arg, call)
    golden = self.calls('logits_golden.py')
    self.assertEqual(len(golden), 1)
    self.assertIn('--max-len 2048', golden[0])
    state = self.bucket / self.EXP / 'stage0' / self.RUN
    self.assertFalse((state / 'state').exists())                               # the result line is the driver's to record
    # again with the same key: the golden logits and both checks come back from the local copy and the bucket
    again, lines = self.step('logits', S0_STEP_KEY=self.KEY)
    self.assertEqual((again['status'], again['golden'], again['kl_dot'], again['kl_flash']), ('DONE', 'local', '0.004', '0.2'))
    self.assertEqual((again['kl_text'], again['kl_emb']), (r['kl_text'], r['kl_emb']))   # both summaries survive a cache hit
    self.assertEqual(sum('phase=check_cached' in l for l in lines), 2)
    self.assertEqual((len(self.calls('logits_check.py')), len(self.calls('logits_golden.py'))), (2, 1))
    # a new slice (nothing local), bfloat16 weights as on a v6e-32 or v6e-64: golden from the bucket, checks run with that dtype
    v6e, _ = self.step('logits', S0_STEP_KEY='ba9876543210', S0_LOGIT_WEIGHT_DTYPE='bfloat16', S0_ROOT=str(self.tmp / 'slice2'))
    self.assertEqual((v6e['status'], v6e['golden'], v6e['weight_dtype']), ('DONE', 'cached', 'bfloat16'))
    self.assertEqual(len(self.calls('logits_golden.py')), 1)
    self.assertTrue(all('weight_dtype=bfloat16' in c and 'dtype=float32' in c for c in self.calls('logits_check.py')[2:]))
    # on a v6e slice the check runs on worker 0's CPU: float32, dense MoE, the dot_product gate only (no flash run)
    n_cpu = len(self.calls('logits_check.py'))
    cpu, _ = self.step('logits', S0_STEP_KEY='dddddddddddd', S0_LOGIT_DEVICE='cpu', S0_ROOT=str(self.tmp / 'slice3'))
    self.assertEqual((cpu['status'], cpu['device'], cpu['weight_dtype'], cpu['kl_dot'], cpu['kl_flash']),
                     ('DONE', 'cpu', 'float32', '0.004', 'not_measured_cpu'))
    cpu_calls = self.calls('logits_check.py')[n_cpu:]
    self.assertEqual(len(cpu_calls), 1)
    self.assertTrue(all(f in cpu_calls[0] for f in ('attention=dot_product', 'hardware=cpu', 'megablox=false',
                                                     'sparse_matmul=false', 'weight_dtype=float32', 'dtype=float32')))
    self.assertEqual(self.step('logits', S0_LOGIT_DEVICE='gpu')[0]['reason'], 'bad_device')
    # the gate: one prompt over the threshold fails the step, the flash run is not started
    n = len(self.calls('logits_check.py'))
    bad, _ = self.step('logits', S0_STEP_KEY='aaaaaaaaaaaa', FAKE_KL_DOT='0.001 0.5 0.004')
    self.assertEqual((bad['status'], bad['reason']), ('FAIL', 'kl_gate'))
    self.assertIn('max=0.5', bad['detail'])
    self.assertLessEqual(len(bad['detail']), 300)
    self.assertIn('emb=1:cos0.999991/rel0.002/in0.002_text=', bad['detail'])   # prompt 1's image embeddings, before the text stats
    self.assertIn('2:0.9900/0.0001/0.004/img17.5/n300/at7/pre0.0002/eoi0.0003', bad['detail'])   # short enough: all stats whole
    self.assertNotIn('infra', bad)
    self.assertEqual(len(self.calls('logits_check.py')), n + 1)
    # a dot-product run that did not work (a KL that is not a number, a crash) is a failed check, not a gate reading
    nan, _ = self.step('logits', S0_STEP_KEY='cccccccccccc', FAKE_KL_DOT='0.001 nan 0.004')
    self.assertEqual((nan['status'], nan['reason']), ('FAIL', 'checker_dot_product'))
    crash, _ = self.step('logits', S0_STEP_KEY='cccccccccccc', FAKE_CRASH='dot_product')
    self.assertEqual((crash['status'], crash['reason']), ('FAIL', 'checker_dot_product'))
    self.assertIn('RESOURCE_EXHAUSTED', crash['detail'])
    # a looser gate is a parameter; a flash KL that is large but finite is reported and passes
    loose, _ = self.step('logits', S0_STEP_KEY='bbbbbbbbbbbb', S0_KL_GATE='1', FAKE_KL_DOT='0.001 0.5 0.004', FAKE_KL_FLASH='3 4 5')
    self.assertEqual((loose['status'], loose['kl_gate'], loose['kl_dot'], loose['kl_flash'], loose['kl_flash_each']), ('DONE', '1', '0.5', '5', '3/4/5'))
    # flash must work: a KL that is not a finite number for any prompt, a crash, or a prompt not measured fails the step
    for i, env in enumerate([dict(FAKE_KL_FLASH='0.01 nan 0.05'), dict(FAKE_KL_FLASH='0.01 inf 0.05'), dict(FAKE_CRASH='flash'),
                             dict(FAKE_KL_FLASH='0.01 0.2')]):
      key = f'dddddddddd{i:02d}'
      r, _ = self.step('logits', S0_STEP_KEY=key, **env)
      self.assertEqual((r['status'], r['reason']), ('FAIL', 'flash_failed'), env)
      self.assertNotIn('infra', r)
      kept = sorted(p.name for p in (state / 'logits').glob(f'kl-*-{key}.txt'))
      self.assertEqual(kept, [f'kl-dot_product-{key}.txt'])                    # a flash run that failed is never kept for reuse
    # the length is a parameter: other golden logits (their own key), the checker's max_target_length follows
    short, _ = self.step('logits', S0_STEP_KEY='eeeeeeeeeeee', S0_LOGIT_MAX_LEN='1024')
    self.assertEqual((short['status'], short['golden'], short['tokens'], short['max_len']), ('DONE', 'generated', '288/930/1024', '1024'))
    self.assertIn('max_target_length=1024', self.calls('logits_check.py')[-1])
    self.assertIn('--max-len 1024', self.calls('logits_golden.py')[-1])
    # a stored flash row whose flags say fine over a value that is not a number is not trusted: flash is measured again
    key = 'abababababab'
    (state / 'logits' / f'kl-dot_product-{key}.txt').write_text('max=0.004 each=0.001/0.002/0.004 n=3 finite=1 pass=1\n7\n')
    (state / 'logits' / f'kl-flash-{key}.txt').write_text('max=nan each=0.01/nan/0.05 n=3 finite=1 pass=1\n9\n')
    n = len(self.calls('logits_check.py'))
    stored, lines = self.step('logits', S0_STEP_KEY=key)
    self.assertEqual((stored['status'], stored['kl_dot'], stored['kl_flash'], stored['kl_flash_each']), ('DONE', '0.004', '0.2', '0.01/0.2/0.05'))
    self.assertEqual((sum('phase=check_cached attention=dot_product' in l for l in lines),
                      sum('phase=check_cache_unusable attention=flash' in l for l in lines)), (1, 1))
    self.assertEqual(len(self.calls('logits_check.py')), n + 1)       # only flash ran
    # and a stored dot-product row over this run's gate is not a pass
    (state / 'logits' / 'kl-dot_product-acacacacacac.txt').write_text('max=0.5 each=0.001/0.5/0.004 n=3 finite=1 pass=1\n7\n')
    over, _ = self.step('logits', S0_STEP_KEY='acacacacacac', FAKE_KL_DOT='0.001 0.5 0.004')
    self.assertEqual((over['status'], over['reason']), ('FAIL', 'kl_gate'))
    # golden logits whose ids were not built as training builds them are not a check
    other, _ = self.step('logits', S0_STEP_KEY='ffffffffffff', S0_LOGIT_MAX_LEN='1536', FAKE_GOLDEN_IDS='joined_text')
    self.assertEqual((other['status'], other['reason']), ('FAIL', 'golden'))
    # worker 0 only, and the dtype must be named
    self.assertEqual(self.step('logits', FAKE_HOST='t1v-n-fake0001-w-1')[0]['reason'], 'not_worker0')
    self.assertEqual(self.step('logits', S0_LOGIT_WEIGHT_DTYPE='')[0]['reason'], 'no_weight_dtype')
    self.assertEqual(self.step('logits', S0_LOGIT_MAX_LEN='100')[0]['reason'], 'bad_max_len')
    # long values: the per-prompt means go first, then prompt 2 keeps only top1/max; max=, emb= and prompt 0's pre/eoi
    # always stay, and with prompt 1's embeddings missing the summary is the next prompt's
    for key, pre, short2 in (('a1a1a1a1a1a1', '2.01074e-05', False), ('a2a2a2a2a2a2', '2.010742947459221e-05', True)):
      long, _ = self.step('logits', S0_STEP_KEY=key, FAKE_KL_DOT='1.0956127643585205 0.028632130473852158 0.02010742947459221',
                          FAKE_TEXT_MEAN='6.13133e-05', FAKE_PRE=pre, FAKE_EMB_MISSING='1')
      det = long['detail']
      self.assertEqual(long['reason'], 'kl_gate')
      self.assertLessEqual(len(det), 300)
      self.assertTrue(det.startswith('gate=0.03_max=1.0956127643585205_emb=2:cos0.999992/rel0.003/in0.003_text=0:0.9900/1.0956127643585205/'), det)
      self.assertIn(f'/pre{pre}/eoi0.0003,1:', det)
      self.assertNotIn('6.13133e-05', det)
      self.assertTrue(det.endswith(',2:0.9900/0.02010742947459221' if short2 else
                                   f',2:0.9900/0.02010742947459221/img17.5/n300/at7/pre{pre}/eoi0.0003'), det)
    # the fallback: prompt 0's numbers when prompts 1 and 2 have none, prompt 1's reason when no prompt has numbers
    for key, missing, emb in (('a3a3a3a3a3a3', '1 2', 'emb=0:cos0.999990/rel0.001/in0.001_text='),
                              ('a4a4a4a4a4a4', '0 1 2', 'emb=1:error_JaxRuntimeError_text=')):
      r, _ = self.step('logits', S0_STEP_KEY=key, FAKE_KL_DOT='0.001 0.5 0.004', FAKE_EMB_MISSING=missing)
      self.assertEqual(r['reason'], 'kl_gate')
      self.assertIn(emb, r['detail'])


class RemoteBase:
  """remote_s0.sh end to end against stand-in workers (FAKE_GCLOUD): every remote command it composes is really run,
  so its quoting, the detached launch (lock, session id, attempt-named markers), the per-worker folds, the record and
  state calls, the idle probe and the stop are checked. HOSTS workers, each a directory under the test's own temporary
  directory, and a run name unique to the test: the stop looks only at sessions recorded in that run's directory and
  at processes that sit in or name it, so it can reach nothing but what the test started."""
  HOSTS = 2
  KEY = '0123456789ab'
  ZONE, BUCKET, ACC = 'us-east5-a', 'rebecca_east5', 'v5p-32'

  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0remote-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    self.RUN = f's0-test-{os.getpid()}-{secrets.token_hex(4)}'   # pylint: disable=invalid-name
    rows = self.tmp / 'rows.parquet'
    rows.write_bytes(b'rows')
    # a stand-in step: S0_TEST_SLEEP seconds of work (two by default) on every worker, in S0_TEST_CD if that is given
    # (S0_TEST_ESCAPE: it also starts a child that leaves the step's session, as a careless step might)
    step = stand_in_step(self.tmp / 'sft.sh', 'if [ -n "${S0_TEST_CD:-}" ]; then cd "$S0_TEST_CD"; fi\n'
                         'if [ -n "${S0_TEST_ESCAPE:-}" ]; then setsid sleep 300 < /dev/null > /dev/null 2>&1 & echo $! > "$S0_LOGS/escaped.pid"; fi\n'
                         's0_phase phase=train update=1\nsleep "${S0_TEST_SLEEP:-2}"\n'
                         'if s0_is_w0; then s0_done loss_last=1.9 micro_batch=1; fi\ns0_done role=peer')
    files = [(n, step if n == 'host/sft.sh' else p) for n, p in d.stage_files(rows)]
    text, self.h, _ = d.manifest(files)
    self.tar = d.build_stage(self.tmp / 'out', files, text, self.h)
    bin_dir = write_scripts(self.tmp / 'bin', {'curl': 'echo "projects/1/zones/${FAKE_ZONE:-us-east5-a}"',
                                               'hostname': 'echo "${FAKE_HOST:-controller}"', 'gcloud': FAKE_GCLOUD})
    self.probe_path = f"{write_scripts(self.tmp / 'probe-bin', PROBE_BIN)}:{bin_dir}:{os.environ['PATH']}"
    self.claim = self.tmp / 'claim.json'
    self.claim.write_text(json.dumps(dict(tpu='fake-tpu', zone=self.ZONE, accelerator=self.ACC, hosts=self.HOSTS)))
    self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", S0_HOSTS=str(self.HOSTS), FAKE_WORKERS=str(self.HOSTS),
                    FAKE_ROOT=str(self.tmp / 'workers'), FAKE_BUCKETS=str(self.tmp / 'buckets'), FAKE_ZONE=self.ZONE,
                    S0_REMOTE_ROOT=str(self.tmp / 'remote-root' / 'vero-s0'))
    self.launch_env = [f'S0_RUN={self.RUN}', f'S0_BUCKET={self.BUCKET}', f'S0_ACC={self.ACC}', f'S0_HOSTS={self.HOSTS}',
                       f'S0_CHIPS={4 * self.HOSTS}', f'S0_MT_SHA={FAKE_MT}', 'S0_BASE_TAG=mt-test', f'S0_STEP_KEY={self.KEY}',
                       'S0_LOGIT_WEIGHT_DTYPE=float32', 'S0_KL_GATE=0.03']
    self.addCleanup(self.helper, 'stop', self.RUN)   # whatever a failed test left running

  def helper(self, op, *args, claim=None, **env):
    p = subprocess.run(['bash', str(HERE / 'remote_s0.sh'), op, str(claim or self.claim), *args], capture_output=True, text=True,
                       env=dict(self.env, **env), timeout=180, check=False)
    return p.returncode, p.stdout.strip()

  def worker(self, i):
    return self.tmp / 'workers' / f'w{i}' / 'vero-s0'

  def logs(self, i):
    return self.worker(i) / 'runs' / self.RUN / 'logs'

  def wait(self, step, scope, attempt, while_prefix='running'):
    line = ''
    for _ in range(240):
      _, line = self.helper('status', step, scope, self.RUN, attempt)
      if not line.startswith(while_prefix):
        return line
      real_time.sleep(0.25)
    self.fail(f'{step} {attempt} still {while_prefix}: {line}')
    return line

  def sessions(self, step, attempt):
    """The session id every worker recorded for a launch, once the step's own work has begun on each."""
    out = []
    for i in range(self.HOSTS):
      sid, log = self.logs(i) / f'{step}.{attempt}.sid', self.logs(i) / f'{step}.{attempt}.log'
      for _ in range(120):
        if sid.exists() and sid.read_text().strip() and log.exists() and 'phase=train' in log.read_text():
          break
        real_time.sleep(0.25)
      else:
        self.fail(f'{step} {attempt} did not start on worker {i}')
      out.append(int(sid.read_text().split()[0]))
    return out

  def stored(self, name):
    return self.tmp / 'buckets' / self.BUCKET / 'gemma4-26b-a4b-vero-chart-spatial' / 'stage0' / self.RUN / 'state' / f'{name}.line'


class RemoteHelperCase(RemoteBase, unittest.TestCase):
  def bucket_objects_besides_staging(self):
    """Files in the stand-in buckets other than the staged tars (BUCKET/vero-s0/stage/...)."""
    root = self.tmp / 'buckets'
    return [f for f in root.rglob('*') if f.is_file() and '/vero-s0/stage/' not in str(f)] if root.exists() else []

  def test_stage_launch_poll_record_and_state(self):
    n, w0 = self.HOSTS, self.worker(0)
    self.assertEqual(self.helper('status', 'sft', 'all', self.RUN, 'a1')[1].split(':')[0], 'NOT_STAGED')
    self.assertEqual(self.helper('stage', str(self.tar), self.h), (0, f'S0_STAGED {self.h} on {n} workers'))
    # the tar crossed to worker 0 only and went into the zone's bucket once, named by its sha256
    objs = sorted((self.tmp / 'buckets').glob(f'*/vero-s0/stage/s0-files-{self.h}-*.tar'))
    self.assertEqual(len(objs), 1)
    self.assertEqual(objs[0].read_bytes(), self.tar.read_bytes())
    self.assertFalse(list(self.tmp.glob('workers/w*/vero-s0/files/*.up')))
    self.assertFalse(list(self.tmp.glob('workers/w*/vero-s0/files/.stage-*')))   # each call's own directory is gone
    self.assertEqual(self.helper('stage', str(self.tar), self.h), (0, f'S0_STAGED {self.h} on {n} workers'))   # again
    self.assertEqual(sorted((self.tmp / 'buckets').glob(f'*/vero-s0/stage/s0-files-{self.h}-*.tar')), objs)
    self.assertTrue((w0 / 'files' / self.h / 'host' / 'common.sh').is_file())
    self.assertEqual(self.helper('state', self.h, self.RUN, self.BUCKET), (0, f'S0_STATE run={self.RUN} objs='))

    # every worker: started once under its attempt id, refused while it runs, DONE only when all are done
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env), (0, f'started sft {self.h} a1 on {n} workers'))
    rc, busy = self.helper('run', 'sft', 'all', self.h, 'a2', *self.launch_env)
    self.assertEqual(rc, 1)
    self.assertIn('ALREADY_RUNNING sft', busy)
    self.assertTrue(any(w in busy for w in d.LAUNCH_REFUSED))
    self.assertTrue(self.helper('status', 'sft', 'all', self.RUN, 'a1')[1].startswith('running: 0 of 2 done; S0_PHASE step=sft phase='))
    done = f'S0_DONE step=sft loss_last=1.9 micro_batch=1 key={self.KEY}'
    self.assertEqual(self.wait('sft', 'all', 'a1'), f'DONE: all {n} workers; {done}')
    rc, out = self.helper('lines', 'sft', 'all', self.RUN, 'a1')
    self.assertEqual(rc, 0)
    self.assertEqual(d.tagged_lines(out), {'t1v-n-fake0001-w-0': done, 't1v-n-fake0001-w-1': 'S0_DONE step=sft role=peer'})
    self.assertEqual(d.fold_result('sft', out, n), f'{done} workers={n}')
    logs = self.logs(0)
    # the launch recorded its session: the leader's number and start time, which together name one process
    self.assertTrue((logs / 'sft.a1.done').exists())
    self.assertRegex((logs / 'sft.a1.sid').read_text(), r'^[0-9]+ [0-9]+\n$')
    self.assertEqual(sum(l.startswith(('S0_DONE', 'S0_FAIL')) for l in (logs / 'sft.a1.log').read_text().splitlines()), 1)

    # nothing but the staged tar is in the bucket until the driver, having seen every worker's S0_DONE, asks worker 0 to
    # record the line
    self.assertEqual(self.bucket_objects_besides_staging(), [])
    self.assertEqual(self.helper('state', self.h, self.RUN, self.BUCKET), (0, f'S0_STATE run={self.RUN} objs='))
    self.assertEqual(self.helper('record', self.h, self.RUN, self.BUCKET, 'sft', self.KEY, 'a1'),
                     (0, f'S0_RECORDED step=sft key={self.KEY} state=recorded'))
    self.assertEqual(self.stored(f'sft-{self.KEY}').read_text().strip(), done)
    rc, line = self.helper('state', self.h, self.RUN, self.BUCKET)
    self.assertEqual(d.parse_state(line, self.RUN), {f'sft-{self.KEY}'})
    self.assertEqual(self.helper('state', self.h, self.RUN, self.BUCKET, f'sft-{self.KEY}'), (0, done))
    self.assertEqual(sorted(p.name for p in (self.tmp / 'buckets').iterdir()), [self.BUCKET])
    self.assertEqual(self.helper('record', self.h, self.RUN, self.BUCKET, 'sft', self.KEY, 'a1'),
                     (0, f'S0_RECORDED step=sft key={self.KEY} state=kept'))                 # create-once
    # a launch that never ran has nothing to record (worker 0's answer is the line; the driver reads the line, not ssh's status)
    self.assertEqual(self.helper('record', self.h, self.RUN, self.BUCKET, 'sft', self.KEY, 'a2')[1].split()[0], 'S0_RECORD_FAIL')

    # the same attempt id is never launched twice; a new attempt's status is its own, whatever the earlier one left
    rc, out = self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env)
    self.assertEqual(rc, 1)
    self.assertIn('ALREADY_LAUNCHED sft a1', out)
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a3', *self.launch_env)[0], 0)
    self.assertTrue(self.helper('status', 'sft', 'all', self.RUN, 'a3')[1].startswith('running: 0 of 2 done'))   # a1's .done does not count
    self.assertTrue(self.helper('status', 'sft', 'all', self.RUN, 'a1')[1].startswith('DONE'))
    self.assertEqual(self.helper('status', 'sft', 'all', self.RUN, 'a4')[1].split(':')[0], 'NOT_STAGED')   # never launched
    self.assertEqual(self.wait('sft', 'all', 'a3'), f'DONE: all {n} workers; {done}')

    # worker 0 only, and a failing step: one line, FAIL
    self.assertEqual(self.helper('run', 'export', 'w0', self.h, 'e1', *self.launch_env), (0, f'started export {self.h} e1'))
    self.assertTrue(self.wait('export', 'w0', 'e1').startswith('FAIL: S0_FAIL step=export reason=no_runtime'))   # no venv here
    rc, out = self.helper('lines', 'export', 'w0', self.RUN, 'e1')
    folded = d.fold_result('export', out, 1)
    self.assertTrue(folded.startswith('S0_FAIL step=export reason=no_runtime') and folded.endswith(' worker=t1v-n-fake0001-w-0'), folded)
    self.assertFalse((self.logs(1) / 'export.e1.log').exists())
    self.assertEqual(self.helper('lines', 'serve', 'all', self.RUN, 's1')[1].splitlines(),
                     ['@@W t1v-n-fake0001-w-0 S0_NONE', '@@W t1v-n-fake0001-w-1 S0_NONE'])

  def test_staging_through_the_bucket_fails_closed(self):
    files = lambda i: self.worker(i) / 'files'
    ts = hashlib.sha256(self.tar.read_bytes()).hexdigest()
    obj = self.tmp / 'buckets' / self.BUCKET / 'vero-s0' / 'stage' / f's0-files-{self.h}-{ts[:16]}.tar'
    # 1. the bucket cannot be asked (no permission, say): that is not a cache miss, and nothing is sent to worker 0
    rc, out = self.helper('stage', str(self.tar), self.h, FAKE_DESCRIBE_ERR='403 Forbidden: no storage.objects.get access')
    self.assertEqual(rc, 1)
    self.assertTrue(out.startswith('S0_STAGE_FAIL bucket check: ') and '403 Forbidden' in out, out)
    self.assertFalse(obj.exists())
    self.assertFalse(list(files(0).glob('.stage-*/up')))
    # 2. the bucket's copy under this tar's name has other bytes: every worker refuses it, it is not replaced
    obj.parent.mkdir(parents=True)
    obj.write_bytes(b'not the staged tar')
    rc, out = self.helper('stage', str(self.tar), self.h)
    self.assertEqual(rc, 1)
    self.assertIn('S0_STAGE_MISMATCH cached_object_differs', out)
    self.assertEqual(obj.read_bytes(), b'not the staged tar')
    self.assertFalse((files(0) / self.h).exists())
    obj.unlink()                                                     # the test's own stand-in bucket, cleared by hand
    # 3. what earlier calls left more than an hour ago is removed; a younger call's directory is not touched
    old = real_time.time() - 2 * 3600
    for i in range(self.HOSTS):
      for name, is_dir in (('.stage-0123456789abcdef-old', True), (f's0-files-{self.h}.tar.up', False), (f'{self.h}.tmp', True),
                           (f'up-{self.h}.err', False), ('.stage-0123456789abcdef-young', True)):
        p = files(i) / name
        if is_dir:
          p.mkdir(parents=True)
        else:
          p.write_bytes(b'x')
        if 'young' not in name:
          os.utime(p, (old, old))
    # a failed call removes its own directory; one that never got past the bucket check left an empty one (young)
    young = {i: sorted(p.name for p in files(i).glob('.stage-*') if not p.name.endswith('-old')) for i in range(self.HOSTS)}
    self.assertTrue(all(len(v) == 2 for v in young.values()), young)
    self.assertEqual(self.helper('stage', str(self.tar), self.h), (0, f'S0_STAGED {self.h} on {self.HOSTS} workers'))
    for i in range(self.HOSTS):
      self.assertEqual(sorted(p.name for p in files(i).iterdir()), sorted(young[i] + [self.h]))
    self.assertEqual(obj.read_bytes(), self.tar.read_bytes())

  def test_split_staging_sends_a_part_once_and_runs_in_recorded_sessions(self):
    n = self.HOSTS
    fake_bundle(self.tmp / 'bundle')
    split = lambda step, out: [(nm, step if nm == 'host/sft.sh' else p) for nm, p in d.stage_files(self.tmp / 'rows.parquet', self.tmp / 'bundle')]
    files = split(self.tmp / 'sft.sh', None)
    text, h, _ = d.manifest(files)
    ctar, btar, hb = d.build_split_stage(self.tmp / 'split', files, text, h)
    again = d.build_split_stage(self.tmp / 'split-again', files, text, h)
    self.assertEqual((again[0].read_bytes(), again[1].read_bytes(), again[2]), (ctar.read_bytes(), btar.read_bytes(), hb))   # reproducible
    bucket = self.tmp / 'buckets' / self.BUCKET / 'vero-s0' / 'stage'
    for part, tar, hh in (('bundle', btar, hb), ('code', ctar, h)):
      self.assertEqual(self.helper('stage-check', part, str(tar), hh, 'c1'), (0, 'S0_OBJ_MISSING'))
      self.assertEqual(self.helper('stage-send', part, str(tar), hh, 'c1'), (0, f'S0_SENT {part} {hh}'))
      self.assertEqual(self.helper('stage-upload', part, str(tar), hh, 'c1', self.RUN, 'st1'), (0, f'S0_UPLOADED {part} {hh}'))
      self.assertEqual(self.helper('stage-check', part, str(tar), hh, 'c1'), (0, 'S0_OBJ_HAVE'))
    names = sorted(p.name for p in bucket.iterdir())                 # one object per part, named by its hash and its tar's
    self.assertEqual(len(names), 2)
    self.assertTrue(names[0].startswith(f's0-bundle-{hb}-') and names[1].startswith(f's0-code-{h}-'), names)
    self.assertEqual(self.helper('stage-pull', str(ctar), h, str(btar), hb, 'c1', self.RUN, 'st1'), (0, f'S0_STAGED {h} on {n} workers'))
    for i in range(n):
      w = self.worker(i)
      self.assertEqual(os.readlink(w / 'files' / h / 'bundle'), str(w / 'bundles' / hb / 'bundle'))
      self.assertTrue((w / 'files' / h / 'bundle' / 'maxtext-patched.tar.gz').is_file())
      self.assertFalse(list((w / 'files').glob('.stage-*')))
      self.assertRegex((self.logs(i) / 'stage-pull.st1.sid').read_text(), r'^[0-9]+ [0-9]+\n$')   # a recorded session
    self.assertRegex((self.logs(0) / 'stage-upload.st1.sid').read_text(), r'^[0-9]+ [0-9]+\n$')
    # a step runs from the assembled set: its MANIFEST.sha256 is checked across the link to the bundle
    self.assertEqual(self.helper('run', 'sft', 'all', h, 'a1', *self.launch_env)[0], 0)
    self.assertTrue(self.wait('sft', 'all', 'a1').startswith('DONE'))
    # a code change makes a new code part only: the bundle part is not sent again, and the workers keep their unpacked
    # copy of it (even with the bucket's copy gone, nothing of the bundle is read again)
    step2 = stand_in_step(self.tmp / 'sft2.sh', (self.tmp / 'sft.sh').read_text().split('\n', 2)[2] + '# changed\n')
    files2 = split(step2, None)
    text2, h2, _ = d.manifest(files2)
    ctar2, btar2, hb2 = d.build_split_stage(self.tmp / 'split2', files2, text2, h2)
    self.assertNotEqual(h2, h)
    self.assertEqual((hb2, btar2.read_bytes()), (hb, btar.read_bytes()))
    self.assertEqual(self.helper('stage-check', 'bundle', str(btar2), hb, 'c2'), (0, 'S0_OBJ_HAVE'))
    self.assertEqual(self.helper('stage-check', 'code', str(ctar2), h2, 'c2'), (0, 'S0_OBJ_MISSING'))
    self.assertEqual(self.helper('stage-send', 'code', str(ctar2), h2, 'c2'), (0, f'S0_SENT code {h2}'))
    self.assertEqual(self.helper('stage-upload', 'code', str(ctar2), h2, 'c2', self.RUN, 'st2'), (0, f'S0_UPLOADED code {h2}'))
    for f in bucket.glob('s0-bundle-*'):
      f.unlink()                                                     # the test's own stand-in bucket
    self.assertEqual(self.helper('stage-pull', str(ctar2), h2, str(btar2), hb, 'c2', self.RUN, 'st2'), (0, f'S0_STAGED {h2} on {n} workers'))
    self.assertTrue(all('# changed' in (self.worker(i) / 'files' / h2 / 'host' / 'sft.sh').read_text() for i in range(n)))
    # a staging call the driver stopped does not start; a part that is not what it says is refused before anything is sent
    self.assertEqual(d.tagged_lines(self.helper('stop', self.RUN, 'st9')[1]), {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(n)})
    rc, out = self.helper('stage-pull', str(ctar2), h2, str(btar2), hb, 'c9', self.RUN, 'st9')
    self.assertEqual(rc, 1)
    self.assertIn('S0_STAGE_STOPPED st9', out)
    rc, out = self.helper('stage-check', 'code', str(ctar2), h, 'c3')
    self.assertEqual((rc, out), (1, f'S0_STAGE_FAIL {ctar2} is not the code part {h}'))
    self.assertEqual(self.helper('stage-check', 'other', str(ctar2), h2, 'c3')[0], 2)
    self.assertEqual(self.helper('stage-check', 'code', str(ctar2), h2, 'c 3')[0], 2)

  def test_the_earlier_drivers_call_forms(self):
    """remote_s0.sh as the driver of the earlier version (live in stage0/ on 2026-12-06) calls it, so that copying these
    files over a tree whose driver still runs breaks nothing: its argument forms, S0_HOSTS alone in the environment
    (no S0_EXPECT_*), its single-tar staging, a stop without attempt ids, and launches whose records carry the session
    number only (as its remote_s0.sh wrote them)."""
    n = self.HOSTS
    every = lambda line: {f't1v-n-fake0001-w-{i}': line for i in range(n)}
    rc, out = self.helper('probe', '4', PATH=self.probe_path, FAKE_SCAN='SCAN 0 0')
    self.assertEqual((rc, d.tagged_lines(out)), (0, every('CHIPS_IDLE')))
    self.assertEqual(self.helper('stage', str(self.tar), self.h), (0, f'S0_STAGED {self.h} on {n} workers'))
    self.assertEqual(self.helper('state', self.h, self.RUN, self.BUCKET), (0, f'S0_STATE run={self.RUN} objs='))
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env, 'S0_TEST_SLEEP=300'),
                     (0, f'started sft {self.h} a1 on {n} workers'))
    sids = self.sessions('sft', 'a1')
    for i, sid in enumerate(sids):                                   # the record as the earlier remote_s0.sh wrote it
      rec = self.logs(i) / 'sft.a1.sid'
      t = rec.stat().st_mtime
      rec.write_text(f'{sid}\n')
      os.utime(rec, (t, t))
    self.assertTrue(self.helper('status', 'sft', 'all', self.RUN, 'a1')[1].startswith('running:'))
    rc, out = self.helper('stop', self.RUN)
    self.assertEqual((rc, d.tagged_lines(out)), (0, every('KILLED')))
    self.assertFalse(any(Path(f'/proc/{s}').exists() for s in sids))
    self.assertTrue(self.wait('sft', 'all', 'a1').startswith('FAIL:'))   # what that driver reads as the step's end
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a2', *self.launch_env)[0], 0)
    done = f'S0_DONE step=sft loss_last=1.9 micro_batch=1 key={self.KEY}'
    self.assertEqual(self.wait('sft', 'all', 'a2'), f'DONE: all {n} workers; {done}')
    rc, out = self.helper('lines', 'sft', 'all', self.RUN, 'a2')
    self.assertEqual(d.fold_result('sft', out, n), f'{done} workers={n}')
    self.assertEqual(self.helper('record', self.h, self.RUN, self.BUCKET, 'sft', self.KEY, 'a2'),
                     (0, f'S0_RECORDED step=sft key={self.KEY} state=recorded'))
    self.assertEqual(self.helper('state', self.h, self.RUN, self.BUCKET, f'sft-{self.KEY}'), (0, done))

  def test_stop_ends_this_runs_processes_and_nothing_else(self):
    self.assertEqual(self.helper('stage', str(self.tar), self.h)[0], 0)
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env, 'S0_TEST_SLEEP=300', 'S0_TEST_ESCAPE=1')[0], 0)
    sids = self.sessions('sft', 'a1')
    members = lambda sid: subprocess.run(['pgrep', '-s', str(sid)], capture_output=True, text=True, check=False).stdout.split()
    # each launch recorded its session as "<number> <start time of its leader>": one process, not just a number
    self.assertEqual([(self.logs(i) / 'sft.a1.sid').read_text().split() for i in range(self.HOSTS)],
                     [[str(s), start_time(s)] for s in sids])
    # the step also started a child that left its session (setsid): still the child of a process of the run
    escaped = [int((self.logs(i) / 'escaped.pid').read_text()) for i in range(self.HOSTS)]
    self.assertTrue(all(str(e) not in members(s) for e, s in zip(escaped, sids)))
    run_dir = self.logs(0).parent
    spawn = lambda cmd, cwd: subprocess.Popen(cmd, cwd=cwd, start_new_session=True, stdin=subprocess.DEVNULL,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    naming = lambda path: [sys.executable, '-c', 'import time; time.sleep(300)', str(path)]   # one process, the path in its arguments
    # not the run's, on the same machine:
    dirs = [run_dir.parent / 's0-us-central1-v6e-64', run_dir.parent / (self.RUN + '-b')]
    for other in dirs:
      (other / 'logs').mkdir(parents=True)
    others = [spawn(['sleep', '300'], run_dir),                               # sits in the run's directory (a log reader)
              spawn(['sleep', '300'], dirs[0]),                               # a process in another run's directory
              spawn(naming(run_dir / 'logs' / 'sft.a1.log'), '/'),           # a log collector: it names this run's files
              spawn(naming(dirs[1] / 'logs' / 'sft.a1.log'), dirs[1]),       # a run whose name only starts the same
              spawn(['sleep', '300'], '/')]                                   # a session whose number a record of this run carries
    for p in others:
      self.addCleanup(p.wait)
      self.addCleanup(p.kill)
    # that record names the number with another start time: the number was reused, the session is someone else's
    (self.logs(0) / 'zz-reused.sid').write_text(f'{others[4].pid} {int(start_time(others[4].pid)) - 12345}\n')
    real_time.sleep(0.3)
    rc, out = self.helper('stop', self.RUN, 'a1')
    self.assertEqual(rc, 0)
    self.assertEqual(d.tagged_lines(out), {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(self.HOSTS)})
    self.assertFalse(any(Path(f'/proc/{s}').exists() for s in sids))
    self.assertEqual(members(sids[0]) + members(sids[1]), [])
    for _ in range(40):                                              # the escaped children were ended too (by parent)
      if not any(Path(f'/proc/{e}').exists() for e in escaped):
        break
      real_time.sleep(0.25)
    self.assertFalse(any(Path(f'/proc/{e}').exists() for e in escaped))
    self.assertEqual([p.poll() for p in others], [None] * 5)                     # not touched, the one in the run's directory included
    self.assertTrue((self.logs(0) / 'zz-reused.sid.gone').exists())              # the stale record was retired
    status = self.wait('sft', 'all', 'a1')
    self.assertTrue(status.startswith('FAIL: worker ') and 'reason=terminated' in status, status)
    self.assertEqual(d.tagged_lines(self.helper('stop', self.RUN, 'a1')[1]), {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(self.HOSTS)})
    self.assertEqual([p.poll() for p in others], [None] * 5)
    # the step's lock is free again: a rerun in place can start under a new launch id
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a2', *self.launch_env)[0], 0)
    self.assertTrue(self.wait('sft', 'all', 'a2').startswith('DONE'))
    # the stop needs nothing staged and no run directory: a slice this run never touched answers KILLED too
    self.assertEqual(d.tagged_lines(self.helper('stop', 'a-run-that-never-ran')[1]),
                     {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(self.HOSTS)})
    # a process table that cannot be read is never "nothing left"
    (self.tmp / 'no-proc').mkdir()
    for proc in (self.tmp / 'no-proc', self.tmp / 'not-there'):
      p = subprocess.run(['bash', str(HERE / 'slice_stop.sh'), self.RUN, str(self.worker(0))], capture_output=True, text=True,
                         env=dict(os.environ, S0_TEST_PROC=str(proc)), timeout=60, check=False)
      self.assertEqual(p.stdout.strip(), 'STILL_RUNNING scan_failed')
    # the script reads no process's environment, no command line, and not where a process sits
    text = (HERE / 'slice_stop.sh').read_text()
    self.assertNotIn('environ', text.replace("process's environment", ''))
    self.assertNotIn('/cmdline', text)
    self.assertNotIn('/cwd', text)
    self.assertNotIn('pgrep', text)

  def test_stop_does_not_signal_what_it_cannot_identify(self):
    """A dispatcher killed outright leaves a session without its leader. Its members cannot be told from a later,
    unrelated session with the same number: they are not signalled, and the stop does not answer KILLED either (the
    driver then keeps the claim)."""
    self.assertEqual(self.helper('stage', str(self.tar), self.h)[0], 0)
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env, 'S0_TEST_SLEEP=300')[0], 0)
    sids = self.sessions('sft', 'a1')
    members = lambda sid: [int(p) for p in subprocess.run(['pgrep', '-s', str(sid)], capture_output=True, text=True, check=False).stdout.split()]
    os.kill(sids[1], signal.SIGKILL)
    for _ in range(40):
      if not Path(f'/proc/{sids[1]}').exists():
        break
      real_time.sleep(0.25)
    left = members(sids[1])
    self.assertEqual(len(left), 2)                                   # the step's shell and its sleep (in the run's directory)
    rc, out = self.helper('stop', self.RUN, 'a1')
    answers = d.tagged_lines(out)
    self.assertEqual(answers['t1v-n-fake0001-w-0'], 'KILLED')        # its dispatcher was alive: the whole session was its own
    self.assertEqual(answers['t1v-n-fake0001-w-1'], 'STILL_RUNNING 2 unverified=2')
    self.assertEqual(members(sids[0]), [])
    self.assertEqual(members(sids[1]), left)                         # not signalled, although they sit in the run's directory
    confirmed = len(answers) == self.HOSTS and all(v == 'KILLED' for v in answers.values())
    self.assertFalse(confirmed)                                      # what the driver takes as "not confirmed": no release
    for p in left:                                                   # the test ends its own stand-ins
      os.kill(p, signal.SIGKILL)
    for _ in range(40):
      if not members(sids[1]):
        break
      real_time.sleep(0.25)
    self.assertEqual(d.tagged_lines(self.helper('stop', self.RUN, 'a1')[1]), {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(self.HOSTS)})
    self.assertTrue((self.logs(1) / 'sft.a1.sid.gone').exists())     # a session with no member left: its record is retired
    # a record whose start time does not fit its live leader (the number was reused) is not the launch's session:
    # nothing of that session is signalled, and the record is retired
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a2', *self.launch_env, 'S0_TEST_SLEEP=300')[0], 0)
    sids = self.sessions('sft', 'a2')
    (self.logs(0) / 'sft.a2.sid').write_text(f'{sids[0]} {int(start_time(sids[0])) + 7}\n')
    before = members(sids[0])
    self.assertEqual(d.tagged_lines(self.helper('stop', self.RUN, 'a2')[1]), {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(self.HOSTS)})
    self.assertEqual(members(sids[1]), [])
    self.assertEqual(members(sids[0]), before)                       # untouched: by its record it is someone else's
    self.assertTrue((self.logs(0) / 'sft.a2.sid.gone').exists())
    for p in before:
      os.kill(p, signal.SIGKILL)
    # a launch an earlier remote_s0.sh made recorded the number only: its leader wrote the record as it started, so a
    # live leader of this user whose start time matches the record's time is the dispatcher, and the session is the run's
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a3', *self.launch_env, 'S0_TEST_SLEEP=300', 'S0_TEST_CD=/')[0], 0)
    sids = self.sessions('sft', 'a3')
    rec = self.logs(0) / 'sft.a3.sid'
    t = rec.stat().st_mtime
    rec.write_text(f'{sids[0]}\n')
    os.utime(rec, (t, t))
    self.assertGreaterEqual(len(members(sids[0])), 3)                # the dispatcher, the step's shell in /, its sleep
    self.assertEqual(d.tagged_lines(self.helper('stop', self.RUN, 'a3')[1]), {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(self.HOSTS)})
    self.assertEqual(members(sids[0]) + members(sids[1]), [])
    # the same record written well after its leader started (another process's number) is not trusted
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a4', *self.launch_env, 'S0_TEST_SLEEP=300')[0], 0)
    sids = self.sessions('sft', 'a4')
    rec = self.logs(0) / 'sft.a4.sid'
    rec.write_text(f'{sids[0]}\n')
    late = real_time.time() + 60
    os.utime(rec, (late, late))
    left = members(sids[0])
    answers = d.tagged_lines(self.helper('stop', self.RUN, 'a4')[1])
    self.assertEqual(answers['t1v-n-fake0001-w-0'], f'STILL_RUNNING {len(left)} unverified={len(left)}')
    self.assertEqual(members(sids[0]), left)
    for p in left:
      os.kill(p, signal.SIGKILL)

  def test_a_launch_that_arrives_after_a_stop_does_not_start(self):
    self.assertEqual(self.helper('stage', str(self.tar), self.h)[0], 0)
    # the driver stops the claim while the launches 'late1' and 'late2' are still on their way to the workers
    rc, out = self.helper('stop', self.RUN, 'late1', 'late2')
    self.assertEqual(d.tagged_lines(out), {f't1v-n-fake0001-w-{i}': 'KILLED' for i in range(self.HOSTS)})
    for i in range(self.HOSTS):
      self.assertEqual(sorted(p.name for p in self.logs(i).iterdir()), ['stop.late1', 'stop.late2'])
    rc, out = self.helper('run', 'sft', 'all', self.h, 'late1', *self.launch_env, 'S0_TEST_SLEEP=300')
    self.assertEqual(rc, 1)
    self.assertIn('STOPPED sft late1', out)
    self.assertTrue(any(w in out for w in d.LAUNCH_REFUSED))
    self.assertEqual(self.helper('run', 'sft', 'w0', self.h, 'late2', *self.launch_env)[1], 'STOPPED sft late2')
    self.assertFalse(any((self.logs(i) / f'sft.{a}.log').exists() for i in range(self.HOSTS) for a in ('late1', 'late2')))
    self.assertEqual(self.helper('status', 'sft', 'all', self.RUN, 'late1')[1].split(':')[0], 'NOT_STAGED')   # nothing started
    # another launch of the run is not held back
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'fresh1', *self.launch_env)[0], 0)
    self.assertTrue(self.wait('sft', 'all', 'fresh1').startswith('DONE'))
    self.assertEqual(self.helper('stop', self.RUN, 'bad attempt')[0], 2)

  def test_status_tells_a_dead_dispatcher_from_a_running_one(self):
    self.assertEqual(self.helper('stage', str(self.tar), self.h)[0], 0)
    for i in range(self.HOSTS):   # two launches as their files would look: one whose dispatcher is this test (alive), one whose is gone
      self.logs(i).mkdir(parents=True)
      for name, record in (('alive', f'{os.getpid()} {start_time(os.getpid())}'), ('gone', '4194999 77'),
                           ('reused', f'{os.getpid()} {int(start_time(os.getpid())) + 5}')):
        (self.logs(i) / f'sft.{name}.log').write_text('S0_PHASE step=sft phase=train update=3\n')
        (self.logs(i) / f'sft.{name}.sid').write_text(record + '\n')
    self.assertEqual(self.helper('status', 'sft', 'all', self.RUN, 'alive')[1], 'running: 0 of 2 done; S0_PHASE step=sft phase=train update=3')
    for name in ('gone', 'reused'):   # no result, and the recorded process is not there (or is another process now)
      self.assertEqual(self.helper('status', 'sft', 'all', self.RUN, name)[1],
                       'DEAD: worker t1v-n-fake0001-w-0: S0_PHASE step=sft phase=train update=3')
      self.assertEqual(self.helper('status', 'sft', 'w0', self.RUN, name)[1], 'DEAD: S0_PHASE step=sft phase=train update=3')
    (self.logs(1) / 'sft.gone.log').write_text('S0_FAIL step=sft reason=out_of_memory\n')   # a real failure line comes first
    (self.logs(1) / 'sft.gone.fail').write_text('')
    self.assertEqual(self.helper('status', 'sft', 'all', self.RUN, 'gone')[1], 'FAIL: worker t1v-n-fake0001-w-1: S0_FAIL step=sft reason=out_of_memory')
    # a receipt that names another TPU than the driver recorded at claim time is refused before anything is sent
    rc, out = self.helper('status', 'sft', 'all', self.RUN, 'alive', S0_EXPECT_TPU='tpu-of-another-claim', S0_EXPECT_ZONE='us-east5-a')
    self.assertEqual((rc, out), (1, 'S0_REMOTE_FAIL the receipt names another TPU or zone than the one recorded at claim time'))
    rc, out = self.helper('stop', self.RUN, S0_EXPECT_TPU='fake-tpu', S0_EXPECT_ZONE='us-central1-b')
    self.assertEqual((rc, out.split()[0]), (1, 'S0_REMOTE_FAIL'))
    self.assertEqual(self.helper('status', 'sft', 'all', self.RUN, 'alive', S0_EXPECT_TPU='fake-tpu', S0_EXPECT_ZONE='us-east5-a')[0], 0)

  def test_probe_reaches_every_worker_before_anything_is_staged(self):
    hosts = [f't1v-n-fake0001-w-{i}' for i in range(self.HOSTS)]
    rc, out = self.helper('probe', '4', PATH=self.probe_path, FAKE_SCAN='SCAN 0 0')
    self.assertEqual((rc, d.tagged_lines(out)), (0, dict.fromkeys(hosts, 'CHIPS_IDLE')))
    rc, out = self.helper('probe', '4', PATH=self.probe_path, FAKE_SCAN='SCAN 1 0')
    self.assertEqual(d.tagged_lines(out), dict.fromkeys(hosts, 'CHIPS_BUSY holders=1'))
    rc, out = self.helper('probe', '4', PATH=self.probe_path, FAKE_SCAN='SCAN 0 2')
    self.assertEqual(d.tagged_lines(out), dict.fromkeys(hosts, 'PROBE_ERROR scan_incomplete unreadable=2'))
    rc, out = self.helper('probe', '4', PATH=self.probe_path, FAKE_SUDO='none')
    self.assertEqual(d.tagged_lines(out), dict.fromkeys(hosts, 'PROBE_ERROR no_sudo'))
    self.assertFalse((self.tmp / 'workers' / 'w0' / 'vero-s0').exists())          # the probe left nothing on the workers
    self.assertEqual(self.helper('probe', 'four')[0], 2)

  def test_replies_are_capped(self):
    self.assertEqual(self.helper('stage', str(self.tar), self.h)[0], 0)
    for i in range(self.HOSTS):   # a launch whose log ends in very long lines
      self.logs(i).mkdir(parents=True)
      (self.logs(i) / 'sft.big.log').write_text('S0_PHASE step=sft phase=' + 'p' * 50000 + '\n'
                                                + 'S0_FAIL step=sft reason=out_of_memory detail=' + 'x' * 50000 + '\n')
      (self.logs(i) / 'sft.big.fail').write_text('')
    rc, status = self.helper('status', 'sft', 'all', self.RUN, 'big')
    self.assertTrue(status.startswith('FAIL: worker t1v-n-fake0001-w-0: S0_FAIL step=sft reason=out_of_memory detail=xxx'))
    self.assertLess(len(status), 400)
    rc, out = self.helper('lines', 'sft', 'all', self.RUN, 'big')
    lines = d.tagged_lines(out)
    self.assertEqual(len(lines), self.HOSTS)
    self.assertTrue(all(len(l) <= 1600 and l.startswith('S0_FAIL step=sft reason=out_of_memory') for l in lines.values()))
    self.assertEqual(d.parse_result(d.fold_result('sft', out, self.HOSTS))['reason'], 'out_of_memory')
    self.assertLess(len(self.helper('status', 'sft', 'w0', self.RUN, 'big')[1]), 400)

  def test_refusals(self):
    self.assertEqual(self.helper('stage', str(self.tar), self.h)[0], 0)
    other = 'f' * 16
    rc, out = self.helper('stage', str(self.tar), other)
    self.assertEqual((rc, out.split()[0]), (1, 'S0_STAGE_FAIL'))
    rc, out = self.helper('run', 'sft', 'all', other, 'a1', *self.launch_env)
    self.assertEqual(rc, 1)
    self.assertIn(f'NOT_STAGED {other}', out)
    rc, out = self.helper('run', 'sft', 'all', self.h, 'a1', *[e.replace('rebecca_east5', 'rebecca_central1') for e in self.launch_env])
    self.assertEqual((rc, out), (1, "S0_LAUNCH_FAIL bucket 'rebecca_central1' is not us-east5-a's (rebecca_east5)"))
    for extra in ('S0_X=$(touch /tmp/x)', 'S0_X=a b', 'PATH=/tmp', 'S0_ATTEMPT=another'):
      rc, out = self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env, extra)
      self.assertEqual(rc, 1, extra)
      self.assertIn('bad environment', out)
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a 1', *self.launch_env)[0], 2)      # the attempt is a plain name
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env[1:])[0], 2)   # no run name
    for args in ((self.h, self.RUN, 'rebecca_central1', 'sft', self.KEY, 'a1'), (self.h, self.RUN, self.BUCKET, 'sft', 'xyz', 'a1')):
      rc, out = self.helper('record', *args)
      self.assertEqual((rc, out.split()[0]), (1, 'S0_RECORD_FAIL'))
    rc, out = self.helper('state', self.h, self.RUN, 'rebecca_central1')
    self.assertEqual((rc, out.split()[0]), (1, 'S0_STATE_FAIL'))
    self.assertEqual(self.helper('status', 'sft', 'some', self.RUN, 'a1')[0], 2)
    self.assertEqual(self.helper('status', 'sft', 'all', '../x', 'a1')[0], 2)
    self.assertEqual(self.helper('lines', 'sft', 'all', self.RUN, '../a1')[0], 2)
    self.assertEqual(self.helper('stop', '../x')[0], 2)
    self.assertEqual(self.helper('stop', self.RUN, '../a1')[0], 2)
    europe = self.tmp / 'claim-eu.json'
    europe.write_text(json.dumps(dict(tpu='fake-tpu', zone='europe-west4-a')))
    rc, out = self.helper('state', self.h, self.RUN, 'rebecca_europe_west4', claim=europe)
    self.assertEqual((rc, out), (1, 'S0_REMOTE_FAIL stage 0 runs in us-east5 or us-central1, not europe-west4-a'))
    env = dict(self.env)
    del env['S0_HOSTS']
    p = subprocess.run(['bash', str(HERE / 'remote_s0.sh'), 'status', str(self.claim), 'sft', 'all', self.RUN, 'a1'], capture_output=True,
                       text=True, env=env, timeout=60, check=False)
    self.assertNotEqual(p.returncode, 0)                 # no default worker count
    self.assertEqual(self.bucket_objects_besides_staging(), [])   # none of these touched a bucket (staging aside)
    self.assertFalse(any(self.logs(i).exists() for i in range(self.HOSTS)))   # and none started anything


class RemoteSixteenCase(RemoteBase, unittest.TestCase):
  """The same helper on a v6e-64 slice in us-central1: 16 workers, their own bucket."""
  HOSTS = 16
  ZONE, BUCKET, ACC = 'us-central1-b', 'rebecca_central1', 'v6e-64'

  def test_sixteen_workers_in_central1(self):
    n = self.HOSTS
    hosts = [f't1v-n-fake0001-w-{i}' for i in range(n)]
    rc, out = self.helper('probe', '4', PATH=self.probe_path, FAKE_SCAN='SCAN 0 0')
    self.assertEqual((rc, d.tagged_lines(out)), (0, dict.fromkeys(hosts, 'CHIPS_IDLE')))
    self.assertEqual(self.helper('stage', str(self.tar), self.h), (0, f'S0_STAGED {self.h} on {n} workers'))
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a1', *self.launch_env), (0, f'started sft {self.h} a1 on {n} workers'))
    done = f'S0_DONE step=sft loss_last=1.9 micro_batch=1 key={self.KEY}'
    self.assertEqual(self.wait('sft', 'all', 'a1'), f'DONE: all {n} workers; {done}')
    rc, out = self.helper('lines', 'sft', 'all', self.RUN, 'a1')
    lines = d.tagged_lines(out)
    self.assertEqual(sorted(lines), sorted(hosts))                               # w-0 ... w-15, each once
    self.assertEqual((lines[hosts[0]], lines[hosts[10]], lines[hosts[15]]), (done, 'S0_DONE step=sft role=peer', 'S0_DONE step=sft role=peer'))
    self.assertEqual(d.fold_result('sft', out, n), f'{done} workers={n}')
    self.assertIsNone(d.fold_result('sft', '\n'.join(out.splitlines()[:-1]), n))   # 15 of 16 is not the step's result
    self.assertEqual(self.helper('record', self.h, self.RUN, self.BUCKET, 'sft', self.KEY, 'a1'),
                     (0, f'S0_RECORDED step=sft key={self.KEY} state=recorded'))
    self.assertEqual(self.helper('state', self.h, self.RUN, self.BUCKET), (0, f'S0_STATE run={self.RUN} objs=sft-{self.KEY}'))
    self.assertEqual(sorted(p.name for p in (self.tmp / 'buckets').iterdir()), ['rebecca_central1'])
    # the east5 bucket named for this slice is refused
    rc, out = self.helper('state', self.h, self.RUN, 'rebecca_east5')
    self.assertEqual((rc, out.split()[0]), (1, 'S0_STATE_FAIL'))
    rc, out = self.helper('run', 'sft', 'all', self.h, 'a2', *[e.replace('rebecca_central1', 'rebecca_east5') for e in self.launch_env])
    self.assertEqual((rc, out.split()[0]), (1, 'S0_LAUNCH_FAIL'))
    # one worker of the sixteen failing is the step's failure; the stop reaches all sixteen
    self.assertEqual(self.helper('run', 'sft', 'all', self.h, 'a3', *self.launch_env, 'S0_TEST_SLEEP=300')[0], 0)
    sids = self.sessions('sft', 'a3')
    self.assertEqual(len(set(sids)), n)
    self.assertEqual(d.tagged_lines(self.helper('stop', self.RUN, 'a1', 'a3')[1]), dict.fromkeys(hosts, 'KILLED'))
    self.assertFalse(any(Path(f'/proc/{s}').exists() for s in sids))
    self.assertTrue(all((self.logs(i) / 'stop.a3').exists() for i in range(n)))
    self.assertIn('STOPPED sft a3', self.helper('run', 'sft', 'all', self.h, 'a3', *self.launch_env)[1])
    self.assertTrue(self.wait('sft', 'all', 'a3').startswith('FAIL: worker '))


if __name__ == '__main__':
  unittest.main()
