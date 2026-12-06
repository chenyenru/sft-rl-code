"""Evaluate only the 60K SFT epochs with the approved three-benchmark math protocol."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import supervisor as sweep

EXP = 'gemma4-e4b-sft60k-eval'
TRAIN_RUN = 'full-fp32w-sft60k-const-lr3e-5'
RUN_DIR = sweep.HERE / 'runs' / EXP
TRAIN_STATE = sweep.HERE / 'runs' / TRAIN_RUN / 'supervisor-state.json'
LABELS = ('sft60k-ep1', 'sft60k-ep2', 'sft60k-ep3')
PIN = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'
REL_EVAL = (sweep.HERE / 'eval').relative_to(sweep.REPO).as_posix()
SCRIPT = Path(__file__).with_name('run_eval_chips.sh')
SCRIPT_SHA = '6334438b408968a45650ed2b08188f9b47f41004c67c5f86e85031a328b11711'
ENGINE_SHA = 'f20991a864fae0a3be95190cafdcd0d9f0910d59e59f017a99c10608e2050127'   # 2026-11-29: clears vLLM's compile cache when disk is short
REGION, ZONE, BUCKET = 'us-east5', 'us-east5-a', 'rebecca_east5'
# v5p-64 left out (user 2026-11-29: "Yes, keep it off"): the resumed 26K sweep run full-fp32w-const-lr3e-5 is pinned to v5p-64.
ACCELERATORS = ('v5p-32', 'v5p-16')
CHIPS_PER_HOST = 4
EVAL_DEADLINE = 4 * 3600
DRAIN_DEADLINE = 3600
ORPHAN_DEADLINE = 2 * EVAL_DEADLINE


def configure():
  protocol = subprocess.check_output(['git', 'show', f'{PIN}:{REL_EVAL}/protocol.json'], cwd=sweep.REPO)
  sweep.EVAL_PROTOCOL = json.loads(protocol)
  sweep.EVAL_SHA = hashlib.sha256(protocol).hexdigest()
  sweep.EVAL_KEY = hashlib.sha256(json.dumps(sweep.EVAL_PROTOCOL['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  sweep.EVAL_DEADLINE = EVAL_DEADLINE
  sweep.EXPERIMENT_ID = EXP
  sweep.RUN_DIR = RUN_DIR
  sweep.STATE_PATH = RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN_DIR / 'supervisor-status.json'
  sweep.REGION, sweep.ZONES, sweep.BUCKET = REGION, [ZONE], BUCKET
  sweep.RUNS = {}
  sweep.eval_labels = lambda: LABELS
  sweep.UNIT = 'e4bsft60keval'
  # MaxText's editable install belongs to this clone, even if a sweep used this host at the same commit.
  sweep.RUNTIME = f'{sweep.HOST_BASE}/runtime/{EXP}'


def script_bytes():
  contents = SCRIPT.read_bytes()
  if len(contents) > 32_768 or hashlib.sha256(contents).hexdigest() != SCRIPT_SHA:
    raise ValueError(f'{SCRIPT} does not match the approved worker script SHA-256')
  return contents


def checkpoint(label, path=None):
  if label not in LABELS:
    return None
  try:
    state = json.loads((TRAIN_STATE if path is None else path).read_text())
  except FileNotFoundError:
    return None
  run = state['runs'].get(TRAIN_RUN)
  if not run or not run.get('save_steps') or not run.get('mpu'):
    return None
  step = int(run['save_steps'].split(',')[LABELS.index(label)])
  if run['status'] != 'DONE' and (run.get('step') or 0) < step + 2:
    return None
  return f'{sweep.SWEEP["prefix"]}/{run["output"]}/{TRAIN_RUN}/checkpoints/{step * run["mpu"]}/model_params', False


# Give each engine its own model symlink because the worker removes it on completion.
# Raw and graded files are keyed by label, protocol and chunk so a same-host retry can reuse them.
ENGINE_PATH = Path(__file__).with_name('eval_engine.sh')
ENGINE = ENGINE_PATH.read_text()

PROBE = r"""
import json, subprocess, sys
from pathlib import Path

log_prefix, worker, *units = sys.argv[1:]
results = []
for chip, unit in enumerate(units):
    log = Path(f'{log_prefix}-{int(worker) + chip}.log')
    lines = log.read_text(errors='replace').splitlines() if log.exists() else []
    done = 'EVAL_HOST_DONE' in lines
    active = subprocess.run(['systemctl', 'is-active', '--quiet', unit]).returncode == 0
    result = dict(done=done, active=active,
                  phase=([line[11:] for line in lines if line.startswith('EVAL_PHASE=')] or [''])[-1],
                  chunks=[line[:300] for line in lines if line.startswith(
                      ('CHUNK_GRADED', 'CHUNK_GENERATED', 'ENGINE_READY', 'CONVERTED', 'EVAL_TODO'))][-6:])
    if not active and not done:
        result['tail'] = '\n'.join(lines)[-1500:]
    results.append(result)
print(json.dumps(results))
"""


class Supervisor(sweep.Supervisor):

  def __init__(self):
    super().__init__()
    if self.state['runs'] or self.state.get('commit', PIN) != PIN or self.state.get('protocol_sha256', sweep.EVAL_SHA) != sweep.EVAL_SHA:
      raise ValueError('Existing supervisor state does not match this eval-only controller and its fixed pin')
    self.state.update(commit=PIN, protocol_sha256=sweep.EVAL_SHA, prepare=dict(status='READY'))

  def src(self):
    return f'{super().src()}-sft60k-eval'

  def eval_checkpoint(self, label):
    return checkpoint(label)

  def usable(self):
    return [acc for acc in ACCELERATORS if acc in sweep.LAYOUTS]

  def wants_slot(self):
    return not self.live() and super().wants_slot()

  def eval_todo(self):
    blocked = {p['eval'] for p in self.state.get('orphans', [])}
    return [label for label in super().eval_todo() if label not in blocked]

  def probe_slot(self, rid, acc, central, allowed):
    if acc not in ACCELERATORS:
      return f'unsupported accelerator {acc}'
    result = super().probe_slot(rid, acc, central, {EXP})
    if not isinstance(result, str):
      ident, node_id = result
      if ident['zone'] != ZONE:
        return f'outside {ZONE}'
      if any(p['node_id'] == node_id for p in self.state.get('orphans', [])):
        return 'previous units not confirmed stopped'
    return result

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if ident['zone'] != ZONE or acc not in ACCELERATORS or self.live():
      raise ValueError(f'Cannot claim {acc} in {ident["zone"]}: only one supported {ZONE} slice may be placed')
    return super().claim(rid, ident, node_id, acc, [])

  def start_setup(self, p):
    # A restart between saving SETUP and dispatching it can safely retry the base launcher.
    p['setup_unit'] = f'{sweep.UNIT}-setup-{PIN[:8]}'
    self.save()
    super().start_setup(p)
    p['setup_started'] = True

  def setup_status(self, p):
    if not p.get('setup_started') and time.time() - p['phase_at'] < sweep.SETUP_DEADLINE:
      self.start_setup(p)
    if not p.get('setup_unit'):
      return ['STOPPED setup was never dispatched'] * p['hosts']
    return super().setup_status(p)

  def worker_script(self):
    return f'{self.src()}/{REL_EVAL}/{SCRIPT.name}'

  def engine_script(self):
    return f'{self.src()}/{REL_EVAL}/{ENGINE_PATH.name}'

  def stage(self, p):
    engine = ENGINE_PATH.read_bytes()
    if len(engine) > 32_768 or hashlib.sha256(engine).hexdigest() != ENGINE_SHA:
      raise ValueError(f'{ENGINE_PATH} does not match the approved engine wrapper SHA-256')
    commands = []
    for contents, digest, destination in ((script_bytes(), SCRIPT_SHA, self.worker_script()),
                                          (engine, ENGINE_SHA, self.engine_script())):
      payload = base64.b64encode(contents).decode()
      staging = destination + '.staging'
      verify = f'echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status'
      verify_staging = f'echo {shlex.quote(digest + "  " + staging)} | sha256sum --check --status'
      commands.append(f'if ! {verify}; then echo {payload} | base64 -d > {shlex.quote(staging)}; '
                      f'{verify_staging}; mv {shlex.quote(staging)} {shlex.quote(destination)}; fi')
    command = 'set -e; ' + '; '.join(commands)
    sweep.per_host(p, lambda host: sweep.ssh(p, command, host, timeout=120))

  def engine_env(self, p, label, target):
    ckpt, compare = target
    return dict(REPO=self.src(), RUNTIME=sweep.RUNTIME, HOST_BASE=sweep.HOST_BASE, LABEL=label,
                CKPT=ckpt, COMPARE='1' if compare else '', HOSTS=p['hosts'] * CHIPS_PER_HOST,
                OUT_PREFIX=self.eval_out(label), EVAL_KEY=sweep.EVAL_KEY, MODEL_REVISION=sweep.SWEEP['model_revision'],
                HOME=f'/home/{sweep.TPU_USER}', PYTHONUNBUFFERED='1', PROTOCOL_KEY=sweep.EVAL_SHA[:12],
                PROTOCOL_SHA=sweep.EVAL_SHA, BENCHMARKS_SHA=sweep.EVAL_PROTOCOL['benchmarks_sha256'],
                CHUNKS=sweep.EVAL_PROTOCOL['chunks'])

  def start_eval(self, p, label):
    pending = p.get('attempt')
    if pending:   # An interrupted launch saved the full unit list before any unit was started.
      self.fail_eval(p, 'controller restarted during eval launch')
      return
    if any(orphan['eval'] == label for orphan in self.state.get('orphans', [])):
      return
    target = self.eval_checkpoint(label)
    if target is None:
      return
    self.stage(p)
    attempt = uuid.uuid4().hex[:8]
    work = f'{sweep.HOST_BASE}/eval/{label}'
    log = f'{work}/run-{attempt}'
    env = self.engine_env(p, label, target)
    units = [[f'{sweep.UNIT}-eval-{label}-{attempt}-w{host * CHIPS_PER_HOST + chip}'
              for chip in range(CHIPS_PER_HOST)] for host in range(p['hosts'])]
    # Set p.eval before any SSH so release and restart can find every possibly started engine.
    p.update(eval=label, attempt=dict(id=attempt, units=units, kind='eval', started_at=time.time(), log=log))
    self.state['evals'][label].update(status='PLACED', session=p['session'], checkpoint=target[0], started_at=time.time())
    self.save()

    def start(host):
      prep = (f'mkdir -p {work}; d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
              'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; ')
      command = ['timeout', '--kill-after=30s', str(EVAL_DEADLINE), 'bash', self.engine_script(),
                 self.worker_script(), f'{log}.data']
      launches = []
      for chip, unit in enumerate(units[host]):
        worker = host * CHIPS_PER_HOST + chip
        launches.append(sweep.systemd_run(unit, command, dict(env, WORKER=worker, CHIP=chip), f'{log}-{worker}.log', work))
      result = sweep.ssh(p, prep + '; '.join(launches), host, timeout=120, check=False)
      started = set((result.stdout or '').splitlines()) & set(units[host])
      if len(started) != CHIPS_PER_HOST:
        raise RuntimeError(f'host {host} started {len(started)}/{CHIPS_PER_HOST} engines: {(result.stderr or "")[-300:]}')

    try:
      sweep.per_host(p, start)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'launch: {exc}')
      return
    self.set_phase(p, 'EVAL')
    self.observe(p, 'RUNNING', phase='EVAL', eval=label)

  def check_eval(self, p):
    label, attempt = p['eval'], p['attempt']

    def probe(host):
      args = shlex.join([attempt['log'], str(host * CHIPS_PER_HOST), *attempt['units'][host]])
      try:
        result = sweep.ssh(p, f'python3 -c {shlex.quote(PROBE)} {args}', host, timeout=120, check=False)
        status = json.loads(sweep.last_line(result))
        if result.returncode or not isinstance(status, list) or len(status) != CHIPS_PER_HOST:
          raise ValueError('incomplete engine status')
        return [dict(item, host=host, chip=chip) for chip, item in enumerate(status)]
      except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return [dict(host=host, ssh_error=str(exc)[-300:])]

    outs = [item for host in sweep.per_host(p, probe) for item in host]
    p['last_poll'] = [{k: v for k, v in item.items() if k != 'tail'} for item in outs]
    remaining = EVAL_DEADLINE - (time.time() - attempt['started_at'])
    if remaining <= 0:
      self.fail_eval(p, 'eval attempt over 4 h')
    elif all(item.get('done') for item in outs):
      self.finish_eval(p, label, min(900, remaining))
    else:
      dead = next((item for item in outs if item.get('active') is False and not item['done']), None)
      if dead:
        self.fail_eval(p, f'host {dead["host"]} chip {dead["chip"]} stopped in {dead["phase"]}: {dead.get("tail", "")[-700:]}')

  def finish_eval(self, p, label, timeout):
    deadline = time.monotonic() + timeout
    try:
      result = sweep.ssh(p, f'python3 {self.src()}/{REL_EVAL}/aggregate.py {self.eval_out(label)} {label} '
                           f'{sweep.EVAL_PROTOCOL["chunks"]}', 0, timeout=timeout, check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'aggregate: {exc}')
      return
    line = sweep.last_line(result)
    if result.returncode or not line.startswith('SUMMARY '):
      self.fail_eval(p, f'aggregate: {line[:300] or (result.stderr or "")[-300:]}')
      return
    summary = json.loads(line[8:])
    entry = self.state['evals'][label]
    if (summary['protocol_sha256'] != [sweep.EVAL_SHA]
        or set(summary['benchmarks']) != set(sweep.EVAL_PROTOCOL['benchmarks'])
        or [item['checkpoint'] for item in summary['conversion']] != [entry['checkpoint']]):
      self.fail_eval(p, 'aggregate protocol, benchmarks or checkpoint differ from the requested eval')
      return
    uri = f'{self.eval_out(label)}/summary.json'
    try:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        self.fail_eval(p, 'aggregate left no time to verify summary.json')
        return
      listing = sweep.ssh(p, f'gcloud storage ls {shlex.quote(uri)}', 0, timeout=remaining, check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'aggregate summary listing: {exc}')
      return
    if listing.returncode or (listing.stdout or '').strip().splitlines() != [uri]:
      self.fail_eval(p, f'aggregate summary missing or listing failed: {uri}')
      return
    sweep.atomic(RUN_DIR / 'results' / f'eval-{label}.json', summary)
    self.clean_attempt(p, complete=True)
    entry.update(status='DONE', session=None, finished_at=time.time(),
                 summary={k: summary.get(k) for k in ('benchmarks', 'format_valid', 'truncated', 'mean_completion_tokens')})
    sweep.log(f'eval {label} DONE: ' + ', '.join(f'{b} acc {v["accuracy"]:.4f} ± {v["accuracy_se"]:.4f}, trunc {v["truncated"]:.3f}'
                                                for b, v in summary['benchmarks'].items()))
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')

  def clean_attempt(self, p, *, complete=False):
    if p.get('attempt'):
      directory = p['attempt']['log'] + '.data'
      # Only free conversion space on failure. A pre-existing attempt can have raw files here.
      paths = [directory] if complete else [f'{directory}/{name}' for name in ('model', 'model.hf-tmp', 'model.staging')]
      try:
        sweep.per_host(p, lambda host: sweep.ssh(p, f'rm -rf -- {shlex.join(paths)}', host, timeout=30, check=False))
      except (RuntimeError, subprocess.TimeoutExpired) as exc:
        sweep.log(f'{p["session"]} cleaning {directory}: {exc}')

  def stop_units(self, p):
    attempt = p.get('attempt')
    units = attempt['units'] if attempt else [[p['setup_unit']] if p.get('setup_unit') else [] for _ in range(p['hosts'])]

    def stop(host):
      if not units[host]:
        return True
      names = shlex.join(units[host])
      services = shlex.join(f'{unit}.service' for unit in units[host])
      # A timed-out launch SSH can still dispatch a unit after this stop. Its wrapper checks this marker.
      cancel = ''
      if attempt:
        marker = Path(attempt['log'] + '.data.cancelled')
        cancel = f'mkdir -p {shlex.quote(str(marker.parent))} && touch {shlex.quote(str(marker))} || exit 1; '
      # The transient units use --collect; an absent unit after a successful query has already stopped.
      command = (f'{cancel}sudo -n systemctl stop {names} 2>/dev/null || true; '
                 f'states=$(systemctl list-units --all --plain --no-legend --no-pager {services}) || exit 1; '
                 '''awk 'NF && $3 != "inactive" && $3 != "failed" { exit 1 }' <<< "$states" && echo STOPPED''')
      try:
        result = sweep.ssh(p, command, host, timeout=120, check=False)
        return result.returncode == 0 and sweep.last_line(result) == 'STOPPED'
      except (RuntimeError, subprocess.TimeoutExpired):
        return False

    if all(sweep.per_host(p, stop)):
      self.clean_attempt(p)
      return True
    return False

  def requeue_eval(self, p, label):
    if not label:
      return
    entry = self.state['evals'][label]
    failure = p.pop('eval_failure', None)
    if failure:
      attempt = p['attempt']['id']
      entry['failures'] = entry.get('failures', 0) + 1
      entry.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=attempt, why=failure[:600]))
      sweep.log(f'{p["session"]} eval {label} attempt {attempt} failed ({entry["failures"]}/{sweep.MAX_EVAL_FAILURES}): {failure[:400]}')
    entry.update(status='FAILED' if entry.get('failures', 0) >= sweep.MAX_EVAL_FAILURES else 'PENDING', session=None)

  def fail_eval(self, p, why):
    p['eval_failure'] = why
    if p['phase'] == 'EVAL' and time.time() - p['attempt']['started_at'] >= EVAL_DEADLINE:
      self.release(p, why, immediate=True)
    elif self.stop_units(p):
      self.requeue_eval(p, p['eval'])
      p.update(eval=None, attempt=None)
      self.set_phase(p, 'READY')
    else:
      self.release(p, why, stopped=False)

  def keep_orphan(self, p, label):
    orphan = {k: p.get(k) for k in ('session', 'tpu_name', 'zone', 'node_id', 'hosts', 'attempt', 'setup_unit')}
    self.state.setdefault('orphans', []).append(dict(orphan, eval=label, since=time.time()))

  def finish_release(self, p, why, stopped):
    if not stopped:
      self.keep_orphan(p, p.get('eval'))
    self.requeue_eval(p, p.get('eval'))
    p.update(eval=None, attempt=None)
    super().release(p, why)

  def release(self, p, why, *, stopped=None, immediate=False):
    if p['phase'] == 'DRAINING':
      return
    if why == 'slice gone or replaced':
      # The name can now refer to a different VM. Chase only after checking the old node ID.
      self.finish_release(p, why, stopped=not (p.get('attempt') or p.get('setup_unit')))
      return
    if stopped is None:
      stopped = self.stop_units(p)
    if stopped or immediate:
      self.finish_release(p, why, stopped)
    else:
      self.set_phase(p, 'DRAINING', release_reason=why)

  def enforce_deadline(self, p):
    now = time.time()
    phase = p['phase']
    if phase in ('CLONE', 'SETUP', 'WAIT_PREPARE', 'READY') and now - p['phase_at'] >= sweep.SETUP_DEADLINE:
      self.state['pool_skip'][p['resource_id']] = now + sweep.SETUP_DEADLINE
      self.release(p, f'{phase} exceeded setup deadline', immediate=True)
      return True
    if phase == 'EVAL' and now - p['attempt']['started_at'] >= EVAL_DEADLINE:
      self.fail_eval(p, 'eval attempt over 4 h')
      return True
    return False

  def drive(self, p):
    if p['phase'] not in ('DRAINING', 'CLOSED'):
      if self.enforce_deadline(p):
        return
      try:
        super().drive(p)
      except (RuntimeError, subprocess.TimeoutExpired):
        if not self.enforce_deadline(p):
          raise
    elif p['phase'] == 'DRAINING':
      if time.time() - p['phase_at'] >= DRAIN_DEADLINE:
        self.finish_release(p, p['release_reason'], stopped=False)
        return
      try:
        gone = self.slice_ok(p) is False
      except (RuntimeError, subprocess.TimeoutExpired) as exc:
        sweep.log(f'{p["session"]} draining: slice check failed: {exc}')
        gone = False
      stopped = not gone and self.stop_units(p)
      if gone or stopped:
        self.finish_release(p, p['release_reason'], stopped)
      else:
        self.observe(p, 'RUNNING', phase='DRAINING')

  def observe(self, p, state_name, **detail):
    was_closed = p.get('closed')
    label = p.get('eval')
    result = super().observe(p, state_name, **detail)
    if p.get('closed') and not was_closed and p['phase'] != 'RELEASING':
      # Base drive continues dispatching after observe(); park the closed placement before it can start anything.
      if not self.stop_units(p):
        self.keep_orphan(p, label)
      self.requeue_eval(p, label)
      p['attempt'] = None
      self.set_phase(p, 'CLOSED')
    return result

  def chase_orphans(self):
    now = time.time()
    keep = []
    for p in self.state.get('orphans', []):
      if now - p['since'] >= ORPHAN_DEADLINE:
        sweep.log(f'{p["session"]} orphan stop deadline expired')
        continue
      if now - p.get('polled_at', 0) >= sweep.POLL_EVERY:
        p['polled_at'] = now
        try:
          node = sweep.describe(p['tpu_name'], p['zone'])
          if node is None or (node.get('id') is not None and str(node['id']) != p['node_id']):
            continue
          if str(node.get('id')) == p['node_id'] and self.stop_units(p):
            continue
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
          sweep.log(f'{p["session"]} orphan slice check: {exc}')
      keep.append(p)
    self.state['orphans'] = keep

  def tick(self):
    self.chase_orphans()
    super().tick()

  def write_status(self, life):
    live, evals = self.live(), self.state['evals']
    phase = ','.join(sorted({p['phase'] for p in live}))
    if not phase:
      phase = ('DONE' if self.all_done() else 'PENDING_CAPACITY' if self.eval_todo() else 'WAITING_FOR_CHECKPOINTS')
    keys = sweep.PLACEMENT_KEYS
    sweep.atomic(sweep.STATUS_PATH, dict(
        at=time.time(), experiment=EXP, lifecycle=life, commit=PIN, protocol_sha256=sweep.EVAL_SHA,
        schema=sweep.EVAL_PROTOCOL['schema'], phase=phase, runs={}, pool=self.pool_note,
        prepare=self.state['prepare'], live_placements=len(live),
        progress=dict(completed=sum(item['status'] == 'DONE' for item in evals.values()), total=len(LABELS), unit='labels'),
        evals={label: {k: item.get(k) for k in ('status', 'session', 'failures', 'summary', 'checkpoint')}
               for label, item in evals.items()},
        placements=[{k: p.get(k) for k in keys} for p in live],
        recent_closed=[{k: p.get(k) for k in keys} for p in self.state['placements'].values()
                       if p.get('closed') and time.time() - p['closed'] < 6 * 3600]))

  def require_active(self):
    life = self.lifecycle()
    if life != 'ACTIVE' and not self.live() and not self.state.get('orphans'):
      sweep.log(f'Jobman lifecycle for {EXP} is {life}; register or set it ACTIVE before starting')
      raise SystemExit(2)
    return life

  def run(self):
    sweep.log(f'Starting {EXP}: protocol {sweep.EVAL_SHA[:12]}, commit {PIN[:12]}, labels {LABELS}')
    try:
      while True:
        try:
          self.require_active()
          self.tick()
          if self.all_done() and not self.live() and not self.state.get('orphans'):
            self.require_active()
            if all(item['status'] == 'DONE' for item in self.state['evals'].values()):
              sweep.jobman('lifecycle', experiment=EXP, state='COMPLETED',
                           note=f'All {len(LABELS)} labels evaluated under {sweep.EVAL_SHA[:12]}. Results: {RUN_DIR / "results"}')
              self.write_status('COMPLETED')
            return
        except Exception as exc:  # pylint: disable=broad-except
          sweep.log(f'Controller tick failed: {type(exc).__name__}: {exc}')
        time.sleep(sweep.TICK)
    finally:
      if self.agent:
        self.agent.close()


def register():
  import yaml
  from jobman.board import BoardRegistry, default_registry_path
  from jobman.board_assignments import request_lock
  from jobman.database import Database

  db = Database()
  entry = dict(id=EXP, title='Gemma 4 E4B 60K SFT epoch math eval', task_kind='inference',
               portable_task=str(Path(__file__).resolve()), compatible_accelerators=list(ACCELERATORS),
               allowed_regions=[REGION], artifact_buckets={REGION: [BUCKET]}, assigned_resource_ids=[],
               checkpoint_id=f'google/gemma-4-E4B@{sweep.SWEEP["model_revision"]}')
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(item['id'] == EXP for item in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      (RUN_DIR / 'control-board.before-register.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.sft60k-eval-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=f'60K math eval protocol {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('register', 'labels', 'candidates', 'run'))
  args = parser.parse_args()
  try:
    configure()
    script_bytes()
  except (OSError, ValueError, subprocess.CalledProcessError) as exc:
    parser.error(str(exc))

  if args.action == 'register':
    register()
    return
  controller = Supervisor()
  if args.action == 'labels':
    print(json.dumps({label: dict(checkpoint=(controller.eval_checkpoint(label) or [None])[0], out=controller.eval_out(label))
                      for label in LABELS}, indent=1))
  elif args.action == 'candidates':
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  else:
    controller.require_active()
    controller.save()
    controller.run()


if __name__ == '__main__':
  main()
