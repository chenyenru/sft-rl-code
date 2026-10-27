"""Automatic recovery for the Gemma 4 DAPO run on its Jobman slice (systemd user unit).

Every minute:
- Resolve the slice's current TPU through Jobman. A recovered or replaced
  slice gets a new name and id.
- Without an active attempt: when the TPU is READY and every host is idle,
  stage the committed bundle, build the runtime and start the workers. MaxText
  resumes from the latest checkpoint under the same run name.
- With an active attempt: heartbeat Jobman with the measured optimizer step.
- If a worker exits short of the final step: stop its peers, archive the
  logs, close the claim, count the failure against the TPU instance id, and
  retry. There is no cap unless JOBMAN_RETRY_LIMIT is set.
- Preemption or a vanished TPU closes the claim without counting a failure.
- On completion: verify the final checkpoint's metadata in GCS, mark the
  claim SUCCEEDED and the experiment COMPLETED, then exit.
- Every 30 minutes, the offline W&B run on the hosts is synced from the
  controller. No credential is copied to a TPU.

State: <run dir>/supervisor-state.json. Status: <run dir>/supervisor-status.json.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/home/rebecca/controller')
import controller_guard  # pylint: disable=wrong-import-position
import launch  # pylint: disable=wrong-import-position

UNIT = 'gemma4-deepscaler-dapo-supervisor.service'
POLL_SECONDS = 60
WANDB_SYNC_SECONDS = 1800
# A rollout step takes ~56 min; restore + compile before the first update adds ~1 h.
STALL_SECONDS = 3 * 3600
WANDB_ENTITY = 'yec01764'
WANDB_PY = '/home/rebecca/gemma4-26b-gsm8k-20260911/wandb-observer-venv/bin/python'
WANDB_CLI = '/home/rebecca/gemma4-26b-gsm8k-20260911/wandb-observer-venv/bin/wandb'


def atomic(path, value):
  tmp = Path(str(path) + '.tmp')
  tmp.write_text(json.dumps(value, indent=2, default=str))
  tmp.replace(path)


class Supervisor:

  def __init__(self, args):
    self.args = args
    self.root = Path(args.run_dir)
    self.root.mkdir(parents=True, exist_ok=True)
    self.state_path = self.root / 'supervisor-state.json'
    self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else dict(
        attempts=0, failures_without_progress={}, last_optimizer_step=0, history=[])
    self.guard = controller_guard.Guard(
        self.root, UNIT,
        required=[str(HERE / f) for f in ('launch.py', 'supervise.py', 'recipe.yml', 'runtime/entry.py',
                                         'runtime/layouts.py', 'runtime/validated-gsm8k-settings.json')],
        watch=[HERE / 'launch.py', HERE / 'supervise.py'])

  # ---- bookkeeping -------------------------------------------------------
  def save(self):
    atomic(self.state_path, self.state)

  def status(self, phase, **kw):
    self.state['phase'] = phase
    self.state['reason'] = kw.get('reason')
    self.save()
    record = dict(phase=phase, at=time.time(), controller=dict(code_sha=self.guard.sha, pid=os.getpid()),
                  attempt=self.state.get('attempt', {}).get('run_id'), node=self.state.get('node'),
                  optimizer_step=self.state.get('last_optimizer_step'), total=self.args.rollout_steps * 2,
                  last_progress_at=self.state.get('last_progress_at'),
                  failures_without_progress=self.state.get('failures_without_progress'), **kw)
    atomic(self.root / 'supervisor-status.json', record)
    print(json.dumps(record, default=str)[:600], flush=True)

  def attempt_args(self, attempt_dir):
    return types.SimpleNamespace(run_dir=str(attempt_dir), shard=self.args.shard, heads=self.state['heads'],
                                 rollout_steps=self.args.rollout_steps, checkpoint=True,
                                 reason='', lines=1)

  # ---- cloud and hosts ---------------------------------------------------
  def resolve_node(self, placement):
    """Point launch at the placement's current TPU (Jobman follows replacements) and describe it."""
    launch.use(placement)
    code = ('import json,sys;from jobman.database import Database;'
            'print(json.dumps(Database().resource_observation_identity(sys.argv[1])))')
    p = subprocess.run([launch.JOBMAN_PY, '-c', code, launch.RESOURCE_ID], capture_output=True, text=True,
                       check=True)
    ident = json.loads(p.stdout)
    if not ident or ident.get('accelerator') != launch.ACCELERATOR or not ident.get('zone', '').startswith('us-east5'):
      return None
    launch.use(placement, node=ident['tpu_name'], zone=ident['zone'])
    base = dict(placement=placement, accelerator=launch.ACCELERATOR, name=launch.NODE, zone=launch.ZONE)
    try:
      st, health, node_id = launch.node_state()
    except subprocess.CalledProcessError as e:
      return dict(base, state='NOT_FOUND' if 'NOT_FOUND' in (e.stderr or '') else 'UNKNOWN')
    return dict(base, id=node_id, state=st, health=health)

  def use_attempt_node(self, attempt):
    node = attempt['node']
    launch.use(node.get('placement', 'east5-v5p32'), node=node['name'], zone=node['zone'])

  def worker_states(self, attempt):
    run, units = attempt['run'], attempt['units']

    def probe(w):
      cmd = (f'systemctl is-active --quiet {units[w]} && echo ACTIVE || echo GONE; '
             f'cat {run}/worker-{w}.status.json 2>/dev/null || echo null; echo; '
             f'cat {run}/worker-{w}.audit/production-progress.json 2>/dev/null || echo null')
      lines = [x for x in launch.ssh(cmd, worker=w).stdout.strip().splitlines() if x.strip()]
      return dict(active=lines[0] == 'ACTIVE', status=json.loads(lines[1]), progress=json.loads(lines[2]))
    return launch.per_worker(probe)

  # ---- attempt lifecycle -------------------------------------------------
  def try_start(self, node):
    if not (node.get('state') == 'READY' and node.get('health') in (None, 'HEALTHY')):
      return self.status('PENDING_CAPACITY', reason=f"TPU {node.get('name')} is {node.get('state')}/{node.get('health')}")
    if launch.devices_idle() != ['IDLE'] * launch.HOSTS:
      return self.status('PENDING_CAPACITY', reason='TPU devices busy on at least one host')
    limit = os.environ.get('JOBMAN_RETRY_LIMIT')
    failures = self.state['failures_without_progress'].get(node['id'], 0)
    if limit and failures >= int(limit):
      return self.status('BLOCKED_RETRY_LIMIT', reason=f'{failures} failures without progress on {node["id"]}')
    self.state['attempts'] += 1
    attempt_dir = self.root / ('attempt-%03d' % self.state['attempts'])
    attempt_dir.mkdir(parents=True, exist_ok=True)
    self.status('STAGING', attempt_dir=str(attempt_dir))
    if 'heads' not in self.state:  # pin the code at the first launch; retries stage the same commits
      self.state['heads'] = launch.bundle_key()[1]
    key, heads = launch.bundle_key(self.state['heads'])
    a = self.attempt_args(attempt_dir)
    src = f'{launch.HOST_ROOT}/src/{key}'
    probe = f'test -d {src} && test -f {launch.RUNTIME}/{launch.TPU_INFERENCE_SRC.name} && echo YES || echo NO'
    present = launch.per_worker(lambda w: launch.ssh(probe, worker=w).stdout.split()[-1])
    if present == ['YES'] * launch.HOSTS:  # usable staging from an earlier attempt on this TPU
      launch.save_state(a, dict(bundle_key=key, heads=heads, src=src, staged_at=time.time(), reused_staging=True))
    else:
      launch.cmd_stage(a)
    try:
      self.prepare_runtime(a)
    except Exception:
      self.count_failure(node['id'])
      raise
    try:
      launch.cmd_start(a)
    except SystemExit as e:
      return self.status('PENDING_CAPACITY', reason=f'start refused: {e}')
    started = launch.load_state(a)
    self.state['attempt'] = dict(placement=node['placement'], dir=str(attempt_dir), run_id=started['run_id'], run=started['run'],
                                 units=started['units'], node=node, started_at=time.time(),
                                 claim=started['claim'], progress_at=time.time())
    self.status('STARTED')
    return True

  def start_on_first_free(self):
    """Start on the first placement (in launch.PLACEMENTS order) whose TPU is READY with idle devices."""
    waiting = {}
    for placement in launch.PLACEMENTS:
      node = self.resolve_node(placement)
      self.state['node'] = node
      if node is None:
        waiting[placement] = 'no us-east5 TPU in Jobman for ' + launch.RESOURCE_ID
        continue
      if self.try_start(node):
        return
      waiting[placement] = self.state.get('reason')
    self.status('PENDING_CAPACITY', reason='; '.join(f'{k}: {v}' for k, v in waiting.items()))

  def count_failure(self, node_id):
    self.state['failures_without_progress'][node_id] = self.state['failures_without_progress'].get(node_id, 0) + 1
    self.save()

  def prepare_runtime(self, a):
    launch.cmd_setup(a)
    deadline = time.time() + 3 * 3600
    while True:
      states = launch.setup_status(launch.load_state(a))
      if all(s.startswith('READY') for s in states):
        break
      if any('STOPPED' in s for s in states) or time.time() > deadline:
        raise RuntimeError('Runtime setup failed: ' + ' | '.join(s[-300:] for s in states))
      self.status('SETUP_RUNTIME', hosts=[s[:40] for s in states])
      time.sleep(POLL_SECONDS)

  def close_attempt(self, reason, failed, tpu_gone=False):
    attempt = self.state['attempt']
    a = self.attempt_args(attempt['dir'])
    if tpu_gone:
      # The TPU that ran the workers no longer exists (or was replaced): that is the absence evidence.
      # Jobman finalises absence only for claims older than 10 min; close_claims keeps reporting until LOST.
      self.state.setdefault('unclosed_claims', []).append(dict(claim=attempt['claim'], reason=reason))
      self.close_claims()
    else:
      self.use_attempt_node(attempt)
      try:
        launch.cmd_collect(a)
      except Exception as e:  # pylint: disable=broad-exception-caught
        reason += f' (log archive failed: {e})'
      try:
        launch.cmd_stop(types.SimpleNamespace(**{**vars(a), 'reason': reason}))
      except SystemExit as e:  # a unit is still active: keep the attempt and retry the stop next tick
        raise RuntimeError(f'stop incomplete: {e}') from e
    self.state.pop('attempt')
    if failed:
      self.count_failure(attempt['node'].get('id'))
    self.state['history'].append(dict(attempt, ended_at=time.time(), reason=reason, failed=failed))
    self.status('RECOVERING', reason=reason)

  def close_claims(self):
    """Report ABSENT for claims of attempts whose TPU is gone until Jobman marks them LOST."""
    still = []
    for c in self.state.get('unclosed_claims', []):
      try:
        launch.jobman_observe(c, 'ABSENT', dict(phase='TPU_GONE', reason=c['reason'], observed_at=time.time()))
        if launch.claim_state(c) != 'LOST':
          still.append(c)
      except subprocess.CalledProcessError as e:
        if 'completed or superseded' not in (e.stderr or ''):
          still.append(c)
    self.state['unclosed_claims'] = still
    self.save()

  def observe(self, node):
    attempt = self.state['attempt']
    replaced = node is not None and node.get('id') and node['id'] != attempt['node'].get('id')
    if node is None or replaced or node.get('state') in ('NOT_FOUND', 'PREEMPTED'):
      return self.close_attempt(f'TPU replaced or gone: {node}', failed=False, tpu_gone=True)
    if node.get('state') != 'READY':  # UNKNOWN (describe failed), REPAIRING, ...: observe again next tick
      return self.status('WAITING_TPU_STATE', reason=f"TPU {node.get('name')} is {node.get('state')}")
    if node.get('health') == 'UNHEALTHY_MAINTENANCE':
      return self.status('WAITING_TPU_MAINTENANCE')
    workers = self.worker_states(attempt)
    steps = [int((w.get('progress') or {}).get('optimizer_step', 0)) for w in workers]
    step = min(steps)
    if step > attempt.get('best_step', -1):
      if 'best_step' in attempt:  # an update completed in this attempt: measured progress
        self.state['last_progress_at'] = time.time()
        self.state['failures_without_progress'][attempt['node']['id']] = 0
      elif step and step < self.state['last_optimizer_step']:
        self.state.setdefault('lost_progress', []).append(dict(
            attempt=attempt['run_id'], resumed_at=step, previous=self.state['last_optimizer_step']))
      attempt['best_step'] = step
      attempt['progress_at'] = time.time()
      self.state['last_optimizer_step'] = max(self.state['last_optimizer_step'], step)
    exited = [w for w in workers if not w['active']]
    total = self.args.rollout_steps * 2
    if exited:
      codes = [(w.get('status') or {}).get('exit_code') for w in workers]
      if step >= total and all(c == 0 for c in codes):
        return self.complete(attempt, step)
      return self.close_attempt(f'worker exit before step {total} at optimizer step {step}: exit codes {codes}',
                                failed=True)
    if time.time() - attempt['progress_at'] > STALL_SECONDS:
      return self.close_attempt(f'no optimizer progress for {STALL_SECONDS // 3600} h at step {step}', failed=True)
    launch.jobman_observe(dict(claim=attempt['claim']), 'RUNNING', dict(
        phase='TRAINING' if step else 'STARTING', optimizer_step=self.state['last_optimizer_step'],
        current_attempt_step=step, observed_at=time.time(),
        tracking=dict(root=attempt['run'], total_steps=total, wandb_project=launch.WANDB_PROJECT,
                      wandb_url=(self.state.get('wandb') or {}).get('url'))))
    self.status('TRAINING' if step else 'STARTING', current_attempt_step=step)
    if time.time() - self.state.get('wandb_synced_at', 0) > WANDB_SYNC_SECONDS:
      self.sync_wandb(attempt)

  def complete(self, attempt, step):
    self.use_attempt_node(attempt)
    run, job = attempt['run'], launch.EXPERIMENT_ID + '-' + self.args.shard
    uri = f'{launch.OUTPUT}/{job}/checkpoints/actor/{step}/_CHECKPOINT_METADATA'
    meta = subprocess.run(['gcloud', 'storage', 'cat', uri], capture_output=True, check=True).stdout
    m = json.loads(meta)
    if not m.get('commit_timestamp_nsecs') or not {'model_params', 'optimizer_state'} <= set(m.get('item_handlers', {})):
      return self.close_attempt(f'final checkpoint metadata incomplete at {uri}', failed=True)
    import hashlib  # pylint: disable=import-outside-toplevel
    checksum = hashlib.sha256(meta).hexdigest()
    code = ('import json,sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
            'q=json.loads(sys.stdin.read());S=ExternalRuns(Database());'
            'S.observe(q["token"],"SUCCEEDED",detail=json.dumps(q["detail"]),output_uri=q["uri"],output_checksum=q["sha"]);'
            'Database().set_experiment_lifecycle(q["exp"],"COMPLETED",note=q["note"])')
    subprocess.run([launch.JOBMAN_PY, '-c', code], check=True, capture_output=True, text=True, input=json.dumps(dict(
        token=attempt['claim']['claim_token'], uri=uri.rsplit('/', 1)[0], sha=checksum, exp=launch.EXPERIMENT_ID,
        detail=dict(phase='TRAINING_COMPLETE', optimizer_step=step, run=run),
        note=f'{step} optimizer updates; final full-state checkpoint {uri.rsplit("/", 1)[0]}')))
    self.sync_wandb(attempt)
    launch.cmd_collect(self.attempt_args(attempt['dir']))
    self.state['completed'] = dict(at=time.time(), step=step, checkpoint=uri.rsplit('/', 1)[0], sha256=checksum)
    self.status('TRAINING_COMPLETE')

  def sync_wandb(self, attempt):
    """Copy the offline run from JAX process 0's host and sync it from the controller."""
    self.use_attempt_node(attempt)
    run = attempt['run']
    dest = Path(attempt['dir']) / 'wandb-sync'
    dest.mkdir(parents=True, exist_ok=True)
    for w in range(launch.HOSTS):
      p = launch.ssh(f'ls -d {run}/wandb/wandb/offline-run-* 2>/dev/null | head -1', worker=w, check=False)
      src = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
      if not src.startswith(run):
        continue
      with (dest / 'run.tar').open('wb') as f:
        subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', launch.NODE, f'--project={launch.PROJECT}',
                        f'--zone={launch.ZONE}', f'--worker={w}', f'--ssh-key-file={launch.SSH_KEY}', '--quiet',
                        f'--command=tar -C {Path(src).parent} -cf - {Path(src).name}'],
                       stdout=f, stderr=subprocess.DEVNULL, timeout=900, check=True)
      subprocess.run(['tar', '-xf', str(dest / 'run.tar'), '-C', str(dest)], check=True)
      run_id = '%s-%s-%s' % (launch.EXPERIMENT_ID, self.args.shard, attempt['run_id'][:8])
      p = subprocess.run([WANDB_CLI, 'sync', '--entity', WANDB_ENTITY, '--project', launch.WANDB_PROJECT, '--id',
                          run_id, str(dest / Path(src).name)], capture_output=True, text=True, cwd='/tmp', timeout=1800)
      self.state['wandb'] = dict(run_id=run_id, url=f'https://wandb.ai/{WANDB_ENTITY}/{launch.WANDB_PROJECT}/runs/{run_id}',
                                 synced_at=time.time(), returncode=p.returncode, tail=p.stdout[-300:])
      break
    self.state['wandb_synced_at'] = time.time()
    self.save()

  # ---- main loop ----------------------------------------------------------
  def run(self):
    self.guard.preflight()
    while not self.state.get('completed'):
      try:
        self.guard.tick()
        if self.state.get('unclosed_claims'):
          self.close_claims()
        attempt = self.state.get('attempt')
        if attempt:  # one placement at a time: only the attempt's own slot is watched
          node = self.resolve_node(attempt.get('placement', 'east5-v5p32'))
          self.state['node'] = node
          self.observe(node)
        else:
          self.start_on_first_free()
      except Exception as e:  # pylint: disable=broad-exception-caught
        self.state['last_error'] = dict(at=time.time(), error=str(e)[:2000], traceback=traceback.format_exc()[-4000:])
        self.status('SUPERVISOR_ERROR', error=str(e)[:500])
      time.sleep(POLL_SECONDS)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run-dir', default='/home/rebecca/gemma4-deepscaler-dapo-20261008/runs/main')
  parser.add_argument('--shard', default='main')
  parser.add_argument('--rollout-steps', type=int, default=200)
  Supervisor(parser.parse_args()).run()


if __name__ == '__main__':
  main()
