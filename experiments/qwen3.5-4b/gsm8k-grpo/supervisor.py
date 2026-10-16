"""Controller-side supervisor for the Qwen3.5-4B GSM8K GRPO run (user unit qwen35-gsm8k-supervisor.service).

Every tick it observes the coordinator and host agents, heartbeats the Jobman claim with the
measured optimizer step, records the latest durable checkpoint, syncs W&B, and recovers:

- coordinator or agent failed, or no heartbeat for STALE_SECONDS: stop, close the claim, and start
  again from the latest durable checkpoint (launch.py start);
- the TPU behind the Jobman resource changed (spot replacement): stage and set up the new slice
  first. While the resource has no READY slice the run waits; it never provisions capacity.

Failures without measured progress are counted per TPU instance (node id) and reset on progress or
on a new instance. They never stop recovery unless JOBMAN_RETRY_LIMIT is set.
Earlier attempts' bucket checkpoints are cleaned up by retention.py once a newer restore point is verified.
Status: <run-dir>/supervisor-status.json (atomic).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch  # pylint: disable=wrong-import-position
sys.path.insert(0, str(HERE / 'worker'))
import checkpoint_policy  # pylint: disable=wrong-import-position
from checkpoint_policy import bucket_due  # pylint: disable=wrong-import-position
from retention import Retention  # pylint: disable=wrong-import-position

CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes()
                                   for n in ('supervisor.py', 'launch.py', 'retention.py'))).hexdigest()[:16]
STALE_SECONDS = 45 * 60
WANDB_EVERY = 600
TICK = 60
DEFAULT_RUN_DIR = '/home/rebecca/qwen35-4b-gsm8k-grpo-20261012'
BUCKET_PREFIX = 'qwen35-gsm8k-grpo'  # attempts commit to gs://<bucket>/<prefix>/<run_id>/step-NNNNN
retention = None  # Retention, set in main


def make_retention(run_dir):
  return Retention(run_dir, launch.BUCKET, BUCKET_PREFIX, launch.EXPERIMENT_ID, launch.JOBMAN_PY,
                   checkpoint_policy.KEEP_EVERY, checkpoint_policy.TOTAL_STEPS, log=lambda m: print(m, flush=True))


def save(path, value):
  t = Path(str(path) + '.tmp')
  t.write_text(json.dumps(value, indent=2, default=str))
  t.replace(path)


def read_remote(identity):
  """Coordinator status from host 0 and agent status from every host."""
  def probe(w):
    files = ['worker-status.json'] + (['coordinator-status.json', 'latest-committed.json'] if w == 0 else [])
    code = ('import json,pathlib;r=pathlib.Path("%s");out={}\n'
            'for n in %r:\n'
            ' p=r/n\n'
            ' try:out[n]=json.loads(p.read_text())\n'
            ' except Exception:out[n]=None\n'
            'print(json.dumps(out))') % (launch.RUN, files)
    p = launch.ssh('python3 -c ' + shlex.quote(code), worker=w, check=False, identity=identity, timeout=120)
    try:
      return json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
      return {'ssh_error': (p.stderr or p.stdout)[-300:]}
  return launch.per_worker(probe, identity)


def units_active(identity, run_id):
  tag = run_id[:8]
  def probe(w):
    names = [f'qwen35g-agent-{tag}-w{w}'] + ([f'qwen35g-coordinator-{tag}'] if w == 0 else [])
    p = launch.ssh(' ; '.join(f'systemctl is-active {n}' for n in names), worker=w, check=False, identity=identity)
    return p.stdout.split()
  return launch.per_worker(probe, identity)


def tick(args, sv):
  state = launch.load_state(args)
  now = time.time()
  status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=now, experiment=launch.EXPERIMENT_ID)
  request = Path(args.run_dir) / 'redeploy-request.json'
  if request.exists():
    # launch.py redeploy: stop at the next bucket commit, or restage at the next launch if none is running.
    if state.get('running'):
      state.setdefault('redeploy', json.loads(request.read_text()))
    else:
      state.update(staged_node=None, staged_node_id=None, setup_unit=None)
    launch.save_state(args, state)
    request.unlink()
  try:
    # Record the latest attempt's restore point, then delete superseded earlier attempts once one is verified.
    retention.observe(state, None)
  except Exception as e:  # retention must never stop supervision
    status['retention_error'] = str(e)[-300:]
  status['retention'] = retention.maybe_run(state)
  if state.get('paused'):
    status.update(phase='PAUSED', reason=state['paused'])
    return status
  identity = launch.node()
  try:
    described = launch.describe(identity)
  except subprocess.CalledProcessError:
    described = {}
  node_id = str(described.get('id'))
  ready = described.get('state') == 'READY' and described.get('health') in (None, 'HEALTHY')
  status.update(tpu_name=identity['tpu_name'], node_id=node_id, tpu_state=described.get('state'),
                tpu_health=described.get('health'))
  if (not ready and described.get('state') == 'READY' and state.get('running')
      and state.get('node_id') == node_id):
    # Same READY instance with a health flag (e.g. UNHEALTHY_MAINTENANCE): keep supervising the run;
    # the worker heartbeat/exit checks below decide whether it actually failed. Only new launches
    # require a HEALTHY slice. (2026-10-10 04:23 a transient flag stopped a healthy step-7 update.)
    ready = True
  if sv.get('node_id') != node_id:
    sv.update(node_id=node_id, failures=0)
  if not ready:
    if state.get('running'):
      # The claimed slice was preempted or deleted: close the claim on cloud evidence, and count it once.
      launch.cmd_stop(argparse.Namespace(**vars(args), reason=f'slice {state.get("tpu_name")} preempted or deleted'))
      record_failure(sv, f'slice {state.get("tpu_name")} gone ({described.get("state")})')
    # Move to another candidate slot that is READY with idle chips, if any.
    moved = launch.select_resource(args)
    if not moved:
      status.update(phase='WAITING_FOR_CAPACITY', reason=f'{identity["tpu_name"]} is {described.get("state")}; '
                                                          f'no other candidate slice is READY and idle')
      return status
    return recover(args, launch.load_state(args), moved, str(launch.describe(moved).get('id')), status, sv)

  if state.get('running') and state.get('node_id') != node_id:
    # The claim's slice is gone; close it before staging the replacement.
    record_failure(sv, f'TPU instance changed {state.get("node_id")} -> {node_id}')
    launch.cmd_stop(argparse.Namespace(**vars(args), reason='TPU instance replaced'))
    state = launch.load_state(args)

  if not state.get('running'):
    if state.get('completed'):
      status.update(phase='COMPLETED', optimizer_step=state.get('optimizer_step'))
      return status
    return recover(args, state, identity, node_id, status, sv)

  remote = read_remote(identity)
  coordinator = (remote[0] or {}).get('coordinator-status.json') or {}
  agents = [(r or {}).get('worker-status.json') or {} for r in remote]
  latest = (remote[0] or {}).get('latest-committed.json')
  step = coordinator.get('step', state.get('optimizer_step'))
  phase = coordinator.get('phase')
  heartbeat = max([a.get('heartbeat_at') or 0 for a in agents] + [coordinator.get('at') or 0])
  if latest and latest.get('step', -1) > state.get('latest_durable_step', -1):
    prefix = f'gs://{launch.BUCKET}/{BUCKET_PREFIX}/{state["run_id"]}/step-{latest["step"]:05d}'
    state.update(latest_durable=prefix + '/COMMITTED.json', latest_durable_step=latest['step'])
  if isinstance(step, int) and step > state.get('optimizer_step', -1):
    state.update(optimizer_step=step, progress_at=now)
    sv['failures'] = 0
  launch.save_state(args, state)
  try:
    retention.observe(state, coordinator)  # progress past the start point verifies that checkpoint
  except Exception as e:
    status['retention_error'] = str(e)[-300:]
  status.update(run_id=state['run_id'], phase=phase, optimizer_step=state.get('optimizer_step'),
                progress_at=state.get('progress_at'), latest_durable_step=state.get('latest_durable_step'),
                heartbeat_age=round(now - heartbeat) if heartbeat else None,
                agents=[dict(worker=i, phase=a.get('phase'), exit_code=a.get('exit_code'), heartbeat_at=a.get('heartbeat_at'))
                        for i, a in enumerate(agents)], ssh_errors=[r.get('ssh_error') for r in remote if r.get('ssh_error')])
  launch.jobman_observe(state, 'RUNNING', dict(phase=phase, optimizer_step=state.get('optimizer_step'),
                                               observed_at=now, worker_status=f'{launch.RUN}/worker-status.json',
                                               supervisor_status=str(Path(args.run_dir) / 'supervisor-status.json')))
  if now - sv.get('wandb_at', 0) > WANDB_EVERY:
    sv['wandb_at'] = now
    try:
      launch.cmd_sync_wandb(args)
    except Exception as e:  # tracking must never stop training
      status['wandb_error'] = str(e)[-300:]

  redeploy = state.get('redeploy')
  if redeploy and phase == 'STOPPED_AT_CHECKPOINT_BOUNDARY':
    # Planned stop right after a bucket commit: not a failure. Restage HEAD and resume from that commit.
    launch.cmd_stop(argparse.Namespace(**vars(args), reason='redeploy: ' + redeploy['reason'][:150]))
    state = launch.load_state(args)
    state.setdefault('redeploys', []).append(dict(redeploy, stopped_at=now, step=state.get('latest_durable_step')))
    state.pop('redeploy', None)
    state.update(staged_node=None, staged_node_id=None, setup_unit=None)
    launch.save_state(args, state)
    return recover(args, state, identity, node_id, status, sv)
  if redeploy and not redeploy.get('stop_requested_at') and phase == 'ROLLOUT' and isinstance(step, int) \
      and bucket_due(step + 1):
    # The coordinator checks stop-after-step after each commit; asking during the rollout of a
    # bucket step leaves the whole update (>5 min) before that commit, so the stop lands on it.
    launch.ssh(f'touch {launch.RUN}/stop-after-step', worker=0, identity=identity)
    redeploy.update(stop_requested_at=now, stop_after_step=step + 1)
    launch.save_state(args, state)
  if redeploy:
    status['redeploy'] = redeploy
  if phase == 'COMPLETED':
    launch.cmd_stop(argparse.Namespace(**vars(args), reason='completed'))
    state = launch.load_state(args)
    state['completed'] = now
    launch.save_state(args, state)
    status['phase'] = 'COMPLETED'
    return status
  active = units_active(identity, state['run_id'])
  dead = [w for w, a in enumerate(active) if any(x != 'active' for x in a)]
  failed = phase == 'FAILED' or any(a.get('phase') == 'FAILED' for a in agents) or dead
  stale = heartbeat and now - heartbeat > STALE_SECONDS
  if failed or stale:
    reason = f'phase={phase} dead_units={dead} stale={bool(stale)} error={coordinator.get("error", "")[:300]}'
    record_failure(sv, reason)
    collect_failure(args, state, identity, reason)
    launch.cmd_stop(argparse.Namespace(**vars(args), reason=reason[:200]))
    return recover(args, launch.load_state(args), identity, node_id, status, sv)
  return status


def record_failure(sv, reason):
  sv['failures'] = sv.get('failures', 0) + 1
  sv.setdefault('history', []).append(dict(at=time.time(), node_id=sv.get('node_id'), reason=reason))
  sv['history'] = sv['history'][-50:]


def collect_failure(args, state, identity, reason):
  """Keep the failing attempt's logs locally before any retry."""
  dest = Path(args.run_dir) / 'failures' / f'{state["run_id"]}-{int(time.time())}'
  dest.mkdir(parents=True, exist_ok=True)
  (dest / 'reason.txt').write_text(reason)
  for w in range(launch.hosts(identity)):
    p = launch.ssh(f'tail -c 200000 {launch.RUN}/worker.log; echo; tail -c 50000 {launch.RUN}/agent.log; '
                   f'tail -c 100000 {launch.RUN}/coordinator.log 2>/dev/null', worker=w, check=False, identity=identity)
    (dest / f'worker-{w}.log').write_text(p.stdout)


def recover(args, state, identity, node_id, status, sv):
  limit = os.environ.get('JOBMAN_RETRY_LIMIT')
  if limit and sv.get('failures', 0) >= int(limit):
    status.update(phase='BLOCKED_RETRY_LIMIT', failures=sv['failures'])
    return status
  # Restage when the instance changed or the committed code moved on (a fix must reach a slice it was claimed on).
  if (state.get('staged_node') != identity['tpu_name'] or state.get('staged_node_id') != node_id
      or state.get('bundle_key') != launch.bundle_key()[0]):
    launch.cmd_stage(args)
    state = launch.load_state(args)
    state['staged_node_id'] = node_id
    launch.save_state(args, state)
  setup = launch.setup_status(state, identity)
  if any(s.startswith('STOPPED') for s in setup) or not state.get('setup_unit'):
    launch.cmd_setup(args)
    status.update(phase='SETTING_UP')
    return status
  if any(not s.startswith('READY') for s in setup):
    status.update(phase='SETTING_UP', setup=setup)
    return status
  idle = launch.devices_idle(identity)
  if idle != ['IDLE'] * launch.hosts(identity):
    status.update(phase='WAITING_FOR_IDLE_DEVICES', devices=idle)
    return status
  launch.cmd_start(args)
  state = launch.load_state(args)
  try:
    retention.observe(state, None)
  except Exception as e:
    status['retention_error'] = str(e)[-300:]
  status.update(phase='STARTED', run_id=state.get('run_id'), from_step=state.get('start_point', {}).get('step'),
                failures=sv.get('failures', 0))
  return status


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--run-dir', default=DEFAULT_RUN_DIR)
  parser.add_argument('--tmp', default='/tmp')
  parser.add_argument('--shard', default='production')
  args = parser.parse_args()
  global retention
  retention = make_retention(args.run_dir)
  status_path = Path(args.run_dir) / 'supervisor-status.json'
  sv_path = Path(args.run_dir) / 'supervisor-state.json'
  sv = json.loads(sv_path.read_text()) if sv_path.exists() else {}
  while True:
    try:
      status = tick(args, sv)
      status['failures_without_progress'] = sv.get('failures', 0)
    except (Exception, SystemExit):  # launch.py raises SystemExit; report it and retry next tick
      status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=time.time(), phase='SUPERVISOR_ERROR',
                    error=traceback.format_exc()[-2000:], failures_without_progress=sv.get('failures', 0))
    save(sv_path, sv)
    save(status_path, status)
    print(json.dumps({k: status.get(k) for k in ('phase', 'optimizer_step', 'heartbeat_age', 'failures_without_progress')}),
          flush=True)
    time.sleep(TICK)


if __name__ == '__main__':
  main()
