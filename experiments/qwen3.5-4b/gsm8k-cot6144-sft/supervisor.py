"""Controller-side supervisor for the Qwen3.5-4B GSM8K CoT SFT (user unit qwen35-gsm8k-sft-supervisor.service).

Order (user 2026-10-12): runs on the us-east5-a v5p-64 after qwen35-4b-base-gsm8k-grpo-20261012 completes.
Each tick: wait for that run, then for a READY slice with idle chips and no active claim; stage + set up when the
TPU instance changed; start; then observe the tracked host status files, heartbeat Jobman with the measured
optimizer step, sync W&B, and recover failed or stale attempts (MaxText resumes from the bucket checkpoints).
Failures without progress are counted per TPU instance and never stop recovery unless JOBMAN_RETRY_LIMIT is set.
Status: <run-dir>/supervisor-status.json (atomic).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch  # pylint: disable=wrong-import-position
rl = launch.rl

CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'launch.py'))).hexdigest()[:16]
STALE_SECONDS = 30 * 60
WANDB_EVERY = 600
TICK = 60
FINAL = launch.RECIPE['trainer_steps']


def save(path, value):
  t = Path(str(path) + '.tmp')
  t.write_text(json.dumps(value, indent=2, default=str))
  t.replace(path)


def final_checkpoint_exists():
  out = launch.RECIPE['output']
  uri = f'{out["base_output_directory"]}/{out["run_name"]}/checkpoints/{FINAL}/_CHECKPOINT_METADATA'
  p = subprocess.run(['gcloud', 'storage', 'objects', 'describe', uri, '--format=value(name)'], capture_output=True, text=True)
  return uri if p.returncode == 0 else None


def lifecycle(state_name, note):
  code = ('import sys;from jobman.database import Database;'
          'Database().set_experiment_lifecycle(sys.argv[1],sys.argv[2],note=sys.argv[3])')
  subprocess.run([rl.JOBMAN_PY, '-c', code, launch.EXPERIMENT_ID, state_name, note], check=True, capture_output=True, text=True)


def record_failure(sv, reason):
  sv['failures'] = sv.get('failures', 0) + 1
  sv.setdefault('history', []).append(dict(at=time.time(), node_id=sv.get('node_id'), reason=reason))
  sv['history'] = sv['history'][-50:]


def collect_failure(args, state, node, reason):
  dest = Path(args.run_dir) / 'failures' / f'{state["run_id"]}-{int(time.time())}'
  dest.mkdir(parents=True, exist_ok=True)
  (dest / 'reason.txt').write_text(reason)
  for w in range(rl.HOSTS):
    p = rl.ssh(f'tail -c 300000 {launch.RUN}/sft-worker.log; echo; tail -c 50000 {launch.RUN}/sft-unit.log', worker=w, check=False, identity=node)
    (dest / f'worker-{w}.log').write_text(p.stdout)


def launchable(args, state, node, node_id, status, sv):
  limit = os.environ.get('JOBMAN_RETRY_LIMIT')
  if limit and sv.get('failures', 0) >= int(limit):
    status.update(phase='BLOCKED_RETRY_LIMIT', failures=sv['failures'])
    return status
  if any(r['resource_id'] == launch.RESOURCE_ID for r in launch.claim_rows()):
    status.update(phase='WAITING_FOR_SLICE_RELEASE', reason='an active Jobman claim holds the slice')
    return status
  if state.get('staged_node_id') != node_id or state.get('data_staged_node_id') != node_id:
    launch.cmd_stage(args)
    state = launch.load_state(args)
    state.update(staged_node_id=node_id, data_staged_node_id=node_id)
    launch.save_state(args, state)
  setup = launch.setup_status(state, node)
  if any(s.startswith('STOPPED') for s in setup) or not state.get('setup_unit'):
    launch.cmd_setup(args)
    status.update(phase='SETTING_UP')
    return status
  if any(not s.startswith('READY') for s in setup):
    status.update(phase='SETTING_UP', setup=setup)
    return status
  if rl.devices_idle(node) != ['IDLE'] * rl.HOSTS:
    status.update(phase='WAITING_FOR_IDLE_DEVICES')
    return status
  launch.cmd_start(args)
  state = launch.load_state(args)
  status.update(phase='STARTED', run_id=state.get('run_id'), failures=sv.get('failures', 0))
  return status


def tick(args, sv):
  state = launch.load_state(args)
  now = time.time()
  status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=now, experiment=launch.EXPERIMENT_ID)
  if state.get('completed'):
    status.update(phase='COMPLETED', final_checkpoint=state.get('final_checkpoint'))
    return status
  if state.get('paused'):
    status.update(phase='PAUSED', reason=state['paused'])
    return status
  if not state.get('running') and launch.rl_lifecycle() != 'COMPLETED':
    status.update(phase='WAITING_FOR_RL_RUN', reason=f'{launch.RL_EXPERIMENT_ID} has not completed (user order: RL first, then this SFT)')
    return status
  node = launch.identity()
  try:
    described = rl.describe(node)
  except subprocess.CalledProcessError:
    described = {}
  node_id = str(described.get('id'))
  ready = described.get('state') == 'READY' and described.get('health') in (None, 'HEALTHY')
  status.update(tpu_name=node['tpu_name'], node_id=node_id, tpu_state=described.get('state'))
  if sv.get('node_id') != node_id:
    sv.update(node_id=node_id, failures=0)
  if state.get('running') and (state.get('node_id') != node_id or (not ready and described.get('state') != 'READY')):
    record_failure(sv, f'slice {state.get("tpu_name")} gone or replaced ({described.get("state")})')
    launch.cmd_stop(argparse.Namespace(**vars(args), reason='slice preempted, deleted or replaced'))
    state = launch.load_state(args)
  if not state.get('running'):
    if not ready:
      status.update(phase='WAITING_FOR_CAPACITY', reason=f'{node["tpu_name"]} is {described.get("state")}')
      return status
    return launchable(args, state, node, node_id, status, sv)

  hosts = launch.read_status(state, node)
  steps = [int((h or {}).get('optimizer_step') or 0) for h in hosts]
  step = min(steps)
  last_log = max([(h or {}).get('last_log_at') or 0 for h in hosts] + [state.get('running') or 0])
  if step > state.get('optimizer_step', -1):
    state.update(optimizer_step=step, progress_at=now)
    sv['failures'] = 0
  launch.save_state(args, state)
  budget = next((h.get('budget') for h in hosts if h and h.get('budget')), None)
  status.update(run_id=state['run_id'], phase='TRAINING' if step else 'STARTING', optimizer_step=state.get('optimizer_step'),
                progress_at=state.get('progress_at'), log_age=round(now - last_log),
                hosts=[dict(worker=i, state=(h or {}).get('state'), phase=(h or {}).get('phase'), step=s,
                            exit_code=(h or {}).get('exit_code')) for i, (h, s) in enumerate(zip(hosts, steps))],
                budget=budget and {k: budget.get(k) for k in ('optimizer_step', 'cum_chip_hours', 'cum_tokens', 'cum_flops')})
  launch.jobman('RUNNING', state, dict(phase=status['phase'], optimizer_step=state.get('optimizer_step'), observed_at=now,
                                       worker_status=f'{launch.RUN}/sft-worker-status.json',
                                       supervisor_status=str(Path(args.run_dir) / 'supervisor-status.json')))
  if now - sv.get('wandb_at', 0) > WANDB_EVERY:
    sv['wandb_at'] = now
    try:
      launch.cmd_sync_wandb(args)
    except Exception as e:  # tracking must never stop training
      status['wandb_error'] = str(e)[-300:]
  finished = all(h and h.get('state') == 'SUCCEEDED' and h.get('exit_code') == 0 for h in hosts)
  if finished and step >= launch.RECIPE['optimizer_updates']:
    uri = final_checkpoint_exists()
    if uri:
      try:
        launch.cmd_sync_wandb(args)
      except Exception as e:
        status['wandb_error'] = str(e)[-300:]
      launch.jobman('SUCCEEDED', state, dict(phase='TRAINING_COMPLETE', optimizer_step=step, checkpoint=uri), output_uri=uri)
      state.update(completed=now, final_checkpoint=uri)
      state.pop('running', None)
      launch.save_state(args, state)
      lifecycle('COMPLETED', f'233 updates; final checkpoint {uri}; budget records in {launch.RUN}/budget-metrics.jsonl and W&B budget/*')
      status.update(phase='COMPLETED', final_checkpoint=uri)
      return status
  failed = any(h and h.get('state') == 'FAILED' for h in hosts) or (finished and step < launch.RECIPE['optimizer_updates'])
  stale = now - last_log > STALE_SECONDS
  if failed or stale:
    reason = f'failed={failed} stale={stale} steps={steps}'
    record_failure(sv, reason)
    collect_failure(args, state, node, reason)
    launch.cmd_stop(argparse.Namespace(**vars(args), reason=reason[:200]))
    status.update(phase='PENDING_RECOVERY', reason=reason, failures=sv.get('failures'))
  return status


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--run-dir', default='/home/rebecca/qwen35-4b-gsm8k-cot6144-sft-20261012')
  parser.add_argument('--tmp', default='/tmp')
  args = parser.parse_args()
  Path(args.run_dir).mkdir(parents=True, exist_ok=True)
  status_path = Path(args.run_dir) / 'supervisor-status.json'
  sv_path = Path(args.run_dir) / 'supervisor-state.json'
  sv = json.loads(sv_path.read_text()) if sv_path.exists() else {}
  while True:
    try:
      status = tick(args, sv)
      status['failures_without_progress'] = sv.get('failures', 0)
    except (Exception, SystemExit):  # launch raises SystemExit; report it and retry next tick
      status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=time.time(), phase='SUPERVISOR_ERROR',
                    error=traceback.format_exc()[-2000:], failures_without_progress=sv.get('failures', 0))
    save(sv_path, sv)
    save(status_path, status)
    print(json.dumps({k: status.get(k) for k in ('phase', 'optimizer_step', 'failures_without_progress')}), flush=True)
    time.sleep(TICK)


if __name__ == '__main__':
  main()
