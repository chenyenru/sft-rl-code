"""Controller-side supervisor for the Qwen3.5-4B GSM8K CoT SFT (user unit qwen35-gsm8k-sft-supervisor.service).

User 2026-10-12: run on a us-east5-b v6e-64, falling back to the paused DeepScaleR run's us-east5-b v6e-32 slots.
Each tick: pick a READY, healthy, unreserved, unclaimed candidate with
idle chips and claim it at once (the spot queue releases idle capacity after 30 minutes); under the claim, stage
(bundle + data) when the instance changed, set up, start; then observe the tracked host status files, heartbeat
Jobman with the measured optimizer step, sync W&B, and recover failed, stale or preempted attempts (MaxText resumes
from the bucket checkpoints). On completion: verify the final checkpoint, collect outputs, close the claim.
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
SSH_LOST_SECONDS = 26 * 3600  # outlasts an egress-cap refusal, which ends at 00:00 UTC
WANDB_EVERY = 600
TICK = 60
FINAL = launch.RECIPE['trainer_steps']


def save(path, value):
  t = Path(str(path) + '.tmp')
  t.write_text(json.dumps(value, indent=2, default=str))
  t.replace(path)


def final_checkpoint_exists(node):
  """The final checkpoint's step directory once its _CHECKPOINT_METADATA exists (checked from worker 0), else None."""
  out = launch.RECIPE['output']
  uri = f'{out["base_output_directory"]}/{out["run_name"]}/checkpoints/{FINAL}'
  return uri if launch.object_exists(uri + '/_CHECKPOINT_METADATA', node) else None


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


def prepare_and_start(args, state, node, node_id, status, sv):
  """Under a held claim: stage (bundle + data) when the instance changed, set up the runtime, start."""
  launch.jobman('RUNNING', state, dict(phase='STAGING', observed_at=time.time(), node_id=node_id))
  # Restage when the instance changed or the committed code moved on (a fix must reach a slice it was claimed on).
  if (state.get('staged_node_id') != node_id or state.get('data_staged_node_id') != node_id
      or state.get('bundle_key') != rl.bundle_key()[0]):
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
    status.update(phase='SETTING_UP', setup=[x[:60] for x in setup])
    return status
  converting = launch.ensure_base_checkpoint(state, node)
  if converting:
    launch.save_state(args, state)
    status.update(phase='CONVERTING_BASE_CHECKPOINT', reason=converting, base_checkpoint=launch.RECIPE['base_checkpoint'])
    return status
  launch.cmd_start(args)
  state = launch.load_state(args)
  status.update(phase='STARTED', run_id=state.get('run_id'), failures=sv.get('failures', 0))
  return status


def finalize(args, state, status, jobman_run_id):
  done = state['completion_ready']
  receipt = done['receipt']
  state.update(completed=time.time(), final_checkpoint=done['uri'], outputs=receipt, claim_closed=state.get('claim_closed') or time.time())
  state.pop('running', None)
  launch.save_state(args, state)
  lifecycle('COMPLETED', f'{launch.SITE or "us-east5"}: 233 updates; final checkpoint {done["uri"]} ({done["checksum"]}); outputs '
                         f'{receipt["bucket"]}; token distribution {receipt["token_distribution_files"]}/{receipt["expected_updates"]} '
                         f'files at {receipt["token_distribution_prefix"]}; Jobman run {jobman_run_id}')
  status.update(phase='COMPLETED', final_checkpoint=done['uri'], outputs=receipt)
  return status


def hold_for_lost_ssh(sv, hosts, now):
  """Failed SSH is no evidence about training (it keeps running; a stop could not reach it either), so hold rather than stop the run and tell
  Jobman the slice is free. Only a slice unreachable for SSH_LOST_SECONDS while still READY goes through the normal stale path."""
  if not any(h and 'ssh_error' in h for h in hosts):
    sv.pop('ssh_lost_at', None)
    return False
  return now - sv.setdefault('ssh_lost_at', now) < SSH_LOST_SECONDS


def tick(args, sv):
  state = launch.load_state(args)
  now = time.time()
  status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=now, experiment=launch.EXPERIMENT_ID, site=launch.SITE)
  if state.get('completed'):
    status.update(phase='COMPLETED', final_checkpoint=state.get('final_checkpoint'), outputs=state.get('outputs'))
    return status
  if state.get('paused'):
    status.update(phase='PAUSED', reason=state['paused'])
    return status
  held = state.get('claim') and not state.get('claim_closed')
  if state.get('completion_ready') and not held:
    return finalize(args, state, status, launch.finalize_recorded_completion(state)['run_id'])
  if not held:
    limit = os.environ.get('JOBMAN_RETRY_LIMIT')
    if limit and sv.get('failures', 0) >= int(limit):
      status.update(phase='BLOCKED_RETRY_LIMIT', failures=sv['failures'])
      return status
    node, described = launch.cmd_select(args)
    if node is None:
      status.update(phase='WAITING_FOR_CAPACITY', candidates=launch.candidates(),
                    reason=f'no candidate ({", ".join(launch.candidates())}) is READY, healthy, unreserved, unclaimed and idle')
      return status
    state = launch.cmd_claim(args, node, described)
    status.update(tpu_name=node['tpu_name'], node_id=state['node_id'])
    return prepare_and_start(args, state, node, state['node_id'], status, sv)

  node = launch.identity()
  try:
    described = rl.describe(node)
  except subprocess.CalledProcessError:
    described = {}
  node_id = str(described.get('id'))
  status.update(tpu_name=node['tpu_name'], node_id=node_id, tpu_state=described.get('state'), resource_id=launch.RESOURCE_ID)
  if sv.get('node_id') != node_id:
    sv.update(node_id=node_id, failures=0)
  if node_id != state.get('node_id') or described.get('state') != 'READY':
    record_failure(sv, f'claimed slice {state.get("tpu_name")} gone or replaced ({described.get("state")})')
    launch.cmd_stop(argparse.Namespace(**vars(args), reason='slice preempted, deleted or replaced'))
    status.update(phase='PENDING_RECOVERY', reason='claimed slice gone; claim closed, will claim again')
    return status
  if not state.get('running'):
    return prepare_and_start(args, state, node, node_id, status, sv)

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
    uri = final_checkpoint_exists(node)
    if uri:
      receipt = launch.cmd_collect(args)
      try:
        launch.cmd_sync_wandb(args)
      except Exception as e:
        status['wandb_error'] = str(e)[-300:]
      # Durable before Jobman: if the claim or slice is lost now, the next tick closes the record without a slice.
      state['completion_ready'] = dict(uri=uri, checksum=launch.checkpoint_checksum(uri + '/_CHECKPOINT_METADATA', node),
                                       receipt=receipt, run_id=state['run_id'], at=now)
      launch.save_state(args, state)
      launch.jobman('SUCCEEDED', state, dict(phase='TRAINING_COMPLETE', optimizer_step=step, checkpoint=uri, outputs=receipt),
                    output_uri=uri, output_checksum=state['completion_ready']['checksum'])
      return finalize(args, state, status, state['run_id'])
  failed = any(h and h.get('state') == 'FAILED' for h in hosts) or (finished and step < launch.RECIPE['optimizer_updates'])
  stale = now - last_log > STALE_SECONDS
  if not failed and hold_for_lost_ssh(sv, hosts, now):
    status.update(phase='SSH_UNAVAILABLE', reason=f'no SSH to {sum(bool(h and "ssh_error" in h) for h in hosts)} host(s); not treated as a failure')
    return status
  if failed or stale:
    reason = f'failed={failed} stale={stale} steps={steps}'
    record_failure(sv, reason)
    collect_failure(args, state, node, reason)
    launch.cmd_stop(argparse.Namespace(**vars(args), reason=reason[:200]))
    status.update(phase='PENDING_RECOVERY', reason=reason, failures=sv.get('failures'))
  return status


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--run-dir', default=launch.RUN_DIR)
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
