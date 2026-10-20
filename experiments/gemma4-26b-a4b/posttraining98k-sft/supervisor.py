"""Controller-side supervisor for the Gemma 4 26B-A4B PostTraining9.8k SFT (user unit gemma4-pt98k-sft-supervisor.service).

Each tick (60 s):
- With no claim held, take the first us-east5 slot that is READY, healthy, unreserved, unclaimed and has idle chips
  (launch.py select), claim it at once, and start the attempt.
- Under the claim: stage (bundle + data) when the TPU instance or the committed code changed, set up the runtime,
  and start one tracked train_sft process per host.
- Then observe the tracked host status files and heartbeat Jobman with the measured optimizer step. Sync W&B every
  10 minutes. Recover failed, stale or preempted attempts by stopping, closing the claim and claiming again
  (MaxText resumes model, optimizer and data position from the newest bucket checkpoint).
- A checkpoint is marked verified only when an attempt that restored it then measures a later optimizer step.
- On completion: confirm the final checkpoint, collect outputs (same region), sync W&B, and close the claim and the
  experiment record.

Failures without progress are counted per TPU instance (immutable node id): any measured progress or a new instance
resets the count. Recovery never stops for a failure count unless JOBMAN_RETRY_LIMIT is set.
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
import launch  # noqa: E402  pylint: disable=wrong-import-position

CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'launch.py', 'recipe.json', 'worker/variant.py'))).hexdigest()[:16]
STALE_SECONDS = 30 * 60
WANDB_EVERY = 600
TICK = 60
RECIPE = launch.RECIPE
UPDATES = launch.TARGET_UPDATES  # 618, or the earlier stop of a variant
FINAL = UPDATES * RECIPE['microbatches_per_update']
VARIANT = launch.TARGET['variant']


def save(path, value):
  t = Path(str(path) + '.tmp')
  t.write_text(json.dumps(value, indent=2, default=str))
  t.replace(path)


def lifecycle(state_name, note):
  code = ('import sys;from jobman.database import Database;'
          'Database().set_experiment_lifecycle(sys.argv[1],sys.argv[2],note=sys.argv[3])')
  subprocess.run([launch.JOBMAN_PY, '-c', code, launch.EXPERIMENT_ID, state_name, note], check=True, capture_output=True, text=True)


def record_failure(sv, reason):
  sv['failures'] = sv.get('failures', 0) + 1
  sv.setdefault('history', []).append(dict(at=time.time(), node_id=sv.get('node_id'), reason=reason))
  sv['history'] = sv['history'][-50:]


def collect_failure(args, state, ident, reason):
  dest = Path(args.run_dir) / 'failures' / f'{state["run_id"]}-{int(time.time())}'
  dest.mkdir(parents=True, exist_ok=True)
  (dest / 'reason.txt').write_text(reason)
  for w in range(launch.hosts(ident)):
    p = launch.ssh(f'tail -c 300000 {launch.RUN}/sft-worker.log; echo; tail -c 50000 {launch.RUN}/sft-unit.log', ident, worker=w, check=False)
    (dest / f'worker-{w}.log').write_text(p.stdout)


def prepare_and_start(args, state, ident, status, sv):
  """Under a held claim: stage when the instance or the committed code changed, set up the runtime, start."""
  launch.jobman('RUNNING', state, dict(phase='STAGING', observed_at=time.time(), node_id=state.get('node_id')))
  if state.get('staged_node_id') != state.get('node_id') or state.get('bundle_key') != launch.bundle_key()[0]:
    launch.cmd_stage(args)
    state = launch.load_state(args)
  setup = launch.setup_status(state, ident)
  if not state.get('setup_unit') or any(s.startswith('STOPPED') for s in setup):
    if state.get('setup_unit'):
      record_failure(sv, 'runtime setup stopped without READY: ' + ' | '.join(s[-200:] for s in setup if s.startswith('STOPPED'))[:900])
    launch.cmd_setup(args)
    status.update(phase='SETTING_UP')
    return status
  if any(not s.startswith('READY') for s in setup):
    status.update(phase='SETTING_UP', setup=[x[:60] for x in setup])
    return status
  launch.cmd_start(args)
  state = launch.load_state(args)
  status.update(phase='STARTED', run_id=state.get('run_id'), accelerator=state.get('accelerator'))
  return status


def finalize_recorded_completion(state):
  """Close the Jobman record from a completion verified and collected by an attempt whose claim was lost before
  Jobman accepted it. Bookkeeping only: claims the slot record and observes SUCCEEDED with the checkpoint."""
  done = state['completion_ready']
  code = r'''
import json, sys
from jobman.database import Database
from jobman.external import ExternalRuns
q = json.loads(sys.stdin.read())
DB = Database(); STORE = ExternalRuns(DB)
for r in STORE.rows():
    if r['resource_id'] == q['rid'] and r['state'] in {'RUNNING', 'UNKNOWN', 'LAUNCHING'}:
        raise SystemExit('Active claim on the slot: %s %s' % (r['experiment_id'], r['state']))
DB.register_experiment_shards(q['experiment'], [q['shard']])
c = STORE.claim(q['experiment'], q['shard'], q['rid'])
STORE.observe(c['claim_token'], 'SUCCEEDED', detail=json.dumps(q['detail']), output_uri=q['uri'], output_checksum=q['checksum'])
print(json.dumps(dict(run_id=c['run_id'])))
'''
  q = dict(rid=state['resource_id'], experiment=launch.EXPERIMENT_ID, shard=launch.SHARD, uri=done['uri'], checksum=done['checksum'],
           detail=dict(phase='TRAINING_COMPLETE', optimizer_step=UPDATES, checkpoint=done['uri'], outputs=done['receipt'],
                       verified_by_run_id=done['run_id']))
  return launch.jobman_json(code, stdin=json.dumps(q))


def finalize(args, state, status):
  done = state['completion_ready']
  state.update(completed=time.time(), final_checkpoint=done['uri'], outputs=done['receipt'], claim_closed=state.get('claim_closed') or time.time())
  state.pop('running', None)
  launch.save_state(args, state)
  prefix = (f'Variant {VARIANT} (regenerated checkpoints, identical training stopped at update {UPDATES}) complete. Production run: 618 '
            'updates COMPLETED 2026-10-20, final checkpoint gs://rebecca_east5/gemma4-posttraining98k-sft/gemma4-26b-a4b-pt98k-sft-r1/checkpoints/1236 '
            '(sha256:d66c7e28...). Variant: ') if VARIANT else ''
  lifecycle('COMPLETED', prefix + f'{UPDATES} updates on {state.get("accelerator")}; final checkpoint {done["uri"]} ({done["checksum"]}); '
                         f'outputs {done["receipt"]["bucket"]}; W&B {state.get("wandb_urls")}; verified checkpoints '
                         f'{sorted(state.get("verified_checkpoints", {}))}')
  status.update(phase='COMPLETED', final_checkpoint=done['uri'], outputs=done['receipt'])
  return status


def note_restores(state, hosts, step):
  """Record restore-verified checkpoints: an attempt restored update R on every host and then measured a later step."""
  restored = {(h.get('restore') or {}).get('restored_optimizer_step') for h in hosts}
  run_ids = {(h.get('restore') or {}).get('run_id') for h in hosts}
  if len(restored) == 1 and None not in restored and run_ids == {state['run_id']}:
    r = restored.pop()
    state['attempt_restored_step'] = r
    if r > 0 and step > r and str(r) not in state.setdefault('verified_checkpoints', {}):
      state['verified_checkpoints'][str(r)] = dict(at=time.time(), run_id=state['run_id'], next_step=step,
                                                   uri=launch.checkpoint_uri(r * RECIPE['microbatches_per_update']))


def tick(args, sv):
  state = launch.load_state(args)
  now = time.time()
  status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=now, experiment=launch.EXPERIMENT_ID,
                optimizer_step=state.get('optimizer_step'), total_optimizer_steps=UPDATES,
                verified_checkpoints=sorted(int(k) for k in state.get('verified_checkpoints', {})), wandb_urls=state.get('wandb_urls'))
  if state.get('completed'):
    status.update(phase='COMPLETED', final_checkpoint=state.get('final_checkpoint'), outputs=state.get('outputs'))
    return status
  if state.get('paused'):
    status.update(phase='PAUSED', reason=state['paused'])
    return status
  held = state.get('claim') and not state.get('claim_closed')
  if state.get('completion_ready') and not held:
    finalize_recorded_completion(state)
    return finalize(args, state, status)
  if not held:
    limit = os.environ.get('JOBMAN_RETRY_LIMIT')
    if limit and sv.get('failures', 0) >= int(limit):
      status.update(phase='BLOCKED_RETRY_LIMIT', failures=sv['failures'])
      return status
    ident, described = launch.cmd_select(args)
    if ident is None:
      status.update(phase='WAITING_FOR_CAPACITY', reason='no us-east5 v5p-64/v6e-32/v5p-32 slot is READY, healthy, '
                    'unreserved, unclaimed and idle', candidates=described)
      return status
    state = launch.cmd_claim(args, ident, described)
    status.update(tpu_name=ident['tpu_name'], node_id=state['node_id'], accelerator=state['accelerator'])
    if sv.get('node_id') != state['node_id']:
      sv.update(node_id=state['node_id'], failures=0)  # a new TPU instance starts a fresh failure count
    return prepare_and_start(args, state, ident, status, sv)

  try:
    ident = launch.identity(state)
    described = launch.describe(ident)
  except (SystemExit, subprocess.CalledProcessError):  # resource unbound or TPU gone: handled as a lost slice below
    ident, described = dict(tpu_name=state.get('tpu_name')), {}
  node_id = str(described.get('id'))
  status.update(tpu_name=ident['tpu_name'], node_id=node_id, tpu_state=described.get('state'), resource_id=state['resource_id'],
                accelerator=state.get('accelerator'), run_id=state.get('run_id'))
  if sv.get('node_id') != node_id:
    sv.update(node_id=node_id, failures=0)
  if node_id != state.get('node_id') or described.get('state') != 'READY':
    record_failure(sv, f'claimed slice {state.get("tpu_name")} gone or replaced ({described.get("state")})')
    launch.cmd_stop(argparse.Namespace(**vars(args), reason='slice preempted, deleted or replaced'))
    status.update(phase='PENDING_RECOVERY', reason='claimed slice gone; claim closed, will claim again')
    return status
  if not state.get('running'):
    return prepare_and_start(args, state, ident, status, sv)

  hosts = launch.read_status(state, ident)
  statuses = [h.get('status') or {} for h in hosts]
  steps = [int(s.get('optimizer_step') or 0) for s in statuses]
  step = min(steps)
  last_log = max([s.get('last_log_at') or 0 for s in statuses] + [state.get('running') or 0])
  note_restores(state, hosts, step)
  if step > state.get('optimizer_step', 0) and step > (state.get('attempt_restored_step') or 0):
    state.update(optimizer_step=step, progress_at=now)
    sv['failures'] = 0
  elif step > state.get('optimizer_step', 0):
    state.update(optimizer_step=step)  # restored checkpointed progress, not new measured progress
  launch.save_state(args, state)
  phases = sorted({s.get('phase') or 'unknown' for s in statuses})
  status.update(phase='TRAINING' if state.get('progress_at', 0) > state['running'] else 'STARTING:' + ','.join(phases),
                optimizer_step=state.get('optimizer_step'), progress_at=state.get('progress_at'), log_age=round(now - last_log),
                attempt_restored_step=state.get('attempt_restored_step'),
                verified_checkpoints=sorted(int(k) for k in state.get('verified_checkpoints', {})),
                hosts=[dict(worker=i, state=s.get('state'), phase=s.get('phase'), step=st, exit_code=s.get('exit_code'),
                            ssh_error=(h.get('ssh_error') or '')[:120] or None)
                       for i, (h, s, st) in enumerate(zip(hosts, statuses, steps))])
  launch.jobman('RUNNING', state, dict(phase=status['phase'], optimizer_step=state.get('optimizer_step'), observed_at=now,
                                       progress_at=state.get('progress_at'), accelerator=state.get('accelerator'),
                                       worker_status=f'{launch.RUN}/sft-worker-status.json', worker_log=f'{launch.RUN}/sft-worker.log',
                                       supervisor_status=str(Path(args.run_dir) / 'supervisor-status.json'),
                                       wandb_urls=state.get('wandb_urls'), verified_checkpoints=state.get('verified_checkpoints')))
  if now - sv.get('wandb_at', 0) > WANDB_EVERY:
    sv['wandb_at'] = now
    try:
      urls = launch.cmd_sync_wandb(args)
      if urls:
        state = launch.load_state(args)
        state['wandb_urls'] = sorted(set(state.get('wandb_urls', []) + urls))
        launch.save_state(args, state)
    except Exception as e:  # tracking must never stop training  pylint: disable=broad-except
      status['wandb_error'] = str(e)[-300:]
  finished = all(s.get('state') == 'SUCCEEDED' and s.get('exit_code') == 0 for s in statuses)
  if finished and step >= UPDATES:
    uri = launch.checkpoint_uri(FINAL)
    if launch.checkpoint_committed(uri):
      receipt = launch.cmd_collect(args)
      try:
        urls = launch.cmd_sync_wandb(args)
        state = launch.load_state(args)
        state['wandb_urls'] = sorted(set(state.get('wandb_urls', []) + urls))
      except Exception as e:  # pylint: disable=broad-except
        status['wandb_error'] = str(e)[-300:]
      # Durable before Jobman: if the claim or slice is lost now, the next tick closes the record without a slice.
      state['completion_ready'] = dict(uri=uri, checksum=launch.checkpoint_checksum(uri + '/_CHECKPOINT_METADATA'),
                                       receipt=receipt, run_id=state['run_id'], at=now)
      launch.save_state(args, state)
      launch.jobman('SUCCEEDED', state, dict(phase='TRAINING_COMPLETE', optimizer_step=step, checkpoint=uri, outputs=receipt),
                    output_uri=uri, output_checksum=state['completion_ready']['checksum'])
      state['claim_closed'] = time.time()
      launch.save_state(args, state)
      return finalize(args, state, status)
  failed = any(s.get('state') == 'FAILED' for s in statuses) or (finished and step < UPDATES)
  stale = now - last_log > STALE_SECONDS
  if failed or stale:
    reason = f'failed={failed} stale={stale} steps={steps}'
    record_failure(sv, reason)
    collect_failure(args, state, ident, reason)
    launch.cmd_stop(argparse.Namespace(**vars(args), reason=reason[:200]))
    status.update(phase='PENDING_RECOVERY', reason=reason)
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
    except (Exception, SystemExit):  # launch raises SystemExit; report it and retry next tick  pylint: disable=broad-except
      status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=time.time(), phase='SUPERVISOR_ERROR',
                    error=traceback.format_exc()[-2000:])
    status['failures_without_progress'] = sv.get('failures', 0)
    status['failure_node_id'] = sv.get('node_id')
    save(sv_path, sv)
    save(status_path, status)
    print(json.dumps({k: status.get(k) for k in ('phase', 'optimizer_step', 'failures_without_progress')}), flush=True)
    time.sleep(TICK)


if __name__ == '__main__':
  main()
