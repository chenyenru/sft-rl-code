"""Controller-side supervisor for the Gemma 4 26B-A4B OpenR1-Math-220k full-data SFT (user unit
gemma4-openr1-math-sft-supervisor.service).

Each tick (60 s):
- Nothing is claimed unless the Jobman lifecycle is ACTIVE (registration leaves it PAUSED until the user confirms the
  launch); a PAUSED lifecycle while an attempt runs stops it and closes the claim.
- With no claim held, take the first us-east5 slot that is READY, healthy, unreserved, unclaimed and has idle chips
  (launch.py select), claim it at once, and start the attempt.
- Under the claim: stage (bundle + data) when the TPU instance or the committed code changed, set up the runtime,
  and start one tracked train_sft process per host.
- Then observe the tracked host status files and heartbeat Jobman with the measured optimizer step. Sync W&B every
  10 minutes. Recover failed, stale or preempted attempts by stopping, closing the claim and claiming again
  (MaxText resumes model, optimizer and data position from the newest bucket checkpoint).
- A checkpoint is marked verified only when an attempt that restored it then measures a later optimizer step.
- Data order: every logged microbatch's total_weights minus the predicted completion tokens of its 16 rows (order.jsonl)
  must be the same constant (the per-device-batch-0.5 filler); a mismatch stops the run as a blocker.
- Retention (user, 2026-10-22, "Pinned + epoch ends + latest 2"): keep the pinned learning-curve checkpoints, the final,
  the latest two committed and the latest two verified; delete other checkpoints only after a newer one commits, at most
  two per tick, logged in checkpoint-deletions.jsonl.
- An attempt that fails out of memory before measuring progress marks its layout failed; it is not used again. v6e-32
  is guarded (unmeasured at 16384 tokens on 31 GB chips): any failure before its first optimizer step disables it.
- Shared us-east5 pool (user 2026-10-22, "Join pool first (SFT > A > B > C)"): once pool.json lists this run, every
  tick publishes its intent under pool.lock (waiting/target while selecting, placed while it holds a slice) and
  selection follows pool_choice(); see launch.py.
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
import re
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch  # noqa: E402  pylint: disable=wrong-import-position

CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'launch.py', 'recipe.json'))).hexdigest()[:16]
STALE_SECONDS = 30 * 60
WANDB_EVERY = 600
TICK = 60
RECIPE = launch.RECIPE
UPDATES = launch.TARGET_UPDATES
MPU = RECIPE['microbatches_per_update']
FINAL = UPDATES * MPU
CK = RECIPE['checkpoints']
PERIOD = CK['every_updates'] * MPU  # trainer steps between saves
PINNED = set(CK['pinned_updates']) | {UPDATES}
OOM_MARKERS = ('RESOURCE_EXHAUSTED', 'Ran out of memory', 'out of memory', 'Out of memory')
GUARDED = {'v6e-32'}  # one failure before the first optimizer step disables it (no 16384-token measurement yet)
GEMMA = RECIPE['data_tokenizer_key']


def expected_microbatch_completions():
  """Predicted completion tokens of each 16-row microbatch, from the build's order.jsonl (hash-checked)."""
  order = Path(RECIPE['order_jsonl'])
  assert launch.sha256_file(order) == RECIPE['order_jsonl_sha256'], 'order.jsonl hash'
  comp = [json.loads(line)['completion_tokens'][GEMMA] for line in order.open()]
  assert len(comp) == RECIPE['training_rows']
  rows = RECIPE['microbatch_rows']
  return [sum(comp[k * rows:(k + 1) * rows]) for k in range(len(comp) // rows)]


EXPECTED = expected_microbatch_completions()
# The per-device-batch-0.5 filler rows are fully weighted (PostTraining9.8k: residual 131072 = 16 x 8192 on every
# microbatch); with per_device_batch_size 1 (v5p-32) there are none. So the residual is constant per accelerator.
FILLER = RECIPE['microbatch_rows'] * RECIPE['max_length']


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
  return dest


PRESTART_TRIES = 3  # stage/setup/start errors on one claim before the slot is released and skipped (pool, 2026-10-22)
SETUP_DEADLINE = 3600  # runtime setup normally takes ~10 min; past this it counts as a pre-start error


def release_slot(args, state, reason):
  """Close the claim and pass this slot over for POOL_SKIP, so a slice this run cannot use is not held from the pool."""
  launch.cmd_stop(argparse.Namespace(**vars(args), reason=reason[:200]))
  state = launch.load_state(args)
  state.setdefault('pool_skip', {})[state['resource_id']] = time.time() + launch.POOL_SKIP
  state.pop('prestart_errors', None)
  launch.save_state(args, state)
  launch.publish_intent(waiting=bool(launch.usable_accelerators()), usable=launch.usable_accelerators(), skip=sorted(state['pool_skip']))


def prepare_and_start(args, state, ident, status, sv):
  """Under a held claim: stage, set up, start; after PRESTART_TRIES errors on this claim release the slot."""
  try:
    return _prepare_and_start(args, state, ident, status, sv)
  except Exception as e:  # pylint: disable=broad-except
    state = launch.load_state(args)
    n = state['prestart_errors'] = state.get('prestart_errors', 0) + 1
    launch.save_state(args, state)
    record_failure(sv, f'pre-start error {n}/{PRESTART_TRIES} on {state.get("resource_id")}: {str(e)[-300:]}')
    if n >= PRESTART_TRIES:
      release_slot(args, state, f'{n} pre-start errors: {str(e)[-150:]}')
      status.update(phase='PENDING_RECOVERY', reason=f'released {state.get("resource_id")} after {n} pre-start errors: {str(e)[-300:]}')
      return status
    raise


def _prepare_and_start(args, state, ident, status, sv):
  """Under a held claim: stage when the instance or the committed code changed, set up the runtime, start."""
  launch.jobman('RUNNING', state, dict(phase='STAGING', observed_at=time.time(), node_id=state.get('node_id')))
  if state.get('staged_node_id') != state.get('node_id') or state.get('bundle_key') != launch.bundle_key()[0]:
    launch.cmd_stage(args)
    state = launch.load_state(args)
  setup = launch.setup_status(state, ident)
  if not state.get('setup_unit') or any(s.startswith('STOPPED') for s in setup):
    if state.get('setup_unit'):  # counted as a pre-start error; the next tick runs setup again
      state.pop('setup_unit', None)
      launch.save_state(args, state)
      raise RuntimeError('runtime setup stopped without READY: ' + ' | '.join(s[-200:] for s in setup if s.startswith('STOPPED'))[:600])
    launch.cmd_setup(args)
    status.update(phase='SETTING_UP')
    return status
  if any(not s.startswith('READY') for s in setup):
    if time.time() - (state.get('setup_started_at') or time.time()) > SETUP_DEADLINE:  # counted; the next tick sets up again
      state.pop('setup_unit', None)
      launch.save_state(args, state)
      raise RuntimeError(f'runtime setup not READY after {SETUP_DEADLINE // 60} min: ' + ' | '.join(x[:80] for x in setup))
    status.update(phase='SETTING_UP', setup=[x[:60] for x in setup])
    return status
  launch.cmd_start(args)
  state = launch.load_state(args)
  state.pop('prestart_errors', None)
  launch.save_state(args, state)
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
  lifecycle('COMPLETED', f'{UPDATES} updates (1 epoch, {RECIPE["training_rows"]} rows) on {state.get("accelerator")}; final checkpoint '
                         f'{done["uri"]} ({done["checksum"]}); pinned checkpoints {sorted(PINNED)}; outputs {done["receipt"]["bucket"]}; '
                         f'W&B {state.get("wandb_urls")}; verified checkpoints {sorted(state.get("verified_checkpoints", {}))}; '
                         f'data order checked through microbatch {state.get("order_checked_through")}')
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


def check_data_order(state, ident):
  """Compare the newly logged microbatches' total_weights with the predicted completion tokens. Returns a blocker or None.
  The residual must be one constant per accelerator (its filler rows); a different constant on another layout is fine."""
  p = launch.ssh(f"grep -a -o 'completed step: [0-9]*, .*total_weights: [0-9]*' {launch.RUN}/sft-worker.log | tail -n 600", ident,
                 worker=0, check=False, timeout=120)
  seen = {}
  for m in re.finditer(r'completed step: (\d+), .*?total_weights: (\d+)', p.stdout):
    seen[int(m.group(1))] = int(m.group(2))
  done = state.get('order_checked_through', 0)
  new = sorted(x for x in seen if x > done)
  if new and new[0] > done + 1:  # step numbers are tunix's restored global count; a gap means lines rotated out unchecked
    state['order_unchecked_microbatches'] = state.get('order_unchecked_microbatches', 0) + new[0] - done - 1
  for k in new:
    if k > len(EXPECTED):
      return f'logged microbatch {k} beyond the {len(EXPECTED)} in the data'
    residual = seen[k] - EXPECTED[k - 1]
    acc = state.get('accelerator')
    expected = state.setdefault('order_residual', {}).setdefault(acc, residual)
    if residual != expected:
      return (f'microbatch {k} on {acc}: total_weights {seen[k]} - predicted {EXPECTED[k - 1]} = {residual}, '
              f'expected the constant {expected} seen on this accelerator')
    state['order_checked_through'] = k
  state['order_residual_whole_filler_rows'] = {a: r % RECIPE['max_length'] == 0 for a, r in (state.get('order_residual') or {}).items()}
  return None


def apply_retention(args, state, status):
  """Delete superseded checkpoints the user's rule allows. Deterministic names, one metadata read per new checkpoint."""
  committed = state.setdefault('committed_checkpoints', [])
  top = (state.get('optimizer_step') or 0) * MPU
  nxt = (max(committed) if committed else 0) + PERIOD
  while nxt <= top:
    if not launch.checkpoint_committed(launch.checkpoint_uri(nxt)):
      break
    committed.append(nxt)
    nxt += PERIOD
  deleted = state.setdefault('deleted_checkpoints', [])
  verified = sorted(int(k) * MPU for k in state.get('verified_checkpoints', {}))
  keep = {u * MPU for u in PINNED} | set(sorted(committed)[-2:]) | set(verified[-2:])
  if state.get('attempt_restored_step'):
    keep.add(state['attempt_restored_step'] * MPU)
  candidates = [c for c in sorted(committed) if c not in keep and c not in deleted and c < sorted(committed)[-2]] if len(committed) > 2 else []
  for c in candidates[:2]:
    uri = launch.checkpoint_uri(c)
    p = subprocess.run(['gcloud', 'storage', 'rm', '-r', '--quiet', uri + '/'], capture_output=True, text=True, timeout=900)
    entry = dict(at=time.time(), trainer_step=c, optimizer_step=c // MPU, uri=uri, ok=p.returncode == 0,
                 newest_committed=max(committed), kept=sorted(keep), rule=CK['retention']['rule'], error=p.stderr[-300:] if p.returncode else None)
    with (Path(args.run_dir) / 'checkpoint-deletions.jsonl').open('a') as f:
      f.write(json.dumps(entry) + '\n')
    if p.returncode == 0:
      deleted.append(c)
  status['retention'] = dict(committed=len(committed), kept=sorted(k // MPU for k in keep if k in committed), deleted=len(deleted))


def tick(args, sv):
  state = launch.load_state(args)
  now = time.time()
  status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid()), at=now, experiment=launch.EXPERIMENT_ID,
                optimizer_step=state.get('optimizer_step'), total_optimizer_steps=UPDATES,
                verified_checkpoints=sorted(int(k) for k in state.get('verified_checkpoints', {})), wandb_urls=state.get('wandb_urls'))
  status['pool'] = dict(member=launch.pool_member(), run=launch.POOL_RUN, usable=launch.usable_accelerators())
  if state.get('completed'):
    launch.publish_intent()
    status.update(phase='COMPLETED', final_checkpoint=state.get('final_checkpoint'), outputs=state.get('outputs'))
    return status
  if state.get('paused'):
    launch.publish_intent()
    status.update(phase='PAUSED', reason=state['paused'])
    return status
  held = state.get('claim') and not state.get('claim_closed')
  if state.get('blocked'):
    launch.publish_intent()
    status.update(phase='BLOCKED', reason=state['blocked'])
    return status
  life = launch.lifecycle()
  if life != 'ACTIVE':
    if held:  # stops the processes if any and closes the claim, so a pause never leaves a slice held
      launch.cmd_stop(argparse.Namespace(**vars(args), reason=f'Jobman lifecycle {life}'))
    launch.publish_intent()
    status.update(phase='HELD_LIFECYCLE', reason=f'Jobman lifecycle is {life}; nothing is claimed until it is ACTIVE')
    return status
  if held:
    launch.publish_intent(placed=True, target=state.get('resource_id'), run_id=state.get('run_id'))
  if state.get('completion_ready') and not held:
    finalize_recorded_completion(state)
    return finalize(args, state, status)
  if not held:
    limit = os.environ.get('JOBMAN_RETRY_LIMIT')
    if limit and sv.get('failures', 0) >= int(limit):
      launch.publish_intent()
      status.update(phase='BLOCKED_RETRY_LIMIT', failures=sv['failures'])
      return status
    ident, described = launch.cmd_select(args)
    if ident is None:
      status.update(phase='WAITING_FOR_CAPACITY', reason='no usable us-east5 slot is READY, healthy, unclaimed and idle '
                    '(pool slots by pool priority once pool.json lists this run; otherwise unreserved slots only)',
                    candidates=described, layout_failed=launch.failed_layouts())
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
  blocker = check_data_order(state, ident)
  if blocker:
    state['blocked'] = 'DATA ORDER: ' + blocker
    launch.save_state(args, state)
    launch.cmd_stop(argparse.Namespace(**vars(args), reason='data order mismatch'))
    status.update(phase='BLOCKED', reason=state['blocked'])
    return status
  if step > state.get('optimizer_step', 0) and step > (state.get('attempt_restored_step') or 0):
    state.update(optimizer_step=step, progress_at=now)
    state.setdefault('layout_validated', {}).setdefault(state['accelerator'], dict(at=now, run_id=state['run_id'], optimizer_step=step))
    sv['failures'] = 0
  elif step > state.get('optimizer_step', 0):
    state.update(optimizer_step=step)  # restored checkpointed progress, not new measured progress
  try:
    apply_retention(args, state, status)
  except Exception as e:  # retention must never stop training  pylint: disable=broad-except
    status['retention_error'] = str(e)[-300:]
  launch.save_state(args, state)
  phases = sorted({s.get('phase') or 'unknown' for s in statuses})
  status.update(phase='TRAINING' if state.get('progress_at', 0) > state['running'] else 'STARTING:' + ','.join(phases),
                optimizer_step=state.get('optimizer_step'), progress_at=state.get('progress_at'), log_age=round(now - last_log),
                attempt_restored_step=state.get('attempt_restored_step'),
                data_order=dict(checked_through=state.get('order_checked_through'), residual=state.get('order_residual'),
                                residual_whole_filler_rows=state.get('order_residual_whole_filler_rows'),
                                unchecked=state.get('order_unchecked_microbatches', 0)),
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
    dest = collect_failure(args, state, ident, reason)
    if not state.get('progress_at', 0) > state['running'] and dest is not None:
      text = ''.join(f.read_text(errors='replace') for f in dest.glob('worker-*.log'))
      acc = state['accelerator']
      if any(m in text for m in OOM_MARKERS):
        state.setdefault('layout_failed', {})[acc] = dict(at=now, run_id=state['run_id'], reason='out of memory before progress')
      elif acc in GUARDED and acc not in state.get('layout_validated', {}):
        state.setdefault('layout_failed', {})[acc] = dict(at=now, run_id=state['run_id'], reason=f'guarded layout failed before its first optimizer step: {reason}')
      state.setdefault('pool_skip', {})[state['resource_id']] = now + launch.POOL_SKIP  # try other slots meanwhile
      launch.save_state(args, state)
    launch.cmd_stop(argparse.Namespace(**vars(args), reason=reason[:200]))
    status.update(phase='PENDING_RECOVERY', reason=reason, layout_failed=state.get('layout_failed'))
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
