"""Cross-attempt bucket retention for a Qwen3.5-4B GRPO supervisor.

Each restart attempt commits to its own gs://<bucket>/<prefix>/<run_id>/step-NNNNN/ folder, and the
coordinator's in-run pruning (worker/checkpoint_policy.prune_bucket) only sees that folder, so every
preemption used to leave ~55 GB behind. This module:

- records each attempt's restore source (launch-state start_point) create-once in
  <run-dir>/checkpoint-retention/attempts/<run_id>.json, mirrored create-once to <prefix>/<run_id>/RESTORE_POINT.json;
- once that attempt's coordinator reports an optimizer step past the start point, records the start point
  as verified (verified/<run_id>.json, mirrored to <prefix>/<run_id>/START_VERIFIED.json);
- then deletes earlier attempts' step folders, keeping the latest two verified checkpoints, every checkpoint
  newer than the latest verified one, the running attempt's start point and its whole folder, and pinned steps
  (the in-run KEEP_EVERY multiples and final step, plus "<run_id>/<step>" entries in pins.json). Nothing is
  deleted while fewer than two verified checkpoints exist in the bucket.

Only a verification the supervisor observes triggers a cleanup (retried after errors): restarting the supervisor or
backfilling records with the CLI deletes nothing; `retention.py apply` runs one pass by hand.

Earlier attempts are this experiment's closed (LOST) Jobman claims. Each one's own folder is listed once with a
delimiter (never the bucket or the prefix) and the result is cached in state.json; deletes are per step prefix.
Every deletion is appended to deletions.jsonl. Usage: retention.py --run-dir DIR {plan,apply,record,verify}.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

BUCKET_LOCATION = 'US-EAST5'
RETRY_SECONDS = 1800
RUN_ID = re.compile(r'[0-9a-f]{32}')
STEP_DIR = re.compile(r'.*/([0-9a-f]{32})/step-(\d{5})/$')


def create_once(path, value):
  """Write JSON to path only if it does not exist yet (atomic). Returns True when this call created it."""
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
  tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
  try:
    os.link(tmp, path)
    return True
  except FileExistsError:
    return False
  finally:
    tmp.unlink()


def gcloud(*args, timeout=600):
  return subprocess.run(['gcloud', 'storage', *args], capture_output=True, text=True, timeout=timeout)


class Retention:

  def __init__(self, run_dir, bucket, prefix, experiment_id, jobman_py, keep_every, total_steps, log=print):
    self.root = Path(run_dir) / 'checkpoint-retention'
    self.bucket, self.prefix, self.experiment_id, self.jobman_py = bucket, prefix.strip('/'), experiment_id, jobman_py
    self.keep_every, self.total_steps, self.log = keep_every, total_steps, log
    self.state_path = self.root / 'state.json'
    self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
    self.location_checked = False

  def save(self):
    self.root.mkdir(parents=True, exist_ok=True)
    tmp = self.state_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(self.state, indent=2, sort_keys=True, default=str))
    tmp.replace(self.state_path)

  def url(self, run_id, name=''):
    assert RUN_ID.fullmatch(run_id), run_id
    return f'gs://{self.bucket}/{self.prefix}/{run_id}/{name}'

  # ---- durable records -------------------------------------------------------------------------------------

  def mirror(self, local, run_id, name):
    """Create-once copy of a local record next to the attempt's checkpoints (one write per record)."""
    key = f'{run_id}/{name}'
    if key in self.state.setdefault('mirrored', []):
      return
    p = gcloud('cp', '--if-generation-match=0', str(local), self.url(run_id, name), timeout=120)
    # An existing object fails the precondition (HTTP 412): the record is already there.
    if p.returncode and not any(t in p.stderr.lower() for t in ('412', 'precondition', 'pre-condition')):
      raise RuntimeError(f'mirror {key} failed: {p.stderr[-300:]}')
    self.state['mirrored'].append(key)
    self.save()

  def record_attempt(self, run_id, start_point, source):
    """Restore source of an attempt; returns the record (the first one written wins)."""
    path = self.root / 'attempts' / f'{run_id}.json'
    sp = start_point or {}
    value = dict(run_id=run_id, experiment_id=self.experiment_id, recorded_at=time.time(), source=source,
                 start_point={k: sp.get(k) for k in ('run_id', 'step', 'weights', 'training', 'next_cursor',
                                                      'protocol_hash', 'dataset_revision', 'seed')})
    if create_once(path, value):
      self.log(f'RETENTION recorded restore point of {run_id}: '
               f'{value["start_point"]["run_id"]}/step-{value["start_point"]["step"]} ({source})')
    self.mirror(path, run_id, 'RESTORE_POINT.json')
    return json.loads(path.read_text())

  def record_verified(self, run_id, observed_step, evidence):
    """The attempt's start point produced optimizer progress: it is a verified checkpoint. True if new."""
    attempt = json.loads((self.root / 'attempts' / f'{run_id}.json').read_text())
    sp = attempt['start_point']
    assert observed_step > sp['step'], (observed_step, sp)
    path = self.root / 'verified' / f'{run_id}.json'
    value = dict(run_id=run_id, checkpoint=dict(run_id=sp['run_id'], step=sp['step']), observed_step=observed_step,
                 verified_at=time.time(), evidence=evidence)
    created = create_once(path, value)
    if created:
      self.log(f'RETENTION verified {sp["run_id"]}/step-{sp["step"]}: attempt {run_id} reached step {observed_step}')
    self.mirror(path, run_id, 'START_VERIFIED.json')
    return created

  def observe(self, launch_state, coordinator):
    """Supervisor hook: record the running attempt's restore point and verify it once it makes progress."""
    run_id, sp = launch_state.get('run_id'), launch_state.get('start_point')
    if not run_id or not sp:
      return
    if not (self.root / 'attempts' / f'{run_id}.json').exists() or f'{run_id}/RESTORE_POINT.json' not in self.state.get('mirrored', []):
      self.record_attempt(run_id, sp, 'launch-state.json start_point')
    step = (coordinator or {}).get('step')
    if (coordinator or {}).get('run_id') == run_id and isinstance(step, int) and step > sp['step'] \
        and not (self.root / 'verified' / f'{run_id}.json').exists():
      self.state['pending'] = True  # saved before the record, so a crash in between still cleans up
      self.save()
      self.record_verified(run_id, step, 'coordinator-status.json step of the same run')

  def verified(self):
    out = set()
    for p in sorted((self.root / 'verified').glob('*.json')):
      c = json.loads(p.read_text())['checkpoint']
      if c.get('run_id'):
        out.add((c['run_id'], int(c['step'])))
    return out

  def pins(self):
    p = self.root / 'pins.json'
    return {(r.split('/')[0], int(r.split('/')[1].removeprefix('step-'))) for r in json.loads(p.read_text())} if p.exists() else set()

  # ---- bucket ------------------------------------------------------------------------------------------------

  def claims(self):
    code = ('import json,sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
            'print(json.dumps([[r["run_id"],r["state"]] for r in ExternalRuns(Database()).rows() '
            'if r["experiment_id"]==sys.argv[1]]))')
    out = subprocess.run([self.jobman_py, '-c', code, self.experiment_id], check=True, capture_output=True, text=True,
                         timeout=120).stdout
    return json.loads(out.strip().splitlines()[-1])

  def inventory(self, run_id):
    """Step folders of a closed attempt: one delimiter listing of its own folder, cached (it never writes again)."""
    inv = self.state.setdefault('inventory', {})
    if run_id not in inv:
      p = gcloud('ls', self.url(run_id), timeout=120)
      if p.returncode and 'matched no objects' not in p.stderr:
        raise RuntimeError(f'listing {run_id} failed: {p.stderr[-300:]}')
      inv[run_id] = sorted(int(m.group(2)) for m in map(STEP_DIR.fullmatch, p.stdout.split())
                           if m and m.group(1) == run_id)
      self.save()
    return inv[run_id]

  def plan(self, launch_state):
    current = launch_state.get('run_id')
    sp = launch_state.get('start_point') or {}
    closed = sorted(r for r, s in self.claims() if s == 'LOST' and r != current and RUN_ID.fullmatch(r))
    inventory = {r: self.inventory(r) for r in closed}
    return plan_deletions(inventory, self.verified(), self.pins() | {(sp.get('run_id'), sp.get('step'))},
                          self.keep_every, self.total_steps)

  def apply(self, launch_state, dry_run=False):
    if not self.location_checked:
      p = gcloud('buckets', 'describe', f'gs://{self.bucket}', '--format=value(location)', timeout=60)
      if p.returncode or p.stdout.strip().upper() != BUCKET_LOCATION:
        raise RuntimeError(f'bucket {self.bucket} location {p.stdout.strip()!r} is not {BUCKET_LOCATION}')
      self.location_checked = True
    plan = self.plan(launch_state)
    if dry_run:
      return plan
    for run_id, step in plan['delete']:
      target = self.url(run_id, f'step-{step:05d}/**')
      p = gcloud('rm', '--quiet', target, timeout=1800)
      if p.returncode and 'matched no objects' not in p.stderr:
        raise RuntimeError(f'delete {target} failed: {p.stderr[-300:]}')
      self.state['inventory'][run_id] = [s for s in self.state['inventory'][run_id] if s != step]
      self.save()
      entry = dict(at=time.time(), run_id=run_id, step=step, prefix=target[:-2], current_run=launch_state.get('run_id'),
                   verified_kept=plan['verified_kept'], latest_verified_step=plan['latest_verified_step'])
      with (self.root / 'deletions.jsonl').open('a') as f:
        f.write(json.dumps(entry, sort_keys=True) + '\n')
      self.log(f'RETENTION deleted {target[:-2]} (superseded; kept verified {plan["verified_kept"]})')
    return plan

  def maybe_run(self, launch_state):
    """Supervisor hook: one cleanup after each new verification (and once per start); retries on error."""
    if not self.state.get('pending') or time.time() < self.state.get('retry_at', 0):
      return self.state.get('last')
    try:
      plan = self.apply(launch_state)
      self.state.update(pending=False, retry_at=0, last=dict(
          at=time.time(), deleted=[f'{r}/step-{s:05d}' for r, s in plan['delete']], reason=plan['reason'],
          verified_kept=plan['verified_kept'], latest_verified_step=plan['latest_verified_step']))
    except Exception as e:  # retention must never stop supervision
      self.state.update(retry_at=time.time() + RETRY_SECONDS, last=dict(at=time.time(), error=str(e)[-500:]))
    self.save()
    return self.state['last']


def plan_deletions(inventory, verified, keep, keep_every, total_steps):
  """inventory: {closed attempt run_id: [step, ...]}; verified/keep: {(run_id, step)}. Returns what may go."""
  present = {(r, s) for r, steps in inventory.items() for s in steps}
  ranked = sorted(verified & present, key=lambda c: (c[1], c[0]), reverse=True)
  if len(ranked) < 2:
    return dict(delete=[], verified_kept=[f'{r}/step-{s:05d}' for r, s in ranked], latest_verified_step=None,
                reason=f'{len(ranked)} verified checkpoint(s) in the bucket; need 2 before deleting')
  kept = set(ranked[:2]) | keep
  latest = ranked[0][1]
  pinned = lambda s: (keep_every and s % keep_every == 0) or s == total_steps
  delete = sorted(c for c in present if c not in kept and c[1] <= latest and not pinned(c[1]))
  return dict(delete=delete, verified_kept=[f'{r}/step-{s:05d}' for r, s in ranked[:2]], latest_verified_step=latest,
              reason='superseded by verified checkpoints')


def main():
  import supervisor  # pylint: disable=import-outside-toplevel
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run-dir', default=supervisor.DEFAULT_RUN_DIR)
  sub = parser.add_subparsers(dest='cmd', required=True)
  sub.add_parser('plan')
  sub.add_parser('apply')
  p = sub.add_parser('record', help='backfill the restore source of an earlier attempt')
  p.add_argument('--run-id', required=True)
  p.add_argument('--from-run', help='attempt whose checkpoint it restored (omit for the converted base)')
  p.add_argument('--from-step', type=int, required=True)
  p.add_argument('--source', required=True, help='evidence, e.g. "supervisor.log line 10248 from_step"')
  p = sub.add_parser('verify', help='backfill: that attempt made optimizer progress past its start point')
  p.add_argument('--run-id', required=True)
  p.add_argument('--observed-step', type=int, required=True)
  p.add_argument('--evidence', required=True)
  args = parser.parse_args()
  r = supervisor.make_retention(args.run_dir)
  state = json.loads((Path(args.run_dir) / 'launch-state.json').read_text())
  if args.cmd == 'record':
    r.record_attempt(args.run_id, dict(run_id=args.from_run, step=args.from_step), 'backfill: ' + args.source)
  elif args.cmd == 'verify':
    r.record_verified(args.run_id, args.observed_step, 'backfill: ' + args.evidence)
  else:
    print(json.dumps(r.apply(state, dry_run=args.cmd == 'plan'), indent=2, default=str))


if __name__ == '__main__':
  main()
