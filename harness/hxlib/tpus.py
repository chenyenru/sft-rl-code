"""TPU slot ownership: which Jobman slots belong to ACTIVE experiments, which are free, and releasing stale assignments.

User, 2026-11-28: only ACTIVE experiments own slots. An assignment to a COMPLETED, ABANDONED or PAUSED experiment is
stale, and the slot is free. Assignments live in two places that the board merges: `assigned_resource_ids` in
`control-board.yaml`, and the per-resource routing files (`*-assignments.json`) in the Jobman state directory.
"""
import collections
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROUTING_FILES = ('auto-resource-assignments.json', 'training-takeover-assignments.json', 'board-resource-assignments.json')


def ownership(board):
  """From `jobman board status --json`: per resource, its owner and that owner's lifecycle (None when unassigned)."""
  life = {e['experiment_id']: e.get('lifecycle') for e in board.get('experiments', [])}
  owner = {}
  for e in board.get('experiments', []):
    for r in e.get('assigned_resources') or []:
      owner[r if isinstance(r, str) else r.get('resource_id')] = e['experiment_id']
  out = {}
  for r in board.get('resources', []):
    rid = r['resource_id']
    o = owner.get(rid)
    out[rid] = dict(region=r.get('region'), zone=r.get('zone'), accelerator=r.get('accelerator'),
                    tpu_name=r.get('tpu_name') or (r.get('assignment_identity') or {}).get('tpu_name'),
                    owner=o, owner_lifecycle=life.get(o) if o else None,
                    cloud_state=r.get('cloud_state'), cloud_freshness=r.get('cloud_freshness'))
  return out


def stale(own):
  return {rid: v for rid, v in own.items() if v['owner'] and v['owner_lifecycle'] != 'ACTIVE'}


def summary(own):
  """{(region, accelerator): Counter(active=, free=, stale=)}."""
  out = collections.defaultdict(collections.Counter)
  for v in own.values():
    cls = 'free' if not v['owner'] else ('active' if v['owner_lifecycle'] == 'ACTIVE' else 'stale')
    out[(v['region'], v['accelerator'])][cls] += 1
  return out


def release_stale(jobman_python, dry_run=False):
  """Run the release inside Jobman's own venv (it needs Jobman's models and lock). Returns its JSON report."""
  r = subprocess.run([os.path.expanduser(jobman_python), __file__, 'release', '--dry-run' if dry_run else '--apply'],
                     capture_output=True, text=True, timeout=120)
  if r.returncode:
    raise SystemExit(f'release failed: {(r.stderr or r.stdout)[-800:]}')
  return json.loads(r.stdout)


def _release_in_jobman_venv(apply):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel

  db = Database()
  root = Path(db.root)
  path = default_registry_path(db)
  report = dict(registry=str(path), released={}, routing_released={}, backup=None, applied=False)
  with request_lock(root):
    states = db.experiment_states()
    data = yaml.safe_load(path.read_text()) or {}
    known = {e['id'] for e in data.get('experiments', [])}

    def active(eid):
      # Same reading as the board: a registered experiment with no lifecycle row is ACTIVE. An id the registry does not
      # know is an orphan the board already ignores.
      s = states.get(eid)
      return eid in known and (s is None or s['lifecycle'] == 'ACTIVE')

    for e in data.get('experiments', []):
      if e.get('assigned_resource_ids') and not active(e['id']):
        report['released'][e['id']] = dict(lifecycle=states[e['id']]['lifecycle'] if e['id'] in states else None,
                                           slots=list(e['assigned_resource_ids']))
        e['assigned_resource_ids'] = []
    routing = {}
    for name in ROUTING_FILES:
      p = root / name
      if not p.is_file():
        continue
      entries = json.loads(p.read_text())
      keep = {rid: v for rid, v in entries.items() if active(v.get('experiment_id'))}
      gone = {rid: v.get('experiment_id') for rid, v in entries.items() if rid not in keep}
      if gone:
        report['routing_released'][name] = gone
        routing[p] = keep
    if apply and (report['released'] or routing):
      BoardRegistry.model_validate(data)  # refuse to write anything Jobman cannot load
      backup = root / f'backup-{time.strftime("%Y%m%d-%H%M%S")}-release-stale-assignments'
      backup.mkdir()
      shutil.copy2(path, backup / path.name)
      for p in routing:
        shutil.copy2(p, backup / p.name)
      tmp = path.with_suffix('.yaml.tmp')
      tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
      os.replace(tmp, path)
      for p, keep in routing.items():
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(keep, indent=2) + '\n')
        os.replace(tmp, p)
      report.update(backup=str(backup), applied=True)
  return report


if __name__ == '__main__' and sys.argv[1:2] == ['release']:
  print(json.dumps(_release_in_jobman_venv(apply='--apply' in sys.argv), indent=1, default=str))
