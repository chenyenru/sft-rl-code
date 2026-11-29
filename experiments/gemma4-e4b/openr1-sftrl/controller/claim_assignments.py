"""Keep the Jobman board's experiment<->slot assignments in step with external claims.

Supervisors claim free slots directly through Jobman (`ExternalRuns.claim`), but the board labels a claim on a slot
missing from the experiment's `assigned_resource_ids` as "Assignment mismatch" (jobman/board.py). So:

- claim time, `assign()`: put the slot in the claiming experiment's list. When the slot sits in the list of an owner
  that approved this borrowing (`allowed`), or of an experiment that is no longer ACTIVE, take it from there.
- claim close (LOST/SUCCEEDED/superseded), `release()`: undo exactly what `assign()` did, and give a borrowed slot
  back to its previous owner. Capacity holds are never touched, only associations (memory
  keep-capacity-requests-reassign-only).

What was changed is recorded in `claim-assignments.json` in the Jobman state dir, keyed by resource and claim run_id,
so a release never removes an assignment someone made deliberately. Callers hold Jobman's board `request_lock`. Every
write is validated with Jobman's `BoardRegistry` first, and the previous registry is kept as `control-board.yaml.prev`.
"""
import json
import os
from pathlib import Path
import shutil
import time

LEDGER = 'claim-assignments.json'


def _load(path):
  import yaml  # pylint: disable=import-outside-toplevel
  return yaml.safe_load(Path(path).read_text()) or {}


def _save(path, data):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry  # pylint: disable=import-outside-toplevel
  BoardRegistry.model_validate(data)
  path = Path(path)
  shutil.copy2(path, path.with_name(path.name + '.prev'))
  tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
  tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
  os.replace(tmp, path)


def _ledger(root):
  p = Path(root) / LEDGER
  return json.loads(p.read_text()) if p.exists() else {}


def _save_ledger(root, led):
  p = Path(root) / LEDGER
  tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
  tmp.write_text(json.dumps(led, indent=1) + '\n')
  os.replace(tmp, p)


def _active(states, known, eid):
  s = states.get(eid)
  return eid in known and (s is None or s['lifecycle'] == 'ACTIVE')  # no lifecycle row reads as ACTIVE, as on the board


def assign(root, registry_path, states, experiment, resource_id, run_id, allowed=()):
  """Returns a short note of what changed (or why nothing did)."""
  data = _load(registry_path)
  exps = {e['id']: e for e in data.get('experiments', [])}
  if experiment not in exps:
    return 'experiment not in registry'
  previous = None
  for e in data['experiments']:
    ids = list(e.get('assigned_resource_ids') or [])
    if e['id'] == experiment or resource_id not in ids:
      continue
    if _active(states, exps, e['id']) and e['id'] not in allowed:
      return f'held by ACTIVE {e["id"]}; left alone'
    ids.remove(resource_id)
    e['assigned_resource_ids'] = ids
    if _active(states, exps, e['id']):
      previous = e['id']
  target = exps[experiment]
  ids = list(target.get('assigned_resource_ids') or [])
  added = resource_id not in ids
  if not added and previous is None:
    return 'already assigned'
  if added:
    target['assigned_resource_ids'] = ids + [resource_id]
  _save(registry_path, data)
  led = _ledger(root)
  led[resource_id] = dict(experiment=experiment, run_id=run_id, added=added, previous_owner=previous, at=time.time())
  _save_ledger(root, led)
  return f'assigned to {experiment}' + (f' (borrowed from {previous})' if previous else '')


def release(root, registry_path, states, resource_id, run_id):
  led = _ledger(root)
  rec = led.get(resource_id)
  if not rec or rec.get('run_id') != run_id:
    return 'nothing recorded for this claim'
  data = _load(registry_path)
  exps = {e['id']: e for e in data.get('experiments', [])}
  if rec.get('added') and rec['experiment'] in exps:
    e = exps[rec['experiment']]
    e['assigned_resource_ids'] = [r for r in e.get('assigned_resource_ids') or [] if r != resource_id]
  prev = rec.get('previous_owner')
  if prev in exps and not any(resource_id in (e.get('assigned_resource_ids') or []) for e in data['experiments']):
    exps[prev]['assigned_resource_ids'] = list(exps[prev].get('assigned_resource_ids') or []) + [resource_id]
  _save(registry_path, data)
  del led[resource_id]
  _save_ledger(root, led)
  return f'released from {rec["experiment"]}' + (f', back to {prev}' if prev in exps else '')
