"""(Copied from qwen38-27b-vero-sft-traces-20261024/code/jobman_ops.py.) Jobman operations for the eval supervisor; run with the jobman venv, one JSON request on stdin, JSON on stdout."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_assignments  # pylint: disable=wrong-import-position

from jobman.database import Database
from jobman.external import ExternalRuns

ACTIVE = ('LAUNCHING', 'RUNNING', 'UNKNOWN')


def release_assignment(db, store, token):
  """Best-effort: when Jobman closes a claim, undo the board assignment made for it."""
  try:
    from jobman.board import default_registry_path  # pylint: disable=import-outside-toplevel
    from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
    row = next((r for r in store.rows() if r['claim_token'] == token), None)
    if row is None or row['state'] in ACTIVE:
      return
    with request_lock(db.root):
      note = claim_assignments.release(db.root, default_registry_path(db), db.experiment_states(), row['resource_id'],
                                       row['run_id'])
    sys.stderr.write(f'board assignment: {note}\n')
  except Exception as e:  # pylint: disable=broad-except
    sys.stderr.write(f'board assignment release skipped: {type(e).__name__}: {e}\n')


def main(q):
  db = Database()
  store = ExternalRuns(db)
  op = q['op']
  if op == 'active_claims':
    return [dict(experiment_id=r['experiment_id'], resource_id=r['resource_id'], state=r['state'], run_id=r['run_id'])
            for r in store.rows() if r['state'] in ACTIVE]
  if op == 'lifecycles':
    states = db.experiment_states()
    return {e: (states[e]['lifecycle'] if e in states else None) for e in q['experiments']}
  if op == 'identity':
    return db.resource_observation_identity(q['resource_id'])
  if op == 'identities':
    return {rid: db.resource_observation_identity(rid) for rid in q['resource_ids']}
  if op == 'claim':
    # Under the board request_lock, the lock the shared-pool controllers claim under: refuse a slot with an active claim,
    # a lifecycle other than ACTIVE, or a board assignment to an experiment outside this eval and (for a pool slot) the
    # pool runs.
    import yaml  # pylint: disable=import-outside-toplevel
    from jobman.board import default_registry_path  # pylint: disable=import-outside-toplevel
    from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
    with request_lock(db.root):
      life = db.experiment_states().get(q['experiment'])
      if life is None or life['lifecycle'] != 'ACTIVE':
        raise SystemExit(f'Jobman lifecycle is {life["lifecycle"] if life is not None else None}, not ACTIVE: not claiming')
      for r in store.rows():
        if r['resource_id'] == q['resource_id'] and r['state'] in ACTIVE:
          raise SystemExit(f'Active claim on the slot: {r["experiment_id"]} {r["state"]}')
      allowed = set(q.get('pool_experiments') or []) | {q['experiment']}
      data = yaml.safe_load(default_registry_path(db).read_text())
      # Only ACTIVE experiments own slots (user 2026-11-28); a registered experiment with no lifecycle row reads as ACTIVE.
      states = db.experiment_states()
      registered = {e['id'] for e in data['experiments']}

      def owns(eid):
        return eid not in allowed and eid in registered and (states.get(eid) is None or states[eid]['lifecycle'] == 'ACTIVE')
      others = [e['id'] for e in data['experiments'] if q['resource_id'] in e.get('assigned_resource_ids', []) and owns(e['id'])]
      # The board also merges per-resource routing files; an ACTIVE owner there holds the slot too.
      for name in ('auto-resource-assignments.json', 'training-takeover-assignments.json', 'board-resource-assignments.json'):
        path = db.root / name
        if path.is_file():
          entry = json.loads(path.read_text()).get(q['resource_id']) or {}
          if entry.get('experiment_id') and owns(entry['experiment_id']):
            others.append(entry['experiment_id'])
      if others:
        raise SystemExit(f'Resource assigned to {others}')
      db.register_experiment_shards(q['experiment'], [q['shard']])
      c = store.claim(q['experiment'], q['shard'], q['resource_id'], expected_tpu_name=q['tpu_name'])
      # Board bookkeeping only, and best-effort: the claim above already holds the slot, so never fail it from here.
      try:
        note = claim_assignments.assign(db.root, default_registry_path(db), db.experiment_states(), q['experiment'],
                                        q['resource_id'], c['run_id'], allowed=set(q.get('pool_experiments') or []))
        sys.stderr.write(f'board assignment: {note}\n')
      except Exception as e:  # pylint: disable=broad-except
        sys.stderr.write(f'board assignment skipped: {type(e).__name__}: {e}\n')
    return dict(run_id=c['run_id'], claim_token=c['claim_token'])
  if op == 'observe':
    kw = dict(output_uri=q['uri'], output_checksum=q['checksum']) if q.get('uri') else {}
    try:
      row = store.observe(q['token'], q['state'], detail=json.dumps(q.get('detail') or {}),
                          fenced=q.get('fenced') is True, **kw)
    except ValueError as e:
      if 'completed or superseded' in str(e):
        release_assignment(db, store, q['token'])
        return dict(state='CLOSED', error=str(e))
      raise
    if row['state'] in ('LOST', 'SUCCEEDED'):
      release_assignment(db, store, q['token'])
    return dict(state=row['state'])
  if op == 'sync_assignments':
    # One-off repair: give every open claim of an ACTIVE experiment its board assignment, and undo recorded
    # assignments whose claims have closed. q['allowed'] = {experiment: [owners that approved the borrowing]}.
    from jobman.board import default_registry_path  # pylint: disable=import-outside-toplevel
    from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
    notes = []
    with request_lock(db.root):
      states = db.experiment_states()
      rows = store.rows()
      open_runs = {r['run_id'] for r in rows if r['state'] in ACTIVE}
      for rid, rec in list(claim_assignments._ledger(db.root).items()):  # pylint: disable=protected-access
        if rec['run_id'] not in open_runs:
          notes.append(f'{rid}: ' + claim_assignments.release(db.root, default_registry_path(db), states, rid, rec['run_id']))
      for r in rows:
        life = states.get(r['experiment_id'])
        if r['state'] in ACTIVE and life is not None and life['lifecycle'] == 'ACTIVE':
          allowed = set((q.get('allowed') or {}).get(r['experiment_id'], []))
          notes.append(f'{r["resource_id"]}: ' + claim_assignments.assign(
              db.root, default_registry_path(db), states, r['experiment_id'], r['resource_id'], r['run_id'], allowed))
    return notes
  if op == 'lifecycle':
    db.set_experiment_lifecycle(q['experiment'], q['state'], note=q['note'])
    return dict(ok=True)
  if op == 'central_reservations':
    sys.path.insert(0, '/home/chenyenru/controller/central-recovery-20260920')
    import staging_reservations  # pylint: disable=import-outside-toplevel
    return staging_reservations.reservations()
  raise ValueError(op)


if __name__ == '__main__':
  print(json.dumps(main(json.loads(sys.stdin.read())), default=str))
