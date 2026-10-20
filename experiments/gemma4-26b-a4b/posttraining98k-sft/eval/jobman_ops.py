"""Jobman operations for the eval supervisor; run with the jobman venv, one JSON request on stdin, JSON on stdout."""
import json
import sys

from jobman.database import Database
from jobman.external import ExternalRuns

ACTIVE = ('LAUNCHING', 'RUNNING', 'UNKNOWN')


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
  if op == 'claim':
    for r in store.rows():
      if r['resource_id'] == q['resource_id'] and r['state'] in ACTIVE:
        raise SystemExit(f'Active claim on the slot: {r["experiment_id"]} {r["state"]}')
    db.register_experiment_shards(q['experiment'], [q['shard']])
    c = store.claim(q['experiment'], q['shard'], q['resource_id'], expected_tpu_name=q['tpu_name'])
    return dict(run_id=c['run_id'], claim_token=c['claim_token'])
  if op == 'observe':
    kw = dict(output_uri=q['uri'], output_checksum=q['checksum']) if q.get('uri') else {}
    try:
      row = store.observe(q['token'], q['state'], detail=json.dumps(q.get('detail') or {}), **kw)
    except ValueError as e:
      if 'completed or superseded' in str(e):
        return dict(state='CLOSED', error=str(e))
      raise
    return dict(state=row['state'])
  if op == 'lifecycle':
    db.set_experiment_lifecycle(q['experiment'], q['state'], note=q['note'])
    return dict(ok=True)
  if op == 'central_reservations':
    sys.path.insert(0, '/home/rebecca/controller/central-recovery-20260920')
    import staging_reservations  # pylint: disable=import-outside-toplevel
    return staging_reservations.reservations()
  raise ValueError(op)


if __name__ == '__main__':
  print(json.dumps(main(json.loads(sys.stdin.read())), default=str))
