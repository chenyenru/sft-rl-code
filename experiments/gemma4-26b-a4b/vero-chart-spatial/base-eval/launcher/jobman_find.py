"""Read-only Jobman lookups for the base-eval launcher; run with the jobman venv, one JSON request on stdin, JSON on stdout.
  {"experiment": E, "shard": S}           the external-run rows of that shard (recovering a claim whose answer was not saved)
  {"experiments": [E, ...], "open": true} every open row (LAUNCHING, RUNNING, UNKNOWN) of those experiments, with its shard
                                          (the shared text-suite slice ceiling counts these)"""
import json
import sys

from jobman.database import Database
from jobman.external import ExternalRuns

OPEN = ('LAUNCHING', 'RUNNING', 'UNKNOWN')


def main(q):
  store = ExternalRuns(Database())
  keep = ('run_id', 'claim_token', 'experiment_id', 'shard_id', 'resource_id', 'tpu_name', 'zone', 'state', 'created_at')
  if q.get('open'):
    return [{k: r[k] for k in keep if k != 'claim_token'} for e in q['experiments'] for r in store.rows(e) if r['state'] in OPEN]
  return [{k: r[k] for k in keep} for r in store.rows(q['experiment']) if r['shard_id'] == q['shard']]


if __name__ == '__main__':
  print(json.dumps(main(json.loads(sys.stdin.read())), default=str))
