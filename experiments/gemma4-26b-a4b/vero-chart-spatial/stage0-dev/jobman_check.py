"""Two questions to Jobman about a stage-0 claim. Runs on the controller; changes nothing in Jobman by intent.

    jobman_check.py --supervisor SUPERVISOR.py RECEIPT.json   -> {"claim": "active"}  or  {"claim": "closed"}
    jobman_check.py --supervisor SUPERVISOR.py --named NAME   -> {"named": "open"}    or  {"named": "none"}
    jobman_check.py RECEIPT.json                              -> the same as the first form, with the supervisor found
                                                                 beside this file's tree (the form an earlier driver
                                                                 calls; its output now carries the status only)

RECEIPT.json is what claim_slot.py wrote for a claim (resource_id, tpu, zone, accelerator, hosts, claim: {run_id,
claim_token}); driver.py passes its own kept copy. SUPERVISOR.py is the E4B supervisor the claim helper itself loads
(experiments/gemma4-e4b/openr1-sftrl/supervisor.py); it is named on the command line because a driver runs its own copy
of this file from OUT_DIR/helpers/, not the working tree's.

  claim   "active" only when the receipt's claim is among Jobman's open claims (state LAUNCHING, RUNNING or UNKNOWN)
          on the receipt's resource; otherwise "closed": released, superseded, or the slot now carries someone else's
          claim. Asked as claim_slot.py asks: the supervisor's jobman('active_claims').
  named   whether an open claim exists that the claim helper made under the claim name NAME: the helper files a claim
          as shard "<NAME>-<8 hex>" of the supervisor's experiment. For a claim whose receipt was never written
          (the helper died after claiming). active_claims does not carry shard names, so this reads the experiment's
          claim rows with Jobman's own Python (the supervisor's JOBMAN_PY), as the supervisor's jobman() does.

The only thing printed is that one status word. Jobman uses one value as a claim's run id and as its release token, so
no run id, token, resource or error text is printed, on either stream. If Jobman cannot be asked, this prints nothing
and exits 3; the driver treats that as "unknown". (Opening Jobman's database is not free of side effects: its
Database() checks the schema and takes its locks, exactly as for the claim helper's own calls.)
"""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

OPEN = ('LAUNCHING', 'RUNNING', 'UNKNOWN')
# for the one-argument form: where the working tree keeps the E4B supervisor, as an earlier version of this file found it
DEFAULT_SUPERVISOR = Path(__file__).resolve().parents[3] / 'gemma4-e4b' / 'openr1-sftrl' / 'supervisor.py'
# run under Jobman's Python: one JSON request on stdin, one status word in JSON on stdout
NAMED = '''
import json, sys
from jobman.database import Database
from jobman.external import ExternalRuns
q = json.loads(sys.stdin.read())
rows = ExternalRuns(Database()).rows(q["experiment"])
hit = any(r["state"] in q["open"] and str(r["shard_id"]).startswith(q["name"] + "-") for r in rows)
print(json.dumps({"named": "open" if hit else "none"}))
'''


def status(rows, receipt):
  """'active' when the receipt's run id is among the open claims on the receipt's resource, else 'closed'."""
  run_id, resource = receipt['claim']['run_id'], receipt['resource_id']
  return 'active' if any(r.get('run_id') == run_id and r.get('resource_id') == resource for r in rows) else 'closed'


def load_supervisor(path):
  spec = importlib.util.spec_from_file_location('sup', path)   # as claim_slot.py loads it
  sup = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(sup)
  return sup


def named(sup, name):
  """'open' or 'none'; raises when Jobman cannot be asked."""
  p = subprocess.run([sup.JOBMAN_PY, '-c', NAMED], input=json.dumps(dict(experiment=sup.EXPERIMENT_ID, name=name, open=OPEN)),
                     capture_output=True, text=True, timeout=180, check=False)
  answer = json.loads(p.stdout.strip().splitlines()[-1])['named'] if p.returncode == 0 and p.stdout.strip() else None
  if answer not in ('open', 'none'):
    raise RuntimeError('no answer')
  return answer


def main(argv):
  args = argv[1:]
  if len(args) == 1 and not args[0].startswith('--'):   # an earlier driver's call: jobman_check.py RECEIPT.json
    args = ['--supervisor', str(DEFAULT_SUPERVISOR), args[0]]
  if len(args) < 3 or args[0] != '--supervisor':
    print(__doc__, file=sys.stderr)
    return 2
  supervisor, rest = args[1], args[2:]
  if rest[0] == '--named':
    if len(rest) != 2 or not re.fullmatch(r'[A-Za-z0-9._-]{1,120}', rest[1]):
      print('bad claim name', file=sys.stderr)
      return 2
    receipt = None
  elif len(rest) == 1:
    try:
      receipt = json.loads(Path(rest[0]).read_text())
      _ = receipt['claim']['run_id'], receipt['resource_id']
    except (OSError, ValueError, KeyError, TypeError) as e:
      print(f'unreadable receipt: {type(e).__name__}', file=sys.stderr)
      return 2
  else:
    print(__doc__, file=sys.stderr)
    return 2
  try:
    sup = load_supervisor(supervisor)
    if receipt is None:
      answer = dict(named=named(sup, rest[1]))
    else:
      rows = sup.jobman('active_claims')
      if not isinstance(rows, list):
        raise TypeError('active_claims did not return a list')
      answer = dict(claim=status(rows, receipt))
  except Exception as e:  # pylint: disable=broad-except
    print(f'Jobman could not be asked: {type(e).__name__}', file=sys.stderr)   # the type only: a message may carry ids
    return 3
  print(json.dumps(answer))
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
