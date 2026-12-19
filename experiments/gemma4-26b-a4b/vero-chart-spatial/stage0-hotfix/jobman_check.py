"""Is the claim of a receipt still open in Jobman, on the same slot? Read-only; runs on the controller.

    jobman_check.py RECEIPT.json      -> one JSON line: {"claim": "active" | "closed", "run_id": ..., "resource_id": ...}

RECEIPT.json is what claim_slot.py wrote for a claim (resource_id, tpu, zone, accelerator, hosts, claim: {run_id,
claim_token}); driver.py passes its own kept copy. The question goes to Jobman the way claim_slot.py asks its own: the
E4B supervisor's jobman('active_claims') (controller/jobman_ops.py), which lists the claims whose state is LAUNCHING,
RUNNING or UNKNOWN with their resource and run id. The claim is "active" only when its run id is listed on the
receipt's resource; otherwise "closed": released, superseded, or the slot now carries someone else's claim.

driver.py asks this before it sends anything to a slice on the strength of a receipt: when it recovers a claim an
earlier driver left open, before each step it launches, and before it stops a run's work. "closed" means nothing is
sent. If Jobman cannot be asked, this exits 3 with no answer and the driver treats the claim's state as unknown.
The claim token is not printed.
"""
import importlib.util
import json
from pathlib import Path
import sys

SUPERVISOR = Path(__file__).resolve().parents[3] / 'gemma4-e4b' / 'openr1-sftrl' / 'supervisor.py'


def status(rows, receipt):
  """'active' when the receipt's run id is among the open claims on the receipt's resource, else 'closed'."""
  run_id, resource = receipt['claim']['run_id'], receipt['resource_id']
  return 'active' if any(r.get('run_id') == run_id and r.get('resource_id') == resource for r in rows) else 'closed'


def main(argv):
  if len(argv) != 2:
    print(__doc__, file=sys.stderr)
    return 2
  try:
    receipt = json.loads(Path(argv[1]).read_text())
    run_id, resource = receipt['claim']['run_id'], receipt['resource_id']
  except (OSError, ValueError, KeyError, TypeError) as e:
    print(f'unreadable receipt {argv[1]}: {type(e).__name__}', file=sys.stderr)
    return 2
  try:
    spec = importlib.util.spec_from_file_location('sup', SUPERVISOR)   # as claim_slot.py loads it
    sup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sup)
    rows = sup.jobman('active_claims')
    if not isinstance(rows, list):
      raise TypeError(f'active_claims returned {type(rows).__name__}')
  except Exception as e:  # pylint: disable=broad-except
    print(f'Jobman could not be asked: {type(e).__name__}: {str(e)[-300:]}', file=sys.stderr)
    return 3
  print(json.dumps(dict(claim=status(rows, receipt), run_id=run_id, resource_id=resource)))
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
