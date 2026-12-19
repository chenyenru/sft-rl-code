#!/usr/bin/env python3
"""Controller-side driver for a Gemma 4 E4B RL-Zero attempt (smoke, pilot or run) on one multi-host slice in us-east5 or
us-central1.

The OLMicro RL driver (experiments/olmicro/tpu-parity/tools/rl_driver.py: Jobman claims, chip-hour cap counted across
attempts with a release reserve, multi-host kill confirmation before release, preemption retries that resume the same
RUN_NAME from its latest checkpoint in the bucket) run unchanged, with:
  - the E4B accelerators: v5p-32 (4 workers, 16 chips billed), v5p-64 and v6e-32 (8 workers, 32 chips), in us-east5
    (rebecca_east5, which holds the E4B MaxText base checkpoint) or us-central1 (rebecca_central1: the first attempt
    converts the base there, rl_host.sh -> prepare_base_e4b.sh; user 2026-12-06 "Both regions"); a region's run reads
    and writes only its own bucket;
  - the launch step (`remote rl`) sent to rl/zero/remote_rl.sh instead of tpu-parity's remote.sh (OLMicro files); stage,
    setup (setup-base, setup-vllm), status and the kill/result reads still use remote.sh;
  - claims named e4b-rlzero-<UTC time> (us-east5) or e4b-rlzero-c1-<UTC time> (us-central1).
  driver.py STAGE_DIR OUT_DIR --run NAME --num-batches N --data rl/zero/pool.parquet [--max-target 17408]
            [--accs v5p-32 (default; v5p-32,v5p-64 needs a cap above ~50: the pre-claim gate prices the largest slice)]
            --cap CHIP_HOURS [--max-wait-h 24]
Before staging, every worker must show its TPU chips idle (no process holds /dev/vfio); otherwise the claim is released
without running the kill patterns and the driver exits 1. An open claim from an earlier driver whose receipt names no
known layout stops the driver (exit 6) for a check by hand.
STAGE_DIR: the tpu-parity bundle with the MaxText fork + chunked-logprob port (analysis/olmicro-rl/bundle).
OUT_DIR: driver.log, state.json (chip-hours used, across restarts), result.txt (the RL_DONE / RL_FAIL line).
"""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[4] / 'experiments/olmicro/tpu-parity/tools'
sys.path.insert(0, str(TOOLS))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position

LAYOUT_HOSTS = rl_driver._layout_hosts(HERE / 'layouts.py', '_e4b_rl_layouts')   # pylint: disable=protected-access
# us-east5 holds the converted base; us-central1 (user 2026-12-06: "Both regions") converts its own on the first claim
# (rl_host.sh -> prepare_base_e4b.sh); each region's run is a fresh start that never reads the other's bucket
rl_driver.BUCKETS = {'us-east5': 'rebecca_east5', 'us-central1': 'rebecca_central1'}
rl_driver.RL_ACCS = tuple(LAYOUT_HOSTS)
rl_driver.HOSTS.update(LAYOUT_HOSTS)
pd.CHIPS.update({'v5p-32': 16, 'v5p-64': 32, 'v6e-32': 32})
rl_driver.CLAIM_PREFIX = 'e4b-rlzero'   # main() makes it e4b-rlzero-c1 for us-central1: two regions' drivers never share a name
_shared_remote = rl_driver.remote


def remote(op, claim_json, *args, hosts=1, timeout=600):
  """The E4B launch for op 'rl'; every other op through the shared remote.sh."""
  if op != 'rl':
    return _shared_remote(op, claim_json, *args, hosts=hosts, timeout=timeout)
  return rl_driver.run_group(['bash', str(HERE / 'remote_rl.sh'), 'rl', str(claim_json), *args], timeout,
                             env=dict(os.environ, OLMICRO_HOSTS=str(hosts)))


rl_driver.remote = remote

# Before staging (which replaces the runtime trees on every worker), every worker must show no process holding its TPU
# chips: claim_slot.py checks Jobman ownership and TPU health, not device use (Codex 2026-12-04).
# The probe prints CHIPS_IDLE only when the worker lists its 4 chips, sudo works, and a root scan of every process's open
# files finds no /dev/vfio/<n> holder (root reads every fd; only processes exiting mid-scan are skipped); otherwise
# CHIPS_BUSY or PROBE_ERROR (Codex 2026-12-04).
IDLE = ("f=$(ls /dev/vfio 2>/dev/null | grep -cE '^[0-9]+$'); "   # v5p and v6e-32: exactly 4 chips per worker
        "if [ \"$f\" != 4 ] || ! sudo -n true 2>/dev/null; then echo PROBE_ERROR; else "
        "n=$(sudo -n sh -c \"ls -l /proc/[0-9]*/fd 2>/dev/null | grep -c '/dev/vfio/[0-9]'; true\"); "
        "case $n in 0) echo CHIPS_IDLE;; [1-9]*) echo CHIPS_BUSY;; *) echo PROBE_ERROR;; esac; fi")
NOOP_KILL = 'echo KILLED'
_shared_drive = rl_driver.drive
# The shared kill sends SIGTERM only; after a failed worker, entry.py on the other workers can hang in a JAX collective
# and ignore it (smoke 2026-12-04: STILL_RUNNING on 2 of 4 workers, claim left open). Escalate to SIGKILL for the same
# patterns before the check. Used for every attempt's cleanup and for open-claim recovery (both read rl_driver.KILL).
_PATTERNS = "'[r]l_host.sh|[e]ntry.py|[p]ipeline.sh|[h]ost_setup.sh|[p]repare_base.sh|[c]onvert_base.py|[s]napshot_download|[u]v pip install'"
if 'pkill -KILL' in rl_driver.KILL:   # the shared kill escalates by itself (rl_driver.py since 2026-12-04 05:20Z)
  _shared_kill = rl_driver.KILL
elif rl_driver.KILL.count('; sleep 2; pgrep') == 1:
  _shared_kill = rl_driver.KILL.replace('; sleep 2; pgrep', f'; sleep 5; pkill -KILL -f {_PATTERNS}; sleep 2; pgrep')
else:
  raise RuntimeError('rl_driver.KILL changed shape; update the SIGKILL escalation')
rl_driver.KILL = _shared_kill
_old = "|[u]v pip install'"
if _shared_kill.count(_old) != 1:
  raise RuntimeError('rl_driver.KILL changed shape; update the converter kill patterns')
# us-central1 only (main): the base converter (prepare_base.sh runs MaxText's to_maxtext) and its Cloud SDK storage calls
# (Codex c20261205-224822); us-east5 never converts, so its cleanup keeps the old patterns (Codex c20261205-225857)
CONVERTER_KILL = _shared_kill.replace(_old, "|[u]v pip install|[c]heckpoint_conversion.to_maxtext|[g]cloud(\\.py)? storage'")


def probe_marker(name):
  return pd.OUT / f'probe-pending-{name}'


def drive(stage, st, cap, claim, name, a, t_claim):
  """Idle probe first. Until it passes, nothing of this run is on the slice, so the cleanup kill is a no-op (a SIGTERM
  during the probe must not run the kill patterns on someone else's workload), and a marker file makes a later driver's
  open-claim recovery stop for a check by hand instead of running the real kill (open_claim_ok)."""
  hosts = rl_driver.HOSTS[claim['accelerator']]
  cj = pd.AN / f'claim-{name}.json'
  marker = probe_marker(name)
  rl_driver.KILL = NOOP_KILL
  marker.write_text('idle probe not passed; nothing of this run was started on the slice\n')
  rc, out, _ = rl_driver.remote('shall', cj, IDLE, hosts=hosts, timeout=180)
  last = {}
  for line in out.splitlines():
    f = line.split(None, 2)
    if len(f) == 3 and f[0] == '@@W':
      last[f[1]] = f[2].strip()
  if rc != 0 or len(last) != hosts or any(v != 'CHIPS_IDLE' for v in last.values()):
    if pd.tpu_state(claim) in pd.GONE_STATES:   # preempted or deleted before the probe could run: retry another slice
      pd.log(f'{name} slice gone before the idle probe (rc {rc})')
      marker.unlink(missing_ok=True)
      return 'lost'
    pd.log(f'{name} STOP: chips not confirmed idle on all {hosts} workers (rc {rc}): {out[-200:]}')
    return 'fail'   # released with the no-op kill; the marker stays until the claim is released (main)
  rl_driver.KILL = _shared_kill
  marker.unlink(missing_ok=True)
  return _shared_drive(stage, st, cap, claim, name, a, t_claim)


drive.marks_start = True   # rl_driver keeps the record stopped until the shared drive(), after the idle probe
rl_driver.drive = drive


def given(argv, flag):
  return any(x == flag or x.startswith(flag + '=') for x in argv)


def open_claim_ok(out_dir):
  """rl_driver's open-claim recovery guesses the worker count of an unknown accelerator from the chips it metered (16
  chips read as one host until 2026-12-08, now as a v5p-32's 4) and releases after that kill; every E4B claim is
  multi-host, so an open claim whose receipt does not name a known layout stops here for a check by hand (Codex
  2026-12-04)."""
  import json  # pylint: disable=import-outside-toplevel
  state = Path(out_dir) / 'state.json'
  if not state.exists():
    return True
  o = (json.loads(state.read_text()) or {}).get('open')
  if not o:
    return True
  if probe_marker(o['name']).exists():
    print(f"STOP: open claim {o['name']} never passed the idle probe (its slice may run someone else's work); check its "
          'workers and release it in Jobman by hand, then delete ' + str(probe_marker(o['name'])), file=sys.stderr)
    return False
  try:
    acc = json.loads((pd.AN / f"claim-{o['name']}.json").read_text()).get('accelerator')
  except (OSError, ValueError, AttributeError):
    acc = None
  if not isinstance(acc, str) or acc not in LAYOUT_HOSTS:
    print(f"STOP: open claim {o['name']} has no readable receipt naming v5p-32/v5p-64; check its workers and Jobman by hand",
          file=sys.stderr)
    return False
  return True


def main():
  argv = sys.argv[1:]
  if not given(argv, '--region'):
    argv += ['--region', 'us-east5']
  # argparse also accepts abbreviations (--reg ...): every spelling counts, and only one, unabbreviated (Codex c20261205-224822)
  spelled = [x for x in argv if len(x.split('=', 1)[0]) >= 4 and '--region'.startswith(x.split('=', 1)[0])]
  regions = [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == '--region'] + \
            [x.split('=', 1)[1] for x in argv if x.startswith('--region=')]
  if len(spelled) != 1 or spelled[0].split('=', 1)[0] != '--region' or len(regions) != 1 or regions[0] not in rl_driver.BUCKETS:
    raise SystemExit(f'one --region in {sorted(rl_driver.BUCKETS)} is required')
  if regions[0] == 'us-central1':
    rl_driver.CLAIM_PREFIX = 'e4b-rlzero-c1'
    global _shared_kill  # pylint: disable=global-statement
    _shared_kill = CONVERTER_KILL   # drive() arms it after the idle probe; recovery reads rl_driver.KILL
    rl_driver.KILL = _shared_kill
    if not given(argv, '--accs'):
      raise SystemExit('us-central1: give --accs (the central1 queue is v6e-32)')

  if not given(argv, '--accs'):
    argv += ['--accs', 'v5p-32']
  if not given(argv, '--max-target'):
    argv += ['--max-target', '17408']
  if not given(argv, '--cap'):
    raise SystemExit('--cap CHIP_HOURS is required (the run\'s authorized chip-hours, across all attempts)')
  if len(argv) < 2 or argv[0].startswith('-') or argv[1].startswith('-'):
    raise SystemExit('usage: driver.py STAGE_DIR OUT_DIR --run NAME ... (the two directories first)')
  pd.OUT = Path(argv[1])
  pd.OUT.mkdir(parents=True, exist_ok=True)
  if not pd.lock_out_dir(pd.OUT):   # before the checks below, so their answer still holds when rl_driver.main recovers
    print(f'STOP another driver holds {pd.OUT / "claims.lock"} or runs on {pd.OUT}', file=sys.stderr)
    return 2
  if not open_claim_ok(argv[1]):
    return 6
  # an open claim of the other region's run (same OUT_DIR by mistake) must not be recovered and killed here
  import json  # pylint: disable=import-outside-toplevel
  state = Path(argv[1]) / 'state.json'
  o = (json.loads(state.read_text()) or {}).get('open') if state.exists() else None
  if o and not (o['name'].startswith(rl_driver.CLAIM_PREFIX + '-') and o['name'][len(rl_driver.CLAIM_PREFIX) + 1:][:1].isdigit()):
    print(f"STOP: open claim {o['name']} in {state} is not this region's ({rl_driver.CLAIM_PREFIX}-...): wrong OUT_DIR?",
          file=sys.stderr)
    return 6
  sys.argv[1:] = argv
  return rl_driver.main()


if __name__ == '__main__':
  sys.exit(main())
