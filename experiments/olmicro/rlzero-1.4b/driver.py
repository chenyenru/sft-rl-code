#!/usr/bin/env python3
"""Controller-side driver for an OLMicro-1.4B RL-Zero attempt (smoke or run) on one europe-west4 v6e-8 or (since
2026-12-06) one us-central1 v6e-32 / v6e-64.

The OLMicro RL driver (experiments/olmicro/tpu-parity/tools/rl_driver.py: Jobman claims, chip-hour cap counted across
attempts with a release reserve, preemption retries that resume the same RUN_NAME from its latest checkpoint in the
bucket) run unchanged, with:
  - europe-west4 (rebecca_europe_west4) with v6e-8, or us-central1 (rebecca_central1) with v6e-32 / v6e-64 (8 / 16
    workers, layouts.py; added 2026-12-06 when the v6e-8 update did not fit at 17,408 tokens). A run stays in the region
    it started in: each region has its own base conversion and checkpoint prefix, and nothing is copied between them;
  - the launch step (`remote rl`) sent to remote_rl.sh in this folder; stage, setup
    (setup-base, setup-vllm), status and the kill/result reads still use tpu-parity's remote.sh;
  - an idle probe before staging (as the E4B rl/zero driver; on every worker of a multi-host slice): staging replaces the shared ~/olmicro-parity
    runtime and clears its markers, so the VM must show no process holding a TPU chip first; until the probe passes the
    cleanup kill is a no-op (nothing of this run is on the VM) (Codex c20261205-205638);
  - release only when it is known safe: the attempt finished (RL_DONE), a kill of this claim was confirmed, or its TPU
    is gone. Anything else (three unconfirmed kills, or a SIGTERM that interrupts the cleanup before a kill confirms)
    leaves the claim open, exit 6 (the shared driver would release a single-host claim then; Codex c20261205-210821);
  - no automatic open-claim recovery: an open claim in state.json stops the driver before anything runs, because the
    VM may no longer be this claim's (released in Jobman before state.json was cleared) or may never have passed the
    idle probe; check Jobman and the VM by hand, then rerun with --clear-open NAME;
  - one --cap is required (inf allowed: user 2026-12-06 "don't use cap for any jobs");
  - the kill patterns extended with gate14.py (the port gate and its chip worker), multiprocessing spawn children (the
    reward pool), the Cloud SDK's storage commands ("gcloud storage" / "gcloud.py storage", prepare_base.sh),
    "tar xzf" (staging) and "uv python install" (setup); the broad kill is armed only between a passed idle probe and
    the release;
  - claims named olmicro14b-rlzero-<UTC time>.
  driver.py STAGE_DIR OUT_DIR --run NAME --num-batches N --data PARQUET [--max-target 33792]
            --cap CHIP_HOURS [--max-wait-h 24]          (--cap is required)
  driver.py --clear-open NAME OUT_DIR                   forget an open claim after it was checked and released by hand
STAGE_DIR: the bundle with the olmicro-1.4b preset (build_bundle.sh). OUT_DIR: driver.log, state.json, result.txt.
"""
import argparse
import base64
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / 'tpu-parity/tools'))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position


rl_driver.BUCKETS = {'europe-west4': 'rebecca_europe_west4', 'us-central1': 'rebecca_central1'}
# TPU workers per accelerator from this folder's layouts.py (the shared driver's HOSTS come from the 2.7B layouts),
# loaded under its own module name
_spec = importlib.util.spec_from_file_location('_olmicro14b_rl_layouts', HERE / 'layouts.py')
LAYOUTS14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LAYOUTS14)
rl_driver.HOSTS = {acc: l['hosts'] for acc, l in LAYOUTS14.LAYOUTS.items()}
CHIPS_PER_WORKER = {acc: l['devices'] // l['hosts'] for acc, l in LAYOUTS14.LAYOUTS.items()}
rl_driver.RL_ACCS = tuple(rl_driver.HOSTS)
REGION_ACCS = {'europe-west4': ('v6e-8',), 'us-central1': ('v6e-32', 'v6e-64')}
rl_driver.CLAIM_PREFIX = 'olmicro14b-rlzero'
_old = "|[u]v pip install'"
if rl_driver.KILL.count(_old) != 1:
  raise RuntimeError('rl_driver.KILL changed shape; update the extra kill patterns')
SHARED_KILL = rl_driver.KILL.replace(
    _old, "|[u]v pip install|[u]v python install|[t]ar xzf|[g]ate14.py|[s]ha256sum|[s]pawn_main|[g]cloud(\\.py)? storage'")
NOOP_KILL = 'echo KILLED'
# the no-op kill is the default: the broad kill is armed only after this attempt's idle probe passed (drive) and disarmed
# again once the claim is released, so a SIGTERM between the claim and the probe cannot run it (Codex c20261205-211620)
rl_driver.KILL = NOOP_KILL


# The root scan of every process's open files, run on the worker with the system python3 (sent base64-encoded, so no
# quoting reaches the remote shell): PROBE_ERROR on any error other than a process or descriptor vanishing mid-scan, or
# when fewer than 20 descriptors were seen in all (Codex c20261206-065352, -070034: errors must fail closed).
SCAN = """import os
err = total = held = 0
def scan(d, count):   # count: add to total (process tables only; threads share them)
    global err, total, held
    try:
        fds = os.listdir(d)
    except FileNotFoundError:
        return
    except OSError:
        err += 1
        return
    for f in fds:
        try:
            link = os.readlink(d + "/" + f)
        except FileNotFoundError:
            continue
        except OSError:
            err += 1
            continue
        total += count
        held += link.startswith("/dev/vfio/") and link[len("/dev/vfio/"):].isdigit()
for p in os.listdir("/proc"):
    if not p.isdigit():
        continue
    scan("/proc/" + p + "/fd", 1)
    # every thread's table too: a group leader that exited leaves /proc/PID/fd empty while a live thread holds files
    try:
        tids = os.listdir("/proc/" + p + "/task")
    except FileNotFoundError:
        continue
    except OSError:
        err += 1
        continue
    for t in tids:
        scan("/proc/" + p + "/task/" + t + "/fd", 0)
print("PROBE_ERROR" if err or total < 20 else ("CHIPS_BUSY" if held else "CHIPS_IDLE"))
"""


def idle_cmd(chips):
  """CHIPS_IDLE only when the worker lists its CHIPS chips, sudo works, and a root scan of every process's open files
  (SCAN) finds no /dev/vfio/<n> holder; otherwise CHIPS_BUSY or PROBE_ERROR."""
  b64 = base64.b64encode(SCAN.encode()).decode()
  return ("f=$(ls /dev/vfio 2>/dev/null | grep -cE '^[0-9]+$'); "
          f"if [ \"$f\" != {int(chips)} ] || ! sudo -n true 2>/dev/null; then echo PROBE_ERROR; else "
          f"r=$(echo {b64} | base64 -d | sudo -n python3 - 2>/dev/null) || r=PROBE_ERROR; "
          "case $r in CHIPS_IDLE|CHIPS_BUSY) echo $r;; *) echo PROBE_ERROR;; esac; fi")


IDLE = idle_cmd(8)   # v6e-8: one host, 8 chips
_shared_remote = rl_driver.remote
_shared_drive = rl_driver.drive
_shared_kill_remote = rl_driver.kill_remote
_shared_release = pd.release
# no upper limit (user 2026-12-06: "don't use cap for any jobs. they should run until they finish"; runs use --cap inf):
# --cap must still be given exactly once, unabbreviated, and be positive and not nan
MAX_CAP = float('inf')
SAFE = set()   # claim names known safe to release: finished, or a kill of this claim confirmed
# claim names whose attempt stopped before the broad kill was armed (placement guard or idle probe failed): nothing of
# this run was started on the slice, so the release needs no confirmed kill (Codex c20261206-070034: one unreachable
# worker must not strand such a claim)
NOTHING_STARTED = set()


def remote(op, claim_json, *args, hosts=1, timeout=600):
  """The 1.4B launch for op 'rl'; every other op through the shared remote.sh."""
  if op != 'rl':
    return _shared_remote(op, claim_json, *args, hosts=hosts, timeout=timeout)
  return rl_driver.run_group(['bash', str(HERE / 'remote_rl.sh'), 'rl', str(claim_json), *args], timeout,
                             env=dict(os.environ, OLMICRO_HOSTS=str(hosts)))


def idle_ok(rc, out, hosts):
  """Every one of HOSTS workers printed CHIPS_IDLE as its last line ('@@W HOST LINE' lines of remote.sh shall) and the
  ssh exited 0."""
  last = {}
  for line in out.splitlines():
    f = line.split(None, 2)
    if len(f) == 3 and f[0] == '@@W':
      last[f[1]] = f[2].strip()
  return rc == 0 and len(last) == hosts and all(v == 'CHIPS_IDLE' for v in last.values())


def drive(stage, st, cap, claim, name, a, t_claim):
  """Idle probe first (every worker), then the shared drive."""
  cj = pd.AN / f'claim-{name}.json'
  rl_driver.KILL = NOOP_KILL
  acc = claim.get('accelerator')
  if acc not in REGION_ACCS.get(a.region, ()) or not str(claim.get('zone', '')).startswith(a.region + '-'):
    pd.log(f"{name} STOP: {acc} in {claim.get('zone')} is not a {a.region} accelerator for this run "
           f'({REGION_ACCS.get(a.region)})')
    NOTHING_STARTED.add(name)
    return 'fail'   # nothing was started: the no-op kill confirms and the claim is released
  hosts = rl_driver.HOSTS[acc]
  if hosts == 1:
    rc, out, _ = pd.remote('sh', cj, IDLE, timeout=180)
    idle = rc == 0 and out.strip().endswith('CHIPS_IDLE')
  else:
    rc, out, _ = rl_driver.remote('shall', cj, idle_cmd(CHIPS_PER_WORKER[acc]), hosts=hosts, timeout=180)
    idle = idle_ok(rc, out, hosts)
  if not idle:
    if pd.tpu_state(claim) in pd.GONE_STATES:
      pd.log(f'{name} VM gone before the idle probe (rc {rc})')
      return 'lost'
    pd.log(f'{name} STOP: chips not confirmed idle on all {hosts} worker(s) (rc {rc}): {out[-200:]}')
    NOTHING_STARTED.add(name)
    return 'fail'   # the cleanup kill is the no-op, which confirms: released without touching the VM's processes
  rl_driver.KILL = SHARED_KILL
  result = _shared_drive(stage, st, cap, claim, name, a, t_claim)
  if result == 'done':   # main skips the kill for a finished attempt
    SAFE.add(name)
  return result


def kill_remote(claim_json, hosts, cmd):
  name = Path(claim_json).name[len('claim-'):-len('.json')]
  if name in NOTHING_STARTED and rl_driver.KILL == NOOP_KILL:
    # nothing of this run was started (placement guard or idle probe failed, broad kill never armed): no SSH, so an
    # unreachable worker cannot keep the claim open (Codex c20261206-070509)
    return True, 'KILLED (nothing started)'
  SAFE.discard(name)
  ok, out = _shared_kill_remote(claim_json, hosts, cmd)
  if ok:
    SAFE.add(Path(claim_json).name[len('claim-'):-len('.json')])
  return ok, out


def _recorded_stopped(name):
  """state.json's open record for NAME says no work runs on it (rl_driver: a claim recovered from a claim attempt, or one
  whose TERM came before any work started; Codex c20261213-211251)."""
  try:
    o = json.loads((pd.OUT / 'state.json').read_text()).get('open') or {}
  except (OSError, ValueError, AttributeError, TypeError):
    return False
  return o.get('name') == name and o.get('stopped') is True


def release(name, t0):
  """Release only a claim known safe (finished, confirmed killed, or with nothing started on it) or whose TPU is gone."""
  if name not in SAFE and name not in NOTHING_STARTED and not _recorded_stopped(name):
    try:
      claim = json.loads((pd.AN / f'claim-{name}.json').read_text())
    except (OSError, ValueError):
      claim = None
    if not (isinstance(claim, dict) and pd.tpu_state(claim) in pd.GONE_STATES):
      pd.log(f'{name} STOP: not confirmed stopped and the TPU still exists; claim left open')
      return False
  released = _shared_release(name, t0)
  if released:
    rl_driver.KILL = NOOP_KILL
  return released


def open_claim_stop(out_dir):
  """True (and a message) when state.json holds an open claim: no automatic recovery here."""
  state = Path(out_dir) / 'state.json'
  if not state.exists():
    return False
  o = (json.loads(state.read_text()) or {}).get('open')
  if not o:
    return False
  if o.get('stopped') is True:   # nothing of this run reached it: the shared recovery releases it without a kill
    return False
  print(f"STOP: open claim {o['name']} in {state}: check in Jobman whether it is still held and what its VM runs; "
        f"release it by hand if needed, then rerun with --clear-open {o['name']} {out_dir}", file=sys.stderr)
  return True


def region_ok(out_dir, region):
  """An OUT_DIR belongs to one region (Codex c20261206-070034): the same run in another region would start from base in
  that region's bucket. region.txt records it at the first start; an older OUT_DIR with claims and no region.txt is
  europe-west4's (every 1.4B attempt before 2026-12-06 15:00Z ran there)."""
  out = Path(out_dir)
  f = out / 'region.txt'
  if f.exists():
    have = f.read_text().strip()
  elif (out / 'state.json').exists() and (json.loads((out / 'state.json').read_text()) or {}).get('claims'):
    have = 'europe-west4'
  else:
    have = None
  if have is not None and have != region:
    print(f'STOP: {out_dir} holds a {have} run; a {region} run needs its own OUT_DIR (and run name)', file=sys.stderr)
    return False
  out.mkdir(parents=True, exist_ok=True)
  if have is None or not f.exists():
    f.write_text(region + '\n')
  return True


def clear_open(name, out_dir):
  if not Path(out_dir).is_dir() or not pd.lock_out_dir(out_dir):
    raise SystemExit(f'{out_dir} is missing, or a driver holds its claims.lock or runs on it')
  st = pd.State(Path(out_dir) / 'state.json')
  o = st.s.get('open')
  if not o or o.get('name') != name:
    raise SystemExit(f'no open claim named {name} in {out_dir}/state.json')
  st.close()   # meters the claim until now: an overcount if it was released earlier, never an undercount
  print(f'cleared open claim {name}; chip-hours used {st.used():.2f}')


rl_driver.remote = remote
# the failure readout also carries XLA's allocation report and the lines after the out-of-memory error (rl_host.sh)
rl_driver.DIAG_FIELDS = tuple(rl_driver.DIAG_FIELDS) + (('RL_DIAG alloc', 1600), ('RL_DIAG ctx', 800))
drive.marks_start = True   # the shared drive() clears the record's stopped mark, after the idle probe
rl_driver.drive = drive
rl_driver.kill_remote = kill_remote
pd.release = release

if __name__ == '__main__':
  if len(sys.argv) == 4 and sys.argv[1] == '--clear-open':
    clear_open(sys.argv[2], sys.argv[3])
    sys.exit(0)
  # STAGE_DIR and OUT_DIR come first (the usage line); the shared main parses them again
  if len(sys.argv) < 3 or sys.argv[1].startswith('-') or sys.argv[2].startswith('-'):
    raise SystemExit('usage: driver.py STAGE_DIR OUT_DIR --run NAME ... --cap CHIP_HOURS')
  # argparse also accepts abbreviations (--c, --ca): any spelling of the flag counts, and only one, unabbreviated
  spelled = [x for x in sys.argv[1:] if len(x.split('=', 1)[0]) >= 3 and '--cap'.startswith(x.split('=', 1)[0])]
  caps = [sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == '--cap'] + \
         [x.split('=', 1)[1] for x in sys.argv if x.startswith('--cap=')]
  caps = caps if len(spelled) == 1 and spelled[0].split('=', 1)[0] == '--cap' else []
  try:
    cap_ok = len(caps) == 1 and 0 < float(caps[0]) <= MAX_CAP   # nan fails both comparisons
  except ValueError:
    cap_ok = False
  if not cap_ok:
    raise SystemExit('one positive --cap is required (inf for no limit)')
  # the region and accelerators must pair up before anything is claimed (Codex c20261206-065352): parsed as the shared
  # main parses them (same flags and defaults, abbreviations allowed)
  _ap = argparse.ArgumentParser(add_help=False)
  _ap.add_argument('--region', default='europe-west4')
  _ap.add_argument('--accs', default='v6e-8')
  _a, _ = _ap.parse_known_args(sys.argv[3:])
  if _a.region not in REGION_ACCS or not set(_a.accs.split(',')) <= set(REGION_ACCS[_a.region]):
    raise SystemExit(f'--region {_a.region} --accs {_a.accs}: allowed pairs are {REGION_ACCS}')
  pd.OUT = Path(sys.argv[2])
  pd.OUT.mkdir(parents=True, exist_ok=True)
  if not pd.lock_out_dir(pd.OUT):   # before the check below, so its answer still holds when rl_driver.main runs
    print(f'STOP another driver holds {pd.OUT / "claims.lock"} or runs on {pd.OUT}', file=sys.stderr)
    sys.exit(2)
  if open_claim_stop(sys.argv[2]):
    sys.exit(6)
  if not region_ok(sys.argv[2], _a.region):
    sys.exit(6)
  sys.exit(rl_driver.main())
