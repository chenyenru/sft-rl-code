#!/usr/bin/env python3
"""Recover Qwen3.5-0.8B training drivers that stopped on a preempted slice (run every 10 min by a user timer).

When spot reclaims a slice, train/driver.py (probe_driver's machinery) cannot confirm the remote kill, so it logs
"STOP: <claim> left claimed (open in state.json) until its work is checked; then rerun to release" and exits with the
claim's record still open. This script does the check that the STOP line asks for, and nothing else:

  1. a driver dir runs/train/<RUN> whose last driver.log line is that STOP line, and whose unit q35t-<RUN> is not active;
  2. the VM of that claim (the last "claimed <claim> <acc> <vm>" line) is gone: `gcloud ... describe` answers NOT_FOUND
     in the run's region (us-east5-a or -b, from the claim receipt's zone when present, else both are asked). Any other
     answer (READY, DELETING, PREEMPTED, a timeout, an auth error) leaves the driver alone: its work could still run;
  3. then: claim_slot.py release <claim> --fenced (Jobman's own two-observation release; a no-op when already CLOSED),
     probe_driver.py --clear-closed-claim <claim> <dir> (refuses while Jobman still lists the claim as open), and the
     unit is started again with its original command line (train/jobs/<RUN>.json; q35v-gate: vision/driver_v.py with
     its job file and bundle).

Every action is one line in runs/train/recover.log. Stage-0 drivers are not touched (their launcher restarts the whole
run). Usage: recover.py [--dry-run]
"""
import json
import pathlib
import re
import subprocess
import sys
import time

ARMS = pathlib.Path(__file__).resolve().parents[1]
REPO = ARMS.parents[2]
RUNS = ARMS / 'runs/train'
LOG = RUNS / 'recover.log'
CLAIM_SLOT = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/claim_slot.py'
PROBE = REPO / 'experiments/olmicro/tpu-parity/tools/probe_driver.py'
STOP_RE = re.compile(r'STOP: (q35t-[0-9TZ]+-[0-9]+-[0-9a-f]+) left claimed \(open in state\.json\) until its work is checked')
CLAIMED_RE = re.compile(r'claimed (q35t-[0-9TZ]+-[0-9]+-[0-9a-f]+) (v[0-9a-z]+-[0-9]+) (rebecca-[a-z0-9-]+)')
ZONES = ('us-east5-b', 'us-east5-a')
DRY = '--dry-run' in sys.argv


def log(msg):
  line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
  print(line)
  if not DRY:
    with open(LOG, 'a') as f:
      f.write(line + '\n')


def run(cmd, timeout):
  try:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)
  except subprocess.TimeoutExpired:
    return None, 'timeout'


def unit_active(unit):
  rc, out = run(['systemctl', '--user', 'is-active', unit], 30)
  return out.strip() in ('active', 'activating', 'deactivating', 'reloading')


def vm_gone(vm):
  """True only when every candidate zone answers NOT_FOUND for this VM; None when any answer is something else."""
  for z in ZONES:
    rc, out = run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', vm, f'--zone={z}', '--project=vision-mix',
                   '--format=value(state)'], 90)
    if rc == 0:
      return False                     # it exists in this zone (any state): leave it
    if rc is None or 'NOT_FOUND' not in out and 'not found' not in out.lower():
      return None                      # unknown (timeout, auth, quota): leave it
  return True


def restart_cmd(name, d):
  if name == 'q35v-gate':
    bundles = sorted((ARMS / 'runs/train-bundle').glob('v-*'))
    if not bundles:
      return None
    return ['/usr/bin/python3', str(ARMS / 'vision/driver_v.py'), str(d), '--job', str(ARMS / 'vision/jobs/q35v-gate.json'),
            '--bundle', str(bundles[-1])]
  job = ARMS / 'train/jobs' / f'{name}.json'
  if not job.exists():
    return None
  return ['/usr/bin/python3', str(ARMS / 'train/driver.py'), str(d), '--job', str(job)]


def main():
  for d in sorted(p for p in RUNS.iterdir() if p.is_dir() and (p / 'driver.log').exists()):
    name = d.name
    lines = (d / 'driver.log').read_text().splitlines()
    if not lines:
      continue
    m = STOP_RE.search(lines[-1])
    if not m:
      continue
    claim = m.group(1)
    unit = f'q35t-{name}' if name != 'q35v-gate' else 'q35v-gate'
    if unit_active(unit):
      continue                         # the driver still runs (or is stopping): not ours to touch
    vm = next((c.group(3) for c in map(CLAIMED_RE.search, reversed(lines)) if c and c.group(1) == claim), None)
    if not vm:
      log(f'{name}: STOP on {claim} but no claimed line names its VM; left for a check by hand')
      continue
    gone = vm_gone(vm)
    if gone is not True:
      log(f'{name}: STOP on {claim}, VM {vm} {"still exists" if gone is False else "state unknown"}; left alone')
      continue
    cmd = restart_cmd(name, d)
    if DRY:
      log(f'{name}: would release {claim} (VM {vm} NOT_FOUND), clear it and restart {unit}: {cmd}')
      continue
    rc, out = run([sys.executable, str(CLAIM_SLOT), 'release', claim, '--fenced'], 300)
    rel = (out.strip().splitlines() or [''])[-1][:120]
    rc2, out2 = run([sys.executable, str(PROBE), '--clear-closed-claim', claim, str(d)], 120)
    clr = (out2.strip().splitlines() or [''])[-1][:160]
    if rc2 != 0:
      log(f'{name}: VM {vm} NOT_FOUND; release -> {rel}; clear refused ({clr}); not restarted')
      continue
    if cmd is None:
      log(f'{name}: released and cleared {claim}; no job file to restart it from')
      continue
    run(['systemctl', '--user', 'reset-failed', unit], 30)   # a failed unit of the same name blocks systemd-run
    rc3, out3 = run(['systemd-run', '--user', '--unit', unit, '--collect', '-p', 'KillMode=mixed', '-p',
                     'TimeoutStopSec=7200', f'--working-directory={ARMS}'] + cmd, 60)
    log(f'{name}: VM {vm} NOT_FOUND; release -> {rel}; {clr}; restart {unit}: rc {rc3} {out3.strip()[:80]}')


if __name__ == '__main__':
  main()
