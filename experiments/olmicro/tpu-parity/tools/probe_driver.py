#!/usr/bin/env python3
"""Controller-side driver for the OLMicro-2.7B step-0 probe (plan item olmicro-step0-probe).

Claims a single-host slice (default us-east5 v6e-8, then v5p-8; --region / --accs) through Jobman (claim_slot.py), stages the tpu-parity bundle,
runs setup-base + setup-vllm, launches remote.sh probe, polls, writes the PROBE line, and releases the claim. A preempted
slice is released and the next claim starts over; a code failure (setup or probe FAIL on a live slice) stops.
Chip-hours held are counted across all claims (state.json, saved at every claim and release) and the driver releases
before the cap. Release follows Jobman's rule: ABSENT observations until the claim reads LOST (the claim must be at
least 10 minutes old and absent for 30 s).

  probe_driver.py STAGE_DIR OUT_DIR [--cap 24] [--max-wait-h 24] [--region us-east5] [--accs v6e-8,v5p-8]
The probe uses no bucket (Hugging Face download on the VM, one line back), so the region only picks capacity.
OUT_DIR: driver.log (one line per event), state.json, result.txt (the PROBE line). Nothing else comes back from the VM.
"""
import argparse
import json
import pathlib
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
AN = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis'
CHIPS = {'v6e-8': 8, 'v5p-8': 4}
POLL_S, NO_SLOT_SLEEP_S = 60, 600
RELEASE_TRIES = 10
RELEASE_S = 610 + RELEASE_TRIES * (120 + 40) + 3 * 120 + 120   # age wait, release tries, kill tries, slack
KILL = ("pkill -f '[s]tep0_probe.py'; pkill -f '[p]ipeline.sh'; pkill -f '[h]ost_setup.sh'; "
        "pkill -f '[u]v pip install'; sleep 2; pgrep -f '[s]tep0_probe.py|[p]ipeline.sh|[h]ost_setup.sh|[u]v pip install' > /dev/null "
        "&& echo STILL_RUNNING || echo KILLED")
GONE_STATES = {'GONE', 'PREEMPTED', 'TERMINATED', 'DELETING', 'STOPPED', 'STOPPING'}
LIVE_STATES = {'READY'}
OUT = None


def log(msg):
  with open(OUT / 'driver.log', 'a') as f:
    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n")


def run(cmd, timeout):
  try:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return p.returncode, p.stdout.strip(), p.stderr.strip()
  except subprocess.TimeoutExpired:
    return 124, '', 'timeout'


class State:
  """chip_hours of closed claims plus the open claim (name, chips, t0), saved on every change."""

  def __init__(self, path):
    self.path = path
    self.s = json.loads(path.read_text()) if path.exists() else dict(chip_hours=0.0, claims=0, open=None)

  def save(self):
    tmp = self.path.with_suffix('.tmp')
    tmp.write_text(json.dumps(self.s))
    tmp.rename(self.path)

  def used(self, now=None):
    o = self.s['open']
    return self.s['chip_hours'] + (o['chips'] * ((now or time.time()) - o['t0']) / 3600 if o else 0.0)

  def open(self, name, chips, t0):
    self.s.update(open=dict(name=name, chips=chips, t0=t0), claims=self.s['claims'] + 1)
    self.save()

  def close(self):
    self.s.update(chip_hours=self.used(), open=None)
    self.save()


def remote(op, claim_json, *args, timeout=600):
  return run(['bash', str(HERE / 'remote.sh'), op, str(claim_json), *args], timeout)


def tpu_state(claim):
  rc, out, err = run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', claim['tpu'], f"--zone={claim['zone']}",
                      '--project=vision-mix', '--format=value(state)'], 120)
  if rc == 0 and out:
    return out.splitlines()[-1]
  return 'GONE' if 'NOT_FOUND' in err or 'not found' in err.lower() else 'UNKNOWN'


def release(name, t_claim):
  """ABSENT observations until LOST (or already closed). Returns True when the claim is closed."""
  wait = t_claim + 610 - time.time()
  if wait > 0:
    time.sleep(wait)
  out = err = ''
  for _ in range(RELEASE_TRIES):
    rc, out, err = run([sys.executable, str(AN / 'claim_slot.py'), 'release', name], 120)
    try:
      state = json.loads(out.splitlines()[-1]).get('state') if rc == 0 and out else None
    except (ValueError, AttributeError):
      state = None
    if state in ('LOST', 'CLOSED'):
      log(f'released {name} ({state})')
      return True
    time.sleep(40)
  log(f'ALERT release of {name} did not close; last: {(out + err)[-200:]}')
  return False


def claim_one(name, region, accs):
  """claim dict, None when no slot is free, or raises on an unknown outcome."""
  f = AN / f'claim-{name}.json'
  rc, _, err = run([sys.executable, str(AN / 'claim_slot.py'), 'claim', region, name, accs], 600)
  if f.exists():
    return json.loads(f.read_text())
  if rc in (3, 124) or 'outcome unknown' in err or rc not in (0, 2):
    raise RuntimeError(f'claim outcome unknown (exit {rc}): {err[-200:]}')
  return None


def drive(stage, st, cap, claim, name, t0):
  """One claim, from staging to a result. Returns 'done', 'fail', 'lost' or 'cap'."""
  chips = CHIPS[claim['accelerator']]
  cj = AN / f'claim-{name}.json'

  def left(step_s):          # chip-hours left after a step of this length on the open claim
    return cap - st.used() - chips * step_s / 3600

  def gone_or(result):       # a failure on a slice that is definitely gone is a preemption
    return 'lost' if tpu_state(claim) in GONE_STATES else result

  if left(1200 + 300 + RELEASE_S) <= 0:
    return 'cap'
  rc, out, _ = remote('stage', cj, str(stage), timeout=1200)
  last = out.splitlines()[-1].split() if out else []
  if (rc != 0 or len(last) != 3 or last[0] != 'STAGED' or len(last[2]) != 12
      or any(ch not in '0123456789abcdef' for ch in last[2])):
    log(f'{name} stage failed: {out[-200:]}')
    return gone_or('fail')
  if left(300 + RELEASE_S) <= 0:
    return 'cap'
  rc, out, _ = remote('pipe', cj, 'setup-base', 'setup-vllm', timeout=300)
  if 'started pipeline' not in out:
    log(f'{name} setup launch failed: {out[-200:]}')
    return gone_or('fail')
  phase, unknown = 'pipeline', 0
  while True:
    time.sleep(POLL_S)
    if left(POLL_S + 120 + 180 + 900 + 3 * 180 + RELEASE_S) <= 0:
      return 'cap'
    s = tpu_state(claim)
    if s == 'UNKNOWN':
      unknown += 1
      if unknown < 5:
        continue
      log(f'{name} state unknown 5 times in a row')
      return 'lost'
    unknown = 0
    if s not in LIVE_STATES:
      log(f'{name} state {s}')
      return 'lost'
    rc, line, _ = remote('status', cj, phase, timeout=180)
    lines = [l.strip() for l in line.replace('\r', '\n').splitlines() if l.strip()]
    line = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
    if line.startswith('DONE'):
      if phase == 'pipeline':
        log(f'{name} setup done')
        rc, out, _ = remote('probe', cj, timeout=900)
        log(f'{name} probe launch: {out[-160:]}')
        if 'started probe' in out:
          phase = 'probe'
          continue
        return gone_or('fail')
      res = ''
      for _ in range(3):
        rc, res, _ = remote('sh', cj, "grep '^PROBE ' ~/olmicro-parity/logs/probe.log | tail -1 | head -c 4000",
                            timeout=180)
        if res.startswith('PROBE '):
          break
        time.sleep(30)
      if not res.startswith('PROBE '):
        log(f'{name} probe DONE but no PROBE line: {res[-160:]}')
        return gone_or('fail')
      (OUT / 'result.txt').write_text(res + '\n')
      log(f'{name} probe DONE')
      return 'done'
    if line.startswith('FAIL') or line.startswith('NOT_STAGED'):
      log(f'{name} {phase}: {line[:300]}')
      return gone_or('fail')
    # 'running: ...' or an empty reply (ssh hiccup): poll again


def main():
  global OUT  # pylint: disable=global-statement
  ap = argparse.ArgumentParser()
  ap.add_argument('stage')
  ap.add_argument('out')
  ap.add_argument('--cap', type=float, default=24.0)
  ap.add_argument('--max-wait-h', type=float, default=24.0)
  ap.add_argument('--region', default='us-east5')
  ap.add_argument('--accs', default='v6e-8,v5p-8', help='comma-separated, in order of preference')
  a = ap.parse_args()
  bad = [x for x in a.accs.split(',') if x not in CHIPS]
  if bad:
    ap.error(f'unsupported accelerators {bad}; known: {sorted(CHIPS)}')
  OUT = pathlib.Path(a.out)
  OUT.mkdir(parents=True, exist_ok=True)
  if not (AN / 'claim_slot.py').exists():
    log(f'STOP missing {AN / "claim_slot.py"}')
    return 2
  st = State(OUT / 'state.json')
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
  if st.s['open']:            # a crashed earlier driver: stop its work, release, account
    o = st.s['open']
    log(f"recovering open claim {o['name']}")
    cj = AN / f"claim-{o['name']}.json"
    if cj.exists():
      for _ in range(3):
        _, out, _ = remote('sh', cj, KILL, timeout=120)
        if out.endswith('KILLED'):
          break
    if not release(o['name'], o['t0']):
      log('STOP: earlier claim not released; check Jobman')
      return 6
    st.close()
  t_start = time.time()
  while True:
    # a new claim needs room for staging, setup launch and a full release on the largest slice
    if a.cap - st.used() <= 8 * (1200 + 300 + RELEASE_S) / 3600:
      log(f'STOP cap: {st.used():.2f} of {a.cap} chip-hours used, too little left for another claim')
      return 4
    if time.time() - t_start > a.max_wait_h * 3600:
      log(f'STOP waited {a.max_wait_h} h')
      return 5
    name = f"olmicro-probe-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    t0 = time.time()        # counted from before the claim call, so the claim's whole life is charged
    try:
      claim = claim_one(name, a.region, a.accs)
    except RuntimeError as e:
      log(f'STOP {e}; check Jobman for a claim named {name}')
      return 3
    if claim is None:
      time.sleep(NO_SLOT_SLEEP_S)
      continue
    chips = CHIPS.get(claim['accelerator'], 8)
    result, released = 'fail', False
    try:
      st.open(name, chips, t0)
      log(f"claimed {name} {claim['accelerator']} {claim['tpu']}; used {st.used():.2f}")
      if claim['accelerator'] in CHIPS:
        result = drive(pathlib.Path(a.stage), st, a.cap, claim, name, t0)
      else:
        log(f"{name} unexpected accelerator {claim['accelerator']}")
    finally:
      try:
        if result != 'done' and tpu_state(claim) not in GONE_STATES:
          out = ''
          for _ in range(3):
            rc, out, _ = remote('sh', AN / f'claim-{name}.json', KILL, timeout=120)
            if out.endswith('KILLED') or tpu_state(claim) in GONE_STATES:
              break
          log(f'{name} stop remote work: {out[-60:] or "no reply"}' + ('' if out.endswith('KILLED') else ' (ALERT: not confirmed)'))
      finally:
        released = release(name, t0)
        if released:
          st.close()
        log(f'{name} ended: {result}; released={released}; total {st.used():.2f} chip-hours')
    if not released:
      log('STOP: claim not released; check Jobman')
      return 6
    if result == 'done':
      return 0
    if result == 'fail':
      return 1
    if result == 'cap':
      log('STOP cap reached')
      return 4


if __name__ == '__main__':
  sys.exit(main())
