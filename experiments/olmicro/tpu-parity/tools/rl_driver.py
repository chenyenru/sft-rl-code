#!/usr/bin/env python3
"""Controller-side driver for an OLMicro-2.7B RL attempt (smoke test or run) on one slice: single-host v6e-8 / v5p-8,
or multi-host v6e-32 (8 workers; remote.sh runs every step on all of them with OLMICRO_HOSTS=8 and folds their lines).

The probe driver's claim / stage / setup / release machinery (probe_driver.py: Jobman claims, the two-observation
release, chip-hour cap with release reserve, preemption retries), with the job swapped: after setup-base and
setup-vllm it runs `remote.sh rl` (rl_host.sh: tokenizer, base checkpoint in the region's bucket, entry.py ->
train_rl) and waits for RL_DONE. A preempted slice is released and the next claim resumes the same RUN_NAME from its
latest checkpoint in the bucket.

  rl_driver.py STAGE_DIR OUT_DIR --run NAME --num-batches N --data PARQUET [--region europe-west4] [--cap 24]
OUT_DIR: driver.log, state.json, result.txt (the RL_DONE line). Nothing else comes back from the VM.
"""
import argparse
import json
import os
import pathlib
import signal
import subprocess
import importlib.util
import pathlib
import sys
import time

import probe_driver as pd


def _layout_hosts(path, name):
  """{accelerator: TPU workers} from an RL layouts.py (which reads its src/sftrl/hw/layouts JSON file), loaded under
  its own module name so two experiments' layouts.py can share a process (gemma4-e4b rl/zero/driver.py imports this)."""
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return {acc: l['hosts'] for acc, l in mod.LAYOUTS.items()}

BUCKETS = {'us-east5': 'rebecca_east5', 'europe-west4': 'rebecca_europe_west4'}
# TPU workers per slice, from label-budget/rl/layouts.py 'hosts' (src/sftrl/hw/SWITCH_PLAN.md step 2)
HOSTS = _layout_hosts(pathlib.Path(__file__).resolve().parents[2] / 'label-budget' / 'rl' / 'layouts.py',
                      '_olmicro_rl_layouts')
RL_ACCS = tuple(HOSTS)
pd.CHIPS.update({'v6e-32': 32, 'v6e-64': 64}) # chips billed per slice (probe_driver knows the single-host ones)
# seconds the reserve also needs: the TPU check before cleanup (120), the result reads' retry sleeps (3 x 30) and the
# gone_or() TPU check (120) (Codex 2026-12-03)
EXTRA_S = 120 + 3 * 30 + 120   # accelerators with a layout in label-budget/rl/layouts.py (remote.sh checks the same list)
CLAIM_PREFIX = 'olmicro-rl'   # claim names; wrappers for other models (gemma4-e4b rl/zero/driver.py) set their own


# rl failure readout: one line of each kind, each cut on its own, so a long line cannot push out the failure
DIAG_FIELDS = (('RL_FAIL', 300), ('RL_DIAG oom', 300), ('RL_DIAG hbm', 200), ('RL_DIAG markers', 250), ('RL_DIAG kv', 1400))

def release_reserve(t_claim, kill_s=120):
  """Seconds a release still costs: the wait until the claim is 10 minutes old (Jobman's rule), three tries of
  observe + 40 s up to the release helper's RELEASE_TRIES, three kill attempts with TPU checks, and slack. The
  only saving over the probe driver's fixed reserve is that the age wait is dropped once the claim is old enough.
  kill_s: one kill attempt's timeout (150 s on a multi-host slice, where it runs on every worker)."""
  return max(0.0, t_claim + 610 - time.time()) + pd.RELEASE_TRIES * (120 + 40) + 3 * (kill_s + 120) + 120 + EXTRA_S


def run_group(cmd, timeout, env=None):
  """pd.run, but on timeout (or SIGTERM) every process of the call's session (remote.sh, timeout, gcloud ssh/scp) is
  killed, so no transfer or launch outlives the controller's wait (Codex 2026-12-03). SIGTERM and SIGINT are held while
  the child starts and while it is killed, so neither can unwind between spawn and the kill being armed (Codex
  c20261203-235729); the child gets the old signal mask back."""
  old = signal.pthread_sigmask(signal.SIG_BLOCK, [])   # read the mask first, so it is known before anything can raise
  p, finished = None, False

  def kill_session():
    # by session, not process group: GNU timeout (remote.sh's gssh/gscp) moves gcloud into a group of its own
    subprocess.run(['pkill', '-KILL', '-s', str(p.pid)], capture_output=True, check=False)
  try:
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True, env=env,
                         preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_SETMASK, old))
    signal.pthread_sigmask(signal.SIG_SETMASK, old)   # a SIGTERM that arrived meanwhile is handled here
    try:
      out, err = p.communicate(timeout=timeout)
      finished = True
      return p.returncode, out.strip(), err.strip()
    except subprocess.TimeoutExpired:
      return 124, '', 'timeout'
  finally:
    if p is not None and not finished:   # timeout, SIGTERM or any error while the call ran
      signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
      try:
        kill_session()
        try:   # bounded: a descendant outside the session that holds a pipe must not stretch the call (Codex c20261204-000424)
          p.communicate(timeout=30)
        except subprocess.TimeoutExpired:
          pass
      finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)
    else:
      signal.pthread_sigmask(signal.SIG_SETMASK, old)


def remote(op, claim_json, *args, hosts=1, timeout=600):
  """remote.sh on every worker of a multi-host slice (OLMICRO_HOSTS). One host runs remote.sh as pd.remote did, with the
  same environment, but through run_group too: pd.run's timeout kills only bash, and its gcloud ssh could outlive the
  wait and start a launch after the driver had moved on to cleanup (Codex 2026-12-03, c20261203-234201)."""
  if hosts == 1:
    return run_group(['bash', str(pd.HERE / 'remote.sh'), op, str(claim_json), *args], timeout)
  return run_group(['bash', str(pd.HERE / 'remote.sh'), op, str(claim_json), *args], timeout,
                   env=dict(os.environ, OLMICRO_HOSTS=str(hosts)))


def started(out, what, hosts):
  """The launch line: anywhere in stdout for one host (as before), the folded last line for several."""
  if hosts == 1:
    return what in out
  return bool(out) and out.splitlines()[-1].startswith(what)


def kill_remote(claim_json, hosts, cmd):
  """Run a kill command ending in KILLED / STILL_RUNNING on every worker; (confirmed, last output). Several hosts:
  confirmed only when every distinct worker's last line says KILLED."""
  if hosts == 1:
    _, out, _ = pd.remote('sh', claim_json, cmd, timeout=120)
    return out.endswith('KILLED'), out
  rc, out, _ = remote('shall', claim_json, cmd, hosts=hosts, timeout=150)
  if rc != 0:   # a failed ssh to any worker leaves that worker unconfirmed
    return False, out
  last = {}
  for l in out.splitlines():
    f = l.split(None, 2)
    if len(f) == 3 and f[0] == '@@W':
      last[f[1]] = f[2].strip()
  return len(last) == hosts and all(v.endswith('KILLED') for v in last.values()), out


# TERM first, then KILL whatever is left: entry.py on a multi-host slice can ignore TERM while its peers are gone
# (v6e-32 2026-12-04: 6 of 8 workers kept running until SIGKILL)
KILL = ("p='[r]l_host.sh|[e]ntry.py|[p]ipeline.sh|[h]ost_setup.sh|[p]repare_base.sh|[c]onvert_base.py|[s]napshot_download|[u]v pip install'; "
        "pkill -f \"$p\"; sleep 5; pkill -KILL -f \"$p\"; sleep 5; "
        "pgrep -f \"$p\" > /dev/null; rc=$?; if [ $rc -eq 1 ]; then echo KILLED; else echo STILL_RUNNING rc=$rc; fi")


def drive(stage, st, cap, claim, name, a, t_claim):
  chips = pd.CHIPS[claim['accelerator']]
  hosts = HOSTS[claim['accelerator']]
  stage_s = 1200 if hosts == 1 else 1800   # the bundle goes to every worker
  launch_s = 900 if hosts == 1 else 1800   # rl: mkdir + 3 scp + deps install and launch on every worker
  cj = pd.AN / f'claim-{name}.json'

  def left(step_s):
    return cap - st.used() - chips * (step_s + release_reserve(t_claim, 120 if hosts == 1 else 150)) / 3600

  def gone_or(result):
    return 'lost' if pd.tpu_state(claim) in pd.GONE_STATES else result

  if left(stage_s + 300) <= 0:
    return 'cap'
  rc, out, _ = remote('stage', cj, str(stage), hosts=hosts, timeout=stage_s)
  last = out.splitlines()[-1].split() if out else []
  if rc != 0 or len(last) != 3 or last[0] != 'STAGED' or len(last[2]) != 12:
    pd.log(f'{name} stage failed: {out[-200:]}')
    return gone_or('fail')
  if left(300) <= 0:
    return 'cap'
  rc, out, _ = remote('pipe', cj, 'setup-base', 'setup-vllm', hosts=hosts, timeout=300)
  if not started(out, 'started pipeline', hosts):
    pd.log(f'{name} setup launch failed: {out[-200:]}')
    return gone_or('fail')
  phase, unknown = 'pipeline', 0
  while True:
    time.sleep(pd.POLL_S)
    if left(pd.POLL_S + 120 + 180 + (launch_s if phase == 'pipeline' else 0) + 3 * 180) <= 0:
      return 'cap'
    s = pd.tpu_state(claim)
    if s == 'UNKNOWN':
      unknown += 1
      if unknown < 5:
        continue
      pd.log(f'{name} state unknown 5 times in a row')
      return 'lost'
    unknown = 0
    if s not in pd.LIVE_STATES:
      pd.log(f'{name} state {s}')
      return 'lost'
    rc, line, _ = remote('status', cj, phase, hosts=hosts, timeout=180)
    lines = [l.strip() for l in line.replace('\r', '\n').splitlines() if l.strip()]
    line = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
    if line.startswith('DONE'):
      if phase == 'pipeline':
        pd.log(f'{name} setup done')
        rc, out, _ = remote('rl', cj, a.run, str(a.num_batches), BUCKETS[a.region], str(a.data), str(a.max_target),
                            claim['accelerator'], hosts=hosts, timeout=launch_s)
        pd.log(f'{name} rl launch: {out[-160:]}')
        if started(out, 'started rl', hosts):
          phase = 'rl'
          continue
        return gone_or('fail')
      res = ''
      for _ in range(3):
        rc, res, _ = pd.remote('sh', cj, "grep -E '^RL_(DONE|FAIL)' ~/olmicro-parity/logs/rl.log | tail -1 | head -c 600",
                               timeout=180)
        if res.startswith('RL_'):
          break
        time.sleep(30)
      (pd.OUT / 'result.txt').write_text(res + '\n')
      pd.log(f'{name} rl DONE: {res[:300]}')
      return 'done' if res.startswith(f'RL_DONE run={a.run} ') else gone_or('fail')
    if line.startswith('FAIL') or line.startswith('NOT_STAGED'):
      pd.log(f'{name} {phase}: {line[:300]}')
      if phase == 'rl' and hosts == 1:
        cmd = '; '.join(f"grep -aE '^{k}' ~/olmicro-parity/logs/rl.log | tail -1 | LC_ALL=C tr -cd '\\40-\\176' | LC_ALL=C cut -c1-{n}" for k, n in DIAG_FIELDS)
        _, res, _ = pd.remote('sh', cj, '{ ' + cmd + "; } | tr '\\n' ' '; echo", timeout=180)
        (pd.OUT / 'result.txt').write_text(res + '\n')
      elif phase == 'rl':   # each worker's last lines (the failing worker is named in the status line above)
        # one line of each kind, each cut on its own, so a long markers or oom line cannot push out the failure
        cmd = '; '.join(f"grep -aE '^{k}' ~/olmicro-parity/logs/rl.log | tail -1 | LC_ALL=C tr -cd '\\40-\\176' | LC_ALL=C cut -c1-{n}" for k, n in DIAG_FIELDS)
        _, res, _ = remote('shall', cj, '{ ' + cmd + "; } | tr '\\n' ' '; echo", hosts=hosts, timeout=180)
        (pd.OUT / 'result.txt').write_text(res + '\n')
      return gone_or('fail')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('stage')
  ap.add_argument('out')
  ap.add_argument('--run', required=True)
  ap.add_argument('--num-batches', type=int, required=True)
  ap.add_argument('--data', required=True, type=pathlib.Path)
  ap.add_argument('--max-target', type=int, default=33792, help='prompt (1,024) + response tokens; shorter for a smoke test')
  ap.add_argument('--cap', type=float, default=24.0)
  ap.add_argument('--max-wait-h', type=float, default=24.0)
  ap.add_argument('--region', default='europe-west4', choices=sorted(BUCKETS))
  ap.add_argument('--accs', default='v6e-8')
  a = ap.parse_args()
  bad = [x for x in a.accs.split(',') if x not in RL_ACCS]
  if bad:
    ap.error(f'no RL layout for {bad}; known: {list(RL_ACCS)}')
  pd.OUT = pathlib.Path(a.out)
  pd.OUT.mkdir(parents=True, exist_ok=True)
  if not a.data.is_file() or not (pd.AN / 'claim_slot.py').exists():
    pd.log('STOP missing data or claim_slot.py')
    return 2
  st = pd.State(pd.OUT / 'state.json')
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
  if st.s['open']:
    o = st.s['open']
    pd.log(f"recovering open claim {o['name']}")
    cj = pd.AN / f"claim-{o['name']}.json"
    if cj.exists():
      try:
        oc = json.loads(cj.read_text())
      except (ValueError, OSError):   # unreadable claim record
        oc = None
      oc = oc if isinstance(oc, dict) else {}
      # worker count from the receipt, else from the chips state.json metered (32 = a v6e-32's 8 workers)
      acc = oc.get('accelerator')
      oh = (HOSTS.get(acc) if isinstance(acc, str) else None) or {32: 8, 64: 16}.get(o.get('chips'), 1)
      ok, out = kill_remote(cj, oh, KILL)   # one host too: the escalating kill, confirmed (or the TPU gone) before release
      if not ok and not (oc.get('tpu') and oc.get('zone') and pd.tpu_state(oc) in pd.GONE_STATES):
          pd.log(f"STOP: remote work on {o['name']} not confirmed stopped on all {oh} workers ({out[-120:]}); claim left open")
          return 6
    if not pd.release(o['name'], o['t0']):
      pd.log('STOP: earlier claim not released; check Jobman')
      return 6
    st.close()
  max_chips = max(pd.CHIPS[x] for x in a.accs.split(','))   # gate a claim at the costliest accelerator it may get
  multi = any(HOSTS[x] > 1 for x in a.accs.split(','))
  stage_s, kill_s = (1800, 150) if multi else (1200, 120)
  t_start = time.time()
  while True:
    if a.cap - st.used() <= max_chips * (stage_s + 300 + 610 + pd.RELEASE_TRIES * 160 + 3 * (kill_s + 120) + 120 + EXTRA_S) / 3600:
      pd.log(f'STOP cap: {st.used():.2f} of {a.cap} chip-hours used')
      return 4
    if time.time() - t_start > a.max_wait_h * 3600:
      pd.log(f'STOP waited {a.max_wait_h} h')
      return 5
    name = f"{CLAIM_PREFIX}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    t0 = time.time()
    try:
      claim = pd.claim_one(name, a.region, a.accs)
    except RuntimeError as e:
      pd.log(f'STOP {e}; check Jobman for a claim named {name}')
      return 3
    if claim is None:
      time.sleep(pd.NO_SLOT_SLEEP_S)
      continue
    result, released = 'fail', False
    try:
      st.open(name, pd.CHIPS.get(claim['accelerator'], 8), t0)
      pd.log(f"claimed {name} {claim['accelerator']} {claim['tpu']}; used {st.used():.2f}")
      if claim['accelerator'] in RL_ACCS:
        result = drive(pathlib.Path(a.stage), st, a.cap, claim, name, a, t0)
      else:
        pd.log(f"{name} accelerator {claim['accelerator']} has no RL layout")
    finally:
      # multi-host: the claim stays open until every worker confirms the kill or the slice is gone, so a SIGTERM during
      # cleanup cannot release a slice whose workers may still train (Codex 2026-12-03)
      multi = HOSTS.get(claim['accelerator'], 1) > 1
      keep_open = multi and result != 'done'
      try:
        if result == 'done' or pd.tpu_state(claim) in pd.GONE_STATES:
          keep_open = False
        else:
          out, ok, gone = '', False, False
          for _ in range(3):
            ok, out = kill_remote(pd.AN / f'claim-{name}.json', HOSTS.get(claim['accelerator'], 1), KILL)
            if ok:   # as before: a confirmed kill needs no TPU lookup
              break
            gone = pd.tpu_state(claim) in pd.GONE_STATES
            if gone:
              break
          pd.log(f'{name} stop remote work: {out[-60:] or "no reply"}' + ('' if ok else ' (ALERT: not confirmed)'))
          # multi-host: a worker that never confirmed may still be training; keep the claim (and its metering) open
          keep_open = multi and not ok and not gone
      finally:
        if keep_open:   # exit 6 (claim not released) wins over the interrupting exception, which is logged
          why = sys.exc_info()[1]
          pd.log(f'STOP: {name} left claimed (open in state.json) until its workers are checked; then rerun to release'
                 + (f'; interrupted by {why!r}' if why is not None else ''))
          return 6
        released = pd.release(name, t0)
        if released:
          st.close()
        pd.log(f'{name} ended: {result}; released={released}; total {st.used():.2f} chip-hours')
    if not released:
      return 6
    if result == 'done':
      return 0
    if result == 'fail':
      return 1
    if result == 'cap':
      return 4


if __name__ == '__main__':
  sys.exit(main())
