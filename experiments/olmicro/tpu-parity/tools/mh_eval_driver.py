#!/usr/bin/env python3
"""Controller-side driver for one OLMicro checkpoint eval on a multi-host v6e-32 (label-budget/eval/mh_eval.py; user
2026-12-06 'also build eval for v6e-32 so that we can evaluate checkpoints'): the same protocol, prompts, sampling,
shards, prefix layout and result as eval_driver.py's single-host eval, with one vLLM engine over the slice's 32 chips.

rl_driver.main's claim / cap / kill / release machinery for multi-host slices (Jobman claims through claim_slot.py;
the claim stays open, exit 6, unless every worker confirms the kill or the slice is gone; a preempted slice is released
and the next claim resumes), with this drive(): stage the bundle and run setup-base + setup-vllm on all 8 workers
(OLMICRO_HOSTS=8), then `remote.sh evalmh LABEL CKPT OUT DEADLINE` on all 8, poll `status evalmh` (DONE when all 8 are
done, FAIL as soon as one fails) and read the EVAL_DONE line from whichever worker printed it. The kill stops the evalmh
session on every worker. eval_driver.py, its remote.sh ops and its host files are untouched.

  mh_eval_driver.py STAGE_DIR OUT_DIR --label LABEL --ckpt ITEMS --eval-out PREFIX [--region us-central1]
                    [--cap inf] [--max-wait-h inf]
ITEMS and PREFIX must be in the region's bucket (checked here before any claim, and again by remote.sh evalmh). PREFIX
must not be one a v6e-8 eval wrote (its key.json differs, so mh_eval refuses it). The eval resumes from the shards and
parts already under PREFIX. OUT_DIR: driver.log, state.json, result.txt (EVAL_DONE label=... or the failure tail).
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import time

import eval_driver as ed
import probe_driver as pd
import rl_driver as rd

ACC, HOSTS = 'v6e-32', 8
GONE_CHECKS, GONE_WAIT_S = 3, 60   # a failure is a preemption if the slice is gone within ~3 minutes
# eval_driver.EVAL_KILL on the evalmh session, sid and lock: TERM then KILL the session, KILL every mh_eval.py process
# (all, gen with vLLM's forked scheduler ranks, grade), KILL the session again, then setup leftovers; KILLED only when
# nothing of the session or the patterns is left and logs/evalmh.lock can be taken. Run on every worker (remote.sh shall).
MH_KILL = (ed.EVAL_KILL.replace('logs/eval.sid', 'logs/evalmh.sid').replace('logs/eval.lock', 'logs/evalmh.lock')
           .replace("'[o]lmicro_eval[.]py all'", "'[m]h_eval[.]py'")
           .replace("'[o]lmicro_eval[.]py|", "'[m]h_eval[.]py|[o]lmicro_eval[.]py|"))
assert (MH_KILL.count('logs/evalmh.sid') == 2 and MH_KILL.count('logs/evalmh.lock') == 2 and 'logs/eval.sid' not in MH_KILL
        and 'logs/eval.lock' not in MH_KILL and "pkill -KILL -f '[m]h_eval[.]py'" in MH_KILL
        and "pgrep -f '[m]h_eval[.]py|[o]lmicro_eval[.]py|" in MH_KILL and MH_KILL.endswith('echo KILLED; fi'))
E = {}   # label / ckpt / out
CLAIM_PREFIX = 'olmicro-evalmh'
DRIVER_LOCK = 'driver.lock'   # held for the driver's whole life (mh_auto_eval.py probes it)
_LOCK = None


def gone_or(claim, result):
  """'lost' when the slice is gone now or within GONE_CHECKS minutes: on a multi-host slice a preempted worker makes its
  peers fail (status FAIL) before the TPU state changes."""
  for i in range(GONE_CHECKS):
    if pd.tpu_state(claim) in pd.GONE_STATES:
      return 'lost'
    if i + 1 < GONE_CHECKS:
      time.sleep(GONE_WAIT_S)
  return result


def protocol_mismatch():
  """--protocol-sha12: the protocol remote.sh evalmh will stage now (OLMICRO_EVAL_DATA's, else the math one) must still
  hash to it (the watcher names prefixes by it); '' when it does or no check was asked for."""
  want = E.get('protocol_sha12')
  if not want:
    return ''
  data = os.environ.get('OLMICRO_EVAL_DATA', '').strip()
  f = pathlib.Path(data) / 'protocol.json' if data else pd.HERE.parents[1] / 'label-budget' / 'eval' / 'protocol.json'
  try:
    got = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
  except OSError as e:
    return f'cannot read {f}: {e}'
  return '' if got == want else f'{f} now hashes to {got}, the prefix was named for {want}'


def worker_lines(out):
  """{host: last line} from remote.sh shall output ('@@W HOST LINE' per worker)."""
  last = {}
  for l in out.splitlines():
    f = l.split(None, 2)
    if len(f) >= 2 and f[0] == '@@W':
      last[f[1]] = f[2].strip() if len(f) == 3 else ''
  return last


RESULT_CMD = ("grep -aE '^EVAL_(DONE|FAIL)' ~/olmicro-parity/logs/evalmh.log | tail -1 | LC_ALL=C tr -cd '\\40-\\176' "
              "| head -c 900")
# per worker: ALIVE while the evalmh session has a process or a done/fail marker exists, DEAD otherwise (a session that died
# whole, e.g. process 0 killed while grading after the other workers had exited, writes no marker; Codex c20261206-005225)
# Also the age in seconds of the newest eval log on the worker (fetch/gen/grade logs under work/eval/logs and the evalmh
# log): a session hung in a collective keeps answering ALIVE but writes nothing.
LIVE_CMD = ("cd ~/olmicro-parity/logs 2>/dev/null || { echo DEAD 0; exit 0; }; s=$(cat evalmh.sid 2>/dev/null | tr -dc 0-9); "
            "m=$(stat -c %Y evalmh.log ../work/eval/logs/evalmh-*.log 2>/dev/null | sort -n | tail -1); "
            "a=$(( $(date +%s) - ${m:-$(date +%s)} )); "
            "if [ -e evalmh.done ] || [ -e evalmh.fail ] || { [ -n \"$s\" ] && pgrep -s \"$s\" > /dev/null; }; "
            "then echo ALIVE $a; else echo DEAD $a; fi")
LIVE_EVERY, DEAD_LIMIT, MUTE_LIMIT = 5, 2, 15   # polls between liveness probes; probes / unanswered polls before 'fail'
# no eval log written on ANY worker for this long: a hang (the generation log gets a part line about every 2 minutes
# while rows finish, and engine start-up, compile included, has taken under an hour); setup longer than SETUP_LIMIT_S
# is treated the same way (it takes ~8 minutes)
STALL_LIMIT_S, SETUP_LIMIT_S = 3 * 3600, 3600


def read_result(cj):
  """The EVAL_DONE line from whichever worker printed it (process 0, normally worker 0), else an EVAL_FAIL line, else ''."""
  _, out, _ = rd.remote('shall', cj, RESULT_CMD, hosts=HOSTS, timeout=180)
  vals = worker_lines(out).values()
  return next((v for v in vals if v.startswith('EVAL_DONE ')), '') or next((v for v in vals if v.startswith('EVAL_')), '')


def drive(stage, st, cap, claim, name, a, t_claim):
  """One v6e-32 claim, from staging to EVAL_DONE. Returns 'done', 'fail', 'lost' or 'cap'."""
  del a
  if claim['accelerator'] != ACC or rd.HOSTS.get(ACC) != HOSTS:
    pd.log(f"{name} the multi-host eval runs on a {ACC} ({HOSTS} workers), not {claim['accelerator']}")
    return 'fail'
  chips = pd.CHIPS[ACC]
  stage_s, launch_s, kill_s = 1800, 1800, 150
  cj = pd.AN / f'claim-{name}.json'

  def left(step_s):
    return cap - st.used() - chips * (step_s + GONE_CHECKS * GONE_WAIT_S + rd.release_reserve(t_claim, kill_s)) / 3600

  if left(stage_s + 300) <= 0:
    return 'cap'
  rc, out, _ = rd.remote('stage', cj, str(stage), hosts=HOSTS, timeout=stage_s)
  last = out.splitlines()[-1].split() if out else []
  if rc != 0 or len(last) != 3 or last[0] != 'STAGED' or len(last[2]) != 12:
    pd.log(f'{name} stage failed: {out[-200:]}')
    return gone_or(claim, 'fail')
  if left(300) <= 0:
    return 'cap'
  rc, out, _ = rd.remote('pipe', cj, 'setup-base', 'setup-vllm', hosts=HOSTS, timeout=300)
  if not rd.started(out, 'started pipeline', HOSTS):
    pd.log(f'{name} setup launch failed: {out[-200:]}')
    return gone_or(claim, 'fail')
  phase, unknown, polls, dead, mute, t_setup = 'pipeline', 0, 0, 0, 0, time.time()
  while True:
    time.sleep(pd.POLL_S)
    # poll: describe 120 + status 180 + a liveness probe 180, then a launch (1800) or the result reads (3 x (180 + 30))
    if left(pd.POLL_S + 120 + 180 + 180 + (launch_s if phase == 'pipeline' else 3 * 210)) <= 0:
      if phase == 'evalmh':   # the eval may have finished since the last poll: keep its result (Codex c20261206-005225)
        res = read_result(cj)
        if res.startswith(f"EVAL_DONE label={E['label']} "):
          (pd.OUT / 'result.txt').write_text(res + '\n')
          pd.log(f'{name} evalmh DONE (read at the cap; workers are stopped before the release): {res[:400]}')
      return 'cap'   # not 'done': rl_driver.main then confirms the kill on all 8 workers before it releases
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
    rc, line, _ = rd.remote('status', cj, phase, hosts=HOSTS, timeout=180)
    lines = [l.strip() for l in line.replace('\r', '\n').splitlines() if l.strip()]
    line = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
    # a READY slice whose workers stop answering, or whose eval session died without a marker, must not hold the claim
    # forever under --cap inf
    mute = mute + 1 if (not line or re.match(r'running: (ssh rc|[0-9]+ of [0-9]+ workers answered)', line)) else 0
    if mute >= MUTE_LIMIT:
      pd.log(f'{name} {phase}: no full status answer for {mute} polls ({line[:120]})')
      return gone_or(claim, 'fail')
    polls += 1
    if phase == 'pipeline' and line.startswith('running') and time.time() - t_setup > SETUP_LIMIT_S:
      pd.log(f'{name} setup still running after {SETUP_LIMIT_S} s ({line[:120]})')
      return gone_or(claim, 'fail')
    if phase == 'evalmh' and line.startswith('running') and polls % LIVE_EVERY == 0:
      _, out, _ = rd.remote('shall', cj, LIVE_CMD, hosts=HOSTS, timeout=180)
      w = {h: v.split() for h, v in worker_lines(out).items()}
      gone = sorted(h for h, v in w.items() if v[:1] == ['DEAD'])
      ages = [int(v[1]) for v in w.values() if len(v) == 2 and v[1].lstrip('-').isdigit()]
      if len(ages) == HOSTS and min(ages) > STALL_LIMIT_S:
        pd.log(f'{name} evalmh: no eval log written on any worker for {min(ages)} s (hang?)')
        (pd.OUT / 'result.txt').write_text(f'EVALMH_STALLED {min(ages)} s\n')
        return gone_or(claim, 'fail')
      dead = dead + 1 if gone else 0
      if dead >= DEAD_LIMIT:
        pd.log(f'{name} evalmh: session gone without a marker on {gone}')
        (pd.OUT / 'result.txt').write_text(f'EVALMH_DEAD workers {gone}\n')
        return gone_or(claim, 'fail')
    if line.startswith('DONE'):
      if phase == 'pipeline':
        pd.log(f'{name} setup done on {HOSTS} workers')
        room = left(launch_s)   # --cap inf: eval_driver's 30-day deadline instead of int(inf)
        deadline_s = ed.NO_CAP_DEADLINE_S if math.isinf(room) else max(600, int(room * 3600 / chips))
        why = protocol_mismatch()
        if why:   # checked at the launch: a driver may wait hours for a slice
          pd.log(f'{name} STOP: {why}')
          (pd.OUT / 'result.txt').write_text(f'EVALMH_PROTOCOL_CHANGED {why}\n')
          return 'fail'
        rc, out, _ = rd.remote('evalmh', cj, E['label'], E['ckpt'], E['out'], str(deadline_s), hosts=HOSTS,
                               timeout=launch_s)
        pd.log(f'{name} evalmh launch: {out[-160:]}')
        if rd.started(out, 'started evalmh', HOSTS):
          phase = 'evalmh'
          continue
        return gone_or(claim, 'fail')
      res = ''
      for _ in range(3):
        res = read_result(cj)
        if res.startswith('EVAL_DONE '):
          break
        time.sleep(30)
      (pd.OUT / 'result.txt').write_text(res + '\n')
      pd.log(f'{name} evalmh DONE: {res[:400]}')
      if res.startswith(f"EVAL_DONE label={E['label']} "):
        return 'done'
      return gone_or(claim, 'fail')
    if line.startswith('FAIL') or line.startswith('NOT_STAGED'):
      pd.log(f'{name} {phase}: {line[:300]}')
      if phase == 'evalmh':   # each worker's last failure lines, ASCII, cut short (8 workers x <= 400 bytes)
        _, res, _ = rd.remote('shall', cj, "grep -aE '^(EVAL_|GEN |MH |PREFIX )|Error' ~/olmicro-parity/logs/evalmh.log "
                                           "~/olmicro-parity/work/eval/logs/evalmh-gen.log 2>/dev/null | tail -2 "
                                           "| LC_ALL=C tr -cd '\\40-\\176\\n' | tr '\\n' ' ' | head -c 400; echo",
                              hosts=HOSTS, timeout=180)
        (pd.OUT / 'result.txt').write_text(res + '\n')
      return gone_or(claim, 'fail')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('stage')
  ap.add_argument('out')
  ap.add_argument('--label', required=True)
  ap.add_argument('--ckpt', required=True)
  ap.add_argument('--eval-out', required=True)
  ap.add_argument('--region', default='us-central1', choices=sorted(rd.BUCKETS))
  ap.add_argument('--accs', default=ACC, help=f'only {ACC}')
  ap.add_argument('--cap', type=float, default=math.inf)
  ap.add_argument('--max-wait-h', type=float, default=math.inf)
  ap.add_argument('--protocol-sha12', default='', help='refuse to launch unless the protocol to stage hashes to this')
  a = ap.parse_args()
  if not (a.cap > 0 and a.max_wait_h > 0 and not math.isnan(a.cap) and not math.isnan(a.max_wait_h)):
    ap.error('--cap and --max-wait-h must be positive (inf for no limit)')
  if a.accs != ACC:
    ap.error(f'the multi-host eval runs on {ACC} only, got --accs {a.accs}')
  if not re.fullmatch(r'[A-Za-z0-9._-]+', a.label):
    ap.error(f'bad label {a.label}')
  bucket = rd.BUCKETS[a.region]
  for u in (a.ckpt, a.eval_out):
    if not (u.startswith(f'gs://{bucket}/') and re.fullmatch(r'[A-Za-z0-9_:/.=-]+', u)):
      ap.error(f'{u} is not in gs://{bucket} (region {a.region})')
  # rl_driver.main recovers an open claim from OUT_DIR/state.json with this driver's kill, which stops only an evalmh
  # session: never let it recover (and release) another job's claim (Codex c20261206-005225)
  sf = pathlib.Path(a.out) / 'state.json'
  if sf.exists():
    try:
      o = (json.loads(sf.read_text()) or {}).get('open')
    except ValueError:
      ap.error(f'{sf} is unreadable')
    if o and not str(o.get('name', '')).startswith(f'{CLAIM_PREFIX}-'):
      ap.error(f"{sf} holds an open claim {o.get('name')!r} of another job; use a new OUT_DIR")
  # one driver per OUT_DIR: a second one (a duplicate launch, a manual rerun) would recover and kill this one's live claim
  pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
  global _LOCK   # pylint: disable=global-statement
  _LOCK = open(pathlib.Path(a.out) / DRIVER_LOCK, 'w')
  try:
    fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    ap.error(f'another driver holds {pathlib.Path(a.out) / DRIVER_LOCK}')
  if a.protocol_sha12 and not re.fullmatch(r'[0-9a-f]{12}', a.protocol_sha12):
    ap.error(f'bad --protocol-sha12 {a.protocol_sha12}')
  E.update(label=a.label, ckpt=a.ckpt, out=a.eval_out.rstrip('/'), protocol_sha12=a.protocol_sha12)
  rd.drive = drive
  rd.KILL = MH_KILL          # rl_driver.main's recovery and cleanup kill, on every worker (rl_driver.kill_remote)
  rd.time = ed.UniqueNames()  # claim names unique to the second plus random hex, as eval_driver's
  rd.CLAIM_PREFIX = CLAIM_PREFIX
  # rl_driver.main needs --run/--num-batches/--data: a fixed run name (rl_driver refuses run names with 'science' unless
  # --task science; this driver's drive() never uses it), 0 and the protocol file (only checked to exist)
  proto = pd.HERE.parents[1] / 'label-budget' / 'eval' / 'protocol.json'
  sys.argv = [sys.argv[0], a.stage, a.out, '--run', 'evalmh', '--num-batches', '0', '--data', str(proto),
              '--region', a.region, '--accs', ACC, '--cap', str(a.cap), '--max-wait-h', str(a.max_wait_h)]
  return rd.main()


if __name__ == '__main__':
  sys.exit(main())
