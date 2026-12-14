#!/usr/bin/env python3
"""Controller-side driver for one teacher-forced scoring job of a finished OLMicro eval on a v6e-32
(label-budget/eval/score_eval.py: entropy, opening entropy, self-perplexity and KL from base; user 2026-12-13). The
controller makes no Cloud Storage call.

rl_driver.main's claim / cap / kill / release machinery for multi-host slices, as mh_eval_driver.py uses it (Jobman claims
through claim_slot.py; the claim stays open, exit 6, unless every worker confirms the kill or the slice is gone), with
this drive(): stage the bundle and run setup-base + setup-vllm on all 8 workers (remote.sh stage / pipe, OLMICRO_HOSTS=8),
then `remote_score.sh CLAIM LABEL PREFIX DEADLINE MAX_SCORE_TOKENS` on all 8, poll `remote.sh status score` (DONE when
all 8 are done, FAIL as soon as one fails) and read the SCORES line from whichever worker printed it. The kill stops
the score session on every worker. remote.sh, mh_eval_driver.py and the eval host files are untouched.

  score_driver.py STAGE_DIR OUT_DIR --label LABEL --prefix EVAL_PREFIX [--region us-central1] [--max-score-tokens 16384]
                  [--deadline-h 4] [--cap inf] [--max-wait-h inf] [--jobman-experiment NAME]
EVAL_PREFIX: gs://BUCKET/olmicro-label-budget/eval/<sha12>[-v6e32]/LABEL of a finished eval in the region's bucket. The
job writes .../eval-metrics/<sha12>[-v6e32]/LABEL/scores.json create-once (an existing one is reported, not redone).
For a science eval, set OLMICRO_EVAL_DATA as for the eval itself (the staged protocol must be the eval's: checked on
the host against PREFIX/key.json). OUT_DIR: driver.log, state.json, result.txt (SCORES label=... or the failure tail).
"""
import argparse
import fcntl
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
# eval_driver.EVAL_KILL on the score session, sid and lock: TERM then KILL the session, KILL every score_eval.py
# process (all, score, and the fetch it runs through olmicro_eval.py), KILL the session again, then setup leftovers;
# KILLED only when nothing of the session or the patterns is left and logs/score.lock can be taken
SCORE_KILL = (ed.EVAL_KILL.replace('logs/eval.sid', 'logs/score.sid').replace('logs/eval.lock', 'logs/score.lock')
              .replace("'[o]lmicro_eval[.]py all'", "'[s]core_eval[.]py'")
              .replace("'[o]lmicro_eval[.]py|", "'[s]core_eval[.]py|[o]lmicro_eval[.]py|"))
assert (SCORE_KILL.count('logs/score.sid') == 2 and SCORE_KILL.count('logs/score.lock') == 2
        and 'logs/eval.sid' not in SCORE_KILL and 'logs/eval.lock' not in SCORE_KILL
        and "pkill -KILL -f '[s]core_eval[.]py'" in SCORE_KILL
        and "pgrep -f '[s]core_eval[.]py|[o]lmicro_eval[.]py|" in SCORE_KILL and SCORE_KILL.endswith('echo KILLED; fi'))
E = {}   # label / prefix / max_score_tokens / deadline_s
CLAIM_PREFIX = 'olmicro-score'
DRIVER_LOCK = 'driver.lock'
_LOCK = None
EVAL_PREFIX = re.compile(r'gs://([a-z0-9_]+)/olmicro-label-budget/eval/[0-9a-f]{12}(?:-v6e32)?/([A-Za-z0-9._-]+)')
RESULT_CMD = ("grep -aE '^SCORES(_FAIL)? ' ~/olmicro-parity/logs/score.log | tail -1 | LC_ALL=C tr -cd '\\40-\\176' "
              "| head -c 900")
# per worker: ALIVE while the score session has a process or a done/fail marker exists, DEAD otherwise
LIVE_CMD = ("cd ~/olmicro-parity/logs 2>/dev/null || { echo DEAD; exit 0; }; s=$(cat score.sid 2>/dev/null | tr -dc 0-9); "
            "if [ -e score.done ] || [ -e score.fail ] || { [ -n \"$s\" ] && pgrep -s \"$s\" > /dev/null; }; "
            "then echo ALIVE; else echo DEAD; fi")
LIVE_EVERY, DEAD_LIMIT, MUTE_LIMIT = 5, 2, 15   # polls between liveness probes; probes / unanswered polls before 'fail'
SETUP_LIMIT_S, OVERRUN_S = 3600, 1800   # setup longer than this fails; the job past its host deadline + this fails
SCRIPT = pd.HERE / 'remote_score.sh'


def gone_or(claim, result):
  """'lost' when the slice is gone now or within GONE_CHECKS minutes (a preempted worker makes its peers fail first)."""
  for i in range(GONE_CHECKS):
    if pd.tpu_state(claim) in pd.GONE_STATES:
      return 'lost'
    if i + 1 < GONE_CHECKS:
      time.sleep(GONE_WAIT_S)
  return result


def worker_lines(out):
  """{host: last line} from remote.sh shall output ('@@W HOST LINE' per worker)."""
  last = {}
  for l in out.splitlines():
    f = l.split(None, 2)
    if len(f) >= 2 and f[0] == '@@W':
      last[f[1]] = f[2].strip() if len(f) == 3 else ''
  return last


def read_result(cj):
  """The SCORES line from whichever worker printed it (process 0), else a SCORES_FAIL line, else ''."""
  _, out, _ = rd.remote('shall', cj, RESULT_CMD, hosts=HOSTS, timeout=180)
  vals = worker_lines(out).values()
  return (next((v for v in vals if scores_ok(v)), '')
          or next((v for v in vals if v.startswith('SCORES')), ''))


def scores_ok(line):
  """A complete SCORES line of this label: its payload parses as a non-empty {benchmark: {metric: number}} (a line cut
  short by the 900-byte read or a failed ssh is not a result: Codex c20261213-093312)."""
  head = f"SCORES label={E['label']} "
  if not line.startswith(head):
    return False
  try:
    m = json.loads(line[len(head):])
  except ValueError:
    return False
  try:   # math.isfinite raises OverflowError on a huge JSON integer (Codex c20261213-094531)
    return (isinstance(m, dict) and bool(m) and all(
        isinstance(v, dict) and set(v) >= SHORT_KEYS and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v.values())
        for v in m.values()))
  except (OverflowError, TypeError, ValueError):
    return False


SHORT_KEYS = {'ent', 'open_bits', 'ppl', 'kl', 'cut'}   # score_eval.SHORT's names: every benchmark carries all five


def launch(cj, timeout):
  return rd.run_group(['bash', str(SCRIPT), str(cj), E['label'], E['prefix'], str(E['deadline_s']),
                       str(E['max_score_tokens'])], timeout, env=dict(os.environ, OLMICRO_HOSTS=str(HOSTS)))


STAGE_S, LAUNCH_S, KILL_S = 1800, 900, 150


def job_s(deadline_s):
  """Seconds one claim may take from staging to the result: staging, setup (at most SETUP_LIMIT_S), the launch, the
  host deadline and the driver's overrun allowance."""
  return STAGE_S + 300 + SETUP_LIMIT_S + LAUNCH_S + deadline_s + OVERRUN_S


def job_chip_hours(deadline_s, t_claim):
  """Chip-hours one claim needs before it may start: job_s plus the gone checks and rl_driver's release reserve (the
  same sum drive() checks at the start of a claim, so main() never admits a cap drive() then refuses)."""
  return pd.CHIPS[ACC] * (job_s(deadline_s) + GONE_CHECKS * GONE_WAIT_S + rd.release_reserve(t_claim, KILL_S)) / 3600


def drive(stage, st, cap, claim, name, a, t_claim):
  """One v6e-32 claim, from staging to the SCORES line. Returns 'done', 'fail', 'lost' or 'cap'."""
  del a
  if claim['accelerator'] != ACC or rd.HOSTS.get(ACC) != HOSTS:
    pd.log(f"{name} scoring runs on a {ACC} ({HOSTS} workers), not {claim['accelerator']}")
    return 'fail'
  chips = pd.CHIPS[ACC]
  stage_s, launch_s, kill_s = STAGE_S, LAUNCH_S, KILL_S
  cj = pd.AN / f'claim-{name}.json'

  def left(step_s):
    return cap - st.used() - chips * (step_s + GONE_CHECKS * GONE_WAIT_S + rd.release_reserve(t_claim, kill_s)) / 3600

  # the whole job must fit before anything is spent on staging and setup (Codex c20261213-093312)
  if cap - st.used() - job_chip_hours(E['deadline_s'], t_claim) <= 0:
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
  phase, unknown, polls, dead, mute, t_phase = 'pipeline', 0, 0, 0, 0, time.time()
  while True:
    time.sleep(pd.POLL_S)
    if left(pd.POLL_S + 120 + 180 + 180 + (launch_s if phase == 'pipeline' else 3 * 210)) <= 0:
      if phase == 'score':   # the job may have finished since the last poll: keep its result
        res = read_result(cj)
        if scores_ok(res):
          (pd.OUT / 'result.txt').write_text(res + '\n')
          pd.log(f'{name} score DONE (read at the cap; workers are stopped before the release): {res[:400]}')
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
    rc, line, _ = rd.remote('status', cj, phase, hosts=HOSTS, timeout=180)
    lines = [l.strip() for l in line.replace('\r', '\n').splitlines() if l.strip()]
    line = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
    mute = mute + 1 if (not line or re.match(r'running: (ssh rc|[0-9]+ of [0-9]+ workers answered)', line)) else 0
    if mute >= MUTE_LIMIT:
      pd.log(f'{name} {phase}: no full status answer for {mute} polls ({line[:120]})')
      return gone_or(claim, 'fail')
    polls += 1
    if line.startswith('running'):
      over = time.time() - t_phase
      if phase == 'pipeline' and over > SETUP_LIMIT_S:
        pd.log(f'{name} setup still running after {SETUP_LIMIT_S} s ({line[:120]})')
        return gone_or(claim, 'fail')
      if phase == 'score' and over > E['deadline_s'] + OVERRUN_S:
        pd.log(f'{name} score still running {over:.0f} s after its launch (host deadline {E["deadline_s"]} s)')
        (pd.OUT / 'result.txt').write_text(f'SCORE_OVERRUN {over:.0f} s\n')
        return gone_or(claim, 'fail')
      if phase == 'score' and polls % LIVE_EVERY == 0:
        _, out, _ = rd.remote('shall', cj, LIVE_CMD, hosts=HOSTS, timeout=180)
        gone = sorted(h for h, v in worker_lines(out).items() if v == 'DEAD')
        dead = dead + 1 if gone else 0
        if dead >= DEAD_LIMIT:
          pd.log(f'{name} score: session gone without a marker on {gone}')
          (pd.OUT / 'result.txt').write_text(f'SCORE_DEAD workers {gone}\n')
          return gone_or(claim, 'fail')
    if line.startswith('DONE'):
      if phase == 'pipeline':
        pd.log(f'{name} setup done on {HOSTS} workers')
        if left(launch_s + E['deadline_s']) <= 0:   # the whole job must fit before the cap
          return 'cap'
        rc, out, _ = launch(cj, launch_s)
        pd.log(f'{name} score launch: {out[-160:]}')
        if rc == 0 and rd.started(out, 'started score', HOSTS):
          phase, polls, dead, t_phase = 'score', 0, 0, time.time()
          continue
        return gone_or(claim, 'fail')
      res = ''
      for _ in range(3):
        res = read_result(cj)
        if scores_ok(res):
          break
        time.sleep(30)
      if scores_ok(res):
        (pd.OUT / 'result.txt').write_text(res + '\n')
        pd.log(f'{name} score DONE: {res[:400]}')
        return 'done'
      (pd.OUT / 'result.txt').write_text(f'SCORE_NO_RESULT {res[:600]}\n')
      pd.log(f'{name} score finished on every worker without a valid SCORES line: {res[:400]}')
      return gone_or(claim, 'fail')
    if line.startswith('FAIL') or line.startswith('NOT_STAGED'):
      pd.log(f'{name} {phase}: {line[:300]}')
      if phase == 'score':   # each worker's last failure lines, ASCII, cut short
        _, res, _ = rd.remote('shall', cj, "grep -aE '^(SCORES|SCORE )|Error' ~/olmicro-parity/logs/score.log "
                                           "~/olmicro-parity/work/score/logs/score-score.log 2>/dev/null | tail -2 "
                                           "| LC_ALL=C tr -cd '\\40-\\176\\n' | tr '\\n' ' ' | head -c 400; echo",
                              hosts=HOSTS, timeout=180)
        (pd.OUT / 'result.txt').write_text(res + '\n')
      return gone_or(claim, 'fail')


def check_args(a, ap):
  """Argument checks before any claim: the prefix is an eval prefix of this label in the region's bucket."""
  if not re.fullmatch(r'[A-Za-z0-9._-]+', a.label):
    ap.error(f'bad label {a.label}')
  a.prefix = a.prefix.rstrip('/')
  m = EVAL_PREFIX.fullmatch(a.prefix)
  if not m or m.group(1) != rd.BUCKETS[a.region] or m.group(2) != a.label:
    ap.error(f'{a.prefix} is not gs://{rd.BUCKETS[a.region]}/olmicro-label-budget/eval/<sha12>[-v6e32]/{a.label}')
  if not 0 < a.max_score_tokens <= 1 << 20:
    ap.error(f'bad --max-score-tokens {a.max_score_tokens}')
  if not (0 < a.deadline_h <= 48):
    ap.error(f'bad --deadline-h {a.deadline_h}')
  if not (a.cap > 0 and a.max_wait_h > 0 and not math.isnan(a.cap) and not math.isnan(a.max_wait_h)):
    ap.error('--cap and --max-wait-h must be positive (inf for no limit)')
  # a cap below one whole job would claim, stage and set up, then stop at the launch (Codex c20261213-093312)
  need = job_chip_hours(int(a.deadline_h * 3600), time.time())   # a fresh claim: drive()'s first check
  if a.cap <= need:   # drive() refuses cap - used - need <= 0, so equality is refused here too
    ap.error(f'--cap {a.cap} chip-hours is below one job on a v6e-32 ({need:.0f} with --deadline-h {a.deadline_h})')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('stage')
  ap.add_argument('out')
  ap.add_argument('--label', required=True)
  ap.add_argument('--prefix', required=True)
  ap.add_argument('--region', default='us-central1', choices=sorted(rd.BUCKETS))
  ap.add_argument('--max-score-tokens', type=int, default=16384)
  ap.add_argument('--deadline-h', type=float, default=4.0, help='host deadline of the scoring job')
  ap.add_argument('--cap', type=float, default=math.inf)
  ap.add_argument('--max-wait-h', type=float, default=math.inf)
  ap.add_argument('--jobman-experiment', default=None)
  a = ap.parse_args()
  check_args(a, ap)
  # rl_driver.main recovers an open claim from OUT_DIR/state.json with this driver's kill: never another job's claim
  sf = pathlib.Path(a.out) / 'state.json'
  if sf.exists():
    try:
      o = (json.loads(sf.read_text()) or {}).get('open')
    except ValueError:
      ap.error(f'{sf} is unreadable')
    if o and not str(o.get('name', '')).startswith(f'{CLAIM_PREFIX}-'):
      ap.error(f"{sf} holds an open claim {o.get('name')!r} of another job; use a new OUT_DIR")
  pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
  global _LOCK   # pylint: disable=global-statement
  _LOCK = open(pathlib.Path(a.out) / DRIVER_LOCK, 'w')
  try:
    fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    ap.error(f'another driver holds {pathlib.Path(a.out) / DRIVER_LOCK}')
  E.update(label=a.label, prefix=a.prefix, max_score_tokens=a.max_score_tokens, deadline_s=int(a.deadline_h * 3600))
  rd.drive = drive
  rd.KILL = SCORE_KILL       # rl_driver.main's recovery and cleanup kill, on every worker (rl_driver.kill_remote)
  rd.time = ed.UniqueNames()  # claim names unique to the second plus random hex, as eval_driver's
  rd.CLAIM_PREFIX = CLAIM_PREFIX
  # rl_driver.main needs --run/--num-batches/--data: a fixed run name, 0 and the protocol file (only checked to exist)
  proto = pd.HERE.parents[1] / 'label-budget' / 'eval' / 'protocol.json'
  sys.argv = [sys.argv[0], a.stage, a.out, '--run', 'score', '--num-batches', '0', '--data', str(proto),
              '--region', a.region, '--accs', ACC, '--cap', str(a.cap), '--max-wait-h', str(a.max_wait_h)] \
      + (['--jobman-experiment', a.jobman_experiment] if a.jobman_experiment else [])
  return rd.main()


if __name__ == '__main__':
  sys.exit(main())
