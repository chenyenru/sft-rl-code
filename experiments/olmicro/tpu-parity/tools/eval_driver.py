#!/usr/bin/env python3
"""Controller-side driver for one OLMicro checkpoint eval (label-budget/eval/olmicro_eval.py) on one single-host slice
(v6e-8 or v5p-8): rl_driver.py's claim / stage / setup / cap / release machinery with the RL launch replaced by
`remote.sh eval` and the kill replaced by one that stops the eval's whole session, so the same chip-hour cap, reserve
and cleanup rules apply.

  eval_driver.py STAGE_DIR OUT_DIR --label LABEL --ckpt ITEMS --eval-out PREFIX [--region us-east5]
                 [--accs v6e-8,v5p-8] [--cap 24] [--max-wait-h 24]
ITEMS and PREFIX must be in the region's bucket (checked here before any claim, and again by remote.sh eval). The eval
resumes from the shards already under PREFIX, so a preempted slice costs only its unfinished shards. The result line is
written to OUT_DIR/result.txt (EVAL_DONE label=... or the failure tail).
"""
import argparse
import json
import secrets
import math
import pathlib
import re
import sys
import time

import probe_driver as pd
import rl_driver as rd

# the eval runs in its own session, whose id remote.sh eval saves in logs/eval.sid. The kill: TERM then KILL that
# session; KILL any 'olmicro_eval.py all' process (the eval, and the launch shell, whose command line names it;
# split_driver's SPLIT_KILL swaps in 'split_eval.py all'); read the id again and KILL that session too (both are checked), since a launch may
# have written it meanwhile and left children, e.g. fetch, that match no pattern; then the setup steps. KILLED only when
# nothing of the session or the patterns is left and logs/eval.lock, if it exists, can be taken: the launch shell takes
# it before the detached child writes its id, and the eval holds it to the end; a failed probe counts as held. An eval
# with no saved id is not confirmed stopped by pattern alone (a pattern kill with neither id read reports STILL_RUNNING,
# and the next attempt confirms), so recovery leaves the claim open. (Codex
# c20261203-235729, c20261204-000133, c20261204-000424)
EVAL_KILL = (
    "s=$(cat ~/olmicro-parity/logs/eval.sid 2>/dev/null | tr -dc 0-9); "
    "if [ -n \"$s\" ]; then pkill -TERM -s \"$s\"; sleep 5; pkill -KILL -s \"$s\"; fi; "
    "pkill -KILL -f '[o]lmicro_eval[.]py all'; k=$?; sleep 1; "
    "t=$(cat ~/olmicro-parity/logs/eval.sid 2>/dev/null | tr -dc 0-9); if [ -n \"$t\" ]; then pkill -KILL -s \"$t\"; fi; "
    "pkill -f '[p]ipeline.sh'; pkill -f '[h]ost_setup.sh'; pkill -f '[s]napshot_download|[u]v pip install'; sleep 2; "
    "if { [ -n \"$s\" ] && pgrep -s \"$s\" > /dev/null; } || { [ -n \"$t\" ] && pgrep -s \"$t\" > /dev/null; } || "
    "{ [ $k -eq 0 ] && [ -z \"$s$t\" ]; } || "
    "{ [ -e ~/olmicro-parity/logs/eval.lock ] && ! flock -n ~/olmicro-parity/logs/eval.lock true; } || "
    "pgrep -f '[o]lmicro_eval[.]py|[p]ipeline.sh|[h]ost_setup.sh|[s]napshot_download|[u]v pip install' > /dev/null; "
    "then echo STILL_RUNNING; else echo KILLED; fi")
RL_KILL = rd.KILL   # rl_driver's own kill, read at import before main() swaps in EVAL_KILL: for records without a workload
# the single-host eval family's kills as this file defines them (split_driver.py swaps its own in at run time, built by
# the same replacements): what a record without a workload may be running
_BASE_EVAL_KILL = EVAL_KILL
_SPLIT_KILL = (EVAL_KILL.replace('logs/eval.sid', 'logs/evalsplit.sid').replace('logs/eval.lock', 'logs/evalsplit.lock')
               .replace('[o]lmicro_eval[.]py', '[s]plit_eval[.]py'))
LEGACY_KILLS = (_BASE_EVAL_KILL, _SPLIT_KILL, RL_KILL)
E = {}   # label / ckpt / out, read by drive()
# split_driver.py --op hfsplit sets this: --ckpt may then be hf:REPO@REVISION (a Hugging Face model the host downloads)
# instead of a checkpoint in the region's bucket. Off for every eval_driver.py run of its own.
HF_CKPT_OK = False
LAST_KILL = {'ok': True}


def kill_remote(claim_json, hosts, cmd):
  """rl_driver.kill_remote for one host, confirmed only by ssh exit 0 and a last line of exactly KILLED; remembered so
  release() can refuse to release after an unconfirmed kill."""
  rc, out, _ = pd.remote('sh', claim_json, cmd, timeout=150)
  ok = hosts == 1 and rc == 0 and out.strip().splitlines()[-1:] == ['KILLED']
  LAST_KILL.update(ok=ok, claim_json=str(claim_json))
  return ok, out


class UniqueNames:
  """rl_driver's time module with strftime suffixed by random hex: its claim names are timestamps to the second, and an
  eval and an RL driver claiming in the same second would share one receipt file."""
  def __getattr__(self, n):
    return getattr(time, n)

  @staticmethod
  def strftime(fmt, t=None):
    return time.strftime(fmt, time.gmtime() if t is None else t) + '-e' + secrets.token_hex(3)


ORIG_RELEASE = pd.release


def release(name, t0):
  """pd.release, refused while the last kill on this claim was unconfirmed and its TPU still exists: the eval may still be
  running there, so the claim stays open (rl_driver then exits 6) for a person to check."""
  # only a kill on this very claim counts: an earlier attempt's unconfirmed kill must not hold up this one's release
  # (Codex c20261213-212711)
  if not LAST_KILL['ok'] and LAST_KILL.get('claim_json', str(pd.AN / f'claim-{name}.json')) == str(pd.AN / f'claim-{name}.json'):
    cj = pathlib.Path(LAST_KILL.get('claim_json', pd.AN / f'claim-{name}.json'))
    try:
      gone = pd.tpu_state(json.loads(cj.read_text())) in pd.GONE_STATES
    except Exception:  # pylint: disable=broad-except
      gone = False
    if not gone:
      pd.log(f'STOP: {name} not released: its eval was not confirmed stopped and the TPU is still there')
      return False
  return ORIG_RELEASE(name, t0)


NO_CAP_DEADLINE_S = 30 * 86400


def drive(stage, st, cap, claim, name, a, t_claim):
  """rl_driver.drive for one host, with the eval launch and EVAL_ markers."""
  LAST_KILL.update(ok=True, claim_json=str(pd.AN / f'claim-{name}.json'))   # a new claim: no kill yet
  chips = pd.CHIPS[claim['accelerator']]
  if rd.HOSTS[claim['accelerator']] != 1:
    pd.log(f"{name} eval runs on one host, not {claim['accelerator']}")
    return 'fail'
  stage_s, launch_s = 1200, 900
  cj = pd.AN / f'claim-{name}.json'

  def left(step_s):
    return cap - st.used() - chips * (step_s + rd.release_reserve(t_claim, 120)) / 3600

  def gone_or(result):
    return 'lost' if pd.tpu_state(claim) in pd.GONE_STATES else result

  if left(stage_s + 300) <= 0:
    return 'cap'
  rc, out, _ = rd.remote('stage', cj, str(stage), timeout=stage_s)
  last = out.splitlines()[-1].split() if out else []
  if rc != 0 or len(last) != 3 or last[0] != 'STAGED' or len(last[2]) != 12:
    pd.log(f'{name} stage failed: {out[-200:]}')
    return gone_or('fail')
  if left(300) <= 0:
    return 'cap'
  LAST_KILL.update(ok=False)   # the detached setup may run from here: release needs a confirmed kill or a gone TPU
  rc, out, _ = rd.remote('pipe', cj, 'setup-base', 'setup-vllm', timeout=300)
  if 'started pipeline' not in out:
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
    rc, line, _ = rd.remote('status', cj, phase, timeout=180)
    lines = [l.strip() for l in line.replace('\r', '\n').splitlines() if l.strip()]
    line = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
    if line.startswith('DONE'):
      if phase == 'pipeline':
        pd.log(f'{name} setup done')
        LAST_KILL.update(ok=False)   # from here the eval may be running: only a confirmed kill or a gone TPU frees the claim
        # the VM-side deadline: what the cap still allows on this slice, less the reserve for the stop and release;
        # uncapped (--cap inf, user 2026-12-05 'a job should only stop when it's done'): 30 days, i.e. none in practice
        room = left(launch_s)
        deadline_s = NO_CAP_DEADLINE_S if math.isinf(room) else max(600, int(room * 3600 / chips))
        rc, out, _ = rd.remote('eval', cj, E['label'], E['ckpt'], E['out'], str(deadline_s), timeout=launch_s)
        pd.log(f'{name} eval launch: {out[-160:]}')
        if 'started eval' in out:
          phase = 'eval'
          continue
        return gone_or('fail')
      res = ''
      for _ in range(3):
        rc, res, _ = pd.remote('sh', cj, "grep -E '^EVAL_(DONE|FAIL)' ~/olmicro-parity/logs/eval.log | tail -1 | head -c 900",
                               timeout=180)
        if res.startswith('EVAL_'):
          break
        time.sleep(30)
      (pd.OUT / 'result.txt').write_text(res + '\n')
      pd.log(f'{name} eval DONE: {res[:400]}')
      if res.startswith(f"EVAL_DONE label={E['label']} "):
        LAST_KILL.update(ok=True)   # finished: nothing left running
        return 'done'
      return gone_or('fail')
    if line.startswith('FAIL') or line.startswith('NOT_STAGED'):
      pd.log(f'{name} {phase}: {line[:300]}')
      if phase == 'eval':
        _, res, _ = pd.remote('sh', cj, "grep -aE '^(EVAL_|GEN |PREFIX )|Error' ~/olmicro-parity/logs/eval.log | tail -4 "
                                        "| tr '\\n' ' ' | head -c 1600", timeout=180)
        (pd.OUT / 'result.txt').write_text(res + '\n')
      return gone_or('fail')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('stage')
  ap.add_argument('out')
  ap.add_argument('--label', required=True)
  ap.add_argument('--ckpt', required=True)
  ap.add_argument('--eval-out', required=True)
  ap.add_argument('--region', default='us-east5', choices=sorted(rd.BUCKETS))
  ap.add_argument('--accs', default='v6e-8,v5p-8')
  ap.add_argument('--cap', type=float, default=24.0)
  ap.add_argument('--max-wait-h', type=float, default=24.0)
  a = ap.parse_args()
  # inf (only +inf) means no limit: user 2026-12-05 'i don't want any cap, a job should only stop when it's done'
  if not (a.cap > 0 and a.max_wait_h > 0 and not math.isnan(a.cap) and not math.isnan(a.max_wait_h)):
    ap.error('--cap and --max-wait-h must be positive (inf for no limit)')
  if not re.fullmatch(r'[A-Za-z0-9._-]+', a.label):
    ap.error(f'bad label {a.label}')
  accs = a.accs.split(',')
  if any(rd.HOSTS.get(x) != 1 or x not in rd.RL_ACCS for x in accs):
    ap.error(f'eval runs on single-host v6e-8 / v5p-8 only, got --accs {a.accs}')
  bucket = rd.BUCKETS[a.region]
  hf = HF_CKPT_OK and re.fullmatch(r'hf:[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@[0-9a-f]{40}', a.ckpt)
  for u in ((a.eval_out,) if hf else (a.ckpt, a.eval_out)):
    if not (u.startswith(f'gs://{bucket}/') and re.fullmatch(r'[A-Za-z0-9_:/.=-]+', u)):
      ap.error(f'{u} is not in gs://{bucket} (region {a.region})')
  E.update(label=a.label, ckpt=a.ckpt, out=a.eval_out.rstrip('/'))
  rd.drive = drive
  rd.KILL = EVAL_KILL
  rd.time = UniqueNames()
  rd.kill_remote = kill_remote
  pd.release = release
  # rl_driver.main's restart recovery kills RL processes on an open single-host claim and releases it: stop the eval's
  # session first, and leave the claim open unless that is confirmed or the TPU is gone
  pd.OUT = pathlib.Path(a.out)
  pd.OUT.mkdir(parents=True, exist_ok=True)
  if not pd.lock_out_dir(pd.OUT):   # before its own recovery below; rl_driver.main takes the same lock again
    pd.log(f'STOP another driver holds {pd.OUT / "claims.lock"}')
    return 2
  st = pd.State(pd.OUT / 'state.json')
  # a claim Jobman made that no record names (a driver killed mid-claim) becomes the open record handled below
  if not pd.reconcile_claim_attempt(st, lambda acc: pd.CHIPS.get(acc, 8)):
    return 6
  if st.s.get('open'):
    o = st.s['open']
    cj = pd.AN / f"claim-{o['name']}.json"
    if not cj.exists():
      pd.log(f"STOP: open claim {o['name']} has no receipt, so its eval cannot be checked; claim left open")
      return 6
    # the open claim's work must be the kind EVAL_KILL stops (split_driver swaps in its own): an RL OUT_DIR given here
    # by mistake must not get an eval kill that answers KILLED while rl_host.sh trains (Codex c20261213-202836)
    mine = rd.workload_of(EVAL_KILL)
    if o.get('workload', mine) != mine:
      pd.log(f"STOP: open claim {o['name']} runs {o['workload']} work, which this driver's kill ({mine}) does not "
             'stop; nothing sent, claim left open. Recover it with the driver that started it')
      return 6
    if o.get('stopped'):   # nothing runs on it (an adopted claim attempt): rl_driver.main asks Jobman and releases
      pass
    else:
      try:
        acc = json.loads(cj.read_text()).get('accelerator')
      except Exception:  # pylint: disable=broad-except
        acc = None
      if not pd.open_claim_ours(o):   # Jobman first: the kill goes to a slice that may no longer be this run's
        return 6
      if rd.HOSTS.get(acc) != 1:   # an eval runs on one host: a slice of several is not an eval's (wrong OUT_DIR)
        pd.log(f"STOP: open claim {o['name']} is on {acc!r}, not a single-host slice, so it is no eval of this driver; "
               'nothing sent, claim left open')
        return 6
      # a record without a workload must be the eval family's by its claim name (not a parity probe's, an RL run's or
      # a wrapper's, whose work none of the kills below stops; Codex c20261213-213236, -213559)
      if 'workload' not in o and not rd.legacy_claim_ok(o['name'], rd.CLAIM_PREFIX, True):
        pd.log(f"STOP: open claim {o['name']} predates workload tags and its name is not an eval's; nothing sent, claim "
               'left open. Recover it with the driver that started it')
        return 6
      # a record from before 2026-12-14 does not say whose work it is: every single-host workload's kill, each confirmed
      # (the eval, split_driver's and the RL kill; Codex c20261213-212711: a split eval survived the other two)
      kills = [EVAL_KILL] if 'workload' in o else list(dict.fromkeys([EVAL_KILL, *LEGACY_KILLS]))
      ok, out = True, ''
      for k in kills:
        ok, out = kill_remote(cj, 1, k)
        if not ok:
          break
      if not ok:
        try:
          gone = pd.tpu_state(json.loads(cj.read_text())) in pd.GONE_STATES
        except Exception:  # pylint: disable=broad-except
          gone = False
        if not gone:
          pd.log(f"STOP: eval on {st.s['open']['name']} not confirmed stopped ({out[-120:]}); claim left open")
          return 6
      # confirmed stopped (or the TPU gone): rl_driver.main's recovery releases without sending another kill, which a
      # transient ssh failure could leave unconfirmed and strand the claim (Codex c20261213-210347)
      o['stopped'] = True
      st.save()
      LAST_KILL.update(ok=True)   # nothing runs: the release must not ask about the TPU again (Codex c20261213-211251)
  # rl_driver.main needs --run/--num-batches/--data: the label, 0 and the protocol file (only checked to exist)
  proto = pd.HERE.parents[1] / 'label-budget' / 'eval' / 'protocol.json'
  sys.argv = [sys.argv[0], a.stage, a.out, '--run', a.label, '--num-batches', '0', '--data', str(proto),
              '--region', a.region, '--accs', a.accs, '--cap', str(a.cap), '--max-wait-h', str(a.max_wait_h)]
  return rd.main()


if __name__ == '__main__':
  sys.exit(main())
