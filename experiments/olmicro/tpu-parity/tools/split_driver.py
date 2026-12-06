#!/usr/bin/env python3
"""Controller-side driver for one region's part of a cross-region split OLMicro eval (label-budget/eval/split_eval.py;
user 2026-12-04: 'fully use the v6e-8 in us-east and europe-west to finish the eval faster', 'Yes, merge results').

eval_driver.py's claim / stage / setup / cap / kill / release machinery (rl_driver.main underneath) with:
  - the launch `remote.sh evalsplit LABEL CKPT OUT DEADLINE ORDER SKIP` and its own host files (logs/evalsplit.*);
  - a kill that stops the evalsplit session (logs/evalsplit.sid) instead of the eval one;
  - every poll, one ssh round trip that writes the peer region's committed shards (PEER_OUT/done.json) into the host's
    skip file and reads this host's committed shards back into OUT/done.json (a union, never shrinking);
  - on SPLIT_DONE, the SPLIT_COUNTS line is checked and saved as OUT/counts.json;
  - one chip-hour ledger for both regions: the cap is the TOTAL, and this driver counts the peer's closed spend plus
    its open claim (with a stop-and-release reserve) as used, while its own state.json still records only its own;
  - before each claim attempt: when OUT/counts.json and PEER_OUT/counts.json together cover every shard, exit 0
    without claiming (nothing left to do here).
On exit 0 it runs merge_counts.py over both OUTs when they cover every shard (MERGE_OUT/result.json + result.txt).

  split_driver.py STAGE_DIR OUT --peer-out PEER_OUT --order 7,6,5,4,3,2,1,0 --merge-out DIR
                  --label LABEL --ckpt ITEMS --eval-out PREFIX --region R [--accs v6e-8] [--cap TOTAL] [--max-wait-h H]
"""
import argparse
import base64
import gzip
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
import time

import eval_driver as ed
import probe_driver as pd
import rl_driver as rd

SHARDS = 8
PEER_RESERVE_S = 2400  # what the peer's open claim may still spend: kill + up to RELEASE_TRIES release retries
SPLIT_KILL = (ed.EVAL_KILL.replace('logs/eval.sid', 'logs/evalsplit.sid').replace('logs/eval.lock', 'logs/evalsplit.lock')
              .replace('[o]lmicro_eval[.]py', '[s]plit_eval[.]py'))
assert (SPLIT_KILL != ed.EVAL_KILL and 'evalsplit.sid' in SPLIT_KILL and '[s]plit_eval' in SPLIT_KILL
        and 'logs/eval.sid' not in SPLIT_KILL and 'logs/eval.lock' not in SPLIT_KILL and '[o]lmicro_eval' not in SPLIT_KILL)
assert 'evalsplit.lock' in SPLIT_KILL or 'eval.lock' not in ed.EVAL_KILL
S = {}   # peer_out / order / merge_out


def read_json(p):
  try:
    return json.loads(pathlib.Path(p).read_text())
  except FileNotFoundError:
    return None


def shard_list(text):
  text = text.strip()
  if not re.fullmatch(r'([0-9]+(,[0-9]+)*)?', text):
    raise ValueError(f'bad shard list {text!r}')
  out = sorted({int(x) for x in text.split(',') if x})
  if any(s >= SHARDS for s in out):
    raise ValueError(f'bad shard list {text!r}')
  return out


def done_set(out_dir):
  d = read_json(pathlib.Path(out_dir) / 'done.json')
  return set(d['shards']) if d else set()


def counts_set(out_dir):
  c = read_json(pathlib.Path(out_dir) / 'counts.json')
  return {int(s) for s in c['shards']} if c else set()


def save_done(shards):
  have = done_set(pd.OUT)
  tmp = pd.OUT / 'done.json.tmp'
  tmp.write_text(json.dumps(dict(shards=sorted(have | set(shards)), t=time.time())))
  tmp.rename(pd.OUT / 'done.json')


BaseState = pd.State   # captured before main() replaces pd.State, so SharedState never calls itself


class SharedState(BaseState):
  """used() = own spend + the peer's (closed + open claim + reserve); close() records only the own spend.
  Not covered (accepted): a claim the peer's Jobman call made but its driver never recorded (SIGTERM or an ambiguous
  claim outcome between the two) is invisible here; such a driver exits 3/6 and the continuation scripts stop."""

  def used(self, now=None):
    return BaseState.used(self, now) + self.peer(now)

  def peer(self, now=None):
    s = read_json(pathlib.Path(S['peer_out']) / 'state.json')
    if s is None:
      return 0.0
    o = s.get('open')
    t = now or time.time()
    return float(s['chip_hours']) + (o['chips'] * (t - o['t0'] + PEER_RESERVE_S) / 3600 if o else 0.0)

  def close(self):
    self.s.update(chip_hours=BaseState.used(self), open=None)
    self.save()


ORIG_CLAIM = pd.claim_one


def claim_one(name, region, accs):
  have = counts_set(pd.OUT) | counts_set(S['peer_out'])
  if have == set(range(SHARDS)):
    pd.log(f'counts here and in the peer cover all {SHARDS} shards: nothing to claim')
    raise SystemExit(0)
  return ORIG_CLAIM(name, region, accs)


def exchange(cj):
  """Peer's committed shards -> host skip file; host's committed shards -> OUT/done.json. Errors only skip this poll."""
  peer = sorted(done_set(S['peer_out']))
  skip = ','.join(map(str, peer)) or '-'
  rc, out, _ = pd.remote('sh', cj, f"cd ~/olmicro-parity/logs && echo {skip} > split-skip.txt.tmp && mv split-skip.txt.tmp "
                                   f"split-skip.txt && echo \"SPLITDONE:$(cat split-done.txt 2>/dev/null)\"", timeout=120)
  line = next((l for l in out.splitlines() if l.startswith('SPLITDONE:')), None)
  if rc != 0 or line is None:
    return
  try:
    save_done(shard_list(line.split(':', 1)[1]))
  except ValueError as e:
    pd.log(f'bad done list from host: {e}')


def fetch_counts(cj):
  """SPLIT_DONE and SPLIT_COUNTS from the host log (remote.sh sh returns one line, so one call each), checked (label,
  prefix, sha, shard set) and saved. True when saved."""
  _, done, _ = pd.remote('sh', cj, "grep -aE '^SPLIT_DONE ' ~/olmicro-parity/logs/evalsplit.log | tail -1", timeout=180)
  rc, cnt, _ = pd.remote('sh', cj, "grep -aE '^SPLIT_COUNTS ' ~/olmicro-parity/logs/evalsplit.log | tail -1", timeout=180)
  done, cnt = done.strip(), cnt.strip()
  m = re.fullmatch(r'SPLIT_DONE label=(\S+) shards=\[([0-9, ]*)\] sha=([0-9a-f]{16})', done)
  if rc != 0 or not m or not cnt.startswith('SPLIT_COUNTS ') or m.group(1) != ed.E['label']:
    pd.log(f'no valid SPLIT_DONE/SPLIT_COUNTS: {done[:200]}')
    return False
  try:
    blob = gzip.decompress(base64.b64decode(cnt.split(' ', 1)[1].strip(), validate=True))
    c = json.loads(blob)
    shards = sorted(int(s) for s in c['shards'])
  except (ValueError, OSError, KeyError, TypeError) as e:
    pd.log(f'SPLIT_COUNTS unreadable: {e!r}')
    return False
  if (hashlib.sha256(blob).hexdigest()[:16] != m.group(3) or c.get('label') != ed.E['label']
      or c.get('prefix') != ed.E['out'] or shards != shard_list(m.group(2).replace(' ', ''))):
    pd.log('SPLIT_COUNTS does not match its SPLIT_DONE line, label or prefix')
    return False
  tmp = pd.OUT / 'counts.json.tmp'
  tmp.write_bytes(blob)
  tmp.rename(pd.OUT / 'counts.json')
  save_done(shards)
  (pd.OUT / 'result.txt').write_text(done + '\n')
  return True


def drive(stage, st, cap, claim, name, a, t_claim):
  """eval_driver.drive with the evalsplit launch, the skip/done exchange and the SPLIT_ markers."""
  ed.LAST_KILL.update(ok=True, claim_json=str(pd.AN / f'claim-{name}.json'))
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
  ed.LAST_KILL.update(ok=False)
  rc, out, _ = rd.remote('pipe', cj, 'setup-base', 'setup-vllm', timeout=300)
  if 'started pipeline' not in out:
    pd.log(f'{name} setup launch failed: {out[-200:]}')
    return gone_or('fail')
  phase, unknown = 'pipeline', 0
  while True:
    time.sleep(pd.POLL_S)
    # poll: describe 120 + exchange 120 + status 180, then a launch (900) or the counts fetch (3 x 2 x 180 + 60)
    if left(pd.POLL_S + 120 + 120 + 180 + (launch_s if phase == 'pipeline' else 1140)) <= 0:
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
    if phase == 'evalsplit':
      exchange(cj)
    rc, line, _ = rd.remote('status', cj, phase, timeout=180)
    lines = [l.strip() for l in line.replace('\r', '\n').splitlines() if l.strip()]
    line = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
    if line.startswith('DONE'):
      if phase == 'pipeline':
        pd.log(f'{name} setup done')
        ed.LAST_KILL.update(ok=False)
        room = left(launch_s)   # --cap inf (no limit): eval_driver's 30-day deadline instead of int(inf)
        deadline_s = ed.NO_CAP_DEADLINE_S if math.isinf(room) else max(600, int(room * 3600 / chips))
        skip = ','.join(map(str, sorted(done_set(S['peer_out'])))) or '-'
        rc, out, _ = rd.remote(S['op'], cj, ed.E['label'], ed.E['ckpt'], ed.E['out'], str(deadline_s), S['order'],
                               skip, timeout=launch_s)
        pd.log(f"{name} {S['op']} launch (skip {skip}): {out[-160:]}")
        if f"started {S['op']} " in out:
          phase = 'evalsplit'
          continue
        return gone_or('fail')
      ok = False
      for _ in range(3):
        if fetch_counts(cj):
          ok = True
          break
        time.sleep(30)
      pd.log(f"{name} evalsplit DONE: counts {'saved' if ok else 'NOT saved'}; shards here {sorted(counts_set(pd.OUT))}")
      if ok:
        ed.LAST_KILL.update(ok=True)
        return 'done'
      return gone_or('fail')
    if line.startswith('FAIL') or line.startswith('NOT_STAGED'):
      pd.log(f'{name} {phase}: {line[:300]}')
      if phase == 'evalsplit':
        exchange(cj)   # keep whatever was committed before the failure
        _, res, _ = pd.remote('sh', cj, "grep -aE '^(SPLIT_FAIL|SPLIT |GEN |PREFIX )|Error' ~/olmicro-parity/logs/evalsplit.log "
                                        "~/olmicro-parity/work/eval/logs/evalsplit-gen.log 2>/dev/null | tail -4 | tr '\\n' ' ' "
                                        "| head -c 1600", timeout=180)
        (pd.OUT / 'result.txt').write_text(res + '\n')
      return gone_or('fail')


def merge():
  if counts_set(pd.OUT) | counts_set(S['peer_out']) != set(range(SHARDS)):
    pd.log('counts do not cover every shard yet: no merge')
    return 0
  a, b = sorted([str(pd.OUT.resolve()), S['peer_out']])   # one fixed precedence whichever driver merges
  ev = pd.HERE.parents[1] / 'label-budget' / 'eval'
  extra = ['--protocol', str(ev / 'protocol-qwen25-7b-instruct.json')] if S.get('op') == 'hfsplit' else []
  r = subprocess.run([sys.executable, str(ev / 'merge_counts.py'), a, b, S['merge_out'], *extra],
                     capture_output=True, text=True, timeout=600, check=False)
  pd.log(f'merge rc {r.returncode}: {(r.stdout or r.stderr).strip()[-600:]}')
  return r.returncode


def main():
  ap = argparse.ArgumentParser(add_help=False)
  ap.add_argument('--peer-out', required=True)
  ap.add_argument('--order', required=True)
  ap.add_argument('--merge-out', required=True)
  # hfsplit: a Hugging Face chat model (remote.sh hfsplit, label-budget/eval/hf_split_eval.py), --ckpt hf:REPO@REVISION
  ap.add_argument('--op', default='evalsplit', choices=['evalsplit', 'hfsplit'])
  sa, rest = ap.parse_known_args()
  ed.HF_CKPT_OK = sa.op == 'hfsplit'
  order = shard_list(sa.order) if re.fullmatch(r'[0-9]+(,[0-9]+)*', sa.order) else []
  if sorted(int(x) for x in sa.order.split(',') if x.isdigit()) != list(range(SHARDS)) or len(order) != SHARDS:
    ap.error(f'--order must list each of the {SHARDS} shards once')
  S.update(peer_out=str(pathlib.Path(sa.peer_out).resolve()), order=sa.order, merge_out=str(pathlib.Path(sa.merge_out).resolve()),
           op=sa.op)
  if len(rest) < 2 or pathlib.Path(rest[1]).resolve() == pathlib.Path(S['peer_out']):
    ap.error('OUT and --peer-out must differ')
  ed.drive = drive
  ed.EVAL_KILL = SPLIT_KILL
  pd.State = SharedState
  pd.claim_one = claim_one
  sys.argv = [sys.argv[0]] + rest
  rc = ed.main()
  try:
    m = merge()   # local only: also after a cap stop (4) when the counts already cover every shard
  except Exception as e:  # pylint: disable=broad-except
    m = 1                            # never hides the driver's own exit code (3/6 must reach the supervisor)
    try:
      pd.log(f'merge failed: {e!r}')
    except Exception:  # pylint: disable=broad-except
      pass
  return rc if rc != 0 else m


if __name__ == '__main__':
  try:
    code = main()
  except SystemExit as e:   # claim_one's 'nothing to claim' exit: merge too
    if e.code == 0 and S and pd.OUT is not None:
      code = merge()
    else:
      raise
  sys.exit(code)
