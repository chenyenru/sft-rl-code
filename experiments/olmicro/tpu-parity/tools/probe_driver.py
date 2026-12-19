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

A restarted driver that finds an open claim in state.json asks Jobman first (claim_slot.py status). Only a claim Jobman
still lists as this run's is recovered (its work stopped, then released). Otherwise the driver exits 6 and sends
nothing: the slice may be another experiment's by now. After a check by hand, for this driver and every driver built on
it (rl_driver.py and its wrappers):
  probe_driver.py --clear-closed-claim NAME OUT_DIR    close the local record of a claim Jobman no longer lists as open
"""
import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import secrets
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
AN = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis'
CHIPS = {'v6e-8': 8, 'v5p-8': 4}
POLL_S, NO_SLOT_SLEEP_S = 60, 300   # claim retry every 5 min when no slot is free (user 2026-12-06 "yes, change it to 5 min")
RELEASE_TRIES = 10
# a driver whose kill is fenced (qwen3.5-0.8b stage0/driver.py fenced_kill: a late launch refuses to start once the
# fence exists) releases at once (claim_slot.py release --fenced) instead of waiting out Jobman's 10-minute launch hold.
# Every release() call comes after nothing started, the work finished, the TPU is gone, or a confirmed kill.
RELEASE_FENCED = os.environ.get('OLMICRO_RELEASE_FENCED') == '1'
RELEASE_S = 610 + RELEASE_TRIES * (120 + 40) + 3 * 120 + 120   # age wait, release tries, kill tries, slack
KILL = ("pkill -f '[s]tep0_probe.py'; pkill -f '[p]ipeline.sh'; pkill -f '[h]ost_setup.sh'; "
        "pkill -f '[u]v pip install'; sleep 2; pgrep -f '[s]tep0_probe.py|[p]ipeline.sh|[h]ost_setup.sh|[u]v pip install' > /dev/null "
        "; r=$?; if [ $r -eq 1 ]; then echo KILLED; else echo STILL_RUNNING; fi")   # a pgrep error (2, 3) is no KILLED
PROBE_WORKLOAD = 'probe'   # the open record's workload: which kill stops its work (rl_driver.workload_of for the others)
GONE_STATES = {'GONE', 'PREEMPTED', 'TERMINATED', 'DELETING', 'STOPPED', 'STOPPING'}
LIVE_STATES = {'READY'}
OUT = None
# The Jobman experiment this process's claims are filed under. None: claim_slot.py's default, the E4B supervisor's
# experiment, which every driver here used before 2026-12-06 and the E4B and OLMicro drivers still use. A driver of
# another experiment names its own, which must be ACTIVE in Jobman: rl_driver.py --jobman-experiment sets this at every
# main() (to None without the flag).
CLAIM_EXPERIMENT = None
STATUS_S = 300   # one claim_slot.py status call (the supervisor's own Jobman call gives up after 180 s)


class ClaimConfigError(RuntimeError):
  """claim_slot.py refused before it claimed anything (its exit 4): no claim exists and none will until this is fixed."""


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

  def open(self, name, chips, t0, fp=None, **extra):
    """fp: the claim's fingerprint (claim_fp), saved with the record in the same write. extra: more fields of the record
    (workload: which driver's kill stops this claim's work). The write also ends a recorded claim attempt (begin_claim)."""
    self.s.pop('claiming', None)
    self.s.update(open=dict(name=name, chips=chips, t0=t0, **({'fp': fp} if fp else {}), **extra),
                  claims=self.s['claims'] + 1)
    self.save()

  def close(self):
    self.s.update(chip_hours=self.used(), open=None)
    self.save()


def kill_confirmed(rc, out):
  """A kill is confirmed only by ssh exit 0 and a last line of exactly KILLED (Codex c20261213-210347: 'NOT_KILLED' or
  an ssh failure that printed KILLED earlier must not count)."""
  lines = [l.strip() for l in (out or '').splitlines() if l.strip()]
  return rc == 0 and bool(lines) and lines[-1] == 'KILLED'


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
  wait = 0 if RELEASE_FENCED else t_claim + 610 - time.time()
  if wait > 0:
    time.sleep(wait)
  out = err = ''
  for _ in range(RELEASE_TRIES):
    rc, out, err = run([sys.executable, str(AN / 'claim_slot.py'), 'release', name] + (['--fenced'] if RELEASE_FENCED else []),
                       120)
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


def unique_name(base):
  """A claim name no other process produces: claim_slot.py names the receipt file after the claim, so two drivers that
  claimed under one name (the same prefix in the same UTC second) would share one receipt and act on each other's slice."""
  return f'{base}-{os.getpid()}-{secrets.token_hex(3)}'


def _own_receipt(f, nonce):
  """The receipt on disk when this call created it (it carries the call's nonce), else None."""
  try:
    d = json.loads(f.read_text())
  except (OSError, ValueError):
    return None
  return d if isinstance(d, dict) and d.get('nonce') == nonce else None


def _claim_reply(out, nonce):
  """claim_slot.py claim2's answer to this call: the JSON line that carries the call's nonce, else None."""
  for line in reversed(out.splitlines()):
    try:
      d = json.loads(line)
    except ValueError:
      continue
    if isinstance(d, dict) and d.get('reply') == 'claim2' and d.get('nonce') == nonce:
      return d
  return None


def claim_one(name, region, accs):
  """claim dict, None when no slot is free, or raises: ClaimConfigError when the helper refused before claiming anything,
  RuntimeError on an unknown outcome. claim_slot.py claim2: a receipt is taken for this claim's only when it carries the
  nonce of this call, never because a file of that name exists (a peer with the same name, or the helper refusing,
  must not hand this driver someone else's slice). A helper from before 2026-12-06 does not answer claim2 and claims
  nothing: that is an unknown outcome here, and the driver stops."""
  f = AN / f'claim-{name}.json'
  if f.exists():   # another claim's receipt: never taken for this one
    raise ClaimConfigError(f'a receipt named {f.name} already exists; nothing claimed')
  nonce = secrets.token_hex(8)
  cmd = [sys.executable, str(AN / 'claim_slot.py'), 'claim2', nonce, region, name, accs]
  if CLAIM_EXPERIMENT:
    cmd += ['--experiment', CLAIM_EXPERIMENT]
  _note_nonce(name, nonce)   # in the attempt record before the helper can claim anything
  rc, out, err = run(cmd, 600)
  if rc == 4:   # refused before any claim; a receipt of this name, if one exists now, is someone else's
    raise ClaimConfigError(f'claim refused, nothing claimed: {err[-300:]}')
  mine = _own_receipt(f, nonce)
  if mine is not None:   # created by this call: also when the helper timed out or failed after creating it
    return mine
  reply = _claim_reply(out, nonce) if rc == 0 else None
  if reply is not None and reply.get('claimed') is False:
    return None
  if rc == 2:   # python could not run the helper (claim2 never exits 2): nothing claimed, and waiting will not fix it
    raise ClaimConfigError(f'the claim helper could not be run (exit 2): {err[-300:]}')
  why = 'no claim2 answer: is claim_slot.py older than 2026-12-06?' if rc == 0 and reply is None else err[-300:]
  raise RuntimeError(f'claim outcome unknown (exit {rc}): {why}')


def claim_fingerprint(receipt):
  """What state.json keeps of a claim besides its name, so that a later driver can tell this claim's receipt from
  another claim's under the same name: the slot, the TPU and zone the kill would go to, and a digest of the claim
  token (never the token)."""
  return dict(resource_id=receipt['resource_id'], tpu=receipt['tpu'], zone=receipt['zone'],
              token_sha=hashlib.sha256(str(receipt['claim']['claim_token']).encode()).hexdigest()[:16])


def claim_fp(claim):
  """claim_fingerprint, or None for a claim dict without those fields (a wrapper's own, a test's): recorded by name
  only, as before."""
  try:
    return claim_fingerprint(claim)
  except (KeyError, TypeError):
    return None


# Signals held while a claim is made: Jobman can accept a claim before claim_one returns and before state.json records it,
# so a TERM there (sys.exit in the driver, which also kills the claim helper) left a claim no restart could see (Codex
# c20261213-202836). Held, a TERM or INT arrives once the outcome is recorded. HUP is not held: the drivers run under
# nohup, and a default-disposition HUP released from the mask would end the process with no cleanup at all.
HELD = (signal.SIGTERM, signal.SIGINT)
_ATTEMPT = {}   # the attempt being made: st, name and the signal mask to restore (begin_claim)


def release_signals(deliver=True):
  """Restores the signal mask begin_claim found (idempotent); a held signal is delivered here. deliver=False drops it
  instead (ignored while the mask is restored): for a driver about to exit 6 with a claim left open, whose exit code a
  TERM would otherwise turn into 143 (Codex c20261213-211251)."""
  mask = _ATTEMPT.pop('mask', None)
  if mask is None:
    return
  if deliver:
    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    return
  handlers = {s: signal.signal(s, signal.SIG_IGN) for s in HELD}
  try:
    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
  finally:
    for s, h in handlers.items():
      signal.signal(s, h)


def signals_pending():
  """A held TERM or INT with a live handler is waiting: it came while the claim was made, so the driver stops before
  any work starts. A signal whose handler is SIG_IGN (an INT inherited ignored) is dropped when the mask is restored,
  so it is no stop request (Codex c20261213-212127)."""
  live = {s for s in HELD if signal.getsignal(s) not in (signal.SIG_IGN, None)}
  return bool(live & signal.sigpending())


def work_starting(st, name):
  """Right before this run's work can first reach the slice: the open record loses its stopped mark (saved), so a later
  recovery kills that work. Idempotent."""
  o = st.s.get('open') or {}
  if o.get('name') == name and o.pop('stopped', None) is not None:
    st.save()


def no_work_on(st, name):
  """The open record for NAME is still marked stopped: nothing of this run reached the slice, so cleanup sends no kill."""
  o = st.s.get('open') or {}
  return o.get('name') == name and o.get('stopped') is True


def mark_stopped(st, name):
  """Cleanup of a claim nothing of this run reached: its open record says so (stopped), so a later recovery (after a
  failed release) releases it without a kill. Best effort: a failed save leaves the record as it was."""
  o = st.s.get('open') or {}
  if o.get('name') == name and o.get('stopped') is not True:
    o['stopped'] = True
    try:
      st.save()
    except OSError:
      pass


def begin_claim(st, name, t0, **extra):
  """Before claim_one: holds HELD and records the attempt (claim name, t0, extra) in state.json, so a driver killed
  outright (SIGKILL, a crash) leaves a record that the next start reconciles (reconcile_claim_attempt) before it claims
  again or acts on RETIRE. claim_one adds the call's nonce to the record right before it starts the claim helper. The
  attempt ends with st.open (claimed) or end_claim (nothing claimed); after an unknown outcome it stays recorded. The
  signals stay held until release_signals, also when the save fails (the mask is restored then)."""
  _ATTEMPT.clear()
  _ATTEMPT.update(mask=signal.pthread_sigmask(signal.SIG_BLOCK, HELD), st=st, name=name)
  try:
    st.s['claiming'] = dict(name=name, t0=t0, **extra)
    st.save()
  except BaseException:
    release_signals()
    raise


def end_claim(st):
  """Nothing was claimed: drop the attempt record, then let held signals in (also when the save fails)."""
  try:
    if st.s.pop('claiming', None) is not None:
      st.save()
  finally:
    release_signals()


def _note_nonce(name, nonce):
  """claim_one, right before it starts the helper: the attempt's record gets the call's nonce, which the receipt will
  carry. A record without one: the helper never ran, so nothing can have been claimed under it."""
  st = _ATTEMPT.get('st')
  if st is not None and _ATTEMPT.get('name') == name and (st.s.get('claiming') or {}).get('name') == name:
    st.s['claiming']['nonce'] = nonce
    st.save()


def _claim_helper_running(name):
  """Whether a claim_slot.py process for this claim name still runs (it outlives a driver killed with SIGKILL)."""
  key = os.fsencode(name)
  for d in pathlib.Path('/proc').iterdir():
    if not d.name.isdigit():
      continue
    try:
      args = (d / 'cmdline').read_bytes().split(b'\0')
    except OSError:
      continue
    if any(a.endswith(b'claim_slot.py') for a in args) and key in args:
      return True
  return False


def _jobman_call_running():
  """Whether any jobman_ops.py process runs: a claim helper's Jobman child outlives a killed helper and may still commit
  a claim; its command line does not name the claim, so any one counts (calls take seconds)."""
  for d in pathlib.Path('/proc').iterdir():
    if not d.name.isdigit():
      continue
    try:
      args = (d / 'cmdline').read_bytes().split(b'\0')
    except OSError:
      continue
    if any(a.endswith(b'jobman_ops.py') for a in args):
      return True
  return False


CLAIM_HELPER_WAIT_S = 900   # claim2's own steps are bounded (Jobman 180 s calls, gcloud 120 s lists)


def reconcile_claim_attempt(st, chips_of):
  """At start, before any recovery, claim or RETIRE: a claim attempt left recorded in state.json by an earlier driver
  (begin_claim). chips_of(accelerator) -> chips metered. True when the caller may go on:
  - no nonce in the record: the claim helper never started, so nothing was claimed; the record is dropped;
  - the helper of the attempt still runs: waited for (CLAIM_HELPER_WAIT_S at most, then False);
  - a receipt under the attempt's name with the attempt's nonce (claim2 creates it whole, only after Jobman claimed):
    it becomes the open record, marked stopped (no work was started on it), so the caller's recovery asks Jobman and
    releases it without sending anything to the slice.
  False after a STOP line, record kept, nothing sent: a receipt that is not the attempt's (another nonce, unreadable),
  a spare receipt (claim-NAME-dup-*.json: claimed, but the receipt could not take its name), or no receipt at all once
  the helper started: Jobman may hold a claim whose receipt was never written (the helper killed between the two, or it
  failed after the claim), and only a person can tell (Codex c20261213-210347). Unknown claim outcomes have never been
  logged here, so this stop is rare: check Jobman, then probe_driver.py --clear-claim-attempt NAME OUT_DIR."""
  c = st.s.get('claiming')
  if not c:
    return True
  name = c['name']
  if not c.get('nonce'):
    st.s.pop('claiming', None)
    st.save()
    log(f'claim attempt {name} never started its claim helper: nothing was claimed; record dropped')
    return True
  t_end = time.time() + CLAIM_HELPER_WAIT_S
  while _claim_helper_running(name):
    if time.time() > t_end:
      log(f'STOP: the claim helper of attempt {name} still runs after {CLAIM_HELPER_WAIT_S} s; attempt left recorded')
      return False
    time.sleep(15)
  f = AN / f'claim-{name}.json'
  spares = sorted(p.name for p in AN.glob(f'claim-{name}-dup-*.json'))
  rec = _own_receipt(f, c['nonce']) if f.exists() else None
  if rec is not None and not spares and claim_fp(rec) is not None:
    extra = {k: v for k, v in c.items() if k not in ('name', 't0', 'nonce')}
    st.open(name, chips_of(rec.get('accelerator')), c['t0'], fp=claim_fp(rec), stopped=True, **extra)
    log(f"claim attempt {name}: Jobman claimed {rec.get('resource_id')} ({rec.get('tpu')}) before the driver recorded "
        'it; no work was started on it; recovering it as an open claim')
    return True
  what = (', '.join(spares) if spares else f'{f.name}, which is not this attempt\'s receipt' if f.exists()
          else 'no receipt')
  log(f'STOP: claim attempt {name} left {what}, and its claim helper had started: Jobman may hold a claim this driver '
      f'cannot see (its shard name starts {name}-). Nothing sent. Check Jobman by hand (release a claim with '
      f'claim_slot.py release NAME), then: python3 {HERE / "probe_driver.py"} --clear-claim-attempt {name} {OUT}')
  return False


def clear_claim_attempt(name, out_dir):
  """After a check by hand: drops OUT_DIR/state.json's record of claim attempt NAME. Nothing is sent or released."""
  global OUT  # pylint: disable=global-statement
  OUT = pathlib.Path(out_dir)
  path = OUT / 'state.json'
  if not OUT.is_dir() or not lock_out_dir(OUT):
    print(f'not cleared: {OUT} is missing or a driver holds {OUT / "claims.lock"}', file=sys.stderr)
    return 2
  st = State(path) if path.exists() else None
  if st is None or (st.s.get('claiming') or {}).get('name') != name:
    print(f'no claim attempt named {name} in {path}', file=sys.stderr)
    return 2
  if _claim_helper_running(name) or _jobman_call_running():   # it may still claim (Codex c20261213-211251, -212127)
    print(f'not cleared: the claim helper of attempt {name}, or a Jobman call (whose caller cannot be told), still '
          'runs; check again once it has ended', file=sys.stderr)
    return 6
  st.s.pop('claiming')
  st.save()
  log(f'cleared the record of claim attempt {name} after a check by hand')
  print(f'cleared claim attempt {name}')
  return 0


_LOCKS = {}


def _ancestors():
  pids, pid = set(), os.getpid()
  while pid > 1 and pid not in pids:
    pids.add(pid)
    try:
      pid = int(pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
      break
  return pids


def other_drivers(out):
  """Pids of other processes (not this one or its parents) with OUT_DIR as a positional command-line argument (every
  driver here takes OUT_DIR so): drivers started before 2026-12-06 take no claims.lock, so the lock alone cannot see
  them. An option's value does not count (split_driver.py names its peer's OUT_DIR with --peer-out)."""
  key, mine, found = pathlib.Path(out).resolve(), _ancestors(), []
  for d in pathlib.Path('/proc').iterdir():
    if not d.name.isdigit() or int(d.name) in mine:
      continue
    try:
      args = (d / 'cmdline').read_bytes().split(b'\0')
      cwd = pathlib.Path(os.readlink(d / 'cwd'))   # a relative OUT_DIR is the other process's, not this one's
    except OSError:
      continue
    for prev, a in zip([b''] + args, args):
      if prev.startswith(b'--') and prev != b'--' and b'=' not in prev:   # an option's value (--peer-out OTHER_OUT)
        continue
      try:
        if a and not a.startswith(b'-') and (cwd / os.fsdecode(a)).resolve() == key:
          found.append(int(d.name))
          break
      except (OSError, ValueError, RuntimeError):
        continue
  return found


def lock_out_dir(out):
  """Holds OUT_DIR/claims.lock for this process's life (flock, released when the process ends), so that a second driver
  started on the same OUT_DIR (a duplicate launch, a manual rerun) cannot recover the first one's live claim and kill
  its work. Idempotent within a process (eval_driver.py takes it before rl_driver.main takes it again). False when
  another process holds it, or when another process has OUT_DIR on its command line (a driver started before the lock
  existed). Its own file: mh_eval_driver.py and mh_auto_eval.py hold driver.lock in the same folder."""
  key = str(pathlib.Path(out).resolve())
  if key in _LOCKS:
    return True
  f = open(pathlib.Path(out) / 'claims.lock', 'a')
  try:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    f.close()
    return False
  if other_drivers(out):
    f.close()
    return False
  _LOCKS[key] = f
  return True


def receipt_matches(o, cj):
  """False when the open record carries a fingerprint and the receipt on disk is not that claim (or unreadable)."""
  if not o.get('fp'):
    return True
  try:
    return claim_fingerprint(json.loads(cj.read_text())) == o['fp']
  except (OSError, ValueError, KeyError, TypeError, AttributeError):
    return False


def claim_status(name, timeout=STATUS_S):
  """('active' | 'closed' | 'foreign' | 'unknown', detail): whether Jobman still lists the claim of claim-<name>.json as
  open on its slot, under the experiment this process claims under (claim_slot.py status; it makes no claim and no
  observation). 'foreign': open, but under another experiment. 'unknown' when the receipt is unreadable or Jobman could
  not be asked."""
  cmd = [sys.executable, str(AN / 'claim_slot.py'), 'status', name]
  if CLAIM_EXPERIMENT:
    cmd += ['--experiment', CLAIM_EXPERIMENT]
  rc, out, err = run(cmd, timeout)
  try:
    d = json.loads(out.splitlines()[-1]) if rc == 0 and out else None
  except ValueError:
    d = None
  if not isinstance(d, dict) or d.get('claim') not in ('active', 'closed', 'foreign'):
    return 'unknown', f'exit {rc}: {(err or out)[-200:]}'
  if d['claim'] == 'foreign':
    return 'foreign', f"the claim on slot {d.get('resource_id')} is open under another Jobman experiment"
  others = d.get('other_claims') or []
  return d['claim'], (f"slot {d.get('resource_id')} now has an open claim of {', '.join(map(str, others))}" if others
                      else f"slot {d.get('resource_id')} has no open claim")


def open_claim_ours(o):
  """Whether the open claim recorded in state.json may be recovered (its work stopped on the slice, then released): its
  receipt exists and Jobman still lists that very claim as open on that slot. Otherwise a STOP line is logged and the
  caller exits 6 without sending anything to the slice and without releasing. state.json alone is not proof: when
  Jobman released the claim but the record stayed open (a driver that died between the release and saving the record,
  or a release by hand), another experiment can hold the slice, and the kill patterns would stop its work (Codex
  c20261206-005943).
  A receipt file is replaced only by the old `claim` call under the same name: names are unique per process since
  2026-12-06 and claim2 never replaces a receipt, so the fingerprint, checked before and after Jobman's answer, binds
  the answer to this record. A record written before 2026-12-06 has no fingerprint, and a name another old driver used
  in the same second can still point at that driver's receipt (the old collision; it needs the same prefix too).
  Not covered: the claim being released by someone else in the seconds between this answer and the kill (nothing on the
  slice says whose it is). A second driver on a live driver's OUT_DIR is kept out by lock_out_dir."""
  name = o['name']
  cj = AN / f'claim-{name}.json'
  if not cj.exists():
    log(f'STOP: open claim {name} has no receipt, so Jobman cannot be asked whose slice it is; nothing sent, claim left '
        'open. Check Jobman by hand')
    return False
  def changed():
    log(f'STOP: {cj.name} is not the claim that open claim {name} was recorded for (the name was used again, or the '
        'receipt changed); nothing sent, claim left open. Check Jobman by hand')
    return False
  if not receipt_matches(o, cj):   # records since 2026-12-06: the receipt must be the claim this record was made for
    return changed()
  state, detail = claim_status(name)
  if not receipt_matches(o, cj):   # and still be after Jobman's answer, which was about the file as it was then
    return changed()
  if state == 'active':
    return True
  if state == 'closed':
    log(f"STOP: open claim {name} is no longer this run's in Jobman ({detail}); nothing was sent to its slice and nothing "
        "released. Check by hand that none of this run's work is left there, then clear the local record: "
        f'python3 {HERE / "probe_driver.py"} --clear-closed-claim {name} {OUT}')
  elif state == 'foreign':
    log(f"STOP: open claim {name}: {detail}, not the one this driver claims under (wrong OUT_DIR?); nothing sent, "
        'claim left open. Check Jobman by hand')
  else:
    log(f"STOP: could not ask Jobman whether open claim {name} is still this run's ({detail}); nothing sent, claim left open")
  return False


def cleanup_allowed(name):
  """Before an attempt's own cleanup kill: False only when Jobman says outright that the claim is closed (released by
  hand while this driver ran), so the kill patterns are not sent to a slice that may be someone else's by now. No answer
  counts as still this run's: this process made the claim, and its work must not be left running on a slice it then
  releases. One short call (60 s at most), inside the release reserve's slack. On False the caller exits 6 and leaves
  the record open (the STOP line is logged here)."""
  state, detail = claim_status(name, timeout=60)
  if state not in ('closed', 'foreign'):
    return True
  # The record stays open (and metered) and the driver exits 6: it must not go on to another claim while this run's
  # work may still be on the old slice. A rerun stops at open_claim_ours until the record is cleared by hand.
  log(f"STOP: {name} is no longer this run's claim in Jobman ({detail}): it was closed while this driver ran. Nothing "
      "more is sent to its slice, so this run's work may still be there. Check the slice by hand, then clear the local "
      f'record: python3 {HERE / "probe_driver.py"} --clear-closed-claim {name} {OUT}')
  return False


def clear_closed_claim(name, out_dir):
  """After a check by hand: closes OUT_DIR/state.json's record of an open claim that Jobman no longer lists as open. The
  claim is metered up to now (an overcount if it was released earlier, never an undercount). Nothing is sent to the slice
  and nothing is released; refused while Jobman lists the claim as open or cannot be asked."""
  global OUT  # pylint: disable=global-statement
  OUT = pathlib.Path(out_dir)
  path = OUT / 'state.json'
  if not OUT.is_dir() or not lock_out_dir(OUT):   # no driver may run on this OUT_DIR while its record is cleared
    print(f'not cleared: {OUT} is missing or a driver holds {OUT / "claims.lock"}', file=sys.stderr)
    return 2

  def record():
    st = State(path) if path.exists() else None
    o = st.s.get('open') if st else None
    return (st, o) if o and o.get('name') == name else (None, None)
  st, o = record()
  if o is None:
    print(f'no open claim named {name} in {path}', file=sys.stderr)
    return 2
  if not receipt_matches(o, AN / f'claim-{name}.json'):
    print(f'not cleared: claim-{name}.json is not the claim the record was made for; check Jobman by hand', file=sys.stderr)
    return 6
  state, detail = claim_status(name)
  if state != 'closed':
    print(f'not cleared: Jobman answers {state} for {name} ({detail})', file=sys.stderr)
    return 6
  if not receipt_matches(o, AN / f'claim-{name}.json'):   # the answer must be about the recorded claim's receipt
    print(f'not cleared: claim-{name}.json changed while Jobman was asked; check Jobman by hand', file=sys.stderr)
    return 6
  st, again = record()   # read again after the wait for Jobman: a driver may have written state.json meanwhile
  if again != o:
    print(f'not cleared: {path} changed while Jobman was asked; run this again', file=sys.stderr)
    return 6
  # Local state only. A board assignment Jobman's own close left behind is not undone here (an observation by name could
  # reach a newer claim): `python3 harness/hx.py tpus --release-stale` or a person handles it.
  st.close()
  log(f'cleared the local record of {name} after a check by hand ({detail}); total {st.used():.2f} chip-hours')
  print(f'cleared open claim {name}; chip-hours used {st.used():.2f}')
  return 0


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
  if not lock_out_dir(OUT):
    log(f'STOP another driver holds {OUT / "claims.lock"}')
    return 2
  st = State(OUT / 'state.json')
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
  if not reconcile_claim_attempt(st, lambda acc: CHIPS.get(acc, 8)):   # a claim made but never recorded
    return 6
  if st.s['open']:            # a crashed earlier driver: stop its work, release, account
    o = st.s['open']
    log(f"recovering open claim {o['name']}")
    if o.get('workload', PROBE_WORKLOAD) != PROBE_WORKLOAD:   # another driver's work: this kill would not stop it
      log(f"STOP: open claim {o['name']} runs {o['workload']} work, which this driver's kill does not stop; nothing "
          'sent, claim left open')
      return 6
    if 'workload' not in o and not o['name'].startswith('olmicro-probe-'):   # a record before workload tags: by name
      log(f"STOP: open claim {o['name']} predates workload tags and is not a probe's; nothing sent, claim left open")
      return 6
    if not open_claim_ours(o):   # asks Jobman first: nothing goes to a slice that is no longer this run's
      return 6
    cj = AN / f"claim-{o['name']}.json"
    ok, out = o.get('stopped') is True, ''   # stopped: nothing of this run runs on it, so nothing is sent
    for _ in range(0 if ok else 3):
      rc, out, _ = remote('sh', cj, KILL, timeout=120)
      if kill_confirmed(rc, out):
        ok = True
        break
    # released only after a confirmed kill or with the TPU gone (Codex c20261213-202836): a slice whose work may still
    # run must not go back to the pool
    if not ok:
      try:
        gone = tpu_state(json.loads(cj.read_text())) in GONE_STATES
      except (OSError, ValueError, KeyError, TypeError):
        gone = False
      if not gone:
        log(f"STOP: work on {o['name']} not confirmed stopped ({out[-120:] or 'no reply'}); claim left open")
        return 6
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
    name = unique_name(f"olmicro-probe-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    t0 = time.time()        # counted from before the claim call, so the claim's whole life is charged
    begin_claim(st, name, t0, workload=PROBE_WORKLOAD)   # signals held until the outcome is recorded
    try:
      claim = claim_one(name, a.region, a.accs)
    except ClaimConfigError as e:
      end_claim(st)
      log(f'STOP {e}')
      return 2
    except RuntimeError as e:   # unknown outcome: the attempt stays recorded for the next start
      release_signals()
      log(f'STOP {e}; check Jobman for a claim named {name}')
      return 3
    except BaseException:   # anything else: outcome unknown too, the attempt stays recorded
      release_signals()
      raise
    if claim is None:
      end_claim(st)
      time.sleep(NO_SLOT_SLEEP_S)
      continue
    chips = CHIPS.get(claim['accelerator'], 8)
    # started: set right before drive(); until then cleanup sends no kill (rl_driver.main does the same)
    result, released, started = 'fail', False, False
    try:   # the outer finally restores the signal mask after cleanup, also when st.open failed (a held TERM
           # then lands after the release; Codex c20261213-210347)
      try:
        st.open(name, chips, t0, fp=claim_fp(claim), workload=PROBE_WORKLOAD, stopped=True)   # until right before drive()
        stop = signals_pending()   # a TERM or INT (with a live handler) came during the claim
        release_signals()          # it is delivered here, inside the try: the cleanup below runs, nothing started
        if stop:
          raise SystemExit(143)
        log(f"claimed {name} {claim['accelerator']} {claim['tpu']}; used {st.used():.2f}")
        if claim['accelerator'] in CHIPS:
          work_starting(st, name)   # from here on work may run on the slice: recovery must kill it
          started = True
          result = drive(pathlib.Path(a.stage), st, a.cap, claim, name, t0)
        else:
          log(f"{name} unexpected accelerator {claim['accelerator']}")
      finally:
        closed_under = False
        # the claim stays open until its work is confirmed stopped or the TPU is gone, also when this cleanup is itself
        # interrupted (Codex c20261213-202836: a single host was released after three STILL_RUNNING replies)
        keep_open = result != 'done'
        try:
          if not started or no_work_on(st, name):   # nothing of this run reached the slice: release it, no kill
            keep_open = False
            mark_stopped(st, name)
          elif result == 'done' or tpu_state(claim) in GONE_STATES:
            keep_open = False
          elif not cleanup_allowed(name):
            closed_under = True
          else:
            out, ok, gone = '', False, False
            for _ in range(3):
              rc, out, _ = remote('sh', AN / f'claim-{name}.json', KILL, timeout=120)
              ok = kill_confirmed(rc, out)
              gone = not ok and tpu_state(claim) in GONE_STATES
              if ok or gone:
                break
            log(f'{name} stop remote work: {out[-60:] or "no reply"}' + ('' if ok else ' (ALERT: not confirmed)'))
            keep_open = not ok and not gone
        finally:
          if closed_under:   # exit 6 wins over an interrupting exception, as in rl_driver.py
            return 6
          if keep_open:
            why = sys.exc_info()[1]
            log(f'STOP: {name} left claimed (open in state.json) until its work is checked; then rerun to release'
                + (f'; interrupted by {why!r}' if why is not None else ''))
            return 6
          released = release(name, t0)
          if released:
            st.close()
          log(f'{name} ended: {result}; released={released}; total {st.used():.2f} chip-hours')
          if not released:   # exit 6 (claim still held) wins over an interrupting exception (Codex c20261213-212127)
            log('STOP: claim not released; check Jobman')
            return 6
    finally:
      release_signals(deliver=released)   # a claim left open exits 6, not 143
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
  # probe_driver.py --clear-closed-claim NAME OUT_DIR: for any driver built on this file (clear_closed_claim)
  if len(sys.argv) == 4 and sys.argv[1] == '--clear-closed-claim':
    sys.exit(clear_closed_claim(sys.argv[2], sys.argv[3]))
  if len(sys.argv) == 4 and sys.argv[1] == '--clear-claim-attempt':
    sys.exit(clear_claim_attempt(sys.argv[2], sys.argv[3]))
  sys.exit(main())
