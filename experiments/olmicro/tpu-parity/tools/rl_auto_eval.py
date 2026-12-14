#!/usr/bin/env python3
"""Controller-side watcher that evaluates OLMicro RL checkpoints every PERIOD steps plus each run's final checkpoint
(user 2026-12-13 'Every 50 steps + final'), on its own domain's benchmarks: math runs under the label-budget math
protocol (label-budget/eval/protocol.json: AIME 2026 x16, MATH-500 x4, GSM8K-Platinum), science and full-science runs
under the OLMicro science protocol (olmicro-eval/science-data: GPQA Diamond x8, MMLU-Pro sci).

Every POLL_S seconds:
  1. pins: this controller makes no Cloud Storage call; for each region with a configured run it asks ONE live TPU host
     that one of these runs' drivers holds a claim on (its state.json open claim -> receipt) to list
     rl-eval-pins/*/*/PINNED (entry.py CheckpointPinner) and print one line 'PINS run:step ...'.
  2. finals: a run whose driver.log has 'rl DONE' gets its final step (FINAL) evaluated from checkpoints/actor/FINAL.
  3. targets: pinned steps divisible by PERIOD (step > 0) and finals; each is one label rl-<key>-s<step>.
  4. launch: up to MAX_RUNNING per region at once, oldest step first: mh_eval_driver.py (one engine over a v6e-32, the
     path of the automatic SFT evals) with --protocol-sha12 and OLMICRO_EVAL_DATA for science; output prefix
     <bucket>/olmicro-label-budget/eval/<protocol sha12>-v6e32/<label>; detached (own session), uncapped.
  5. ledger (olmicro-rl-autoeval/ledger.json): a label is done when its result.txt holds EVAL_DONE; a driver that exited
     without it is relaunched (the eval resumes from its committed shards) up to MAX_LAUNCHES times, then 'failed'.
  6. fill (user 2026-12-13 'ALL TPUS are utilized (except the v4). in cases where there's still slots after assinging
     the training, run eval on the TPU'): pinned steps divisible by FILL_PERIOD but not PERIOD are 'fill' labels. They
     launch only onto spare capacity: per region, the harness snapshot's idle READY v6e-32s (no Jobman claim), minus every
     live driver or SFT supervisor there that waits for a slice, minus FILL_RESERVE, and at most FILL_MAX fill drivers
     per region. A fill driver gets --max-wait-h FILL_WAIT_H: it gives up when it cannot claim (or after its total time,
     at its next claim attempt), and the label goes back to pending without counting as a launch, so a fill eval never
     waits in line against training. Order: steps divisible by 20 first, then the rest; oldest step first.
  rl_auto_eval.py [--once] [--dry-run]
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver as rd  # noqa: E402  pylint: disable=wrong-import-position

AN = pd.AN
LB = HERE.parents[1] / 'label-budget'
MATH_PROTO = LB / 'eval' / 'protocol.json'
SCIENCE_DATA = AN / 'olmicro-eval' / 'science-data'
BUNDLE = AN / 'olmicro-rl' / 'bundle'
ROOT = AN / 'olmicro-rl-autoeval'
PERIOD, POLL_S, MAX_RUNNING, MAX_LAUNCHES = 50, 600, 2, 3
FILL_PERIOD, FILL_RESERVE, FILL_MAX, FILL_WAIT_H = 10, 2, 8, 0.5
FILL_PER_POLL = 1   # fill launches per region per poll: room is re-measured every POLL_S (Codex c20261213-082528)
SNAPSHOT = pathlib.Path.home() / '.local/state/sftrl-harness/snapshot.json'   # the harness watcher's, every 10 min
SNAPSHOT_MAX_AGE_S, LISTING_MAX_AGE_S = 900, 2100   # snapshot file (watcher every 10 min); its fleet listing (<= 30 min)
FILL_ACC = 'v6e-32'   # mh_eval_driver's only accelerator
# fill backends (accelerator, tag in the prefix): v6e-32 runs mh_eval_driver.py (one engine over 8 hosts), v6e-8
# eval_driver.py (single host; user 2026-12-13 goal: 'ALL TPUS are utilized (except the v4)'). A fill label is bound to
# the backend of its first launch (prefix and out dir), as mh_auto_eval binds its labels.
# v6e-8 fill drivers run with a finite --cap: eval_driver.py's status loop re-checks the cap every poll, which bounds
# a claim kept while its status SSH keeps failing on a READY TPU (Codex c20261213-085426); the eval resumes from its
# committed shards at the next launch (MAX_LAUNCHES)
FILL_V6E8_CAP = 48   # chip-hours per launch: 6 h on 8 chips
ALL_FILL_BACKENDS = (('v6e32', 'v6e-32'), ('v6e8', 'v6e-8'))
# v6e-8 on (2026-12-13 ~19:45Z, coordinator under the user's goal 'ALL TPUS are utilized'): a cap stop with SSH down can
# still leave the claim open until a confirmed kill (eval_driver.py cleanup; Codex c20261213-091435), which only keeps an
# otherwise idle v6e-8 claimed; the label then waits for a person as stuck
FILL_BACKENDS = ALL_FILL_BACKENDS
# a slot assigned to any experiment, even the one our claims are filed under, is not spare: claim_slot.py takes such a
# slot only with an approved OLMICRO_CLAIM_ALLOW, which the fill launch clears (Codex c20261213-114258)
OWN_EXPERIMENTS = set()
FILL_RESERVES = {'v6e-32': FILL_RESERVE, 'v6e-8': 0}   # the reserve keeps slices for training; no OLMicro training here
# runs on v6e-8 (the euw4 RL-Zero is in europe-west4, not a fill region), and any v6e-8 waiter still blocks v6e-8 fill
DRIVER_DEFAULTS = {'rl_driver.py': ('europe-west4', 'v6e-8'), 'mh_eval_driver.py': ('us-central1', FILL_ACC),
                   'eval_driver.py': ('us-east5', 'v6e-8,v5p-8')}   # (--region, --accs) argparse defaults
DRIVERS = tuple(DRIVER_DEFAULTS)
PROJECT = 'vision-mix'   # as probe_driver.tpu_state and remote.sh
GS = 'gs:' + '//'

# key -> (run, driver OUT dir under the analysis folder, region, task, final step)
RUNS = {
  'b20k-e5': ('olmicro27b-rlzero-b20k-e5-16k-20261208', 'olmicro-rlzero-b20k-east5', 'us-east5', 'math', 400),
  # B=20K RL-Zero with overlong filtering (started by another session 2026-12-13, user 'Yes, launch it'; Codex c20261213-011943)
  'b20k-of-e5': ('olmicro27b-rlzero-b20k-of-e5-16k-20261213', 'olmicro-rlzero-b20k-of-east5', 'us-east5', 'math', 400),
  'full-e5': ('olmicro27b-rlzero-full-e5-16k-20261208', 'olmicro-rlzero-full-east5', 'us-east5', 'math', 400),
  'sftinit-b20k-e5': ('olmicro27b-rl-sftinit-b20k-e5-16k-20261212', 'olmicro-rl-sftinit-b20k-east5', 'us-east5', 'math', 400),
  'sftinit-b20k-lr1e-4-c1': ('olmicro27b-rl-sftinit-b20k-lr1e-4-c1-16k-20261213', 'olmicro-rl-sftinit-b20k-lr1e-4-c1',
                             'us-central1', 'math', 400),
  'sftinit-science-c1': ('olmicro27b-rl-sftinit-science-c1-16k-20261213', 'olmicro-rl-sftinit-science-c1', 'us-central1',
                         'science', 248),
  'sftinit-sciencefull-c1': ('olmicro27b-rl-sftinit-science-full-c1-16k-20261213', 'olmicro-rl-sftinit-science-full-c1',
                             'us-central1', 'science-full', 296),
  'sftinit-sciencefull-ep2-c1': ('olmicro27b-rl-sftinit-science-full-ep2-c1-16k-20261213',
                                 'olmicro-rl-sftinit-science-full-ep2-c1', 'us-central1', 'science-full', 296),
  'sciencefull-c1': ('olmicro27b-rlzero-science-full-c1-16k-20261206', 'olmicro-rlzero-science-full-central1', 'us-central1',
                     'science-full', 296),
  # math full-pool RL from the full-pool SFT lr 4e-5 epoch 2 (user 2026-12-13 'start it now from epoch 2')
  'sftinit-full-ep2-c1': ('olmicro27b-rl-sftinit-full-lr4e-5-ep2-c1-16k-20261213', 'olmicro-rl-sftinit-full-lr4e-5-ep2-c1',
                          'us-central1', 'math', 400),
  # the r sweep's RL stages, math B=20K from each SFT share's epoch 3 (user 2026-12-13 'start RL stages when each SFT
  # finishes'); all four from the us-central1 SFT copies (r = 0.75 / 1 also train in us-east5 as fallback copies)
  'sftinit-b20k-r025-c1': ('olmicro27b-rl-sftinit-b20k-r025-c1-16k-20261213', 'olmicro-rl-sftinit-b20k-r025-c1',
                           'us-central1', 'math', 400),
  'sftinit-b20k-r050-c1': ('olmicro27b-rl-sftinit-b20k-r050-c1-16k-20261213', 'olmicro-rl-sftinit-b20k-r050-c1',
                           'us-central1', 'math', 400),
  'sftinit-b20k-r075-c1': ('olmicro27b-rl-sftinit-b20k-r075-c1-16k-20261213', 'olmicro-rl-sftinit-b20k-r075-c1',
                           'us-central1', 'math', 400),
  'sftinit-b20k-r100-c1': ('olmicro27b-rl-sftinit-b20k-r100-c1-16k-20261213', 'olmicro-rl-sftinit-b20k-r100-c1',
                           'us-central1', 'math', 400),
}
PIN_RE = re.compile(r'rl-eval-pins/([A-Za-z0-9._-]+)/(\d+)/PINNED$')


def log(msg):
  ROOT.mkdir(parents=True, exist_ok=True)
  line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
  with open(ROOT / 'auto.log', 'a') as f:
    f.write(line + '\n')
  print(line, flush=True)


def sha12(path):
  return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:12]


def protocol(task):
  """(sha12, OLMICRO_EVAL_DATA or '') for a run's task."""
  if task == 'math':
    return sha12(MATH_PROTO), ''
  return sha12(SCIENCE_DATA / 'protocol.json'), str(SCIENCE_DATA)


def label(key, step):
  return f'rl-{key}-s{step}'


def parse_pins(text):
  """{(run, step)} from gcloud storage ls lines (or the one-line 'PINS run:step ...' form)."""
  pins = set()
  for tok in text.split():
    m = PIN_RE.search(tok)
    if m:
      pins.add((m.group(1), int(m.group(2))))
    elif ':' in tok and not tok.startswith(GS):
      run, _, step = tok.rpartition(':')
      if re.fullmatch(r'[A-Za-z0-9._-]+', run) and step.isdigit():
        pins.add((run, int(step)))
  return pins


def live_hosts(region):
  """[(tpu, zone)] of slices this region's configured drivers hold open claims on, each driver alive and its receipt's
  zone in the region (a stale first receipt never hides the others; Codex c20261213-011943)."""
  hosts = []
  for run, out, reg, task, final in RUNS.values():
    if reg != region:
      continue
    try:
      if not pd.other_drivers(AN / out):
        continue
      o = json.loads((AN / out / 'state.json').read_text()).get('open')
      if not o:
        continue
      r = json.loads((AN / f"claim-{o['name']}.json").read_text())
      if r.get('tpu') and str(r.get('zone', '')).startswith(region + '-') and (r['tpu'], r['zone']) not in hosts:
        hosts.append((r['tpu'], r['zone']))
    except (OSError, ValueError, KeyError, TypeError):
      continue
  return hosts


def live_host(region):
  h = live_hosts(region)
  return h[0] if h else None


def list_pins(region, run_cmd=subprocess.run):
  """Pins in the region's bucket via a live host (one short line back), trying each live host in turn; None when none
  answers. A failed listing on the host is an error, not 'no pins' (no match at all is an empty set)."""
  bucket = rd.BUCKETS[region]
  cmd = (f"l=$(gcloud storage ls '{GS}{bucket}/olmicro-label-budget/rl-eval-pins/*/*/PINNED' 2>&1); rc=$?; "
         "if [ $rc -ne 0 ] && ! printf '%s' \"$l\" | grep -q 'matched no objects'; then echo PINS_ERR; else "
         "echo PINS $(printf '%s\\n' \"$l\" | grep 'PINNED$' | sed -E 's|.*/rl-eval-pins/([^/]+)/([0-9]+)/PINNED$|\\1:\\2|' "
         "| tr '\\n' ' ' | cut -c1-20000); fi")
  for host in live_hosts(region):
    try:
      p = run_cmd(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', host[0], f'--project={PROJECT}', '--zone', host[1],
                   '--worker=0', '--quiet', '--command', cmd], capture_output=True, text=True, timeout=180)
    except (subprocess.TimeoutExpired, OSError):
      continue
    if p.returncode != 0:
      continue
    line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith('PINS')), None)
    if line is None or line.startswith('PINS_ERR'):
      continue
    return parse_pins(line[len('PINS'):])
  return None


def finished(out, run):
  """The driver validated the trainer's RL_DONE for this run (not only its 'rl DONE' read; Codex c20261213-011943)."""
  try:
    return f'RL_DONE run={run} ' in (AN / out / 'driver.log').read_text(errors='replace')
  except OSError:
    return False


def targets(pins_by_region, fill=False):
  """[(key, step, ckpt)] for every pinned step divisible by PERIOD and every finished run's final step; with fill, the
  pinned steps divisible by FILL_PERIOD and not by PERIOD instead (no finals)."""
  out = []
  for key, (run, drv, region, task, final) in RUNS.items():
    bucket = rd.BUCKETS[region]
    for (r, step) in sorted(pins_by_region.get(region) or ()):
      if r != run or step <= 0:
        continue
      if (step % FILL_PERIOD == 0 and step % PERIOD != 0) if fill else step % PERIOD == 0:
        out.append((key, step, f'{GS}{bucket}/olmicro-label-budget/rl-eval-pins/{run}/{step}/model_params'))
    if fill:
      continue
    if finished(drv, run) and not any(k == key and s == final for k, s, _ in out):
      out.append((key, final, f'{GS}{bucket}/olmicro-label-budget/rl/{run}/checkpoints/actor/{final}/model_params'))
  return out


def out_dir(key, step):
  return ROOT / RUNS[key][2] / label(key, step)


def is_done(key, step):
  """EVAL_DONE for exactly this label (the SFT watcher's rule)."""
  try:
    return f'EVAL_DONE label={label(key, step)} ' in (out_dir(key, step) / 'result.txt').read_text(errors='replace')
  except OSError:
    return False


def claim_open(key, step):
  """An open claim, or a claim attempt whose helper had started (it may hold a claim: probe_driver.reconcile_claim_attempt)."""
  try:
    st = json.loads((out_dir(key, step) / 'state.json').read_text())
    return bool(st.get('open') or (st.get('claiming') or {}).get('nonce'))
  except (OSError, ValueError, AttributeError):
    return False


def is_running(key, step):
  return bool(pd.other_drivers(out_dir(key, step)))


def bind(e, backend='v6e32'):
  """The protocol sha, data dir, backend and prefix of a label, fixed at its first launch (Codex c20261213-011943).
  The v6e-8 prefix has no '-v6e32' tag (the layout of the single-host evals)."""
  if 'sha' not in e:
    run, drv, region, task, final = RUNS[e['key']]
    e['sha'], e['data'] = protocol(task)
    tag = f"{e['sha']}-v6e32" if backend == 'v6e32' else e['sha']
    e['backend'] = backend
    e['prefix'] = f"{GS}{rd.BUCKETS[region]}/olmicro-label-budget/eval/{tag}/{label(e['key'], e['step'])}"
  return e


def launch(key, step, ckpt, dry=False, sha=None, data=None, prefix=None, max_wait_h=None, backend='v6e32'):
  run, drv, region, task, final = RUNS[key]
  if sha is None:
    sha, data = protocol(task)
  o = out_dir(key, step)
  lab = label(key, step)
  prefix = prefix or f'{GS}{rd.BUCKETS[region]}/olmicro-label-budget/eval/{sha}-v6e32/{lab}'
  if backend == 'v6e8':
    if not prefix.endswith(f'/olmicro-label-budget/eval/{sha}/{lab}'):   # no --protocol-sha12 there: the prefix names it
      raise ValueError(f'{lab}: v6e-8 prefix {prefix} does not name protocol {sha}')
    # and the protocol staged now (OLMICRO_EVAL_DATA or the math file) must be that one: a fresh prefix takes whatever
    # protocol its first run stages (Codex c20261213-084744)
    now_sha, now_data = protocol(task)
    if (now_sha, now_data or '') != (sha, data or ''):
      raise ValueError(f'{lab}: protocol now {now_sha} ({now_data or "math"}), bound {sha} ({data or "math"})')
    if 'sftinit' in lab:   # eval_driver passes the label as rl_driver --run, which then demands --init-ckpt
      raise ValueError(f'{lab}: eval_driver.py cannot take a label with sftinit')
    cmd = [sys.executable, str(HERE / 'eval_driver.py'), str(BUNDLE), str(o), '--label', lab, '--ckpt', ckpt,
           '--eval-out', prefix, '--region', region, '--accs', 'v6e-8', '--cap', str(round(spent(o) + FILL_V6E8_CAP, 2))]
    if max_wait_h is None:
      cmd += ['--max-wait-h', 'inf']
  else:
    cmd = [sys.executable, str(HERE / 'mh_eval_driver.py'), str(BUNDLE), str(o), '--label', lab, '--ckpt', ckpt,
           '--eval-out', prefix, '--region', region, '--protocol-sha12', sha]
  if max_wait_h is not None:
    cmd += ['--max-wait-h', str(max_wait_h)]
  if dry:
    log(f'would launch {lab} ({task}, protocol {sha}): {ckpt} -> {prefix}')
    return None
  o.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ)
  env.pop('OLMICRO_EVAL_DATA', None)
  env.pop('OLMICRO_CLAIM_ALLOW', None)
  env.pop('OLMICRO_CLAIM_ONLY', None)
  if data:
    env['OLMICRO_EVAL_DATA'] = data
  with open(o / 'driver.stdout', 'a') as f:
    p = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
  log(f'launched {lab} pid {p.pid} ({task}, protocol {sha}): {ckpt} -> {prefix}')
  return p.pid


def stopped_unclear(key, step):
  """The driver stopped on an unclear claim outcome (its log asks to check Jobman): never retried automatically
  (Codex c20261213-021038)."""
  try:
    lines = [l for l in (out_dir(key, step) / 'driver.log').read_text(errors='replace').splitlines() if ' wake: ' not in l]
  except OSError:
    return False
  # only claim-related stops: a stop before any claim (missing data, a bad argument) is a plain failure, retried
  return bool(lines) and ('check Jobman' in lines[-1] or 'claim left open' in lines[-1])  # Codex c20261213-021404


def spent(o):
  """Chip-hours an out dir's earlier launches used (its state.json): --cap counts them too (probe_driver.State), so a
  per-launch allowance is spent + FILL_V6E8_CAP (Codex c20261213-091210)."""
  try:
    return float(json.loads((pathlib.Path(o) / 'state.json').read_text()).get('chip_hours') or 0)
  except (OSError, ValueError, TypeError, AttributeError):
    return 0.0


def log_size(key, step):
  try:
    return (out_dir(key, step) / 'driver.log').stat().st_size
  except OSError:
    return 0


def gave_up_waiting(key, step, offset=0):
  """This launch's last own driver.log line (written after byte `offset`, the log's size at the launch) is its
  --max-wait-h stop (rl_driver.main: 'STOP waited ...'); an older launch's stop never counts (Codex c20261213-082528)."""
  try:
    with open(out_dir(key, step) / 'driver.log', 'rb') as f:
      f.seek(offset)
      lines = [l for l in f.read().decode(errors='replace').splitlines() if ' wake: ' not in l]
  except OSError:
    return False
  # a launch that claimed a slice spent chip-hours: never refunded, whatever ended it (Codex c20261213-091435)
  return bool(lines) and ' STOP waited ' in lines[-1] + ' ' and not any(' claimed ' in l for l in lines)


def reconcile(e, lab):
  """Moves one known label on from its driver's state, whatever the pin listing did this round. Order: a live driver,
  an open or unclear claim, a result, then an exited driver."""
  key, step = e['key'], e['step']
  if e['status'] in ('done', 'failed') and not is_running(key, step):
    return
  if is_running(key, step):
    e['status'] = 'running'
  elif e['status'] == 'retry' and claim_open(key, step):
    pass   # a person's retry of a stuck label: its relaunch recovers the claim first, even after a result (Codex)
  elif e['status'] in ('running', 'stuck') and (claim_open(key, step) or stopped_unclear(key, step)):
    # a person's 'retry' on a stuck label is kept: its relaunch recovers the open claim (the driver's startup recovery)
    if e['status'] != 'stuck':
      log(f'{lab} driver exited with its claim open or unclear: stuck (check Jobman)')
    e['status'] = 'stuck'
  elif is_done(key, step):
    e['status'] = 'done'
    log(f'done {lab}: {(out_dir(key, step) / "result.txt").read_text(errors="replace").strip()[:300]}')
  elif e['status'] == 'running' and e.get('fill') and gave_up_waiting(key, step, e.get('log_off', 0)):
    e['launches'] = max(0, e['launches'] - 1)   # no spare slice came: not a failed attempt
    e['status'] = 'pending'
    log(f'{lab} (fill) gave up waiting for a spare slice; back to pending')
  elif e['status'] == 'running':   # its driver exited without EVAL_DONE
    e['status'] = 'failed' if e['launches'] >= MAX_LAUNCHES else 'retry'
    log(f'{lab} driver exited without EVAL_DONE ({e["launches"]} launches): {e["status"]}')


def driver_waits(pid):
  """(region, accelerators) of a live claim driver (rl_driver / mh_eval_driver / eval_driver) that holds no claim, else
  None. Its OUT is the second positional argument after the script; no state.json yet counts as waiting."""
  try:
    argv = pathlib.Path('/proc', str(pid), 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
    cwd = os.readlink(f'/proc/{pid}/cwd')
  except OSError:
    return None
  if not argv or not os.path.basename(argv[0]).startswith('python'):
    return None
  k = 1
  while k < len(argv) and k <= 3 and argv[k].startswith('-'):   # interpreter options (-u, -I) only
    k += 1
  if k >= len(argv) or os.path.basename(argv[k]) not in DRIVERS or len(argv) <= k + 2:
    return None
  script = os.path.basename(argv[k])

  def opt(name, default):   # argparse semantics: '--x v' or '--x=v', the last one wins
    val = default
    for i, a in enumerate(argv[k + 1:], k + 1):
      if a == name and i + 1 < len(argv):
        val = argv[i + 1]
      elif a.startswith(name + '='):
        val = a[len(name) + 1:]
    return val
  region = opt('--region', DRIVER_DEFAULTS[script][0])   # each script's own argparse defaults
  accs = FILL_ACC if script == 'mh_eval_driver.py' else opt('--accs', DRIVER_DEFAULTS[script][1])
  try:
    st = json.loads((pathlib.Path(cwd) / argv[k + 2] / 'state.json').read_text())
    if not isinstance(st, dict) or st.get('open'):
      return None
  except FileNotFoundError:
    pass
  except (OSError, ValueError):
    return None
  return region, set(accs.split(','))


def waiting_for(region, acc, pids=None, status_files=None, now=None):
  """How many live drivers and SFT supervisors in `region` wait for a slice that `acc` would serve."""
  now = time.time() if now is None else now
  if pids is None:
    try:
      pids = [d.name for d in pathlib.Path('/proc').iterdir() if d.name.isdigit()]
    except OSError:
      pids = []
  n = 0
  for pid in pids:
    w = driver_waits(pid)
    if w and w[0] == region and acc in w[1]:
      n += 1
  # OLMicro SFT supervisors waiting for capacity in this region (their status file is fresh)
  for f in (status_files if status_files is not None else (LB / 'runs').glob(f'*-{region}/supervisor-status.json')):
    try:
      d = json.loads(f.read_text()) if now - f.stat().st_mtime < 900 else {}
      # a supervisor that wants no slot says so in its pool note (supervisor.py: 'not asking for more'; Codex)
      if d.get('phase') == 'PENDING_CAPACITY' and 'not asking for more' not in str(d.get('pool') or ''):
        accs = supervisor_accs().get(os.path.realpath(f))
        if accs is None or acc in accs:   # its registry placement; unknown supervisors count for every type
          n += 1
    except (OSError, ValueError, AttributeError):
      continue
  return n


def supervisor_accs():
  """{realpath(status file): set(accelerators)} from the harness registry's placements (harness/experiments.json)."""
  try:
    reg = json.loads((HERE.parents[3] / 'harness' / 'experiments.json').read_text())
    exps = reg.get('experiments', reg)
    return {os.path.realpath(HERE.parents[3] / e['status_path']): set((e.get('placement') or {}).get('accelerators') or [])
            for e in exps.values() if isinstance(e, dict) and e.get('status_path') and (e.get('placement') or {}).get('accelerators')}
  except (OSError, ValueError, AttributeError, TypeError):
    return {}


def spare(region, snapshot=None, now=None, waiting=waiting_for, acc=FILL_ACC):
  """Idle READY FILL_ACC slices in `region` (harness snapshot, no Jobman claim) not wanted by a waiting driver or
  supervisor, less FILL_RESERVE; 0 when the snapshot is missing, stale or its listing failed for the region."""
  now = time.time() if now is None else now
  snapshot = SNAPSHOT if snapshot is None else snapshot
  try:
    snap = json.loads(pathlib.Path(snapshot).read_text())
    fl = snap.get('fleet') or {}
    if now - pathlib.Path(snapshot).stat().st_mtime > SNAPSHOT_MAX_AGE_S or not fl.get('rows'):
      return 0
    if now - float(fl.get('listed_at') or 0) > LISTING_MAX_AGE_S:   # the listing itself, not the file (Codex)
      return 0
    if any(str(z).startswith(region + '-') for z in (fl.get('errors') or {})) or (snap.get('errors') or {}).get('board'):
      return 0   # a failed listing in the region, or a board read that fell back to the previous claim map
    idle = sum(1 for r in fl['rows'] if str(r.get('zone', '')).startswith(region + '-') and r.get('use') == 'idle'
               and r.get('accelerator') == acc and r.get('health') == 'HEALTHY'
               and (not r.get('owner') or r.get('owner') in OWN_EXPERIMENTS))
  except (OSError, ValueError, AttributeError, TypeError):
    return 0
  w = waiting(region, acc)
  if w > 0:   # anything already waiting for a slice there goes first: no fill at all (Codex c20261213-082946)
    return 0
  return max(0, idle - FILL_RESERVES.get(acc, FILL_RESERVE))


def fill_order(kv):
  e = kv[1]
  return (e['step'] % 20 != 0, e['step'], kv[0])


def poll_once(ledger, dry=False, pins_fn=list_pins, save=lambda ledger: None, spare_fn=spare):
  regions = sorted({v[2] for v in RUNS.values()})
  for lab, e in ledger.items():   # 1. every known label, even when no host answers the listing
    reconcile(e, lab)
  pins = {}
  for r in regions:
    got = pins_fn(r)
    if got is None:
      log(f'{r}: no pin listing this round (no live host answered)')
    pins[r] = got or set()
  for key, step, ckpt in targets(pins):   # 2. new targets; a queued final takes its pin if one appeared
    lab = label(key, step)
    e = ledger.get(lab)
    if e is None:
      ledger[lab] = dict(key=key, step=step, ckpt=ckpt, launches=0, status='pending')
      reconcile(ledger[lab], lab)
    elif e['launches'] == 0 and '/rl-eval-pins/' in ckpt and '/rl-eval-pins/' not in e['ckpt']:
      e['ckpt'] = ckpt
  for key, step, ckpt in targets(pins, fill=True):   # fill labels: launched only onto spare slices (step 4 below)
    lab = label(key, step)
    if lab not in ledger:
      ledger[lab] = dict(key=key, step=step, ckpt=ckpt, launches=0, status='pending', fill=True)
      reconcile(ledger[lab], lab)
  for region in regions:   # 3. launches, at most MAX_RUNNING live or stuck drivers per region
    busy = sum(1 for e in ledger.values() if e['status'] in ('running', 'stuck') and RUNS[e['key']][2] == region
               and not e.get('fill'))   # fill drivers never take a regular slot (Codex c20261213-082528)
    for lab, e in sorted(ledger.items(), key=lambda kv: (kv[1]['step'], kv[0])):
      if busy >= MAX_RUNNING:
        break
      if RUNS[e['key']][2] != region or e['status'] not in ('pending', 'retry') or e.get('fill'):
        continue
      try:
        bind(e)   # before the attempt is saved, so a crash after the spawn still keeps its protocol and prefix
      except Exception as ex:  # pylint: disable=broad-except
        log(f'{lab} protocol not readable: {type(ex).__name__}: {ex}'[:300])
        continue   # takes no slot: other labels still launch (Codex c20261213-021605)
      busy += 1   # a failed spawn still takes its slot this round: no burst of spawns
      if not dry:   # counted before the spawn and saved: a crash cannot erase an attempt
        e['launches'] += 1
        e['status'] = 'running'
        save(ledger)
      try:
        pid = launch(e['key'], e['step'], e['ckpt'], dry=dry, sha=e['sha'], data=e['data'], prefix=e['prefix'])
      except Exception as ex:  # pylint: disable=broad-except
        log(f'{lab} launch failed: {type(ex).__name__}: {ex}'[:300])
        if not dry:
          e['status'] = 'failed' if e['launches'] >= MAX_LAUNCHES else 'retry'
          save(ledger)
        continue
      if not dry:
        e['pid'] = pid
        save(ledger)
  for region in regions:   # 4. fill labels onto spare slices only
    queued = [kv for kv in ledger.items() if kv[1].get('fill') and RUNS[kv[1]['key']][2] == region
              and kv[1]['status'] in ('pending', 'retry')]
    if not queued:
      continue
    for backend, acc in FILL_BACKENDS:   # open-claim recoveries first, on every backend, outside the budget (Codex)
      _fill_backend(ledger, region, queued, backend, acc, dry, save, spare_fn, 0)
    started = 0   # FILL_PER_POLL is per region, over both backends (Codex c20261213-084744)
    for backend, acc in FILL_BACKENDS:
      started += _fill_backend(ledger, region, queued, backend, acc, dry, save, spare_fn, FILL_PER_POLL - started)
  return ledger


def _fill_backend(ledger, region, queued, backend, acc, dry, save, spare_fn, budget):
  """Launch up to `budget` fill labels of `region` on `backend` (labels unbound or bound to it; v6e-8 takes no
  sftinit label). Returns how many started."""
  live = sum(1 for e in ledger.values() if e.get('fill') and e['status'] in ('running', 'stuck')
             and RUNS[e['key']][2] == region)
  room = min(spare_fn(region, acc=acc), FILL_MAX - live, budget) if budget > 0 else 0
  started = 0
  # a retry whose last driver left its claim open relaunches first and whatever the spare count: that recovers the claim
  # and its slice, where waiting would strand both
  queued = sorted(queued, key=lambda kv: (not (kv[1]['status'] == 'retry' and claim_open(kv[1]['key'], kv[1]['step'])),
                                          fill_order(kv)))
  for lab, e in queued:
    recover = e['status'] == 'retry' and claim_open(e['key'], e['step'])
    if started >= room and not recover:
      break
    if e['status'] not in ('pending', 'retry') or e.get('backend', backend if 'sha' not in e else 'v6e32') != backend:
      continue
    # manual: launched by hand on a slot the user named (its driver alone carried OLMICRO_CLAIM_ALLOW): never relaunched
    # here, not even to recover a claim, since a recovery driver goes on to claim any spare slot (Codex c20261213-215623,
    # -215923); a claim it leaves open makes it stuck (reconcile), for a person
    if e.get('manual'):
      continue
    if backend == 'v6e8' and 'sftinit' in lab:
      continue
    try:
      bind(e, backend)
    except Exception as ex:  # pylint: disable=broad-except
      log(f'{lab} protocol not readable: {type(ex).__name__}: {ex}'[:300])
      continue   # an unreadable label never blocks the queue behind it (Codex c20261213-082946)
    started += 1
    if not dry:
      e['launches'] += 1
      e['status'] = 'running'
      e['log_off'] = log_size(e['key'], e['step'])   # this launch's lines start here
      save(ledger)
    try:
      pid = launch(e['key'], e['step'], e['ckpt'], dry=dry, sha=e['sha'], data=e['data'], prefix=e['prefix'],
                   max_wait_h=FILL_WAIT_H, backend=e.get('backend', 'v6e32'))
    except Exception as ex:  # pylint: disable=broad-except
      log(f'{lab} launch failed: {type(ex).__name__}: {ex}'[:300])
      if not dry:
        # with a claim still open the label stays stuck (a person resolves it), never a terminal 'failed'
        e['status'] = 'stuck' if recover else 'failed' if e['launches'] >= MAX_LAUNCHES else 'retry'
        save(ledger)
      continue
    if not dry:
      e['pid'] = pid
      save(ledger)
  return started


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--once', action='store_true')
  ap.add_argument('--dry-run', action='store_true')
  a = ap.parse_args()
  ROOT.mkdir(parents=True, exist_ok=True)
  if not pd.lock_out_dir(ROOT):
    sys.exit('another rl_auto_eval.py holds the lock')
  lp = ROOT / 'ledger.json'
  ledger = json.loads(lp.read_text()) if lp.exists() else {}
  log(f'start (every {PERIOD} steps + final, at most {MAX_RUNNING} per region, {len(RUNS)} runs; fill every '
      f'{FILL_PERIOD} onto spare {FILL_ACC}s, at most {FILL_MAX} per region, reserve {FILL_RESERVE})')
  def save(led):
    if not a.dry_run:
      tmp = lp.with_suffix('.tmp')
      tmp.write_text(json.dumps(led, indent=1, sort_keys=True))
      tmp.rename(lp)
  while True:
    poll_once(ledger, dry=a.dry_run, save=save)
    save(ledger)
    if a.once or a.dry_run:
      return
    time.sleep(POLL_S)


if __name__ == '__main__':
  main()
