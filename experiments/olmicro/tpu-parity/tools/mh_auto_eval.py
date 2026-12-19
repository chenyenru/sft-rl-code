#!/usr/bin/env python3
"""Auto-eval for the us-central1 OLMicro SFT runs on v6e-32 and v6e-8 (user 2026-12-06 'Yes, build it' to 'Add an auto-eval
to the v6e-32 eval build for each new central1 epoch checkpoint'; 'request three v6e-8 in us-central1-b and have them run
auto-eval also').

Every POLL_S seconds, for each OLMicro SFT supervisor in us-central1 (label-budget/runs/<experiment>-us-central1/
supervisor-status.json, read only), every run's epoch checkpoints are found from the supervisor's own record:
save_steps (the update of each epoch save), mpu (microbatches per update: MaxText's checkpoint directory is
update x mpu) and step/status (saved once step >= update + 2, or the run is DONE: the E4B supervisor's eval_checkpoint
rule). Each saved epoch checkpoint not yet in the ledger gets ONE eval on ONE backend, chosen at its first launch and kept
for good (its prefix and out dir follow the backend, so a relaunch resumes from its own saved shards):
  v6e32  mh_eval_driver.py on a us-central1 v6e-32, at most --max-concurrent-v6e32 at once (default 2, so training keeps
         the other slices)
  v6e8   eval_driver.py (the unchanged single-host eval) on a us-central1 v6e-8 (--accs v6e-8), at most
         --max-concurrent-v6e8 at once (default 3)
A label not yet started takes the first backend in --prefer (default v6e32,v6e8) with a free place; its driver then waits
for a slice of that type (no availability probe). A label that cannot start now is passed over, so it never blocks a label
the other backend could take. Drivers start detached under setsid with --cap inf:
  label    sft-<family>-lr<lr:.0e>-ep<k>  (family = the experiment without 'olmicro27b-sft-': b20k, science, full, ...;
           the us-east5 v6e-8 evals use the same form, e.g. sft-b20k-lr4e-05-ep1)
  ckpt     gs://rebecca_central1/olmicro-label-budget/sft/<run>/checkpoints/<update x mpu>/model_params
  protocol the math protocol (label-budget/eval/protocol.json, olmicro-label-budget-math-v1); families with 'science'
           in their name get the OLMicro science protocol (OLMICRO_EVAL_DATA=<analysis>/olmicro-eval/science-data)
  prefix   gs://rebecca_central1/olmicro-label-budget/eval/<protocol sha256[:12]>-v6e32/<label> (v6e-32 prefixes are
           keyed apart from v6e-8 ones; mh_eval refuses a prefix written under other inputs); on v6e8 the same without
           '-v6e32', i.e. .../eval/<protocol sha256[:12]>/<label>, the layout of the us-east5 v6e-8 evals
  out dir  v6e32: <analysis>/olmicro-evalmh/<label>/, v6e8: <analysis>/olmicro-evalmh/v6e8/<label>/ (driver.log,
           state.json, result.txt, driver.stdout, .driver-pid)
The ledger (<analysis>/olmicro-evalmh/auto-ledger.json) makes it idempotent across restarts: a label is marked running
before its driver starts, and whether that driver lives is read from the lock held on its out dir (driver.lock), not
from a pid: mh_eval_driver.py takes it itself; eval_driver.py is started through `mh_auto_eval.py --locked-exec`, which
takes it and execs the driver in the same process. Ledger entries from before the backends were added are v6e32 once
launched; unlaunched ones get a backend at their first launch. A driver that exited without EVAL_DONE in its result.txt (rotated away at each launch) is relaunched on the
same out dir and prefix (the driver recovers its open claim, and the eval resumes from the shards and parts in the
prefix) up to --max-launches times in all, then marked failed. A label whose driver left a claim open (state.json) after
EVAL_DONE or at the launch limit, or stopped on an unknown claim outcome, is marked stuck and keeps its slot until a person
sets its ledger status to retry or failed. One line per action goes to <analysis>/olmicro-evalmh/auto.log.
No Cloud Storage call is made here: the drivers' own checks and the TPU hosts do the bucket work.

--region us-east5 (2026-12-13) does the same for the us-east5 SFT supervisors (<experiment>-us-east5), with
rebecca_east5 prefixes and checkpoints, us-east5 slices, and its own ledger, log and out dirs under
<analysis>/olmicro-evalmh/east5/; --families limits it to some experiments (e.g. b20k-r075,b20k-r100).

--labels-file FILE --base DIR (2026-12-14, the base-model difficulty labels of the B=20K SFT problems: user 'All 20K x 4'
in the OLMicro SFT-vs-RL coordinator session): the labels come from FILE ({"labels": [{"label", "ckpt", "data"}, ...]},
label-budget/eval/build_difficulty_protocol.py writes it) instead of the SFT supervisors, each with its own protocol
directory (OLMICRO_EVAL_DATA=data); ledger, log, lock and out dirs live under DIR, which must not be a region's default,
so this watcher never shares a ledger with a supervisor watcher. Everything else (backends, training first, parking,
moves, relaunches) is as above.

  mh_auto_eval.py [--region us-central1] [--families F,...]
                  [--max-concurrent-v6e32 2] [--max-concurrent-v6e8 3] [--prefer v6e32,v6e8] [--max-launches 4]
                  [--skip LABEL,...] [--once] [--dry-run]       (--max-concurrent: the old name of --max-concurrent-v6e32)
                  [--move-after-h 2]
--move-after-h (2026-12-13): a v6e-8 label whose live driver holds no claim and has had no slice for that many hours
moves to v6e-32 when a v6e-32 place is free and the harness snapshot shows an idle v6e-32 in the region. Its driver is
asked to stop at a safe point (OUT_DIR/RETIRE, rl_driver.RETIRE: no claim open, no claim call running), and once it
has, the entry is rebound to the v6e-32 prefix and out dir with its launch count kept. 0 turns it off. One move at a
time, never while yielding to RL-Zero, and never for a label whose relaunch could not start (skipped, outside
--families, at --max-launches, protocol changed).
"""
import argparse
import calendar
import fcntl
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
LB = REPO / 'experiments' / 'olmicro' / 'label-budget'
AN = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis'
STAGE = AN / 'olmicro-rl' / 'bundle'
BASE = AN / 'olmicro-evalmh'
REGION, BUCKET = 'us-central1', 'rebecca_central1'
# --region: the SFT supervisors of that region, its bucket, and its own ledger, log and out dirs (us-east5 added
# 2026-12-13 for the r-sweep SFTs r075/r100, whose epoch checkpoints had no auto-eval; the user: 'make sure those
# experiments are done'). us-central1 keeps the original paths.
REGIONS = {'us-central1': ('rebecca_central1', AN / 'olmicro-evalmh'),
           'us-east5': ('rebecca_east5', AN / 'olmicro-evalmh' / 'east5')}


def set_region(region):
  global REGION, BUCKET, BASE   # pylint: disable=global-statement
  BUCKET, BASE = REGIONS[region]
  REGION = region
MATH_PROTO = LB / 'eval' / 'protocol.json'
SCIENCE_DATA = AN / 'olmicro-eval' / 'science-data'
EXP_PREFIX = 'olmicro27b-sft-'
POLL_S = 300
DRIVER_LOCK = 'driver.lock'   # mh_eval_driver.DRIVER_LOCK
LOCK_GRACE_S = 120
# the two backends a label can run on, one per label for its whole life (their prefixes differ by design):
#   v6e32  mh_eval_driver.py on a us-central1 v6e-32 (one engine over 32 chips), prefix .../eval/<sha12>-v6e32/<label>
#   v6e8   eval_driver.py on a us-central1 v6e-8 (the single-host eval, unchanged), prefix .../eval/<sha12>/<label>, the
#          layout of the existing us-east5 / europe-west4 v6e-8 evals (user 2026-12-06 'request three v6e-8 in
#          us-central1-b and have them run auto-eval also')
BACKENDS = ('v6e32', 'v6e8')


def prefix(backend, sha12, label):
  tag = {'v6e32': f'{sha12}-v6e32', 'v6e8': sha12}[backend]
  return f'gs://{BUCKET}/olmicro-label-budget/eval/{tag}/{label}'


def out_dir_for(backend, label):
  return BASE / label if backend == 'v6e32' else BASE / backend / label


def adopt_legacy(e):
  """Ledger entries written before backends existed were all v6e-32 launches (or not launched yet)."""
  if 'backend' not in e:
    e['backend'] = 'v6e32' if e.get('launches', 0) > 0 or e.get('status') != 'pending' else None


def locked_exec(lock_path, cmd):
  """Take LOCK_PATH (non-blocking) and exec CMD in this process, the lock's fd inherited across the exec: the lock lives
  exactly as long as the command's own process (eval_driver.py takes no lock of its own; its children are started with
  close_fds and do not hold it). Returns 75 when another driver holds it."""
  fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT, 0o644)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    print(f'another driver holds {lock_path}', file=sys.stderr, flush=True)
    return 75
  os.set_inheritable(fd, True)
  os.execv(cmd[0], cmd)
  return 1   # not reached


LOG_NAME = 'auto.log'


def log(msg):
  line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
  print(line, flush=True)
  with open(BASE / LOG_NAME, 'a') as f:
    f.write(line + '\n')


def proto_sha12(path):
  return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:12]


def family_of(experiment):
  if not experiment.startswith(EXP_PREFIX) or len(experiment) == len(EXP_PREFIX):
    raise ValueError(f'not an OLMicro SFT experiment: {experiment!r}')
  return experiment[len(EXP_PREFIX):]


def saved_epochs(run):
  """[(epoch, update, maxtext step)] of a run's saved epoch checkpoints, from the supervisor's record only."""
  steps, mpu = run.get('save_steps'), run.get('mpu')
  if not steps or not isinstance(mpu, int) or mpu <= 0:
    return []
  out = []
  for k, u in enumerate((int(x) for x in str(steps).split(',') if x.strip()), 1):
    final = run.get('updates') is not None and u >= int(run['updates'])
    saved = run.get('status') == 'DONE' if final else int(run.get('step') or 0) >= u + 2
    if saved:
      out.append((k, u, u * mpu))
  return out


LABELS_FILE = None   # --labels-file: the labels to evaluate, instead of the SFT supervisors' epoch checkpoints
LABEL_RE = r'[A-Za-z0-9._-]+'
CKPT_RE = r'[A-Za-z0-9_:/.=-]+'


def file_candidates(path):
  """[dict(label, run, ckpt, data, sha12, epoch)] from a --labels-file. A malformed entry raises (the tick fails and
  logs it; nothing launches from a file it cannot read whole). run is the label (relaunchable's --families check is
  off in this mode)."""
  import re   # pylint: disable=import-outside-toplevel
  out, seen = [], set()
  for x in json.loads(pathlib.Path(path).read_text())['labels']:
    label, ckpt, data = x['label'], x['ckpt'], x['data']
    if not (isinstance(label, str) and re.fullmatch(LABEL_RE, label)) or label in seen:
      raise ValueError(f'bad or repeated label {label!r} in {path}')
    if not (isinstance(ckpt, str) and ckpt.startswith(f'gs://{BUCKET}/') and re.fullmatch(CKPT_RE, ckpt)):
      raise ValueError(f'{label}: checkpoint {ckpt!r} is not in gs://{BUCKET}')
    if not (isinstance(data, str) and data and (pathlib.Path(data) / 'protocol.json').is_file()
            and (pathlib.Path(data) / 'benchmarks.jsonl').is_file()):
      raise ValueError(f'{label}: data dir {data!r} lacks protocol.json or benchmarks.jsonl')
    seen.add(label)
    out.append(dict(label=label, run=label, epoch=None, ckpt=ckpt, data=data,
                    sha12=proto_sha12(pathlib.Path(data) / 'protocol.json')))
  return out


def candidates(runs_dir, families=None):
  """[dict(label, run, ckpt, data, sha12, epoch)] for every saved epoch checkpoint of REGION's SFT supervisors (only
  those of `families` when given); with --labels-file, that file's labels instead."""
  if LABELS_FILE is not None:
    return file_candidates(LABELS_FILE)
  out = []
  for status in sorted(pathlib.Path(runs_dir).glob(f'{EXP_PREFIX}*-{REGION}/supervisor-status.json')):
    experiment = status.parent.name[:-len(f'-{REGION}')]
    try:
      fam = family_of(experiment)
      if families and fam not in families:
        continue
      runs = json.loads(status.read_text()).get('runs', {})
    except (ValueError, OSError) as e:   # a status file being rewritten: next poll
      log(f'skip {status}: {e!r}')
      continue
    science = 'science' in fam
    sha = proto_sha12(SCIENCE_DATA / 'protocol.json' if science else MATH_PROTO)
    for name, run in sorted(runs.items()):
      if not name.startswith(f'{experiment}-lr') or run.get('lr') is None:
        continue
      for k, _, mt_step in saved_epochs(run):
        label = f"sft-{fam}-lr{float(run['lr']):.0e}-ep{k}"
        out.append(dict(label=label, run=name, epoch=k,
                        ckpt=f"gs://{BUCKET}/olmicro-label-budget/{run.get('output', 'sft')}/{name}/checkpoints/{mt_step}/model_params",
                        data=str(SCIENCE_DATA) if science else '', sha12=sha))
  return out


class Ledger:
  def __init__(self, path, read_only=False):
    self.path, self.read_only = pathlib.Path(path), read_only
    self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

  def save(self):
    if self.read_only:
      return
    tmp = self.path.with_name(self.path.name + '.tmp')
    tmp.write_text(json.dumps(self.d, indent=1, sort_keys=True))
    tmp.rename(self.path)


def driver_running(out_dir):
  """True while a driver holds OUT_DIR's lock (mh_eval_driver.py takes it for its whole life, and refuses to start while
  another holds it): no pid bookkeeping, so a watcher restart or pid reuse cannot mislead it."""
  f = pathlib.Path(out_dir) / DRIVER_LOCK
  if not f.exists():
    return False
  with open(f, 'a') as fh:
    try:
      fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
      return True
    fcntl.flock(fh, fcntl.LOCK_UN)
  return False


def open_claim(out_dir):
  """The driver's open Jobman claim recorded in OUT_DIR/state.json, else None."""
  try:
    return (json.loads((pathlib.Path(out_dir) / 'state.json').read_text()) or {}).get('open')
  except (OSError, ValueError):
    return None


def claim_unknown(out_dir):
  """The driver stopped on an ambiguous claim outcome (rl_driver.main exit 3: 'check Jobman for a claim named ...'),
  which leaves no open record: only a person can tell whether a claim exists. Also a claim attempt left in state.json
  whose claim helper had started (probe_driver.reconcile_claim_attempt settles it, or stops for a person). For a live
  driver that is an attempt in progress: not a safe point to park or move it either."""
  try:
    st = json.loads((pathlib.Path(out_dir) / 'state.json').read_text())
    if isinstance(st, dict) and (st.get('claiming') or {}).get('nonce'):
      return True
  except (OSError, ValueError, AttributeError):
    pass
  try:
    tail = (pathlib.Path(out_dir) / 'driver.log').read_text().splitlines()[-5:]
  except OSError:
    return False
  return any('check Jobman for a claim named' in l for l in tail)


def result_line(out_dir):
  try:
    return (pathlib.Path(out_dir) / 'result.txt').read_text().strip()
  except OSError:
    return ''


def launch(e, out_dir):
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / RETIRE).unlink(missing_ok=True)   # a leftover retire request must never stop this new driver
  r = out_dir / 'result.txt'
  if r.exists():   # a result from an earlier launch must never count for this one
    r.rename(out_dir / f'result.txt.prev-{int(time.time())}')
  env = dict(os.environ)
  env.pop('OLMICRO_EVAL_DATA', None)
  if e['data']:
    env['OLMICRO_EVAL_DATA'] = e['data']
  args = [str(STAGE), str(out_dir), '--label', e['label'], '--ckpt', e['ckpt'], '--eval-out', e['out'],
          '--region', REGION, '--cap', 'inf', '--max-wait-h', 'inf']
  if e['backend'] == 'v6e32':
    cmd = [sys.executable, str(HERE / 'mh_eval_driver.py'), *args]
    if e.get('sha12'):   # the driver re-checks the protocol it will stage against the prefix's name at its launch
      cmd += ['--protocol-sha12', e['sha12']]
  elif e['backend'] == 'v6e8':   # the unchanged single-host driver, under this file's lock-and-exec
    cmd = [sys.executable, str(HERE / 'mh_auto_eval.py'), '--locked-exec', str(out_dir / DRIVER_LOCK), '--',
           sys.executable, str(HERE / 'eval_driver.py'), *args, '--accs', 'v6e-8']
  else:
    raise ValueError(f"{e['label']}: no backend")
  with open(out_dir / 'driver.stdout', 'a') as f:
    p = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
  try:   # bookkeeping only: once spawned, the driver counts as launched whatever happens here (Codex c20261206-020652)
    (out_dir / '.driver-pid').write_text(f'{p.pid}\n')
  except OSError:
    pass
  return p


ACTIVE = ('running', 'stuck')   # both hold (or may hold) a slice: they count against their backend's limit
RETIRE = 'RETIRE'        # rl_driver.RETIRE: the driver stops at its next safe point (no claim, no claim call running)
RETIRE_MAX_S = 3600      # a driver that has not stopped by then keeps running: the request is withdrawn
SNAPSHOT_MAX_AGE_S = 1800
LISTING_MAX_AGE_S = 3600   # the harness lists the fleet every 30 min
LOG_END = ' released ', ' ended: '


def waiting_since(e):
  """When a running label's driver last stopped holding a slice: the last claim release/end line of its driver.log,
  never before the label's latest launch (an earlier driver's lines on a reused out dir do not count)."""
  launched = float(e.get('launched') or time.time())
  try:
    lines = (pathlib.Path(e['out_dir']) / 'driver.log').read_text(errors='replace').splitlines()
  except OSError:
    lines = []
  for line in reversed(lines):
    if any(m in line for m in LOG_END):
      try:
        return max(launched, float(calendar.timegm(time.strptime(line.split(' ', 1)[0], '%Y-%m-%dT%H:%M:%SZ'))))
      except ValueError:
        break
  return launched


def state_says_no_claim(out_dir):
  """True when OUT_DIR/state.json reads as a dict whose "open" is null, or does not exist (the driver never recorded a
  claim); False when it is unreadable or names a claim."""
  try:
    d = json.loads((pathlib.Path(out_dir) / 'state.json').read_text())
  except FileNotFoundError:
    return True
  except (OSError, ValueError):
    return False
  return isinstance(d, dict) and 'open' in d and d['open'] is None


def idle_v6e32(region, min_idle_s=0):
  """Names of the v6e-32 TPUs in REGION that the harness watcher's last snapshot (local file, at most
  SNAPSHOT_MAX_AGE_S old, its fleet listing at most LISTING_MAX_AGE_S old, its board read without error) shows READY,
  healthy, unclaimed and not assigned to an ACTIVE experiment. [] without such evidence: a free place in this ledger
  alone is not a free TPU (Codex c20261213-082612)."""
  hp = str(REPO / 'harness')
  try:
    sys.path.insert(0, hp)
    try:
      from hxlib import store as hstore  # pylint: disable=import-outside-toplevel
      snap = json.loads((hstore.state_dir(hstore.config()) / 'snapshot.json').read_text())
    finally:
      if hp in sys.path:
        sys.path.remove(hp)
    now = time.time()
    fl = snap.get('fleet') or {}
    if (now - float(snap['at']) > SNAPSHOT_MAX_AGE_S or now - float(fl['listed_at']) > LISTING_MAX_AGE_S
        or 'board' in (snap.get('errors') or {}) or 'fleet' in (snap.get('errors') or {})):
      return []
    failed = fl.get('errors') or {}
    return sorted(r['name'] for r in fl.get('rows', []) if r.get('use') == 'idle' and r.get('accelerator') == 'v6e-32'
                  and str(r.get('zone', '')).rsplit('-', 1)[0] == region and not r.get('owner')
                  and r.get('health') in (None, 'HEALTHY') and r.get('zone') not in failed
                  and (min_idle_s <= 0 or now - float(r.get('idle_since') or now) >= min_idle_s))
  except Exception:  # pylint: disable=broad-except   no readable evidence: no move
    return []


def relaunchable(e, label, args, skip, fams):
  """Whether a launch of this label could start now under this watcher's settings (not skipped, inside --families,
  under --max-launches, its protocol unchanged on disk)."""
  if label in skip or e['launches'] >= args.max_launches:
    return False
  if fams and not any(str(e.get('run', '')).startswith(f'{EXP_PREFIX}{f}-lr') for f in fams):
    return False
  try:
    return proto_sha12(pathlib.Path(e['data']) / 'protocol.json' if e['data'] else MATH_PROTO) == e['sha12']
  except OSError:
    return False


def acknowledged(e):
  """Whether the label's driver.log already ends with the answer to its current retire request."""
  try:
    last = (pathlib.Path(e['out_dir']) / 'driver.log').read_text(errors='replace').rstrip().splitlines()[-1]
  except (OSError, IndexError):
    return False
  return f" STOP retire: {e['retiring']:.0f} " in f' {last} '


def settle_retiring(ledger, alive, args, skip, fams):
  """Moves on labels asked to retire (request_retire): still running, wait (withdraw the request after RETIRE_MAX_S);
  stopped with 'STOP retire' as its last log line and state.json saying no claim, rebind it to v6e-32 as a retry
  (new prefix and out dir, launch count kept: the v6e-8 shards stay behind); stopped any other way, leave it to the
  usual settlement (a claim left open is recovered on v6e-8 as before). Runs before that settlement, so a retired
  driver's exit is never read as a failed launch."""
  now = time.time()
  for label, e in sorted(ledger.d.items()):
    # a withdrawn request is still answered if the driver read its token just before the withdrawal (Codex
    # c20261213-084750): its exit is settled here too, once
    late = (not e.get('retiring') and e.get('retire_withdrawn') and e['status'] == 'running'
            and e.get('retire_withdrawn') >= (e.get('launched') or 0) and not alive(e['out_dir']))
    if not e.get('retiring') and not late:
      continue
    rf = pathlib.Path(e['out_dir']) / RETIRE
    if not late and e['status'] == 'running' and alive(e['out_dir']):
      if acknowledged(e):
        continue   # answered and stopping: never withdrawn now (Codex c20261213-084418)
      if now - e['retiring'] > RETIRE_MAX_S:   # e.g. a driver from before RETIRE: not asked again until relaunched
        rf.unlink(missing_ok=True)
        e['retire_withdrawn'] = e.pop('retiring')
        log(f'move {label}: its v6e-8 driver did not stop within {RETIRE_MAX_S // 60} min; request withdrawn')
      continue
    rf.unlink(missing_ok=True)
    token = f"STOP retire: {(e.pop('retiring', None) or e.pop('retire_withdrawn')):.0f} "
    try:
      last = (pathlib.Path(e['out_dir']) / 'driver.log').read_text(errors='replace').rstrip().splitlines()[-1]
    except (OSError, IndexError):
      last = ''
    if e.pop('retire_kind', None) == 'park':   # training first: back to retry on the same backend and prefix
      if e['status'] == 'running' and f' {token}' in f' {last} ' and state_says_no_claim(e['out_dir']) and not \
          claim_unknown(e['out_dir']):
        e.update(status='retry', pid=None, launches=max(0, e['launches'] - 1), parked_at=now)
        log(f'parked {label}: its v6e-32 driver stopped without a claim while training waits; retry later on the '
            'same prefix (launch refunded)')
      elif not late:
        log(f'park {label}: its driver stopped otherwise ({last[-160:] or "no log"}); settled as usual')
      continue
    # the last line must answer this request (its token), not an earlier one; the relaunch must be possible now
    if (e['status'] == 'running' and f' {token}' in f' {last} ' and state_says_no_claim(e['out_dir'])
        and not claim_unknown(e['out_dir']) and relaunchable(e, label, args, skip, fams)):
      old = e['out']
      e.update(backend='v6e32', out=prefix('v6e32', e['sha12'], label), out_dir=str(out_dir_for('v6e32', label)),
               status='retry', pid=None, moved_from=old, moved_at=now)
      log(f'moved {label} from v6e-8 to v6e-32: {old} -> {e["out"]} (launch {e["launches"]} so far; the v6e-8 shards '
          'stay behind)')
    elif not late:
      log(f'move {label}: its driver stopped otherwise ({last[-160:] or "no log"}); settled as usual')
  ledger.save()


def request_retire(ledger, args, active, limit, yielding, alive, skip, fams, idle=idle_v6e32):
  """Asks one v6e-8 label's driver to stop (OUT_DIR/RETIRE) so it can move to v6e-32, when all of these hold (user
  2026-12-13 'there should be no idle slices'; four evals waited hours to days on preempted v6e-8s while v6e-32s sat
  idle): --move-after-h > 0; no other move under way; not yielding to RL-Zero; a v6e-32 place free in this ledger and an
  idle v6e-32 TPU in the region (harness snapshot); the driver alive, holding no claim and without a slice for
  --move-after-h hours; and its relaunch possible (not skipped, inside --families, under --max-launches, protocol
  unchanged). The driver stops itself at a safe point (rl_driver.RETIRE); settle_retiring does the rest."""
  hours = getattr(args, 'move_after_h', 0) or 0
  if (hours <= 0 or args.dry_run or yielding or active['v6e32'] >= limit['v6e32']
      or any((e.get('retiring') and e.get('retire_kind') != 'park') or (e.get('moved_from') and e['status'] in ('pending', 'retry')
                                   and relaunchable(e, l, args, skip, fams))
             for l, e in ledger.d.items())):
    return   # one move at a time, until the moved label has launched on v6e-32
  if any(e['status'] == 'retry' and e.get('out_dir') and open_claim(e['out_dir']) for e in ledger.d.values()):
    return   # a claim recovery is queued: it goes first, and a reserve must not hold it back (Codex c20261213-084418)
  now = time.time()
  for label, e in sorted(ledger.d.items()):
    if e.get('backend') != 'v6e8' or e['status'] != 'running' or not e.get('out_dir'):
      continue
    if (e.get('retire_withdrawn') or 0) >= (e.get('launched') or 0):
      continue   # this driver did not stop when asked: not asked again until it is relaunched
    if not relaunchable(e, label, args, skip, fams) or now - waiting_since(e) < hours * 3600:
      continue
    # no claim recorded (a driver that never found a slice has no state.json yet); the driver checks again itself
    no_state = not (pathlib.Path(e['out_dir']) / 'state.json').exists()
    if not alive(e['out_dir']) or not (no_state or state_says_no_claim(e['out_dir'])) or claim_unknown(e['out_dir']):
      continue
    tpus = idle(REGION)
    if not tpus:
      return
    e['retiring'] = float(int(now))   # its token: the driver echoes it in 'STOP retire: <token>'
    e['retire_kind'] = 'move'
    ledger.save()   # the ledger first: a RETIRE file the ledger does not know about is removed at the next launch
    rf = pathlib.Path(e['out_dir']) / RETIRE   # published whole (rename): the driver never reads a half-written token
    tmp = rf.with_name(RETIRE + '.tmp')
    tmp.write_text(f'{e["retiring"]:.0f} mh_auto_eval: move to v6e-32\n')
    tmp.rename(rf)
    log(f'move {label}: no slice for {(now - waiting_since(e)) / 3600:.1f} h on v6e-8 while v6e-32 {tpus[:3]} idle; '
        'asked its driver to stop at its next safe point')
    return


PARK_COOLDOWN_S = 1800   # a parked label is not relaunched sooner: damps park/relaunch churn when training flaps


def publish_retire(e, why):
  """Writes OUT_DIR/RETIRE whole (rename) with the label's token first, so the driver never reads half a token."""
  rf = pathlib.Path(e['out_dir']) / RETIRE
  tmp = rf.with_name(RETIRE + '.tmp')
  tmp.write_text(f'{e["retiring"]:.0f} {why}\n')
  tmp.rename(rf)


def park_waiting(ledger, alive):
  """Training first (user 2026-12-13: evals use the slots left after training): while training in REGION waits, asks
  every live v6e-32 eval driver that holds no claim (between preemption and its next claim, or never placed) to stop
  at its next safe point (OUT_DIR/RETIRE, as request_retire). Otherwise such a driver re-claims the next freed slice
  ahead of the waiting training (Codex c20261213-140902 finding 3). settle_retiring turns the stop into a retry on the
  same backend and prefix (saved shards kept) with the launch refunded; the launch gate holds it while training waits.
  A driver that holds a claim is never asked."""
  now = time.time()
  for label, e in sorted(ledger.d.items()):
    if (e.get('retiring') and e.get('retire_kind') == 'park' and e['status'] == 'running' and e.get('out_dir')
        and not (pathlib.Path(e['out_dir']) / RETIRE).exists() and alive(e['out_dir'])):
      publish_retire(e, f'mh_auto_eval: training waits in {REGION}')   # a write cut short before (Codex c20261213-141703)
      continue
    if e.get('backend') != 'v6e32' or e['status'] != 'running' or not e.get('out_dir') or e.get('retiring'):
      continue
    if (e.get('retire_withdrawn') or 0) >= (e.get('launched') or 0):
      continue   # this driver did not stop when asked before: not asked again until it is relaunched
    no_state = not (pathlib.Path(e['out_dir']) / 'state.json').exists()
    if not alive(e['out_dir']) or not (no_state or state_says_no_claim(e['out_dir'])) or claim_unknown(e['out_dir']):
      continue
    e['retiring'] = float(int(now))
    e['retire_kind'] = 'park'
    ledger.save()   # the ledger first, as request_retire
    publish_retire(e, f'mh_auto_eval: training waits in {REGION}')
    log(f'park {label}: training waits in {REGION}; asked its v6e-32 driver (no claim held) to stop at its next safe '
        'point')


def rl_driver_out(pid):
  """The OUT argument of a `python [opts] .../rl_driver.py STAGE OUT ...` process, resolved against its cwd, or None
  (the same parse as label-budget/sft/supervise_sft.py)."""
  try:
    argv = pathlib.Path('/proc', pid, 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
    cwd = os.readlink(f'/proc/{pid}/cwd')
  except OSError:
    return None
  if not argv or not os.path.basename(argv[0]).startswith('python'):
    return None
  for k in range(1, min(len(argv), 4)):   # the script, after up to two interpreter options (e.g. -u, -I)
    if os.path.basename(argv[k]) == 'rl_driver.py':
      try:
        return os.path.realpath(os.path.join(cwd, argv[k + 2])) if len(argv) > k + 2 else None
      except (OSError, ValueError):
        return None
    if not argv[k].startswith('-'):
      return None
  return None


def rl_waiting(outs):
  """True when a live rl_driver.py with one of these out dirs holds no claim (state.json "open": null, or no state.json
  yet). --yield-to (user 2026-12-07 'we want to finish rl-zero for olmicro 2.7b first'): while one waits, no new v6e-32
  eval starts, so a freed v6e-32 goes to RL-Zero; eval drivers already launched keep running."""
  waiting = []
  for out in outs:
    try:
      d = json.loads(pathlib.Path(out, 'state.json').read_text())
      if not isinstance(d, dict) or 'open' not in d or d['open'] is not None:
        continue
    except FileNotFoundError:
      pass
    except Exception:  # pylint: disable=broad-except
      continue
    waiting.append(out)
  if not waiting:
    return False
  try:
    pids = [d.name for d in pathlib.Path('/proc').iterdir() if d.name.isdigit()]
  except OSError:
    return False
  live = {rl_driver_out(pid) for pid in pids}
  return any(out in live for out in waiting)


def _script(pid):
  """Basename of the script a live python process runs (after interpreter options such as -u / -I), else None."""
  try:
    argv = pathlib.Path('/proc', str(pid), 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
  except OSError:
    return None
  if not argv or not os.path.basename(argv[0]).startswith('python'):
    return None
  k = 1
  while k < len(argv) and k <= 3 and argv[k].startswith('-'):
    k += 1
  return os.path.basename(argv[k]) if k < len(argv) else None


def training_waiting(region):
  """How many training jobs in `region` wait for a v6e-32: live rl_driver.py drivers holding no claim, plus OLMicro SFT
  supervisors in PENDING_CAPACITY (rl_auto_eval.waiting_for). Eval drivers (mh_eval_driver.py, eval_driver.py) are not
  counted. User 2026-12-13: evals use the slots left after training is assigned, so while training waits no new v6e-32
  eval starts here; eval drivers already launched keep running."""
  import rl_auto_eval as ra  # pylint: disable=import-outside-toplevel
  try:
    pids = [d.name for d in pathlib.Path('/proc').iterdir() if d.name.isdigit()]
  except OSError:
    pids = []
  return ra.waiting_for(region, 'v6e-32', pids=[p for p in pids if _script(p) == 'rl_driver.py'])


TRAIN_YIELD_IDLE_S = 1800   # a v6e-32 idle this long while training "waits": that waiter is not claiming (Codex)


def long_idle_v6e32(region):
  return idle_v6e32(region, min_idle_s=TRAIN_YIELD_IDLE_S)


def tick(ledger, args, popen=launch, alive=driver_running, rl_wait=rl_waiting, idle=idle_v6e32,
         train_wait=None, idle_long=None):
  """One pass: settle finished drivers, register new checkpoints, launch up to the concurrency limit. 'stuck' labels (a
  claim may still be open, or the claim outcome is unknown) keep their slot until a person sets them to 'retry' or
  'failed' in the ledger."""
  children = getattr(tick, 'children', {})
  tick.children = children
  for p in list(children.values()):
    p.poll()                           # reap drivers this process started
  skip = {s for s in args.skip.split(',') if s}
  for e in ledger.d.values():
    adopt_legacy(e)
  fams = {f for f in getattr(args, 'families', '').split(',') if f}
  if not args.dry_run:   # a dry run never touches a driver's files
    settle_retiring(ledger, alive, args, skip, fams)
  for label, e in sorted(ledger.d.items()):
    if e['status'] != 'running':
      continue
    if e.get('retiring') or (e.get('retire_withdrawn') or 0) >= (e.get('launched') or float('inf')):
      continue   # its exit is settle_retiring's, next tick at the latest (Codex c20261213-084943)
    # a driver takes its lock within seconds of its start: a fresh launch without the lock is not yet a dead one
    if alive(e['out_dir']) or time.time() - e.get('launched', 0) < LOCK_GRACE_S:
      continue
    res, claim = result_line(e['out_dir']), open_claim(e['out_dir'])
    if claim_unknown(e['out_dir']):
      e.update(status='stuck', result=res[:600])
      log(f'STUCK {label}: its driver stopped on an unknown claim outcome; check Jobman (out dir {e["out_dir"]})')
    elif res.startswith(f'EVAL_DONE label={label} ') and not claim:
      e.update(status='done', finished=time.time(), result=res[:600])
      log(f'done {label}: {res[:300]}')
    elif res.startswith(f'EVAL_DONE label={label} '):
      e.update(status='stuck', result=res[:600])
      log(f"STUCK {label}: evaluated, but claim {claim.get('name')} is still open; rerun its driver or check Jobman")
    elif e['launches'] >= args.max_launches:
      e.update(status='stuck' if claim else 'failed', finished=time.time(), result=res[:600])
      log(f"{'STUCK' if claim else 'FAILED'} {label} after {e['launches']} launches; needs a person "
          f"(out dir {e['out_dir']}{', claim ' + str(claim.get('name')) + ' open' if claim else ''}): {res[:200]}")
    else:
      e.update(status='retry', result=res[:600])
      log(f'driver for {label} exited without EVAL_DONE ({res[:160] or "no result"}); will relaunch')
  ledger.save()
  cands = candidates(LB / 'runs', fams or None)
  for c in cands:
    if c['label'] in ledger.d:
      if ledger.d[c['label']]['ckpt'] != c['ckpt']:   # e.g. two learning rates that print alike: never conflate them
        log(f"label {c['label']} already names {ledger.d[c['label']]['ckpt']}; not {c['ckpt']}")
      continue
    if c['label'] in skip:
      continue
    ledger.d[c['label']] = dict(c, status='pending', launches=0, backend=None, out=None, out_dir=None, found=time.time())
    log(f"new checkpoint {c['label']}: {c['ckpt']}")
  ledger.save()
  limit = {'v6e32': args.max_concurrent_v6e32, 'v6e8': args.max_concurrent_v6e8}
  yield_to = [os.path.realpath(x.strip()) for x in getattr(args, 'yield_to', '').split(',') if x.strip()]
  try:   # RL-Zero first: no new v6e-32 eval while an RL-Zero driver waits for a slice (checked per label below)
    yielding = bool(yield_to) and rl_wait(yield_to)
  except Exception as ex:  # pylint: disable=broad-except
    yielding = False
    log(f'RL-Zero wait check failed ({ex!r}); not yielding this tick')
  valve = None   # with training waiting: how many new v6e-32 evals the long-idle slices allow this tick
  train_hold = False
  try:   # training first (user 2026-12-13): no new v6e-32 eval while an SFT or RL job in this region waits
    n = (train_wait or training_waiting)(REGION)
    # a waiter that leaves a v6e-32 idle for TRAIN_YIELD_IDLE_S is not claiming (a paused experiment's supervisor, a
    # pin to another type): then evals may take it, so no slice stays idle behind a false waiter (Codex c20261213-140902)
    stale = (idle_long or long_idle_v6e32)(REGION) if n else []
    if n and not stale:
      yielding = train_hold = True
    elif n and not yielding:
      valve = len(stale)   # at most one new v6e-32 eval per long-idle slice (Codex c20261213-141210)
    if (n, bool(stale)) != getattr(tick, 'train_yield', (0, False)):
      log(f'{n} training job(s) in {REGION} wait for a v6e-32; ' + (
          f'not yielding: {stale[0]} idle {TRAIN_YIELD_IDLE_S // 60}+ min' if stale else 'no new v6e-32 eval') if n
          else f'no training waits in {REGION}')
    tick.train_yield = (n, bool(stale))
  except Exception as ex:  # pylint: disable=broad-except
    log(f'training wait check failed ({ex!r}); not yielding to training this tick')
  if train_hold and not args.dry_run:
    park_waiting(ledger, alive)
  active = {b: sum(1 for e in ledger.d.values() if e.get('backend') == b and e['status'] in ACTIVE) for b in BACKENDS}
  request_retire(ledger, args, active, limit, yielding, alive, skip, fams, idle)
  prefer = [b for b in args.prefer.split(',') if b]
  current = {c['label']: c for c in cands}
  # queue order: retries first, then by discovery; a label that cannot start on its backend now is passed over, so it
  # never blocks labels the other backend could take
  # a retry whose last driver left a claim open goes first (its relaunch recovers that claim's slice; Codex
  # c20261213-083408), then a label moved off v6e-8, then other retries; the limits hold for all of them
  recover = {l for l, e in ledger.d.items() if e['status'] == 'retry' and e.get('out_dir') and open_claim(e['out_dir'])}
  # a retire request outstanding holds one v6e-32 place for the label it will move (Codex c20261213-084025)
  # a park holds none: its driver is still running and counted (Codex c20261213-141703)
  if any(e.get('retiring') and e.get('retire_kind') != 'park' for e in ledger.d.values()) and not recover:
    active['v6e32'] += 1
  for label, e in sorted(ledger.d.items(), key=lambda kv: (kv[0] not in recover, not kv[1].get('moved_from'),
                                                           kv[1]['status'] != 'retry', kv[1].get('found', 0), kv[0])):
    if all(active[b] >= limit[b] for b in BACKENDS):
      break
    if e['status'] not in ('pending', 'retry') or label in skip:
      continue
    if e['status'] == 'retry' and label not in recover and time.time() - (e.get('parked_at') or 0) < PARK_COOLDOWN_S:
      continue   # parked for training a short while ago (Codex c20261213-141703); a claim recovery never waits
    # --families governs launches too, not only discovery: a ledger entry from an earlier, wider scan stays parked
    # (Codex c20261213-081557)
    # an entry whose last driver left a claim open is still relaunched (that recovers the claim) whatever its family
    if fams and not any(str(e.get('run', '')).startswith(f'{EXP_PREFIX}{f}-lr') for f in fams) and not (
        e['out_dir'] and open_claim(e['out_dir'])):
      continue
    b = e['backend'] or next((x for x in prefer if active[x] < limit[x] and not (yielding and x == 'v6e32')), None)
    if b is None or active[b] >= limit[b]:
      continue
    c = current.get(label)
    sha, data = (c['sha12'], c['data']) if c else (e['sha12'], e['data'])
    if e['status'] == 'retry' and e['launches'] >= args.max_launches:   # e.g. the limit was lowered on a restart
      claim = open_claim(e['out_dir'])
      e.update(status='stuck' if claim else 'failed')
      ledger.save()
      log(f"{e['status'].upper()} {label}: at the launch limit ({e['launches']}){' with a claim open' if claim else ''}")
      if claim:
        active[b] += 1
      continue
    if e['backend']:   # bound at its first launch: its prefix (and saved shards) never move
      # its own data dir and protocol hash too (a changed --labels-file entry must not rebind them; Codex
      # c20261213-232301)
      want, data, sha = e['out'], e['data'], e['sha12']
      # the protocol on disk now (not the supervisor scan, which may lack this checkpoint or be unreadable)
      try:
        now = proto_sha12(pathlib.Path(e['data']) / 'protocol.json' if e['data'] else MATH_PROTO)
      except OSError as ex:
        now = f'unreadable ({ex!r})'
      if now != e['sha12']:   # the protocol changed since: its prefix's inputs no longer match
        e.update(status='stuck')
        ledger.save()
        log(f"STUCK {label}: the protocol changed ({e['sha12']} -> {now}) after its first launch on {b} "
            f"(prefix {e['out']}); needs a person")
        active[b] += 1
        continue
    else:
      want = prefix(b, sha, label)
    # a v6e-32 label waits while RL-Zero does, unless its last driver left a claim open: relaunching recovers that
    # claim (and its slice), where holding back would strand it (Codex c20261206-182104). Known gap (c20261206-182357):
    # after releasing that claim the relaunched driver asks for a fresh slice and can race RL-Zero for it, as every eval
    # did before --yield-to; rare (a driver must die with its claim open), accepted
    if yielding and b == 'v6e32' and not (e['out_dir'] and open_claim(e['out_dir'])):
      continue
    if valve is not None and b == 'v6e32' and not (e['out_dir'] and open_claim(e['out_dir'])):
      if valve <= 0:
        continue
      valve -= 1
    if args.dry_run:
      log(f"would launch {label} on {b} ({e['ckpt']} -> {want}{', science protocol' if data else ''})")
      active[b] += 1
      continue
    # recorded before the start: a watcher that dies right after the start finds 'running' on this backend, and the
    # driver's lock (not a pid) tells whether it lives; the backend and prefix stay the label's for good
    # a label's first launch sets its out dir from its backend (a pre-backend ledger entry carries a v6e-32 one: ignored)
    e.pop('parked_at', None)   # a park's cooldown ends with this launch (Codex c20261213-142032)
    e.update(backend=b, out=want, data=data, sha12=sha,
             out_dir=e['out_dir'] if e['backend'] else str(out_dir_for(b, label)),
             status='running', pid=None, launches=e['launches'] + 1, launched=time.time())
    ledger.save()
    try:
      p = popen(e, pathlib.Path(e['out_dir']))
    except Exception as ex:  # pylint: disable=broad-except
      # nothing was spawned (launch() spawns last): counted against --max-launches; the other labels still get a turn. A
      # claim the previous driver left open keeps the place (stuck), so no other label takes its backend meanwhile.
      claim = open_claim(e['out_dir'])
      e.update(status='stuck' if claim else 'failed' if e['launches'] >= args.max_launches else 'retry',
               result=f'launch error: {ex!r}'[:600])
      if not claim:
        active[b] -= 1   # counted below as launched; give the place back
      ledger.save()
      log(f"launch of {label} on {b} failed ({ex!r}); now {e['status']}")
      active[b] += 1
      continue
    children[label] = p
    e.update(pid=p.pid)
    ledger.save()
    active[b] += 1
    log(f"launched {label} on {b} pid {p.pid} (launch {e['launches']}){' science protocol' if data else ''}: "
        f"{e['ckpt']} -> {e['out']}")


def main():
  if sys.argv[1:2] == ['--locked-exec']:   # the v6e-8 launch wrapper (see locked_exec)
    if len(sys.argv) < 5 or sys.argv[3] != '--':
      raise SystemExit('usage: mh_auto_eval.py --locked-exec LOCK -- CMD...')
    return locked_exec(sys.argv[2], sys.argv[4:])
  ap = argparse.ArgumentParser()
  ap.add_argument('--max-concurrent-v6e32', '--max-concurrent', type=int, default=2, dest='max_concurrent_v6e32',
                  help='v6e-32 evals at once (--max-concurrent: the old name)')
  ap.add_argument('--max-concurrent-v6e8', type=int, default=3)
  ap.add_argument('--prefer', default='v6e32,v6e8', help='backend order for a label not yet started on one')
  ap.add_argument('--max-launches', type=int, default=4, help='driver launches per label before it is marked failed')
  ap.add_argument('--move-after-h', type=float, default=2.0,
                  help='move a v6e-8 label to v6e-32 after this many hours without a slice, when a v6e-32 place is '
                       'free (0: never)')
  ap.add_argument('--skip', default='', help='labels never to launch, comma-separated')
  ap.add_argument('--yield-to', default='', help='rl_driver.py out dirs, comma-separated: while one of those drivers is '
                  'live and holds no claim, no new v6e-32 eval starts (v6e-8 evals still do)')
  ap.add_argument('--region', default='us-central1', choices=sorted(REGIONS),
                  help="whose SFT supervisors, bucket and ledger (us-east5: <analysis>/olmicro-evalmh/east5/)")
  ap.add_argument('--families', default='', help='only these experiment families (e.g. b20k-r075,b20k-r100), '
                  'comma-separated; all when empty')
  ap.add_argument('--labels-file', type=pathlib.Path, help='evaluate these labels (see the docstring) instead of '
                  "the SFT supervisors' checkpoints; needs --base")
  ap.add_argument('--base', type=pathlib.Path, help="ledger, log, lock and out dirs here (with --labels-file only; "
                  "not a region's default)")
  ap.add_argument('--once', action='store_true')
  ap.add_argument('--dry-run', action='store_true', help='log what would launch against the live ledger (read only); start and write nothing')
  args = ap.parse_args()
  if min(args.max_concurrent_v6e32, args.max_concurrent_v6e8) < 0 or args.max_launches < 1:
    ap.error('concurrency limits >= 0 and --max-launches >= 1')
  if not args.prefer or not set(args.prefer.split(',')) <= set(BACKENDS):
    ap.error(f'--prefer: a comma-separated subset of {BACKENDS}')
  if (args.labels_file is None) != (args.base is None):
    ap.error('--labels-file and --base go together')
  if args.labels_file is not None:
    if {f for f in args.families.split(',') if f}:
      ap.error('--families does not apply to --labels-file')
    if args.base.resolve() in {b.resolve() for _, b in REGIONS.values()}:
      ap.error(f"--base {args.base} is a region's default ledger dir")
  elif args.region != 'us-central1' and not {f for f in args.families.split(',') if f}:
    # us-east5 also holds older SFT supervisors whose checkpoints were evaluated on other prefixes: name the families
    ap.error(f'--region {args.region} needs --families (Codex c20261213-081557)')
  set_region(args.region)
  if args.labels_file is not None:
    global BASE, LABELS_FILE   # pylint: disable=global-statement
    BASE, LABELS_FILE = args.base.resolve(), args.labels_file.resolve()
    file_candidates(LABELS_FILE)   # a malformed file stops the start, not every tick
  BASE.mkdir(parents=True, exist_ok=True)
  if args.dry_run:   # a preview against the live ledger (read only, never saved), beside a running watcher
    global LOG_NAME   # pylint: disable=global-statement
    LOG_NAME = 'auto.dry-run.log'
    ledger = Ledger(BASE / 'auto-ledger.json', read_only=True)
  else:
    lock = open(BASE / 'auto.lock', 'w')   # one watcher at a time
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
      raise SystemExit(f'another mh_auto_eval.py holds {BASE / "auto.lock"}')   # pylint: disable=raise-missing-from
    (BASE / 'auto.pid').write_text(f'{os.getpid()}\n')
    ledger = Ledger(BASE / 'auto-ledger.json')
  log(f'start ({REGION}, {"labels " + str(LABELS_FILE) if LABELS_FILE else "families " + (args.families or "all")};max concurrent v6e-32 {args.max_concurrent_v6e32}, v6e-8 {args.max_concurrent_v6e8}, prefer {args.prefer}, '
      f'max launches {args.max_launches}'
      f"{', dry run' if args.dry_run else ''}; {len(ledger.d)} labels in the ledger)")
  while True:
    try:
      # a dry run probes no driver lock (a probe could race a starting driver) and takes every 'running' entry as alive
      tick(ledger, args, alive=(lambda o: True) if args.dry_run else driver_running)
    except Exception as e:  # pylint: disable=broad-except
      log(f'tick failed: {e!r}')
    if args.once or args.dry_run:   # a dry run's snapshot of the live ledger goes stale: one pass only
      return 0
    time.sleep(POLL_S)


if __name__ == '__main__':
  sys.exit(main())
