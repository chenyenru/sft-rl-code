#!/usr/bin/env python3
"""Auto-eval of the chart SFT learning-rate sweep (DESIGN.md stage 2a; user 2026-12-06: "for sft i meant sft for chart
reasoning. add that. and also do learning rate sweep and add autoeval."). Pattern: experiments/olmicro/tpu-parity/tools/
mh_auto_eval.py.

Every POLL_S seconds, for each training driver's OUT_DIR under runs/chart-sft/train/ (stage0-dev/driver.py with a
chart-sft/profiles/train-*.json profile), the committed checkpoints are read from that driver's own record,
OUT_DIR/checkpoints.json (written by the driver from the psft step's lines and from its claim-end read of the bucket
records; each entry is a checkpoint worker 0 saw committed and recorded create-once in the bucket). A checkpoint of the
plan (planned=) that no entry names is queued as well once the training finished, or once the index is unreconciled (a
claim-end read gave no answer, or none ran yet) and the training is PLANNED_MARGIN updates past it (the plan's last
update: once reached, reconciled or not): pexport's checks
(the record, Orbax's commit marker) decide. Each checkpoint not yet in the ledger gets ONE eval: a
stage0-dev/driver.py run with the eval profile (chart-sft/profiles/eval.json) on one us-central1-b v6e-64, steps setup,
pexport (export with stage 0's checks) and cserve (one TP4 engine per worker on the 1,000 dev rows and the 2,500 ChartQA
test rows). Drivers start detached (their own session) with --cap inf --max-wait-h inf:
  label     <train run, its first 24 characters>-<8 hex of the group and the whole run name>-<train key, 6 hex>-
            u<update, 5 digits>, e.g. cs-lr1e-5-9f0f12ab-0123ab-u00482 (a checkpoint of another training prefix, group
            included, is another eval; every run name the driver accepts gives one); the eval run (driver --run) is
            ce-<label>
  out dir   runs/chart-sft/eval/<label>/: the per-eval profile profile.json (extends eval.json, adds run and eval: the
            checkpoint's path, update, trainer step, the training run, its group, train key and learning rate),
            driver.log, state.json, result.txt, driver.stdout
  ledger    runs/chart-sft/eval/auto-ledger.json: idempotent across restarts. A label is marked running before its driver
            starts; whether that driver lives is read from the lock it holds on its out dir (driver.lock), never a pid.
  results   runs/chart-sft/eval/results.txt (rewritten from the ledger on every pass, so never a line twice): one line
            per finished eval, `EVAL label=... train_run=... update=... lr=...`
            plus the cserve result line's tokens (dev correct/total, format-valid, truncated, ChartQA relaxed accuracy,
            the checkpoint path and its metadata sha256, visual_protocol=: the sha256 of eval/visual_protocol.json as
            staged, 12 hex, also kept in the ledger row)
After a driver exits (its lock free; result.txt is rotated away at each launch, so only this launch's lines count):
  - state.json still holds an open claim (the driver left it, stopped on an unknown claim outcome, or was killed, e.g.
    by a reboot of this machine): STUCK. It keeps its place while the claim is open, and its driver is started again
    with --recover-only (every RECOVER_S times the tries, at most 6 h apart), which asks Jobman and ends the claim when
    it can (closed: nothing is sent; still open: the run's work is stopped and the claim released). Once no claim is
    open, the eval is settled below like any other. A claim the driver cannot end (it needs a person: see its
    driver.log) stays stuck;
  - an S0_DONE line of the cserve step: done (results.txt gets its line);
  - a driver-made S0_FAIL for used-up infrastructure retries (reason=infrastructure_retries_exhausted), a failure marked
    infra=1 (a download or a Storage call whose in-place reruns ran out), or no result line at all (the driver was killed): relaunched on the same out dir (the driver recovers its claim and skips the steps
    recorded in the bucket), at most --max-launches launches in all, then failed;
  - an S0_FAIL of pexport's checkpoint checks that may pass later (reason not_yet: no record of the checkpoint yet;
    checkpoint_missing: the listing answered without its committed objects): launched again after WAIT_S x 2^(waits-1)
    (at most 6 h), at most --max-waits times (these launches do not count against --max-launches), then failed. A
    label failed that way whose checkpoint a record names later (it was queued from the plan) is queued once more;
  - any other S0_FAIL (a real failure: out of memory, a failed check, a code error): failed, never relaunched. The ledger
    keeps the line; a person decides. protocol_stale (the staged files or settings are not what eval/visual_protocol.json
    names: rebuild the protocol) is logged as an ALERT;
  - the index names another step for a label's update (an entry the claim-end read repaired): a row not done is
    replaced once its driver has ended and the new checkpoint queued; a done row keeps its result (logged once).
Preemptions never reach this file: the driver itself claims again without limit.
No new eval driver starts while an OLMicro RL-Zero driver that takes v6e slices is live and waiting for one (user
2026-12-07 'rl-zero should come ahead of Vero'; stage0-dev/driver.py yield_outs / rl_waiting); every eval driver also
yields by itself before each claim (--yield-to, default those RL-Zero drivers).
No Cloud Storage call is made here, and nothing but this machine's files is read.

  auto_eval.py [--max-concurrent 3] [--max-launches 4] [--max-waits 6] [--skip LABEL,...] [--once] [--dry-run] [--report]
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DRIVER = EXP / 'stage0-dev' / 'driver.py'
EVAL_PROFILE = HERE / 'profiles' / 'eval.json'
TRAIN_DIR = EXP / 'runs' / 'chart-sft' / 'train'
BASE = EXP / 'runs' / 'chart-sft' / 'eval'
POLL_S = 300
LOCK_GRACE_S = 120
DRIVER_LOCK = 'driver.lock'
RELAUNCH = ('infrastructure_retries_exhausted',)   # driver-made failures that a new launch may get past (and any line
                                                   # marked infra=1: a download or Storage call whose in-place reruns ran out)
ACTIVE = ('running', 'stuck', 'recovering')        # each holds (or may hold) a slice: they count against the limit
RECOVER_S = 1800                                   # a stuck eval's recovery is tried this often (times the tries, at most 6 h)
WAIT = ('not_yet', 'checkpoint_missing')           # pexport failures that may pass later: launched again, --max-waits times
WAIT_S = 1800                                      # ... after this long (doubling, at most 6 h)
PLANNED_MARGIN = 20                                # updates past a planned checkpoint before an unreconciled index's gap
                                                   # counts (the save's commit and worker 0's 60 s record poll are done)
LOG_NAME = 'auto.log'
RESULT = re.compile(r'S0_(DONE|FAIL) step=([a-z][a-z0-9_]*)((?: [A-Za-z0-9_.]+=\S*)*)')


def log(msg):
  line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
  print(line, flush=True)
  with open(BASE / LOG_NAME, 'a') as f:
    f.write(line + '\n')


def parse(line):
  m = RESULT.fullmatch(line.strip())
  if not m:
    return None
  out = dict(status=m.group(1), step=m.group(2))
  for tok in m.group(3).split():
    k, _, v = tok.partition('=')
    out.setdefault(k, v)
  return out


def label(run, group, key, update):
  """The eval label of one checkpoint: the training run's first 24 characters, 8 hex of its group and WHOLE run name
  (two groups' runs of one name get different labels, and so do two long names with one prefix; a clash would show as
  the ledger's path-mismatch log line), 6 of its train key and the update. At most 24 + 1 + 8 + 1 + 6 + 2 + 7 = 49
  characters for an update under 10^7, so ce-<label> fits the driver's 60 for every run name it accepts."""
  tag = hashlib.sha256(f'{group}/{run}'.encode()).hexdigest()[:8]
  out = f'{run[:24]}-{tag}-{key[:6]}-u{int(update):05d}'
  if not re.fullmatch(r'[A-Za-z0-9._-]{1,57}', out):   # the eval run name ce-<label>: at most 60 characters
    raise ValueError(f'label {out!r} cannot name an eval run')
  return out


def candidates(train_dir=TRAIN_DIR):
  """[dict(label, train_run, train_group, train_key, update, step, ckpt, lr, recorded)] for every committed checkpoint
  the training drivers recorded (OUT_DIR/checkpoints.json; recorded=True) and every planned checkpoint no entry names
  that the training is past (recorded=False: once the training finished, or the index is unreconciled and the training
  is PLANNED_MARGIN updates past it; the plan's last update once reached). Each carries the index's mpu (step = update
  x mpu, checked by the driver and pexport) and, when known, the plan. A file being rewritten or unreadable is passed
  over until the next poll."""
  out = []
  for path in sorted(Path(train_dir).glob('*/checkpoints.json')):
    try:
      rec = json.loads(path.read_text(errors='replace'))
      run, group, key, root = rec['run'], rec['group'], rec['train_key'], rec['ckpt_root']
      # one training prefix per file: every entry must be a checkpoint of THIS train key (the driver refuses to start a
      # run whose file holds another key); a file that mixes keys yields no candidate at all
      if not str(root).endswith(f'/{group}/{run}/psft/{key}/train/checkpoints'):
        raise ValueError(f'ckpt_root {root} is not run {run} train key {key}')
      mine = []
      mpu = rec.get('mpu') if isinstance(rec.get('mpu'), int) and not isinstance(rec.get('mpu'), bool) and rec['mpu'] >= 1 else None
      for u, c in sorted(rec.get('committed', {}).items(), key=lambda kv: int(kv[0])):
        if int(u) != c['update'] or c['path'] != f"{root}/{c['step']}" or (mpu and c['step'] != c['update'] * mpu):
          raise ValueError(f'entry {u} is not a checkpoint of train key {key}: {c}')
        mine.append(dict(label=label(run, group, key, c['update']), train_run=run, train_group=group, train_key=key,
                         update=c['update'], step=c['step'], ckpt=c['path'], lr=rec.get('lr'), recorded=True, mpu=mpu))
      planned, progress = rec.get('planned') or [], rec.get('progress') or 0
      if planned and not (mpu and isinstance(progress, int) and isinstance(planned, list)
                          and all(isinstance(u, int) and u >= 1 for u in planned)):
        log(f'{path}: planned {planned} mpu {mpu} progress {progress} are not update numbers; no planned checkpoint queued')
        planned = []   # (the recorded checkpoints above are still evaluated)
      last = max(planned, default=0)
      for u in sorted(set(planned) - {int(x) for x in rec.get('committed', {})}):
        # the plan's last update has no later progress to wait for: queued once reached, whatever the last claim-end
        # read said (its record may come after the read, or never); the others once an unreconciled index is past them
        if (rec.get('finished') is True or (u == last and progress >= last)
                or (rec.get('reconciled') is not True and progress >= u + PLANNED_MARGIN)):
          mine.append(dict(label=label(run, group, key, u), train_run=run, train_group=group, train_key=key,
                           update=u, step=u * mpu, ckpt=f'{root}/{u * mpu}', lr=rec.get('lr'), recorded=False, mpu=mpu))
      if planned:   # pexport takes a planned checkpoint without its record (record=absent) when its commit is whole
        for c in mine:   # (at the step update x mpu, the rule psft saves by)
          c['planned'] = '/'.join(map(str, sorted(set(planned))))
      out += mine   # only once every entry of the file checked out
    except (OSError, ValueError, KeyError, TypeError) as e:
      log(f'skip {path}: {e!r}')
  return out


def eval_profile(c, base=EVAL_PROFILE):
  """The per-eval profile: the eval profile plus this checkpoint (driver.py check_profile verifies the path's form)."""
  ev = {k: c[k] for k in ('label', 'train_run', 'train_group', 'train_key', 'update', 'step', 'ckpt')}
  if c.get('lr') is not None:
    ev['lr'] = float(c['lr'])
  if c.get('mpu'):
    ev['mpu'] = int(c['mpu'])
    if c.get('planned') and str(c['update']) in str(c['planned']).split('/'):
      ev['planned'] = c['planned']
  return {'extends': str(Path(base).resolve()), 'run': f"ce-{c['label']}", 'eval': ev,
          'note': 'written by chart-sft/auto_eval.py for one committed checkpoint'}


class Ledger:
  def __init__(self, path, read_only=False):
    self.path, self.read_only = Path(path), read_only
    self.d = json.loads(self.path.read_text(errors='replace')) if self.path.exists() else {}

  def save(self):
    if self.read_only:
      return
    tmp = self.path.with_name(self.path.name + '.tmp')
    tmp.write_text(json.dumps(self.d, indent=1, sort_keys=True))
    tmp.rename(self.path)


def driver_running(out_dir):
  """True while a driver holds OUT_DIR/driver.lock (stage0-dev/driver.py takes it for its whole life)."""
  f = Path(out_dir) / DRIVER_LOCK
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
  """The open claim the driver recorded in OUT_DIR/state.json (any phase, an intent included), else None."""
  try:
    return (json.loads((Path(out_dir) / 'state.json').read_text(errors='replace')) or {}).get('open')
  except (OSError, ValueError):
    return None


def outcome(out_dir):
  """('done', line) for the cserve step's S0_DONE line in this launch's result.txt, ('fail', line) for its last S0_FAIL
  line, else (None, '')."""
  try:
    lines = [l for l in (Path(out_dir) / 'result.txt').read_text(errors='replace').splitlines() if l.strip()]
  except OSError:
    return None, ''
  done = [l for l in lines if (parse(l) or {}).get('status') == 'DONE' and (parse(l) or {}).get('step') == 'cserve']
  if done:
    return 'done', done[-1]
  fails = [l for l in lines if (parse(l) or {}).get('status') == 'FAIL']
  return ('fail', fails[-1]) if fails else (None, '')


def launch(e, out_dir, recover=False):
  """Writes the per-eval profile and starts the driver detached (its own session: it outlives this watcher). recover:
  the same driver with --recover-only (it ends the claim an earlier driver left open, after asking Jobman, and claims
  nothing); the profile and this launch's result.txt are kept."""
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  prof = out_dir / 'profile.json'
  if not recover:
    r = out_dir / 'result.txt'
    if r.exists():   # a result of an earlier launch must never count for this one
      r.rename(out_dir / f'result.txt.prev-{int(time.time())}')
    tmp = prof.with_name('.profile.json.tmp')
    tmp.write_text(json.dumps(eval_profile(e), indent=1, sort_keys=True) + '\n')
    tmp.replace(prof)
  cmd = [sys.executable, str(DRIVER), str(out_dir), '--profile', str(prof), '--cap', 'inf', '--max-wait-h', 'inf']
  cmd += ['--recover-only'] if recover else []
  with open(out_dir / 'driver.stdout', 'a') as f:
    p = subprocess.Popen(cmd, cwd=str(EXP), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
  try:
    (out_dir / '.driver-pid').write_text(f'{p.pid}\n')   # bookkeeping only; the lock says whether it lives
  except OSError:
    pass
  return p


def write_results(ledger):
  """results.txt: one line per finished eval, rewritten from the ledger (so a watcher restart never repeats a line)."""
  if ledger.read_only:
    return
  lines = []
  for label, e in sorted(ledger.d.items(), key=lambda kv: (kv[1]['train_run'], kv[1]['update'], kv[0])):
    if e['status'] == 'done':
      tokens = ' '.join(t for t in e.get('result', '').split()[2:] if not t.startswith('key='))
      lines.append(f"EVAL label={label} train_run={e['train_run']} update={e['update']} lr={e.get('lr')} {tokens}\n")
  tmp = BASE / '.results.txt.tmp'
  tmp.write_text(''.join(lines))
  tmp.replace(BASE / 'results.txt')


def closed_out(label, e, args, why):
  """An eval whose claim is closed and whose driver is gone: done, failed, or to be launched again."""
  kind, line = outcome(e['out_dir'])
  parsed = parse(line) or {}
  if kind == 'done':
    # the visual protocol the eval ran under (chart/cserve.sh: sha256 of the staged eval/visual_protocol.json, 12 hex)
    e.update(status='done', finished=time.time(), result=line[:800], visual_protocol=parsed.get('visual_protocol'))
    log(f'done {label}: {line[:300]}')
  elif kind == 'fail' and parsed.get('step') == 'pexport' and parsed.get('reason') in WAIT and parsed.get('infra') != '1':
    # waits: every launch that ended so (never counted against --max-launches); wait_base: waits when a record last
    # re-queued the label (the --max-waits budget starts again there)
    e['waits'] = e.get('waits', 0) + 1
    tries = e['waits'] - e.get('wait_base', 0)
    if tries > args.max_waits:
      e.update(status='failed', finished=time.time(), result=line[:800])
      log(f"FAILED {label}: pexport said {parsed['reason']} ({tries} times): {line[:200]}")
    else:
      e.update(status='retry', result=line[:800], retry_after=time.time() + min(WAIT_S * 2 ** (tries - 1), 6 * 3600))
      log(f"{label}: pexport said {parsed['reason']} (wait {tries} of {args.max_waits}); launched again in "
          f"{round(e['retry_after'] - time.time())} s")
  elif kind == 'fail' and parsed.get('reason') not in RELAUNCH and parsed.get('infra') != '1':
    e.update(status='failed', finished=time.time(), result=line[:800])
    if parsed.get('reason') == 'protocol_stale':
      log(f'ALERT FAILED {label}: the staged eval files or settings are not what eval/visual_protocol.json names; rebuild '
          f'the protocol (eval/build_visual_protocol.py), review it, then clear this row: {line[:300]}')
    else:
      log(f'FAILED {label} (not relaunched: a real failure; a person decides): {line[:300]}')
  elif e['launches'] - e.get('waits', 0) >= args.max_launches:
    e.update(status='failed', finished=time.time(), result=line[:800])
    log(f"FAILED {label} after {e['launches']} launches: {line[:200] or 'no result line'}")
  else:
    e.update(status='retry', result=line[:800])
    log(f"driver for {label} {why}{(' (' + parsed.get('reason', '') + ')') if kind == 'fail' else ''}; will relaunch")


def settle(ledger, args, alive, popen=launch):
  """Drivers that have exited (running or recovering): done, failed, stuck or to be relaunched. A stuck eval (its driver
  died with a claim open: a controller reboot, an unconfirmed stop) gets its driver back with --recover-only, which
  asks Jobman and ends the claim if it can; its place is freed as soon as no claim is open any more."""
  now = time.time()
  for label, e in sorted(ledger.d.items()):
    if e['status'] not in ('running', 'recovering', 'stuck'):
      continue
    if alive(e['out_dir']) or now - e.get('launched', 0) < LOCK_GRACE_S:
      continue
    claim = open_claim(e['out_dir'])
    if not claim:
      closed_out(label, e, args, 'recovered its claim' if e['status'] != 'running' else 'exited without a result')
      continue
    if e['status'] != 'stuck':
      tries = e.get('recoveries', 0)
      e.update(status='stuck', recover_after=now + min(RECOVER_S * max(1, tries), 6 * 3600))
      log(f"STUCK {label}: its driver exited with claim {claim.get('name')} open ({claim.get('phase')}); its recovery runs "
          f"from {e['out_dir']} in {round(e['recover_after'] - now)} s (see driver.log)")
    elif now >= e.get('recover_after', 0) and not args.dry_run:
      e.update(status='recovering', recoveries=e.get('recoveries', 0) + 1, launched=now)
      ledger.save()
      try:
        p = popen(e, Path(e['out_dir']), recover=True)
        e.update(pid=p.pid)
        log(f"recovery {e['recoveries']} of {label}'s open claim {claim.get('name')} started (pid {p.pid})")
      except Exception as ex:  # pylint: disable=broad-except
        e.update(status='stuck', recover_after=now + RECOVER_S)
        log(f'recovery of {label} could not start ({ex!r})')
  ledger.save()
  write_results(ledger)


def rl_zero_waiting():
  """Whether an OLMicro RL-Zero driver that takes v6e slices is live and waiting for one (user 2026-12-07 'rl-zero
  should come ahead of Vero'): stage0-dev/driver.py's own yield_outs and rl_waiting (local process table and state files
  only), for the v6e-64 the evals run on."""
  if str(DRIVER.parent) not in sys.path:
    sys.path.insert(0, str(DRIVER.parent))
  import driver as drv  # pylint: disable=import-outside-toplevel,import-error
  outs = drv.yield_outs(types.SimpleNamespace(yield_to=None), 'v6e-64')
  return bool(outs) and drv.rl_waiting(outs)


def tick(ledger, args, popen=launch, alive=driver_running, train_dir=TRAIN_DIR, waiting=rl_zero_waiting):
  """One pass: settle exited drivers, register new checkpoints, launch up to the concurrency limit. No new eval driver
  starts while an OLMicro RL-Zero driver waits for a v6e slice (each eval driver also yields by itself); a recovery
  (--recover-only, which claims nothing) still does."""
  children = getattr(tick, 'children', {})
  tick.children = children
  for p in list(children.values()):
    p.poll()                           # reap drivers this process started
  settle(ledger, args, alive, popen)
  skip = {s for s in args.skip.split(',') if s}
  for c in candidates(train_dir):
    if c['label'] in ledger.d:
      e = ledger.d[c['label']]
      if e['ckpt'] != c['ckpt'] or e['step'] != c['step']:   # never conflate two checkpoints under one label
        # the index now names another step for this update (a repaired entry: the claim-end read's record replaced it):
        # a row not done is replaced and the new path queued once its driver has ended; a done row keeps its result
        if e['status'] == 'done' or e['status'] in ACTIVE:
          if e.get('mismatch') != c['ckpt']:
            e['mismatch'] = c['ckpt']
            log(f"label {c['label']} ({e['status']}) names {e['ckpt']}; the index now names {c['ckpt']}: "
                + ('the result is kept' if e['status'] == 'done' else 'replaced once its driver has ended'))
          continue
        log(f"label {c['label']}: the index now names {c['ckpt']}, not {e['ckpt']} ({e['status']}); the row is replaced "
            'and the new checkpoint queued')
        ledger.d[c['label']] = dict(c, status='pending', launches=0, out_dir=e['out_dir'], found=time.time(),
                                    replaced=dict(ckpt=e['ckpt'], status=e['status'], result=e.get('result', '')[:300]))
      elif c['recorded'] and e.get('recorded') is False:   # queued from the plan; a record names it now
        e['recorded'] = True
        e.pop('retry_after', None)
        if e['status'] == 'failed' and (parse(e.get('result', '')) or {}).get('reason') in WAIT:
          e.update(status='retry', wait_base=e.get('waits', 0))
          log(f"{c['label']}: a record names the checkpoint now; queued again after pexport's {parse(e['result'])['reason']}")
      continue
    if c['label'] in skip:
      continue
    ledger.d[c['label']] = dict(c, status='pending', launches=0, out_dir=str(BASE / c['label']), found=time.time())
    log(f"new checkpoint {c['label']}: {c['ckpt']}")
  ledger.save()
  now = time.time()
  due = lambda e: e['status'] in ('pending', 'retry') and e.get('retry_after', 0) <= now  # noqa: E731
  queued = [label for label, e in ledger.d.items() if due(e) and label not in skip]
  if queued and waiting():
    log(f'yielding to OLMicro RL-Zero: a driver is waiting for a v6e slice; {len(queued)} eval(s) not started meanwhile')
    return
  active = sum(1 for e in ledger.d.values() if e['status'] in ACTIVE)
  for label, e in sorted(ledger.d.items(), key=lambda kv: (kv[1]['status'] != 'retry', kv[1].get('found', 0), kv[0])):
    if active >= args.max_concurrent:
      break
    if not due(e) or label in skip:
      continue
    if args.dry_run:
      log(f"would launch {label}: {e['ckpt']} -> {e['out_dir']}")
      active += 1
      continue
    e.update(status='running', launches=e['launches'] + 1, launched=time.time(), pid=None)
    ledger.save()                      # recorded before the start: a watcher that dies now finds 'running' and the lock
    try:
      p = popen(e, Path(e['out_dir']))
    except Exception as ex:  # pylint: disable=broad-except
      claim = open_claim(e['out_dir'])
      e.update(status='stuck' if claim else 'failed' if e['launches'] - e.get('waits', 0) >= args.max_launches else 'retry',
               result=f'launch error: {ex!r}'[:600], recover_after=time.time())
      ledger.save()
      log(f'launch of {label} failed ({ex!r}); now {e["status"]}')
      active += 1 if claim else 0
      continue
    children[label] = p
    e.update(pid=p.pid)
    ledger.save()
    active += 1
    log(f"launched {label} pid {p.pid} (launch {e['launches']}): {e['ckpt']} -> {e['out_dir']}")


def report(ledger):
  """The ledger as a table: one row per checkpoint, by learning rate and update."""
  rows = []
  for label, e in sorted(ledger.d.items(), key=lambda kv: (kv[1].get('lr') or 0, kv[1]['train_run'], kv[1]['update'])):
    r = parse(e.get('result', '')) or {}
    rows.append(f"{label:24} {str(e.get('lr')):8} {e['update']:5} {e['status']:8} "
                f"dev={r.get('dev', '-'):10} valid={r.get('dev_valid', '-'):10} trunc={r.get('dev_trunc', '-'):5} "
                f"chartqa={r.get('chartqa', '-'):10} acc={r.get('chartqa_acc', '-'):5} protocol={e.get('visual_protocol') or '-'}")
  return rows


def main(argv=None):
  ap = argparse.ArgumentParser(description='Auto-eval of the chart SFT checkpoints (see the module docstring).')
  ap.add_argument('--max-concurrent', type=int, default=3, help='evals at once (each holds one v6e-64)')
  ap.add_argument('--max-launches', type=int, default=4, help='driver launches per label before it is marked failed')
  ap.add_argument('--max-waits', type=int, default=6, help='launches again (each after a wait) per label after pexport said '
                                                          'not_yet or checkpoint_missing; one more such result marks it failed')
  ap.add_argument('--skip', default='', help='labels never to launch, comma-separated')
  ap.add_argument('--once', action='store_true')
  ap.add_argument('--dry-run', action='store_true', help='log what would launch against the live ledger (read only)')
  ap.add_argument('--report', action='store_true', help='print the ledger as a table and exit')
  args = ap.parse_args(argv)
  if args.max_concurrent < 0 or args.max_launches < 1 or args.max_waits < 0:
    ap.error('--max-concurrent >= 0, --max-launches >= 1 and --max-waits >= 0')
  BASE.mkdir(parents=True, exist_ok=True)
  if args.report:
    print('\n'.join(report(Ledger(BASE / 'auto-ledger.json', read_only=True))))
    return 0
  if args.dry_run:
    global LOG_NAME   # pylint: disable=global-statement
    LOG_NAME = 'auto.dry-run.log'
    ledger = Ledger(BASE / 'auto-ledger.json', read_only=True)
  else:
    lock = open(BASE / 'auto.lock', 'w')   # one watcher at a time  pylint: disable=consider-using-with
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
      raise SystemExit(f'another auto_eval.py holds {BASE / "auto.lock"}')   # pylint: disable=raise-missing-from
    (BASE / 'auto.pid').write_text(f'{os.getpid()}\n')
    ledger = Ledger(BASE / 'auto-ledger.json')
  log(f"start (max concurrent {args.max_concurrent}, max launches {args.max_launches}{', dry run' if args.dry_run else ''}; "
      f'{len(ledger.d)} labels in the ledger)')
  while True:
    try:
      tick(ledger, args, alive=(lambda o: True) if args.dry_run else driver_running)
    except Exception as e:  # pylint: disable=broad-except
      log(f'tick failed: {e!r}')
    if args.once or args.dry_run:
      return 0
    time.sleep(POLL_S)


if __name__ == '__main__':
  sys.exit(main())
