#!/usr/bin/env python3
"""Controller-side driver for an OLMicro-2.7B RL attempt (smoke test or run) on one slice: single-host v6e-8 / v5p-8,
or multi-host v6e-32 (8 workers; remote.sh runs every step on all of them with OLMICRO_HOSTS=8 and folds their lines),
v6e-64 (16), v5p-16 (2), v5p-32 (4) or v5p-64 (8): every accelerator with a layout in label-budget/rl/layouts.py (--accs).

The probe driver's claim / stage / setup / release machinery (probe_driver.py: Jobman claims, the two-observation
release, chip-hour cap with release reserve, preemption retries), with the job swapped: after setup-base and
setup-vllm it runs `remote.sh rl` (rl_host.sh: tokenizer, base checkpoint in the region's bucket, entry.py ->
train_rl) and waits for RL_DONE. A preempted slice is released and the next claim resumes the same RUN_NAME from its
latest checkpoint in the bucket.

  rl_driver.py STAGE_DIR OUT_DIR --run NAME --num-batches N --data PARQUET [--region europe-west4] [--cap 24] [--task math]
--task science (user 2026-12-06 "Mirror the science SFT"): remote.sh rl stages the science recipe, reward and rules
(label-budget/rl/science_recipe.py, reward_science.py), claims as olmicro-rl-science-*, needs a run name with 'science'
(--task science-full: the open + multiple-choice arm, reward_science_full.py, claims olmicro-rl-science-full-*, a run name
with 'science-full'; the same prompt cap, epochs and max target)
and an OUT_DIR of its own, and takes prompts up to 2,048 tokens (science_recipe.PREFILL), so its --max-target is
2,048 + 16,384 = 18,432; math, the default, launches exactly as before (1,024-token prompts).
OUT_DIR: driver.log, state.json, result.txt (the RL_DONE line). Nothing else comes back from the VM.
Claims are filed under claim_slot.py's default Jobman experiment (the E4B supervisor's) unless --jobman-experiment
names another, which must be ACTIVE in Jobman. An open claim left by an earlier driver is recovered only while Jobman
still lists it as this run's (probe_driver.open_claim_ours); otherwise the driver exits 6 and sends nothing. The
cleanup after an attempt does the same when Jobman says the claim was closed meanwhile (probe_driver.cleanup_allowed):
no kill, the record left open, exit 6.
"""
import argparse
import json
import os
import pathlib
import re
import signal
import sqlite3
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

BUCKETS = {'us-east5': 'rebecca_east5', 'europe-west4': 'rebecca_europe_west4', 'us-central1': 'rebecca_central1'}
# TPU workers per slice, from label-budget/rl/layouts.py 'hosts' (src/sftrl/hw/SWITCH_PLAN.md step 2)
HOSTS = _layout_hosts(pathlib.Path(__file__).resolve().parents[2] / 'label-budget' / 'rl' / 'layouts.py',
                      '_olmicro_rl_layouts')
RL_ACCS = tuple(HOSTS)
STAGE_RETRIES = 8   # consecutive bundle-transfer timeouts before the driver stops
pd.CHIPS.update({'v6e-32': 32, 'v6e-64': 64}) # chips billed per slice (probe_driver knows the single-host ones)
pd.CHIPS.update({'v5p-32': 16, 'v5p-64': 32})  # v5p-N counts TensorCores: 16 and 32 chips (as gemma4-e4b rl/zero/driver.py)
pd.CHIPS.update({'v5p-16': 8})   # 8 chips on 2 hosts (user 2026-12-12 'Use it for the profile')
# seconds the reserve also needs: the TPU check before cleanup (120), the result reads' retry sleeps (3 x 30) and the
# gone_or() TPU check (120) (Codex 2026-12-03)
EXTRA_S = 120 + 3 * 30 + 120   # accelerators with a layout in label-budget/rl/layouts.py (remote.sh checks the same list)
CLAIM_PREFIX = 'olmicro-rl'   # claim names; wrappers for other models (gemma4-e4b rl/zero/driver.py) set their own
# RL checkpoints live at gs://BUCKET/CKPT_PREFIX/RUN/checkpoints/actor/STEP/ (rl_host.sh OUTPUT, MaxText's
# run_name/checkpoints/, tunix's 'actor' role directory). Listed on worker 0, inside the bucket's region, before each
# launch so the log shows the step the run resumes from (user 2026-12-09 'Yes, add it'). Only for this module's own
# OLMicro runs: a wrapper that changes CLAIM_PREFIX keeps its checkpoints elsewhere.
CKPT_PREFIX = 'olmicro-label-budget/rl'
SAFE_NAME = re.compile(r'[A-Za-z0-9._-]+')


# rl failure readout: one line of each kind, each cut on its own, so a long line cannot push out the failure
DIAG_FIELDS = (('RL_FAIL', 300), ('RL_DIAG oom', 300), ('RL_DIAG hbm', 200), ('RL_DIAG markers', 250), ('RL_DIAG kv', 1400))

STEPS_TIMEOUT_S = 60   # the whole listing (ssh + two gcloud calls); run through run_group, so ssh dies with it
STEPS_RESERVE_S = STEPS_TIMEOUT_S + 30 + 10   # + run_group's bounded pipe drain after a timeout (30 s) + the pkill
STEP_NUM = re.compile(r'[0-9]{1,9}')


PROFILE_TAG = '-profile-'   # label-budget/rl/entry.py PROFILE_TAG: a decode-step profile run, not training


def profile_lines(cj, run):
  """A decode-profile run (user 2026-12-11 'Yes, profile it') prints its measurements as OLMICRO_PROFILE lines in
  worker 0's run log, which the RL_DONE readout above does not carry: copy them (at most 24 lines of 500 characters)
  into result.txt and driver.log before the claim is released. Other runs: nothing. Never raises."""
  if PROFILE_TAG not in run or not SAFE_NAME.fullmatch(run):
    return
  try:
    lines, complete = [], False
    for attempt in range(2):   # at most 2 x 120 s + 20 s: the run is done, only the readout is left
      # remote.sh sh returns one line: the lines travel joined by the ASCII record separator (octal 036)
      rc, out, _ = pd.remote('sh', cj, f"grep -a '^OLMICRO_PROFILE ' ~/olmicro-parity/work/rl/{run}.log | LC_ALL=C tr -cd "
                             "'\\12\\40-\\176' | cut -c1-500 | head -n 24 | tr '\\12' '\\036'; echo", timeout=120)
      got = [l for l in out.split('\x1e') if l.startswith('OLMICRO_PROFILE ')]
      if rc == 0 and 'OLMICRO_PROFILE done' in got:   # entry.py prints it after the last scenario: this read is whole
        lines, complete = got, True
        break
      if len(got) > len(lines):
        lines = got
      if attempt == 0:
        time.sleep(20)
    if not complete:   # the run still ended RL_DONE and the claim is released; the full lines stay in worker 0's log
      lines.append(f'OLMICRO_PROFILE readout incomplete: {len(lines)} line(s) kept, no clean read with the done line; see '
                   f'~/olmicro-parity/work/rl/{run}.log on worker 0 while the slice lives')
    with open(pd.OUT / 'result.txt', 'a') as f:
      f.write(''.join(l + '\n' for l in lines))
    for l in lines:
      pd.log(l[:500])
  except Exception as e:  # pylint: disable=broad-except
    pd.log(f'profile lines not read: {type(e).__name__}: {e}'[:300])


def saved_steps(cj, bucket, run):
  """Checkpoint steps of RUN as dict(dirs=[...], marked=[...]), each sorted: every digits-only step directory, and the
  steps whose directory holds Orbax's commit_success.txt (written once a checkpoint written in place on GCS is
  finalized; a step preempted mid-save can leave its numeric directory without it). Orbax's
  '<step>.orbax-checkpoint-tmp-*' directories are never counted. The listing runs with gcloud on worker 0, inside the
  bucket's region, and one short line comes back. None when the listing fails, its output is malformed or a name is
  not plain; it never raises, since the report is informational and must not stop a launch."""
  if not (SAFE_NAME.fullmatch(bucket) and SAFE_NAME.fullmatch(run)):
    return None
  d = f'gs://{bucket}/{CKPT_PREFIX}/{run}/checkpoints/actor/'
  nf = 'grep -q "matched no objects"'
  cmd = (f'o=$(gcloud storage ls {d} 2>&1); rc=$?; '
         f'if [ $rc = 0 ]; then m=$(gcloud storage ls "{d}*/commit_success.txt" 2>&1); mc=$?; '
         f'if [ $mc = 0 ] || printf "%s" "$m" | {nf}; then [ $mc = 0 ] || m=""; '
         'echo STEPS $(printf "%s\\n" "$o" | grep -oE "/[0-9]+/$" | tr -d / | sort -n) '
         'MARKED $(printf "%s\\n" "$m" | grep -oE "/[0-9]+/commit_success.txt$" | grep -oE "[0-9]+" | sort -n); '
         'else echo STEPS_FAIL; fi; '
         f'elif printf "%s" "$o" | {nf}; then echo STEPS MARKED; else echo STEPS_FAIL; fi')
  try:
    rc, out, _ = remote('sh', cj, cmd, hosts=1, timeout=STEPS_TIMEOUT_S)
    if rc != 0:
      return None
    line = next((l.strip() for l in reversed((out or '').splitlines()) if l.strip().startswith('STEPS')), '')
    words = line.split()
    if not words or words[0] != 'STEPS' or words.count('MARKED') != 1:
      return None
    i = words.index('MARKED')
    dirs, marked = words[1:i], words[i + 1:]
    if not all(STEP_NUM.fullmatch(w) for w in dirs + marked):
      return None
    dirs, marked = sorted(int(w) for w in dirs), sorted(int(w) for w in marked)
    if not set(marked) <= set(dirs):   # the two reads disagree (a save or cleanup between them): no definite answer
      return None
    return dict(dirs=dirs, marked=marked)
  except Exception:   # a timeout, a missing remote.sh, anything: 'unknown', never a stopped launch
    return None


def describe_steps(steps):
  """The resume-point log text for saved_steps()'s result."""
  if steps is None:
    return 'unknown (checkpoint listing failed)'
  dirs, marked = steps['dirs'], steps['marked']
  if not dirs:
    return 'no checkpoint saved yet (starts at update 0)'
  if not marked:
    return f'latest step directory {dirs[-1]}, none with commit_success.txt (finalization not verified; dirs: {" ".join(map(str, dirs))})'
  late = [s for s in dirs if s > marked[-1]]
  return (f'latest finalized step {marked[-1]}' + (f'; unfinalized after it: {" ".join(map(str, late))}' if late else '')
          + f' (dirs: {" ".join(map(str, dirs))})')


# Faster claims (user 2026-12-09 'Yes, add it'): while no slot is free, the driver re-reads Jobman's shared zone
# listings (STATE/zone-listings/<project>_<zone>.json, refreshed about once a minute by Jobman's adopted-slot
# supervisors, cloud.py listed_resource_states) every WAKE_CHECK_S and retries early when a slot of its region and
# accelerators turns READY that was not READY before. Local files and a read-only sqlite query only: no gcloud call,
# no egress. The full retry every pd.NO_SLOT_SLEEP_S (5 min, user 2026-12-06) stays as the fallback, e.g. for a READY
# slot another claimer releases. claim_slot.py still confirms READY and HEALTHY with its own listing before it claims.
# Bounds on extra claim attempts (each one a gcloud listing): a zone whose listing is missing, stale, unreadable or an
# error record keeps its previous baseline (an outage never reads as 'nothing READY'), and an early retry comes at
# least MIN_EARLY_RETRY_S after the previous attempt.
WAKE_CHECK_S = 30
MIN_EARLY_RETRY_S = 90
YIELD_POLL_S = 30
# OUT_DIR/RETIRE (2026-12-13, mh_auto_eval.py --move-after-h): a request to stop at a safe point. The driver checks it
# only where it holds no claim and has no claim call running (the top of each claim attempt, and the wait between
# attempts), logs 'STOP retire' and exits 7, so whoever asked can move the job elsewhere without a SIGTERM racing a claim.
RETIRE = 'RETIRE'
RETIRED = 7


def retire_token():
  """The retire request's first word (mh_auto_eval writes its request time there), or None when there is no readable,
  non-empty request: only a token read is a request, and it is echoed in the STOP line so the requester can tell this
  answer from an older one."""
  if pd.OUT is None:
    return None
  try:
    words = (pd.OUT / RETIRE).read_text(errors='replace').split()
  except OSError:
    return None
  return words[0][:40] if words else None


def retire_requested():
  return retire_token() is not None


def yields_to(other):
  """--yield-to (user 2026-12-12 'prioritize B=20K from SFT over Math full 60K and Math B=20K'): True while the driver
  of OTHER (another run's OUT_DIR) is alive and holds no claim, i.e. waits for a slice, so this driver claims nothing
  and the priority run gets the next free slice. Read-only: OTHER's state.json (written by rename) and /proc (never
  OTHER's claims.lock, which a restarting driver must be able to take). An unreadable state or no live driver: False,
  so a stopped or finished priority run never blocks this one."""
  try:
    s = json.loads((pathlib.Path(other) / 'state.json').read_text())
  except (OSError, ValueError):
    return False
  if not isinstance(s, dict) or s.get('open'):
    return False
  return bool(pd.other_drivers(other))
LISTING_MAX_AGE_S = 300   # an older listing file is ignored (its supervisor may be gone)


def jobman_state_dir():
  """Jobman's state root, by its own rules (jobman.database.state_root)."""
  override = os.environ.get('JOBMAN_STATE_DIR')
  if override:
    return pathlib.Path(override).expanduser().resolve()
  xdg = os.environ.get('XDG_STATE_HOME')
  return ((pathlib.Path(xdg).expanduser() if xdg else pathlib.Path.home() / '.local' / 'state') / 'jobman').resolve()


def ready_candidates(region, accs):
  """{(project, zone): set of READY TPU names} for the Jobman slots in REGION with an accelerator in ACCS
  (comma-separated), one entry per zone whose listing is valid and fresh (other zones are absent: unknown, not
  empty); None when Jobman's database cannot be read. A name counts only when the listing of its own queue's project
  and zone shows it READY. Reads only local files; never raises."""
  try:
    state = jobman_state_dir()
    want = set(accs.split(','))
    con = sqlite3.connect(f'{(state / "jobman.db").as_uri()}?mode=ro', uri=True, timeout=1)
    try:
      rows = con.execute('SELECT r.tpu_name, q.config_json FROM resources r JOIN queues q ON r.queue_name = q.name').fetchall()
    finally:
      con.close()
    slots = {}   # (project, zone) -> slot names of the wanted accelerators
    for tpu_name, cfg in rows:
      t = (json.loads(cfg) or {}).get('tpu') or {}
      zone = str(t.get('zone') or '')
      if t.get('accelerator') in want and zone.startswith(region + '-'):
        slots.setdefault((t.get('project') or 'default', zone), set()).add(tpu_name)
  except Exception:   # informational: a wait without it is the 5-minute fallback
    return None
  out = {}
  for (project, zone), names in slots.items():
    key = re.sub(r'[^A-Za-z0-9._-]', '_', f'{project}_{zone}')   # Jobman's listing file name
    try:
      d = json.loads((state / 'zone-listings' / f'{key}.json').read_text())
      if (isinstance(d, dict) and not d.get('error') and isinstance(d.get('vm'), dict)
          and 0 <= time.time() - float(d.get('observed_at', 0)) <= LISTING_MAX_AGE_S):
        out[(project, zone)] = {n for n in names if d['vm'].get(n) == 'READY'}
    except Exception:   # this zone unknown this time
      continue
  return out


def wait_for_slot(region, accs, seen, t_attempt):
  """Sleep until pd.NO_SLOT_SLEEP_S after T_ATTEMPT (time.monotonic() of the last claim attempt), returning early (True)
  when a zone's READY set gains a name not in its baseline SEEN (ready_candidates() before that attempt), no sooner
  than MIN_EARLY_RETRY_S after it. A zone first seen here (unknown at the attempt) takes its first read as baseline; a
  zone unknown on a read keeps its baseline; a name that leaves READY is dropped from the baseline, so coming back
  (same name, e.g. a flex slot) counts as new."""
  seen = dict(seen or {})
  deadline = t_attempt + pd.NO_SLOT_SLEEP_S
  pending = {}   # zone -> newly READY names still READY (kept while the zone is unknown on a read)
  while True:
    left_s = deadline - time.monotonic()
    if left_s <= 0 or retire_requested():   # a retire request ends the wait: the claim loop's top acts on it
      return False
    time.sleep(min(WAKE_CHECK_S, left_s))
    if deadline - time.monotonic() <= 0:
      return False
    for zone, names in (ready_candidates(region, accs) or {}).items():
      if zone not in seen:
        seen[zone] = names
        continue
      pending[zone] = (pending.get(zone, set()) | (names - seen[zone])) & names
      seen[zone] = seen[zone] & names
    new = set().union(*pending.values())
    if new and time.monotonic() - t_attempt >= MIN_EARLY_RETRY_S:
      try:
        pd.log(f'wake: newly READY slot(s) in the shared listing: {" ".join(sorted(new))}')
      except Exception:   # best effort: a log write never stops the driver
        pass
      return True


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


def workload_of(kill, script=None):
  """The kind of work a kill command stops, saved in each open record so recovery never sends one kind's kill to a claim
  running another (Codex c20261213-202836: an eval driver on an RL OUT_DIR saw KILLED while rl_host.sh ran). The eval
  family's kills each name their own session file (logs/eval.sid, evalsplit.sid, evalmh.sid, score.sid). The RL kill
  names none: 'rl' for rl_driver.py itself, 'rl@<folder>' for a wrapper script (SCRIPT, default the running one), whose
  kill and recovery rules differ (gemma4-e4b rl/zero: 'rl@zero'; OLMicro 1.4B: 'rl@rlzero-1.4b'; Codex c20261213-212127)."""
  m = re.search(r'logs/([A-Za-z0-9_-]+)\.sid', kill)
  if m:
    return m.group(1)
  path = pathlib.Path(script or sys.argv[0])
  return 'rl' if path.name == 'rl_driver.py' else f'rl@{path.resolve().parent.name}'


_EVAL_NAME = re.compile(r'-\d{8}T\d{6}Z-e[0-9a-f]{6}(?:-|$)')   # eval_driver.UniqueNames' mark after the timestamp


def legacy_claim_ok(name, prefix, eval_family):
  """For an open record without a workload (written before 2026-12-14): whether its claim name says this driver family
  made it, so this driver's kill stops its work. Every family claims under its own prefix (olmicro-rl, olmicro-probe,
  olmicro-evalmh, olmicro-score, e4b-rlzero, olmicro14b-rlzero), and the eval family (eval_driver, split_driver,
  mh_eval_driver, score_driver) adds '-e<hex>' after the timestamp; RL never does. eval and split share both, which is
  why eval_driver sends both kills for such a record (Codex c20261213-213559)."""
  return name.startswith(prefix + '-') and bool(_EVAL_NAME.search(name)) == eval_family


def kill_remote(claim_json, hosts, cmd):
  """Run a kill command ending in KILLED / STILL_RUNNING on every worker; (confirmed, last output). Several hosts:
  confirmed only when every distinct worker's last line says KILLED."""
  if hosts == 1:
    rc, out, _ = pd.remote('sh', claim_json, cmd, timeout=120)
    return pd.kill_confirmed(rc, out), out
  rc, out, _ = remote('shall', claim_json, cmd, hosts=hosts, timeout=150)
  if rc != 0:   # a failed ssh to any worker leaves that worker unconfirmed
    return False, out
  last = {}
  for l in out.splitlines():
    f = l.split(None, 2)
    if len(f) == 3 and f[0] == '@@W':
      last[f[1]] = f[2].strip()
  return len(last) == hosts and all(v == 'KILLED' for v in last.values()), out   # exactly KILLED, as on one host


# TERM first, then KILL whatever is left: entry.py on a multi-host slice can ignore TERM while its peers are gone
# (v6e-32 2026-12-04: 6 of 8 workers kept running until SIGKILL)
# The run's multiprocessing workers (entry.py's spawn children in the olmicro-parity venv) are reparented, not killed, when
# entry.py dies; they kept 33 processes per worker busy on every slice a stopped run released and blocked the next claimer's
# idle probe (Vero stage 0, 2026-12-13 06:50Z and 09:08Z). On the run's own claimed slice nothing else uses that venv, so
# they are part of the kill and of its confirmation.
# (kept before '[u]v pip install', which must stay last: the 1.4B and E4B RL-Zero wrappers extend KILL by matching
# "|[u]v pip install'"; Codex c20261213-011116)
KILL = ("p='[r]l_host.sh|[e]ntry.py|[p]ipeline.sh|[h]ost_setup.sh|[p]repare_base.sh|[c]onvert_base.py|[s]napshot_download"
        "|[o]lmicro-parity/rt/venv/bin/python -c from multiprocessing|[u]v pip install'; "
        "pkill -f \"$p\"; sleep 5; pkill -KILL -f \"$p\"; sleep 5; "
        "pgrep -f \"$p\" > /dev/null; rc=$?; if [ $rc -eq 1 ]; then echo KILLED; else echo STILL_RUNNING rc=$rc; fi")


SETUP_POLL_S = 15   # poll interval while the host setup pipeline runs (pd.POLL_S, 60 s, after the launch)
PRESTAGE_S = 420    # remote.sh rl-stage deadline: the run's files to every worker (~1-11 MB each, ~50 s on v6e-32)


def drive(stage, st, cap, claim, name, a, t_claim):
  pd.work_starting(st, name)   # the first step that reaches the slice: wrappers call this after their own idle probe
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
    # a bundle transfer that timed out (the controller's slow upload) is an infrastructure failure: retry on a new claim
    # (main() stops after STAGE_RETRIES in a row) instead of ending the driver (user 2026-12-06 overnight mandate)
    return gone_or('stagefail' if 'STAGE_FAIL src' in out else 'fail')
  if left(300) <= 0:
    return 'cap'
  rc, out, _ = remote('pipe', cj, 'setup-base', 'setup-vllm', hosts=hosts, timeout=300)
  if not started(out, 'started pipeline', hosts):
    pd.log(f'{name} setup launch failed: {out[-200:]}')
    return gone_or('fail')
  task = getattr(a, 'task', 'math')   # math: the same remote.sh rl arguments as before (no task argument)
  init = getattr(a, 'init_ckpt', None)   # --init-ckpt: the task goes explicitly, then the item (remote.sh rl INIT)
  rl_args = (a.run, str(a.num_batches), BUCKETS[a.region], str(a.data), str(a.max_target), claim['accelerator'],
             *(() if task == 'math' and not init else (task,)), *((init,) if init else ()))
  # stage the run's files while the host setup pipeline runs (user 2026-12-11 'Yes, cut it'): the ~1-10 MB copy to every
  # worker took ~50 s after setup on v6e-32; remote.sh rl skips the copies when every worker already holds them. A failed
  # pre-stage only costs the copy later.
  own = CLAIM_PREFIX == 'olmicro-rl'   # wrappers launch with their own scripts: no pre-stage, the old 60 s polls
  # only with room for the pre-stage on top of everything the poll loop reserves (a failed pre-stage leaves the launch's
  # own copy, so it must not eat the launch budget; Codex c20261211-101127)
  launch_op = 'rl'   # rl-staged after a verified pre-stage: remote.sh skips the copies the pre-stage already made
  # the pre-stage's deadline plus its timeout cleanup (30 s), the first setup poll's sleep, then everything the poll loop
  # reserves (Codex c20261211-102133)
  if own and left(PRESTAGE_S + 30 + SETUP_POLL_S + SETUP_POLL_S + 120 + 180 + launch_s + 3 * 180) > 0:
    rc, out, _ = remote('rl-stage', cj, *rl_args, hosts=hosts, timeout=PRESTAGE_S)
    last = out.splitlines()[-1] if out else ''
    pd.log(f'{name} pre-stage: {last[-120:] if out else f"no output (rc {rc})"}')
    if rc == 0 and last.startswith('PRESTAGED '):
      launch_op = 'rl-staged'
  phase, unknown, unknown_since = 'pipeline', 0, None
  while True:
    poll_s = SETUP_POLL_S if own and phase == 'pipeline' else pd.POLL_S   # setup ends within ~2 min: notice it sooner
    time.sleep(poll_s)
    if left(poll_s + 120 + 180 + (launch_s if phase == 'pipeline' else 0) + 3 * 180) <= 0:
      return 'cap'
    polled_at = time.monotonic()
    s = pd.tpu_state(claim)
    if s == 'UNKNOWN':
      unknown += 1
      if unknown_since is None:   # from the sleep before the first UNKNOWN status call
        unknown_since = polled_at - poll_s
      # OLMicro's 15 s polls: ~5 min of wall clock UNKNOWN in a row (status calls can take minutes themselves); wrappers
      # keep the old five polls
      if (time.monotonic() - unknown_since < 5 * pd.POLL_S) if own else unknown < 5:
        continue
      pd.log(f'{name} state unknown {unknown} times in a row')
      return 'lost'
    unknown, unknown_since = 0, None
    if s not in pd.LIVE_STATES:
      pd.log(f'{name} state {s}')
      return 'lost'
    rc, line, _ = remote('status', cj, phase, hosts=hosts, timeout=180)
    lines = [l.strip() for l in line.replace('\r', '\n').splitlines() if l.strip()]
    line = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
    if line.startswith('DONE'):
      if phase == 'pipeline':
        pd.log(f'{name} setup done')
        if CLAIM_PREFIX == 'olmicro-rl':   # a wrapper's runs keep their checkpoints elsewhere
          # only with headroom for the listing on top of what the poll loop below reserves for the launch
          if left(STEPS_RESERVE_S + pd.POLL_S + 120 + 180 + launch_s + 3 * 180) > 0:
            pd.log(f'{name} resume point: {describe_steps(saved_steps(cj, BUCKETS[a.region], a.run))}')
          else:
            pd.log(f'{name} resume point: not listed (no chip-hour headroom for the listing)')
        rc, out, _ = remote(launch_op, cj, *rl_args, hosts=hosts, timeout=launch_s)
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
      if res.startswith(f'RL_DONE run={a.run} '):
        profile_lines(cj, a.run)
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
  ap.add_argument('--max-target', type=int, default=None,
                  help='prompt + response tokens: default 33,792 (1,024 + 32,768); --task science: default and maximum '
                       '18,432 (2,048 + 16,384); shorter for a smoke test')
  ap.add_argument('--cap', type=float, default=24.0)
  ap.add_argument('--max-wait-h', type=float, default=24.0)
  ap.add_argument('--region', default='europe-west4', choices=sorted(BUCKETS))
  ap.add_argument('--accs', default='v6e-8')
  # --task, not --reward: '--re' must keep abbreviating --region (Codex c20261206-002708)
  ap.add_argument('--task', default='math', choices=('math', 'science', 'science-full'),
                  help='science: the science RL-Zero reward and recipe (remote.sh rl TASK); science-full: open and '
                       'multiple-choice science; math is the default')
  ap.add_argument('--jobman-experiment', default=None,
                  help="the Jobman experiment this run's claims are filed under (must be ACTIVE in Jobman); default: "
                       "claim_slot.py's, the E4B supervisor's experiment, as before")
  # user 2026-12-12 'have another that does Math B=20k but starting fro the finished SFT checkpoint'
  ap.add_argument('--init-ckpt', default=None,
                  help="a parameter item inside the region's bucket, without gs://BUCKET/ (e.g. olmicro-label-budget/sft/"
                       "<run>/checkpoints/<step>/model_params) that the run starts from instead of the converted base; "
                       "only for a run named *sftinit*, and every *sftinit* run needs one. A resume loads the run's own "
                       "latest checkpoint as before")
  ap.add_argument('--yield-to', default=None, type=pathlib.Path,
                  help="another run's OUT_DIR: claim nothing while its driver is alive and waiting for a slice (no open "
                       "claim), so that run gets the next free slice")
  a = ap.parse_args()
  if a.yield_to is not None and (not a.yield_to.is_dir() or a.yield_to.resolve() == pathlib.Path(a.out).resolve()):
    ap.error(f'--yield-to {a.yield_to}: another run\'s existing OUT_DIR')
  if a.init_ckpt is not None and not (re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/-]*', a.init_ckpt)
                                      and '..' not in a.init_ckpt and '//' not in a.init_ckpt):
    ap.error(f'bad --init-ckpt {a.init_ckpt!r}: a path inside the bucket, without gs://')
  if (a.init_ckpt is not None) != ('sftinit' in a.run):
    ap.error(f'--init-ckpt goes with a run named *sftinit*, and only there (run {a.run!r}, init {a.init_ckpt!r})')
  if a.init_ckpt is not None and (remote is not _REMOTE or drive is not _DRIVE):
    ap.error('--init-ckpt needs remote.sh rl; this wrapper replaces the launch')
  if a.jobman_experiment is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', a.jobman_experiment):
    ap.error(f'bad --jobman-experiment {a.jobman_experiment!r}')
  pd.CLAIM_EXPERIMENT = a.jobman_experiment   # None: claim_slot.py's default; set at every main(), never left over
  claim_prefix = CLAIM_PREFIX   # read here: wrappers set the module's CLAIM_PREFIX before calling main()
  # an RL launch of a science-named run with the math recipe would resume a science run's checkpoints; only this driver's
  # own RL launch: wrappers that replace it (eval_driver.py forwards labels such as olmicro27b-base-science) are not RL runs
  if a.task == 'math' and 'science' in a.run and remote is _REMOTE and drive is _DRIVE:
    ap.error(f'run {a.run!r} names a science run; pass --task science')
  if a.task != 'math':
    if remote is not _REMOTE or drive is not _DRIVE:
      ap.error(f'--task {a.task} needs remote.sh rl; this wrapper replaces the launch (its own remote_rl.sh)')
    if a.task not in a.run:   # its checkpoints must never share a math run's prefix
      ap.error(f'--task {a.task} needs a run name containing {a.task!r}, got {a.run!r}')
    if a.task == 'science' and 'science-full' in a.run:   # nor the open-only arm resume a full-science run's
      ap.error(f'run {a.run!r} names a science-full run; pass --task science-full')
    # claim receipts are named by prefix + UTC second: a math driver claiming in the same second must not share one
    claim_prefix = f'{CLAIM_PREFIX}-{a.task}'
    spec = importlib.util.spec_from_file_location(
        '_olmicro_science_recipe', pathlib.Path(__file__).resolve().parents[2] / 'label-budget' / 'rl' / 'science_recipe.py')
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    if a.max_target is None:
      a.max_target = recipe.MAX_TARGET
    if not recipe.PREFILL < a.max_target <= recipe.MAX_TARGET:   # prompt cap PREFILL; the response gets the rest, 16,384 at most
      ap.error(f'--task {a.task}: --max-target must be above the {recipe.PREFILL}-token prompt cap and at most '
               f'{recipe.MAX_TARGET} ({recipe.PREFILL} + {recipe.MAX_TARGET - recipe.PREFILL}), got {a.max_target}')
  if a.max_target is None:
    a.max_target = 33792   # the math default, as before
  bad = [x for x in a.accs.split(',') if x not in RL_ACCS]
  if bad:
    ap.error(f'no RL layout for {bad}; known: {list(RL_ACCS)}')
  pd.OUT = pathlib.Path(a.out)
  pd.OUT.mkdir(parents=True, exist_ok=True)
  if not a.data.is_file() or not (pd.AN / 'claim_slot.py').exists():
    pd.log('STOP missing data or claim_slot.py')
    return 2
  if not pd.lock_out_dir(pd.OUT):   # a second driver on this OUT_DIR would recover (and kill) the first one's live claim
    pd.log(f'STOP another driver holds {pd.OUT / "claims.lock"}')
    return 2
  st = pd.State(pd.OUT / 'state.json')
  # never recover or meter another task's claims: an OUT_DIR belongs to one task (Codex c20261206-001728, -002708).
  # math state files carry no 'task' key, so a math driver reads them as before.
  # (an explicit task in state.json is that directory's even before its first claim: Codex c20261206-021706)
  if st.s.get('task', 'math') != a.task and (st.s['claims'] or st.s['open'] or a.task == 'math' or 'task' in st.s):
    pd.log(f"STOP {pd.OUT} holds the state of a {st.s.get('task', 'math')} run; use the matching --task or a new OUT_DIR")
    return 2
  if a.task != 'math' and st.s.get('task') != a.task:
    st.s['task'] = a.task
    st.save()
  # an OUT_DIR keeps the init checkpoint it started with (state files without the key: none, as before)
  if st.s.get('init_ckpt') != a.init_ckpt:
    if 'init_ckpt' in st.s or st.s['claims'] or st.s['open']:
      pd.log(f"STOP {pd.OUT} holds a run started from init {st.s.get('init_ckpt')!r}, not {a.init_ckpt!r}")
      return 2
    if a.init_ckpt is not None:
      st.s['init_ckpt'] = a.init_ckpt
      st.save()
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
  workload = workload_of(KILL)   # read here: wrappers (eval_driver, mh_eval_driver, ...) set KILL before calling main()
  # a claim Jobman made that no record names (the driver died mid-claim): it becomes the open record recovered below
  if not pd.reconcile_claim_attempt(st, lambda acc: pd.CHIPS.get(acc, 8)):
    return 6
  if st.s['open']:
    o = st.s['open']
    pd.log(f"recovering open claim {o['name']}")
    # this driver's kill must be the one that stops the claim's work (records without the key: before 2026-12-14)
    if o.get('workload', workload) != workload:
      pd.log(f"STOP: open claim {o['name']} runs {o['workload']} work, which this driver's kill ({workload}) does not "
             'stop; nothing sent, claim left open. Recover it with the driver that started it')
      return 6
    eval_family = workload != 'rl' and not workload.startswith('rl@')
    if 'workload' not in o and not legacy_claim_ok(o['name'], claim_prefix, eval_family):
      pd.log(f"STOP: open claim {o['name']} predates workload tags and its name is not this driver's "
             f"({claim_prefix}, {'eval' if eval_family else 'rl'} family); nothing sent, claim left open. Recover it with "
             'the driver that started it')
      return 6
    # Jobman first: the kill below goes to the slice the receipt names, which is another experiment's once Jobman has
    # released this claim (Codex c20261206-005943). Not this run's claim, or no answer: exit 6, nothing sent or released.
    if not pd.open_claim_ours(o):
      return 6
    cj = pd.AN / f"claim-{o['name']}.json"
    # stopped: no work runs on it (a claim recovered from an attempt never started any; eval_driver's own recovery
    # confirmed its kill), so nothing more is sent before the release (Codex c20261213-210347: a second kill could
    # strand a stopped claim, and a wrapper's own recovery guards never saw an adopted attempt)
    if o.get('stopped'):
      pd.log(f"{o['name']}: no work runs on it; releasing without a kill")
    elif cj.exists():
      try:
        oc = json.loads(cj.read_text())
      except (ValueError, OSError):   # unreadable claim record
        oc = None
      oc = oc if isinstance(oc, dict) else {}
      # worker count from the receipt, else from the chips state.json metered (32 = a v6e-32's or v5p-64's 8 workers,
      # 16 = a v5p-32's 4)
      acc = oc.get('accelerator')
      oh = (HOSTS.get(acc) if isinstance(acc, str) else None)
      if oh is None and o.get('chips') == 8:   # a v6e-8's 1 worker or a v5p-16's 2 (Codex c20261212-020630): no guess
        if not (oc.get('tpu') and oc.get('zone') and pd.tpu_state(oc) in pd.GONE_STATES):
          pd.log(f"STOP: remote work on {o['name']} has an unknown worker count (8 chips, no accelerator in the "
                 f"receipt: 1 or 2 workers); claim left open")
          return 6
        oh = 1   # the TPU is gone: nothing runs on it, so the kill below is a formality
      oh = oh or {32: 8, 64: 16, 16: 4}.get(o.get('chips'), 1)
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
  stage_fails = 0   # consecutive 'stagefail' attempts (bundle transfer timeouts)
  yielding = False   # --yield-to: logged once per stretch of waiting
  while True:
    # READY before this attempt (only slots READY after it wake the wait); read before the limit checks, so a slow read
    # never starts a claim past them or adds to a claim's t0
    seen, t_attempt = ready_candidates(a.region, a.accs), time.monotonic()
    if a.cap - st.used() <= max_chips * (stage_s + 300 + 610 + pd.RELEASE_TRIES * 160 + 3 * (kill_s + 120) + 120 + EXTRA_S) / 3600:
      pd.log(f'STOP cap: {st.used():.2f} of {a.cap} chip-hours used')
      return 4
    if time.time() - t_start > a.max_wait_h * 3600:
      pd.log(f'STOP waited {a.max_wait_h} h')
      return 5
    # holds no claim and no claim attempt here: safe to stop (RETIRE above)
    token = None if (st.s['open'] or st.s.get('claiming')) else retire_token()
    if token is not None:
      pd.log(f'STOP retire: {token} ({pd.OUT / RETIRE} asks this driver to stop; no claim open)')
      return RETIRED
    if a.yield_to is not None and yields_to(a.yield_to):   # the priority run waits for a slice: leave it the next one
      if not yielding:
        pd.log(f'yield: {a.yield_to} has a live driver without a claim; not claiming until it holds one or stops')
      yielding = True
      time.sleep(YIELD_POLL_S)
      continue
    if yielding:
      pd.log(f'yield over: {a.yield_to} holds a claim or has no live driver')
    yielding = False
    # prefix + UTC second + pid + random: two drivers with one prefix in one second must not share a receipt file
    name = pd.unique_name(f"{claim_prefix}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    t0 = time.time()
    # the attempt is recorded and TERM/INT/HUP held until its outcome is: a claim Jobman made is never left unrecorded
    # by a signal (Codex c20261213-202836), and a driver killed outright leaves the attempt for the next start
    pd.begin_claim(st, name, t0, workload=workload)
    try:
      claim = pd.claim_one(name, a.region, a.accs)
    except pd.ClaimConfigError as e:   # refused before anything was claimed (experiment not ACTIVE, name in use)
      pd.end_claim(st)
      pd.log(f'STOP {e}')
      return 2
    except RuntimeError as e:   # unknown outcome: the attempt stays recorded, and the next start reconciles it
      pd.release_signals()
      pd.log(f'STOP {e}; check Jobman for a claim named {name}')
      return 3
    except BaseException:   # anything else: outcome unknown too, the attempt stays recorded
      pd.release_signals()
      raise
    if claim is None:
      pd.end_claim(st)
      wait_for_slot(a.region, a.accs, seen, t_attempt)
      continue
    # started: set right before drive(), the first point where this run's work can reach the slice. Until then cleanup
    # sends no kill at all (a wrapper's broad kill, e.g. E4B's before its idle probe, must not reach a slice nothing of
    # this run touched; Codex c20261213-212127), and the record is marked stopped for any later recovery.
    result, released, started = 'fail', False, False
    try:   # the outer finally restores the signal mask after cleanup, also when st.open failed (a held TERM
           # then lands after the release; Codex c20261213-210347)
      try:
        # recorded stopped until right before drive(): a driver killed outright before any work started leaves a record
        # every recovery releases without a kill (Codex c20261213-212711: E4B's restart sent its broad kill then)
        st.open(name, pd.CHIPS.get(claim['accelerator'], 8), t0, fp=pd.claim_fp(claim),   # which claim, not only its name
                workload=workload, stopped=True)
        stop = pd.signals_pending()   # a TERM or INT (with a live handler) came during the claim
        pd.release_signals()          # it is delivered here, inside the try: the cleanup below runs, nothing started
        if stop:                      # a handler that did not raise: stop all the same, before any work
          raise SystemExit(143)
        pd.log(f"claimed {name} {claim['accelerator']} {claim['tpu']}; used {st.used():.2f}")
        if claim['accelerator'] in RL_ACCS:
          # from here on work may run on the slice, and recovery must kill it. A wrapper whose drive() first probes the
          # slice for someone else's work (drive.marks_start: E4B rl/zero, OLMicro 1.4B) keeps the record stopped until
          # it calls the shared drive() after that probe (Codex c20261213-213236)
          if not getattr(drive, 'marks_start', False):
            pd.work_starting(st, name)
          started = True
          result = drive(pathlib.Path(a.stage), st, a.cap, claim, name, a, t0)
        else:
          pd.log(f"{name} accelerator {claim['accelerator']} has no RL layout")
      finally:
        # the claim stays open until every worker confirms the kill or the slice is gone, so a SIGTERM during cleanup
        # cannot release a slice whose workers may still train (Codex 2026-12-03); a single host too (Codex
        # c20261213-202836: a READY v6e-8 was released after three STILL_RUNNING replies)
        keep_open = result != 'done'
        closed_under = False
        try:
          if not started or pd.no_work_on(st, name):   # nothing of this run reached the slice: release it, no kill
            keep_open = False
            pd.mark_stopped(st, name)
          elif result == 'done' or pd.tpu_state(claim) in pd.GONE_STATES:
            keep_open = False
          elif not pd.cleanup_allowed(name):   # Jobman: the claim was closed under this driver; send nothing to the slice
            closed_under = True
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
            # a worker that never confirmed may still be training; keep the claim (and its metering) open
            keep_open = not ok and not gone
        finally:
          if closed_under:   # the record stays open and nothing else is claimed: the run's work may still be on that slice
            return 6
          if keep_open:   # exit 6 (claim not released) wins over the interrupting exception, which is logged
            why = sys.exc_info()[1]
            pd.log(f'STOP: {name} left claimed (open in state.json) until its workers are checked; then rerun to release'
                   + (f'; interrupted by {why!r}' if why is not None else ''))
            return 6
          released = pd.release(name, t0)
          if released:
            st.close()
          pd.log(f'{name} ended: {result}; released={released}; total {st.used():.2f} chip-hours')
          if not released:   # exit 6 (claim still held) wins over an interrupting exception (Codex c20261213-212127)
            return 6
    finally:
      pd.release_signals(deliver=released)   # a claim left open exits 6, not 143 (Codex c20261213-211251)
    if not released:
      return 6
    stage_fails = stage_fails + 1 if result == 'stagefail' else 0
    if stage_fails >= STAGE_RETRIES:
      pd.log(f'STOP: {stage_fails} bundle copies in a row failed (STAGE_FAIL src: a timeout over the slow upload, or a missing local tarball); check the upload path and the stage dir')
      return 1
    if result == 'done':
      return 0
    if result == 'fail':
      return 1
    if result == 'cap':
      return 4


_REMOTE, _DRIVE = remote, drive   # wrappers (gemma4-e4b rl/zero, rlzero-1.4b) replace these with their own launch

if __name__ == '__main__':
  sys.exit(main())
