"""Controller-side fleet loop for warmup stage 2 (README.md "Stage 2"; user 2026-12-01: "make it support multiple
slices"). Runs on the Jobman controller. It makes no Cloud Storage calls: it claims slices through Jobman
(claim_slot.py), stages files and starts hosts over SSH, and reads back one short line per host.

Each slice moves through new -> running -> releasing -> released. Every tick (--interval seconds):
  1. Budget. Chip-hours are hosts x 4 chips x time held (claim to release) for every slice it has held, plus --spent.
     Once that total, plus what the live slices would add over the next interval, reaches --budget, the fleet enters
     a persistent stop: no slice is started again, every running host gets TERM each tick (the worker writes FAIL and
     cleans up) until its slice is finished, and then the slice is released.
  2. Each live slice: a TPU that is gone or PREEMPTED is released. A new slice is checked idle (no process holding a
     TPU device), staged and started on all hosts. A running slice reports one line per host (worker number, marker,
     run_complete, leftover processes, chunks left, waiting); a host that never started is started again by its
     worker number (the host lock makes a second start of a live worker exit at once); a host marked running with
     no process left counts as finished (15 min after the start). Once every host is finished, the slice is
     released. A slice is released only on evidence that its workers are gone (every host answers and is
     finished, or the TPU is gone): a slice with hosts that stop answering for 60 min is flagged (ALERT) and kept
     for the operator. Once the run ends (complete, pool used up, or budget), a host that answers but never
     started counts as finished.
  3. Release: two observations 45 s apart; the slice stays "releasing" (and is retried every tick) until Jobman says
     LOST or CLOSED.
  4. Claiming one more free us-east5 slice of --types (largest first): only while the run is short, no host has
     reported the pool used up, no host is waiting on chunks in flight (more hosts wouldn't help then), fewer than
     --max-slices are live, and the chip-hours are under --claim-until (default 60% of --budget) -- or, with no
     slice live at all, under 85% of --budget, so a run whose slices were all preempted can resume.
It exits 0 once a host reports run_complete=yes and every slice is released, 3 if the run stopped short (budget
reached, pool used up, or no slice live and no budget left to claim one). State: --state (tied to --run and
--launch); the fleet never resumes from a state with open slices or claims (exit 4 at once: the operator checks them).
Each slice's hosts get their own deadline (WARMUP_LIMIT_S), granted once from the chip-hours not yet used or promised
to another live slice, so the slices together stay within --budget even when the fleet can't reach a host; a silent
slice (or host) is flagged ALERT and kept for the operator: a slice is released only on a clean report from every
host or the TPU gone. Signals go to the processes holding the run's lock file (fuser). One fleet per state file (lock).
Exit 4 also when a claim's outcome is unknown (claim_slot exit 3, or a timeout without a receipt) once the known
slices have drained, and when only flagged slices are left. One log line per event on stdout.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ANALYSIS = Path(os.environ.get("STAGE2_FLEET_ANALYSIS") or EXP / "runs/gemma4-e4b-openr1-sftrl-20261112/analysis")   # tests
REPO = EXP.parents[2]
STAGE_FILES = ["warmup/run_stage1.sh", "warmup/stage2.py", "warmup/pilot.py", "warmup/domain.py",
               "warmup/teacher_qwen38.json"]
PROMPT_FILES = ["shared_format.py", "shared_system_prompt.txt", "chat_template.jinja"]
ACC = re.compile(r"v(5p-(8|16|32|64|128|256|512)|6e-(16|32|64|128|256))")
RELEASE_GAP = float(os.environ.get("STAGE2_FLEET_RELEASE_GAP", 45))
SILENT_S = int(os.environ.get("STAGE2_FLEET_SILENT_S", 3600))   # no host answering this long: release
# after a slice's grant: the wrapper starting after the fleet's clock (START_LAG_S), the host's cleanup past its
# deadline (CLEANUP_S), and the next poll plus two release observations (RELEASE_LAG_S); all counted as committed
START_LAG_S = 600
RELEASE_LAG_S = int(os.environ.get("STAGE2_FLEET_RELEASE_LAG_S", 300 + 900 + 180))   # poll, slow probes, release
MIN_RUN_S = 3600   # run_stage1.sh keeps 30 min for cleanup and needs >10 min more, after ~15 min of setup   # a slice (or a restarted host) gets at least this long, or isn't started
CLEANUP_S = 1200   # a host's cleanup after its deadline: TERM, 90 s for children, snapshot deletion, slack
TAIL_S = START_LAG_S + CLEANUP_S + RELEASE_LAG_S
PER_SLICE_S = 12 * 60   # one slice's probes (describe, status) and two release observations, at their slowest
SHUTDOWN_RESERVE_S = 2700   # slow polls before the next check, stopping hosts, deleting snapshots, two releases
DEAD_GRACE_S = int(os.environ.get("STAGE2_FLEET_DEAD_GRACE_S", 900))
PROJECT = "vision-mix"   # claim_slot.py lists and claims TPUs in this project
MD = "http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number"


def log(msg):
  print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def sh(cmd, timeout):
  try:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=EXP)
    return r.returncode, r.stdout, r.stderr
  except subprocess.TimeoutExpired:
    return 124, "", "timeout"


def ssh(sl, command, worker="all", timeout=300):
  return sh(["timeout", "-k", "30", str(timeout), "gcloud", "compute", "tpus", "tpu-vm", "ssh", sl["tpu"], f"--project={PROJECT}",
             f"--zone={sl['zone']}", f"--worker={worker}", f"--command={command}"], timeout + 40)


def tpu_state(sl):
  rc, out, err = sh(["gcloud", "compute", "tpus", "tpu-vm", "describe", sl["tpu"], f"--project={PROJECT}", f"--zone={sl['zone']}",
                     "--format=value(state)"], 120)
  if rc != 0:
    return "GONE" if "NOT_FOUND" in err else "UNKNOWN"
  return out.strip() or "UNKNOWN"


def try_release(sl, recheck=None):
  """True once Jobman reports the claim LOST or CLOSED (two observations, RELEASE_GAP apart). recheck, if given, must
  confirm the slice is still clear before the second observation; if it doesn't, the release stops there."""
  last, ok = "", False
  for i in range(2):
    if i == 1 and recheck is not None and not ok and not recheck():
      sl.setdefault("withheld_since", time.time())   # counts toward the 60-min ALERT, like a withheld retry
      return False, "fresh probe not clean: second observation withheld"
    _, out, _ = sh([sys.executable, str(ANALYSIS / "claim_slot.py"), "release", sl["name"]], 120)
    last = out.strip() or last
    ok = ok or '"LOST"' in out or '"CLOSED"' in out   # a confirmation from either observation stands
    if i == 0 and not ok:
      time.sleep(RELEASE_GAP)
  sl["release_tries"] = sl.get("release_tries", 0) + 1
  return ok, last[-80:]


def receipt(name):
  f = ANALYSIS / f"claim-{name}.json"
  if not f.exists():
    return None
  c = json.loads(f.read_text())
  return dict(name=name, tpu=c["tpu"], zone=c["zone"], acc=c["accelerator"], hosts=int(c["hosts"]),
              claimed_at=f.stat().st_mtime)


def claim(state, a, types, region="us-east5"):
  while True:   # a fresh claim name every time (a persisted counter; an existing receipt is never reused)
    state["n_claims"] = state.get("n_claims", 0) + 1
    name = f"warmup2-{a.run}-{a.launch}-f{state['n_claims']}"
    if not (ANALYSIS / f"claim-{name}.json").exists():
      break
  state["pending_claim"] = name   # persisted first: a crash after the claim leaves a name to reconcile on restart
  save(a, state)
  rc, _, err = sh([sys.executable, str(ANALYSIS / "claim_slot.py"), "claim", region, name, ",".join(types)], 400)
  f = ANALYSIS / f"claim-{name}.json"
  try:
    c = json.loads(f.read_text()) if f.exists() else None
    if c is not None:
      tok = (c.get("claim") or {}).get("claim_token")
      bad = [k for k, ok in (
          ("hosts", type(c.get("hosts")) is int and c["hosts"] > 0),
          ("accelerator", isinstance(c.get("accelerator"), str) and c["accelerator"] in types),
          ("tpu", isinstance(c.get("tpu"), str) and re.fullmatch(r"[a-z0-9-]{1,63}", c["tpu"]) is not None),
          ("zone", isinstance(c.get("zone"), str) and re.fullmatch(region + r"-[a-z]", c["zone"]) is not None),
          ("claim_token", isinstance(tok, str) and len(tok) > 0)) if not ok]
      if not bad and c["hosts"] * 4 != chips(c["accelerator"]):
        bad = ["hosts vs accelerator"]
      if bad:
        raise ValueError(f"receipt fields {bad}")
  except Exception as e:  # pylint: disable=broad-except
    state["claim_blocked"] = name
    log(f"ALERT claim {name}: unreadable receipt ({type(e).__name__}); Jobman may hold it. No more claims")
    return None
  if c is None:
    if rc != 0:   # the helper failed or timed out: Jobman may hold a claim with no receipt; never claim again blind
      state["claim_blocked"] = name
      log(f"ALERT claim {name}: helper exit {rc} and no receipt ({err[-120:]}); Jobman may hold it. No more claims "
          "until the operator checks Jobman's active claims and clears pending_claim/claim_blocked in the state file")
      return None
    state.pop("pending_claim", None)   # exit 0 and no receipt: no slice was free (claim_slot claims nothing)
    return None
  state.pop("pending_claim", None)
  if not ACC.fullmatch(c["accelerator"]):
    return dict(name=name, tpu=c["tpu"], zone=c["zone"], acc=c["accelerator"], hosts=int(c["hosts"]),
                claimed_at=f.stat().st_mtime, phase="releasing", note="unsupported type", region=region)
  return dict(name=name, tpu=c["tpu"], zone=c["zone"], acc=c["accelerator"], hosts=int(c["hosts"]),
              claimed_at=f.stat().st_mtime, phase="new", region=region)


def idle(sl):
  """True if no host has a process holding a TPU device (an unowned READY slice can still be in use), False if one
  has (every host answered), None if not every host answered."""
  # privileged only: an unprivileged scan can miss another user's TPU process, so no answer means not idle
  # the listing must be real (dozens of descriptors on any VM) before a count of zero means anything
  cmd = ("sudo -n sh -c '[ \"$(id -u)\" = 0 ] || exit 1; L=$(ls -l /proc/[0-9]*/fd 2>&1); printf \"%s\" \"$L\" | grep -q denied && exit 1; [ $(printf \"%s\\n\" \"$L\" | wc -l) -gt 50 ] && "
         "echo busy $(printf \"%s\\n\" \"$L\" | grep -cE \"/dev/(accel|vfio)\")'")
  rc, out, _ = ssh(sl, cmd, timeout=240)
  vals = [int(l.split()[1]) for l in out.splitlines() if l.startswith("busy ") and l.split()[1].isdigit()]
  if len(vals) != sl["hosts"]:
    return None   # some host didn't answer: unknown, whatever the others said
  return not any(vals) if rc == 0 else None   # False: every host answered and one holds a TPU device


def stage(sl):
  rc, _, err = ssh(sl, "mkdir -p ~/warmup/prompts", timeout=600)
  if rc != 0:
    return f"mkdir: {err[-150:]}"
  for files, dest in ((STAGE_FILES, "~/warmup/"), ([str(REPO / "data/prompts" / f) for f in PROMPT_FILES],
                                                  "~/warmup/prompts/")):
    rc, _, err = sh(["timeout", "-k", "30", "600", "gcloud", "compute", "tpus", "tpu-vm", "scp", f"--project={PROJECT}",
                     f"--zone={sl['zone']}",
                     "--worker=all", *files, f"{sl['tpu']}:{dest}"], 660)
    if rc != 0:
      return f"scp: {err[-150:]}"
  return None


def stop_cmd(a, sig):
  """Signal exactly this run's worker processes on a host: every one of them holds the run's lock file open."""
  return (f"if command -v fuser >/dev/null; then fuser -k -{sig} ~/warmup/distill-{a.run}.lock >/dev/null 2>&1; "
          f"else pkill -{sig} -f '[r]un_stage1.sh distill {a.run}'; fi; true")


def start_cmd(a, sl, limit_s):
  r = a.regions[sl.get("region", "us-east5")]
  return (f"WARMUP_REGION={r['region']} WARMUP_PROMPTS_RUN={r['survey']} WARMUP_KEY_PART={r['key']} "
          f"WARMUP_LAUNCH={sl['tag']} WARMUP_LIMIT_S={int(limit_s)} setsid nohup bash "
          f"~/warmup/run_stage1.sh distill {a.run} {sl['acc']} >/dev/null 2>&1 < /dev/null &")


def status(a, sl):
  """{worker number: (marker D/F/R/N, run_complete, leftover (-1 unknown), chunks left or None, waiting)} or None if
  silent. Only a leftover of 0 is evidence that nothing of the run is left on a host."""
  t = f"{a.run}-{sl['tag']}"
  cmd = (f"w=$(curl -sf --noproxy '*' -m 10 -H 'Metadata-Flavor: Google' {MD} || echo x); "
         f"cd ~/warmup 2>/dev/null || {{ echo \"st $w N no x x no x x\"; exit 0; }}; "
         f"if [ -e DONE-{t} ]; then s=D; elif [ -e FAIL-{t} ]; then s=F; elif [ -e distill-{t}.err ]; then s=R; else s=N; fi; "
         f"c=no; grep -qs 'run_complete=yes' DONE-{t} && c=yes; "
         f"k=$(grep -so 'left_[a-z]*_chunks=[0-9]*' DONE-{t} | awk -F= '{{s+=$2}} END{{if (NR) print s}}'); "
         # leftover = processes holding a TPU device (every user, via sudo) + this run's wrapper/worker command lines;
         # any probe that fails makes it unknown (x), which is never read as clean
         # descriptors on a TPU device or on this run's lock file (every worker process, setup children included,
         # inherits the lock): counted only from a real listing
         f"l=x; o=$(sudo -n sh -c '[ \"$(id -u)\" = 0 ] || exit 1; L=$(ls -l /proc/[0-9]*/fd 2>&1); printf \"%s\" \"$L\" | grep -q denied && exit 1; [ $(printf \"%s\\n\" \"$L\" | wc -l) -gt 50 ] && "
         f"echo ok $(printf \"%s\\n\" \"$L\" | grep -cE \"/dev/(accel|vfio)|warmup/distill-{a.run}[.]lock\")' 2>/dev/null); "
         f"case \"$o\" in 'ok '[0-9]*) d=${{o#ok }}; g=$(pgrep -fc '[r]un_stage1.sh distill {a.run}|[s]tage2.py run'); r=$?; "
         f"if [ $r -le 1 ]; then l=$((d + g)); fi;; esac; "
         f"q=no; [ -e distill-{t}/work/waiting ] && q=yes; "
         f"tt=$(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(int(d[\"plain\"]),int(d[\"short\"]))' "
         f"distill-{t}/work/totals.json 2>/dev/null || echo x x); "
         f"echo \"st $w $s $c $l ${{k:-x}} $q $tt\"")
  _, out, _ = ssh(sl, cmd, timeout=240)
  hosts = {}
  for line in out.splitlines():
    f = line.split()
    if len(f) == 9 and f[0] == "st" and f[1].isdigit() and f[2] in ("D", "F", "R", "N"):
      hosts[int(f[1])] = (f[2], f[3] == "yes", int(f[4]) if f[4].isdigit() else -1,   # -1: unknown
                          int(f[5]) if f[5].isdigit() else None, f[6] == "yes")
      if f[7].isdigit() and f[8].isdigit():   # this region's totals as the host last read them (a monotone count)
        tot = sl.setdefault("totals", {"plain": 0, "short": 0})
        tot["plain"], tot["short"] = max(tot["plain"], int(f[7])), max(tot["short"], int(f[8]))
  return hosts or None


def clean(a, sl):
  """Fresh evidence: every host answers, with nothing of the run left (TPU devices, the run lock, its processes)."""
  h = status(a, sl)
  return h is not None and len(h) == sl["hosts"] and all(v[2] == 0 for v in h.values())


def chips(acc):
  """Chips in a slice type: v6e-N has N, v5p-N has N/2 (N counts TensorCores)."""
  kind, n = acc.split("-")
  return int(n) // 2 if kind == "v5p" else int(n)


def chip_hours(state, now):
  return sum(sl["hosts"] * 4 * ((sl.get("released_at") or now) - sl["claimed_at"]) / 3600 for sl in state["slices"])


def save(a, state):
  tmp = Path(a.state).with_suffix(".tmp")
  tmp.write_text(json.dumps(state, indent=1))
  tmp.replace(a.state)


def release_now(a, state, sl, why, recheck=None):
  sl["phase"] = "releasing"
  save(a, state)   # before Jobman hears of it: a restart never treats a released slice as ours to start
  ok, out = try_release(sl, recheck)
  sl["last_release"] = out
  if ok:
    sl["phase"], sl["released_at"] = "released", time.time()
  log(f"{sl['name']} {sl['tpu'][-8:]} {why}; release {'done' if ok else 'pending'} ({out})")


def committed(state, now, skip=None):
  """Chip-hours the live slices may still use: a started slice until its hosts' own deadline plus cleanup, an
  unstarted one the shutdown reserve (it is released, never started, if its time doesn't fit)."""
  total = 0.0
  n_live = (sum(1 for x in state["slices"] if x["phase"] != "released")
            + (1 if skip is not None and skip not in state["slices"] else 0))
  serial = n_live * PER_SLICE_S   # probes and releases run one slice after another
  for sl in state["slices"]:
    if sl["phase"] == "released" or sl is skip:
      continue
    end = (sl["started_at"] + sl["limit_s"] + TAIL_S + serial if "limit_s" in sl else now + SHUTDOWN_RESERVE_S + serial)
    total += sl["hosts"] * 4 * max(0.0, end - now) / 3600
  return total


def over_budget(a, state, extra_chips=0, persist=True):
  """True once the chip-hours used, plus what the live slices may still use, plus extra_chips for a minimum run,
  reach the budget; with persist, the fleet's stop is set (and saved) too."""
  if state.get("stop"):
    return True
  now = time.time()
  used = a.spent + chip_hours(state, now)
  if used + committed(state, now) + extra_chips * (MIN_RUN_S + TAIL_S) / 3600 > a.budget + 1e-6:
    if not persist:
      return True
    state["stop"] = "budget"
    save(a, state)
    log(f"budget: {used:.1f} chip-h used + {committed(state, now):.1f} committed >= {a.budget}: stopping")
    return True
  return False


def slice_limit(a, state, sl):
  """Seconds this slice's hosts may run (their own deadline, at most --slice-hours): the chip-hours left after what is used
  and what every other live slice may still use, less this slice's cleanup, over its chips. Granted once, so the
  slices together never pass the budget, even when the fleet can't reach a host."""
  now = time.time()
  chips_ = sl["hosts"] * 4
  n_live = sum(1 for x in state["slices"] if x["phase"] != "released") + (0 if sl in state["slices"] else 1)
  left = (a.budget - a.spent - chip_hours(state, now) - committed(state, now, skip=sl)
          - chips_ * (TAIL_S + n_live * PER_SLICE_S) / 3600)
  return max(0.0, min(a.slice_hours * 3600, left / chips_ * 3600))


def join_europe(a):
  """Europe joins once its survey's RUN appears in --eu-survey-file."""
  if "europe-west4" in a.regions or not a.eu_survey_file or not Path(a.eu_survey_file).exists():
    return
  run = Path(a.eu_survey_file).read_text().strip()
  if re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", run):
    a.regions["europe-west4"] = dict(region="europe-west4", survey=run, key=a.eu_key, types=a.eu_types.split(","))
    log(f"europe-west4 joins (survey {run}, part {a.eu_key})")


def tick(a, state, types, claim_until):
  join_europe(a)
  now = time.time()
  over_budget(a, state)
  live = [s for s in state["slices"] if s["phase"] != "released"]
  waiting = False
  state["waiting_regions"] = []   # regions with a host waiting on chunks in flight (this tick)
  for sl in live:
    over_budget(a, state)   # polls can take minutes each: the stop is decided again before every slice
    if sl["phase"] == "releasing":
      if "started_at" in sl and tpu_state(sl) not in ("GONE", "PREEMPTED", "TERMINATED"):
        if not clean(a, sl):   # a started slice is released only on fresh evidence, at every attempt
          sl.setdefault("withheld_since", time.time())
          log(f"{sl['name']} release retry withheld: hosts not clean right now")
          if time.time() - sl["withheld_since"] > 3600:
            sl["stuck"] = "release withheld for 60 min: hosts never reported clean"
            log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
          continue
        release_now(a, state, sl, "retrying release", lambda: clean(a, sl))
      elif "started_at" not in sl and tpu_state(sl) not in ("GONE", "PREEMPTED", "TERMINATED"):
        if idle(sl) is None:
          sl.setdefault("withheld_since", time.time())
          log(f"{sl['name']} release retry withheld: idle probe inconclusive")
          if time.time() - sl["withheld_since"] > 3600:
            sl["stuck"] = "release withheld for 60 min: idle probe never answered"
            log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
          continue
        release_now(a, state, sl, "retrying release", lambda: idle(sl) is not None)
      else:
        release_now(a, state, sl, "retrying release")
      if sl["phase"] == "releasing" and sl.get("release_tries", 0) >= 3 and time.time() - sl["claimed_at"] > 1200:
        sl["stuck"] = f"release not confirmed after {sl['release_tries']} tries"
        log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; check Jobman by hand")
      continue
    st = tpu_state(sl)
    if st in ("GONE", "PREEMPTED", "TERMINATED"):
      release_now(a, state, sl, f"TPU {st.lower()}")
      continue
    if sl["phase"] == "starting":
      sl["phase"] = "running"   # a launch cut off by a restart: read it by status like any running slice
    if sl["phase"] == "new":
      free = idle(sl)
      if free is not None:
        sl.pop("unknown_since", None)
        sl.pop("stuck", None)
      answered = lambda: idle(sl) is not None   # fresh: every host answers (nothing of ours was ever started there)
      if (state.get("stop") or state.get("complete") or state.get("exhausted")) and free is not None:
        release_now(a, state, sl, "not needed any more", answered)
        continue
      if free is None:   # inconclusive: never released on that; retried, then flagged for the operator
        sl.setdefault("unknown_since", time.time())
        if time.time() - sl["unknown_since"] > 1800:
          sl["stuck"] = "idle probe inconclusive for 30 min"
          log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
        continue
      if not free:
        state.setdefault("cooldown", {})[f"{sl.get('region', 'us-east5')}/{sl['acc']}"] = time.time() + 3600   # try other types meanwhile
        release_now(a, state, sl, "a host holds a TPU device already (busy); its type rests for an hour", answered)
        continue
      if slice_limit(a, state, sl) < MIN_RUN_S:   # probed and idle: released before staging if its time doesn't fit
        release_now(a, state, sl, "too little budget left for it; not staged", answered)
        continue
      err = stage(sl)
      if err:
        state.setdefault("cooldown", {})[f"{sl.get('region', 'us-east5')}/{sl['acc']}"] = time.time() + 3600
        release_now(a, state, sl, f"staging failed ({err}); its type rests for an hour", answered)
        continue
      if over_budget(a, state):   # staging can take minutes: decide again right before starting
        release_now(a, state, sl, "budget reached during staging; not started", answered)
        continue
      now_free = idle(sl)   # staging took minutes: idle again right before the start
      if now_free is not True:
        sl["final_unknown"] = sl.get("final_unknown", 0) + 1
        log(f"{sl['name']} not idle right before the start ({now_free}); not started this tick")
        if sl["final_unknown"] >= 3:
          sl["stuck"] = f"final idle probe not clean {sl['final_unknown']} times"
          log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
        continue
      t0 = time.time()   # the grant and the start share this clock
      sl["started_at"] = t0
      limit = slice_limit(a, state, sl)
      if limit < MIN_RUN_S:
        sl.pop("started_at")
        release_now(a, state, sl, f"only {limit / 60:.0f} min of budget left for it; not started", answered)
        continue
      sl["phase"], sl["limit_s"] = "starting", int(limit)
      # this acquisition's own tag (markers, logs, worker names): markers left by an earlier acquisition of the same
      # TPU are never read
      sl["tag"] = time.strftime("%H%M%S", time.gmtime(t0))
      save(a, state)   # before the start: after a crash here, the slice is read by status, never released as idle
      ssh(sl, start_cmd(a, sl, limit))
      sl["phase"] = "running"
      log(f"{sl['name']} {sl['tpu'][-8:]} {sl['acc']} x{sl['hosts']} hosts started")
      continue
    hosts = status(a, sl)
    if hosts is None:   # time-based: ticks come fast right after a claim
      sl.setdefault("silent_since", now)
      log(f"{sl['name']} no host answered for {(now - sl['silent_since']) / 60:.0f} min (TPU {st})")
      if state.get("stop") or state.get("complete") or state.get("exhausted"):
        ssh(sl, stop_cmd(a, "TERM"))   # if any host hears it, it stops
      if now - sl["silent_since"] >= SILENT_S:
        # never released without a clean report or the TPU gone: the operator decides (the hosts' own deadline
        # still bounds the workers)
        sl["stuck"] = f"no host answered for {(now - sl['silent_since']) / 60:.0f} min"
        log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
      continue
    sl.pop("silent_since", None)
    sl.pop("stuck", None)
    reg = sl.get("region", "us-east5")
    rt = state.setdefault("totals", {}).setdefault(reg, {"plain": 0, "short": 0})
    for k_ in rt:
      rt[k_] = max(rt[k_], sl.get("totals", {}).get(k_, 0))
    tot = {k_: sum(state["totals"][r_][k_] for r_ in state["totals"]) for k_ in ("plain", "short")}
    if tot["plain"] >= a.target_plain and tot["short"] >= a.target_short:
      state["complete"] = True   # the regions together hold the targets (disjoint parts: no row counted twice)
    for s_, c, left, k, q in hosts.values():
      state["complete"] = state.get("complete", False) or c
      if s_ == "D" and not c:
        # a host exits short of its region's targets only when its part has no chunk left and none in flight
        state.setdefault("exhausted_regions", {})[reg] = True
        europe_pending = bool(a.eu_survey_file) and "europe-west4" not in a.regions
        if all(state["exhausted_regions"].get(r_) for r_ in a.regions) and not europe_pending:
          state["exhausted"] = True
      if q and left != 0:   # a dead host's leftover flag doesn't count
        waiting = True
        if reg not in state["waiting_regions"]:
          state["waiting_regions"].append(reg)
    if state.get("stop") or state.get("complete"):   # TERM while any host may still run, a silent one included
      if any(s_ == "R" or left != 0 for s_, _, left, _, _ in hosts.values()) or len(hosts) < sl["hosts"]:
        ssh(sl, stop_cmd(a, "TERM"))
    # a host marked running with no process left died without a marker (killed outright): finished, once the
    # slice has run long enough that its wrapper must have started
    grace = now - sl.get("started_at", now) > DEAD_GRACE_S
    ending = bool(state.get("stop") or state.get("complete") or state.get("exhausted"))
    t = time.time()   # fresh: the probes before this can take minutes
    past = t > sl.get("started_at", t) + sl.get("limit_s", 43200) + START_LAG_S
    expired = t > sl.get("started_at", t) + sl.get("limit_s", 43200) + START_LAG_S + CLEANUP_S
    closed = sl.get("started_at", t) + sl.get("limit_s", 0) - t < MIN_RUN_S and t - sl.get("started_at", t) > 300
    finished = {w for w, (s_, _, left, _, _) in hosts.items()
                if left == 0 and (expired or s_ in ("D", "F") or (s_ == "R" and grace)
                                  or (s_ == "N" and (ending or past or closed)))}
    unknown = sorted(w for w, h in hosts.items() if h[2] < 0)
    if expired and unknown:   # past every deadline and the process probe still can't answer: never assumed clean
      sl["stuck"] = f"process probe inconclusive on hosts {unknown} past the deadline"
      log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
    if expired and any(left > 0 for _, _, left, _, _ in hosts.values()):
      # past every deadline yet processes remain: KILL this run's processes (the slice was idle when claimed, so
      # its vLLM processes are ours); released only once a host reports none
      ssh(sl, stop_cmd(a, "KILL"))
      sl["kills"] = sl.get("kills", 0) + 1
      log(f"{sl['name']} past its deadline with processes left: sent KILL ({sl['kills']})")
      if sl["kills"] >= 3:
        sl["stuck"] = f"processes still on the hosts after {sl['kills']} KILLs past the deadline"
        log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
    gone = sl.setdefault("missing_since", {})
    for w in range(sl["hosts"]):   # a host that stops answering is tracked on its own, not hidden by the others
      if w in hosts:
        gone.pop(str(w), None)
      else:
        gone.setdefault(str(w), now)
    long_gone = [w for w, t in gone.items() if now - t >= SILENT_S and int(w) not in finished]
    if long_gone and len(finished) + len(long_gone) == sl["hosts"]:
      # every answering host is finished, but some host never answers: never released without evidence
      sl["stuck"] = f"hosts {sorted(long_gone)} silent for {SILENT_S // 60}+ min"
      log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
    not_started = sorted(w for w, h in hosts.items() if h[0] == "N" and h[2] == 0 and w not in finished)   # clean
    window = sl.get("started_at", now) + sl.get("limit_s", 0) - time.time()
    if (not_started and window >= MIN_RUN_S and not (state.get("complete") or state.get("exhausted")) and now - sl.get("started_at", 0) > 300
        and not over_budget(a, state)):
      done_now = []
      for w in not_started:   # by worker number: a finished host is never started again
        left = sl["started_at"] + sl["limit_s"] - time.time()   # within the slice's own deadline
        if over_budget(a, state) or left < MIN_RUN_S:   # each start can block for minutes
          break
        ssh(sl, start_cmd(a, sl, left), worker=str(w))
        done_now.append(w)
      log(f"{sl['name']} started hosts {done_now} again (they had not started)")
      continue
    if len(finished) == sl["hosts"]:
      # failed well before its window's end (the worker's own engine timeout comes 30 min before the deadline):
      # not a normal expiry
      early = time.time() < sl.get("started_at", 0) + sl.get("limit_s", 0) - 2400
      if early and all(h[0] == "F" for h in hosts.values()):   # every host failed early: other types first
        state.setdefault("cooldown", {})[f"{sl.get('region', 'us-east5')}/{sl['acc']}"] = time.time() + 3600
      release_now(a, state, sl, f"all hosts finished [{''.join(sorted(h[0] for h in hosts.values()))}]",
                  lambda: clean(a, sl))
      if sl["phase"] == "releasing" and not sl.get("released_at") and "withheld" in str(sl.get("last_release", "")):
        sl["phase"] = "running"
        if time.time() - sl.get("withheld_since", time.time()) > 3600:
          sl["stuck"] = "release withheld for 60 min: hosts never stayed clean"
          log(f"ALERT {sl['name']} {sl['tpu']}: {sl['stuck']}; claim kept for the operator")
    else:
      log(f"{sl['name']} [{''.join(sorted(h[0] for h in hosts.values()))}]{' waiting' if waiting else ''}")
  live = [s for s in state["slices"] if s["phase"] != "released"]
  used = a.spent + chip_hours(state, time.time())
  short = not state.get("complete") and not state.get("exhausted") and not state.get("stop")
  room = used < claim_until or (not live and used < 0.85 * a.budget)
  rest = state.get("cooldown", {})
  if live and all(s.get("stuck") for s in live):
    return "operator"   # every live slice needs the operator (flagged ALERT): stop, and claim nothing more
  sl, fits = None, []
  for r_ in a.regions.values():
    if state.get("exhausted_regions", {}).get(r_["region"]):
      continue
    rfits = [t for t in r_["types"] if rest.get(f"{r_['region']}/{t}", 0) < time.time()   # not resting
             and slice_limit(a, state, dict(hosts=chips(t) // 4, phase="new")) >= MIN_RUN_S]   # the grant it would get
    fits += rfits
    if (short and r_["region"] not in state["waiting_regions"] and len(live) < a.max_slices and room and rfits
        and not state.get("claim_blocked") and sl is None):
      sl = claim(state, a, rfits, r_["region"])
  if sl is not None:
    if sl:
      state["slices"].append(sl)
      log(f"claimed {sl['name']} {sl['tpu'][-8:]} {sl['acc']} x{sl['hosts']}")
      return "again"   # stage and start it right away
  log(f"chip_h={used:.1f}/{a.budget} live={len(live)} totals={state.get('totals', {})} complete={state.get('complete', False)} "
      f"exhausted={state.get('exhausted', False)} stop={state.get('stop')}")
  if not live:
    if state.get("claim_blocked"):
      return "operator"
    if state.get("complete"):
      return "complete"
    resting = any(v > time.time() for v in state.get("cooldown", {}).values())
    if not short or not room or (not fits and not resting):
      return "short"
  return "wait"


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--run", required=True)
  ap.add_argument("--survey", required=True)
  ap.add_argument("--launch", required=True, help="HHMMSS: this fleet's launch tag (markers, worker names)")
  ap.add_argument("--types", default="v6e-64,v5p-64,v6e-32,v5p-32,v6e-16,v5p-16")
  ap.add_argument("--key", default="1:0", help="us-east5's part of the pool, MOD:R[,R] (disjoint from --eu-key)")
  ap.add_argument("--eu-survey", help="europe-west4's own stage-1 survey RUN: adds europe-west4 v6e slices")
  ap.add_argument("--eu-survey-file", help="a file that will hold the europe-west4 survey RUN once it is done: Europe "
                                           "joins at the first tick that finds it")
  ap.add_argument("--eu-types", default="v6e-64,v6e-32,v6e-16")
  ap.add_argument("--eu-key", default="3:2", help="europe-west4's part of the pool")
  ap.add_argument("--target-plain", type=int, default=32000, help="the run's targets, summed over the regions")
  ap.add_argument("--target-short", type=int, default=8000)
  ap.add_argument("--budget", type=float, default=250.0, help="chip-hours, all slices together")
  ap.add_argument("--spent", type=float, default=0.0, help="chip-hours already used by this stage before the fleet")
  ap.add_argument("--claim-until", type=float, help="stop adding slices past this many chip-hours")
  ap.add_argument("--max-slices", type=int, default=6)
  ap.add_argument("--slice-hours", type=float, default=2.0,
                  help="each slice's hosts stop after this long (so several slices share the budget); the fleet claims "
                       "again if the run is still short")
  ap.add_argument("--interval", type=int, default=300)
  ap.add_argument("--state", required=True)
  ap.add_argument("--resume-open", action="store_true",
                  help="operator restart between ticks: resume a state with open slices (never with a claim in flight)")
  a = ap.parse_args()
  for k in ("run", "survey") + (("eu_survey",) if a.eu_survey else ()):
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", getattr(a, k)):
      raise SystemExit(f"bad --{k.replace('_', '-')}")
  parts = {}
  for k in ("key",) + (("eu_key",) if a.eu_survey else ()):
    m = re.fullmatch(r"([0-9]+):([0-9]+(?:,[0-9]+)*)", getattr(a, k))
    if not m or any(int(x) >= int(m.group(1)) for x in m.group(2).split(",")):
      raise SystemExit(f"bad --{k.replace('_', '-')}")
    parts[k] = (int(m.group(1)), {int(x) for x in m.group(2).split(",")})
  if a.eu_survey or a.eu_survey_file:
    m = re.fullmatch(r"([0-9]+):([0-9]+(?:,[0-9]+)*)", a.eu_key)
    if not m or any(int(x) >= int(m.group(1)) for x in m.group(2).split(",")):
      raise SystemExit("bad --eu-key")
    parts["eu_key"] = (int(m.group(1)), {int(x) for x in m.group(2).split(",")})
  if "eu_key" in parts and (parts["key"][0] != parts["eu_key"][0] or parts["key"][1] & parts["eu_key"][1]):
    raise SystemExit("--key and --eu-key must use the same MOD and disjoint residues (no prompt in both regions)")
  if not re.fullmatch(r"[0-9]{6}", a.launch):
    raise SystemExit("bad --launch")
  if not 1 <= a.interval <= 300:
    raise SystemExit("--interval: at most 300 s (the release reserve assumes a poll at least every 5 min)")
  if not (MIN_RUN_S + 900) / 3600 <= a.slice_hours <= 12:
    raise SystemExit(f"--slice-hours: {(MIN_RUN_S + 900) / 3600} to 12 (a slice needs its minimum run plus setup)")
  types = a.types.split(",")
  eu_types = a.eu_types.split(",")
  if not all(ACC.fullmatch(t) for t in types) or not all(re.fullmatch(r"v6e-(16|32|64|128|256)", t) for t in eu_types):
    raise SystemExit(f"--types / --eu-types: v5p-8..512, v6e-16..256 (v6e only in europe-west4): {types} {eu_types}")
  a.regions = {"us-east5": dict(region="us-east5", survey=a.survey, key=a.key, types=types)}
  if a.eu_survey:
    a.regions["europe-west4"] = dict(region="europe-west4", survey=a.eu_survey, key=a.eu_key, types=eu_types)
  claim_until = a.claim_until if a.claim_until is not None else 0.6 * a.budget
  import fcntl
  lock = open(str(a.state) + ".lock", "a")   # kept open: the lock lasts as long as this process
  try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    raise SystemExit(f"another fleet process holds {a.state}.lock")
  main.lock = lock
  if Path(a.state).exists():
    state = json.loads(Path(a.state).read_text())
    if (state.get("run"), state.get("launch")) != (a.run, a.launch):
      raise SystemExit(f"{a.state} belongs to run {state.get('run')} launch {state.get('launch')}")
    open_ = [s["name"] for s in state["slices"] if s["phase"] != "released"]
    if a.resume_open and not state.get("pending_claim") and not state.get("claim_blocked"):
      # the operator stopped the fleet between ticks (no claim in flight) to change its settings: keep managing the
      # open slices exactly as saved
      log(f"resuming with open slices {open_} (operator restart; budget {a.budget})")
    elif open_ or state.get("pending_claim") or state.get("claim_blocked"):
      # no automatic recovery after a crash: the operator checks each claim and slice by hand
      log(f"ALERT {a.state} has open slices {open_} / pending claim {state.get('pending_claim')}: the fleet does not "
          "resume after a crash. Check them by hand, then start a new launch (new --launch and --state).")
      return 4
  else:
    state = dict(run=a.run, launch=a.launch, slices=[], n_claims=0)
  save(a, state)
  while True:
    r = tick(a, state, types, claim_until)
    save(a, state)
    if r == "complete":
      log("done: run complete, every slice released")
      return 0
    if r == "operator":
      log("ALERT stopping for the operator: "
          + (f"claim {state['claim_blocked']} may be held by Jobman without a receipt; " if state.get("claim_blocked") else "")
          + ", ".join(f"{s['name']} ({s.get('stuck')})" for s in state["slices"] if s["phase"] != "released"))
      return 4
    if r == "short":
      log(f"stopped short: complete=False exhausted={state.get('exhausted', False)} stop={state.get('stop')} "
          "(completion is read from DONE markers: a host lost right after the last count may hide it; check the "
          "run's counts from an in-region host)")
      return 3
    if r == "wait":
      time.sleep(a.interval)


if __name__ == "__main__":
  sys.exit(main())
