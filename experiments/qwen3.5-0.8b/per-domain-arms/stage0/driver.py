#!/usr/bin/env python3
"""Controller-side driver for stage 0 of the Qwen3.5-0.8B per-domain study (plan item qwen35-08b-domain-subset-eval).

User 2026-12-17: "start on those tpus already", "shouldnt v6e-32 also work", "launch more drivers, use every free
slot", "also support v5p". So it takes any free us-east5 v6e-8, v6e-32, v5p-8, v5p-16, v5p-32 or v5p-64 through Jobman,
under its own experiment (jobman_register.py), one engine per chip; many drivers share the run.

It is probe_driver.py's claim / recovery / release machinery (experiments/olmicro/tpu-parity/tools) with the work
replaced by this run's:
  stage    a tarball of per-domain-arms/{stage0, runs/splits, runs/items} to every worker (gcloud scp --worker=all),
           unpacked to ~/q35s0/src
  launch   run_stage0.sh RUN_ID HOST NUM_HOSTS detached on every worker (setsid; a lock makes a second launch a no-op);
           HOST is the worker's own agent-worker-number from the metadata server
  poll     worker 0's ~/q35s0/status every minute: "running: ...", "DONE" or "FAIL: ..."
  result   OUT/result.txt: the SERVING line, the FINAL line and the one-line SUMMARY (nothing else comes back)
  kill     the run's processes on every worker (probe_driver's cleanup and recovery send it before any release)
A lost slice (preemption) is released and the next claim resumes: every step of run_stage0.sh is idempotent and keeps
its outputs in gs://rebecca_east5/qwen35-08b-per-domain/stage0/RUN_ID (written from the VMs only). A FAIL on a live
slice stops the driver (a code problem), after its claim is released.

  driver.py OUT_DIR [--accs v6e-8,v6e-32,v5p-8,v5p-16,v5p-32,v5p-64] [--max-wait-h inf]
RUN_ID = s0-<sha256 of protocol.json and the staged items, 12 hex>: the same inputs resume the same run.
"""
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ARMS = HERE.parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / 'experiments/olmicro/tpu-parity/tools'))
import probe_driver as pd  # noqa: E402

JOBMAN_EXPERIMENT = 'qwen35-08b-per-domain-stage0-20261217'
WORKLOAD = 'q35s0'
HOSTS = {'v6e-8': 1, 'v6e-32': 8, 'v6e-64': 16, 'v5p-8': 1, 'v5p-16': 2, 'v5p-32': 4, 'v5p-64': 8}   # 4 chips per host
CHIPS = {'v6e-8': 8, 'v6e-32': 32, 'v6e-64': 64, 'v5p-8': 4, 'v5p-16': 8, 'v5p-32': 16, 'v5p-64': 32}
REGION = 'us-east5'
B = '~/q35s0'
# every process of the run lives in the transient unit q35s0-<claim> (systemd-run in drive()): stopping the units stops
# vLLM engines, Chromium and uploads with them; KILLED only when no q35s0-* unit is loaded and active any more
# KILLED only when both systemd queries succeed and the second lists no active q35s0-* unit
KILL = ("us=$(systemctl list-units --all --plain --no-legend 'q35s0-*') || { echo STILL_RUNNING; exit 0; }; ok=1; "
        "for u in $(echo \"$us\" | awk '{print $1}'); do sudo systemctl stop \"$u\" || ok=0; done; "
        "sudo systemctl reset-failed 'q35s0-*' 2>/dev/null; sleep 2; "
        "act=$(systemctl list-units --plain --no-legend --state=active,activating,deactivating,reloading 'q35s0-*') "
        "|| { echo STILL_RUNNING; exit 0; }; "
        "pgrep -f 'q35s0/src/per-domain-arms/stage0/[a-z_0-9]*[.](py|sh)' > /dev/null; left=$?; "
        "if [ $ok = 1 ] && [ -z \"$act\" ] && [ $left -eq 1 ]; then echo KILLED; else echo STILL_RUNNING; fi")
# IDLE only when fuser ran (sudo works, fuser exists) and found no process on any TPU device (fuser exit 1)
IDLE = ("command -v fuser > /dev/null && sudo -n true || { echo NOPROBE $(hostname); exit 0; }; "
        "ds=$(ls /dev/vfio/[0-9]* /dev/accel* 2>/dev/null); [ -n \"$ds\" ] || { echo NODEV $(hostname); exit 0; }; "
        "o=$(sudo fuser $ds 2>&1); r=$?; "
        "if [ $r -eq 1 ] && [ -z \"$o\" ]; then echo IDLE $(hostname); else echo BUSY $(hostname); fi")
WORKER_ID = "curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number"


def build_stage(out_dir):
  """The tarball every worker gets, and the run id: a sha256 over every staged file (the code with its runtime pins,
  the protocol, splits and items), so any change starts a new run and the same inputs resume the same run."""
  items = sorted((ARMS / 'runs/items').glob('*.jsonl'))
  splits = sorted((ARMS / 'runs/splits').glob('*.json'))
  if not items or not splits:
    raise SystemExit('runs/items or runs/splits is empty: run splits.py local and items.py local first')
  code = sorted(f for f in HERE.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix != '.pyc')
  blobs = [(f'per-domain-arms/{f.relative_to(ARMS)}', f.read_bytes(), f.stat().st_mode & 0o777)
           for f in code + items + splits]   # read once: the run id and the tarball are the same bytes
  h = hashlib.sha256()
  for arc, data, _ in blobs:
    h.update(arc.encode() + b'\0' + data + b'\0')
  run_id = f's0-{h.hexdigest()[:12]}'
  tar_path = pathlib.Path(out_dir) / f'stage-{run_id}-{os.getpid()}.tar'
  with tarfile.open(tar_path, 'w') as t:
    for arc, data, mode in blobs:
      ti = tarfile.TarInfo(arc)
      ti.size, ti.mode, ti.mtime = len(data), mode, 0
      t.addfile(ti, io.BytesIO(data))
  return run_id, tar_path


def hosts_of(cj):
  return HOSTS.get(json.loads(pathlib.Path(cj).read_text())['accelerator'], 1)


_REMOTE = pd.remote


def fenced_kill(claim_json):
  """The kill of one claim, scoped to that claim: first its fence file on the worker (B/fence-TAG, TAG = the claim
  name, lower case, as drive() names it), then a stop of its own unit q35s0-TAG only (the unit's cgroup holds every
  process of the run on that worker; KillMode=control-group). KILLED only when the fence exists and the unit is no
  longer active. The launch command and run_stage0.sh refuse to start once the fence exists, so a launch that reaches
  a worker late cannot start work after this kill confirmed; and a kill that itself arrives late touches nothing of a
  later claim on the same VM."""
  tag = pathlib.Path(claim_json).stem[len('claim-'):].lower()
  u = f'q35s0-{tag}.service'
  return (f"mkdir -p {B} && touch {B}/fence-{tag} || {{ echo STILL_RUNNING; exit 0; }}; "
          f"cg=$(systemctl show -p ControlGroup --value {u}) || {{ echo STILL_RUNNING; exit 0; }}; "
          f"sudo systemctl stop {u} 2>/dev/null; "
          f"a=$(systemctl show -p ActiveState --value {u}) || {{ echo STILL_RUNNING; exit 0; }}; "
          f"case \"$a\" in inactive|failed) ;; *) echo STILL_RUNNING; exit 0;; esac; "
          # a process stuck in uninterruptible I/O can outlive the unit's stop: the unit's cgroup must be empty too
          f"if [ -n \"$cg\" ] && [ -e /sys/fs/cgroup$cg/cgroup.procs ] && [ -n \"$(cat /sys/fs/cgroup$cg/cgroup.procs)\" ]; "
          f"then echo STILL_RUNNING; exit 0; fi; "
          f"sudo systemctl reset-failed {u} 2>/dev/null; echo KILLED")


def remote(op, claim_json, *args, timeout=600):
  """probe_driver.remote with the slice's host count, and the kill sent to every worker of a multi-host slice: KILLED
  only when every worker answers KILLED. Every kill (probe_driver's cleanup and restart recovery, stop_all) goes out
  fenced (fenced_kill)."""
  n = hosts_of(claim_json)
  os.environ['OLMICRO_HOSTS'] = str(n)
  if op in ('sh', 'shall') and args and args[0] == KILL:
    args = (fenced_kill(claim_json),) + tuple(args[1:])
    op = 'shall' if n > 1 else 'sh'
  if op == 'shall' and args and args[0].startswith(f'mkdir -p {B} && touch {B}/fence-') and n > 1:
    rc, out, err = _REMOTE('shall', claim_json, args[0], timeout=timeout)
    lines = [l.split()[-1] for l in out.splitlines() if l.startswith('@@W ')]
    hostnames = {l.split()[1] for l in out.splitlines() if l.startswith('@@W ')}
    ok = rc == 0 and len(hostnames) == n and lines and all(x == 'KILLED' for x in lines)
    return rc, 'KILLED' if ok else 'STILL_RUNNING', err
  return _REMOTE(op, claim_json, *args, timeout=timeout)


def gcloud_scp(claim, local, dest, n):
  return pd.run(['timeout', '-k', '30', '1700', 'gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', '--project=vision-mix',
                 f"--zone={claim['zone']}", f"--worker={'all' if n > 1 else 0}",
                 '--ssh-key-file=/home/chenyenru/.ssh/google_compute_engine', '--quiet', str(local),
                 f"rebecca@{claim['tpu']}:{dest}"], 1800)


def worker_lines(out, n, prefix):
  """{worker hostname: its last line} from a 'sh' (one host) or 'shall' (n hosts: '@@W HOSTNAME line') reply."""
  if n == 1:
    lines = [l.strip() for l in (out or '').splitlines() if l.strip()]
    return {'w0': lines[-1]} if lines and lines[-1].startswith(prefix) else {}
  got = {}
  for l in (out or '').splitlines():
    parts = l.split(None, 2)
    if len(parts) == 3 and parts[0] == '@@W' and parts[2].startswith(prefix):
      got[parts[1]] = parts[2].strip()
  return got


def stop_all(cj, name):
  """The run's units stopped on every worker (confirmed), before any release."""
  for _ in range(3):
    rc, out, _ = remote('sh', cj, KILL, timeout=300)
    if pd.kill_confirmed(rc, out):
      return True
  pd.log(f'{name} ALERT: run units not confirmed stopped')
  return False


def drive(stage, st, cap, claim, name, t0):
  """One claim: idle check, stage, launch (one systemd unit per worker), poll. Returns 'done', 'fail', 'lost'."""
  cj = pd.AN / f'claim-{name}.json'
  n = HOSTS[claim['accelerator']]
  os.environ['OLMICRO_HOSTS'] = str(n)
  run_id, tar_path = STAGE['run_id'], STAGE['tar']
  op = 'shall' if n > 1 else 'sh'

  def gone_or(result):
    return 'lost' if pd.tpu_state(claim) in pd.GONE_STATES else result

  if not str(claim.get('zone', '')).startswith(REGION + '-'):
    pd.log(f"{name} claimed outside {REGION} ({claim.get('zone')}): nothing staged")
    return 'fail'
  rc, out, _ = remote(op, cj, IDLE, timeout=300)
  idle = worker_lines(out, n, 'IDLE ')
  if len(idle) != n:
    pd.log(f'{name} not idle on every worker ({len(idle)}/{n} idle): {out[-200:]}')
    return gone_or('lost')   # released after the (no-op) kill; the next claim takes another slot

  sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
  rc, out, _ = remote('shall' if n > 1 else 'sh', cj, f'mkdir -p {B}/src {B}/logs && echo ok', timeout=300)
  if rc != 0:
    pd.log(f'{name} mkdir failed: {out[-200:]}')
    return gone_or('fail')
  rc, out, err = gcloud_scp(claim, tar_path, '~/q35s0/stage.tar', n)
  if rc != 0:
    pd.log(f'{name} scp failed: {(out + err)[-200:]}')
    return gone_or('fail')
  unpack = (f"cd {B} && test \"$(sha256sum stage.tar | cut -c1-64)\" = {sha} && rm -rf src.new && mkdir src.new && "
            f"tar -xf stage.tar -C src.new && rm -rf src && mv src.new src && echo STAGED")
  rc, out, _ = remote('shall' if n > 1 else 'sh', cj, unpack, timeout=600)
  staged = [l for l in out.splitlines() if l.rstrip().endswith('STAGED')]
  if rc != 0 or len(staged) != (n if n > 1 else 1):
    pd.log(f'{name} unpack failed: {out[-200:]}')
    return gone_or('fail')
  tag = name.lower()
  unit = f'q35s0-{tag}'
  deadline = int(time.time()) + 240   # a launch that reaches a worker after this starts nothing (run_stage0.sh too)
  launch = (f"[ -e {B}/fence-{tag} ] && {{ echo FENCED; exit 0; }}; "
            f"[ $(date +%s) -le {deadline} ] || {{ echo LATE; exit 0; }}; "
            f"h=$({WORKER_ID}); case $h in ''|*[!0-9]*) echo BAD_WORKER_ID; exit 1;; esac; "
            f"systemctl is-active --quiet {unit} || sudo systemd-run --unit={unit} --uid=$(id -u) --gid=$(id -g) "
            f"--setenv=HOME=$HOME --setenv=PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin:/usr/lib/google-cloud-sdk/bin "
            # the TPU runtime locks memory: a systemd unit's default RLIMIT_MEMLOCK makes TPU init fail ("Couldn't
            # mmap: Resource temporarily unavailable", the first serving check, 2026-12-18)
            f"--property=KillMode=control-group --property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 "
            f"--working-directory=$HOME/q35s0 bash $HOME/q35s0/src/per-domain-arms/stage0/run_stage0.sh "
            f"{run_id} $h {n} {DRIVER_ID} {tag} {deadline} {claim['accelerator']} > /dev/null 2>&1; "
            f"for i in $(seq 30); do grep -qx \"ACK {tag} $h\" {B}/ack 2>/dev/null && break; sleep 2; done; "
            f"cat {B}/ack 2>/dev/null || echo NO_ACK")
  rc, out, _ = remote(op, cj, launch, timeout=300)
  acks = worker_lines(out, n, 'ACK ')
  ids = sorted(int(v.split()[2]) for v in acks.values() if len(v.split()) == 3 and v.split()[1] == tag
               and v.split()[2].isdigit())
  if len(acks) != n or ids != list(range(n)):
    pd.log(f'{name} launch not acknowledged by every worker ({ids}): {out[-200:]}')
    return gone_or('fail')
  pd.log(f'{name} launched run {run_id} on {n} host(s) as {unit}')
  unknown, polls, bad_health = 0, 0, 0
  while True:
    time.sleep(pd.POLL_S)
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
    polls += 1
    if polls % 5 == 0:   # every worker's unit alive (or stopped because the run is finished); 3 bad checks in a row fail
      health = (f"systemctl is-active --quiet {unit} && echo ALIVE $(hostname) || "
                f"{{ test -e {B}/exit-ok-{tag} && echo FINISHED $(hostname) || echo DEAD $(hostname); }}")
      rc, hout, _ = remote(op, cj, health, timeout=300)
      replies = worker_lines(hout, n, ('ALIVE ', 'FINISHED ', 'DEAD '))
      dead = [h for h, l in replies.items() if l.startswith('DEAD ')]
      # a DEAD reply is definite (the unit stopped without the run being finished): fail at once; missing or unreadable
      # replies (ssh trouble) fail only after 3 checks in a row
      bad_health = bad_health + 1 if (rc != 0 or len(replies) != n) else 0
      if dead or bad_health >= 3:
        pd.log(f'{name} worker health: dead {dead}, {len(replies)}/{n} replied, rc {rc} ({bad_health} bad checks)')
        return gone_or('fail')
    rc, line, _ = remote('sh', cj, f"cat {B}/status 2>/dev/null || echo '{tag} running: starting'", timeout=180)
    line = (line or '').strip().splitlines()[-1] if line else ''
    if not line.startswith(tag + ' '):
      continue   # an ssh hiccup, or a status that is not this claim's
    line = line[len(tag) + 1:]
    if line == 'DONE':
      res = []
      for f in ('serving.line', 'final.line', 'summary.line'):
        rc, out, _ = remote('sh', cj, f'head -c 20000 {B}/{f}', timeout=180)
        res.append(out.strip())
      if not res[0].startswith('SERVING ') or not res[1].startswith('FINAL ') or not res[2].startswith('SUMMARY '):
        pd.log(f'{name} DONE but no FINAL/SUMMARY line: {res}')
        return gone_or('fail')
      if not stop_all(cj, name):   # 'done' skips probe_driver's cleanup kill: stop the units here, before release
        return 'fail'
      (pd.OUT / 'result.txt').write_text('\n'.join(res) + '\n')
      STAGE['finished'].write_text(res[1] + '\n')
      pd.log(f'{name} DONE {res[1][:300]}')
      return 'done'
    if line.startswith('FAIL'):
      pd.log(f'{name} {line[:400]}')
      return gone_or('fail')


STAGE = {}
DRIVER_ID = 'd0'


def main():
  global DRIVER_ID  # pylint: disable=global-statement
  args = sys.argv[1:]
  if not args or args[0].startswith('-'):
    raise SystemExit(__doc__)

  flags = [a for a in args[1:] if a.startswith('-')]
  if any(f not in ('--accs', '--max-wait-h') for f in flags) or len(flags) != len(set(flags)):
    raise SystemExit('options: --accs A,B,... and --max-wait-h H, each at most once, as separate values '
                     '(region and cap are fixed: us-east5, uncapped)')

  def opt(flag, default):
    return args[args.index(flag) + 1] if flag in args else default
  accs = opt('--accs', 'v6e-8,v6e-32,v6e-64,v5p-8,v5p-16,v5p-32,v5p-64')
  bad = [a for a in accs.split(',') if a not in HOSTS]
  if bad:
    raise SystemExit(f'only {REGION} and {sorted(HOSTS)} (the bucket and the layouts this run knows)')
  if '--accs' not in args:
    sys.argv += ['--accs', accs]
  sys.argv += ['--cap', 'inf', '--region', REGION]
  out_dir = pathlib.Path(sys.argv[1])
  DRIVER_ID = ''.join(ch for ch in out_dir.name.lower() if ch.isalnum() or ch == '-')[:40] or 'd0'
  out_dir.mkdir(parents=True, exist_ok=True)
  run_id, tar_path = build_stage(out_dir)
  STAGE.update(run_id=run_id, tar=tar_path)
  pd.CHIPS.update(CHIPS)
  pd.CLAIM_EXPERIMENT = JOBMAN_EXPERIMENT
  pd.KILL = KILL
  pd.PROBE_WORKLOAD = WORKLOAD
  pd.remote = remote
  pd.drive = drive
  # gone means gone: a slice still STOPPING or DELETING may run work, so it is not released without a confirmed kill
  pd.GONE_STATES = {'GONE', 'PREEMPTED', 'TERMINATED', 'STOPPED'}
  # many drivers share the run: once one has seen it finished (FINISHED in their common parent dir), the others claim
  # nothing more and stop (claim_one's ClaimConfigError path: no claim exists, the driver exits)
  finished = out_dir.parent / f'FINISHED-{run_id}'
  base_claim = pd.claim_one

  def claim_one(name, region, accs):
    if finished.exists():
      raise pd.ClaimConfigError(f'run {run_id} finished ({finished}); no more claims')
    return base_claim(name, region, accs)
  pd.claim_one = claim_one
  STAGE['finished'] = finished
  base_name = pd.unique_name
  pd.unique_name = lambda base: base_name(base.replace('olmicro-probe-', 'q35s0-'))
  # probe_driver.main reads `stage out`; the stage argument is unused by this drive()
  sys.argv = [sys.argv[0], str(out_dir), str(out_dir)] + sys.argv[2:]
  print(f'run {run_id}; stage {tar_path}', flush=True)
  return pd.main()


if __name__ == '__main__':
  sys.exit(main())
