#!/usr/bin/env python3
"""Controller-side driver of one Qwen3.5-0.8B training job (TRACK-T.md): the gate + smokes, or one SFT or RL run of the
per-domain arms, on one us-east5 v6e-8 at a time (or worker 0 of a v6e-32 as a 4-chip slice: smokes, or a job whose
"accs" names it), until the job is done (cap inf, wait inf by default).

probe_driver.py's claim / recovery / release machinery (experiments/olmicro/tpu-parity/tools: Jobman claims through
claim_slot.py under this study's training experiment, the two-observation release, preemption retries) with this
drive():
  idle      every chip free (no process holds /dev/vfio/N), else the slice is released and another claimed
  runtime   tpu-parity remote.sh stage BUNDLE (MaxText fork qwen35-08b + tunix + plugin; through the bucket cache):
            files only; t_host.sh runs host_setup.sh base / vllm inside the claim's unit, so the fenced kill covers it
  stage     a tarball of per-domain-arms/{train,data,stage0}, label-budget/rl/entry.py (as train/lb_entry.py), the
            E4B SFT worker (run_sft.py, batch_checks.py) and job.json to ~/q35t/src (scp, sha256 checked)
  launch    train/t_host.sh TAG DEADLINE ACC as the transient unit q35t-TAG (sudo systemd-run as this user), fenced
  poll      ~/q35t/status every minute: "TAG running: ...", "TAG DONE" (then ~/q35t/result-TAG.line), "TAG FAIL: ..."
  result    OUT/result.txt: the one result line (nothing else comes back from the VM)
A lost slice (preemption) is released and the next claim resumes the same job (t_host.sh: create-once conversion,
checkpoint resume, a committed final checkpoint is not retrained). A FAIL on a live slice stops the driver after its
claim is released (a code or data problem: look at ~/q35t/logs on the next slice or rerun).

  driver.py OUT_DIR --job JOB_JSON [--max-wait-h H] [--bundle DIR]
JOB_JSON (job_spec): {"kind": "smoke"|"sft"|"rl", "run": NAME, "mode": "thinking"|"nonthinking", ...}; copied to
OUT_DIR/job.json on the first start; a restart must pass the same job.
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

JOBMAN_EXPERIMENT = 'qwen35-08b-per-domain-train-20261218'
WORKLOAD = 'q35t'
REGION = 'us-east5'
ACCS = ('v6e-8', 'v6e-32')
CHIPS = {'v6e-8': 8, 'v6e-32': 32}   # billed chips: the whole slice
B = '~/q35t'
LB_ENTRY = REPO / 'experiments/olmicro/label-budget/rl/entry.py'
SFT_WORKER = REPO / 'experiments/gemma4-e4b/openr1-sftrl/sft/worker'
DEFAULT_BUNDLE = ARMS / 'runs/train-bundle/40cd82ab'   # qwen35-08b + the GDN left-padding fix
# a sentinel: every kill goes out as fenced_kill(claim) (remote() swaps it), which stops only that claim's unit
KILL = 'Q35T_FENCED_KILL'
IDLE = ("command -v fuser > /dev/null && sudo -n true || { echo NOPROBE; exit 0; }; "
        "ds=$(ls /dev/vfio/[0-9]* /dev/accel* 2>/dev/null); [ -n \"$ds\" ] || { echo NODEV; exit 0; }; "
        "o=$(sudo fuser $ds 2>&1); r=$?; if [ $r -eq 1 ] && [ -z \"$o\" ]; then echo IDLE; else echo BUSY; fi")
KINDS = {'smoke': {'run', 'mode', 'sft_mode', 'accs'},
         'sft': {'run', 'mode', 'data', 'lr', 'epochs', 'sft_max_length', 'accs', 'sft_variant'},
         'rl': {'run', 'mode', 'data', 'lr', 'passes', 'init', 'ckpt_every', 'sql_dbs', 'accs'}}


def job_spec(path):
  """The job, checked: kind, a safe run name, mode, and only the fields its kind takes. Data paths are inside the
  bucket's qwen35-08b-per-domain/data/ (t_host.sh checks the same); init is base or an SFT run's model_params."""
  j = json.loads(pathlib.Path(path).read_text())
  kind = j.get('kind')
  if kind not in KINDS:
    raise SystemExit(f'job kind {kind!r}: one of {sorted(KINDS)}')
  extra = set(j) - KINDS[kind] - {'kind', 'note'}
  if extra:
    raise SystemExit(f'job fields {sorted(extra)} not taken by kind {kind}')
  run = str(j.get('run', ''))
  if not run or any(not (c.isalnum() or c in '._-') for c in run) or len(run) > 100:
    raise SystemExit(f'bad run name {run!r}')
  if j.get('mode') not in ('thinking', 'nonthinking') or j.get('sft_mode', 'thinking') not in ('thinking', 'nonthinking'):
    raise SystemExit('mode: thinking or nonthinking')
  variant = j.get('sft_variant')
  if 'sft_variant' in j:
    # TRAINING-PLAN.md decision 3: non-thinking SFT in two variants; the variant is part of the run name, so the two runs
    # never share a checkpoint path (and A3's RL init names the matching SFT run)
    if variant not in ('final', 'trace') or j.get('mode') != 'nonthinking':
      raise SystemExit('sft_variant: final or trace, non-thinking mode only')
    if f'-{variant}' not in run:
      raise SystemExit(f'run name {run!r} must contain -{variant} (sft_variant {variant})')
  accs = j.get('accs')
  if accs is not None and (not isinstance(accs, list) or not accs or any(a not in ACCS for a in accs)):
    raise SystemExit(f'accs {accs!r}: a non-empty list of {list(ACCS)}')
  if kind in ('sft', 'rl'):
    d = str(j.get('data', ''))
    if not d.startswith('qwen35-08b-per-domain/data/') or not d.endswith('.parquet') or '..' in d:
      raise SystemExit(f'data {d!r}: a parquet under qwen35-08b-per-domain/data/ in rebecca_east5')
    float(j['lr'])
  if kind == 'rl':
    init = j.get('init', 'base')
    if init != 'base' and not (init.startswith('qwen35-08b-per-domain/sft/') and init.endswith('/model_params')
                               and '..' not in init):
      raise SystemExit(f'init {init!r}: base or qwen35-08b-per-domain/sft/RUN/checkpoints/STEP/model_params')
  return j


def build_stage(out_dir, job):
  """The tarball the VM gets (~/q35t/src): per-domain-arms/{train,data,stage0} (code, no caches), the label-budget RL
  entry as train/lb_entry.py, the E4B SFT worker files into train/, and job.json."""
  def files(d):
    return sorted(f for f in d.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix != '.pyc')
  blobs = []
  for sub in ('train', 'data', 'stage0'):
    for f in files(ARMS / sub):
      blobs.append((f'per-domain-arms/{f.relative_to(ARMS)}', f.read_bytes(), f.stat().st_mode & 0o777))
  blobs.append(('per-domain-arms/train/lb_entry.py', LB_ENTRY.read_bytes(), 0o644))
  for n in ('run_sft.py', 'batch_checks.py'):
    blobs.append((f'per-domain-arms/train/{n}', (SFT_WORKER / n).read_bytes(), 0o644))
  blobs.append(('job.json', json.dumps(job, indent=1, sort_keys=True).encode(), 0o644))
  names = [a for a, _, _ in blobs]
  if len(names) != len(set(names)):
    raise SystemExit('two staged files share a path')
  tar_path = pathlib.Path(out_dir) / f'stage-{os.getpid()}.tar'
  with tarfile.open(tar_path, 'w') as t:
    for arc, data, mode in blobs:
      ti = tarfile.TarInfo(arc)
      ti.size, ti.mode, ti.mtime = len(data), mode, 0
      t.addfile(ti, io.BytesIO(data))
  return tar_path


_REMOTE = pd.remote


def fenced_kill(claim_json):
  """The kill of one claim, scoped to it (stage0 driver's fenced_kill): the fence file B/fence-TAG first (t_host.sh and
  the launch refuse to start once it exists), then the claim's own unit q35t-TAG, which holds everything
  of the job (runtime setup included); KILLED only when the fence exists, the unit is inactive and its cgroup empty."""
  tag = pathlib.Path(claim_json).stem[len('claim-'):].lower()
  u = f'q35t-{tag}.service'
  return (f"mkdir -p {B} && touch {B}/fence-{tag} || {{ echo STILL_RUNNING; exit 0; }}; "
          f"cg=$(systemctl show -p ControlGroup --value {u}) || {{ echo STILL_RUNNING; exit 0; }}; "
          f"sudo systemctl stop {u} 2>/dev/null; "
          f"a=$(systemctl show -p ActiveState --value {u}) || {{ echo STILL_RUNNING; exit 0; }}; "
          f"case \"$a\" in inactive|failed) ;; *) echo STILL_RUNNING; exit 0;; esac; "
          f"if [ -n \"$cg\" ] && [ -e /sys/fs/cgroup$cg/cgroup.procs ] && [ -n \"$(cat /sys/fs/cgroup$cg/cgroup.procs)\" ]; "
          f"then echo STILL_RUNNING; exit 0; fi; "
          f"sudo systemctl reset-failed {u} 2>/dev/null; echo KILLED")


def remote(op, claim_json, *args, timeout=600):
  """probe_driver.remote on one host (OLMICRO_HOSTS=1), every kill sent fenced."""
  os.environ['OLMICRO_HOSTS'] = '1'
  if op in ('sh', 'shall') and args and args[0] == KILL:
    args = (fenced_kill(claim_json),) + tuple(args[1:])
    op = 'sh'
  return _REMOTE(op, claim_json, *args, timeout=timeout)


def gcloud_scp(claim, local, dest):
  return pd.run(['timeout', '-k', '30', '1700', 'gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', '--project=vision-mix',
                 f"--zone={claim['zone']}", '--worker=0', '--ssh-key-file=/home/chenyenru/.ssh/google_compute_engine',
                 '--quiet', str(local), f"rebecca@{claim['tpu']}:{dest}"], 1800)


def last_line(out):
  lines = [l.strip() for l in (out or '').replace('\r', '\n').splitlines() if l.strip()]
  return lines[-1] if lines else ''


def drive(stage, st, cap, claim, name, t0):
  """One claim: idle check, runtime stage, job stage, launch, poll. Returns 'done', 'fail' or 'lost'."""
  del st, cap, t0
  cj = pd.AN / f'claim-{name}.json'
  tar_path = STAGE['tar']

  def gone_or(result):
    return 'lost' if pd.tpu_state(claim) in pd.GONE_STATES else result

  if not str(claim.get('zone', '')).startswith(REGION + '-') or claim.get('accelerator') not in JOB_ACCS:
    pd.log(f"{name} claimed {claim.get('accelerator')} in {claim.get('zone')}: not a {REGION} {JOB_ACCS}, nothing staged")
    return 'fail'
  rc, out, _ = remote('sh', cj, IDLE, timeout=300)
  if last_line(out) != 'IDLE':
    pd.log(f'{name} not idle: {out[-200:]}')
    return gone_or('lost')
  rc, out, _ = remote('stage', cj, str(stage), timeout=1500)
  last = last_line(out).split()
  if rc != 0 or len(last) != 3 or last[0] != 'STAGED':
    pd.log(f'{name} runtime stage failed: {out[-200:]}')
    return gone_or('fail')
  sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
  rc, out, _ = remote('sh', cj, f'mkdir -p {B}/src {B}/logs && echo ok', timeout=300)
  if rc != 0:
    return gone_or('fail')
  rc, out, err = gcloud_scp(claim, tar_path, '~/q35t/stage.tar')
  if rc != 0:
    pd.log(f'{name} scp failed: {(out + err)[-200:]}')
    return gone_or('fail')
  unpack = (f"cd {B} && test \"$(sha256sum stage.tar | cut -c1-64)\" = {sha} && rm -rf src.new && mkdir src.new && "
            f"tar -xf stage.tar -C src.new && rm -rf src && mv src.new src && echo STAGED")
  rc, out, _ = remote('sh', cj, unpack, timeout=600)
  if rc != 0 or last_line(out) != 'STAGED':
    pd.log(f'{name} unpack failed: {out[-200:]}')
    return gone_or('fail')
  unknown = 0
  tag = name.lower()
  unit = f'q35t-{tag}'
  pin = pd.OUT / 'pinned-accelerator'
  if not pin.exists():   # the job keeps this layout from now on (checkpoint steps and the SFT restore guard depend on
    tmp = pin.with_suffix('.tmp')                  # it); written before the launch, so no checkpoint predates it;
    tmp.write_text(claim['accelerator'] + '\n')    # atomically (an interrupted write leaves no empty pin)
    tmp.replace(pin)
  deadline = int(time.time()) + 240
  launch = (f"[ -e {B}/fence-{tag} ] && {{ echo FENCED; exit 0; }}; "
            f"[ $(date +%s) -le {deadline} ] || {{ echo LATE; exit 0; }}; "
            f"systemctl is-active --quiet {unit} || sudo systemd-run --unit={unit} --uid=$(id -u) --gid=$(id -g) "
            f"--setenv=HOME=$HOME --setenv=PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin:/usr/lib/google-cloud-sdk/bin "
            f"--property=KillMode=control-group --property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 "
            f"--working-directory=$HOME/q35t bash $HOME/q35t/src/per-domain-arms/train/t_host.sh {tag} {deadline} "
            f"{claim['accelerator']} > /dev/null 2>&1; "
            f"for i in $(seq 30); do grep -qx \"ACK {tag} 0\" {B}/ack 2>/dev/null && break; sleep 2; done; "
            f"cat {B}/ack 2>/dev/null || echo NO_ACK")
  rc, out, _ = remote('sh', cj, launch, timeout=300)
  if last_line(out) != f'ACK {tag} 0':
    pd.log(f'{name} launch not acknowledged: {out[-200:]}')
    return gone_or('fail')
  pd.log(f'{name} launched {JOB["kind"]} {JOB["run"]} as {unit}')
  polls, bad_health, last_status = 0, 0, ''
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
    if polls % 5 == 0:
      health = (f"systemctl is-active --quiet {unit} && echo ALIVE || "
                f"{{ test -e {B}/exit-ok-{tag} && echo FINISHED || echo DEAD; }}")
      rc, hout, _ = remote('sh', cj, health, timeout=300)
      h = last_line(hout)
      bad_health = bad_health + 1 if h not in ('ALIVE', 'FINISHED', 'DEAD') else 0
      if h == 'DEAD':
        rc, st_line, _ = remote('sh', cj, f'cat {B}/status 2>/dev/null', timeout=180)
        if not last_line(st_line).startswith(f'{tag} DONE'):
          pd.log(f'{name} unit {unit} is dead: {last_line(st_line)[:300]}')
          return gone_or('fail')
      if bad_health >= 3:
        pd.log(f'{name} no health reply 3 times in a row')
        return gone_or('fail')
    rc, line, _ = remote('sh', cj, f"cat {B}/status 2>/dev/null || echo '{tag} running: starting'", timeout=180)
    line = last_line(line)
    if not line.startswith(tag + ' '):
      continue
    line = line[len(tag) + 1:]
    if line != last_status:
      pd.log(f'{name} {line[:1200]}')
      last_status = line
    if line == 'DONE' or line.startswith('FAIL'):
      res = ''
      for _ in range(3):   # one ssh hiccup must not turn a DONE into a failure; a reply counts only with ssh exit 0
        # remote.sh sh returns the last line only: one prefixed line, accepted with ssh exit 0
        rc, out, _ = remote('sh', cj, f"r=$(cat {B}/result-{tag}.line 2>/dev/null) && [ -n \"$r\" ] && "
                            f"printf 'RESULT_OK %s\\n' \"$r\"", timeout=180)
        got = last_line(out)
        if rc == 0 and got.startswith('RESULT_OK '):
          res = got[len('RESULT_OK '):]
          break
        time.sleep(30)
      if res:
        (pd.OUT / 'result.txt').write_text(res + '\n')
        pd.log(f'{name} RESULT {res[:2000]}')
      if line == 'DONE' and res:
        # probe_driver releases a 'done' claim without its own kill: the unit is stopped (confirmed) here first
        # (Codex c20261218-120441; stage0 driver's stop_all)
        for _ in range(3):
          rc, out, _ = remote('sh', cj, KILL, timeout=300)
          if pd.kill_confirmed(rc, out):
            return 'done'
        if pd.tpu_state(claim) in pd.GONE_STATES:   # the work is done and the TPU gone: nothing left to stop
          return 'done'
        pd.log(f'{name} ALERT: unit {unit} not confirmed stopped after DONE')
        return 'fail'
      return gone_or('fail')


STAGE = {}
JOB = {}
RUN_LOCK = {}
JOB_ACCS = []


def main():
  args = sys.argv[1:]
  if not args or args[0].startswith('-') or '--job' not in args:
    raise SystemExit(__doc__)
  flags = [a for a in args[1:] if a.startswith('-')]
  if any(f not in ('--job', '--max-wait-h', '--bundle') for f in flags) or len(flags) != len(set(flags)):
    raise SystemExit('options: --job JSON, --max-wait-h H, --bundle DIR (each once; region us-east5, cap inf)')

  def opt(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default
  out_dir = pathlib.Path(args[0])
  out_dir.mkdir(parents=True, exist_ok=True)
  job = job_spec(opt('--job'))
  # OUT_DIR's claims.lock before anything is written there (probe_driver.lock_out_dir, idempotent in this process, so
  # pd.main takes it again without waiting): two launches on one folder cannot both write job.json (Codex
  # c20261218-195602)
  pd.OUT = out_dir
  if not pd.lock_out_dir(out_dir):
    raise SystemExit(f'another driver holds {out_dir}/claims.lock or runs on {out_dir}')
  saved = out_dir / 'job.json'
  if saved.exists() and json.loads(saved.read_text()) != job:
    raise SystemExit(f'{saved} holds another job; use a new OUT_DIR')
  # one driver per run name on this controller, whatever its OUT_DIR (two would train into the same bucket prefix;
  # Codex c20261218-125406); held for the process's life
  import fcntl  # pylint: disable=import-outside-toplevel
  locks = ARMS / 'runs/train/run-locks'
  locks.mkdir(parents=True, exist_ok=True)
  RUN_LOCK['f'] = open(locks / f"{job['run']}.lock", 'a+')
  try:
    fcntl.flock(RUN_LOCK['f'], fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    raise SystemExit(f"another driver on this controller runs {job['run']}")
  # the run belongs to its first OUT_DIR for good: that folder's state.json holds any claim left open (an unconfirmed
  # stop), which only a driver on the same folder recovers (Codex c20261218-190904)
  RUN_LOCK['f'].seek(0)
  owner = RUN_LOCK['f'].read().strip()
  if owner and owner != str(out_dir.resolve()):
    raise SystemExit(f"run {job['run']} belongs to {owner}; relaunch it there")
  if not owner:
    RUN_LOCK['f'].write(str(out_dir.resolve()) + '\n')
    RUN_LOCK['f'].flush()
  saved.write_text(json.dumps(job, indent=1, sort_keys=True) + '\n')
  JOB.update(job)
  bundle = pathlib.Path(opt('--bundle', str(DEFAULT_BUNDLE)))
  for f in ('maxtext-patched.tar.gz', 'maxtext-d1e1677.tar.gz', 'olmicro-plugin.tar.gz', 'tunix.tar.gz'):
    if not (bundle / f).is_file():
      raise SystemExit(f'bundle {bundle} has no {f} (train/build_bundle.sh)')
  STAGE['tar'] = build_stage(out_dir, job)
  pd.CHIPS.update(CHIPS)
  pd.CLAIM_EXPERIMENT = JOBMAN_EXPERIMENT
  pd.KILL = KILL
  pd.PROBE_WORKLOAD = WORKLOAD
  pd.remote = remote
  pd.drive = drive
  pd.GONE_STATES = {'GONE', 'PREEMPTED', 'TERMINATED', 'STOPPED'}
  # once work has started on an accelerator type the job stays on it (pinned-accelerator, written at the first launch)
  pin = out_dir / 'pinned-accelerator'
  base_claim = pd.claim_one

  def claim_one(name, region, accs):
    if pin.exists():
      accs = pin.read_text().strip()
      if accs not in ACCS:
        raise pd.ClaimConfigError(f'{pin} holds {accs!r}, not one of {list(ACCS)}; fix it by hand')
    return base_claim(name, region, accs)
  pd.claim_one = claim_one
  base_name = pd.unique_name
  pd.unique_name = lambda base: base_name(base.replace('olmicro-probe-', 'q35t-'))
  # smokes take a v6e-8 or a v6e-32's worker 0; runs a v6e-8 unless the job names accs (a run keeps its first layout)
  JOB_ACCS[:] = list(job.get('accs', ['v6e-8', 'v6e-32'] if job['kind'] == 'smoke' else ['v6e-8']))
  sys.argv = [sys.argv[0], str(bundle), str(out_dir), '--cap', 'inf', '--region', REGION, '--accs', ','.join(JOB_ACCS),
              '--max-wait-h', opt('--max-wait-h', 'inf')]
  print(f"job {job['kind']} {job['run']}; stage {STAGE['tar']}; bundle {bundle}", flush=True)
  return pd.main()


if __name__ == '__main__':
  sys.exit(main())
