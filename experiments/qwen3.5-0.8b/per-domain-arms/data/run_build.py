#!/usr/bin/env python3
"""Controller side of build track D: claim one us-east5 single-host TPU VM through Jobman (experiment
qwen35-08b-per-domain-stage0-20261217, as stage0/driver.py does), stage the code and the local inputs to worker 0, run
host_build.sh detached there, poll one status line per domain, release the claim when every step has ended.

  run_build.py STEPS [--accs v6e-8,v5p-8] [--claim NAME] [--experiment ID]
      STEPS: comma list of math,sql,charts,ps, or variant (alone: schema v2 upgrade of every published domain)
  run_build.py status NAME                                    one poll of an existing claim's status lines
  run_build.py release NAME                                   stop host_build on the VM, then release the claim

Staged (controller -> VM, ingress only): per-domain-arms/{data,stage0} code, runs/splits/{math,charts}.json, the pinned tokenizer.json, the merged Vero chart parquets (~57 MB) and the
controller-built math output (OUT_MATH). Nothing comes back but status lines.
"""
import io
import json
import os
import pathlib
import secrets
import signal
import subprocess
import sys
import tarfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ARMS = HERE.parent
REPO = HERE.parents[3]
AN = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis'
DEFAULT_EXPERIMENT = 'qwen35-08b-per-domain-stage0-20261217'
EXPERIMENT = DEFAULT_EXPERIMENT
SCRATCH = pathlib.Path(os.environ.get('TRACKD_SCRATCH', '/tmp/claude-1000/-home-chenyenru-repo-sft-rl-code/'
                                      'ab3905be-f133-49a4-bdc1-9198b3386ff5/scratchpad/trackd'))
TOKENIZER = pathlib.Path(os.environ.get('QWEN35_TOKENIZER', SCRATCH.parent / 'qwen35tok/snap/tokenizer.json'))
CHARTS = pathlib.Path('/home/chenyenru/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged/chart_ocr')
OUT_MATH = SCRATCH / 'out/math'
KEY = '/home/chenyenru/.ssh/google_compute_engine'
B = '~/q35d'
LOG = SCRATCH / 'run_build.log'


def log(msg):
  line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
  print(line, flush=True)
  with open(LOG, 'a') as f:
    f.write(line + '\n')


def run(cmd, timeout=600):
  try:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr
  except subprocess.TimeoutExpired:
    return 124, '', 'timeout'


def receipt(name):
  return json.loads((AN / f'claim-{name}.json').read_text())


def ssh(c, cmd, timeout=300):
  return run(['timeout', '-k', '30', str(timeout), 'gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', f"rebecca@{c['tpu']}",
              '--project=vision-mix', f"--zone={c['zone']}", '--worker=0', f'--ssh-key-file={KEY}', '--quiet',
              f'--command={cmd}'], timeout + 60)


def scp(c, local, dest):
  return run(['timeout', '-k', '30', '1700', 'gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', '--project=vision-mix',
              f"--zone={c['zone']}", '--worker=0', f'--ssh-key-file={KEY}', '--quiet', str(local),
              f"rebecca@{c['tpu']}:{dest}"], 1800)


def build_tar(steps):
  files = []
  for d in ('data', 'stage0'):
    for f in sorted((ARMS / d).rglob('*')):
      if f.is_file() and '__pycache__' not in f.parts and f.suffix != '.pyc' and f.name != 'test_stage0.py':
        files.append((f'per-domain-arms/{f.relative_to(ARMS)}', f))
  for n in ('math.json', 'charts.json'):
    files.append((f'per-domain-arms/runs/splits/{n}', ARMS / 'runs/splits' / n))
  files.append(('tokenizer.json', TOKENIZER))
  if 'charts' in steps:
    for f in sorted(CHARTS.glob('*.parquet')):
      files.append((f'chart_ocr/{f.name}', f))
  if 'math' in steps:
    if not (OUT_MATH / 'manifest.json').exists():
      raise SystemExit(f'no math output in {OUT_MATH}: run build_math.py first')
    for f in sorted(OUT_MATH.rglob('*')):
      if f.is_file():
        files.append((f'out/math/{f.relative_to(OUT_MATH)}', f))
  tar_path = SCRATCH / f'stage-{os.getpid()}.tar'
  with tarfile.open(tar_path, 'w') as t:
    for arc, f in files:
      t.add(str(f), arcname=arc)
  return tar_path


def claim(accs):
  name = f"q35d-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}-{secrets.token_hex(3)}"
  nonce = secrets.token_hex(8)
  DRIVE['pending'] = name   # a receipt of this name, if the helper creates one, is cleaned up even if we stop now
  # SIGTERM/SIGHUP/SIGINT wait until the helper has answered (a claim Jobman made must have its receipt before cleanup runs)
  old = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
  try:
    rc, out, err = run([sys.executable, str(AN / 'claim_slot.py'), 'claim2', nonce, 'us-east5', name, accs,
                        '--experiment', EXPERIMENT], 600)
  finally:
    signal.pthread_sigmask(signal.SIG_SETMASK, old)
  f = AN / f'claim-{name}.json'
  if f.exists() and json.loads(f.read_text()).get('nonce') == nonce:
    return name
  try:
    reply = json.loads(out.strip().splitlines()[-1])
  except (ValueError, IndexError):
    reply = None
  if reply and reply.get('nonce') == nonce and reply.get('claimed') is False:
    return None
  raise SystemExit(f'claim outcome unknown (rc {rc}): {(out + err)[-400:]}')


def tag_of(name):
  return name.lower()


def unit_of(name):
  return f'q35d-{tag_of(name)}.service'


def status_lines(c, name):
  u = unit_of(name)
  rc, out, _ = ssh(c, f"for f in {B}/status-*; do [ -e $f ] && echo \"$(basename $f) $(head -c 1500 $f)\"; done; "
                      f"a=$(systemctl show -p ActiveState --value {u}); echo UNIT $a", timeout=180)
  return rc, out


def fenced_kill(name):
  """stage0/driver.fenced_kill for this build: the fence file first (host_build.sh refuses to start once it exists),
  then a stop of the claim's own unit; KILLED only when the unit is inactive and its cgroup empty."""
  tag, u = tag_of(name), unit_of(name)
  return (f"mkdir -p {B} && touch {B}/fence-{tag} || {{ echo STILL_RUNNING; exit 0; }}; "
          f"cg=$(systemctl show -p ControlGroup --value {u}) || {{ echo STILL_RUNNING; exit 0; }}; "
          f"sudo systemctl stop {u} 2>/dev/null; "
          f"a=$(systemctl show -p ActiveState --value {u}) || {{ echo STILL_RUNNING; exit 0; }}; "
          f"case \"$a\" in inactive|failed) ;; *) echo STILL_RUNNING; exit 0;; esac; "
          f"if [ -n \"$cg\" ] && [ -e /sys/fs/cgroup$cg/cgroup.procs ] && [ -n \"$(cat /sys/fs/cgroup$cg/cgroup.procs)\" ]; "
          f"then echo STILL_RUNNING; exit 0; fi; "
          f"sudo systemctl reset-failed {u} 2>/dev/null; echo KILLED")


def stop_and_release(name):
  c = receipt(name)
  ok = False
  for _ in range(3):
    rc, out, _ = ssh(c, fenced_kill(name))
    if rc == 0 and out.strip().endswith('KILLED'):
      ok = True
      break
    if rc != 0 and tpu_gone(c):
      ok = True
      break
  if not ok:
    log(f'{name}: could not confirm the build stopped; claim NOT released')
    return False
  rc, out, err = run([sys.executable, str(AN / 'claim_slot.py'), 'release', name, '--fenced'], 180)
  log(f'{name}: release rc {rc} {(out + err).strip()[-200:]}')
  return rc == 0


def tpu_gone(c):
  rc, out, err = run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', c['tpu'], f"--zone={c['zone']}",
                      '--project=vision-mix', '--format=value(state)'], 120)
  return (rc != 0 and ('NOT_FOUND' in err or 'not found' in err.lower())) or (rc == 0 and out.strip() in (
      'PREEMPTED', 'TERMINATED', 'STOPPED'))


def claim_active(name):
  rc, out, err = run([sys.executable, str(AN / 'claim_slot.py'), 'status', name, '--experiment', EXPERIMENT], 180)
  try:
    return rc == 0 and json.loads(out.strip().splitlines()[-1]).get('claim') == 'active'
  except (ValueError, IndexError):
    return False


def drive(steps, accs, name=None):
  while name is None:
    name = claim(accs)
    if name is None:
      log('no free slot; waiting 5 min')
      time.sleep(300)
  rec = receipt(name)
  if not (name.startswith('q35d-') and rec.get('experiment') == EXPERIMENT and claim_active(name)):
    log(f'{name}: not an active track-D claim of {EXPERIMENT}; nothing staged, nothing released')
    return None, 'fail'
  DRIVE['name'] = name   # from here on the claim is ours to stop and release
  c0 = rec
  state = None
  for _ in range(3):
    rc, out, _ = ssh(c0, f"systemctl show -p ActiveState --value {unit_of(name)} && echo ASKED")
    lines = out.strip().splitlines()
    if rc == 0 and len(lines) >= 2 and lines[-1] == 'ASKED':
      state = lines[-2].strip()
      break
    time.sleep(20)
  if state in ('active', 'activating', 'deactivating', 'reloading'):
    log(f'{name}: its build unit is {state}; attaching without restaging')
    return poll(c0, name, steps)
  if state not in ('inactive', 'failed'):
    log(f'{name}: build unit state unknown ({state}); not restaging over a build that may be running')
    return name, 'lost' if tpu_gone(c0) else 'fail'
  c = receipt(name)
  log(f"claimed {name}: {c['tpu']} {c['zone']} {c['accelerator']}")
  if not c['zone'].startswith('us-east5-'):
    stop_and_release(name)
    raise SystemExit('claimed outside us-east5')
  tar = build_tar(steps)
  rc, out, err = ssh(c, f'mkdir -p {B}/src && df -BG --output=avail $HOME | tail -1')
  log(f'disk free: {out.strip()} rc {rc}')
  rc, out, err = scp(c, tar, f'{B}/stage.tar')
  if rc != 0:
    log(f'scp failed: {(out + err)[-300:]}')
    return name, 'lost' if tpu_gone(c) else 'fail'
  rc, out, err = ssh(c, f'cd {B} && rm -rf src.new && mkdir src.new && tar -xf stage.tar -C src.new && rm -rf src && '
                        f'mv src.new src && rm -f status-* && echo STAGED')
  if not out.strip().endswith('STAGED'):
    log(f'unpack failed: {(out + err)[-300:]}')
    return name, 'lost' if tpu_gone(c) else 'fail'
  tag, u = tag_of(name), unit_of(name)
  launch = (f"[ -e {B}/fence-{tag} ] && {{ echo FENCED; exit 0; }}; "
            f"systemctl is-active --quiet {u} || sudo systemd-run --unit={u} --uid=$(id -u) --gid=$(id -g) "
            f"--setenv=HOME=$HOME --setenv=PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/snap/bin:/usr/lib/google-cloud-sdk/bin "
            f"--property=KillMode=control-group --working-directory=$HOME/q35d "
            f"bash $HOME/q35d/src/per-domain-arms/data/host_build.sh {tag} {' '.join(steps)} > /dev/null 2>&1; "
            f"sleep 3; echo UNIT $(systemctl show -p ActiveState --value {u})")
  rc, out, err = ssh(c, launch)
  log(f"launched host_build {' '.join(steps)} as {u}: {out.strip()[-100:]}")
  if 'UNIT active' not in out and 'UNIT activating' not in out:
    rc2, out2 = status_lines(c, name)
    if 'DONE' not in out2:
      log(f'launch not confirmed: {(out + err)[-300:]}')
      return name, 'lost' if tpu_gone(c) else 'fail'
  return poll(c, name, steps)


def poll(c, name, steps):
  last, unknown = None, 0
  while True:
    time.sleep(120)
    rc, out = status_lines(c, name)
    unit = [l.split()[1] for l in out.splitlines() if l.startswith('UNIT ') and len(l.split()) == 2]
    if rc != 0 or not unit:   # an ssh failure, or systemctl did not answer
      unknown += 1
      if tpu_gone(c):
        log('VM gone (preempted)')
        return name, 'lost'
      if unknown >= 10:
        return name, 'fail'
      continue
    unknown = 0
    if out != last:
      log('status: ' + out.strip().replace('\n', ' | ')[:3000])
      last = out
    lines = {l.split(' ', 1)[0][len('status-'):]: l.split(' ', 1)[1] if ' ' in l else ''
             for l in out.splitlines() if l.startswith('status-')}
    if unit[-1] in ('inactive', 'failed'):
      done = all(lines.get(s, '').startswith('DONE') for s in steps)
      return name, 'done' if done else 'fail'


def main():
  a = sys.argv[1:]
  if not a:
    raise SystemExit(__doc__)
  if a[0] == 'status':
    print(status_lines(receipt(a[1]), a[1])[1])
    return 0
  if a[0] == 'release':
    return 0 if stop_and_release(a[1]) else 1
  steps = a[0].split(',')
  if steps != ['variant'] and any(s not in ('math', 'sql', 'charts', 'ps') for s in steps):
    raise SystemExit(__doc__)
  global EXPERIMENT  # pylint: disable=global-statement
  EXPERIMENT = a[a.index('--experiment') + 1] if '--experiment' in a else DEFAULT_EXPERIMENT
  accs = a[a.index('--accs') + 1] if '--accs' in a else 'v6e-8,v5p-8'
  name = a[a.index('--claim') + 1] if '--claim' in a else None
  def on_term(signum, _frame):
    raise SystemExit(f'signal {signum}')
  signal.signal(signal.SIGTERM, on_term)
  signal.signal(signal.SIGHUP, on_term)
  while True:
    how, released, exc = 'fail', True, None
    try:
      name, how = drive(steps, accs, name)
    except BaseException as e:  # pylint: disable=broad-except  (cleanup first, then re-raise)
      exc = e
    n = DRIVE.pop('name', None)
    pending = DRIVE.pop('pending', None)
    if n is None and pending and (AN / f'claim-{pending}.json').exists() and \
        json.loads((AN / f'claim-{pending}.json').read_text()).get('experiment') == EXPERIMENT:
      n = pending
    if n is not None:   # signals wait until cleanup is done; an error in cleanup counts as not released
      old = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
      try:
        released = stop_and_release(n)
      except Exception as e:  # pylint: disable=broad-except
        log(f'{n}: cleanup raised {e!r}')
        released = False
      if released:   # when not released, signals stay blocked so the alert and exit 2 below always happen
        signal.pthread_sigmask(signal.SIG_SETMASK, old)
    if not released:
      log(f'ALERT {n}: not confirmed stopped or not released; stopping here (check the VM and Jobman by hand)')
      return 2
    if exc is not None:
      raise exc
    if how == 'done':
      log('all steps done')
      return 0
    if how == 'fail':
      log('a step failed; stopped (see the status lines)')
      return 1
    name = None   # lost: claim again; the host steps resume from the bucket (finished domains are skipped)


DRIVE = {}
SIGNALS = {signal.SIGTERM, signal.SIGHUP, signal.SIGINT}

if __name__ == '__main__':
  sys.exit(main())
