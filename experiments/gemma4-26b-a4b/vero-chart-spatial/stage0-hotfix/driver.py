#!/usr/bin/env python3
"""Controller-side driver for stage 0 of the Gemma 4 26B-A4B Vero chart/spatial study (../DESIGN.md): the image SFT gate
on ONE multi-host slice, run as host steps in order: setup, base, data, logits, sft, export, serve.

  driver.py OUT_DIR --cap CHIP_HOURS|inf [--max-wait-h 24|inf] [--acc v5p-32|v6e-32|v6e-64] [--region us-east5|us-central1]
            [--run NAME] [--steps setup,base,logits] [--dry-run] [--rows PARQUET] [--base-tag TAG] [--rebuild-bundle]
            [--kl-gate 0.03] [--logit-weight-dtype float32|bfloat16] [--step-max-h sft=12,logits=inf]

The claim loop is this file's own (run()). It uses the shared pieces that do not need changing: Jobman claims and
releases through claim_slot.py, probe_driver's release rule and TPU state lookup, rl_driver's process-group command
runner and release reserve. It does not call rl_driver.main(): the claim's life is tracked here so that
  - a claim's name is unique to this process (region, accelerator, UTC second, pid, random part), is written to
    state.json BEFORE the claim helper runs, and the receipt the helper writes is copied into OUT_DIR/claims/. That
    private copy is the only thing later commands and the release use; the release goes ahead only while the helper's
    own receipt file still has the copy's sha256. One run name can be driven by one process on this controller
    (a lock file per run name), and one OUT_DIR by one process;
  - on a restart, an open claim in state.json is reconciled before anything is sent anywhere: no receipt -> the claim
    was never made, the entry is cleared; a receipt -> Jobman is asked (jobman_check.py, read-only) whether that
    claim is still open on that slot. Closed or gone: nothing is sent to the slice and only local state is cleared.
    Unknown: stop. Still open: the run's own work is stopped there, if any had been started, and the claim released;
  - a claim is in one of three phases: claiming (not metered), claimed (nothing of this run on the slice: it can be
    released without asking the workers anything), started (a step was launched: every worker must confirm the
    run's processes are gone, or the slice be gone, before the release);
  - stopping a run's work (remote_s0.sh stop -> slice_stop.sh) ends only processes in a session this run recorded
    under its own directory on the worker, or that sit in or name that directory. No command name is matched.
The rest:
  - the slice: --acc and --region pick the workers, chips, bucket and the allowed zones from ACCELERATORS, BUCKETS
    and ZONES below. A claim in another zone, or with another worker count, is released and the driver keeps waiting;
  - drive(): every worker must pass slice_probe.sh (fail closed: a scan that could not read everything is "not
    idle"); then the staged file set (one tar: the stage-0 files and the runtime bundle built by build_bundle.sh,
    every file's sha256 checked on every worker), the step results recorded in the bucket (one line), and the steps;
  - steps: each is `s0_host.sh <step>` started detached on every worker or on worker 0 under an attempt id that names
    its log and markers, with its time limit enforced on the worker too, and polled with one status line. setup,
    base and data run on every claim (they leave local files on the workers and are quick when the bucket already
    holds the artifact). logits, sft, export and serve are skipped when their result line is recorded in the bucket
    under the same key (step_keys); the driver records a line only after every worker the step runs on reported
    S0_DONE (remote_s0.sh record);
  - the request: --steps names the steps wanted; their prerequisites are added. logits is a prerequisite of sft,
    export and serve: no targeted launch trains or serves past a logit gate that did not pass.

--cap is required. It counts chip-hours across all attempts and the driver stops before it is exceeded; `--cap inf`
(and `--max-wait-h inf`) never stop the run for spend or for waiting on capacity, and chip-hours are still counted in
state.json for the report. What is retried, capped or not:
  - a preemption (the slice is gone): release, claim again, continue from the recorded steps. Not limited;
  - an infrastructure failure on a slice that is still there: the workers stop answering over SSH, the TPU API
    answers UNKNOWN five times in a row, a copy does not arrive, the idle probe does not pass (another claim, after a
    growing pause), or a download fails in a step that says so with `infra=1` (the step is rerun in place after its
    processes are stopped). At most MAX_INFRA_RETRIES (3) of these in a row for the run, counted until a step other
    than setup, base and data finishes; then the driver stops;
  - any other S0_FAIL (out of memory, a failed gate, a code error), a refused launch, or a step past its time limit
    (STEP_MAX_S, --step-max-h; measured from the launch): never retried. The driver stops the run's work on the
    slice, releases the claim and exits 1.

OUT_DIR (one per run; bound to its run name, region and accelerator by run.json, one driver at a time by driver.lock):
  driver.log   one line per event            state.json   chip-hours used and the open claim with its phase
  result.txt   one line per step result: the step's S0_DONE / S0_FAIL line (a driver-made S0_FAIL ... by=driver for a
               refused launch, a step past its limit, the cap, or retries used up); a preempted or rerun step leaves no
               line until it ends for good
  claims/      this run's claim receipts     bundle/      the runtime bundle             stage/   the staged file set
  launch.json  what was launched
The run name (default s0-<region>-<accelerator>) names the hosts' directory (~/vero-s0/runs/<run>/) and the bucket
prefix (.../stage0/<run>/ in the region's bucket), so runs in two regions share nothing. --dry-run prints the plan and
every command, and creates, claims, copies and runs nothing.
Exit: 0 all steps done, 1 a step failed, 2 bad input, 3 claim outcome unknown, 4 cap, 5 waited too long, 6 a claim was
left open (see driver.log), 143 stopped by SIGTERM after releasing.
"""
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TOOLS = REPO / 'experiments/olmicro/tpu-parity/tools'
sys.path.insert(0, str(TOOLS))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position

# The slice types stage 0 may run on. hosts = TPU workers, chips = what chip-hours count (every worker has 4 chips).
# logit_weight_dtype / logit_device: the gate as specified is float32 weights and activations. A v5p-32 worker
# (4 x ~95 GB) runs it on its chips. One v6e worker (4 x 31.25 GB) cannot: on 2026-12-06 the 26B checker ran out of
# HBM there (XLA E0100) even with bfloat16 weights, and spreading it over the slice does not help (the checker
# copies the prompt across the whole batch and gathers full logits to every chip). So on v6e the check runs on
# worker 0's CPU (708 GB of RAM): float32 throughout, dense MoE, dot_product attention only (flash is a TPU kernel).
ACCELERATORS = {
    'v5p-32': dict(hosts=4, chips=16, hbm_gb=95.0, logit_weight_dtype='float32', logit_device='tpu'),
    'v6e-32': dict(hosts=8, chips=32, hbm_gb=31.25, logit_weight_dtype='float32', logit_device='cpu'),
    'v6e-64': dict(hosts=16, chips=64, hbm_gb=31.25, logit_weight_dtype='float32', logit_device='cpu'),
}
BUCKETS = {'us-east5': 'rebecca_east5', 'us-central1': 'rebecca_central1'}   # a run uses its own region's bucket only
# The zones a run may be placed in, per region and accelerator. claim_slot.py selects by region, so a claim that comes
# back in another zone is released and the driver keeps waiting. A pair that is not listed cannot be launched.
ZONES = {('us-east5', 'v5p-32'): ('us-east5-a',),
         ('us-east5', 'v6e-32'): ('us-east5-b',),
         ('us-east5', 'v6e-64'): ('us-east5-b',),
         ('us-central1', 'v6e-32'): ('us-central1-b',),
         ('us-central1', 'v6e-64'): ('us-central1-b',)}
MODEL_REVISION = '24548b62aa021d562695c04aaf7758a1ea47990b'

STEPS = ('setup', 'base', 'data', 'logits', 'sft', 'export', 'serve')
SCOPE = dict(setup='all', base='all', data='all', logits='w0', sft='all', export='w0', serve='w0')
# logits is a prerequisite of sft, export and serve: the KL gate has to have passed before anything trains or serves
DEPS = dict(setup=(), base=('setup',), data=('setup',), logits=('base', 'data'), sft=('base', 'data', 'logits'),
            export=('sft', 'logits'), serve=('export', 'logits'))
# Steps that leave files on the workers themselves (the runtime, the tokenizer files, the local copy of the data):
# they run on every claim and are quick when the bucket already holds the artifact. Their results are not recorded
# for skipping. The other steps are skipped when their result line is recorded in the bucket under the same key.
PER_CLAIM = ('setup', 'base', 'data')
# A step still running after this many seconds is ended as failed, on the worker (s0_host.sh runs it under `timeout`)
# and by the driver (a little later, measured from the launch): a guard against a hang, several times what each step
# should take, and the only limit left with --cap inf. --step-max-h changes it per step (inf: no limit).
STEP_MAX_S = dict(setup=3600, base=3 * 3600, data=3600, logits=3 * 3600, sft=6 * 3600, export=4 * 3600, serve=3 * 3600)
LIMIT_GRACE_S = 300     # how much later than the worker's own limit the driver gives up on a step
MAX_INFRA_RETRIES = 3   # infrastructure failures in a row (on a slice that is not gone) before the driver stops
NO_REPLY_POLLS = 10     # status polls in a row without an answer from a slice that reads READY: SSH is lost
INFRA_BACKOFF_S = 300   # pause before the next claim after an infrastructure failure, times the failures in a row
UNFIT_SLEEP_S = 1800    # pause after a claim that came back in a zone or shape this run may not use
WAIT_LOG_EVERY = 12     # while no slice is free: log the claim helper's reason every this many tries (hourly)

PROBE_S, STAGE_S, STATE_S, LAUNCH_S, STATUS_S, LINES_S, STOP_S, CHECK_S = 240, 1800, 240, 300, 180, 240, 200, 240
DEFAULT_ROWS = HERE.parent / 'runs/stage0/gate-rows.parquet'
BUILDER = HERE.parent / 'data/build_sft_parquet.py'
PROMPTS = ('shared_format.py', 'chat_template.jinja', 'shared_system_prompt.txt')
# Folders of this directory staged whole with one step and part of that step's key, beside its host/<step>* files:
# the overlay copy of the E4B SFT worker, and the vendored Vero ChartQA scoring files.
STEP_DIRS = dict(sft=('worker/',), serve=('vero/',))
# The runtime bundle (build_bundle.sh): the code tarballs and tpu-parity's setup scripts. All of it is staged with
# the stage-0 files, checked by sha256 on every worker, and part of every step's key.
BUNDLE_FILES = ('maxtext-patched.tar.gz', 'olmicro-plugin.tar.gz', 'tunix.tar.gz', 'tpu_inference-0.0.0.post2.tar.gz',
                'tools/host_setup.sh', 'tools/pipeline.sh', 'patches/tpu_inference.py')
# One driver per run name on this controller: a lock file per name here, whatever OUT_DIR each was given
LOCK_DIR = Path(os.environ.get('S0_LOCK_DIR') or Path.home() / '.local/state/vero-stage0/locks')
# a launch the workers refused for a reason another try cannot change (remote_s0.sh run)
LAUNCH_REFUSED = ('ALREADY_RUNNING', 'ALREADY_LAUNCHED', 'NOT_STAGED', 'bad environment', 'bad hash', 'bad step',
                  'bad attempt', ' is not ')

RESULT = re.compile(r'S0_(DONE|FAIL) step=([a-z][a-z0-9_]*)((?: [A-Za-z0-9_.]+=\S*)*)')
CTX = None   # the run's settings (Context), set by main() before run() drives a claim


class Context:   # pylint: disable=too-many-instance-attributes
  """One run's settings: what drive() needs besides the claim."""

  def __init__(self, **kw):
    self.out = self.run = self.region = self.acc = self.bucket = self.rows = None
    self.hosts = self.chips = 0
    self.plan, self.keys = [], {}
    self.stage_tar = self.stage_hash = self.mt_sha = self.base_tag = None
    self.logit_weight_dtype, self.kl_gate, self.logit_max_len = 'float32', 0.03, 2048
    self.logit_device = 'tpu'
    self.step_max = dict(STEP_MAX_S)
    self.infra_streak = 0   # infrastructure failures in a row; a finished step outside PER_CLAIM resets it
    self.busy = False       # a claim is being made or ended: a SIGTERM waits for that to finish
    self.term = False       # SIGTERM arrived meanwhile: exit 143 once the claim is ended
    self.__dict__.update(kw)

  @property
  def chips_per_host(self):
    return self.chips // self.hosts

  @property
  def zones(self):
    return ZONES.get((self.region, self.acc), ())


class State:
  """Chip-hours of closed claims plus the open claim, saved on every change: probe_driver.State's file, with the open
  claim's phase and receipt. open = dict(name, chips, t0, phase, receipt_sha); phase is
    claiming   the name is recorded and the claim helper is about to run or running: nothing is metered yet
    claimed    the helper's receipt is kept in OUT_DIR/claims/: metered from t0; nothing of this run is on the slice
    started    a step was launched on the slice: its workers must confirm the stop before a release."""

  def __init__(self, path):
    self.path = Path(path)
    self.s = json.loads(self.path.read_text()) if self.path.exists() else dict(chip_hours=0.0, claims=0, open=None)

  def save(self):
    tmp = self.path.with_suffix('.tmp')
    tmp.write_text(json.dumps(self.s))
    tmp.rename(self.path)

  @property
  def open(self):
    return self.s['open']

  def used(self, now=None):
    o = self.s['open']
    held = o['chips'] * ((now or time.time()) - o['t0']) / 3600 if o and o.get('phase', 'started') != 'claiming' else 0.0
    return self.s['chip_hours'] + held

  def intend(self, name, chips, t0):
    self.s['open'] = dict(name=name, chips=chips, t0=t0, phase='claiming', receipt_sha=None)
    self.save()

  def claimed(self, receipt_sha):
    self.s['open'].update(phase='claimed', receipt_sha=receipt_sha)
    self.s['claims'] += 1
    self.save()

  def started(self):
    if self.s['open']['phase'] != 'started':
      self.s['open']['phase'] = 'started'
      self.save()

  def close(self):
    """The claim is released (or known closed): its chip-hours are added."""
    self.s.update(chip_hours=self.used(), open=None)
    self.save()

  def clear(self):
    """The claim was never made: nothing is added."""
    self.s['open'] = None
    self.save()


# ---- pure helpers (test_stage0.py) ------------------------------------------------------------------------------------
def sha256_file(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 24), b''):
      digest.update(block)
  return digest.hexdigest()


def default_run(region, acc):
  return f's0-{region}-{acc}'


def claim_name(region, acc):
  """A claim name no other process can produce: region, accelerator, UTC second, this process's pid and a random part.
  The claim helper derives its receipt file from the name, so a unique name is what keeps two drivers' receipts apart."""
  return f"vero-s0-{region}-{acc}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}-{secrets.token_hex(4)}"


def new_attempt():
  """An id for one launch of a step: it names the launch's log and markers on the workers."""
  return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(3)}"


def plan_steps(requested):
  """The requested steps and their prerequisites, in order."""
  bad = [s for s in requested if s not in STEPS]
  if bad:
    raise ValueError(f'unknown steps {bad}; known: {list(STEPS)}')
  want = set()

  def add(step):
    if step not in want:
      want.add(step)
      for dep in DEPS[step]:
        add(dep)
  for s in requested:
    add(s)
  want.add('setup')   # per slice: every claim starts with it
  return [s for s in STEPS if s in want]


def parse_step_max(text):
  """STEP_MAX_S with 'step=hours,...' applied (hours may be inf)."""
  out = dict(STEP_MAX_S)
  for item in [x for x in (text or '').split(',') if x]:
    step, sep, hours = item.partition('=')
    try:
      value = float(hours)
    except ValueError:
      value = float('nan')
    if not sep or step not in STEPS or not value > 0:
      raise ValueError(f'--step-max-h wants STEP=HOURS with a step of {list(STEPS)} and positive hours, got {item!r}')
    out[step] = value * 3600
  return out


def stage_files(rows, bundle=None):
  """[(name in the staged set, source path)]: the dispatcher, everything in host/, the snapshot pin, the data builder
  with the prompt files it imports, the rows file and, with `bundle` (a directory build_bundle.sh filled), the runtime
  bundle: the code tarballs and tpu-parity's setup scripts, as bundle/<file>."""
  files = [('s0_host.sh', HERE / 's0_host.sh'), ('snapshot.json', HERE / 'snapshot-24548b62.json')]
  for p in sorted((HERE / 'host').iterdir()):
    if p.is_file() and not p.name.startswith('.') and p.suffix != '.pyc':
      files.append((f'host/{p.name}', p))
  for folder in sorted({f for folders in STEP_DIRS.values() for f in folders}):   # worker/, vero/: whole, with sub-folders
    for p in sorted((HERE / folder).rglob('*')):
      if p.is_file() and not p.name.startswith('.') and p.suffix != '.pyc' and '__pycache__' not in p.parts:
        files.append((p.relative_to(HERE).as_posix(), p))
  files.append(('build_sft_parquet.py', BUILDER))
  files += [(f'prompts/{n}', REPO / 'data/prompts' / n) for n in PROMPTS]
  files.append(('rows/gate-rows.parquet', Path(rows)))
  if bundle is not None:
    files += [(f'bundle/{n}', Path(bundle) / n) for n in BUNDLE_FILES]
  for name, _ in files:
    if not re.fullmatch(r'[A-Za-z0-9._/-]+', name):
      raise ValueError(f'file name {name!r} cannot be staged')
  return files


def manifest(files):
  """(MANIFEST.sha256 text in sha256sum's format, its 16-hex id, {name: sha256})."""
  shas = {name: sha256_file(path) for name, path in files}
  text = ''.join(f'{shas[name]}  {name}\n' for name, _ in files)
  return text, hashlib.sha256(text.encode()).hexdigest()[:16], shas


def _is_step_file(name, step):
  prefix = f'host/{step}'
  if name.startswith(STEP_DIRS.get(step, ())):   # the step's own staged folders (STEP_DIRS)
    return True
  return name.startswith(prefix) and name[len(prefix):][:1] in ('', '.', '_', '-')


def step_keys(shas, mt_sha, base_tag, acc, logit_weight_dtype, kl_gate, logit_max_len=2048, logit_device='tpu'):
  """{step: 12-hex key}. A step's recorded result is reused only under the same key: its own files (host/<step>*),
  the shared files (dispatcher, common.sh, helpers, the snapshot pin, and the whole runtime bundle: every code tarball
  and tpu-parity's setup scripts as staged), its settings, and the keys of the steps it builds on. base and data do
  not depend on the accelerator; logits and sft do. sft, export and serve carry the logits key: a result made behind
  another logit check is not reused."""
  def digest(*parts):
    return hashlib.sha256('\n'.join(parts).encode()).hexdigest()[:12]

  def own(step):
    return [f'{n}={s}' for n, s in sorted(shas.items()) if _is_step_file(n, step)]
  data_inputs = [f'{n}={s}' for n, s in sorted(shas.items())
                 if n.startswith(('prompts/', 'rows/')) or n == 'build_sft_parquet.py']
  shared_files = [f'{n}={s}' for n, s in sorted(shas.items())
                  if not any(_is_step_file(n, st) for st in STEPS) and f'{n}={s}' not in data_inputs]
  shared_files.append(f'maxtext={mt_sha}')
  k = {}
  k['setup'] = digest('setup', *shared_files, *own('setup'))
  k['base'] = digest('base', *shared_files, *own('base'), f'tag={base_tag}')
  k['data'] = digest('data', *shared_files, *own('data'), *data_inputs)
  k['logits'] = digest('logits', *shared_files, *own('logits'), k['base'], k['data'], f'acc={acc}',
                       f'weight_dtype={logit_weight_dtype}', f'kl_gate={kl_gate:g}', f'max_len={int(logit_max_len)}',
                       *([f'device={logit_device}'] if logit_device != 'tpu' else []))
  k['sft'] = digest('sft', *shared_files, *own('sft'), k['base'], k['data'], k['logits'], f'acc={acc}')
  k['export'] = digest('export', *shared_files, *own('export'), k['sft'], k['logits'])
  k['serve'] = digest('serve', *shared_files, *own('serve'), k['export'], k['logits'])
  return k


def parse_result(line):
  """{'status': 'DONE'|'FAIL', 'step': ..., key: value, ...} of an S0_DONE / S0_FAIL line, or None."""
  m = RESULT.fullmatch(line.strip())
  if not m:
    return None
  out = dict(status=m.group(1), step=m.group(2))
  for token in m.group(3).split():
    key, _, value = token.partition('=')
    out.setdefault(key, value)
  return out


def fail_line(step, reason, detail=''):
  """A driver-made result line in the hosts' format (one token per value)."""
  clean = lambda s, n: re.sub(r'[^\x21-\x7e]', '', re.sub(r'\s+', '_', str(s).strip()))[:n]
  line = f'S0_FAIL step={step} reason={clean(reason, 60)}'
  return line + (f' detail={clean(detail, 300)}' if detail else '') + ' by=driver'


def tagged_lines(out):
  """{worker hostname: its last line} from '@@W HOST line' output."""
  last = {}
  for line in out.splitlines():
    f = line.split(None, 2)
    if len(f) >= 2 and f[0] == '@@W':
      last[f[1]] = f[2].strip() if len(f) == 3 else ''
  return last


def fold_result(step, out, hosts):
  """One result line for a step from the workers' final lines (remote_s0.sh lines), or None when they do not give one:
  a worker's S0_FAIL wins (named with worker=...), and among failures one that is NOT marked infra=1 wins over one
  that is, so a download failure on one worker never hides a real failure on another; otherwise all `hosts` workers
  must show S0_DONE and worker 0's line is the step's (with workers=N when N > 1)."""
  lines = tagged_lines(out)
  got = {h: parse_result(l) for h, l in lines.items()}
  got = {h: r for h, r in got.items() if r and r['step'] == step}
  failed = sorted((h for h, r in got.items() if r['status'] == 'FAIL'), key=lambda h: (got[h].get('infra') == '1', h))
  if failed:
    return f'{lines[failed[0]]} worker={failed[0]}'
  if len(got) != hosts:
    return None
  zero = [h for h in sorted(got) if h.endswith('-w-0')]
  if hosts > 1 and len(zero) != 1:
    return None
  line = lines[zero[0] if zero else sorted(got)[0]]
  return f'{line} workers={hosts}' if hosts > 1 else line


def parse_state(line, run):
  """The set of recorded '<step>-<key>' names from 'S0_STATE run=<run> objs=a,b', or None."""
  m = re.fullmatch(r'S0_STATE run=(\S+) objs=(\S*)', line.strip())
  if not m or m.group(1) != run:
    return None
  names = {n for n in m.group(2).split(',') if n}
  return names if all(re.fullmatch(r'[a-z0-9_]+-[0-9a-f]{12}', n) for n in names) else None


def last_line(out):
  return out.splitlines()[-1].strip() if out and out.strip() else ''


def release_reserve_s(t_claim):
  """Seconds a release may still cost (rl_driver.release_reserve: the wait until the claim is 10 minutes old, the
  release tries, three stop attempts with TPU checks, slack)."""
  return rl_driver.release_reserve(t_claim, STOP_S)


def claim_gate_chip_hours(chips):
  """Chip-hours that must be free before a new claim: the probe, the staging, a launch and a worst-case release."""
  return chips * (PROBE_S + STAGE_S + LAUNCH_S + 610 + pd.RELEASE_TRIES * 160 + 3 * (STOP_S + 120) + 120
                  + rl_driver.EXTRA_S) / 3600


def step_limit(ctx, step):
  """The step's time limit in whole seconds for the worker, or None when it has none (inf)."""
  limit = ctx.step_max[step]
  return None if limit == float('inf') else max(1, int(limit))


def host_env(ctx, step):
  """The environment a step gets on its workers (remote_s0.sh run passes it; host/common.sh reads it). The attempt id
  is an argument of the launch, not part of this."""
  env = [f'S0_RUN={ctx.run}', f'S0_BUCKET={ctx.bucket}', f'S0_ACC={ctx.acc}', f'S0_HOSTS={ctx.hosts}',
         f'S0_CHIPS={ctx.chips}', f'S0_MT_SHA={ctx.mt_sha}', f'S0_BASE_TAG={ctx.base_tag}',
         f'S0_STEP_KEY={ctx.keys[step]}', f'S0_LOGIT_WEIGHT_DTYPE={ctx.logit_weight_dtype}',
         f'S0_KL_GATE={ctx.kl_gate:g}', f'S0_LOGIT_MAX_LEN={int(ctx.logit_max_len)}', f'S0_LOGIT_DEVICE={ctx.logit_device}',
         # every step's key (step:key/step:key...): export finds the sft step's bucket prefix by it, serve the export's
         'S0_KEYS=' + '/'.join(f'{s}:{ctx.keys[s]}' for s in STEPS if s in ctx.keys)]
  limit = step_limit(ctx, step)
  return env + ([f'S0_STEP_LIMIT_S={limit}'] if limit else [])


# ---- commands (the same builders serve the real run and --dry-run) ------------------------------------------------------
def s0_cmd(op, cj, *args):
  return ['bash', str(HERE / 'remote_s0.sh'), op, str(cj), *args]


def s0(op, cj, *args, hosts, timeout=600):
  """remote_s0.sh through rl_driver.run_group: every process of the call is killed when the wait ends."""
  return rl_driver.run_group(s0_cmd(op, cj, *args), timeout, env=dict(os.environ, S0_HOSTS=str(hosts)))


# ---- the claim: Jobman through claim_slot.py, with this run's own record of it ----------------------------------------
def receipt_path(name):
  """This run's own copy of a claim's receipt. Everything after the claim uses this file, never a path derived from
  a name someone else could also produce."""
  return CTX.out / 'claims' / f'{name}.json'


def helper_claim(name, region, acc):
  """claim_slot.py claim: (receipt dict, '') when a slot was claimed, (None, why) when none was free. Raises
  RuntimeError when the outcome is not known (as probe_driver.claim_one does). The helper is not changed: it writes its
  receipt next to itself under the claim's name."""
  f = pd.AN / f'claim-{name}.json'
  rc, _, err = pd.run([sys.executable, str(pd.AN / 'claim_slot.py'), 'claim', region, name, acc], 600)
  if f.exists():
    return json.loads(f.read_text()), ''
  if rc in (3, 124) or 'outcome unknown' in err or rc not in (0, 2):
    raise RuntimeError(f'claim outcome unknown (exit {rc}): {err[-200:]}')
  why = [l.strip() for l in err.splitlines() if l.strip()]
  return None, (why[-1][-200:] if why else 'no READY, healthy, unclaimed and unowned slot of that kind')


def keep_receipt(name):
  """Copies the helper's receipt into OUT_DIR/claims/ and returns the sha256 of its bytes."""
  src = pd.AN / f'claim-{name}.json'
  data = src.read_bytes()
  dst = receipt_path(name)
  dst.parent.mkdir(parents=True, exist_ok=True)
  tmp = dst.with_suffix('.tmp')
  tmp.write_bytes(data)
  tmp.rename(dst)
  return hashlib.sha256(data).hexdigest()


def helper_release(name, t_claim, receipt_sha):
  """Releases the claim through claim_slot.py (probe_driver.release: Jobman's 10-minute rule, then ABSENT until the
  claim reads LOST or CLOSED). The helper reads its own receipt file by the claim's name; the release goes ahead only
  while that file is still byte for byte the receipt this run kept. True when the claim is closed."""
  f = pd.AN / f'claim-{name}.json'
  try:
    same = f.is_file() and receipt_sha and hashlib.sha256(f.read_bytes()).hexdigest() == receipt_sha
  except OSError:
    same = False
  if not same:
    pd.log(f'ALERT {name}: the claim helper\'s receipt {f} is missing or is not the one this run recorded; not '
           'releasing through it. Release the claim in Jobman by hand with the receipt in ' + str(receipt_path(name)))
    return False
  return pd.release(name, t_claim)


def claim_status(name):
  """'active', 'closed' or 'unknown': whether Jobman still lists the claim of this run's receipt as open on its slot
  (jobman_check.py: read-only, through the E4B supervisor's jobman(), as claim_slot.py does)."""
  rc, out, _ = pd.run([sys.executable, str(HERE / 'jobman_check.py'), str(receipt_path(name))], CHECK_S)
  try:
    answer = json.loads(out.splitlines()[-1]).get('claim') if rc == 0 and out else None
  except (ValueError, AttributeError):
    answer = None
  return answer if answer in ('active', 'closed') else 'unknown'


def stop_remote(cj, hosts, run):
  """remote_s0.sh stop on every worker: (confirmed, output). Confirmed only when every worker answered KILLED."""
  rc, out, _ = s0('stop', cj, run, hosts=hosts, timeout=STOP_S)
  last = tagged_lines(out)
  return rc == 0 and len(last) == hosts and all(v == 'KILLED' for v in last.values()), out


# ---- controller-side files ----------------------------------------------------------------------------------------------
def bundle_sha(directory):
  """sha256 of an existing bundle's MaxText tarball, or None when the bundle is not complete."""
  d = Path(directory)
  return sha256_file(d / BUNDLE_FILES[0]) if all((d / f).is_file() for f in BUNDLE_FILES) else None


def build_bundle(directory, rebuild=False, tree=None):
  """The stage bundle in `directory` (build_bundle.sh); an existing one is kept unless rebuild. Returns the MaxText
  tarball's sha256, the bundle's identity."""
  have = None if rebuild else bundle_sha(directory)
  if have:
    return have
  env = dict(os.environ, **({'S0_MAXTEXT_TREE': str(tree)} if tree else {}))
  p = subprocess.run(['bash', str(HERE / 'build_bundle.sh'), str(directory)], capture_output=True, text=True, timeout=900,
                     check=False, env=env)
  m = re.search(r'^BUNDLE .* sha256=([0-9a-f]{64})$', p.stdout, re.M)
  if p.returncode != 0 or not m or bundle_sha(directory) != m.group(1):
    raise RuntimeError(f'build_bundle.sh failed (rc {p.returncode}): {(p.stdout + p.stderr)[-300:]}')
  return m.group(1)


def build_stage(out, files, text, h):
  """OUT/stage/s0-files-<h>.tar: the staged file set with its MANIFEST.sha256 (remote_s0.sh stage copies this one file)."""
  d = Path(out) / 'stage'
  d.mkdir(parents=True, exist_ok=True)
  tar, tmp = d / f's0-files-{h}.tar', d / f's0-files-{h}.tar.tmp'
  with tarfile.open(tmp, 'w') as t:
    info = tarfile.TarInfo('MANIFEST.sha256')
    info.size, info.mode = len(text.encode()), 0o644
    t.addfile(info, io.BytesIO(text.encode()))
    for name, path in files:
      info = t.gettarinfo(str(path), arcname=name)
      info.uid = info.gid = 0
      info.uname = info.gname = ''
      info.mode = 0o755 if name.endswith('.sh') else 0o644
      with open(path, 'rb') as f:
        t.addfile(info, f)
  tmp.replace(tar)
  return tar


def append_result(line):
  with open(CTX.out / 'result.txt', 'a') as f:
    f.write(line.rstrip('\n') + '\n')


def recorded(step, key):
  """Whether result.txt already holds this step's S0_DONE line under this key."""
  try:
    lines = (CTX.out / 'result.txt').read_text().splitlines()
  except OSError:
    return False
  return any(r and r['status'] == 'DONE' and r['step'] == step and r.get('key') == key for r in map(parse_result, lines))


# ---- one claim ----------------------------------------------------------------------------------------------------------
def infra_left(ctx, name, step, why, line=None):
  """Counts one infrastructure failure on a slice that is not gone. True while the run may retry; when
  MAX_INFRA_RETRIES in a row are used up, writes the step's final line and returns False."""
  ctx.infra_streak += 1
  if ctx.infra_streak <= MAX_INFRA_RETRIES:
    pd.log(f'{name} {step}: infrastructure failure {ctx.infra_streak} of {MAX_INFRA_RETRIES} in a row: {why[:250]}')
    return True
  pd.log(f'{name} {step}: STOP after {MAX_INFRA_RETRIES} infrastructure retries in a row: {why[:250]}')
  append_result(f'{line} retries={MAX_INFRA_RETRIES}' if line else fail_line(step, 'infrastructure_retries_exhausted', why))
  return False


def infra_or_fail(ctx, name, step, why):
  """'infra' (another claim, after a pause) while the run may retry; else 'fail', with the final line written."""
  return 'infra' if infra_left(ctx, name, step, why) else 'fail'


def drive(st, cap, claim, name, t_claim):
  """One claim, from the placement check to the last step. Returns
    'done'     every planned step finished
    'fail'     a step failed for good, or the infrastructure retries are used up: the driver stops
    'cap'      the chip-hour cap leaves no room: the driver stops
    'lost'     the slice is gone (a preemption): claim again at once, not counted
    'infra'    an infrastructure failure on a slice that is still there, counted: claim again after a pause
    'unfit'    the claim is in a zone or of a shape this run may not use: release it and keep waiting
    'revoked'  Jobman no longer lists the claim as open: nothing more is sent to the slice.
  Nothing of this run is started on the slice while the state's phase is 'claimed' (run_steps moves it to 'started'
  right before the first launch), so every return before that leaves a claim that is released without asking the
  workers for anything."""
  ctx = CTX
  cj = receipt_path(name)
  zone = str(claim.get('zone', ''))
  if claim.get('accelerator') != ctx.acc or zone not in ctx.zones or claim.get('hosts') != ctx.hosts:
    pd.log(f"{name} cannot be used: it is {claim.get('accelerator')} in {zone or '?'} with {claim.get('hosts')} workers; "
           f"this run takes {ctx.acc} in {' or '.join(ctx.zones)} with {ctx.hosts}. Released without touching it")
    return 'unfit'
  if cap - st.used() - ctx.chips * (PROBE_S + release_reserve_s(t_claim)) / 3600 <= 0:
    return 'cap'
  rc, out, _ = s0('probe', cj, str(ctx.chips_per_host), hosts=ctx.hosts, timeout=PROBE_S)
  last = tagged_lines(out)
  if rc != 0 or len(last) != ctx.hosts or any(v != 'CHIPS_IDLE' for v in last.values()):
    if pd.tpu_state(claim) in pd.GONE_STATES:   # preempted or deleted before the probe could run
      pd.log(f'{name} slice gone before the idle probe (rc {rc})')
      return 'lost'
    why = ('; '.join(f'{h}: {v}' for h, v in sorted(last.items()) if v != 'CHIPS_IDLE')
           or f'ssh rc {rc}, {len(last)} of {ctx.hosts} workers answered')
    return infra_or_fail(ctx, name, 'setup', f'not idle on all {ctx.hosts} workers; nothing was started: {why[:200]}')
  return run_steps(st, cap, claim, name, t_claim, cj)


def run_steps(st, cap, claim, name, t_claim, cj):   # pylint: disable=too-many-arguments,too-many-return-statements,too-many-statements
  ctx = CTX

  def left(step_s):   # chip-hours left after a step of this length and a worst-case release (inf with --cap inf)
    return cap - st.used() - ctx.chips * (step_s + release_reserve_s(t_claim)) / 3600

  def gone():
    return pd.tpu_state(claim) in pd.GONE_STATES

  def cap_why():
    return f'used={st.used():.2f}_of_{cap:g}_chip_hours'

  def stop(step, kind, why):
    """A step that ends for good without a host result (a refused launch, the time limit, the cap): one driver-made
    line. Never retried, unless the slice turns out to be gone (a preemption)."""
    pd.log(f'{name} {step}: {kind}: {why[:300]}')
    if kind != 'cap' and gone():
      return 'lost'
    append_result(fail_line(step, 'chip_hour_cap' if kind == 'cap' else kind, why))
    return 'cap' if kind == 'cap' else 'fail'

  def unreachable(step, why):
    """The workers do not answer, or a copy did not arrive, and nothing can be repaired in place: another claim after
    the run's work here is stopped (the claim is kept, exit 6, when a started slice that still exists cannot confirm
    the stop). Counted; a gone slice is a plain preemption and is not."""
    if gone():
      pd.log(f'{name} {step}: slice gone ({why[:160]})')
      return 'lost'
    return infra_or_fail(ctx, name, step, why)

  def ask(call, usable, step_s, tries=3):
    """A one-shot remote call, repeated while it gives no usable reply (a lost SSH connection) and the slice is still
    there. Returns (output, 'ok' | 'none' | 'cap')."""
    out = ''
    for i in range(tries):
      if left(step_s) <= 0:
        return out, 'cap'
      _, out, _ = call()
      if usable(out):
        return out, 'ok'
      if i + 1 < tries:
        if gone():
          break
        time.sleep(30)
    return out, 'none'

  def poll(status, what, t_launch, limit):
    """'DONE', 'FAIL', 'lost', 'unknown', 'unreachable', 'cap' or 'timeout', and the last status line. The time limit
    counts from the launch; the worker ends the step itself at `limit`, the driver gives up LIMIT_GRACE_S later."""
    unknown, silent, line = 0, 0, ''
    while True:
      time.sleep(pd.POLL_S)
      if left(pd.POLL_S + 120 + STATUS_S + 3 * LINES_S) <= 0:
        return 'cap', line
      s = pd.tpu_state(claim)
      if s == 'UNKNOWN':
        unknown += 1
        if unknown < 5:
          continue
        pd.log(f'{name} state unknown 5 times in a row')
        return 'unknown', line
      unknown = 0
      if s not in pd.LIVE_STATES:
        pd.log(f'{name} state {s}')
        return 'lost', line
      _, out, _ = status()
      lines = [l.strip() for l in out.replace('\r', '\n').splitlines() if l.strip()]
      now = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'running', 'NOT_STAGED')), '')
      if not now or now.startswith('running: ssh rc'):
        silent += 1
        if silent >= NO_REPLY_POLLS:
          return 'unreachable', line
      else:
        silent, line = 0, now
        if line.startswith('DONE'):
          return 'DONE', line
        if line.startswith(('FAIL', 'NOT_STAGED')):
          return 'FAIL', line
      if time.time() - t_launch > limit + LIMIT_GRACE_S:
        pd.log(f'{name} {what} still running {limit + LIMIT_GRACE_S:g} s after its launch: {line[:200]}')
        return 'timeout', line

  def attempt(step):
    """One launch of a step: 'done', 'fail', 'lost', 'infra', 'revoked', 'cap', or ('again', why, line) for a failure
    a rerun in place may fix (a download that did not arrive)."""
    scope = SCOPE[step]
    hosts = ctx.hosts if scope == 'all' else 1
    limit = ctx.step_max[step]
    key = ctx.keys[step]
    if left(LAUNCH_S) <= 0:
      return stop(step, 'cap', cap_why())
    # the claim must still be this run's before anything is started on its slice
    owned = claim_status(name)
    if owned == 'closed':
      pd.log(f'{name} {step}: Jobman no longer lists this claim as open; nothing more is sent to the slice')
      return 'revoked'
    if owned != 'active':
      return infra_or_fail(ctx, name, step, 'Jobman could not be asked whether the claim is still open; nothing was started')
    att = new_attempt()
    st.started()   # from here on the workers must confirm the stop (or the slice be gone) before a release
    t_launch = time.time()
    _, out, _ = s0('run', cj, step, scope, ctx.stage_hash, att, *host_env(ctx, step), hosts=ctx.hosts, timeout=LAUNCH_S)
    want = f'started {step} {ctx.stage_hash} {att}' + (f' on {ctx.hosts} workers' if scope == 'all' else '')
    if last_line(out) != want:
      if any(w in out for w in LAUNCH_REFUSED):
        return stop(step, 'launch', out[-200:])
      return unreachable(step, f'launch: {out[-200:]}')   # some workers may have started: only a clean slate helps
    pd.log(f'{name} {step} started ({scope}, attempt {att})')
    r, line = poll(lambda: s0('status', cj, step, scope, ctx.run, att, hosts=ctx.hosts, timeout=STATUS_S), step, t_launch, limit)
    if r == 'lost':
      return 'lost'
    if r == 'unknown':   # the API does not say whether the slice exists: an infrastructure failure, counted
      return infra_or_fail(ctx, name, step, 'the TPU API answered UNKNOWN five times in a row')
    if r == 'unreachable':
      return unreachable(step, f'no status reply for {NO_REPLY_POLLS} polls')
    if r == 'cap':
      return stop(step, 'cap', cap_why())
    if r == 'timeout':
      return stop(step, 'driver_timeout', f'limit={limit:g}s_from_launch_{line}')
    if r == 'FAIL' and gone():
      return 'lost'
    res = None
    for i in range(3):
      _, out, _ = s0('lines', cj, step, scope, ctx.run, att, hosts=ctx.hosts, timeout=LINES_S)
      res = fold_result(step, out, hosts)
      if res:
        break
      if i < 2:
        time.sleep(30)
    parsed = parse_result(res) if res else None
    if r == 'DONE' and parsed and parsed['status'] == 'DONE':
      append_result(res)
      pd.log(f'{name} {step} DONE on {hosts} worker(s): {res[:300]}')
      if step not in PER_CLAIM:
        # every worker of the step has reported S0_DONE: only now is the result recorded for later claims
        _, out, _ = s0('record', cj, ctx.stage_hash, ctx.run, ctx.bucket, step, key, att, hosts=ctx.hosts, timeout=STATE_S)
        if last_line(out).startswith(f'S0_RECORDED step={step} key={key} '):
          pd.log(f'{name} {step} recorded in the bucket ({step}-{key})')
        else:
          pd.log(f'{name} {step} NOT recorded in the bucket (it will run again on a later claim): {out[-200:]}')
        ctx.infra_streak = 0   # progress
      return 'done'
    if parsed and parsed['status'] == 'FAIL':
      if parsed.get('infra') == '1':
        return 'again', f"{parsed.get('reason')} (infra=1)", res
      pd.log(f'{name} {step} FAIL, not retried: {res[:300]}')
      append_result(res)
      return 'fail'
    return unreachable(step, f'no result line from the workers (status {line[:120]})')

  def run_step(step):
    while True:
      r = attempt(step)
      if not isinstance(r, tuple):
        return r
      _, why, line = r
      if gone():
        return 'lost'
      if not infra_left(ctx, name, step, f'{why}: {line}', line):
        return 'fail'
      # a rerun in place: first stop what the failed launch left on every worker (this run's processes only)
      if left(STOP_S + 60) <= 0:
        return stop(step, 'cap', cap_why())
      ok, out = stop_remote(cj, ctx.hosts, ctx.run)
      if not ok:
        pd.log(f'{name} {step}: the failed launch is not confirmed stopped on every worker ({out[-120:]})')
        return 'infra'   # the claim's end tries again and keeps the claim if it still cannot confirm
      time.sleep(60)

  out, how = ask(lambda: s0('stage', cj, str(ctx.stage_tar), ctx.stage_hash, hosts=ctx.hosts, timeout=STAGE_S),
                 lambda o: last_line(o) == f'S0_STAGED {ctx.stage_hash} on {ctx.hosts} workers', STAGE_S)
  if how != 'ok':
    return 'cap' if how == 'cap' else unreachable('setup', f'staging: {out[-200:]}')
  out, how = ask(lambda: s0('state', cj, ctx.stage_hash, ctx.run, ctx.bucket, hosts=ctx.hosts, timeout=STATE_S),
                 lambda o: parse_state(last_line(o), ctx.run) is not None, STATE_S)
  if how != 'ok':
    return 'cap' if how == 'cap' else unreachable('setup', f'state read: {out[-200:]}')
  done = parse_state(last_line(out), ctx.run)
  pd.log(f"{name} staged {ctx.stage_hash}; recorded in the bucket: {','.join(sorted(done)) or 'nothing'}")

  for step in ctx.plan:
    key = ctx.keys[step]
    if step not in PER_CLAIM and f'{step}-{key}' in done:
      if not recorded(step, key):   # finished by an attempt whose driver did not get to write the line
        def stored_ok(o, step=step, key=key):
          p = parse_result(last_line(o))
          return bool(p and p['status'] == 'DONE' and p['step'] == step and p.get('key') == key)
        out, how = ask(lambda step=step, key=key: s0('state', cj, ctx.stage_hash, ctx.run, ctx.bucket, f'{step}-{key}',
                                                     hosts=ctx.hosts, timeout=STATE_S), stored_ok, STATE_S)
        if how != 'ok':
          return 'cap' if how == 'cap' else unreachable(step, f'recorded result unreadable: {out[-200:]}')
        append_result(last_line(out))
      pd.log(f'{name} {step} skipped: its result is recorded in the bucket ({step}-{key})')
      continue
    result = run_step(step)
    if result != 'done':
      return result
  return 'done'


# ---- the run ------------------------------------------------------------------------------------------------------------
def finish(ctx, st, claim, name, t_claim, result):
  """Ends a claim. Jobman is asked first whether the claim is still open: if it is not, nothing is sent to the slice
  and only the local record is closed. If this run started work there (phase 'started'), its processes are stopped on
  every worker (remote_s0.sh stop: this run's processes only) and every worker must confirm, unless the slice is gone
  or every step had finished. Then the release, with this run's own receipt. Returns True when the claim is closed;
  False leaves it open in state.json (exit 6) for the next start to recover."""
  cj = receipt_path(name)
  o = st.open
  owned = 'closed' if result == 'revoked' else claim_status(name)
  if owned == 'closed':
    pd.log(f'{name} ended: {result}; Jobman lists the claim as closed, so nothing was sent to the slice and nothing '
           f'released. Metered until now ({st.used():.2f} chip-hours)')
    st.close()
    return True
  if o.get('phase', 'started') == 'started':
    if owned != 'active':
      pd.log(f'STOP: Jobman could not be asked whether {name} is still open; this run started work on its slice, so '
             'nothing is sent and the claim stays open in state.json. Start again when Jobman answers')
      return False
    is_gone = pd.tpu_state(claim) in pd.GONE_STATES
    ok, out = False, ''
    if not is_gone:
      for _ in range(3):
        ok, out = stop_remote(cj, ctx.hosts, ctx.run)
        if ok:
          break
        is_gone = pd.tpu_state(claim) in pd.GONE_STATES
        if is_gone:
          break
      pd.log(f'{name} stop this run\'s work: ' + ('confirmed on every worker' if ok else f'NOT confirmed ({out[-120:] or "no reply"})'))
    if not ok and not is_gone and result != 'done':
      pd.log(f'STOP: {name} left claimed (open in state.json): its workers did not all confirm that this run\'s '
             'processes are gone. Check them, then start the same command again to release it')
      return False
  released = helper_release(name, t_claim, o.get('receipt_sha'))
  if released:
    st.close()
  pd.log(f'{name} ended: {result}; released={released}; total {st.used():.2f} chip-hours')
  return released


def recover(ctx, st):
  """Reconciles the open claim an earlier driver left in state.json, before this one claims anything. Returns None to
  go on, or an exit code. Nothing is sent to a slice unless Jobman confirms the claim is still open and this run's."""
  o = st.open
  if not o:
    return None
  name, phase = o['name'], o.get('phase', 'started')   # a state file from before phases: as if work had started
  kept = receipt_path(name)
  if not kept.is_file():
    if phase == 'claiming' and (pd.AN / f'claim-{name}.json').is_file():
      # the helper had written its receipt, the earlier driver stopped before keeping it: an open claim, metered
      st.claimed(keep_receipt(name))
      pd.log(f'recovering {name}: the claim was made right before the earlier driver stopped')
    elif phase == 'claiming':
      pd.log(f'{name}: no receipt, so no claim was made before the earlier driver stopped; cleared. If Jobman lists '
             f'a claim whose shard starts with {name}, release it by hand')
      st.clear()
      return None
    else:
      pd.log(f'STOP: state.json has an open claim {name} ({phase}) but its receipt {kept} is missing; check Jobman by hand')
      return 6
  try:
    claim = json.loads(kept.read_text())
  except (OSError, ValueError):
    pd.log(f'STOP: the receipt {kept} of the open claim {name} is unreadable; check Jobman by hand')
    return 6
  pd.log(f"recovering open claim {name} (phase {st.open['phase']})")
  ctx.busy = True
  try:
    released = finish(ctx, st, claim, name, o['t0'], 'recovered')
  finally:
    ctx.busy = False
  return None if released else 6


def run(ctx, a, st):   # pylint: disable=too-many-return-statements,too-many-branches
  """Claims until the planned steps are done, the run fails, or a limit stops it. Returns the exit code."""
  def on_term(*_):   # while a claim is being made or ended, finish that first; otherwise stop now
    if ctx.busy:
      ctx.term = True
    else:
      sys.exit(143)
  signal.signal(signal.SIGTERM, on_term)

  code = recover(ctx, st)
  if code is not None:
    return code
  t_start, waits, last_reason = time.time(), 0, None
  while True:
    if ctx.term:
      return 143
    if a.cap - st.used() <= claim_gate_chip_hours(ctx.chips):
      pd.log(f'STOP cap: {st.used():.2f} of {a.cap:g} chip-hours used; a new claim needs '
             f'{claim_gate_chip_hours(ctx.chips):.1f} free')
      return 4
    if time.time() - t_start > a.max_wait_h * 3600:
      pd.log(f'STOP waited {a.max_wait_h:g} h')
      return 5
    name = claim_name(ctx.region, ctx.acc)
    t0 = time.time()   # counted from before the claim call, so the claim's whole life is charged
    ctx.busy = True
    try:
      st.intend(name, ctx.chips, t0)   # before the helper runs: a driver that dies in between is reconciled on restart
      try:
        claim, reason = helper_claim(name, ctx.region, ctx.acc)
      except RuntimeError as e:
        pd.log(f'STOP {e}; state.json keeps the intended claim {name} and the next start reconciles it; check Jobman '
               'for a claim of that name')
        return 3
      if claim is not None:
        st.claimed(keep_receipt(name))
    finally:
      ctx.busy = False
    if claim is None:
      st.clear()
      if waits % WAIT_LOG_EVERY == 0 or reason != last_reason:   # the helper's own reason, now and then
        pd.log(f'no free {ctx.acc} in {ctx.region} yet ({waits} tries without one; the claim helper says: {reason})')
      waits, last_reason = waits + 1, reason
      if ctx.term:
        return 143
      time.sleep(pd.NO_SLOT_SLEEP_S)
      continue
    waits, last_reason = 0, None
    pd.log(f"claimed {name}: {claim.get('accelerator')} {claim.get('tpu')} in {claim.get('zone')}; used {st.used():.2f}")
    result, interrupted = 'fail', None
    try:
      if ctx.term:
        raise SystemExit(143)
      result = drive(st, a.cap, claim, name, t0)
    except BaseException as e:   # pylint: disable=broad-except  # SIGTERM (SystemExit) or a bug: the claim is still ended
      interrupted = e
      pd.log(f'{name} interrupted: {e!r}')
    ctx.busy = True
    try:
      released = finish(ctx, st, claim, name, t0, result)
    finally:
      ctx.busy = False
    if not released:
      return 6
    if interrupted is not None:
      try:
        raise interrupted
      finally:
        interrupted = None   # no reference cycle between this frame and the exception's traceback
    if ctx.term:
      return 143
    if result == 'done':
      return 0
    if result == 'fail':
      return 1
    if result == 'cap':
      pd.log('STOP cap reached')
      return 4
    # 'lost': a preemption, claim again at once. The others pause first.
    if result == 'unfit':
      time.sleep(UNFIT_SLEEP_S)
    elif result in ('infra', 'revoked'):
      time.sleep(INFRA_BACKOFF_S * max(1, ctx.infra_streak))


def describe(ctx, a, requested, used, bundle_known):
  """--dry-run: the plan and every command of one claim, in order. Nothing here runs anything."""
  name = f'vero-s0-{ctx.region}-{ctx.acc}-<UTC time>-<pid>-<random>'
  cj = ctx.out / 'claims' / f'{name}.json'
  gate = claim_gate_chip_hours(ctx.chips)
  added = [s for s in ctx.plan if s not in requested]
  q = shlex.join
  capped = a.cap != float('inf')
  att = '<attempt>'
  lines = [
      'stage 0 dry run: nothing is created, claimed, copied or run',
      f'run {ctx.run}: {ctx.acc} ({ctx.hosts} workers, {ctx.chips} chips) in {ctx.region}, bucket {ctx.bucket}, '
      f"zones {', '.join(ctx.zones)}",
      f'out {ctx.out}',
      f'cap {a.cap:g} chip-hours across all attempts; {used:.2f} used so far; chip-hours = {ctx.chips} x hours claimed',
      (f'a new claim needs more than {gate:.1f} chip-hours left (staging and a worst-case release are reserved)' if capped
       else 'no cap: nothing stops the run for spend; chip-hours are still counted in state.json'),
      f'waits for capacity up to {a.max_wait_h:g} h; retries: preemptions without limit, infrastructure failures '
      f'{MAX_INFRA_RETRIES} in a row, any other failed step never',
      f"steps: {', '.join(ctx.plan)}" + (f" (added as prerequisites: {', '.join(added)})" if added else ''),
      f"on every claim: {', '.join(s for s in ctx.plan if s in PER_CLAIM)}; skipped when recorded in the bucket: "
      f"{', '.join(s for s in ctx.plan if s not in PER_CLAIM) or 'none'}",
      f'logit check: on worker 0\'s {ctx.logit_device.upper()}, weight dtype {ctx.logit_weight_dtype}, KL gate {ctx.kl_gate:g}, '
      f'up to {ctx.logit_max_len} tokens',
      (f'staged file set {ctx.stage_hash}; MaxText tarball {ctx.mt_sha}' if bundle_known else
       'the runtime bundle is not built yet: the staged file set\'s hash, the MaxText sha256, the base tag and the step '
       'keys are placeholders'),
      'controller, once:',
      '  ' + q(['bash', str(HERE / 'build_bundle.sh'), str(ctx.out / 'bundle')]) + ('   # kept: already built' if bundle_known else ''),
      'on a restart with an open claim in state.json, before anything else:',
      '  ' + q([sys.executable, str(HERE / 'jobman_check.py'), str(cj)]) + '   # still open and this run\'s? else nothing is sent',
      'per claim (repeated after a preemption):',
      '  ' + q([sys.executable, str(pd.AN / 'claim_slot.py'), 'claim', ctx.region, name, ctx.acc]),
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('probe', cj, str(ctx.chips_per_host))),
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('stage', cj, str(ctx.stage_tar), ctx.stage_hash)),
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('state', cj, ctx.stage_hash, ctx.run, ctx.bucket)),
  ]
  for step in ctx.plan:
    scope = SCOPE[step]
    lines.append(f"step {step} ({'every worker' if scope == 'all' else 'worker 0'}, key {ctx.keys[step]}, "
                 f'limit {ctx.step_max[step]:g} s from launch, on the worker too):')
    lines.append('  ' + q([sys.executable, str(HERE / 'jobman_check.py'), str(cj)]))
    lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('run', cj, step, scope, ctx.stage_hash, att, *host_env(ctx, step))))
    lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('status', cj, step, scope, ctx.run, att)) + f'   # every {pd.POLL_S} s')
    lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('lines', cj, step, scope, ctx.run, att)) + '   # -> one line in result.txt')
    if step not in PER_CLAIM:
      lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('record', cj, ctx.stage_hash, ctx.run, ctx.bucket, step, ctx.keys[step], att))
                   + '   # after every worker reported S0_DONE')
  lines += [
      'at the end of a claim:',
      '  ' + q([sys.executable, str(HERE / 'jobman_check.py'), str(cj)]),
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('stop', cj, ctx.run)) + '   # only if a step was started; this run\'s processes only',
      '  ' + q([sys.executable, str(pd.AN / 'claim_slot.py'), 'release', name]),
  ]
  return lines


def main(argv=None):   # pylint: disable=too-many-locals,too-many-return-statements,too-many-statements,too-many-branches
  global CTX  # pylint: disable=global-statement
  ap = argparse.ArgumentParser(description='Stage 0 image SFT gate driver (see the module docstring).')
  ap.add_argument('out', type=Path, help='the run directory (one per run)')
  ap.add_argument('--cap', type=float, required=True,
                  help="the run's authorized chip-hours, counted across all attempts (required); inf: no cap")
  ap.add_argument('--acc', default='v5p-32', choices=sorted(ACCELERATORS))
  ap.add_argument('--region', default='us-east5', choices=sorted(BUCKETS))
  ap.add_argument('--run', default=None, help='run name; default s0-<region>-<accelerator>')
  ap.add_argument('--steps', default=','.join(STEPS), help='comma-separated; prerequisites are added')
  ap.add_argument('--dry-run', action='store_true', help='print the plan and the commands; touch nothing')
  ap.add_argument('--max-wait-h', type=float, default=24.0, help='stop after waiting this long for capacity; inf: never')
  ap.add_argument('--rows', type=Path, default=DEFAULT_ROWS)
  ap.add_argument('--base-tag', default=None,
                  help='name tag of the converted multimodal base; default mt<12 hex of the MaxText tarball sha256>. '
                       "Give an earlier bundle's tag to reuse its conversion after fork edits that leave conversion alone")
  ap.add_argument('--rebuild-bundle', action='store_true', help='rebuild OUT/bundle from the fork tree (default: keep it)')
  ap.add_argument('--maxtext-tree', type=Path, default=None, help='MaxText fork worktree (default ~/repo/maxtext-vero-sft)')
  ap.add_argument('--kl-gate', type=float, default=0.03, help='logit check: maximum KL per position (dot_product run)')
  ap.add_argument('--logit-weight-dtype', default=None, choices=('float32', 'bfloat16'),
                  help="logit check: dtype the weights are held in; default by accelerator (float32 everywhere)")
  ap.add_argument('--logit-device', default=None, choices=('tpu', 'cpu'),
                  help="logit check: worker 0's chips or its CPU; default by accelerator (tpu on v5p-32, cpu on v6e-32 and v6e-64)")
  ap.add_argument('--logit-max-len', type=int, default=2048, help='logit check: the longest prompt, in tokens')
  ap.add_argument('--step-max-h', default='', help='per-step time limits in hours, e.g. sft=12,logits=inf '
                                                    '(defaults: STEP_MAX_S; a hang guard, not a spend cap)')
  a = ap.parse_args(argv)
  if not a.cap > 0:
    ap.error('--cap must be positive (inf for no cap)')
  if not a.max_wait_h > 0:
    ap.error('--max-wait-h must be positive (inf for no limit)')
  if not 0 < a.kl_gate < 10:
    ap.error('--kl-gate must be a small positive number')
  if not 512 <= a.logit_max_len <= 19456:
    ap.error('--logit-max-len must be between 512 and 19456')
  if (a.region, a.acc) not in ZONES:
    ap.error(f'no approved zone for {a.acc} in {a.region}; the pairs are {sorted(ZONES)}')
  requested = [s for s in a.steps.split(',') if s]
  try:
    plan = plan_steps(requested)
    step_max = parse_step_max(a.step_max_h)
  except ValueError as e:
    ap.error(str(e))
  run_name = a.run or default_run(a.region, a.acc)
  if not re.fullmatch(r'[A-Za-z0-9._-]{1,60}', run_name) or run_name in ('.', '..'):
    ap.error(f'bad run name {run_name!r}')
  if a.base_tag is not None and not re.fullmatch(r'[A-Za-z0-9._-]{1,40}', a.base_tag):
    ap.error(f'bad --base-tag {a.base_tag!r}')
  spec = ACCELERATORS[a.acc]
  out = a.out.resolve()
  ctx = Context(out=out, run=run_name, region=a.region, acc=a.acc, bucket=BUCKETS[a.region], hosts=spec['hosts'],
                chips=spec['chips'], plan=plan, rows=a.rows.resolve(), kl_gate=a.kl_gate, step_max=step_max,
                logit_max_len=a.logit_max_len, logit_weight_dtype=a.logit_weight_dtype or spec['logit_weight_dtype'],
                logit_device=a.logit_device or spec['logit_device'])

  def staged(bundle):
    """(files, MANIFEST text, its id, {name: sha256}) of the staged set, with the bundle when there is one."""
    files = stage_files(ctx.rows, bundle)
    missing = [str(p) for _, p in files if not p.is_file()]
    if missing:
      raise ValueError(f'missing input files: {missing}')
    return (files, *manifest(files))

  def keys_for(shas):
    return step_keys(shas, ctx.mt_sha, ctx.base_tag, ctx.acc, ctx.logit_weight_dtype, ctx.kl_gate, ctx.logit_max_len,
                     ctx.logit_device)

  if a.dry_run:
    mt = None if a.rebuild_bundle else bundle_sha(out / 'bundle')
    try:
      _, _, stage_hash, shas = staged(out / 'bundle' if mt else None)
    except ValueError as e:
      print(f'STOP: {e}', file=sys.stderr)
      return 2
    ctx.mt_sha = mt or '<sha256 of maxtext-patched.tar.gz>'
    ctx.base_tag = a.base_tag or (f'mt{mt[:12]}' if mt else 'mt<12 hex>')
    ctx.stage_hash = stage_hash if mt else '<hash of the staged files>'
    ctx.stage_tar = out / 'stage' / f's0-files-{ctx.stage_hash}.tar'
    ctx.keys = keys_for(shas) if mt else {s: '<key>' for s in STEPS}
    used = State(out / 'state.json').used() if (out / 'state.json').exists() else 0.0
    print('\n'.join(describe(ctx, a, requested, used, bool(mt))))
    return 0

  try:
    staged(None)   # the inputs that do not depend on the bundle must be there before anything is created
  except ValueError as e:
    print(f'STOP: {e}', file=sys.stderr)
    return 2
  CTX = ctx
  # one driver per run name on this controller (whatever OUT_DIR), and one per OUT_DIR; both held until this process exits
  LOCK_DIR.mkdir(parents=True, exist_ok=True)
  run_lock = open(LOCK_DIR / f'{run_name}.lock', 'w')
  try:
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    print(f'STOP: another driver on this machine is running the run {run_name} ({LOCK_DIR}/{run_name}.lock)', file=sys.stderr)
    return 2
  out.mkdir(parents=True, exist_ok=True)
  pd.OUT = out
  lock = open(out / 'driver.lock', 'w')
  try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except OSError:
    print(f'STOP: another driver holds {out}/driver.lock', file=sys.stderr)
    return 2
  bound = dict(run=run_name, region=a.region, acc=a.acc)
  record = out / 'run.json'
  if record.exists():
    have = json.loads(record.read_text())
    if {k: have.get(k) for k in bound} != bound:
      print(f'STOP: {out} belongs to run {have}; this call is {bound}. Use one OUT_DIR per run.', file=sys.stderr)
      return 2
  else:
    record.write_text(json.dumps(dict(bound, bucket=ctx.bucket, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))) + '\n')
  try:
    ctx.mt_sha = build_bundle(out / 'bundle', a.rebuild_bundle, a.maxtext_tree)
    files, text, ctx.stage_hash, shas = staged(out / 'bundle')
  except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
    pd.log(f'STOP bundle: {e}')
    print(f'STOP: {e}', file=sys.stderr)
    return 2
  ctx.base_tag = a.base_tag or f'mt{ctx.mt_sha[:12]}'
  ctx.keys = keys_for(shas)
  ctx.stage_tar = build_stage(out, files, text, ctx.stage_hash)
  (out / 'launch.json').write_text(json.dumps(dict(
      bound, bucket=ctx.bucket, zones=list(ctx.zones), hosts=ctx.hosts, chips=ctx.chips, cap=repr(a.cap),
      max_wait_h=repr(a.max_wait_h), steps=plan, keys=ctx.keys, maxtext_tarball_sha256=ctx.mt_sha, base_tag=ctx.base_tag,
      stage_files=ctx.stage_hash, bundle={n[len('bundle/'):]: s for n, s in shas.items() if n.startswith('bundle/')},
      rows_sha256=shas['rows/gate-rows.parquet'], logit_weight_dtype=ctx.logit_weight_dtype, kl_gate=ctx.kl_gate,
      logit_max_len=ctx.logit_max_len, step_max_s={s: repr(v) for s, v in step_max.items()},
      at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=1) + '\n')
  pd.log(f"start run {run_name}: {a.acc} ({ctx.hosts} workers, {ctx.chips} chips) in {a.region} ({ctx.bucket}), zones "
         f"{','.join(ctx.zones)}; cap {a.cap:g}; max wait {a.max_wait_h:g} h; steps {','.join(plan)}; maxtext "
         f'{ctx.mt_sha[:12]}; base tag {ctx.base_tag}; staged files {ctx.stage_hash}')
  if not (pd.AN / 'claim_slot.py').exists():
    pd.log(f'STOP missing {pd.AN / "claim_slot.py"}')
    return 2
  return run(ctx, a, State(out / 'state.json'))


if __name__ == '__main__':
  sys.exit(main())
