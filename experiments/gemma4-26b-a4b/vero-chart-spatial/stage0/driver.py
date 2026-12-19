#!/usr/bin/env python3
"""Controller-side driver for stage 0 of the Gemma 4 26B-A4B Vero chart/spatial study (../DESIGN.md): the image SFT gate
on ONE multi-host slice, run as host steps in order: setup, base, data, logits, sft, export, serve.

  driver.py OUT_DIR --cap CHIP_HOURS|inf [--max-wait-h 24|inf] [--acc v5p-32|v6e-32|v6e-64] [--region us-east5|us-central1]
            [--run NAME] [--steps setup,base,logits] [--dry-run] [--rows PARQUET] [--base-tag TAG] [--rebuild-bundle]
            [--kl-gate 0.03] [--logit-weight-dtype float32|bfloat16] [--step-max-h sft=12,logits=inf]

The claim loop is this file's own (run()). It uses the shared pieces that do not need changing: Jobman claims and
releases through claim_slot.py, probe_driver's TPU state lookup, rl_driver's process-group command runner and release
reserve. It does not call rl_driver.main(): the claim's life is tracked here so that
  - the controller-side helpers the driver calls (remote_s0.sh, slice_probe.sh, slice_stop.sh, jobman_check.py) are
    copied into OUT_DIR/helpers/<hash>/ at start, and only those copies are called: an edit to the working tree
    changes nothing a waiting or running driver does (copy_helpers);
  - a claim's name is unique to this process (region, accelerator, UTC second, pid, random part), is written to
    state.json BEFORE the claim helper runs, and the receipt the helper writes is copied into OUT_DIR/claims/
    (owner-only). state.json records that copy's sha256 with the TPU name, zone and worker count it names. Later
    commands use only that copy, and the release puts it in the helper's place right before each helper call. One
    run name can be driven by one process on this controller (a lock file per run name), and one OUT_DIR by one process;
  - before every operation on the slice (the idle probe, each staging sub-operation, a launch, a record, each stop,
    every status poll) Jobman is asked whether the claim is still open on that slot (jobman_check.py, which prints one status word), and
    the kept receipt is checked against what was recorded at claim time. Closed: nothing more is sent. A changed
    receipt: nothing is sent and the claim stays open for a person. No answer from Jobman: see drive() and finish();
  - on a restart, an open claim in state.json is reconciled first, before the inputs are checked or anything is built
    (recover()): each crash point between the intent and the recorded claim has its own case, and a claim Jobman
    made whose receipt was never written is found by its name and stops the run instead of being forgotten;
  - a claim is in one of these phases: claiming (not metered), claimed (nothing of this run running on the slice: it
    can be released without asking the workers anything), started (a staging upload or pull, or a step, was started:
    every worker must confirm the run's processes are gone, or the slice be gone, before the release, whatever the
    result);
  - stopping a run's work (remote_s0.sh stop -> slice_stop.sh) first marks the claim's launches and staging calls as
    stopped on every worker, so one that arrives late does not start, then ends only processes this run started there:
    members of a session a launch or staging call recorded, checked against its leader's start time, and their
    descendants. Where a process sits, its command name or command line count for nothing; each process is identified
    again before a signal, and a process table that cannot be read is never "nothing left".
The rest:
  - the slice: --acc and --region pick the workers, chips, bucket and the allowed zones from ACCELERATORS, BUCKETS
    and ZONES below. A claim in another zone, or with another worker count, is released and the driver keeps waiting.
    The claim helper takes the first free slot of the accelerator in the region, so a slot in a zone that is not
    approved, sorting first, is claimed and released every 30 minutes for as long as it stays free;
  - drive(): every worker must pass slice_probe.sh (fail closed: a scan that could not read everything is "not
    idle"); then the staged file set in two parts through the zone's bucket (the runtime bundle built by
    build_bundle.sh, and the stage-0 files; a part already in the bucket is not sent again; every file's sha256
    checked on every worker), the step results recorded in the bucket (one line), and the steps;
  - steps: each is `s0_host.sh <step>` started detached on every worker or on worker 0 under an attempt id that names
    its log and markers, with its time limit enforced on the worker too (checks included), and polled with one
    status line. setup, base and data run on every claim (they leave local files on the workers and are quick when
    the bucket already holds the artifact). logits, sft, export and serve are skipped when their result line is
    recorded in the bucket under the same key (step_keys); the driver records a line only after every worker the
    step runs on reported S0_DONE (remote_s0.sh record);
  - the request: --steps names the steps wanted; their prerequisites are added. logits is a prerequisite of sft,
    export and serve: no targeted launch trains or serves past a logit gate that did not pass.

--cap is required. It counts chip-hours across all attempts and the driver stops before it is exceeded; `--cap inf`
(and `--max-wait-h inf`) never stop the run for spend or for waiting on capacity, and chip-hours are still counted in
state.json for the report. What is retried, capped or not:
  - a preemption (the slice is gone): release, claim again, continue from the recorded steps. Not limited;
  - an infrastructure failure on a slice that is still there: the workers stop answering over SSH, only some of them
    answer for PARTIAL_POLLS polls, the TPU API answers UNKNOWN five times in a row, the TPU stays in a state that is
    neither READY nor gone (REPAIRING) for NOT_READY_POLLS polls, a dispatcher is gone without a result, Jobman gives
    no answer, a copy does not arrive, the idle probe does not pass (each: another claim, after a growing pause), or
    a download fails in a step that says so with `infra=1` (the step is rerun in place after its processes are
    stopped). At most MAX_INFRA_RETRIES (3) of these in a row for the run, counted until a step other than setup,
    base and data finishes; then the driver stops;
  - any other S0_FAIL (out of memory, a failed gate, a code error), a refused launch, or a step past its time limit
    (STEP_MAX_S, --step-max-h; measured from the launch): never retried. The driver stops the run's work on the
    slice, releases the claim and exits 1.

OUT_DIR (one per run; bound to its run name, region and accelerator by run.json, one driver at a time by driver.lock):
  driver.log   one line per event            state.json   chip-hours used and the open claim with its phase
  result.txt   one line per step result: the step's S0_DONE / S0_FAIL line (a driver-made S0_FAIL ... by=driver for a
               refused launch, a step past its limit, the cap, or retries used up); a preempted or rerun step leaves no
               line until it ends for good
  claims/      this run's claim receipts     bundle/      the runtime bundle             stage/   the staged file set
  helpers/     this driver's copies of the controller-side helpers, by hash      launch.json  what was launched
The run name (default s0-<region>-<accelerator>) names the hosts' directory (~/vero-s0/runs/<run>/) and the bucket
prefix (.../stage0/<run>/ in the region's bucket), so runs in two regions share nothing. --dry-run prints the plan and
every command, and creates, claims, copies and runs nothing.
Exit: 0 all steps done, 1 a step failed, 2 bad input, 3 claim outcome unknown, 4 cap, 5 waited too long, 6 a claim was
left open (see driver.log; also when every step finished and the stop afterwards was not confirmed), 143 stopped by
SIGTERM after releasing.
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
import shutil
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
NOT_READY_POLLS = 10    # status polls in a row with the TPU neither READY nor gone (REPAIRING, ...): an infrastructure failure
PARTIAL_POLLS = 15      # status polls in a row answered by only some of the workers: the same, whatever the step's limit
JOBMAN_TRIES = 3        # before an operation on the slice: how often Jobman is asked when it gives no answer
JOBMAN_RETRY_S = 60     # the pause between those asks
JOBMAN_SILENT_POLLS = 30   # status polls in a row skipped because Jobman gave no answer, before the claim is given up
JOBMAN_END_TRIES = 30   # at the end of a claim that started work: asks (JOBMAN_RETRY_S apart) before it is left open
NOT_READY_WAIT_S = 1800  # at the end of a claim: how long a slice that is neither READY nor gone is waited for
SETTLE_READS, SETTLE_S = 3, 20   # extra result reads, this far apart, before a result marked infra=1 is accepted
HELPER_WAIT_S = 900     # recovery: how long an earlier driver's claim helper that is still running is waited for
# The controller-side helpers a driver calls. They are copied into OUT_DIR/helpers/<hash>/ at start and only the copies
# are called (remote_s0.sh reads slice_probe.sh and slice_stop.sh from beside itself).
HELPERS = ('remote_s0.sh', 'jobman_check.py', 'slice_probe.sh', 'slice_stop.sh')
SUPERVISOR = REPO / 'experiments/gemma4-e4b/openr1-sftrl/supervisor.py'   # the claim helper's way to Jobman

PROBE_S, STAGE_S, STATE_S, LAUNCH_S, STATUS_S, LINES_S, STOP_S, CHECK_S = 240, 1800, 240, 300, 180, 240, 200, 240
# the staging sub-operations' waits (remote_s0.sh stage-*: each worker call has a 900 s deadline of its own)
STAGE_CHECK_S, STAGE_SEND_S, STAGE_UPLOAD_S, STAGE_PULL_S = 240, 960, 1060, 1060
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
LAUNCH_REFUSED = ('ALREADY_RUNNING', 'ALREADY_LAUNCHED', 'NOT_STAGED', 'STOPPED', 'bad environment', 'bad hash',
                  'bad step', 'bad attempt', ' is not ')

RESULT = re.compile(r'S0_(DONE|FAIL) step=([a-z][a-z0-9_]*)((?: [A-Za-z0-9_.]+=\S*)*)')
CTX = None   # the run's settings (Context), set by main() before run() drives a claim


class Context:   # pylint: disable=too-many-instance-attributes
  """One run's settings: what drive() needs besides the claim."""

  def __init__(self, **kw):
    self.out = self.run = self.region = self.acc = self.bucket = self.rows = None
    self.hosts = self.chips = 0
    self.plan, self.keys = [], {}
    self.stage_tar = self.stage_hash = self.mt_sha = self.base_tag = None
    self.bundle_tar = self.bundle_hash = None   # the runtime bundle's own staged part (build_split_stage)
    self.logit_weight_dtype, self.kl_gate, self.logit_max_len = 'float32', 0.03, 2048
    self.logit_device = 'tpu'
    self.step_max = dict(STEP_MAX_S)
    self.helpers = None     # this driver's own copies of the controller-side helpers (copy_helpers)
    self.step = 'setup'     # the step the claim is at (for a failure line written outside the step's own code)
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
  claim's phase and what was recorded of its receipt. open = dict(name, chips, t0, phase, receipt_sha, tpu, zone, hosts,
  attempts, seen); phase is
    claiming   the name is recorded and the claim helper is about to run or running: nothing is metered yet
    claimed    the helper's receipt is kept in OUT_DIR/claims/: metered from t0; nothing of this run is on the slice
    started    a staging upload or pull, or a step, was started on the slice: its workers must confirm the stop before
               a release
    orphan     Jobman lists a claim made under this name and no receipt of it exists: metered, nothing can be sent or
               released by this run (recover()).
  receipt_sha, tpu, zone and hosts are the kept receipt's as recorded at claim time (checked before every call to the
  slice); attempts are the ids of the launches and staging calls made on this claim (a stop names them); seen is when Jobman last
  listed the claim as open."""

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
    held = o['chips'] * max(0.0, (now or time.time()) - o['t0']) / 3600 if o and o.get('phase', 'started') != 'claiming' else 0.0
    return self.s['chip_hours'] + held

  def intend(self, name, chips, t0):
    self.s['open'] = dict(name=name, chips=chips, t0=t0, phase='claiming', receipt_sha=None)
    self.save()

  def claimed(self, receipt_sha, claim):
    """The claim was made and its receipt kept: what the receipt says of the slice is recorded with its sha256."""
    self.s['open'].update(phase='claimed', receipt_sha=receipt_sha, tpu=claim.get('tpu'), zone=claim.get('zone'),
                          hosts=claim.get('hosts'), attempts=[], seen=None)
    self.s['claims'] += 1
    self.save()

  def launching(self, attempt):
    """Right before a step is launched: the claim has work of this run on it from now on, and the launch's id is kept."""
    o = self.s['open']
    o['phase'] = 'started'
    o.setdefault('attempts', []).append(attempt)
    self.save()

  def seen(self, now=None):
    """Jobman just listed the claim as open."""
    self.s['open']['seen'] = now or time.time()
    self.save()

  def orphan(self):
    self.s['open']['phase'] = 'orphan'
    self.save()

  def close(self, until=None):
    """The claim is released (or known closed): its chip-hours, up to `until` (default: now), are added."""
    self.s.update(chip_hours=self.used(until), open=None)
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
def helper_set():
  """({helper file: sha256}, 16-hex id) of the controller-side helpers as the working tree has them now."""
  shas = {n: sha256_file(HERE / n) for n in HELPERS}
  return shas, hashlib.sha256(''.join(f'{shas[n]}  {n}\n' for n in HELPERS).encode()).hexdigest()[:16]


def copy_helpers(out):
  """OUT/helpers/<id>/: this driver's own copies of the controller-side helpers it calls (remote_s0.sh, which reads
  slice_probe.sh and slice_stop.sh from beside itself, and jobman_check.py), made once at start and checked against
  the hashes they were named by. Every later call uses these copies, so an edit to the working tree while the driver
  waits or runs changes nothing it does. Returns the directory."""
  for _ in range(3):
    shas, h = helper_set()
    d = Path(out) / 'helpers' / h
    if d.is_dir() and all((d / n).is_file() and sha256_file(d / n) == shas[n] for n in HELPERS):
      return d
    tmp = Path(out) / 'helpers' / f'.{h}.{os.getpid()}.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for n in HELPERS:
      (tmp / n).write_bytes((HERE / n).read_bytes())
      (tmp / n).chmod(0o755 if n.endswith('.sh') else 0o644)
    if any(sha256_file(tmp / n) != shas[n] for n in HELPERS):   # a helper was edited between the hash and the copy
      shutil.rmtree(tmp, ignore_errors=True)
      continue
    if d.exists():
      shutil.rmtree(d)   # a copy that no longer has its named content: this run's own directory
    tmp.rename(d)
    return d
  raise RuntimeError('the controller-side helpers keep changing while they are copied')


def s0_cmd(op, cj, *args):
  """A remote_s0.sh call, from this driver's own copy of the helpers (copy_helpers), never the working tree."""
  return ['bash', str(CTX.helpers / 'remote_s0.sh'), op, str(cj), *args]


def s0(op, cj, *args, hosts, timeout=600, expect=None):
  """remote_s0.sh through rl_driver.run_group: every process of the call is killed when the wait ends. expect is the
  (TPU name, zone) recorded at claim time: remote_s0.sh refuses a receipt that names another one."""
  env = dict(os.environ, S0_HOSTS=str(hosts))
  if expect:
    env.update(S0_EXPECT_TPU=str(expect[0]), S0_EXPECT_ZONE=str(expect[1]))
  return rl_driver.run_group(s0_cmd(op, cj, *args), timeout, env=env)


# ---- the claim: Jobman through claim_slot.py, with this run's own record of it ----------------------------------------
TOKENISH = re.compile(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F-]{20,}|[0-9a-fA-F]{16,}')


def quiet(text, n=200):
  """Text from Jobman or the claim helper as it may go into driver.log: long hexadecimal strings are cut out. Jobman
  uses one value as a claim's run id and as its release token, and its messages may name the run ids of other claims."""
  return TOKENISH.sub('<hex>', str(text))[-n:]


def receipt_path(name):
  """This run's own copy of a claim's receipt. Everything after the claim uses this file, never a path derived from
  a name someone else could also produce."""
  return CTX.out / 'claims' / f'{name}.json'


def write_private(path, data):
  """Writes bytes to a file only its owner can read (a receipt holds the claim's release token), atomically."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
  fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
  try:
    os.fchmod(fd, 0o600)
    os.write(fd, data)
  finally:
    os.close(fd)
  os.replace(tmp, path)


def helper_claim(name, region, acc):
  """claim_slot.py claim: (receipt dict, '') when a slot was claimed, (None, why) when none was free. Raises
  RuntimeError when the outcome is not known (as probe_driver.claim_one does). The helper is not changed: it writes its
  receipt next to itself under the claim's name. Its standard output (the receipt, with the token) is not kept."""
  f = pd.AN / f'claim-{name}.json'
  rc, _, err = pd.run([sys.executable, str(pd.AN / 'claim_slot.py'), 'claim', region, name, acc], 600)
  if f.exists():
    return json.loads(f.read_text()), ''
  if rc in (3, 124) or 'outcome unknown' in err or rc not in (0, 2):
    raise RuntimeError(f'claim outcome unknown (exit {rc}): {quiet(err)}')
  why = [l.strip() for l in err.splitlines() if l.strip()]
  return None, (quiet(why[-1]) if why else 'no READY, healthy, unclaimed and unowned slot of that kind')


def keep_receipt(name):
  """Copies the helper's receipt into OUT_DIR/claims/ (owner-only; the helper's own file is made owner-only too) and
  returns (the sha256 of its bytes, the receipt as those same bytes say), so that what is recorded of the slice and
  what later calls check are one reading of one file."""
  src = pd.AN / f'claim-{name}.json'
  data = src.read_bytes()
  claim = json.loads(data)
  try:
    src.chmod(0o600)
  except OSError:
    pass
  dst = receipt_path(name)
  dst.parent.mkdir(parents=True, exist_ok=True)
  try:
    dst.parent.chmod(0o700)
  except OSError:
    pass
  write_private(dst, data)
  return hashlib.sha256(data).hexdigest(), claim


def receipt_problem(name, o):
  """None when this run's kept receipt is byte for byte the one recorded at claim time and names the TPU, zone and
  worker count recorded then; else what is wrong (never any of its content)."""
  try:
    data = receipt_path(name).read_bytes()
  except OSError as e:
    return f'unreadable ({type(e).__name__})'
  if not o or not o.get('receipt_sha') or hashlib.sha256(data).hexdigest() != o['receipt_sha']:
    return 'its sha256 is not the one recorded at claim time'
  try:
    claim = json.loads(data)
  except ValueError:
    return 'not JSON'
  for key in ('tpu', 'zone', 'hosts'):
    if not claim.get(key) or claim.get(key) != o.get(key):
      return f'its {key} is not the one recorded at claim time'
  return None


def helper_release(name, t_claim, receipt_sha):
  """Releases the claim through claim_slot.py (Jobman's 10-minute rule, then ABSENT until the claim reads LOST or
  CLOSED: probe_driver.release's loop, written out here). The helper reads its receipt by the claim's name, so this
  run's kept copy, checked against the sha256 recorded at claim time, is put in that place right before every call,
  and the file is checked again after the call. True when the claim is closed."""
  kept = receipt_path(name)
  try:
    data = kept.read_bytes()
  except OSError:
    data = b''
  if not receipt_sha or hashlib.sha256(data).hexdigest() != receipt_sha:
    pd.log(f'ALERT {name}: the kept receipt {kept} is missing or is not the one recorded at claim time; not releasing. '
           'Release the claim in Jobman by hand')
    return False
  wait = t_claim + 610 - time.time()
  if wait > 0:
    time.sleep(wait)
  f = pd.AN / f'claim-{name}.json'
  state = None
  for _ in range(pd.RELEASE_TRIES):
    try:
      write_private(f, data)
    except OSError as e:
      pd.log(f'ALERT {name}: cannot put the kept receipt in the claim helper\'s place ({type(e).__name__}); not releasing')
      return False
    rc, out, _ = pd.run([sys.executable, str(pd.AN / 'claim_slot.py'), 'release', name], 120)
    try:
      same = hashlib.sha256(f.read_bytes()).hexdigest() == receipt_sha
    except OSError:
      same = False
    if not same:
      pd.log(f'ALERT {name}: the claim helper\'s receipt {f} changed while the release ran, so whether THIS claim was '
             'released is not known. Check Jobman by hand; the kept receipt is ' + str(kept))
      return False
    try:
      state = json.loads(out.splitlines()[-1]).get('state') if rc == 0 and out else None
    except (ValueError, AttributeError):
      state = None
    if state in ('LOST', 'CLOSED'):
      pd.log(f'released {name} ({state})')
      return True
    time.sleep(40)
  pd.log(f'ALERT release of {name} did not close; last state {state!r}')   # the helper's output is not logged
  return False


def jobman_answer(key, *args):
  """One answer from this driver's copy of jobman_check.py (read-only), or 'unknown'."""
  rc, out, _ = pd.run([sys.executable, str(CTX.helpers / 'jobman_check.py'), '--supervisor', str(SUPERVISOR), *args], CHECK_S)
  try:
    answer = json.loads(out.splitlines()[-1]).get(key) if rc == 0 and out else None
  except (ValueError, AttributeError):
    answer = None
  return answer if isinstance(answer, str) else 'unknown'


def claim_status(name):
  """'active', 'closed' or 'unknown': whether Jobman still lists the claim of this run's receipt as open on its slot."""
  answer = jobman_answer('claim', str(receipt_path(name)))
  return answer if answer in ('active', 'closed') else 'unknown'


def named_claim(name):
  """'open', 'none' or 'unknown': whether Jobman lists an open claim that the claim helper made under this name (the
  helper files a claim as shard <name>-<8 hex> of the E4B sweep experiment). For a claim whose receipt was never written."""
  answer = jobman_answer('named', '--named', name)
  return answer if answer in ('open', 'none') else 'unknown'


def helper_running(name):
  """Whether a claim helper for this claim name is still running on this machine (an earlier driver's, outliving it).
  Reads command lines only; True also when that cannot be told."""
  if not re.fullmatch(r'[A-Za-z0-9._-]+', name):
    return True
  rc, _, _ = pd.run(['pgrep', '-f', 'claim_slot[.]py claim [a-z0-9-]+ ' + name.replace('.', '[.]') + ' '], 30)
  return rc != 1   # pgrep: 0 a process matched, 1 none did, anything else is an error


class Revoked(Exception):
  """Jobman no longer lists the claim as open: nothing more may be sent to its slice."""


class ReceiptChanged(Exception):
  """This run's kept receipt is not the one recorded at claim time: nothing may be sent on it."""


class JobmanSilent(Exception):
  """Jobman gave no answer, after the bounded re-asks, to whether the claim is still open: nothing was sent."""


class Slice:
  """The open claim as every later call uses it. Nothing goes to the slice except through call() or, right after
  owned() answered 'active', send(): so each remote operation is preceded by the question whether the claim is still
  this run's (Jobman) and by a check that the kept receipt is the one recorded at claim time (sha256, TPU name, zone,
  worker count)."""

  def __init__(self, ctx, st, name, claim, t_claim):
    self.ctx, self.st, self.name, self.claim, self.t_claim = ctx, st, name, claim, t_claim
    self.cj = receipt_path(name)

  def owned(self, tries=1):
    """'active', 'closed', 'unknown' (Jobman gave no answer in `tries` asks, JOBMAN_RETRY_S apart) or 'invalid' (the
    kept receipt is not the recorded one). An 'active' answer is noted in state.json (`seen`)."""
    why = receipt_problem(self.name, self.st.open)
    if why:
      pd.log(f'ALERT {self.name}: the kept receipt {self.cj} cannot be used: {why}. Nothing is sent on it')
      return 'invalid'
    answer = 'unknown'
    for i in range(max(1, tries)):
      answer = claim_status(self.name)
      if answer != 'unknown' or i + 1 >= tries:
        break
      time.sleep(JOBMAN_RETRY_S)
    if answer == 'active':
      self.st.seen()
    return answer

  def send(self, op, *args, timeout):
    """remote_s0.sh on the slice with no question asked: only for the call right after owned() said 'active'."""
    o = self.st.open
    return s0(op, self.cj, *args, hosts=self.ctx.hosts, timeout=timeout, expect=(o.get('tpu'), o.get('zone')))

  def call(self, op, *args, timeout, tries=JOBMAN_TRIES, before=None):
    """remote_s0.sh on the slice, sent only while the claim is this run's; otherwise raises Revoked, ReceiptChanged
    or JobmanSilent and sends nothing. `before` runs between Jobman's 'active' and the send (to record what is about
    to be started)."""
    status = self.owned(tries)
    if status == 'closed':
      raise Revoked(op)
    if status == 'invalid':
      raise ReceiptChanged(op)
    if status != 'active':
      raise JobmanSilent(op)
    if before:
      before()
    return self.send(op, *args, timeout=timeout)

  def stop(self, attempts):
    """remote_s0.sh stop on every worker, sent now (the caller has just asked owned()): (confirmed, output). The
    workers first mark the given launches as stopped, so one that arrives late does not start, then end what this
    run started. Confirmed only when every worker answered KILLED."""
    rc, out, _ = self.send('stop', self.ctx.run, *attempts, timeout=STOP_S)
    last = tagged_lines(out)
    return rc == 0 and len(last) == self.ctx.hosts and all(v == 'KILLED' for v in last.values()), out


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


SOURCE_DATE = 1767225600   # 2026-01-01T00:00:00Z: every member of a split-stage tar gets this mtime, so a part's tar
                           # (and with it its object's name in the bucket) depends on its files' content only


def bundle_list(text):
  """(BUNDLE.sha256 text, its 16-hex id): the bundle/ lines of a MANIFEST.sha256 text, in the same order."""
  btext = ''.join(l + '\n' for l in text.splitlines() if l.split('  ', 1)[-1].startswith('bundle/'))
  return btext, hashlib.sha256(btext.encode()).hexdigest()[:16]


def _write_tar(path, members):
  """A tar at `path` from [(name, Path or text)], with fixed headers (owner 0, mode 0644 / 0755 for .sh, SOURCE_DATE),
  written beside it and moved into place."""
  tmp = path.with_name(path.name + '.tmp')
  with tarfile.open(tmp, 'w', format=tarfile.GNU_FORMAT) as t:
    for name, src in members:
      if isinstance(src, str):
        data = src.encode()
        info = tarfile.TarInfo(name)
        info.size = len(data)
        fileobj = io.BytesIO(data)
      else:
        info = tarfile.TarInfo(name)
        info.size = Path(src).stat().st_size
        fileobj = open(src, 'rb')   # pylint: disable=consider-using-with
      info.mtime, info.uid, info.gid, info.uname, info.gname = SOURCE_DATE, 0, 0, '', ''
      info.mode = 0o755 if name.endswith('.sh') else 0o644
      try:
        t.addfile(info, fileobj)
      finally:
        fileobj.close()
  tmp.replace(path)
  return path


def build_split_stage(out, files, text, h):
  """The staged file set in two parts (remote_s0.sh stage-*): OUT/stage/s0-bundle-<hb>.tar (BUNDLE.sha256 and the
  bundle/ files: the large, rarely changed runtime bundle) and OUT/stage/s0-code-<h>.tar (the whole MANIFEST.sha256,
  which lists the bundle's files too, and every other file). On a worker the code part is unpacked with `bundle` linked
  to the unpacked bundle part, and the one MANIFEST.sha256 is checked across both, so the file set, its id <h> and the
  step keys are the single tar's. A code change makes a new code part only. Returns (code tar, bundle tar, hb)."""
  btext, hb = bundle_list(text)
  bundle = [(n, p) for n, p in files if n.startswith('bundle/')]
  code = [(n, p) for n, p in files if not n.startswith('bundle/')]
  if not bundle or len(btext.splitlines()) != len(bundle):
    raise ValueError('the staged file set has no complete runtime bundle to stage as its own part')
  d = Path(out) / 'stage'
  d.mkdir(parents=True, exist_ok=True)
  bundle_tar = _write_tar(d / f's0-bundle-{hb}.tar', [('BUNDLE.sha256', btext), *bundle])
  code_tar = _write_tar(d / f's0-code-{h}.tar', [('MANIFEST.sha256', text), *code])
  return code_tar, bundle_tar, hb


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
    'revoked'  Jobman no longer lists the claim as open: nothing more is sent to the slice
    'invalid'  this run's kept receipt is not the one recorded at claim time: nothing is sent; the claim stays open.
  Every remote operation goes through the Slice, which asks Jobman first. What a missing answer does:
    before the probe, the staging, a launch, a record or an in-place stop: asked JOBMAN_TRIES times a minute apart;
      still no answer: nothing is sent and the claim ends as an infrastructure failure (counted, so it cannot loop);
    in a status poll: that round is skipped (the step runs on, under its own limit on the worker); after
      JOBMAN_SILENT_POLLS rounds in a row the claim ends as an infrastructure failure;
    at the end of a claim: see finish().
  Nothing of this run is started on the slice while the state's phase is 'claimed' (the first launch moves it to
  'started'), so every return before that leaves a claim that is released without asking the workers for anything."""
  ctx = CTX
  ctx.step = 'setup'
  sl = Slice(ctx, st, name, claim, t_claim)
  try:
    return _drive(sl, cap)
  except Revoked as e:
    pd.log(f'{name}: Jobman no longer lists this claim as open (asked before {e}); nothing more is sent to the slice')
    return 'revoked'
  except ReceiptChanged:
    return 'invalid'
  except JobmanSilent as e:
    return infra_or_fail(ctx, name, ctx.step, f'Jobman could not be asked whether the claim is still open (before {e}, '
                         f'{JOBMAN_TRIES} tries); nothing was sent')


def _drive(sl, cap):
  ctx, st, claim, name, t_claim = sl.ctx, sl.st, sl.claim, sl.name, sl.t_claim
  zone = str(claim.get('zone', ''))
  if claim.get('accelerator') != ctx.acc or zone not in ctx.zones or claim.get('hosts') != ctx.hosts:
    pd.log(f"{name} cannot be used: it is {claim.get('accelerator')} in {zone or '?'} with {claim.get('hosts')} workers; "
           f"this run takes {ctx.acc} in {' or '.join(ctx.zones)} with {ctx.hosts}. Released without touching it")
    return 'unfit'
  if cap - st.used() - ctx.chips * (PROBE_S + release_reserve_s(t_claim)) / 3600 <= 0:
    return 'cap'
  rc, out, _ = sl.call('probe', str(ctx.chips_per_host), timeout=PROBE_S)
  last = tagged_lines(out)
  if rc != 0 or len(last) != ctx.hosts or any(v != 'CHIPS_IDLE' for v in last.values()):
    if pd.tpu_state(claim) in pd.GONE_STATES:   # preempted or deleted before the probe could run
      pd.log(f'{name} slice gone before the idle probe (rc {rc})')
      return 'lost'
    why = ('; '.join(f'{h}: {v}' for h, v in sorted(last.items()) if v != 'CHIPS_IDLE')
           or f'ssh rc {rc}, {len(last)} of {ctx.hosts} workers answered')
    return infra_or_fail(ctx, name, 'setup', f'not idle on all {ctx.hosts} workers; nothing was started: {why[:200]}')
  return run_steps(sl, cap)


def run_steps(sl, cap):   # pylint: disable=too-many-return-statements,too-many-statements
  ctx, st, claim, name, t_claim = sl.ctx, sl.st, sl.claim, sl.name, sl.t_claim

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

  def poll(step, scope, att, t_launch, limit):   # pylint: disable=too-many-branches
    """('DONE' | 'FAIL' | 'dead' | 'lost' | 'unknown' | 'notready' | 'jobman' | 'unreachable' | 'cap' | 'timeout', the
    last status line). The time limit counts from the launch; the worker ends the step itself at `limit`, the driver
    gives up LIMIT_GRACE_S later. Each round first asks whether the claim is still this run's."""
    unknown = silent = partial = notready = mute = 0
    line = ''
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
      if s in pd.GONE_STATES:
        pd.log(f'{name} state {s}')
        return 'lost', line
      if s not in pd.LIVE_STATES:   # REPAIRING, RESTARTING, ...: the slice exists and cannot be used
        notready += 1
        if notready >= NOT_READY_POLLS:
          pd.log(f'{name} state {s} for {notready} polls in a row')
          return 'notready', s
        continue
      notready = 0
      status = sl.owned()
      if status == 'closed':
        raise Revoked('a status poll')
      if status == 'invalid':
        raise ReceiptChanged('a status poll')
      if status != 'active':   # no answer from Jobman: nothing is sent this round
        mute += 1
        if mute >= JOBMAN_SILENT_POLLS:
          return 'jobman', line
      else:
        mute = 0
        _, out, _ = sl.send('status', step, scope, ctx.run, att, timeout=STATUS_S)
        lines = [l.strip() for l in out.replace('\r', '\n').splitlines() if l.strip()]
        now = next((l for l in reversed(lines) if l.split(':')[0] in ('DONE', 'FAIL', 'DEAD', 'running', 'NOT_STAGED')), '')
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
          if line.startswith('DEAD'):
            return 'dead', line
          # some workers answer and the others never do: its own limit, whatever the step's
          partial = partial + 1 if re.match(r'running: \d+ of \d+ workers answered', line) else 0
          if partial >= PARTIAL_POLLS:
            return 'unreachable', line
      if time.time() - t_launch > limit + LIMIT_GRACE_S:
        pd.log(f'{name} {step} still running {limit + LIMIT_GRACE_S:g} s after its launch: {line[:200]}')
        return 'timeout', line

  def read_result(step, scope, att, hosts):
    """The step's folded result line from the workers' final lines, or None. A result marked infra=1 is accepted only
    after a few more reads: a failure a rerun cannot fix may arrive a moment later from another worker, and it wins."""
    res = out = None
    for i in range(3):
      _, out, _ = sl.call('lines', step, scope, ctx.run, att, timeout=LINES_S)
      res = fold_result(step, out, hosts)
      if res:
        break
      if i < 2:
        time.sleep(30)
    for _ in range(SETTLE_READS if hosts > 1 else 0):
      parsed = parse_result(res) if res else None
      final = [r for r in map(parse_result, tagged_lines(out or '').values()) if r and r['step'] == step]
      if not parsed or parsed['status'] != 'FAIL' or parsed.get('infra') != '1' or len(final) >= hosts:
        break
      time.sleep(SETTLE_S)
      _, out, _ = sl.call('lines', step, scope, ctx.run, att, timeout=LINES_S)
      res = fold_result(step, out, hosts) or res
    return res

  def attempt(step):   # pylint: disable=too-many-return-statements,too-many-branches
    """One launch of a step: 'done', 'fail', 'lost', 'infra', 'cap', or ('again', why, line, attempt id) for a
    failure a rerun in place may fix (a download that did not arrive)."""
    scope = SCOPE[step]
    hosts = ctx.hosts if scope == 'all' else 1
    limit = ctx.step_max[step]
    key = ctx.keys[step]
    if left(LAUNCH_S) <= 0:
      return stop(step, 'cap', cap_why())
    # the claim must still be this run's right before anything is started on its slice
    status = sl.owned(JOBMAN_TRIES)
    if status == 'closed':
      raise Revoked(f'the launch of {step}')
    if status == 'invalid':
      raise ReceiptChanged(f'the launch of {step}')
    if status != 'active':
      raise JobmanSilent(f'the launch of {step}')
    att = new_attempt()
    # saved before the launch: from here on the workers must confirm the stop (or the slice be gone) before a release,
    # and a stop, whoever sends it, names this launch so that it cannot start late
    st.launching(att)
    t_launch = time.time()
    _, out, _ = sl.send('run', step, scope, ctx.stage_hash, att, *host_env(ctx, step), timeout=LAUNCH_S)
    want = f'started {step} {ctx.stage_hash} {att}' + (f' on {ctx.hosts} workers' if scope == 'all' else '')
    if last_line(out) != want:
      if any(w in out for w in LAUNCH_REFUSED):
        return stop(step, 'launch', out[-200:])
      return unreachable(step, f'launch: {out[-200:]}')   # some workers may have started: only a clean slate helps
    pd.log(f'{name} {step} started ({scope}, attempt {att})')
    r, line = poll(step, scope, att, t_launch, limit)
    if r == 'lost':
      return 'lost'
    if r == 'unknown':   # the API does not say whether the slice exists: an infrastructure failure, counted
      return infra_or_fail(ctx, name, step, 'the TPU API answered UNKNOWN five times in a row')
    if r == 'notready':  # the slice exists and is not READY (REPAIRING, ...): counted, however often it comes back
      return infra_or_fail(ctx, name, step, f'the TPU was in state {line} for {NOT_READY_POLLS} polls in a row')
    if r == 'jobman':
      return infra_or_fail(ctx, name, step, f'Jobman gave no answer for {JOBMAN_SILENT_POLLS} status polls in a row')
    if r == 'unreachable':
      return unreachable(step, f'no complete status reply ({line[:120] or "none"})')
    if r == 'dead':
      return unreachable(step, f'a dispatcher is gone without a result ({line[:160]})')
    if r == 'cap':
      return stop(step, 'cap', cap_why())
    if r == 'timeout':
      return stop(step, 'driver_timeout', f'limit={limit:g}s_from_launch_{line}')
    if r == 'FAIL' and gone():
      return 'lost'
    res = read_result(step, scope, att, hosts)
    parsed = parse_result(res) if res else None
    if r == 'DONE' and parsed and parsed['status'] == 'DONE':
      append_result(res)
      pd.log(f'{name} {step} DONE on {hosts} worker(s): {res[:300]}')
      if step not in PER_CLAIM:
        # every worker of the step has reported S0_DONE: only now is the result recorded for later claims
        _, out, _ = sl.call('record', ctx.stage_hash, ctx.run, ctx.bucket, step, key, att, timeout=STATE_S)
        if last_line(out).startswith(f'S0_RECORDED step={step} key={key} '):
          pd.log(f'{name} {step} recorded in the bucket ({step}-{key})')
        else:
          pd.log(f'{name} {step} NOT recorded in the bucket (it will run again on a later claim): {out[-200:]}')
        ctx.infra_streak = 0   # progress
      return 'done'
    if parsed and parsed['status'] == 'FAIL':
      if parsed.get('infra') == '1':
        return 'again', f"{parsed.get('reason')} (infra=1)", res, att
      pd.log(f'{name} {step} FAIL, not retried: {res[:300]}')
      append_result(res)
      return 'fail'
    return unreachable(step, f'no result line from the workers (status {line[:120]})')

  def run_step(step):
    while True:
      r = attempt(step)
      if not isinstance(r, tuple):
        return r
      _, why, line, att = r
      if gone():
        return 'lost'
      if not infra_left(ctx, name, step, f'{why}: {line}', line):
        return 'fail'
      # a rerun in place: first stop what the failed launch left on every worker (this run's processes only), after
      # asking once more whether the slice is still this run's
      if left(STOP_S + 60) <= 0:
        return stop(step, 'cap', cap_why())
      status = sl.owned(JOBMAN_TRIES)
      if status == 'closed':
        raise Revoked('the stop of a failed launch')
      if status == 'invalid':
        raise ReceiptChanged('the stop of a failed launch')
      if status != 'active':
        raise JobmanSilent('the stop of a failed launch')
      ok, out = sl.stop([att])
      if not ok:
        pd.log(f'{name} {step}: the failed launch is not confirmed stopped on every worker ({out[-120:]})')
        return 'infra'   # the claim's end tries again and keeps the claim if it still cannot confirm
      time.sleep(60)

  def stage():
    """One staging call, in two parts (the runtime bundle, then the stage-0 files), one remote call per sub-operation,
    each asking Jobman first (Slice.call): the bucket check of a part, its copy to worker 0, its upload, and the pull
    and unpack on every worker. A part already in the zone's bucket is not sent again, so a code change re-sends only
    the small code part over the controller's uplink. The claim stays 'claimed' through the bucket checks and the
    copies to worker 0, which start nothing on the slice: a staging that fails there is released like a claim on which
    nothing was started. Right before the first upload or the pull (worker processes that can outlive this call: they
    run in a session of their own, recorded in the run's logs) the staging attempt is recorded and the phase becomes
    'started', so from then on the stop names it and must be confirmed. Returns (0, the last output, '')."""
    call, att = new_attempt(), new_attempt()
    begun = []

    def launching():
      if not begun:
        st.launching(att)
        begun.append(att)
    for part, tar, h in (('bundle', ctx.bundle_tar, ctx.bundle_hash), ('code', ctx.stage_tar, ctx.stage_hash)):
      _, out, _ = sl.call('stage-check', part, str(tar), h, call, timeout=STAGE_CHECK_S)
      if last_line(out) == 'S0_OBJ_HAVE':
        continue
      if last_line(out) != 'S0_OBJ_MISSING':
        return 0, out, ''
      _, out, _ = sl.call('stage-send', part, str(tar), h, call, timeout=STAGE_SEND_S)
      if last_line(out) != f'S0_SENT {part} {h}':
        return 0, out, ''
      _, out, _ = sl.call('stage-upload', part, str(tar), h, call, ctx.run, att, timeout=STAGE_UPLOAD_S, before=launching)
      if last_line(out) != f'S0_UPLOADED {part} {h}':
        return 0, out, ''
      pd.log(f'{name} staged the {part} part {h} into the zone\'s bucket')
    return sl.call('stage-pull', str(ctx.stage_tar), ctx.stage_hash, str(ctx.bundle_tar), ctx.bundle_hash, call, ctx.run,
                   att, timeout=STAGE_PULL_S, before=launching)

  out, how = ask(stage, lambda o: last_line(o) == f'S0_STAGED {ctx.stage_hash} on {ctx.hosts} workers', STAGE_S)
  if how != 'ok':
    return 'cap' if how == 'cap' else unreachable('setup', f'staging: {out[-200:]}')
  out, how = ask(lambda: sl.call('state', ctx.stage_hash, ctx.run, ctx.bucket, timeout=STATE_S),
                 lambda o: parse_state(last_line(o), ctx.run) is not None, STATE_S)
  if how != 'ok':
    return 'cap' if how == 'cap' else unreachable('setup', f'state read: {out[-200:]}')
  done = parse_state(last_line(out), ctx.run)
  pd.log(f"{name} staged {ctx.stage_hash}; recorded in the bucket: {','.join(sorted(done)) or 'nothing'}")

  for step in ctx.plan:
    ctx.step = step
    key = ctx.keys[step]
    if step not in PER_CLAIM and f'{step}-{key}' in done:
      if not recorded(step, key):   # finished by an attempt whose driver did not get to write the line
        def stored_ok(o, step=step, key=key):
          p = parse_result(last_line(o))
          return bool(p and p['status'] == 'DONE' and p['step'] == step and p.get('key') == key)
        out, how = ask(lambda step=step, key=key: sl.call('state', ctx.stage_hash, ctx.run, ctx.bucket, f'{step}-{key}',
                                                          timeout=STATE_S), stored_ok, STATE_S)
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
def finish(ctx, st, claim, name, t_claim, result, cap=float('inf')):   # pylint: disable=too-many-return-statements,too-many-branches
  """Ends a claim. Returns True when the claim is closed; False leaves it open in state.json (exit 6) for the next
  start to recover. In order:
    - 'invalid' (the kept receipt is not the recorded one): nothing is sent or released; the claim stays open;
    - Jobman is asked whether the claim is still open. Closed: nothing is sent to the slice and only the local record
      is closed (a recovered claim is metered up to the last time Jobman listed it as open);
    - a claim on which this run started work (phase 'started') is released only after every worker confirmed that the
      run's processes are gone, or the slice is gone. That holds whatever the result, a finished run included. The
      question to Jobman is asked again right before every stop that is sent. A slice that is neither READY nor gone
      (REPAIRING) is waited for, NOT_READY_WAIT_S at most. No answer from Jobman after JOBMAN_END_TRIES asks a minute
      apart, or a stop that is not confirmed: the claim stays open, and the log says so. This is the one way a claim
      is left open because of Jobman: it cannot be stopped without knowing it is still this run's, nor released
      without a confirmed stop;
    - a claim on which nothing was started (phase 'claimed') is released without asking the workers anything, also
      when Jobman gave no answer (the release itself goes to Jobman and fails there if it must);
    - the release uses this run's kept receipt (helper_release)."""
  o = st.open
  sl = Slice(ctx, st, name, claim, t_claim)
  if result == 'invalid':
    pd.log(f'STOP: {name} left claimed (open in state.json): its kept receipt is not the one recorded at claim time, '
           'so nothing is sent on it and it is not released. Check Jobman and the slice by hand')
    return False
  started = o.get('phase', 'started') == 'started'
  status = 'closed' if result == 'revoked' else sl.owned(JOBMAN_END_TRIES if started else JOBMAN_TRIES)

  def close_locally():
    until = (o.get('seen') or o['t0']) if result == 'recovered' else None
    st.close(until)
    pd.log(f'{name} ended: {result}; Jobman lists the claim as closed, so nothing was sent to the slice and nothing '
           'released. Metered until ' + ('Jobman last listed it as open' if until else 'now') + f' ({st.used():.2f} chip-hours)')
    return True
  if status == 'closed':
    return close_locally()
  if status == 'invalid':
    return finish(ctx, st, claim, name, t_claim, 'invalid')
  if started:
    if status != 'active':
      pd.log(f'STOP: Jobman could not be asked whether {name} is still open ({JOBMAN_END_TRIES} asks); this run started '
             'work on its slice, so nothing is sent and the claim stays open in state.json. Start again when Jobman answers')
      return False
    attempts = list(o.get('attempts') or [])
    ok, is_gone, out, waited = False, False, '', 0
    for i in range(3):
      state = pd.tpu_state(claim)
      # a slice that exists and is not usable (REPAIRING): wait for it to come back or go, within the cap's reserve
      while (state not in pd.GONE_STATES and state not in pd.LIVE_STATES and state != 'UNKNOWN' and waited < NOT_READY_WAIT_S
             and cap - st.used() - ctx.chips * release_reserve_s(t_claim) / 3600 > 0):
        time.sleep(pd.POLL_S)
        waited += pd.POLL_S
        state = pd.tpu_state(claim)
      is_gone = state in pd.GONE_STATES
      if is_gone:
        break
      # the question again right before every stop, after the TPU lookup (which can take two minutes)
      status = sl.owned(JOBMAN_TRIES)
      if status == 'closed':
        return close_locally()
      if status != 'active':
        pd.log(f'STOP: {name} left claimed (open in state.json): ' + ('its kept receipt changed' if status == 'invalid' else
               'Jobman gave no answer before a stop') + '; nothing more is sent')
        return False
      ok, out = sl.stop(attempts)
      if ok:
        break
    pd.log(f'{name} stop this run\'s work: ' + ('the slice is gone' if is_gone else 'confirmed on every worker' if ok
                                                 else f'NOT confirmed ({out[-120:] or "no reply"})'))
    if not ok and not is_gone:
      pd.log(f'STOP: {name} left claimed (open in state.json) after "{result}": its workers did not all confirm that this '
             'run\'s processes are gone. Check them, then start the same command again to release it')
      return False
  released = helper_release(name, t_claim, o.get('receipt_sha'))
  if released:
    st.close()
  pd.log(f'{name} ended: {result}; released={released}; total {st.used():.2f} chip-hours')
  return released


def recover(ctx, st):   # pylint: disable=too-many-return-statements,too-many-branches
  """Reconciles the open claim an earlier driver left in state.json, before this one validates inputs, builds anything
  or claims anything. Returns None to go on, or an exit code. Nothing is sent to a slice unless Jobman confirms the
  claim is still open and this run's (finish). The cases:
    claiming, kept receipt present       the earlier driver stopped after keeping the receipt and before recording the
                                         claim: it is recorded now (metered from the claim call) and ended;
    claiming, the helper's receipt only  the same, one step earlier: the receipt is kept, then as above;
    claiming, no receipt                 an earlier driver's claim helper may still be running: it is waited for
                                         (HELPER_WAIT_S at most; still there: exit 3). Then Jobman is asked whether a
                                         claim was made under this name (named_claim). None: the entry is cleared.
                                         One is open: the helper died after claiming and before writing its receipt,
                                         so its release token is known to nobody; the entry becomes 'orphan' (metered),
                                         no other slice is claimed, exit 6 until someone closes that claim in Jobman.
                                         No answer: exit 3, the entry is kept;
    claimed or started                   ended by finish(); a record from before the receipt's TPU, zone and worker
                                         count were kept is completed from the kept receipt, if its sha256 matches."""
  o = st.open
  if not o:
    return None
  name, phase = o['name'], o.get('phase', 'started')   # a state file from before phases: as if work had started
  kept = receipt_path(name)
  if phase in ('claiming', 'orphan'):
    if not kept.is_file():
      waited = 0
      while helper_running(name) and waited < HELPER_WAIT_S:   # it may still claim, or write its receipt
        time.sleep(15)
        waited += 15
      if helper_running(name):
        pd.log(f'STOP: a claim helper for {name} is still running after {waited} s; whether it claims is not known yet. '
               'Start again when it has ended')
        return 3
      if (pd.AN / f'claim-{name}.json').is_file():
        try:
          keep_receipt(name)
        except (OSError, ValueError) as e:
          pd.log(f'STOP: the claim helper\'s receipt for the open claim {name} cannot be kept ({type(e).__name__}); '
                 'check Jobman by hand')
          return 6
        pd.log(f'recovering {name}: the claim was made right before the earlier driver stopped')
    if kept.is_file():
      try:
        claim = json.loads(kept.read_text())
      except (OSError, ValueError):
        pd.log(f'STOP: the receipt {kept} of the open claim {name} is unreadable; check Jobman by hand')
        return 6
      st.claimed(sha256_file(kept), claim)   # metered from the claim call (t0)
    else:
      found = named_claim(name)
      if found == 'none':
        if phase == 'orphan':
          st.s['claims'] += 1
          st.close()
          pd.log(f'{name}: Jobman no longer lists the claim that had no receipt; metered until now ({st.used():.2f} chip-hours)')
        else:
          pd.log(f'{name}: no receipt and no claim of that name in Jobman, so no claim was made before the earlier '
                 'driver stopped; cleared')
          st.clear()
        return None
      if found == 'open':
        if phase != 'orphan':
          st.orphan()
        pd.log(f'STOP: Jobman lists an open claim made under the name {name}, and no receipt of it exists (the claim '
               'helper stopped after claiming). Nobody holds its release token: close that claim in Jobman by hand. '
               'No other slice is claimed meanwhile; it is metered from the claim call')
        return 6
      pd.log(f'STOP: {name} has no receipt and Jobman could not be asked whether a claim of that name exists; the entry '
             'is kept. Start again when Jobman answers')
      return 3
  elif not kept.is_file():
    pd.log(f'STOP: state.json has an open claim {name} ({phase}) but its receipt {kept} is missing; check Jobman by hand')
    return 6
  try:
    claim = json.loads(kept.read_text())
  except (OSError, ValueError):
    pd.log(f'STOP: the receipt {kept} of the open claim {name} is unreadable; check Jobman by hand')
    return 6
  o = st.open
  if 'tpu' not in o and o.get('receipt_sha') == sha256_file(kept):   # recorded by a driver from before these fields
    o.update(tpu=claim.get('tpu'), zone=claim.get('zone'), hosts=claim.get('hosts'))
    st.save()
  pd.log(f"recovering open claim {name} (phase {o.get('phase', 'started')})")
  ctx.busy = True
  try:
    released = finish(ctx, st, claim, name, o['t0'], 'recovered')
  finally:
    ctx.busy = False
  return None if released else 6


def on_sigterm(ctx):
  """SIGTERM: while a claim is being made, recovered or ended, finish that first; otherwise stop now (a claim that is
  being driven is then ended by run())."""
  def handler(*_):
    if ctx.busy:
      ctx.term = True
    else:
      sys.exit(143)
  signal.signal(signal.SIGTERM, handler)


# OLMicro RL-Zero drivers that take v6e-32 or v6e-64 in us-central1 (user 2026-12-07 'rl-zero should come ahead of
# Vero'): their out dirs, relative to the E4B analysis folder that claim_slot.py's receipts live in
YIELD_TO = ('olmicro-rlzero-central1', 'olmicro-rlzero-full-central1')


def yield_outs(a, acc):
  """The RL-Zero out dirs this run yields to: none for a non-v6e slice, or with --yield-to ''."""
  names = YIELD_TO if a.yield_to is None else tuple(n for n in a.yield_to.split(',') if n)
  if not acc.startswith('v6e') or not names:
    return []
  return [os.path.realpath(pd.AN / n) for n in names]


def rl_driver_out(pid):
  """The OUT argument of a `python [opts] .../rl_driver.py STAGE OUT ...` process, resolved against its cwd, or None.
  Copied from experiments/olmicro/tpu-parity/tools/mh_auto_eval.py (reads /proc/<pid>/cmdline and cwd only)."""
  try:
    argv = Path('/proc', pid, 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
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
  """True when a live rl_driver.py with one of these out dirs holds no claim (its state.json has "open": null, or it
  has no state.json yet). Copied from mh_auto_eval.py's rl_waiting."""
  waiting = []
  for out in outs:
    try:
      d = json.loads(Path(out, 'state.json').read_text())
      if not isinstance(d, dict) or 'open' not in d or d['open'] is not None:
        continue
    except FileNotFoundError:
      pass
    except Exception:  # pylint: disable=broad-except  # unreadable or invalid: assume it waits (fail closed:
      pass                                  # RL-Zero comes first, Codex c20261206-183854)
    waiting.append(out)
  if not waiting:
    return False
  try:
    pids = [d.name for d in Path('/proc').iterdir() if d.name.isdigit()]
  except OSError:
    return False
  live = {rl_driver_out(pid) for pid in pids}
  return any(out in live for out in waiting)


def run(ctx, a, st):   # pylint: disable=too-many-return-statements,too-many-branches
  """Claims until the planned steps are done, the run fails, or a limit stops it. Returns the exit code."""
  t_start, waits, yields, last_reason = time.time(), 0, 0, None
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
    # user 2026-12-07 'rl-zero should come ahead of Vero': no new v6e claim while an OLMicro RL-Zero driver that takes
    # v6e is live and holds no claim (a slice this run already holds is kept)
    outs = yield_outs(a, ctx.acc)
    if outs and rl_waiting(outs):
      if yields % WAIT_LOG_EVERY == 0 or last_reason != 'yield':
        pd.log(f'yielding to OLMicro RL-Zero: a driver for {", ".join(Path(o).name for o in outs)} is waiting for a slice; '
               f'no {ctx.acc} claim meanwhile')
      yields, last_reason = yields + 1, 'yield'   # its own count: waits counts claim attempts only
      if ctx.term:
        return 143
      time.sleep(pd.NO_SLOT_SLEEP_S)
      continue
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
        receipt_sha, claim = keep_receipt(name)   # from here on the kept copy is the claim, as recorded
        st.claimed(receipt_sha, claim)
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
      released = finish(ctx, st, claim, name, t0, result, a.cap)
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
  check = '  ' + q([sys.executable, str(ctx.helpers / 'jobman_check.py'), '--supervisor', str(SUPERVISOR), str(cj)])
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
      'controller, once at start:',
      f'  copy {", ".join(HELPERS)} into {ctx.helpers}   # every call below uses these copies, not the working tree',
      '  an open claim in state.json is reconciled first (Jobman is asked; see recover())',
      '  ' + q(['bash', str(HERE / 'build_bundle.sh'), str(ctx.out / 'bundle')]) + ('   # kept: already built' if bundle_known else ''),
      'before every call to the slice (each line below that starts with S0_HOSTS=), is the claim still this run\'s:',
      check,
      'per claim (repeated after a preemption):',
      '  ' + q([sys.executable, str(pd.AN / 'claim_slot.py'), 'claim', ctx.region, name, ctx.acc]),
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('probe', cj, str(ctx.chips_per_host))),
      f'staging in two parts (bundle {ctx.bundle_hash}, code {ctx.stage_hash}); a part already in the zone\'s bucket is not sent:',
  ]
  call = '<call>'
  for part, tar, h in (('bundle', ctx.bundle_tar, ctx.bundle_hash), ('code', ctx.stage_tar, ctx.stage_hash)):
    lines += [f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('stage-check', cj, part, str(tar), h, call)),
              f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('stage-send', cj, part, str(tar), h, call)) + '   # if missing',
              f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('stage-upload', cj, part, str(tar), h, call, ctx.run, att)) + '   # if missing']
  lines += [
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('stage-pull', cj, str(ctx.stage_tar), ctx.stage_hash, str(ctx.bundle_tar),
                                           ctx.bundle_hash, call, ctx.run, att)),
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('state', cj, ctx.stage_hash, ctx.run, ctx.bucket)),
  ]
  for step in ctx.plan:
    scope = SCOPE[step]
    lines.append(f"step {step} ({'every worker' if scope == 'all' else 'worker 0'}, key {ctx.keys[step]}, "
                 f'limit {ctx.step_max[step]:g} s from launch, on the worker too):')
    lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('run', cj, step, scope, ctx.stage_hash, att, *host_env(ctx, step))))
    lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('status', cj, step, scope, ctx.run, att)) + f'   # every {pd.POLL_S} s')
    lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('lines', cj, step, scope, ctx.run, att)) + '   # -> one line in result.txt')
    if step not in PER_CLAIM:
      lines.append(f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('record', cj, ctx.stage_hash, ctx.run, ctx.bucket, step, ctx.keys[step], att))
                   + '   # after every worker reported S0_DONE')
  lines += [
      'at the end of a claim:',
      f'  S0_HOSTS={ctx.hosts} ' + q(s0_cmd('stop', cj, ctx.run, att)) + '   # only if an upload, a pull or a step was started: every '
      'launch and staging call of the claim is marked stopped, then this run\'s processes are ended; no release before every '
      'worker confirmed',
      '  ' + q([sys.executable, str(pd.AN / 'claim_slot.py'), 'release', name]) + '   # with this run\'s kept receipt put in the helper\'s place',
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
  ap.add_argument('--yield-to', default=None,
                  help='comma-separated RL-Zero out dirs (names in the E4B analysis folder) this run yields v6e claims to '
                       f"while one of them is live and holds no claim; default {','.join(YIELD_TO)}; '' for none")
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
    CTX = ctx
    ctx.helpers = out / 'helpers' / helper_set()[1]   # where the copies would be; nothing is created
    mt = None if a.rebuild_bundle else bundle_sha(out / 'bundle')
    try:
      _, text, stage_hash, shas = staged(out / 'bundle' if mt else None)
    except ValueError as e:
      print(f'STOP: {e}', file=sys.stderr)
      return 2
    ctx.mt_sha = mt or '<sha256 of maxtext-patched.tar.gz>'
    ctx.base_tag = a.base_tag or (f'mt{mt[:12]}' if mt else 'mt<12 hex>')
    ctx.stage_hash = stage_hash if mt else '<hash of the staged files>'
    ctx.bundle_hash = bundle_list(text)[1] if mt else '<hash of the bundle part>'
    ctx.stage_tar = out / 'stage' / f's0-code-{ctx.stage_hash}.tar'
    ctx.bundle_tar = out / 'stage' / f's0-bundle-{ctx.bundle_hash}.tar'
    ctx.keys = keys_for(shas) if mt else {s: '<key>' for s in STEPS}
    used = State(out / 'state.json').used() if (out / 'state.json').exists() else 0.0
    print('\n'.join(describe(ctx, a, requested, used, bool(mt))))
    return 0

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
  # receipts hold release tokens: the folder and every copy in it are the owner's only (also copies an earlier version
  # of this driver kept with the default permissions)
  claims = out / 'claims'
  claims.mkdir(exist_ok=True)
  for p in [claims, *claims.iterdir()]:
    try:
      p.chmod(0o700 if p.is_dir() else 0o600)
    except OSError:
      pass
  try:
    ctx.helpers = copy_helpers(out)
  except (RuntimeError, OSError) as e:
    pd.log(f'STOP helpers: {e}')
    print(f'STOP: {e}', file=sys.stderr)
    return 2
  pd.log(f"start run {run_name}: {a.acc} ({ctx.hosts} workers, {ctx.chips} chips) in {a.region} ({ctx.bucket}), zones "
         f"{','.join(ctx.zones)}; cap {a.cap:g}; max wait {a.max_wait_h:g} h; steps {','.join(plan)}; helpers {ctx.helpers.name}")
  # A claim an earlier driver left open is dealt with first: before the inputs are checked or anything is built, so
  # that a missing input file cannot keep it from being ended
  st = State(out / 'state.json')
  on_sigterm(ctx)
  code = recover(ctx, st)
  if code is not None:
    return code
  if ctx.term:
    return 143
  try:
    staged(None)   # the inputs that do not depend on the bundle
    ctx.mt_sha = build_bundle(out / 'bundle', a.rebuild_bundle, a.maxtext_tree)
    files, text, ctx.stage_hash, shas = staged(out / 'bundle')
  except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
    pd.log(f'STOP inputs: {e}')
    print(f'STOP: {e}', file=sys.stderr)
    return 2
  ctx.base_tag = a.base_tag or f'mt{ctx.mt_sha[:12]}'
  ctx.keys = keys_for(shas)
  try:
    ctx.stage_tar, ctx.bundle_tar, ctx.bundle_hash = build_split_stage(out, files, text, ctx.stage_hash)
  except (ValueError, OSError) as e:
    pd.log(f'STOP inputs: {e}')
    print(f'STOP: {e}', file=sys.stderr)
    return 2
  (out / 'launch.json').write_text(json.dumps(dict(
      bound, bucket=ctx.bucket, zones=list(ctx.zones), hosts=ctx.hosts, chips=ctx.chips, cap=repr(a.cap),
      max_wait_h=repr(a.max_wait_h), steps=plan, keys=ctx.keys, maxtext_tarball_sha256=ctx.mt_sha, base_tag=ctx.base_tag,
      stage_files=ctx.stage_hash, stage_bundle_part=ctx.bundle_hash, bundle={n[len('bundle/'):]: s for n, s in shas.items() if n.startswith('bundle/')},
      rows_sha256=shas['rows/gate-rows.parquet'], logit_device=ctx.logit_device, logit_weight_dtype=ctx.logit_weight_dtype, kl_gate=ctx.kl_gate,
      logit_max_len=ctx.logit_max_len, step_max_s={s: repr(v) for s, v in step_max.items()},
      helpers=dict(directory=str(ctx.helpers), files={n: sha256_file(ctx.helpers / n) for n in HELPERS}),
      at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=1) + '\n')
  pd.log(f'inputs ready: maxtext {ctx.mt_sha[:12]}; base tag {ctx.base_tag}; staged files {ctx.stage_hash}')
  if not (pd.AN / 'claim_slot.py').exists():
    pd.log(f'STOP missing {pd.AN / "claim_slot.py"}')
    return 2
  return run(ctx, a, st)


if __name__ == '__main__':
  sys.exit(main())
