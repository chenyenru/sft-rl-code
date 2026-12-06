"""Short SFT of google/gemma-4-E4B-it on the 26K OpenR1-Math SFT set, then evals (plan item it-sft26k; design DESIGN-IT-SFT.md).

Question: does our SFT data hurt a model that is already good at math? gemma-4-E4B-it @ ee0ef60 scores 49.0 +- 8.2 avg@16 on AIME
2026 (gap check it-16k-t06: its own chat template, t 0.6, 16,384 tokens); the best SFT-from-base checkpoint scores 2.5.

Recipe sft/recipe-itsft.json: the 26K file (2ff054a6..., 25,909 rows, file order, the shared base-model prompt), packed rows of
up to 17,408 tokens, 32 rows per update, 267 updates (a provable lower bound on the packed rows, about 0.8-0.87 of an epoch; see
the recipe's packed_rows_note), LR 1e-5 cosine (warmup 3%, final 0.1), fp32 weights, AdamW b2 0.95, clipping 1.0. The worker,
batch checks and packing are the packed 60K trial's (controller/supervise_packed.py, sft/worker/run_sft.py from this tree).

Phases, all in `train run` (systemd user unit gemma4-e4b-it-sft26k.service):
  CLAIM / CLONE / SETUP  the packed trial's machinery: one unowned us-east5-a v5p-32 (or one owned by this experiment;
                         never v5p-64, v6e or a slot of another ACTIVE experiment), its own clone of the pin c2eeacf.
  PREPARE_IT (in WAIT_PREPARE) worker 0 runs controller/itsft/prep_it.sh once per experiment: IT snapshot from Hugging Face (to the
                         host, SHA-256 checked), MaxText conversion to gs://rebecca_east5/afterpretraining/gemma4-e4b/
                         it-maxtext-ee0ef602/0/items (us-east5, the training bucket), prep_check.py (text config and vocabulary
                         equal the base's, round trip within 1/64), record itsft-prep.json next to it. The controller reads one
                         line back. MAX_PREP_FAILURES failed attempts hold the run (no more claims) for a person.
  STAGE / TRAIN          recipe, run_sft.py and batch_checks.py from this tree, the 26K file from the bucket (SHA-256 checked), on
                         every host; then the sweep supervisor's training loop with load_parameters_path = the IT checkpoint.
runs/gemma4-e4b-it-sft26k/checkpoints.json is rewritten on every state save. It names two labels for the hard-math dev eval
(controller/dev_eval.py lists this experiment in MANIFEST_EXPERIMENTS): it-base (the converted IT checkpoint, saved once the
prep record is accepted) and itsft-ep1 (update 267, saved when the run is DONE).

`eval run` (systemd user unit gemma4-e4b-it-sft26k-eval.service): controller/eval_60k.py with this experiment's identity: the
final checkpoint under protocol e4b-openr1-math-benchmarks-v1 from the pin (AIME 2026 n=16, MATH-500 n=4, GSM8K-Platinum n=1,
t 0.6, 16,384 tokens; SHA-256 062355133fcc), one us-east5-a v5p-64, v5p-32 or v5p-16 (v5p-64 since user 2026-11-30), waiting
until the run is DONE.

  itsft.py labels             read-only: recipe numbers, the packed-row bound, prep record, run state, dev and headline labels
  itsft.py train register     Jobman experiment gemma4-e4b-it-sft26k (run with ~/.venvs/jobman-v4/bin/python)
  itsft.py train candidates   dry run of the capacity step (probes READY slots over SSH; claims nothing)
  itsft.py train run          the training controller
  itsft.py eval register|labels|candidates|run   the same for gemma4-e4b-it-sft26k-eval
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import supervise_packed as packed  # noqa: E402  (imports supervise_60k as packed.math, ../supervisor.py as packed.sweep)
import eval_60k as ev  # noqa: E402  (the same supervisor module; only `eval` configures it for evals)

sweep, s60 = packed.sweep, packed.math
EXP = 'gemma4-e4b-it-sft26k'
EVAL_EXP = 'gemma4-e4b-it-sft26k-eval'
EXP_DIR = sweep.HERE
RECIPE_PATH = EXP_DIR / 'sft' / 'recipe-itsft.json'
PREP_DIR = HERE / 'itsft'
# file name on the host -> source in this tree; staged to worker 0 with SHA-256 checks before preparation
PREP_FILES = (('prep_it.sh', PREP_DIR / 'prep_it.sh'), ('prep_check.py', PREP_DIR / 'prep_check.py'),
              ('it_snapshot.py', HERE / 'gap_check' / 'it_snapshot.py'), ('convert.py', EXP_DIR / 'eval' / 'convert.py'),
              ('recipe-itsft.json', RECIPE_PATH))
IT_REPO, IT_REVISION = 'google/gemma-4-E4B-it', 'ee0ef6023621cff504d758262d4e04895a5af4a2'
IT_PREFIX = 'gs://rebecca_east5/afterpretraining/gemma4-e4b/it-maxtext-ee0ef602'
IT_ITEMS = f'{IT_PREFIX}/0/items'
DATA_URI = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl/data/1b22ce843fa4-t1-h500-rl0.5-s0/sft/train.jsonl'
DATA_SHA = '2ff054a65333a29cae98d1f70a5ad33d649bdb12acc5424fbe6f7b28e8a5e84d'
DATA_ROWS = 25909
INDEX = Path.home() / 'e4b-sft-data' / 'train-index.jsonl.gz'   # one line per row of the 26K file (lencap's index)
INDEX_SHA = 'b5f698b6fa831427dd51c33c399a2e12805e510b45650121945938b8a3aba1ee'
BOUND_HOSTS = (1, 2, 4, 8)   # host counts of v5p-8 .. v5p-64; the bound holds for all of them
REGION, ZONE, BUCKET = 'us-east5', 'us-east5-a', 'rebecca_east5'
# Training: v5p-32 only, the type and layout (fsdp16-pdbs2, 32 packed rows per update in one microbatch) the packed 60K trial
# validated. One host count also means a resume can never read another host sharding of the packed rows (the sweep pins a run's
# layout only once a poll sees a step, and a checkpoint can land before that).
ACCELERATORS = ('v5p-32',)
# The headline eval may also use a v5p-64 (user 2026-11-30: "Yes, allow v5p-64"; it was kept off while the 26K constant-LR
# sweep run was pinned there, and that run has finished). eval_60k's own list, which the 60K eval uses, is unchanged.
EVAL_ACCELERATORS = ('v5p-64', 'v5p-32', 'v5p-16')
LAYOUT = 'fsdp16-pdbs2'
OUTPUT = 'sft-it'
POOL_RUN = 'E4B-IT-SFT26K'   # not a pool run; a unique name keeps write_intent() off the other runs' files
TRAIN_UNIT, EVAL_UNIT = 'e4bitsft', 'e4bitsfteval'
RUN_DIR = EXP_DIR / 'runs' / EXP
EVAL_RUN_DIR = EXP_DIR / 'runs' / EVAL_EXP
MANIFEST = RUN_DIR / 'checkpoints.json'
BASE_LABEL, FINAL_LABEL = 'it-base', 'itsft-ep1'
PREP_SCHEMA = 'itsft-prep-v1'
TOKENIZER_UNUSED = ('model.merges', 'post_processor')   # prep_check.py: tokenizer sections allowed to differ (user 2026-11-30)
ROUND_TRIP_TOL = 1 / 64   # prep_check.py's
PREP_DEADLINE = 2 * 3600   # one preparation attempt: download ~16 GB, convert, round trip
WAIT_DEADLINE = PREP_DEADLINE + 3600   # WAIT_PREPARE longer than this (dispatch, polling or staging errors) releases the slice
MAX_PREP_FAILURES = 3
PREP_POLL = 120
RECIPE = {}   # set by load_recipe() in main


# ------------------------------------------------------------------------------------------------ pure helpers
def sha256(data):
  return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def load_index_tokens(path=INDEX, digest=INDEX_SHA):
  """Per-row response tokens (target + <eos>) of the 26K file, in file order, from the local index (SHA-256 checked)."""
  raw = Path(path).read_bytes()
  if sha256(raw) != digest:
    raise ValueError(f'{path} does not match its SHA-256')
  rows = [json.loads(line) for line in gzip.decompress(raw).decode().splitlines() if line.strip()]
  if [r['i'] for r in rows] != list(range(len(rows))):
    raise ValueError(f'{path}: rows out of order')
  return [int(r['tokens']) for r in rows]


def packed_bound(tokens, length, global_rows, hosts=BOUND_HOSTS):
  """Optimizer updates that no host shard can run out of, whatever MaxText's packer does: host h of H reads rows h, h+H, ...,
  and its packed rows of at most `length` tokens number at least ceil(its tokens / length), each counted at most `length`
  (prompts left out, so the true count is higher). Each update takes global_rows / H rows from every host."""
  best = None
  for h_count in hosts:
    if global_rows % h_count:
      raise ValueError(f'{global_rows} rows per update do not split over {h_count} hosts')
    least = min(math.ceil(sum(min(t, length) for t in tokens[h::h_count]) / length) for h in range(h_count))
    updates = least // (global_rows // h_count)
    best = updates if best is None else min(best, updates)
  return best


def arg_map(recipe):
  return dict(a.split('=', 1) for a in recipe['maxtext_args'])


def load_recipe(path=RECIPE_PATH, tokens=None):
  """The recipe, checked against this launcher's fixed identity; tokens (index) also checks packed_rows against the bound."""
  r = json.loads(Path(path).read_text())
  a = arg_map(r)
  want = dict(model=IT_REPO, model_revision=IT_REVISION, base_checkpoint=IT_PREFIX, train_jsonl=DATA_URI, train_jsonl_sha256=DATA_SHA,
              training_rows=DATA_ROWS, packing=True, epochs=1, max_epochs=1, global_batch_size=32, max_length=17408,
              output_prefix=f'{sweep.SWEEP["prefix"]}/{OUTPUT}')
  bad = {k: r.get(k) for k, v in want.items() if r.get(k) != v}
  if bad:
    raise ValueError(f'recipe values differ from the launcher: {bad}')
  if r['it'].get('repo') != IT_REPO or r['it'].get('revision') != IT_REVISION:
    raise ValueError('recipe "it" section names another snapshot')
  checks = {'packing': 'true', 'num_epoch': '1', 'max_target_length': str(r['max_length']), 'weight_dtype': 'float32',
            'lr_schedule_type': 'cosine', 'enable_data_shuffling': 'false'}
  bad = {k: a.get(k) for k, v in checks.items() if a.get(k) != v}
  if bad or float(a['learning_rate']) != r['learning_rate'] or r['precision']['weight_dtype'] != 'float32':
    raise ValueError(f'maxtext_args disagree with the recipe: {bad or a.get("learning_rate")}')
  rows, updates = r['packed_rows'], r['optimizer_updates']
  if not (type(rows) is int and rows > 0 and rows % r['global_batch_size'] == 0 and rows // r['global_batch_size'] == updates
          and r['updates_per_epoch'] == updates and r['epoch_checkpoint_updates'] == [updates]):
    raise ValueError('packed_rows, optimizer_updates, updates_per_epoch and epoch_checkpoint_updates disagree')
  if tokens is not None:
    if len(tokens) != DATA_ROWS:
      raise ValueError(f'index has {len(tokens)} rows, not {DATA_ROWS}')
    bound = packed_bound(tokens, r['max_length'], r['global_batch_size'])
    if updates != bound:
      raise ValueError(f'optimizer_updates {updates} is not the packed-row bound {bound}')
  return r


def marker_ok(marker):
  """(ok, why) for the prep record prep_check.py wrote."""
  if not isinstance(marker, dict):
    return False, 'prep record is not a JSON object'
  rt = marker.get('round_trip') or {}
  checks = (
      (marker.get('schema') == PREP_SCHEMA, f'schema {marker.get("schema")!r}'),
      (marker.get('repo') == IT_REPO and marker.get('revision') == IT_REVISION, 'another snapshot'),
      (marker.get('checkpoint') == IT_ITEMS, f'checkpoint {marker.get("checkpoint")!r}'),
      (marker.get('tokenizer') in ('identical', 'vocabulary'), f'tokenizer {marker.get("tokenizer")!r}'),
      (isinstance(marker.get('tokenizer_differs', []), list)
       and all(d in TOKENIZER_UNUSED for d in marker.get('tokenizer_differs', [])),
       f'tokenizer differs in {marker.get("tokenizer_differs")!r}'),
      (type(rt.get('converted')) is int and rt['converted'] > 0, 'round trip converted nothing'),
      (isinstance(rt.get('max_abs_diff'), (int, float)) and 0 <= rt['max_abs_diff'] <= ROUND_TRIP_TOL,
       f'round trip max_abs_diff {rt.get("max_abs_diff")!r}'),
      (rt.get('nonfinite') == 0, f'round trip nonfinite tensors {rt.get("nonfinite")!r}'),
      (isinstance(rt.get('checkpoint_metadata_sha256'), str) and len(rt['checkpoint_metadata_sha256']) == 64,
       'round trip recorded no checkpoint metadata sha256'),
  )
  for ok, why in checks:
    if not ok:
      return False, why
  return True, ''


def parse_prep_line(line):
  """('READY', record) | ('FAILED', why) | ('RUNNING', phase) | ('STOPPED', tail) from the host's one-line answer."""
  line = (line or '').strip()
  if line.startswith('PREP_READY '):
    try:
      return 'READY', json.loads(line[len('PREP_READY '):])
    except ValueError:
      return 'FAILED', 'PREP_READY line is not JSON'
  for key in ('PREP_FAILED', 'RUNNING', 'STOPPED'):
    if line.startswith(key):
      return key.replace('PREP_', ''), line[len(key):].strip()[:600]
  return 'STOPPED', f'unexpected answer: {line[:300]}'


def final_checkpoint(run):
  """The final checkpoint of the run, once its microbatches per update are known (set at launch); else None."""
  if not run or not run.get('mpu') or not run.get('updates'):
    return None
  return f'{sweep.SWEEP["prefix"]}/{OUTPUT}/{RECIPE["experiment"]}/checkpoints/{run["updates"] * run["mpu"]}/model_params'


def manifest(state, now=None):
  prep = state.get('it_prep') or {}
  run = (state.get('runs') or {}).get(RECIPE['experiment']) or {}
  return dict(experiment=EXP, updated_at=now or time.time(), labels={
      # saved once verified, and kept through later placements' re-checks; withdrawn only when a re-check holds the run
      BASE_LABEL: dict(run=None, update=0, checkpoint=IT_ITEMS, saved=bool(prep.get('verified')) and not prep.get('held')),
      FINAL_LABEL: dict(run=RECIPE['experiment'], update=RECIPE['optimizer_updates'], checkpoint=final_checkpoint(run),
                        saved=run.get('status') == 'DONE' and final_checkpoint(run) is not None),
  })


def file_command(contents, destination):
  """Write contents to destination on a host unless it already holds them (SHA-256 checked before and after the move)."""
  if len(contents) > 32_768:
    raise ValueError(f'{destination}: {len(contents)} bytes is too large to stage inline')
  import base64  # pylint: disable=import-outside-toplevel
  digest, staging = sha256(contents), destination + '.staging'
  verify = f'echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status'
  verify_staging = f'echo {shlex.quote(digest + "  " + staging)} | sha256sum --check --status'
  return (f'mkdir -p {shlex.quote(str(Path(destination).parent))}; if ! {verify}; then echo {base64.b64encode(contents).decode()} '
          f'| base64 -d > {shlex.quote(staging)}; {verify_staging}; mv {shlex.quote(staging)} {shlex.quote(destination)}; fi')


# ------------------------------------------------------------------------------------------------ training controller
class Trainer(packed.Supervisor):
  """The packed 60K trial's controller with the IT start checkpoint, a preparation step and no packing-test gate."""

  def packed_rows(self):
    return RECIPE['packed_rows']   # the bound, already a multiple of the global batch (no further margin)

  def wants_slot(self):
    held = (self.state.get('it_prep') or {}).get('held')
    if held:
      self.pool_note = f'held: IT preparation failed {MAX_PREP_FAILURES} times ({held[:200]}); a person must look'
      return False
    return s60.Supervisor.wants_slot(self)   # skips supervise_packed's 60K packing-test gate

  def capacity(self, dry=False):
    return s60.Supervisor.capacity(self, dry=dry)

  def usable(self):
    return [a for a in super().usable() if a in ACCELERATORS]

  def save(self):
    super().save()
    sweep.atomic(MANIFEST, manifest(self.state))

  def files_dir(self):
    return f'{sweep.HOST_BASE}/itsft/files'

  def stage(self, p):
    remote = f'{self.src()}/experiments/gemma4-e4b/openr1-sftrl/sft'
    inputs = ((RECIPE_PATH, f'{remote}/recipe.json'), (EXP_DIR / 'sft/worker/run_sft.py', f'{remote}/worker/run_sft.py'),
              (EXP_DIR / 'sft/worker/batch_checks.py', f'{remote}/worker/batch_checks.py'))
    staged = '; '.join(file_command(src.read_bytes(), dst) for src, dst in inputs)
    path = self.data_path()
    data = (f'mkdir -p {shlex.quote(str(Path(path).parent))}; '
            f'if ! echo {shlex.quote(DATA_SHA + "  " + path)} | sha256sum --check --status; then '
            f'gcloud storage cp -q {shlex.quote(DATA_URI)} {shlex.quote(path + ".bucket-staging")}; '
            f'echo {shlex.quote(DATA_SHA + "  " + path + ".bucket-staging")} | sha256sum --check --status; '
            f'mv {shlex.quote(path + ".bucket-staging")} {shlex.quote(path)}; fi; echo STAGED')
    outs = sweep.per_host(p, lambda w: sweep.last_line(sweep.ssh(p, f'set -e; {staged}; {data}', w, timeout=900)))
    if outs != ['STAGED'] * p['hosts']:
      raise RuntimeError(f'stage: {outs}')
    return True

  def prep_log(self, p):
    return f'{sweep.HOST_BASE}/itsft/prep-{p["session"]}.log'

  def start_prep(self, p):
    files = self.files_dir()
    staged = '; '.join(file_command(src.read_bytes(), f'{files}/{name}') for name, src in PREP_FILES)
    unit = f'{TRAIN_UNIT}-itprep-{p["session"][:8]}'
    p.update(prep_unit=unit, prep_started=time.time(), prep_dispatched=False)   # recorded before dispatch: release stops it
    self.state['it_prep'].update(status='RUNNING', session=p['session'], started_at=time.time())
    self.save()
    env = dict(REPO=self.src(), RUNTIME=sweep.RUNTIME, CKPT_PREFIX=IT_PREFIX, FILES=files, WORK=f'{sweep.HOST_BASE}/itsft/work-{p["session"]}',
               TOKENIZER=f'{sweep.RUNTIME}/tokenizer-{sweep.SWEEP["model_revision"]}', HOME=f'/home/{sweep.TPU_USER}', SESSION=p['session'])
    log = shlex.quote(self.prep_log(p))
    # set -e only for staging: systemd_run begins with `systemctl reset-failed`, which fails for a unit that never existed
    command = (f'set -e; {staged}; mkdir -p $(dirname {log}); set +e; '
               f'systemctl is-active --quiet {unit} && echo {unit} && exit 0; '
               # a unit that already finished (the first dispatch's answer was lost) keeps its log and result line
               f'grep -qaE "^PREP_(READY|FAILED)" {log} 2>/dev/null && echo {unit} && exit 0; : > {log}; '
               + sweep.systemd_run(unit, ['bash', f'{files}/prep_it.sh'], env, self.prep_log(p), files))
    out = sweep.last_line(sweep.ssh(p, command, 0, timeout=300))
    if out != unit:
      raise RuntimeError(f'prep unit did not start: {out[:300]}')
    p['prep_dispatched'] = True
    sweep.log(f'{p["session"]} IT preparation started on {p["tpu_name"]} worker 0 ({unit})')

  def prep_status(self, p):
    log, unit = shlex.quote(self.prep_log(p)), p['prep_unit']
    probe = (f'r=$(grep -aE "^PREP_(READY|FAILED)" {log} 2>/dev/null | head -1); if [ -n "$r" ]; then echo "$r"; '
             f'elif systemctl is-active --quiet {unit}; then echo "RUNNING $(grep -ao "PREP_PHASE=[a-z_]*" {log} | tail -1)"; '
             f'else echo "STOPPED $(tail -c 400 {log} 2>/dev/null | tr "\\n" " ")"; fi')
    r = sweep.ssh(p, probe, 0, timeout=120, check=False)
    if r.returncode or not (r.stdout or '').strip():
      return 'UNKNOWN', f'probe failed (ssh rc {r.returncode})'
    return parse_prep_line(sweep.last_line(r))

  def prep_failed(self, p, why, hold=False):
    if p.get('prep_release'):   # this placement's failure is already counted: only finish its release
      self.release(p, p['prep_release'])
      return
    prep = self.state.setdefault('it_prep', dict(status='PENDING', failures=0))
    # every state change comes before anything that can raise (log, save, SSH), so a retry finds prep_release and counts nothing
    prep.update(status='FAILED', failures=prep.get('failures', 0) + 1, error=why[:800], at=time.time())
    if hold or prep['failures'] >= MAX_PREP_FAILURES:
      prep['held'] = why[:400]
    p['prep_release'] = f'IT preparation failed: {why[:200]}'
    self.save()   # the failure (and any hold) is on disk before release() spends time on SSH
    sweep.log(f'{p["session"]} IT preparation failed ({prep["failures"]}/{MAX_PREP_FAILURES}): {why[:400]}')
    self.release(p, p['prep_release'])

  def prepare_it(self, p):
    prep = self.state.setdefault('it_prep', dict(status='PENDING', failures=0))
    if prep.get('held'):
      self.release(p, 'IT preparation held')
      return
    if not p.get('prep_unit') or not p.get('prep_dispatched'):   # never started, or the dispatch's answer was lost: (re)start
      self.start_prep(p)   # idempotent: an active unit of this session is left running
      return
    kind, detail = self.prep_status(p)
    if kind == 'READY':
      ok, why = marker_ok(detail)
      if not ok:
        self.prep_failed(p, f'prep record refused: {why}')
        return
      known = (prep.get('record') or {}).get('round_trip', {}).get('checkpoint_metadata_sha256')
      if known and known != detail['round_trip']['checkpoint_metadata_sha256']:
        self.prep_failed(p, 'the checkpoint metadata changed since it was verified', hold=True)
        return
      self.state['it_prep'] = dict(status='READY', failures=prep.get('failures', 0), session=p['session'], at=time.time(),
                                   record=detail, verified=True)
      p.pop('prep_unit', None)
      p['prep_ok'] = True
      sweep.log(f'{p["session"]} IT checkpoint ready: {IT_ITEMS} (round trip max |diff| {detail["round_trip"]["max_abs_diff"]}, '
                f'tokenizer {detail["tokenizer"]}, differs in {detail.get("tokenizer_differs", [])})')
    elif kind in ('FAILED', 'STOPPED'):
      # HOLD (prep_it.sh): needs a person, e.g. a lock left by a dead conversion, or a changed checkpoint
      self.prep_failed(p, f'{kind}: {detail}', hold=detail.startswith('HOLD'))
    elif time.time() - p['prep_started'] > PREP_DEADLINE:   # also covers UNKNOWN (probe failures) and RUNNING
      self.prep_failed(p, f'no result after {PREP_DEADLINE // 60} min (last: {detail})')

  def release(self, p, why):
    unit = p.pop('prep_unit', None)
    if unit:
      # a preparation left running on a released slice could race the next one at the same bucket path; prep_it.sh's
      # conversion lock is the guard that does not depend on this stop
      try:
        r = sweep.ssh(p, f'sudo -n systemctl stop {unit} 2>/dev/null; s=$(systemctl is-active {unit} 2>/dev/null); '
                      f'case "$s" in inactive|failed) echo STOPPED;; *) echo "NOT_STOPPED $s";; esac',
                      0, timeout=120, check=False)
        if sweep.last_line(r) != 'STOPPED':
          sweep.log(f'{p["session"]} could not confirm that {unit} stopped ({sweep.last_line(r)[:80]!r}); the conversion lock guards the prefix')
      except Exception:  # pylint: disable=broad-except  (a gone slice has nothing left to stop)
        pass
      prep = self.state.get('it_prep') or {}
      if prep.get('status') == 'RUNNING':
        prep['status'] = 'PENDING'
    super().release(p, why)

  def layout(self, acc):
    """Only the validated layout: an out-of-memory fallback to another per-device batch before the run is pinned would resume
    a checkpoint with another microbatch size (and so skip the wrong rows)."""
    lay = next((x for x in sweep.LAYOUTS.get(acc, []) if x['name'] == LAYOUT), None)
    if lay is None or lay['per_device_batch_size'] * lay['devices'] != RECIPE['global_batch_size']:
      raise RuntimeError(f'{acc} has no validated layout {LAYOUT} with {RECIPE["global_batch_size"]} rows per microbatch')
    return lay

  def start_train(self, p, name):
    if p.get('closed'):   # Jobman ended the claim in this tick's observe: launch nothing on it
      return None
    return super().start_train(p, name)

  def drive(self, p):
    if p['phase'] != 'WAIT_PREPARE':
      return super().drive(p)
    if p.get('prep_release'):   # a failure counted before a crash: finish its release first, before any probe can fail again
      self.release(p, p['prep_release'])
      return
    now = time.time()
    if now - p.get('polled_at', 0) < PREP_POLL:
      self.observe(p, 'RUNNING', phase=p['phase'])
      return
    p['polled_at'] = now
    try:
      live = self.slice_ok(p)
      if live is False:
        self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
        return
      self.observe(p, 'RUNNING', phase=p['phase'])
      if p.get('closed') or not live:   # closed: Jobman ended the claim, nothing more runs on this slice
        return
      if not p.get('prep_ok'):   # every placement re-checks the record and the checkpoint metadata (a quick path)
        self.prepare_it(p)
        if not p.get('prep_ok') or p.get('phase') != 'WAIT_PREPARE':
          return
      if self.stage(p):
        self.set_phase(p, 'READY')
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'{p["session"]} WAIT_PREPARE: {type(e).__name__}: {str(e)[-400:]}')
      if now - p.get('phase_at', now) > WAIT_DEADLINE:
        if p.get('prep_ok'):
          self.release(p, f'staging failed for {WAIT_DEADLINE // 60} min: {str(e)[-200:]}')
        else:
          self.prep_failed(p, f'preparation errors for {WAIT_DEADLINE // 60} min: {str(e)[-200:]}')

  def write_status(self, life):
    super().write_status(life)
    try:
      status = json.loads(sweep.STATUS_PATH.read_text())
    except (OSError, ValueError):
      return
    run = self.state['runs'].get(RECIPE['experiment']) or {}
    status['progress'] = dict(completed=run.get('step', 0), total=RECIPE['optimizer_updates'], unit='updates')
    status['it_prep'] = {k: v for k, v in (self.state.get('it_prep') or {}).items()}
    sweep.atomic(sweep.STATUS_PATH, status)


def configure_train():
  tokens = load_index_tokens()
  recipe = load_recipe(tokens=tokens)
  RECIPE.clear()
  RECIPE.update(recipe)
  s60.RECIPE_PATH, s60.RECIPE, s60.NAME, s60.ZONE = RECIPE_PATH, recipe, recipe['experiment'], ZONE
  s60.TARGET_NAME = s60.TARGET_RESOURCE = s60.TARGET_OWNER = None
  sweep.RECIPE = recipe
  sweep.SWEEP = dict(sweep.SWEEP, base_checkpoint=IT_PREFIX)   # start_train: load_parameters_path = IT_PREFIX/0/items
  sweep.RUNS = {recipe['experiment']: dict(lr=recipe['learning_rate'], epochs=recipe['epochs'],
                                           checkpoint_every=recipe['checkpoint_every_updates'],
                                           keep=recipe['keep_resume_checkpoints'], output=OUTPUT, epoch_checkpoints=True)}
  sweep.eval_labels = lambda: []
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = POOL_RUN
  sweep.UNIT = TRAIN_UNIT
  sweep.REGION, sweep.ZONES, sweep.BUCKET = REGION, [ZONE], BUCKET
  sweep.RUN_DIR = RUN_DIR
  sweep.STATE_PATH = RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN_DIR / 'supervisor-status.json'
  return recipe


# ------------------------------------------------------------------------------------------------ headline eval
class Evaluator(ev.Supervisor):
  def src(self):
    return f'{sweep.Supervisor.src(self)}-itsft-eval'


def configure_eval():
  recipe = load_recipe()
  RECIPE.clear()
  RECIPE.update(recipe)
  ev.EXP, ev.TRAIN_RUN, ev.RUN_DIR = EVAL_EXP, recipe['experiment'], EVAL_RUN_DIR
  ev.TRAIN_STATE, ev.LABELS = RUN_DIR / 'supervisor-state.json', (FINAL_LABEL,)
  ev.configure()
  ev.ACCELERATORS = EVAL_ACCELERATORS   # read at call time by eval_60k's usable/probe_slot/claim
  sweep.UNIT = EVAL_UNIT   # ev.configure() names the 60K eval's units
  ev.script_bytes()
  return recipe


def upsert_registry_row(data, entry):
  """Add entry to the control board's experiments, or bring an existing row's compatible_accelerators to entry's (nothing
  else of an existing row changes). Returns 'added', 'accelerators' or None (already up to date)."""
  for row in data['experiments']:
    if row['id'] == entry['id']:
      if list(row.get('compatible_accelerators') or []) == list(entry['compatible_accelerators']):
        return None
      row['compatible_accelerators'] = list(entry['compatible_accelerators'])
      return 'accelerators'
  data['experiments'].append(entry)
  return 'added'


def register(experiment, title, kind, accelerators, shards, note):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  run_dir = EXP_DIR / 'runs' / experiment
  entry = dict(id=experiment, title=title, task_kind=kind, portable_task=str(Path(__file__).resolve()),
               compatible_accelerators=list(accelerators), allowed_regions=[REGION], artifact_buckets={REGION: [BUCKET]},
               assigned_resource_ids=[], checkpoint_id=f'{IT_REPO}@{IT_REVISION}')
  run_dir.mkdir(parents=True, exist_ok=True)
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    change = upsert_registry_row(data, entry)
    if change:
      BoardRegistry.model_validate(data)
      (run_dir / f'control-board.before-{"register" if change == "added" else "accelerators"}.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.itsft-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(experiment)
  db.register_experiment_shards(experiment, list(shards))
  if before is None:
    db.set_experiment_lifecycle(experiment, 'ACTIVE', note=note)
  row = db.experiment_states().get(experiment)
  print(f'Jobman: {experiment} registered ({change or "board row unchanged"}, accelerators {list(accelerators)}); '
        f'lifecycle {row["lifecycle"] if row is not None else None}')


def describe():
  tokens = load_index_tokens()
  recipe = load_recipe(tokens=tokens)
  RECIPE.clear()
  RECIPE.update(recipe)
  state = {}
  try:
    state = json.loads((RUN_DIR / 'supervisor-state.json').read_text())
  except (OSError, ValueError):
    pass
  bounds = {h: packed_bound(tokens, recipe['max_length'], recipe['global_batch_size'], (h,)) for h in BOUND_HOSTS}
  return dict(run=recipe['experiment'], start=IT_ITEMS, data=DATA_URI, rows=DATA_ROWS, lr=recipe['learning_rate'],
              packed_rows=recipe['packed_rows'], updates=recipe['optimizer_updates'], bound_by_hosts=bounds,
              response_tokens=sum(tokens), it_prep=state.get('it_prep'),
              run_state={k: v for k, v in ((state.get('runs') or {}).get(recipe['experiment']) or {}).items()
                         if k in ('status', 'step', 'updates', 'mpu', 'pin', 'loss')},
              dev_manifest=manifest(state), headline=dict(experiment=EVAL_EXP, label=FINAL_LABEL,
                                                          checkpoint=final_checkpoint((state.get('runs') or {}).get(recipe['experiment']))))


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('part', choices=('labels', 'train', 'eval'))
  ap.add_argument('action', nargs='?', choices=('register', 'labels', 'candidates', 'run'))
  args = ap.parse_args()
  if args.part == 'labels':
    print(json.dumps(describe(), indent=1))
    return
  if args.action is None:
    ap.error('train and eval need an action')
  if args.part == 'train':
    recipe = configure_train()
    if args.action == 'register':
      register(EXP, f'Gemma 4 E4B-it short SFT on the 26K OpenR1-Math set ({recipe["optimizer_updates"]} packed updates, LR 1e-5)',
               'training', ACCELERATORS, ['train'],
               f'Plan item it-sft26k: {recipe["experiment"]} from {IT_REPO}@{IT_REVISION[:7]} converted in {REGION}; '
               f'{ZONE} v5p-32; bucket {BUCKET}. Status: {sweep.STATUS_PATH}')
      return
    if args.action == 'labels':
      print(json.dumps(describe(), indent=1))
      return
    controller = Trainer()
    if args.action == 'candidates':
      controller.capacity(dry=True)
      print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
    else:
      controller.save()
      controller.run()
    return
  recipe = configure_eval()
  if args.action == 'register':
    register(EVAL_EXP, 'Gemma 4 E4B-it + 26K SFT: headline math eval (AIME 2026, MATH-500, GSM8K-Platinum)', 'inference',
             ev.ACCELERATORS, ['eval'],
             f'Plan item it-sft26k: {FINAL_LABEL} of {recipe["experiment"]} under protocol {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
    return
  controller = Evaluator()
  if args.action == 'labels':
    print(json.dumps({label: dict(checkpoint=(controller.eval_checkpoint(label) or [None])[0], out=controller.eval_out(label))
                      for label in ev.LABELS}, indent=1))
  elif args.action == 'candidates':
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  else:
    controller.require_active()
    controller.save()
    controller.run()


if __name__ == '__main__':
  main()
