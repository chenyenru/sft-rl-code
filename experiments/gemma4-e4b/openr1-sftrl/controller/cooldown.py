"""LR cooldown branch of the 26K constant-LR SFT run (user 2026-11-29: "Yes, build it").

full-fp32w-const-lr3e-5 trains 6 epochs (1212 updates of 128 rows) at a constant 3e-5 after a 3% warmup. This branch takes its
epoch-6 train state (update 1212 = microbatch 2424 on v5p-64 fsdp32-pdbs2, 2 microbatches per update) and trains one more
epoch, the updates 1213..1414 a 7-epoch run would have trained on (same rows, same order), with only the LR changed: cosine
from 3e-5 to 3e-6 over the last `decay_updates` updates, no warmup. Recipe, batch, AdamW (b2 0.95, wd 0), clipping 1.0,
max_target_length 17,408, fp32 weights, data and layout are the source run's. The decay length and final fraction are set in
one place, the "cooldown" block of sft/recipe-cooldown.json (controller/cooldown/worker/cooldown_schedule.py derives the rest).

Full train state. tunix saves {model_params, optimizer_state} at every checkpoint (tunix/sft/checkpoint_manager.py at the
pinned fork, 02fd222): the optimizer state is nnx.state(optimizer, OptState), i.e. the optimizer step and the optax state of
MultiSteps(chain(clip, adamw)) (mini_step, gradient_step, Adam count/mu/nu, the schedule count, the accumulator, which is zero
at an update boundary). tunix restores only from the run's own checkpoint directory, and restores the optimizer only if the
checkpoint has one. So before the first start, worker 0 of the claimed slice copies the source's checkpoints/2424 into this
run's checkpoints/2424 in the same bucket (cooldown/restore_checkpoint.py: create-once marker, source read-only, FATAL if
the source lacks optimizer_state). The worker copy (cooldown/worker/run_sft.py) then refuses to train unless it restored at
least update 1212 with optimizer counts equal to it, and replaces only the optimizer's LR schedule.

Data order. MaxText's HF pipeline with enable_data_shuffling=False streams the file num_epoch times (IterableDataset.repeat),
each of the 8 hosts takes every 8th row (split_dataset_by_node on a 1-shard stream) and batches 8: microbatch m is rows
[64m, 64m + 64) of the repeated stream whatever num_epoch is. With num_epoch=7 the first 2424 microbatches are the source run's
and the worker's resume skip (2424 microbatches, as on every resume of the source run) leaves microbatches 2424..2827: the
last 318 rows of pass 6, then pass 7 up to row 25,537. That is what a 7-epoch run trains at updates 1213..1414.

Phases, one process (systemd user unit gemma4-e4b-sft26k-cooldown.service):
  TRAIN (supervise_60k.py's controller, itself the sweep supervisor): waits until the source run is DONE at update 1212 in the
    26K sweep's state (read only), then claims one unowned us-east5-a v5p-64 (or one owned by this experiment; never a named
    slice, never another type), sets up its own clone of the pinned commit, stages the recipe, worker, schedule, batch checks,
    restore script and the 26K data (bucket, SHA-256 checked), restores, trains. Checkpoints every 20 updates, keep 2.
  EVAL (eval_60k.py's controller): the final checkpoint (update 1414) under protocol e4b-openr1-math-benchmarks-v1 from the pin
    (git show c2eeacf; SHA-256 062355133fcc: AIME 2026 n=16, MATH-500 n=4, GSM8K-Platinum n=1), output prefix
    <prefix>/eval/062355133fcc/<label> next to the source run's epoch evals, one us-east5-a v5p-32/16, one engine per chip.
    Known deviation, shared with the 60K eval and the decoding diagnostic (same eval_60k launcher): the pinned protocol text
    says one engine per host on chip 0, which is how the 26K sweep ran the source run's epoch evals. With 4 engines per host
    the chunk -> engine assignment differs, and each engine seeds once and samples its chunks in turn, so samples differ from
    a one-engine-per-host run; accuracies compare within their sampling error, not sample for sample.
  runs/<experiment>/checkpoints.json is rewritten on every state save for the screening-eval controller.

  cooldown.py labels       read-only: run, schedule, restore paths, source gate, eval label, checkpoint and output prefix
  cooldown.py register     Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  cooldown.py candidates   dry run of the current phase's capacity step (probes READY slots over SSH; claims nothing)
  cooldown.py run          the controller loop
"""
import argparse
import base64
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'cooldown' / 'worker'))
import cooldown_schedule as cs  # noqa: E402
import supervise_60k as s60  # noqa: E402  (imports ../supervisor.py as s60.sweep)
import eval_60k as ev  # noqa: E402

sweep = s60.sweep
EXP_DIR = sweep.HERE
REL = EXP_DIR.relative_to(sweep.REPO).as_posix()
RECIPE_PATH = EXP_DIR / 'sft' / 'recipe-cooldown.json'
WORKER_DIR = HERE / 'cooldown' / 'worker'
RESTORE_SCRIPT = HERE / 'cooldown' / 'restore_checkpoint.py'
BATCH_CHECKS = EXP_DIR / 'sft' / 'worker' / 'batch_checks.py'
EXP = json.loads(RECIPE_PATH.read_text())['experiment']
RUN_DIR = EXP_DIR / 'runs' / EXP
PIN = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'
PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'
REGION, ZONE, BUCKET = 'us-east5', 'us-east5-a', 'rebecca_east5'
ACCELERATOR, LAYOUT = 'v5p-64', 'fsdp32-pdbs2'          # the source run's pin (resume data order and microbatching)
EVAL_ACCELERATORS = ('v5p-32', 'v5p-16')                # eval_60k's types
OUTPUT = 'sft-full'                                     # the source run's output directory under the sweep prefix
SOURCE_OVERRIDES = {'weight_dtype': 'float32', 'learning_rate_final_fraction': 1.0}   # sweep.json "constant_lr"
POOL_RUN = 'E4B-SFT26K-COOLDOWN'   # not a pool run; a unique name keeps write_intent() off the other runs' files
TRAIN_UNIT, EVAL_UNIT = 'e4bcool', 'e4bcooleval'
MAX_RESTORE_FAILURES = 3           # copy attempts that stopped without the verified marker
MAX_RESTORE_INTERRUPTIONS = 6      # copies cut short by a lost or released slice (spot churn) before the run is held
MAX_CHECK_FAILURES = 15            # consecutive marker checks (one per tick) that could not answer
MAX_FINISH_CHECKS = 3              # polls that find the final checkpoint uncommitted after a clean exit
MAX_STAGE_TRIES = 5                # staging attempts (one per tick) on one slice before it is released
MAX_STAGE_FAILURES = 15            # staging failures in a row, any slice and any path, before the run is held
MAX_PRELAUNCH_FAILURES = 10        # pre-launch staging failures in a row (not reset by an initial staging success)
MAX_LAUNCH_TRIES = 3               # refused training launches on one slice before it is released
MAX_LAUNCH_FAILURES = 6            # refused training launches in a row, any slice, before the run is held
MAX_UNPRODUCTIVE_PLACEMENTS = 3    # backstop: slices in a row released for our own reasons with no progress -> hold
FINISH_GRACE = 20 * 60             # other workers' time to exit after one exited 0 at the last update
PHASE_DEADLINE = 3 * 3600          # CLONE / SETUP / WAIT_PREPARE / READY longer than this releases the slice
ORPHAN_DEADLINE = 2 * 3600         # a released slice whose trainer is not confirmed stopped this long holds the run
DEAD_NODE_STATES = ('PREEMPTED', 'TERMINATED', 'STOPPED')   # TPU VM states with no running processes (STOPPING/DELETING may)
HEARTBEAT_FRESH = 120              # tracked.py rewrites its heartbeat every 20 s while the worker process lives


# ------------------------------------------------------------------------------------------------ pure helpers
class Context:
  """Everything derived from the recipe and the sweep settings; no state, no network."""

  def __init__(self, recipe, recipe_bytes=None, code=None):
    self.recipe = recipe
    # The code the hosts run, read once (every host of every launch of this process gets these bytes, like the recipe).
    self.code = code if code is not None else {name: path.read_bytes() for name, path in CODE_FILES}
    # The exact bytes the plan was made from: the hosts get these, never a later read of the file (an edit while the
    # controller runs would otherwise put another LR under this run's name).
    self.recipe_bytes = recipe_bytes if recipe_bytes is not None else (json.dumps(recipe, indent=1) + '\n').encode()
    if json.loads(self.recipe_bytes) != recipe:
      raise ValueError('recipe bytes and recipe differ')
    self.plan = cs.plan(recipe)
    c = recipe['cooldown']
    self.source_run, self.source_experiment = c['source_run'], c['source_experiment']
    self.name = cs.run_name(self.source_run, self.plan)
    self.label = self.name
    lay = next(x for x in sweep.LAYOUTS[ACCELERATOR] if x['name'] == LAYOUT)
    self.layout = lay
    self.mpu = recipe['global_batch_size'] // int(lay['per_device_batch_size'] * lay['devices'])
    self.prefix = sweep.SWEEP['prefix']
    self.restore_step = self.plan['start_update'] * self.mpu
    self.restore_source = f'{self.prefix}/{OUTPUT}/{self.source_run}/checkpoints/{self.restore_step}'
    self.dest_root = f'{self.prefix}/{OUTPUT}/{self.name}'
    self.source_state = EXP_DIR / 'runs' / self.source_experiment / 'supervisor-state.json'

  def run_spec(self):
    full = sweep.SWEEP['full']   # the source run's checkpoint cadence (supervisor.run_specs "constant_lr")
    return dict(lr=self.plan['peak'], epochs=self.plan['epochs'], checkpoint_every=full['checkpoint_every_updates'],
                keep=full['keep_checkpoints'], output=OUTPUT, epoch_checkpoints=False,
                maxtext_overrides=dict(SOURCE_OVERRIDES),
                pin=dict(accelerator=ACCELERATOR, layout=LAYOUT, hosts=self.layout['processes'], preset='the source run\'s pin'))

  def launch_config(self):
    """What the launch takes from the shared sweep settings (sft/sweep.json): the full layout, output and base paths,
    model revision, checkpoint cadence, and the restore source."""
    return dict(layout=self.layout, prefix=self.prefix, output=OUTPUT, base_checkpoint=sweep.SWEEP['base_checkpoint'],
                model_revision=sweep.SWEEP['model_revision'], run_spec=self.run_spec(), restore_source=self.restore_source,
                dest_root=self.dest_root, train_jsonl=self.recipe['train_jsonl'])

  def run_sha256(self):
    """The run's identity: the recipe, the training code (worker, schedule, batch checks) the hosts get, and the launch
    config resolved from the shared sweep settings."""
    h = hashlib.sha256(self.recipe_bytes)
    for name in TRAINING_CODE:
      h.update(b'\0' + name.encode() + b'\0' + self.code[name])
    h.update(b'\0launch\0' + json.dumps(self.launch_config(), sort_keys=True, default=str).encode())
    return h.hexdigest()

  def plan_record(self):
    """Saved in the state at the first start; a later start with another recipe or other training code is refused (and
    the restore marker in the bucket carries the same digest)."""
    return dict(name=self.name, run_sha256=self.run_sha256(),
                **{k: self.plan[k] for k in ('start_update', 'total_updates', 'decay_updates', 'final_fraction')})


def load_context(path=RECIPE_PATH):
  raw = Path(path).read_bytes()
  return Context(json.loads(raw), raw)


CODE_FILES = (('run_sft.py', WORKER_DIR / 'run_sft.py'), ('cooldown_schedule.py', WORKER_DIR / 'cooldown_schedule.py'),
              ('batch_checks.py', BATCH_CHECKS), ('restore_checkpoint.py', RESTORE_SCRIPT))
TRAINING_CODE = ('run_sft.py', 'cooldown_schedule.py', 'batch_checks.py')   # what defines the training (in run_sha256)


def checkpoint_uri(ctx, update, mpu):
  return f'{ctx.prefix}/{OUTPUT}/{ctx.name}/checkpoints/{update * mpu}/model_params'


def checkpoint_for(ctx, label, train_state):
  """(final checkpoint model_params URI, compare=False) once the branch is DONE at its last update, else None."""
  if label != ctx.label:
    return None
  run = (train_state.get('runs') or {}).get(ctx.name)
  total = ctx.plan['total_updates']
  if not run or run.get('status') != 'DONE' or run.get('updates') != total or (run.get('step') or 0) < total or not run.get('mpu'):
    return None
  return checkpoint_uri(ctx, total, run['mpu']), False


def checkpoint_manifest(ctx, train_state, now=None):
  """runs/<experiment>/checkpoints.json for the screening-eval controller: the final checkpoint's label, path and "saved" by
  checkpoint_for's rule (the run DONE at its last update), the same rule this controller's eval waits for."""
  run = (train_state.get('runs') or {}).get(ctx.name) or {}
  total = ctx.plan['total_updates']
  return dict(experiment=EXP, updated_at=time.time() if now is None else now, labels={ctx.label: dict(
      run=ctx.name, update=total, checkpoint=checkpoint_uri(ctx, total, run.get('mpu') or ctx.mpu),
      saved=checkpoint_for(ctx, ctx.label, train_state) is not None)})


def data_uri(source_state):
  """The 26K training file the source run read: supervisor.Supervisor.data_prefix for the source state's data_commit."""
  d = sweep.SWEEP['data']
  return (f'{sweep.SWEEP["prefix"]}/data/{source_state["data_commit"][:12]}-t{d["traces_per_problem"]}-h{d["heldout"]}'
          f'-rl{d["rl_fraction"]}-s{d["split_seed"]}/sft/train.jsonl')


_PINNED_SWEEP = []


def pinned_sweep():
  """sft/sweep.json at the pinned commit (the source run's launch settings), read once."""
  if not _PINNED_SWEEP:
    _PINNED_SWEEP.append(json.loads(subprocess.check_output(['git', 'show', f'{PIN}:{REL}/sft/sweep.json'], cwd=sweep.REPO)))
  return _PINNED_SWEEP[0]


def pinned_layout():
  """The v5p-64 fsdp32-pdbs2 layout at the pinned commit (the source run's mesh)."""
  return next(x for x in pinned_sweep()['layouts'][ACCELERATOR] if x['name'] == LAYOUT)


SWEEP_LAUNCH_KEYS = ('model_revision', 'base_checkpoint', 'prefix', 'bucket', 'full', 'data')   # what the launch takes from it
# recipe-cooldown.json keys that are this branch's own; every other key must equal sft/recipe.json at the pin (the source's)
RECIPE_OWN_KEYS = frozenset({'experiment', 'status', 'train_jsonl', 'train_jsonl_sha256', 'training_rows', 'epochs',
                             'max_epochs', 'optimizer_updates', 'lr_schedule', 'checkpoints', 'open', 'cooldown'})
_PINNED_RECIPE = []


def pinned_recipe():
  """sft/recipe.json at the pinned commit: the recipe the source run trained with, read once."""
  if not _PINNED_RECIPE:
    _PINNED_RECIPE.append(json.loads(subprocess.check_output(['git', 'show', f'{PIN}:{REL}/sft/recipe.json'], cwd=sweep.REPO)))
  return _PINNED_RECIPE[0]


def recipe_shared(recipe):
  return {k: v for k, v in recipe.items() if k not in RECIPE_OWN_KEYS}


def source_gate(ctx, state=None):
  """(open, note): open once the source run is DONE at start_update with the identity this branch assumes. Reads the 26K
  sweep's supervisor-state.json (written atomically by its own unit) and never writes it."""
  if state is None:
    try:
      state = json.loads(ctx.source_state.read_text())
    except (OSError, ValueError) as e:
      return False, f'waiting: source state unreadable ({type(e).__name__})'
  run = (state.get('runs') or {}).get(ctx.source_run)
  if not run:
    return False, f'REFUSED: {ctx.source_run} is not in the source state'
  p = ctx.plan
  stats = (state.get('prepare') or {}).get('stats') or {}
  want = dict(commit=PIN, lr=p['peak'], epochs=p['source_epochs'], output=OUTPUT, maxtext_overrides=SOURCE_OVERRIDES,
              mpu=ctx.mpu, updates=p['start_update'], accelerator=ACCELERATOR, layout=LAYOUT, hosts=ctx.layout['processes'],
              rows=ctx.recipe['training_rows'], sha=ctx.recipe['train_jsonl_sha256'], data=ctx.recipe['train_jsonl'],
              saved=True, mesh=pinned_layout(), sweep={k: pinned_sweep().get(k) for k in SWEEP_LAUNCH_KEYS},
              recipe=recipe_shared(pinned_recipe()))
  pin = run.get('pin') or {}
  got = dict(commit=state.get('commit'), lr=run.get('lr'), epochs=run.get('epochs'), output=run.get('output'),
             maxtext_overrides=run.get('maxtext_overrides'), mpu=run.get('mpu'), updates=run.get('updates'),
             accelerator=pin.get('accelerator'), layout=pin.get('layout'), hosts=pin.get('hosts'),
             rows=(stats.get('sft') or {}).get('rows'), sha=(stats.get('sha256') or {}).get('sft_train_jsonl'),
             data=data_uri(state) if state.get('data_commit') else None,
             saved=str(p['start_update']) in str(run.get('save_steps') or '').split(','),
             mesh=ctx.layout,   # the layout this branch would launch with, field for field (not only its name)
             sweep={k: sweep.SWEEP.get(k) for k in SWEEP_LAUNCH_KEYS},   # tokenizer revision, base checkpoint, paths
             recipe=recipe_shared(ctx.recipe))   # clipping, Adam, precision, MaxText args, ...: the source's
  differ = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
  if differ:
    return False, f'REFUSED: {ctx.source_run} differs from what the branch assumes: {differ}'
  if run.get('status') != 'DONE' or (run.get('step') or 0) < p['start_update']:
    return False, f'waiting for {ctx.source_run} DONE at update {p["start_update"]} (now {run.get("status")} at {run.get("step")})'
  return True, f'{ctx.source_run} DONE at update {run.get("step")}'


def guarded_claim(controller, rid, tpu_name, do_claim):
  """supervisor.claim commits the Jobman claim before it saves the placement and its token. Record the attempt first and
  keep the record unless the claim certainly failed (Jobman refused) or certainly succeeded (placement saved); a leftover
  record becomes a stranded_claims entry for a human, since nothing here can release a claim without its token."""
  controller.state['claiming'] = dict(rid=rid, tpu_name=tpu_name, at=time.time())
  controller.save()
  try:
    result = do_claim()
  except RuntimeError as e:
    # 'jobman claim failed' is any nonzero exit of jobman_ops.py: a refusal, or a child killed after Jobman committed the
    # claim. Jobman's own list of active claims tells them apart.
    try:
      ours = any(c['resource_id'] == rid and c['experiment_id'] == sweep.EXPERIMENT_ID for c in sweep.jobman('active_claims'))
    except Exception:  # pylint: disable=broad-except  (cannot tell: keep the record)
      ours = True
    if str(e).startswith('jobman claim failed') and not ours:
      controller.state.pop('claiming', None)
    else:
      note_stranded_claim(controller.state)
    controller.save()
    raise
  except BaseException:
    note_stranded_claim(controller.state)
    controller.save()
    raise
  controller.state.pop('claiming', None)
  controller.save()
  return result


def note_stranded_claim(state):
  """Move a leftover 'claiming' record to 'stranded_claims' unless a placement for that slot was saved after it."""
  claiming = state.pop('claiming', None)
  if claiming and not any(p['resource_id'] == claiming['rid'] and p.get('claimed_at', 0) >= claiming['at']
                          for p in state.get('placements', {}).values()):
    state.setdefault('stranded_claims', []).append(dict(claiming, found_at=time.time()))
    sweep.log(f'WARNING: a Jobman claim of {claiming["rid"]} ({claiming["tpu_name"]}) may be stranded (the controller stopped '
              'between Jobman\'s commit and saving the placement); release it in Jobman')


LOCK = None


def acquire_lock(path):
  """One controller process per run directory: two would claim two slices and write the same checkpoint directory."""
  global LOCK
  path.parent.mkdir(parents=True, exist_ok=True)
  handle = path.open('a')
  try:
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    handle.close()
    sweep.log(f'another cooldown controller holds {path}; not starting a second one')
    raise SystemExit(2) from None
  LOCK = handle
  return handle


def active_reservations(central):
  """Central reservations whose experiment owns slots: only ACTIVE experiments do (user 2026-11-28; an owner with no
  lifecycle row reads as ACTIVE, as on the board). A reservation left by a COMPLETED, ABANDONED or PAUSED experiment is
  stale; it is kept, not deleted, but not treated as ownership."""
  owners = sorted({v for v in central.values() if v and v != sweep.EXPERIMENT_ID})
  lifecycles = sweep.jobman('lifecycles', experiments=owners) if owners else {}
  return {k: v for k, v in central.items() if v == sweep.EXPERIMENT_ID or lifecycles.get(v) in (None, 'ACTIVE')}


def recheck_reservation(ident):
  """Right before a claim: refuse if the slot's central reservation now belongs to another ACTIVE experiment (its owner can
  have become ACTIVE since the probe filtered it). Raised like a Jobman refusal, so capacity() skips the slot."""
  holder = active_reservations(sweep.jobman('central_reservations')).get(ident.get('tpu_name'))
  if holder and holder != sweep.EXPERIMENT_ID:
    raise RuntimeError(f'jobman claim failed: central reservation of {ident.get("tpu_name")} belongs to ACTIVE {holder}')


def pinned_protocol():
  raw = subprocess.check_output(['git', 'show', f'{PIN}:{REL}/eval/protocol.json'], cwd=sweep.REPO)
  return raw, hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------------------------------------ training phase
def configure_train(ctx):
  if s60.PIN != PIN or ev.PIN != PIN:
    raise ValueError('supervise_60k / eval_60k pins differ from this controller\'s')
  for uri in (ctx.prefix, sweep.SWEEP['base_checkpoint'], ctx.recipe['train_jsonl'], ctx.restore_source, ctx.dest_root):
    if not uri.startswith(f'gs://{BUCKET}/'):
      raise ValueError(f'{uri} is outside gs://{BUCKET} (training uses its region\'s bucket)')
  s60.RECIPE_PATH, s60.RECIPE, s60.NAME = RECIPE_PATH, ctx.recipe, ctx.name   # supervise_60k's prepare stub and clone name
  s60.ZONE = ZONE
  s60.TARGET_NAME = s60.TARGET_RESOURCE = s60.TARGET_OWNER = None   # no named-slice path
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = POOL_RUN
  sweep.UNIT = TRAIN_UNIT
  sweep.RECIPE = ctx.recipe
  sweep.RUN_DIR = RUN_DIR
  sweep.STATE_PATH = RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN_DIR / 'supervisor-status.json'
  sweep.REGION, sweep.ZONES, sweep.BUCKET = REGION, [ZONE], BUCKET
  sweep.RUNTIME = f'{sweep.HOST_BASE}/runtime/{EXP}-train'   # its own venv: MaxText's editable install points at this clone
  sweep.RUNS = {ctx.name: ctx.run_spec()}
  sweep.eval_labels = lambda: []
  sweep.EVAL_ACCELERATORS = None


class Trainer(s60.Supervisor):

  def __init__(self, ctx):
    self.ctx, self._outs = ctx, []
    super().__init__()
    stale = sorted(set(self.state['runs']) - set(sweep.RUNS))
    if stale:
      raise ValueError(f'state has runs of other settings {stale}; move {sweep.STATE_PATH} aside first')
    if self.state.setdefault('plan', ctx.plan_record()) != ctx.plan_record():
      raise ValueError(f'state was made with other cooldown settings {self.state["plan"]}, not {ctx.plan_record()}. Another '
                       'recipe is another run: give it its own run name and output directory instead of reusing this state '
                       '(the restore marker in the bucket carries the recipe digest and refuses it).')
    self.state.setdefault('restore', dict(status='PENDING', failures=0))
    self.state.setdefault('source', None)
    self.state.setdefault('orphans', [])
    self.code = ctx.code
    run = self.state['runs'][ctx.name]
    # A hold recorded just before a crash (hold_pending), or a restore that ended FATAL/FAILED, is a hold after a restart too.
    r = self.state['restore']
    pending = self.state.pop('hold_pending', None) or (
        f'restore {r["status"]} after {r.get("failures", 0)} failures: {r.get("error")}'
        if r['status'] in ('FATAL', 'FAILED') or r.get('failures', 0) >= MAX_RESTORE_FAILURES else None)
    if pending and run['status'] != 'HELD':
      run.update(status='HELD', session=None, held=dict(at=time.time(), why=pending))
    # A claim Jobman committed before this controller saved its placement (a crash inside supervisor.claim) has no token
    # here to observe or release, and capacity() skips its slot as claimed. Only a human can release it in Jobman; the
    # branch goes on with other slots, and the status shows the slot until someone clears 'stranded_claims'.
    note_stranded_claim(self.state)
    if run['status'] == 'HELD':   # a hold saved just before a crash: the base observe/release must not set it PENDING again
      for p in self.live():
        p['run'] = None

  # ---------------------------------------------------------------- placement: us-east5-a v5p-64 only, after the source
  def usable(self):
    return [ACCELERATOR]

  def gate(self):
    """The source gate matters until its train state is copied and verified; after that the branch needs nothing from it."""
    if self.state['restore']['status'] == 'READY':
      ok, note = True, 'source train state restored into this run'
    else:
      ok, note = source_gate(self.ctx)
    self.state['source'] = dict(open=ok, note=note, at=time.time())
    return ok, note

  def held(self):
    return self.state['runs'][self.ctx.name]['status'] == 'HELD'

  def restore_exhausted(self):
    r = self.state['restore']
    return r['status'] == 'FATAL' or r.get('failures', 0) >= MAX_RESTORE_FAILURES

  def wants_slot(self):
    """No new slice while a released one may still run this branch's trainer (orphans: stop not confirmed)."""
    return not self.held() and not self.restore_exhausted() and not self.state['orphans'] and super().wants_slot()

  def capacity(self, dry=False):
    ok, note = self.gate()
    if not ok:
      self.pool_note = note
      return
    return super().capacity(dry=dry)

  def probe_slot(self, rid, acc, central, allowed):
    if acc != ACCELERATOR:
      return f'refused: {acc}; this branch trains only on {ACCELERATOR} ({LAYOUT}, the source run\'s layout)'
    try:
      central = active_reservations(central)
    except Exception as e:  # pylint: disable=broad-except  (cannot tell: keep every reservation)
      sweep.log(f'lifecycles of reservation owners unavailable: {str(e)[-200:]}')
    result = sweep.Supervisor.probe_slot(self, rid, acc, central, {EXP})
    if not isinstance(result, str) and result[0].get('zone') != ZONE:
      return f'refused: {result[0].get("zone")} is outside {ZONE}'
    return result

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if acc != ACCELERATOR or ident.get('zone') != ZONE:
      raise ValueError(f'refusing {acc} in {ident.get("zone")}: this branch trains only on {ACCELERATOR} in {ZONE}')
    ok, note = self.gate()
    if not ok:
      raise ValueError(f'refusing to claim: {note}')
    recheck_reservation(ident)
    result = guarded_claim(self, rid, ident.get('tpu_name'), lambda: sweep.Supervisor.claim(self, rid, ident, node_id, acc, []))
    run = self.state['runs'][self.ctx.name]
    for q in self.state['placements'].values():   # the progress mark count_unproductive compares against
      if q['resource_id'] == rid and not q.get('closed'):
        q.setdefault('progress_mark', dict(step=run.get('step') or 0, restore=self.state['restore']['status']))
    return result

  # ---------------------------------------------------------------- staging and the restore copy (WAIT_PREPARE)
  def remote_sft(self):
    return f'{self.src()}/{REL}/sft'

  def inputs(self):
    remote = self.remote_sft()
    return ((self.ctx.recipe_bytes, f'{remote}/recipe.json'),) + tuple(
        (contents, f'{remote}/worker/{name}') for name, contents in self.code.items())

  def data_command(self):
    dest, uri, digest = self.data_path(), self.ctx.recipe['train_jsonl'], self.ctx.recipe['train_jsonl_sha256']
    staging = dest + '.bucket-staging'
    check = lambda path: f'echo {shlex.quote(digest + "  " + path)} | sha256sum --check --status'
    return (f'set -e; mkdir -p {shlex.quote(str(Path(dest).parent))}; if ! {check(dest)}; then '
            f'gcloud storage cp {shlex.quote(uri)} {shlex.quote(staging)}; {check(staging)}; '
            f'mv {shlex.quote(staging)} {shlex.quote(dest)}; fi; {check(dest)} && echo STAGED')

  def stage_file(self, p, worker, contents, destination):
    """supervise_60k.configure_worker for bytes in memory: SHA-256 checked, written through a staging file, a no-op when
    the destination already holds them."""
    if len(contents) > 32_768:
      raise ValueError(f'unexpectedly large staged file: {destination}')
    digest = hashlib.sha256(contents).hexdigest()
    payload = base64.b64encode(contents).decode()
    path, temporary = shlex.quote(destination), shlex.quote(destination + '.staging')
    verify = f'echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status'
    verify_tmp = f'echo {shlex.quote(digest + "  " + destination + ".staging")} | sha256sum --check --status'
    sweep.ssh(p, f'set -e; if ! {verify}; then echo {payload} | base64 -d > {temporary}; {verify_tmp}; mv {temporary} {path}; fi',
              worker)

  def stage_inputs(self, p):
    files = self.inputs()

    def stage_host(worker):
      for contents, destination in files:
        self.stage_file(p, worker, contents, destination)
      out = sweep.last_line(sweep.ssh(p, self.data_command(), worker, timeout=900))
      if out != 'STAGED':
        raise RuntimeError(f'worker {worker} data staging: {out[:200]}')
    sweep.per_host(p, stage_host)

  def extra_env(self):
    """supervisor.start_train adds this to the worker env after its own SFT_SAVE_STEPS (empty for this run spec): the final
    update is saved by policy at the update itself and kept (CustomSteps), not only by tunix's forced save in close(),
    which runs after the training-end hooks."""
    return dict(SFT_SAVE_STEPS=str(self.ctx.plan['total_updates']))

  def clone(self, p):
    """The CLONE phase (supervisor.clone): a failing clone is counted like a staging failure (released after MAX_STAGE_TRIES
    on the slice, held after MAX_STAGE_FAILURES in a row) instead of retrying every tick until the placement deadline."""
    try:
      super().clone(p)
    except (RuntimeError, subprocess.SubprocessError, OSError) as e:   # SubprocessError: ssh-add / agent, timeouts
      self.stage_failed(p, f'clone: {type(e).__name__}: {str(e)[-300:]}')

  def ensure_src(self, p):
    """The base re-clones the pinned commit when a host's clone looks incomplete, which would put back the pinned worker
    (constant LR, no restore guard). Every clone check is therefore followed by staging (SHA-256 checked; a no-op when the
    files are in place). supervisor.start_train calls this just before it dispatches the training units."""
    try:
      super().ensure_src(p)   # the clone check itself can fail too (git, ssh-add): counted the same way
      self.stage_inputs(p)
    except (RuntimeError, subprocess.SubprocessError, ValueError, OSError) as e:
      self.stage_failed(p, f'{type(e).__name__}: {str(e)[-300:]}', prelaunch=True)
      raise RuntimeError('staging before the launch failed; not launching') from e
    self.staged_ok()
    self.state['prelaunch_failures_in_a_row'] = 0

  def stage(self, p):
    """supervise_60k.drive calls this every tick while p waits in WAIT_PREPARE; True moves p to READY."""
    if p.get('closed'):
      return False   # observe() closed it this tick (Jobman ended the claim)
    if self.held():
      self.release(p, 'run held')
      return False
    ok, note = self.gate()
    if not ok:
      self.release(p, note)
      return False
    if not p.get('staged'):
      try:
        self.stage_inputs(p)
      except (RuntimeError, subprocess.TimeoutExpired, ValueError, OSError) as e:
        return self.stage_failed(p, f'{type(e).__name__}: {str(e)[-300:]}')
      p['staged'] = time.time()
      self.staged_ok()
      self.save()
    return self.restore_step(p)

  def staged_ok(self):
    self.state['stage_failures_in_a_row'] = 0

  def stage_failed(self, p, why, prelaunch=False):
    """Staging (code, recipe, data copy from the bucket) failed, before restore or right before a launch. MAX_STAGE_TRIES on
    one slice release it; MAX_STAGE_FAILURES in a row over every slice and path, with no success between (lost slices
    included), hold the run (e.g. a permanent 403 on the data file)."""
    p['stage_failures'] = p.get('stage_failures', 0) + 1
    self.state['stage_failures_in_a_row'] = self.state.get('stage_failures_in_a_row', 0) + 1
    if prelaunch:
      self.state['prelaunch_failures_in_a_row'] = self.state.get('prelaunch_failures_in_a_row', 0) + 1
    sweep.log(f'{p["session"]} staging failed ({p["stage_failures"]}/{MAX_STAGE_TRIES} on this slice, '
              f'{self.state["stage_failures_in_a_row"]}/{MAX_STAGE_FAILURES} in a row'
              + (f', {self.state["prelaunch_failures_in_a_row"]}/{MAX_PRELAUNCH_FAILURES} before launches' if prelaunch else '')
              + f'): {why}')
    if (self.state['stage_failures_in_a_row'] >= MAX_STAGE_FAILURES
        or self.state.get('prelaunch_failures_in_a_row', 0) >= MAX_PRELAUNCH_FAILURES):
      self.hold(f'staging failed {self.state["stage_failures_in_a_row"]} times in a row: {why}')
    elif p['stage_failures'] >= MAX_STAGE_TRIES:
      self.release(p, f'staging failed {p["stage_failures"]} times: {why[:200]}')
    else:
      self.save()
    return False

  def ask(self, p, command, timeout, worker=0):
    """One line from a worker (0 by default), or '' when SSH fails or times out (callers count that as unanswered)."""
    try:
      return sweep.last_line(sweep.ssh(p, command, worker, timeout=timeout, check=False))
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
      sweep.log(f'{p["session"]} worker {worker}: {type(e).__name__}: {str(e)[-200:]}')
      return ''

  def hold_restore(self, why):
    r = self.state['restore']
    self.hold(why)
    r.update(status='FAILED', error=why[:800], at=time.time())
    self.save()
    return False

  def check_failed(self, p, why):
    """A restore check that could not answer (SSH failure or timeout, listing error): bounded, then the run is held."""
    r = self.state['restore']
    r['check_failures'] = r.get('check_failures', 0) + 1
    sweep.log(f'{p["session"]} restore {why} ({r["check_failures"]}/{MAX_CHECK_FAILURES})')
    if r['check_failures'] >= MAX_CHECK_FAILURES:
      r.update(status='FAILED', error=why[:800], at=time.time())
      self.hold(f'restore checks failed {r["check_failures"]} times in a row: {why[:400]}')
    else:
      self.save()
    return False

  def restore_args(self):
    """[script, --tag, recipe digest, source, dest root, step]: the marker must carry this recipe's digest."""
    return [f'{self.remote_sft()}/worker/restore_checkpoint.py', '--tag', self.ctx.run_sha256(),
            self.ctx.restore_source, self.ctx.dest_root, str(self.ctx.restore_step)]

  def restore_check_command(self):
    script, tag_flag, tag, *rest = self.restore_args()
    return f'python3 {shlex.join([script, tag_flag, tag, "--check", *rest])}'

  def restore_work(self):
    return f'{sweep.HOST_BASE}/cooldown-restore'

  def run_dir_on_host(self):
    return f'{sweep.HOST_BASE}/run/{self.ctx.name}'   # supervisor.start_train's rundir

  def restore_unit(self):
    return f'{sweep.UNIT}-restore'

  def restore_step(self, p):
    """Make the source checkpoint present in this run's checkpoint directory, verified (create-once marker). Returns True
    once the marker exists; starts or watches the copy on worker 0 otherwise."""
    r = self.state['restore']
    if r['status'] == 'READY':
      return True
    script, *args = self.restore_args()
    line = self.ask(p, self.restore_check_command(), timeout=180)
    if line == 'RESTORE_READY':
      r.update(status='READY', at=time.time(), session=p['session'], check_failures=0, unit_session=None)
      sweep.log(f'restore READY: {self.ctx.restore_source} -> {self.ctx.dest_root}/checkpoints/{self.ctx.restore_step}')
      self.save()
      return True
    if line.startswith('RESTORE_FATAL'):
      r.update(status='FATAL', error=line[:800], at=time.time())
      self.hold(f'restore check: {line[:600]}')
      return False
    if line != 'RESTORE_MISSING':
      return self.check_failed(p, f'marker check: {line[:300] or "no answer"}')
    if r['status'] == 'RUNNING' and r.get('session') != p['session']:
      # the copy's slice was lost or released before it finished: bounded too, or spot churn could recopy forever
      r['interrupted'] = r.get('interrupted', 0) + 1
      r.setdefault('history', []).append(dict(at=time.time(), session=r.get('session'), attempt=r.get('attempt'),
                                              why='slice lost or released during the copy'))
      if r['interrupted'] >= MAX_RESTORE_INTERRUPTIONS:
        return self.hold_restore(f'restore interrupted {r["interrupted"]} times by lost or released slices')
    if r['status'] == 'RUNNING' and r.get('session') == p['session']:
      # `systemctl is-active` is nonzero for a bus error too; only a state read as inactive/failed means stopped
      probe = (f'st=$(systemctl show -p ActiveState --value {self.restore_unit()} 2>/dev/null) || {{ echo UNKNOWN; exit 0; }}; '
               'case "$st" in active|activating|deactivating|reloading|refreshing) echo ACTIVE;; '
               f'inactive|failed) echo "STOPPED $(grep -h "^RESTORE_" {shlex.quote(r["log"])} 2>/dev/null | tail -1)";; '
               '*) echo "UNKNOWN $st";; esac')
      out = self.ask(p, probe, timeout=120)
      if out == 'ACTIVE':
        r['check_failures'] = 0
        return False
      if not out.startswith('STOPPED'):
        return self.check_failed(p, f'unit probe: {out[:300] or "no answer"}')
      r['unit_session'] = None   # seen stopped
      last = out[len('STOPPED'):].strip()
      if last.startswith('RESTORE_READY'):
        return False   # finished between the marker check and this probe: the next check sees the marker
      if last.startswith('RESTORE_FATAL'):
        r.update(status='FATAL', error=last[:800], at=time.time())
        self.hold(f'restore: {last[:600]}')
        return False
      r['failures'] = r.get('failures', 0) + 1
      r.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=r.get('attempt'), why=last[:600]))
      sweep.log(f'{p["session"]} restore attempt {r.get("attempt")} stopped ({r["failures"]}/{MAX_RESTORE_FAILURES}): {last[:300]}')
      if r['failures'] >= MAX_RESTORE_FAILURES:
        r['status'] = 'FAILED'
        self.hold(f'restore failed {r["failures"]} times: {last[:400]}')
        return False
    r['check_failures'] = 0
    attempt = uuid.uuid4().hex[:8]
    work = self.restore_work()
    log = f'{work}/{self.ctx.name}-{attempt}.log'
    # Saved before the dispatch: a timed-out SSH can still have started the unit, and release() must find it.
    r.update(status='RUNNING', session=p['session'], unit_session=p['session'], attempt=attempt, log=log, started_at=time.time())
    self.save()
    # The cancel marker goes in its own SSH before the dispatch; the unit checks it at start (stop_units touches it).
    sweep.ssh(p, f'mkdir -p {work} && rm -f {work}/cancelled', 0, timeout=120)
    command = sweep.systemd_run(self.restore_unit(), ['python3', script, '--cancel', f'{work}/cancelled', *args],
                                dict(HOME=f'/home/{sweep.TPU_USER}', PYTHONUNBUFFERED='1'), log, work)
    out = sweep.last_line(sweep.ssh(p, command, 0, timeout=180))
    if out != self.restore_unit():
      raise RuntimeError(f'restore unit did not start: {out[:200]}')
    sweep.log(f'{p["session"]} restore attempt {attempt} started: {self.ctx.restore_source} -> {self.ctx.dest_root}')
    return False

  # ---------------------------------------------------------------- training
  def start_train(self, p, name):
    if p.get('closed'):
      return   # observe() closed it this tick (Jobman ended the claim)
    if self.state['restore']['status'] != 'READY':
      raise RuntimeError('the source train state is not restored into this run\'s checkpoint directory yet')
    ok, note = self.gate()
    if not ok:
      raise RuntimeError(note)
    if p['accelerator'] != ACCELERATOR:
      raise RuntimeError(f'{name} trains only on {ACCELERATOR}')
    if self.state['orphans']:
      raise RuntimeError(f'a released slice may still run this branch: {[o["tpu_name"] for o in self.state["orphans"]]}')
    # Recorded before any unit can start: release() stops this run's units by name if the launch is interrupted before the
    # base saves their list.
    p['launching'] = time.time()
    self.save()
    try:
      if not self.stop_units(p):
        raise RuntimeError('units of an earlier launch on this slice are not confirmed stopped')
      rundir = self.run_dir_on_host()   # stop_units left the cancel marker; this launch's units must find none
      sweep.per_host(p, lambda w: sweep.ssh(p, f'mkdir -p {rundir} && rm -f {rundir}/cancelled', w, timeout=120))
    except (RuntimeError, subprocess.SubprocessError, OSError) as e:
      self.launch_failed(p, f'preflight: {type(e).__name__}: {str(e)[-300:]}')
      raise
    # The base start_train calls ensure_src() right before it builds and dispatches the units; ensure_src (below) re-stages
    # after its clone check, so the units always find the cooldown files.
    # The run starts at the restored update (the copy is verified): the base records it as the attempt's start step, so
    # restoring is not counted as progress and the first attempt gets the base supervisor's extra hour before its first
    # optimizer step (the data skip of 2424 microbatches plus compilation), as every resume of the source run did.
    run = self.state['runs'][name]
    run['step'] = max(run.get('step') or 0, self.ctx.plan['start_update'])
    try:
      super().start_train(p, name)
    except (RuntimeError, subprocess.SubprocessError, OSError) as e:
      if 'staging before the launch failed' in str(e):
        raise   # counted by ensure_src already
      self.launch_failed(p, f'{type(e).__name__}: {str(e)[-300:]}')
      raise
    self.state['launch_failures_in_a_row'] = 0
    run['save_steps'] = self.extra_env()['SFT_SAVE_STEPS']   # what the worker got (the base records its own, empty, value)
    p.pop('launching', None)   # the units are recorded in the attempt now
    self.save()

  def launch_failed(self, p, why):
    """The base launcher raised before it recorded the attempt (a host refused systemd-run, an SSH error): MAX_LAUNCH_TRIES
    on one slice release it (and skip it for a while); MAX_LAUNCH_FAILURES in a row over all slices hold the run."""
    p['launch_failures'] = p.get('launch_failures', 0) + 1
    self.state['launch_failures_in_a_row'] = self.state.get('launch_failures_in_a_row', 0) + 1
    sweep.log(f'{p["session"]} launch failed ({p["launch_failures"]}/{MAX_LAUNCH_TRIES} on this slice, '
              f'{self.state["launch_failures_in_a_row"]}/{MAX_LAUNCH_FAILURES} in a row): {why}')
    if self.state['launch_failures_in_a_row'] >= MAX_LAUNCH_FAILURES:
      self.hold(f'training launch failed {self.state["launch_failures_in_a_row"]} times in a row: {why}')
    elif p['launch_failures'] >= MAX_LAUNCH_TRIES:
      self.release(p, f'staging failed (launch refused {p["launch_failures"]} times): {why[:200]}')
    else:
      self.save()

  def poll_train(self, p):
    """An SSH timeout or failure on any host becomes ssh_error results instead of an exception, so check_train still reaches
    its stale-progress deadline (an exception would skip it every tick and keep the slice forever)."""
    started = time.time()
    base_per_host = sweep.per_host

    def per_host_tolerant(pl, fn):   # one host's SSH failure must not discard the other hosts' answers (a FATAL, an exit)
      def one(w):
        try:
          return fn(w)
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
          return dict(ssh_error=f'{type(e).__name__}: {str(e)[-200:]}')
      return base_per_host(pl, one)
    sweep.per_host = per_host_tolerant
    try:
      self._outs = super().poll_train(p)
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
      self._outs = [dict(ssh_error=f'{type(e).__name__}: {str(e)[-200:]}')] * p['hosts']
    finally:
      sweep.per_host = base_per_host
    # The base probe's `systemctl is-active` is false on a systemd bus error too. A worker whose tracked.py heartbeat is
    # fresh and has no exit code is alive: not dead (the base would stop every worker and lose the updates since the last
    # checkpoint). A really dead wrapper stops beating and is seen as dead within HEARTBEAT_FRESH. Ages are taken at the
    # start of the poll, so slow SSH answers from other hosts do not age a heartbeat read early.
    now = started
    for o in self._outs:
      tracked = o.get('tracked') or {}
      if (o.get('active') is False and tracked.get('exit_code') is None and tracked.get('heartbeat')
          and now - float(tracked['heartbeat']) < HEARTBEAT_FRESH):
        o['active'] = None
    # SPMD workers advance in lockstep: a host that did not answer takes the reachable hosts' step, instead of counting as
    # step 0 in the base's minimum (which would read healthy training as stalled). With no host answering, nothing changes.
    def step_of(o):
      return (o.get('progress') or {}).get('optimizer_step') or (o.get('restore') or {}).get('restored_optimizer_step') or 0
    reachable = [o for o in self._outs if 'ssh_error' not in o]
    unreachable = [o for o in self._outs if 'ssh_error' in o]
    # updates this placement's workers trained themselves (their progress records; launches rotate the files), for the backstop
    trained = [(o.get('progress') or {}).get('optimizer_step') or 0 for o in reachable]
    if trained:
      p['trained_step'] = max(p.get('trained_step', 0), min(trained))
    if reachable and unreachable:
      shared = min(step_of(o) for o in reachable)
      for o in unreachable:
        o['progress'] = dict(optimizer_step=shared, note='host did not answer; the reachable hosts\' step')
    # Workers finish the final save together, then exit within moments of each other. One that exited 0 after the last update
    # while others are still active is shutting down, not dead: the base would fail the attempt and restart it. Give the rest
    # FINISH_GRACE before treating it as dead.
    total, a = self.ctx.plan['total_updates'], p.get('attempt') or {}
    # exit_code None: the poll read tracked-<w>.json just before the wrapper wrote the exit code, then found the unit gone
    done = [o for o in self._outs if o.get('active') is False and (o.get('tracked') or {}).get('exit_code') in (0, None)
            and step_of(o) >= total]
    unwritten = [o for o in done if (o.get('tracked') or {}).get('exit_code') is None]
    if done and (len(done) < len(self._outs) or unwritten):
      a.setdefault('exit0_since', time.time())
      if time.time() - a['exit0_since'] < FINISH_GRACE:
        for o in done:   # all of them: the base treats any inactive worker as dead unless every exit code is 0
          o['active'] = None
      elif len(done) + len(unreachable) == len(self._outs):
        # every worker that answers is out at the last update and none failed; the rest never wrote an exit code or did not
        # answer: let the base take the finish path, where finish_run checks this attempt's updates and the committed
        # final checkpoint (on worker 0) before anything is marked DONE
        for o in unwritten + unreachable:
          o['tracked'] = dict(o.get('tracked') or {}, exit_code=0, note='exit code unknown; finish_run verifies')
    return self._outs

  def fatal_line(self, p):
    """The worker's SFT_COOLDOWN_FATAL line from this attempt's logs (worker-<w>.log is rotated at every launch), if any."""
    rundir = f'{sweep.HOST_BASE}/run/{self.ctx.name}'

    def grep(w):
      try:
        return sweep.last_line(sweep.ssh(p, f'grep -h -m1 SFT_COOLDOWN_FATAL {rundir}/worker-{w}.log 2>/dev/null; true', w,
                                         timeout=120, check=False))
      except Exception:  # pylint: disable=broad-except  (a gone host answers nothing)
        return ''
    try:
      lines = sweep.per_host(p, grep)
    except Exception as e:  # pylint: disable=broad-except  (e.g. no thread for the fan-out: no fatal line known)
      sweep.log(f'{p["session"]} reading the workers\' logs failed: {type(e).__name__}: {str(e)[-200:]}')
      return None
    return next((line.strip() for line in lines if 'SFT_COOLDOWN_FATAL' in line), None)

  def fail_attempt(self, p, why, oom=False):
    text = why + '\n' + '\n'.join((o.get('tail') or '') for o in self._outs)
    self._outs = []
    fatal = next((line.strip() for line in text.splitlines() if 'SFT_COOLDOWN_FATAL' in line), None) or self.fatal_line(p)
    self.fail_then_hold(p, why, oom=oom and not fatal, hold=f'worker: {fatal[:600]}' if fatal else None)

  def fail_then_hold(self, p, why, oom=False, hold=None):
    """The base fail_attempt saves the run PENDING; a hold that must follow is recorded first (hold_pending, applied by
    __init__ after a crash) so a restart cannot lose it."""
    if hold:
      self.state['hold_pending'] = hold
      self.save()
    # The base stops the attempt's units without checking; confirm first, so a retry on this slice or a new slice never
    # trains next to workers that are still running.
    stopped = self.stop_units(p)
    if not stopped:   # saved before the base handler clears the attempt, so a crash inside it cannot lose the record
      self.keep_orphan(p, f'failed attempt, units not confirmed stopped: {why[:200]}')
      self.save()
    # stop_units covered the attempt's units (same name prefix). The base would SSH to each again, and a timeout there
    # (raised despite check=False) would abort its bookkeeping halfway, every tick.
    if p.get('attempt'):
      p['attempt'] = dict(p['attempt'], units=[])
    super().fail_attempt(p, why, oom=oom)
    if not stopped and not p.get('closed') and p['phase'] != 'RELEASING':
      self.release(p, 'units of a failed attempt not confirmed stopped')
    if hold:
      self.state.pop('hold_pending', None)
      self.hold(hold)

  def finish_run(self, p):
    """The base marks the run DONE once every worker exited 0 and the highest step ever seen reached the last update. That
    step can come from an earlier attempt (progress is written before tunix's final save), so this attempt itself must have
    reached the last update and the final checkpoint must be a committed step in the bucket (checked on worker 0)."""
    total = self.ctx.plan['total_updates']
    steps = [((o.get('progress') or {}).get('optimizer_step') or (o.get('restore') or {}).get('restored_optimizer_step') or 0)
             for o in self._outs]
    if not steps or len(steps) != p['hosts'] or min(steps) < total:
      self.fail_attempt(p, f'workers exited 0 at updates {sorted(set(steps))}, short of {total}')
      return
    script = f'{self.remote_sft()}/worker/restore_checkpoint.py'
    step_dir = f'{self.ctx.dest_root}/checkpoints/{total * self.ctx.mpu}'
    line = ''
    for w in range(p['hosts']):   # any host can list the bucket: the first definite answer decides
      line = self.ask(p, f'python3 {shlex.join([script, "--committed", step_dir])}', timeout=300, worker=w)
      if line == 'STEP_COMMITTED' or line.startswith('STEP_MISSING'):
        break
    if line != 'STEP_COMMITTED':
      a = p['attempt']
      a['finish_checks'] = a.get('finish_checks', 0) + 1
      sweep.log(f'{p["session"]} final checkpoint check {a["finish_checks"]}/{MAX_FINISH_CHECKS}: {line[:300] or "no answer"}')
      if a['finish_checks'] >= MAX_FINISH_CHECKS:
        run = self.state['runs'][self.ctx.name]
        run['finish_failures'] = run.get('finish_failures', 0) + 1
        # a retrain restores the same checkpoint and asks again: the second time, stop for a human
        hold = (f'final checkpoint {step_dir} still not committed after {run["finish_failures"]} attempts: {line[:300]}'
                if run['finish_failures'] >= 2 else None)
        self._outs = []
        self.fail_then_hold(p, f'final checkpoint {step_dir} not committed: {line[:300]}', hold=hold)
      else:
        self.save()
      return
    if any('exit code unknown' in str((o.get('tracked') or {}).get('note', '')) for o in self._outs):
      # some host never reported its exit: stop every unit before the slice goes back (the run itself is complete)
      if not self.stop_units(p):   # chased like any orphan before the eval phase starts (it may keep chips busy)
        self.keep_orphan(p, 'a worker of the finished run may still be tearing down (stop not confirmed)')
    try:
      super().finish_run(p)   # fetches worker 0's loss log, merges it, marks DONE
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
      # The final checkpoint is committed; the loss log was merged progressively (check_train's 60-line tails), so a failed
      # last fetch must not keep the slice and block the eval.
      name = p['run']
      sweep.log(f'{name} final loss-log fetch failed ({type(e).__name__}); marking DONE with the curve merged so far')
      self.state['runs'][name].update(status='DONE', finished_at=time.time(), loss_log_note=f'final fetch failed: {str(e)[-200:]}')
      p.update(run=None, attempt=None)
      self.set_phase(p, 'READY')

  def observe(self, p, state_name, **detail):
    """The base drive() keeps dispatching after observe() finds the Jobman claim CLOSED or LOST (eval_60k's fix): park the
    placement in CLOSED so nothing more starts on it, and stop what this controller may have started there."""
    was_closed = p.get('closed')
    result = super().observe(p, state_name, **detail)
    if p.get('closed') and not was_closed and p['phase'] != 'RELEASING':
      if 'progress_mark' in p and self.progressed(p):   # trained or restored before Jobman ended the claim: streak restarts
        self.state['unproductive_placements'] = 0
      if self.stop_units(p):
        self.clear_restore_unit(p)
      elif self.trainer_may_run(p) or self.restoring(p):
        self.keep_orphan(p, f'Jobman claim {result.get("state")}')
      p['attempt'] = None
      p.pop('launching', None)
      self.set_phase(p, 'CLOSED')
    return result

  @staticmethod
  def trainer_may_run(p):
    return bool((p.get('attempt') or {}).get('units')) or bool(p.get('launching'))

  def restoring(self, p):
    """A restore copy may be running on p's worker 0: dispatched from p and not yet seen stopped or done (whatever the
    restore's status became since, e.g. FAILED or FATAL on the way to a hold)."""
    return self.state['restore'].get('unit_session') == p.get('session')

  def stop_units(self, p):
    """Stop this run's training units on every host, the restore copy on worker 0 and the recorded setup unit; True only
    when every host confirms none of them is still active."""
    names = [f'{sweep.UNIT}-{self.ctx.name.replace(".", "")}-*']   # every training unit of this run (attempt units included)
    if p.get('setup_unit'):
      names.append(f'{p["setup_unit"]}.service')

    rundir, work = self.run_dir_on_host(), self.restore_work()

    def stop(w):
      units = shlex.join(names + ([f'{self.restore_unit()}.service'] if w == 0 else []))
      cancel = f'mkdir -p {rundir} && touch {rundir}/cancelled' + (f' && mkdir -p {work} && touch {work}/cancelled' if w == 0 else '')
      command = (f'{cancel} || exit 1; sudo -n systemctl stop {units} 2>/dev/null; '
                 f'states=$(systemctl list-units --all --plain --no-legend --no-pager {units}) || exit 1; '
                 '''awk 'NF && $3 != "inactive" && $3 != "failed" { exit 1 }' <<< "$states" && echo STOPPED''')
      try:
        r = sweep.ssh(p, command, w, timeout=120, check=False)
        return r.returncode == 0 and sweep.last_line(r) == 'STOPPED'
      except Exception:  # pylint: disable=broad-except  (unreachable: not confirmed)
        return False
    try:
      return all(sweep.per_host(p, stop))
    except Exception as e:  # pylint: disable=broad-except  (e.g. no thread for the fan-out: not confirmed, callers keep orphans)
      sweep.log(f'{p.get("session")} stopping units failed: {type(e).__name__}: {str(e)[-200:]}')
      return False

  def node_may_live(self, p):
    try:
      node = sweep.describe(p['tpu_name'], p['zone'])
    except Exception:  # pylint: disable=broad-except  (cannot tell)
      return True
    return node is not None and str(node.get('id')) == str(p['node_id']) and node.get('state') not in DEAD_NODE_STATES

  def clear_restore_unit(self, p):
    if self.restoring(p):
      self.state['restore']['unit_session'] = None

  def count_unproductive(self, p, why):
    """Backstop for every failure path: a slice released for this controller's own reasons (not lost, not a lifecycle
    change, not a hold) without progress during it (no new update, no restore completed) counts; MAX_UNPRODUCTIVE_PLACEMENTS
    in a row hold the run. Progress resets the count."""
    if p['phase'] == 'RELEASING' or p.get('closed'):
      return
    run = self.state['runs'][self.ctx.name]
    if self.progressed(p):
      self.state['unproductive_placements'] = 0
      return
    if not self.own_failure(why) or self.held():
      return
    self.state['unproductive_placements'] = self.state.get('unproductive_placements', 0) + 1
    sweep.log(f'{p["session"]} released without progress ({self.state["unproductive_placements"]}/'
              f'{MAX_UNPRODUCTIVE_PLACEMENTS} in a row): {why[:200]}')
    if self.state['unproductive_placements'] >= MAX_UNPRODUCTIVE_PLACEMENTS:
      run.update(status='HELD', session=None, held=dict(at=time.time(), why=(
          f'{self.state["unproductive_placements"]} slices in a row released without progress; last: {why[:300]}')))
      p['run'] = None   # so the base release below does not put the run back to PENDING
      self.save()

  def progressed(self, p):
    """An update p's own workers trained (their progress records, beyond the step at p's start and the restored
    start_update; a restore record alone is not progress), or the restore completed during p."""
    mark = p.get('progress_mark') or {}
    floor = max(mark.get('step', 0), self.ctx.plan['start_update'])
    return p.get('trained_step', 0) > floor or (
        self.state['restore']['status'] == 'READY' and mark.get('restore') != 'READY')

  @staticmethod
  def own_failure(why):
    """Release reasons that are this controller's or the slice's own failure (counted by the backstop); slice loss,
    health or maintenance releases, lifecycle changes and holds are not."""
    deadline = why.split(' ', 1)[0] in ('CLONE', 'SETUP', 'WAIT_PREPARE', 'READY') and ' over ' in why
    return deadline or why.startswith(('setup failed', 'staging failed', 'units of a failed attempt',
                                       f'{sweep.MAX_FAILURES} failures without progress'))

  def keep_orphan(self, p, why):
    """A released slice whose trainer could not be confirmed stopped: no new slice trains this run until it is."""
    rec = {k: p.get(k) for k in ('session', 'tpu_name', 'zone', 'node_id', 'hosts', 'setup_unit')}
    self.state['orphans'].append(dict(rec, why=why[:300], since=time.time(), polled_at=0))
    sweep.log(f'{p["session"]} {p["tpu_name"]}: trainer not confirmed stopped ({why[:200]}); no new placement until it is')

  def chase_orphans(self):
    """Resolve an orphan when its node is gone, replaced or not READY, or when its units are confirmed stopped; hold the run
    if that takes ORPHAN_DEADLINE."""
    now, keep = time.time(), []
    for o in self.state['orphans']:
      if now - o.get('polled_at', 0) >= sweep.POLL_EVERY:
        o['polled_at'] = now
        try:
          node = sweep.describe(o['tpu_name'], o['zone'])
        except Exception as e:  # pylint: disable=broad-except  (unknown: keep it)
          sweep.log(f'{o["session"]} orphan describe: {str(e)[-200:]}')
          node = {'id': o['node_id'], 'state': 'READY'}
        dead = node is None or str(node.get('id')) != str(o['node_id']) or node.get('state') in DEAD_NODE_STATES
        if dead or self.stop_units(o):
          sweep.log(f'{o["session"]} orphan resolved ({"node gone" if node is None else node.get("state")})')
          self.clear_restore_unit(o)
          continue
      keep.append(o)
    self.state['orphans'] = keep
    expired = [o['tpu_name'] for o in keep if now - o['since'] > ORPHAN_DEADLINE]
    if expired and self.state['runs'][self.ctx.name]['status'] == 'DONE':
      # the run is complete and its final checkpoint verified: a leftover unit can only keep chips busy; record it and let
      # the eval go ahead rather than hold a finished run
      self.state.setdefault('finish_unconfirmed', []).extend(o for o in keep if now - o['since'] > ORPHAN_DEADLINE)
      self.state['orphans'] = [o for o in keep if now - o['since'] <= ORPHAN_DEADLINE]
      sweep.log(f'WARNING: {expired} not confirmed stopped after {ORPHAN_DEADLINE // 3600} h; the finished run goes on to eval')
    elif expired and not self.held():
      self.hold(f'{expired} may still run this branch\'s trainer after {ORPHAN_DEADLINE // 3600} h; stop it by hand')

  def tick(self):
    if self.held():   # e.g. a hold saved just before a crash, with placements still live
      for p in list(self.live()):
        if p['phase'] != 'RELEASING':
          p['run'] = None
          self.release(p, 'run held')
    self.chase_orphans()
    super().tick()

  def hold(self, why):
    """Stop for a human: keep the run out of the queue (status HELD, saved first so a crash keeps it) and release every
    placement (with its run cleared, so the base release does not put the run back to PENDING)."""
    run = self.state['runs'][self.ctx.name]
    run.update(status='HELD', session=None, held=dict(at=time.time(), why=why))
    self.save()
    for p in list(self.live()):
      if p['phase'] != 'RELEASING':
        p['run'] = None
        self.release(p, f'held: {why[:200]}')
    sweep.log(f'{self.ctx.name} HELD: {why}')
    self.save()

  # ---------------------------------------------------------------- restart safety and deadlines
  def start_setup(self, p):
    # eval_60k's fix: a restart between saving SETUP and dispatching it retries the launcher instead of failing every tick
    p['setup_unit'] = f'{sweep.UNIT}-setup-{self.commit()[:8]}'
    self.save()
    super().start_setup(p)
    p['setup_started'] = True

  def setup_status(self, p):
    try:
      if not p.get('setup_started'):
        self.start_setup(p)
      return super().setup_status(p)
    except (RuntimeError, subprocess.SubprocessError, OSError) as e:   # counted; released or held by stage_failed
      self.stage_failed(p, f'setup: {type(e).__name__}: {str(e)[-300:]}')
      return ['RUNNING setup dispatch failed; retrying'] * p['hosts']

  def release(self, p, why):
    """The base stops the saved attempt's units; this also stops units a launch may have started before their names were
    saved (training, restore copy), unless the slice is gone. A slice released because setup or staging failed on it is
    skipped by capacity() for a while, so a broken VM is not claimed again at once."""
    if why.startswith(('setup failed', 'staging failed')):
      self.state['pool_skip'][p['resource_id']] = time.time() + sweep.SETUP_DEADLINE
    self.count_unproductive(p, why)
    risky = self.trainer_may_run(p) or self.restoring(p)   # a trainer, or a copy into this run's checkpoint directory
    stopped = False
    if why == 'slice gone or replaced':
      # supervisor.slice_ok says "gone" for any state but READY; a same-id node in a live state (e.g. REPAIRING) may still
      # run the writer and cannot be reached now: keep it as an orphan for chase_orphans.
      if risky and self.node_may_live(p):
        self.keep_orphan(p, f'released as gone while the node still exists ({why})')
      stopped = True   # nothing more to stop over SSH: the node is gone, or the orphan is chased separately
    elif risky or p.get('setup_unit'):
      stopped = self.stop_units(p)
      if stopped:
        self.clear_restore_unit(p)
      elif risky:
        self.keep_orphan(p, why)
      stopped = True   # confirmed, or recorded as an orphan: the base's own unchecked stops would only add SSH timeouts
    if stopped and p.get('attempt'):
      p['attempt'] = dict(p['attempt'], units=[])
    p.pop('launching', None)
    super().release(p, why)

  def slice_ok(self, p):
    """The base drive() calls this before anything else; a describe that keeps failing would otherwise skip check_train and
    its stale-progress deadline forever. Assume the slice is there and let the SSH poll decide."""
    try:
      return super().slice_ok(p)
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
      sweep.log(f'{p["session"]} describe failed ({str(e)[-200:]}); polling over SSH as if the slice is there')
      return True

  def drive(self, p):
    run = self.state['runs'][self.ctx.name]
    p.setdefault('progress_mark', dict(step=run.get('step') or 0, restore=self.state['restore']['status']))
    if p['phase'] == 'TRAIN' and (p.get('attempt') or {}).get('units') and self.state.get('launch_failures_in_a_row'):
      self.state['launch_failures_in_a_row'] = 0   # a recorded launch (also one saved by the base just before a crash)
    if p['phase'] in ('CLONE', 'SETUP', 'WAIT_PREPARE', 'READY') and time.time() - p['phase_at'] > PHASE_DEADLINE:
      self.state['pool_skip'][p['resource_id']] = time.time() + PHASE_DEADLINE   # a slice that hung this long waits as long
      why = f'{p["phase"]} over {PHASE_DEADLINE // 3600} h'
      r = self.state['restore']
      if self.restoring(p):
        if self.ask(p, self.restore_check_command(), timeout=180) == 'RESTORE_READY':
          r.update(status='READY', at=time.time(), session=p['session'], check_failures=0, unit_session=None)   # finished since the last poll
          sweep.log(f'restore READY (at the placement deadline): {self.ctx.restore_source} -> {self.ctx.dest_root}')
          self.set_phase(p, 'READY')
          return
        # a copy that never finished counts against the restore budget, or each new slice would wait 3 h again
        r['failures'] = r.get('failures', 0) + 1
        r.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=r.get('attempt'), why=why))
        if r['failures'] >= MAX_RESTORE_FAILURES:
          # hold() saves HELD, then releases while the copy still counts as running (an unconfirmed stop keeps an orphan)
          self.hold(f'restore did not finish within the placement deadline {r["failures"]} times')
          r['status'] = 'FAILED'
          self.save()
          return
      self.release(p, why)
      return
    return super().drive(p)

  # ---------------------------------------------------------------- state, status, loop
  def save(self):
    super().save()
    sweep.atomic(RUN_DIR / 'checkpoints.json', checkpoint_manifest(self.ctx, self.state))

  def require_active(self):
    """Exit when Jobman says the experiment is not ACTIVE, unless a placement still needs releasing or an orphan (a writer
    not confirmed stopped) still needs chasing: tick() does both without claiming anything."""
    life = self.lifecycle()
    if life != 'ACTIVE' and not self.live() and not self.state['orphans']:
      sweep.log(f'Jobman lifecycle for {EXP} is {life}; register or set it ACTIVE before starting')
      raise SystemExit(2)
    return life

  def training_done(self):
    return self.state['runs'][self.ctx.name]['status'] == 'DONE' and not self.live() and not self.state['orphans']

  def write_status(self, life):
    super().write_status(life)
    status = json.loads(sweep.STATUS_PATH.read_text())
    if self.held():
      status['phase'] = 'HELD'
    elif status.get('phase') == 'DONE':
      status['phase'] = 'TRAINED'   # the base calls it DONE; the eval follows
    elif not self.live() and not (self.state.get('source') or {}).get('open', True):
      status['phase'] = 'WAITING_FOR_SOURCE'
    status.update(stage='TRAIN', source=self.state.get('source'), restore=self.state['restore'], plan=self.ctx.plan,
                  orphans=self.state['orphans'], stranded_claims=self.state.get('stranded_claims', []),
                  finish_unconfirmed=self.state.get('finish_unconfirmed'),
                  eval_label=self.ctx.label, final_checkpoint=checkpoint_uri(self.ctx, self.ctx.plan['total_updates'], self.ctx.mpu))
    sweep.atomic(sweep.STATUS_PATH, status)

  def run_training(self):
    """The loop until the branch is DONE with its slice released ('done') or held with nothing placed ('held')."""
    sweep.log(f'{EXP} training: {self.ctx.name} from {self.ctx.restore_source}, updates {self.ctx.plan["start_update"]}->'
              f'{self.ctx.plan["total_updates"]}, LR {self.ctx.plan["peak"]:g}->{self.ctx.plan["final"]:g} over the last '
              f'{self.ctx.plan["decay_updates"]}, pin {self.commit()[:12]}')
    try:
      while True:
        if self.training_done():
          return 'done'
        if self.held() and not self.live() and not self.state['orphans']:
          return 'held'
        try:
          self.require_active()
          self.tick()
        except Exception as exc:  # pylint: disable=broad-except
          sweep.log(f'training tick failed: {type(exc).__name__}: {str(exc)[-800:]}')
        if self.training_done() or (self.held() and not self.live() and not self.state['orphans']):
          continue
        time.sleep(sweep.TICK)
    finally:
      if self.agent:
        self.agent.close()
        self.agent = None


# ------------------------------------------------------------------------------------------------ eval phase
def configure_eval(ctx):
  if ev.PIN != PIN:
    raise ValueError('eval_60k pin differs from this controller\'s')
  ev.EXP = EXP
  ev.LABELS = (ctx.label,)
  ev.RUN_DIR = RUN_DIR
  ev.TRAIN_STATE = RUN_DIR / 'supervisor-state.json'
  ev.TRAIN_RUN = ctx.name
  ev.ACCELERATORS = EVAL_ACCELERATORS
  ev.ZONE = ZONE
  ev.configure()   # protocol.json from the pin (git show), sweep paths, labels, region, runtime
  if sweep.EVAL_SHA != PROTOCOL_SHA or sweep.EVAL_PROTOCOL['schema'] != 'e4b-openr1-math-benchmarks-v1':
    raise ValueError(f'pinned protocol {sweep.EVAL_SHA[:12]} is not the approved {PROTOCOL_SHA[:12]}')
  sweep.STATE_PATH = RUN_DIR / 'eval-state.json'   # eval_60k refuses a state with training runs in it
  sweep.UNIT = EVAL_UNIT
  sweep.POOL_RUN = POOL_RUN
  ev.script_bytes()
  # eval_60k checks the engine wrapper only while staging, where a mismatch is never charged as an eval failure: check now
  if hashlib.sha256(ev.ENGINE_PATH.read_bytes()).hexdigest() != ev.ENGINE_SHA:
    raise ValueError(f'{ev.ENGINE_PATH} does not match the approved engine wrapper SHA-256')


class Evaluator(ev.Supervisor):

  def __init__(self, ctx):
    self.ctx = ctx
    super().__init__()
    stale = sorted(set(self.state['evals']) - set(ev.LABELS))
    if stale:
      raise ValueError(f'eval state has labels of other settings {stale}; move {sweep.STATE_PATH} aside first')
    note_stranded_claim(self.state)

  def src(self):
    return f'{sweep.Supervisor.src(self)}-{EXP}-eval'

  def start_eval(self, p, label):
    """eval_60k.start_eval stages the wrapper scripts before it records an attempt; a staging error there (a full disk, an
    SSH failure) would retry until the placement deadline on every slice without ever counting. Charge it to the label like
    any failed attempt (FAILED after MAX_EVAL_FAILURES, then the failed-eval exit)."""
    self._stage_failed = False
    try:
      return super().start_eval(p, label)
    except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as e:
      if self._stage_failed:
        raise   # stage() counted it
      if p.get('attempt'):
        # escaped eval_60k's own launch handling (it catches RuntimeError/TimeoutExpired around the dispatch): stop what
        # may have started and charge the label, as eval_60k does for its own launch failures
        why = f'launch: {type(e).__name__}: {str(e)[-500:]}'
        try:
          self.fail_eval(p, why)
        except Exception as e2:  # pylint: disable=broad-except  (its stop raised too: charge, keep orphans, let the slice go)
          sweep.log(f'{p["session"]} eval cleanup failed ({type(e2).__name__}: {str(e2)[-200:]}); engines kept as orphans')
          p['eval_failure'] = why
          self.finish_release(p, why, stopped=False)
        return None
      entry = self.state['evals'][label]
      entry['failures'] = entry.get('failures', 0) + 1
      entry.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=None,
                                                  why=f'launch: {type(e).__name__}: {str(e)[-500:]}'))
      entry.update(status='FAILED' if entry['failures'] >= sweep.MAX_EVAL_FAILURES else 'PENDING', session=None)
      sweep.log(f'{p["session"]} eval {label} launch failed ({entry["failures"]}/{sweep.MAX_EVAL_FAILURES}): {str(e)[-300:]}')
      self.save()
      raise

  def stage(self, p):
    """eval_60k.stage (wrapper scripts, SHA-256 checked) runs in WAIT_PREPARE and again before each launch. A failure is
    retried on the slice MAX_STAGE_TRIES times; then the slice is released and skipped, and the pending label is charged
    one failure (FAILED after MAX_EVAL_FAILURES such slices, then the failed-eval exit)."""
    try:
      return super().stage(p)
    except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as e:
      self._stage_failed = True
      p['stage_failures'] = p.get('stage_failures', 0) + 1
      why = f'{type(e).__name__}: {str(e)[-300:]}'
      sweep.log(f'{p["session"]} eval staging failed ({p["stage_failures"]}/{MAX_STAGE_TRIES}): {why}')
      if p['stage_failures'] >= MAX_STAGE_TRIES:
        for label in ev.LABELS:
          entry = self.state['evals'][label]
          if entry['status'] == 'PENDING':
            entry['failures'] = entry.get('failures', 0) + 1
            entry.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=None,
                                                        why=f'staging failed {p["stage_failures"]} times: {why}'))
            entry['status'] = 'FAILED' if entry['failures'] >= sweep.MAX_EVAL_FAILURES else 'PENDING'
        self.release(p, f'setup failed: eval staging failed {p["stage_failures"]} times: {why[:200]}')
      self.save()
      raise

  def release(self, p, why, **kwargs):
    # A slot whose host setup failed or hung past eval_60k's setup deadline is skipped for a while and the pending label is
    # charged one failure (stage() charges its own staging failures), so a cause that breaks every slice ends in EVAL_FAILED.
    if why.startswith('setup failed') or 'exceeded setup deadline' in why:
      self.state['pool_skip'][p['resource_id']] = max(self.state['pool_skip'].get(p['resource_id'], 0),
                                                      time.time() + sweep.SETUP_DEADLINE)
      if 'eval staging failed' not in why:
        for label in ev.LABELS:
          entry = self.state['evals'][label]
          if entry['status'] == 'PENDING':
            entry['failures'] = entry.get('failures', 0) + 1
            entry.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=None, why=why[:600]))
            entry['status'] = 'FAILED' if entry['failures'] >= sweep.MAX_EVAL_FAILURES else 'PENDING'
    return super().release(p, why, **kwargs)

  def probe_slot(self, rid, acc, central, allowed):
    try:
      central = active_reservations(central)
    except Exception as e:  # pylint: disable=broad-except  (cannot tell: keep every reservation)
      sweep.log(f'lifecycles of reservation owners unavailable: {str(e)[-200:]}')
    return super().probe_slot(rid, acc, central, allowed)

  def stop_units(self, p):
    """eval_60k.stop_units catches RuntimeError/TimeoutExpired per host; any other error (OSError spawning gcloud, no thread
    for the fan-out) means not confirmed, so eval_60k's drain/orphan path runs and the failure is charged."""
    try:
      return super().stop_units(p)
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'{p.get("session")} stopping eval engines failed: {type(e).__name__}: {str(e)[-200:]}')
      return False

  def claim(self, rid, ident, node_id, acc, pool_exps):
    # eval_60k.claim's own refusal, checked before the guard: it happens before any Jobman call
    if ident['zone'] != ev.ZONE or acc not in ev.ACCELERATORS or self.live():
      raise ValueError(f'Cannot claim {acc} in {ident["zone"]}: only one supported {ev.ZONE} slice may be placed')
    recheck_reservation(ident)
    return guarded_claim(self, rid, ident.get('tpu_name'), lambda: super(Evaluator, self).claim(rid, ident, node_id, acc, pool_exps))

  def train_state(self):
    try:
      return json.loads(ev.TRAIN_STATE.read_text())
    except FileNotFoundError:
      return {}

  def eval_checkpoint(self, label):
    return checkpoint_for(self.ctx, label, self.train_state())

  def failed_labels(self):
    return sorted(k for k, e in self.state['evals'].items() if e['status'] == 'FAILED')

  def save(self):
    super().save()
    sweep.atomic(RUN_DIR / 'checkpoints.json', checkpoint_manifest(self.ctx, self.train_state()))

  def write_status(self, life):
    super().write_status(life)
    status = json.loads(sweep.STATUS_PATH.read_text())
    run = (self.train_state().get('runs') or {}).get(self.ctx.name) or {}
    failed = self.failed_labels()
    if failed:
      status['phase'] = 'EVAL_FAILED'   # eval_60k's all_done() counts a FAILED label as done
    status.update(stage='EVAL', plan=self.ctx.plan, failed_labels=failed, stranded_claims=self.state.get('stranded_claims', []),
                  training_finish_unconfirmed=self.train_state().get('finish_unconfirmed'),
                  training={k: run.get(k) for k in ('status', 'step', 'updates', 'mpu', 'pin', 'loss', 'finished_at')})
    sweep.atomic(sweep.STATUS_PATH, status)


# ------------------------------------------------------------------------------------------------ read-only views
def describe(ctx):
  raw, sha = pinned_protocol()
  protocol = json.loads(raw)
  try:
    train_state = json.loads((RUN_DIR / 'supervisor-state.json').read_text())
  except (OSError, ValueError):
    train_state = {}
  ok, note = source_gate(ctx)
  p = ctx.plan
  return dict(
      experiment=EXP, run_dir=str(RUN_DIR), run=ctx.name, plan=p,
      lr_at={str(c): cs.lr_value(c, p) for c in sorted({p['start_update'] - 1, p['decay_start'], p['decay_start'] + 1,
                                                         (p['decay_start'] + p['total_updates']) // 2, p['total_updates'] - 1})},
      source=dict(run=ctx.source_run, state=str(ctx.source_state), gate_open=ok, note=note),
      restore=dict(source=ctx.restore_source, dest=f'{ctx.dest_root}/checkpoints/{ctx.restore_step}',
                   marker=f'{ctx.dest_root}/cooldown-restore.json', state=train_state.get('restore')),
      placement=dict(train=f'{ZONE} {ACCELERATOR} {LAYOUT}', eval=f'{ZONE} {"/".join(EVAL_ACCELERATORS)}'),
      eval=dict(label=ctx.label, protocol_sha256=sha, approved=sha == PROTOCOL_SHA, schema=protocol['schema'],
                samples={b: v.get('n') for b, v in protocol['benchmarks'].items()},
                checkpoint=checkpoint_uri(ctx, p['total_updates'], ctx.mpu),
                saved=checkpoint_for(ctx, ctx.label, train_state) is not None,
                out=f'{ctx.prefix}/eval/{sha[:12]}/{ctx.label}'))


def register(ctx):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  p = ctx.plan
  entry = dict(id=EXP, title=(f'Gemma 4 E4B 26K SFT, LR cooldown of {ctx.source_run} from epoch 6 ({p["total_updates"] - p["start_update"]} '
                              f'updates, cosine {p["peak"]:g} -> {p["final"]:g}) + math eval'),
               task_kind='training', portable_task=str(Path(__file__).resolve()),
               compatible_accelerators=[ACCELERATOR, *EVAL_ACCELERATORS], allowed_regions=[REGION],
               artifact_buckets={REGION: [BUCKET]}, assigned_resource_ids=[],
               checkpoint_id=f'google/gemma-4-E4B@{sweep.SWEEP["model_revision"]}')
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(row['id'] == EXP for row in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      (RUN_DIR / 'control-board.before-register.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.cooldown-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)   # before register_experiment_shards, which may create a lifecycle row
  db.register_experiment_shards(EXP, ['train', 'eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=(
        f'User 2026-11-29: "Yes, build it". {ctx.name}: {ctx.source_run} epoch-6 train state, +{p["total_updates"] - p["start_update"]} '
        f'updates with LR cosine {p["peak"]:g} -> {p["final"]:g}; {ZONE} {ACCELERATOR} after the source is DONE; bucket {BUCKET}; '
        f'then the math eval (protocol {PROTOCOL_SHA[:12]}). Status: {RUN_DIR / "supervisor-status.json"}'))
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('action', choices=('labels', 'register', 'candidates', 'run'))
  args = ap.parse_args()
  ctx = load_context()
  if args.action == 'labels':
    print(json.dumps(describe(ctx), indent=1))
    return
  if args.action == 'register':
    register(ctx)
    return
  if args.action == 'run':
    acquire_lock(RUN_DIR / 'controller.lock')
  configure_train(ctx)
  trainer = Trainer(ctx)
  if args.action == 'candidates':
    if trainer.training_done():
      configure_eval(ctx)
      evaluator = Evaluator(ctx)
      evaluator.capacity(dry=True)
      print(json.dumps(dict(stage='EVAL', pool=evaluator.pool_note, verdicts=evaluator.verdicts), indent=1))
    else:
      trainer.capacity(dry=True)
      print(json.dumps(dict(stage='TRAIN', pool=trainer.pool_note, verdicts=trainer.verdicts), indent=1))
    return
  if not trainer.training_done():
    if trainer.held() and not trainer.live() and not trainer.state['orphans']:
      sweep.log(f'{ctx.name} is HELD: {trainer.state["runs"][ctx.name].get("held")}; fix it and edit the state before restarting')
      raise SystemExit(2)
    trainer.require_active()
    trainer.save()
    if trainer.run_training() == 'held':
      trainer.write_status(trainer.lifecycle())
      raise SystemExit(2)
  configure_eval(ctx)
  evaluator = Evaluator(ctx)
  if evaluator.state['evals'] and all(e['status'] == 'DONE' for e in evaluator.state['evals'].values()) and not evaluator.live():
    # done already: a restart after eval_60k marked the label DONE (and maybe Jobman COMPLETED) but before it finished up
    life = evaluator.lifecycle()
    if life == 'ACTIVE':
      sweep.jobman('lifecycle', experiment=EXP, state='COMPLETED',
                   note=f'All {len(ev.LABELS)} labels evaluated under {sweep.EVAL_SHA[:12]}. Results: {RUN_DIR / "results"}')
      life = 'COMPLETED'
    evaluator.write_status(life)
    sweep.log(f'{EXP}: training and eval are complete; nothing to do')
    return
  evaluator.require_active()
  evaluator.save()
  evaluator.run()
  failed = evaluator.failed_labels()
  if failed:   # eval_60k.run returns without COMPLETED; exit 2 so systemd does not restart it and the stop is visible
    sweep.log(f'eval of {failed} FAILED {sweep.MAX_EVAL_FAILURES} times; see {sweep.STATE_PATH} history. Needs a human.')
    evaluator.write_status(evaluator.lifecycle())
    raise SystemExit(2)


if __name__ == '__main__':
  main()
