"""Cooldown branch of the big packed SFT, then its headline eval (plan item big-packed-sft, stage 3; user 2026-12-02: "Yes,
start stage 3"). DESIGN-BIG-PACKED-SFT.md "Training recipe": from the epoch-1 train state (params + optimizer) of
packed-fp32w-bigsft187k-const-lr3e-5 (controller/supervise_bigsft.py), train about 10% of an epoch more with the LR cosine
3e-5 -> 3e-6, no warmup; same data stream, rows, packing, batch, AdamW, clipping, precision and layout as the source.

It is controller/cooldown.py (the 26K cooldown, see its docstring for the restore, data order, guards and phases) with the
source and the branch length changed. cooldown.py reads its settings from module globals at call time, so this file sets
them before anything runs:
  source       runs/packed-fp32w-bigsft187k-const-lr3e-5/supervisor-state.json (read only), output sft-packed, no MaxText
               overrides; trains on the source's pin: us-east5-a v5p-32 fsdp16-pdbs2 or us-east5-b v6e-32 fsdp32-pdbs1
               (user 2026-12-02: "Yes, allow v6e-32"), recorded in the recipe's cooldown block (accelerator, layout, zone);
  recipe       sft/recipe-bigsft-cooldown.json, written once by `make-recipe` from the source's staged recipe
               (runs/<source>/recipe-staged.json, which carries the data hash) and the packed-row count of the source's
               pinned layout (the source state; written only once the source is pinned);
               start_update = the source's updates per epoch, extra_updates = decay_updates = round(10% of it);
  worker       controller/cooldown_bigsft/worker/ (run_sft.py and cooldown_schedule.py: cooldown.py's, plus packed rows and a
               partial-epoch branch; the restore script and batch checks are cooldown.py's);
  launch       SFT_PACKED_ROWS = the source's (so updates per epoch match), steps = (start + extra) x MPU, num_epoch = the
               passes the stream needs (2), checkpoints every 20 updates, keep 2, the final update saved and kept;
  eval         eval_60k under the headline protocol 062355133fcc @ c2eeacf (AIME 2026 n=16, MATH-500 n=4, GSM8K-Platinum
               n=1) on the final checkpoint, us-east5-a v5p-32/16. runs/<experiment>/checkpoints.json lists the final
               checkpoint for the hard-math dev eval (controller/dev_eval.py MANIFEST_EXPERIMENTS).

  cooldown_bigsft.py make-recipe   write sft/recipe-bigsft-cooldown.json from the source (once the packed rows are counted);
                                   `run` does this itself, waiting until the count exists
  cooldown_bigsft.py labels        read-only: run, schedule, restore paths, source gate, eval label
  cooldown_bigsft.py register      Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  cooldown_bigsft.py candidates    dry run of the current phase's capacity step
  cooldown_bigsft.py run           the controller loop (systemd user unit gemma4-e4b-bigsft-cooldown.service)
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cooldown as cd  # noqa: E402

sweep, s60, ev = cd.sweep, cd.s60, cd.ev
EXP_DIR = sweep.HERE
SOURCE_RECIPE_PATH = EXP_DIR / 'sft' / 'recipe-bigsft-packed.json'
SOURCE_NAME = json.loads(SOURCE_RECIPE_PATH.read_text())['experiment']
SOURCE_DIR = EXP_DIR / 'runs' / SOURCE_NAME
RECIPE_PATH = EXP_DIR / 'sft' / 'recipe-bigsft-cooldown.json'
WORKER_DIR = HERE / 'cooldown_bigsft' / 'worker'
EXP = 'gemma4-e4b-bigsft-cooldown'
DECAY_FRACTION = 0.10   # of the source's updates per epoch (design: "about 10% of an epoch's updates")
FINAL_FRACTION = 0.1    # 3e-5 -> 3e-6
SHARD_MARGIN = 0.98     # supervise_packed.SHARD_MARGIN: the worker trains 98% of the counted packed rows
# supervise_bigsft.LAYOUTS (accelerator -> zone, layout): the branch trains on the source's pin, one of these
TRAIN_LAYOUTS = {'v5p-32': ('us-east5-a', 'fsdp16-pdbs2'), 'v6e-32': ('us-east5-b', 'fsdp32-pdbs1')}
EVAL_ZONE = 'us-east5-a'   # the headline eval stays on cooldown.py's EVAL_ACCELERATORS (v5p-32/16) in us-east5-a
# Chip-hour limit of the cooldown training (claim to close over this branch's training placements; the eval has its own
# state and is not counted). big-packed-sft-s3 (user 2026-12-02 "Yes, raise it"): ~199 updates on the 32-chip v6e-32 pin at
# ~3.9 updates per claimed chip-h is ~51 chip-h, plus the restore copy and setup.
# Claims stop at CLAIM_STOP_CHIP_HOURS and a live slice is left to finish (no hard release: cooldown.py's restore, finish
# grace and describe-failure paths make a release by name unsafe); CHIP_HOUR_CAP is the estimate the 15 chip-h room fits.
CHIP_HOUR_CAP = 70.0
CLAIM_STOP_CHIP_HOURS = 55.0
CHIPS = {'v5p-32': 16, 'v6e-32': 32}


def chip_hours(placements, now):
  total = 0.0
  for p in placements.values():
    end = p.get('closed') or now
    total += CHIPS.get(p.get('accelerator'), 32) * max(0.0, end - (p.get('claimed_at') or end)) / 3600   # unknown: the largest
  return total

_spec = importlib.util.spec_from_file_location('cooldown_schedule_bigsft', WORKER_DIR / 'cooldown_schedule.py')
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

# cooldown.py's settings for this branch (read by its functions and classes at call time). This rebinds cooldown.py's module
# globals for the whole interpreter: never import this module in a process that also runs the 26K cooldown (cooldown.py).
cd.cs = cs
cd.RECIPE_PATH = RECIPE_PATH
cd.WORKER_DIR = WORKER_DIR
cd.EXP = EXP
cd.RUN_DIR = EXP_DIR / 'runs' / EXP
cd.ACCELERATOR, cd.LAYOUT = 'v5p-32', 'fsdp16-pdbs2'
cd.OUTPUT = 'sft-packed'
cd.SOURCE_OVERRIDES = {}
cd.POOL_RUN = 'E4B-BIGSFT-COOLDOWN'
cd.TRAIN_UNIT, cd.EVAL_UNIT = 'e4bbigcool', 'e4bbigcooleval'
cd.CODE_FILES = (('run_sft.py', WORKER_DIR / 'run_sft.py'), ('cooldown_schedule.py', WORKER_DIR / 'cooldown_schedule.py'),
                 ('batch_checks.py', cd.BATCH_CHECKS), ('restore_checkpoint.py', cd.RESTORE_SCRIPT))
RUN_DIR = cd.RUN_DIR
# recipe keys that are the branch's own; every other key must equal the source's staged recipe
RECIPE_OWN_KEYS = frozenset({'experiment', 'status', 'epochs', 'max_epochs', 'optimizer_updates', 'lr_schedule', 'checkpoints',
                             'open', 'cooldown', 'note'})


def read_json(path):
  return json.loads(Path(path).read_text())


def source_state():
  return read_json(SOURCE_DIR / 'supervisor-state.json')


def source_recipe():
  """The recipe the source's hosts got (the data hash filled in)."""
  return read_json(SOURCE_DIR / 'recipe-staged.json')


def recipe_shared(recipe):
  return {k: v for k, v in recipe.items() if k not in RECIPE_OWN_KEYS}


# ------------------------------------------------------------------------------------------------ recipe
def build_recipe(src_recipe, state):
  """The branch recipe from the source's staged recipe and state (pure)."""
  rows = state.get('packed_rows_counted')
  if not (isinstance(rows, int) and rows > 0) or not state.get('data_sha256'):
    raise ValueError('the source has no packed-row count or data hash yet')
  pin = ((state.get('runs') or {}).get(SOURCE_NAME) or {}).get('pin')
  if not pin:
    raise ValueError('the source is not pinned to a layout yet')
  if TRAIN_LAYOUTS.get(pin.get('accelerator'), (None, None))[1] != pin.get('layout'):
    raise ValueError(f'source pin {pin} is not one of {TRAIN_LAYOUTS}')
  count = state.get('count') or {}
  if (count.get('accelerator'), count.get('layout'), count.get('packed_rows_counted')) != (pin['accelerator'], pin['layout'], rows):
    raise ValueError(f'source count {count.get("key")} ({count.get("packed_rows_counted")}) is not the pinned layout\'s ({pin})')
  if src_recipe.get('train_jsonl_sha256') != state['data_sha256']:
    raise ValueError('source staged recipe and state disagree on the data hash')
  per_epoch = int(rows * SHARD_MARGIN) // src_recipe['global_batch_size']
  decay = max(1, round(DECAY_FRACTION * per_epoch))
  r = dict(src_recipe)
  r.update(
      experiment=EXP,
      status=(f'big-packed-sft stage 3 cooldown branch (user 2026-12-02: "Yes, start stage 3"): restore {SOURCE_NAME} at the end '
              f'of epoch 1 (update {per_epoch}: params, Adam moments, MultiSteps state, step) and train {decay} more updates '
              f'(the next rows of the stream) with the LR cosine 3e-5 -> 3e-6, no warmup.'),
      epochs=-(-(per_epoch + decay) // per_epoch), max_epochs=src_recipe['max_epochs'], optimizer_updates=per_epoch + decay,
      lr_schedule=(f'the source run (3% warmup = {int(per_epoch * 0.03)} updates, then constant 3e-5) through update {per_epoch}, then '
                   f'cosine from 3e-5 to 3e-6 over the {decay} branch updates, no warmup; cooldown_bigsft/worker/cooldown_schedule.py '
                   "replaces MaxText's schedule in the optimizer"),
      checkpoints=(f'restored: the source run\'s step-{per_epoch} checkpoint copied into this run\'s checkpoint directory '
                   '(create-once, in-bucket, controller/cooldown/restore_checkpoint.py on a TPU host); then every 20 updates, keep '
                   f'the latest 2; the final update ({per_epoch + decay}) is saved and kept'),
      open=[],
      cooldown=dict(decided='user 2026-12-02: "Yes, start stage 3" (DESIGN-BIG-PACKED-SFT.md: cooldown branch from each epoch end)',
                    source_experiment=SOURCE_NAME, source_run=SOURCE_NAME, start_update=per_epoch, extra_updates=decay,
                    decay_updates=decay, final_fraction=FINAL_FRACTION, updates_per_epoch=per_epoch,
                    packed_rows_counted=rows, shard_margin=SHARD_MARGIN, accelerator=pin['accelerator'], layout=pin['layout'],
                    zone=TRAIN_LAYOUTS[pin['accelerator']][0], hosts=pin.get('hosts')))
  r.pop('note', None)
  cs.plan(r)   # validates
  return r


def make_recipe():
  r = build_recipe(source_recipe(), source_state())
  body = json.dumps(r, indent=1) + '\n'
  if RECIPE_PATH.exists():
    if RECIPE_PATH.read_text() != body:
      raise SystemExit(f'{RECIPE_PATH} exists with other content; another branch needs its own name')
    print(f'{RECIPE_PATH} already up to date')
  else:
    tmp = RECIPE_PATH.with_name(f'.{RECIPE_PATH.name}.tmp')
    tmp.write_text(body)
    tmp.replace(RECIPE_PATH)   # atomic: a crash never leaves a partial recipe that a restart would adopt
    print(f'wrote {RECIPE_PATH}')
  p = cs.plan(r)
  print(json.dumps({k: p[k] for k in ('per_epoch', 'start_update', 'extra_updates', 'total_updates', 'decay_start', 'epochs',
                                      'warmup')}), cs.run_name(SOURCE_NAME, p))


class WaitingForSource(ValueError):
  """The source has not counted its packed rows yet (retry later)."""


def wait_for_recipe(poll=600):
  """The unit starts before the source has counted its packed rows: write the recipe as soon as it can be made. While it
  waits it keeps supervisor-status.json fresh (phase WAITING_FOR_SOURCE_COUNT). It exits 2 (no systemd restart) when the
  source can no longer produce a count (count failures exhausted) or the source data disagree with each other."""
  while not RECIPE_PATH.exists():
    note = None
    try:
      state = source_state()
      pinned = ((state.get('runs') or {}).get(SOURCE_NAME) or {}).get('pin')
      if not (state.get('packed_rows_counted') and pinned):
        if state.get('count_blocked'):   # supervise_bigsft: count failed MAX_COUNT_FAILURES times on every layout
          sweep.log(f'source count failed on every layout ({state.get("count_failures_by")}); the cooldown cannot be planned. '
                    'Needs a human.')
          raise SystemExit(2)
        raise WaitingForSource('the source has no packed-row count for a pinned layout yet (pinned at its first update)')
      make_recipe()
    except (FileNotFoundError, WaitingForSource) as e:
      note = f'{type(e).__name__}: {e}'
    except (OSError, ValueError) as e:   # a source that cannot describe this branch (e.g. hash mismatch): stop for a human
      sweep.log(f'cannot write {RECIPE_PATH.name}: {type(e).__name__}: {e}. Needs a human.')
      raise SystemExit(2)
    if note:
      sweep.atomic(RUN_DIR / 'supervisor-status.json', dict(at=time.time(), experiment=EXP, phase='WAITING_FOR_SOURCE_COUNT',
                                                            progress=dict(completed=0, total=None), live_placements=0,
                                                            pool=f'waiting for {SOURCE_NAME} to count its packed rows: {note}'))
      sweep.log(f'waiting for the source\'s packed-row count to write {RECIPE_PATH.name}: {note}')
      time.sleep(poll)


# ------------------------------------------------------------------------------------------------ cooldown.py overrides
class Context(cd.Context):

  def run_spec(self):
    spec = super().run_spec()
    spec.update(checkpoint_every=self.recipe['checkpoint_every_updates'], keep=self.recipe['keep_resume_checkpoints'])
    return spec


def apply_layout(recipe):
  """Point cooldown.py's training globals at the source pin the recipe records (before any Context is built)."""
  c = recipe['cooldown']
  acc, lay, zone = c.get('accelerator'), c.get('layout'), c.get('zone')
  if TRAIN_LAYOUTS.get(acc) != (zone, lay):
    raise ValueError(f'recipe cooldown layout {acc} {lay} {zone} is not one of {TRAIN_LAYOUTS}')
  cd.ACCELERATOR, cd.LAYOUT, cd.ZONE = acc, lay, zone


def use_eval_zone():
  cd.ZONE = EVAL_ZONE


def load_context(path=None):
  raw = Path(path or RECIPE_PATH).read_bytes()
  recipe = json.loads(raw)
  apply_layout(recipe)
  return Context(recipe, raw)


def source_gate(ctx, state=None):
  """(open, note): open once the source run is DONE at start_update with the identity this branch assumes (read only)."""
  try:
    state = source_state() if state is None else state
    src_recipe = source_recipe()
  except (OSError, ValueError) as e:
    return False, f'waiting: source state or staged recipe unreadable ({type(e).__name__})'
  run = (state.get('runs') or {}).get(ctx.source_run)
  if not run:
    return False, f'REFUSED: {ctx.source_run} is not in the source state'
  p = ctx.plan
  stats = (state.get('prepare') or {}).get('stats') or {}
  counted = state.get('packed_rows_counted')
  want = dict(commit=cd.PIN, lr=p['peak'], epochs=p['source_epochs'], output=cd.OUTPUT, maxtext_overrides={},
              mpu=ctx.mpu, updates=p['start_update'], accelerator=cd.ACCELERATOR, layout=cd.LAYOUT, hosts=ctx.layout['processes'],
              rows=ctx.recipe['training_rows'], sha=ctx.recipe['train_jsonl_sha256'], data=ctx.recipe['train_jsonl'],
              per_epoch=p['per_epoch'], saved=True, mesh=cd.pinned_layout(),
              sweep={k: cd.pinned_sweep().get(k) for k in cd.SWEEP_LAUNCH_KEYS}, recipe=recipe_shared(src_recipe))
  pin = run.get('pin') or {}
  got = dict(commit=state.get('commit'), lr=run.get('lr'), epochs=run.get('epochs'), output=run.get('output'),
             maxtext_overrides=run.get('maxtext_overrides') or {}, mpu=run.get('mpu'), updates=run.get('updates'),
             accelerator=pin.get('accelerator'), layout=pin.get('layout'), hosts=pin.get('hosts'),
             rows=(stats.get('sft') or {}).get('rows'), sha=(stats.get('sha256') or {}).get('sft_train_jsonl'),
             data=src_recipe.get('train_jsonl'),
             per_epoch=int(counted * SHARD_MARGIN) // ctx.recipe['global_batch_size'] if isinstance(counted, int) else None,
             saved=str(p['start_update']) in str(run.get('save_steps') or '').split(','),
             mesh=ctx.layout, sweep={k: sweep.SWEEP.get(k) for k in cd.SWEEP_LAUNCH_KEYS}, recipe=recipe_shared(ctx.recipe))
  if run.get('status') != 'DONE':
    return False, f'waiting for {ctx.source_run} DONE at update {p["start_update"]} (now {run.get("status")} at {run.get("step")})'
  differ = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
  if differ:
    return False, f'REFUSED: {ctx.source_run} differs from what the branch assumes: {differ}'
  if (run.get('step') or 0) < p['start_update']:
    return False, f'waiting for {ctx.source_run} DONE at update {p["start_update"]} (now {run.get("status")} at {run.get("step")})'
  return True, f'{ctx.source_run} DONE at update {run.get("step")}'


cd.source_gate = source_gate


class Trainer(cd.Trainer):

  def updates_per_epoch(self, rows):
    return self.ctx.plan['per_epoch']

  def total_updates(self, per_epoch, epochs):
    if per_epoch != self.ctx.plan['per_epoch'] or epochs != self.ctx.plan['epochs']:
      raise RuntimeError(f'launch would train {per_epoch} x {epochs}, not the plan\'s {self.ctx.plan}')
    return self.ctx.plan['total_updates']

  def used_chip_hours(self):
    return chip_hours(self.state['placements'], time.time())

  def wants_slot(self):
    used = self.used_chip_hours()
    if used >= CLAIM_STOP_CHIP_HOURS:
      self.pool_note = f'{used:.1f} claimed chip-h >= {CLAIM_STOP_CHIP_HOURS} (cap {CHIP_HOUR_CAP}); not claiming. Needs the user.'
      return False
    return super().wants_slot()

  def capacity(self, dry=False):
    out = super().capacity(dry=dry)
    if self.used_chip_hours() >= CLAIM_STOP_CHIP_HOURS:
      self.wants_slot()   # its note says why nothing is claimed
    return out

  def write_status(self, life):
    super().write_status(life)   # the base total counts unpacked rows / 32 x epochs; the branch trains to N + D
    status = json.loads(sweep.STATUS_PATH.read_text())
    status['chip_hours'] = dict(claimed=round(self.used_chip_hours(), 2), claim_stop=CLAIM_STOP_CHIP_HOURS, cap=CHIP_HOUR_CAP)
    status['progress'] = dict(status.get('progress') or {}, total=self.ctx.plan['total_updates'])
    sweep.atomic(sweep.STATUS_PATH, status)

  def extra_env(self):
    env = super().extra_env()   # SFT_SAVE_STEPS = the final update
    env['SFT_PACKED_ROWS'] = str(int(self.ctx.recipe['cooldown']['packed_rows_counted'] * SHARD_MARGIN))
    return env


def register():
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  entry = dict(id=EXP, title=(f'Gemma 4 E4B big packed SFT, cooldown of {SOURCE_NAME} from epoch 1 (~10% of an epoch, '
                              'cosine 3e-5 -> 3e-6) + headline eval'),
               task_kind='training', portable_task=str(Path(__file__).resolve()),
               compatible_accelerators=list(dict.fromkeys([*TRAIN_LAYOUTS, *cd.EVAL_ACCELERATORS])), allowed_regions=[cd.REGION],
               artifact_buckets={cd.REGION: [cd.BUCKET]}, assigned_resource_ids=[],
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
      staging = registry.with_suffix('.yaml.bigsft-cooldown-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['train', 'eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=(
        f'User 2026-12-02: "Yes, start stage 3". Cooldown of {SOURCE_NAME} from its epoch-1 train state, +~10% of an epoch '
        f'with LR cosine 3e-5 -> 3e-6; on the source pin ({TRAIN_LAYOUTS}) after the source is DONE; bucket {cd.BUCKET}; '
        f'then the headline eval (protocol {cd.PROTOCOL_SHA[:12]}). Status: {RUN_DIR / "supervisor-status.json"}'))
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('action', choices=('make-recipe', 'labels', 'register', 'candidates', 'run'))
  args = ap.parse_args()
  if args.action == 'make-recipe':
    make_recipe()
    return
  if args.action == 'register':
    register()
    return
  if args.action == 'run':
    cd.acquire_lock(RUN_DIR / 'controller.lock')
    wait_for_recipe()
  ctx = load_context()
  if ctx.recipe.get('experiment') != EXP or ctx.source_run != SOURCE_NAME:
    raise SystemExit(f'{RECIPE_PATH} is not this branch\'s recipe')
  if args.action == 'labels':
    print(json.dumps(cd.describe(ctx), indent=1, default=str))
    return
  cd.configure_train(ctx)
  trainer = Trainer(ctx)
  if args.action == 'candidates':
    if trainer.training_done():
      use_eval_zone()
      cd.configure_eval(ctx)
      evaluator = cd.Evaluator(ctx)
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
  use_eval_zone()
  cd.configure_eval(ctx)
  evaluator = cd.Evaluator(ctx)
  if evaluator.state['evals'] and all(e['status'] == 'DONE' for e in evaluator.state['evals'].values()) and not evaluator.live():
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
  if failed:
    sweep.log(f'eval of {failed} FAILED {sweep.MAX_EVAL_FAILURES} times; see {sweep.STATE_PATH} history. Needs a human.')
    evaluator.write_status(evaluator.lifecycle())
    raise SystemExit(2)


if __name__ == '__main__':
  main()
