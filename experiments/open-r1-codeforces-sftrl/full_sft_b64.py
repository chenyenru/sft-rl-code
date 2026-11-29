"""Batch-64 arm of the Codeforces SFT on us-east5 v6e-8 (plan item codeforces-batch64).

Same data, worker, recipe, base checkpoint and bucket as full_sft.py (rebecca_east5) except global_batch_size 64 (561
updates instead of 279). Its outputs go to its own run folder under the batch-128 run's output prefix (the run name
differs). It uses full_sft.py's controller (any us-east5 zone, v6e-8 only) without that run's named-slice path.

History: queued 2026-11-28 on europe-west4 v6e-8 as gemma4-e4b-openr1-codeforces-lowdata-sft-b64-euw4. It never claimed a
slice or wrote to rebecca_europe_west4. On 2026-11-29 the user moved it to us-east5 ("Yes, move it"), so nothing crosses
regions. `register` adds this Jobman experiment and marks the European one ABANDONED. The training data is copied from
this machine (into GCP: free), as in full_sft.py.

  ~/.venvs/jobman-v4/bin/python full_sft_b64.py register   # needs the jobman package
  python3 full_sft_b64.py candidates | run
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_sft as cf  # noqa: E402

math, sweep = cf.math, cf.sweep
EXP = 'gemma4-e4b-openr1-codeforces-lowdata-sft-b64'
OLD_EXP = 'gemma4-e4b-openr1-codeforces-lowdata-sft-b64-euw4'
RUN = cf.MATH / 'runs' / EXP
REGION, BUCKET = 'us-east5', 'rebecca_east5'


class Controller(cf.Controller):

  def capacity(self, dry=False):
    return math.Supervisor.capacity(self, dry=dry)   # full_sft's named slice was authorized for the batch-128 run only

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if acc != 'v6e-8' or not ident.get('zone', '').startswith(f'{REGION}-'):
      raise ValueError(f'refusing {acc} in {ident.get("zone")}: this arm runs only v6e-8 in {REGION}')
    return sweep.Supervisor.claim(self, rid, ident, node_id, acc, [])

  def run(self):
    sweep.log(f'Starting {EXP}')
    try:
      while True:
        try:
          self.tick()
          if self.all_done() and not self.live():
            sweep.jobman('lifecycle', experiment=EXP, state='COMPLETED',
                         note=f'Completed all {sweep.RECIPE["optimizer_updates"]} batch-64 Codeforces SFT updates in {REGION}.')
            self.write_status('COMPLETED')
            return
        except Exception as exc:  # pylint: disable=broad-except
          sweep.log(f'Controller tick failed: {type(exc).__name__}: {exc}')
        time.sleep(sweep.TICK)
    finally:
      if self.agent:
        self.agent.close()


def configure():
  recipe_path = RUN / 'recipe.json'
  recipe = json.loads(recipe_path.read_text())
  base = json.loads((cf.RUN / 'recipe.json').read_text())
  assert recipe['global_batch_size'] == 64 and recipe['output_prefix'].startswith(f'gs://{BUCKET}/'), 'not the us-east5 batch-64 recipe'
  assert (recipe['output_prefix'], recipe['base_checkpoint']) == (base['output_prefix'], base['base_checkpoint']), \
      'output prefix and base checkpoint must match the batch-128 run'
  assert recipe['experiment'] != base['experiment'], 'the run name must differ from the batch-128 run (shared output prefix)'
  assert sweep.REGION == REGION and sweep.BUCKET == BUCKET and all(z.startswith(f'{REGION}-') for z in sweep.ZONES)
  # The supervisor loads f'{SWEEP["base_checkpoint"]}/0/items' (supervisor.py, load_parameters_path); the recipe field is a record.
  assert f'{sweep.SWEEP["base_checkpoint"]}/0/items' == recipe['base_checkpoint'] and recipe['base_checkpoint'].startswith(f'gs://{BUCKET}/'), \
      'the base checkpoint MaxText loads must be the recipe one, in this region'
  name = recipe['experiment']
  math.RECIPE_PATH, math.RECIPE, math.NAME = recipe_path, recipe, name
  math.TARGET_NAME = math.TARGET_RESOURCE = math.TARGET_OWNER = None
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = 'OPENR1-CODEFORCES-B64'   # not a pool run
  sweep.UNIT = 'e4bcfb64'
  sweep.POLL_EVERY = 60
  sweep.RECIPE = recipe
  sweep.RUN_DIR = RUN
  sweep.STATE_PATH = RUN / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN / 'supervisor-status.json'
  sweep.SWEEP = dict(sweep.SWEEP, prefix=recipe['output_prefix'].rsplit('/', 1)[0])
  sweep.RUNS = {name: dict(lr=recipe['learning_rate'], epochs=recipe['epochs'], checkpoint_every=recipe['checkpoint_every_updates'],
                           keep=recipe['keep_resume_checkpoints'], output='sft', epoch_checkpoints=True)}
  sweep.eval_labels = lambda: []
  return recipe


def register(recipe):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  entry = dict(id=EXP, title='Gemma 4 E4B base · Open-R1 Codeforces · low-data SFT, batch-64 arm (us-east5)',
               task_kind='training', portable_task=str(Path(__file__).resolve()), compatible_accelerators=['v6e-8'],
               allowed_regions=[REGION], artifact_buckets={REGION: [BUCKET]}, assigned_resource_ids=[],
               checkpoint_id=f'google/gemma-4-E4B@{recipe["model_revision"]}')
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(row['id'] == EXP for row in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      RUN.mkdir(parents=True, exist_ok=True)
      (RUN / 'control-board.before-register.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.cfb64-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  # Each lifecycle step runs once, so a rerun finishes a partial registration without undoing a later PAUSED or COMPLETED.
  # Read before register_experiment_shards, which creates an ACTIVE lifecycle row when none exists.
  states = sweep.jobman('lifecycles', experiments=[EXP, OLD_EXP])
  db.register_experiment_shards(EXP, ['sft'])
  if states.get(EXP) is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=(
        f'User 2026-11-29: batch-64 arm of the Codeforces SFT ({recipe["optimizer_updates"]} updates) moved from europe-west4 '
        f'({OLD_EXP}, never placed) to us-east5 v6e-8. Outputs and base checkpoint in {BUCKET}. Local status: {sweep.STATUS_PATH}'))
    print(f'Jobman ACTIVE: {EXP}')
  else:
    print(f'Jobman {EXP} already {states[EXP]}; left as is')
  if states.get(OLD_EXP) == 'ACTIVE':
    db.set_experiment_lifecycle(OLD_EXP, 'ABANDONED', note=f'User 2026-11-29: moved to us-east5 as {EXP} before its first step.')
    print(f'Jobman ABANDONED: {OLD_EXP}')


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('action', choices=('register', 'candidates', 'run'))
  a = ap.parse_args()
  recipe = configure()
  digest = hashlib.sha256((cf.RUN / 'train.jsonl').read_bytes()).hexdigest()
  if digest != recipe['train_jsonl_sha256']:
    raise SystemExit('Local Codeforces training data checksum mismatch')
  if a.action == 'register':
    register(recipe)
  elif a.action == 'candidates':
    c = Controller()
    c.capacity(dry=True)
    print(json.dumps(dict(pool=c.pool_note, verdicts=c.verdicts), indent=1))
  else:
    c = Controller()
    c.save()
    c.run()


if __name__ == '__main__':
  main()
