"""Batch-64 arm of the Codeforces SFT on europe-west4 v6e-8 (plan item codeforces-batch64).

Same data, worker and recipe as full_sft.py except global_batch_size 64 (561 updates instead of 279). Training uses
its region's bucket: outputs and the converted Gemma base checkpoint live in rebecca_europe_west4. On its first
European host, if that bucket lacks the base checkpoint, worker 0 converts it from Hugging Face with
runtime/convert_base.sh (create-once) before training. The training data is copied from this machine (into GCP: free),
as full_sft.py does. Nothing crosses regions.

  python3 full_sft_b64.py register | candidates | run
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_sft as cf  # noqa: E402

math, sweep = cf.math, cf.sweep
EXP = 'gemma4-e4b-openr1-codeforces-lowdata-sft-b64-euw4'
RUN = cf.MATH / 'runs' / EXP
ZONE, REGION, BUCKET = 'europe-west4-a', 'europe-west4', 'rebecca_europe_west4'
CKPT = f'gs://{BUCKET}/afterpretraining/gemma4-e4b/base-maxtext-11b8250e'
CONVERT_SCRIPT = cf.MATH / 'runtime' / 'convert_base.sh'
CONVERT_DEADLINE = 4 * 3600
MAX_CONVERT_FAILURES = 3


class Controller(cf.Controller):

  def capacity(self, dry=False):
    return math.Supervisor.capacity(self, dry=dry)   # no us-east5 named-slice path here

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if acc != 'v6e-8' or ident.get('zone') != ZONE:
      raise ValueError(f'refusing {acc} in {ident.get("zone")}: this arm runs only v6e-8 in {ZONE}')
    return math.Supervisor.claim(self, rid, ident, node_id, acc, [])

  # ---------------------------------------------------------------- base checkpoint in this region
  def base_ready(self):
    return self.state.get('base_ckpt', {}).get('status') == 'READY'

  def ckpt_exists(self, p):
    probe = f'gcloud storage ls {shlex.quote(CKPT + "/0/items/_CHECKPOINT_METADATA")} >/dev/null 2>&1 && echo YES || echo NO'
    return sweep.last_line(sweep.ssh(p, probe, 0, timeout=120, check=False)) == 'YES'

  def start_convert(self, p):
    remote = f'{sweep.HOST_BASE}/convert_base.sh'
    self.configure_worker(p, 0, CONVERT_SCRIPT, remote)
    unit = f'{sweep.UNIT}-convert'
    env = dict(REPO=self.src(), RUNTIME=sweep.RUNTIME, CKPT_PREFIX=CKPT, MODEL_REVISION=sweep.SWEEP['model_revision'],
               HOME=f'/home/{sweep.TPU_USER}')
    cmd = (f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
           + sweep.systemd_run(unit, ['bash', remote], env, f'{sweep.HOST_BASE}/convert.log', sweep.HOST_BASE))
    sweep.ssh(p, cmd, 0, timeout=180)
    self.state['base_ckpt'] = dict(self.state.get('base_ckpt', {}), status='RUNNING', session=p['session'], started_at=time.time())
    self.set_phase(p, 'CONVERT')
    sweep.log(f'{p["session"]} converting the Gemma base checkpoint into {CKPT}')

  def check_convert(self, p):
    unit = f'{sweep.UNIT}-convert'
    probe = (f'if systemctl is-active --quiet {unit}; then echo "RUNNING $(grep -o "CONVERT_PHASE=[a-z_]*" {sweep.HOST_BASE}/convert.log | tail -1)"; '
             f'elif grep -q CONVERT_READY {sweep.HOST_BASE}/convert.log; then echo READY; '
             f'else echo "STOPPED $(tail -c 800 {sweep.HOST_BASE}/convert.log | tr "\\n" " ")"; fi')
    st = sweep.last_line(sweep.ssh(p, probe, 0, timeout=120, check=False))
    if st.startswith('READY'):
      self.state['base_ckpt'] = dict(status='READY', at=time.time(), uri=CKPT)
      sweep.log(f'{p["session"]} base checkpoint ready in {CKPT}')
      self.set_phase(p, 'WAIT_PREPARE')
    elif st.startswith('STOPPED') or time.time() - p['phase_at'] > CONVERT_DEADLINE:
      failures = self.state['base_ckpt'].get('failures', 0) + 1
      self.state['base_ckpt'] = dict(status='FAILED' if failures >= MAX_CONVERT_FAILURES else 'PENDING', failures=failures,
                                     error=st[-800:], at=time.time())
      self.release(p, f'base checkpoint conversion failed ({failures}/{MAX_CONVERT_FAILURES}): {st[:200]}')

  def wants_slot(self):
    if self.state.get('base_ckpt', {}).get('status') == 'FAILED':
      self.pool_note = 'base checkpoint conversion failed 3 times; needs a look'
      return False
    return super().wants_slot()

  def drive(self, p):
    if not (p['phase'] == 'CONVERT' or (p['phase'] == 'WAIT_PREPARE' and not self.base_ready())):
      return super().drive(p)
    ok = self.slice_ok(p)
    if ok is None:
      self.observe(p, 'RUNNING', phase=p['phase'])
      return
    if not ok:
      self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
      return
    self.observe(p, 'RUNNING', phase=p['phase'])
    if p['phase'] == 'CONVERT':
      self.check_convert(p)
    elif self.ckpt_exists(p):
      self.state['base_ckpt'] = dict(status='READY', at=time.time(), uri=CKPT)
      sweep.log(f'{p["session"]} base checkpoint already in {CKPT}')
    else:
      self.start_convert(p)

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
  assert recipe['global_batch_size'] == 64 and recipe['output_prefix'].startswith(f'gs://{BUCKET}/'), 'not the European batch-64 recipe'
  name = recipe['experiment']
  math.RECIPE_PATH, math.RECIPE, math.NAME = recipe_path, recipe, name
  math.ZONE = ZONE
  math.TARGET_NAME = math.TARGET_RESOURCE = math.TARGET_OWNER = None
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = 'OPENR1-CODEFORCES-B64'   # not a pool run
  sweep.UNIT = 'e4bcfb64'
  sweep.POLL_EVERY = 60
  sweep.RECIPE = recipe
  sweep.RUN_DIR = RUN
  sweep.STATE_PATH = RUN / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN / 'supervisor-status.json'
  sweep.REGION, sweep.ZONES, sweep.BUCKET = REGION, [ZONE], BUCKET
  sweep.SWEEP = dict(sweep.SWEEP, prefix=recipe['output_prefix'].rsplit('/', 1)[0], base_checkpoint=CKPT, bucket=BUCKET)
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
  entry = dict(id=EXP, title='Gemma 4 E4B base · Open-R1 Codeforces · low-data SFT, batch-64 arm (europe-west4)',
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
  db.register_experiment_shards(EXP, ['sft'])
  db.set_experiment_lifecycle(EXP, 'ACTIVE', note=(
      f'User 2026-11-28: batch-64 arm of the Codeforces SFT ({recipe["optimizer_updates"]} updates), europe-west4 v6e-8 only. '
      f'Outputs and base checkpoint in {BUCKET}. Local status: {sweep.STATUS_PATH}'))
  print(f'Jobman ACTIVE: {EXP}')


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
    print(json.dumps(dict(pool=c.pool_note, verdicts=c.verdicts, base_ckpt=c.state.get('base_ckpt')), indent=1))
  else:
    c = Controller()
    c.save()
    c.run()


if __name__ == '__main__':
  main()
