"""Run only the 60K recipe using the existing Jobman registration."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import supervisor as sweep

RECIPE_PATH = sweep.HERE / 'sft' / 'recipe-60k-constant.json'
RECIPE = json.loads(RECIPE_PATH.read_text())
NAME = RECIPE['experiment']
ZONE = os.getenv('SFT60K_ZONE', 'us-east5-a')
TARGET_NAME = os.getenv('SFT60K_TPU_NAME')
TARGET_RESOURCE = os.getenv('SFT60K_RESOURCE')
TARGET_OWNER = os.getenv('SFT60K_ASSIGNED_EXPERIMENT')
PIN = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'
DATA_URI = f'{sweep.SWEEP["prefix"]}/data/openr1-math-sft-gemma-16384-seed0/sft/train.jsonl'
SOURCE = sweep.HERE / 'sft'
RUN_DIR = sweep.HERE / 'runs' / NAME


class Supervisor(sweep.Supervisor):
  def __init__(self):
    super().__init__()
    self.state['commit'] = PIN
    self.state['prepare'] = dict(status='READY', stats={
        'sft': {'rows': RECIPE['training_rows'], 'problems': RECIPE['training_rows']},
        'sha256': {'sft_train_jsonl': RECIPE['train_jsonl_sha256']},
    })

  def board(self):
    rows = super().board()
    if TARGET_RESOURCE:
      return [row for row in rows if row['resource_id'] == TARGET_RESOURCE]
    return rows

  def matches(self, rid, ident):
    return ident['zone'] == ZONE and (
        not TARGET_NAME or (rid == TARGET_RESOURCE and ident['tpu_name'] == TARGET_NAME))

  def probe_slot(self, rid, acc, central, allowed):
    owners = {sweep.EXPERIMENT_ID, TARGET_OWNER} if TARGET_RESOURCE and rid == TARGET_RESOURCE else {sweep.EXPERIMENT_ID}
    result = super().probe_slot(rid, acc, central, owners)
    if not isinstance(result, str) and not self.matches(rid, result[0]):
      return 'outside the authorized zone or named TPU'
    return result

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if not self.matches(rid, ident):
      raise ValueError('Cannot claim outside the authorized zone or named TPU')
    return super().claim(rid, ident, node_id, acc, [TARGET_OWNER] if TARGET_OWNER else [])

  def src(self):
    return f'{super().src()}-{NAME}'

  def data_path(self):
    return f'{sweep.HOST_BASE}/data/{NAME}/sft/train.jsonl'

  def configure_worker(self, p, worker, source, destination):
    contents = source.read_bytes()
    if len(contents) > 32_768:
      raise ValueError(f'Unexpectedly large worker configuration: {source.name}')
    digest = hashlib.sha256(contents).hexdigest()
    payload = base64.b64encode(contents).decode()
    path = shlex.quote(destination)
    temporary = shlex.quote(destination + '.staging')
    verify = f'echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status'
    verify_tmp = f'echo {shlex.quote(digest + "  " + destination + ".staging")} | sha256sum --check --status'
    sweep.ssh(p, f'set -e; if ! {verify}; then '
              f'echo {payload} | base64 -d > {temporary}; {verify_tmp}; mv {temporary} {path}; fi',
              worker)

  def stage(self, p):
    marker = DATA_URI.removesuffix('/sft/train.jsonl') + '/summary.json'
    ready = sweep.ssh(p, f'gcloud storage ls {shlex.quote(marker)}', 0, timeout=60, check=False)
    if ready.returncode:
      return False
    remote = f'{self.src()}/experiments/gemma4-e4b/openr1-sftrl/sft'
    inputs = (
        (RECIPE_PATH, f'{remote}/recipe.json'),
        (SOURCE / 'worker/run_sft.py', f'{remote}/worker/run_sft.py'),
        (SOURCE / 'worker/batch_checks.py', f'{remote}/worker/batch_checks.py'),
    )

    def stage_worker(worker):
      for source, destination in inputs:
        self.configure_worker(p, worker, source, destination)
      destination = self.data_path()
      digest = RECIPE['train_jsonl_sha256']
      command = (
          f'set -e; mkdir -p {shlex.quote(str(Path(destination).parent))}; '
          f'if ! echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status; then '
          f'gcloud storage cp {shlex.quote(DATA_URI)} {shlex.quote(destination + ".bucket-staging")}; '
          f'echo {shlex.quote(digest + "  " + destination + ".bucket-staging")} | sha256sum --check --status; '
          f'mv {shlex.quote(destination + ".bucket-staging")} {shlex.quote(destination)}; fi'
      )
      sweep.ssh(p, command, worker, timeout=900)

    sweep.per_host(p, stage_worker)
    return True

  def drive(self, p):
    if p['phase'] == 'WAIT_PREPARE' and self.state['prepare']['status'] == 'READY':
      live = self.slice_ok(p)
      if live is False:
        self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
      else:
        self.observe(p, 'RUNNING', phase=p['phase'])
        if live and self.stage(p):
          self.set_phase(p, 'READY')
      return
    return super().drive(p)


def main():
  if any((TARGET_NAME, TARGET_RESOURCE, TARGET_OWNER)) and not (TARGET_NAME and TARGET_RESOURCE):
    raise SystemExit('A specific TPU requires both SFT60K_TPU_NAME and SFT60K_RESOURCE')
  sweep.RECIPE = RECIPE
  sweep.RUNS = {NAME: dict(
      lr=RECIPE['learning_rate'], epochs=RECIPE['epochs'],
      checkpoint_every=RECIPE['checkpoint_every_updates'], keep=RECIPE['keep_resume_checkpoints'],
      output='sft-full', epoch_checkpoints=True,
  )}
  sweep.eval_labels = lambda: []
  sweep.ZONES = [ZONE]
  sweep.RUN_DIR = RUN_DIR
  sweep.STATE_PATH = RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN_DIR / 'supervisor-status.json'
  controller = Supervisor()
  if sys.argv[1:] == ['candidates']:
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  elif sys.argv[1:] == ['run']:
    controller.save()
    controller.run()
  else:
    raise SystemExit('Pass candidates or run')


if __name__ == '__main__':
  main()
