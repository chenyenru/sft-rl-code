"""Register the packing isolation test and the packed 60K trial on the control board and in Jobman (ACTIVE).
User 2026-11-28: "have all of these ready to run and in the us-east5-a queue and europe-west". Run with the Jobman
venv; idempotent; backs up the board registry once before the first change. Neither joins the shared pool.
"""
import json
from pathlib import Path
import time

import yaml
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database

EXP_DIR = Path(__file__).resolve().parents[1]
SWEEP = json.loads((EXP_DIR / 'sft' / 'sweep.json').read_text())
CKPT = f'google/gemma-4-E4B@{SWEEP["model_revision"]}'
TRIALS = [
    dict(entry=dict(id='gemma4-e4b-packing-isolation-test',
                    title='Gemma 4 E4B · MaxText packed-SFT isolation test + packed-row count (side job)',
                    task_kind='inference', portable_task=str(EXP_DIR / 'controller' / 'packing_test_job.py'),
                    compatible_accelerators=['v5p-8', 'v6e-8'], allowed_regions=['us-east5', 'europe-west4'],
                    artifact_buckets={'us-east5': ['rebecca_east5'], 'europe-west4': ['rebecca_europe_west4']},
                    assigned_resource_ids=[], checkpoint_id=CKPT),
         shard='test',
         note=('User 2026-11-28 (plan item packing-isolation-test): one run of sft/tools/packing_test.py on a us-east5-a v5p-8 '
               'or europe-west4-a v6e-8, whichever frees first; random-init weights, no bucket, inputs uploaded from the controller. '
               f'Result: {EXP_DIR}/runs/packing-isolation-test/result.json')),
    dict(entry=dict(id='gemma4-e4b-openr1-sft60k-packed-trial',
                    title='Gemma 4 E4B · OpenR1-Math 60K SFT · packed-rows trial (1 epoch, us-east5-a v5p)',
                    task_kind='training', portable_task=str(EXP_DIR / 'controller' / 'supervise_packed.py'),
                    compatible_accelerators=['v5p-128', 'v5p-64', 'v5p-32', 'v5p-16', 'v5p-8'], allowed_regions=['us-east5'],
                    artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[], checkpoint_id=CKPT),
         shard='sft',
         note=('User 2026-11-28 (plan item packed-60k-trial): packed variant of the 60K recipe, 32 packed rows per update, 1 epoch; '
               'claims nothing until the packing isolation test passes. Outputs gs://rebecca_east5/gemma4-e4b-openr1-sftrl/sft-packed.')),
]


def main():
  db = Database()
  with request_lock(db.root):
    path = default_registry_path(db)
    original = path.read_text()
    data = yaml.safe_load(original)
    added = [t['entry']['id'] for t in TRIALS if not any(e['id'] == t['entry']['id'] for e in data['experiments'])]
    if added:
      data['experiments'] += [t['entry'] for t in TRIALS if t['entry']['id'] in added]
      BoardRegistry.model_validate(data)
      backup = path.with_name(f'control-board.yaml.bak-{time.strftime("%Y%m%d-%H%M%S")}-register-trials')
      backup.write_text(original)
      tmp = path.with_suffix('.yaml.trials-staging')
      tmp.write_text(yaml.safe_dump(data, sort_keys=False))
      tmp.replace(path)
      print('board: registered', added, '| backup', backup)
    else:
      print('board: already registered')
  for t in TRIALS:
    db.register_experiment_shards(t['entry']['id'], [t['shard']])
    db.set_experiment_lifecycle(t['entry']['id'], 'ACTIVE', note=t['note'])
    print('jobman: ACTIVE', t['entry']['id'])


if __name__ == '__main__':
  main()
