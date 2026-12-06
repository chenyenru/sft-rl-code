"""Register the big packed SFT (plan item big-packed-sft, stage 3) on the control board and in Jobman (ACTIVE).
User 2026-12-02: "Yes, start stage 3". Run with the Jobman venv; idempotent; backs up the board registry once before
the first change. It does not join the shared pool. Same code as register_trials.py, plus ACCELERATORS: the compatible
accelerators of the stage-3 entries, also updated on entries already registered (user 2026-12-02: "Yes, allow v6e-32").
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
    dict(entry=dict(id='gemma4-e4b-bigsft-packed',
                    title='Gemma 4 E4B · big packed SFT (187K big-sft-v1) · stage 3 epoch 1, constant 3e-5 (us-east5-a v5p-32 or us-east5-b v6e-32)',
                    task_kind='training', portable_task=str(EXP_DIR / 'controller' / 'supervise_bigsft.py'),
                    compatible_accelerators=['v5p-32', 'v6e-32'], allowed_regions=['us-east5'],
                    artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[], checkpoint_id=CKPT),
         shard='sft',
         note=('User 2026-12-02 (plan item big-packed-sft, "Yes, start stage 3"): packed SFT of E4B base on the 187,262-row '
               'big-sft-v1 set, epoch 1 at constant 3e-5 after 3% warmup; the cooldown branch and evals follow. Outputs '
               'rebecca_east5 gemma4-e4b-openr1-sftrl/sft-packed.')),
]


# experiment id -> compatible accelerators (the cooldown trains on the source's pin, and evaluates on v5p-32/16)
ACCELERATORS = {'gemma4-e4b-bigsft-packed': ['v5p-32', 'v6e-32'],
                'gemma4-e4b-bigsft-cooldown': ['v5p-32', 'v6e-32', 'v5p-16']}


def main():
  db = Database()
  with request_lock(db.root):
    path = default_registry_path(db)
    original = path.read_text()
    data = yaml.safe_load(original)
    added = [t['entry']['id'] for t in TRIALS if not any(e['id'] == t['entry']['id'] for e in data['experiments'])]
    data['experiments'] += [t['entry'] for t in TRIALS if t['entry']['id'] in added]
    changed = []
    for e in data['experiments']:
      want = ACCELERATORS.get(e['id'])
      if want and e.get('compatible_accelerators') != want:
        e['compatible_accelerators'] = list(want)
        changed.append(e['id'])
    if added or changed:
      BoardRegistry.model_validate(data)
      backup = path.with_name(f'control-board.yaml.bak-{time.strftime("%Y%m%d-%H%M%S")}-register-bigsft')
      backup.write_text(original)
      tmp = path.with_suffix('.yaml.bigsft-staging')
      tmp.write_text(yaml.safe_dump(data, sort_keys=False))
      tmp.replace(path)
      print('board: registered', added, '| accelerators updated', changed, '| backup', backup)
    else:
      print('board: already registered')
  for t in TRIALS:
    db.register_experiment_shards(t['entry']['id'], [t['shard']])
    db.set_experiment_lifecycle(t['entry']['id'], 'ACTIVE', note=t['note'])
    print('jobman: ACTIVE', t['entry']['id'])


if __name__ == '__main__':
  main()
