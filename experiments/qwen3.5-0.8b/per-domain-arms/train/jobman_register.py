#!/usr/bin/env python3
"""Register the Jobman experiment that the Qwen3.5-0.8B training claims are filed under (train/driver.py JOBMAN_EXPERIMENT).

    /home/chenyenru/.venvs/jobman-v4/bin/python jobman_register.py            register; prints one line
    /home/chenyenru/.venvs/jobman-v4/bin/python jobman_register.py --check    prints what is registered

An adaptation of experiments/gemma4-26b-a4b/vero-chart-spatial/rl/jobman_register.py (its safe order: under
Jobman's board request lock, the lifecycle first, then the board row after a backup of the board). Only ENTRY, NOTE and
the staging file name differ. The lifecycle is set ACTIVE at registration (user 2026-12-18: "start the runs
immediately"; TRAINING-PLAN.md), so claims can be filed under it at once.
"""
import os
import sys
import time
from pathlib import Path

EXPERIMENT = 'qwen35-08b-per-domain-train-20261218'
HERE = Path(__file__).resolve().parent
ENTRY = dict(
    id=EXPERIMENT,
    title='Qwen3.5-0.8B (post-trained) per-domain study, training arms: gate, smokes, SFT and RL runs (train/driver.py)',
    task_kind='training',
    portable_task=str(HERE / 'driver.py'),
    compatible_accelerators=['v6e-8', 'v6e-32'],   # train/layouts_q35.py: a v6e-8, or a v6e-32's worker 0 as 4 chips
    allowed_regions=['us-east5'],
    artifact_buckets={'us-east5': ['rebecca_east5']},
    assigned_resource_ids=[],
    checkpoint_id='Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17',
)
LIFECYCLE = 'ACTIVE'   # user 2026-12-18: 'start the runs immediately'
NOTE = 'Qwen3.5-0.8B per-domain training (track T); ACTIVE: user 2026-12-18 "start the runs immediately"'


def write_durably(path, text):
  with open(path, 'w', encoding='utf-8') as f:
    f.write(text)
    f.flush()
    os.fsync(f.fileno())


def board_row(data):
  return next((r for r in data['experiments'] if r['id'] == EXPERIMENT), None)


def main(argv):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  if argv not in ([], ['--check'], ['--update']):
    raise SystemExit('usage: jobman_register.py [--check|--update]')
  db = Database()
  registry = default_registry_path(db)
  if argv == ['--check']:
    row = board_row(yaml.safe_load(registry.read_text()))
    life = db.experiment_states().get(EXPERIMENT)
    print(f'Jobman: {EXPERIMENT} board_row={row is not None} lifecycle={life["lifecycle"] if life is not None else None}')
    return 0
  with request_lock(db.root):
    original = registry.read_text()
    data = yaml.safe_load(original)
    row = board_row(data)
    static = [k for k in ENTRY if k != 'assigned_resource_ids']   # the claim helper fills assigned_resource_ids
    if argv == ['--update'] and row is None:
      raise SystemExit(f'--update: {EXPERIMENT} is not on the board; register it first (no arguments)')
    widen = (argv == ['--update'] and row is not None
             and {k: row.get(k) for k in static if k != 'compatible_accelerators'}
             == {k: ENTRY[k] for k in static if k != 'compatible_accelerators'}
             and set(row['compatible_accelerators']) < set(ENTRY['compatible_accelerators']))
    if widen:   # --update: only adds accelerators to the existing row (backup first, as for a new row)
      row['compatible_accelerators'] = list(ENTRY['compatible_accelerators'])
      BoardRegistry.model_validate(data)
      backup = registry.with_name(registry.name + f'.bak-{time.strftime("%Y%m%d%H%M%S")}-{EXPERIMENT}-accs')
      write_durably(backup, original)
      staging = registry.with_suffix('.yaml.q35t-staging')
      write_durably(staging, yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
      dir_fd = os.open(registry.parent, os.O_RDONLY)
      try:
        os.fsync(dir_fd)
      finally:
        os.close(dir_fd)
      print(f'Jobman: {EXPERIMENT} accelerators now {row["compatible_accelerators"]} (backup {backup.name})')
      return 0
    if row is not None and {k: row.get(k) for k in static} != {k: ENTRY[k] for k in static}:
      raise SystemExit(f'{EXPERIMENT} is already on the board with other settings; check it by hand: {row}')
    if row is None:
      data['experiments'].append(dict(ENTRY))
      BoardRegistry.model_validate(data)   # refuses a duplicate id or a TPU assigned twice before anything is written
    # the lifecycle before the row: a reader that sees the row must never see it without PAUSED
    if db.experiment_states().get(EXPERIMENT) is None:
      db.set_experiment_lifecycle(EXPERIMENT, LIFECYCLE, note=NOTE)
    if row is None:
      backup = registry.with_name(registry.name + f'.bak-{time.strftime("%Y%m%d%H%M%S")}-{EXPERIMENT}')
      write_durably(backup, original)
      staging = registry.with_suffix('.yaml.q35t-staging')
      write_durably(staging, yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
      dir_fd = os.open(registry.parent, os.O_RDONLY)
      try:
        os.fsync(dir_fd)
      finally:
        os.close(dir_fd)
      board = f'added (backup {backup.name})'
    else:
      board = 'already there'
  life = db.experiment_states()[EXPERIMENT]['lifecycle']
  print(f'Jobman: {EXPERIMENT} board row {board}; lifecycle {life}')
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
