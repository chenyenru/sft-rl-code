#!/usr/bin/env python3
"""Register the Jobman experiment that Vero RL claims are filed under (driver.py JOBMAN_EXPERIMENT).

    /home/chenyenru/.venvs/jobman-v4/bin/python jobman_register.py            register; prints one line
    /home/chenyenru/.venvs/jobman-v4/bin/python jobman_register.py --check    prints what is registered (changes no
                                                                               experiment; Jobman's Database() may still
                                                                               update its own local metadata)

The same steps as the other launchers' registration (base-eval/launcher/supervisor.py cmd_register,
olmicro/label-budget/sft/supervise_sft.py register), in the safe order: under Jobman's board request lock, first give
the experiment its lifecycle if it has none, then add its row to the control board (the YAML registry) if it has none,
after writing a backup of the board beside it. Board readers take no lock and read a registered experiment without a
lifecycle as ACTIVE, so the row is published only once PAUSED is recorded (Codex c20261213-012300). Appending a row
changes the board's hash, so an assignment preview someone made just before needs to be made again. Nothing else changes: no shard (the claim helper registers one per claim), no assigned TPU, no capacity
hold touched.

The lifecycle is PAUSED: the experiment exists but owns nothing and runs nothing, so no other run's slot rule and no
harness check sees an idle ACTIVE experiment. The claim helper refuses to claim under it until it is ACTIVE. When stage
3b has the user's ready mark, the launch sets it ACTIVE (`jobman board experiment set-lifecycle EXPERIMENT active`) and
adds the harness entry. A second run of this script changes nothing.
"""
import os
import sys
import time
from pathlib import Path

EXPERIMENT = 'gemma4-26b-a4b-vero-rl-20261213'
HERE = Path(__file__).resolve().parent
ENTRY = dict(
    id=EXPERIMENT,
    title='Gemma 4 26B-A4B base, RL from the base with images on Vero chart and spatial prompts (stage 3, rl/driver.py)',
    task_kind='training',
    portable_task=str(HERE / 'driver.py'),
    compatible_accelerators=['v5p-32'],           # layouts.py
    allowed_regions=['us-east5'],                 # driver.py: us-east5 only (the converted base and the pool are there)
    artifact_buckets={'us-east5': ['rebecca_east5']},
    assigned_resource_ids=[],
    checkpoint_id='google/gemma-4-26B-A4B@24548b62aa021d562695c04aaf7758a1ea47990b',
)
LIFECYCLE = 'PAUSED'
NOTE = 'Vero RL with images (stage 3); registered for its claims, PAUSED until stage 3b has the ready mark'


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
  if argv not in ([], ['--check']):
    raise SystemExit('usage: jobman_register.py [--check]')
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
    if row is not None and {k: row.get(k) for k in ENTRY} != ENTRY:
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
      staging = registry.with_suffix('.yaml.vero-rl-staging')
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
