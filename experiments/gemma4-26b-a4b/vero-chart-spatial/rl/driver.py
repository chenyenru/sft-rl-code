#!/usr/bin/env python3
"""Controller-side driver for one Gemma 4 26B Vero RL attempt with images (the stage 3b gate, later the pilot) on one
us-east5 v5p-32.

It is the E4B RL-Zero driver (experiments/gemma4-e4b/openr1-sftrl/rl/zero/driver.py: the shared OLMicro RL driver with
Jobman claims, chip-hours counted across attempts, kill confirmation on every worker before release, preemption
retries that resume the same RUN_NAME, the idle-chip probe before staging and the open-claim checks), with:
  - this experiment's layout (rl/layouts.py: v5p-32, 4 workers, 16 chips billed) and region (us-east5, rebecca_east5,
    the only bucket with the converted base and the RL pool);
  - the launch step sent to rl/remote_rl.sh;
  - claims named vero-rl-<UTC time>-<pid>-<random>, filed under this run's own Jobman experiment, JOBMAN_EXPERIMENT
    below (the shared claim helper's default is the E4B supervisor's experiment); the driver passes it to the shared
    driver itself, and refuses a --jobman-experiment on the command line;
  - --data naming a launch file (launch.template.json: domain, base checkpoint, pool), not a parquet: the pool holds
    images and stays in the bucket.
  driver.py STAGE_DIR OUT_DIR --run NAME --num-batches N --data LAUNCH.json --max-target 17664|19456 --cap CHIP_HOURS
STAGE_DIR: a bundle from build_bundle.sh (the fork worktrees with the RL image code).

Nothing here has been run: stage 3b needs stage 0's converted base and the user's ready mark (../DESIGN.md).
"""
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
E4B = HERE.parents[3] / 'experiments/gemma4-e4b/openr1-sftrl/rl/zero/driver.py'

spec = importlib.util.spec_from_file_location('_e4b_rlzero_driver', E4B)
e4b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e4b)   # installs its probe, drive and kill wrappers on the shared rl_driver
rl_driver, pd = e4b.rl_driver, e4b.pd
for name in ('LAYOUT_HOSTS', 'remote', '_shared_remote', 'open_claim_ok', 'main', 'given'):
  if not hasattr(e4b, name):
    raise RuntimeError(f'the E4B RL-Zero driver has no {name}; update this wrapper')

LAYOUT_HOSTS = rl_driver._layout_hosts(HERE / 'layouts.py', '_vero_rl_layouts')   # pylint: disable=protected-access
if LAYOUT_HOSTS != {'v5p-32': 4}:
  raise RuntimeError(f'unexpected Vero RL layouts {LAYOUT_HOSTS}; the launch script stages for a 4-worker v5p-32')
# Everything the E4B wrapper set for its own experiment is replaced: accelerators, workers, region, claim names.
e4b.LAYOUT_HOSTS = LAYOUT_HOSTS            # open_claim_ok accepts only these accelerators
rl_driver.BUCKETS = {'us-east5': 'rebecca_east5'}
rl_driver.RL_ACCS = tuple(LAYOUT_HOSTS)
rl_driver.HOSTS.update(LAYOUT_HOSTS)
pd.CHIPS.update({'v5p-32': 16})
rl_driver.CLAIM_PREFIX = 'vero-rl'


def remote(op, claim_json, *args, hosts=1, timeout=600):
  """This experiment's launch for op 'rl'; every other op through the shared remote.sh."""
  if op != 'rl':
    return e4b._shared_remote(op, claim_json, *args, hosts=hosts, timeout=timeout)   # pylint: disable=protected-access
  return rl_driver.run_group(['bash', str(HERE / 'remote_rl.sh'), 'rl', str(claim_json), *args], timeout,
                             env=dict(os.environ, OLMICRO_HOSTS=str(hosts)))


rl_driver.remote = remote


# The Jobman experiment this run's claims are filed under, in the code, so that no launch can file Vero claims under
# another experiment by a typo or a reused command line. Registered by jobman_register.py (user 2026-12-13: "register a
# Jobman experiment for Vero RL") with lifecycle PAUSED: the claim helper refuses to claim under it until the stage 3b
# launch sets it ACTIVE (`jobman board experiment set-lifecycle gemma4-26b-a4b-vero-rl-20261213 active`).
JOBMAN_EXPERIMENT = 'gemma4-26b-a4b-vero-rl-20261213'


def e4b_experiment():
  """The E4B supervisor's Jobman experiment: the claim helper's default, which a Vero claim must not be filed under."""
  return json.loads((E4B.parents[2] / 'sft' / 'sweep.json').read_text())['experiment']


def experiment_args(argv):
  """['--jobman-experiment', JOBMAN_EXPERIMENT] for the shared driver. Refuses a --jobman-experiment in argv in any
  spelling argparse would accept (it takes abbreviations, and its last occurrence wins)."""
  flag = '--jobman-experiment'
  if any(len(x.split('=', 1)[0]) >= 3 and flag.startswith(x.split('=', 1)[0]) for x in argv):
    raise SystemExit(f'do not pass {flag}: this driver files its claims under JOBMAN_EXPERIMENT in driver.py')
  if not JOBMAN_EXPERIMENT:
    raise SystemExit('no Jobman experiment for Vero RL claims yet: register one (ACTIVE) and set JOBMAN_EXPERIMENT in '
                     'driver.py to its id')
  if JOBMAN_EXPERIMENT == e4b_experiment() or 'vero' not in JOBMAN_EXPERIMENT.lower():
    raise SystemExit(f'JOBMAN_EXPERIMENT {JOBMAN_EXPERIMENT} is not a Vero experiment')
  return [flag, JOBMAN_EXPERIMENT]


def main():
  # Stage 3b has no ready mark yet (../DESIGN.md), so this stops here until someone who has it says so explicitly.
  # The other thing that kept this from claiming (Codex c20261206-005943) is settled in the shared code since
  # 2026-12-06: a claim is filed under JOBMAN_EXPERIMENT (claim_slot.py claim2 --experiment), and the shared open-claim
  # recovery asks Jobman whether the claim is still this run's, under that experiment, before it sends anything to the
  # slice (probe_driver.open_claim_ours). What is left is registering the experiment (JOBMAN_EXPERIMENT above).
  if os.environ.get('VERO_RL_STAGE3B_READY') != 'user-ready-mark-given':
    raise SystemExit('driver.py does not claim yet: stage 3b needs the user\'s ready mark (see the comment in main()).')
  argv = sys.argv[1:]
  for flag, why in (('--data', 'a launch file (launch.template.json)'), ('--max-target', '17664 (chart) or 19456 (spatial)'),
                    ('--cap', 'the chip-hours authorized for this run, across all attempts')):
    if not e4b.given(argv, flag):
      raise SystemExit(f'{flag} is required: {why}')
  if e4b.given(argv, '--region') or e4b.given(argv, '--accs'):
    raise SystemExit('Vero RL runs on a us-east5 v5p-32 only; do not pass --region or --accs')
  sys.argv[1:] = argv + experiment_args(argv) + ['--region', 'us-east5', '--accs', 'v5p-32']
  return e4b.main()


if __name__ == '__main__':
  sys.exit(main())
