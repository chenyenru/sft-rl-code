"""rl_driver.saved_steps / describe_steps: the resume-point line logged before each OLMicro RL launch (user 2026-12-09).

The worker-0 command goes through the real path: rl_driver.remote -> run_group -> remote.sh sh -> `gcloud compute tpus
tpu-vm ssh --command=...`, with a fake `gcloud` first on PATH that runs the ssh command under bash and answers
`gcloud storage ls` from files. So the shell text, its quoting through --command and the `tail -1` are all tested, not
only the Python parse of the returned line.

  cd experiments/olmicro/tpu-parity/tools && python3 -I -m pytest -q test_saved_steps.py
"""
import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe_driver as pd  # noqa: E402
import rl_driver  # noqa: E402

BASE = 'gs://rebecca_east5/olmicro-label-budget/rl/run-a/checkpoints/actor'
NO_OBJECTS = 'ERROR: (gcloud.storage.ls) One or more URLs matched no objects.\n'

FAKE_GCLOUD = r'''#!/bin/bash
# fake gcloud: 'compute tpus tpu-vm ssh ... --command=CMD' runs CMD under bash (the TPU worker's shell);
# 'storage ls URL' prints $FAKE/dirs.txt (or marks.txt for a commit_success.txt pattern) and exits with its .rc file
if [ "$1" = compute ]; then
  for a in "$@"; do case $a in --command=*) cmd=${a#--command=};; --worker=*) echo "${a#--worker=}" >> "$FAKE/workers";; esac; done
  exec bash -c "$cmd"
fi
if [ "$1 $2" = "storage ls" ]; then
  echo "$3" >> "$FAKE/ls_args"
  case $3 in *commit_success.txt) f=marks;; *) f=dirs;; esac
  cat "$FAKE/$f.txt"; exit "$(cat "$FAKE/$f.rc")"
fi
exit 99
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
  bindir = tmp_path / 'bin'
  bindir.mkdir()
  g = bindir / 'gcloud'
  g.write_text(FAKE_GCLOUD)
  g.chmod(0o755)
  monkeypatch.setenv('PATH', f'{bindir}:{os.environ["PATH"]}')
  monkeypatch.setenv('FAKE', str(tmp_path))
  cj = tmp_path / 'claim.json'
  cj.write_text(json.dumps(dict(tpu='t', zone='us-east5-b', accelerator='v6e-32')))

  def set_(dirs='', dirs_rc=0, marks='', marks_rc=0):
    for name, text, rc in (('dirs', dirs, dirs_rc), ('marks', marks, marks_rc)):
      (tmp_path / f'{name}.txt').write_text(text)
      (tmp_path / f'{name}.rc').write_text(str(rc))
  set_.cj, set_.dir = cj, tmp_path
  return set_


def rows(*names):
  return ''.join(f'{BASE}/{n}\n' for n in names)


def test_finalized_and_unfinalized_steps(fake):
  fake(dirs=rows('12/', '3/', '13/', '14.orbax-checkpoint-tmp-99/', 'notes.txt'),
       marks=f'{BASE}/3/commit_success.txt\n{BASE}/12/commit_success.txt\n')
  steps = rl_driver.saved_steps(fake.cj, 'rebecca_east5', 'run-a')
  assert steps == dict(dirs=[3, 12, 13], marked=[3, 12])
  assert rl_driver.describe_steps(steps) == 'latest finalized step 12; unfinalized after it: 13 (dirs: 3 12 13)'
  ls = (fake.dir / 'ls_args').read_text().split()
  assert ls == [BASE + '/', BASE + '/*/commit_success.txt']   # the glob reached gcloud unexpanded
  assert (fake.dir / 'workers').read_text().split() == ['0']   # worker 0 only


def test_no_markers_at_all(fake):
  fake(dirs=rows('5/', '6/'), marks=NO_OBJECTS, marks_rc=1)
  steps = rl_driver.saved_steps(fake.cj, 'rebecca_east5', 'run-a')
  assert steps == dict(dirs=[5, 6], marked=[])
  assert rl_driver.describe_steps(steps).startswith('latest step directory 6, none with commit_success.txt')


def test_no_checkpoint_yet(fake):
  fake(dirs=NO_OBJECTS, dirs_rc=1)
  steps = rl_driver.saved_steps(fake.cj, 'rebecca_east5', 'run-a')
  assert steps == dict(dirs=[], marked=[])
  assert rl_driver.describe_steps(steps) == 'no checkpoint saved yet (starts at update 0)'
  assert (fake.dir / 'ls_args').read_text().split() == [BASE + '/']   # no marker listing


@pytest.mark.parametrize('kw', [dict(dirs='ERROR: permission denied\n', dirs_rc=1),
                                dict(dirs=rows('5/'), marks='ERROR: permission denied\n', marks_rc=1)])
def test_listing_failure_is_unknown(fake, kw):
  fake(**kw)
  steps = rl_driver.saved_steps(fake.cj, 'rebecca_east5', 'run-a')
  assert steps is None
  assert rl_driver.describe_steps(steps).startswith('unknown')


def test_unsafe_names_send_nothing(fake):
  fake()
  assert rl_driver.saved_steps(fake.cj, 'rebecca_east5', 'run;rm -rf x') is None
  assert rl_driver.saved_steps(fake.cj, 'bucket/x', 'run-a') is None
  assert not (fake.dir / 'ls_args').exists()


@pytest.mark.parametrize('rc,out', [(0, ''), (0, 'garbage'), (0, 'STEPS 3 x MARKED'), (0, 'STEPS_FAIL'),
                                    (0, 'STEPS 3'), (0, 'STEPS MARKED MARKED'), (0, 'STEPS ３ MARKED'),
                                    (0, 'STEPS 12345678901 MARKED'), (255, 'STEPS 3 MARKED 3'),
                                    (0, 'STEPS 5 MARKED 9'), (0, 'STEPS MARKED 9')])   # last two: the reads disagree
def test_bad_output_or_ssh_failure_is_unknown(monkeypatch, rc, out):
  monkeypatch.setattr(rl_driver, 'remote', lambda op, cj, cmd, hosts=1, timeout=600: (rc, out, ''))
  assert rl_driver.saved_steps('c.json', 'b', 'r') is None


def test_remote_exception_is_unknown(monkeypatch):
  def boom(*a, **k):
    raise RuntimeError('ssh timeout')
  monkeypatch.setattr(rl_driver, 'remote', boom)
  assert rl_driver.saved_steps('c.json', 'b', 'r') is None


def test_uses_run_group_with_the_short_timeout(monkeypatch):
  seen = []
  monkeypatch.setattr(rl_driver, 'run_group', lambda argv, timeout, **k: seen.append((argv[2], timeout)) or (0, 'STEPS MARKED', ''))
  assert rl_driver.saved_steps('c.json', 'b', 'r') == dict(dirs=[], marked=[])
  assert seen == [('sh', rl_driver.STEPS_TIMEOUT_S)]


def test_skipped_without_headroom(monkeypatch, tmp_path):
  """A finite cap too small for the listing: the driver logs 'not listed' and still launches."""
  logs, sh, rl = [], [], []

  def remote(op, cj, *args, hosts=1, timeout=600):
    if op == 'sh':
      sh.append(args)
    if op in ('rl', 'rl-staged'):
      rl.append(args)
    return {'stage': (0, 'STAGED 1G abcdefabcdef', ''), 'pipe': (0, 'started pipeline on 8 workers', ''),
            'status': (0, 'DONE: all 8 workers; ok', ''), 'rl': (0, 'started rl 0123456789abcdef on 8 workers', ''),
            'rl-stage': (0, 'PRESTAGED 0123456789abcdef', ''),
            'rl-staged': (0, 'started rl 0123456789abcdef on 8 workers', ''),
            'sh': (0, 'STEPS MARKED', '')}[op]
  monkeypatch.setattr(rl_driver, 'remote', remote)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: 'READY')
  monkeypatch.setattr(pd, 'remote', lambda op, cj, cmd, timeout=600: (0, 'RL_DONE run=R 1 ok', ''))
  monkeypatch.setattr(pd, 'log', logs.append)
  monkeypatch.setattr(pd, 'OUT', tmp_path)
  monkeypatch.setattr(rl_driver.time, 'sleep', lambda s: None)
  import argparse
  a = argparse.Namespace(run='R', num_batches=1, region='us-east5', data=pathlib.Path('/x.parquet'), max_target=17408,
                         task='math')
  claim = dict(accelerator='v6e-32', tpu='t', zone='us-east5-b')
  monkeypatch.setattr(rl_driver.time, 'time', lambda: 0.0)   # frozen first: release_reserve counts the claim's age
  reserve = lambda extra: 32 * (extra + rl_driver.release_reserve(0.0, 150)) / 3600   # noqa: E731
  launch = pd.POLL_S + 120 + 180 + 1800 + 3 * 180
  # enough for stage, setup and the launch's own check, and more than the listing's timeout alone (60 s), but less
  # than its reserve with run_group's drain (100 s): fails if the reserve drops back to the bare timeout
  spare = rl_driver.STEPS_TIMEOUT_S + 20
  assert rl_driver.STEPS_TIMEOUT_S < spare < rl_driver.STEPS_RESERVE_S
  cap = reserve(launch + spare)
  st = pd.State(tmp_path / 'state.json')
  rl_driver.drive(tmp_path, st, cap, claim, 'c', a, 0.0)
  assert sh == []
  assert any('resume point: not listed' in m for m in logs)
  assert len(rl) == 1   # the launch still happened
