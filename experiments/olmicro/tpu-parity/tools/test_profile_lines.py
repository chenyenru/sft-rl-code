"""rl_driver.profile_lines: a decode-profile run's OLMICRO_PROFILE lines come back from worker 0's run log into result.txt
and driver.log (user 2026-12-11 'Yes, profile it'); other runs fetch nothing.

Through the real path (pd.remote -> remote.sh sh -> gcloud ssh --command), with a fake gcloud that runs the command
under bash with HOME pointing at a fake worker home.

  cd experiments/olmicro/tpu-parity/tools && python3 -I -m pytest -q test_profile_lines.py
"""
import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import probe_driver as pd  # noqa: E402
import rl_driver  # noqa: E402

FAKE_GCLOUD = r'''#!/bin/bash
if [ "$1" = compute ]; then
  for a in "$@"; do case $a in --command=*) cmd=${a#--command=};; esac; done
  echo "$cmd" >> "$FAKE/cmds"
  HOME=$FAKE/worker exec bash -c "$cmd"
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
  monkeypatch.setattr(rl_driver.time, 'sleep', lambda s: None)
  out = tmp_path / 'out'
  out.mkdir()
  monkeypatch.setattr(pd, 'OUT', out)
  (out / 'result.txt').write_text('RL_DONE run=x 0 config-ok\n')
  cj = tmp_path / 'claim.json'
  cj.write_text(json.dumps(dict(tpu='t', zone='us-east5-b', accelerator='v6e-32')))
  logdir = tmp_path / 'worker' / 'olmicro-parity' / 'work' / 'rl'
  logdir.mkdir(parents=True)
  return tmp_path, cj, logdir, out


def test_profile_lines_copied(fake):
  tmp, cj, logdir, out = fake
  run = 'olmicro27b-rlzero-profile-e5-20261211'
  (logdir / f'{run}.log').write_text('noise\nOLMICRO_PROFILE config tp=16\nI1211 x\nOLMICRO_PROFILE prod_b1 B=1 '
                                     + 'x' * 700 + '\n' + ''.join(f'OLMICRO_PROFILE l{i}\n' for i in range(5))
                                     + 'OLMICRO_PROFILE done\n')
  rl_driver.profile_lines(cj, run)
  res = (out / 'result.txt').read_text().splitlines()
  assert res[0] == 'RL_DONE run=x 0 config-ok' and res[1] == 'OLMICRO_PROFILE config tp=16'
  assert res[-1] == 'OLMICRO_PROFILE done' and len(res) == 1 + 8 and all(len(l) <= 500 for l in res)
  assert 'OLMICRO_PROFILE config tp=16' in (out / 'driver.log').read_text()
  assert len((tmp / 'cmds').read_text().splitlines()) == 1   # complete on the first read: no retry


def test_partial_readout_is_marked(fake):
  tmp, cj, logdir, out = fake
  run = 'olmicro27b-rlzero-profile-e5-20261211'
  (logdir / f'{run}.log').write_text(''.join(f'OLMICRO_PROFILE l{i}\n' for i in range(40)))   # cut at 24, no done line
  rl_driver.profile_lines(cj, run)
  res = (out / 'result.txt').read_text().splitlines()
  assert len(res) == 1 + 24 + 1 and res[-1].startswith('OLMICRO_PROFILE readout incomplete: 24 line(s) kept, no clean read with the done line;')
  assert len((tmp / 'cmds').read_text().splitlines()) == 2   # retried once


def test_missing_log_says_so(fake):
  tmp, cj, logdir, out = fake
  rl_driver.profile_lines(cj, 'olmicro27b-rlzero-profile-e5-20261211')
  assert (out / 'result.txt').read_text().splitlines()[-1].startswith('OLMICRO_PROFILE readout incomplete: 0 line(s) kept, no clean read with the done line;')


@pytest.mark.parametrize('run', ['olmicro27b-rlzero-b20k-e5-16k-20261208', 'x-profile-$(touch pwned)', 'a-profile- b'])
def test_other_runs_fetch_nothing(fake, run):
  tmp, cj, logdir, out = fake
  rl_driver.profile_lines(cj, run)
  assert not (tmp / 'cmds').exists() and not (tmp / 'pwned').exists()
  assert (out / 'result.txt').read_text() == 'RL_DONE run=x 0 config-ok\n'
