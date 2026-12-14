"""rl_driver.py --init-ckpt and remote.sh rl INIT (user 2026-12-12 'have another that does Math B=20k but starting fro the
finished SFT checkpoint'): a run named *sftinit* starts from a parameter item inside its own bucket; every other run
launches with exactly the old arguments. No TPU, no ssh: remote() and the TPU state are stubbed, and remote.sh's checks
run as an extracted block.
  python3 -I -m pytest -q test_rl_init_ckpt.py
"""
import json
import pathlib
import shlex
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position
from test_rl_driver_reward import OLD_ARGS, run_drive  # noqa: E402  pylint: disable=wrong-import-position

INIT = 'olmicro-label-budget/sft/olmicro27b-sft-b20k-lr4e-05/checkpoints/1872/model_params'
RUN = 'olmicro27b-rl-sftinit-b20k-e5-16k-20261212'
HAVE_CLAIM_SLOT = (pd.AN / 'claim_slot.py').exists()


@pytest.fixture(autouse=True)
def _restore_claim_prefix(monkeypatch):
  monkeypatch.setattr(rl_driver, 'CLAIM_PREFIX', rl_driver.CLAIM_PREFIX)


def test_launch_args_without_init_are_unchanged(monkeypatch, tmp_path):
  assert run_drive(monkeypatch, tmp_path, task='math', init_ckpt=None) == [('rl', OLD_ARGS, 8)]
  assert run_drive(monkeypatch, tmp_path, task='science', init_ckpt=None) == [('rl', OLD_ARGS + ('science',), 8)]


def test_init_goes_after_an_explicit_task(monkeypatch, tmp_path):
  assert run_drive(monkeypatch, tmp_path, task='math', init_ckpt=INIT) == [('rl', OLD_ARGS + ('math', INIT), 8)]
  assert run_drive(monkeypatch, tmp_path, init_ckpt=INIT) == [('rl', OLD_ARGS + ('math', INIT), 8)]   # no task attribute


def _argv(monkeypatch, tmp_path, run, init=None):
  data = tmp_path / 'p.parquet'
  data.write_bytes(b'')
  monkeypatch.setattr(sys, 'argv', ['rl_driver.py', str(tmp_path), str(tmp_path / 'out'), '--run', run, '--num-batches',
                                    '1', '--data', str(data), '--accs', 'v6e-32', '--cap', 'inf']
                      + (['--init-ckpt', init] if init is not None else []))


@pytest.mark.parametrize('run,init', [
    ('olmicro27b-rlzero-b20k-x', INIT),            # an init for a run not named *sftinit*
    (RUN, None),                                   # an *sftinit* run without one
    (RUN, 'gs://rebecca_east5/' + INIT),           # a URL, not a path inside the bucket
    (RUN, '/' + INIT), (RUN, 'a/../b'), (RUN, 'a//b'), (RUN, 'a b'), (RUN, ''), (RUN, '-x')])
def test_bad_init_or_run_name_refused(monkeypatch, tmp_path, run, init):
  _argv(monkeypatch, tmp_path, run, init)
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


def test_init_refused_under_a_wrapper_launch(monkeypatch, tmp_path):
  _argv(monkeypatch, tmp_path, RUN, INIT)
  monkeypatch.setattr(rl_driver, 'remote', lambda *a, **k: None)
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


def _stop_at_claim(monkeypatch):
  monkeypatch.setattr(pd, 'claim_one', lambda *a: (_ for _ in ()).throw(RuntimeError('stop here')))


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
def test_a_new_out_dir_records_its_init(monkeypatch, tmp_path):
  _argv(monkeypatch, tmp_path, RUN, INIT)
  _stop_at_claim(monkeypatch)
  assert rl_driver.main() == 3
  assert json.loads((tmp_path / 'out' / 'state.json').read_text())['init_ckpt'] == INIT
  assert rl_driver.main() == 3   # the same init again: accepted


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
def test_a_plain_run_keeps_its_state_file_as_before(monkeypatch, tmp_path):
  _argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-b20k-x')
  (tmp_path / 'out').mkdir()
  (tmp_path / 'out' / 'state.json').write_text('{"chip_hours": 3.0, "claims": 2, "open": null}')
  _stop_at_claim(monkeypatch)
  assert rl_driver.main() == 3
  assert 'init_ckpt' not in json.loads((tmp_path / 'out' / 'state.json').read_text())


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
@pytest.mark.parametrize('state', [
    '{"chip_hours": 0.0, "claims": 0, "open": null, "init_ckpt": "olmicro-label-budget/sft/other/model_params"}',
    '{"chip_hours": 1.0, "claims": 1, "open": null}',   # a plain run that has claimed: never adopted by an init run
])
def test_an_out_dir_never_changes_its_init(monkeypatch, tmp_path, state):
  _argv(monkeypatch, tmp_path, RUN, INIT)
  (tmp_path / 'out').mkdir()
  (tmp_path / 'out' / 'state.json').write_text(state)
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  assert rl_driver.main() == 2
  assert (tmp_path / 'out' / 'state.json').read_text() == state


@pytest.mark.skipif(not HAVE_CLAIM_SLOT, reason='no claim_slot.py here')
def test_a_plain_run_refuses_an_init_out_dir(monkeypatch, tmp_path):
  _argv(monkeypatch, tmp_path, 'olmicro27b-rlzero-b20k-x')
  (tmp_path / 'out').mkdir()
  state = json.dumps({'chip_hours': 0.0, 'claims': 0, 'open': None, 'init_ckpt': INIT})
  (tmp_path / 'out' / 'state.json').write_text(state)
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  assert rl_driver.main() == 2


def _remote_checks(run, *rest, bucket='rebecca_east5', zone='us-east5-b'):
  """remote.sh rl's argument checks (task through the init checks), as one extracted block with positional args."""
  lines = (HERE / 'remote.sh').read_text().splitlines()
  a = next(i for i, l in enumerate(lines) if l.strip() == 'task=${7:-math}')
  b = next(i for i in range(a, len(lines)) if 'needs an init checkpoint' in lines[i])
  body = '\n'.join(lines[a:b + 1])
  args = ' '.join(shlex.quote(x) for x in ('R0', '400', bucket, 'd.parquet', '17408', 'v6e-32') + rest)
  script = (f'set -Euo pipefail\nset -- {args}\nrun={shlex.quote(run)}\nbucket={shlex.quote(bucket)}\n'
            f'ZONE={shlex.quote(zone)}\n{body}\necho "OK init=$init task=$task"\n')
  return subprocess.run(['bash', '-c', script], capture_output=True, text=True).stdout.strip()


def test_remote_sh_init_bucket_must_be_the_tpus_region():
  assert _remote_checks(RUN, 'math', INIT, bucket='rebecca_central1').startswith('STAGE_FAIL init checkpoint in bucket')
  assert _remote_checks(RUN, 'math', INIT, bucket='rebecca_central1', zone='us-central1-b') == f'OK init={INIT} task=math'
  assert _remote_checks(RUN, 'math', INIT, zone='mars-north1-a').startswith('STAGE_FAIL init checkpoint in bucket')
  assert _remote_checks('olmicro27b-rlzero-b20k-x', bucket='rebecca_central1') == 'OK init= task=math'   # no init: as before


def test_remote_sh_checks():
  assert _remote_checks('olmicro27b-rlzero-b20k-x') == 'OK init= task=math'
  assert _remote_checks('olmicro27b-rlzero-science-x', 'science') == 'OK init= task=science'
  assert _remote_checks(RUN, 'math', INIT) == f'OK init={INIT} task=math'
  assert _remote_checks(RUN).startswith('STAGE_FAIL run')                              # needs one
  assert _remote_checks('olmicro27b-rlzero-b20k-x', 'math', INIT).startswith('STAGE_FAIL init')
  for bad in ('gs://b/x', '/x', 'a/../b', 'a//b', 'a b', '-x', 'a;b', '$(x)'):
    assert _remote_checks(RUN, 'math', bad).startswith('STAGE_FAIL bad init'), bad
