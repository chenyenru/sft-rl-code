"""Each TPU host syncs its own offline W&B runs (user 2026-11-02): nothing is copied to the controller and the key never reaches a
command line, a TPU file or a message. The host shell is run here against a fake runtime python."""
import argparse
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import launch  # noqa: E402  pylint: disable=wrong-import-position

KEY = 'k' * 40
NODE = dict(tpu_name='tpu-test', zone='europe-west4-a')
REAL_RUN = subprocess.run


@pytest.fixture
def hosts(tmp_path, monkeypatch):
  runtime = tmp_path / 'runtime'
  (runtime / 'venv' / 'bin').mkdir(parents=True)
  py = runtime / 'venv' / 'bin' / 'python'
  py.write_text('#!/bin/bash\necho "$WANDB_API_KEY $*" >> "$CALLS"\nexit ${FAKE_SYNC_RC:-0}\n')
  py.chmod(0o755)
  run = tmp_path / 'run'
  off = run / 'wandb' / 'offline-run-1'
  off.mkdir(parents=True)
  (off / 'run-1.wandb').write_bytes(b'x' * 100)
  commands = []
  extra = {}

  def ssh(command, worker='all', timeout=900, check=True, stdin=None, identity=None):
    assert identity == NODE and not check
    commands.append(command)
    return REAL_RUN(['bash', '-c', command], input=stdin, capture_output=True, text=True,
                    env={'PATH': '/usr/bin:/bin', 'CALLS': str(tmp_path / 'calls'), **extra})

  monkeypatch.setattr(launch, 'RUN', str(run))
  monkeypatch.setattr(launch, 'identity', lambda: NODE)
  monkeypatch.setattr(launch.rl, 'RUNTIME', str(runtime))
  monkeypatch.setattr(launch.rl, 'HOSTS', 1, raising=False)
  monkeypatch.setattr(launch.rl, 'ssh', ssh)
  monkeypatch.setenv('WANDB_API_KEY', KEY)
  return argparse.Namespace(off=off, calls=tmp_path / 'calls', commands=commands, extra=extra, run=run, tmp=tmp_path)


def test_syncs_on_the_host_key_only_on_stdin(hosts, capsys):
  launch.cmd_sync_wandb(argparse.Namespace(run_dir=str(hosts.tmp)))
  line = hosts.calls.read_text()
  assert line.startswith(KEY + ' -m wandb sync --include-synced wandb/offline-run-1')
  assert not any(KEY in c or 'tar ' in c for c in hosts.commands)
  assert KEY not in capsys.readouterr().out
  assert not any(KEY.encode() in f.read_bytes() for f in hosts.run.rglob('*') if f.is_file())
  assert not (hosts.tmp / 'wandb-offline').exists()


def test_unchanged_run_not_uploaded_again(hosts):
  args = argparse.Namespace(run_dir=str(hosts.tmp))
  launch.cmd_sync_wandb(args)
  launch.cmd_sync_wandb(args)
  assert len(hosts.calls.read_text().splitlines()) == 1
  (hosts.off / 'run-1.wandb').write_bytes(b'x' * 200)
  launch.cmd_sync_wandb(args)
  assert len(hosts.calls.read_text().splitlines()) == 2


def test_failed_sync_reported_and_retried(hosts):
  hosts.extra['FAKE_SYNC_RC'] = '1'
  with pytest.raises(RuntimeError, match='failed 1'):
    launch.cmd_sync_wandb(argparse.Namespace(run_dir=str(hosts.tmp)))
  assert not (hosts.off / '.synced-size').exists()


def test_no_key_stops_before_any_ssh(hosts, monkeypatch, tmp_path):
  monkeypatch.delenv('WANDB_API_KEY')
  monkeypatch.setenv('HOME', str(tmp_path))
  with pytest.raises(RuntimeError, match='wandb login'):
    launch.cmd_sync_wandb(argparse.Namespace(run_dir=str(hosts.tmp)))
  assert not hosts.commands


def test_key_read_from_netrc(monkeypatch, tmp_path):
  monkeypatch.delenv('WANDB_API_KEY', raising=False)
  monkeypatch.setenv('HOME', str(tmp_path))
  (tmp_path / '.netrc').write_text(f'machine api.wandb.ai\n  login user\n  password {KEY}\n')
  (tmp_path / '.netrc').chmod(0o600)
  assert launch.wandb_api_key() == KEY


def test_lost_ssh_holds_then_falls_back():
  import supervisor  # pylint: disable=import-outside-toplevel
  lost, ok, sv = [{'ssh_error': 'refused'}, {'optimizer_step': 3}], [{'optimizer_step': 3}], {}
  assert supervisor.hold_for_lost_ssh(sv, lost, 1000) is True
  assert supervisor.hold_for_lost_ssh(sv, lost, 1000 + supervisor.SSH_LOST_SECONDS - 1) is True
  assert supervisor.hold_for_lost_ssh(sv, lost, 1000 + supervisor.SSH_LOST_SECONDS) is False
  assert supervisor.hold_for_lost_ssh(sv, ok, 2000) is False and 'ssh_lost_at' not in sv


def test_tpu_login_and_paths_do_not_depend_on_the_controller_account(monkeypatch):
  """A controller account other than rebecca (rc1254 on vis-della) still logs in as rebecca and finds runs staged under that home."""
  seen = []
  monkeypatch.setattr(launch.rl.subprocess, 'run', lambda cmd, **kw: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0, '', ''))
  launch.rl.ssh('true', worker=0, identity=NODE)
  assert 'rebecca@tpu-test' in seen[0] and 'tpu-test' not in seen[0]
  assert launch.rl.BASE == '/home/rebecca/qwen35-gsm8k-grpo'
  assert launch.rl.SSH_KEY == str(Path.home() / '.ssh/google_compute_engine')
