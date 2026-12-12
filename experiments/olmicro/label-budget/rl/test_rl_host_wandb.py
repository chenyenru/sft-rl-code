"""rl_host.sh's W&B block (user 2026-12-12 'in the future i want wandb logging'; 'Key file in each bucket' since Secret
Manager cannot be enabled): online with the key in the trainer's environment only when the run's regional bucket holds
olmicro-secrets/wandb-api-key, offline otherwise, and the key never printed or exported to other commands. Runs the
block itself (cut from rl_host.sh) under bash with a fake gcloud; no cloud call.

  python3 -I -m pytest -q test_rl_host_wandb.py
"""
import pathlib
import shlex
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent
KEY = 'fake-wandb-key-0123456789abcdef'
URI = 'gs://' + 'rebecca_east5/olmicro-secrets/wandb-api-key'


def _block():
  lines = (HERE / 'rl_host.sh').read_text().splitlines()
  a = next(i for i, l in enumerate(lines) if l.startswith('{ set +x; }'))
  b = next(i for i, l in enumerate(lines) if l.startswith('echo "OLMICRO_RL wandb '))
  return '\n'.join(lines[a:b + 1])


@pytest.fixture
def run_block(tmp_path):
  def go(gcloud_body, run='olmicro27b-rlzero-full-e5-16k-20261208', inherited=None, trace=False, inherited_wk=None):
    bindir = tmp_path / 'bin'
    bindir.mkdir(exist_ok=True)
    (bindir / 'gcloud').write_text('#!/bin/bash\necho "$*" >> "$CALLS"\n' + gcloud_body + '\n')
    (bindir / 'gcloud').chmod(0o755)
    # the trainer line passes the key as rl_host.sh does; another command afterwards must not see it
    script = ('set -Euo pipefail\n' + ('set -x\n' if trace else '') + 'run=' + shlex.quote(run) +
              '\nbucket=rebecca_east5\n' + _block() +
              '\nWANDB_API_KEY="$wk" bash -c \'env | grep -E "^WANDB_" | sort > "$ENVOUT"\'' +
              '\nenv | grep -cE "' + KEY + '|stale" > "$ENVOUT.other" || true\necho "mode=$wandb_mode"\n')
    env = dict(PATH=f'{bindir}:/usr/bin:/bin', CALLS=str(tmp_path / 'calls'), ENVOUT=str(tmp_path / 'env'))
    if inherited:
      env['WANDB_API_KEY'] = inherited
    if inherited_wk:
      env['wk'] = inherited_wk
    p = subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True, timeout=120, check=False)
    go.other = (tmp_path / 'env.other').read_text().strip() if (tmp_path / 'env.other').exists() else None
    childenv = dict(l.split('=', 1) for l in (tmp_path / 'env').read_text().splitlines()) if (tmp_path / 'env').exists() else {}
    return p, childenv, (tmp_path / 'calls').read_text() if (tmp_path / 'calls').exists() else ''
  return go


def test_online_when_the_key_object_is_readable(run_block):
  p, env, calls = run_block(f'printf "%s\\n" "{KEY}"')            # an uploaded file usually ends in a newline
  assert p.returncode == 0 and 'mode=online' in p.stdout
  assert env['WANDB_API_KEY'] == KEY
  assert KEY not in p.stdout and KEY not in p.stderr and KEY not in calls   # never printed or on a command line
  assert calls.strip() == f'storage cat {URI}'                     # this run's own regional bucket
  assert env['WANDB_RUN_ID'] == 'olmicro27b-rlzero-full-e5-16k-20261208' and env['WANDB_RESUME'] == 'allow'
  assert env['WANDB_CONSOLE'] == 'off' and env['WANDB_X_DISABLE_STATS'] == 'true'
  assert env['WANDB__DISABLE_META'] == 'true' and env['WANDB__SAVE_REQUIREMENTS'] == 'false'
  assert env['WANDB_INIT_TIMEOUT'] == '60'
  assert 'OLMICRO_RL wandb online run_id=olmicro27b-rlzero-full-e5-16k-20261208' in p.stdout
  assert run_block.other == '0'                                    # not exported to other commands


def test_key_not_traced_even_under_bash_x(run_block):
  p, env, _ = run_block(f'printf %s "{KEY}"', trace=True)
  assert 'mode=online' in p.stdout and env['WANDB_API_KEY'] == KEY
  assert KEY not in p.stdout and KEY not in p.stderr


def test_inherited_exported_wk_does_not_carry_the_key(run_block):
  p, env, _ = run_block(f'printf %s "{KEY}"', inherited_wk='stale')   # Codex c20261212-050801
  assert 'mode=online' in p.stdout and env['WANDB_API_KEY'] == KEY and run_block.other == '0'


def test_inherited_key_is_cleared_when_offline(run_block):
  p, env, _ = run_block('exit 1', inherited='stale-key-from-parent')
  assert 'mode=offline' in p.stdout and env.get('WANDB_API_KEY', '') == ''
  assert run_block.other == '0'


@pytest.mark.parametrize('body', ['echo "ERROR: NOT_FOUND" >&2; exit 1',   # not uploaded, no access
                                  'exit 0',                                # empty object
                                  'printf " \\n"',                         # whitespace only
                                  'read x'])                               # a prompt: stdin is /dev/null
def test_offline_otherwise(run_block, body):
  p, env, _ = run_block(body)
  assert p.returncode == 0 and 'mode=offline' in p.stdout and env.get('WANDB_API_KEY', '') == ''
  assert 'ERROR' not in p.stdout + p.stderr


def test_partial_output_then_failure_is_offline(run_block):
  p, env, _ = run_block(f'printf %s "{KEY}"; exit 1')               # pipefail: a failed read never counts
  assert 'mode=offline' in p.stdout and env.get('WANDB_API_KEY', '') == ''


def test_run_id_is_sanitized(run_block):
  _, env, _ = run_block('exit 1', run='a.b/c d')
  assert env['WANDB_RUN_ID'] == 'a-b-c-d'


def test_the_trainer_line_uses_the_chosen_mode():
  text = (HERE / 'rl_host.sh').read_text()
  assert 'WANDB_MODE=$wandb_mode WANDB_DIR=$work/$run' in text and 'WANDB_MODE=offline WANDB_DIR' not in text
  assert text.count('WANDB_API_KEY="$wk" OLMICRO_RL_RECIPE=') == 1 and 'export WANDB_API_KEY' not in text
  assert 'set -x' not in text and 'xtrace' not in text and 'secretmanager' not in text
