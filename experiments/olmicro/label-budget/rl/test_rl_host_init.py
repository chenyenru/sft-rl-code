"""rl_host.sh's INIT_CKPT block (user 2026-12-12 'have another that does Math B=20k but starting fro the finished SFT
checkpoint'): without INIT_CKPT the trainer loads the converted base's 0/items as before (the trainer's values are
checked whole); with it, a run named *sftinit* loads gs://BUCKET/INIT_CKPT after a listing confirms it is readable (three
tries). Runs the real block, through the values line, against a fake gcloud.
  python3 -I -m pytest -q test_rl_host_init.py
"""
import json
import pathlib
import shlex
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
INIT = 'olmicro-label-budget/sft/olmicro27b-sft-b20k-lr4e-05/checkpoints/1872/model_params'
GS = 'gs:' + '//'
CKPT = GS + 'rebecca_east5/afterpretraining/olmicro-2.7b/base-maxtext-7a7826f1-unscanned'


def _run(tmp_path, run, init=None, gcloud_rc=0):
  """Returns (lines without RL_PHASE, the trainer's values dict or None, the fake gcloud's calls)."""
  lines = (HERE / 'rl_host.sh').read_text().splitlines()
  a = next(i for i, l in enumerate(lines) if l == 'init=${INIT_CKPT:-}')
  b = next(i for i in range(a, len(lines)) if lines[i].startswith('values=$(')) + 1   # through the trainer's values
  fake = tmp_path / 'bin'
  fake.mkdir(exist_ok=True)
  (fake / 'gcloud').write_text(f'#!/bin/bash\necho "$@" >> {tmp_path}/gcloud.calls\nexit {gcloud_rc}\n')
  (fake / 'gcloud').chmod(0o755)
  script = ('set -Euo pipefail\nfail() { echo "RL_FAIL $*"; exit 1; }\nsleep() { :; }\nbucket=rebecca_east5\n'
            'tok=/t d=/d nb=400 maxlen=17408\n'
            f'run={shlex.quote(run)}\nckpt={shlex.quote(CKPT)}\n' + '\n'.join(lines[a:b + 1]) +
            '\necho "ITEMS=$items"\necho "VALUES=$values"\n')
  env = {'PATH': f'{fake}:/usr/bin:/bin'}
  if init is not None:
    env['INIT_CKPT'] = init
  out = [l for l in subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True).stdout.splitlines()
         if not l.startswith('RL_PHASE')]
  values = next((json.loads(l[len('VALUES='):]) for l in out if l.startswith('VALUES=')), None)
  out = [l for l in out if not l.startswith('VALUES=')]
  calls = (tmp_path / 'gcloud.calls').read_text() if (tmp_path / 'gcloud.calls').exists() else ''
  return out, values, calls


def test_no_init_loads_the_base_as_before(tmp_path):
  out, values, calls = _run(tmp_path, 'olmicro27b-rlzero-b20k-e5-16k-20261208')
  assert out[-1] == f'ITEMS={CKPT}/0/items' and calls == ''
  assert values == dict(TOKENIZER='/t', BASE_CKPT=CKPT + '/0/items', PROMPTS='/d/prompts', DATA='/d/data/train.parquet',
                        RLDIR='/d', NUM_BATCHES='400', MAX_TARGET='17408', OUTPUT=GS + 'rebecca_east5/olmicro-label-budget/rl',
                        RUN_NAME='olmicro27b-rlzero-b20k-e5-16k-20261208', BUCKET='rebecca_east5')


def test_init_loads_the_item_in_this_bucket(tmp_path):
  out, values, calls = _run(tmp_path, 'olmicro27b-rl-sftinit-b20k-x', INIT)
  want = GS + 'rebecca_east5/' + INIT
  assert out[-1] == f'ITEMS={want}' and calls.split() == ['storage', 'ls', want + '/']
  assert values['BASE_CKPT'] == want and values['OUTPUT'] == GS + 'rebecca_east5/olmicro-label-budget/rl'


def test_unreadable_init_fails_after_three_tries(tmp_path):
  out, values, calls = _run(tmp_path, 'olmicro27b-rl-sftinit-b20k-x', INIT, gcloud_rc=1)
  assert out[-1].startswith('RL_FAIL init checkpoint') and 'not readable' in out[-1] and values is None
  assert len(calls.splitlines()) == 3


def test_init_needs_an_sftinit_run_and_the_reverse(tmp_path):
  assert _run(tmp_path, 'olmicro27b-rlzero-b20k-x', INIT)[0][-1].startswith('RL_FAIL init checkpoint')
  assert _run(tmp_path, 'olmicro27b-rl-sftinit-b20k-x')[0][-1].startswith('RL_FAIL run')
  assert _run(tmp_path, 'olmicro27b-rl-sftinit-b20k-x', '')[0][-1].startswith('RL_FAIL run')


def test_bad_init_paths_fail_before_any_listing(tmp_path):
  for bad in (GS + 'b/x', '/x', 'a/../b', 'a//b', 'a b', '-x', 'a;b'):
    out, values, calls = _run(tmp_path, 'olmicro27b-rl-sftinit-b20k-x', bad)
    assert out[-1].startswith('RL_FAIL init checkpoint') and calls == '' and values is None, bad
