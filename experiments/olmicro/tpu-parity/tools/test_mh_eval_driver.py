"""mh_eval_driver.py and remote.sh evalmh without a TPU: drive() with remote.sh and the TPU state stubbed, main()'s
checks and the arguments it hands rl_driver.main, the multi-host kill, and remote.sh evalmh's guards and launch fold
with a fake gcloud on PATH (no ssh, nothing staged).
  cd experiments/olmicro/tpu-parity/tools && uv run --no-project --with pytest python -I -m pytest -q test_mh_eval_driver.py
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_driver as ed  # noqa: E402  pylint: disable=wrong-import-position
import mh_eval_driver as md  # noqa: E402  pylint: disable=wrong-import-position
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver as rd  # noqa: E402  pylint: disable=wrong-import-position

CKPT = 'gs://rebecca_central1/olmicro-label-budget/sft/olmicro27b-sft-science-lr3e-05/checkpoints/248/model_params'
OUT = 'gs://rebecca_central1/olmicro-label-budget/eval/mh/sft-science-ep2'


def stub(monkeypatch, tmp_path, status_eval='DONE: all 8 workers; x', states=None, shall_done=True):
  calls = []
  states = list(states or [])

  def remote(op, cj, *args, hosts=1, timeout=600):
    calls.append((op, args, hosts))
    if op == 'status':
      return 0, ('DONE: all 8 workers; ok' if args[0] == 'pipeline' else status_eval), ''
    if op == 'shall':
      if 'EVAL_(DONE|FAIL)' in args[0] and shall_done:
        return 0, '@@W w-3 \n@@W w-0 EVAL_DONE label=L {"aime26":"1.0"}\n', ''
      return 0, '@@W w-0 diag line\n', ''
    return {'stage': (0, 'STAGED 1G abcdefabcdef', ''), 'pipe': (0, 'started pipeline on 8 workers', ''),
            'evalmh': (0, 'started evalmh 0123456789abcdef on 8 workers', '')}[op]
  monkeypatch.setattr(rd, 'remote', remote)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: states.pop(0) if states else 'READY')
  monkeypatch.setattr(pd, 'log', lambda msg: None)
  monkeypatch.setattr(pd, 'OUT', tmp_path)
  monkeypatch.setattr(md.time, 'sleep', lambda s: None)
  monkeypatch.setattr(md, 'E', dict(label='L', ckpt=CKPT, out=OUT))
  return calls


def drive(tmp_path, acc='v6e-32'):
  st = pd.State(tmp_path / 'state.json')
  return md.drive(tmp_path, st, float('inf'), dict(accelerator=acc, tpu='t', zone='us-central1-b'), 'c',
                  argparse.Namespace(), 0.0)


def test_drive_done(monkeypatch, tmp_path):
  calls = stub(monkeypatch, tmp_path)
  assert drive(tmp_path) == 'done'
  assert all(h == 8 for _, _, h in calls)
  launch = [a for op, a, _ in calls if op == 'evalmh']
  assert launch == [('L', CKPT, OUT, str(ed.NO_CAP_DEADLINE_S))]
  assert (tmp_path / 'result.txt').read_text().startswith('EVAL_DONE label=L ')


def test_drive_refuses_single_host(monkeypatch, tmp_path):
  calls = stub(monkeypatch, tmp_path)
  assert drive(tmp_path, acc='v6e-8') == 'fail' and calls == []


def test_drive_fail_vs_lost(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path, status_eval='FAIL: worker w-2: EVAL_FAIL x')
  assert drive(tmp_path) == 'fail'
  assert 'diag line' in (tmp_path / 'result.txt').read_text()
  # a peer's failure seen before the TPU state changes: preempted on the second gone check -> lost
  # (tpu_state calls: 2 polls (pipeline, evalmh), then the gone checks)
  stub(monkeypatch, tmp_path, status_eval='FAIL: worker w-2: x', states=['READY', 'READY', 'READY', 'PREEMPTED'])
  assert drive(tmp_path) == 'lost'


def test_drive_done_without_eval_done_line_fails(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path, shall_done=False)
  assert drive(tmp_path) == 'fail'


def test_main_checks_and_argv(monkeypatch, tmp_path):
  seen = {}
  monkeypatch.setattr(rd, 'main', lambda: seen.update(argv=list(sys.argv), drive=rd.drive, kill=rd.KILL,
                                                       prefix=rd.CLAIM_PREFIX) or 0)
  for attr in ('drive', 'KILL', 'CLAIM_PREFIX', 'time'):
    monkeypatch.setattr(rd, attr, getattr(rd, attr))
  base = ['x', str(tmp_path), str(tmp_path / 'o'), '--label', 'sft-science-lr3e-05-ep2', '--ckpt', CKPT, '--eval-out', OUT]
  monkeypatch.setattr(sys, 'argv', base)
  assert md.main() == 0
  assert seen['drive'] is md.drive and seen['kill'] == md.MH_KILL and seen['prefix'] == 'olmicro-evalmh'
  a = seen['argv']
  assert a[a.index('--region') + 1] == 'us-central1' and a[a.index('--accs') + 1] == 'v6e-32'
  assert a[a.index('--run') + 1] == 'evalmh' and a[a.index('--cap') + 1] == 'inf'
  for bad in (['--accs', 'v6e-8'], ['--region', 'us-east5'], ['--cap', 'nan']):
    monkeypatch.setattr(sys, 'argv', base + bad)
    with pytest.raises(SystemExit):
      md.main()


def test_kill_targets_the_evalmh_session():
  assert 'evalmh.sid' in md.MH_KILL and 'logs/eval.sid' not in md.MH_KILL
  assert ed.EVAL_KILL.count('[o]lmicro_eval[.]py all') == 1   # the source string the replacement relies on


def fake_gcloud(tmp_path):
  bindir = tmp_path / 'bin'
  bindir.mkdir(exist_ok=True)
  g = bindir / 'gcloud'
  g.write_text("#!/usr/bin/env python3\nimport os, re, sys\n"
               "open(os.environ['FAKE_GCLOUD_LOG'], 'a').write(repr(sys.argv[1:]) + '\\n')\n"
               "cmd = next((x[len('--command='):] for x in sys.argv if x.startswith('--command=')), '')\n"
               "m = re.search(r'echo started evalmh ([0-9a-f]{16})', cmd)\n"
               "n = int(os.environ.get('FAKE_WORKERS', '8'))\n"
               "[print(f'@@W w-{i} started evalmh {m.group(1)}') for i in range(n)] if m else None\n")
  g.chmod(0o755)
  return bindir


def remote_sh(tmp_path, acc, hosts, *args, workers=8):
  claim = tmp_path / f'claim-{acc}.json'
  claim.write_text(json.dumps(dict(tpu='t', zone='us-central1-b', accelerator=acc)))
  env = dict(os.environ, PATH=f"{fake_gcloud(tmp_path)}:{os.environ['PATH']}", FAKE_GCLOUD_LOG=str(tmp_path / 'g.log'),
             OLMICRO_HOSTS=str(hosts), FAKE_WORKERS=str(workers))
  env.pop('OLMICRO_EVAL_DATA', None)
  return subprocess.run(['bash', str(HERE / 'remote.sh'), 'evalmh', str(claim), *args], env=env, capture_output=True,
                        text=True, timeout=120, check=False)


def test_remote_evalmh_guards(tmp_path):
  t = tmp_path
  r = remote_sh(t, 'v6e-32', 1, 'L', CKPT, OUT, '600')
  assert r.returncode == 1 and 'OLMICRO_HOSTS=8' in r.stdout
  r = remote_sh(t, 'v6e-8', 8, 'L', CKPT, OUT, '600')
  assert r.returncode == 1 and "not 'v6e-8'" in r.stdout
  r = remote_sh(t, 'v6e-32', 8, 'L', CKPT.replace('central1', 'east5'), OUT, '600')
  assert r.returncode == 1 and 'is not in gs://rebecca_central1' in r.stdout
  assert not (t / 'g.log').exists()   # nothing reached gcloud


def test_remote_evalmh_launch_folds_eight_workers(tmp_path):
  r = remote_sh(tmp_path, 'v6e-32', 8, 'L', CKPT, OUT, '600')
  assert r.returncode == 0, r.stdout + r.stderr
  assert r.stdout.strip().startswith('started evalmh ') and r.stdout.strip().endswith(' on 8 workers')
  log = (tmp_path / 'g.log').read_text()
  assert log.count('--worker=all') == 3 and 'mh_eval.py' in log and 'olmicro_eval.py' in log
  assert 'mh_eval.py all' in log and 'logs/evalmh.lock' in log and 'xla-cache/evalmh' in log
  assert 'RUN_NAME=olmicro-evalmh-L' in log


def test_remote_evalmh_launch_needs_all_workers(tmp_path):
  r = remote_sh(tmp_path, 'v6e-32', 8, 'L', CKPT, OUT, '600', workers=7)
  assert r.returncode == 1 and r.stdout.startswith('EVALMH_LAUNCH_FAIL 7 of 8')


def test_drive_dead_session_fails(monkeypatch, tmp_path):
  calls = stub(monkeypatch, tmp_path, status_eval='running: 0 of 8 done; x')
  orig = rd.remote

  def remote(op, cj, *args, hosts=1, timeout=600):
    if op == 'shall' and args[0] == md.LIVE_CMD:
      return 0, '@@W w-0 DEAD 30\n' + ''.join(f'@@W w-{i} ALIVE 30\n' for i in range(1, 8)), ''
    return orig(op, cj, *args, hosts=hosts, timeout=timeout)
  monkeypatch.setattr(rd, 'remote', remote)
  assert drive(tmp_path) == 'fail'
  assert (tmp_path / 'result.txt').read_text().startswith("EVALMH_DEAD workers ['w-0']")
  assert calls


def test_drive_mute_workers_fail(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path, status_eval='running: ssh rc 255 (5 of 8 workers answered, 0 done)')
  assert drive(tmp_path) == 'fail'


def test_drive_reads_result_at_the_cap(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path, status_eval='running: 0 of 8 done; x')
  st = pd.State(tmp_path / 'state.json')
  used = iter([0.0] * 8 + [1e9] * 100)
  monkeypatch.setattr(st, 'used', lambda now=None: next(used))
  r = md.drive(tmp_path, st, 1e6, dict(accelerator='v6e-32', tpu='t', zone='us-central1-b'), 'c',
               argparse.Namespace(), 0.0)
  # kept, but 'cap': rl_driver.main confirms the kill on all workers before the release
  assert r == 'cap' and (tmp_path / 'result.txt').read_text().startswith('EVAL_DONE label=L ')


def test_main_refuses_foreign_open_claim(monkeypatch, tmp_path):
  out = tmp_path / 'o'
  out.mkdir()
  (out / 'state.json').write_text(json.dumps(dict(chip_hours=0, claims=1, open=dict(name='olmicro-rl-x', chips=32, t0=0))))
  monkeypatch.setattr(rd, 'main', lambda: 0)
  monkeypatch.setattr(sys, 'argv', ['x', str(tmp_path), str(out), '--label', 'L', '--ckpt', CKPT, '--eval-out', OUT])
  with pytest.raises(SystemExit):
    md.main()
  (out / 'state.json').write_text(json.dumps(dict(chip_hours=0, claims=1, open=dict(name='olmicro-evalmh-x', chips=32, t0=0))))
  for attr in ('drive', 'KILL', 'CLAIM_PREFIX', 'time'):
    monkeypatch.setattr(rd, attr, getattr(rd, attr))
  assert md.main() == 0


def test_drive_stalled_eval_fails(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path, status_eval='running: 0 of 8 done; x')
  orig = rd.remote

  def remote(op, cj, *args, hosts=1, timeout=600):
    if op == 'shall' and args[0] == md.LIVE_CMD:
      return 0, ''.join(f'@@W w-{i} ALIVE {md.STALL_LIMIT_S + 5 + i}\n' for i in range(8)), ''
    return orig(op, cj, *args, hosts=hosts, timeout=timeout)
  monkeypatch.setattr(rd, 'remote', remote)
  assert drive(tmp_path) == 'fail'
  assert (tmp_path / 'result.txt').read_text().startswith('EVALMH_STALLED')


def test_drive_slow_setup_fails(monkeypatch, tmp_path):
  calls = stub(monkeypatch, tmp_path)
  orig = rd.remote
  monkeypatch.setattr(rd, 'remote', lambda op, cj, *a, hosts=1, timeout=600: (
      (0, 'running: 3 of 8 done; x', '') if op == 'status' else orig(op, cj, *a, hosts=hosts, timeout=timeout)))
  t = iter(range(0, 10 ** 7, 600))
  monkeypatch.setattr(md.time, 'time', lambda: next(t))
  assert drive(tmp_path) == 'fail' and not [c for c in calls if c[0] == 'evalmh']


def test_one_driver_per_out_dir(monkeypatch, tmp_path):
  import fcntl
  out = tmp_path / 'o'
  out.mkdir()
  monkeypatch.setattr(rd, 'main', lambda: 0)
  monkeypatch.setattr(sys, 'argv', ['x', str(tmp_path), str(out), '--label', 'L', '--ckpt', CKPT, '--eval-out', OUT])
  with open(out / md.DRIVER_LOCK, 'w') as f:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with pytest.raises(SystemExit):
      md.main()


def test_protocol_change_blocks_the_launch(monkeypatch, tmp_path):
  import hashlib
  calls = stub(monkeypatch, tmp_path)
  monkeypatch.setattr(md, 'E', dict(label='L', ckpt=CKPT, out=OUT, protocol_sha12='000000000000'))
  monkeypatch.delenv('OLMICRO_EVAL_DATA', raising=False)
  assert drive(tmp_path) == 'fail' and not [c for c in calls if c[0] == 'evalmh']
  assert (tmp_path / 'result.txt').read_text().startswith('EVALMH_PROTOCOL_CHANGED')
  good = hashlib.sha256((HERE.parents[1] / 'label-budget' / 'eval' / 'protocol.json').read_bytes()).hexdigest()[:12]
  monkeypatch.setattr(md, 'E', dict(label='L', ckpt=CKPT, out=OUT, protocol_sha12=good))
  assert md.protocol_mismatch() == ''
