"""score_driver.py and remote_score.sh without a TPU: drive() with remote.sh, the launch script and the TPU state stubbed;
the argument checks; the score kill; remote_score.sh's guards and launch fold with a fake gcloud on PATH (no ssh,
nothing staged).
  cd experiments/olmicro/tpu-parity/tools && uv run --no-project --with pytest python -I -m pytest -q test_score_driver.py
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
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver as rd  # noqa: E402  pylint: disable=wrong-import-position
import score_driver as sd  # noqa: E402  pylint: disable=wrong-import-position

PREFIX = 'gs://rebecca_central1/olmicro-label-budget/eval/0123456789ab-v6e32/L'


def stub(monkeypatch, tmp_path, status_score='DONE: all 8 workers; x', states=None, shall_done=True, launch_ok=True):
  calls = []
  states = list(states or [])

  def remote(op, cj, *args, hosts=1, timeout=600):
    calls.append((op, args, hosts))
    if op == 'status':
      return 0, ('DONE: all 8 workers; ok' if args[0] == 'pipeline' else status_score), ''
    if op == 'shall':
      if 'SCORES' in args[0] and '^SCORES(_FAIL)?' in args[0] and shall_done:
        return 0, '@@W w-3 \n@@W w-0 SCORES label=L {"aime26":{"ent":0.5,"open_bits":1.2,"ppl":1.9,"kl":0.03,"cut":3}}\n', ''
      return 0, '@@W w-0 diag line\n', ''
    return {'stage': (0, 'STAGED 1G abcdefabcdef', ''), 'pipe': (0, 'started pipeline on 8 workers', '')}[op]

  def run_group(cmd, timeout, env=None):
    calls.append(('launch', tuple(cmd[2:]), int(env['OLMICRO_HOSTS'])))
    return (0, 'started score 0123456789abcdef on 8 workers', '') if launch_ok else (1, 'SCORE_LAUNCH_FAIL 7 of 8', '')
  monkeypatch.setattr(rd, 'remote', remote)
  monkeypatch.setattr(rd, 'run_group', run_group)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: states.pop(0) if states else 'READY')
  monkeypatch.setattr(pd, 'log', lambda msg: None)
  monkeypatch.setattr(pd, 'OUT', tmp_path)
  monkeypatch.setattr(sd.time, 'sleep', lambda s: None)
  monkeypatch.setattr(sd, 'E', dict(label='L', prefix=PREFIX, max_score_tokens=16384, deadline_s=14400))
  return calls


def drive(tmp_path, acc='v6e-32', cap=float('inf')):
  st = pd.State(tmp_path / 'state.json')
  return sd.drive(tmp_path, st, cap, dict(accelerator=acc, tpu='t', zone='us-central1-b'), 'c', argparse.Namespace(),
                  0.0)


def test_drive_done(monkeypatch, tmp_path):
  calls = stub(monkeypatch, tmp_path)
  assert drive(tmp_path) == 'done'
  assert all(h == 8 for _, _, h in calls)
  launch = [a for op, a, _ in calls if op == 'launch']
  assert launch == [(str(pd.AN / 'claim-c.json'), 'L', PREFIX, '14400', '16384')]
  assert [a[0] for op, a, _ in calls if op == 'status'] == ['pipeline', 'score']
  assert (tmp_path / 'result.txt').read_text().startswith('SCORES label=L ')


def test_drive_refuses_single_host(monkeypatch, tmp_path):
  calls = stub(monkeypatch, tmp_path)
  assert drive(tmp_path, acc='v6e-8') == 'fail' and calls == []


def test_drive_failures(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path, status_score='FAIL: worker w-2: SCORES_FAIL x')
  assert drive(tmp_path) == 'fail'
  assert 'diag line' in (tmp_path / 'result.txt').read_text()
  stub(monkeypatch, tmp_path, status_score='FAIL: worker w-2: x', states=['READY', 'READY', 'READY', 'PREEMPTED'])
  assert drive(tmp_path) == 'lost'
  stub(monkeypatch, tmp_path, shall_done=False)   # DONE markers but no SCORES line
  assert drive(tmp_path) == 'fail'
  calls = stub(monkeypatch, tmp_path, launch_ok=False)
  assert drive(tmp_path) == 'fail' and not any(op == 'status' and a[0] == 'score' for op, a, _ in calls)


def test_drive_cap_before_anything_is_spent(monkeypatch, tmp_path):
  calls = stub(monkeypatch, tmp_path)
  # room for staging and setup, not for a 4 h job on 32 chips: nothing is staged
  assert drive(tmp_path, cap=60.0) == 'cap' and calls == []
  calls = stub(monkeypatch, tmp_path)
  assert drive(tmp_path, cap=sd.job_chip_hours(14400, sd.time.time()) + 1) == 'done' and calls   # just enough
  # a retry whose earlier claims used most of the cap: refused before staging
  st = pd.State(tmp_path / 'state2.json')
  monkeypatch.setattr(st, 'used', lambda: 200.0)
  calls = stub(monkeypatch, tmp_path)
  assert sd.drive(tmp_path, st, 250.0, dict(accelerator='v6e-32', tpu='t', zone='us-central1-b'), 'c',
                  argparse.Namespace(), 0.0) == 'cap' and calls == []


def test_truncated_or_foreign_scores_line_is_not_done(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path)
  good = '{"ent":0.5,"open_bits":1.2,"ppl":1.9,"kl":0.03,"cut":3}'
  assert sd.scores_ok('SCORES label=L {"aime26":' + good + ',"math500":' + good + '}')
  for bad in ('SCORES label=L {"aime26":{"ent":0.5', 'SCORES label=L {}', 'SCORES label=L {"a":{}}',
              'SCORES label=M {"a":' + good + '}', 'SCORES label=L {"a":{"ent":0.5,"cut":3}}',   # metrics missing
              'SCORES label=L {"a":' + good.replace('0.03', 'NaN') + '}',
              'SCORES label=L {"a":' + good.replace('0.03', '"x"') + '}', 'SCORES_FAIL label=L x',
              'SCORES label=L {"a":' + good.replace('0.03', '9' * 400) + '}'):   # isfinite overflow
    assert not sd.scores_ok(bad), bad
  orig = rd.remote

  def remote(op, cj, *args, hosts=1, timeout=600):
    if op == 'shall' and args[0] == sd.RESULT_CMD:
      return 255, '@@W w-0 SCORES label=L {"aime26":{"ent":0.5\n', ''
    return orig(op, cj, *args, hosts=hosts, timeout=timeout)
  monkeypatch.setattr(rd, 'remote', remote)
  logged = []
  monkeypatch.setattr(pd, 'log', logged.append)
  assert drive(tmp_path) == 'fail'
  assert (tmp_path / 'result.txt').read_text().startswith('SCORE_NO_RESULT ')
  assert not any('score DONE' in l or 'DONE but' in l for l in logged)


def test_drive_dead_session_and_overrun(monkeypatch, tmp_path):
  stub(monkeypatch, tmp_path, status_score='running: 0 of 8 done; x')
  orig = rd.remote

  def remote(op, cj, *args, hosts=1, timeout=600):
    if op == 'shall' and args[0] == sd.LIVE_CMD:
      return 0, '@@W w-0 DEAD\n' + ''.join(f'@@W w-{i} ALIVE\n' for i in range(1, 8)), ''
    return orig(op, cj, *args, hosts=hosts, timeout=timeout)
  monkeypatch.setattr(rd, 'remote', remote)
  assert drive(tmp_path) == 'fail'
  assert (tmp_path / 'result.txt').read_text().startswith("SCORE_DEAD workers ['w-0']")
  stub(monkeypatch, tmp_path, status_score='running: 0 of 8 done; x')
  t = [0.0]

  def clock():
    t[0] += 3600.0
    return t[0]
  monkeypatch.setattr(sd.time, 'time', clock)
  assert drive(tmp_path) == 'fail'
  assert (tmp_path / 'result.txt').read_text().startswith('SCORE_OVERRUN')


def args(**over):
  a = dict(label='L', prefix=PREFIX, region='us-central1', max_score_tokens=16384, deadline_h=4.0, cap=float('inf'),
           max_wait_h=float('inf'))
  a.update(over)
  return argparse.Namespace(**a)


class Ap:
  def error(self, msg):
    raise SystemExit(msg)


def test_check_args(monkeypatch):
  sd.check_args(args(), Ap())
  sd.check_args(args(prefix=PREFIX + '/'), Ap())
  # the CLI gate and drive()'s first check use one sum: a cap main() admits is one drive() starts with
  monkeypatch.setattr(sd.time, 'time', lambda: 1.0e9)   # a fixed clock (release_reserve depends on it)
  need = sd.job_chip_hours(4 * 3600, 1.0e9)
  sd.check_args(args(cap=need + 1e-6), Ap())
  for cap in (need - 1, need):   # below, and equal (drive() refuses equality)
    with pytest.raises(SystemExit):
      sd.check_args(args(cap=cap), Ap())
  for bad in (dict(region='us-east5'), dict(label='M'), dict(prefix=PREFIX.replace('/eval/', '/eval-metrics/')),
              dict(label='L;x'), dict(max_score_tokens=0), dict(deadline_h=0), dict(cap=float('nan')),
              dict(cap=100.0)):   # below one 4 h job on 32 chips
    with pytest.raises(SystemExit):
      sd.check_args(args(**bad), Ap())


def test_kill_targets_the_score_session():
  assert 'logs/score.sid' in sd.SCORE_KILL and 'logs/eval.sid' not in sd.SCORE_KILL
  assert ed.EVAL_KILL.count('[o]lmicro_eval[.]py all') == 1   # the source string the replacement relies on


def fake_gcloud(tmp_path):
  bindir = tmp_path / 'bin'
  bindir.mkdir(exist_ok=True)
  g = bindir / 'gcloud'
  g.write_text("#!/usr/bin/env python3\nimport os, re, sys\n"
               "open(os.environ['FAKE_GCLOUD_LOG'], 'a').write(repr(sys.argv[1:]) + '\\n')\n"
               "cmd = next((x[len('--command='):] for x in sys.argv if x.startswith('--command=')), '')\n"
               "m = re.search(r'echo started score ([0-9a-f]{16})', cmd)\n"
               "n = int(os.environ.get('FAKE_WORKERS', '8'))\n"
               "w = '--worker=all' in sys.argv\n"
               "[print((f'@@W w-{i} ' if w else '') + f'started score {m.group(1)}') for i in range(n if w else 1)] "
               "if m else None\n")
  g.chmod(0o755)
  return bindir


def remote_score(tmp_path, acc, hosts, *a, workers=8, zone='us-central1-b'):
  claim = tmp_path / f'claim-{acc}.json'
  claim.write_text(json.dumps(dict(tpu='t', zone=zone, accelerator=acc)))
  env = dict(os.environ, PATH=f"{fake_gcloud(tmp_path)}:{os.environ['PATH']}", FAKE_GCLOUD_LOG=str(tmp_path / 'g.log'),
             OLMICRO_HOSTS=str(hosts), FAKE_WORKERS=str(workers))
  env.pop('OLMICRO_EVAL_DATA', None)
  return subprocess.run(['bash', str(HERE / 'remote_score.sh'), str(claim), *a], env=env, capture_output=True,
                        text=True, timeout=120, check=False)


def test_remote_score_guards(tmp_path):
  t = tmp_path
  for acc, hosts, a, why in (
      ('v6e-32', 1, ('L', PREFIX, '600', '16384'), "does not run on 'v6e-32'"),
      ('v6e-8', 8, ('L', PREFIX, '600', '16384'), "does not run on 'v6e-8'"),
      ('v6e-32', 4, ('L', PREFIX, '600', '16384'), 'OLMICRO_HOSTS=4'),
      ('v6e-32', 8, ('L', PREFIX.replace('central1', 'east5'), '600', '16384'), 'is not gs://rebecca_central1'),
      ('v6e-32', 8, ('M', PREFIX, '600', '16384'), 'is not gs://'),
      ('v6e-32', 8, ('L', PREFIX.replace('/L', '/x;L'), '600', '16384'), 'is not gs://'),
      ('v6e-32', 8, ('L;x', PREFIX + ';x', '600', '16384'), 'bad label'),
      ('v6e-32', 8, ('L', PREFIX + ';x', '600', '16384'), 'is not gs://'),
      ('v6e-32', 8, ('L', PREFIX.replace('0123456789ab', '0123'), '600', '16384'), 'is not gs://'),
      ('v6e-32', 8, ('L', PREFIX, '0', '16384'), 'bad deadline'),
      ('v6e-32', 8, ('L', PREFIX, '600', 'x'), 'bad max score tokens')):
    r = remote_score(t, acc, hosts, *a)
    assert r.returncode == 1 and r.stdout.startswith('STAGE_FAIL') and why in r.stdout, (a, r.stdout)
  assert not (t / 'g.log').exists()   # nothing reached gcloud


def test_remote_score_launch_folds_eight_workers(tmp_path):
  r = remote_score(tmp_path, 'v6e-32', 8, 'L', PREFIX, '600', '16384')
  assert r.returncode == 0, r.stdout + r.stderr
  assert r.stdout.strip().startswith('started score ') and r.stdout.strip().endswith(' on 8 workers')
  log = (tmp_path / 'g.log').read_text()
  assert log.count('--worker=all') == 3 and 'score_eval.py' in log and 'olmicro_eval.py' in log
  assert 'score_eval.py all' in log and 'logs/score.lock' in log and 'xla-cache/score' in log
  assert 'RUN_NAME=olmicro-score-L' in log and '--hosts 8' in log and '--max-score-tokens 16384' in log
  assert 'mh_eval.py' not in log and 'logs/eval.lock' not in log and 'logs/evalmh' not in log


def test_remote_score_launch_needs_all_workers(tmp_path):
  r = remote_score(tmp_path, 'v6e-32', 8, 'L', PREFIX, '600', '16384', workers=7)
  assert r.returncode == 1 and r.stdout.startswith('SCORE_LAUNCH_FAIL 7 of 8')


def test_remote_score_one_host(tmp_path):
  r = remote_score(tmp_path, 'v6e-8', 1, 'L', PREFIX.replace('-v6e32', ''), '600', '8192')
  assert r.returncode == 0 and r.stdout.strip().startswith('started score '), r.stdout + r.stderr
  log = (tmp_path / 'g.log').read_text()
  assert '--worker=all' not in log and log.count('--worker=0') == 3 and '--hosts 1' in log
