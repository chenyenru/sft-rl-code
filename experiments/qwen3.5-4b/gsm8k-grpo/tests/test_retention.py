"""Cross-attempt checkpoint retention (CPU, no network: gcloud and Jobman are faked)."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import retention  # pylint: disable=wrong-import-position
from retention import Retention, create_once, plan_deletions  # pylint: disable=wrong-import-position

A, B, C, D, E = (c * 32 for c in 'abcde')


def test_needs_two_verified_checkpoints():
  plan = plan_deletions({A: [10, 12], B: [20]}, {(B, 20)}, set(), 50, 1000)
  assert plan['delete'] == [] and plan['latest_verified_step'] is None


def test_keeps_latest_two_verified_newer_and_pinned():
  inventory = {A: [6], B: [42], C: [50, 52, 54], D: [62, 64]}
  verified = {(B, 42), (C, 54)}
  plan = plan_deletions(inventory, verified, {(D, 64)}, 50, 1000)
  assert plan['delete'] == [(A, 6), (C, 52)]  # 50 is a KEEP_EVERY step, 62/64 are newer than the latest verified
  assert plan['verified_kept'] == [f'{C}/step-00054', f'{B}/step-00042'] and plan['latest_verified_step'] == 54
  plan = plan_deletions(inventory, verified | {(D, 64)}, set(), 50, 1000)
  assert plan['delete'] == [(A, 6), (B, 42), (C, 52), (D, 62)]


def test_verified_checkpoints_must_still_exist():
  plan = plan_deletions({A: [10], B: [20]}, {(A, 10), (C, 30)}, set(), None, 233)
  assert plan['delete'] == []


def test_final_step_and_explicit_keeps_survive():
  plan = plan_deletions({A: [231, 233], B: [240], C: [250]}, {(B, 240), (C, 250)}, {(A, 231)}, None, 233)
  assert plan['delete'] == []


def test_create_once(tmp_path):
  p = tmp_path / 'x' / 'r.json'
  assert create_once(p, {'a': 1}) and not create_once(p, {'a': 2})
  assert json.loads(p.read_text()) == {'a': 1} and [q.name for q in p.parent.iterdir()] == ['r.json']


def test_attempt_lifecycle(tmp_path, monkeypatch):
  bucket = {A: [62, 64], B: [52, 54], C: [42]}
  calls = []

  def fake(*args, timeout=600):
    calls.append(args)
    out, rc, err = '', 0, ''
    if args[0] == 'ls':
      run_id = args[1].split('/')[-2]
      out = ''.join(f'gs://b/p/{run_id}/step-{s:05d}/\n' for s in bucket.get(run_id, []))
      rc, err = (0, '') if run_id in bucket else (1, 'ERROR: One or more URLs matched no objects.')
    elif args[0] == 'rm':
      run_id, step = args[2].split('/')[-3], int(args[2].split('/')[-2][5:])
      bucket[run_id].remove(step)
    elif args[0] == 'buckets':
      out = 'US-EAST5\n'
    return subprocess.CompletedProcess(args, rc, out, err)
  monkeypatch.setattr(retention, 'gcloud', fake)
  r = Retention(tmp_path, 'b', 'p', 'exp', 'py', 50, 1000, log=lambda m: None)
  monkeypatch.setattr(r, 'claims', lambda: [[A, 'LOST'], [B, 'LOST'], [C, 'LOST'], [D, 'LOST'], [E, 'RUNNING']])
  r.record_attempt(B, dict(run_id=C, step=42), 'backfill')
  r.record_verified(B, 54, 'backfill')
  r.record_attempt(A, dict(run_id=B, step=54), 'backfill')
  r.record_verified(A, 64, 'backfill')
  state = dict(run_id=E, start_point=dict(run_id=A, step=64))
  r.observe(state, dict(run_id=E, step=64))  # no progress yet: nothing verified
  assert not (tmp_path / 'checkpoint-retention/verified' / f'{E}.json').exists()
  assert r.maybe_run(state) is None and not [c for c in calls if c[0] == 'ls']  # backfills alone delete nothing
  # By hand: verified B/54 and C/42 are kept, 62 and 64 are newer than the latest verified step.
  assert r.apply(state, dry_run=True)['delete'] == [(B, 52)]
  listings = [c for c in calls if c[0] == 'ls']
  assert sorted(c[1] for c in listings) == sorted(f'gs://b/p/{x}/' for x in (A, B, C, D))  # E is running
  r = Retention(tmp_path, 'b', 'p', 'exp', 'py', 50, 1000, log=lambda m: None)  # supervisor restart
  monkeypatch.setattr(r, 'claims', lambda: [[A, 'LOST'], [B, 'LOST'], [C, 'LOST'], [D, 'LOST'], [E, 'RUNNING']])
  assert r.maybe_run(state) is None and bucket == {A: [62, 64], B: [52, 54], C: [42]}
  r.observe(state, dict(run_id=E, step=65))
  assert r.state['pending'] and r.maybe_run(state)['deleted'] == [f'{A}/step-00062', f'{B}/step-00052', f'{C}/step-00042']
  assert bucket == {A: [64], B: [54], C: []} and not r.state['pending']
  assert len((tmp_path / 'checkpoint-retention/deletions.jsonl').read_text().splitlines()) == 3
  assert len([c for c in calls if c[0] == 'ls']) == len(listings)  # closed attempts are listed once
  mirrored = sorted(c[3].split('/', 4)[4] for c in calls if c[0] == 'cp')
  assert mirrored == sorted([f'{B}/RESTORE_POINT.json', f'{B}/START_VERIFIED.json', f'{A}/RESTORE_POINT.json',
                             f'{A}/START_VERIFIED.json', f'{E}/RESTORE_POINT.json', f'{E}/START_VERIFIED.json'])
