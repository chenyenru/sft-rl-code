"""Offline checks for the decoding diagnostic (controller/decoding_diag.py)."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decoding_diag as dd  # noqa: E402

base, sweep = dd.base, dd.sweep
PREFIX = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl'


@pytest.fixture
def controller(monkeypatch, tmp_path):
  for name in ('EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE', 'EXPERIMENT_ID', 'RUN_DIR', 'STATE_PATH',
               'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET', 'RUNS', 'eval_labels', 'UNIT', 'RUNTIME'):
    monkeypatch.setattr(sweep, name, getattr(sweep, name))
  for name in ('EXP', 'LABELS', 'RUN_DIR', 'ACCELERATORS'):
    monkeypatch.setattr(base, name, getattr(base, name))
  monkeypatch.setattr(dd, 'STAGED', {})

  def unexpected_remote_call(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args}, {kwargs}')

  for name in ('ssh', 'describe', 'jobman'):
    monkeypatch.setattr(sweep, name, unexpected_remote_call)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)
  dd.configure()
  monkeypatch.setattr(base, 'RUN_DIR', tmp_path / 'diag')
  monkeypatch.setattr(sweep, 'RUN_DIR', tmp_path / 'diag')
  monkeypatch.setattr(sweep, 'STATE_PATH', tmp_path / 'diag' / 'supervisor-state.json')
  monkeypatch.setattr(sweep, 'STATUS_PATH', tmp_path / 'diag' / 'supervisor-status.json')
  return dd.Supervisor()


def test_protocol_changes_only_sampling_benchmarks_and_chunks():
  pinned = json.loads(dd.pinned('protocol.json'))
  diag = json.loads(dd.PROTOCOL_PATH.read_bytes())
  assert set(diag) == set(pinned)
  changed = {k for k in pinned if diag[k] != pinned[k]}
  assert changed == {'schema', 'decided', 'benchmark_order', 'benchmarks', 'dataset', 'benchmarks_sha256', 'chunks', 'chunk_rule',
                     'sampling'}
  assert diag['sampling'] == dict(pinned['sampling'], temperature=1.0, top_k=64)
  assert diag['sampling']['top_p'] == 0.95 and diag['sampling']['max_tokens'] == 16384
  assert diag['benchmark_order'] == ['math500'] and list(diag['benchmarks']) == ['math500']
  assert diag['benchmarks']['math500'] == dict(pinned['benchmarks']['math500'], n=2)
  assert diag['chunks'] == 16
  assert diag['decided']['generate_py_sha256'] == hashlib.sha256(dd.GENERATE_PATH.read_bytes()).hexdigest()
  assert dd.PROTOCOL_PATH.read_bytes() == dd.build_protocol()


def test_benchmarks_transform_keeps_math500_rows_in_order():
  source = dd.pinned('benchmarks.jsonl')
  out = dd.transformed_benchmarks(source)
  assert hashlib.sha256(out).hexdigest() == json.loads(dd.PROTOCOL_PATH.read_bytes())['benchmarks_sha256']
  rows = [json.loads(line) for line in out.decode().splitlines()]
  pinned_rows = [r for r in map(json.loads, source.decode().splitlines()) if r['source'] == 'math500']
  assert len(rows) == 500 == len(pinned_rows)
  assert [r['idx'] for r in rows] == list(range(500))
  assert all(r['n'] == 2 and r['source'] == 'math500' for r in rows)
  strip = lambda r: {k: v for k, v in r.items() if k not in ('idx', 'n')}   # noqa: E731
  assert [strip(r) for r in rows] == [strip(r) for r in pinned_rows]
  assert [list(r) for r in rows] == [list(r) for r in pinned_rows]   # same key order


def test_identity_is_separate_from_the_60k_eval(controller):
  assert controller.state['commit'] == base.PIN and controller.state['runs'] == {}
  assert controller.src() == f'{sweep.HOST_BASE}/src/{base.PIN[:12]}-decoding-diag'
  assert sweep.UNIT == 'e4bdecdiag' and sweep.RUNTIME == f'{sweep.HOST_BASE}/runtime/gemma4-e4b-decoding-diag'
  assert sweep.EXPERIMENT_ID == dd.EXP and base.LABELS == (dd.LABEL,) and sweep.eval_labels() == (dd.LABEL,)
  data = dd.PROTOCOL_PATH.read_bytes()
  assert sweep.EVAL_SHA == hashlib.sha256(data).hexdigest() != dd.PINNED_PROTOCOL_SHA
  pinned = json.loads(dd.pinned('protocol.json'))
  assert sweep.EVAL_KEY == hashlib.sha256(json.dumps(pinned['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  assert controller.eval_out(dd.LABEL) == f'{PREFIX}/eval/{sweep.EVAL_SHA[:12]}/{dd.LABEL}'
  assert controller.eval_checkpoint(dd.LABEL) == (dd.CHECKPOINT, False)
  assert controller.eval_checkpoint('sft60k-ep1') is None
  assert list(controller.state['evals']) == [dd.LABEL]
  assert controller.usable() == ['v5p-16'] and base.ACCELERATORS == ('v5p-16',)   # outside the us-east5 pool


def test_stage_commands_build_the_diag_files_idempotently(controller, monkeypatch, tmp_path):
  root = tmp_path / 'clone'
  eval_dir = root / base.REL_EVAL
  eval_dir.mkdir(parents=True)
  for name in ('protocol.json', 'generate.py', 'benchmarks.jsonl'):
    (eval_dir / name).write_bytes(dd.pinned(name))
  monkeypatch.setattr(controller, 'src', lambda: str(root))
  command = '; '.join(controller.stage_commands())
  want = {'protocol.json': hashlib.sha256(dd.PROTOCOL_PATH.read_bytes()).hexdigest(),
          'generate.py': hashlib.sha256(dd.GENERATE_PATH.read_bytes()).hexdigest(),
          'benchmarks.jsonl': sweep.EVAL_PROTOCOL['benchmarks_sha256']}
  for _ in range(2):   # the second run finds every file in place and changes nothing
    subprocess.run(['bash', '-c', command], check=True)
    assert {n: hashlib.sha256((eval_dir / n).read_bytes()).hexdigest() for n in want} == want
    assert not list(eval_dir.glob('*.staging'))
  (eval_dir / 'benchmarks.jsonl').write_text('{"tampered": true}\n')
  assert subprocess.run(['bash', '-c', command]).returncode != 0   # neither the pinned nor the diag file: stop


def test_generate_differs_from_the_pinned_one_only_by_top_k(monkeypatch, tmp_path):
  pinned = dd.pinned('generate.py').decode()
  ours = dd.GENERATE_PATH.read_text()
  diff = [(a, b) for a, b in zip(pinned.splitlines(), ours.splitlines()) if a != b]
  assert len(pinned.splitlines()) == len(ours.splitlines()) and len(diff) == 1
  assert diff[0][1] == diff[0][0].replace("max_tokens=S['max_tokens'],", "max_tokens=S['max_tokens'], top_k=S['top_k'],")
  bad = tmp_path / 'generate.py'
  bad.write_text(ours.replace('use_tqdm=False', 'use_tqdm=True'))
  monkeypatch.setattr(dd, 'GENERATE_PATH', bad)
  with pytest.raises(ValueError, match='only top_k'):
    dd.check_files(dd.PROTOCOL_PATH.read_bytes(), json.loads(dd.pinned('protocol.json')))


def test_staging_uses_the_bytes_checked_at_startup(controller, monkeypatch, tmp_path):
  edited = tmp_path / 'generate.py'
  edited.write_text(dd.GENERATE_PATH.read_text().replace('use_tqdm=False', 'use_tqdm=True'))
  monkeypatch.setattr(dd, 'GENERATE_PATH', edited)   # an edit after startup must not reach the hosts
  command = '; '.join(controller.stage_commands())
  assert hashlib.sha256(dd.STAGED['generate.py']).hexdigest() in command
  assert hashlib.sha256(edited.read_bytes()).hexdigest() not in command


@pytest.mark.parametrize('problems, samples, ok', [(500, 1000, True), (499, 998, False), (500, 999, False)])
def test_finish_requires_every_problem_and_sample(controller, monkeypatch, problems, samples, ok):
  label = dd.LABEL
  controller.state['evals'][label].update(status='PLACED', checkpoint=dd.CHECKPOINT)
  p = dict(hosts=2, session='placement', tpu_name='fake-tpu', phase='EVAL', eval=label,
           attempt=dict(id='a', units=[[], []], started_at=0, log='/x/run-a'))
  bench = dict(problems=problems, samples=samples, accuracy=0.5, accuracy_se=0.02, truncated=0.2)
  summary = dict(label=label, problems=problems, samples=samples, protocol_sha256=[sweep.EVAL_SHA], benchmarks={'math500': bench},
                 conversion=[dict(checkpoint=dd.CHECKPOINT)], format_valid=0.8, truncated=0.2, mean_completion_tokens=8000.0)
  uri = f'{controller.eval_out(label)}/summary.json'

  class Result:
    def __init__(self, out):
      self.returncode, self.stdout, self.stderr = 0, out, ''

  def ssh(placement, command, host, **kwargs):
    return Result(uri + '\n') if command.startswith('gcloud storage ls') else Result('SUMMARY ' + json.dumps(summary) + '\n')

  failures = []
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failures.append(why))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'set_phase', lambda placement, phase, **kw: None)
  controller.finish_eval(p, label, 60)
  result = base.RUN_DIR / 'results' / f'eval-{label}.json'
  if ok:
    assert not failures and controller.state['evals'][label]['status'] == 'DONE' and result.exists()
  else:
    assert failures and 'not (500, 1000)' in failures[0] and not result.exists()
    assert controller.state['evals'][label]['status'] == 'PLACED'
