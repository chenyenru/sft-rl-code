"""Offline checks for the stage 0 rollout census controller (controller/census.py and controller/census/aggregate.py)."""
import base64
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import time

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census as cs  # noqa: E402
import test_gap_check as tg  # noqa: E402  (FAKE_GCLOUD, sweep_state)

gap, base, sweep = cs.gap, cs.base, cs.sweep
CKPT = tg.CKPT


def load_aggregate():
  spec = importlib.util.spec_from_file_location('census_aggregate', cs.FILES / 'aggregate.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


agg = load_aggregate()


@pytest.fixture
def controller(monkeypatch, tmp_path):
  for name in ('EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE', 'EXPERIMENT_ID', 'RUN_DIR', 'STATE_PATH',
               'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET', 'RUNS', 'eval_labels', 'UNIT', 'RUNTIME'):
    monkeypatch.setattr(sweep, name, getattr(sweep, name))
  for name in ('EXP', 'LABELS', 'RUN_DIR', 'ACCELERATORS', 'EVAL_DEADLINE', 'ORPHAN_DEADLINE'):
    monkeypatch.setattr(base, name, getattr(base, name))
  for name in ('STAGED', 'PROTOCOLS', 'SFT'):
    monkeypatch.setattr(cs, name, {})
  monkeypatch.setattr(cs, 'RUN_DIR', tmp_path / 'census')
  monkeypatch.setattr(gap, 'SWEEP_STATE', tmp_path / 'sweep' / 'supervisor-state.json')

  def unexpected_remote_call(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args}, {kwargs}')

  for name in ('ssh', 'describe', 'jobman', 'gcloud_json'):
    monkeypatch.setattr(sweep, name, unexpected_remote_call)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)
  tg.write(gap.SWEEP_STATE, tg.sweep_state())
  cs.configure()
  return cs.Supervisor()


def protocol(run):
  return json.loads((cs.PROTOCOL_DIR / f'{run}.json').read_bytes())


def census_rows():
  return [json.loads(line) for line in cs.BENCHMARKS_PATH.read_text().splitlines()]


# ------------------------------------------------------------------------------------------------ protocols
def test_run_table_and_sampling():
  assert cs.RUN_ORDER == ('census-sft', 'census-it')
  for run in cs.RUN_ORDER:
    p = protocol(run)
    assert {k: p['sampling'][k] for k in ('temperature', 'top_p', 'max_tokens', 'seed')} == dict(
        temperature=1.0, top_p=1.0, max_tokens=16384, seed=0)
    assert 'top_k' not in p['sampling'] and p['chunks'] == 64 and p['benchmark_order'] == ['census']
    assert p['engine']['max_model_len'] == 18560 and p['benchmarks_sha256'] == cs.sha256(cs.BENCHMARKS_PATH.read_bytes())
  assert protocol('census-sft')['sampling']['stop_token_ids'] == [1]
  assert protocol('census-it')['sampling']['stop_token_ids'] == [1, 106]


@pytest.mark.parametrize('run', cs.RUN_ORDER)
def test_protocol_changes_only_the_intended_fields(run):
  pinned, p = json.loads(cs.diag.pinned('protocol.json')), protocol(run)
  it = run == 'census-it'
  changed = {k for k in set(pinned) | set(p) if pinned.get(k) != p.get(k)}
  want = {'schema', 'decided', 'benchmark_order', 'benchmarks', 'dataset', 'benchmarks_sha256', 'chunks', 'chunk_rule', 'sampling',
          'scoring'} | ({'engine', 'prompt', 'conversion', 'it'} if it else set())
  assert changed == want
  assert {k for k in pinned['sampling'] if pinned['sampling'][k] != p['sampling'].get(k)} == (
      {'temperature', 'top_p', 'stop_token_ids'} if it else {'temperature', 'top_p'})
  assert {k: v for k, v in p['engine'].items() if k != 'generation_config'} == \
      {k: v for k, v in pinned['engine'].items() if k != 'generation_config'}
  assert p['runtime'] == pinned['runtime'] and gap.runtime_key(p) == gap.runtime_key(pinned)
  if not it:
    assert p['prompt'] == pinned['prompt'] and p['conversion'] == pinned['conversion']
    assert p['scoring'].startswith(pinned['scoring'])


def test_it_section_is_the_gap_checks_with_only_the_boxed_line():
  it = protocol('census-it')['it']
  assert it['instruction'] == 'Put your final answer within \\boxed{}.' == cs.IT_INSTRUCTION
  assert gap.IT['instruction'].startswith(it['instruction'] + '\n')
  assert {k: v for k, v in it.items() if k not in ('instruction', 'instruction_source')} == \
      {k: v for k, v in gap.IT.items() if k not in ('instruction', 'instruction_source')}
  assert json.loads(cs.SELECTION_PATH.read_text())['it_instruction'] == cs.IT_INSTRUCTION


def test_built_files_are_current_and_generators():
  files = cs.build_files()
  assert all(path.read_bytes() == data for path, data in files.items())
  suite = json.loads(files[cs.SUITE_PATH])
  assert [r['run'] for r in suite['runs']] == list(cs.RUN_ORDER)
  assert len({r['protocol_sha256'] for r in suite['runs']}) == 2
  assert all(r['out'] == f'gs://rebecca_east5/gemma4-e4b-openr1-sftrl/eval/{r["protocol_sha256"][:12]}/{r["run"]}'
             for r in suite['runs'])
  assert cs.generator_bytes(cs.RUN_BY_NAME['census-sft']) == cs.sft_generate()   # no top_k patch
  assert cs.generator_bytes(cs.RUN_BY_NAME['census-it']) == gap.GENERATE_IT_PATH.read_bytes()


def test_census_rows_are_what_the_generators_read():
  rows = census_rows()
  assert len(rows) == 512 and [r['idx'] for r in rows] == list(range(512))
  assert all(set(r) == {'idx', 'problem_id', 'source', 'problem', 'answer', 'n'} and r['n'] == 8 for r in rows)
  assert all(r['problem_id'] == hashlib.sha256(r['problem'].encode()).hexdigest()[:16] for r in rows)
  assert all(re.fullmatch(r'-?\d+', r['answer']) for r in rows) and {r['source'] for r in rows} == {'openr1-rl'}


def test_configure_refuses_stale_files(controller, monkeypatch, tmp_path):
  edited = tmp_path / 'benchmarks.jsonl'
  edited.write_bytes(cs.BENCHMARKS_PATH.read_bytes() + b'\n')
  monkeypatch.setattr(cs, 'BENCHMARKS_PATH', edited)
  with pytest.raises(ValueError, match='selection.json'):
    cs.configure()


def test_identity_paths_and_units(controller):
  assert controller.src().endswith('-census') and controller.gap_dir().endswith('/eval/census')
  assert sweep.UNIT == 'e4bcensus' and sweep.RUNTIME.endswith('/runtime/gemma4-e4b-rl-census')
  assert sweep.STATE_PATH == cs.RUN_DIR / 'supervisor-state.json'
  assert controller.eval_checkpoint('census-sft') == (CKPT, False)
  assert controller.eval_checkpoint('census-it') == (gap.IT_MODEL_ID, False)
  assert controller.eval_checkpoint('it-32k-t1') is None
  assert controller.state['sft_checkpoint'] == CKPT


# ------------------------------------------------------------------------------------------------ order, staging, launch
def test_order_sft_then_it_without_a_gate(controller):
  assert controller.eval_todo() == ['census-sft', 'census-it']
  controller.state['evals']['census-sft']['status'] = 'FAILED'
  assert controller.eval_todo() == ['census-it']
  controller.state['evals']['census-sft']['status'] = 'DONE'
  controller.state['orphans'] = [dict(session='o', eval='census-it', node_id='n', since=0)]
  assert controller.eval_todo() == []


def test_benchmark_staging_rebuilds_the_file_idempotently_and_fails_closed(controller, tmp_path):
  data = cs.STAGED['census-sft']['benchmarks.jsonl']
  run_dir = tmp_path / 'host' / 'census-sft'
  commands = cs.benchmarks_commands(str(run_dir), data)
  assert len(commands) == len(cs.benchmark_parts(data)) + 1 >= 3
  assert all(len(c.encode()) < 100_000 for c in commands)   # one SSH argument each (Linux caps one at 128 KiB)
  for _ in range(2):
    for c in commands:
      subprocess.run(['bash', '-c', c], check=True)
    assert (run_dir / 'benchmarks.jsonl').read_bytes() == data
    assert sorted(p.name for p in run_dir.iterdir()) == ['benchmarks.jsonl']
  (run_dir / 'benchmarks.jsonl').write_text('old\n')
  bad = commands[:]
  bad[0] = bad[0].replace(cs.base64.b64encode(cs.benchmark_parts(data)[0]).decode()[:40], 'A' * 40)
  results = [subprocess.run(['bash', '-c', c], capture_output=True).returncode for c in bad]
  assert results[0] != 0 and results[-1] != 0 and (run_dir / 'benchmarks.jsonl').read_text() == 'old\n'


def test_stage_commands_write_every_run_file(controller, tmp_path, monkeypatch):
  monkeypatch.setattr(controller, 'src', lambda: str(tmp_path / 'clone'))
  for label in cs.RUN_ORDER:
    for _ in range(2):
      for c in controller.stage_commands(label):
        assert len(c.encode()) < 120_000
        subprocess.run(['bash', '-c', c], check=True)
    d = Path(controller.gap_dir())
    want = {f'{label}/protocol.json': cs.PROTOCOLS[label]['sha'], f'{label}/generate.py': cs.PROTOCOLS[label]['generate_sha'],
            f'{label}/benchmarks.jsonl': cs.PROTOCOLS[label]['protocol']['benchmarks_sha256'],
            'engine.sh': cs.sha256((cs.FILES / 'engine.sh').read_bytes()),
            'it_snapshot.py': cs.sha256((gap.FILES / 'it_snapshot.py').read_bytes()),
            'aggregate.py': cs.sha256((cs.FILES / 'aggregate.py').read_bytes())}
    assert {n: cs.sha256((d / n).read_bytes()) for n in want} == want
    assert not list(d.rglob('*.staging')) and not list(d.rglob('*.part*'))


def test_launch_stages_the_run_and_passes_its_protocol(controller, monkeypatch):
  p = dict(hosts=2, session='placement', tpu_name='fake-tpu', phase='READY')
  controller.state['placements']['placement'] = p
  launched, staged, commands = {}, [], {}
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: None)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])

  def systemd_run(unit, command, env, log, work):
    launched[unit], commands[unit] = env, command
    return unit

  monkeypatch.setattr(sweep, 'systemd_run', systemd_run)

  def ssh(placement, command, host, **kwargs):
    if command.startswith('set -e'):
      staged.append((host, command))
      return subprocess.CompletedProcess([], 0, stdout='', stderr='')
    assert command.startswith('mkdir')
    return subprocess.CompletedProcess([], 0, stdout='\n'.join(placement['attempt']['units'][host]), stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  controller.stage(p)   # outside a launch: shared host files only
  assert len(staged) == 2 and all('/census/engine.sh' in c and '/protocol.json' not in c for _, c in staged)
  staged.clear()
  label = 'census-sft'
  controller.start_eval(p, label)
  per_host = len(controller.stage_commands(label))
  assert p['phase'] == 'EVAL' and len(launched) == 8 and len(staged) == 2 * per_host and controller.launching is None
  assert all(f'/census/{label}/protocol.json' in c for _, c in staged if 'protocol.json' in c)
  proto = cs.PROTOCOLS[label]
  for unit, env in launched.items():
    assert unit.startswith(f'e4bcensus-eval-{label}-')
    assert env['RUN'] == label and env['LABEL'] == label and env['CKPT'] == CKPT and env['HOSTS'] == 8 and env['CHUNKS'] == 64
    assert env['PROTOCOL_SHA'] == proto['sha'] and env['GENERATE_SHA'] == proto['generate_sha']
    assert env['BENCHMARKS_SHA'] == proto['protocol']['benchmarks_sha256'] and env['OUT_PREFIX'] == controller.eval_out(label)
    assert commands[unit][3:7] == ['bash', controller.engine_script(), controller.gap_dir(), p['attempt']['log'] + '.data']
  saved = json.loads(sweep.STATE_PATH.read_text())['evals'][label]['host_files_staged']
  assert [item['host_files_sha256'] for item in saved] == [{n: cs.sha256(cs.STAGED[n]) for n in cs.HOST_FILES}]


# ------------------------------------------------------------------------------------------------ aggregation
def sample(i, correct, tokens, finish, eos_appended=False, stop_reason='auto'):
  if stop_reason == 'auto':
    stop_reason = 1 if finish == 'stop' else None
  return dict(sample=i, correct=correct, completion_tokens=tokens, finish_reason=finish, predicted='1' if correct else '',
              stop_reason=stop_reason,
              reason='ok', eos_appended=eos_appended, valid=correct, think_opened=True, think_closed=finish == 'stop', text='',
              full_text='')


def test_summary_counts_per_problem():
  recs = [dict(idx=0, problem_id='a', answer='5', samples=[
      sample(0, True, 8191, 'stop', eos_appended=True), sample(1, True, 8193, 'stop'), sample(2, True, 12288, 'stop'),
      sample(3, True, 16384, 'length'), sample(4, False, 100, 'stop'), sample(5, True, 500, 'stop'),
      sample(6, False, 16384, 'length'), sample(7, False, 16384, 'length')][::-1])]
  s = agg.summarize(recs, {'a': '5'}, 8, 16384, 'sft')
  row = dict(zip(s['per_problem_fields'], s['per_problem']['a']))
  assert row['correct'] == 5 and row['finished'] == 5 and row['truncated'] == 3 and row['correct_finished'] == 4
  assert row['correct_finished_le_8192'] == 2 and row['correct_finished_le_12288'] == 4   # 8191 + eos = 8192 counts
  assert row['lengths'] == [8192, 8193, 12288, 16384, 100, 500, 16384, 16384] and row['max_length'] == 16384
  assert row['finished_bits'] == '11101100' and row['correct_bits'] == '11110100' and row['truncated_bits'] == '00010011'
  assert s['correct_finished'] == 4 and s['correct_finished_le_8192'] == 2 and s['other_finish'] == 0
  assert s['length_short'] == 0 and s['extraction_failures'] == 3 and s['format_valid'] == 5 / 8 and s['stopped_other'] == 0
  assert s['per_problem_fields'] == cs.PER_PROBLEM_FIELDS
  with pytest.raises(ValueError, match='answer'):
    agg.summarize(recs, {'a': '6'}, 8, 16384, 'sft')
  with pytest.raises(ValueError, match='not in the benchmarks'):
    agg.summarize(recs, {'b': '5'}, 8, 16384, 'sft')


def synthetic_records(rows, rng):
  out = []
  for r in rows:
    samples = []
    for i in range(8):
      finish = 'length' if rng.random() < 0.4 else 'stop'
      tokens = 16384 if finish == 'length' else rng.randint(300, 16383)
      samples.append(sample(i, rng.random() < 0.3, tokens, finish))
    out.append(dict(idx=r['idx'], problem_id=r['problem_id'], source=r['source'], answer=r['answer'], problem=r['problem'],
                    samples=samples))
  return out


def write_chunks(root, records, chunks, label, protocol_sha, drop=None):
  root.mkdir(parents=True, exist_ok=True)
  for c in range(chunks):
    if c == drop:
      continue
    recs = [r for r in records if r['idx'] % chunks == c]
    body = gzip.compress(('\n'.join(json.dumps(r, ensure_ascii=False) for r in recs) + '\n').encode(), mtime=0)
    (root / f'chunk-{c:02d}.jsonl.gz').write_bytes(body)
    (root / f'chunk-{c:02d}.json').write_text(json.dumps(dict(
        label=label, chunk=c, problems=len(recs), protocol_sha256=protocol_sha, jsonl_gz_sha256=hashlib.sha256(body).hexdigest(),
        grader_errors=0)))
  (root / 'conversion-0.json').write_text(json.dumps(dict(checkpoint=CKPT)))


@pytest.fixture
def bucket(tmp_path):
  (tmp_path / 'bin').mkdir()
  fake = tmp_path / 'bin' / 'gcloud'
  fake.write_text(tg.FAKE_GCLOUD.replace('/usr/bin/env python3', sys.executable))
  fake.chmod(0o755)
  out = 'gs://bucket/eval/abc/census-sft'
  env = dict(os.environ, PATH=f'{tmp_path / "bin"}:{os.environ["PATH"]}', FAKE_BUCKET=str(tmp_path / 'bucket'))
  return out, env, tmp_path / 'bucket' / 'bucket/eval/abc/census-sft'


def run_aggregate(out, env, bench, bench_sha, protocol_sha='p' * 64, kind='sft'):
  args = [out, 'census-sft', 64, 512, 8, 16384, kind, protocol_sha, bench, bench_sha]
  return subprocess.run([sys.executable, str(cs.FILES / 'aggregate.py'), *map(str, args)], env=env, capture_output=True,
                        text=True, timeout=120)


def test_aggregate_program_end_to_end_and_line_size(bucket):
  out, env, root = bucket
  records = synthetic_records(census_rows(), random.Random(0))
  write_chunks(root, records, 64, 'census-sft', 'p' * 64)
  bench_sha = cs.sha256(cs.BENCHMARKS_PATH.read_bytes())
  proc = run_aggregate(out, env, cs.BENCHMARKS_PATH, bench_sha)
  assert proc.returncode == 0, proc.stdout + proc.stderr
  line = proc.stdout.strip().splitlines()[-1]
  assert line.startswith('CENSUS ') and len(line) < 50_000   # 512 problems x 8 with spread-out lengths
  summary, body_sha = cs.decode_line(line)
  assert body_sha == cs.sha256((root / 'census.json').read_bytes())
  assert summary['problems'] == 512 and summary['samples'] == 4096 and summary['conversion_checkpoints'] == [CKPT]
  assert summary['finished'] + summary['truncated'] == 4096 and summary['benchmarks_sha256'] == bench_sha


@pytest.mark.parametrize('case', ['missing', 'benchmarks', 'protocol', 'upload'])
def test_aggregate_program_fails_closed(bucket, case, tmp_path):
  out, env, root = bucket
  records = synthetic_records(census_rows(), random.Random(1))
  write_chunks(root, records, 64, 'census-sft', 'p' * 64, drop=3 if case == 'missing' else None)
  bench_sha = cs.sha256(cs.BENCHMARKS_PATH.read_bytes())
  if case == 'upload':
    env['FAIL_UPLOAD'] = '1'
  proc = run_aggregate(out, env, cs.BENCHMARKS_PATH, 'b' * 64 if case == 'benchmarks' else bench_sha,
                       protocol_sha='q' * 64 if case == 'protocol' else 'p' * 64)
  line = proc.stdout.strip().splitlines()[-1]
  if case == 'missing':
    assert line == 'INCOMPLETE ' + json.dumps(dict(label='census-sft', missing_chunks=[3]))
  else:
    assert proc.returncode == 1 and line.startswith('FAILED ') and not (root / 'census.json').exists()


# ------------------------------------------------------------------------------------------------ finish, restart, report
def good_summary(label, rng=None):
  rows = census_rows()
  kind = cs.RUN_BY_NAME[label]['model']
  s = agg.summarize(synthetic_records(rows, rng or random.Random(2)), {r['problem_id']: r['answer'] for r in rows}, 8, 16384, kind)
  s.update(label=label, kind=kind, protocol_sha256=[cs.PROTOCOLS[label]['sha']],
           benchmarks_sha256=cs.PROTOCOLS[label]['protocol']['benchmarks_sha256'], chunks=64, max_tokens=16384)
  if kind == 'sft':
    s['conversion_checkpoints'] = [CKPT]
  return s


def result_record(label, rng):
  """What finish_eval writes to results/<run>.json (the fields the report checks)."""
  return dict(good_summary(label, rng), protocol_sha256=cs.PROTOCOLS[label]['sha'],
              checkpoint=CKPT if label == 'census-sft' else gap.IT_MODEL_ID)


def census_line(summary):
  return 'CENSUS ' + agg.encode_line(summary)[1]


@pytest.mark.parametrize('case', ['ok', 'protocol', 'length_short', 'other_finish', 'conversion', 'missing_problem', 'cut_line',
                                  'inconsistent', 'incomplete'])
def test_finish_checks_the_summary_and_writes_the_result(controller, monkeypatch, case):
  label = 'census-sft'
  controller.state['evals'][label].update(status='PLACED', checkpoint=CKPT)
  summary = good_summary(label)
  if case == 'protocol':
    summary['protocol_sha256'] = [cs.PROTOCOLS['census-it']['sha']]
  elif case == 'length_short':
    summary['length_short'] = 1
  elif case == 'other_finish':
    summary['other_finish'] = 1
  elif case == 'conversion':
    summary['conversion_checkpoints'] = ['gs://rebecca_east5/other/model_params']
  elif case == 'missing_problem':
    summary['per_problem'].pop(next(iter(summary['per_problem'])))
  elif case == 'inconsistent':
    first = next(iter(summary['per_problem']))
    summary['per_problem'][first][3] += 1
  line = census_line(summary)
  if case == 'cut_line':
    line = line[:-100]
  if case == 'incomplete':
    line = 'INCOMPLETE {"missing_chunks": [1]}'
  p = dict(hosts=2, session='placement', tpu_name='fake-tpu', accelerator='v5p-16', phase='EVAL', eval=label, node_id='1',
           zone=base.ZONE, attempt=dict(id='a', units=[[], []], started_at=0, log='/x/run-a'))
  calls, failures = [], []

  def ssh(placement, command, host, **kwargs):
    calls.append((command, host))
    return subprocess.CompletedProcess([], 0, stdout='noise\n' + line + '\n', stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='1', state='READY'))
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failures.append(why))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'set_phase', lambda placement, phase, **kw: None)
  controller.finish_eval(p, label, 5)
  command, host = calls[0]
  run_dir = f'{controller.gap_dir()}/{label}'
  assert host == 0 and command == (f'python3 {controller.gap_dir()}/aggregate.py {controller.eval_out(label)} {label} 64 512 8 16384 '
                                   f'sft {cs.PROTOCOLS[label]["sha"]} {run_dir}/benchmarks.jsonl '
                                   f'{cs.PROTOCOLS[label]["protocol"]["benchmarks_sha256"]}')
  result = cs.RUN_DIR / 'results' / f'{label}.json'
  if case == 'ok':
    assert not failures and controller.state['evals'][label]['status'] == 'DONE'
    r = json.loads(result.read_text())
    assert r['protocol_sha256'] == cs.PROTOCOLS[label]['sha'] and r['attempt'] == 'a' and len(r['per_problem']) == 512
    assert r['placement'] == dict(accelerator='v5p-16', tpu_name='fake-tpu', engines=8)
    assert set(controller.state['evals'][label]['summary']) == {'correct', 'correct_finished', 'truncated', 'mean_length', 'mixed'}
  else:
    assert failures and not result.exists() and controller.state['evals'][label]['status'] == 'PLACED'


def test_a_written_result_of_this_attempt_is_committed_after_a_restart(controller, monkeypatch):
  label = 'census-it'
  controller.state['evals'][label].update(status='PLACED', checkpoint=gap.IT_MODEL_ID)
  p = dict(session='s', tpu_name='tpu', phase='EVAL', phase_at=0, eval=label, hosts=1, polled_at=0,
           attempt=dict(id='a', units=[['u']], started_at=0, log='/x/run-a'))
  controller.state['placements']['s'] = p
  record = dict(good_summary(label), run=label, protocol_sha256=cs.PROTOCOLS[label]['sha'], attempt='a')
  tg.write(cs.result_path(label), record)
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: pytest.fail(why))
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: {})
  controller.drive(p)
  assert controller.state['evals'][label]['status'] == 'DONE' and p['phase'] == 'READY' and p['attempt'] is None


def test_mixed_probability():
  assert cs.mixed_probability(0, 8, 8) == 0 and cs.mixed_probability(8, 8, 16) == 0
  assert math.isclose(cs.mixed_probability(4, 8, 8), 1 - 2 * 0.5 ** 8)
  assert math.isclose(cs.mixed_probability(1, 8, 16), 1 - (1 / 8) ** 16 - (7 / 8) ** 16)
  assert cs.mixed_fraction([0, 1, 7, 8]) == 0.5


def test_report(controller, tmp_path):
  results = tmp_path / 'results'
  selection = json.loads(cs.SELECTION_PATH.read_text())
  summary = result_record('census-sft', random.Random(5))
  tg.write(results / 'census-sft.json', summary)
  data = cs.report_data(results)[0]
  assert data['census-it'] is None
  sft = data['census-sft']
  assert set(sft) == {'all', 'Q1', 'Q2', 'Q3', 'Q4'} and sft['all']['problems'] == 512
  assert all(sft[q]['problems'] == 128 for q in ('Q1', 'Q2', 'Q3', 'Q4'))
  rows = [dict(zip(summary['per_problem_fields'], v)) for v in summary['per_problem'].values()]
  counts = [r['correct_finished'] for r in rows]
  c16 = sft['all']['cap_16384']
  assert c16['histogram'] == [counts.count(k) for k in range(9)] and sum(c16['histogram']) == 512
  assert math.isclose(c16['mixed'], sum(0 < k < 8 for k in counts) / 512)
  assert math.isclose(c16['expected_mixed_g8'], sum(1 - (k / 8) ** 8 - (1 - k / 8) ** 8 for k in counts) / 512)
  assert math.isclose(sft['all']['truncation'], summary['truncated'] / 4096)
  assert sft['all']['share_correct_finished_le_8192'] == summary['correct_finished_le_8192'] / summary['correct_finished']
  q1 = {c['problem_id'] for c in selection['chosen'] if c['stratum'] == 1}
  assert sft['Q1']['cap_8192']['histogram'] == [sum(r == k for pid, v in summary['per_problem'].items() if pid in q1
                                                    for r in [v[4]]) for k in range(9)]
  text = cs.report_text(results)
  assert '## census-sft' in text and '## census-it' in text and 'not done' in text


def test_status_lists_both_runs(controller):
  controller.write_status('ACTIVE')
  status = json.loads(sweep.STATUS_PATH.read_text())
  assert status['experiment'] == 'gemma4-e4b-rl-census' and list(status['evals']) == list(cs.RUN_ORDER)
  assert status['phase'] == 'PENDING_CAPACITY' and status['queue'] == list(cs.RUN_ORDER)


def test_unit_file_runs_the_controller():
  unit = (HERE / 'gemma4-e4b-rl-census.service').read_text()
  assert f'ExecStart=/usr/bin/python3 -u {HERE / "census.py"} run' in unit
  assert 'RestartPreventExitStatus=2' in unit and f'{cs.RUN_DIR}/supervisor.log' in unit


def test_it_tool_stops_are_neither_finished_nor_truncated():
  recs = [dict(idx=0, problem_id='a', answer='5', samples=[
      sample(0, True, 900, 'stop', stop_reason=106), sample(1, True, 800, 'stop', stop_reason=None),
      sample(2, True, 700, 'stop', stop_reason=50), sample(3, False, 16384, 'length')])]
  s = agg.summarize(recs, {'a': '5'}, 4, 16384, 'it')
  assert (s['finished'], s['truncated'], s['stopped_other'], s['correct_finished']) == (2, 1, 1, 2)
  assert s['stopped_other_reasons'] == [50]
  sft = agg.summarize(recs, {'a': '5'}, 4, 16384, 'sft')   # <turn|> is not a finish for the SFT prompt
  assert (sft['finished'], sft['stopped_other'], sft['stopped_other_reasons']) == (1, 2, [106, 50])


def test_summary_error_rejects_unexpected_stops(controller):
  for label, reasons, ok in (('census-it', [50], True), ('census-it', ['50'], False), ('census-it', ['<eos>'], False),
                             ('census-sft', [50], False)):
    summary = good_summary(label)
    summary['finished'] -= 1
    summary['stopped_other'], summary['stopped_other_reasons'] = 1, reasons
    why = cs.summary_error(summary, label, CKPT if label == 'census-sft' else gap.IT_MODEL_ID)
    assert ((why is None or 'totals' in why) if ok else 'unexpected tokens' in why), why


@pytest.mark.parametrize('change', ['correct_too_big', 'bits', 'cap', 'length_type', 'mean', 'truncated', 'fields', 'short_cut',
                                    'too_long'])
def test_row_error(change):
  row = [2, 3, 5, 2, 1, 2, 13002.5, 16384, [100, 9000, 13000, 16384, 16384, 16384, 16384, 16384],
         '11100000', '11000000', '00011111']
  assert cs.row_error(row) is None
  bad = json.loads(json.dumps(row))
  if change == 'correct_too_big':
    bad[0] = 9
  elif change == 'bits':
    bad[9] = '1110000'
  elif change == 'cap':
    bad[4] = 2
  elif change == 'length_type':
    bad[8][0] = True
  elif change == 'mean':
    bad[6] = 1.0
  elif change == 'truncated':
    bad[2] = 6
  elif change == 'fields':
    bad = bad[:-1]
  elif change == 'short_cut':   # marked truncated at 100 tokens
    bad[11] = '10011111'
    bad[2] = 6
  elif change == 'too_long':
    bad[8][7] = 16385
    bad[7] = 16385
    bad[6] = (13002.5 * 8 + 1) / 8
  assert cs.row_error(bad) is not None


def test_summary_totals_must_match_rows(controller):
  summary = good_summary('census-sft')
  assert cs.summary_error(summary, 'census-sft', CKPT) is None
  summary['correct'] = -1
  assert 'totals' in cs.summary_error(summary, 'census-sft', CKPT)


def test_sft_generator_writes_ascii_and_nothing_else_changes():
  pinned, ours = cs.diag.pinned('generate.py'), cs.sft_generate()
  assert ours != pinned and b'ensure_ascii=False' not in ours and ours.replace(cs.ASCII_JSON_WRITE, cs.PINNED_JSON_WRITE) == pinned
  compile(ours, 'generate.py', 'exec')
  line = json.dumps(dict(text='a\u2028b'))
  assert line.splitlines() == [line]


def test_checkpoint_and_deadline(controller, monkeypatch):
  assert base.EVAL_DEADLINE == sweep.EVAL_DEADLINE == 6 * 3600 and base.ORPHAN_DEADLINE == 12 * 3600
  assert protocol('census-sft')['decided']['checkpoint'] == cs.CHECKPOINT == CKPT
  assert protocol('census-it')['decided']['checkpoint'] == gap.IT_MODEL_ID
  monkeypatch.setattr(cs, 'CHECKPOINT', CKPT.replace('2424', '2420'))
  with pytest.raises(ValueError):   # the protocol on disk names 2424, and the sweep resolves 2424
    cs.configure()


def test_report_has_the_any_finish_block(controller, tmp_path):
  summary = result_record('census-sft', random.Random(7))
  tg.write(tmp_path / 'census-sft.json', summary)
  data = cs.report_data(tmp_path)[0]
  rows = [dict(zip(summary['per_problem_fields'], v)) for v in summary['per_problem'].values()]
  assert data['census-sft']['all']['cap_any']['histogram'] == [sum(r['correct'] == k for r in rows) for k in range(9)]
  assert '| all | any |' in cs.report_text(tmp_path)


def test_report_refuses_a_stale_result(controller, tmp_path):
  summary = result_record('census-sft', random.Random(8))
  tg.write(tmp_path / 'census-sft.json', summary)
  assert cs.report_data(tmp_path)[0]['census-sft'] is not None
  for key, value in (('protocol_sha256', 'x' * 64), ('checkpoint', 'gs://other'), ('benchmarks_sha256', 'y' * 64)):
    tg.write(tmp_path / 'census-sft.json', dict(summary, **{key: value}))
    with pytest.raises(ValueError, match='another protocol'):
      cs.report_data(tmp_path)


# ------------------------------------------------------------------------------------------------ census engine (per-chunk grading)
FAKE_GENERATE = r'''
import os, sys, time
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = Path(args['--out-dir'])
out.mkdir(parents=True, exist_ok=True)
log = open(os.environ['CALLS'], 'a')
for i, c in enumerate(int(x) for x in args['--chunks'].split(',')):
  if os.environ.get('GENERATE_FAIL_AT') == str(i):
    sys.exit(7)
  time.sleep(float(os.environ.get('GENERATE_SECONDS', '0.6')))
  (out / f'chunk-{c:02d}.raw.jsonl').write_text('{}\n')
  log.write(f'wrote {c}\n'); log.flush()
'''
FAKE_GRADE = r'''
import os, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
c = int(args['--chunks'])
assert os.path.exists(os.path.join(args['--raw-dir'], f'chunk-{c:02d}.raw.jsonl'))
open(os.environ['CALLS'], 'a').write(f'grade {c}\n')
sys.exit(5 if os.environ.get('GRADE_FAIL') == str(c) else 0)
'''


@pytest.fixture
def census_host(controller, tmp_path):
  repo = tmp_path / 'repo'
  here = repo / 'experiments/gemma4-e4b/openr1-sftrl/eval'
  here.mkdir(parents=True)
  calls = tmp_path / 'calls'
  (here / 'host_setup.sh').write_text('true\n')
  (here / 'grade.py').write_text(FAKE_GRADE)
  d = tmp_path / 'clone-eval' / 'census'
  (d / 'census-it').mkdir(parents=True)
  (d / 'engine.sh').write_bytes((cs.FILES / 'engine.sh').read_bytes())
  (d / 'it_snapshot.py').write_text('import sys\nfrom pathlib import Path\nPath(sys.argv[2]).mkdir(parents=True, exist_ok=True)\n')
  label = 'census-it'
  generate = FAKE_GENERATE.encode()
  (d / label / 'protocol.json').write_bytes(cs.STAGED[label]['protocol.json'])
  (d / label / 'benchmarks.jsonl').write_bytes(cs.STAGED[label]['benchmarks.jsonl'])
  (d / label / 'generate.py').write_bytes(generate)
  shared, runtime = tmp_path / 'shared', tmp_path / 'runtime'
  for venv in (shared / 'runtime/venv-eval-KEY/bin', runtime / 'venv/bin'):
    venv.mkdir(parents=True)
    (venv / 'python').symlink_to(sys.executable)
  binary = tmp_path / 'bin'
  binary.mkdir()
  (binary / 'gcloud').write_text('#!/bin/bash\nif [[ $2 == ls ]]; then echo "ERROR: One or more URLs matched no objects." >&2; '
                                 'exit 1; fi; exit 0\n')
  (binary / 'gcloud').chmod(0o755)
  env = dict(os.environ, PATH=f'{binary}:{Path(sys.executable).parent}:/usr/bin:/bin', REPO=str(repo), RUNTIME=str(runtime),
             HOST_BASE=str(shared), RUN=label, LABEL=label, CKPT=gap.IT_MODEL_ID, WORKER='1', CHIP='1', HOSTS='16',
             OUT_PREFIX='gs://bucket/eval/x/census-it', EVAL_KEY='KEY', MODEL_REVISION='REV',
             PROTOCOL_KEY=cs.PROTOCOLS[label]['sha'][:12], PROTOCOL_SHA=cs.PROTOCOLS[label]['sha'],
             BENCHMARKS_SHA=cs.PROTOCOLS[label]['protocol']['benchmarks_sha256'], GENERATE_SHA=cs.sha256(generate),
             CHUNKS='64', CALLS=str(calls), GRADE_POLL_SECONDS='0.05', VLLM_CACHE_ROOT=str(tmp_path / 'vllm-cache'))
  return d, env, calls


def run_census_engine(d, env, attempt):
  return subprocess.run(['bash', str(d / 'engine.sh'), str(d), str(attempt)], env=env, capture_output=True, text=True, timeout=60)


def test_census_engine_grades_each_chunk_while_the_engine_runs(census_host, tmp_path):
  d, env, calls = census_host
  proc = run_census_engine(d, env, tmp_path / 'attempt')
  assert proc.returncode == 0, proc.stdout + proc.stderr
  assert 'EVAL_TODO generate=1 17 33 49' in proc.stdout and proc.stdout.strip().endswith('EVAL_HOST_DONE')
  lines = calls.read_text().splitlines()
  assert sorted(lines) == sorted(f'{w} {c}' for c in (1, 17, 33, 49) for w in ('wrote', 'grade'))
  assert all(lines.index(f'grade {c}') > lines.index(f'wrote {c}') for c in (1, 17, 33, 49))
  assert lines.index('grade 1') < lines.index('wrote 49')   # graded and uploaded before the engine finished


@pytest.mark.parametrize('case', ['generate_fails', 'grade_fails'])
def test_census_engine_fails_closed_and_keeps_finished_chunks(census_host, tmp_path, case):
  d, env, calls = census_host
  env.update(GENERATE_FAIL_AT='2') if case == 'generate_fails' else env.update(GRADE_FAIL='17', GENERATE_SECONDS='0.3')
  proc = run_census_engine(d, env, tmp_path / 'attempt')
  lines = calls.read_text().splitlines()
  assert proc.returncode != 0 and 'EVAL_HOST_DONE' not in proc.stdout
  if case == 'generate_fails':
    assert sorted(lines) == sorted(['wrote 1', 'grade 1', 'wrote 17', 'grade 17'])
    assert 'EVAL_FAILED generate: exit 7' in proc.stdout
  else:
    time.sleep(1.5)   # the engine was stopped with the grader: it writes no more chunks
    assert 'grade 17' in lines and 'wrote 49' not in calls.read_text().splitlines()


def test_report_refuses_regrouped_strata_and_bad_totals(controller, tmp_path):
  summary = result_record('census-sft', random.Random(9))
  tg.write(tmp_path / 'results' / 'census-sft.json', summary)
  selection = json.loads(cs.SELECTION_PATH.read_text())
  q1 = next(i for i, c in enumerate(selection['chosen']) if c['stratum'] == 1)
  q2 = next(i for i, c in enumerate(selection['chosen']) if c['stratum'] == 2)
  selection['chosen'][q1]['stratum'], selection['chosen'][q2]['stratum'] = 2, 1   # same group sizes, other grouping
  tg.write(tmp_path / 'selection.json', selection)
  with pytest.raises(ValueError, match='strata'):
    cs.report_data(tmp_path / 'results', tmp_path / 'selection.json')
  selection = json.loads(cs.SELECTION_PATH.read_text())
  selection['strata']['Q1']['r1_median_chars'] = [0, 1]   # the printed ranges are bound too
  tg.write(tmp_path / 'selection.json', selection)
  with pytest.raises(ValueError, match='strata'):
    cs.report_data(tmp_path / 'results', tmp_path / 'selection.json')
  for change, error in ((dict(truncated=summary['truncated'] - 1), 'every sample'),
                        (dict(truncated=summary['truncated'] - 1, finished=summary['finished'] + 1), 'totals'),
                        (dict(stopped_other_reasons=[50]), 'unexpected tokens'), (dict(length_short=2), 'max_model_len'),
                        (dict(timeouts=4097), 'out of range'), (dict(extraction_failures=-1), 'out of range'),
                        (dict(other_finish=None), 'out of range')):
    tg.write(tmp_path / 'results' / 'census-sft.json', dict(summary, **change))
    with pytest.raises(ValueError, match=error):
      cs.report_data(tmp_path / 'results')


def test_an_os_error_while_stopping_is_an_unconfirmed_stop(controller, monkeypatch):
  p = dict(session='s', hosts=1, attempt=dict(id='a', units=[['u']], log='/x/run-a'))

  def ssh(*args, **kwargs):
    raise OSError('gcloud missing')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  assert controller.stop_units(p) is False and not p['attempt'].get('units_stopped')
