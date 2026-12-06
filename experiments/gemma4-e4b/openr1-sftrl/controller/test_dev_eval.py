"""Offline checks for the hard-math dev eval (controller/dev_eval.py). Counts and SHA-256s come from eval/devset/ at test time."""
import base64
import builtins
import dis
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import types

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_eval as dev  # noqa: E402

screen, base, sweep = dev.screen, dev.base, dev.sweep
PREFIX = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl'
LENCAP, COOLDOWN, PACKCMP, ITSFT = dev.MANIFEST_EXPERIMENTS


def sha256(data):
  return hashlib.sha256(data).hexdigest()


def files():
  return dev.PROTOCOL_PATH.read_bytes(), dev.BENCHMARKS_PATH.read_bytes()


def rows():
  return [json.loads(line) for line in dev.BENCHMARKS_PATH.read_text().splitlines()]


def ckpt(run, step):
  return f'{PREFIX}/sft-x/{run}/checkpoints/{step}/model_params'


def sweep_state(**runs):
  """A 26K sweep state: 25,909 rows (202 updates per epoch), the given runs over the defaults."""
  default = {
      'full-fp32w-lr6e-5': dict(status='DONE', step=606, updates=606, mpu=4, output='sft-full', epochs=3),
      'full-fp32w-const-lr3e-5': dict(status='PLACED', step=1035, updates=1212, mpu=2, output='sft-full', epochs=6),
  }
  default.update(runs)
  return dict(prepare=dict(status='READY', stats=dict(sft=dict(rows=25909))), runs=default, evals={})


BASELINE_URIS = {
    'full-fp32w-const-lr3e-5-ep1': f'{PREFIX}/sft-full/full-fp32w-const-lr3e-5/checkpoints/404/model_params',
    'full-fp32w-const-lr3e-5-ep4': f'{PREFIX}/sft-full/full-fp32w-const-lr3e-5/checkpoints/1616/model_params',
    'full-fp32w-lr6e-5-ep3': f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params',
}


def write(path, value):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(value if isinstance(value, str) else json.dumps(value))


def manifest(experiment, **labels):
  return dict(experiment=experiment, updated_at=1.0, labels=labels)


def isolate(monkeypatch, tmp_path):
  for name in ('EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE', 'EXPERIMENT_ID', 'RUN_DIR', 'STATE_PATH',
               'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET', 'RUNS', 'eval_labels', 'UNIT', 'RUNTIME', 'PREFERENCE'):
    monkeypatch.setattr(sweep, name, getattr(sweep, name))
  for name in ('EXP', 'LABELS', 'RUN_DIR', 'ACCELERATORS'):
    monkeypatch.setattr(base, name, getattr(base, name))
  for name in ('STAGED', 'PROBLEMS', 'COUNTS'):
    monkeypatch.setattr(dev, name, {})
  monkeypatch.setattr(dev, 'RUN_DIR', tmp_path / 'dev')
  monkeypatch.setattr(dev, 'RUNS_DIR', tmp_path / 'runs')
  monkeypatch.setattr(dev, 'SWEEP_STATE', tmp_path / 'runs' / 'sweep' / 'supervisor-state.json')

  def unexpected_remote_call(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args}, {kwargs}')

  for name in ('ssh', 'describe', 'jobman', 'gcloud_json'):
    monkeypatch.setattr(sweep, name, unexpected_remote_call)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)


@pytest.fixture
def controller(monkeypatch, tmp_path):
  isolate(monkeypatch, tmp_path)
  dev.configure()
  write(dev.SWEEP_STATE, sweep_state())
  return dev.Supervisor()


def run_bash(command):
  return subprocess.run(['bash', '-c', command], capture_output=True, text=True, timeout=60)


# ------------------------------------------------------------------------------------------------ files
def test_configure_stages_the_committed_bytes_and_records_their_sha(controller):
  protocol, bench = files()
  p = json.loads(protocol)
  assert dev.STAGED == {'benchmarks.jsonl': bench, 'protocol.json': protocol, base.SCRIPT.name: base.SCRIPT.read_bytes(),
                        base.ENGINE_PATH.name: base.ENGINE_PATH.read_bytes()}
  assert sha256(dev.STAGED[base.SCRIPT.name]) == base.SCRIPT_SHA and sha256(dev.STAGED[base.ENGINE_PATH.name]) == base.ENGINE_SHA
  assert sweep.EVAL_SHA == sha256(protocol) and sweep.EVAL_PROTOCOL == p and sha256(bench) == p['benchmarks_sha256']
  assert dev.COUNTS == {key: (p['benchmarks'][key]['problems'], p['benchmarks'][key]['n']) for key in dev.PANELS}
  assert list(dev.COUNTS) == p['benchmark_order'] == ['math500', 'aime26']
  by_source = {key: [r['problem_id'] for r in rows() if r['source'] == key] for key in dev.PANELS}
  assert dev.PROBLEMS == by_source and all(len(by_source[key]) == dev.COUNTS[key][0] for key in dev.PANELS)
  assert screen.ids_sha256([r['problem_id'] for r in rows()]) == p['decided']['selection_sha256']
  # Recorded in the state once saved; the state then refuses another protocol (eval_60k.Supervisor.__init__).
  controller.save()
  assert json.loads(sweep.STATE_PATH.read_text())['protocol_sha256'] == sha256(protocol)


def test_protocol_changes_only_the_allowed_keys():
  protocol, _ = files()
  pinned = json.loads(screen.pinned('protocol.json'))
  p = json.loads(protocol)
  assert list(p) == list(pinned)
  assert {k for k in pinned if p[k] != pinned[k]} <= dev.CHANGED
  assert p['sampling'] == dict(temperature=0.6, top_p=0.95, max_tokens=16384, seed=0, stop_token_ids=[1])
  assert p['schema'] == dev.SCHEMA


def test_a_state_of_another_protocol_is_refused(controller, monkeypatch):
  controller.save()
  state = json.loads(sweep.STATE_PATH.read_text())
  for bad in (dict(state, protocol_sha256='0' * 64), {k: v for k, v in state.items() if k != 'protocol_sha256'}, [state]):
    write(sweep.STATE_PATH, bad)
    with pytest.raises(ValueError, match='is not of protocol'):
      dev.Supervisor()
  write(sweep.STATE_PATH, dict(state, protocol_sha256='0' * 64))
  # `run` exits 2 (the unit does not restart) instead of crashing in a restart loop.
  monkeypatch.setattr(sys, 'argv', ['dev_eval.py', 'run'])
  monkeypatch.setattr(dev.Supervisor, 'run', lambda self: pytest.fail('ran on a state of another protocol'))
  with pytest.raises(SystemExit) as exit_info:
    dev.main()
  assert exit_info.value.code == 2


@pytest.mark.parametrize('edit', ['one_byte', 'drop_row', 'extra_row', 'no_newline'])
def test_configure_refuses_a_modified_benchmarks_file(monkeypatch, tmp_path, edit):
  isolate(monkeypatch, tmp_path)
  _, bench = files()
  lines = bench.decode().splitlines(keepends=True)
  first = json.loads(lines[0])
  one = (json.dumps(dict(first, problem=first['problem'] + ' '), ensure_ascii=False) + '\n').encode() + ''.join(lines[1:]).encode()
  edited = {'one_byte': one, 'drop_row': ''.join(lines[:-1]).encode(),
            'extra_row': bench + lines[-1].encode(), 'no_newline': bench[:-1]}[edit]
  path = tmp_path / 'benchmarks.jsonl'
  path.write_bytes(edited)
  monkeypatch.setattr(dev, 'BENCHMARKS_PATH', path)
  with pytest.raises(ValueError, match='benchmarks_sha256'):
    dev.configure()
  assert dev.STAGED == {}


@pytest.mark.parametrize('edit, match', [
    (lambda p: p['sampling'].update(temperature=1.0), 'only in'),
    (lambda p: p.update(benchmarks_sha256='0' * 64), 'benchmarks_sha256'),
    (lambda p: p['benchmarks']['aime26'].update(problems=p['benchmarks']['aime26']['problems'] + 1), 'problems'),
    (lambda p: p['benchmarks']['math500'].update(n=p['benchmarks']['math500']['n'] % dev.MAX_SAMPLES + 1), 'its panel'),
    (lambda p: p.update(benchmark_order=['aime26', 'math500']), 'in this order'),
    (lambda p: p['benchmarks'].update(gsm8kp={'problems': 1, 'n': 1}), 'in this order'),
    (lambda p: p.update(schema='e4b-openr1-math-benchmarks-v1'), 'schema'),
    (lambda p: p['decided'].update(selection_sha256='0' * 64), 'selection_sha256'),
    (lambda p: p.update(chunks=0), 'chunks'),
    (lambda p: p.update(extra=1), 'only in'),
    (lambda p: p['sampling'].update(max_tokens=16384.0), 'only in'),   # equal in Python, not as JSON
    (lambda p: p['sampling'].update(seed=False), 'only in'),
    (lambda p: p['benchmarks']['aime26'].update(n=float(p['benchmarks']['aime26']['n'])), 'positive integer'),
    (lambda p: p.update(chunks=True), 'chunks'),
    ('utf-16', 'utf-8'),
])
def test_configure_refuses_a_modified_protocol(monkeypatch, tmp_path, edit, match):
  isolate(monkeypatch, tmp_path)
  protocol, _ = files()
  p = json.loads(protocol)
  if edit == 'utf-16':   # json.loads(bytes) would accept it; the host reads UTF-8
    data = protocol.decode().encode('utf-16')
  else:
    edit(p)
    data = screen.encode(p)
  path = tmp_path / 'protocol.json'
  path.write_bytes(data)
  monkeypatch.setattr(dev, 'PROTOCOL_PATH', path)
  with pytest.raises(ValueError, match=match):
    dev.configure()


def crafted(mutate):
  """(protocol, benchmarks) bytes built from the committed files after `mutate(rows)`, with the protocol's benchmarks_sha256
  and selection_sha256 recomputed, so only the row rules can refuse them."""
  protocol, bench = files()
  p, data = json.loads(protocol), [json.loads(line) for line in bench.decode().splitlines()]
  mutate(data)
  bench = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data).encode()
  p['benchmarks_sha256'] = sha256(bench)
  p['decided']['selection_sha256'] = screen.ids_sha256([r.get('problem_id') for r in data])
  return screen.encode(p), bench


def test_check_files_accepts_a_consistent_rebuild():
  pinned = json.loads(screen.pinned('protocol.json'))
  protocol, bench = crafted(lambda data: None)
  p, ids, counts = dev.check_files(protocol, bench, pinned)
  assert sum(len(v) for v in ids.values()) == len(rows()) and counts == {k: (v['problems'], v['n']) for k, v in p['benchmarks'].items()}


def test_counts_and_n_come_from_the_protocol(monkeypatch, tmp_path):
  """A rebuild with another panel B size and n is accepted when the protocol says so, and drives every check."""
  pinned = json.loads(screen.pinned('protocol.json'))
  data = rows()
  math_rows = [r for r in data if r['source'] == 'math500'][:37]
  aime_rows = [r for r in data if r['source'] == 'aime26'][:11]
  p = json.loads(files()[0])
  n = 3 if p['benchmarks']['aime26']['n'] == 2 else 2   # not the committed n
  kept = [dict(r, idx=i, n=n) for i, r in enumerate(math_rows + aime_rows)]
  bench = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kept).encode()
  p['benchmarks']['math500'].update(problems=37, n=n)
  p['benchmarks']['aime26'].update(problems=11, n=n)
  p.update(benchmarks_sha256=sha256(bench), chunks=5)
  p['decided']['selection_sha256'] = screen.ids_sha256([r['problem_id'] for r in kept])
  protocol = screen.encode(p)
  _, ids, counts = dev.check_files(protocol, bench, pinned)
  assert counts == {'math500': (37, n), 'aime26': (11, n)} and {k: len(v) for k, v in ids.items()} == {'math500': 37, 'aime26': 11}
  isolate(monkeypatch, tmp_path)
  (tmp_path / 'protocol.json').write_bytes(protocol)
  (tmp_path / 'benchmarks.jsonl').write_bytes(bench)
  monkeypatch.setattr(dev, 'PROTOCOL_PATH', tmp_path / 'protocol.json')
  monkeypatch.setattr(dev, 'BENCHMARKS_PATH', tmp_path / 'benchmarks.jsonl')
  dev.configure()
  uri = BASELINE_URIS[dev.BASELINES[0]]
  summary = summary_for(uri, per_problem_counts())
  assert (summary['problems'], summary['samples']) == (48, 48 * n) and dev.summary_error(summary, uri) is None
  summary['benchmarks']['aime26'].update(samples_per_problem=n + 1, samples=11 * (n + 1))
  assert 'aime26 covers' in dev.summary_error(summary, uri)


def _set(index, **fields):
  return lambda data: data[index].update(fields)


@pytest.mark.parametrize('mutate', [
    lambda data: data[0].update(n=data[0]['n'] % dev.MAX_SAMPLES + 1), lambda data: data[0].update(n=float(data[0]['n'])),
    _set(-1, n=True),
    _set(0, problem_id='math500-0123456789ab'), _set(-1, problem_id='aime26-dva-0123456789ab'),
    _set(0, source='gsm8kp'), _set(0, idx=1), _set(0, idx=False), _set(1, idx=1.0), _set(0, answer=''), _set(0, problem=7),
    lambda data: data[1].update(problem_id=data[0]['problem_id']),
    lambda data: data.__setitem__(0, dict(data[0], extra=1)),
    lambda data: data.__setitem__(0, {k: data[0][k] for k in reversed(dev.ROW_KEYS)}),
    lambda data: data.__setitem__(-1, dict(data[-1], source='math500', problem_id='math500-dva-0123456789ab')),
])
def test_check_files_refuses_rows_that_break_the_schema_or_the_panels(mutate):
  pinned = json.loads(screen.pinned('protocol.json'))
  protocol, bench = crafted(mutate)
  with pytest.raises(ValueError, match='row|problems|repeats'):
    dev.check_files(protocol, bench, pinned)


def test_identity_and_output_prefix_are_separate_from_the_other_evals(controller):
  protocol, _ = files()
  key = sha256(protocol)[:12]
  assert controller.state['commit'] == base.PIN and controller.state['runs'] == {}
  assert controller.src() == f'{sweep.HOST_BASE}/src/{base.PIN[:12]}-hardmath-dev'
  assert sweep.UNIT == 'e4bdev' and sweep.RUNTIME == f'{sweep.HOST_BASE}/runtime/gemma4-e4b-hardmath-dev'
  assert sweep.EXPERIMENT_ID == dev.EXP == 'gemma4-e4b-hardmath-dev' and sweep.STATE_PATH == dev.RUN_DIR / 'supervisor-state.json'
  pinned = json.loads(screen.pinned('protocol.json'))
  assert sweep.EVAL_KEY == hashlib.sha256(json.dumps(pinned['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  for label in ('full-fp32w-lr6e-5-ep3', f'{PACKCMP}--packed-ep1'):
    assert controller.eval_out(label) == f'{PREFIX}/eval/{key}/{label}'
  screen_key = sha256(screen.PROTOCOL_PATH.read_bytes())[:12]
  assert key not in (screen.PINNED_PROTOCOL_SHA[:12], screen_key)


# ------------------------------------------------------------------------------------------------ host staging
def stage_clone(tmp_path, monkeypatch, controller):
  root = tmp_path / 'clone'
  eval_dir = root / base.REL_EVAL
  eval_dir.mkdir(parents=True)
  for name in ('protocol.json', 'benchmarks.jsonl'):   # the clone holds the pinned files
    (eval_dir / name).write_bytes(screen.pinned(name))
  monkeypatch.setattr(controller, 'src', lambda: str(root))
  return eval_dir


def hashes(eval_dir):
  return {name: sha256((eval_dir / name).read_bytes()) if (eval_dir / name).exists() else None for name in dev.STAGED}


def staged_hashes():
  return {name: sha256(data) for name, data in dev.STAGED.items()}


def leftovers(eval_dir):
  return sorted(p.name for p in eval_dir.iterdir() if '.part-' in p.name or '.staging' in p.name)


def test_stage_commands_write_both_files_idempotently(controller, monkeypatch, tmp_path):
  eval_dir = stage_clone(tmp_path, monkeypatch, controller)
  protocol, bench = files()
  want = staged_hashes()
  assert want['benchmarks.jsonl'] == sweep.EVAL_PROTOCOL['benchmarks_sha256'] == sha256(bench) and want['protocol.json'] == sha256(protocol)
  assert want[base.SCRIPT.name] == base.SCRIPT_SHA and want[base.ENGINE_PATH.name] == base.ENGINE_SHA
  commands = controller.stage_commands()
  assert all(len(c) <= dev.MAX_COMMAND <= 64_000 for c in commands)
  assert len(commands) <= 3   # gzip keeps it to a few SSH round trips
  for _ in range(2):   # the second round finds both files in place
    for command in commands:
      result = run_bash(command)
      assert result.returncode == 0, result.stdout + result.stderr
    assert hashes(eval_dir) == want and leftovers(eval_dir) == []
  (eval_dir / 'benchmarks.jsonl').write_text('{"earlier": "build"}\n')
  for command in commands:
    assert run_bash(command).returncode == 0
  assert (eval_dir / 'benchmarks.jsonl').read_bytes() == bench


def test_the_payload_is_the_bytes_read_at_startup(controller, monkeypatch, tmp_path):
  original = files()[1]
  copy = tmp_path / 'benchmarks.jsonl'
  copy.write_bytes(original)
  monkeypatch.setattr(dev, 'BENCHMARKS_PATH', copy)
  dev.configure()
  copy.write_text('changed after startup\n')
  commands = dev.file_commands(dev.STAGED['benchmarks.jsonl'], '/x/benchmarks.jsonl', 'abcdef12')
  payload = ''.join(re.findall(r'printf %s (\S+) >', '; '.join(commands)))
  assert gzip.decompress(base64.b64decode(payload)) == original
  assert sha256(original) in commands[-1] and len(commands) == 1 + math.ceil(len(payload) / dev.PART_CHARS)


def test_a_corrupt_part_never_replaces_a_file(controller, monkeypatch, tmp_path):
  eval_dir = stage_clone(tmp_path, monkeypatch, controller)
  monkeypatch.setattr(dev, 'PART_CHARS', 4000)   # many parts and SSH commands
  monkeypatch.setattr(dev, 'MAX_COMMAND', 9000)
  commands = controller.stage_commands()
  assert len(commands) > 5 and all(len(c) <= 9000 for c in commands)
  join = next(i for i, c in enumerate(commands) if 'benchmarks.jsonl.staging-' in c)   # joins and checks benchmarks.jsonl
  assert join > 0 and not re.search(r'> \S*benchmarks\.jsonl\.part-[0-9a-f]+-0000 ', commands[join])
  for command in commands[:join]:
    assert run_bash(command).returncode == 0
  [part] = eval_dir.glob('benchmarks.jsonl.part-*-0000')
  text = part.read_text()
  part.write_text(('B' if text[0] == 'A' else 'A') + text[1:])
  # That command fails at benchmarks.jsonl and stops before protocol.json: neither file changes.
  before = hashes(eval_dir)
  result = run_bash(commands[join])
  assert result.returncode == 1 and 'STAGE_FAILED' in result.stdout
  assert hashes(eval_dir) == before and leftovers(eval_dir) == []
  assert before['benchmarks.jsonl'] == sha256(screen.pinned('benchmarks.jsonl'))
  assert before['protocol.json'] == sha256(screen.pinned('protocol.json'))
  for command in commands:   # a retry rewrites every part and succeeds
    assert run_bash(command).returncode == 0
  assert hashes(eval_dir) == staged_hashes()


def test_a_stale_earlier_call_never_mixes_with_a_new_one(controller, monkeypatch, tmp_path):
  """A timed-out earlier staging call (other token) that wrote broken parts, then resumes after a newer call finished: the newer
  call neither reads nor needs its files, removes them after its success, and the resumed call changes nothing."""
  eval_dir = stage_clone(tmp_path, monkeypatch, controller)
  monkeypatch.setattr(dev, 'PART_CHARS', 4000)
  monkeypatch.setattr(dev, 'MAX_COMMAND', 9000)
  old, new = controller.stage_commands('0' * 12), controller.stage_commands('1' * 12)
  assert old != new
  stop = next(i for i, c in enumerate(old) if 'benchmarks.jsonl.part-' in c) + 1   # through its first benchmarks part
  for command in old[:stop]:
    assert run_bash(command).returncode == 0
  broken = list(eval_dir.glob(f'benchmarks.jsonl.part-{"0" * 12}-*'))
  assert broken
  for part in broken:
    part.write_text('garbage')
  (eval_dir / f'benchmarks.jsonl.staging-{"0" * 12}').write_text('garbage')
  for command in new:
    assert run_bash(command).returncode == 0
  assert hashes(eval_dir) == staged_hashes() and leftovers(eval_dir) == []
  for command in old[stop:]:   # the stale call resumes: every file is in place, so it writes and replaces nothing
    assert run_bash(command).returncode == 0
  assert hashes(eval_dir) == staged_hashes() and leftovers(eval_dir) == []
  with pytest.raises(ValueError, match='token'):
    dev.file_commands(b'x', '/x/f', 'a; rm -rf /')


def test_repeated_staging_failures_release_the_slice(controller, monkeypatch):
  p = dict(session='s', resource_id='slot-1', tpu_name='tpu', hosts=1, phase='READY', phase_at=dev.time.time(), attempt=None)
  controller.state['placements']['s'] = p
  released = []
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(controller, 'release', lambda placement, why, **kw: released.append((why, kw)))

  def failing(placement, command, host, **kwargs):
    raise RuntimeError('ssh tpu worker 0 rc=255: connection reset')

  monkeypatch.setattr(sweep, 'ssh', failing)
  for tries in range(1, dev.STAGE_TRIES + 1):
    with pytest.raises(RuntimeError, match='connection reset'):
      controller.stage(p)
    assert p['stage_failures'] == tries and len(released) == (tries == dev.STAGE_TRIES)
  assert released[0][1] == dict(immediate=True) and 'staging failed 3 times' in released[0][0]
  assert controller.state['pool_skip']['slot-1'] > dev.time.time()
  monkeypatch.setattr(sweep, 'ssh', lambda placement, command, host, **kwargs: subprocess.CompletedProcess([], 0, stdout='', stderr=''))
  controller.stage(p)
  assert p['stage_failures'] == 0


@pytest.mark.parametrize('stopped', [True, False])
def test_staging_failures_release_through_the_real_release_path(controller, monkeypatch, stopped):
  """Driving WAIT_PREPARE (where the base drive stages after setup) with staging failing: the third failure goes through
  eval_60k.release, which stops the setup unit (or keeps an orphan when it cannot confirm) and moves the slice to RELEASING."""
  now = dev.time.time()
  p = dict(session='s', resource_id='slot-1', tpu_name='tpu', zone=base.ZONE, node_id='n1', accelerator='v5p-32', hosts=2,
           phase='WAIT_PREPARE', phase_at=now, polled_at=0, claim=dict(claim_token='t', run_id='r'), attempt=None,
           setup_unit='e4bdev-setup-c2eeacf2')
  controller.state['placements']['s'] = p
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  monkeypatch.setattr(controller, 'observe', lambda placement, state_name, **kw: {})
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  stops = []

  def ssh(placement, command, host, **kwargs):
    if 'systemctl stop' in command:   # eval_60k.stop_units
      stops.append(host)
      return subprocess.CompletedProcess([], 0, stdout='STOPPED\n' if stopped else 'units still active\n', stderr='')
    raise RuntimeError('ssh tpu worker 0 rc=255: connection reset')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  for tries in range(dev.STAGE_TRIES):
    assert p['phase'] == 'WAIT_PREPARE'
    p['polled_at'] = 0
    with pytest.raises(RuntimeError, match='connection reset'):
      controller.drive(p)
  assert p['phase'] == 'RELEASING' and 'staging failed 3 times' in p['release_reason'] and stops == [0, 1]
  assert controller.state['pool_skip']['slot-1'] > now and p['eval'] is None and p['attempt'] is None
  assert [o['session'] for o in controller.state.get('orphans', [])] == ([] if stopped else ['s'])


def test_a_set_too_large_to_report_is_refused():
  pinned = json.loads(screen.pinned('protocol.json'))
  data = rows()
  extra = [dict(data[-1], idx=len(data) + i, problem_id=f'aime26-dvb-{i:012x}') for i in range(2000)]

  def grow(rows_):
    rows_.extend(extra)

  protocol, bench = crafted(grow)
  p = json.loads(protocol)
  p['benchmarks']['aime26']['problems'] += len(extra)
  with pytest.raises(ValueError, match='too many for one DEV_COUNTS line'):
    dev.check_files(screen.encode(p), bench, pinned)


def test_the_largest_accepted_set_fits_one_dev_counts_line(controller, tmp_path):
  """The largest dev set check_files accepts, with worst-case chunk files (2-digit counts, long distinct labels, protocol hashes
  and conversion checkpoints), still gets a DEV_COUNTS line rather than TOO_LARGE."""
  pinned = json.loads(screen.pinned('protocol.json'))

  data = rows()

  def build(extra):
    rows_extra = [dict(data[-1], idx=len(data) + i, problem_id=f'aime26-dvb-{i:012x}') for i in range(extra)]
    protocol, bench = crafted(lambda data: data.extend(rows_extra))
    p = json.loads(protocol)
    p['benchmarks']['aime26']['problems'] += extra
    return screen.encode(p), bench

  low, high = 0, 2000   # the largest accepted extra
  while low < high:
    mid = (low + high + 1) // 2
    try:
      dev.check_files(*build(mid), pinned)
      low = mid
    except ValueError:
      high = mid - 1
  protocol, bench = build(low)
  _, ids, _ = dev.check_files(protocol, bench, pinned)
  with pytest.raises(ValueError, match='too many'):
    dev.check_files(*build(low + 1), pinned)
  every = [pid for key in dev.PANELS for pid in ids[key]]
  chunks = json.loads(protocol)['chunks']
  weird = '"\\\u2603\x01' * 100   # each character would escape to 2-6 in JSON
  parts = [dict(chunk=c, label=f'{c % 4}' + weird, protocol_sha256=f'{c % 4}' + weird, per_problem={}) for c in range(chunks)]
  for i, pid in enumerate(every):
    parts[i % chunks]['per_problem'][pid] = [dev.MAX_SAMPLES] * 3
  summary = dict(label=weird, per_problem={pid: [dev.MAX_SAMPLES] * 3 for part in parts for pid in part['per_problem']})
  conversions = ''.join(json.dumps(dict(checkpoint=f'gs://rebecca_east5/{k}' + weird)) for k in range(6))
  (tmp_path / 'chunks.txt').write_text('\n'.join(json.dumps(c) for c in parts))
  (tmp_path / 'summary.txt').write_text(json.dumps(summary))
  (tmp_path / 'conversions.txt').write_text(conversions)
  gcloud = tmp_path / 'gcloud'
  gcloud.write_text('#!/bin/sh\n'
                    f'test "$*" = "storage cat gs://b/x/chunk-*.json" && exec cat {tmp_path / "chunks.txt"}\n'
                    f'test "$*" = "storage cat gs://b/x/summary.json" && exec cat {tmp_path / "summary.txt"}\n'
                    f'test "$*" = "storage cat gs://b/x/conversion-*.json" && exec cat {tmp_path / "conversions.txt"}\n'
                    'exit 5\n')
  gcloud.chmod(0o755)
  proc = subprocess.run(['python3', '-c', dev.DEV_COUNTS, 'gs://b/x'], env=dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin'),
                        capture_output=True, text=True, timeout=60)
  assert proc.returncode == 0 and proc.stdout.startswith('DEV_COUNTS '), proc.stdout[:200]
  line = proc.stdout.strip()
  assert 65536 - 4096 < len(line) + 4096 and len(line) <= 65536   # near the limit, and within it
  got = json.loads(line[len('DEV_COUNTS '):])
  assert len(got['conversion_checkpoints']) == 3 and len(got['chunk_labels']) == 3 and len(got['protocol_sha256']) == 3
  assert all(set(v) <= set('0123456789?gs:/_.-rebcat')
             for v in got['chunk_labels'] + got['protocol_sha256'] + got['conversion_checkpoints'] + [got['label']])


def test_long_or_mixed_conversion_checkpoints_are_refused(controller):
  label, uri = dev.BASELINES[0], BASELINE_URIS[dev.BASELINES[0]]
  pp = per_problem_counts()
  summary = summary_for(uri, pp)
  fetched = dict(label=label, chunks=list(range(sweep.EVAL_PROTOCOL['chunks'])), chunk_labels=[label], protocol_sha256=[sweep.EVAL_SHA],
                 conversion_checkpoints=[uri], per_problem=pp)
  assert dev.per_problem_error(fetched, summary, label, uri) is None
  long_uri = 'gs://rebecca_east5/' + 'c' * 300 + '/model_params'
  assert dev.per_problem_error(dict(fetched, conversion_checkpoints=[long_uri]), summary, label, long_uri).startswith('conversion records')
  mixed = sorted([uri, BASELINE_URIS[dev.BASELINES[1]]])
  assert dev.per_problem_error(dict(fetched, conversion_checkpoints=mixed), summary, label, uri).startswith('conversion records')


def test_a_checkpoint_too_long_to_confirm_is_never_queued(controller):
  long_ckpt = f'{PREFIX}/{"d" * 300}/checkpoints/4/model_params'
  write(dev.RUNS_DIR / PACKCMP / 'checkpoints.json', manifest(
      PACKCMP, **{'long-ep1': dict(run='long', update=1, checkpoint=long_ckpt, saved=True),
                  'packed-ep1': dict(run='packed', update=100, checkpoint=ckpt('packed', 400), saved=True)}))
  controller.refresh()
  assert f'{PACKCMP}--long-ep1' not in controller.eval_todo() and f'{PACKCMP}--packed-ep1' in controller.eval_todo()
  assert any('longer than 299' in n for n in controller.sources['notes'])


def test_configure_refuses_a_changed_engine_wrapper(monkeypatch, tmp_path):
  isolate(monkeypatch, tmp_path)
  monkeypatch.setattr(base, 'ENGINE_SHA', '0' * 64)
  with pytest.raises(ValueError, match='engine wrapper'):
    dev.configure()


def test_batches_keep_order_and_fit(monkeypatch):
  monkeypatch.setattr(dev, 'MAX_COMMAND', 100)
  assert dev.batch_commands(['a' * 40, 'b' * 40, 'c' * 15, 'd' * 90]) == ['a' * 40 + '; ' + 'b' * 40 + '; ' + 'c' * 15, 'd' * 90]
  with pytest.raises(ValueError, match='exceeds'):
    dev.batch_commands(['e' * 101])


def test_launch_uses_the_dev_protocol_and_one_chunk_per_engine_on_a_v5p32(controller, monkeypatch):
  protocol, bench = files()
  label = controller.eval_todo()[0]
  assert label == dev.BASELINES[0]
  p = dict(hosts=4, session='placement', tpu_name='fake-tpu', phase='READY')
  controller.state['placements']['placement'] = p
  launched, staged = {}, {host: [] for host in range(4)}
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: None)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  commands, real_systemd_run, host_units = {}, sweep.systemd_run, {}

  def systemd_run(unit, command, env, log, work):
    launched[unit], commands[unit] = env, command
    return real_systemd_run(unit, command, env, log, work)

  monkeypatch.setattr(sweep, 'systemd_run', systemd_run)

  def ssh(placement, command, host, **kwargs):
    if not command.startswith('mkdir'):
      staged[host].append(command)
      return subprocess.CompletedProcess([], 0, stdout='', stderr='')
    # Acknowledge only the units whose launch this host's command carries.
    started = [unit for unit in placement['attempt']['units'][host] if f'--unit={unit} ' in command and f'&& echo {unit}' in command]
    host_units[host] = [unit for unit in launched if f'--unit={unit} ' in command]
    return subprocess.CompletedProcess([], 0, stdout='\n'.join(started), stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  controller.start_eval(p, label)
  assert p['phase'] == 'EVAL' and len(launched) == 16
  untoken = lambda cmds: [re.sub(r'\.(part|staging)-[0-9a-f]{12}', r'.\1-TOKEN', c) for c in cmds]   # noqa: E731
  assert all(untoken(cmds) == untoken(controller.stage_commands()) for cmds in staged.values())
  assert len({re.search(r'\.part-([0-9a-f]{12})', cmds[0]).group(1) for cmds in staged.values()}) == 1   # one staging call
  env = next(iter(launched.values()))
  assert env['CKPT'] == BASELINE_URIS[label] and env['PROTOCOL_SHA'] == sha256(protocol) == sweep.EVAL_SHA
  assert env['BENCHMARKS_SHA'] == sha256(bench) and env['HOSTS'] == 16 and env['CHUNKS'] == json.loads(protocol)['chunks']
  assert env['OUT_PREFIX'] == f'{PREFIX}/eval/{sha256(protocol)[:12]}/{label}'
  assert all(unit.startswith(f'e4bdev-eval-{label}-') for unit in launched)
  assert sorted(e['WORKER'] for e in launched.values()) == list(range(16))   # 4 * host + chip: one engine per chunk
  assert all(unit.endswith(f'-w{e["WORKER"]}') and e['CHIP'] == e['WORKER'] % 4 for unit, e in launched.items())
  # Host h runs workers 4h..4h+3 (eval_60k.check_eval reads their logs by that offset).
  assert {h: sorted(launched[u]['WORKER'] for u in units) for h, units in host_units.items()} == {
      h: list(range(4 * h, 4 * h + 4)) for h in range(4)}
  eval_dir = f'{controller.src()}/{base.REL_EVAL}'
  assert controller.engine_script() == f'{eval_dir}/eval_engine.sh' and controller.worker_script() == f'{eval_dir}/run_eval_chips.sh'
  assert {tuple(c[:6]) for c in commands.values()} == {('timeout', '--kill-after=30s', str(base.EVAL_DEADLINE), 'bash',
                                                          controller.engine_script(), controller.worker_script())}
  # The staged destinations are exactly the paths the engines run and read.
  joined = '; '.join(controller.stage_commands())
  for path in (controller.engine_script(), controller.worker_script(), f'{eval_dir}/benchmarks.jsonl', f'{eval_dir}/protocol.json'):
    q = re.escape(shlex.quote(path))
    assert re.search(rf'mv {q}\.staging-[0-9a-f]{{12}} {q}; fi', joined)
  assert controller.state['evals'][label]['checkpoint'] == BASELINE_URIS[label]
  assert controller.state['evals'][label]['origin']['source'] == 'baseline'


def test_engine_wrapper_accepts_the_staged_files_and_refuses_others(controller, tmp_path):
  protocol, bench = files()
  chunks = json.loads(protocol)['chunks']
  script = tmp_path / base.REL_EVAL / base.SCRIPT.name
  script.parent.mkdir(parents=True)
  script.write_text('echo WORKER_RAN; exit 9\n')
  gcloud = tmp_path / 'gcloud'
  listing = ''.join(f'gs://b/x/chunk-{c:02d}.json\\n' for c in range(chunks))
  gcloud.write_text(f'#!/bin/sh\nprintf "{listing}"\n')
  gcloud.chmod(0o755)
  def engine(contents_bench):
    script.with_name('protocol.json').write_bytes(dev.STAGED['protocol.json'])
    script.with_name('benchmarks.jsonl').write_bytes(contents_bench)
    env = dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin', HOST_BASE=str(tmp_path / 'shared'), LABEL='x',
               PROTOCOL_KEY=sweep.EVAL_SHA[:12], OUT_PREFIX='gs://b/x', CHUNKS=str(chunks), HOSTS='16', WORKER='3', CHIP='3',
               PROTOCOL_SHA=sweep.EVAL_SHA, BENCHMARKS_SHA=sweep.EVAL_PROTOCOL['benchmarks_sha256'])
    return subprocess.run(['bash', '-c', base.ENGINE, 'eval-engine', str(script), str(tmp_path / 'attempt')], env=env,
                          capture_output=True, text=True, timeout=30)

  ok = engine(dev.STAGED['benchmarks.jsonl'])
  assert ok.returncode == 0 and ok.stdout.splitlines() == ['EVAL_TODO generate=none', 'EVAL_HOST_DONE']
  bad = engine(dev.STAGED['benchmarks.jsonl'] + b'\n')
  assert bad.returncode == 3 and 'EVAL_FAILED data' in bad.stdout
  assert bench == dev.STAGED['benchmarks.jsonl']


@pytest.mark.parametrize('engines', [16, 8])   # v5p-32, v5p-16
def test_worker_script_gives_each_engine_its_chunks(controller, tmp_path, engines):
  """The approved worker script (run_eval_chips.sh) on the staged files, up to its EVAL_TODO line: engine w generates chunks
  c with c % engines == w, so with 16 chunks a v5p-32's 16 engines take one chunk each and a v5p-16's 8 take two."""
  chunks = sweep.EVAL_PROTOCOL['chunks']
  eval_dir = tmp_path / 'clone' / base.REL_EVAL
  eval_dir.mkdir(parents=True)
  for name, data in dev.STAGED.items():
    (eval_dir / name).write_bytes(data)
  (eval_dir / base.SCRIPT.name).write_bytes(base.script_bytes())
  (eval_dir / 'host_setup.sh').write_text('exit 0\n')
  gcloud = tmp_path / 'bin' / 'gcloud'
  gcloud.parent.mkdir()
  gcloud.write_text('#!/bin/sh\ntest "$1 $2" = "storage ls" || exit 5\necho "ERROR: One or more URLs matched no objects." >&2\nexit 1\n')
  gcloud.chmod(0o755)
  got = []
  for worker in range(engines):
    env = dict(os.environ, PATH=f'{gcloud.parent}:/usr/bin:/bin', REPO=str(tmp_path / 'clone'), RUNTIME=str(tmp_path / 'none'),
               HOST_BASE=str(tmp_path / 'shared'), LABEL='x', CKPT='gs://b/c/model_params', WORKER=str(worker), HOSTS=str(engines),
               OUT_PREFIX='gs://b/x', EVAL_KEY=sweep.EVAL_KEY, MODEL_REVISION='r', CHIP=str(worker % 4))
    proc = subprocess.run(['bash', str(eval_dir / base.SCRIPT.name)], env=env, capture_output=True, text=True, timeout=60)
    todo = [line for line in proc.stdout.splitlines() if line.startswith('EVAL_TODO generate=')]
    assert len(todo) == 1, proc.stdout + proc.stderr
    mine = [] if todo[0] == 'EVAL_TODO generate=none' else [int(c) for c in todo[0].split('=', 1)[1].split()]
    if mine:
      assert proc.returncode != 0 and 'EVAL_PHASE=convert' in proc.stdout   # stops at conversion: no runtime here
    else:
      assert proc.returncode == 0 and proc.stdout.splitlines()[-1] == 'EVAL_HOST_DONE'
    got.append(mine)
  assert got == [[c for c in range(chunks) if c % engines == w] for w in range(engines)]
  if chunks == 16:
    assert {len(a) for a in got} == ({1} if engines == 16 else {2})


# ------------------------------------------------------------------------------------------------ labels
def test_baselines_resolve_with_the_sweep_rule():
  state = sweep_state()
  got = {label: screen.baseline_entry(label, state) for label in dev.BASELINES}
  assert {label: entry['checkpoint'] for label, (entry, _) in got.items()} == BASELINE_URIS
  assert all(notes == [] and entry['saved'] for entry, notes in got.values())
  early = sweep_state(**{'full-fp32w-const-lr3e-5': dict(status='PLACED', step=809, updates=1212, mpu=2, output='sft-full', epochs=6)})
  assert not screen.baseline_entry('full-fp32w-const-lr3e-5-ep4', early)[0]['saved']   # saved 2 updates past the save step


def test_queue_puts_baselines_first_then_manifest_labels(controller):
  write(dev.RUNS_DIR / PACKCMP / 'checkpoints.json', manifest(
      PACKCMP, **{'packed-ep1': dict(run='packed', update=100, checkpoint=ckpt('packed', 400), saved=True),
                  'unpacked-ep1': dict(run='unpacked', update=100, checkpoint=ckpt('unpacked', 400), saved=True)}))
  write(dev.RUNS_DIR / LENCAP / 'checkpoints.json', manifest(
      LENCAP, **{'cap-ep1': dict(run='cap', update=173, checkpoint=ckpt('cap', 692), saved=True),
                 'ctrl-ep1': dict(run='ctrl', update=173, checkpoint=None, saved=False),
                 'Bad Label': dict(run='x', update=1, checkpoint=ckpt('x', 4), saved=True),
                 'euw4': dict(run='x', update=1, checkpoint='gs://rebecca_europe_west4/x/model_params', saved=True)}))
  controller.refresh()
  assert controller.eval_todo() == list(dev.BASELINES) + [f'{LENCAP}--cap-ep1', f'{PACKCMP}--packed-ep1', f'{PACKCMP}--unpacked-ep1']
  assert controller.state['evals'][f'{LENCAP}--ctrl-ep1']['status'] == 'PENDING'
  notes = controller.sources['notes']
  assert any('bad name or entry' in n for n in notes) and any('not a gs://rebecca_east5' in n for n in notes)
  assert any(f'{COOLDOWN}: manifest missing' in n for n in notes)
  controller.state['evals'][dev.BASELINES[0]]['status'] = 'DONE'
  controller.state['placements']['p'] = dict(session='p', eval=dev.BASELINES[1], phase='EVAL')
  assert controller.eval_todo()[0] == dev.BASELINES[2]


def test_a_baseline_that_differs_from_the_sweep_record_is_refused(controller):
  state = sweep_state()
  state['evals']['full-fp32w-lr6e-5-ep3'] = dict(status='DONE', checkpoint=f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/1212/model_params')
  write(dev.SWEEP_STATE, state)
  controller.refresh()
  assert 'full-fp32w-lr6e-5-ep3' not in controller.eval_todo()
  assert any('refused' in n for n in controller.sources['notes'])


@pytest.mark.parametrize('contents', [None, '{"runs": ', '[1, 2]', '{"runs": {}}'])
def test_missing_or_broken_sweep_state_resolves_no_baseline(controller, contents):
  if contents is None:
    dev.SWEEP_STATE.unlink()
  else:
    write(dev.SWEEP_STATE, contents)
  write(dev.RUNS_DIR / PACKCMP / 'checkpoints.json', manifest(
      PACKCMP, **{'packed-ep1': dict(run='packed', update=100, checkpoint=ckpt('packed', 400), saved=True)}))
  controller.refresh()
  assert controller.eval_todo() == [f'{PACKCMP}--packed-ep1']


@pytest.mark.skipif(not (dev.RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'supervisor-state.json').exists(),
                    reason='no live 26K sweep state on this machine')
def test_live_sweep_state_resolves_the_three_baselines():
  state = json.loads((dev.RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'supervisor-state.json').read_text())
  for label, uri in BASELINE_URIS.items():
    assert screen.baseline_entry(label, state)[0]['checkpoint'] == uri


# ------------------------------------------------------------------------------------------------ results
def per_problem_counts(correct=lambda i: i % 3):
  return {pid: [correct(i), 1, dev.COUNTS[key][1]] for key, ids in dev.PROBLEMS.items() for i, pid in enumerate(ids)}


def summary_for(uri, pp):
  benchmarks = {}
  for key, ids in dev.PROBLEMS.items():
    n = dev.COUNTS[key][1]
    c, v = sum(pp[i][0] for i in ids), sum(pp[i][1] for i in ids)
    acc = [pp[i][0] / n for i in ids]
    mean = sum(acc) / len(acc)
    benchmarks[key] = dict(problems=len(ids), samples=len(ids) * n, samples_per_problem=n, accuracy=c / (len(ids) * n),
                           accuracy_se=math.sqrt(sum((a - mean) ** 2 for a in acc) / (len(acc) - 1) / len(acc)),
                           pass_at_n=sum(1 for i in ids if pp[i][0]) / len(ids), all_n_correct=sum(1 for i in ids if pp[i][0] == n) / len(ids),
                           format_valid=v / (len(ids) * n), truncated=0.2, mean_completion_tokens=11000.0)
  problems = sum(b['problems'] for b in benchmarks.values())
  samples = sum(b['samples'] for b in benchmarks.values())
  return dict(label='x', problems=problems, samples=samples, protocol_sha256=[sweep.EVAL_SHA], benchmarks=benchmarks,
              format_valid=0.25, truncated=0.2, mean_completion_tokens=11000.0, timeouts=0, grader_errors=0, eos_appended=1,
              invalid_reasons={}, conversion=[dict(checkpoint=uri)])


def _bench(key, **fields):
  return lambda s: s['benchmarks'][key].update(fields)


@pytest.mark.parametrize('mutate, match', [
    (None, None),
    (lambda s: s.update(problems=s['problems'] - 1), 'problems /'),
    (lambda s: s.update(samples=s['samples'] // 2), 'problems /'),
    (lambda s: s['benchmarks']['math500'].update(problems=s['benchmarks']['math500']['problems'] - 1), 'math500 covers'),
    (lambda s: s['benchmarks']['aime26'].update(samples_per_problem=dev.COUNTS['aime26'][1] + 1,
                                                 samples=s['benchmarks']['aime26']['problems'] * (dev.COUNTS['aime26'][1] + 1)),
     'aime26 covers'),
    (lambda s: s['benchmarks'].pop('aime26'), 'benchmarks'),
    (lambda s: s['benchmarks'].update(gsm8kp={}), 'benchmarks'),
    (lambda s: s.update(protocol_sha256=[screen.PINNED_PROTOCOL_SHA]), 'protocol'),
    (lambda s: s.update(conversion=[dict(checkpoint='gs://rebecca_east5/other/model_params')]), 'checkpoint'),
    (lambda s: s.update(conversion=[None]), 'checkpoint'),
    (_bench('math500', accuracy=float('nan')), 'numbers'),
    (_bench('aime26', pass_at_n=1.5), 'numbers'),
    (_bench('aime26', accuracy_se=10 ** 309), 'numbers'),
    (lambda s: s.update(benchmarks=[]), 'not a summary'),
    (lambda s: s['benchmarks']['aime26'].update(samples_per_problem=float(dev.COUNTS['aime26'][1])), 'aime26 covers'),   # equal in Python
    (lambda s: s.update(problems=float(s['problems'])), 'problems /'),
    (lambda s: s.update(truncated=float('nan')), 'overall numbers'),
    (lambda s: s.pop('mean_completion_tokens'), 'overall numbers'),
])
def test_summary_must_cover_every_problem_with_its_n(controller, mutate, match):
  uri = BASELINE_URIS[dev.BASELINES[0]]
  summary = summary_for(uri, per_problem_counts())
  if mutate:
    mutate(summary)
  why = dev.summary_error(summary, uri)
  if match is None:
    assert why is None
  else:
    assert why and match in why


@pytest.mark.parametrize('case', ['ok', 'short_panel', 'wrong_n', 'missing_problem', 'sum_mismatch', 'wrong_label', 'cat_failed',
                                  'bad_counts', 'missing_chunk', 'malformed_summary', 'older_summary', 'not_an_object',
                                  'bool_chunks', 'null_counts', 'pass_at_n_differs', 'se_differs', 'other_chunk_label',
                                  'other_conversion'])
def test_finish_checks_the_summary_and_writes_the_relabeled_result(controller, monkeypatch, case):
  label = dev.BASELINES[2]
  uri = BASELINE_URIS[label]
  controller.state['evals'][label].update(status='PLACED', checkpoint=uri,
                                          origin=dict(source='baseline', source_label=label, run='full-fp32w-lr6e-5', update=606, checkpoint=uri))
  p = dict(hosts=4, session='placement', tpu_name='fake-tpu', phase='EVAL', eval=label,
           attempt=dict(id='a', units=[[]] * 4, started_at=0, log='/x/run-a'))
  pp = per_problem_counts()
  summary = summary_for(uri, pp)
  summary['label'] = label
  if case == 'short_panel':
    summary['benchmarks']['aime26']['problems'] -= 1
  if case == 'wrong_n':
    for b in summary['benchmarks'].values():
      b.update(samples_per_problem=b['samples_per_problem'] + 1, samples=b['problems'] * (b['samples_per_problem'] + 1))
    summary['samples'] = sum(b['samples'] for b in summary['benchmarks'].values())
  if case == 'pass_at_n_differs':   # in range, but not what the counts give
    summary['benchmarks']['aime26']['pass_at_n'] = 1 - summary['benchmarks']['aime26']['pass_at_n'] / 2
  if case == 'se_differs':
    summary['benchmarks']['math500']['accuracy_se'] += 0.001
  summary_line = json.dumps(summary)
  chunks = sweep.EVAL_PROTOCOL['chunks']
  fetched = dict(label=label, chunks=list(range(chunks)), chunk_labels=[label], protocol_sha256=[sweep.EVAL_SHA],
                 conversion_checkpoints=[uri], conversions=16, per_problem=pp,
                 summary_sha256=hashlib.sha256(summary_line.encode()).hexdigest())
  first_math, last_aime = dev.PROBLEMS['math500'][0], dev.PROBLEMS['aime26'][-1]
  if case == 'missing_problem':
    fetched['per_problem'] = {k: v for k, v in pp.items() if k != last_aime}
  elif case == 'sum_mismatch':   # one panel's total moves
    c, v, n = pp[first_math]
    fetched['per_problem'] = dict(pp, **{first_math: [c + 1 if c < n else c - 1, v, n]})
  elif case == 'wrong_label':
    fetched['label'] = dev.BASELINES[0]
  elif case == 'bad_counts':
    fetched['per_problem'] = dict(pp, **{last_aime: [0, 1, 2]})
  elif case == 'missing_chunk':
    fetched['chunks'] = list(range(chunks - 1))
  elif case == 'bool_chunks':
    fetched['chunks'] = [False, True] + list(range(2, chunks))
  elif case == 'null_counts':
    fetched['per_problem'] = dict(pp, **{first_math: None})
  elif case == 'other_chunk_label':
    fetched['chunk_labels'] = sorted([label, dev.BASELINES[0]])
  elif case == 'other_conversion':   # an earlier conversion of another checkpoint is still in the prefix
    fetched['conversion_checkpoints'] = sorted([uri, BASELINE_URIS[dev.BASELINES[0]]])
  elif case == 'older_summary':
    fetched['summary_sha256'] = hashlib.sha256(json.dumps(dict(summary, truncated=0.3)).encode()).hexdigest()
  commands = []

  def ssh(placement, command, host, **kwargs):
    assert host == 0
    commands.append(command)
    if not command.startswith('python3 -c '):
      assert shlex.split(command)[1] == f'{controller.src()}/{base.REL_EVAL}/aggregate.py'
      assert command.endswith(f'{controller.eval_out(label)} {label} {chunks}')
      line = 'SUMMARY {' if case == 'malformed_summary' else 'SUMMARY ' + summary_line
      return subprocess.CompletedProcess([], 0, stdout=line + '\n', stderr='')
    assert shlex.split(command)[2] == dev.DEV_COUNTS and shlex.split(command)[-1] == controller.eval_out(label)
    if case == 'cat_failed':
      return subprocess.CompletedProcess([], 1, stdout='CAT_FAILED 404\n', stderr='')
    line = 'DEV_COUNTS []' if case == 'not_an_object' else 'DEV_COUNTS ' + json.dumps(fetched)
    return subprocess.CompletedProcess([], 0, stdout=line + '\n', stderr='')

  failures = []
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failures.append(why))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'set_phase', lambda placement, phase, **kw: None)
  controller.finish_eval(p, label, 60)
  out = dev.RUN_DIR / 'results' / f'eval-{label}.json'
  if case != 'ok':
    assert len(failures) == 1 and not out.exists() and controller.state['evals'][label]['status'] == 'PLACED'
    if case in ('short_panel', 'wrong_n', 'malformed_summary'):
      assert len(commands) == 1
    return
  assert not failures and controller.state['evals'][label]['status'] == 'DONE' and len(commands) == 2
  saved = json.loads(out.read_text())
  protocol, bench = files()
  assert saved['protocol_sha256'] == sha256(protocol) and saved['benchmarks_sha256'] == sha256(bench)
  assert saved['selection_sha256'] == json.loads(protocol)['decided']['selection_sha256'] and saved['schema'] == dev.SCHEMA
  assert list(saved['benchmarks']) == saved['benchmark_order'] == ['math_l5_dev', 'aime_hist_dev'] == list(saved['per_problem'])
  assert saved['host_benchmark_keys'] == {'math_l5_dev': 'math500', 'aime_hist_dev': 'aime26'}
  assert not {'math500', 'aime26'} & (set(saved['benchmarks']) | set(saved['per_problem']))
  for key, name in (('math500', 'math_l5_dev'), ('aime26', 'aime_hist_dev')):
    assert saved['benchmarks'][name] == {k: summary['benchmarks'][key][k] for k in dev.NUMBERS}
    assert list(saved['per_problem'][name]) == dev.PROBLEMS[key] and all(saved['per_problem'][name][i] == pp[i] for i in dev.PROBLEMS[key])
  assert (saved['problems'], saved['samples']) == (summary['problems'], summary['samples'])
  assert (saved['checkpoint'], saved['source'], saved['run'], saved['update']) == (uri, 'baseline', 'full-fp32w-lr6e-5', 606)
  assert saved['out'] == f'{PREFIX}/eval/{sha256(protocol)[:12]}/{label}'
  assert set(controller.state['evals'][label]['summary']) == {'math_l5_dev', 'aime_hist_dev'}
  assert set(dev.load_results(dev.RUN_DIR / 'results')) == {label}


def test_pinned_aggregate_accepts_the_dev_ids(controller, tmp_path):
  """The pinned aggregate.py and DEV_COUNTS over fake chunk files of the dev problems give a SUMMARY and counts that
  pass this controller's checks: the reused benchmark keys and id prefixes work with the unchanged host code."""
  chunks, uri = sweep.EVAL_PROTOCOL['chunks'], BASELINE_URIS[dev.BASELINES[0]]
  by_chunk = {}
  for row in rows():
    n, correct = row['n'], int(row['problem_id'][-2:], 16) % (row['n'] + 1)
    part = by_chunk.setdefault(row['idx'] % chunks, dict(label='x', chunk=row['idx'] % chunks, protocol_sha256=sweep.EVAL_SHA, per_problem={},
                                                          per_source={}, invalid_reasons={}, samples=0, correct=0, valid=0,
                                                          truncated=0, completion_tokens=0))
    part['per_problem'][row['problem_id']] = [correct, n, n]
    src = part['per_source'].setdefault(row['source'], dict(problems=0, samples=0, correct=0, valid=0, truncated=0, completion_tokens=0))
    for target in (part, src):
      target.update(samples=target['samples'] + n, correct=target['correct'] + correct, valid=target['valid'] + n,
                    completion_tokens=target['completion_tokens'] + 1000 * n)
    src['problems'] += 1
  assert sorted(by_chunk) == list(range(chunks))
  (tmp_path / 'chunks.txt').write_text('\n'.join(json.dumps(c) for c in by_chunk.values()) + '\n')
  (tmp_path / 'conversion.txt').write_text(json.dumps(dict(checkpoint=uri)) + '\n')
  gcloud = tmp_path / 'gcloud'
  gcloud.write_text('#!/bin/sh\n'
                    f'test "$*" = "storage cat gs://b/x/chunk-*.json" && exec cat {tmp_path}/chunks.txt\n'
                    f'test "$*" = "storage cat gs://b/x/conversion-*.json" && exec cat {tmp_path}/conversion.txt\n'
                    f'test "$*" = "storage cp -q - gs://b/x/summary.json" && exec cat > {tmp_path}/summary.txt\n'
                    f'test "$*" = "storage cat gs://b/x/summary.json" && exec cat {tmp_path}/summary.txt\n'
                    'exit 5\n')
  gcloud.chmod(0o755)
  aggregate = tmp_path / 'aggregate.py'
  aggregate.write_bytes(screen.pinned('aggregate.py'))
  env = dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin')
  agg = subprocess.run(['python3', str(aggregate), 'gs://b/x', 'x', str(chunks)], env=env, capture_output=True, text=True, timeout=60)
  line = agg.stdout.strip().splitlines()[-1]
  assert line.startswith('SUMMARY '), agg.stdout + agg.stderr
  summary = json.loads(line[8:])
  assert dev.summary_error(summary, uri) is None
  assert {k: summary['benchmarks'][k]['problems'] for k in dev.PANELS} == {k: v[0] for k, v in dev.COUNTS.items()}
  per = subprocess.run(['python3', '-c', dev.DEV_COUNTS, 'gs://b/x'], env=env, capture_output=True, text=True, timeout=60)
  fetched = json.loads(per.stdout.strip()[len('DEV_COUNTS '):])
  assert dev.per_problem_error(fetched, summary, 'x', uri) is None
  assert dev.per_problem_error(fetched, summary, 'x', BASELINE_URIS[dev.BASELINES[1]]).startswith('conversion records')
  assert fetched['summary_sha256'] == sha256(line[8:].encode())


@pytest.mark.parametrize('case', ['ok', 'stale', 'duplicate', 'no_conversion', 'other_label', 'too_large'])
def test_dev_counts_program_reports_labels_and_conversions(tmp_path, case):
  chunks = [dict(label='x', chunk=0, protocol_sha256='s', per_problem={'math500-a': [1, 2, 2]}),
            dict(label='x', chunk=1, protocol_sha256='s', per_problem={'aime26-b': [0, 1, 2]})]
  if case == 'duplicate':   # a long duplicated id must not make a long reply
    long_id = 'math500-' + 'a' * 70000
    chunks[0]['per_problem'][long_id] = chunks[1]['per_problem'][long_id] = [1, 1, 2]
  if case == 'other_label':
    chunks[1]['label'] = 'y'
  summary = dict(label='x', per_problem={'math500-a': [1, 2, 2], 'aime26-b': [0, 1, 2]}, benchmarks={'big': 'ignored'})
  if case == 'stale':
    summary['per_problem'] = {'math500-a': [0, 2, 2], 'aime26-b': [1, 1, 2]}   # same totals, other problems
  if case == 'too_large':
    chunks[1]['per_problem']['aime26-b'] = [0, 1, 2, 'x' * 70000]
    summary['per_problem']['aime26-b'] = chunks[1]['per_problem']['aime26-b']
  conversions = [dict(checkpoint='gs://c/1/model_params', converted=10), dict(checkpoint='gs://c/1/model_params')]
  (tmp_path / 'chunks.txt').write_text('\n'.join(json.dumps(c) for c in chunks) + '\n')
  (tmp_path / 'summary.txt').write_text(json.dumps(summary))
  (tmp_path / 'conversions.txt').write_text(''.join(json.dumps(c) for c in conversions))   # concatenated, as gcloud cat gives them
  gcloud = tmp_path / 'gcloud'
  gcloud.write_text('#!/bin/sh\n'
                    f'test "$*" = "storage cat gs://b/x/chunk-*.json" && exec cat {tmp_path / "chunks.txt"}\n'
                    f'test "$*" = "storage cat gs://b/x/summary.json" && exec cat {tmp_path / "summary.txt"}\n'
                    f'test "$*" = "storage cat gs://b/x/conversion-*.json" && {{ test "$CASE" != no_conversion || exit 1; '
                    f'exec cat {tmp_path / "conversions.txt"}; }}\n'
                    'exit 5\n')
  gcloud.chmod(0o755)
  env = dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin', CASE=case)
  proc = subprocess.run(['python3', '-c', dev.DEV_COUNTS, 'gs://b/x'], env=env, capture_output=True, text=True, timeout=30)
  assert len(proc.stdout.splitlines()) == 1
  if case in ('ok', 'other_label'):
    assert proc.returncode == 0
    got = json.loads(proc.stdout[len('DEV_COUNTS '):])
    rest = json.dumps({k: v for k, v in summary.items() if k != 'per_problem'})
    assert got == dict(label='x', chunks=[0, 1], chunk_labels=['x'] if case == 'ok' else ['x', 'y'], protocol_sha256=['s'],
                       conversion_checkpoints=['gs://c/1/model_params'], conversions=2,
                       summary_sha256=hashlib.sha256(rest.encode()).hexdigest(), per_problem=summary['per_problem'])
  else:
    assert proc.returncode == 1 and len(proc.stdout) < 1000
    assert proc.stdout.split()[0] == {'stale': 'STALE_SUMMARY', 'duplicate': 'DUPLICATE_PROBLEM', 'no_conversion': 'CAT_FAILED',
                                      'too_large': 'TOO_LARGE'}[case]


def record(label, panels, sha='a' * 64):
  out = dict(label=label, schema=dev.SCHEMA, protocol_sha256=sha, checkpoint=ckpt(label, 1), benchmarks={}, per_problem={})
  for name, per_problem in panels.items():
    stats = dev.panel_stats(list(per_problem.values()))
    out['benchmarks'][name] = dict(stats, problems=len(per_problem), samples_per_problem=4, samples=4 * len(per_problem), truncated=0.2,
                                   mean_completion_tokens=11000.0)
    out['per_problem'][name] = per_problem
  return out


def test_compare_pairs_each_panel_against_the_baselines(tmp_path):
  a_ids, b_ids = [f'math500-dva-{i:012x}' for i in range(4)], [f'aime26-dvb-{i:012x}' for i in range(3)]
  ref, new = dev.BASELINES[0], f'{PACKCMP}--packed-ep1'
  results = {
      ref: record(ref, {'math_l5_dev': {k: [v, 4, 4] for k, v in zip(a_ids, (0, 1, 2, 1))}, 'aime_hist_dev': {k: [0, 4, 4] for k in b_ids}}),
      new: record(new, {'math_l5_dev': {k: [v, 4, 4] for k, v in zip(a_ids, (1, 2, 2, 2))}, 'aime_hist_dev': {k: [1, 4, 4] for k in b_ids}}),
  }
  for r in results.values():
    write(tmp_path / f'eval-{r["label"]}.json', r)
  write(tmp_path / 'eval-broken.json', '{')
  write(tmp_path / 'eval-onepanel.json', dict(results[new], label='onepanel', benchmarks={'math_l5_dev': results[new]['benchmarks']['math_l5_dev']}))
  write(tmp_path / 'eval-badcounts.json', dict(results[new], label='badcounts', per_problem=dict(results[new]['per_problem'], aime_hist_dev={b_ids[0]: [5, 4, 4]})))
  subset = dict(results[new]['per_problem'], math_l5_dev=dict(list(results[new]['per_problem']['math_l5_dev'].items())[:2]))
  write(tmp_path / 'eval-subset.json', dict(results[new], label='subset', per_problem=subset))   # counts for 2 of its 4 problems
  write(tmp_path / 'eval-otherschema.json', dict(results[new], label='otherschema', schema='e4b-math500-screen200-v1'))
  write(tmp_path / 'eval-nocheckpoint.json', dict(results[new], label='nocheckpoint', checkpoint=None))
  otherspp = dict(results[new]['benchmarks'], aime_hist_dev=dict(results[new]['benchmarks']['aime_hist_dev'], samples_per_problem=2))
  write(tmp_path / 'eval-otherspp.json', dict(results[new], label='otherspp', benchmarks=otherspp))
  # Internally contradictory: 100% accuracy over counts with no correct sample; a bogus id; a blank checkpoint.
  contradictory = dict(results[ref]['benchmarks'], aime_hist_dev=dict(results[ref]['benchmarks']['aime_hist_dev'], accuracy=1.0))
  write(tmp_path / 'eval-contradictory.json', dict(results[ref], label='contradictory', benchmarks=contradictory))
  bogus = record('bogus', {'math_l5_dev': {'math500-x': [1, 4, 4], **{k: [1, 4, 4] for k in a_ids[1:]}},
                           'aime_hist_dev': {k: [0, 4, 4] for k in b_ids}})
  write(tmp_path / 'eval-bogus.json', bogus)
  write(tmp_path / 'eval-blank.json', dict(results[new], label='blank', checkpoint=''))
  write(tmp_path / 'eval-badtotal.json', dict(results[new], label='badtotal', benchmarks=dict(
      results[new]['benchmarks'], math_l5_dev=dict(results[new]['benchmarks']['math_l5_dev'], samples=1))))
  floattotal = dict(results[new]['benchmarks']['math_l5_dev'])
  floattotal['samples'] = float(floattotal['samples'])   # the right total, but not an integer
  write(tmp_path / 'eval-floattotal.json', dict(results[new], label='floattotal', benchmarks=dict(results[new]['benchmarks'], math_l5_dev=floattotal)))
  loaded = dev.load_results(tmp_path)
  assert set(loaded) == set(results)
  text = dev.compare_text(loaded)
  blocks = text.split('\n\n')
  assert [b.splitlines()[0] for b in blocks] == ['math_l5_dev', 'aime_hist_dev']
  for block, name in zip(blocks, ('math_l5_dev', 'aime_hist_dev')):
    mean, se_, _ = screen.paired_difference(results[new]['per_problem'][name], results[ref]['per_problem'][name])
    row = next(line for line in block.splitlines() if line.startswith(new))
    assert f'{100 * mean:+.1f} +- {100 * se_:.1f}' in row
  assert dev.compare_text({}) == 'no dev results yet'


# ------------------------------------------------------------------------------------------------ placement and loop
@pytest.mark.parametrize('acc, zone, verdict', [
    ('v5p-64', 'us-east5-a', 'unsupported accelerator v5p-64'),
    ('v6e-32', 'us-east5-a', 'unsupported accelerator v6e-32'),
    ('v5p-32', 'us-east5-b', 'outside us-east5-a'),
    ('v5p-32', 'us-east5-a', None),
    ('v5p-16', 'us-east5-a', None),
])
def test_probe_refuses_other_types_and_zones(controller, monkeypatch, acc, zone, verdict):
  allowed = []

  def probe(self, rid, accelerator, central, allowed_exps):
    allowed.append(allowed_exps)
    return dict(zone=zone, tpu_name='tpu'), 'node'

  monkeypatch.setattr(sweep.Supervisor, 'probe_slot', probe)
  got = controller.probe_slot('slot', acc, {}, {'some-pool-experiment'})
  assert got == (verdict or (dict(zone=zone, tpu_name='tpu'), 'node'))
  assert allowed in ([], [{dev.EXP}])


def test_one_slice_at_a_time_and_v5p32_first(controller, monkeypatch):
  assert controller.usable() == ['v5p-32', 'v5p-16'] and sweep.PREFERENCE[:2] == ['v5p-32', 'v5p-16']
  claims, active = [], []
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'active_claims': active}[op])
  monkeypatch.setattr(sweep.Supervisor, 'claim', lambda self, rid, ident, node_id, acc, pool_exps: claims.append((acc, pool_exps)))
  controller.claim('slot', dict(zone='us-east5-a', tpu_name='tpu'), 'node', 'v5p-32', ['pool'])
  assert claims == [('v5p-32', [])]
  controller.state['placements']['p'] = dict(session='p', phase='EVAL')
  with pytest.raises(ValueError, match='only one'):
    controller.claim('slot2', dict(zone='us-east5-a', tpu_name='tpu2'), 'node2', 'v5p-16', [])
  del controller.state['placements']['p']
  active.append(dict(experiment_id=dev.EXP, resource_id='slot0', state='LAUNCHING', run_id='lost'))
  active.append(dict(experiment_id=screen.EXP, resource_id='slot9', state='RUNNING', run_id='screen'))   # not ours
  with pytest.raises(RuntimeError, match='unrecorded claims'):
    controller.claim('slot3', dict(zone='us-east5-a', tpu_name='tpu3'), 'node3', 'v5p-16', [])
  assert controller.stranded == active[:1]


def test_status_lists_the_queue_and_the_protocol(controller, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'lifecycles': {dev.EXP: 'ACTIVE'}, 'active_claims': []}[op])
  monkeypatch.setattr(controller, 'capacity', lambda: None)
  controller.tick()
  status = json.loads(sweep.STATUS_PATH.read_text())
  assert status['experiment'] == dev.EXP and status['protocol_sha256'] == sha256(files()[0]) and status['schema'] == dev.SCHEMA
  assert status['phase'] == 'PENDING_CAPACITY' and status['queue'] == list(dev.BASELINES)
  assert status['progress'] == dict(completed=0, total=3, unit='labels') and status['unrecorded_claims'] == []
  saved = json.loads(sweep.STATE_PATH.read_text())
  assert set(saved['evals']) == set(dev.BASELINES) and saved['runs'] == {}


def test_pause_writes_the_lifecycle_before_exiting(controller, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {dev.EXP: 'PAUSED'})
  with pytest.raises(SystemExit) as exit_info:
    controller.require_active()
  assert exit_info.value.code == 2 and json.loads(sweep.STATUS_PATH.read_text())['lifecycle'] == 'PAUSED'


def test_a_second_run_process_is_refused(controller, monkeypatch):
  import fcntl
  dev.RUN_DIR.mkdir(parents=True, exist_ok=True)
  with (dev.RUN_DIR / 'run.lock').open('a') as held:
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(sys, 'argv', ['dev_eval.py', 'run'])
    monkeypatch.setattr(dev, 'Supervisor', lambda: pytest.fail('the state was read before the lock'))
    with pytest.raises(SystemExit) as exit_info:
      dev.main()
    assert exit_info.value.code == 75


def global_loads(code):
  names = {ins.argval for ins in dis.get_instructions(code) if ins.opname in ('LOAD_GLOBAL', 'LOAD_NAME')}
  for const in code.co_consts:
    if isinstance(const, types.CodeType):
      names |= global_loads(const)
  return names


def test_inherited_screen_methods_use_no_screen_experiment_constants():
  """dev_eval.Supervisor inherits some screen_eval.Supervisor methods. Their globals resolve in screen_eval, so any that names
  a screen_eval constant (EXP, RUN_DIR, load_sources, ...) would act for the screen; such a method must be overridden."""
  generic = set(dir(builtins)) | {'sweep', 'base', 'json', 'time', 'subprocess', 'shlex', 'math'}
  own = vars(dev.Supervisor)
  inherited = {name: f for name, f in vars(screen.Supervisor).items() if isinstance(f, types.FunctionType) and name not in own}
  assert {'start_eval', 'drive', 'claim', 'wants_slot', 'eval_checkpoint', 'eval_todo', 'tick'} <= set(inherited)
  assert {name: global_loads(f.__code__) - generic for name, f in inherited.items() if global_loads(f.__code__) - generic} == {}
  # The check sees what it looks for: the overridden screen methods do name screen constants.
  overridden = {name: global_loads(f.__code__) - generic for name, f in vars(screen.Supervisor).items()
                if isinstance(f, types.FunctionType) and name in own}
  assert 'EXP' in overridden['unrecorded_claims'] and 'load_sources' in overridden['refresh'] and 'RUN_DIR' in overridden['finish_eval']


def test_service_runs_this_controller_and_stops_on_exit_2():
  text = (Path(dev.__file__).with_name('gemma4-e4b-hardmath-dev.service')).read_text()
  assert f'ExecStart=/usr/bin/python3 -u {Path(dev.__file__).resolve()} run' in text
  assert f'StandardOutput=append:{sweep.HERE / "runs" / dev.EXP / "supervisor.log"}' in text
  assert 'RestartPreventExitStatus=2' in text and 'Restart=on-failure' in text
