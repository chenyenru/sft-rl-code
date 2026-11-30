"""Offline checks for the pinned 60K checkpoint eval launcher."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_60k as ev  # noqa: E402

PREFIX = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl'
PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'


@pytest.fixture
def controller(monkeypatch, tmp_path):
  for name in ('EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE', 'EXPERIMENT_ID', 'RUN_DIR', 'STATE_PATH',
               'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET', 'RUNS', 'eval_labels', 'UNIT', 'RUNTIME'):
    monkeypatch.setattr(ev.sweep, name, getattr(ev.sweep, name))
  monkeypatch.setattr(ev, 'RUN_DIR', tmp_path / 'eval')
  monkeypatch.setattr(ev, 'TRAIN_STATE', tmp_path / 'training.json')

  def unexpected_remote_call(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args}, {kwargs}')

  for name in ('ssh', 'describe', 'jobman'):
    monkeypatch.setattr(ev.sweep, name, unexpected_remote_call)
  monkeypatch.setattr(ev.sweep, 'pool_member', lambda: False)
  ev.configure()
  return ev.Supervisor()


@pytest.mark.parametrize('epoch, step, microstep', [(1, 468, 1872), (2, 936, 3744), (3, 1404, 5616)])
def test_checkpoint_readiness_and_uri(controller, epoch, step, microstep):
  label = f'sft60k-ep{epoch}'
  assert controller.eval_checkpoint(label) is None
  run = dict(status='PLACED', step=step + 1, save_steps='468,936,1404', mpu=4, output='sft-full')
  write_state = lambda: ev.TRAIN_STATE.write_text(json.dumps({'runs': {ev.TRAIN_RUN: run}}))
  write_state()
  assert controller.eval_checkpoint(label) is None

  expected = (f'{PREFIX}/sft-full/full-fp32w-sft60k-const-lr3e-5/checkpoints/{microstep}/model_params', False)
  run['step'] = step + 2
  write_state()
  assert controller.eval_checkpoint(label) == expected
  run.update(step=step, status='DONE')
  write_state()
  contents = ev.TRAIN_STATE.read_bytes()
  assert controller.eval_checkpoint(label) == expected
  assert ev.TRAIN_STATE.read_bytes() == contents


def pinned_file(name):
  return subprocess.check_output(['git', 'show', f'c2eeacf:{ev.REL_EVAL}/{name}'], cwd=ev.sweep.REPO)


def test_protocol_and_output_are_pinned(controller):
  protocol = ev.sweep.EVAL_PROTOCOL
  assert controller.state['commit'] == 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'
  assert controller.state['runs'] == {}
  assert protocol == json.loads(pinned_file('protocol.json'))
  assert protocol['schema'] == 'e4b-openr1-math-benchmarks-v1'
  assert protocol['benchmark_order'] == ['aime26', 'math500', 'gsm8k_platinum']
  assert set(protocol['benchmarks']) == set(protocol['benchmark_order'])
  assert protocol['benchmarks_sha256'] == hashlib.sha256(pinned_file('benchmarks.jsonl')).hexdigest()
  assert ev.sweep.EVAL_SHA == PROTOCOL_SHA
  assert ev.sweep.EVAL_KEY == hashlib.sha256(json.dumps(protocol['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  for label in ev.LABELS:
    assert controller.eval_out(label) == f'{PREFIX}/eval/062355133fcc/{label}'


@pytest.mark.parametrize('in_pool', [False, True])
@pytest.mark.parametrize('with_v5p32', [False, True])
def test_capacity_never_probes_or_claims_a_v5p64(controller, monkeypatch, in_pool, with_v5p32):
  """v5p-64 is kept for the resumed 26K sweep (user 2026-11-29): a READY one is never probed or claimed, pool or not."""
  assert 'v5p-64' not in controller.usable()
  slices = [('v5p64:0', 'tpu-64', 'v5p-64')] + ([('v5p32:0', 'tpu-32', 'v5p-32')] if with_v5p32 else [])
  rows = [dict(resource_id=rid, region=ev.REGION, accelerator=acc) for rid, _, acc in slices]
  nodes = [dict(name=f'projects/p/locations/{ev.ZONE}/nodes/{name}', state='READY', health='HEALTHY', acceleratorType=acc,
                networkEndpoints=[{}] * ev.sweep.LAYOUTS[acc][0]['processes']) for _, name, acc in slices]
  answers = dict(active_claims=[], central_reservations={}, lifecycles={},
                 identities={rid: dict(tpu_name=name) for rid, name, _ in slices})
  monkeypatch.setattr(ev.sweep, 'jobman', lambda op, **kwargs: answers[op])
  monkeypatch.setattr(ev.sweep, 'gcloud_json', lambda args, timeout=90: (0, nodes))
  monkeypatch.setattr(controller, 'board', lambda: rows)
  monkeypatch.setattr(controller, 'eval_checkpoint', lambda _: ('gs://fake/model_params', False))
  intents = {}
  if in_pool:
    pool = dict(members=[rid for rid, _, _ in slices], runs={ev.sweep.POOL_RUN: dict(experiment=ev.EXP)},
                priority=[ev.sweep.POOL_RUN])
    monkeypatch.setattr(ev.sweep, 'pool_member', lambda: True)
    monkeypatch.setattr(ev.sweep, 'pool', lambda: pool)
    monkeypatch.setattr(ev.sweep, 'pool_lock', contextlib.nullcontext)
    monkeypatch.setattr(ev.sweep, 'write_intent', lambda **kw: intents.__setitem__(ev.sweep.POOL_RUN, dict(kw, at=1e18)))
    monkeypatch.setattr(ev.sweep, 'read_intents', lambda: dict(intents))
    monkeypatch.setattr(ev.sweep, 'units_alive', lambda: set())
  probed, claimed = [], []

  def probe(rid, acc, central, allowed):
    probed.append(acc)
    return dict(tpu_name=dict((r, n) for r, n, _ in slices)[rid], zone=ev.ZONE), 'node-' + rid

  monkeypatch.setattr(controller, 'probe_slot', probe)
  monkeypatch.setattr(controller, 'claim', lambda rid, ident, node_id, acc, pool_exps: claimed.append((rid, acc)))
  assert controller.wants_slot()
  controller.capacity()
  assert 'v5p-64' not in probed and all(acc != 'v5p-64' for _, acc in claimed)
  assert claimed == ([('v5p32:0', 'v5p-32')] if with_v5p32 else [])
  assert 'v5p64:0' not in controller.verdicts   # filtered out before any probe, not skipped after one


def test_four_host_launch_probes_and_stops_each_engine(controller, monkeypatch):
  label = ev.LABELS[0]
  p = dict(hosts=4, session='placement', tpu_name='fake-tpu', phase='READY')
  launched, probed, stopped, staged = {}, {}, {}, set()
  monkeypatch.setattr(controller, 'eval_checkpoint', lambda _: ('gs://fake/model_params', False))
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: None)
  monkeypatch.setattr(ev.sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])

  def systemd_run(unit, command, env, log, work):
    assert command[:3] == ['timeout', '--kill-after=30s', '14400']
    assert command[-2].endswith(f'/{ev.REL_EVAL}/run_eval_chips.sh')
    assert command[-3].endswith(f'/{ev.REL_EVAL}/eval_engine.sh')
    # systemd-run expands $ and % in its arguments: nothing that reaches it may contain them
    assert not any(('$' in c or '%' in c) for c in command), command
    launched[unit] = env, log
    return unit

  def ssh(placement, command, host, **kwargs):
    if command.startswith('set -e;'):
      assert controller.worker_script() in command and ev.SCRIPT_SHA in command and 'sha256sum --check' in command
      assert controller.engine_script() in command and ev.ENGINE_SHA in command
      staged.add(host)
      output = ''
    elif '.data.cancelled' in command:
      stop_command = command.split('systemctl stop ', 1)[1].split(' 2>/dev/null', 1)[0]
      stopped[host] = shlex.split(stop_command)
      output = 'STOPPED'
    elif command.startswith('mkdir'):
      assert staged == set(range(4))
      # Launch identity is persisted before remote SSH, even if the controller is interrupted here.
      saved = json.loads(ev.sweep.STATE_PATH.read_text())['placements']['placement']
      assert saved['attempt']['units'] == placement['attempt']['units']
      output = '\n'.join(placement['attempt']['units'][host])
      assert all(unit in command for unit in output.splitlines())
    elif command.startswith('python3 -c'):
      probed[host] = [word for word in shlex.split(command) if word in launched]
      output = json.dumps([dict(done=False, active=True)] * 4)
    else:
      assert command.startswith('rm -rf -- ')
      assert all(path.startswith(placement['attempt']['log'] + '.data/model') for path in shlex.split(command)[3:])
      output = ''
    return subprocess.CompletedProcess([], 0, stdout=output, stderr='')

  controller.state['placements']['placement'] = p
  monkeypatch.setattr(ev.sweep, 'systemd_run', systemd_run)
  monkeypatch.setattr(ev.sweep, 'ssh', ssh)
  controller.start_eval(p, label)
  assert p['phase'] == 'EVAL'
  units = p['attempt']['units']
  assert len(launched) == 16
  assert len({log for _, log in launched.values()}) == 16
  for host, local_units in enumerate(units):
    for chip, unit in enumerate(local_units):
      env, log = launched[unit]
      assert (env['WORKER'], env['HOSTS'], env['CHIP']) == (host * 4 + chip, 16, chip)
      assert env['PROTOCOL_SHA'] == PROTOCOL_SHA
      assert env['BENCHMARKS_SHA'] == ev.sweep.EVAL_PROTOCOL['benchmarks_sha256']
      assert log.endswith(f'-{host * 4 + chip}.log')
  compile(ev.PROBE, '<remote probe>', 'exec')
  controller.check_eval(p)
  assert probed == dict(enumerate(units))
  controller.fail_eval(p, 'test stop')
  assert stopped == dict(enumerate(units))
  assert controller.state['evals'][label]['status'] == 'PENDING'


def test_worker_diff_contains_only_chip_and_listing_changes():
  expected = pinned_file('run_eval.sh')
  replacements = (
      (b'echo EVAL_PHASE=setup\n',
       b'chip=${CHIP:-0}\necho EVAL_PHASE=setup\n'),
      (b'bash "$here/host_setup.sh"\n',
       b'flock "$base/.eval-setup.lock" bash "$here/host_setup.sh"'
       b'   # one setup per host when several engines share it\n'),
      (b'TPU_VISIBLE_CHIPS=0 TPU_PROCESS_PORT=8476\n',
       b'TPU_VISIBLE_CHIPS=$chip TPU_PROCESS_PORT=$((8476 + chip))\n'),
      (b'TPU_PROCESS_ADDRESSES=127.0.0.1:8476 ',
       b'TPU_PROCESS_ADDRESSES=127.0.0.1:$((8476 + chip)) '),
      (b'todo=()\ndone_chunks=$(gcloud storage ls "$out/chunk-*.json" 2>/dev/null || true)\n',
       b'# a failed listing is not an empty one: regenerating would overwrite a chunk another attempt already finished\n'
       b'if ! done_chunks=$(gcloud storage ls "$out/chunk-*.json" 2>"$work/ls-$w.err"); then\n'
       b'  [[ -z $done_chunks ]] && grep -qi "matched no objects" "$work/ls-$w.err" || '
       b'''{ echo "EVAL_FAILED listing: $(tail -c 300 "$work/ls-$w.err" | tr '\\n' ' ')"; exit 3; }\n'''
       b'fi\ntodo=()\n'),
  )
  for old, new in replacements:
    assert expected.count(old) == 1
    expected = expected.replace(old, new)
  assert ev.script_bytes() == expected


def add_placement(controller, phase='EVAL'):
  label = ev.LABELS[0]
  now = ev.time.time()
  p = dict(hosts=1, session='placement', resource_id='slot', tpu_name='fake-tpu', zone=ev.ZONE, node_id='123',
           phase=phase, phase_at=now, accelerator='v5p-16', claim={'claim_token': 'fake-token'})
  if phase == 'EVAL':
    p.update(eval=label, attempt=dict(id='a', started_at=now, units=[['engine-a', 'engine-b']],
                                     log='/fake/run-a', kind='eval'))
    controller.state['evals'][label].update(status='PLACED', checkpoint='gs://fake/model_params', session=p['session'])
  controller.state['placements'][p['session']] = p
  return p


def result(stdout='', returncode=0):
  return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr='')


@pytest.mark.parametrize('listing', ['present', 'missing', 'empty', 'multiple'])
def test_aggregate_requires_summary_object_on_host_zero(controller, monkeypatch, listing):
  p = add_placement(controller)
  label = p['eval']
  uri = controller.state['evals'][label]['checkpoint']
  summary = dict(protocol_sha256=[PROTOCOL_SHA], conversion=[dict(checkpoint=uri)],
                 benchmarks={name: dict(accuracy=0, accuracy_se=0, truncated=0)
                             for name in ev.sweep.EVAL_PROTOCOL['benchmarks']})
  attempts = []

  def ssh(placement, command, host, **kwargs):
    args = shlex.split(command)
    assert host == 0
    if args[0] == 'python3':
      assert args[1:] == [f'{controller.src()}/{ev.REL_EVAL}/aggregate.py', controller.eval_out(label), label, '20']
      attempts.append('aggregate')
      return result('SUMMARY ' + json.dumps(summary))
    if args[0] == 'gcloud':
      expected = f'{controller.eval_out(label)}/summary.json'
      assert args == ['gcloud', 'storage', 'ls', expected]
      attempts.append('list')
      return {'present': result(expected + '\n'), 'missing': result(returncode=1),
              'empty': result(), 'multiple': result(f'{expected}\n{expected}.backup\n')}[listing]
    if 'systemctl stop' in command:
      return result('STOPPED')
    assert args[0] == 'rm'
    return result()

  monkeypatch.setattr(ev.sweep, 'ssh', ssh)
  controller.finish_eval(p, label, 900)
  assert attempts == ['aggregate', 'list']
  assert p['phase'] == 'READY'
  entry = controller.state['evals'][label]
  output = ev.RUN_DIR / 'results' / f'eval-{label}.json'
  if listing == 'present':
    assert entry['status'] == 'DONE'
    assert json.loads(output.read_text()) == summary
  else:
    assert entry['status'] == 'PENDING' and entry['failures'] == 1
    assert 'summary' in entry['history'][-1]['why']
    assert not output.exists()


@pytest.mark.parametrize('reason', ['gone', 'replaced', 'not_ready', 'drain_deadline', 'drain_not_ready', 'external'])
def test_release_retains_engines_and_blocks_redispatch(controller, monkeypatch, reason):
  p = add_placement(controller)
  label, units = p['eval'], p['attempt']['units']
  stop_calls, capacity = [], []
  stopped = False
  nodes = {'gone': None, 'replaced': dict(id='456', state='READY'), 'not_ready': dict(id='123', state='STOPPING'),
           'drain_not_ready': dict(id='123', state='STOPPING')}

  def ssh(placement, command, host, **kwargs):
    assert host == 0
    if 'systemctl stop' in command:
      assert all(unit in command for unit in units[host])
      assert '/fake/run-a.data.cancelled' in command
      stop_calls.append(host)
      if not stopped:
        raise subprocess.TimeoutExpired('ssh', 120)
      return result('STOPPED')
    assert stopped and command.startswith('rm -rf -- /fake/run-a.data/model')
    return result()

  def jobman(op, **kwargs):
    return {ev.EXP: 'ACTIVE'} if op == 'lifecycles' else dict(state='CLOSED')

  monkeypatch.setattr(ev.sweep, 'ssh', ssh)
  monkeypatch.setattr(ev.sweep, 'jobman', jobman)
  monkeypatch.setattr(ev.sweep, 'describe', lambda *args: nodes.get(reason, dict(id='123', state='READY')))
  monkeypatch.setattr(ev.Supervisor, 'eval_checkpoint', lambda self, key: ('gs://fake/model_params', False) if key == label else None)
  if reason.startswith('drain_'):
    controller.fail_eval(p, 'engine stopped')
    assert p['phase'] == 'DRAINING'
    assert not controller.eval_todo()
    if reason == 'drain_deadline':
      p['phase_at'] -= ev.DRAIN_DEADLINE
    controller.drive(p)
  elif reason == 'external':
    controller.observe(p, 'RUNNING', phase='EVAL')
  else:
    controller.drive(p)

  assert p['phase'] == ('CLOSED' if reason == 'external' else 'RELEASING')
  assert controller.state['evals'][label]['status'] == 'PENDING'
  assert p['attempt'] is None
  # These pending unit IDs and the blocked label survive a process restart.
  controller = ev.Supervisor()
  orphan, = controller.state['orphans']
  assert orphan['attempt']['units'] == units and orphan['eval'] == label
  assert controller.eval_todo() == []
  controller.start_eval(dict(phase='READY', tpu_name='new-tpu'), label)
  monkeypatch.setattr(controller, 'capacity', lambda: capacity.append(controller.eval_todo()))
  controller.tick()
  if reason in ('gone', 'replaced'):
    assert stop_calls == []
  else:
    assert controller.state['orphans'] == [orphan] and capacity == []
    assert stop_calls
    stopped = True
    orphan['polled_at'] -= ev.sweep.POLL_EVERY
    controller.tick()
  assert controller.state['orphans'] == []
  assert capacity == [[label]]


def test_orphan_deadline_unblocks_label(controller, monkeypatch):
  p = add_placement(controller)
  label = p['eval']
  monkeypatch.setattr(controller, 'eval_checkpoint', lambda key: ('gs://fake/model_params', False) if key == label else None)
  controller.release(p, 'slice gone or replaced')
  orphan, = controller.state['orphans']

  def describe(*args):
    raise RuntimeError('describe failed')

  monkeypatch.setattr(ev.sweep, 'describe', describe)
  controller.chase_orphans()
  assert controller.state['orphans'] == [orphan]
  assert controller.eval_todo() == []
  orphan['since'] -= ev.ORPHAN_DEADLINE
  controller.chase_orphans()
  assert controller.eval_todo() == [label]


@pytest.mark.parametrize('state', ['collected', 'active', 'query_failed'])
def test_stop_checks_systemd_for_remaining_units(controller, monkeypatch, tmp_path, state):
  p = add_placement(controller)
  p['attempt']['log'] = str(tmp_path / 'run-a')
  sudo = tmp_path / 'sudo'
  sudo.write_text('#!/bin/sh\nexit 1\n')  # systemctl stop also returns an error for collected units
  sudo.chmod(0o755)
  systemctl = tmp_path / 'systemctl'
  systemctl.write_text(
      '#!/bin/sh\ntest "$*" = "list-units --all --plain --no-legend --no-pager engine-a.service engine-b.service" || exit 2\n'
      'case "$UNIT_STATE" in\n'
      '  active) printf "engine-b.service loaded active running Eval engine\\n" ;;\n'
      '  query_failed) exit 1 ;;\n'
      'esac\n')
  systemctl.chmod(0o755)
  env = dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin', UNIT_STATE=state)
  monkeypatch.setattr(ev.sweep, 'ssh', lambda p, command, host, **kwargs:
                      subprocess.run(['bash', '-c', command], env=env, capture_output=True, text=True, timeout=10))
  assert controller.stop_units(p) == (state == 'collected')
  assert (tmp_path / 'run-a.data.cancelled').exists()


@pytest.mark.parametrize('phase', ['SETUP', 'EVAL'])
@pytest.mark.parametrize('probe', ['ssh', 'describe'])
@pytest.mark.parametrize('error', [RuntimeError('probe failed'), subprocess.TimeoutExpired('probe', 120)])
def test_deadline_releases_even_when_probe_raises(controller, monkeypatch, phase, probe, error):
  p = add_placement(controller, phase)
  if phase == 'SETUP':
    p.update(setup_unit='setup', setup_started=True)
  deadline = ev.sweep.SETUP_DEADLINE if phase == 'SETUP' else ev.EVAL_DEADLINE
  now = p['phase_at'] + deadline - 1
  stop_calls = []

  def failed_probe():
    nonlocal now
    now += 2  # The deadline passes while the probe is running.
    raise error

  def describe(*args):
    if probe == 'describe':
      return failed_probe()
    return dict(id='123', state='READY')

  def ssh(placement, command, host, **kwargs):
    if 'systemctl stop' in command:
      stop_calls.append(command)
      raise error
    assert probe == 'ssh'
    return failed_probe()

  monkeypatch.setattr(ev.time, 'time', lambda: now)
  monkeypatch.setattr(ev.sweep, 'describe', describe)
  monkeypatch.setattr(ev.sweep, 'ssh', ssh)
  monkeypatch.setattr(ev.sweep, 'jobman', lambda *args, **kwargs: dict(state='RUNNING'))
  controller.drive(p)
  assert p['phase'] == 'RELEASING'
  orphan, = controller.state['orphans']
  assert len(stop_calls) == 1
  if phase == 'SETUP':
    assert orphan['setup_unit'] == 'setup'
    assert controller.state['pool_skip'][p['resource_id']] > now
    assert p['release_reason'] == 'SETUP exceeded setup deadline'
  else:
    assert orphan['attempt']['units'] == [['engine-a', 'engine-b']]
    assert controller.state['evals'][ev.LABELS[0]]['failures'] == 1
    assert p['release_reason'] == 'eval attempt over 4 h'


@pytest.fixture
def engine_files(tmp_path):
  script = tmp_path / ev.REL_EVAL / ev.SCRIPT.name
  script.parent.mkdir(parents=True)
  script.write_bytes(ev.script_bytes())
  for name in ('protocol.json', 'benchmarks.jsonl'):
    script.with_name(name).write_bytes(pinned_file(name))
  out = f'{PREFIX}/eval/062355133fcc/sft60k-ep1'
  fake_gcloud = tmp_path / 'gcloud'
  fake_gcloud.write_text(
      '#!/bin/bash\nset -eu\n[[ "$*" == "storage ls $OUT_PREFIX/chunk-*.json" ]]\n'
      'printf "list\\n" >> "$CALLS"\n'
      'if [[ -n $LIST_OUTPUT ]]; then printf "%s\\n" "$LIST_OUTPUT"; fi\n'
      'if [[ -n $LIST_ERROR ]]; then printf "%s\\n" "$LIST_ERROR" >&2; exit 1; fi\n')
  fake_gcloud.chmod(0o755)
  fake_df = tmp_path / 'df'
  # free space rises to FREE_AFTER_GB once the vLLM compile cache is gone (FREE_GB while it exists)
  fake_df.write_text('#!/bin/sh\nif test -d "$VLLM_CACHE_ROOT/torch_compile_cache"; then printf "%sG\\n" "$FREE_GB"; '
                     'else printf "%sG\\n" "${FREE_AFTER_GB:-$FREE_GB}"; fi\n')
  fake_df.chmod(0o755)
  script.with_name('host_setup.sh').write_text('test -d "$HOST_BASE/models"\n')
  env = dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin', HOST_BASE=str(tmp_path / 'shared'), CHUNKS='20',
             LABEL='sft60k-ep1', PROTOCOL_KEY=PROTOCOL_SHA[:12], RUNTIME=str(tmp_path), CKPT='fake-ckpt',
             MODEL_REVISION='test', REPO=str(tmp_path), OUT_PREFIX=out, EVAL_KEY='test', HOSTS='4', CHIP='0', WORKER='0',
             PROTOCOL_SHA=PROTOCOL_SHA, BENCHMARKS_SHA=hashlib.sha256(pinned_file('benchmarks.jsonl')).hexdigest(),
             LIST_OUTPUT='', LIST_ERROR='', FREE_GB='0', CALLS=str(tmp_path / 'gcloud-calls'), COMPARE='',
             VLLM_CACHE_ROOT=str(tmp_path / 'vllm-cache'), FREE_AFTER_GB='')   # never the test runner's own cache
  (tmp_path / 'shared/models').mkdir(parents=True)
  return script, env


@pytest.mark.parametrize('runner', ['worker', 'wrapper'])
@pytest.mark.parametrize('listing', ['denied', 'failed_partial', 'no_match', 'empty', 'assigned_done'])
def test_chunk_listing_is_fail_closed(tmp_path, engine_files, runner, listing):
  script, env = engine_files
  attempt = tmp_path / 'attempt'
  out = env['OUT_PREFIX']
  if listing in ('denied', 'failed_partial'):
    env['LIST_ERROR'] = '403 Permission denied' if listing == 'denied' else 'One wildcard matched no objects'
    if listing == 'failed_partial':
      env['LIST_OUTPUT'] = f'{out}/chunk-00.json'
  elif listing == 'no_match':
    env['LIST_ERROR'] = 'ERROR: One or more URLs matched no objects.'
  elif listing == 'assigned_done':
    env['LIST_OUTPUT'] = '\n'.join(f'{out}/chunk-{c:02d}.json' for c in range(0, 20, 4))
  cmd = (['bash', str(script)] if runner == 'worker'
         else ['bash', '-c', ev.ENGINE, 'eval-engine', str(script), str(attempt)])
  proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
  assert Path(env['CALLS']).read_text().splitlines() == ['list']
  if listing in ('denied', 'failed_partial'):
    assert proc.returncode != 0 and 'EVAL_FAILED listing:' in proc.stdout
    assert 'EVAL_PHASE=convert' not in proc.stdout
  elif listing == 'assigned_done':
    assert proc.returncode == 0 and 'EVAL_HOST_DONE' in proc.stdout
    assert 'EVAL_PHASE=convert' not in proc.stdout
  else:
    assert proc.returncode != 0 and 'EVAL_FAILED disk:' in proc.stdout
    assert 'EVAL_FAILED listing:' not in proc.stdout



@pytest.mark.parametrize('after', ['60', '35'])
def test_low_disk_clears_only_the_vllm_compile_cache(tmp_path, engine_files, after):
  script, env = engine_files
  env.update(LIST_ERROR='ERROR: One or more URLs matched no objects.', FREE_GB='31', FREE_AFTER_GB=after)
  cache = Path(env['VLLM_CACHE_ROOT'])
  (cache / 'torch_compile_cache/aefbfaf086/rank_0_0').mkdir(parents=True)
  (cache / 'torch_compile_cache/aefbfaf086/rank_0_0/entry').write_text('x')
  (cache / 'modelinfos').mkdir()
  rpy = tmp_path / 'venv/bin/python'
  rpy.parent.mkdir(parents=True)
  rpy.write_text('#!/bin/sh\necho CONVERT_CALLED\nexit 7\n')
  rpy.chmod(0o755)
  proc = subprocess.run(['bash', '-c', ev.ENGINE, 'eval-engine', str(script), str(tmp_path / 'attempt')],
                        env=env, capture_output=True, text=True, timeout=10)
  assert not (cache / 'torch_compile_cache').exists() and (cache / 'modelinfos').is_dir()
  if after == '60':
    assert 'CONVERT_CALLED' in proc.stdout and 'EVAL_FAILED disk' not in proc.stdout
  else:
    assert proc.returncode != 0 and 'EVAL_FAILED disk: 35 GB free' in proc.stdout and 'CONVERT_CALLED' not in proc.stdout


def test_enough_disk_keeps_the_vllm_compile_cache(tmp_path, engine_files):
  script, env = engine_files
  env.update(LIST_ERROR='ERROR: One or more URLs matched no objects.', FREE_GB='80')
  cache = Path(env['VLLM_CACHE_ROOT']) / 'torch_compile_cache'
  cache.mkdir(parents=True)
  rpy = tmp_path / 'venv/bin/python'
  rpy.parent.mkdir(parents=True)
  rpy.write_text('#!/bin/sh\necho CONVERT_CALLED\nexit 7\n')
  rpy.chmod(0o755)
  proc = subprocess.run(['bash', '-c', ev.ENGINE, 'eval-engine', str(script), str(tmp_path / 'attempt')],
                        env=env, capture_output=True, text=True, timeout=10)
  assert 'CONVERT_CALLED' in proc.stdout and cache.is_dir()

@pytest.mark.parametrize('filename', ['protocol.json', 'benchmarks.jsonl'])
def test_engine_rejects_changed_pinned_inputs_before_gcloud(tmp_path, engine_files, filename):
  script, env = engine_files
  with script.with_name(filename).open('ab') as file:
    file.write(b'\n')
  proc = subprocess.run(['bash', '-c', ev.ENGINE, 'eval-engine', str(script), str(tmp_path / 'attempt')],
                        env=env, capture_output=True, text=True, timeout=10)
  assert proc.returncode != 0 and 'EVAL_FAILED data:' in proc.stdout and filename in proc.stdout
  assert not Path(env['CALLS']).exists()


def test_engine_wrappers_share_conversion_and_reuse_raw_and_graded_chunks(tmp_path, engine_files):
  script, env = engine_files
  attempt = tmp_path / 'attempt'
  env.update(LIST_ERROR='ERROR: One or more URLs matched no objects.', FREE_GB='80')
  rpy = tmp_path / 'venv/bin/python'
  rpy.parent.mkdir(parents=True)
  rpy.symlink_to(sys.executable)
  script.with_name('convert.py').write_text(
      'from pathlib import Path\nimport sys\n'
      'model = Path(sys.argv[sys.argv.index("--out") + 1])\n'
      'model.mkdir()\n(model / ".merged").touch()\n'
      'with (model.parent / "conversions").open("a") as f: f.write("convert\\n")\n')
  script.write_text(
      'set -eu\nwork=$HOST_BASE/eval/$LABEL/$PROTOCOL_KEY\n'
      'test -e "$work/model/.merged"\n'
      'for dir in raw graded; do\n'
      '  f=$work/$dir/chunk-$WORKER\n'
      '  if [[ ${EXPECT_CACHE:-} == 1 ]]; then test -f "$f"; else touch "$f"; fi\n'
      'done\nrm -rf "$work/model"\necho EVAL_HOST_DONE\n')
  cmd = ['bash', '-c', ev.ENGINE, 'eval-engine', str(script)]
  engines = [subprocess.Popen(cmd + [str(attempt)], env=dict(env, WORKER=str(chip), CHIP=str(chip)),
                              stdout=subprocess.PIPE, text=True) for chip in range(4)]
  for engine in engines:
    output, _ = engine.communicate(timeout=10)
    assert engine.returncode == 0 and 'EVAL_HOST_DONE' in output
  assert (attempt / 'model/.merged').exists()
  assert (attempt / 'conversions').read_text().splitlines() == ['convert']
  proc = subprocess.run(cmd + [str(tmp_path / 'retry')], env=dict(env, EXPECT_CACHE='1', CHIP='2'), capture_output=True,
                        text=True, timeout=10)
  assert proc.returncode == 0 and 'EVAL_HOST_DONE' in proc.stdout
