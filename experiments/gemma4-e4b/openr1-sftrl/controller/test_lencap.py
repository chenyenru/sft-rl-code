"""Offline checks for the length-cap experiment (controller/lencap.py, controller/lencap_build.py). No TPU, Jobman or bucket:
remote calls are stubbed, and the host build runs locally against a fake `gcloud` and a fake `tokenizers`.

  python3 -m pytest -q controller/test_lencap.py
"""
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import time

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lencap as lc  # noqa: E402

sweep, s60, ev = lc.sweep, lc.s60, lc.ev
SPEC = lc.load_spec()
INDEX_PATH = Path(SPEC['data']['index'])
needs_index = pytest.mark.skipif(not INDEX_PATH.exists(), reason='no local row index')
BASELINE_STATE = sweep.HERE / 'runs/gemma4-e4b-openr1-sftrl-20261112/supervisor-state.json'
PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'
PREFIX = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl'


def sha(data):
  return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


@pytest.fixture(scope='module')
def index():
  if not INDEX_PATH.exists():
    pytest.skip('no local row index')
  return lc.load_index(INDEX_PATH, SPEC['data']['index_sha256'])


@pytest.fixture(scope='module')
def recipe():
  return lc.pinned_recipe(SPEC)


@pytest.fixture(scope='module')
def ctx():
  return lc.load_context()


def spec_with(**params):
  spec = json.loads(json.dumps(SPEC))
  spec['parameters'].update(params)
  return spec


def context_from(spec, recipe, index):
  """A Context for other settings, with stand-in file SHA-256s (no full file needed)."""
  frozen, rows = lc.derive(spec, recipe, index)
  for role in lc.ROLES:
    frozen['arms'][role]['train_jsonl_sha256'] = sha(role)
    frozen['arms'][role]['recipe_sha256'] = sha(lc.arm_recipe_bytes(recipe, frozen, role))
  return lc.Context(spec, recipe, frozen, rows, workers={})


# ------------------------------------------------------------------------------------------------ settings and arms
def test_lr_tags_are_exact_and_unit_safe():
  assert [lc.lr_tag(x) for x in (6e-5, 3e-05, 1e-4, 1.5e-5, 2.25e-6)] == ['6e-5', '3e-5', '1e-4', '1p5e-5', '2p25e-6']


@pytest.mark.parametrize('params, error', [
    (dict(response_token_cap=0), 'response_token_cap'), (dict(response_token_cap=10240.0), 'response_token_cap'),
    (dict(control_seed=-1), 'control_seed'), (dict(learning_rate=0), 'learning_rate'), (dict(learning_rate=True), 'learning_rate'),
    (dict(epochs=0), 'epochs'), (dict(epochs=7), 'epochs'), (dict(extra=1), 'exactly')])
def test_spec_rejects_bad_parameters(tmp_path, params, error):
  path = tmp_path / 'spec.json'
  path.write_text(json.dumps(spec_with(**params)))
  with pytest.raises(ValueError, match=error):
    lc.load_spec(path)


def check_arms(index, frozen, rows, cap):
  n = len([r for r in index if r['tokens'] <= cap])
  assert rows['cap'] == [r['i'] for r in index if r['tokens'] <= cap]
  assert len(rows['cap']) == len(rows['control']) == frozen['rows'] == n
  assert rows['control'] == sorted(set(rows['control'])) and set(rows['control']) <= set(range(len(index)))
  cap_arm, ctrl = frozen['arms']['cap'], frozen['arms']['control']
  assert cap_arm['by_source'] == ctrl['by_source']                     # stratified by source
  assert cap_arm['max_response_tokens'] <= cap and cap_arm['rows_over_cap'] == 0
  assert ctrl['rows_over_cap'] > 0                                      # drawn from all rows, not only short ones
  assert frozen['updates_per_epoch'] == n // 128 and frozen['untrained_row_passes'] == frozen['epochs'] * (n % 128)
  assert frozen['updates'] == frozen['updates_per_epoch'] * frozen['epochs']
  assert frozen['epoch_checkpoint_updates'] == [frozen['updates_per_epoch'] * k for k in range(1, frozen['epochs'] + 1)]
  for role in lc.ROLES:
    a = frozen['arms'][role]
    assert f'cap{cap}' in a['data_uri'] and a['data_uri'].endswith('/sft/train.jsonl') and a['data_uri'].startswith(PREFIX + '/data/')
    assert f'{cap}' in a['run'] and f'lr{lc.lr_tag(frozen["parameters"]["learning_rate"])}' in a['run']
    assert a['run'].endswith(f'-{frozen["epochs"]}ep')
  assert cap_arm['data_uri'] != ctrl['data_uri'] and cap_arm['run'] != ctrl['run']


@needs_index
def test_default_setting_10240_lr6e5_2ep(index, recipe):
  frozen, rows = lc.derive(SPEC, recipe, index)
  check_arms(index, frozen, rows, 10240)
  assert (frozen['rows'], frozen['updates_per_epoch'], frozen['updates']) == (22209, 173, 346)
  assert frozen['epoch_checkpoint_updates'] == [173, 346] and frozen['save_steps'] == '173,346'
  assert frozen['untrained_row_passes'] == 130
  assert frozen['arms']['cap']['mean_response_tokens'] == pytest.approx(4697.1, abs=0.05)
  assert frozen['arms']['control']['mean_response_tokens'] == pytest.approx(5849, abs=60)   # close to the full set's 5,849
  assert [x['label'] for x in frozen['eval_labels']] == [
      'lencap-cap10240-lr6e-5-2ep-ep2', 'lencap-ctrl10240s0-lr6e-5-2ep-ep2',
      'lencap-cap10240-lr6e-5-2ep-ep1', 'lencap-ctrl10240s0-lr6e-5-2ep-ep1']   # each arm's epoch 2 before epoch 1
  assert [x['update'] for x in frozen['eval_labels']] == [346, 346, 173, 173]
  assert frozen['arms']['control']['data_uri'] == f'{PREFIX}/data/1b22ce843fa4-t1-h500-rl0.5-s0-ctrl22209-cap10240-seed0/sft/train.jsonl'


@needs_index
def test_second_setting_8192_lr3e5_1ep(index, recipe):
  frozen, rows = lc.derive(spec_with(response_token_cap=8192, learning_rate=3e-5, epochs=1), recipe, index)
  check_arms(index, frozen, rows, 8192)
  assert (frozen['rows'], frozen['updates_per_epoch'], frozen['updates']) == (19817, 154, 154)
  assert frozen['epoch_checkpoint_updates'] == [154] and frozen['save_steps'] == ''
  assert frozen['arms']['cap']['mean_response_tokens'] == pytest.approx(4160.6, abs=0.05)
  assert frozen['arms']['control']['mean_response_tokens'] == pytest.approx(5817, abs=60)
  assert [x['label'] for x in frozen['eval_labels']] == ['lencap-cap8192-lr3e-5-1ep-ep1', 'lencap-ctrl8192s0-lr3e-5-1ep-ep1']


@needs_index
def test_selection_is_deterministic_and_seeded(index, recipe):
  a = lc.derive(SPEC, recipe, index)
  assert lc.derive(SPEC, recipe, index) == a
  other_frozen, other_rows = lc.derive(spec_with(control_seed=1), recipe, index)
  assert other_rows['cap'] == a[1]['cap'] and other_rows['control'] != a[1]['control']
  assert other_frozen['arms']['control']['by_source'] == a[0]['arms']['control']['by_source']
  assert other_frozen['arms']['control']['data_uri'].endswith('-ctrl22209-cap10240-seed1/sft/train.jsonl')
  assert other_frozen['arms']['control']['run'] == 'lencap-ctrl10240s1-lr6e-5-2ep'


@needs_index
def test_frozen_files_match_the_spec_and_index(ctx, index, recipe):
  frozen, rows = lc.derive(SPEC, recipe, index)
  assert lc.strip_file_keys(ctx.frozen) == frozen and ctx.rows == rows
  for role in lc.ROLES:
    a = ctx.arms[role]
    assert (lc.FROZEN / a['rows_file']).read_text() == lc.rows_text(rows[role])
    assert (lc.FROZEN / a['recipe_file']).read_bytes() == ctx.recipe_bytes(role)
    assert len(a['train_jsonl_sha256']) == 64
  assert {p.name for p in lc.FROZEN.iterdir()} == {'arms.json'} | {ctx.arms[r][k] for r in lc.ROLES for k in ('rows_file', 'recipe_file')}


@needs_index
def test_freeze_reproduces_the_committed_files(tmp_path, index):
  if not Path(SPEC['data']['local_full_copy']).exists():
    pytest.skip('no local copy of the full file')
  lc.freeze(frozen_dir=tmp_path, index=index)
  for path in lc.FROZEN.iterdir():
    assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name


def test_stale_or_tampered_frozen_files_are_refused(tmp_path):
  frozen_dir = tmp_path / 'lencap'
  shutil.copytree(lc.FROZEN, frozen_dir)
  spec_path = tmp_path / 'spec.json'
  spec_path.write_text(json.dumps(spec_with(learning_rate=3e-5)))
  with pytest.raises(ValueError, match='other settings'):
    lc.load_context(spec_path=spec_path, frozen_dir=frozen_dir, check_index=False)
  arms = json.loads((frozen_dir / 'arms.json').read_text())
  rows_file = frozen_dir / arms['arms']['control']['rows_file']
  rows_file.write_text(''.join(line + '\n' for line in rows_file.read_text().splitlines()[:-1]))   # one row dropped
  with pytest.raises(ValueError, match='SHA-256'):
    lc.load_context(frozen_dir=frozen_dir, check_index=False)


# ------------------------------------------------------------------------------------------------ recipe
def test_arm_recipes_equal_the_pinned_recipe_except_data(ctx, recipe):
  keys = set(lc.ARM_RECIPE_KEYS)
  arms = {role: json.loads(ctx.recipe_bytes(role)) for role in lc.ROLES}
  for role, r in arms.items():
    assert {k: v for k, v in r.items() if k not in keys} == {k: v for k, v in recipe.items() if k not in keys}
    assert r['maxtext_args'] == recipe['maxtext_args']
    assert (r['train_jsonl'], r['train_jsonl_sha256'], r['training_rows']) == (
        ctx.arms[role]['data_uri'], ctx.arms[role]['train_jsonl_sha256'], 22209)
    assert (r['epochs'], r['max_epochs'], r['learning_rate'], r['optimizer_updates']) == (2, 2, 6e-5, 346)
  assert {k for k in set(arms['cap']) | set(arms['control']) if arms['cap'].get(k) != arms['control'].get(k)} == {
      'experiment', 'status', 'train_jsonl', 'train_jsonl_sha256', 'lencap'}
  args = dict(a.split('=', 1) for a in recipe['maxtext_args'])
  assert recipe['global_batch_size'] == 128 and recipe['max_length'] == 17408 and recipe['packing'] is False
  assert (args['lr_schedule_type'], args['warmup_steps_fraction'], args['learning_rate_final_fraction']) == ('cosine', '0.03', '0.1')
  assert (args['adam_b1'], args['adam_b2'], args['adam_eps'], args['adam_weight_decay']) == ('0.9', '0.95', '1e-8', '0.0')
  assert recipe['gradient_clipping_threshold'] == 1.0 and args['weight_dtype'] == 'float32'
  assert (args['max_target_length'], args['packing'], args['enable_data_shuffling'], args['data_shuffle_seed']) == ('17408', 'false', 'false', '42')


@pytest.mark.skipif(not BASELINE_STATE.exists(), reason='no baseline sweep state')
def test_run_specs_match_the_baseline_runs(ctx):
  before = BASELINE_STATE.read_bytes()
  base = json.loads(before)['runs']
  specs = ctx.run_specs()
  assert list(specs) == [ctx.arms['cap']['run'], ctx.arms['control']['run']]
  for spec in specs.values():
    for ref in ('sweep-fp32w-lr3e-5', 'full-fp32w-lr6e-5'):
      for key in ('checkpoint_every', 'keep', 'maxtext_overrides'):
        assert spec[key] == base[ref][key], (ref, key)
    assert spec['lr'] == base['full-fp32w-lr6e-5']['lr'] and spec['epoch_checkpoints'] is True and spec['epochs'] == 2
  assert BASELINE_STATE.read_bytes() == before


def test_worker_and_recipe_come_from_their_pins(ctx):
  assert set(ctx.workers) == {'run_sft.py', 'batch_checks.py'}
  for name, data in ctx.workers.items():
    assert sha(data) == SPEC['worker']['files'][name]
  assert b'SFT_RECIPE_PATH' in ctx.workers['run_sft.py'] and b'train_jsonl_sha256' in ctx.workers['run_sft.py']
  assert b'UPDATES_PER_EPOCH = ROWS // GLOBAL' in ctx.workers['run_sft.py']   # the partial-batch rule derive() assumes


# ------------------------------------------------------------------------------------------------ controller fixtures
SWEEP_NAMES = ('EXPERIMENT_ID', 'POOL_RUN', 'UNIT', 'RECIPE', 'RUN_DIR', 'STATE_PATH', 'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET',
               'RUNTIME', 'RUNS', 'eval_labels', 'EVAL_ACCELERATORS', 'EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE',
               'ssh', 'describe', 'jobman', 'pool_member', 'per_host', 'systemd_run', 'gcloud_json', 'devices_idle')
S60_NAMES = ('RECIPE', 'NAME', 'ZONE', 'TARGET_NAME', 'TARGET_RESOURCE', 'TARGET_OWNER')
EV_NAMES = ('EXP', 'LABELS', 'RUN_DIR', 'TRAIN_STATE', 'TRAIN_RUN', 'ACCELERATORS', 'ZONE')


def done(stdout=''):
  return subprocess.CompletedProcess([], 0, stdout=stdout + '\n', stderr='')


def answer(command, out=''):
  """A host that confirms every stop (stop_confirmed's list-units check) and otherwise prints out."""
  if 'list-units' in command:
    return done('STOPPED')
  if 'matched no objects' in command:   # outputs_exist(): an empty output prefix
    return done('ABSENT')
  return done(out)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
  for module, names in ((sweep, SWEEP_NAMES), (s60, S60_NAMES), (ev, EV_NAMES)):
    for name in names:
      if module is sweep and name == 'EVAL_ACCELERATORS' and not hasattr(sweep, name):
        # a supervisor.py without the eval_accelerators setting (lencap.configure sets it to None either way): add it for
        # the test and remove it afterwards
        monkeypatch.setattr(sweep, name, None, raising=False)
        continue
      monkeypatch.setattr(module, name, getattr(module, name))
  monkeypatch.setattr(lc, 'RUN_DIR', tmp_path / 'run')

  def unexpected(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args} {kwargs}')
  for name in ('ssh', 'describe', 'jobman', 'gcloud_json', 'devices_idle'):
    monkeypatch.setattr(sweep, name, unexpected)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)
  monkeypatch.setattr(sweep, 'per_host', lambda p, fn: [fn(w) for w in range(p['hosts'])])
  return tmp_path


@pytest.fixture
def trainer(isolated, ctx):
  lc.configure_train(ctx)
  return lc.TrainSupervisor(ctx)


def placement(t, session, acc='v5p-32', phase='READY'):
  p = dict(session=session, resource_id=f'res-{session}', tpu_name=f'tpu-{session}', zone='us-east5-a', node_id=f'node-{session}',
           accelerator=acc, hosts=sweep.LAYOUTS[acc][0]['processes'], claim=dict(claim_token='token', run_id=f'run-{session}'),
           claimed_at=0, phase=phase, phase_at=time.time(), run=None, polled_at=0, attempt=None)
  t.state['placements'][session] = p
  t.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))
  return p


def fix(t, acc='v5p-32'):
  """The hardware fix as claim() writes it."""
  t.state['hardware'] = dict(accelerator=acc, layout=sweep.LAYOUTS[acc][0]['name'], layout_def=dict(sweep.LAYOUTS[acc][0]),
                             fixed_at=0, resource_id='r')


def test_train_configuration(trainer, ctx):
  assert sweep.EXPERIMENT_ID == 'gemma4-e4b-sft26k-lencap' and sweep.UNIT == 'e4blencap' and sweep.POOL_RUN != 'E4BSFT'
  assert sweep.STATE_PATH == lc.RUN_DIR / 'supervisor-state.json' and sweep.ZONES == ['us-east5-a']
  assert sweep.RUNTIME.endswith('/runtime/gemma4-e4b-sft26k-lencap-train') and sweep.eval_labels() == []
  assert trainer.src().endswith('/src/c2eeacf2933f-gemma4-e4b-sft26k-lencap') and trainer.commit() == SPEC['recipe']['commit']
  assert trainer.train_rows() == 22209 and trainer.updates_per_epoch(22209) == 173
  assert list(trainer.state['runs']) == list(ctx.run_specs()) and trainer.state['build']['status'] == 'PENDING'
  assert sweep.LAYOUTS['v5p-32'][0]['name'] == 'fsdp16-pdbs2' and sweep.LAYOUTS['v5p-16'][0]['name'] == 'fsdp8-pdbs2'


def test_state_of_other_settings_is_refused(isolated, ctx, recipe, index):
  lc.configure_train(ctx)
  t = lc.TrainSupervisor(ctx)
  t.save()
  other = context_from(spec_with(response_token_cap=8192), recipe, index)
  lc.configure_train(other)
  with pytest.raises(ValueError, match='other settings'):
    lc.TrainSupervisor(other)


# ------------------------------------------------------------------------------------------------ both arms launch alike
def test_both_arms_launch_identically_except_their_data(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['build'] = dict(status='READY')
  launched, staged = {}, []
  monkeypatch.setattr(trainer, 'ensure_src', lambda p: None)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})

  def ssh(p, command, worker, timeout=300, check=True, agent=False):
    if command.endswith('echo STAGED'):
      staged.append(command)
      return done('STAGED')
    return answer(command, command.rsplit('echo ', 1)[-1] if 'systemd-run' in command else '')

  def systemd_run(unit, command, env, log_path, workdir):
    launched.setdefault(env['SFT_RUN_NAME'], {})[env['SFT_WORKER']] = (unwrap(command), dict(env))
    return f'echo {unit}'
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'systemd_run', systemd_run)
  normalized = {}
  for role, session in (('cap', 'a'), ('control', 'b')):
    p = placement(trainer, session)
    run = ctx.arms[role]['run']
    trainer.start_train(p, run)
    assert p['phase'] == 'TRAIN' and p['run'] == run and trainer.state['runs'][run]['mpu'] == 4
    command, env = launched[run][0]
    recipe_path, data_path = env['SFT_RECIPE_PATH'], env['SFT_DATA']
    assert recipe_path == trainer.recipe_path(run) and data_path == trainer.host_data(role)
    assert f'hf_train_files={data_path}' in command and f'run_name={run}' in command
    args = dict(a.split('=', 1) for a in command if '=' in a and not a.startswith('/'))
    assert (args['steps'], args['learning_rate_schedule_steps'], args['checkpoint_period']) == ('1384', '346', '80')
    assert (args['learning_rate'], args['num_epoch'], args['weight_dtype'], args['per_device_batch_size']) == ('6e-05', '2', 'float32', '2.0')
    assert args['ici_fsdp_parallelism'] == '16' and args['base_output_directory'] == f'{PREFIX}/sft-lencap'
    assert (env['SFT_TRAIN_ROWS'], env['SFT_LR'], env['SFT_EPOCHS'], env['SFT_SAVE_STEPS']) == (22209, 6e-5, 2, '173,346')
    assert env['SFT_MAXTEXT_OVERRIDES'] == '{"weight_dtype":"float32"}' and json.loads(env['SFT_LAYOUT'])['name'] == 'fsdp16-pdbs2'

    def norm(x):   # the Jobman claim's run id differs per placement
      if not isinstance(x, str):
        return x
      return x.replace(recipe_path, 'RECIPE').replace(data_path, 'DATA').replace(run, 'RUN').replace(p['claim']['run_id'], 'CLAIM')
    normalized[role] = ([norm(c) for c in command], {k: norm(v) for k, v in env.items()})
  assert normalized['cap'] == normalized['control']
  assert len(staged) == 8 and len(set(staged)) == 1   # both placements x 4 hosts, the same inputs (both arms) everywhere
  assert len(staged[0]) < 100_000   # one shell argument stays under Linux's 128 KiB limit
  for role in lc.ROLES:
    a = ctx.arms[role]
    assert a['data_uri'] in staged[0] and a['train_jsonl_sha256'] in staged[0] and sha(ctx.recipe_bytes(role)) in staged[0]
  for name, data in ctx.workers.items():
    assert sha(data) in staged[0]


# ------------------------------------------------------------------------------------------------ capacity and hardware
def unwrap(command):
  """The worker command inside the cancel guard start_train wraps every training unit in."""
  assert command[:2] == ['/bin/sh', '-c'] and command[2].startswith('test -e ') and '.lencap-cancel-' in command[2]
  head, tail = command[2].split('; exec ', 1)
  assert head.endswith('&& exit 0')
  return shlex.split(tail)


def board_slot(rid, acc, owner=None, reserved=None):
  return dict(resource_id=rid, region='us-east5', accelerator=acc, assigned_experiment_id=owner,
              reservation=dict(experiment_id=reserved) if reserved else None)


def capacity_env(trainer, monkeypatch, board):
  """The real capacity() and claim() (base, supervise_60k, lencap); only Jobman, the TPU listing and the per-slot SSH probe
  are stubbed."""
  def nodes(args, timeout=90):
    return 0, [dict(name=f'projects/p/locations/us-east5-a/nodes/tpu-{r["resource_id"]}', state='READY', health='HEALTHY',
                    acceleratorType=r['accelerator'], networkEndpoints=[{}] * sweep.LAYOUTS[r['accelerator']][0]['processes'])
               for r in board]
  probed, claimed = [], []

  def jobman(op, **kw):
    if op == 'claim':
      claimed.append((kw['resource_id'], dict((r['resource_id'], r['accelerator']) for r in board)[kw['resource_id']],
                      tuple(kw['pool_experiments'])))
      assert kw['experiment'] == lc.EXP and kw['tpu_name'] == f'tpu-{kw["resource_id"]}'
      return dict(run_id=f'run-{len(claimed)}', claim_token=f'token-{len(claimed)}')
    return dict(active_claims=[], central_reservations={}, observe=dict(state='RUNNING'),
                lifecycles={'other-active': 'ACTIVE', 'other-paused': 'PAUSED'},
                identities={r['resource_id']: dict(tpu_name=f'tpu-{r["resource_id"]}') for r in board})[op]
  monkeypatch.setattr(sweep, 'jobman', jobman)
  monkeypatch.setattr(sweep, 'gcloud_json', nodes)
  monkeypatch.setattr(trainer, 'board', lambda: board)

  def probe(self, rid, acc, central, allowed):
    probed.append((rid, acc, frozenset(allowed)))
    return dict(tpu_name=f'tpu-{rid}', zone='us-east5-a'), f'node-{rid}'
  monkeypatch.setattr(sweep.Supervisor, 'probe_slot', probe)
  return probed, claimed


def test_parallel_arms_claim_two_slices_of_the_first_type(trainer, monkeypatch):
  board = [board_slot('v5p64', 'v5p-64'), board_slot('v6e32', 'v6e-32'), board_slot('v6e8', 'v6e-8'),
           board_slot('v5p32-active', 'v5p-32', owner='other-active'), board_slot('v5p32-reserved', 'v5p-32', reserved='other-active'),
           board_slot('v5p16', 'v5p-16'), board_slot('v5p32-paused', 'v5p-32', owner='other-paused')]
  probed, claimed = capacity_env(trainer, monkeypatch, board)
  trainer.capacity()
  assert claimed == [('v5p32-paused', 'v5p-32', ())]   # v5p-32 before v5p-16; a PAUSED owner owns nothing
  assert trainer.state['hardware']['accelerator'] == 'v5p-32' and trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'
  assert all(allowed == {lc.EXP} for _, _, allowed in probed)
  for rid in ('v5p64', 'v6e32', 'v6e8', 'v5p32-active', 'v5p32-reserved'):
    assert rid not in trainer.verdicts and rid not in [x[0] for x in probed]
  # second arm: only another v5p-32, never the free v5p-16
  probed.clear()
  trainer.verdicts.clear()   # the base keeps verdicts across ticks
  assert trainer.wants_slot()
  trainer.capacity()
  assert len(claimed) == 1 and all(acc == 'v5p-32' for _, acc, _ in probed) and 'v5p16' not in trainer.verdicts
  board.append(board_slot('v5p32-b', 'v5p-32'))
  trainer.capacity()
  assert claimed[-1] == ('v5p32-b', 'v5p-32', ()) and len(trainer.live()) == 2
  saved = json.loads(sweep.STATE_PATH.read_text())
  assert {p['accelerator'] for p in saved['placements'].values()} == {'v5p-32'} and saved['hardware']['accelerator'] == 'v5p-32'
  assert not trainer.wants_slot()   # one slice per arm
  board.append(board_slot('v5p32-c', 'v5p-32'))
  trainer.capacity()
  assert len(claimed) == 2
  # each slice takes a different arm
  started = []
  monkeypatch.setattr(trainer, 'start_train', lambda p, name: (started.append((p['session'], name)), p.update(run=name)))
  monkeypatch.setattr(trainer, 'slice_ok', lambda p: True)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  for p in trainer.live():
    p['phase'] = 'READY'
    trainer.drive(p)
  assert sorted(name for _, name in started) == sorted(trainer.state['runs']) and len({s for s, _ in started}) == 2


def test_one_slice_trains_the_arms_in_turn(trainer, ctx, monkeypatch):
  fix(trainer)
  p = placement(trainer, 'only')
  started, released = [], []

  def start_train(p, name):
    started.append(name)
    p.update(run=name)
    trainer.state['runs'][name].update(status='PLACED')
  monkeypatch.setattr(trainer, 'start_train', start_train)
  monkeypatch.setattr(trainer, 'slice_ok', lambda p: True)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(trainer, 'release', lambda p, why: released.append(why))
  for _ in ctx.arms:
    trainer.drive(p)
    trainer.state['runs'][p['run']].update(status='DONE')
    p.update(run=None, phase='READY')
  trainer.drive(p)
  assert started == [ctx.arms['cap']['run'], ctx.arms['control']['run']] and len(released) == 1


def test_claim_refuses_other_types_zones_and_pool_paths(trainer, monkeypatch):
  ident = dict(tpu_name='t', zone='us-east5-a')
  for acc in ('v5p-64', 'v6e-32', 'v6e-8', 'v5p-128'):
    with pytest.raises(ValueError):
      trainer.claim('r', ident, 'n', acc, [])
    assert trainer.probe_slot('r', acc, {}, {lc.EXP}).startswith(f'{acc} not usable')
  with pytest.raises(ValueError):
    trainer.claim('r', dict(ident, zone='us-east5-b'), 'n', 'v5p-32', [])
  with pytest.raises(ValueError):
    trainer.claim('r', ident, 'n', 'v5p-32', ['other-experiment'])
  assert trainer.state['hardware'] is None
  fix(trainer, 'v5p-16')
  placement(trainer, 'live', 'v5p-16', phase='SETUP')
  assert trainer.usable() == ['v5p-16']
  with pytest.raises(ValueError):
    trainer.claim('r', ident, 'n', 'v5p-32', [])


def test_a_refused_jobman_claim_leaves_no_fix(trainer, monkeypatch):
  def refused(op, **kw):
    raise RuntimeError('jobman claim failed: Resource assigned to [x]')
  monkeypatch.setattr(sweep, 'jobman', refused)
  with pytest.raises(RuntimeError):
    trainer.claim('r', dict(tpu_name='t', zone='us-east5-a'), 'n', 'v5p-16', [])
  assert trainer.state['hardware'] is None and trainer.state['placements'] == {}


def test_unused_fix_is_dropped_but_a_launched_arm_keeps_it(trainer):
  fix(trainer, 'v5p-16')
  assert trainer.usable() == ['v5p-32', 'v5p-16']   # nothing placed, nothing launched: the fix no longer binds
  trainer.state['runs'][trainer.ctx.arms['cap']['run']]['launched_at'] = 1.0   # an arm was launched once
  assert trainer.usable() == ['v5p-16']


def test_launch_is_recorded_before_any_worker_starts(trainer, ctx, monkeypatch):
  """A crash or lost reply during dispatch leaves launched_at on disk, so the fix outlives the slice."""
  fix(trainer, 'v5p-16')
  trainer.state['build'] = dict(status='READY')
  monkeypatch.setattr(trainer, 'ensure_src', lambda p: None)

  def ssh(p, command, worker, timeout=300, check=True, agent=False):
    if command.endswith('echo STAGED'):
      return done('STAGED')
    if 'systemd-run' in command:
      raise subprocess.TimeoutExpired('ssh', timeout)
    return answer(command)
  monkeypatch.setattr(sweep, 'ssh', ssh)
  p = placement(trainer, 'a', 'v5p-16')
  cap, ctrl = ctx.arms['cap']['run'], ctx.arms['control']['run']
  with pytest.raises(subprocess.TimeoutExpired):
    trainer.start_train(p, cap)
  on_disk = json.loads(sweep.STATE_PATH.read_text())
  assert on_disk['runs'][cap]['launched_layout'] == 'fsdp8-pdbs2' and on_disk['placements']['a']['launching'] == cap
  # workers may run on a: no other slice may take the arm until a has stopped them
  assert trainer.unplaced() == [ctrl] and trainer.unplaced('v5p-16') == [ctrl]
  stops, started = [], []
  monkeypatch.setattr(sweep, 'ssh', lambda q, command, w, **k: (stops.append((q['session'], command)), answer(command))[1])
  monkeypatch.setattr(trainer, 'slice_ok', lambda q: True)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(trainer, 'start_train', lambda q, name: started.append((q['session'], name)))
  trainer.drive(p)   # a is READY again: stop its strays, free the arm, relaunch it
  token = on_disk['placements']['a']['launch_token']
  assert [s for s, c in stops] == ['a'] * p['hosts'] and all(trainer.arm_pattern(cap) in c for _, c in stops)
  assert all(c.index(trainer.cancel_marker(token)) < c.index('systemctl stop') for _, c in stops)   # cancel, then stop
  assert ctx.arms['control']['run'] not in ' '.join(c for _, c in stops)   # never the other arm's units
  assert 'launching' not in p and started == [('a', cap)]
  p['launching'] = cap
  stops.clear()
  lc.TrainSupervisor.release(trainer, p, 'test')   # a release stops them too
  assert len(stops) == p['hosts'] and 'launching' not in p
  p['closed'] = time.time()
  assert trainer.usable() == ['v5p-16']


def test_start_train_refuses_a_mismatched_pin(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['build'] = dict(status='READY')
  run = ctx.arms['cap']['run']
  trainer.state['runs'][run]['pin'] = dict(accelerator='v5p-32', layout='fsdp16-pdbs1')
  with pytest.raises(RuntimeError, match='pinned'):
    trainer.start_train(placement(trainer, 'a'), run)


# ------------------------------------------------------------------------------------------------ data build, controller side
def test_build_runs_once_resumes_elsewhere_and_checks_the_result(trainer, ctx, monkeypatch):
  replies, launches, stagings = [], [], []

  def ssh(p, command, worker, timeout=300, check=True, agent=False):
    if command.endswith('echo STAGED'):
      stagings.append(p['session'])
      return done('STAGED')
    if '-build' in command and 'systemd-run' in command:
      assert worker == 0
      launches.append(p['session'])
      return done(f'{sweep.UNIT}-build')
    if 'BUILD_PHASE' in command:
      return done(replies.pop(0))
    return answer(command)   # a failed build's builder is confirmed stopped

  runs = []
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'systemd_run', lambda unit, command, env, log, work: (runs.append(command), f'systemd-run {unit}')[1])
  a, b = placement(trainer, 'a', phase='WAIT_PREPARE'), placement(trainer, 'b', phase='WAIT_PREPARE')
  assert trainer.stage(a) is False and launches == ['a'] and trainer.state['build']['session'] == 'a'
  assert not any(('$' in c or '%' in c) for c in runs[0])   # systemd-run expands $ and % in its arguments
  assert unwrap(runs[0])[-1] == trainer.state['build']['launch_id'] and trainer.state['build']['launched'] is True
  job_sha = trainer.state['build']['job_sha256']
  first_launch = trainer.state['build']['launch_id']
  assert trainer.stage(b) is False and launches == ['a']   # a is building
  a['build_polled_at'] = 0
  replies.append('RUNNING BUILD_PHASE=write_cap10240')
  assert trainer.stage(a) is False and trainer.state['build']['status'] == 'RUNNING'
  a['closed'] = time.time()   # the builder's slice is lost
  assert trainer.stage(b) is False and launches == ['a', 'b'] and trainer.state['build']['session'] == 'b'
  good = dict(job_sha256=job_sha, full_sha256=SPEC['data']['full_sha256'], arms={
      ctx.arms[r]['id']: dict(rows=22209, sha256=ctx.arms[r]['train_jsonl_sha256'], bytes=ctx.arms[r]['train_jsonl_bytes'],
                              uri=ctx.arms[r]['data_uri']) for r in lc.ROLES})
  good['arms'][ctx.arms['cap']['id']]['recount'] = dict(status='ok', rows=22209, max=10239, over_cap=0, matches_index=True)
  good['script_sha256'] = sha(lc.BUILD_SCRIPT.read_bytes())

  def reply(result, launch):
    b['build_polled_at'] = 0
    replies.append('READY ' + json.dumps(dict(result, launch_id=launch)))
  reply(good, first_launch)   # an older launch's result for the same job
  assert trainer.stage(b) is False and trainer.state['build']['status'] == 'FAILED' and trainer.state['build']['failures'] == 1
  assert 'not of this launch' in trainer.state['build']['error']
  assert trainer.stage(b) is False and launches == ['a', 'b', 'b']   # retried
  bad = json.loads(json.dumps(good))
  bad['arms'][ctx.arms['control']['id']]['sha256'] = '0' * 64
  reply(bad, trainer.state['build']['launch_id'])
  assert trainer.stage(b) is False and trainer.state['build']['failures'] == 2
  assert trainer.stage(b) is False and launches == ['a', 'b', 'b', 'b']
  reply(good, trainer.state['build']['launch_id'])
  assert trainer.stage(b) is True and trainer.state['build']['status'] == 'READY' and stagings == ['b'] * 4
  assert json.loads(sweep.STATE_PATH.read_text())['build']['status'] == 'READY'
  assert trainer.stage(placement(trainer, 'c', phase='WAIT_PREPARE')) is True and len(launches) == 4


def test_build_ownership_is_saved_before_dispatch_and_the_deadline_needs_no_answer(trainer, monkeypatch):
  commands = []

  def ssh(p, command, worker, timeout=300, check=True, agent=False):
    commands.append(command)
    raise subprocess.TimeoutExpired('ssh', timeout)   # the launch reply is lost, then the slice stops answering
  monkeypatch.setattr(sweep, 'ssh', ssh)
  a, b = placement(trainer, 'a', phase='WAIT_PREPARE'), placement(trainer, 'b', phase='WAIT_PREPARE')
  with pytest.raises(subprocess.TimeoutExpired):
    trainer.stage(a)
  on_disk = json.loads(sweep.STATE_PATH.read_text())['build']
  assert (on_disk['status'], on_disk['session'], on_disk['launched']) == ('RUNNING', 'a', False)
  lock, check, launch = (commands[0].index('flock 9'), commands[0].index('if test -e '), commands[0].index('systemd-run'))
  assert commands[0].startswith(trainer.launch_lock()) and lock < check < launch   # under the launch lock, cancellable
  assert trainer.stage(b) is False and len(commands) == 1   # b waits for a
  trainer.state['build']['started_at'] -= lc.BUILD_DEADLINE + 1
  assert trainer.stage(a) is False   # the deadline fires although every probe times out
  assert trainer.state['build']['status'] == 'FAILED' and trainer.state['build']['failures'] == 1


def test_a_build_that_keeps_failing_stops_claiming(trainer, monkeypatch):
  trainer.state['build'] = dict(status='FAILED', failures=lc.MAX_BUILD_FAILURES, error='sha mismatch')
  p = placement(trainer, 'a', phase='WAIT_PREPARE')
  released = []
  monkeypatch.setattr(trainer, 'release', lambda p, why: released.append(why))
  assert trainer.stage(p) is False and 'data build failed' in released[0]
  assert not trainer.wants_slot()


def test_build_job_encodes_each_arm(ctx):
  job = json.loads(lc.build_job(ctx, '/tok'))
  sys.path.insert(0, str(HERE))
  import lencap_build as hb  # pylint: disable=import-outside-toplevel
  for arm, role in zip(job['arms'], lc.ROLES):
    rows = hb.rows_from_bitmap(arm['bitmap'], job['full_rows'])
    assert rows == ctx.rows[role] and arm['rows_sha256'] == sha(lc.rows_text(rows)) and arm['recount'] == (role == 'cap')
    assert arm['uri'] == ctx.arms[role]['data_uri'] and arm['train_jsonl_sha256'] == ctx.arms[role]['train_jsonl_sha256']
  assert job['full_sha256'] == SPEC['data']['full_sha256'] and job['cap'] == 10240


# ------------------------------------------------------------------------------------------------ data build, host side
FAKE_GCLOUD = r'''#!/usr/bin/env python3
import os, shutil, sys
from pathlib import Path
root = Path(os.environ['FAKE_BUCKET'])
args = sys.argv[1:]
with open(root / 'calls.log', 'a') as f:
    f.write(' '.join(args) + '\n')
def local(uri):
    assert uri.startswith('gs://'), uri
    return root / uri[5:]
if args[:2] == ['storage', 'ls']:
    if local(args[2]).exists():
        print(args[2]); sys.exit(0)
    sys.stderr.write('ERROR: (gcloud.storage.ls) One or more URLs matched no objects.\n'); sys.exit(1)
if args[:2] == ['storage', 'cp']:
    src, dst = [a for a in args[2:] if not a.startswith('-')]
    if dst.startswith('gs://'):
        if os.environ.get('FAKE_FAIL_UPLOAD'):
            sys.stderr.write('upload interrupted\n'); sys.exit(1)
        if '--no-clobber' in args and local(dst).exists():
            sys.exit(0)
        local(dst).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, local(dst)); sys.exit(0)
    if not local(src).exists():
        sys.stderr.write('No URLs matched\n'); sys.exit(1)
    shutil.copyfile(local(src), dst); sys.exit(0)
sys.exit(2)
'''
FAKE_TOKENIZERS = '''import os
class _Encoding:
    def __init__(self, n):
        self.ids = [0] * n
class Tokenizer:
    @classmethod
    def from_file(cls, path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return cls()
    def encode_batch(self, texts, add_special_tokens=True):
        assert add_special_tokens is False
        return [_Encoding(len(t.split()) * int(os.environ.get('FAKE_TOKEN_SCALE', '1'))) for t in texts]
'''


@pytest.fixture
def host(tmp_path, recipe):
  """A synthetic 400-row full file (tokens = words), its context, a fake bucket holding it, fake gcloud and tokenizers."""
  rnd = random.Random(7)
  lines, index, offset = [], [], 0
  for i in range(400):
    words = rnd.randint(1, 100)
    line = (json.dumps({'messages': [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': f'problem {i}'},
                                     {'role': 'assistant', 'content': ' '.join(['w'] * words)}]}) + '\n').encode()
    index.append(dict(i=i, offset=offset, size=len(line), problem_id=f'p{i:04d}', source=rnd.choice('abc'), tokens=words))
    offset += len(line)
    lines.append(line)
  full = tmp_path / 'full.jsonl'
  full.write_bytes(b''.join(lines))
  spec = spec_with(response_token_cap=60)
  spec['data'].update(full_uri='gs://fakebucket/data/base-s0/sft/train.jsonl', full_rows=400, full_sha256=sha(full.read_bytes()))
  frozen, rows = lc.derive(spec, recipe, index)
  for role, (digest, _) in lc.arm_file_digests(full, spec['data']['full_sha256'], index, rows).items():
    frozen['arms'][role]['train_jsonl_sha256'] = digest
  ctx = lc.Context(spec, recipe, frozen, rows, workers={})
  bucket, fakebin, mods, tok = (tmp_path / x for x in ('bucket', 'bin', 'mods', 'tok'))
  for d in (bucket, fakebin, mods, tok):
    d.mkdir()
  (bucket / 'fakebucket/data/base-s0/sft').mkdir(parents=True)
  shutil.copyfile(full, bucket / 'fakebucket/data/base-s0/sft/train.jsonl')
  (fakebin / 'gcloud').write_text(FAKE_GCLOUD)
  (fakebin / 'gcloud').chmod(0o755)
  (mods / 'tokenizers.py').write_text(FAKE_TOKENIZERS)
  (tok / 'tokenizer.json').write_text('{}')
  job = lc.build_job(ctx, str(tok))

  class Host:
    pass
  h = Host()
  h.ctx, h.job, h.job_sha, h.bucket, h.work, h.rows, h.full = ctx, job, sha(job), bucket, tmp_path / 'work', rows, full

  def run(job=job, launch='L1', **env):
    (tmp_path / 'job.json').write_bytes(job)
    e = dict(os.environ, PATH=f'{fakebin}:{os.environ["PATH"]}', FAKE_BUCKET=str(bucket), PYTHONPATH=str(mods))
    e.update(env)
    return subprocess.run([sys.executable, str(lc.BUILD_SCRIPT), str(tmp_path / 'job.json'), str(h.work), launch], env=e,
                          capture_output=True, text=True, timeout=120)
  h.run = run
  h.calls = lambda: (bucket / 'calls.log').read_text().splitlines() if (bucket / 'calls.log').exists() else []
  h.obj = lambda role: bucket / ctx.arms[role]['data_uri'][5:]
  return h


def result_of(h):
  return json.loads((h.work / f'result-{h.job_sha[:12]}.json').read_text())


def test_host_build_writes_checks_and_uploads_both_arms(host):
  r = host.run()
  assert r.returncode == 0, r.stderr
  res = result_of(host)
  lc.check_build_result(host.ctx, res, host.job_sha)
  full = host.full.read_bytes().splitlines(keepends=True)
  for role in lc.ROLES:
    assert host.obj(role).read_bytes() == b''.join(full[i] for i in host.rows[role])
  recount = res['arms'][host.ctx.arms['cap']['id']]['recount']
  assert recount['status'] == 'ok' and recount['over_cap'] == 0 and recount['matches_index'] and recount['max'] <= 60
  assert 'recount' not in res['arms'][host.ctx.arms['control']['id']]
  assert ('LENCAP_BUILD_READY ' + json.dumps(res, sort_keys=True, separators=(',', ':'))) in r.stdout
  assert res['launch_id'] == 'L1' and res['script_sha256'] == sha(lc.BUILD_SCRIPT.read_bytes())
  assert host.run(launch='L2').returncode == 0 and result_of(host)['launch_id'] == 'L2'   # each launch writes its own id


def test_host_build_is_idempotent_and_resumes_after_an_interrupted_upload(host):
  r = host.run(FAKE_FAIL_UPLOAD='1')
  assert r.returncode != 0 and 'upload interrupted' in r.stderr
  assert not host.obj('cap').exists() and not list(host.work.glob('result-*'))
  def uploads(calls):
    return [c for c in calls if c.startswith('storage cp') and c.split()[-1].startswith('gs://')]
  first = host.calls()
  r = host.run()
  assert r.returncode == 0, r.stderr
  second = host.calls()[len(first):]
  assert not any(c.startswith('storage cp gs://fakebucket/data/base-s0/') for c in second)   # full file reused
  assert 'BUILD_REUSE full' in r.stdout and f'BUILD_REUSE {host.ctx.arms["cap"]["id"]}' in r.stdout
  assert len(uploads(second)) == 2
  r = host.run()
  third = host.calls()[len(first) + len(second):]
  assert r.returncode == 0 and uploads(third) == []   # a rerun uploads nothing
  assert sum('BUILD_OBJECT_EXISTS' in line for line in r.stdout.splitlines()) == 2


def test_host_build_rebuilds_a_corrupt_local_file(host):
  assert host.run().returncode == 0
  arm = host.work / host.ctx.arms['control']['id'] / 'train.jsonl'
  arm.write_bytes(b'garbage\n')
  (arm.parent / 'train.jsonl.tmp').write_bytes(b'partial')
  r = host.run()
  assert r.returncode == 0, r.stderr
  assert sha(arm.read_bytes()) == host.ctx.arms['control']['train_jsonl_sha256']


def test_host_build_never_overwrites_a_different_object(host):
  obj = host.obj('control')
  obj.parent.mkdir(parents=True)
  obj.write_bytes(b'someone else\n')
  r = host.run()
  assert r.returncode != 0 and 'SHA-256' in r.stderr and obj.read_bytes() == b'someone else\n'
  assert not list(host.work.glob('result-*'))


def test_host_build_refuses_a_wrong_full_file_or_index(host):
  src = host.bucket / 'fakebucket/data/base-s0/sft/train.jsonl'
  good = src.read_bytes()
  src.write_bytes(good + b'{"extra": 1}\n')
  r = host.run()
  assert r.returncode != 0 and 'SHA-256' in r.stderr and not (host.work / 'full/train.jsonl').exists()
  src.write_bytes(good)
  job = json.loads(host.job)
  job['full_row_table_sha256'] = '0' * 64
  r = host.run(job=(json.dumps(job) + '\n').encode())
  assert r.returncode != 0 and 'offsets/sizes differ from the row index' in r.stderr
  job = json.loads(host.job)
  job['arms'][0]['row_table_sha256'] = '0' * 64
  r = host.run(job=(json.dumps(job) + '\n').encode())
  assert r.returncode != 0 and 'selected rows' in r.stderr


def test_host_build_stops_before_upload_when_the_recount_exceeds_the_cap(host):
  r = host.run(FAKE_TOKEN_SCALE='2')
  assert r.returncode != 0 and 'over the 60-token cap' in r.stderr
  assert not host.obj('cap').exists()


def test_host_build_without_tokenizers_still_builds(host):
  shutil.rmtree(host.work.parent / 'mods')
  r = host.run()
  assert r.returncode == 0, r.stderr
  assert result_of(host)['arms'][host.ctx.arms['cap']['id']]['recount']['status'] == 'unavailable'


def test_staging_shell_writes_once_and_refuses_a_wrong_bucket_copy(host, tmp_path):
  dest = tmp_path / 'stage/recipe.json'
  command = lc.file_command(b'{"a": 1}\n', str(dest))
  assert subprocess.run(['bash', '-c', 'set -e; ' + command], check=False).returncode == 0 and dest.read_bytes() == b'{"a": 1}\n'
  assert subprocess.run(['bash', '-c', 'set -e; ' + command], check=False).returncode == 0
  env = dict(os.environ, PATH=f'{tmp_path / "bin"}:{os.environ["PATH"]}', FAKE_BUCKET=str(host.bucket))
  data = tmp_path / 'stage/data/train.jsonl'
  uri, digest = host.ctx.spec['data']['full_uri'], host.ctx.spec['data']['full_sha256']
  ok = subprocess.run(['bash', '-c', 'set -e; ' + lc.data_command(uri, str(data), digest)], env=env, check=False)
  assert ok.returncode == 0 and sha(data.read_bytes()) == digest
  data.unlink()
  bad = subprocess.run(['bash', '-c', 'set -e; ' + lc.data_command(uri, str(data), '0' * 64)], env=env, check=False,
                       capture_output=True)
  assert bad.returncode != 0 and not data.exists()


# ------------------------------------------------------------------------------------------------ eval and manifest
def train_state(ctx, status='DONE', step=346, mpu=4, save_steps='173,346'):
  return dict(runs={ctx.arms[r]['run']: dict(status=status, step=step, updates=346, mpu=mpu, save_steps=save_steps, instance=f'i-{r}')
                    for r in lc.ROLES})


def test_checkpoint_mapping_by_label(ctx):
  ep1, ep2 = ctx.labels[2], ctx.labels[0]
  assert lc.checkpoint_for(ctx, ep1, {}) is None and lc.checkpoint_for(ctx, 'unknown', train_state(ctx)) is None
  run = ctx.arms['cap']['run']
  assert lc.checkpoint_for(ctx, ep1, train_state(ctx, 'PLACED', 174)) is None
  assert lc.checkpoint_for(ctx, ep1, train_state(ctx, 'PLACED', 175)) == (f'{PREFIX}/sft-lencap/{run}/checkpoints/692/model_params', False)
  assert lc.checkpoint_for(ctx, ep2, train_state(ctx, 'PLACED', 346)) is None   # the final checkpoint needs DONE
  assert lc.checkpoint_for(ctx, ep2, train_state(ctx)) == (f'{PREFIX}/sft-lencap/{run}/checkpoints/1384/model_params', False)
  assert lc.checkpoint_for(ctx, ep2, train_state(ctx, mpu=8))[0].endswith('/checkpoints/2768/model_params')   # v5p-16
  assert lc.checkpoint_for(ctx, ep1, train_state(ctx, save_steps='')) is None   # epoch 1 not kept
  assert lc.checkpoint_for(ctx, ctx.labels[1], train_state(ctx))[0].startswith(f'{PREFIX}/sft-lencap/{ctx.arms["control"]["run"]}/')


@needs_index
def test_checkpoint_mapping_for_a_one_epoch_setting(recipe, index):
  other = context_from(spec_with(response_token_cap=8192, learning_rate=3e-5, epochs=1), recipe, index)
  assert len(other.labels) == 2 and all(other.label_map[x]['update'] == 154 for x in other.labels)
  state = dict(runs={other.arms[r]['run']: dict(status='DONE', step=154, updates=154, mpu=8, save_steps='', instance='i')
                     for r in lc.ROLES})
  assert lc.checkpoint_for(other, other.labels[0], state)[0].endswith('/lencap-cap8192-lr3e-5-1ep/checkpoints/1232/model_params')
  state['runs'][other.arms['cap']['run']]['status'] = 'PLACED'
  assert lc.checkpoint_for(other, other.labels[0], state) is None


def test_eval_phase_takes_the_protocol_from_the_pin(isolated, ctx):
  lc.configure_eval(ctx)
  pinned = subprocess.check_output(['git', 'show', f'{SPEC["eval"]["commit"]}:{lc.REL}/eval/protocol.json'], cwd=sweep.REPO)
  assert sweep.EVAL_SHA == PROTOCOL_SHA == sha(pinned) and sweep.EVAL_PROTOCOL == json.loads(pinned)
  assert sweep.EVAL_PROTOCOL['schema'] == 'e4b-openr1-math-benchmarks-v1'
  n = {b: v['n'] for b, v in sweep.EVAL_PROTOCOL['benchmarks'].items()}
  assert n == {'aime26': 16, 'math500': 4, 'gsm8k_platinum': 1}
  assert sweep.STATE_PATH == lc.RUN_DIR / 'eval-state.json' and sweep.STATUS_PATH == lc.RUN_DIR / 'supervisor-status.json'
  assert sweep.UNIT == 'e4blencapeval' and sweep.RUNTIME.endswith('/runtime/gemma4-e4b-sft26k-lencap') and sweep.RUNS == {}
  e = lc.EvalSupervisor(ctx)
  assert e.src().endswith('-gemma4-e4b-sft26k-lencap-eval') and e.usable() == ['v5p-32', 'v5p-16']
  assert list(e.state['evals']) == ctx.labels
  assert e.eval_todo() == []
  ev.TRAIN_STATE.parent.mkdir(parents=True, exist_ok=True)
  ev.TRAIN_STATE.write_text(json.dumps(train_state(ctx)))
  for label in ctx.labels:   # the pinned protocol's prefix, plus the training instance of the label's run
    assert e.eval_out(label) == f'{PREFIX}/eval/062355133fcc/{label}-i-{ctx.label_map[label]["role"]}'
  assert e.eval_todo() == ctx.labels   # epoch 2 of each arm first
  assert e.eval_checkpoint(ctx.labels[2]) == lc.checkpoint_for(ctx, ctx.labels[2], train_state(ctx))
  e.save()
  with pytest.raises(ValueError, match='other settings'):
    state = json.loads(sweep.STATE_PATH.read_text())
    state['evals']['old-label'] = dict(status='PENDING')
    sweep.STATE_PATH.write_text(json.dumps(state))
    lc.EvalSupervisor(ctx)


def test_checkpoint_manifest_follows_the_eval_rule(trainer, ctx):
  path = lc.RUN_DIR / 'checkpoints.json'
  trainer.save()
  m = json.loads(path.read_text())
  assert m['experiment'] == lc.EXP and abs(m['updated_at'] - time.time()) < 60 and list(m['labels']) == ctx.labels
  assert all(v['checkpoint'] is None and v['saved'] is False for v in m['labels'].values())
  fix(trainer)
  trainer.save()
  m = json.loads(path.read_text())
  cap = ctx.arms['cap']['run']
  ep1, ep2 = f'{cap}-ep1', f'{cap}-ep2'
  assert m['labels'][ep1] == dict(run=cap, update=173, epoch=1, instance=None,
                                  checkpoint=f'{PREFIX}/sft-lencap/{cap}/checkpoints/692/model_params', saved=False)
  assert m['labels'][ep2]['checkpoint'].endswith('/checkpoints/1384/model_params')
  run = trainer.state['runs'][cap]
  run.update(status='PLACED', step=174, updates=346, mpu=4, save_steps='173,346', instance='i1')
  trainer.save()
  assert json.loads(path.read_text())['labels'][ep1]['saved'] is False
  run['step'] = 175
  trainer.save()
  m = json.loads(path.read_text())
  assert m['labels'][ep1]['saved'] is True and m['labels'][ep2]['saved'] is False and m['labels'][ep1]['instance'] == 'i1'
  run.update(status='DONE', step=346)
  trainer.save()
  m = json.loads(path.read_text())
  assert m['labels'][ep2]['saved'] is True and not any(v['saved'] for k, v in m['labels'].items() if k.startswith(ctx.arms['control']['run']))
  assert [p.name for p in path.parent.iterdir() if 'checkpoints' in p.name] == ['checkpoints.json']   # tmp + rename, nothing left


# ------------------------------------------------------------------------------------------------ round-1 review fixes
def test_lr_tags_never_collide():
  assert lc.lr_tag(6e-5) != lc.lr_tag(6.0000001e-5) and lc.lr_tag(6.0000001e-5) == '6p0000001e-5'


def test_staging_shell_fails_where_set_e_is_ignored(tmp_path):
  """bash ignores `set -e` in a subshell left of `||`: the helpers must still stop on a bad copy."""
  fakebin = tmp_path / 'bin'
  fakebin.mkdir()
  (fakebin / 'base64').write_text('#!/bin/sh\necho corrupted\n')
  (fakebin / 'base64').chmod(0o755)
  dest = tmp_path / 'x/recipe.json'
  env = dict(os.environ, PATH=f'{fakebin}:{os.environ["PATH"]}')
  script = f'( set -e; {lc.file_command(b"payload", str(dest))}; echo AFTER ) || exit 1'
  r = subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True)
  assert r.returncode == 1 and 'AFTER' not in r.stdout and 'STAGE_FAILED' in r.stderr and not dest.exists()
  (fakebin / 'gcloud').write_text('#!/bin/sh\nexit 1\n')
  (fakebin / 'gcloud').chmod(0o755)
  script = f'( set -e; {lc.data_command("gs://b/x", str(tmp_path / "d/train.jsonl"), "0" * 64)}; echo AFTER ) || exit 1'
  r = subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True)
  assert r.returncode == 1 and 'AFTER' not in r.stdout


def test_a_lost_claim_stops_its_units_and_dispatches_nothing(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['build'] = dict(status='READY')
  stops = []
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='CLOSED') if op == 'observe' else pytest.fail(op))
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: ((stops.append((w, command)) if 'systemctl stop' in command else None),
                                                                done())[1])   # progress reads are not stops
  monkeypatch.setattr(trainer, 'slice_ok', lambda p: True)
  monkeypatch.setattr(trainer, 'start_train', lambda p, name: pytest.fail('dispatched after the claim ended'))
  ready = placement(trainer, 'ready')
  trainer.drive(ready)
  assert ready['closed'] and ready['phase'] == 'CLOSED' and stops == []
  waiting = placement(trainer, 'waiting', phase='WAIT_PREPARE')
  trainer.drive(waiting)   # supervise_60k.drive calls stage() after observe(); its guard must stop it before any SSH
  assert waiting['phase'] == 'CLOSED' and stops == [] and trainer.state['build'] == dict(status='READY')
  run = ctx.arms['cap']['run']
  training = placement(trainer, 'training', phase='TRAIN')
  training.update(run=run, attempt=dict(id='x', units=[f'u{w}' for w in range(training['hosts'])], start_step=0, layout='fsdp16-pdbs2',
                                        started_at=0, progress_at=0))
  trainer.state['runs'][run].update(status='PLACED', session='training')
  trainer.drive(training)
  assert training['phase'] == 'CLOSED' and training['attempt'] is None and trainer.state['runs'][run]['status'] == 'PENDING'
  assert sorted(w for w, _ in stops) == list(range(training['hosts'])) and all('u0 u1 u2 u3' in c for _, c in stops)
  assert json.loads(sweep.STATE_PATH.read_text())['placements']['training']['phase'] == 'CLOSED'


def test_restart_after_training_goes_to_the_evaluator_whatever_the_lifecycle(isolated, ctx, monkeypatch):
  lc.configure_train(ctx)
  t = lc.TrainSupervisor(ctx)
  for name in t.state['runs']:
    t.state['runs'][name].update(status='DONE', step=346, updates=346, mpu=4, save_steps='173,346', instance='i')
  t.save()
  calls = []
  monkeypatch.setattr(lc.TrainSupervisor, 'require_active', lambda self: pytest.fail('trainer gate on a finished training'))
  monkeypatch.setattr(lc.EvalSupervisor, 'require_active', lambda self: calls.append('gate'))
  monkeypatch.setattr(lc.EvalSupervisor, 'lifecycle', lambda self: 'PAUSED')
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: [] if op == 'active_claims' else pytest.fail(op))

  def run(self):
    calls.append('run')
    self.state['evals'][ctx.labels[0]]['status'] = 'FAILED'
  monkeypatch.setattr(lc.EvalSupervisor, 'run', run)
  with pytest.raises(SystemExit) as exit_info:
    lc.run_controller(ctx)
  assert exit_info.value.code == 2 and calls == ['gate', 'run']   # a FAILED label ends with 2: no restart, no COMPLETED
  assert json.loads((lc.RUN_DIR / 'checkpoints.json').read_text())['labels'][ctx.labels[0]]['saved'] is True


def test_one_controller_process_per_run_dir(isolated):
  first = lc.acquire_lock()
  with pytest.raises(SystemExit, match='another lencap.py run'):
    lc.acquire_lock()
  first.close()
  lc.acquire_lock().close()


# ------------------------------------------------------------------------------------------------ round-3 review fixes
def test_first_launch_over_existing_outputs_is_held(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['build'] = dict(status='READY')
  monkeypatch.setattr(trainer, 'ensure_src', lambda p: None)
  listing = {'reply': 'EXISTS'}

  def ssh(p, command, worker, timeout=300, check=True, agent=False):
    if 'matched no objects' in command:
      assert worker == 0 and f'{PREFIX}/sft-lencap/{ctx.arms["cap"]["run"]}/' in command
      return done(listing['reply'])
    if 'systemd-run' in command:
      pytest.fail('launched over existing outputs')
    return answer(command, 'STAGED' if command.endswith('echo STAGED') else '')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  run = ctx.arms['cap']['run']
  listing['reply'] = 'ERROR rc=1 permission denied'
  with pytest.raises(RuntimeError, match='listing'):
    trainer.start_train(placement(trainer, 'a'), run)
  assert trainer.state['runs'][run]['status'] == 'PENDING'
  listing['reply'] = 'EXISTS'
  trainer.start_train(placement(trainer, 'b'), run)
  assert trainer.state['runs'][run]['status'] == 'HELD' and 'already has outputs' in trainer.state['runs'][run]['held_reason']
  assert run not in trainer.unplaced() and 'launched_at' not in trainer.state['runs'][run]
  trainer.state['runs'][run]['launched_at'] = 1.0   # a run this state launched resumes without the check
  trainer.state['runs'][run]['status'] = 'PENDING'
  assert trainer.state['runs'][run].get('launched_at')


def test_blocked_training_exits_2(trainer, ctx, monkeypatch):
  monkeypatch.setattr(trainer, 'require_active', lambda: 'ACTIVE')
  monkeypatch.setattr(trainer, 'tick', lambda: None)
  trainer.state['build'] = dict(status='FAILED', failures=lc.MAX_BUILD_FAILURES, error='sha mismatch')
  with pytest.raises(SystemExit) as e:
    trainer.run_training()
  assert e.value.code == 2
  trainer.state['build'] = dict(status='READY')
  trainer.state['runs'][ctx.arms['cap']['run']]['status'] = 'HELD'
  trainer.state['runs'][ctx.arms['control']['run']]['status'] = 'DONE'
  assert trainer.blocked() == f'runs HELD: {[ctx.arms["cap"]["run"]]}'
  placement(trainer, 'live')
  assert trainer.blocked() is None   # wait while anything is placed


def test_unconfirmed_stops_block_the_arm_until_resolved(trainer, ctx, monkeypatch):
  fix(trainer)
  cap = ctx.arms['cap']['run']
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr='timeout'))
  p = placement(trainer, 'a')
  p['launching'] = cap
  monkeypatch.setattr(trainer, 'slice_ok', lambda q: True)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(trainer, 'start_train', lambda q, name: pytest.fail('dispatched before the strays were confirmed stopped'))
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id=name.replace('tpu-', 'node-'), state='READY'))   # still there
  trainer.drive(p)
  assert p['launching'] == cap and cap not in trainer.unplaced()   # still reserved
  lc.TrainSupervisor.release(trainer, p, 'test')
  assert 'launching' not in p and [o['run'] for o in trainer.state['orphans']] == [cap] and cap not in trainer.unplaced()
  # a failed attempt whose workers do not confirm their stop: orphan, and no layout change
  q = placement(trainer, 'b')
  ctrl = ctx.arms['control']['run']
  q.update(run=ctrl, attempt=dict(id='y', units=['u'] * q['hosts'], start_step=0, layout='fsdp16-pdbs2'))
  trainer.state['runs'][ctrl].update(status='PLACED')
  trainer.fail_attempt(q, 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2' and ctrl in [o['run'] for o in trainer.state['orphans']]
  assert trainer.unplaced() == []
  # the orphans resolve: slice a is gone, slice b confirms the stop
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: None if name == 'tpu-a' else dict(id='node-b', state='READY'))
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: answer(command))
  trainer.chase_orphans()
  assert trainer.state['orphans'] == [] and trainer.unplaced() == [cap, ctrl]


def test_oom_fallback_waits_for_a_launching_peer(trainer, ctx, monkeypatch):
  fix(trainer)
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: answer(command))
  peer = placement(trainer, 'peer')
  peer['launching'] = ctx.arms['control']['run']
  p = placement(trainer, 'a')
  cap = ctx.arms['cap']['run']
  p.update(run=cap, attempt=dict(id='x', units=['u'] * p['hosts'], start_step=0, layout='fsdp16-pdbs2'))
  trainer.fail_attempt(p, 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'


# ------------------------------------------------------------------------------------------------ round-4 review fixes
def test_launch_is_cancellable_and_names_a_training_instance(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['build'] = dict(status='READY')
  monkeypatch.setattr(trainer, 'ensure_src', lambda p: None)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  launches = []

  def ssh(p, command, worker, timeout=300, check=True, agent=False):
    if 'systemd-run' in command:
      launches.append(command)
      return done(command.rsplit('&& echo ', 1)[-1])
    return answer(command, 'STAGED' if command.endswith('echo STAGED') else '')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  cap = ctx.arms['cap']['run']
  p = placement(trainer, 'a')
  trainer.start_train(p, cap)
  run = trainer.state['runs'][cap]
  assert len(launches) == p['hosts']
  for c in launches:   # the base's prep (mkdir, log rotation) first, then the cancel guard right before systemd-run
    assert '.lencap-cancel-' in c and c.index('if test -e ') < c.index('exit 3') < c.index('systemd-run')
  assert sweep.systemd_run is not None and 'launching' not in p and 'launch_token' not in p and p['phase'] == 'TRAIN'
  first = run['instance']
  assert len(first) == 8
  trainer.fail_attempt(p, 'worker died')
  trainer.start_train(p, cap)
  assert run['instance'] == first   # a resume keeps the instance; only a fresh state (a retrain) gets a new one


def test_cancelled_launch_command_refuses_to_start(tmp_path):
  marker = tmp_path / '.lencap-cancel-x'
  marker.touch()
  guarded = f'if test -e {marker}; then echo CANCELLED; exit 3; fi; echo STARTED'
  r = subprocess.run(['bash', '-c', guarded], capture_output=True, text=True)
  assert r.returncode == 3 and 'STARTED' not in r.stdout


def test_orphans_keep_the_controller_up_when_paused(trainer, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: {lc.EXP: 'PAUSED'})
  trainer.state['orphans'] = [dict(run='x')]
  assert trainer.require_active() == 'PAUSED'
  trainer.state['orphans'] = []
  with pytest.raises(SystemExit):
    trainer.require_active()


def test_a_training_slice_that_stops_answering_is_given_up(trainer, ctx, monkeypatch):
  fix(trainer)
  p = placement(trainer, 'a', phase='TRAIN')
  cap = ctx.arms['cap']['run']
  p.update(run=cap, attempt=dict(id='x', units=['u'] * p['hosts'], start_step=0, layout='fsdp16-pdbs2', started_at=0,
                                 progress_at=time.time() - 60))
  monkeypatch.setattr(trainer, 'slice_ok', lambda q: True)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})

  def ssh(q, command, w, **k):
    raise subprocess.TimeoutExpired('ssh', 120)
  monkeypatch.setattr(sweep, 'ssh', ssh)
  with pytest.raises(subprocess.TimeoutExpired):
    trainer.drive(p)   # recent progress: keep trying
  p['polled_at'] = 0
  p['attempt']['progress_at'] = time.time() - sweep.STALE_PROGRESS - 3601
  trainer.drive(p)   # nothing answers: the claim is held while draining (never reported ABSENT on an unconfirmed stop)
  assert p['phase'] == 'DRAINING' and [o['run'] for o in trainer.state['orphans']] == [cap]
  assert trainer.state['runs'][cap]['status'] == 'PENDING' and cap not in trainer.unplaced()


# ------------------------------------------------------------------------------------------------ round-5 review fixes
def test_the_unit_itself_checks_the_cancel_marker(trainer, ctx, monkeypatch, tmp_path):
  fix(trainer)
  trainer.state['build'] = dict(status='READY')
  monkeypatch.setattr(sweep, 'HOST_BASE', str(tmp_path / 'host'))
  monkeypatch.setattr(trainer, 'ensure_src', lambda p: None)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  units = []
  monkeypatch.setattr(sweep, 'systemd_run', lambda unit, command, env, log, work: (units.append(command), f'echo {unit}')[1])
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: answer(command, command.rsplit('echo ', 1)[-1]
                                                                       if command.endswith(tuple(f'-w{i}' for i in range(8))) else
                                                                       'STAGED' if command.endswith('echo STAGED') else ''))
  p = placement(trainer, 'a')
  trainer.start_train(p, ctx.arms['cap']['run'])
  inner = units[0]
  marker = Path(inner[2].split()[2])
  assert str(marker).startswith(str(tmp_path / 'host/run/.lencap-cancel-'))
  r = subprocess.run(inner, capture_output=True, text=True)
  assert r.returncode == 127   # no marker: the worker is exec'd (its python does not exist here)
  marker.parent.mkdir(parents=True, exist_ok=True)
  marker.touch()
  assert subprocess.run(inner, capture_output=True, text=True).returncode == 0   # marker: exits before the worker


def test_an_unstoppable_failed_attempt_releases_once(trainer, ctx, monkeypatch):
  fix(trainer)
  cap = ctx.arms['cap']['run']

  def ssh(p, command, w, **k):
    raise subprocess.TimeoutExpired('ssh', 120)
  monkeypatch.setattr(sweep, 'ssh', ssh)
  p = placement(trainer, 'a', phase='TRAIN')
  p.update(run=cap, attempt=dict(id='x', units=['u'] * p['hosts'], start_step=0, layout='fsdp16-pdbs2'))
  trainer.state['runs'][cap].update(status='PLACED')
  trainer.fail_attempt(p, 'worker 0 exited 1')
  assert p['phase'] == 'DRAINING' and p['run'] is None and trainer.state['runs'][cap]['status'] == 'PENDING'
  assert [o['run'] for o in trainer.state['orphans']] == [cap] and cap not in trainer.unplaced()


def test_no_second_builder_while_a_released_one_may_run(trainer, monkeypatch):
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  a, b = placement(trainer, 'a', phase='WAIT_PREPARE'), placement(trainer, 'b', phase='WAIT_PREPARE')
  trainer.state['build'] = dict(status='RUNNING', session='a', started_at=time.time(), job_sha256='j', launch_id='l', launched=True)
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='RUNNING'))
  lc.TrainSupervisor.release(trainer, a, 'test')
  assert trainer.state['orphans'][0]['build'] is True
  a['closed'] = time.time()
  monkeypatch.setattr(trainer, 'start_build', lambda p: pytest.fail('second builder'))
  assert trainer.stage(b) is False


def test_eval_state_of_an_earlier_training_instance_is_refused(isolated, ctx):
  lc.configure_eval(ctx)
  ev.TRAIN_STATE.parent.mkdir(parents=True, exist_ok=True)
  ev.TRAIN_STATE.write_text(json.dumps(train_state(ctx)))
  lc.EvalSupervisor(ctx).save()
  retrain = train_state(ctx)
  retrain['runs'][ctx.arms['cap']['run']]['instance'] = 'new'
  ev.TRAIN_STATE.write_text(json.dumps(retrain))
  with pytest.raises(ValueError, match='training instances'):
    lc.EvalSupervisor(ctx)


def test_a_progressing_run_gets_no_startup_allowance_on_ssh_timeouts(trainer, ctx, monkeypatch):
  fix(trainer)
  cap = ctx.arms['cap']['run']
  p = placement(trainer, 'a', phase='TRAIN')
  p.update(run=cap, attempt=dict(id='x', units=['u'] * p['hosts'], start_step=0, layout='fsdp16-pdbs2', started_at=0,
                                 progress_at=time.time() - sweep.STALE_PROGRESS - 60))
  trainer.state['runs'][cap].update(status='PLACED', step=7)
  monkeypatch.setattr(trainer, 'slice_ok', lambda q: True)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(sweep, 'ssh', lambda q, command, w, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired('ssh', 120)))
  trainer.drive(p)
  assert p['phase'] == 'DRAINING'


# ------------------------------------------------------------------------------------------------ round-7 review fixes
def test_eval_cache_of_another_training_instance_is_dropped(tmp_path):
  base = tmp_path / 'host'
  cache = base / 'eval/lab/062355133fcc'
  (cache / 'raw').mkdir(parents=True)
  (cache / 'raw/chunk-00.jsonl.gz').write_bytes(b'old samples')
  (cache / '.lencap-instance').write_text('old\n')
  run = lambda instance: subprocess.run(['bash', '-c', lc.cache_command(str(base), 'lab', '062355133fcc', instance)], check=True)
  run('old')
  assert (cache / 'raw/chunk-00.jsonl.gz').exists()   # same training: a retry may reuse its own samples
  run('new')
  assert not (cache / 'raw').exists() and (cache / '.lencap-instance').read_text() == 'new\n'
  (cache / 'raw').mkdir()
  (cache / '.lencap-instance').unlink()   # an unmarked cache (written by something else) is dropped too
  run('new')
  assert not (cache / 'raw').exists()


def test_eval_attempt_clears_the_host_cache_first(isolated, ctx, monkeypatch):
  lc.configure_eval(ctx)
  ev.TRAIN_STATE.parent.mkdir(parents=True, exist_ok=True)
  ev.TRAIN_STATE.write_text(json.dumps(train_state(ctx)))
  e = lc.EvalSupervisor(ctx)
  calls = []
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: (calls.append((w, command)), done())[1])
  monkeypatch.setattr(ev.Supervisor, 'start_eval', lambda self, p, label: calls.append(('super', label)))
  p = dict(hosts=4, session='s', tpu_name='t', zone='us-east5-a', attempt=None)
  label = ctx.labels[0]
  e.start_eval(p, label)
  assert [w for w, _ in calls[:4]] == [0, 1, 2, 3] and calls[4] == ('super', label)
  assert all(f'/eval/{label}/062355133fcc' in c and 'i-cap' in c for _, c in calls[:4])


def test_orphans_are_never_dropped_on_time_alone(trainer, monkeypatch):
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='n', state='READY'))
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  run = trainer.ctx.arms['cap']['run']
  trainer.state['orphans'] = [dict(session='z', tpu_name='t', zone='us-east5-a', node_id='n', hosts=4, run=run, units=['u'],
                                   since=time.time() - lc.ORPHAN_DEADLINE - 1, polled_at=0)]
  trainer.chase_orphans()
  assert trainer.state['orphans'][0]['stale'] is True and run not in trainer.unplaced()
  trainer.state['runs'][trainer.ctx.arms['control']['run']]['status'] = 'DONE'
  assert 'orphan units unconfirmed' in trainer.blocked()   # nothing else can run: exit 2 for a person


def test_launch_ssh_checks_the_cancel_marker_before_the_base_prep(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['build'] = dict(status='READY')
  monkeypatch.setattr(trainer, 'ensure_src', lambda p: None)
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  launches = []

  def ssh(p, command, w, **k):
    if 'systemd-run' in command:
      launches.append(command)
      return done(command.rsplit('&& echo ', 1)[-1])
    return answer(command, 'STAGED' if command.endswith('echo STAGED') else '')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  trainer.start_train(placement(trainer, 'a'), ctx.arms['cap']['run'])
  for c in launches:   # lock, cancel check, then the base's prep (cd into the run dir, file rotation) and systemd-run
    assert c.startswith(trainer.launch_lock()) and c.index('if test -e ') < c.index('exit 3') < c.index('cd /') < c.index('systemd-run')
  assert sweep.ssh is ssh   # restored after the launch


def test_a_builder_past_its_deadline_that_will_not_stop_blocks_a_second_one(trainer, monkeypatch):
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  a, b = placement(trainer, 'a', phase='WAIT_PREPARE'), placement(trainer, 'b', phase='WAIT_PREPARE')
  trainer.state['build'] = dict(status='RUNNING', session='a', started_at=time.time() - lc.BUILD_DEADLINE - 1, job_sha256='j',
                                launch_id='l1', launched=True)
  assert trainer.stage(a) is False and trainer.state['build']['status'] == 'FAILED'
  orphan = trainer.state['orphans'][0]
  assert orphan['build'] is True and orphan['cancel'] == 'l1'
  monkeypatch.setattr(trainer, 'start_build', lambda p: pytest.fail('second builder'))
  assert trainer.stage(b) is False


# ------------------------------------------------------------------------------------------------ round-8 review fixes
def test_launch_lock_makes_cancellation_atomic(trainer, monkeypatch, tmp_path):
  """A launch command holding the host lock finishes before a cleanup can leave its marker; any later one sees it."""
  monkeypatch.setattr(sweep, 'HOST_BASE', str(tmp_path))
  marker = shlex.quote(trainer.cancel_marker('t1'))
  launch = trainer.launch_lock() + f'if test -e {marker}; then exit 3; fi; sleep 1; touch {tmp_path}/started-$1'
  cleanup = trainer.launch_lock(wait=10) + f'touch {marker}'
  first = subprocess.Popen(['bash', '-c', launch, 'bash', 'one'])
  time.sleep(0.3)   # the first launch holds the lock while it "stalls"
  t0 = time.time()
  subprocess.run(['bash', '-c', cleanup], check=True)
  assert time.time() - t0 > 0.4 and (tmp_path / 'started-one').exists()   # cleanup waited for the in-flight launch
  assert first.wait() == 0
  assert subprocess.run(['bash', '-c', launch, 'bash', 'two']).returncode == 3 and not (tmp_path / 'started-two').exists()


def test_every_build_failure_cancels_and_confirms(trainer, monkeypatch):
  calls = []

  def ssh(p, command, w, **k):
    calls.append(command)
    if 'BUILD_PHASE' in command:
      return done('STOPPED nothing ran')
    return subprocess.CompletedProcess([], 255, stdout='', stderr='')   # the stop is not confirmed
  monkeypatch.setattr(sweep, 'ssh', ssh)
  a, b = placement(trainer, 'a', phase='WAIT_PREPARE'), placement(trainer, 'b', phase='WAIT_PREPARE')
  trainer.state['build'] = dict(status='RUNNING', session='a', started_at=time.time(), job_sha256='j', launch_id='l2', launched=False)
  a['build_polled_at'] = 0
  assert trainer.stage(a) is False and trainer.state['build']['status'] == 'FAILED'   # the launch reply was lost: STOPPED
  assert any(trainer.cancel_marker('l2') in c and 'flock -w 90 9' in c for c in calls)
  assert trainer.state['orphans'][0]['build'] is True
  monkeypatch.setattr(trainer, 'start_build', lambda p: pytest.fail('second builder'))
  assert trainer.stage(b) is False and not trainer.wants_slot()   # and no new slice is claimed meanwhile
  trainer.state['orphans'][0]['stale'] = True
  for q in (a, b):
    q['closed'] = time.time()
  assert 'unconfirmed' in trainer.blocked()


# ------------------------------------------------------------------------------------------------ round-9 review fixes
def test_a_node_with_orphan_units_is_not_reclaimed(trainer, monkeypatch):
  monkeypatch.setattr(sweep.Supervisor, 'probe_slot', lambda self, rid, acc, central, allowed: (dict(tpu_name='t', zone='us-east5-a'), 'n7'))
  assert trainer.probe_slot('r', 'v5p-32', {}, {lc.EXP})[1] == 'n7'
  trainer.state['orphans'] = [dict(node_id='n7', run='x')]
  assert 'not confirmed stopped' in trainer.probe_slot('r', 'v5p-32', {}, {lc.EXP})


def test_every_stop_takes_the_launch_lock(trainer, monkeypatch):
  commands = []
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: (commands.append(command), answer(command))[1])
  assert trainer.stop_confirmed(placement(trainer, 'a'), ['u'])
  assert all(c.startswith(trainer.launch_lock(wait=90)) for c in commands)


def test_a_slice_waiting_behind_an_orphan_builder_is_freed(trainer, monkeypatch):
  released = []
  monkeypatch.setattr(trainer, 'release', lambda p, why: released.append(why))
  trainer.state['orphans'] = [dict(build=True, run=None, node_id='z')]
  p = placement(trainer, 'a', phase='WAIT_PREPARE')
  assert trainer.stage(p) is False and released == []
  p['orphan_wait_since'] -= lc.ORPHAN_WAIT + 1
  assert trainer.stage(p) is False and 'unconfirmed builder' in released[0]


# ------------------------------------------------------------------------------------------------ round-10 review fixes
def test_release_during_setup_stops_the_setup_unit(trainer, monkeypatch):
  commands = []
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: (commands.append(command), answer(command))[1])
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='RUNNING'))
  p = placement(trainer, 'a', phase='SETUP')
  p['setup_unit'] = 'e4blencap-setup-c2eeacf2'
  lc.TrainSupervisor.release(trainer, p, 'test')
  assert sum('systemctl stop e4blencap-setup-c2eeacf2' in c for c in commands) == p['hosts'] and p['phase'] == 'RELEASING'


# ------------------------------------------------------------------------------------------------ round-11 review fixes
def test_an_unconfirmed_release_holds_the_claim_until_drained(trainer, ctx, monkeypatch):
  fix(trainer)
  cap = ctx.arms['cap']['run']
  reachable = {'ok': False}
  observed = []

  def ssh(p, command, w, **k):
    return answer(command) if reachable['ok'] else subprocess.CompletedProcess([], 255, stdout='', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: (observed.append(kw.get('state')), dict(state='RUNNING'))[1])
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id=name.replace('tpu-', 'node-'), state='READY'))
  p = placement(trainer, 'a', phase='TRAIN')
  p.update(run=cap, attempt=dict(id='x', units=['u'] * p['hosts'], start_step=0, layout='fsdp16-pdbs2'))
  trainer.release(p, 'test')
  assert p['phase'] == 'DRAINING' and observed == []
  trainer.drive(p)
  assert p['phase'] == 'DRAINING' and observed == ['RUNNING']   # still unconfirmed: keep reporting RUNNING
  reachable['ok'] = True
  trainer.drive(p)
  assert p['phase'] == 'RELEASING' and 'ABSENT' not in observed   # ABSENT is reported by the next tick, after the stop
  q = placement(trainer, 'b', phase='TRAIN')
  q.update(run=cap, attempt=dict(id='y', units=['u'] * q['hosts'], start_step=0, layout='fsdp16-pdbs2'))
  reachable['ok'] = False
  trainer.release(q, 'test')
  q['phase_at'] -= lc.DRAIN_DEADLINE + 1
  trainer.drive(q)   # past the deadline: flagged for a person, the claim still held (never released on time alone)
  assert q['phase'] == 'DRAINING' and q['drain_flagged'] and cap in [o['run'] for o in trainer.state['orphans']]


def test_unrecorded_claims_are_reported_absent(trainer, monkeypatch):
  p = placement(trainer, 'known')
  calls = []

  def jobman(op, **kw):
    calls.append((op, kw))
    if op == 'active_claims':
      return [dict(experiment_id=lc.EXP, resource_id='r1', state='LAUNCHING', run_id='lost-claim'),
              dict(experiment_id=lc.EXP, resource_id='r2', state='RUNNING', run_id=p['claim']['run_id']),
              dict(experiment_id='other-exp', resource_id='r3', state='RUNNING', run_id='theirs')]
    return dict(state='UNKNOWN')
  monkeypatch.setattr(sweep, 'jobman', jobman)
  trainer.reconcile_claims()
  assert [kw['token'] for op, kw in calls if op == 'observe'] == ['lost-claim']
  assert all(kw['state'] == 'ABSENT' for op, kw in calls if op == 'observe')


def test_a_cache_that_cannot_be_deleted_stops_the_attempt(tmp_path):
  base = tmp_path / 'host'
  cache = base / 'eval/lab/k'
  (cache / 'raw').mkdir(parents=True)
  (cache / 'raw/old').write_text('x')
  (cache / 'raw').chmod(0o500)   # rm -rf cannot remove raw/old
  try:
    r = subprocess.run(['bash', '-c', lc.cache_command(str(base), 'lab', 'k', 'new')], capture_output=True)
    assert r.returncode == 1 and not (cache / '.lencap-instance').exists()
  finally:
    (cache / 'raw').chmod(0o700)


def test_restart_after_completion_exits_cleanly(isolated, ctx, monkeypatch):
  lc.configure_train(ctx)
  t = lc.TrainSupervisor(ctx)
  for name in t.state['runs']:
    t.state['runs'][name].update(status='DONE', step=346, updates=346, mpu=4, save_steps='173,346', instance='i')
  t.save()
  lc.configure_eval(ctx)
  e = lc.EvalSupervisor(ctx)
  for label in ctx.labels:
    e.state['evals'][label]['status'] = 'DONE'
  e.save()
  monkeypatch.setattr(lc.EvalSupervisor, 'lifecycle', lambda self: 'COMPLETED')
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: [] if op == 'active_claims' else pytest.fail(op))
  monkeypatch.setattr(lc.EvalSupervisor, 'require_active', lambda self: pytest.fail('gate after completion'))
  monkeypatch.setattr(lc.EvalSupervisor, 'run', lambda self: pytest.fail('ran after completion'))
  lc.run_controller(ctx)
  assert json.loads(sweep.STATUS_PATH.read_text())['lifecycle'] == 'COMPLETED'


# ------------------------------------------------------------------------------------------------ round-12 review fixes
def test_a_failed_attempt_with_unconfirmed_workers_drains(trainer, ctx, monkeypatch):
  fix(trainer)
  cap = ctx.arms['cap']['run']
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  p = placement(trainer, 'a', phase='TRAIN')
  p.update(run=cap, attempt=dict(id='x', units=[f'u{w}' for w in range(p['hosts'])], start_step=0, layout='fsdp16-pdbs2'))
  trainer.state['runs'][cap].update(status='PLACED')
  trainer.fail_attempt(p, 'worker 1 exited 1')
  assert p['phase'] == 'DRAINING' and p['drain']['units'][:4] == ['u0', 'u1', 'u2', 'u3']
  assert trainer.state['node_failures']['node-a']['count'] == 1 and trainer.state['runs'][cap]['status'] == 'PENDING'


def test_claims_are_reconciled_against_both_states_in_both_phases(isolated, ctx, monkeypatch):
  lc.configure_train(ctx)
  t = lc.TrainSupervisor(ctx)
  placement(t, 'trainslice')
  t.save()
  lc.RUN_DIR.mkdir(parents=True, exist_ok=True)
  (lc.RUN_DIR / 'eval-state.json').write_text(json.dumps(dict(placements={'e': dict(claim=dict(run_id='eval-claim'))})))
  observed = []

  def jobman(op, **kw):
    if op == 'active_claims':
      return ([dict(experiment_id=lc.EXP, run_id=r, resource_id=r, state='LAUNCHING') for r in ('run-trainslice', 'eval-claim', 'stranded')]
              + [dict(experiment_id=lc.EXP, run_id='archived', resource_id='x', state='RUNNING')])   # observed: a person's
    observed.append(kw['token'])
    return dict(state='UNKNOWN')
  monkeypatch.setattr(sweep, 'jobman', jobman)
  lc.reconcile_claims(t.state, lambda: None)
  assert observed == ['stranded']
  observed.clear()
  lc.configure_eval(ctx)
  lc.reconcile_claims(dict(placements={}), lambda: None)   # the eval phase sees the training state's claims too
  assert observed == ['stranded']


def test_setup_launch_is_cancellable(trainer, monkeypatch):
  commands = []
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: (commands.append(command), done('RUNNING'))[1])
  p = placement(trainer, 'a', phase='SETUP')
  trainer.start_setup(p)
  token = p['setup_token']
  assert commands and all(c.startswith(trainer.launch_lock()) and trainer.cancel_marker(token) in c for c in commands)
  stops = []
  monkeypatch.setattr(sweep, 'ssh', lambda q, command, w, **k: (stops.append(command), answer(command))[1])
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='RUNNING'))
  lc.TrainSupervisor.release(trainer, p, 'test')
  assert all(trainer.cancel_marker(token) in c and p['setup_unit'] in c for c in stops if 'list-units' in c)


def test_an_unhealthy_but_present_node_keeps_draining(trainer, monkeypatch):
  p = placement(trainer, 'a')
  p.update(phase='DRAINING', drain=dict(units=['u'], cancel=[]), release_reason='test')
  monkeypatch.setattr(sweep, 'ssh', lambda q, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='node-a', state='READY', health='UNHEALTHY_MAINTENANCE'))
  monkeypatch.setattr(trainer, 'observe', lambda *a, **k: {})
  trainer.drive(p)
  assert p['phase'] == 'DRAINING'
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: None)
  trainer.drive(p)
  assert p['phase'] == 'RELEASING'


# ------------------------------------------------------------------------------------------------ round-13 review fixes
def test_release_includes_this_placements_unresolved_orphans(trainer, monkeypatch):
  commands = []
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: (commands.append(command), subprocess.CompletedProcess([], 255, stdout='', stderr=''))[1])
  p = placement(trainer, 'a', phase='WAIT_PREPARE')
  trainer.state['orphans'] = [dict(session='a', tpu_name='tpu-a', zone='us-east5-a', node_id='node-a', hosts=4, run=None,
                                   units=[f'{sweep.UNIT}-build'], cancel='l9', build=True, since=time.time(), polled_at=0)]
  trainer.release(p, 'test')   # a failed builder's orphan on this slice: no ABSENT until it is confirmed stopped
  assert p['phase'] == 'DRAINING' and f'{sweep.UNIT}-build' in p['drain']['units'] and 'l9' in p['drain']['cancel']


def test_setup_stop_unconfirmed_keeps_its_node_from_reclaim(trainer, monkeypatch):
  monkeypatch.setattr(sweep, 'ssh', lambda p, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  p = placement(trainer, 'a', phase='SETUP')
  p.update(setup_unit='e4blencap-setup-c2eeacf2', setup_token='s1')
  trainer.release(p, 'test')
  assert any(o['units'] == ['e4blencap-setup-c2eeacf2'] and o['node_id'] == 'node-a' for o in trainer.state['orphans'])
  monkeypatch.setattr(sweep.Supervisor, 'probe_slot', lambda self, rid, acc, central, allowed: (dict(tpu_name='tpu-a', zone='us-east5-a'), 'node-a'))
  assert 'not confirmed stopped' in trainer.probe_slot('r', 'v5p-32', {}, {lc.EXP})


def test_a_failed_manifest_write_does_not_fail_the_save(trainer, monkeypatch):
  real = sweep.atomic

  def atomic(path, value):
    if Path(path).name == 'checkpoints.json':
      raise OSError('disk full')
    return real(path, value)
  monkeypatch.setattr(sweep, 'atomic', atomic)
  fix(trainer)
  trainer.save()
  assert json.loads(sweep.STATE_PATH.read_text())['hardware']['accelerator'] == 'v5p-32'


# ------------------------------------------------------------------------------------------------ round-14 review fixes
def test_a_stranded_claim_is_reported_until_jobman_closes_it(trainer, monkeypatch):
  states = {'c1': 'LAUNCHING'}
  observed = []

  def jobman(op, **kw):
    if op == 'active_claims':
      return [dict(experiment_id=lc.EXP, run_id=r, resource_id='r', state=st) for r, st in states.items()]
    observed.append(kw['token'])
    assert 'c1' in json.loads(sweep.STATE_PATH.read_text()).get('reconciling', [])   # saved before the first ABSENT
    states['c1'] = 'UNKNOWN'   # the first ABSENT
    return dict(state='UNKNOWN')
  monkeypatch.setattr(sweep, 'jobman', jobman)
  trainer.reconcile_claims()
  trainer.save()
  trainer.state = json.loads(sweep.STATE_PATH.read_text())   # across a restart too
  trainer.reconcile_claims()
  assert observed == ['c1', 'c1'] and trainer.state['reconciling'] == ['c1']
  del states['c1']   # Jobman closed it
  trainer.reconcile_claims()
  assert trainer.state['reconciling'] == [] and observed == ['c1', 'c1']


@needs_index
def test_identical_arms_are_refused(recipe, index, monkeypatch):
  monkeypatch.setattr(lc, 'select_control', lambda index, cap_rows, seed: list(cap_rows))
  with pytest.raises(ValueError, match='identical'):
    lc.derive(SPEC, recipe, index)


# ------------------------------------------------------------------------------------------------ OOM layout fallback
def oom_env(trainer, monkeypatch, listing=None, peer_stops=True):
  calls = []

  def ssh(p, command, w, **k):
    if 'matched no objects' in command:
      calls.append('list')
      uri = command.split('gs://', 1)[1].split()[0].rstrip("'")
      return done((listing or {}).get(uri, 'ABSENT'))
    if 'list-units' in command and 'peer-unit' in command:
      calls.append('stop-peer')
      if not peer_stops:
        return subprocess.CompletedProcess([], 255, stdout='', stderr='')
    return answer(command)
  monkeypatch.setattr(sweep, 'ssh', ssh)
  return calls


def attempt_on(trainer, session, run, units='u'):
  p = placement(trainer, session, phase='TRAIN')
  p.update(run=run, attempt=dict(id=session, units=[units] * p['hosts'], start_step=trainer.state['runs'][run]['step'],
                                 layout=trainer.state['hardware']['layout']))
  trainer.state['runs'][run].update(status='PLACED', session=session, launched_at=1.0)
  return p


def test_oom_fallback_moves_both_arms_once_nothing_runs_and_no_checkpoint_exists(trainer, ctx, monkeypatch):
  fix(trainer)
  cap, ctrl = ctx.arms['cap']['run'], ctx.arms['control']['run']
  oom_env(trainer, monkeypatch)
  trainer.state['runs'][ctrl].update(step=4, pin=dict(accelerator='v5p-32', layout='fsdp16-pdbs2'), launched_at=1.0)  # no checkpoint
  trainer.state['node_failures']['node-x'] = dict(count=2, history=[])
  p = attempt_on(trainer, 'a', cap)
  trainer.state['runs'][cap].update(mpu=4, updates=346, save_steps='173,346')
  trainer.fail_attempt(p, 'RESOURCE_EXHAUSTED', oom=True)
  on_disk = json.loads(sweep.STATE_PATH.read_text())   # saved by the parent together with the failure
  assert on_disk['hardware']['layout'] == 'fsdp16-pdbs1' and trainer.layout('v5p-32')['name'] == 'fsdp16-pdbs1'
  assert on_disk['runs'][ctrl]['step'] == 0 and on_disk['runs'][ctrl]['pin'] is None   # steps without a checkpoint are void
  assert on_disk['node_failures']['node-x']['count'] == 0
  manifest = json.loads((lc.RUN_DIR / 'checkpoints.json').read_text())['labels']
  assert manifest[f'{cap}-ep1']['checkpoint'].endswith('/checkpoints/1384/model_params')   # 173 x 8 microbatches (pdbs1)


def test_oom_fallback_needs_no_checkpoint_no_orphan_and_no_launch(trainer, ctx, monkeypatch):
  fix(trainer)
  cap, ctrl = ctx.arms['cap']['run'], ctx.arms['control']['run']
  listing = {f'rebecca_east5/gemma4-e4b-openr1-sftrl/sft-lencap/{ctrl}/checkpoints/': 'EXISTS'}
  oom_env(trainer, monkeypatch, listing)
  trainer.state['runs'][ctrl]['launched_at'] = 1.0
  trainer.fail_attempt(attempt_on(trainer, 'a', cap), 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'   # a checkpoint under the old layout exists
  listing.clear()
  trainer.state['orphans'] = [dict(run=ctrl, session='z', tpu_name='t', zone='us-east5-a', node_id='n', hosts=4, units=['x'],
                                   since=time.time(), polled_at=time.time())]
  trainer.fail_attempt(attempt_on(trainer, 'b', cap), 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'   # workers that may still write a checkpoint
  trainer.state['orphans'] = []
  peer = placement(trainer, 'peer')
  peer['launching'] = ctrl
  trainer.fail_attempt(attempt_on(trainer, 'c', cap), 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'   # a launch in flight
  peer.pop('launching')
  trainer.fail_attempt(attempt_on(trainer, 'd', cap), 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs1'


@pytest.mark.parametrize('peer_stops', [True, False])
def test_oom_fallback_stops_a_running_peer_first_and_lists_after(trainer, ctx, monkeypatch, peer_stops):
  fix(trainer)
  cap, ctrl = ctx.arms['cap']['run'], ctx.arms['control']['run']
  calls = oom_env(trainer, monkeypatch, peer_stops=peer_stops)
  peer = attempt_on(trainer, 'peer', ctrl, units='peer-unit')
  trainer.fail_attempt(attempt_on(trainer, 'a', cap), 'RESOURCE_EXHAUSTED', oom=True)
  if peer_stops:
    last_stop = len(calls) - 1 - calls[::-1].index('stop-peer')
    assert calls[0] == 'list' and 'list' in calls[last_stop:]   # a cheap look first, the authoritative listing after every stop
    assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs1'
    assert peer['phase'] == 'READY' and peer['run'] is None and trainer.state['runs'][ctrl]['status'] == 'PENDING'
  else:
    last_stop = len(calls) - 1 - calls[::-1].index('stop-peer')
    assert calls[0] == 'list' and 'list' not in calls[last_stop:]   # no authoritative listing: the peer did not stop
    assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2' and peer['run'] == ctrl


def test_no_fallback_after_the_failing_attempt_progressed_or_without_a_confirmed_stop(trainer, ctx, monkeypatch):
  fix(trainer)
  cap = ctx.arms['cap']['run']
  oom_env(trainer, monkeypatch)
  p = attempt_on(trainer, 'a', cap)
  trainer.state['runs'][cap]['step'] = 2   # observed progress in this attempt: not a start-up OOM
  trainer.fail_attempt(p, 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'
  monkeypatch.setattr(sweep, 'ssh', lambda q, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  trainer.state['runs'][cap]['step'] = 0
  q = attempt_on(trainer, 'b', cap)
  trainer.fail_attempt(q, 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2' and q['phase'] == 'DRAINING'


# ------------------------------------------------------------------------------------------------ round-16 review fixes
def test_a_peer_with_a_checkpoint_is_not_interrupted(trainer, ctx, monkeypatch):
  fix(trainer)
  cap, ctrl = ctx.arms['cap']['run'], ctx.arms['control']['run']
  calls = oom_env(trainer, monkeypatch, {f'rebecca_east5/gemma4-e4b-openr1-sftrl/sft-lencap/{ctrl}/checkpoints/': 'EXISTS'})
  peer = attempt_on(trainer, 'peer', ctrl, units='peer-unit')
  trainer.fail_attempt(attempt_on(trainer, 'a', cap), 'RESOURCE_EXHAUSTED', oom=True)
  assert 'stop-peer' not in calls and peer['run'] == ctrl and peer['phase'] == 'TRAIN'


def test_the_fallback_leaves_the_failing_node_a_clean_count(trainer, ctx, monkeypatch):
  fix(trainer)
  oom_env(trainer, monkeypatch)
  p = attempt_on(trainer, 'a', ctx.arms['cap']['run'])
  trainer.fail_attempt(p, 'RESOURCE_EXHAUSTED', oom=True)
  saved = json.loads(sweep.STATE_PATH.read_text())
  assert saved['hardware']['layout'] == 'fsdp16-pdbs1' and saved['node_failures']['node-a']['count'] == 0
  assert saved['node_failures']['node-a']['history'][-1]['oom'] is True   # the failure itself stays in the history


def test_an_interrupted_launch_on_a_deleted_node_frees_the_arm(trainer, ctx, monkeypatch):
  cap = ctx.arms['cap']['run']
  p = placement(trainer, 'a')
  p.update(launching=cap, launch_token='t')
  monkeypatch.setattr(sweep, 'ssh', lambda q, command, w, **k: subprocess.CompletedProcess([], 255, stdout='', stderr=''))
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: None)
  trainer.drive(p)
  assert p['phase'] == 'RELEASING' and 'launching' not in p and cap in trainer.unplaced()


def test_reconciling_claims_keep_both_gates_open(trainer, isolated, ctx, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: {lc.EXP: 'PAUSED'})
  trainer.state['reconciling'] = ['c1']
  assert trainer.require_active() == 'PAUSED'
  lc.configure_eval(ctx)
  e = lc.EvalSupervisor(ctx)
  e.state['reconciling'] = ['c1']
  assert e.require_active() == 'PAUSED'
  e.state['reconciling'] = []
  with pytest.raises(SystemExit):
    e.require_active()


# ------------------------------------------------------------------------------------------------ round-17 review fixes
def test_the_fixed_layout_definition_is_kept_and_checked(trainer, ctx, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(run_id='r', claim_token='r') if op == 'claim' else dict(state='RUNNING'))
  trainer.claim('res', dict(tpu_name='t', zone='us-east5-a'), 'n', 'v5p-32', [])
  hw = trainer.state['hardware']
  assert hw['layout_def'] == sweep.LAYOUTS['v5p-32'][0] and trainer.layout('v5p-32') == hw['layout_def']
  edited = [dict(sweep.LAYOUTS['v5p-32'][0], per_device_batch_size=1.0)] + sweep.LAYOUTS['v5p-32'][1:]
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', edited)   # same name, other rows per microbatch (e.g. an edit of sweep.json)
  with pytest.raises(RuntimeError, match='changed since it was fixed'):
    trainer.layout('v5p-32')
  trainer.state['build'] = dict(status='READY')
  monkeypatch.setattr(trainer, 'ensure_src', lambda q: pytest.fail('launch preparation went ahead'))
  with pytest.raises(RuntimeError, match='changed since it was fixed'):
    trainer.start_train(trainer.live()[0], ctx.arms['cap']['run'])
  manifest = lc.checkpoint_manifest(ctx, trainer.state)   # the manifest follows the fixed definition, not the edit
  assert manifest['labels'][f'{ctx.arms["cap"]["run"]}-ep1']['checkpoint'].endswith('/checkpoints/692/model_params')


def test_the_eval_phase_continues_the_training_phases_closings(isolated, ctx, monkeypatch):
  lc.RUN_DIR.mkdir(parents=True, exist_ok=True)
  (lc.RUN_DIR / 'supervisor-state.json').write_text(json.dumps(dict(placements={}, reconciling=['c1'])))
  observed = []

  def jobman(op, **kw):
    if op == 'active_claims':
      return [dict(experiment_id=lc.EXP, run_id='c1', resource_id='r', state='UNKNOWN')]   # already reported once
    observed.append(kw['token'])
    return dict(state='LOST')
  monkeypatch.setattr(sweep, 'jobman', jobman)
  eval_state = dict(placements={})
  lc.reconcile_claims(eval_state, lambda: None)
  assert observed == ['c1'] and eval_state['reconciling'] == ['c1']


# ------------------------------------------------------------------------------------------------ round-18 review fixes
def test_prefix_base_checkpoint_and_revision_come_from_the_spec(isolated, ctx, monkeypatch):
  monkeypatch.setattr(sweep, 'SWEEP', dict(sweep.SWEEP, base_checkpoint='gs://rebecca_east5/elsewhere', model_revision='x'))
  lc.configure_train(ctx)
  t = SPEC['training']
  assert (sweep.SWEEP['prefix'], sweep.SWEEP['base_checkpoint'], sweep.SWEEP['model_revision']) == (
      t['output_prefix'], t['base_checkpoint'], t['model_revision'])
  assert t['base_checkpoint'] == 'gs://rebecca_east5/afterpretraining/gemma4-e4b/base-maxtext-11b8250e'
  monkeypatch.setattr(sweep, 'SWEEP', dict(sweep.SWEEP, prefix='gs://rebecca_east5/other'))
  lc.configure_eval(ctx)
  assert sweep.SWEEP['prefix'] == t['output_prefix']


def test_preempted_or_stopped_nodes_count_as_gone(trainer, monkeypatch):
  p = placement(trainer, 'a')
  for state, gone in (('READY', False), ('PREEMPTED', True), ('TERMINATED', True), ('STOPPED', True), ('REPAIRING', False)):
    monkeypatch.setattr(sweep, 'describe', lambda name, zone, st=state: dict(id='node-a', state=st))
    assert trainer.node_gone(p) is gone, state


def test_orphans_and_closings_keep_their_phase_running(trainer, isolated, ctx):
  for name in trainer.state['runs']:
    trainer.state['runs'][name]['status'] = 'DONE'
  trainer.state['orphans'] = [dict(run=None, units=['e4blencap-setup-x'], node_id='n')]
  assert not trainer.training_done()
  trainer.state['orphans'] = []
  assert trainer.training_done()
  lc.configure_eval(ctx)
  e = lc.EvalSupervisor(ctx)
  for label in ctx.labels:
    e.state['evals'][label]['status'] = 'DONE'
  assert e.all_done()
  e.state['reconciling'] = ['c1']
  assert not e.all_done()


def test_a_launched_arm_without_a_stored_layout_definition_is_refused(trainer, ctx):
  trainer.state['hardware'] = dict(accelerator='v5p-32', layout='fsdp16-pdbs2')   # e.g. state written by an older version
  trainer.state['runs'][ctx.arms['cap']['run']]['launched_at'] = 1.0
  with pytest.raises(RuntimeError, match='no stored definition'):
    trainer.layout('v5p-32')


# ------------------------------------------------------------------------------------------------ round-19 review fixes
def test_transitional_node_states_are_not_gone(trainer, monkeypatch):
  p = placement(trainer, 'a')
  for state in ('STOPPING', 'DELETING'):
    monkeypatch.setattr(sweep, 'describe', lambda name, zone, st=state: dict(id='node-a', state=st))
    assert trainer.node_gone(p) is False


def test_no_blocked_exit_while_a_claim_is_being_closed(trainer):
  trainer.state['build'] = dict(status='FAILED', failures=lc.MAX_BUILD_FAILURES, error='x')
  trainer.state['reconciling'] = ['c1']
  assert trainer.blocked() is None
  trainer.state['reconciling'] = []
  assert 'data build failed' in trainer.blocked()


def test_a_removed_layout_does_not_break_the_failure_path(trainer, ctx, monkeypatch):
  fix(trainer)
  oom_env(trainer, monkeypatch)
  p = attempt_on(trainer, 'a', ctx.arms['cap']['run'])
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', sweep.LAYOUTS['v5p-32'][1:])   # fsdp16-pdbs2 removed from sweep.json
  trainer.fail_attempt(p, 'RESOURCE_EXHAUSTED', oom=True)
  assert p['phase'] == 'READY' and p['run'] is None and trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'


def test_a_completed_evaluator_exits_cleanly_after_its_last_closing(isolated, ctx, monkeypatch):
  lc.configure_eval(ctx)
  e = lc.EvalSupervisor(ctx)
  for label in ctx.labels:
    e.state['evals'][label]['status'] = 'DONE'
  monkeypatch.setattr(lc.EvalSupervisor, 'lifecycle', lambda self: 'COMPLETED')
  with pytest.raises(SystemExit) as exit_info:
    e.require_active()
  assert exit_info.value.code == 0 and json.loads(sweep.STATUS_PATH.read_text())['lifecycle'] == 'COMPLETED'


def test_arms_view_uses_the_pinned_prefix(ctx, monkeypatch):
  monkeypatch.setattr(sweep, 'SWEEP', dict(sweep.SWEEP, prefix='gs://rebecca_east5/edited'))
  out = lc.describe(ctx)
  assert all(v['out'].startswith(SPEC['training']['output_prefix'] + '/eval/') for v in out['eval_labels'].values())
  assert all(a['output'].startswith(SPEC['training']['output_prefix'] + '/sft-lencap/') for a in out['arms'].values())


# ------------------------------------------------------------------------------------------------ round-20 review fixes
def test_a_draining_slice_does_not_stop_the_other_arm_from_claiming(trainer, ctx):
  fix(trainer)
  d = placement(trainer, 'drain')
  d.update(phase='DRAINING', drain=dict(units=['u']))
  trainer.state['runs'][ctx.arms['cap']['run']]['status'] = 'DONE'   # only the control arm is pending
  assert trainer.wants_slot()
  trainer.state['reconciling'] = ['c1']   # a claim being closed counts toward the two
  assert not trainer.wants_slot()


def test_an_accelerator_gone_from_sweep_json_does_not_break_the_failure_path(trainer, ctx, monkeypatch):
  fix(trainer)
  oom_env(trainer, monkeypatch)
  p = attempt_on(trainer, 'a', ctx.arms['cap']['run'])
  layouts = dict(sweep.LAYOUTS)
  layouts.pop('v5p-32')
  monkeypatch.setattr(sweep, 'LAYOUTS', layouts)
  trainer.fail_attempt(p, 'RESOURCE_EXHAUSTED', oom=True)
  assert p['phase'] == 'READY' and p['run'] is None and trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'
  with pytest.raises(RuntimeError, match='changed since it was fixed'):
    trainer.layout('v5p-32')


# ------------------------------------------------------------------------------------------------ round-21 review fixes
def test_no_second_claim_in_a_tick_after_a_failed_one(trainer, monkeypatch):
  board = [board_slot('v5p32-a', 'v5p-32'), board_slot('v5p32-b', 'v5p-32')]
  probed, claimed = capacity_env(trainer, monkeypatch, board)
  real = sweep.jobman

  def jobman(op, **kw):
    if op == 'claim':
      claimed.append(kw['resource_id'])
      raise RuntimeError('jobman claim failed: subprocess exited 1')   # granted or refused: the controller cannot tell
    return real(op, **kw)
  monkeypatch.setattr(sweep, 'jobman', jobman)
  trainer.capacity()
  assert claimed == ['v5p32-a'] and 'claim failed earlier this tick' in trainer.verdicts['v5p32-b']


def test_a_fixed_layout_gone_from_sweep_json_stops_claims_and_blocks(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['runs'][ctx.arms['cap']['run']]['launched_at'] = 1.0
  assert trainer.usable() == ['v5p-32']
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', sweep.LAYOUTS['v5p-32'][1:])
  assert trainer.usable() == [] and 'no longer matches sweep.json' in trainer.blocked()


# ------------------------------------------------------------------------------------------------ round-22 review fixes
def test_slots_held_back_after_a_failed_claim_get_no_cooldown(trainer, monkeypatch):
  board = [board_slot('v5p32-a', 'v5p-32'), board_slot('v5p32-b', 'v5p-32')]
  probed, claimed = capacity_env(trainer, monkeypatch, board)
  real = sweep.jobman
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: (_ for _ in ()).throw(RuntimeError('jobman claim failed: refused'))
                      if op == 'claim' else real(op, **kw))
  trainer.capacity()
  assert 'v5p32-a' in trainer.state['pool_skip'] and 'v5p32-b' not in trainer.state['pool_skip']


def test_a_layout_that_cannot_be_resolved_is_never_valid(trainer, monkeypatch):
  trainer.state['hardware'] = dict(accelerator='v5p-32', layout='gone-layout')   # no definition stored, none in sweep.json
  placement(trainer, 'live', phase='SETUP')
  assert not trainer.layout_ok() and trainer.usable() == []


def test_a_removed_layout_blocks_even_with_stale_orphans(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['runs'][ctx.arms['cap']['run']]['launched_at'] = 1.0
  trainer.state['orphans'] = [dict(run=ctx.arms['cap']['run'], node_id='n', stale=True, units=['u'])]
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', sweep.LAYOUTS['v5p-32'][1:])
  assert 'no longer matches sweep.json' in trainer.blocked()


# ------------------------------------------------------------------------------------------------ round-23 review fixes
def test_a_missing_layout_is_never_stored_as_none(trainer, monkeypatch):
  trainer.state['hardware'] = dict(accelerator='v5p-32', layout='fsdp16-pdbs2')   # older state, nothing launched
  placement(trainer, 'live', phase='SETUP')
  original = sweep.LAYOUTS['v5p-32']
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', original[1:])
  assert not trainer.layout_ok() and 'layout_def' not in trainer.state['hardware']
  sweep.LAYOUTS['v5p-32'] = original   # the entry comes back: it is adopted
  assert trainer.layout_ok() and trainer.state['hardware']['layout_def']['name'] == 'fsdp16-pdbs2'


def test_a_layout_mismatch_waits_for_fresh_orphans(trainer, ctx, monkeypatch):
  fix(trainer)
  trainer.state['runs'][ctx.arms['cap']['run']]['launched_at'] = 1.0
  trainer.state['orphans'] = [dict(run=ctx.arms['cap']['run'], node_id='n', units=['u'])]   # not stale yet
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', sweep.LAYOUTS['v5p-32'][1:])
  assert trainer.blocked() is None
  trainer.state['orphans'][0]['stale'] = True
  assert 'no longer matches sweep.json' in trainer.blocked()


# ------------------------------------------------------------------------------------------------ round-24 review fixes
def test_no_fallback_while_the_layout_has_drifted(trainer, ctx, monkeypatch):
  fix(trainer)
  oom_env(trainer, monkeypatch)
  p = attempt_on(trainer, 'a', ctx.arms['cap']['run'])
  edited = [dict(sweep.LAYOUTS['v5p-32'][0], per_device_batch_size=1.0)] + sweep.LAYOUTS['v5p-32'][1:]
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', edited)
  trainer.fail_attempt(p, 'RESOURCE_EXHAUSTED', oom=True)
  assert trainer.state['hardware']['layout'] == 'fsdp16-pdbs2'


def test_manifest_without_a_stored_definition_uses_the_launched_mpu(ctx, monkeypatch):
  state = train_state(ctx, 'DONE', mpu=4)
  state['hardware'] = dict(accelerator='v5p-32', layout='fsdp16-pdbs2')   # older state
  edited = [dict(sweep.LAYOUTS['v5p-32'][0], per_device_batch_size=1.0)] + sweep.LAYOUTS['v5p-32'][1:]
  monkeypatch.setitem(sweep.LAYOUTS, 'v5p-32', edited)
  m = lc.checkpoint_manifest(ctx, state)['labels'][ctx.labels[2]]
  assert m['checkpoint'].endswith('/checkpoints/692/model_params') and m['saved'] is True


def test_manifest_publishes_no_guessed_path_for_a_launched_run(ctx):
  state = dict(hardware=dict(accelerator='v5p-32', layout='fsdp16-pdbs2'),
               runs={ctx.arms['cap']['run']: dict(status='PLACED', step=0, launched_at=1.0)})
  assert lc.checkpoint_manifest(ctx, state)['labels'][ctx.labels[0]]['checkpoint'] is None
