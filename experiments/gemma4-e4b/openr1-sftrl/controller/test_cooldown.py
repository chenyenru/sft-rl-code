"""Offline checks of the cooldown branch (no TPU, no Jobman, no Cloud Storage).

  python3 -I -m pytest -q controller/test_cooldown.py
"""
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import types

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cooldown as cd  # noqa: E402

cs, s60, ev, sweep = cd.cs, cd.s60, cd.ev, cd.sweep
EXP_DIR = HERE.parent
PREFIX = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl'
SOURCE = 'full-fp32w-const-lr3e-5'
NAME = 'full-fp32w-const-lr3e-5-cooldown202-f10'
DATA_COMMIT = '1b22ce843fa4582a394fdd0ce8efb89aaeb5ac3b'
RECIPE = json.loads((EXP_DIR / 'sft/recipe-cooldown.json').read_text())
BASE_RECIPE = json.loads((EXP_DIR / 'sft/recipe.json').read_text())
SWEEP_JSON = json.loads((EXP_DIR / 'sft/sweep.json').read_text())
SWEEP_NAMES = ('EXPERIMENT_ID', 'POOL_RUN', 'UNIT', 'RECIPE', 'RUN_DIR', 'STATE_PATH', 'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET',
               'RUNTIME', 'RUNS', 'eval_labels', 'EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE', 'POLL_EVERY', 'SWEEP',
               'LAYOUTS', 'ssh', 'describe', 'jobman', 'gcloud_json', 'pool_member', 'per_host', 'systemd_run')


def source_state(status='DONE', step=1212, **run_changes):
  run = dict(status=status, session=None, step=step, updates=1212, lr=3e-05, epochs=6, checkpoint_every=20, keep=2, output='sft-full',
             epoch_checkpoints=True, maxtext_overrides={'weight_dtype': 'float32', 'learning_rate_final_fraction': 1.0},
             save_steps='202,404,606,808,1010,1212', mpu=2,
             pin=dict(accelerator='v5p-64', layout='fsdp32-pdbs2', hosts=8, at=1.0))
  run.update(run_changes)
  return dict(commit=cd.PIN, data_commit=DATA_COMMIT, runs={SOURCE: run},
              prepare=dict(status='READY', stats={'sft': {'rows': 25909},
                                                  'sha256': {'sft_train_jsonl': RECIPE['train_jsonl_sha256']}}))


@pytest.fixture
def iso(monkeypatch, tmp_path):
  """Module globals of supervisor / supervise_60k / eval_60k / cooldown restored after each test, canonical at the start;
  every remote call fails unless a test stubs it."""
  for name in SWEEP_NAMES:
    monkeypatch.setattr(sweep, name, getattr(sweep, name))
  monkeypatch.setattr(sweep, 'EVAL_ACCELERATORS', getattr(sweep, 'EVAL_ACCELERATORS', None), raising=False)
  for name in ('RECIPE_PATH', 'RECIPE', 'NAME', 'ZONE', 'TARGET_NAME', 'TARGET_RESOURCE', 'TARGET_OWNER'):
    monkeypatch.setattr(s60, name, getattr(s60, name))
  for name in ('EXP', 'LABELS', 'RUN_DIR', 'TRAIN_STATE', 'TRAIN_RUN', 'ACCELERATORS', 'ZONE'):
    monkeypatch.setattr(ev, name, getattr(ev, name))
  monkeypatch.setattr(sweep, 'SWEEP', json.loads((EXP_DIR / 'sft/sweep.json').read_text()))
  monkeypatch.setattr(sweep, 'LAYOUTS', sweep.SWEEP['layouts'])
  monkeypatch.setattr(cd, 'RUN_DIR', tmp_path / 'run')

  def unexpected(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args} {kwargs}')
  for name in ('ssh', 'describe', 'jobman', 'gcloud_json'):
    monkeypatch.setattr(sweep, name, unexpected)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)
  monkeypatch.setattr(sweep, 'per_host', lambda p, fn: [fn(w) for w in range(p['hosts'])])
  ctx = cd.load_context()
  ctx.source_state = tmp_path / 'source-state.json'
  ctx.source_state.write_text(json.dumps(source_state()))
  return types.SimpleNamespace(ctx=ctx, tmp=tmp_path, mp=monkeypatch)


def trainer(iso):
  cd.configure_train(iso.ctx)
  return cd.Trainer(iso.ctx)


def evaluator(iso):
  cd.configure_eval(iso.ctx)
  return cd.Evaluator(iso.ctx)


def done_state(ctx, **changes):
  run = dict(status='DONE', step=1414, updates=1414, mpu=2, output='sft-full')
  run.update(changes)
  return {'runs': {ctx.name: run}}


# ------------------------------------------------------------------------------------------------ schedule
def test_schedule_endpoints_monotone_cosine():
  p = cs.plan(RECIPE)
  assert (p['start_update'], p['total_updates'], p['decay_start'], p['decay_updates']) == (1212, 1414, 1212, 202)
  assert (p['peak'], p['final'], p['warmup'], p['epochs']) == (3e-5, pytest.approx(3e-6, rel=1e-12), 36, 7)
  lr = [cs.lr_value(c, p) for c in range(1212, 1414)]
  assert lr[0] == 3e-5 and lr[-1] == pytest.approx(3e-6, rel=1e-12)        # first branch update at the peak, last at 3e-6
  assert all(a > b for a, b in zip(lr, lr[1:]))                             # strictly decreasing
  for k, value in enumerate(lr):                                            # cosine in the update index
    assert value == pytest.approx(3e-6 + (3e-5 - 3e-6) * 0.5 * (1 + math.cos(math.pi * k / 201)), rel=1e-12)
  assert lr[100] > (3e-5 + 3e-6) / 2 > lr[101]                              # half way at the middle of the decay
  assert cs.lr_value(1414, p) == cs.lr_value(5000, p) == pytest.approx(3e-6)
  counts = np.arange(0, 1600)
  as_array = cs.lr_array(counts, p, np, dtype=np.float64)
  assert np.allclose(as_array, [cs.lr_value(c, p) for c in counts], rtol=1e-12, atol=0)
  f32 = cs.lr_array(counts.astype(np.int32), p, np)                         # what jit sees: int32 count, float32 result
  assert f32.dtype == np.float32 and np.allclose(f32, as_array, rtol=1e-6, atol=0)


def maxtext_schedule(count, lr, final_fraction, warmup_fraction, schedule_steps, steps):
  """maxtext_utils.create_learning_rate_schedule (cosine type) at the pinned MaxText, transcribed for one count."""
  warmup = int(schedule_steps * warmup_fraction)
  final = lr * final_fraction
  if count < warmup:
    return lr * count / warmup
  if count < schedule_steps:
    n = schedule_steps - warmup
    pct = (count - warmup) / (n - 1) if n > 1 else 1.0
    a = 0.5 * (math.cos(math.pi * pct) + 1)
    return lr * a + final * (1 - a)
  return 0.0 if steps > schedule_steps else final


def test_schedule_reproduces_the_source_run_below_the_restored_update():
  p = cs.plan(RECIPE)
  for c in range(0, 1212):   # the source run's MaxText config: learning_rate_schedule_steps 1212, steps 2424, final 1.0
    assert cs.lr_value(c, p) == pytest.approx(maxtext_schedule(c, 3e-5, 1.0, 0.03, 1212, 2424), rel=1e-12, abs=0)
  # MaxText's own cosine piece over the branch's updates gives the same decay (its make_cos_schedule from 3e-5 to 3e-6)
  for k in range(202):
    a = 0.5 * (math.cos(math.pi * k / 201) + 1)
    assert cs.lr_value(1212 + k, p) == pytest.approx(3e-5 * a + 3e-6 * (1 - a), rel=1e-12)


def test_decay_length_and_final_fraction_are_parameters_in_one_place():
  r = json.loads(json.dumps(RECIPE))
  r['cooldown'].update(decay_updates=101, final_fraction=0.2)
  p = cs.plan(r)
  assert (p['decay_start'], p['final'], p['total_updates']) == (1313, pytest.approx(6e-6), 1414)
  assert cs.lr_value(1312, p) == 3e-5 and cs.lr_value(1313, p) == 3e-5 and cs.lr_value(1413, p) == pytest.approx(6e-6)
  assert cs.run_name(SOURCE, p) == 'full-fp32w-const-lr3e-5-cooldown101-f20'
  assert cs.run_name(SOURCE, cs.plan(RECIPE)) == NAME
  names = {}
  for frac in (0.025, 0.1005, 0.105, 0.0001, 0.0, 1.0, 0.1, 0.25):
    r['cooldown'].update(decay_updates=202, final_fraction=frac)
    names[frac] = cs.run_name(SOURCE, cs.plan(r)).rsplit('-f', 1)[1]
  assert names == {0.025: '2p5', 0.1005: '10p05', 0.105: '10p5', 0.0001: '0p01', 0.0: '0', 1.0: '100', 0.1: '10', 0.25: '25'}
  assert all('.' not in v for v in names.values())
  for change in (dict(decay_updates=0), dict(decay_updates=203), dict(final_fraction=1.5), dict(start_update=1200),
                 dict(extra_epochs=0), dict(decay_updates=202.0), dict(final_fraction=True),
                 dict(final_fraction=0.1000001),    # would share a run name with 0.1 (Codex review 2)
                 dict(final_fraction=9e-11)):       # would share a run name with 0 (Codex review 3)
    bad = json.loads(json.dumps(RECIPE))
    bad['cooldown'].update(change)
    with pytest.raises(ValueError):
      cs.plan(bad)


# ------------------------------------------------------------------------------------------------ recipe and launch
def test_recipe_is_the_source_recipe_except_the_cooldown_fields():
  allowed = {'experiment', 'status', 'train_jsonl', 'train_jsonl_sha256', 'training_rows', 'epochs', 'max_epochs',
             'optimizer_updates', 'lr_schedule', 'checkpoints', 'open', 'cooldown'}
  changed = {k for k in set(RECIPE) | set(BASE_RECIPE) if RECIPE.get(k) != BASE_RECIPE.get(k)}
  assert changed <= allowed, changed - allowed
  assert RECIPE['maxtext_args'] == BASE_RECIPE['maxtext_args']
  for key in ('global_batch_size', 'learning_rate', 'adam', 'gradient_clipping_threshold', 'precision', 'max_length', 'packing'):
    assert RECIPE[key] == BASE_RECIPE[key]
  pinned = json.loads(subprocess.check_output(['git', 'show', f'{cd.PIN}:{cd.REL}/sft/recipe.json'], cwd=sweep.REPO))
  assert pinned == BASE_RECIPE   # the hosts' clone (c2eeacf) trained the source run with this recipe
  p = cs.plan(RECIPE)
  assert (RECIPE['epochs'], RECIPE['max_epochs'], RECIPE['optimizer_updates']) == (p['epochs'], p['epochs'], p['total_updates'])


def fake_ssh_factory(calls):
  def ssh(p, command, worker, timeout=300, check=True, agent=False):
    calls.append((worker, command))
    if 'git clone' in command or '.cloned' in command:
      out = 'CLONED abc'
    elif 'systemd-run' in command:
      out = command.split('--unit=', 1)[1].split()[0]
    elif 'list-units' in command:
      out = 'STOPPED'
    elif 'echo STAGED' in command:
      out = 'STAGED'
    else:
      out = ''
    return subprocess.CompletedProcess([], 0, stdout=out + '\n', stderr='')
  return ssh


def launch_of(calls, worker=0):
  """(maxtext args as a dict + positional config, environment) of a worker's training unit."""
  command = next(c for w, c in calls if w == worker and 'systemd-run' in c and 'run_sft.py' in c)
  tokens = shlex.split(command.split('sudo -n systemd-run', 1)[1])
  env = dict(t[len('--setenv='):].split('=', 1) for t in tokens if t.startswith('--setenv='))
  i = next(i for i, t in enumerate(tokens) if t.endswith('/run_sft.py'))
  rest = tokens[i + 1:tokens.index('&&')]
  config, args = rest[0], [a.split('=', 1) for a in rest[1:]]
  assert len({k for k, _ in args}) == len(args), 'a MaxText key is passed twice'
  return config, dict(args), env


def placement(hosts=8, acc='v5p-64'):
  return dict(session='sess', resource_id='rid', tpu_name='tpu', zone='us-east5-a', node_id='n1', accelerator=acc, hosts=hosts,
              claim=dict(run_id='run-id', claim_token='tok'), phase='READY', phase_at=0, run=None, polled_at=0, attempt=None)


def test_launch_equals_the_source_run_except_the_run_length(iso):
  calls = []
  iso.mp.setattr(sweep, 'ssh', fake_ssh_factory(calls))
  iso.mp.setattr(sweep, 'jobman', lambda op, **kw: {})
  # the source run as the 26K sweep supervisor launches it (supervisor.py with sft/recipe.json and sweep.json)
  iso.mp.setattr(sweep, 'RECIPE', BASE_RECIPE)
  iso.mp.setattr(sweep, 'RUNS', sweep.run_specs())
  iso.mp.setattr(sweep, 'RUNTIME', f'{sweep.HOST_BASE}/runtime')
  iso.mp.setattr(sweep, 'STATE_PATH', iso.tmp / 'sweep-state.json')
  src = sweep.Supervisor.__new__(sweep.Supervisor)
  src.agent = object()
  src.state = source_state(status='PENDING', step=1000)
  src.state.update(placements={}, node_failures={}, layout_index={}, pool_skip={})
  src.state['runs'][SOURCE].update(sweep.RUNS[SOURCE], pin=dict(accelerator='v5p-64', layout='fsdp32-pdbs2', hosts=8))
  p = placement()
  src.state['placements']['sess'] = p
  src.start_train(p, SOURCE)
  config_src, args_src, env_src = launch_of(calls)
  # the branch
  calls.clear()
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  q = placement()
  t.state['placements']['sess'] = q
  t.start_train(q, NAME)
  config_cd, args_cd, env_cd = launch_of(calls)
  assert config_src.split('/third_party/', 1)[1] == config_cd.split('/third_party/', 1)[1]
  length = {'num_epoch': ('6', '7'), 'steps': ('2424', '2828'), 'learning_rate_schedule_steps': ('1212', '1414'),
            'run_name': (SOURCE, NAME)}
  paths = {'hf_train_files', 'chat_template_path', 'tokenizer_path'}   # host paths of the same files (own clone, runtime, copy)
  differ = {k for k in set(args_src) | set(args_cd) if args_src.get(k) != args_cd.get(k)}
  assert differ == set(length) | paths, differ
  for k, (a, b) in length.items():
    assert (args_src[k], args_cd[k]) == (a, b)
  for k in paths:
    assert Path(args_src[k]).name == Path(args_cd[k]).name
  assert args_cd['learning_rate_final_fraction'] == '1.0' and args_cd['weight_dtype'] == 'float32'
  assert args_cd['base_output_directory'] == f'{PREFIX}/sft-full' and args_cd['checkpoint_period'] == '40'
  assert args_cd['per_device_batch_size'] == '2.0' and args_cd['ici_fsdp_parallelism'] == '32'
  env_differ = {k for k in set(env_src) | set(env_cd) if env_src.get(k) != env_cd.get(k)}
  assert env_differ == {'SFT_EPOCHS', 'SFT_SAVE_STEPS', 'SFT_RUN_NAME', 'SFT_DATA', 'SFT_RUN_DIR', 'WANDB_DIR', 'PYTHONPATH'}, env_differ
  assert (env_cd['SFT_EPOCHS'], env_cd['SFT_SAVE_STEPS']) == ('7', '1414')   # the final update is saved and kept by policy
  assert env_cd['SFT_MAXTEXT_OVERRIDES'] == env_src['SFT_MAXTEXT_OVERRIDES']
  assert env_cd['PYTHONPATH'] == f'{t.remote_sft()}/worker'                 # the staged cooldown worker
  run = t.state['runs'][NAME]
  assert (run['updates'], run['mpu'], q['attempt']['start_step'], q['attempt']['layout']) == (1414, 2, 1212, 'fsdp32-pdbs2')
  assert 'launching' not in q and run['save_steps'] == '1414'   # a recorded launch clears the marker
  stray = [c for _, c in calls if 'systemctl stop' in c]
  assert len(stray) == 8 and all(f'e4bcool-{NAME}-' in c and 'list-units' in c for c in stray)
  # the clone is made present, then the cooldown files are re-staged onto it, then the units start (Codex review 3)
  order = [('clone' if ('git clone' in c or '.cloned' in c) else 'stage' if ('base64 -d' in c or 'echo STAGED' in c)
            else 'launch' if ('systemd-run' in c and 'run_sft.py' in c) else 'other') for _, c in calls]
  assert order.index('clone') < order.index('stage') and max(i for i, x in enumerate(order) if x == 'stage') < order.index('launch')
  assert sum(x == 'stage' for x in order) == 8 * 6   # 5 files + the data check on each of 8 hosts
  rm = [i for i, (_, c) in enumerate(calls) if c.endswith(f'run/{NAME}/cancelled') and 'rm -f' in c]
  stop = [i for i, (_, c) in enumerate(calls) if 'list-units' in c]
  assert len(rm) == 8 and max(stop) < min(rm) and max(rm) < order.index('launch')   # stop (touches it), clear, then launch


def test_start_train_refuses_before_the_restore_is_verified(iso):
  t = trainer(iso)
  with pytest.raises(RuntimeError, match='not restored'):
    t.start_train(placement(), NAME)


def test_start_state_and_checkpoint_steps(iso):
  ctx = iso.ctx
  assert (ctx.mpu, ctx.layout['name'], ctx.layout['processes'], ctx.restore_step) == (2, 'fsdp32-pdbs2', 8, 2424)  # update 1212
  assert ctx.restore_source == f'{PREFIX}/sft-full/{SOURCE}/checkpoints/2424'
  assert ctx.dest_root == f'{PREFIX}/sft-full/{NAME}'
  assert cd.checkpoint_uri(ctx, 1414, ctx.mpu) == f'{PREFIX}/sft-full/{NAME}/checkpoints/2828/model_params'
  spec = ctx.run_spec()
  assert spec['pin'] == dict(accelerator='v5p-64', layout='fsdp32-pdbs2', hosts=8, preset="the source run's pin")
  assert (spec['checkpoint_every'], spec['keep'], spec['output'], spec['epochs']) == (20, 2, 'sft-full', 7)


# ------------------------------------------------------------------------------------------------ data order
def microbatches(rows, epochs, hosts, per_host):
  """MaxText's HF SFT pipeline at the pin, shuffling off: IterableDataset.repeat(num_epoch) of the file order;
  split_dataset_by_node on the 1-shard stream gives host h every hosts-th row from h; grain Batch(per_host, drop_remainder)
  per host; microbatch m = every host's m-th batch. Entries are positions in the repeated stream (file row = pos % rows)."""
  stream = list(range(epochs * rows))
  per = [stream[h::hosts] for h in range(hosts)]
  n = min(len(x) // per_host for x in per)
  return [[r for h in range(hosts) for r in per[h][m * per_host:(m + 1) * per_host]] for m in range(n)]


def test_data_order_continues_the_source_run_into_a_seventh_pass(iso):
  ctx, lay = iso.ctx, iso.ctx.layout
  micro = int(lay['per_device_batch_size'] * lay['devices'])
  hosts, per_host = lay['processes'], micro // lay['processes']
  assert (micro, hosts, per_host, RECIPE['global_batch_size'] // micro) == (64, 8, 8, 2)
  rows, p = RECIPE['training_rows'], ctx.plan
  six, seven = microbatches(rows, p['source_epochs'], hosts, per_host), microbatches(rows, p['epochs'], hosts, per_host)
  start, stop = p['start_update'] * ctx.mpu, p['total_updates'] * ctx.mpu
  assert six[:start] == seven[:start]                          # num_epoch 6 -> 7 leaves the first 2424 microbatches as trained
  assert len(seven) >= stop                                    # the 7-pass stream has the 404 microbatches the branch needs
  branch = seven[start:stop]                                   # what run_sft.py's resume skip of 2424 microbatches leaves
  for m, mb in enumerate(seven[:stop]):                        # microbatch m = stream rows [64m, 64m + 64), any epoch count
    assert sorted(mb) == list(range(64 * m, 64 * m + 64))
  positions = sorted(r for mb in branch for r in mb)
  assert positions == list(range(start * 64, stop * 64)) and len(positions) == 202 * 128
  file_rows = [(pos // rows, pos % rows) for pos in positions]  # (pass, file row)
  assert file_rows[:318] == [(5, r) for r in range(rows - 318, rows)]   # the end of pass 6 the source run had not reached ...
  assert file_rows[318:] == [(6, r) for r in range(0, 25538)]           # ... then pass 7 in file order, up to row 25,537
  trained = {pos for mb in six[:start] for pos in mb}
  assert len(trained) == 155136 and max(trained) == 155135      # the source run stopped 318 rows short of its 6th pass end


def worker_functions(path):
  tree = ast.parse(Path(path).read_text())
  return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}


def test_worker_copy_keeps_the_data_skip_and_checkpoint_policy():
  base = worker_functions(EXP_DIR / 'sft/worker/run_sft.py')
  copy = worker_functions(cd.WORKER_DIR / 'run_sft.py')
  for name in ('keep_latest', 'file_sha256'):
    assert copy[name] == base[name], name
  assert set(base) <= set(copy)
  # resumed_load: the source run's skip and stop logic plus one added check (a None batch before STOP_STEPS fails the attempt)
  tree = ast.parse((cd.WORKER_DIR / 'run_sft.py').read_text())
  fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'resumed_load')
  added = [n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'batch is None']
  assert len(added) == 1 and isinstance(added[0].body[0], ast.Raise)
  fn.body.remove(added[0])
  assert ast.dump(fn) == base['resumed_load']
  text = (cd.WORKER_DIR / 'run_sft.py').read_text()
  assert 'enable_data_shuffling=False, num_epoch=EPOCHS' in text and "'enable_data_shuffling=false'" not in text
  assert 'enable_data_shuffling=false' in RECIPE['maxtext_args'] and 'packing=false' in RECIPE['maxtext_args']


# ------------------------------------------------------------------------------------------------ placement
def test_probe_refuses_other_types_and_zones_before_any_remote_call(iso, monkeypatch):
  t = trainer(iso)
  for acc in ('v5p-32', 'v5p-128', 'v6e-64', 'v5p-16'):
    assert t.probe_slot('rid', acc, {}, set()).startswith('refused')
  monkeypatch.setattr(sweep.Supervisor, 'probe_slot', lambda self, rid, acc, central, allowed: (dict(zone='us-east5-b', tpu_name='x'), 'n'))
  assert 'outside us-east5-a' in t.probe_slot('rid', 'v5p-64', {}, set())
  seen = []
  monkeypatch.setattr(sweep.Supervisor, 'probe_slot',
                      lambda self, rid, acc, central, allowed: seen.append(allowed) or (dict(zone='us-east5-a', tpu_name='x'), 'n'))
  assert t.probe_slot('rid', 'v5p-64', {}, {'someone-else'})[1] == 'n' and seen == [{cd.EXP}]


def test_claim_refuses_other_types_zones_and_a_closed_gate(iso, monkeypatch):
  t = trainer(iso)
  got = []
  monkeypatch.setattr(sweep.Supervisor, 'claim', lambda self, rid, ident, node, acc, pool_exps: got.append((rid, acc, pool_exps)))
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: {} if op in ('central_reservations', 'lifecycles') else pytest.fail(op))
  with pytest.raises(ValueError):
    t.claim('r', dict(zone='us-east5-a', tpu_name='x'), 'n', 'v5p-32', [])
  with pytest.raises(ValueError):
    t.claim('r', dict(zone='us-east5-b', tpu_name='x'), 'n', 'v5p-64', [])
  iso.ctx.source_state.write_text(json.dumps(source_state(status='PLACED', step=1100)))
  with pytest.raises(ValueError, match='waiting'):
    t.claim('r', dict(zone='us-east5-a', tpu_name='x'), 'n', 'v5p-64', ['pool-exp'])
  iso.ctx.source_state.write_text(json.dumps(source_state()))
  t.claim('r', dict(zone='us-east5-a', tpu_name='x'), 'n', 'v5p-64', ['pool-exp'])
  assert got == [('r', 'v5p-64', [])]   # never with another experiment's pool ownership


def test_capacity_takes_only_unowned_or_own_v5p64(iso, monkeypatch):
  t = trainer(iso)
  sweep_exp = SWEEP_JSON['experiment']
  slices = [('sweep64', 'v5p-64', sweep_exp), ('free64', 'v5p-64', None), ('own64', 'v5p-64', cd.EXP),
            ('paused64', 'v5p-64', 'paused-exp'), ('free32', 'v5p-32', None)]
  rows = [dict(resource_id=rid, region='us-east5', accelerator=acc, assigned_experiment_id=owner, reservation=None)
          for rid, acc, owner in slices]
  nodes = [dict(name=f'projects/p/locations/us-east5-a/nodes/tpu-{rid}', state='READY', health='HEALTHY', acceleratorType=acc,
                networkEndpoints=[{}] * sweep.LAYOUTS[acc][0]['processes']) for rid, acc, _ in slices]
  answers = dict(active_claims=[], central_reservations={}, lifecycles={sweep_exp: 'ACTIVE', 'paused-exp': 'PAUSED'},
                 identities={rid: dict(tpu_name=f'tpu-{rid}') for rid, _, _ in slices})
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: answers[op])
  monkeypatch.setattr(sweep, 'gcloud_json', lambda args, timeout=90: (0, nodes))
  monkeypatch.setattr(t, 'board', lambda: rows)
  probed = []

  def probe(rid, acc, central, allowed):
    probed.append(rid)
    return 'not launchable in this test'
  monkeypatch.setattr(t, 'probe_slot', probe)
  monkeypatch.setattr(t, 'claim', lambda *a: pytest.fail('claimed'))
  t.capacity()
  assert sorted(probed) == ['free64', 'own64', 'paused64']   # the sweep's ACTIVE-owned slot and every other type are left alone
  assert 'sweep64' not in t.verdicts and 'free32' not in t.verdicts


def test_capacity_waits_for_the_source_run_without_reading_the_board(iso, monkeypatch):
  t = trainer(iso)
  iso.ctx.source_state.write_text(json.dumps(source_state(status='PLACED', step=994)))
  monkeypatch.setattr(t, 'board', lambda: pytest.fail('board read while waiting'))
  t.capacity(dry=True)
  assert t.pool_note.startswith('waiting for full-fp32w-const-lr3e-5 DONE at update 1212') and 'PLACED at 994' in t.pool_note
  t.write_status('ACTIVE')
  assert json.loads(sweep.STATUS_PATH.read_text())['phase'] == 'WAITING_FOR_SOURCE'


@pytest.mark.parametrize('change, expect', [
    (dict(), 'open'),
    (dict(status='PLACED', step=1211), 'waiting'),
    (dict(status='PENDING', step=1212), 'waiting'),
    (dict(pin=dict(accelerator='v5p-64', layout='fsdp32-pdbs1', hosts=8)), 'REFUSED'),
    (dict(pin=dict(accelerator='v6e-32', layout='fsdp32-pdbs2', hosts=8)), 'REFUSED'),
    (dict(maxtext_overrides={'weight_dtype': 'float32'}), 'REFUSED'),
    (dict(save_steps='202,404,606,808,1010'), 'REFUSED'),
    (dict(mpu=4), 'REFUSED'),
    (dict(updates=1414), 'REFUSED'),
    (dict(lr=6e-5), 'REFUSED'),
])
def test_source_gate(iso, change, expect):
  ok, note = cd.source_gate(iso.ctx, source_state(**change))
  assert ok == (expect == 'open') and (expect == 'open' or note.startswith(expect)), note


def test_source_gate_checks_commit_data_and_missing_state(iso):
  bad = source_state()
  bad['commit'] = 'f' * 40
  assert cd.source_gate(iso.ctx, bad)[1].startswith('REFUSED')
  bad = source_state()
  bad['data_commit'] = 'a' * 40
  assert cd.source_gate(iso.ctx, bad)[1].startswith('REFUSED')
  assert cd.data_uri(source_state()) == RECIPE['train_jsonl']
  iso.ctx.source_state.unlink()
  assert cd.source_gate(iso.ctx) == (False, 'waiting: source state unreadable (FileNotFoundError)')


def test_real_source_state_matches_the_branch_assumptions():
  path = EXP_DIR / 'runs/gemma4-e4b-openr1-sftrl-20261112/supervisor-state.json'
  if not path.exists():
    pytest.skip('no 26K sweep state on this machine')
  ctx = cd.load_context()
  ok, note = cd.source_gate(ctx)
  assert not note.startswith('REFUSED') and 'unreadable' not in note, note


# ------------------------------------------------------------------------------------------------ restore on the host
def test_restore_step_starts_watches_retries_and_holds(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  t.state['placements']['sess'] = p
  answers, sent = {}, []

  def ssh(pl, command, worker, timeout=300, check=True, agent=False):
    sent.append(command)
    assert worker == 0
    if '--check' in command:
      out = answers['check']
    elif 'ActiveState' in command:
      out = answers['probe']
    elif 'systemd-run' in command:
      out = command.split('--unit=', 1)[1].split()[0]
    else:
      out = ''
    return subprocess.CompletedProcess([], 0, stdout=out + '\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  answers['check'] = 'RESTORE_MISSING'
  assert t.restore_step(p) is False
  start = sent[-1]
  assert '--unit=e4bcool-restore' in start and f'{t.remote_sft()}/worker/restore_checkpoint.py' in start
  assert f'--cancel {sweep.HOST_BASE}/cooldown-restore/cancelled' in start and 'rm -f' in sent[-2] and 'cancelled' in sent[-2]
  assert iso.ctx.restore_source in start and f'{iso.ctx.dest_root} 2424' in start
  assert '$' not in start.split('systemd-run', 1)[1].split('&&')[0].replace('$(', '')   # nothing systemd-run would expand
  first = t.state['restore']['attempt']
  assert t.state['restore']['status'] == 'RUNNING'
  answers['probe'] = 'ACTIVE'
  assert t.restore_step(p) is False and t.state['restore']['attempt'] == first
  answers['probe'] = 'STOPPED RESTORE_FAILED listing gs://x: rc=1'
  assert t.restore_step(p) is False
  assert t.state['restore']['failures'] == 1 and t.state['restore']['attempt'] != first   # restarted
  answers['check'] = 'RESTORE_READY'
  assert t.restore_step(p) is True and t.state['restore']['status'] == 'READY'
  saved = json.loads(sweep.STATE_PATH.read_text())
  assert saved['restore']['status'] == 'READY'


def test_restore_fatal_holds_the_run_and_releases(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a1', log='/x.log')
  outs = {'check': 'RESTORE_MISSING', 'probe': 'STOPPED RESTORE_FATAL source gs://... lacks [\'optimizer_state/\']'}
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=(outs['check'] if '--check' in c else outs['probe'] if 'ActiveState' in c else '') + '\n', stderr=''))
  assert t.restore_step(p) is False
  assert t.state['runs'][NAME]['status'] == 'HELD' and 'optimizer_state' in t.state['runs'][NAME]['held']['why']
  assert p['phase'] == 'RELEASING' and t.state['restore']['status'] == 'FATAL'
  assert not t.wants_slot() and not t.pending_runs()
  t.write_status('ACTIVE')
  assert json.loads(sweep.STATUS_PATH.read_text())['phase'] == 'HELD'


def test_worker_fatal_holds_instead_of_retrying(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'u{w}' for w in range(8)], layout='fsdp32-pdbs2', start_step=1212,
                                                 started_at=0, progress_at=0))
  t.state['placements']['sess'] = p
  t.state['node_failures']['n1'] = dict(count=0, history=[])
  t.state['runs'][NAME].update(status='PLACED', step=1212, updates=1414, mpu=2)
  t._outs = [dict(active=False, tail='Traceback ...\nRuntimeError: SFT_COOLDOWN_FATAL restored update 0 < 1212: never the base model\n')]
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=('STOPPED' if 'list-units' in c else '') + '\n', stderr=''))
  t.fail_attempt(p, 'worker 0 exited 1: ...')
  assert t.state['runs'][NAME]['status'] == 'HELD' and 'restored update 0' in t.state['runs'][NAME]['held']['why']
  assert p['phase'] == 'RELEASING'
  # an ordinary failure is retried as before
  t2_state = t.state['runs'][NAME]
  t2_state.update(status='PLACED')
  q = placement()
  q.update(session='s2', phase='TRAIN', run=NAME, attempt=dict(id='b', units=['u'] * 8, layout='fsdp32-pdbs2', start_step=1212,
                                                               started_at=0, progress_at=0))
  t.state['placements']['s2'] = q
  t._outs = [dict(active=False, tail='preempted')]
  t.fail_attempt(q, 'worker 3 exited 137')
  assert t.state['runs'][NAME]['status'] == 'PENDING' and q['phase'] == 'READY'


def test_stage_copies_files_and_data_then_restores(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  staged, data = [], []
  monkeypatch.setattr(t, 'stage_file', lambda pl, w, contents, dest: staged.append((w, contents, dest)))
  monkeypatch.setattr(t, 'restore_step', lambda pl: 'restore called')

  def ssh(pl, command, worker, **kw):
    data.append((worker, command))
    return subprocess.CompletedProcess([], 0, stdout='STAGED\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  assert t.stage(p) == 'restore called'
  remote = f'{sweep.HOST_BASE}/src/{cd.PIN[:12]}-{NAME}/{cd.REL}/sft'
  sources = {f'{remote}/recipe.json': iso.ctx.recipe_bytes,
             f'{remote}/worker/run_sft.py': (cd.WORKER_DIR / 'run_sft.py').read_bytes(),
             f'{remote}/worker/cooldown_schedule.py': (cd.WORKER_DIR / 'cooldown_schedule.py').read_bytes(),
             f'{remote}/worker/batch_checks.py': (EXP_DIR / 'sft/worker/batch_checks.py').read_bytes(),
             f'{remote}/worker/restore_checkpoint.py': cd.RESTORE_SCRIPT.read_bytes()}
  assert {dest: contents for w, contents, dest in staged if w == 0} == sources
  assert {w for w, _, _ in staged} == set(range(8)) and len(data) == 8
  assert all(RECIPE['train_jsonl'] in c and RECIPE['train_jsonl_sha256'] in c for _, c in data)
  assert p['staged']
  staged.clear()
  t.stage(p)
  assert not staged   # once per placement
  iso.ctx.source_state.write_text(json.dumps(source_state(status='PLACED', step=1213)))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  assert t.stage(p) is False and p['phase'] == 'RELEASING'   # never restores before the source is DONE


# ------------------------------------------------------------------------------------------------ eval and manifest
def test_protocol_comes_from_the_pin(iso):
  e = evaluator(iso)
  raw = subprocess.check_output(['git', 'show', f'{cd.PIN}:{cd.REL}/eval/protocol.json'], cwd=sweep.REPO)
  assert sweep.EVAL_SHA == cd.PROTOCOL_SHA == hashlib.sha256(raw).hexdigest()
  assert sweep.EVAL_PROTOCOL == json.loads(raw) and sweep.EVAL_PROTOCOL['schema'] == 'e4b-openr1-math-benchmarks-v1'
  assert {b: v['n'] for b, v in sweep.EVAL_PROTOCOL['benchmarks'].items()} == {'aime26': 16, 'math500': 4, 'gsm8k_platinum': 1}
  assert sweep.EVAL_KEY == hashlib.sha256(json.dumps(sweep.EVAL_PROTOCOL['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  assert e.eval_out(NAME) == f'{PREFIX}/eval/062355133fcc/{NAME}'   # next to the source run's epoch evals
  assert e.usable() == ['v5p-32', 'v5p-16'] and e.state['commit'] == cd.PIN
  assert sweep.STATE_PATH.name == 'eval-state.json' and sweep.UNIT == 'e4bcooleval'
  assert e.src().endswith(f'-{cd.EXP}-eval')


def test_eval_label_maps_to_the_final_checkpoint_once_done(iso):
  e = evaluator(iso)
  assert e.eval_checkpoint(NAME) is None   # no training state yet
  path = cd.RUN_DIR / 'supervisor-state.json'
  for state in (done_state(iso.ctx, status='PLACED'), done_state(iso.ctx, step=1413), done_state(iso.ctx, updates=1212),
                done_state(iso.ctx, mpu=None)):
    path.write_text(json.dumps(state))
    assert e.eval_checkpoint(NAME) is None, state
  path.write_text(json.dumps(done_state(iso.ctx)))
  assert e.eval_checkpoint(NAME) == (f'{PREFIX}/sft-full/{NAME}/checkpoints/2828/model_params', False)
  assert e.eval_checkpoint('full-fp32w-const-lr3e-5-ep6') is None
  assert e.eval_todo() == [NAME]


def test_checkpoint_manifest_follows_the_eval_rule(iso):
  t = trainer(iso)
  t.save()
  path = cd.RUN_DIR / 'checkpoints.json'
  m = json.loads(path.read_text())
  assert set(m) == {'experiment', 'updated_at', 'labels'} and m['experiment'] == cd.EXP == 'gemma4-e4b-sft26k-cooldown'
  assert m['labels'] == {NAME: dict(run=NAME, update=1414, checkpoint=f'{PREFIX}/sft-full/{NAME}/checkpoints/2828/model_params',
                                    saved=False)}
  t.state['runs'][NAME].update(status='PLACED', step=1414, updates=1414, mpu=2)
  t.save()
  assert json.loads(path.read_text())['labels'][NAME]['saved'] is False
  t.state['runs'][NAME].update(status='DONE')
  t.save()
  assert json.loads(path.read_text())['labels'][NAME]['saved'] is True
  assert not list(cd.RUN_DIR.glob('.*.tmp'))   # written by tmp + rename
  e = evaluator(iso)
  for state in (done_state(iso.ctx, status='PLACED'), done_state(iso.ctx)):
    (cd.RUN_DIR / 'supervisor-state.json').write_text(json.dumps(state))
    e.save()
    assert json.loads(path.read_text())['labels'][NAME]['saved'] == (e.eval_checkpoint(NAME) is not None)


def test_state_with_other_cooldown_settings_is_refused(iso):
  t = trainer(iso)
  t.save()
  r = json.loads(json.dumps(RECIPE))
  r['cooldown']['final_fraction'] = 0.2
  other = cd.Context(r)
  other.source_state = iso.ctx.source_state
  cd.configure_train(other)
  with pytest.raises(ValueError, match='move'):
    cd.Trainer(other)


def test_unit_file():
  text = (HERE / 'gemma4-e4b-sft26k-cooldown.service').read_text()
  assert f'ExecStart=/usr/bin/python3 -u {HERE / "cooldown.py"} run' in text
  assert 'RestartPreventExitStatus=2' in text and f'runs/{cd.EXP}/supervisor.log' in text


# ------------------------------------------------------------------------------------------------ restore script (fake gcloud)
FAKE_GCLOUD = r'''#!/usr/bin/env python3
import json, os, shutil, sys
root, log = os.environ['FAKE_GCS'], os.environ['FAKE_GCLOUD_LOG']
args = sys.argv[1:]
with open(log, 'a') as f:
    f.write(json.dumps(args) + '\n')
def local(url):
    return os.path.join(root, url[len('gs://'):])
def walk(prefix):
    base = local(prefix)
    out = []
    for d, _, files in os.walk(base):
        for name in files:
            p = os.path.join(d, name)
            if name == '.folder-marker':   # a zero-byte placeholder object named like the folder: 'gs://.../dir/'
                out.append(('gs://' + os.path.relpath(d, root) + '/', os.path.getsize(p)))
            else:
                out.append(('gs://' + os.path.relpath(p, root), os.path.getsize(p)))
    return sorted(out)
if os.environ.get('FAKE_LS_ERROR') and args[:2] == ['storage', 'ls']:
    sys.stderr.write('ERROR: (gcloud.storage.ls) 503 backend error\n'); sys.exit(1)
if args[:3] == ['storage', 'ls', '--long']:
    objs = walk(args[3][:-3])
    if not objs:
        sys.stderr.write('ERROR: (gcloud.storage.ls) One or more URLs matched no objects.\n'); sys.exit(1)
    for url, size in objs:
        print(f'  {size}  2026-11-29T00:00:00Z  {url}')
    print(f'TOTAL: {len(objs)} objects, {sum(s for _, s in objs)} bytes')
elif args[:2] == ['storage', 'cat']:
    if not os.path.isfile(local(args[2])):
        sys.stderr.write('ERROR: (gcloud.storage.cat) One or more URLs matched no objects.\n'); sys.exit(1)
    sys.stdout.write(open(local(args[2])).read())
elif args[:2] == ['storage', 'ls']:
    if os.path.isfile(local(args[2])):
        print(args[2])
    else:
        sys.stderr.write('ERROR: (gcloud.storage.ls) One or more URLs matched no objects.\n'); sys.exit(1)
elif args[:3] == ['storage', 'rsync', '--recursive']:
    src, dst = args[3], args[4]
    skip = os.environ.get('FAKE_RSYNC_SKIP')   # a key rsync silently fails to copy
    for url, size in walk(src):
        if skip and url == src + '/' + skip:
            continue
        if url.endswith('/'):   # like gcloud storage rsync: zero-byte folder placeholders are not copied, others are
            if size:
                os.makedirs(local(dst + url[len(src):]), exist_ok=True)
                shutil.copyfile(os.path.join(local(url), '.folder-marker'), os.path.join(local(dst + url[len(src):]), '.folder-marker'))
            continue
        target = local(dst + url[len(src):])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(local(url), target)
elif args[:3] == ['storage', 'rm', '--recursive']:
    shutil.rmtree(local(args[3]), ignore_errors=True)
elif args[:2] == ['storage', 'cp']:
    target = local(args[3])
    if '--if-generation-match=0' in args and os.path.exists(target):
        sys.stderr.write('precondition failed\n'); sys.exit(1)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(args[2], target)
else:
    sys.stderr.write('unexpected ' + ' '.join(args)); sys.exit(2)
'''
SRC = f'{PREFIX}/sft-full/{SOURCE}/checkpoints/2424'
DEST = f'{PREFIX}/sft-full/{NAME}'


@pytest.fixture
def gcs(tmp_path, monkeypatch):
  bin_dir, root = tmp_path / 'bin', tmp_path / 'gcs'
  bin_dir.mkdir()
  (bin_dir / 'gcloud').write_text(FAKE_GCLOUD)
  (bin_dir / 'gcloud').chmod(0o755)
  monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
  monkeypatch.setenv('FAKE_GCS', str(root))
  monkeypatch.setenv('FAKE_GCLOUD_LOG', str(tmp_path / 'gcloud.log'))

  def put(url, data=b'x'):
    p = root / url[len('gs://'):]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)

  def run(*args):
    r = subprocess.run([sys.executable, '-I', str(cd.RESTORE_SCRIPT), *args], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout.strip().splitlines()[-1]

  def calls():
    log = tmp_path / 'gcloud.log'
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

  def full_source(commit_file=True, meta=b'{}', where=SRC):
    put(f'{where}/_CHECKPOINT_METADATA', meta)
    put(f'{where}/model_params/manifest.ocdbt', b'm' * 100)
    put(f'{where}/model_params/d/abc', b'p' * 1000)
    put(f'{where}/optimizer_state/d/def', b'o' * 2000)
    if commit_file:
      put(f'{where}/commit_success.txt', b'ok')
  return types.SimpleNamespace(put=put, run=run, calls=calls, root=root, full_source=full_source)


def test_restore_copies_verifies_and_is_create_once(gcs):
  gcs.full_source()
  assert gcs.run('--check', SRC, DEST, '2424') == (0, 'RESTORE_MISSING')
  assert gcs.run(SRC, DEST, '2424') == (0, 'RESTORE_READY copied files=5 bytes=3104')
  copied = gcs.root / DEST[5:] / 'checkpoints/2424'
  assert (copied / 'optimizer_state/d/def').read_bytes() == b'o' * 2000
  marker = json.loads((gcs.root / DEST[5:] / 'cooldown-restore.json').read_text())
  assert (marker['source'], marker['dest'], marker['step'], marker['files']) == (SRC, f'{DEST}/checkpoints/2424', 2424, 5)
  assert gcs.run('--check', SRC, DEST, '2424') == (0, 'RESTORE_READY')
  n = len(gcs.calls())
  assert gcs.run(SRC, DEST, '2424') == (0, 'RESTORE_READY already restored')
  assert all(c[1] in ('ls', 'cat') for c in gcs.calls()[n:])   # only reads: nothing copied again
  writes = [c for c in gcs.calls() if c[1] in ('rsync', 'cp')]
  assert len([c for c in writes if c[1] == 'rsync']) == 1
  assert writes and all(c[-1 if c[1] == 'rsync' else 3].startswith(DEST + '/') for c in writes)   # never under the source
  assert all('--delete' not in ' '.join(c) for c in gcs.calls())


MARKER_DIRS = ('', 'model_params/', 'model_params/array_metadatas/', 'optimizer_state/', 'optimizer_state/array_metadatas/')


def test_restore_ignores_zero_byte_folder_markers_that_rsync_skips(gcs):
  # 2026-11-30: the const-LR step 2424 lists 5 zero-byte folder objects ('' = the step dir itself) that rsync does not copy;
  # counting them failed all 3 restores (172 vs 177 objects)
  gcs.full_source()
  for d in MARKER_DIRS:
    gcs.put(f'{SRC}/{d}.folder-marker', b'')
  listed = subprocess.run(['gcloud', 'storage', 'ls', '--long', f'{SRC}/**'], capture_output=True, text=True).stdout
  assert all(f'  0  2026-11-29T00:00:00Z  {SRC}/{d}\n' in listed for d in MARKER_DIRS)
  assert gcs.run(SRC, DEST, '2424') == (0, 'RESTORE_READY copied files=5 bytes=3104')
  copied = gcs.root / DEST[5:] / 'checkpoints/2424'
  assert not list(copied.rglob('.folder-marker'))   # nothing was added to the copy to make it match
  assert (copied / 'optimizer_state/d/def').read_bytes() == b'o' * 2000
  assert gcs.run('--committed', f'{DEST}/checkpoints/2424') == (0, 'STEP_COMMITTED')


@pytest.mark.parametrize('lost, size', [('optimizer_state/d/def', 2000), ('model_params/empty', 0)])
def test_restore_still_fails_a_copy_that_lacks_a_real_object(gcs, monkeypatch, lost, size):
  # only zero-byte keys ending in '/' are markers: a checkpoint file, or a zero-byte file with an ordinary name, the copy
  # lacks still fails the check, with the markers around it ignored
  gcs.full_source()
  gcs.put(f'{SRC}/model_params/empty', b'')
  for d in MARKER_DIRS:
    gcs.put(f'{SRC}/{d}.folder-marker', b'')
  monkeypatch.setenv('FAKE_RSYNC_SKIP', lost)
  code, line = gcs.run(SRC, DEST, '2424')
  assert code == 4 and line.startswith('RESTORE_FAILED copy differs from the source (5 vs 6 objects') and f"[('{lost}', {size})]" in line
  assert not (gcs.root / DEST[5:] / 'cooldown-restore.json').exists()


def test_a_slash_named_object_with_data_is_compared_like_any_object(gcs, monkeypatch):
  gcs.full_source()
  gcs.put(f'{SRC}/optimizer_state/.folder-marker', b'not empty')   # rsync copies it, so the check must count it
  monkeypatch.setenv('FAKE_RSYNC_SKIP', 'optimizer_state/')
  code, line = gcs.run(SRC, DEST, '2424')
  assert code == 4 and line.endswith("(5 vs 6 objects; e.g. [('optimizer_state/', 9)])")
  assert not (gcs.root / DEST[5:] / 'cooldown-restore.json').exists()
  monkeypatch.delenv('FAKE_RSYNC_SKIP')
  assert gcs.run(SRC, DEST, '2424') == (0, 'RESTORE_READY copied files=6 bytes=3113')


def test_placeholder_only_destination_steps_neither_block_nor_need_clearing(gcs):
  gcs.full_source()
  gcs.put(f'{DEST}/checkpoints/.folder-marker', b'')
  gcs.put(f'{DEST}/checkpoints/2464/.folder-marker', b'')   # an empty other step: no objects, so not a step to protect
  gcs.put(f'{DEST}/checkpoints/2424/model_params/.folder-marker', b'')
  assert gcs.run(SRC, DEST, '2424') == (0, 'RESTORE_READY copied files=5 bytes=3104')
  assert not any(c[:2] == ['storage', 'rm'] for c in gcs.calls())   # nothing but placeholders: nothing to clear
  assert gcs.run('--committed', f'{DEST}/checkpoints/2464')[1].startswith('STEP_MISSING')


@pytest.mark.parametrize('optimizer', [('optimizer_state/.folder-marker', b''),          # an empty folder
                                       ('optimizer_state/.folder-marker', b'data')])     # one object named optimizer_state/
def test_an_item_directory_needs_an_object_strictly_beneath_it(gcs, optimizer):
  gcs.put(f'{SRC}/_CHECKPOINT_METADATA', b'{}')
  gcs.put(f'{SRC}/commit_success.txt', b'ok')
  gcs.put(f'{SRC}/model_params/d/abc', b'p')
  gcs.put(f'{SRC}/{optimizer[0]}', optimizer[1])
  code, line = gcs.run(SRC, DEST, '2424')
  assert code == 3 and line.startswith('RESTORE_FATAL') and 'optimizer_state/' in line
  assert not any(c[1] in ('rsync', 'cp') for c in gcs.calls())
  assert gcs.run('--committed', SRC)[1].startswith('STEP_MISSING') and 'optimizer_state/' in gcs.run('--committed', SRC)[1]


def test_restore_refuses_a_source_without_optimizer_state(gcs):
  gcs.put(f'{SRC}/_CHECKPOINT_METADATA', b'{}')
  gcs.put(f'{SRC}/model_params/d/abc', b'p')
  code, line = gcs.run(SRC, DEST, '2424')
  assert code == 3 and line.startswith('RESTORE_FATAL') and 'optimizer_state/' in line
  assert not any(c[1] in ('rsync', 'cp') for c in gcs.calls())


def test_restore_refuses_a_branch_dir_with_other_steps_and_resumes_a_partial_copy(gcs):
  gcs.full_source()
  gcs.put(f'{DEST}/checkpoints/2424/model_params/d/abc', b'X' * 1000)   # a partial copy: same size, wrong bytes
  assert gcs.run(SRC, DEST, '2424')[1].startswith('RESTORE_READY copied')
  assert (gcs.root / DEST[5:] / 'checkpoints/2424/model_params/d/abc').read_bytes() == b'p' * 1000   # cleared, then copied
  assert ['storage', 'rm', '--recursive', f'{DEST}/checkpoints/2424'] in gcs.calls()
  other = f'{PREFIX}/sft-full/{NAME}-b'
  gcs.put(f'{other}/checkpoints/2464/_CHECKPOINT_METADATA', b'{}')
  code, line = gcs.run(SRC, other, '2424')
  assert code == 3 and line.startswith('RESTORE_FATAL') and '2464' in line


def test_restore_never_reads_a_failed_listing_as_empty(gcs, monkeypatch):
  gcs.full_source()
  monkeypatch.setenv('FAKE_LS_ERROR', '1')
  code, line = gcs.run(SRC, DEST, '2424')
  assert code == 4 and line.startswith('RESTORE_FAILED')
  assert gcs.run('--check', SRC, DEST, '2424')[1].startswith('RESTORE_FAILED')
  assert not any(c[1] in ('rsync', 'cp') for c in gcs.calls())


@pytest.mark.parametrize('src, dest, step', [
    (SRC, f'{PREFIX}/sft-full/{SOURCE}', '2424'),                      # into the source run itself
    (SRC, f'{PREFIX}/sft-full/{SOURCE}/inner', '2424'),                # inside the source run
    (SRC, f'gs://rebecca_central1/x/{NAME}', '2424'),                  # another bucket (region)
    (SRC, DEST, '2828'),                                               # step does not name the source directory
    (f'{PREFIX}/sft-full/{SOURCE}/checkpoints', DEST, '2424'),
])
def test_restore_argument_refusals(gcs, src, dest, step):
  gcs.full_source()
  code, line = gcs.run(src, dest, step)
  assert code == 3 and line.startswith('RESTORE_FATAL')
  assert not gcs.calls()


# ------------------------------------------------------------------------------------------------ the worker copy itself
class Key:
  def __init__(self, key):
    self.key = key


class Shard:
  def __init__(self, data):
    self.data = data


class Leaf:
  def __init__(self, value):
    arr = np.asarray(value)
    self.dtype, self.shape, self.addressable_shards = arr.dtype, arr.shape, [Shard(arr)]


def flatten_with_path(tree, path=()):
  if isinstance(tree, dict):
    return [x for k in tree for x in flatten_with_path(tree[k], path + (Key(k),))]
  if isinstance(tree, (list, tuple)):
    return [x for i, v in enumerate(tree) for x in flatten_with_path(v, path + (Key(i),))]
  return [(path + (Key('value'),), tree)]


def opt_state(count=1212, grad=1212, mini=0, step=2424, nu=1.0):
  inner = [{}, [dict(count=Leaf(np.int32(count)), mu={'w': Leaf(np.ones(4, np.float32))}, nu={'w': Leaf(np.full(4, nu, np.float32))}),
                {}, dict(count=Leaf(np.int32(count)))]]
  return dict(step=Leaf(np.uint32(step)), opt_state=dict(mini_step=Leaf(np.int32(mini)), gradient_step=Leaf(np.int32(grad)),
                                                         inner_opt_state=inner, acc_grads={'w': Leaf(np.zeros(4, np.float32))}))


@pytest.fixture
def worker(tmp_path, monkeypatch):
  """Import controller/cooldown/worker/run_sft.py with stub MaxText / tunix / jax modules (numpy stands in for jax.numpy)."""
  rows = RECIPE['training_rows']
  data = tmp_path / 'train.jsonl'
  data.write_bytes(b'{}\n' * rows)
  recipe = dict(RECIPE, train_jsonl_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
  (tmp_path / 'recipe.json').write_text(json.dumps(recipe))
  layout = next(x for x in SWEEP_JSON['layouts']['v5p-64'] if x['name'] == 'fsdp32-pdbs2')
  env = dict(SFT_RECIPE_PATH=tmp_path / 'recipe.json', SFT_DATA=data, SFT_RUN_DIR=tmp_path, SFT_WORKER=0, SFT_LR='3e-05',
             SFT_EPOCHS=7, SFT_TRAIN_ROWS=rows, SFT_LAYOUT=json.dumps(layout), SFT_CHECKPOINT_EVERY=20, SFT_KEEP=2,
             SFT_SAVE_STEPS='1414', SFT_MAXTEXT_OVERRIDES='{"learning_rate_final_fraction":1.0,"weight_dtype":"float32"}',
             SFT_WANDB_PROJECT='p', SFT_RUN_NAME=NAME)
  for k, v in env.items():
    monkeypatch.setenv(k, str(v))
  recorded = {}

  def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, m)
    return m

  class Hooks:
    def load_next_train_batch(self, ctx):
      return None

    def on_train_step_end(self, *a):
      return None
  optimizers = types.SimpleNamespace(get_optimizer=lambda cfg, schedule, model=None: recorded.update(schedule=schedule) or 'adamw')
  maxtext_utils = types.SimpleNamespace(create_learning_rate_schedule=lambda cfg: pytest.fail('MaxText schedule used'))
  train_sft = mod('maxtext.trainers.post_train.sft.train_sft', optimizers=optimizers, setup_trainer_state=None, main=None,
                  maxtext_utils=maxtext_utils,
                  metrics_logger=types.SimpleNamespace(MetricsLoggerOptions=lambda **kw: kw))
  mod('maxtext.trainers.post_train.hooks', BaseDataHooks=type('D', (Hooks,), {}), BaseTrainingHooks=type('T', (Hooks,), {}))
  mod('maxtext.trainers.post_train.sft', train_sft=train_sft)
  for name in ('maxtext', 'maxtext.trainers', 'maxtext.trainers.post_train', 'orbax', 'orbax.checkpoint', 'tunix', 'tunix.sft'):
    mod(name)
  policies = types.SimpleNamespace(LatestN=None, AnyPreservationPolicy=None, CustomSteps=None, AnySavePolicy=None,
                                   FixedIntervalPolicy=None, SpecificStepsPolicy=None)
  mod('orbax.checkpoint.v1', training=types.SimpleNamespace(save_decision_policies=policies, preservation_policies=policies))
  mod('tunix.sft.checkpoint_options', resolve_checkpointing_defaults=lambda o=None: o)
  mod('optax', chain=lambda *a: ('chain',) + a, clip_by_global_norm=lambda x: ('clip', x),
      MultiSteps=lambda inner, every_k_schedule, use_grad_mean: dict(inner=inner, k=every_k_schedule, mean=use_grad_mean))
  mod('absl', app=types.SimpleNamespace(run=None))
  mod('jax', numpy=np, tree_util=types.SimpleNamespace(tree_flatten_with_path=lambda t: (flatten_with_path(t), None)),
      default_backend=lambda: 'tpu', device_count=lambda: 32, process_count=lambda: 8)
  monkeypatch.setitem(sys.modules, 'jax.numpy', np)
  nnx = types.SimpleNamespace(state=lambda obj, filt: obj.fake_state, optimizer=types.SimpleNamespace(OptState=object))
  mod('flax', nnx=nnx)
  monkeypatch.setitem(sys.modules, 'flax.nnx', nnx)
  monkeypatch.syspath_prepend(str(EXP_DIR / 'sft/worker'))         # batch_checks.py (staged next to it on the hosts)
  monkeypatch.syspath_prepend(str(cd.WORKER_DIR))
  monkeypatch.delitem(sys.modules, 'cooldown_schedule', raising=False)

  def load():
    spec = importlib.util.spec_from_file_location('cooldown_worker_under_test', cd.WORKER_DIR / 'run_sft.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
  return types.SimpleNamespace(load=load, recorded=recorded, run=tmp_path, monkeypatch=monkeypatch)


def test_worker_derives_its_numbers_from_the_recipe(worker):
  m = worker.load()
  assert (m.EPOCHS, m.UPDATES, m.MPU, m.STOP_STEPS, m.SAVE_STEPS) == (7, 1414, 2, 2828, [1414])
  worker.monkeypatch.setenv('SFT_EPOCHS', '6')
  with pytest.raises(AssertionError):
    worker.load()
  worker.monkeypatch.setenv('SFT_EPOCHS', '7')
  worker.monkeypatch.setenv('SFT_MAXTEXT_OVERRIDES', '{"weight_dtype":"float32"}')
  with pytest.raises(AssertionError):
    worker.load()


def test_worker_optimizer_uses_the_cooldown_schedule(worker):
  m = worker.load()
  opt = m.accumulated_optimizer(object(), lambda count: 'MaxText schedule')
  assert opt['k'] == 2 and opt['mean'] is True and opt['inner'][1] == ('clip', 1.0) and opt['inner'][2] == 'adamw'
  schedule = worker.recorded['schedule']
  assert schedule is m.cooldown_learning_rate and m.COOLDOWN_SCHEDULE_IN_USE
  values = schedule(np.array([0, 36, 1211, 1212, 1313, 1413], dtype=np.int32))
  assert values.dtype == np.float32
  assert np.allclose(values, [0, 3e-5, 3e-5, 3e-5, 1.6394499828e-05, 3e-6], rtol=1e-6, atol=0)


def test_worker_logs_the_lr_of_every_update(worker):
  m = worker.load()
  ctx = types.SimpleNamespace(train_steps=0)
  # tunix calls the hook one microbatch late: train_step = ctx.train_steps - 1 with that microbatch's loss (Codex review 1,
  # finding 8); the worker keeps the source run's convention (the update's first microbatch) and records which one it is
  for micro, loss in ((2425, 0.4), (2426, 0.3), (2427, 0.35), (2828, 0.2)):
    ctx.train_steps = micro
    m.progress(None, ctx, micro - 1, loss)
  rows = [json.loads(x) for x in (worker.run / 'loss-worker-0.jsonl').read_text().splitlines()]
  assert [(r['step'], r['lr'], r['loss'], r['loss_microbatch']) for r in rows] == [
      (1213, 3e-5, 0.3, 2425), (1414, pytest.approx(3e-6, rel=1e-12), 0.2, 2827)]   # odd context steps write nothing
  progress = json.loads((worker.run / 'progress-worker-0.json').read_text())
  assert progress['optimizer_step'] == 1414 and progress['lr'] == pytest.approx(3e-6)


def test_worker_refuses_anything_but_the_restored_train_state(worker):
  m = worker.load()
  m.accumulated_optimizer(object(), None)

  def trainer(steps, **state):
    return types.SimpleNamespace(train_steps=steps, optimizer=types.SimpleNamespace(fake_state=opt_state(**state)))
  summary = m.cooldown_restore_check(trainer(2424), 1212)
  assert set(summary['counts'].values()) == {1212} and len(summary['counts']) == 2 and summary['step'] == {'step': 2424}
  assert summary['nu'] == dict(leaves=1, nonzero=True, finite=True)
  assert m.cooldown_restore_check(trainer(2464, count=1232, grad=1232, step=2464), 1232)['gradient_step']
  for steps, restored, state, why in ((0, 0, {}, 'never from the base model'),
                                      (2424, 1212, dict(count=0, grad=0, step=0, nu=0.0), 'expected 1212'),
                                      (2424, 1212, dict(nu=0.0), 'all zero'),
                                      (2424, 1212, dict(mini=1), 'mid-update'),
                                      (2424, 1212, dict(step=0), 'step=0'),
                                      (2424, 1212, dict(nu=float('nan')), 'NaN or inf')):
    with pytest.raises(RuntimeError, match='SFT_COOLDOWN_FATAL') as e:
      m.cooldown_restore_check(trainer(steps, **state), restored)
    assert why in str(e.value)
  m.COOLDOWN_SCHEDULE_IN_USE.clear()
  with pytest.raises(RuntimeError, match='without the cooldown schedule'):
    m.cooldown_restore_check(trainer(2424), 1212)


def test_path_names_and_opt_state_verifier():
  assert cs.path_names((Key('opt_state'), types.SimpleNamespace(name='inner'), types.SimpleNamespace(idx=1), Key('count'),
                        Key('value'))) == ('opt_state', 'inner', '1', 'count')
  ok = {'step': 2424, 'opt_state/mini_step': 0, 'opt_state/gradient_step': 1212, 'opt_state/inner_opt_state/1/0/count': 1212,
        'opt_state/inner_opt_state/1/2/count': 1212}
  nu = dict(leaves=300, nonzero=True, finite=True)
  assert cs.verify_opt_state(ok, nu, 1212, 2424)['step'] == {'step': 2424}
  with pytest.raises(ValueError, match='NaN or inf'):   # Codex review 18
    cs.verify_opt_state(ok, dict(nu, finite=False), 1212, 2424)
  with pytest.raises(ValueError, match='no optimizer count'):
    cs.verify_opt_state({'step': 2424}, nu, 1212, 2424)
  with pytest.raises(ValueError, match='no Adam second-moment'):
    cs.verify_opt_state(ok, dict(leaves=0, nonzero=False), 1212, 2424)
  with pytest.raises(ValueError, match='step=0, expected 2424'):   # the nnx step alone wrong (Codex review 1, finding 7)
    cs.verify_opt_state(dict(ok, step=0), nu, 1212, 2424)
  with pytest.raises(ValueError, match='gradient_step=1211'):
    cs.verify_opt_state({**ok, 'opt_state/gradient_step': 1211}, nu, 1212, 2424)


def test_worker_fails_an_attempt_whose_loader_returns_nothing_early(worker):
  m = worker.load()
  hooks = m.BaseDataHooks()
  hooks._sft_resume_done = True
  hooks._sft_eos_checked = m.MPU
  with pytest.raises(RuntimeError, match='no training batch at microbatch 2500'):
    m.resumed_load(hooks, types.SimpleNamespace(train_steps=2500, iter_steps=2500))
  assert m.resumed_load(hooks, types.SimpleNamespace(train_steps=2828, iter_steps=2828)) is None   # the real end


# ------------------------------------------------------------------------------------------------ Codex review 1 fixes
def test_restore_requires_orbax_commit_evidence(gcs):
  gcs.full_source(commit_file=False)
  code, line = gcs.run(SRC, DEST, '2424')
  assert code == 3 and line.startswith('RESTORE_FATAL') and 'unfinished Orbax save' in line
  assert not any(c[1] in ('rsync', 'cp') for c in gcs.calls())
  # Orbax's GCS finalizer writes commit_timestamp_nsecs before commit_success.txt: the timestamp alone is an unfinished save
  gcs.full_source(commit_file=False, meta=json.dumps(dict(commit_timestamp_nsecs=1795000000000000000)).encode())
  code, line = gcs.run(SRC, DEST, '2424')
  assert code == 3 and 'unfinished Orbax save' in line
  gcs.put(f'{SRC}/commit_success.txt', b'ok')
  assert gcs.run(SRC, DEST, '2424')[1].startswith('RESTORE_READY copied')


def test_restore_marker_must_name_this_restore(gcs):
  gcs.full_source()
  assert gcs.run(SRC, DEST, '2424')[1].startswith('RESTORE_READY copied')
  other = f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/2424'
  gcs.full_source(where=other)
  for args in (('--check', other, DEST, '2424'), (other, DEST, '2424')):
    code, line = gcs.run(*args)
    assert line.startswith('RESTORE_FATAL') and 'not this restore' in line


def test_committed_mode_checks_the_final_checkpoint(gcs):
  final = f'{DEST}/checkpoints/2828'
  assert gcs.run('--committed', final)[1].startswith('STEP_MISSING')
  gcs.full_source(where=final, commit_file=False)
  assert gcs.run('--committed', final)[1].startswith('STEP_MISSING') and 'unfinished' in gcs.run('--committed', final)[1]
  gcs.put(f'{final}/commit_success.txt', b'ok')
  assert gcs.run('--committed', final) == (0, 'STEP_COMMITTED')
  assert gcs.run('--committed', 'gs://rebecca_east5/x/model_params')[1].startswith('STEP_FAILED')


def test_closed_claim_parks_the_placement_and_starts_nothing(iso, monkeypatch):
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  p = placement()
  t.state['placements']['sess'] = p
  stops = []
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='CLOSED') if op == 'observe' else pytest.fail(op))
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: stops.append((w, c)) or subprocess.CompletedProcess([], 0, '', ''))
  monkeypatch.setattr(sweep.Supervisor, 'start_train', lambda *a: pytest.fail('started on a closed placement'))
  t.observe(p, 'RUNNING', phase='READY')
  assert p['closed'] and p['phase'] == 'CLOSED' and not t.live()
  assert len(stops) == 8 and all(f'e4bcool-{NAME}-' in c for _, c in stops) and 'e4bcool-restore' in stops[0][1]
  t.start_train(p, NAME)   # what the base drive() would call next on the same tick: a no-op
  assert t.stage(p) is False


def run_with_outs(t, p, steps, hosts=8):
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'u{w}' for w in range(hosts)], layout='fsdp32-pdbs2',
                                                 start_step=1400, started_at=0, progress_at=0))
  t.state['placements'][p['session']] = p
  t.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))
  t.state['runs'][NAME].update(status='PLACED', step=1414, updates=1414, mpu=2)
  t._outs = [dict(progress=dict(optimizer_step=s), tracked=dict(exit_code=0), active=False) for s in steps]


def test_done_needs_this_attempt_at_the_last_update_and_a_committed_checkpoint(iso, monkeypatch):
  t = trainer(iso)
  answers = {'committed': 'STEP_COMMITTED'}
  sent = []

  def ssh(pl, command, worker, **kw):
    sent.append(command)
    out = answers['committed'] if '--committed' in command else 'loss' if 'loss-worker' in command else ''
    return subprocess.CompletedProcess([], 0, stdout=out + '\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  p = placement()
  run_with_outs(t, p, [1401] * 8)   # an earlier attempt left step 1414 in the state; this one stopped at 1401 (Codex finding 2)
  t.finish_run(p)
  assert t.state['runs'][NAME]['status'] == 'PENDING' and not any('--committed' in c for c in sent)
  q = placement()
  q['session'] = 's2'
  run_with_outs(t, q, [1414] * 8)
  answers['committed'] = 'STEP_MISSING gs://.../2828 has neither commit_success.txt nor a commit_timestamp_nsecs'
  for _ in range(cd.MAX_FINISH_CHECKS - 1):
    t.finish_run(q)
    assert t.state['runs'][NAME]['status'] == 'PLACED'
  t.finish_run(q)
  assert t.state['runs'][NAME]['status'] == 'PENDING' and t.state['runs'][NAME]['finish_failures'] == 1
  r = placement()
  r['session'] = 's3'
  run_with_outs(t, r, [1414] * 8)
  answers['committed'] = 'STEP_COMMITTED'
  t.finish_run(r)
  assert t.state['runs'][NAME]['status'] == 'DONE'
  assert any(f'--committed {iso.ctx.dest_root}/checkpoints/2828' in c for c in sent)
  assert cd.checkpoint_for(iso.ctx, NAME, t.state)[0].endswith('/checkpoints/2828/model_params')


def test_repeated_uncommitted_final_checkpoint_holds(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=('STEP_MISSING no' if '--committed' in c else '') + '\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.state['runs'][NAME]['finish_failures'] = 1
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  p['attempt']['finish_checks'] = cd.MAX_FINISH_CHECKS - 1
  t.finish_run(p)
  assert t.state['runs'][NAME]['status'] == 'HELD'


def test_restore_launch_is_recorded_before_dispatch_and_release_stops_it(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  stops = []

  def ssh(pl, command, worker, **kw):
    if '--check' in command:
      return subprocess.CompletedProcess([], 0, stdout='RESTORE_MISSING\n', stderr='')
    if 'systemd-run' in command:
      saved = json.loads(sweep.STATE_PATH.read_text())['restore']
      assert saved['status'] == 'RUNNING' and saved['session'] == 'sess'   # persisted before the unit can start
      raise subprocess.TimeoutExpired(command, 180)                       # dispatched, but the SSH never answered
    stops.append((worker, command))
    return subprocess.CompletedProcess([], 0, stdout='', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  with pytest.raises(subprocess.TimeoutExpired):
    t.restore_step(p)
  t.release(p, 'WAIT_PREPARE over 3 h')
  assert any(w == 0 and 'e4bcool-restore' in c for w, c in stops)


def test_interrupted_training_launch_is_stopped_on_release(iso, monkeypatch):
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  p = placement()
  t.state['placements']['sess'] = p
  stops = []

  def ssh(pl, command, worker, **kw):
    if 'systemd-run' in command:
      assert json.loads(sweep.STATE_PATH.read_text())['placements']['sess'].get('launching')
      raise subprocess.TimeoutExpired(command, 180)
    if 'git clone' in command or '.cloned' in command:
      return subprocess.CompletedProcess([], 0, stdout='CLONED x\n', stderr='')
    if 'echo STAGED' in command:
      return subprocess.CompletedProcess([], 0, stdout='STAGED\n', stderr='')
    stops.append((worker, command))
    return subprocess.CompletedProcess([], 0, stdout=('STOPPED' if 'list-units' in command else '') + '\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: {})
  with pytest.raises(subprocess.TimeoutExpired):
    t.start_train(p, NAME)
  stops.clear()
  t.release(p, 'READY over 3 h')
  assert len([c for _, c in stops if f'e4bcool-{NAME}-' in c]) == 8 and 'launching' not in p and not t.state['orphans']


def test_persistent_marker_check_failures_hold(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout='RESTORE_FAILED listing gs://x: rc=1 403 Forbidden\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  for _ in range(cd.MAX_CHECK_FAILURES - 1):
    assert t.restore_step(p) is False
  assert t.state['runs'][NAME]['status'] == 'PENDING' and t.state['restore']['check_failures'] == cd.MAX_CHECK_FAILURES - 1
  assert t.restore_step(p) is False
  assert t.state['runs'][NAME]['status'] == 'HELD' and p['phase'] == 'RELEASING'


def test_marker_naming_another_restore_holds(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout='RESTORE_FATAL gs://x/cooldown-restore.json records {...}, not this restore {...}\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  assert t.restore_step(p) is False and t.state['runs'][NAME]['status'] == 'HELD'


def test_source_gate_no_longer_matters_once_restored(iso):
  t = trainer(iso)
  iso.ctx.source_state.write_text(json.dumps(source_state(status='PENDING', step=0, lr=6e-5)))
  assert t.gate()[0] is False
  t.state['restore']['status'] = 'READY'
  assert t.gate() == (True, 'source train state restored into this run')


def test_worker_fatal_found_by_grep_when_the_tail_lost_it(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'u{w}' for w in range(8)], layout='fsdp32-pdbs2', start_step=1212,
                                                 started_at=0, progress_at=0))
  t.state['placements']['sess'] = p
  t.state['node_failures']['n1'] = dict(count=0, history=[])
  t.state['runs'][NAME].update(status='PLACED', step=1212, updates=1414, mpu=2)
  t._outs = [dict(active=False, tail='... 1500 bytes of shutdown noise ...')]

  def ssh(pl, command, worker, **kw):
    out = 'RuntimeError: SFT_COOLDOWN_FATAL restored optimizer state does not match' if ('grep' in command and worker == 3) else ''
    return subprocess.CompletedProcess([], 0, stdout=out + '\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.fail_attempt(p, 'worker 0 exited 1: noise')
  assert t.state['runs'][NAME]['status'] == 'HELD' and 'does not match' in t.state['runs'][NAME]['held']['why']


def test_worker_gives_maxtext_metrics_the_applied_lr(worker):
  """MaxText's logger gets its schedule from create_learning_rate_schedule and calls it with tunix's microbatch step (Codex
  review 2): microbatch i belongs to update ceil(i / 2), applied at count (i - 1) // 2."""
  m = worker.load()
  import maxtext.trainers.post_train.sft.train_sft as stub  # noqa: E402  (the stub module the worker patched)
  schedule = stub.maxtext_utils.create_learning_rate_schedule(object())
  assert schedule is m.metrics_learning_rate
  got = np.asarray(schedule(np.array([1, 2425, 2426, 2427, 2828])))
  assert np.allclose(got, [0.0, 3e-5, 3e-5, cs.lr_value(1213, cs.plan(RECIPE)), 3e-6], rtol=1e-6, atol=0)


# ------------------------------------------------------------------------------------------------ Codex review 2 fixes
def test_unconfirmed_stop_keeps_an_orphan_that_blocks_training_until_resolved(iso, monkeypatch):
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'e4bcool-{NAME}-a-w{w}' for w in range(8)], layout='fsdp32-pdbs2',
                                                 start_step=1212, started_at=0, progress_at=0))
  t.state['placements']['sess'] = p
  answer = {'stop': ''}   # SSH answers nothing: the trainer may still run (Codex review 2)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=(answer['stop'] if 'list-units' in c else '') + '\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.release(p, 'lifecycle PAUSED')
  assert [o['tpu_name'] for o in t.state['orphans']] == ['tpu'] and not t.wants_slot()
  q = placement()
  q['session'] = 's2'
  with pytest.raises(RuntimeError, match='may still run'):
    t.start_train(q, NAME)
  describe = {'node': dict(id='n1', state='READY')}
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: describe['node'])
  t.chase_orphans()
  assert t.state['orphans']                                    # still READY and still not confirmed
  t.state['orphans'][0]['polled_at'] = 0
  answer['stop'] = 'STOPPED'
  t.chase_orphans()
  assert t.state['orphans'] == []                              # confirmed stopped
  t.keep_orphan(p, 'again')
  describe['node'] = None
  t.chase_orphans()
  assert t.state['orphans'] == []                              # node gone
  t.keep_orphan(p, 'stuck')
  t.state['orphans'][0]['since'] -= cd.ORPHAN_DEADLINE + 1
  describe['node'] = dict(id='n1', state='READY')
  answer['stop'] = ''
  t.chase_orphans()
  assert t.state['runs'][NAME]['status'] == 'HELD' and t.state['orphans']


def test_confirmed_stop_names_every_unit_of_the_run(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['setup_unit'] = 'e4bcool-setup-c2eeacf2'
  sent = []
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: sent.append((w, c)) or subprocess.CompletedProcess(
      [], 0, stdout='STOPPED\n', stderr=''))
  assert t.stop_units(p) is True
  assert len(sent) == 8
  for w, c in sent:
    assert f"'e4bcool-{NAME}-*'" in c and 'e4bcool-setup-c2eeacf2.service' in c and 'list-units' in c
    assert ('e4bcool-restore.service' in c) == (w == 0)
    assert c.index(f'touch {sweep.HOST_BASE}/run/{NAME}/cancelled') < c.index('systemctl stop')     # cancel before stop
    assert (f'touch {sweep.HOST_BASE}/cooldown-restore/cancelled' in c) == (w == 0)


def test_hold_is_saved_before_the_releases(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME)
  t.state['placements']['sess'] = p
  t.state['runs'][NAME].update(status='PLACED')

  def crash(*a, **k):
    raise KeyboardInterrupt('controller killed during release')
  monkeypatch.setattr(t, 'release', crash)
  with pytest.raises(KeyboardInterrupt):
    t.hold('test')
  assert json.loads(sweep.STATE_PATH.read_text())['runs'][NAME]['status'] == 'HELD'


def test_a_hold_pending_or_failed_restore_is_a_hold_after_restart(iso):
  t = trainer(iso)
  t.state['hold_pending'] = 'worker: SFT_COOLDOWN_FATAL x'
  t.save()
  t2 = cd.Trainer(iso.ctx)
  assert t2.held() and 'SFT_COOLDOWN_FATAL' in t2.state['runs'][NAME]['held']['why'] and 'hold_pending' not in t2.state
  t2.state['runs'][NAME]['status'] = 'PENDING'
  t2.state['restore'].update(status='FATAL', error='RESTORE_FATAL source lacks optimizer_state/')
  t2.save()
  assert cd.Trainer(iso.ctx).held()


def test_worker_fatal_hold_survives_a_crash_inside_the_base_failure_handler(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=['u'] * 8, layout='fsdp32-pdbs2', start_step=1212, started_at=0,
                                                 progress_at=0))
  t.state['placements']['sess'] = p
  t._outs = [dict(active=False, tail='RuntimeError: SFT_COOLDOWN_FATAL restored update 0 < 1212')]

  def crash(*a, **k):
    raise KeyboardInterrupt('killed')
  monkeypatch.setattr(sweep.Supervisor, 'fail_attempt', crash)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  with pytest.raises(KeyboardInterrupt):
    t.fail_attempt(p, 'worker 0 exited 1')
  assert 'SFT_COOLDOWN_FATAL' in json.loads(sweep.STATE_PATH.read_text())['hold_pending']
  assert cd.Trainer(iso.ctx).held()


def test_ssh_timeouts_count_against_the_check_limits(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p

  def timeout(*a, **k):
    raise subprocess.TimeoutExpired('ssh', 180)
  monkeypatch.setattr(sweep, 'ssh', timeout)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  for _ in range(cd.MAX_CHECK_FAILURES):
    assert t.restore_step(p) is False
  assert t.state['runs'][NAME]['status'] == 'HELD' and t.state['restore']['status'] == 'FAILED'
  t2_dir = iso.tmp / 'second'
  iso.mp.setattr(cd, 'RUN_DIR', t2_dir)
  t2 = trainer(iso)
  q = placement()
  run_with_outs(t2, q, [1414] * 8)
  for _ in range(cd.MAX_FINISH_CHECKS - 1):
    t2.finish_run(q)
  assert q['attempt']['finish_checks'] == cd.MAX_FINISH_CHECKS - 1 and t2.state['runs'][NAME]['status'] == 'PLACED'


def test_a_failed_eval_is_not_reported_as_done(iso):
  e = evaluator(iso)
  e.state['evals'][NAME].update(status='FAILED', failures=4)
  assert e.all_done() and e.failed_labels() == [NAME]     # eval_60k alone would call this done
  e.write_status('ACTIVE')
  status = json.loads(sweep.STATUS_PATH.read_text())
  assert status['phase'] == 'EVAL_FAILED' and status['failed_labels'] == [NAME]


def test_a_claim_interrupted_before_its_placement_was_saved_is_reported(iso):
  t = trainer(iso)
  t.state['claiming'] = dict(rid='free64', tpu_name='tpu-free64', at=1000.0)
  t.save()
  t2 = cd.Trainer(iso.ctx)
  assert [c['rid'] for c in t2.state['stranded_claims']] == ['free64'] and 'claiming' not in t2.state
  assert not t2.held()                                     # other slots stay usable
  t2.state['claiming'] = dict(rid='own64', tpu_name='tpu-own64', at=1000.0)
  t2.state['placements']['s'] = dict(placement(), resource_id='own64', claimed_at=1001.0)
  t2.save()
  assert [c['rid'] for c in cd.Trainer(iso.ctx).state['stranded_claims']] == ['free64']   # saved placement: not stranded


# ------------------------------------------------------------------------------------------------ Codex review 3 fixes
def test_a_failed_attempt_whose_units_are_not_confirmed_stopped_is_not_retried(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'u{w}' for w in range(8)], layout='fsdp32-pdbs2', start_step=1212,
                                                 started_at=0, progress_at=0))
  t.state['placements']['sess'] = p
  t.state['node_failures']['n1'] = dict(count=0, history=[])
  t.state['runs'][NAME].update(status='PLACED', step=1212, updates=1414, mpu=2)
  t._outs = [dict(active=False, tail='host 5 unreachable')]
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.fail_attempt(p, 'worker 5 exited None')
  assert p['phase'] == 'RELEASING' and [o['session'] for o in t.state['orphans']] == ['sess'] and not t.wants_slot()
  assert t.state['runs'][NAME]['status'] == 'PENDING'


def test_start_train_refuses_when_earlier_units_are_not_confirmed_stopped(iso, monkeypatch):
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  p = placement()
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='\n', stderr='') if 'systemd-run' not in c
                      else pytest.fail('launched next to unconfirmed units'))
  with pytest.raises(RuntimeError, match='not confirmed stopped'):
    t.start_train(p, NAME)
  assert p.get('launching')   # release() will treat the slice as possibly running a trainer


def test_an_unconfirmed_restore_stop_is_an_orphan(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a1', log='/x.log')
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.release(p, 'WAIT_PREPARE over 3 h')
  assert [o['session'] for o in t.state['orphans']] == ['sess'] and not t.wants_slot()


def test_poll_timeouts_still_reach_the_stale_progress_deadline(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'u{w}' for w in range(8)], layout='fsdp32-pdbs2', start_step=1212,
                                                 started_at=0, progress_at=0))   # last progress long ago
  t.state['placements']['sess'] = p
  t.state['node_failures']['n1'] = dict(count=0, history=[])
  t.state['runs'][NAME].update(status='PLACED', step=1212, updates=1414, mpu=2)

  def ssh(pl, command, worker, **kw):
    raise subprocess.TimeoutExpired('ssh', 120)
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.check_train(p)
  assert p['phase'] == 'RELEASING' and t.state['orphans'] and t.state['runs'][NAME]['status'] == 'PENDING'


def test_a_copy_that_finished_between_checks_is_not_a_failure(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a3', log='/x.log', failures=2)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=('RESTORE_MISSING' if '--check' in c else 'STOPPED RESTORE_READY copied files=5 bytes=1') + '\n', stderr=''))
  assert t.restore_step(p) is False
  assert t.state['restore']['failures'] == 2 and t.state['runs'][NAME]['status'] == 'PENDING'


def test_a_hold_saved_before_a_crash_survives_the_first_tick(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=['u'] * 8, layout='fsdp32-pdbs2', start_step=1212, started_at=0,
                                                 progress_at=0))
  t.state['placements']['sess'] = p
  t.state['runs'][NAME].update(status='HELD', held=dict(at=1, why='test'))
  t.save()                                                 # the crash: HELD saved, the placement still holds the run
  t2 = cd.Trainer(iso.ctx)
  q = t2.state['placements']['sess']
  assert q['run'] is None
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='CLOSED') if op == 'observe' else 'ACTIVE')
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  t2.observe(q, 'RUNNING', phase='TRAIN')                  # Jobman closed the claim on the next tick
  assert t2.state['runs'][NAME]['status'] == 'HELD'


def test_tick_releases_live_placements_of_a_held_run(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=None)
  t.state['placements']['sess'] = p
  t.state['runs'][NAME].update(status='HELD', held=dict(at=1, why='test'))
  released = []
  monkeypatch.setattr(t, 'release', lambda pl, why: released.append(why) or pl.update(phase='RELEASING'))
  monkeypatch.setattr(sweep.Supervisor, 'tick', lambda self: None)
  t.tick()
  assert released == ['run held']


@pytest.mark.parametrize('outcome, stranded', [('ok', False), ('refused', False), ('timeout', True), ('crash', True)])
def test_claim_records_survive_an_ambiguous_jobman_claim(iso, monkeypatch, outcome, stranded):
  t = trainer(iso)

  def base_claim(self, rid, ident, node_id, acc, pool_exps):
    if outcome == 'refused':
      raise RuntimeError('jobman claim failed: Resource assigned to someone')
    if outcome == 'timeout':
      raise subprocess.TimeoutExpired('jobman_ops.py', 180)   # may have committed before timing out
    if outcome == 'crash':
      raise RuntimeError('json: unexpected output')
    self.state['placements']['s'] = dict(placement(), resource_id=rid, claimed_at=time.time())
  monkeypatch.setattr(sweep.Supervisor, 'claim', base_claim)
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: [] if op == 'active_claims' else {} if op in (
      'central_reservations', 'lifecycles') else pytest.fail(op))   # Jobman holds no claim
  try:
    t.claim('free64', dict(zone='us-east5-a', tpu_name='tpu-free64'), 'n', 'v5p-64', [])
  except (RuntimeError, subprocess.TimeoutExpired):
    pass
  saved = json.loads(sweep.STATE_PATH.read_text())
  assert 'claiming' not in saved and bool(saved.get('stranded_claims')) == stranded


def test_eval_claim_validation_is_not_a_stranded_claim(iso, monkeypatch):
  e = evaluator(iso)
  with pytest.raises(ValueError):
    e.claim('r', dict(zone='us-east5-a', tpu_name='x'), 'n', 'v5p-64', [])   # not an eval type: refused before Jobman
  monkeypatch.setattr(ev.Supervisor, 'claim', lambda self, *a: (_ for _ in ()).throw(subprocess.TimeoutExpired('jobman', 1)))
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: {} if op in ('central_reservations', 'lifecycles') else pytest.fail(op))
  with pytest.raises(subprocess.TimeoutExpired):
    e.claim('r32', dict(zone='us-east5-a', tpu_name='x'), 'n', 'v5p-32', [])
  assert [c['rid'] for c in json.loads(sweep.STATE_PATH.read_text())['stranded_claims']] == ['r32']


# ------------------------------------------------------------------------------------------------ Codex review 4 fixes
def test_closed_claim_during_an_unconfirmed_restore_is_an_orphan(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a1', log='/x.log')
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='CLOSED'))
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='\n', stderr=''))
  t.observe(p, 'RUNNING', phase='WAIT_PREPARE')
  assert p['phase'] == 'CLOSED' and [o['session'] for o in t.state['orphans']] == ['sess'] and not t.wants_slot()


def test_orphan_of_a_failed_attempt_is_saved_before_the_base_handler(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=['u'] * 8, layout='fsdp32-pdbs2', start_step=1212, started_at=0,
                                                 progress_at=0))
  t.state['placements']['sess'] = p
  t._outs = [dict(active=False, tail='')]
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='\n', stderr=''))

  def crash(*a, **k):
    raise KeyboardInterrupt('killed inside the base handler')
  monkeypatch.setattr(sweep.Supervisor, 'fail_attempt', crash)
  with pytest.raises(KeyboardInterrupt):
    t.fail_attempt(p, 'worker 2 exited None')
  assert [o['session'] for o in json.loads(sweep.STATE_PATH.read_text())['orphans']] == ['sess']


def test_worker_exits_at_startup_when_the_run_was_cancelled_on_its_host(worker):
  (worker.run / 'cancelled').write_text('')
  with pytest.raises(SystemExit, match='SFT_CANCELLED'):
    worker.load()


def test_restore_copy_honours_the_cancel_marker(gcs, tmp_path):
  gcs.full_source()
  cancel = tmp_path / 'cancelled'
  cancel.write_text('')
  code, line = gcs.run('--cancel', str(cancel), SRC, DEST, '2424')
  assert code == 5 and line.startswith('RESTORE_CANCELLED') and not any(c[1] in ('rsync', 'cp', 'rm') for c in gcs.calls())
  cancel.unlink()
  assert gcs.run('--cancel', str(cancel), SRC, DEST, '2424')[1].startswith('RESTORE_READY copied')


def test_one_controller_process_per_run_dir(tmp_path, monkeypatch):
  monkeypatch.setattr(cd, 'LOCK', None)
  path = tmp_path / 'run' / 'controller.lock'
  first = cd.acquire_lock(path)
  with pytest.raises(SystemExit) as e:
    cd.acquire_lock(path)
  assert e.value.code == 2
  first.close()
  cd.acquire_lock(path).close()


def test_hosts_get_the_recipe_the_plan_was_made_from(iso, monkeypatch):
  """Codex reviews 4 and 5: an edit of the recipe file while the controller runs must not reach the hosts."""
  assert cd.load_context().recipe_bytes == (EXP_DIR / 'sft/recipe-cooldown.json').read_bytes()
  r = json.loads(json.dumps(RECIPE))
  r['cooldown']['final_fraction'] = 0.2
  monkeypatch.setattr(cd, 'RECIPE_PATH', iso.tmp / 'edited-recipe.json')
  cd.RECIPE_PATH.write_text(json.dumps(r))         # the file now says 0.2 ...
  t = trainer(iso)                                 # ... the controller planned with 0.1
  staged = {}
  monkeypatch.setattr(t, 'stage_file', lambda pl, w, contents, dest: staged.setdefault(dest, contents))
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STAGED\n', stderr=''))
  t.stage_inputs(placement())
  sent = json.loads(staged[f'{t.remote_sft()}/recipe.json'])
  assert sent['cooldown']['final_fraction'] == 0.1 and cs.run_name(SOURCE, cs.plan(sent)) == NAME


def test_stage_file_checks_the_bytes_on_the_host(iso, monkeypatch):
  t = trainer(iso)
  sent = []
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: sent.append(c) or subprocess.CompletedProcess([], 0, '', ''))
  t.stage_file(placement(), 3, b'{"a": 1}\n', '/x/recipe.json')
  digest = hashlib.sha256(b'{"a": 1}\n').hexdigest()
  assert f'{digest}  /x/recipe.json' in sent[0] and f'{digest}  /x/recipe.json.staging' in sent[0] and 'base64 -d' in sent[0]


def test_orphan_on_a_repairing_node_is_kept_until_confirmed(iso, monkeypatch):
  t = trainer(iso)
  t.keep_orphan(placement(), 'test')
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='n1', state='REPAIRING'))
  answer = {'out': ''}
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout=answer['out'] + '\n', stderr=''))
  t.chase_orphans()
  assert t.state['orphans']
  t.state['orphans'][0]['polled_at'] = 0
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='n1', state='PREEMPTED'))
  t.chase_orphans()
  assert t.state['orphans'] == []


@pytest.mark.parametrize('ours, stranded', [(False, False), (True, True)])
def test_a_refused_claim_is_checked_against_jobman_active_claims(iso, monkeypatch, ours, stranded):
  t = trainer(iso)
  monkeypatch.setattr(sweep.Supervisor, 'claim', lambda *a: (_ for _ in ()).throw(RuntimeError('jobman claim failed: rc -9')))
  claims = [dict(resource_id='free64', experiment_id=cd.EXP, state='LAUNCHING', run_id='r')] if ours else []
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: claims if op == 'active_claims' else {} if op in (
      'central_reservations', 'lifecycles') else pytest.fail(op))
  with pytest.raises(RuntimeError):
    t.claim('free64', dict(zone='us-east5-a', tpu_name='tpu-free64'), 'n', 'v5p-64', [])
  assert bool(json.loads(sweep.STATE_PATH.read_text()).get('stranded_claims')) == stranded


def test_a_failing_describe_does_not_skip_the_training_poll(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: (_ for _ in ()).throw(RuntimeError('describe tpu: 503')))
  assert t.slice_ok(placement()) is True


def test_eval_startup_checks_the_engine_wrapper(iso, monkeypatch):
  monkeypatch.setattr(ev, 'ENGINE_SHA', '0' * 64)
  with pytest.raises(ValueError, match='engine wrapper'):
    cd.configure_eval(iso.ctx)


# ------------------------------------------------------------------------------------------------ Codex review 5 fixes
def test_a_node_released_as_gone_while_it_still_exists_keeps_an_orphan(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a1', log='/x.log')
  monkeypatch.setattr(sweep, 'ssh', lambda *a, **k: pytest.fail('no SSH to a slice reported gone'))
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='n1', state='REPAIRING'))
  t.release(p, 'slice gone or replaced')
  assert [o['session'] for o in t.state['orphans']] == ['sess'] and not t.wants_slot()
  q = placement()
  q.update(session='s2', phase='WAIT_PREPARE')
  t.state['placements']['s2'] = q
  t.state['restore'].update(session='s2')
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: None)
  t.release(q, 'slice gone or replaced')
  assert [o['session'] for o in t.state['orphans']] == ['sess']   # really gone: nothing more to chase


def test_one_worker_exiting_first_after_the_last_update_is_not_a_failure(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  p['attempt']['progress_at'] = time.time()   # the last update was just observed
  outs = [dict(progress=dict(optimizer_step=1414), tracked=dict(exit_code=None), active=True) for _ in range(8)]
  outs[0].update(active=False, tracked=dict(exit_code=0))
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('failed an attempt that is finishing'))
  t.check_train(p)
  assert t.state['runs'][NAME]['status'] == 'PLACED' and p['attempt'].get('exit0_since')
  p['attempt']['exit0_since'] -= cd.FINISH_GRACE + 1                     # the others never exit: then it is a failure
  failed = []
  monkeypatch.setattr(t, 'fail_attempt', lambda pl, why, oom=False: failed.append(why))
  t.check_train(p)
  assert failed and 'exited 0' in failed[0]


# ------------------------------------------------------------------------------------------------ Codex review 6 fixes
def test_finish_grace_accepts_an_attempt_that_restored_the_final_update(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  p['attempt']['progress_at'] = time.time()
  outs = [dict(restore=dict(restored_optimizer_step=1414), tracked=dict(exit_code=None), active=True) for _ in range(8)]
  outs[0].update(active=False, tracked=dict(exit_code=0))   # no progress record: it restored 2828 and stopped at once
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('failed an attempt that is finishing'))
  t.check_train(p)
  assert t.state['runs'][NAME]['status'] == 'PLACED'


def test_a_failed_final_loss_fetch_does_not_block_done(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)

  def ssh(pl, command, worker, **kw):
    if '--committed' in command:
      return subprocess.CompletedProcess([], 0, stdout='STEP_COMMITTED\n', stderr='')
    raise subprocess.TimeoutExpired('ssh', 120)   # the base finish_run's loss-log fetch
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.finish_run(p)
  run = t.state['runs'][NAME]
  assert run['status'] == 'DONE' and 'final fetch failed' in run['loss_log_note'] and p['phase'] == 'READY'


def test_a_restore_still_running_at_the_placement_deadline_counts(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  for i in range(cd.MAX_RESTORE_FAILURES):
    p = placement()
    p.update(session=f's{i}', phase='WAIT_PREPARE', phase_at=time.time() - cd.PHASE_DEADLINE - 1)
    t.state['placements'][p['session']] = p
    t.state['restore'].update(status='RUNNING', session=p['session'], unit_session=p['session'], attempt=f'a{i}', log='/x.log')
    t.drive(p)
    assert p['phase'] == 'RELEASING' and t.state['restore']['failures'] == i + 1
  assert t.state['runs'][NAME]['status'] == 'HELD' and t.state['restore']['status'] == 'FAILED'


def test_every_host_gets_the_code_read_at_startup(iso, monkeypatch, tmp_path):
  copy = tmp_path / 'schedule.py'
  copy.write_bytes((cd.WORKER_DIR / 'cooldown_schedule.py').read_bytes())
  t = trainer(iso)
  original = t.code['cooldown_schedule.py']
  monkeypatch.setattr(cd, 'WORKER_DIR', tmp_path)   # a later edit of the files on disk ...
  staged = {}
  monkeypatch.setattr(t, 'stage_file', lambda pl, w, contents, dest: staged.setdefault((w, Path(dest).name), contents))
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STAGED\n', stderr=''))
  t.stage_inputs(placement())
  assert {staged[(w, 'cooldown_schedule.py')] for w in range(8)} == {original}   # ... does not reach this process's launches


# ------------------------------------------------------------------------------------------------ Codex review 7 fixes
def test_a_restart_with_another_recipe_is_refused(iso):
  t = trainer(iso)
  t.save()
  r = json.loads(json.dumps(RECIPE))
  r['adam']['b2'] = 0.9
  r['maxtext_args'] = [a if not a.startswith('adam_b2=') else 'adam_b2=0.9' for a in r['maxtext_args']]
  other = cd.Context(r)
  other.source_state = iso.ctx.source_state
  assert other.name == NAME                        # same run name and plan numbers ...
  cd.configure_train(other)
  with pytest.raises(ValueError, match='other cooldown settings'):
    cd.Trainer(other)                              # ... but another recipe


def test_exhausted_restore_failures_are_a_hold_after_restart(iso):
  t = trainer(iso)
  t.state['restore'].update(status='RUNNING', session='gone', unit_session='gone', failures=cd.MAX_RESTORE_FAILURES)
  t.save()
  assert cd.Trainer(iso.ctx).held()


def test_the_deadline_takes_a_copy_that_just_finished(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='WAIT_PREPARE', phase_at=time.time() - cd.PHASE_DEADLINE - 1)
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a3', log='/x.log', failures=2)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=('RESTORE_READY' if '--check' in c else 'STOPPED') + '\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.drive(p)
  assert p['phase'] == 'READY' and t.state['restore']['status'] == 'READY' and t.state['restore']['failures'] == 2


def test_the_last_deadline_failure_saves_the_hold_before_releasing(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='WAIT_PREPARE', phase_at=time.time() - cd.PHASE_DEADLINE - 1)
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a3', log='/x.log', failures=cd.MAX_RESTORE_FAILURES - 1)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='RESTORE_MISSING\n', stderr=''))

  def crash(*a, **k):
    raise KeyboardInterrupt('killed during the release')
  monkeypatch.setattr(t, 'release', crash)
  with pytest.raises(KeyboardInterrupt):
    t.drive(p)
  saved = json.loads(sweep.STATE_PATH.read_text())
  assert saved['runs'][NAME]['status'] == 'HELD' and saved['restore']['failures'] == cd.MAX_RESTORE_FAILURES
  assert cd.Trainer(iso.ctx).held()   # and a restart stays held


def test_finish_grace_covers_a_worker_read_between_exit_and_exit_code(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  p['attempt']['progress_at'] = time.time()
  outs = [dict(progress=dict(optimizer_step=1414), tracked=dict(exit_code=None), active=True) for _ in range(8)]
  outs[0].update(active=False)                     # tracked exit code not written yet, unit already gone
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('failed an attempt that is finishing'))
  t.check_train(p)
  assert t.state['runs'][NAME]['status'] == 'PLACED'


# ------------------------------------------------------------------------------------------------ Codex review 8 fixes
def test_every_clone_check_is_followed_by_staging(iso, monkeypatch):
  t = trainer(iso)
  calls = []
  monkeypatch.setattr(sweep.Supervisor, 'ensure_src', lambda self, pl: calls.append('clone check'))
  monkeypatch.setattr(t, 'stage_inputs', lambda pl: calls.append('stage'))
  t.ensure_src(placement())                      # what supervisor.start_train calls just before it dispatches
  assert calls == ['clone check', 'stage']


def test_the_restore_marker_carries_the_recipe_digest(gcs):
  gcs.full_source()
  assert gcs.run('--tag', 'aaaa', SRC, DEST, '2424')[1].startswith('RESTORE_READY copied')
  assert json.loads((gcs.root / DEST[5:] / 'cooldown-restore.json').read_text())['tag'] == 'aaaa'
  assert gcs.run('--tag', 'aaaa', '--check', SRC, DEST, '2424') == (0, 'RESTORE_READY')
  code, line = gcs.run('--tag', 'bbbb', '--check', SRC, DEST, '2424')   # a branch started with another recipe
  assert code == 3 and line.startswith('RESTORE_FATAL') and 'not this restore' in line
  assert gcs.run('--tag', 'bbbb', '--cancel', '/nonexistent', SRC, DEST, '2424')[1].startswith('RESTORE_FATAL')


def test_restore_commands_pass_the_recipe_digest(iso):
  t = trainer(iso)
  digest = iso.ctx.plan_record()['run_sha256']
  check = shlex.split(t.restore_check_command())
  assert check[2:6] == ['--tag', digest, '--check', iso.ctx.restore_source] and check[-2:] == [iso.ctx.dest_root, '2424']
  assert digest == iso.ctx.run_sha256() and len(digest) == 64
  changed = cd.Context(iso.ctx.recipe, iso.ctx.recipe_bytes, dict(iso.ctx.code, **{'cooldown_schedule.py': b'# edited'}))
  assert changed.run_sha256() != digest                                 # the training code is part of the run
  same = cd.Context(iso.ctx.recipe, iso.ctx.recipe_bytes, dict(iso.ctx.code, **{'restore_checkpoint.py': b'# edited'}))
  assert same.run_sha256() == digest                                    # the copy script is infrastructure


def test_the_last_deadline_failure_keeps_an_orphan_for_an_unconfirmed_copy(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='WAIT_PREPARE', phase_at=time.time() - cd.PHASE_DEADLINE - 1)
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a3', log='/x.log', failures=cd.MAX_RESTORE_FAILURES - 1)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=('RESTORE_MISSING' if '--check' in c else '') + '\n', stderr=''))   # stops never confirmed
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.drive(p)
  assert t.held() and t.state['restore']['status'] == 'FAILED' and [o['session'] for o in t.state['orphans']] == ['sess']


def test_copies_cut_short_by_lost_slices_are_bounded(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess(
      [], 0, stdout=('RESTORE_MISSING' if '--check' in c else 'e4bcool-restore' if 'systemd-run' in c else '') + '\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  for i in range(cd.MAX_RESTORE_INTERRUPTIONS + 1):
    p = placement()
    p.update(session=f's{i}', phase='WAIT_PREPARE')
    t.state['placements'][p['session']] = p
    t.restore_step(p)             # the previous slice vanished mid-copy; this one starts another copy
    if t.held():
      break
  assert t.held() and t.state['restore']['interrupted'] == cd.MAX_RESTORE_INTERRUPTIONS and t.state['restore']['failures'] == 0


# ------------------------------------------------------------------------------------------------ Codex review 9 fixes
def test_a_held_restore_still_counts_as_a_possible_writer(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a1', log='/x.log',
                            check_failures=cd.MAX_CHECK_FAILURES - 1)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired('ssh', 120)))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.restore_step(p)                                  # the 15th unanswered check: FAILED and held, worker 0 unreachable
  assert t.held() and t.state['restore']['status'] == 'FAILED' and [o['session'] for o in t.state['orphans']] == ['sess']


def test_a_held_run_keeps_running_while_an_orphan_is_unresolved(iso, monkeypatch):
  t = trainer(iso)
  t.state['runs'][NAME].update(status='HELD', held=dict(at=1, why='test'))
  t.keep_orphan(placement(), 'unconfirmed copy')
  ticks = []
  monkeypatch.setattr(t, 'require_active', lambda: 'ACTIVE')

  def tick():
    ticks.append(1)
    if len(ticks) == 2:
      t.state['orphans'] = []                        # resolved on the second tick
  monkeypatch.setattr(t, 'tick', tick)
  monkeypatch.setattr(cd.time, 'sleep', lambda s: None)
  assert t.run_training() == 'held' and len(ticks) == 2


def test_all_workers_out_with_an_exit_code_not_yet_written_waits(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  p['attempt']['progress_at'] = time.time()
  outs = [dict(progress=dict(optimizer_step=1414), tracked=dict(exit_code=0), active=False) for _ in range(8)]
  outs[5]['tracked'] = dict(exit_code=None)          # read just before its wrapper wrote 0
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('a clean final save sent through recovery'))
  monkeypatch.setattr(t, 'finish_run', lambda *a, **k: pytest.fail('finished before every exit code was in'))
  t.check_train(p)
  assert t.state['runs'][NAME]['status'] == 'PLACED'


# ------------------------------------------------------------------------------------------------ Codex review 10 fixes
def test_an_unreadable_unit_state_is_not_a_stopped_copy(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  t.state['placements']['sess'] = p
  t.state['restore'].update(status='RUNNING', session='sess', unit_session='sess', attempt='a1', log='/x.log', failures=2)
  sent = []

  def ssh(pl, c, w, **k):
    sent.append(c)
    return subprocess.CompletedProcess([], 0, stdout=('RESTORE_MISSING' if '--check' in c else 'UNKNOWN') + '\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  assert t.restore_step(p) is False
  r = t.state['restore']
  assert r['unit_session'] == 'sess' and r['failures'] == 2 and r['check_failures'] == 1 and not t.held()
  probe = sent[-1]
  assert 'systemctl show -p ActiveState' in probe and 'inactive|failed) echo "STOPPED' in probe and 'echo UNKNOWN' in probe


def test_a_lost_exit_code_after_the_grace_goes_to_the_finish_checks(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  p['attempt'].update(progress_at=time.time(), exit0_since=time.time() - cd.FINISH_GRACE - 1)
  outs = [dict(progress=dict(optimizer_step=1414), tracked=dict(exit_code=0), active=False) for _ in range(8)]
  outs[2]['tracked'] = None                        # its wrapper died before writing anything
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('a committed finish sent through recovery'))
  finished = []
  monkeypatch.setattr(t, 'finish_run', lambda pl: finished.append(pl['session']))
  t.check_train(p)
  assert finished == ['sess']


def test_a_paused_experiment_keeps_chasing_orphans(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: {cd.EXP: 'PAUSED'})
  t.keep_orphan(placement(), 'unconfirmed')
  assert t.require_active() == 'PAUSED'
  t.state['orphans'] = []
  with pytest.raises(SystemExit):
    t.require_active()


# ------------------------------------------------------------------------------------------------ Codex review 11 fixes
@pytest.mark.parametrize('state', ['STOPPING', 'DELETING', 'REPAIRING'])
def test_transitional_node_states_keep_the_orphan(iso, monkeypatch, state):
  t = trainer(iso)
  t.keep_orphan(placement(), 'test')
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='n1', state=state))
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='\n', stderr=''))
  t.chase_orphans()
  assert t.state['orphans']
  p = placement()
  p['session'] = 's2'
  assert t.node_may_live(p)


def test_a_bus_error_on_a_live_worker_is_not_a_dead_worker(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1300] * 8)
  t.state['runs'][NAME].update(step=1300)
  p['attempt']['progress_at'] = time.time()
  outs = [dict(progress=dict(optimizer_step=1300), tracked=dict(exit_code=None, heartbeat=time.time() - 10), active=True)
          for _ in range(8)]
  outs[0]['active'] = False                       # is-active failed on a bus error; the wrapper still beats
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('a live worker treated as dead'))
  t.check_train(p)
  outs[0]['tracked'] = dict(exit_code=None, heartbeat=time.time() - cd.HEARTBEAT_FRESH - 5)   # stopped beating: dead
  failed = []
  monkeypatch.setattr(t, 'fail_attempt', lambda pl, why, oom=False: failed.append(why))
  t.check_train(p)
  assert failed


# ------------------------------------------------------------------------------------------------ Codex review 12 fixes
def test_heartbeat_age_is_taken_at_the_start_of_the_poll(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1300] * 8)
  t.state['runs'][NAME].update(step=1300)
  p['attempt']['progress_at'] = time.time()
  clock = {'now': 1000.0}
  monkeypatch.setattr(cd.time, 'time', lambda: clock['now'])
  outs = [dict(progress=dict(optimizer_step=1300), tracked=dict(exit_code=None, heartbeat=985.0), active=True) for _ in range(8)]
  outs[0]['active'] = False

  def slow_poll(self, pl):
    clock['now'] += 112                            # the other hosts answer slowly
    return [dict(o) for o in outs]
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', slow_poll)
  assert t.poll_train(p)[0]['active'] is None      # 15 s old when the poll began: alive


def test_one_host_timing_out_keeps_the_other_hosts_answers(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'u{w}' for w in range(8)], layout='fsdp32-pdbs2', start_step=1212,
                                                 started_at=0, progress_at=time.time()))

  def ssh(pl, command, worker, **kw):
    if worker == 7:
      raise subprocess.TimeoutExpired('ssh', 120)
    out = dict(progress=None, tracked=dict(exit_code=1 if worker == 0 else None, heartbeat=None), restore=None,
               active=worker != 0, tail='RuntimeError: SFT_COOLDOWN_FATAL x' if worker == 0 else None)
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(out) + '\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  outs = t.poll_train(p)
  assert outs[0]['tracked']['exit_code'] == 1 and 'SFT_COOLDOWN_FATAL' in outs[0]['tail'] and 'ssh_error' in outs[7]
  assert sweep.per_host is not None and sweep.per_host.__name__ != 'per_host_tolerant'   # restored after the poll


def test_a_gone_slice_is_released_without_ssh(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=[f'u{w}' for w in range(8)], layout='fsdp32-pdbs2', start_step=1212,
                                                 started_at=0, progress_at=0))
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='n1', state='PREEMPTED'))
  monkeypatch.setattr(sweep, 'ssh', lambda *a, **k: pytest.fail('SSH to a preempted slice'))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.release(p, 'slice gone or replaced')
  assert p['phase'] == 'RELEASING' and not t.state['orphans']


# ------------------------------------------------------------------------------------------------ Codex review 13 fix
def test_an_unreachable_host_takes_the_reachable_hosts_step(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1300] * 8)
  t.state['runs'][NAME].update(step=1300)
  p['attempt']['progress_at'] = time.time() - 60
  outs = [dict(progress=dict(optimizer_step=1305), tracked=dict(exit_code=None, heartbeat=time.time()), active=True)
          for _ in range(7)] + [dict(ssh_error='TimeoutExpired: ssh')]
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('healthy training read as stalled'))
  t.check_train(p)
  assert t.state['runs'][NAME]['step'] == 1305


def test_a_finish_with_one_host_unreachable_goes_to_the_finish_checks(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  p['attempt'].update(progress_at=time.time(), exit0_since=time.time() - cd.FINISH_GRACE - 1)
  outs = [dict(progress=dict(optimizer_step=1414), tracked=dict(exit_code=0), active=False) for _ in range(7)] + \
         [dict(ssh_error='TimeoutExpired: ssh')]
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  monkeypatch.setattr(t, 'fail_attempt', lambda *a, **k: pytest.fail('a clean finish sent through recovery'))
  finished = []
  monkeypatch.setattr(t, 'finish_run', lambda pl: finished.append(pl['session']))
  t.check_train(p)
  assert finished == ['sess']


# ------------------------------------------------------------------------------------------------ Codex review 14 fixes
def test_the_final_checkpoint_check_falls_back_to_another_host(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  asked = []

  def ssh(pl, command, worker, **kw):
    if '--committed' in command:
      asked.append(worker)
      if worker == 0:
        raise subprocess.TimeoutExpired('ssh', 300)
      return subprocess.CompletedProcess([], 0, stdout='STEP_COMMITTED\n', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.finish_run(p)
  assert asked == [0, 1] and t.state['runs'][NAME]['status'] == 'DONE'


def test_an_inferred_exit_stops_every_unit_before_the_slice_goes_back(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  t._outs[7]['tracked'] = dict(exit_code=0, note='exit code unknown; finish_run verifies')
  stops = []

  def ssh(pl, command, worker, **kw):
    if '--committed' in command:
      return subprocess.CompletedProcess([], 0, stdout='STEP_COMMITTED\n', stderr='')
    if 'list-units' in command:
      stops.append(worker)
      return subprocess.CompletedProcess([], 0, stdout=('STOPPED' if worker != 7 else '') + '\n', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.finish_run(p)
  assert sorted(stops) == list(range(8)) and t.state['runs'][NAME]['status'] == 'DONE'
  assert [o['session'] for o in t.state['orphans']] == ['sess'] and not t.training_done()   # chased before the eval
  t.state['orphans'][0]['since'] -= cd.ORPHAN_DEADLINE + 1
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='n1', state='READY'))
  t.chase_orphans()
  assert t.state['orphans'] == [] and t.state['finish_unconfirmed'][0]['session'] == 'sess' and not t.held()
  p['closed'] = time.time()                        # the slice's release went through
  assert t.training_done()



# ------------------------------------------------------------------------------------------------ Codex review 15 fix
def test_a_listing_error_on_one_host_does_not_decide_the_final_check(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1414] * 8)
  asked = []

  def ssh(pl, command, worker, **kw):
    if '--committed' in command:
      asked.append(worker)
      out = 'STEP_FAILED listing gs://...: rc=1 503' if worker == 0 else 'STEP_COMMITTED'
      return subprocess.CompletedProcess([], 0, stdout=out + '\n', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='\n', stderr='')
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.finish_run(p)
  assert asked == [0, 1] and t.state['runs'][NAME]['status'] == 'DONE'



# ------------------------------------------------------------------------------------------------ Codex review 16 fixes
def test_a_restart_with_other_training_code_is_refused(iso):
  t = trainer(iso)
  t.save()
  other = cd.Context(iso.ctx.recipe, iso.ctx.recipe_bytes, dict(iso.ctx.code, **{'cooldown_schedule.py': b'# lr changed'}))
  other.source_state = iso.ctx.source_state
  cd.configure_train(other)
  with pytest.raises(ValueError, match='other cooldown settings'):
    cd.Trainer(other)


def test_staging_failures_are_bounded(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(t, 'stage_inputs', lambda pl: (_ for _ in ()).throw(RuntimeError('worker 0 data staging: 403 Forbidden')))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.state['placements']['sess'] = p
  for _ in range(cd.MAX_STAGE_TRIES):
    assert t.stage(p) is False
  assert p['phase'] == 'RELEASING' and not t.held()             # one slice: released after its tries
  i = 0
  while not t.held():                                           # slices lost after 2 tries each, and pre-launch staging
    q = placement()
    q.update(session=f's{i}', phase='WAIT_PREPARE')
    t.state['placements'][q['session']] = q
    t.stage(q)
    with pytest.raises(RuntimeError, match='not launching'):
      monkeypatch.setattr(sweep.Supervisor, 'ensure_src', lambda self, pl: None)
      t.ensure_src(q)
    q['closed'] = time.time()                                   # lost before its fifth try
    i += 1
  assert t.state['stage_failures_in_a_row'] == cd.MAX_STAGE_FAILURES


def test_a_successful_staging_resets_the_count(iso, monkeypatch):
  t = trainer(iso)
  t.state['stage_failures_in_a_row'] = cd.MAX_STAGE_FAILURES - 1
  monkeypatch.setattr(t, 'stage_inputs', lambda pl: None)
  monkeypatch.setattr(t, 'restore_step', lambda pl: False)
  p = placement()
  p['phase'] = 'WAIT_PREPARE'
  t.stage(p)
  assert t.state['stage_failures_in_a_row'] == 0


def test_the_final_update_is_a_save_step(iso):
  t = trainer(iso)
  assert t.extra_env() == {'SFT_SAVE_STEPS': '1414'}



# ------------------------------------------------------------------------------------------------ Codex review 18 fixes
@pytest.mark.parametrize('why', ['setup failed: disk full', 'staging failed 5 times: x'])
def test_a_slice_released_for_setup_or_staging_failure_is_skipped(iso, monkeypatch, why):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'SETUP'
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.release(p, why)
  assert t.state['pool_skip']['rid'] > time.time()


def test_prelaunch_staging_failures_have_their_own_streak(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep.Supervisor, 'ensure_src', lambda self, pl: None)
  monkeypatch.setattr(t, 'stage_inputs', lambda pl: (_ for _ in ()).throw(RuntimeError('403')))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  for i in range(cd.MAX_PRELAUNCH_FAILURES):
    t.staged_ok()                                  # each slice's initial staging succeeded ...
    q = placement()
    q.update(session=f's{i}', phase='READY')
    t.state['placements'][q['session']] = q
    with pytest.raises(RuntimeError, match='not launching'):
      t.ensure_src(q)                              # ... and its pre-launch staging failed
  assert t.held() and t.state['prelaunch_failures_in_a_row'] == cd.MAX_PRELAUNCH_FAILURES



# ------------------------------------------------------------------------------------------------ Codex review 19 fixes
def test_a_failing_prelaunch_clone_check_is_counted(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep.Supervisor, 'ensure_src', lambda self, pl: (_ for _ in ()).throw(RuntimeError('clone c2eeacf: [...]')))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  q = placement()
  q['phase'] = 'READY'
  t.state['placements']['sess'] = q
  with pytest.raises(RuntimeError, match='not launching'):
    t.ensure_src(q)
  assert t.state['prelaunch_failures_in_a_row'] == 1 and t.state['stage_failures_in_a_row'] == 1


def test_a_placement_deadline_skips_the_slot_as_long_as_it_hung(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='SETUP', phase_at=time.time() - cd.PHASE_DEADLINE - 1)
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.drive(p)
  assert p['phase'] == 'RELEASING' and t.state['pool_skip']['rid'] >= time.time() + cd.PHASE_DEADLINE - 5



# ------------------------------------------------------------------------------------------------ Codex review 20 fix
def test_initial_clone_failures_are_counted(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep.Supervisor, 'clone', lambda self, pl: (_ for _ in ()).throw(RuntimeError("clone: ['denied']")))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  p = placement()
  p['phase'] = 'CLONE'
  t.state['placements']['sess'] = p
  for _ in range(cd.MAX_STAGE_TRIES):
    t.clone(p)
  assert p['phase'] == 'RELEASING' and t.state['stage_failures_in_a_row'] == cd.MAX_STAGE_TRIES
  assert t.state['pool_skip']['rid'] > time.time()   # released as "staging failed": skipped for a while



# ------------------------------------------------------------------------------------------------ Codex review 21 fixes
def test_an_agent_error_in_the_clone_phase_is_counted(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep.Supervisor, 'clone', lambda self, pl: (_ for _ in ()).throw(
      subprocess.CalledProcessError(1, ['ssh-add', '-q', 'key'])))
  p = placement()
  p['phase'] = 'CLONE'
  t.state['placements']['sess'] = p
  t.clone(p)
  assert t.state['stage_failures_in_a_row'] == 1 and p['stage_failures'] == 1


def test_eval_skips_a_slot_whose_setup_failed(iso, monkeypatch):
  e = evaluator(iso)
  p = placement(hosts=4, acc='v5p-32')
  p['phase'] = 'SETUP'
  e.state['placements']['sess'] = p
  monkeypatch.setattr(ev.Supervisor, 'release', lambda self, pl, why, **kw: pl.update(phase='RELEASING'))
  e.release(p, "setup failed: ['STOPPED No space left on device']")
  assert e.state['pool_skip']['rid'] > time.time() and p['phase'] == 'RELEASING'



# ------------------------------------------------------------------------------------------------ Codex review 22 fixes
def test_an_agent_error_before_a_launch_is_counted(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep.Supervisor, 'ensure_src', lambda self, pl: (_ for _ in ()).throw(
      subprocess.CalledProcessError(1, ['ssh-add'])))
  q = placement()
  q['phase'] = 'READY'
  t.state['placements']['sess'] = q
  with pytest.raises(RuntimeError, match='not launching'):
    t.ensure_src(q)
  assert t.state['prelaunch_failures_in_a_row'] == 1


def test_refused_launches_are_bounded(iso, monkeypatch):
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  monkeypatch.setattr(t, 'stop_units', lambda pl: True)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='\n', stderr=''))
  monkeypatch.setattr(sweep.Supervisor, 'start_train', lambda self, pl, name: (_ for _ in ()).throw(
      RuntimeError('ssh tpu worker 7 rc=1: Failed to start transient service unit')))
  i = 0
  while not t.held():
    p = placement()
    p.update(session=f's{i}', resource_id=f'r{i}', phase='READY')
    t.state['placements'][p['session']] = p
    for _ in range(cd.MAX_LAUNCH_TRIES):
      if t.held() or p['phase'] == 'RELEASING':
        break
      with pytest.raises(RuntimeError):
        t.start_train(p, NAME)
    if not t.held():
      assert p['phase'] == 'RELEASING' and t.state['pool_skip'][p['resource_id']] > time.time()
    i += 1
  assert t.state['launch_failures_in_a_row'] == cd.MAX_LAUNCH_FAILURES


# ------------------------------------------------------------------------------------------------ Codex review 23 fixes
def test_launch_preflight_failures_are_counted(iso, monkeypatch):
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  monkeypatch.setattr(t, 'stop_units', lambda pl: False)        # earlier units never confirmed stopped
  p = placement()
  t.state['placements']['sess'] = p
  with pytest.raises(RuntimeError, match='not confirmed stopped'):
    t.start_train(p, NAME)
  assert p['launch_failures'] == 1 and t.state['launch_failures_in_a_row'] == 1


def test_a_recorded_launch_resets_the_launch_streak_even_after_a_crash(iso, monkeypatch):
  t = trainer(iso)
  t.state['launch_failures_in_a_row'] = 5
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=['u'] * 8), polled_at=time.time())   # saved by the base
  t.state['placements']['sess'] = p
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.drive(p)
  assert t.state['launch_failures_in_a_row'] == 0


def test_setup_dispatch_errors_are_counted(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p['phase'] = 'SETUP'                             # not dispatched yet (e.g. after a restart): setup_status dispatches
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep.Supervisor, 'start_setup', lambda self, pl: (_ for _ in ()).throw(RuntimeError('systemd-run rc=1')))
  monkeypatch.setattr(sweep.Supervisor, 'setup_status', lambda self, pl: pytest.fail('polled an undispatched setup'))
  assert t.setup_status(p) == ['RUNNING setup dispatch failed; retrying'] * 8
  assert p['stage_failures'] == 1 and t.state['stage_failures_in_a_row'] == 1 and not p.get('setup_started')
  monkeypatch.setattr(sweep.Supervisor, 'setup_status', lambda self, pl: (_ for _ in ()).throw(RuntimeError('ssh rc=255')))
  p['setup_started'] = True                        # dispatched; the status poll fails
  t.setup_status(p)
  assert p['stage_failures'] == 2


def test_unproductive_placements_hold_the_run(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  for i in range(cd.MAX_UNPRODUCTIVE_PLACEMENTS):
    p = placement()
    p.update(session=f's{i}', resource_id=f'r{i}', phase='READY', progress_mark=dict(step=1212, restore='READY'))
    t.state['placements'][p['session']] = p
    t.state['runs'][NAME]['step'] = 1212
    t.state['restore']['status'] = 'READY'
    assert not t.held()
    t.release(p, 'READY over 3 h')
  assert t.held() and 'without progress' in t.state['runs'][NAME]['held']['why']


def test_progress_or_slice_loss_does_not_count_as_unproductive(iso, monkeypatch):
  t = trainer(iso)
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: None)
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.state['unproductive_placements'] = 2
  p = placement()
  p.update(phase='READY', progress_mark=dict(step=1212, restore='READY'))
  t.state['placements']['sess'] = p
  t.release(p, 'slice gone or replaced')               # a lost slice: not counted
  assert t.state['unproductive_placements'] == 2 and not t.held()
  q = placement()
  q.update(session='s2', phase='TRAIN', progress_mark=dict(step=1212, restore='READY'))
  t.state['placements']['s2'] = q
  q['trained_step'] = 1240                             # its workers trained during the placement
  t.release(q, 'READY over 3 h')
  assert t.state['unproductive_placements'] == 0



# ------------------------------------------------------------------------------------------------ Codex review 24 fixes
@pytest.mark.parametrize('why, counted', [('UNHEALTHY_MAINTENANCE for 21 min', False), ('slice gone or replaced', False),
                                          ('lifecycle PAUSED', False), ('held: x', False), ('READY over 3 h', True),
                                          ('setup failed: x', True), ('staging failed 5 times: x', True),
                                          ('3 failures without progress on instance 1', True)])
def test_the_backstop_counts_only_own_failures(why, counted):
  assert cd.Trainer.own_failure(why) is counted


def test_progress_before_a_closed_claim_resets_the_backstop(iso, monkeypatch):
  t = trainer(iso)
  t.state['unproductive_placements'] = 2
  p = placement()
  p.update(phase='TRAIN', progress_mark=dict(step=1212, restore='READY'))
  t.state['placements']['sess'] = p
  p['trained_step'] = 1232                             # its workers trained before Jobman ended the claim
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='LOST'))
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  t.observe(p, 'RUNNING', phase='TRAIN')
  assert p['phase'] == 'CLOSED' and t.state['unproductive_placements'] == 0


def test_an_eval_launch_that_fails_before_its_attempt_is_charged(iso, monkeypatch):
  e = evaluator(iso)
  (cd.RUN_DIR / 'supervisor-state.json').write_text(json.dumps(done_state(iso.ctx)))
  p = placement(hosts=4, acc='v5p-32')
  e.state['placements']['sess'] = p
  monkeypatch.setattr(ev.Supervisor, 'stage', lambda self, pl: None)
  monkeypatch.setattr(e, 'engine_env', lambda *a: (_ for _ in ()).throw(RuntimeError('env')))   # fails after staging
  for i in range(sweep.MAX_EVAL_FAILURES):
    with pytest.raises(RuntimeError):
      e.start_eval(p, NAME)
  entry = e.state['evals'][NAME]
  assert entry['failures'] == sweep.MAX_EVAL_FAILURES and entry['status'] == 'FAILED' and e.failed_labels() == [NAME]



# ------------------------------------------------------------------------------------------------ Codex review 25 fixes
def test_eval_staging_failures_release_the_slice_and_charge_the_label(iso, monkeypatch):
  e = evaluator(iso)
  monkeypatch.setattr(ev.Supervisor, 'stage', lambda self, pl: (_ for _ in ()).throw(RuntimeError('No space left on device')))
  released = []
  monkeypatch.setattr(ev.Supervisor, 'release', lambda self, pl, why, **kw: released.append(why) or pl.update(phase='RELEASING'))
  for i in range(sweep.MAX_EVAL_FAILURES):
    p = placement(hosts=4, acc='v5p-32')
    p.update(session=f's{i}', resource_id=f'r{i}', phase='WAIT_PREPARE')
    e.state['placements'][p['session']] = p
    for _ in range(cd.MAX_STAGE_TRIES):
      if p['phase'] == 'RELEASING':
        break
      with pytest.raises(RuntimeError):
        e.stage(p)                                 # what the base drive calls in WAIT_PREPARE
    assert p['phase'] == 'RELEASING' and e.state['pool_skip'][p['resource_id']] > time.time()
  assert e.state['evals'][NAME]['status'] == 'FAILED' and len(released) == sweep.MAX_EVAL_FAILURES


def test_a_claim_lost_at_its_first_observation_does_not_reset_the_backstop(iso, monkeypatch):
  t = trainer(iso)
  t.state['unproductive_placements'] = 2
  t.state['runs'][NAME]['step'] = 1212
  p = placement()
  p['phase'] = 'CLONE'                             # no progress mark yet: supervisor.claim observes before it is set
  t.state['placements']['sess'] = p
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='LOST'))
  monkeypatch.setattr(sweep, 'ssh', lambda pl, c, w, **k: subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr=''))
  t.observe(p, 'RUNNING', phase='CLONE')
  assert t.state['unproductive_placements'] == 2



# ------------------------------------------------------------------------------------------------ Codex review 26 fixes
def test_eval_host_setup_failures_reach_eval_failed(iso, monkeypatch):
  e = evaluator(iso)
  monkeypatch.setattr(ev.Supervisor, 'release', lambda self, pl, why, **kw: pl.update(phase='RELEASING'))
  for i in range(sweep.MAX_EVAL_FAILURES):
    p = placement(hosts=4, acc='v5p-32')
    p.update(session=f's{i}', resource_id=f'r{i}', phase='SETUP')
    e.state['placements'][p['session']] = p
    e.release(p, "setup failed: ['STOPPED pip: network unreachable']")
  assert e.state['evals'][NAME]['status'] == 'FAILED' and e.state['evals'][NAME]['failures'] == sweep.MAX_EVAL_FAILURES


def test_the_preset_restored_step_is_not_progress(iso):
  t = trainer(iso)
  t.state['restore']['status'] = 'READY'
  p = placement()
  p['progress_mark'] = dict(step=0, restore='READY')   # the copy finished on an earlier slice
  t.state['runs'][NAME]['step'] = 1212                 # start_train's preset before a launch that never ran
  assert not t.progressed(p)
  t.state['runs'][NAME]['step'] = 1220                 # a restore record from an earlier slice's save: not this placement's
  assert not t.progressed(p)
  p['trained_step'] = 1213                             # this placement's workers trained an update
  assert t.progressed(p)


def test_eval_setup_deadline_releases_also_charge_the_label(iso, monkeypatch):
  e = evaluator(iso)
  monkeypatch.setattr(ev.Supervisor, 'release', lambda self, pl, why, **kw: pl.update(phase='RELEASING'))
  p = placement(hosts=4, acc='v5p-32')
  p['phase'] = 'SETUP'
  e.state['placements']['sess'] = p
  e.release(p, 'SETUP exceeded setup deadline', immediate=True)
  assert e.state['evals'][NAME]['failures'] == 1 and e.state['pool_skip']['rid'] > time.time()



# ------------------------------------------------------------------------------------------------ Codex review 27 fix
def test_poll_records_the_updates_this_placement_trained(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  run_with_outs(t, p, [1212] * 8)
  outs = [dict(restore=dict(restored_optimizer_step=1220), tracked=dict(exit_code=None, heartbeat=time.time()), active=True)
          for _ in range(8)]
  monkeypatch.setattr(sweep.Supervisor, 'poll_train', lambda self, pl: [dict(o) for o in outs])
  t.poll_train(p)
  assert p.get('trained_step', 0) == 0                 # restored only
  for o in outs:
    o['progress'] = dict(optimizer_step=1221)
  t.poll_train(p)
  assert p['trained_step'] == 1221



# ------------------------------------------------------------------------------------------------ Codex review 28 fixes
def test_the_run_digest_covers_the_resolved_launch_config(iso, monkeypatch):
  digest = iso.ctx.run_sha256()
  layouts = json.loads(json.dumps(sweep.LAYOUTS))
  layouts['v5p-64'][0].update(ici_fsdp_parallelism=16, ici_tensor_parallelism=2)   # same name, another layout
  monkeypatch.setattr(sweep, 'LAYOUTS', layouts)
  assert cd.load_context().run_sha256() != digest
  monkeypatch.setattr(sweep, 'LAYOUTS', json.loads((EXP_DIR / 'sft/sweep.json').read_text())['layouts'])
  monkeypatch.setattr(sweep, 'SWEEP', dict(sweep.SWEEP, prefix='gs://rebecca_east5/elsewhere'))
  assert cd.load_context().run_sha256() != digest


def test_a_restart_after_everything_is_done_exits_cleanly(iso, monkeypatch):
  t = trainer(iso)
  t.state['runs'][NAME].update(status='DONE', step=1414, updates=1414, mpu=2)
  t.save()
  cd.configure_eval(iso.ctx)
  e = cd.Evaluator(iso.ctx)
  e.state['evals'][NAME].update(status='DONE')
  e.save()
  monkeypatch.setattr(cd, 'load_context', lambda: iso.ctx)
  monkeypatch.setattr(cd, 'acquire_lock', lambda path: None)
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: {cd.EXP: 'COMPLETED'} if op == 'lifecycles' else pytest.fail(op))
  monkeypatch.setattr(sys, 'argv', ['cooldown.py', 'run'])
  cd.main()                                        # no SystemExit(2)
  assert json.loads(sweep.STATUS_PATH.read_text())['lifecycle'] == 'COMPLETED'



# ------------------------------------------------------------------------------------------------ Codex review 29 fixes
def test_the_gate_refuses_a_layout_that_differs_from_the_pinned_one(iso, monkeypatch):
  assert cd.pinned_layout() == iso.ctx.layout
  assert cd.source_gate(iso.ctx)[0] is True
  layouts = json.loads(json.dumps(sweep.LAYOUTS))
  layouts['v5p-64'][0].update(ici_fsdp_parallelism=16, ici_tensor_parallelism=2)   # same name, hosts and microbatching
  monkeypatch.setattr(sweep, 'LAYOUTS', layouts)
  ctx = cd.load_context()
  ctx.source_state = iso.ctx.source_state
  ok, note = cd.source_gate(ctx)
  assert not ok and note.startswith('REFUSED') and 'mesh' in note


def test_a_restart_after_done_sets_jobman_completed(iso, monkeypatch):
  t = trainer(iso)
  t.state['runs'][NAME].update(status='DONE', step=1414, updates=1414, mpu=2)
  t.save()
  cd.configure_eval(iso.ctx)
  e = cd.Evaluator(iso.ctx)
  e.state['evals'][NAME].update(status='DONE')
  e.save()
  calls = []

  def jobman(op, **kw):
    calls.append((op, kw.get('state')))
    return {cd.EXP: 'ACTIVE'} if op == 'lifecycles' else {}
  monkeypatch.setattr(cd, 'load_context', lambda: iso.ctx)
  monkeypatch.setattr(cd, 'acquire_lock', lambda path: None)
  monkeypatch.setattr(sweep, 'jobman', jobman)
  monkeypatch.setattr(sys, 'argv', ['cooldown.py', 'run'])
  cd.main()
  assert ('lifecycle', 'COMPLETED') in calls and json.loads(sweep.STATUS_PATH.read_text())['lifecycle'] == 'COMPLETED'



def test_the_gate_only_reads_the_source_state(iso):
  """On a copy (the live file is rewritten by the sweep's own unit): the gate leaves its bytes and time untouched."""
  before = iso.ctx.source_state.read_bytes()
  mtime = iso.ctx.source_state.stat().st_mtime_ns
  cd.source_gate(iso.ctx)
  assert iso.ctx.source_state.read_bytes() == before and iso.ctx.source_state.stat().st_mtime_ns == mtime


# ------------------------------------------------------------------------------------------------ Codex review 30 fix
def test_central_reservations_of_inactive_experiments_do_not_block(iso, monkeypatch):
  t = trainer(iso)
  answers = dict(lifecycles={'paused-exp': 'PAUSED', 'active-exp': 'ACTIVE'})
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: answers[op])
  seen = []
  monkeypatch.setattr(sweep.Supervisor, 'probe_slot',
                      lambda self, rid, acc, central, allowed: seen.append(dict(central)) or (dict(zone='us-east5-a'), 'n'))
  t.probe_slot('rid', 'v5p-64', {'tpu-a': 'paused-exp', 'tpu-b': 'active-exp', 'tpu-c': cd.EXP, 'tpu-d': 'no-row'}, set())
  assert seen == [{'tpu-b': 'active-exp', 'tpu-c': cd.EXP, 'tpu-d': 'no-row'}]   # a PAUSED owner's reservation is stale



# ------------------------------------------------------------------------------------------------ Codex review 31 fix
def test_a_reservation_that_became_active_is_rechecked_at_claim(iso, monkeypatch):
  t = trainer(iso)
  answers = dict(central_reservations={'tpu-x': 'other-exp'}, lifecycles={'other-exp': 'ACTIVE'})
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: answers[op])
  monkeypatch.setattr(sweep.Supervisor, 'claim', lambda *a: pytest.fail('claimed a slot reserved for an ACTIVE experiment'))
  with pytest.raises(RuntimeError, match='jobman claim failed: central reservation'):
    t.claim('rx', dict(zone='us-east5-a', tpu_name='tpu-x'), 'n', 'v5p-64', [])
  answers['lifecycles'] = {'other-exp': 'PAUSED'}
  claimed = []
  monkeypatch.setattr(sweep.Supervisor, 'claim', lambda self, *a: claimed.append(a[0]))
  t.claim('rx', dict(zone='us-east5-a', tpu_name='tpu-x'), 'n', 'v5p-64', [])
  assert claimed == ['rx']



# ------------------------------------------------------------------------------------------------ Codex review 32 fixes
def test_the_gate_refuses_another_tokenizer_revision_or_base(iso, monkeypatch):
  assert cd.source_gate(iso.ctx)[0] is True
  for key, value in (('model_revision', 'f' * 40), ('base_checkpoint', 'gs://rebecca_east5/other-base')):
    monkeypatch.setattr(sweep, 'SWEEP', dict(json.loads((EXP_DIR / 'sft/sweep.json').read_text()), **{key: value}))
    ok, note = cd.source_gate(iso.ctx)
    assert not ok and note.startswith('REFUSED') and key in note


def test_an_eval_launch_error_after_the_attempt_is_charged(iso, monkeypatch):
  e = evaluator(iso)
  p = placement(hosts=4, acc='v5p-32')
  e.state['placements']['sess'] = p
  e.state['evals'][NAME]['status'] = 'PLACED'

  def base_start_eval(self, pl, label):
    pl['attempt'] = dict(id='a', units=[['u'] * 4] * 4, kind='eval', started_at=time.time(), log='/x/run-a')
    raise OSError(11, 'Resource temporarily unavailable')   # spawning gcloud during the dispatch
  monkeypatch.setattr(ev.Supervisor, 'start_eval', base_start_eval)
  failed = []
  monkeypatch.setattr(e, 'fail_eval', lambda pl, why: failed.append(why))
  assert e.start_eval(p, NAME) is None
  assert failed and 'Resource temporarily unavailable' in failed[0]



# ------------------------------------------------------------------------------------------------ Codex review 33 fixes
@pytest.mark.parametrize('change', [dict(gradient_clipping_threshold=0.5), dict(adam=dict(b1=0.9, b2=0.9, eps=1e-08, weight_decay=0.0)),
                                    dict(global_batch_size=64), dict(max_length=8192)])
def test_the_gate_refuses_a_recipe_that_differs_from_the_source_recipe(iso, change):
  assert cd.source_gate(iso.ctx)[0] is True
  ctx = cd.Context(dict(json.loads(json.dumps(RECIPE)), **change))
  ctx.source_state = iso.ctx.source_state
  ok, note = cd.source_gate(ctx)
  assert not ok and note.startswith('REFUSED')


def test_an_eval_cleanup_that_fails_too_charges_and_releases(iso, monkeypatch):
  e = evaluator(iso)
  p = placement(hosts=4, acc='v5p-32')
  e.state['placements']['sess'] = p
  e.state['evals'][NAME]['status'] = 'PLACED'

  def base_start_eval(self, pl, label):
    pl.update(eval=label, attempt=dict(id='a', units=[['u'] * 4] * 4, kind='eval', started_at=time.time(), log='/x/run-a'))
    raise OSError(11, 'Resource temporarily unavailable')
  monkeypatch.setattr(ev.Supervisor, 'start_eval', base_start_eval)
  monkeypatch.setattr(sweep, 'ssh', lambda *a, **k: (_ for _ in ()).throw(OSError(11, 'Resource temporarily unavailable')))
  monkeypatch.setattr(e, 'observe', lambda *a, **k: {})
  assert e.start_eval(p, NAME) is None
  entry = e.state['evals'][NAME]
  assert p['phase'] == 'DRAINING' and p['eval_failure'].startswith('launch: BlockingIOError')   # eval_60k's drain path
  p['phase_at'] -= ev.DRAIN_DEADLINE + 1                                                       # engines never confirmed
  e.drive(p)
  assert entry['failures'] == 1 and entry['status'] == 'PENDING' and p['phase'] == 'RELEASING'
  assert [o['eval'] for o in e.state['orphans']] == [NAME]



# ------------------------------------------------------------------------------------------------ Codex review 34 fixes
def test_a_stop_whose_fan_out_fails_is_unconfirmed_and_keeps_an_orphan(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=['u'] * 8, layout='fsdp32-pdbs2', start_step=1212, started_at=0,
                                                 progress_at=0))
  t.state['placements']['sess'] = p
  t.state['runs'][NAME]['status'] = 'PLACED'
  monkeypatch.setattr(sweep, 'per_host', lambda pl, fn: (_ for _ in ()).throw(RuntimeError("can't start new thread")))
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kw: dict(state='LOST'))
  t.observe(p, 'RUNNING', phase='TRAIN')
  assert p['phase'] == 'CLOSED' and [o['session'] for o in t.state['orphans']] == ['sess'] and not t.wants_slot()


def test_an_expired_eval_with_failing_cleanup_is_charged_and_let_go(iso, monkeypatch):
  e = evaluator(iso)
  p = placement(hosts=4, acc='v5p-32')
  p.update(phase='EVAL', eval=NAME, attempt=dict(id='a', units=[['u'] * 4] * 4, kind='eval', started_at=time.time() - 5 * 3600,
                                                 log='/x/run-a'))
  e.state['placements']['sess'] = p
  e.state['evals'][NAME].update(status='PLACED', session='sess')
  monkeypatch.setattr(sweep, 'ssh', lambda *a, **k: (_ for _ in ()).throw(OSError(11, 'Resource temporarily unavailable')))
  monkeypatch.setattr(e, 'observe', lambda *a, **k: {})
  e.drive(p)
  entry = e.state['evals'][NAME]
  assert entry['failures'] == 1 and p['phase'] in ('RELEASING', 'DRAINING')



# ------------------------------------------------------------------------------------------------ Codex review 35 fix
def test_a_stalled_attempt_is_failed_even_when_host_fan_out_fails(iso, monkeypatch):
  t = trainer(iso)
  p = placement()
  p.update(phase='TRAIN', run=NAME, attempt=dict(id='a', units=['u'] * 8, layout='fsdp32-pdbs2', start_step=1212, started_at=0,
                                                 progress_at=0))
  t.state['placements']['sess'] = p
  t.state['node_failures']['n1'] = dict(count=0, history=[])
  t.state['runs'][NAME].update(status='PLACED', step=1212, updates=1414, mpu=2)
  monkeypatch.setattr(sweep, 'per_host', lambda pl, fn: (_ for _ in ()).throw(RuntimeError("can't start new thread")))
  monkeypatch.setattr(t, 'observe', lambda *a, **k: {})
  t.check_train(p)                                  # stale: the failure path runs to the end
  assert p['phase'] == 'RELEASING' and t.state['orphans'] and t.state['runs'][NAME]['status'] == 'PENDING'
