"""Shared us-east5 pool participation (user 2026-10-22: "Join pool first (SFT > A > B > C)"). CPU only."""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import launch  # noqa: E402  pylint: disable=wrong-import-position

RLVR_CONTROLLER = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py')


def function_ast(path, name):
  fn = next(n for n in ast.walk(ast.parse(Path(path).read_text())) if isinstance(n, ast.FunctionDef) and n.name == name)
  body = [b for b in fn.body if not (isinstance(b, ast.Expr) and isinstance(getattr(b, 'value', None), ast.Constant))]
  return ast.dump(ast.Module(body=body, type_ignores=[])), ast.dump(fn.args)


def test_pool_choice_is_the_rlvr_controllers():
  if not RLVR_CONTROLLER.exists():
    return
  assert function_ast(HERE / 'launch.py', 'pool_choice') == function_ast(RLVR_CONTROLLER, 'pool_choice')
  src = RLVR_CONTROLLER.read_text()
  assert "POOL_FRESH=1800" in src and "POOL_SKIP=600" in src and launch.POOL_FRESH == 1800 and launch.POOL_SKIP == 600
  assert launch.POOL_DIR == RLVR_CONTROLLER.parents[1] / 'pt98k-rlvr-20261020'


def test_priority_sft_first():
  ready = [('v5p64:0', 'v5p-64'), ('v6e32:0', 'v6e-32'), ('v6e64:0', 'v6e-64')]
  alive = {'SFT', 'A', 'B', 'C'}
  now = 1000.0
  usable_rl = ['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32']
  intents = {'SFT': dict(at=now, waiting=True, usable=['v5p-64', 'v5p-32', 'v6e-32'], skip=[]),
             'A': dict(at=now, waiting=True, usable=usable_rl, skip=[])}
  prio = ['SFT', 'A', 'B', 'C']
  assert launch.pool_choice('SFT', prio, intents, ready, now, alive) == 'v5p64:0'
  # A waits while the SFT could use a free slot ...
  assert launch.pool_choice('A', prio, intents, ready, now, alive) is None
  # ... but takes what the SFT cannot use (v6e-64), and anything once the SFT is placed
  assert launch.pool_choice('A', prio, intents, [('v6e64:0', 'v6e-64')], now, alive) == 'v6e64:0'
  placed = dict(intents, SFT=dict(at=now, waiting=False, placed=True, target='v5p64:0'))
  assert launch.pool_choice('A', prio, placed, ready, now, alive) == 'v6e32:0'
  # a stale or dead SFT intent binds nobody
  assert launch.pool_choice('A', prio, intents, ready, now + 1801, alive) == 'v5p64:0'
  assert launch.pool_choice('A', prio, intents, ready, now, alive - {'SFT'}) == 'v5p64:0'


def test_joins_the_pool_only_when_pool_json_lists_this_run(tmp_path, monkeypatch):
  monkeypatch.setattr(launch, 'POOL_FILE', tmp_path / 'pool.json')
  assert not launch.pool_member()  # missing file
  base = dict(priority=['A', 'B', 'C'], runs=dict(A=dict(experiment='a', unit='a.service')), members=['x:0'])
  (tmp_path / 'pool.json').write_text(json.dumps(base))
  assert not launch.pool_member() and launch.pool_experiments() == set()
  base['runs']['SFT'] = dict(experiment=launch.EXPERIMENT_ID, unit='gemma4-openr1-math-sft-supervisor.service', dir=launch.RUN_DIR)
  (tmp_path / 'pool.json').write_text(json.dumps(base))
  assert not launch.pool_member()  # listed but without a priority
  base['priority'] = ['SFT', 'A', 'B', 'C']
  (tmp_path / 'pool.json').write_text(json.dumps(base))
  assert launch.pool_member() and launch.pool_experiments() == {'a', launch.EXPERIMENT_ID}


def test_usable_accelerators_exclude_failed_layouts_and_never_v6e64(tmp_path, monkeypatch):
  monkeypatch.setattr(launch, 'RUN_DIR', str(tmp_path))
  assert launch.usable_accelerators() == ['v5p-64', 'v5p-32', 'v6e-32']
  (tmp_path / 'launch-state.json').write_text(json.dumps(dict(layout_failed={'v6e-32': dict(reason='guarded')})))
  assert launch.usable_accelerators() == ['v5p-64', 'v5p-32']


def test_data_order_residual_is_per_accelerator(monkeypatch):
  import supervisor  # pylint: disable=import-outside-toplevel
  exp = supervisor.EXPECTED

  class P:
    def __init__(self, text):
      self.stdout = text

  def log(lines):
    return P('\n'.join(f'completed step: {k}, seconds: 1.0, total_weights: {w}, loss: 0.5' for k, w in lines))

  state = dict(accelerator='v5p-64')
  monkeypatch.setattr(supervisor.launch, 'ssh', lambda *a, **k: log([(k, exp[k - 1] + 262144) for k in (1, 2, 3)]))
  assert supervisor.check_data_order(state, {}) is None and state['order_checked_through'] == 3
  state['accelerator'] = 'v5p-32'  # restored on another layout: no filler rows there
  monkeypatch.setattr(supervisor.launch, 'ssh', lambda *a, **k: log([(k, exp[k - 1]) for k in (3, 4, 5)]))
  assert supervisor.check_data_order(state, {}) is None and state['order_residual'] == {'v5p-64': 262144, 'v5p-32': 0}
  monkeypatch.setattr(supervisor.launch, 'ssh', lambda *a, **k: log([(6, exp[6] + 0)]))  # microbatch 6 carrying 7's rows
  assert 'microbatch 6' in (supervisor.check_data_order(state, {}) or '')


def test_cannot_place_publishes_not_waiting_and_failures_skip_the_slot():
  src = (HERE / 'launch.py').read_text()
  assert "publish_intent(waiting=False, usable=[], skip=sorted(skip))" in src  # every layout failed
  assert "publish_intent(waiting=bool(usable), usable=usable, skip=sorted(skip))" in src
  sup = (HERE / 'supervisor.py').read_text()
  assert "state.setdefault('pool_skip', {})[state['resource_id']] = now + launch.POOL_SKIP" in sup  # failed attempt, no progress
  assert 'PRESTART_TRIES = 3' in sup and 'release_slot(args, state' in sup  # stage/setup errors release the slot


def test_setup_probe_is_short_and_a_new_claim_resets_prestart_errors():
  src = (HERE / 'launch.py').read_text()
  assert "ssh(probe, ident, worker=w, check=False, timeout=180)" in src and "return 'SSH_TIMEOUT'" in src
  assert "'units', 'prestart_errors'):" in src and "state['setup_started_at'] = time.time()" in src
  assert 'SETUP_DEADLINE = 3600' in (HERE / 'supervisor.py').read_text()
