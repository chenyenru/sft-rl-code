"""The supervisor pins a run to the layout its checkpoint was written under when run_sft.py refuses a restore
(SFT_LAYOUT_MISMATCH; sft/tests/test_resume_layout.py), or holds the run (layout_hold) when the record names no
accelerator here with that layout: the retry is then placed only where the data position holds.
Run: python3 -I -m pytest -q controller/test_resume_pin.py
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
# a private copy of supervisor.py: launchers imported by other tests in this folder rewrite the shared module's LAYOUTS,
# PREFERENCE and RECIPE (their configure())
_spec = importlib.util.spec_from_file_location('supervisor_resume_pin_test', HERE / 'supervisor.py')
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)

GLOBAL = sweep.RECIPE['global_batch_size']


def record(acc, name, rows, hosts, loaded=None, global_batch=GLOBAL):
  """run_sft.py LAYOUT_RECORD for a checkpoint written on acc in layout name."""
  return dict(rows_per_microbatch=rows, rows_loaded_per_microbatch=loaded or rows, microbatches_per_update=global_batch // rows,
              hosts=hosts, global_batch=global_batch, layout=name, devices=loaded or rows, accelerator=acc)


V6E32 = record('v6e-32', 'fsdp32-pdbs1', 32, 8)
PIN_KEYS = ('accelerator', 'layout', 'hosts')


def refusal(checkpoint_layout):
  return dict(run_name='r', worker=0, refused='layout', restored_microbatches=40, checkpoint_layout=checkpoint_layout)


def bare_supervisor(run):
  s = sweep.Supervisor.__new__(sweep.Supervisor)   # no state file, no Jobman
  s.state = dict(runs={'r': run}, placements={}, layout_index={})
  return s


@pytest.fixture
def logs(monkeypatch):
  out = []
  monkeypatch.setattr(sweep, 'log', out.append)
  return out


def test_checkpoint_pin_prefers_the_recorded_accelerator():
  pin = bare_supervisor({}).checkpoint_pin(V6E32)
  assert {k: pin[k] for k in PIN_KEYS} == dict(accelerator='v6e-32', layout='fsdp32-pdbs1', hosts=8)




def test_checkpoint_pin_tells_the_half_batch_layout_apart():
  assert bare_supervisor({}).checkpoint_pin(record('v6e-8', 'fsdp8-pdbs0.5', 4, 1, loaded=8))['accelerator'] == 'v6e-8'
  assert bare_supervisor({}).checkpoint_pin(record('v6e-8', 'fsdp8-pdbs0.5', 4, 1, loaded=4)) is None


@pytest.mark.parametrize('rec', [None, 'fsdp32-pdbs1', dict(V6E32, accelerator=None), dict(V6E32, accelerator=['v6e-32']),
                                 dict(V6E32, accelerator='v5p-32'), dict(V6E32, microbatches_per_update=8),
                                 record('v6e-32', 'fsdp32-pdbs1', 32, 4),
                                 record('v6e-32', 'fsdp32-pdbs1', 32, 8, global_batch=2 * GLOBAL),
                                 record('v6e-32', 'no-such-layout', 32, 8)],
                         ids=['none', 'not-a-dict', 'no-accelerator', 'accelerator-not-a-string', 'accelerator-without-it',
                              'other-mpu', 'other-hosts', 'other-global-batch', 'unknown-layout'])
def test_checkpoint_pin_that_fits_nowhere_is_none(rec):
  assert bare_supervisor({}).checkpoint_pin(rec) is None


def attempt(s, run, acc, hosts, layout, outs, monkeypatch):
  """One check_train poll of a placed attempt whose workers report outs, with the supervisor's own fail_attempt (no ssh;
  each save records the run as it would be persisted)."""
  p = dict(session='s1', run='r', accelerator=acc, hosts=hosts, node_id='n1', tpu_name='t1', phase='TRAIN',
           attempt=dict(id='a1', layout=layout, start_step=0, progress_at=sweep.time.time(), units=['u'] * hosts))
  s.state['placements']['s1'] = p
  s.state.setdefault('node_failures', {}).setdefault('n1', dict(count=0, history=[]))
  saves = []
  monkeypatch.setattr(s, 'poll_train', lambda placement: outs, raising=False)
  monkeypatch.setattr(s, 'merge_loss', lambda *a, **k: 0, raising=False)
  monkeypatch.setattr(s, 'save', lambda: saves.append(dict(run)), raising=False)
  monkeypatch.setattr(sweep, 'ssh', lambda *a, **k: None)
  s.check_train(p)
  return saves


def dead_refusing(rec, hosts):
  return [dict(progress=None, restore=refusal(rec), tracked=dict(exit_code=1), active=w > 0) for w in range(hosts)]


@pytest.mark.parametrize('old_pin', [None, dict(accelerator='v5p-32', layout='fsdp16-pdbs1', hosts=4, at=0)],
                         ids=['unpinned', 'pinned-elsewhere'])
def test_refused_restore_pins_the_run_to_its_checkpoint(monkeypatch, logs, old_pin):
  """A retry on v5p-32 (16 rows per microbatch) refused the v6e-32 checkpoint: the run is pinned to v6e-32, then the
  attempt fails as usual, and only a v6e-32 slice may take it."""
  run = dict(status='PLACED', step=0, updates=468, pin=old_pin)
  s = bare_supervisor(run)
  saves = attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', dead_refusing(V6E32, 4), monkeypatch)
  assert {k: run['pin'][k] for k in PIN_KEYS} == dict(accelerator='v6e-32', layout='fsdp32-pdbs1', hosts=8)
  assert run['step'] == 0 and run['status'] == 'PENDING' and saves[-1]['pin'] == run['pin']
  assert sum('pinned to v6e-32' in x for x in logs) == 1
  assert s.unplaced('v5p-32') == [] and s.unplaced('v6e-32') == ['r'] and s.unplaced('v5p-64') == []
  attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', dead_refusing(V6E32, 4), monkeypatch)
  assert sum('pinned to' in x for x in logs) == 1   # the same refusal seen again does not re-pin


@pytest.mark.parametrize('rec', [None, dict(V6E32, accelerator=None), record('v6e-32', 'no-such-layout', 32, 8)],
                         ids=['null-record', 'no-accelerator', 'unknown-layout'])
@pytest.mark.parametrize('old_pin', [None, dict(accelerator='v5p-32', layout='fsdp16-pdbs1', hosts=4, at=0)],
                         ids=['unpinned', 'pinned'])
def test_refusal_that_fits_nowhere_holds_the_run(monkeypatch, logs, rec, old_pin):
  run = dict(status='PLACED', step=0, updates=468, pin=old_pin)
  s = bare_supervisor(run)
  saves = attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', dead_refusing(rec, 4), monkeypatch)
  assert saves and all(x['status'] == 'HELD' and x['layout_hold'] for x in saves)   # every persisted state holds it
  assert run['held_reason'] == run['layout_hold'] and 'refused' in run['layout_hold'] and run['pin'] == old_pin
  assert sum(x.startswith('ALERT') for x in logs) == 1
  assert s.pending_runs() == [] and s.unplaced() == [] and all(s.unplaced(a) == [] for a in sweep.LAYOUTS)
  run['status'] = 'PENDING'   # a restart that read a state saved between the hold and the failure
  assert s.pending_runs() == []


def test_refusal_seen_before_the_workers_exit_holds_at_once(monkeypatch, logs):
  run = dict(status='PLACED', step=0, updates=468, pin=None)
  s = bare_supervisor(run)
  outs = [dict(progress=None, restore=refusal(None), tracked=None, active=True) for _ in range(4)]
  assert attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', outs, monkeypatch) == [] and run['status'] == 'PLACED'
  assert run['layout_hold']   # kept with the run (saved at the end of the tick) if the slice is lost before the exit


def test_matching_restore_still_pins_on_the_first_step(monkeypatch, logs):
  run = dict(status='PLACED', step=0, updates=468, pin=None)
  s = bare_supervisor(run)
  restore = dict(restored_microbatches=40, restored_optimizer_step=10, layout_check='match')
  assert attempt(s, run, 'v6e-32', 8, 'fsdp32-pdbs1', [dict(restore=restore, active=True)] * 8, monkeypatch) == []
  assert run['status'] == 'PLACED' 
  assert run['step'] == 10 and run['pin']['accelerator'] == 'v6e-32' and 'source' not in run['pin']


OLMICRO = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import supervise_sft as o
o.configure()
s = o.Supervisor.__new__(o.Supervisor)
g = o.sweep.RECIPE['global_batch_size']
pin = s.checkpoint_pin(dict(rows_per_microbatch=32, rows_loaded_per_microbatch=32, microbatches_per_update=g // 32, hosts=8,
                            global_batch=g, layout='fsdp32-pdbs1', devices=32, accelerator='v6e-32'))
print(json.dumps(dict(pin=pin['accelerator'], ok={a: s.compatible(pin, a) for a in ('v6e-32', 'v5p-64', 'v5p-32')})))
'''


def test_olmicro_compatible_widening_keeps_working_with_a_checkpoint_pin():
  """supervise_sft.py (us-east5, every SFT type): a v6e-32 checkpoint pin may still resume on v5p-64's identical layout
  and not on v5p-32's 16-row layout. In a subprocess: configure() rewrites the supervisor module's globals."""
  env = dict(os.environ, OLMICRO_SFT_REGION='us-east5', OLMICRO_SFT_ACCS='v6e-32,v5p-64,v5p-32')
  for k in ('OLMICRO_SFT_RECIPE', 'OLMICRO_SFT_EXPERIMENT', 'OLMICRO_SFT_LRS', 'OLMICRO_SFT_CLAIM_ALLOW', 'OLMICRO_SFT_YIELD_TO'):
    env.pop(k, None)
  sft = HERE.parents[1] / 'olmicro' / 'label-budget' / 'sft'
  out = subprocess.run([sys.executable, '-I', '-c', OLMICRO, str(sft)], env=env, capture_output=True, text=True, timeout=120)
  assert out.returncode == 0, out.stderr[-2000:]
  got = json.loads(out.stdout.strip().splitlines()[-1])
  assert got == dict(pin='v6e-32', ok={'v6e-32': True, 'v5p-64': True, 'v5p-32': False})


def test_a_held_run_whose_slice_is_released_stays_held(monkeypatch, logs):
  """The refusal is seen while the workers still run, then the slice is released (gone) before the exit is seen."""
  run = dict(status='PLACED', step=0, updates=468, pin=None)
  s = bare_supervisor(run)
  outs = [dict(progress=None, restore=refusal(None), tracked=None, active=True) for _ in range(4)]
  attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', outs, monkeypatch)
  s.release(s.state['placements']['s1'], 'slice gone')
  assert run['status'] == 'HELD' and run['held_reason'] == run['layout_hold'] and s.pending_runs() == []


def test_a_refusal_restores_the_checkpoints_microbatches_per_update(monkeypatch, logs):
  run = dict(status='PLACED', step=0, updates=468, pin=None, mpu=8)   # the refused v5p-32 launch set 8
  s = bare_supervisor(run)
  attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', dead_refusing(V6E32, 4), monkeypatch)
  assert run['mpu'] == 4


def test_a_held_run_resolves_no_eval_checkpoint(monkeypatch, logs):
  run = dict(status='PLACED', step=0, updates=468, pin=None, mpu=8)
  s = bare_supervisor(run)
  attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', dead_refusing(dict(V6E32, global_batch=2 * GLOBAL), 4), monkeypatch)
  assert run['status'] == 'HELD' and run['mpu'] is None


def test_tick_marks_a_held_run_that_a_subclass_put_back_as_pending(monkeypatch, logs):
  run = dict(status='PENDING', step=0, updates=468, pin=None, layout_hold='refused')
  s = bare_supervisor(run)
  monkeypatch.setattr(s, 'lifecycle', lambda: 'ACTIVE', raising=False)
  monkeypatch.setattr(s, 'save', lambda: None, raising=False)
  monkeypatch.setattr(s, 'write_status', lambda life: None, raising=False)
  monkeypatch.setattr(s, 'eval_todo', lambda: [], raising=False)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)
  s.tick()
  assert run['status'] == 'HELD' and run['held_reason'] == 'refused'


def test_mpu_from_the_record_is_an_integer(monkeypatch, logs):
  run = dict(status='PLACED', step=0, updates=468, pin=None, mpu=8)
  s = bare_supervisor(run)
  attempt(s, run, 'v5p-32', 4, 'fsdp16-pdbs1', dead_refusing(dict(V6E32, microbatches_per_update=4.0), 4), monkeypatch)
  assert run['mpu'] == 4 and isinstance(run['mpu'], int)
