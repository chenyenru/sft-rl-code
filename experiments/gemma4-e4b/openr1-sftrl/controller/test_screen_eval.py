"""Offline checks for the screening eval (controller/screen_eval.py)."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen_eval as se  # noqa: E402

base, sweep = se.base, se.sweep
PREFIX = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl'
LENCAP, COOLDOWN = se.MANIFEST_EXPERIMENTS[:2]


def ckpt(run, step):
  return f'{PREFIX}/sft-x/{run}/checkpoints/{step}/model_params'


def sweep_state(**runs):
  """A 26K sweep state: 25,909 rows (202 updates per epoch), the given runs over the defaults."""
  default = {
      'sweep-fp32w-lr3e-5': dict(status='DONE', step=202, updates=202, mpu=4, output='sft-sweep', epochs=1),
      'full-fp32w-lr6e-5': dict(status='DONE', step=606, updates=606, mpu=4, output='sft-full', epochs=3),
      'full-fp32w-const-lr3e-5': dict(status='PLACED', step=1035, updates=1212, mpu=2, output='sft-full', epochs=6),
  }
  default.update(runs)
  return dict(prepare=dict(status='READY', stats=dict(sft=dict(rows=25909))), runs=default, evals={})


def write(path, value):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(value if isinstance(value, str) else json.dumps(value))


def manifest(experiment, **labels):
  return dict(experiment=experiment, updated_at=1.0, labels=labels)


@pytest.fixture
def controller(monkeypatch, tmp_path):
  for name in ('EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE', 'EXPERIMENT_ID', 'RUN_DIR', 'STATE_PATH',
               'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET', 'RUNS', 'eval_labels', 'UNIT', 'RUNTIME', 'PREFERENCE'):
    monkeypatch.setattr(sweep, name, getattr(sweep, name))
  for name in ('EXP', 'LABELS', 'RUN_DIR', 'ACCELERATORS'):
    monkeypatch.setattr(base, name, getattr(base, name))
  monkeypatch.setattr(se, 'STAGED', {})
  monkeypatch.setattr(se, 'SELECTION', [])
  monkeypatch.setattr(se, 'RUN_DIR', tmp_path / 'screen')
  monkeypatch.setattr(se, 'RUNS_DIR', tmp_path / 'runs')
  monkeypatch.setattr(se, 'SWEEP_STATE', tmp_path / 'runs' / 'sweep' / 'supervisor-state.json')

  def unexpected_remote_call(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args}, {kwargs}')

  for name in ('ssh', 'describe', 'jobman', 'gcloud_json'):
    monkeypatch.setattr(sweep, name, unexpected_remote_call)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)
  se.configure()
  write(se.SWEEP_STATE, sweep_state())
  return se.Supervisor()


def math500_rows():
  return [r for r in map(json.loads, se.pinned('benchmarks.jsonl').decode().splitlines()) if r['source'] == 'math500']


# ------------------------------------------------------------------------------------------------ protocol and selection
def test_selection_is_deterministic_and_the_200_smallest_hashes():
  source = se.pinned('benchmarks.jsonl')
  out = se.transformed_benchmarks(source)
  assert se.transformed_benchmarks(source) == out
  protocol = json.loads(se.PROTOCOL_PATH.read_bytes())
  selection = json.loads(se.SELECTION_PATH.read_bytes())
  assert hashlib.sha256(out).hexdigest() == protocol['benchmarks_sha256'] == selection['benchmarks_sha256']
  rows = [json.loads(line) for line in out.decode().splitlines()]
  pinned_rows = math500_rows()
  assert len(pinned_rows) == 500 and len(rows) == 200
  smallest = set(sorted((r['problem_id'] for r in pinned_rows),
                        key=lambda i: int.from_bytes(hashlib.sha256(i.encode()).digest(), 'big'))[:200])
  assert [r['problem_id'] for r in rows] == [r['problem_id'] for r in pinned_rows if r['problem_id'] in smallest]  # file order
  assert [r['idx'] for r in rows] == list(range(200))
  assert all(r['n'] == 2 and r['source'] == 'math500' for r in rows)
  by_id = {r['problem_id']: r for r in pinned_rows}
  strip = lambda r: {k: v for k, v in r.items() if k not in ('idx', 'n')}   # noqa: E731
  assert all(strip(r) == strip(by_id[r['problem_id']]) and list(r) == list(by_id[r['problem_id']]) for r in rows)
  assert selection['problem_ids'] == [r['problem_id'] for r in rows] and selection['problems'] == 200
  assert selection['problem_ids_sha256'] == hashlib.sha256(''.join(f'{r["problem_id"]}\n' for r in rows).encode()).hexdigest()
  assert protocol['decided']['selection_sha256'] == selection['problem_ids_sha256']


def test_selection_depends_on_the_ids_not_their_position():
  lines = se.pinned('benchmarks.jsonl').decode().splitlines(keepends=True)
  random.Random(0).shuffle(lines)
  shuffled = [json.loads(line) for line in se.transformed_benchmarks(''.join(lines).encode()).decode().splitlines()]
  chosen = {json.loads(line)['problem_id'] for line in se.transformed_benchmarks(se.pinned('benchmarks.jsonl')).decode().splitlines()}
  assert {r['problem_id'] for r in shuffled} == chosen


def test_protocol_changes_only_benchmarks_samples_and_chunks():
  pinned = json.loads(se.pinned('protocol.json'))
  screen = json.loads(se.PROTOCOL_PATH.read_bytes())
  assert list(screen) == list(pinned)
  changed = {k for k in pinned if screen[k] != pinned[k]}
  assert changed == {'schema', 'decided', 'benchmark_order', 'benchmarks', 'dataset', 'benchmarks_sha256', 'chunks', 'chunk_rule'}
  assert set(se.KEPT) == {'prompt', 'sampling', 'scoring', 'engine', 'runtime', 'conversion'}
  assert all(screen[k] == pinned[k] for k in se.KEPT)
  # Byte level too: both files are in canonical form (json.dumps indent=1 of their values), and the comparison with
  # build_files() below pins every byte of the screen file, so a kept block cannot change format without failing.
  assert se.encode(pinned) == se.pinned('protocol.json')
  assert se.encode(screen) == se.PROTOCOL_PATH.read_bytes()
  assert screen['sampling'] == dict(temperature=0.6, top_p=0.95, max_tokens=16384, seed=0, stop_token_ids=[1])
  assert screen['engine']['max_num_seqs'] == 64 and screen['schema'] == 'e4b-math500-screen200-v1'
  assert screen['chunks'] == 8 and screen['chunk_rule'].startswith('problem i (benchmarks.jsonl order) is in chunk i % 8; ')
  assert screen['chunk_rule'].endswith(pinned['chunk_rule'].split('; ')[-1])   # same done marker
  # Each chunk holds 25 problems x 2 samples = 50 sequences, under max_num_seqs: one generation round per engine.
  rows = [json.loads(line) for line in se.transformed_benchmarks(se.pinned('benchmarks.jsonl')).decode().splitlines()]
  sizes = [sum(r['n'] for r in rows if r['idx'] % 8 == c) for c in range(8)]
  assert sizes == [50] * 8 and max(sizes) <= screen['engine']['max_num_seqs']
  assert screen['benchmark_order'] == ['math500'] and list(screen['benchmarks']) == ['math500']
  math500 = dict(screen['benchmarks']['math500'])
  assert math500.pop('subset_sha256') == json.loads(se.SELECTION_PATH.read_bytes())['problem_ids_sha256']
  assert 'smallest' in math500.pop('subset')
  assert math500 == dict(pinned['benchmarks']['math500'], problems=200, n=2)
  assert (se.PROTOCOL_PATH.read_bytes(), se.SELECTION_PATH.read_bytes()) == se.build_files()


def test_configure_refuses_files_that_build_would_not_write(controller, monkeypatch, tmp_path):
  edited = tmp_path / 'protocol.json'
  edited.write_bytes(se.PROTOCOL_PATH.read_bytes().replace(b'"temperature": 0.6', b'"temperature": 1.0'))
  monkeypatch.setattr(se, 'PROTOCOL_PATH', edited)
  with pytest.raises(ValueError, match='rerun build'):
    se.configure()


def test_identity_is_separate_from_the_other_evals(controller):
  data = se.PROTOCOL_PATH.read_bytes()
  assert controller.state['commit'] == base.PIN and controller.state['runs'] == {}
  assert controller.src() == f'{sweep.HOST_BASE}/src/{base.PIN[:12]}-math-screen'
  assert sweep.UNIT == 'e4bscreen' and sweep.RUNTIME == f'{sweep.HOST_BASE}/runtime/gemma4-e4b-math-screen'
  assert sweep.EXPERIMENT_ID == se.EXP and sweep.STATE_PATH == se.RUN_DIR / 'supervisor-state.json'
  assert sweep.EVAL_SHA == hashlib.sha256(data).hexdigest() != se.PINNED_PROTOCOL_SHA
  pinned = json.loads(se.pinned('protocol.json'))
  assert sweep.EVAL_KEY == hashlib.sha256(json.dumps(pinned['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  assert controller.eval_out('sweep-fp32w-lr3e-5') == f'{PREFIX}/eval/{sweep.EVAL_SHA[:12]}/sweep-fp32w-lr3e-5'
  assert len(se.SELECTION) == 200 and se.STAGED == {'protocol.json': data}


# ------------------------------------------------------------------------------------------------ manifests
@pytest.mark.parametrize('contents, note', [
    (None, 'manifest missing'),
    ('{"experiment": "gemma4-e4b-sft26k-lencap", "labels": {"a": ', 'manifest unreadable'),
    ('[]', 'not for this experiment'),
    (json.dumps(manifest('gemma4-e4b-other')), 'not for this experiment'),
    (json.dumps(dict(experiment=LENCAP, labels=[])), 'not for this experiment'),
])
def test_missing_or_broken_manifest_is_skipped(tmp_path, contents, note):
  path = tmp_path / 'checkpoints.json'
  if contents is not None:
    path.write_text(contents)
  entries, notes = se.manifest_entries(LENCAP, path)
  assert entries == [] and len(notes) == 1 and note in notes[0]


def test_partial_manifest_keeps_valid_entries_in_order(tmp_path):
  path = tmp_path / 'checkpoints.json'
  write(path, manifest(
      LENCAP,
      **{'cap-ep2': dict(run='cap', update=346, checkpoint=ckpt('cap', 1384), saved=True),
         'ctrl-ep2': dict(run='ctrl', update=346, checkpoint=None, saved=False),
         'cap-ep1': dict(run='cap', update=173, checkpoint=ckpt('cap', 692), saved='true'),        # not the boolean true
         'ctrl-ep1': dict(run='ctrl', update=173, checkpoint=None, saved=True),                   # saved but no path
         'Bad Label': dict(run='x', update=1, checkpoint=ckpt('x', 4), saved=True),
         'a--b': dict(run='x', update=1, checkpoint=ckpt('x', 4), saved=True),                    # would collide
         'euw4': dict(run='x', update=1, checkpoint='gs://rebecca_europe_west4/x/model_params', saved=True),
         'dots': dict(run='x', update=1, checkpoint='gs://rebecca_east5/a/../b/model_params', saved=True),
         'shell': dict(run='x', update=1, checkpoint='gs://rebecca_east5/a;rm -rf/model_params', saved=True),
         'notadict': 7}))
  entries, notes = se.manifest_entries(LENCAP, path)
  assert [e['label'] for e in entries] == [f'{LENCAP}--{x}' for x in ('cap-ep2', 'ctrl-ep2', 'cap-ep1', 'ctrl-ep1', 'euw4', 'dots',
                                                                         'shell')]
  ready = {e['source_label']: e for e in entries if e['saved']}
  assert list(ready) == ['cap-ep2'] and ready['cap-ep2']['checkpoint'] == ckpt('cap', 1384)
  assert ready['cap-ep2']['source'] == LENCAP and ready['cap-ep2']['update'] == 346
  assert all(e['checkpoint'] is None for e in entries if e['source_label'] in ('euw4', 'dots', 'shell'))
  assert sum('bad name or entry' in n for n in notes) == 3
  assert sum('not a gs://rebecca_east5' in n for n in notes) == 3 and any('saved but no checkpoint' in n for n in notes)


# ------------------------------------------------------------------------------------------------ baselines
def test_baseline_checkpoints_follow_the_sweep_rule():
  state = sweep_state()
  got = {label: se.baseline_entry(label, state) for label in se.BASELINES}
  assert all(notes == [] for _, notes in got.values())
  uris = {label: entry['checkpoint'] for label, (entry, _) in got.items()}
  assert uris == {
      'sweep-fp32w-lr3e-5': f'{PREFIX}/sft-sweep/sweep-fp32w-lr3e-5/checkpoints/808/model_params',
      'full-fp32w-lr6e-5-ep1': f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/808/model_params',
      'full-fp32w-lr6e-5-ep3': f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params',
      'full-fp32w-const-lr3e-5-ep3': f'{PREFIX}/sft-full/full-fp32w-const-lr3e-5/checkpoints/1212/model_params',
      'full-fp32w-const-lr3e-5-ep6': None,   # the last epoch is saved only when the run is DONE
  }
  assert got['full-fp32w-const-lr3e-5-ep3'][0]['update'] == 606 and got['sweep-fp32w-lr3e-5'][0]['update'] == 202
  for step, saved in ((607, False), (608, True)):   # saved 2 updates past the save step
    entry, _ = se.baseline_entry('full-fp32w-const-lr3e-5-ep3', sweep_state(**{'full-fp32w-const-lr3e-5': dict(
        status='PLACED', step=step, updates=1212, mpu=2, output='sft-full', epochs=6)}))
    assert entry['saved'] is saved
  done = sweep_state(**{'full-fp32w-const-lr3e-5': dict(status='DONE', step=1212, updates=1212, mpu=2, output='sft-full', epochs=6)})
  entry, _ = se.baseline_entry('full-fp32w-const-lr3e-5-ep6', done)
  assert entry['checkpoint'] == f'{PREFIX}/sft-full/full-fp32w-const-lr3e-5/checkpoints/2424/model_params' and entry['saved']


def test_baseline_refuses_a_path_that_differs_from_the_sweeps_record():
  state = sweep_state()
  state['evals']['full-fp32w-lr6e-5-ep3'] = dict(status='DONE', checkpoint=f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/1212/model_params')
  entry, notes = se.baseline_entry('full-fp32w-lr6e-5-ep3', state)
  assert not entry['saved'] and entry['checkpoint'] is None and 'refused' in notes[0]
  state['evals']['full-fp32w-lr6e-5-ep3']['checkpoint'] = f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params'
  assert se.baseline_entry('full-fp32w-lr6e-5-ep3', state)[0]['saved']


@pytest.mark.parametrize('contents', [None, '{"runs": ', '[1, 2]', '{"runs": {}}', '{"prepare": {}, "runs": {"sweep-fp32w-lr3e-5": 3}}'])
def test_missing_or_broken_sweep_state_resolves_nothing(controller, contents):
  if contents is None:
    se.SWEEP_STATE.unlink()
  else:
    write(se.SWEEP_STATE, contents)
  controller.refresh()
  assert not any(controller.sources['labels'][label]['saved'] for label in se.BASELINES)
  assert controller.eval_todo() == []


@pytest.mark.skipif(not (se.RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'supervisor-state.json').exists(),
                    reason='no live 26K sweep state on this machine')
def test_live_sweep_state_resolves_the_finished_baselines():
  state = json.loads((se.RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'supervisor-state.json').read_text())
  assert se.baseline_entry('sweep-fp32w-lr3e-5', state)[0]['checkpoint'] == (
      f'{PREFIX}/sft-sweep/sweep-fp32w-lr3e-5/checkpoints/808/model_params')
  assert se.baseline_entry('full-fp32w-lr6e-5-ep3', state)[0]['checkpoint'] == (
      f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params')


# ------------------------------------------------------------------------------------------------ queue
def test_queue_puts_saved_experiment_labels_before_baselines(controller):
  write(se.RUNS_DIR / LENCAP / 'checkpoints.json', manifest(
      LENCAP, **{'cap-ep2': dict(run='cap', update=346, checkpoint=ckpt('cap', 1384), saved=True),
                 'ctrl-ep2': dict(run='ctrl', update=346, checkpoint=ckpt('ctrl', 1384), saved=False),
                 'cap-ep1': dict(run='cap', update=173, checkpoint=ckpt('cap', 692), saved=True)}))
  write(se.RUNS_DIR / COOLDOWN / 'checkpoints.json', manifest(
      COOLDOWN, **{'cool': dict(run='cool', update=50, checkpoint=ckpt('cool', 100), saved=True)}))
  controller.refresh()
  baselines = ['sweep-fp32w-lr3e-5', 'full-fp32w-lr6e-5-ep1', 'full-fp32w-lr6e-5-ep3', 'full-fp32w-const-lr3e-5-ep3']
  assert controller.eval_todo() == [f'{LENCAP}--cap-ep2', f'{LENCAP}--cap-ep1', f'{COOLDOWN}--cool'] + baselines
  assert controller.state['evals'][f'{LENCAP}--ctrl-ep2']['status'] == 'PENDING'   # listed, waits for its checkpoint
  assert controller.eval_checkpoint(f'{COOLDOWN}--cool') == (ckpt('cool', 100), False)

  controller.state['evals'][f'{LENCAP}--cap-ep2']['status'] = 'DONE'
  controller.state['placements']['p'] = dict(session='p', eval=f'{COOLDOWN}--cool', phase='EVAL')
  controller.state['orphans'] = [dict(eval='sweep-fp32w-lr3e-5')]
  assert controller.eval_todo() == [f'{LENCAP}--cap-ep1'] + baselines[1:]

  # The control arm's checkpoint lands: it joins ahead of every baseline at the next refresh.
  data = json.loads((se.RUNS_DIR / LENCAP / 'checkpoints.json').read_text())
  data['labels']['ctrl-ep2']['saved'] = True
  write(se.RUNS_DIR / LENCAP / 'checkpoints.json', data)
  controller.refresh()
  assert controller.eval_todo()[:2] == [f'{LENCAP}--ctrl-ep2', f'{LENCAP}--cap-ep1']

  # A manifest that breaks later removes its labels from the queue without touching their state.
  write(se.RUNS_DIR / LENCAP / 'checkpoints.json', '{"experiment": ')
  controller.refresh()
  assert controller.eval_todo() == baselines[1:]
  assert controller.state['evals'][f'{LENCAP}--cap-ep1']['status'] == 'PENDING'


def test_a_changed_checkpoint_is_not_screened_into_the_old_prefix(controller):
  write(se.RUNS_DIR / COOLDOWN / 'checkpoints.json', manifest(
      COOLDOWN, cool=dict(run='cool', update=50, checkpoint=ckpt('cool', 200), saved=True)))
  controller.refresh()
  label = f'{COOLDOWN}--cool'
  controller.state['evals'][label]['checkpoint'] = ckpt('cool', 100)   # an earlier attempt converted another step
  assert controller.eval_checkpoint(label) is None and label not in controller.eval_todo()


def test_slice_is_released_when_nothing_is_ready(controller, monkeypatch):
  for label in se.BASELINES:
    controller.state['evals'][label]['status'] = 'DONE'
  now = se.time.time()
  p = dict(session='s', resource_id='slot', tpu_name='tpu', zone=base.ZONE, node_id='1', accelerator='v5p-32', hosts=4,
           phase='READY', phase_at=now, polled_at=0, claim={'claim_token': 't'}, attempt=None)
  controller.state['placements']['s'] = p
  released = []
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: {})
  monkeypatch.setattr(controller, 'release', lambda placement, why, **kw: released.append(why))
  monkeypatch.setattr(controller, 'start_eval', lambda *args: pytest.fail('nothing is ready'))
  controller.drive(p)
  assert released == ['no pending run for this accelerator and no eval ready']
  assert not controller.wants_slot()


# ------------------------------------------------------------------------------------------------ placement
@pytest.mark.parametrize('acc, zone, verdict', [
    ('v5p-64', 'us-east5-a', 'unsupported accelerator v5p-64'),
    ('v6e-32', 'us-east5-b', 'unsupported accelerator v6e-32'),
    ('v6e-8', 'us-east5-a', 'unsupported accelerator v6e-8'),
    ('v5p-32', 'us-east5-b', 'outside us-east5-a'),
    ('v5p-16', 'us-east5-c', 'outside us-east5-a'),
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
  if verdict:
    assert got == verdict
  else:
    assert got == (dict(zone=zone, tpu_name='tpu'), 'node')
  assert allowed in ([], [{se.EXP}])   # central reservations: only this experiment's own


def test_claim_refuses_a_second_slice_or_other_types(controller, monkeypatch):
  claims, active = [], []
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'active_claims': active}[op])
  monkeypatch.setattr(sweep.Supervisor, 'claim', lambda self, rid, ident, node_id, acc, pool_exps: claims.append((acc, pool_exps)))
  for acc, zone in (('v5p-64', 'us-east5-a'), ('v6e-32', 'us-east5-a'), ('v5p-32', 'us-east5-b')):
    with pytest.raises(ValueError, match='Cannot claim'):
      controller.claim('slot', dict(zone=zone, tpu_name='tpu'), 'node', acc, ['pool'])
  controller.claim('slot', dict(zone='us-east5-a', tpu_name='tpu'), 'node', 'v5p-16', ['pool'])
  assert claims == [('v5p-16', [])]   # never as a pool member
  controller.state['placements']['p'] = dict(session='p', phase='EVAL')
  with pytest.raises(ValueError, match='only one'):
    controller.claim('slot2', dict(zone='us-east5-a', tpu_name='tpu2'), 'node2', 'v5p-32', [])
  assert not controller.wants_slot()
  del controller.state['placements']['p']
  active.append(dict(experiment_id=se.EXP, resource_id='slot0', state='LAUNCHING', run_id='lost'))   # committed, never saved
  with pytest.raises(RuntimeError, match='jobman claim failed: not claiming'):
    controller.claim('slot3', dict(zone='us-east5-a', tpu_name='tpu3'), 'node3', 'v5p-16', [])
  assert claims == [('v5p-16', [])] and controller.stranded == active


def test_capacity_prefers_v5p16_and_considers_only_v5p16_and_v5p32(controller, monkeypatch):
  assert controller.usable() == ['v5p-16', 'v5p-32']
  slices = [('v5p64:0', 'tpu-64', 'v5p-64'), ('v6e32:0', 'tpu-v6e', 'v6e-32'), ('v5p16:0', 'tpu-16', 'v5p-16'),
            ('v5p32:0', 'tpu-32', 'v5p-32'), ('owned:0', 'tpu-owned', 'v5p-32')]
  rows = [dict(resource_id=rid, region=base.REGION, accelerator=acc) for rid, _, acc in slices]
  rows[-1]['assigned_experiment_id'] = 'gemma4-e4b-other-active'
  nodes = [dict(name=f'projects/p/locations/{base.ZONE}/nodes/{name}', state='READY', health='HEALTHY', acceleratorType=acc,
                networkEndpoints=[{}] * sweep.LAYOUTS[acc][0]['processes']) for _, name, acc in slices]
  answers = dict(active_claims=[], central_reservations={}, lifecycles={'gemma4-e4b-other-active': 'ACTIVE'},
                 identities={rid: dict(tpu_name=name) for rid, name, _ in slices})
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: answers[op])
  monkeypatch.setattr(sweep, 'gcloud_json', lambda args, timeout=90: (0, nodes))
  monkeypatch.setattr(controller, 'board', lambda: rows)
  probed, claimed = [], []
  monkeypatch.setattr(controller, 'probe_slot', lambda rid, acc, central, allowed: probed.append(rid) or (
      dict(tpu_name=dict((r, n) for r, n, _ in slices)[rid], zone=base.ZONE), 'node-' + rid))
  monkeypatch.setattr(controller, 'claim', lambda rid, ident, node_id, acc, pool_exps: claimed.append(rid))
  assert not controller.wants_slot()   # until Jobman has said which claims are active
  controller.stranded = []
  assert controller.wants_slot()
  controller.capacity()
  assert probed == ['v5p16:0'] and claimed == ['v5p16:0']   # v5p-16 first; never v5p-64, v6e or another ACTIVE owner's
  assert sweep.PREFERENCE[:2] == ['v5p-16', 'v5p-32'] and set(sweep.PREFERENCE) == set(sweep.SWEEP['preference'])
  assert not {'v5p64:0', 'v6e32:0', 'owned:0'} & set(controller.verdicts)


# ------------------------------------------------------------------------------------------------ results
def test_paired_difference_math():
  a = {'p1': [2, 2, 2], 'p2': [0, 1, 2], 'p3': [1, 1, 2], 'only-a': [2, 2, 2]}
  b = {'p1': [1, 0, 2], 'p2': [0, 0, 2], 'p3': [2, 2, 2], 'only-b': [0, 0, 2]}
  mean, se_, n = se.paired_difference(a, b)
  diffs = [0.5, 0.0, -0.5]
  assert n == 3 and mean == pytest.approx(0.0)
  assert se_ == pytest.approx(math.sqrt(sum(d * d for d in diffs) / 2 / 3))
  assert se.paired_difference(a, a)[:2] == (0.0, 0.0)
  assert se.paired_difference({'x': [1, 1, 2]}, {'y': [1, 1, 2]}) is None
  assert se.paired_difference({'x': [2, 1, 2]}, {'x': [1, 1, 2]}) == (0.5, None, 1)   # one problem: SE undefined
  # The same shift on every problem is measured exactly: zero paired SE although each arm's own SE is large.
  c = {f'p{i}': [1 + i % 2, 0, 2] for i in range(30)}
  d = {k: [v[0] - 1, 0, 2] for k, v in c.items()}
  assert se.paired_difference(c, d) == (pytest.approx(0.5), pytest.approx(0.0), 30)


def record(label, per_problem, sha='a' * 64):
  n = sum(v[2] for v in per_problem.values())
  acc = [v[0] / v[2] for v in per_problem.values()]
  mean = sum(acc) / len(acc)
  return dict(label=label, protocol_sha256=sha, per_problem=per_problem, accuracy=sum(v[0] for v in per_problem.values()) / n,
              accuracy_se=math.sqrt(sum((x - mean) ** 2 for x in acc) / (len(acc) - 1) / len(acc)), truncated=0.25,
              mean_completion_tokens=9000.0, format_valid=0.5)


def test_compare_table_pairs_against_each_reference(tmp_path):
  ids = [f'math500-{i:012x}' for i in range(4)]
  results = {
      'sweep-fp32w-lr3e-5': record('sweep-fp32w-lr3e-5', {k: [v, 1, 2] for k, v in zip(ids, (0, 1, 2, 1))}),
      f'{LENCAP}--cap-ep2': record(f'{LENCAP}--cap-ep2', {k: [v, 1, 2] for k, v in zip(ids, (1, 2, 2, 2))}),
      'other': record('other', {k: [1, 1, 2] for k in ids}, sha='b' * 64),
  }
  for r in results.values():
    write(tmp_path / f'screen-{r["label"]}.json', r)
  write(tmp_path / 'screen-broken.json', '{')
  write(tmp_path / 'screen-no-numbers.json', dict(label='no-numbers', per_problem={}))
  write(tmp_path / 'screen-zero.json', dict(results['other'], label='zero', per_problem={ids[0]: [0, 0, 0]}))
  write(tmp_path / 'screen-noprotocol.json', dict(results['other'], label='noprotocol', protocol_sha256=None))
  write(tmp_path / 'screen-impossible.json', dict(results['other'], label='impossible', per_problem={ids[0]: [9, 1, 2]}))
  write(tmp_path / 'screen-huge.json', dict(results['other'], label='huge', per_problem={ids[0]: [10 ** 400, 1, 10 ** 400]}))
  loaded = se.load_results(tmp_path)
  assert set(loaded) == set(results)
  table = se.compare_table(loaded, se.REFERENCES).splitlines()
  rows = {line.split()[0]: line for line in table[3:]}
  assert table[3].startswith('sweep-fp32w-lr3e-5')   # references first
  mean, se_, _ = se.paired_difference(results[f'{LENCAP}--cap-ep2']['per_problem'], results['sweep-fp32w-lr3e-5']['per_problem'])
  assert f'{100 * mean:+.1f} +- {100 * se_:.1f}' in rows[f'{LENCAP}--cap-ep2']
  assert 'other protocol' in rows['other']
  assert rows['sweep-fp32w-lr3e-5'].split()[-2:] == ['-', '-']   # itself; full-fp32w-lr6e-5-ep3 not screened yet
  assert se.compare_table({}) == 'no screen results yet'
  one = dict(results, single=record('single', {ids[0]: [2, 2, 2], 'math500-x': [1, 1, 2]}))
  assert '+- ? (n=1)' in [line for line in se.compare_table(one).splitlines() if line.startswith('single')][0]


def per_problem_counts(correct_first=0):
  return {pid: [2 if i < correct_first else 0, 1, 2] for i, pid in enumerate(se.SELECTION)}


@pytest.mark.parametrize('case', ['ok', 'short_summary', 'missing_problem', 'sum_mismatch', 'wrong_label', 'cat_failed',
                                  'stale_summary', 'bad_counts', 'missing_chunk', 'malformed_summary', 'not_an_object',
                                  'same_counts_older_summary', 'null_conversion', 'nan_accuracy', 'huge_se'])
def test_finish_checks_the_summary_and_writes_the_screen_result(controller, monkeypatch, case):
  label = 'sweep-fp32w-lr3e-5'
  uri = controller.sources['labels'][label]['checkpoint']
  controller.state['evals'][label].update(status='PLACED', checkpoint=uri,
                                          origin=dict(source='baseline', source_label=label, run='r', update=202, checkpoint=uri))
  p = dict(hosts=4, session='placement', tpu_name='fake-tpu', phase='EVAL', eval=label,
           attempt=dict(id='a', units=[[]] * 4, started_at=0, log='/x/run-a'))
  pp = per_problem_counts(correct_first=50)
  problems, samples = (199, 398) if case == 'short_summary' else (200, 400)
  bench = dict(problems=problems, samples=samples, samples_per_problem=2, accuracy=100 / 400, accuracy_se=0.03, pass_at_n=0.25,
               all_n_correct=0.25, format_valid=200 / 400, truncated=0.3, mean_completion_tokens=9000.0)
  summary = dict(label=label, problems=problems, samples=samples, protocol_sha256=[sweep.EVAL_SHA], benchmarks={'math500': bench},
                 conversion=[dict(checkpoint=uri)], format_valid=0.5, truncated=0.3, mean_completion_tokens=9000.0, timeouts=0,
                 eos_appended=3, invalid_reasons={})
  if case == 'null_conversion':
    summary['conversion'] = [None]
  if case == 'nan_accuracy':
    bench['accuracy'] = float('nan')
  if case == 'huge_se':
    bench['accuracy_se'] = 10 ** 309
  summary_line = json.dumps(summary)
  fetched = dict(label=label, chunks=list(range(8)), protocol_sha256=[sweep.EVAL_SHA], per_problem=pp,
                 summary_sha256=hashlib.sha256(summary_line.encode()).hexdigest())
  if case == 'same_counts_older_summary':   # same per-problem counts, other truncation: an older summary.json
    fetched['summary_sha256'] = hashlib.sha256(json.dumps(dict(summary, truncated=0.25)).encode()).hexdigest()
  if case == 'missing_problem':
    fetched['per_problem'] = dict(list(pp.items())[1:])
  elif case == 'sum_mismatch':
    fetched['per_problem'] = per_problem_counts(correct_first=51)
  elif case == 'wrong_label':
    fetched['label'] = 'full-fp32w-lr6e-5-ep3'
  elif case == 'bad_counts':
    fetched['per_problem'] = dict(pp, **{se.SELECTION[-1]: [0, 1, 3]})
  elif case == 'missing_chunk':
    fetched['chunks'] = list(range(7))
  commands = []

  def ssh(placement, command, host, **kwargs):
    assert host == 0
    commands.append(shlex.split(command)[:2])
    if not command.startswith('python3 -c '):
      assert shlex.split(command)[1].endswith('/aggregate.py')
      assert command.endswith(f'{controller.eval_out(label)} {label} 8')
      line = 'SUMMARY {' if case == 'malformed_summary' else 'SUMMARY ' + summary_line
      return subprocess.CompletedProcess([], 0, stdout=line + '\n', stderr='')
    assert shlex.split(command)[-1] == controller.eval_out(label)
    if case in ('cat_failed', 'stale_summary'):
      out = 'CAT_FAILED 404' if case == 'cat_failed' else 'STALE_SUMMARY summary.json does not hold ...'
      return subprocess.CompletedProcess([], 1, stdout=out + '\n', stderr='')
    line = 'PER_PROBLEM []' if case == 'not_an_object' else 'PER_PROBLEM ' + json.dumps(fetched)
    return subprocess.CompletedProcess([], 0, stdout=line + '\n', stderr='')

  failures = []
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failures.append(why))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'set_phase', lambda placement, phase, **kw: None)
  controller.sources['labels'].pop(label)   # the label's source vanished meanwhile: provenance comes from the launch
  controller.finish_eval(p, label, 60)
  out = se.RUN_DIR / 'results' / f'screen-{label}.json'
  if case == 'ok':
    assert not failures and controller.state['evals'][label]['status'] == 'DONE'
    saved = json.loads(out.read_text())
    assert saved['per_problem'] == pp and saved['accuracy'] == 0.25 and saved['truncated'] == 0.3
    assert saved['protocol_sha256'] == sweep.EVAL_SHA and saved['checkpoint'] == uri and saved['source'] == 'baseline'
    assert (saved['run'], saved['update']) == ('r', 202)
    assert saved['selection_sha256'] == json.loads(se.SELECTION_PATH.read_bytes())['problem_ids_sha256']
    assert set(se.load_results(se.RUN_DIR / 'results')) == {label}
    assert len(commands) == 2
  else:
    assert len(failures) == 1 and not out.exists() and controller.state['evals'][label]['status'] == 'PLACED'
    if case in ('short_summary', 'malformed_summary', 'null_conversion', 'nan_accuracy', 'huge_se'):
      assert len(commands) == 1
    if case == 'short_summary':
      assert 'not (200, 400)' in failures[0]


@pytest.mark.parametrize('case', ['ok', 'stale', 'duplicate', 'no_summary', 'listing_failed', 'too_large'])
def test_per_problem_program_merges_chunks_and_checks_the_summary(tmp_path, case):
  chunks = [dict(chunk=0, protocol_sha256='s', per_problem={'math500-a': [1, 2, 2]}),
            dict(chunk=1, protocol_sha256='s', per_problem={'math500-b': [0, 1, 2]})]
  if case == 'duplicate':   # a long duplicated id must not make a long reply
    long_id = 'math500-' + 'a' * 70000
    chunks[0]['per_problem'][long_id] = chunks[1]['per_problem'][long_id] = [1, 1, 2]
  summary = dict(label='x', per_problem={'math500-a': [1, 2, 2], 'math500-b': [0, 1, 2]}, benchmarks={'big': 'ignored'})
  if case == 'stale':
    summary['per_problem'] = {'math500-a': [0, 2, 2], 'math500-b': [1, 1, 2]}   # same totals, other problems
  if case == 'too_large':
    chunks[1]['per_problem']['math500-b'] = [0, 1, 2, 'x' * 70000]
    summary['per_problem']['math500-b'] = chunks[1]['per_problem']['math500-b']
  (tmp_path / 'chunks.txt').write_text('\n'.join(json.dumps(c) for c in chunks) + '\n')
  (tmp_path / 'summary.txt').write_text(json.dumps(summary))
  gcloud = tmp_path / 'gcloud'
  gcloud.write_text('#!/bin/sh\n'
                    f'test "$*" = "storage cat gs://b/x/chunk-*.json" && {{ test "$CASE" != listing_failed || exit 1; '
                    f'exec cat {tmp_path / "chunks.txt"}; }}\n'
                    f'test "$*" = "storage cat gs://b/x/summary.json" && {{ test "$CASE" != no_summary || exit 1; '
                    f'exec cat {tmp_path / "summary.txt"}; }}\n'
                    'exit 5\n')
  gcloud.chmod(0o755)
  env = dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin', CASE=case)
  proc = subprocess.run(['python3', '-c', se.PER_PROBLEM, 'gs://b/x'], env=env, capture_output=True, text=True, timeout=30)
  assert len(proc.stdout.splitlines()) == 1
  if case == 'ok':
    assert proc.returncode == 0
    rest = json.dumps({k: v for k, v in summary.items() if k != 'per_problem'})
    assert json.loads(proc.stdout[len('PER_PROBLEM '):]) == dict(label='x', chunks=[0, 1], protocol_sha256=['s'],
                                                                 summary_sha256=hashlib.sha256(rest.encode()).hexdigest(),
                                                                 per_problem=summary['per_problem'])
  else:
    assert proc.returncode == 1 and len(proc.stdout) < 1000
    assert proc.stdout.split()[0] == {'stale': 'STALE_SUMMARY', 'duplicate': 'DUPLICATE_PROBLEM', 'no_summary': 'CAT_FAILED',
                                      'listing_failed': 'CAT_FAILED', 'too_large': 'TOO_LARGE'}[case]


# ------------------------------------------------------------------------------------------------ host staging and launch
def test_stage_commands_build_the_screen_files_idempotently(controller, monkeypatch, tmp_path):
  root = tmp_path / 'clone'
  eval_dir = root / base.REL_EVAL
  eval_dir.mkdir(parents=True)
  subprocess.run(['git', 'init', '-q', str(root)], check=True)
  alternates = root / '.git' / 'objects' / 'info' / 'alternates'
  alternates.write_text(str(sweep.REPO / '.git' / 'objects') + '\n')   # the pinned commit's objects, read-only
  for name in ('protocol.json', 'benchmarks.jsonl'):
    (eval_dir / name).write_bytes(se.pinned(name))
  monkeypatch.setattr(controller, 'src', lambda: str(root))
  command = '; '.join(controller.stage_commands())
  want = {'protocol.json': hashlib.sha256(se.PROTOCOL_PATH.read_bytes()).hexdigest(),
          'benchmarks.jsonl': sweep.EVAL_PROTOCOL['benchmarks_sha256']}
  for _ in range(2):   # the second run finds every file in place and changes nothing
    subprocess.run(['bash', '-c', command], check=True)
    assert {n: hashlib.sha256((eval_dir / n).read_bytes()).hexdigest() for n in want} == want
    assert not list(eval_dir.glob('*.staging')) and not list(eval_dir.glob('*.pinned'))
  # A file from an earlier build (neither the pinned nor this screen's) is rebuilt from the pinned git object.
  (eval_dir / 'benchmarks.jsonl').write_text('{"earlier": "build"}\n')
  subprocess.run(['bash', '-c', command], check=True)
  assert hashlib.sha256((eval_dir / 'benchmarks.jsonl').read_bytes()).hexdigest() == want['benchmarks.jsonl']
  # Without the pinned object the build stops before replacing anything.
  alternates.unlink()
  (eval_dir / 'benchmarks.jsonl').write_text('{"earlier": "build"}\n')
  assert subprocess.run(['bash', '-c', command], capture_output=True).returncode != 0
  assert (eval_dir / 'benchmarks.jsonl').read_text() == '{"earlier": "build"}\n'


def test_launch_uses_the_screen_protocol_and_the_manifest_checkpoint(controller, monkeypatch):
  write(se.RUNS_DIR / LENCAP / 'checkpoints.json', manifest(
      LENCAP, **{'cap-ep2': dict(run='cap', update=346, checkpoint=ckpt('cap', 1384), saved=True)}))
  controller.refresh()
  label = controller.eval_todo()[0]
  assert label == f'{LENCAP}--cap-ep2'
  p = dict(hosts=2, session='placement', tpu_name='fake-tpu', phase='READY')
  controller.state['placements']['placement'] = p
  launched, staged = {}, []
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: None)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'systemd_run', lambda unit, command, env, log, work: launched.setdefault(unit, env) and unit)

  def ssh(placement, command, host, **kwargs):
    if command.startswith('set -e'):
      staged.append(command)
      return subprocess.CompletedProcess([], 0, stdout='', stderr='')
    assert command.startswith('mkdir')
    return subprocess.CompletedProcess([], 0, stdout='\n'.join(placement['attempt']['units'][host]), stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  controller.start_eval(p, label)
  assert p['phase'] == 'EVAL' and len(launched) == 8
  assert any(shlex.quote(se.TRANSFORM) in c for c in staged)
  assert any(hashlib.sha256(se.PROTOCOL_PATH.read_bytes()).hexdigest() in c for c in staged)
  env = next(iter(launched.values()))
  assert env['CKPT'] == ckpt('cap', 1384) and env['PROTOCOL_SHA'] == sweep.EVAL_SHA and env['CHUNKS'] == 8
  assert env['BENCHMARKS_SHA'] == json.loads(se.SELECTION_PATH.read_bytes())['benchmarks_sha256'] and env['HOSTS'] == 8
  assert env['OUT_PREFIX'] == f'{PREFIX}/eval/{sweep.EVAL_SHA[:12]}/{label}'
  assert all(unit.startswith(f'e4bscreen-eval-{label}-') for unit in launched)
  assert controller.state['evals'][label]['checkpoint'] == ckpt('cap', 1384)


def test_status_lists_every_label_and_the_queue(controller, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'lifecycles': {se.EXP: 'ACTIVE'}, 'active_claims': []}[op])
  monkeypatch.setattr(controller, 'capacity', lambda: None)
  controller.tick()
  status = json.loads(sweep.STATUS_PATH.read_text())
  assert status['phase'] == 'PENDING_CAPACITY' and status['queue'][0] == 'sweep-fp32w-lr3e-5'
  assert status['progress'] == dict(completed=0, total=5, unit='labels')
  assert status['evals']['full-fp32w-const-lr3e-5-ep6']['saved'] is False
  assert any('manifest missing' in note for note in status['notes'])
  saved = json.loads(sweep.STATE_PATH.read_text())
  assert set(saved['evals']) == set(se.BASELINES) and saved['runs'] == {}


def test_deeply_nested_manifest_does_not_stop_the_loop(controller, monkeypatch):
  write(se.RUNS_DIR / LENCAP / 'checkpoints.json', '[' * 100_000 + ']' * 100_000)
  controller.refresh()
  assert any('unreadable' in note for note in controller.sources['notes'])
  assert controller.eval_todo()[0] == 'sweep-fp32w-lr3e-5'


def test_a_failing_refresh_keeps_the_previous_sources(controller, monkeypatch):
  before = controller.sources

  def broken():
    raise RuntimeError('disk error')

  monkeypatch.setattr(se, 'load_sources', broken)
  controller.refresh()
  assert controller.sources is before


def test_pause_writes_the_lifecycle_before_exiting(controller, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {se.EXP: 'PAUSED'})
  with pytest.raises(SystemExit) as exit_info:
    controller.require_active()
  assert exit_info.value.code == 2
  assert json.loads(sweep.STATUS_PATH.read_text())['lifecycle'] == 'PAUSED'


def test_launch_records_the_origin_of_the_checkpoint(controller, monkeypatch):
  write(se.RUNS_DIR / COOLDOWN / 'checkpoints.json', manifest(
      COOLDOWN, cool=dict(run='cool', update=50, checkpoint=ckpt('cool', 100), saved=True)))
  controller.refresh()
  label = f'{COOLDOWN}--cool'
  monkeypatch.setattr(base.Supervisor, 'start_eval', lambda self, p, key: None)
  controller.start_eval(dict(phase='READY'), label)
  assert controller.state['evals'][label]['origin'] == dict(source=COOLDOWN, source_label='cool', run='cool', update=50,
                                                            checkpoint=ckpt('cool', 100))


def test_an_unrecorded_claim_stops_new_claims(controller, monkeypatch):
  ours = dict(experiment_id=se.EXP, resource_id='slot-a', state='LAUNCHING', run_id='run-a')
  claims = [ours, dict(experiment_id='gemma4-e4b-other', resource_id='slot-b', state='RUNNING', run_id='run-b')]
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'lifecycles': {se.EXP: 'ACTIVE'}, 'active_claims': claims}[op])
  asked = []
  monkeypatch.setattr(controller, 'capacity', lambda: asked.append(controller.wants_slot()))
  controller.tick()
  assert controller.stranded == [ours] and asked == [False]
  assert json.loads(sweep.STATUS_PATH.read_text())['unrecorded_claims'] == [ours]
  def unreachable(op, **kwargs):
    if op == 'active_claims':
      raise RuntimeError('jobman active_claims failed')
    return {se.EXP: 'ACTIVE'}

  monkeypatch.setattr(sweep, 'jobman', unreachable)
  asked.clear()
  controller.tick()
  assert controller.stranded is None and asked == [False]   # unknown is not "none": no claim this tick
  # The same claim held by a live placement is ours and recorded: nothing is stranded.
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'lifecycles': {se.EXP: 'ACTIVE'}, 'active_claims': claims}[op])
  controller.state['placements']['p'] = dict(session='p', phase='EVAL', eval=None, claim=dict(run_id='run-a'))
  assert controller.unrecorded_claims() == []


def test_interrupted_launch_fails_even_with_an_empty_queue(controller, monkeypatch):
  for label in se.BASELINES:
    controller.state['evals'][label]['status'] = 'DONE'
  label = 'sweep-fp32w-lr3e-5'
  controller.state['evals'][label].update(status='PLACED', checkpoint='gs://rebecca_east5/x/model_params')
  p = dict(session='s', phase='READY', phase_at=se.time.time(), eval=label, hosts=1,
           attempt=dict(id='a', units=[['u']], started_at=se.time.time(), log='/x/run-a'))
  controller.state['placements']['s'] = p
  failed = []
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failed.append(why))
  monkeypatch.setattr(controller, 'release', lambda *args, **kwargs: pytest.fail('released without failing the launch'))
  controller.drive(p)
  assert failed == ['controller restarted during eval launch']
  # start_eval on another label while that launch is pending records no origin for the other label.
  monkeypatch.setattr(base.Supervisor, 'start_eval', lambda self, placement, key: None)
  controller.start_eval(p, 'full-fp32w-lr6e-5-ep1')
  assert 'origin' not in controller.state['evals']['full-fp32w-lr6e-5-ep1']


def test_a_malformed_baseline_does_not_hide_the_other_sources(controller):
  state = sweep_state(**{'full-fp32w-lr6e-5': dict(status='DONE', step=606, updates=606, mpu='4', output='sft-full', epochs=3)})
  write(se.SWEEP_STATE, state)
  write(se.RUNS_DIR / COOLDOWN / 'checkpoints.json', manifest(
      COOLDOWN, cool=dict(run='cool', update=50, checkpoint=ckpt('cool', 100), saved=True)))
  controller.refresh()
  assert controller.eval_todo() == [f'{COOLDOWN}--cool', 'sweep-fp32w-lr3e-5', 'full-fp32w-const-lr3e-5-ep3']
  assert any('no positive integer mpu' in note for note in controller.sources['notes'])
  state = sweep_state(**{'sweep-fp32w-lr3e-5': dict(status='DONE', step=202, updates='202', mpu=4, output='sft-sweep', epochs=1)})
  entry, notes = se.baseline_entry('sweep-fp32w-lr3e-5', state)
  assert not entry['saved'] and entry['checkpoint'] is None and 'updates' in notes[0]


def test_a_lost_claim_reply_does_not_lead_to_a_second_claim_in_the_same_pass(controller, monkeypatch):
  slices = [('v5p32:0', 'tpu-32', 'v5p-32'), ('v5p16:0', 'tpu-16', 'v5p-16')]
  rows = [dict(resource_id=rid, region=base.REGION, accelerator=acc) for rid, _, acc in slices]
  nodes = [dict(name=f'projects/p/locations/{base.ZONE}/nodes/{name}', state='READY', health='HEALTHY', acceleratorType=acc,
                networkEndpoints=[{}] * sweep.LAYOUTS[acc][0]['processes']) for _, name, acc in slices]
  committed = []

  def jobman(op, **kwargs):
    if op == 'claim':   # Jobman commits the claim, then the reply is lost
      committed.append(dict(experiment_id=se.EXP, resource_id=kwargs['resource_id'], state='LAUNCHING', run_id='r1'))
      raise RuntimeError('jobman claim failed: broken pipe')
    return dict(active_claims=list(committed), central_reservations={}, lifecycles={},
                identities={rid: dict(tpu_name=name) for rid, name, _ in slices})[op]

  monkeypatch.setattr(sweep, 'jobman', jobman)
  monkeypatch.setattr(sweep, 'gcloud_json', lambda args, timeout=90: (0, nodes))
  monkeypatch.setattr(controller, 'board', lambda: rows)
  monkeypatch.setattr(controller, 'probe_slot', lambda rid, acc, central, allowed: (
      dict(tpu_name=dict((r, n) for r, n, _ in slices)[rid], zone=base.ZONE), 'node-' + rid))
  controller.stranded = []
  controller.capacity()
  assert len(committed) == 1 and controller.stranded == committed and controller.live() == []


def test_setup_continues_when_the_queue_empties(controller, monkeypatch):
  """A slice whose label vanished during setup finishes setup and is released in READY, as eval_60k does."""
  for label in se.BASELINES:
    controller.state['evals'][label]['status'] = 'DONE'
  p = dict(session='s', phase='SETUP', phase_at=se.time.time(), hosts=1, setup_unit='u', setup_started=True)
  controller.state['placements']['s'] = p
  driven = []
  monkeypatch.setattr(controller, 'release', lambda *args, **kwargs: pytest.fail('released mid-setup'))
  monkeypatch.setattr(base.Supervisor, 'drive', lambda self, placement: driven.append(placement['phase']))
  controller.drive(p)
  assert driven == ['SETUP']


def test_a_second_run_process_is_refused(controller, monkeypatch):
  import fcntl
  se.RUN_DIR.mkdir(parents=True, exist_ok=True)
  with (se.RUN_DIR / 'run.lock').open('a') as held:
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(sys, 'argv', ['screen_eval.py', 'run'])
    monkeypatch.setattr(se.Supervisor, 'run', lambda self: pytest.fail('a second controller ran'))
    monkeypatch.setattr(se, 'Supervisor', lambda: pytest.fail('the state was read before the lock'))
    with pytest.raises(SystemExit) as exit_info:
      se.main()
    assert exit_info.value.code == 75   # the unit retries (RestartPreventExitStatus=2 would stop it for good)


@pytest.mark.parametrize('engines', [8, 16])   # v5p-16, v5p-32
def test_eight_chunks_give_each_engine_at_most_one(controller, tmp_path, engines):
  """The engine wrapper's rule (chunk c to engine c % E): one chunk per engine on a v5p-16; on a v5p-32 engines 8-15 get none
  and report done without converting or generating."""
  chunks = sweep.EVAL_PROTOCOL['chunks']
  assigned = [[c for c in range(chunks) if c % engines == w] for w in range(engines)]
  assert assigned[:8] == [[c] for c in range(8)] and all(a == [] for a in assigned[8:])
  script = tmp_path / base.REL_EVAL / base.SCRIPT.name
  script.parent.mkdir(parents=True)
  script.write_text('echo WORKER_RAN; exit 9\n')
  script.with_name('protocol.json').write_bytes(se.PROTOCOL_PATH.read_bytes())
  script.with_name('benchmarks.jsonl').write_bytes(se.transformed_benchmarks(se.pinned('benchmarks.jsonl')))
  gcloud = tmp_path / 'gcloud'
  gcloud.write_text('#!/bin/sh\necho "ERROR: One or more URLs matched no objects." >&2\nexit 1\n')
  gcloud.chmod(0o755)
  for worker in range(engines):
    env = dict(os.environ, PATH=f'{tmp_path}:/usr/bin:/bin', HOST_BASE=str(tmp_path / 'shared'), LABEL='x',
               PROTOCOL_KEY=sweep.EVAL_SHA[:12], OUT_PREFIX='gs://b/x', CHUNKS=str(chunks), HOSTS=str(engines), WORKER=str(worker),
               CHIP=str(worker % 4), PROTOCOL_SHA=sweep.EVAL_SHA, BENCHMARKS_SHA=sweep.EVAL_PROTOCOL['benchmarks_sha256'])
    proc = subprocess.run(['bash', '-c', base.ENGINE, 'eval-engine', str(script), str(tmp_path / f'attempt-{worker}')],
                          env=env, capture_output=True, text=True, timeout=30)
    if assigned[worker]:   # has work: goes on to setup (which fails here, with no host_setup.sh)
      assert 'EVAL_PHASE=setup' in proc.stdout and 'EVAL_HOST_DONE' not in proc.stdout
    else:
      assert proc.returncode == 0 and proc.stdout.splitlines() == ['EVAL_TODO generate=none', 'EVAL_HOST_DONE']
