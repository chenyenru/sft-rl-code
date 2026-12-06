"""Tests of controller/itsft.py, controller/itsft/prep_check.py and the dev eval's acceptance of the IT base label (offline)."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'itsft'))
import itsft  # noqa: E402
import prep_check  # noqa: E402

sweep = itsft.sweep
RECIPE = json.loads(itsft.RECIPE_PATH.read_text())


@pytest.fixture(autouse=True)
def recipe_loaded():
  itsft.RECIPE.clear()
  itsft.RECIPE.update(RECIPE)
  yield


# ------------------------------------------------------------------------------------------------ packed-row bound
def test_bound_single_host_is_ceil_of_tokens():
  # 3 rows of 10 tokens at length 16: at least ceil(30 / 16) = 2 packed rows; 2 rows per update -> 1 update
  assert itsft.packed_bound([10, 10, 10], 16, 2, hosts=(1,)) == 1


def test_bound_caps_rows_at_length_and_takes_the_smallest_shard():
  tokens = [100, 1, 1, 1]   # the 100-token row counts 16 (it is cut to the row length)
  # H=2: shard 0 = rows 0, 2 -> 17 tokens -> 2 rows; shard 1 = rows 1, 3 -> 2 tokens -> 1 row; 1 row per host per update
  assert itsft.packed_bound(tokens, 16, 2, hosts=(2,)) == 1
  assert itsft.packed_bound(tokens, 16, 2, hosts=(1,)) == 1   # 19 tokens -> 2 rows / 2
  assert itsft.packed_bound(tokens, 16, 2, hosts=(1, 2)) == 1


def test_bound_refuses_uneven_host_split():
  with pytest.raises(ValueError):
    itsft.packed_bound([1] * 10, 16, 6, hosts=(4,))


def test_recipe_matches_the_index_bound():
  if not itsft.INDEX.exists():
    pytest.skip('local index not present')
  tokens = itsft.load_index_tokens()
  recipe = itsft.load_recipe(tokens=tokens)
  assert recipe['optimizer_updates'] == 267 and recipe['packed_rows'] == 267 * 32
  assert itsft.packed_bound(tokens, 17408, 32, (4,)) == 270


@pytest.mark.parametrize('key,value', [('model', 'google/gemma-4-E4B'), ('base_checkpoint', 'gs://rebecca_east5/x'),
                                       ('train_jsonl_sha256', '0' * 64), ('packing', False), ('epochs', 2),
                                       ('packed_rows', 8545), ('optimizer_updates', 266), ('global_batch_size', 64)])
def test_recipe_refuses_changed_identity(tmp_path, key, value):
  r = copy.deepcopy(RECIPE)
  r[key] = value
  path = tmp_path / 'r.json'
  path.write_text(json.dumps(r))
  with pytest.raises(ValueError):
    itsft.load_recipe(path)


def test_recipe_refuses_maxtext_arg_drift(tmp_path):
  for old, new in (('learning_rate=1e-5', 'learning_rate=3e-5'), ('packing=true', 'packing=false'), ('num_epoch=1', 'num_epoch=2'),
                   ('weight_dtype=float32', 'weight_dtype=bfloat16')):
    r = copy.deepcopy(RECIPE)
    assert old in r['maxtext_args']
    r['maxtext_args'] = [new if a == old else a for a in r['maxtext_args']]
    path = tmp_path / 'r.json'
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
      itsft.load_recipe(path)


def test_recipe_bound_mismatch_refused():
  with pytest.raises(ValueError):
    itsft.load_recipe(tokens=[5000] * itsft.DATA_ROWS)   # a different bound than 267


# ------------------------------------------------------------------------------------------------ prep record and line
def good_record(meta='a' * 64):
  return dict(schema=itsft.PREP_SCHEMA, repo=itsft.IT_REPO, revision=itsft.IT_REVISION, checkpoint=itsft.IT_ITEMS,
              tokenizer='identical', round_trip=dict(converted=600, compared=600, nonfinite=0, max_abs_diff=0.0,
                                                     checkpoint_metadata_sha256=meta))


def test_marker_ok_accepts_a_good_record():
  assert itsft.marker_ok(good_record()) == (True, '')
  assert itsft.marker_ok(dict(good_record(), tokenizer='vocabulary', tokenizer_differs=['model.merges', 'post_processor'])) == (True, '')
  assert itsft.marker_ok(dict(good_record(), tokenizer='vocabulary', tokenizer_differs=[])) == (True, '')
  assert itsft.TOKENIZER_UNUSED == prep_check.TOKENIZER_UNUSED


@pytest.mark.parametrize('change', [dict(schema='x'), dict(revision='0' * 40), dict(checkpoint='gs://rebecca_east5/y/0/items'),
                                    dict(tokenizer=None), dict(round_trip=dict(converted=0, max_abs_diff=0.0)),
                                    dict(round_trip=dict(converted=600, max_abs_diff=0.5)),
                                    dict(round_trip=dict(converted=600, max_abs_diff=None)),
                                    dict(round_trip=dict(converted=600, nonfinite=1, max_abs_diff=0.0, checkpoint_metadata_sha256='a' * 64)),
                                    dict(round_trip=dict(converted=600, nonfinite=0, max_abs_diff=0.0)),
                                    dict(tokenizer='vocabulary', tokenizer_differs=['model.vocab']),
                                    dict(tokenizer='vocabulary', tokenizer_differs=['model.merges', 'added_tokens']),
                                    dict(tokenizer='vocabulary', tokenizer_differs='model.merges'),
                                    dict(tokenizer='vocabulary', tokenizer_differs=None),
                                    dict(tokenizer='vocabulary', tokenizer_differs=[{'x': 1}])])
def test_marker_ok_refuses(change):
  record = dict(good_record(), **change)
  assert itsft.marker_ok(record)[0] is False


def test_parse_prep_line():
  assert itsft.parse_prep_line('PREP_READY ' + json.dumps(good_record())) == ('READY', good_record())
  assert itsft.parse_prep_line('PREP_READY {not json')[0] == 'FAILED'
  assert itsft.parse_prep_line('PREP_FAILED snapshot') == ('FAILED', 'snapshot')
  assert itsft.parse_prep_line('RUNNING PREP_PHASE=convert') == ('RUNNING', 'PREP_PHASE=convert')
  assert itsft.parse_prep_line('STOPPED boom')[0] == 'STOPPED'
  assert itsft.parse_prep_line('')[0] == 'STOPPED'


# ------------------------------------------------------------------------------------------------ manifest and dev eval
def test_manifest_labels_follow_state():
  run = RECIPE['experiment']
  m = itsft.manifest({})
  assert m['labels']['it-base']['saved'] is False and m['labels']['itsft-ep1']['checkpoint'] is None
  state = dict(it_prep=dict(status='READY', verified=True), runs={run: dict(status='PLACED', mpu=1, updates=267)})
  m = itsft.manifest(state)
  assert m['labels']['it-base'] == dict(run=None, update=0, checkpoint=itsft.IT_ITEMS, saved=True)
  final = m['labels']['itsft-ep1']
  assert final['checkpoint'] == f'gs://rebecca_east5/gemma4-e4b-openr1-sftrl/sft-it/{run}/checkpoints/267/model_params'
  assert final['saved'] is False
  state['runs'][run].update(status='DONE', mpu=2)
  final = itsft.manifest(state)['labels']['itsft-ep1']
  assert final['saved'] is True and final['checkpoint'].endswith('/checkpoints/534/model_params')


def test_dev_eval_reads_the_manifest(tmp_path):
  import dev_eval as dev  # noqa: E402
  screen = dev.screen
  assert itsft.EXP in dev.MANIFEST_EXPERIMENTS
  state = dict(it_prep=dict(status='READY', verified=True), runs={RECIPE['experiment']: dict(status='DONE', mpu=1, updates=267)})
  path = tmp_path / 'checkpoints.json'
  path.write_text(json.dumps(itsft.manifest(state)))
  entries, notes = dev.experiment_manifest_entries(itsft.EXP, path)
  assert notes == []
  got = {e['source_label']: e for e in entries}
  assert got['it-base']['saved'] is True and got['it-base']['checkpoint'] == itsft.IT_ITEMS
  assert got['itsft-ep1']['saved'] is True
  assert len(itsft.IT_ITEMS) <= dev.MAX_CHECKPOINT
  assert dev.BASE_ITEMS[itsft.EXP] == {itsft.IT_ITEMS}
  # scoped: screen_eval's own rule is unchanged afterwards, and another experiment's manifest may not name the IT items
  assert not screen.valid_checkpoint(itsft.IT_ITEMS)
  other = json.loads(path.read_text())
  other['experiment'] = 'gemma4-e4b-sft26k-cooldown'
  path.write_text(json.dumps(other))
  entries, notes = dev.experiment_manifest_entries('gemma4-e4b-sft26k-cooldown', path)
  assert {e['source_label']: e for e in entries}['it-base']['saved'] is False and notes
  # result files: only labels of this experiment may carry the IT items
  assert dev.result_checkpoint_ok(f'{itsft.EXP}--it-base', itsft.IT_ITEMS)
  assert not dev.result_checkpoint_ok('gemma4-e4b-sft26k-cooldown--x', itsft.IT_ITEMS)
  assert not dev.result_checkpoint_ok(f'{itsft.EXP}--it-base', itsft.IT_ITEMS + '/x')
  assert not dev.result_checkpoint_ok(f'{itsft.EXP}--it-base', [itsft.IT_ITEMS]) and not dev.result_checkpoint_ok(f'{itsft.EXP}--x', {})
  assert dev.result_checkpoint_ok('x', 'gs://rebecca_east5/a/checkpoints/2/model_params')


# ------------------------------------------------------------------------------------------------ staging command
def test_file_command_writes_and_verifies(tmp_path):
  dst = tmp_path / 'a' / 'b.txt'
  cmd = itsft.file_command(b'hello\n', str(dst))
  subprocess.run(['bash', '-c', 'set -e; ' + cmd], check=True)
  assert dst.read_bytes() == b'hello\n'
  subprocess.run(['bash', '-c', 'set -e; ' + cmd], check=True)   # second run: already there
  dst.write_bytes(b'other')
  subprocess.run(['bash', '-c', 'set -e; ' + cmd], check=True)   # replaced
  assert dst.read_bytes() == b'hello\n'


def test_prep_files_fit_inline_staging():
  for name, src in itsft.PREP_FILES:
    assert src.exists(), name
    itsft.file_command(src.read_bytes(), f'/x/{name}')   # raises when too large


# ------------------------------------------------------------------------------------------------ preparation flow (stubbed)
class FakeTrainer(itsft.Trainer):
  def __init__(self, answers):
    self.state = dict(runs={RECIPE['experiment']: dict(status='PENDING', step=0)}, placements={}, it_prep=dict(status='PENDING',
                                                                                                               failures=0))
    self.answers, self.commands, self.released, self.staged = list(answers), [], [], 0
    self.pool_note = ''

  def src(self):
    return '/home/rebecca/e4b-openr1/src-x'

  def save(self):
    pass

  def observe(self, p, state_name, **detail):
    return {}

  def slice_ok(self, p):
    return True

  def set_phase(self, p, phase, **kw):
    p['phase'] = phase

  def stage(self, p):
    self.staged += 1
    return True


@pytest.fixture
def fake_ssh(monkeypatch):
  def install(trainer):
    def ssh(p, command, worker, timeout=300, check=True, agent=False):
      trainer.commands.append((worker, command))
      out = trainer.answers.pop(0) if trainer.answers else ''
      return subprocess.CompletedProcess([], 0, stdout=out + '\n', stderr='')
    monkeypatch.setattr(sweep, 'ssh', ssh)

    def release(self, p, why):
      trainer.released.append(why)
      p.pop('prep_unit', None)
      p['phase'] = 'RELEASING'
    monkeypatch.setattr(itsft.s60.Supervisor, 'release', release, raising=False)
    monkeypatch.setattr(sweep.Supervisor, 'release', release)
  return install


def placement():
  return dict(session='abcdef123456', phase='WAIT_PREPARE', tpu_name='t', zone='us-east5-a', hosts=4, polled_at=0)


def test_prep_starts_then_ready_then_stages(fake_ssh):
  unit = f'{itsft.TRAIN_UNIT}-itprep-abcdef12'
  t = FakeTrainer([unit, 'RUNNING PREP_PHASE=convert', 'PREP_READY ' + json.dumps(good_record())])
  fake_ssh(t)
  p = placement()
  t.drive(p)
  assert p['prep_unit'] == unit and t.state['it_prep']['status'] == 'RUNNING' and t.commands[0][0] == 0
  assert 'prep_it.sh' in t.commands[0][1] and 'CKPT_PREFIX=' + itsft.IT_PREFIX in t.commands[0][1]
  t.drive(p)   # within PREP_POLL: no ssh
  assert len(t.commands) == 1
  p['polled_at'] = 0
  t.drive(p)
  assert t.state['it_prep']['status'] == 'RUNNING' and p['phase'] == 'WAIT_PREPARE'
  p['polled_at'] = 0
  t.drive(p)
  assert t.state['it_prep']['status'] == 'READY' and t.staged == 1 and p['phase'] == 'READY'
  assert itsft.manifest(t.state)['labels']['it-base']['saved'] is True and t.state['it_prep']['verified'] is True


def test_prep_failures_hold_after_the_limit(fake_ssh):
  t = FakeTrainer([])
  fake_ssh(t)
  for n in range(itsft.MAX_PREP_FAILURES):
    p = placement()
    unit = f'{itsft.TRAIN_UNIT}-itprep-abcdef12'
    t.answers = [unit, 'PREP_FAILED text config differs', '']   # start, poll, stop on release
    t.drive(p)
    p['polled_at'] = 0
    t.drive(p)
    assert p['phase'] == 'RELEASING' and t.state['it_prep']['failures'] == n + 1
  assert t.state['it_prep'].get('held')
  assert t.wants_slot() is False and 'held' in t.pool_note


def test_crash_after_counting_a_failure_does_not_count_it_again(fake_ssh, monkeypatch):
  t = FakeTrainer([f'{itsft.TRAIN_UNIT}-itprep-abcdef12', 'PREP_FAILED text config differs'])
  fake_ssh(t)
  p = placement()
  t.drive(p)
  p['polled_at'] = 0

  def crash(self, p, why):   # the controller dies in release(), after prep_failed saved
    raise SystemExit('crash')
  monkeypatch.setattr(itsft.Trainer, 'release', crash)
  with pytest.raises(SystemExit):
    t.drive(p)
  assert t.state['it_prep']['failures'] == 1 and p['prep_release'] and p['prep_unit']
  monkeypatch.undo()
  fake_ssh(t)
  t.answers = ['PREP_FAILED text config differs', 'STOPPED']   # the restart must not read the result again
  p['polled_at'] = 0
  p['phase_at'] = 0   # past WAIT_DEADLINE: a failing slice probe must not count the failure again either

  def probe_fails(self, p):
    raise RuntimeError('describe timed out')
  monkeypatch.setattr(FakeTrainer, 'slice_ok', probe_fails)
  t.drive(p)
  assert t.state['it_prep']['failures'] == 1 and p['phase'] == 'RELEASING' and t.released


def test_release_stop_check_needs_a_known_inactive_state(fake_ssh, tmp_path):
  t = FakeTrainer([''])
  fake_ssh(t)
  p = dict(placement(), prep_unit='u')
  t.release(p, 'why')
  command = t.commands[-1][1]
  bin_dir = tmp_path / 'bin'
  bin_dir.mkdir()
  for state, expected in (('inactive', 'STOPPED'), ('failed', 'STOPPED'), ('active', 'NOT_STOPPED active'), ('', 'NOT_STOPPED')):
    (bin_dir / 'systemctl').write_text(f'#!/bin/sh\n[ "$1" = is-active ] && {{ [ -n "{state}" ] && echo {state}; exit 3; }}\nexit 1\n')
    (bin_dir / 'sudo').write_text('#!/bin/sh\nshift; exec "$@"\n')
    for f in bin_dir.iterdir():
      f.chmod(0o755)
    r = subprocess.run(['bash', '-c', command], capture_output=True, text=True, env=dict(os.environ, PATH=f'{bin_dir}:/usr/bin:/bin'))
    assert r.stdout.strip() == expected, (state, r.stdout)


def test_prep_failed_counts_once_per_placement_and_without_a_record(fake_ssh):
  t = FakeTrainer(['', ''])
  del t.state['it_prep']   # a fresh run whose probe failed before preparation started
  fake_ssh(t)
  p = dict(placement(), prep_unit='u')
  t.prep_failed(p, 'probe errors')
  p['phase'] = 'WAIT_PREPARE'   # e.g. the manifest write after the save raised, and the handler fails it again
  p['prep_unit'] = 'u'
  t.prep_failed(p, 'probe errors')
  assert t.state['it_prep']['failures'] == 1 and len(t.released) == 2


def test_bad_record_is_a_failure(fake_ssh):
  bad = dict(good_record(), round_trip=dict(converted=600, max_abs_diff=1.0))
  t = FakeTrainer([f'{itsft.TRAIN_UNIT}-itprep-abcdef12', 'PREP_READY ' + json.dumps(bad), ''])
  fake_ssh(t)
  p = placement()
  t.drive(p)
  p['polled_at'] = 0
  t.drive(p)
  assert t.state['it_prep']['status'] == 'FAILED' and t.staged == 0 and t.released
  assert not t.state['it_prep'].get('held')


def test_deadline_fails_the_attempt(fake_ssh):
  t = FakeTrainer([f'{itsft.TRAIN_UNIT}-itprep-abcdef12', 'RUNNING PREP_PHASE=convert', ''])
  fake_ssh(t)
  p = placement()
  t.drive(p)
  p['polled_at'], p['prep_started'] = 0, 0
  t.drive(p)
  assert t.state['it_prep']['status'] == 'FAILED' and 'no result' in t.state['it_prep']['error']


def test_every_placement_rechecks_the_record(fake_ssh):
  unit = f'{itsft.TRAIN_UNIT}-itprep-abcdef12'
  t = FakeTrainer([unit, 'PREP_READY ' + json.dumps(good_record())])
  t.state['it_prep'] = dict(status='READY', record=good_record())
  fake_ssh(t)
  p = placement()
  t.drive(p)
  assert t.staged == 0 and p['prep_unit'] == unit
  p['polled_at'] = 0
  t.drive(p)
  assert t.staged == 1 and p['phase'] == 'READY' and p['prep_ok']


def test_changed_metadata_is_refused(fake_ssh):
  t = FakeTrainer([f'{itsft.TRAIN_UNIT}-itprep-abcdef12', 'PREP_READY ' + json.dumps(good_record('b' * 64)), ''])
  t.state['it_prep'] = dict(status='READY', record=good_record('a' * 64))
  fake_ssh(t)
  p = placement()
  t.drive(p)
  p['polled_at'] = 0
  t.drive(p)
  assert t.staged == 0 and t.state['it_prep']['status'] == 'FAILED' and 'metadata' in t.state['it_prep']['error']
  assert t.state['it_prep'].get('held')
  assert itsft.manifest(t.state)['labels']['it-base']['saved'] is False


def test_hold_line_holds_at_once(fake_ssh):
  t = FakeTrainer([f'{itsft.TRAIN_UNIT}-itprep-abcdef12', 'PREP_FAILED HOLD checkpoint metadata differs', ''])
  fake_ssh(t)
  p = placement()
  t.drive(p)
  p['polled_at'] = 0
  t.drive(p)
  assert t.state['it_prep']['failures'] == 1 and t.state['it_prep'].get('held')
  assert t.wants_slot() is False


def test_probe_failure_is_not_counted(fake_ssh, monkeypatch):
  t = FakeTrainer([f'{itsft.TRAIN_UNIT}-itprep-abcdef12'])
  fake_ssh(t)
  p = placement()
  t.drive(p)
  monkeypatch.setattr(sweep, 'ssh', lambda *a, **k: subprocess.CompletedProcess([], 255, stdout='', stderr='timeout'))
  p['polled_at'] = 0
  t.drive(p)
  assert t.state['it_prep']['status'] == 'RUNNING' and t.state['it_prep']['failures'] == 0 and p['phase'] == 'WAIT_PREPARE'


def test_dispatch_errors_end_at_the_wait_deadline(fake_ssh, monkeypatch):
  t = FakeTrainer([])
  fake_ssh(t)

  def boom(*a, **k):
    raise RuntimeError('ssh timed out')
  monkeypatch.setattr(sweep, 'ssh', boom)
  p = placement()
  p['phase_at'] = __import__('time').time()
  t.drive(p)
  assert p['phase'] == 'WAIT_PREPARE' and t.state['it_prep']['failures'] == 0
  p['polled_at'], p['phase_at'] = 0, 0
  t.drive(p)
  assert p['phase'] == 'RELEASING' and t.state['it_prep']['failures'] == 1


def test_dispatch_command_survives_reset_failed(fake_ssh):
  t = FakeTrainer([f'{itsft.TRAIN_UNIT}-itprep-abcdef12'])
  fake_ssh(t)
  p = placement()
  t.drive(p)
  command = t.commands[0][1]
  # set -e covers staging only; systemd_run (which starts with a reset-failed that fails for a new unit) runs after set +e
  assert command.index('set +e') < command.index('reset-failed') and 'SESSION=abcdef123456' in command
  # a finished unit's log (with its result line) is not truncated by a redispatch
  assert command.index('grep -qaE') < command.index(': > ')
  assert p['prep_unit'] and t.state['it_prep']['status'] == 'RUNNING'


def test_closed_claim_stops_driving(fake_ssh):
  t = FakeTrainer([])
  fake_ssh(t)
  p = placement()
  p['closed'] = 1.0
  t.drive(p)
  assert t.commands == [] and t.staged == 0


def test_training_is_v5p32_only_with_the_validated_layout():
  assert itsft.ACCELERATORS == ('v5p-32',)
  t = FakeTrainer([])
  t.state['layout_index'] = {'v5p-32': 5}   # an out-of-memory fallback would have moved it
  lay = t.layout('v5p-32')
  assert lay['name'] == 'fsdp16-pdbs2' and lay['per_device_batch_size'] * lay['devices'] == 32
  with pytest.raises(RuntimeError):
    t.layout('v5p-16')


def test_headline_eval_may_use_v5p64_and_the_60k_eval_list_is_untouched(monkeypatch):
  ev = itsft.ev
  for name in ('EXP', 'TRAIN_RUN', 'RUN_DIR', 'TRAIN_STATE', 'LABELS', 'ACCELERATORS', 'configure', 'script_bytes'):
    monkeypatch.setattr(ev, name, getattr(ev, name))   # restored after the test
  monkeypatch.setattr(itsft.sweep, 'UNIT', itsft.sweep.UNIT)
  monkeypatch.setattr(itsft, 'RECIPE', {})
  default = ev.ACCELERATORS
  monkeypatch.setattr(ev, 'configure', lambda: None)
  monkeypatch.setattr(ev, 'script_bytes', lambda: None)
  monkeypatch.setattr(itsft, 'load_recipe', lambda: dict(experiment='itsft-test'))
  assert default == ('v5p-32', 'v5p-16')   # eval_60k's own list (the 60K eval) keeps v5p-64 off
  itsft.configure_eval()
  assert ev.ACCELERATORS == itsft.EVAL_ACCELERATORS == ('v5p-64', 'v5p-32', 'v5p-16')
  assert all(a in itsft.sweep.LAYOUTS for a in itsft.EVAL_ACCELERATORS)
  assert [layout['processes'] for layout in itsft.sweep.LAYOUTS['v5p-64']] == [8, 8]   # 8 hosts x 4 chips = 32 engines
  assert ev.Supervisor.usable(object.__new__(itsft.Evaluator)) == list(itsft.EVAL_ACCELERATORS)
  assert itsft.ACCELERATORS == ('v5p-32',)   # training is not widened


def test_upsert_registry_row_adds_or_syncs_accelerators_only():
  entry = dict(id='e', title='new title', compatible_accelerators=['v5p-64', 'v5p-32'], allowed_regions=['us-east5'])
  data = dict(experiments=[dict(id='other', compatible_accelerators=['v6e-8'])])
  assert itsft.upsert_registry_row(data, entry) == 'added' and data['experiments'][-1] is entry
  data = dict(experiments=[dict(id='e', title='old title', compatible_accelerators=['v5p-32', 'v5p-16'], allowed_regions=['x'],
                                assigned_resource_ids=['slot:0'])])
  assert itsft.upsert_registry_row(data, entry) == 'accelerators'
  assert data['experiments'] == [dict(id='e', title='old title', compatible_accelerators=['v5p-64', 'v5p-32'], allowed_regions=['x'],
                                      assigned_resource_ids=['slot:0'])]   # nothing else of the row changes
  assert data['experiments'][0]['compatible_accelerators'] is not entry['compatible_accelerators']
  assert itsft.upsert_registry_row(data, entry) is None   # already up to date


def test_no_launch_on_a_closed_claim(monkeypatch):
  called = []
  monkeypatch.setattr(sweep.Supervisor, 'start_train', lambda self, p, name: called.append(name))
  t = FakeTrainer([])
  assert t.start_train(dict(closed=1.0), 'x') is None and called == []
  t.start_train(dict(), 'x')
  assert called == ['x']


def test_lost_dispatch_answer_redispatches_instead_of_failing(fake_ssh, monkeypatch):
  unit = f'{itsft.TRAIN_UNIT}-itprep-abcdef12'
  t = FakeTrainer([])
  fake_ssh(t)

  def lost(*a, **k):
    raise RuntimeError('ssh timed out')
  real = sweep.ssh
  monkeypatch.setattr(sweep, 'ssh', lost)
  p = placement()
  p['phase_at'] = __import__('time').time()
  t.drive(p)
  assert p['prep_unit'] == unit and p['prep_dispatched'] is False and t.state['it_prep']['failures'] == 0
  monkeypatch.setattr(sweep, 'ssh', real)
  t.answers = [unit]
  p['polled_at'] = 0
  t.drive(p)   # redispatch, not a STOPPED probe
  assert p['prep_dispatched'] is True and 'prep_it.sh' in t.commands[-1][1] and t.state['it_prep']['failures'] == 0


def test_it_base_stays_saved_through_rechecks():
  state = dict(it_prep=dict(status='RUNNING', verified=True), runs={})
  assert itsft.manifest(state)['labels']['it-base']['saved'] is True
  state['it_prep']['held'] = 'checkpoint changed'
  assert itsft.manifest(state)['labels']['it-base']['saved'] is False


# ------------------------------------------------------------------------------------------------ prep_check.py
def write_json(path, value):
  path.write_text(json.dumps(value))
  return path


def test_config_diff(tmp_path):
  base = dict(architectures=['Gemma4ForConditionalGeneration'], text_config=dict(hidden_size=2560, num_hidden_layers=42, dtype='bf16'))
  it = copy.deepcopy(base)
  it['text_config']['dtype'] = 'float32'
  assert prep_check.config_diff(write_json(tmp_path / 'i.json', it), write_json(tmp_path / 'b.json', base)) == ([], False)
  it['text_config']['num_hidden_layers'] = 40
  assert prep_check.config_diff(write_json(tmp_path / 'i.json', it), write_json(tmp_path / 'b.json', base)) == (['num_hidden_layers'], False)
  it = dict(base, architectures=['X'])
  assert prep_check.config_diff(write_json(tmp_path / 'i.json', it), write_json(tmp_path / 'b.json', base))[1] is True


def test_tokenizer_relation(tmp_path):
  base = dict(model=dict(type='BPE', vocab={'a': 0, 'b': 1, 'ab': 2}, merges=[['a', 'b']], byte_fallback=True),
              added_tokens=[dict(id=3, content='<bos>', special=True)], normalizer=None, pre_tokenizer=dict(type='Split'),
              post_processor=dict(type='TemplateProcessing', single=['<bos>', '$A']), decoder=dict(type='Fuse'), truncation=None)
  b = write_json(tmp_path / 'b.json', base)

  def rel(**change):
    it = copy.deepcopy(base)
    for key, value in change.items():
      if key.startswith('model_'):
        it['model'][key[len('model_'):]] = value
      else:
        it[key] = value
    return prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', it), b)

  assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', base), b) == ('identical', [])
  assert rel(truncation=dict(max_length=8)) == ('vocabulary', [])   # sections outside the vocabulary are not compared
  # what E4B-it @ ee0ef60 differs in: more merges and its own post_processor (both unused: the base tokenizer is used)
  assert rel(model_merges=[['a', 'b'], ['b', 'a']]) == ('vocabulary', ['model.merges'])
  assert rel(post_processor=dict(type='TemplateProcessing', single=['$A'])) == ('vocabulary', ['post_processor'])
  assert rel(model_merges=[], post_processor=None) == ('vocabulary', ['model.merges', 'post_processor'])
  # anything that changes which id means which token, or how text maps to ids and back, refuses
  assert rel(model_vocab={'a': 0, 'b': 2, 'ab': 1}) == (None, ['model.vocab'])
  assert rel(model_vocab={'a': 0, 'b': 1}, model_merges=[]) == (None, ['model.merges', 'model.vocab'])
  assert rel(model_type='Unigram') == (None, ['model.type'])
  assert rel(model_byte_fallback=False) == (None, ['model.byte_fallback'])
  assert rel(model_unk_token='<unk>') == (None, ['model.unk_token'])
  assert rel(added_tokens=[dict(id=3, content='<bos>', special=False)]) == (None, ['added_tokens'])
  assert rel(normalizer=dict(type='NFKC')) == (None, ['normalizer'])
  assert rel(pre_tokenizer=None) == (None, ['pre_tokenizer'])
  assert rel(decoder=None) == (None, ['decoder'])
  assert rel(model=None) == (None, ['IT: no token -> id vocabulary object'])
  assert rel(model_vocab={})[0] is None
  no_vocab = write_json(tmp_path / 'nv.json', dict(base, model=dict(type='BPE', vocab={}, merges=[])))
  assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', dict(base, model=dict(type='BPE', vocab={}, merges=[]),
                                                                            truncation=1)), no_vocab)[0] is None
  assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', [1]), b)[0] is None
  # malformed vocabularies refuse even when both sides match, byte for byte or by Python equality
  for bad in ([1], dict(model=None), dict(model=dict(vocab={})), dict(model=dict(vocab=[['a', 0.0]])),
              dict(model=dict(vocab={'a': 0, 'b': 0})), dict(model=dict(vocab={'a': -1})), dict(model=dict(vocab={'a': '0'}))):
    same = write_json(tmp_path / 's.json', bad)
    assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', bad), same)[0] is None, bad
  listed = dict(model=dict(type='Unigram', vocab=[['a', 0.0], ['b', -1.0]]))
  assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', dict(listed, truncation=1)),
                                       write_json(tmp_path / 'l.json', listed))[0] is None
  assert rel(model_vocab={'a': 0, 'b': True, 'ab': 2})[0] is None   # True == 1 must not pass for id 1
  assert rel(model_vocab={'a': 0.0, 'b': 1, 'ab': 2})[0] is None
  assert rel(added_tokens=[dict(id=3.0, content='<bos>', special=True)]) == (None, ['added_tokens'])   # 3.0 == 3 in Python
  assert rel(added_tokens=[dict(id=3, content='<bos>', special=1)]) == (None, ['added_tokens'])   # 1 == True in Python
  assert rel(model_byte_fallback=1) == (None, ['model.byte_fallback'])
  assert rel(model_vocab={'ab': 2, 'b': 1, 'a': 0}) == ('vocabulary', [])   # key order alone is not a difference
  # an omitted field is not an explicit null
  assert rel(model_type=None) == (None, ['model.type'])
  no_type = copy.deepcopy(base)
  del no_type['model']['type']
  assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', no_type),
                                       write_json(tmp_path / 'nt.json', dict(no_type, model=dict(no_type['model'], type=None)))) \
      == (None, ['model.type'])
  no_norm = {k: v for k, v in base.items() if k != 'normalizer'}
  assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', no_norm), b) == (None, ['normalizer'])
  no_post = {k: v for k, v in base.items() if k != 'post_processor'}
  assert prep_check.tokenizer_relation(write_json(tmp_path / 'i.json', no_post),
                                       write_json(tmp_path / 'np.json', dict(no_post, post_processor=None))) == ('vocabulary', ['post_processor'])
  assert prep_check.tokenizer_relation(b, write_json(tmp_path / 'bb.json', dict(base, model=dict(base['model'], vocab={'a': False}))))[0] is None


def test_round_trip_ok():
  ok = dict(converted=10, nonfinite=0, max_abs_diff=0.0, checkpoint_metadata_sha256='c' * 64)
  assert prep_check.round_trip_ok(ok)[0]
  assert prep_check.round_trip_ok(dict(ok, max_abs_diff=prep_check.ROUND_TRIP_TOL))[0]
  assert not prep_check.round_trip_ok(dict(ok, max_abs_diff=0.1))[0]
  assert not prep_check.round_trip_ok(dict(ok, max_abs_diff=float('nan')))[0]
  assert not prep_check.round_trip_ok(dict(ok, converted=0))[0]
  assert not prep_check.round_trip_ok(dict(ok, nonfinite=2))[0]
  assert not prep_check.round_trip_ok(dict(ok, checkpoint_metadata_sha256=None))[0]


def save_numpy(path, tensors):
  safetensors_numpy = pytest.importorskip('safetensors.numpy')
  path.mkdir(parents=True, exist_ok=True)
  safetensors_numpy.save_file(tensors, str(path / 'model.safetensors'))


def test_compare_text_finds_nan_and_differences(tmp_path):
  import numpy as np
  ref = {'model.language_model.a': np.zeros(4, np.float32), 'model.language_model.b': np.ones(3, np.float32),
         'model.vision_tower.x': np.ones(2, np.float32)}
  save_numpy(tmp_path / 'ref', ref)
  save_numpy(tmp_path / 'same', ref)
  assert prep_check.compare_text(tmp_path / 'same', tmp_path / 'ref', 'numpy')[:3] == (2, 0, 0.0)
  bad = dict(ref, **{'model.language_model.a': np.array([0, 0, np.nan, 0], np.float32),
                     'model.language_model.b': np.array([1, 1.5, 1], np.float32)})
  save_numpy(tmp_path / 'bad', bad)
  count, nonfinite, diff, worst = prep_check.compare_text(tmp_path / 'bad', tmp_path / 'ref', 'numpy')
  assert (count, nonfinite, diff) == (2, 1, 0.5) and worst[0][1] == 'model.language_model.b'
  save_numpy(tmp_path / 'fewer', {'model.language_model.a': ref['model.language_model.a']})
  with pytest.raises(prep_check.Failed):
    prep_check.compare_text(tmp_path / 'fewer', tmp_path / 'ref', 'numpy')
  assert prep_check.ROUND_TRIP_TOL == itsft.ROUND_TRIP_TOL


def test_converted_line():
  assert prep_check.converted_line('x\nCONVERTED {"converted": 3}\n') == {'converted': 3}
  with pytest.raises(prep_check.Failed):
    prep_check.converted_line('nothing')


def test_prep_check_main_with_a_fake_converter(tmp_path):
  it, tok = tmp_path / 'it', tmp_path / 'tok'
  it.mkdir()
  tok.mkdir()
  cfg = dict(architectures=['G'], text_config=dict(hidden_size=8))
  for d in (it, tok):
    write_json(d / 'config.json', cfg)
    write_json(d / 'tokenizer.json', dict(model=dict(vocab={'a': 0})))
  fake = tmp_path / 'convert.py'
  fake.write_text('import json\nprint("CONVERTED " + json.dumps(dict(converted=5, checkpoint_metadata_sha256="d" * 64)))\n')
  out = tmp_path / 'marker.json'
  args = ['--recipe', str(itsft.RECIPE_PATH), '--it', str(it), '--tokenizer', str(tok), '--checkpoint', itsft.IT_ITEMS,
          '--convert', str(fake), '--maxtext', '/nonexistent', '--work', str(tmp_path), '--out', str(out)]
  old, old_compare = prep_check.MIN_FREE_GB, prep_check.compare_text
  prep_check.MIN_FREE_GB = 0
  try:
    prep_check.compare_text = lambda out, snap: (5, 0, 0.0, [])
    assert prep_check.main(args) == 0
    record = json.loads(out.read_text())
    assert itsft.marker_ok(record) == (True, '') and (record['tokenizer'], record['tokenizer_differs']) == ('identical', [])
    out.unlink()
    prep_check.compare_text = lambda out, snap: (5, 0, 0.5, [])
    assert prep_check.main(args) == 3 and not out.exists()
    prep_check.compare_text = lambda out, snap: (5, 1, 0.0, [])
    assert prep_check.main(args) == 3 and not out.exists()
    prep_check.compare_text = lambda out, snap: (5, 0, 0.0, [])
    assert prep_check.main([a if a != itsft.IT_ITEMS else itsft.IT_ITEMS + 'x' for a in args]) == 3
    # more merges and another post_processor in the IT tokenizer: the check passes and the record lists them
    write_json(it / 'tokenizer.json', dict(model=dict(vocab={'a': 0}, merges=[['a', 'a']]), post_processor=dict(type='T')))
    assert prep_check.main(args) == 0
    record = json.loads(out.read_text())
    assert (record['tokenizer'], record['tokenizer_differs']) == ('vocabulary', ['model.merges', 'post_processor'])
    assert itsft.marker_ok(record) == (True, '')
    out.unlink()
    # another vocabulary refuses before the round trip
    write_json(it / 'tokenizer.json', dict(model=dict(vocab={'b': 0})))
    prep_check.compare_text = lambda out, snap: pytest.fail('the round trip ran after a vocabulary mismatch')
    assert prep_check.main(args) == 3 and not out.exists()
  finally:
    prep_check.MIN_FREE_GB, prep_check.compare_text = old, old_compare


def test_prep_script_syntax_and_fixed_prefix():
  script = (HERE / 'itsft' / 'prep_it.sh').read_text()
  subprocess.run(['bash', '-n', str(HERE / 'itsft' / 'prep_it.sh')], check=True)
  assert f'expected={itsft.IT_PREFIX}' in script
  r = subprocess.run(['bash', str(HERE / 'itsft' / 'prep_it.sh')], capture_output=True, text=True,
                     env=dict(REPO='/x', RUNTIME='/x', CKPT_PREFIX='gs://rebecca_east5/other', FILES='/x', WORK='/tmp/x', TOKENIZER='/x',
                              SESSION='s', PATH='/usr/bin:/bin'))
  assert r.returncode == 3 and 'PREP_FAILED CKPT_PREFIX' in r.stdout


# ------------------------------------------------------------------------------------------------ prep_it.sh against a fake bucket
FAKE_GCLOUD = r'''#!/usr/bin/env python3
"""gcloud storage ls|cat|cp|rm over a local directory ($FAKE_GCS) standing for gs://; calls are logged to $FAKE_GCS.log."""
import os, shutil, sys
from pathlib import Path
root = Path(os.environ['FAKE_GCS'])
args = [a for a in sys.argv[1:] if a not in ('-q', '-r')]
open(str(root) + '.log', 'a').write(' '.join(sys.argv[1:]) + '\n')
if os.environ.get('FAKE_GCS_FAIL') and args[1] == 'ls':
    sys.stderr.write('ERROR: 503 backend error\n'); sys.exit(1)
def local(url):
    return root / url[len('gs://'):].rstrip('/')
op = args[1]
if op == 'ls':
    path = local(args[2])
    if path.exists():
        print(args[2]); sys.exit(0)
    sys.stderr.write('ERROR: (gcloud.storage.ls) One or more URLs matched no objects.\n'); sys.exit(1)
if op == 'cat':
    path = local(args[2])
    if not path.is_file():
        sys.stderr.write('not found\n'); sys.exit(1)
    sys.stdout.write(path.read_text()); sys.exit(0)
if op == 'cp':
    create_once = '--if-generation-match=0' in args
    src, dst = [a for a in args[2:] if not a.startswith('--')]
    path = local(dst)
    if create_once and path.exists():
        sys.stderr.write('412 precondition failed\n'); sys.exit(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, path); sys.exit(0)
if op == 'rm':
    path = local(args[2])
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    sys.exit(0)
sys.exit(2)
'''

FAKE_PYTHON = r'''#!/usr/bin/env bash
# stands for the runtime venv python: to_maxtext writes checkpoint metadata into the fake bucket; anything else runs python3
if [[ " $* " == *" maxtext.checkpoint_conversion.to_maxtext "* ]]; then
  for a in "$@"; do case $a in base_output_directory=*) out=${a#base_output_directory=};; esac; done
  d=$FAKE_GCS/${out#gs://}/0/items; mkdir -p "$d"; echo meta > "$d/_CHECKPOINT_METADATA"; echo CONVERTED_FAKE; exit 0
fi
exec python3 "$@"
'''


@pytest.fixture
def prep_env(tmp_path):
  bin_dir, gcs, files, runtime = tmp_path / 'bin', tmp_path / 'gcs', tmp_path / 'files', tmp_path / 'runtime'
  for d in (bin_dir, gcs, files, runtime / 'venv' / 'bin', tmp_path / 'repo' / 'third_party' / 'maxtext'):
    d.mkdir(parents=True)
  (bin_dir / 'gcloud').write_text(FAKE_GCLOUD)
  (runtime / 'venv' / 'bin' / 'python').write_text(FAKE_PYTHON)
  for f in (bin_dir / 'gcloud', runtime / 'venv' / 'bin' / 'python'):
    f.chmod(0o755)
  (files / 'it_snapshot.py').write_text('import sys, pathlib\npathlib.Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)\nprint("IT_SNAPSHOT_READY")\n')
  (files / 'recipe-itsft.json').write_text('{}')
  (files / 'convert.py').write_text('')
  # stands for prep_check.py: writes a record with the metadata sha the fake conversion produced
  meta = __import__('hashlib').sha256(b'meta\n').hexdigest()
  record = dict(schema=itsft.PREP_SCHEMA, repo=itsft.IT_REPO, revision=itsft.IT_REVISION, checkpoint=itsft.IT_ITEMS,
                tokenizer='vocabulary', tokenizer_differs=['model.merges', 'post_processor'],
                round_trip=dict(converted=600, compared=600, nonfinite=0, max_abs_diff=0.0, checkpoint_metadata_sha256=meta))
  (files / 'prep_check.py').write_text(
      'import json, sys\nargs = sys.argv[1:]\nout = args[args.index("--out") + 1]\n'
      f'json.dump({record!r}, open(out, "w"))\n'
      'print("PREP_CHECK_OK")\n')
  env = dict(REPO=str(tmp_path / 'repo'), RUNTIME=str(runtime), CKPT_PREFIX=itsft.IT_PREFIX, FILES=str(files), WORK=str(tmp_path / 'work'),
             TOKENIZER=str(tmp_path / 'tok'), SESSION='sess1', FAKE_GCS=str(gcs), PATH=f'{bin_dir}:/usr/bin:/bin', HOME=str(tmp_path))
  prefix = gcs / itsft.IT_PREFIX[len('gs://'):]

  def run(**extra):
    r = subprocess.run(['bash', str(HERE / 'itsft' / 'prep_it.sh')], capture_output=True, text=True, env=dict(env, **extra), timeout=60)
    lines = [line for line in r.stdout.splitlines() if line.startswith(('PREP_READY', 'PREP_FAILED'))]
    return r, (lines[0] if lines else ''), r.stdout
  return run, prefix, meta


def test_prep_script_converts_then_reuses_the_record(prep_env):
  run, prefix, meta = prep_env
  r, line, out = run()
  assert r.returncode == 0 and line.startswith('PREP_READY'), out + r.stderr
  assert 'PREP_PHASE=convert' in out and (prefix / '0/items/_CHECKPOINT_METADATA').exists()
  assert (prefix.parent / (prefix.name + '.convert-lock')).read_text().startswith('sess1 ')
  assert json.loads((prefix / 'itsft-prep.json').read_text())['round_trip']['checkpoint_metadata_sha256'] == meta
  r, line, out = run()   # quick path
  assert r.returncode == 0 and line.startswith('PREP_READY') and 'PREP_PHASE=snapshot' not in out
  kind, detail = itsft.parse_prep_line(line)   # the controller gets the whole new-format record and accepts it
  assert kind == 'READY' and detail['tokenizer_differs'] == ['model.merges', 'post_processor']
  assert itsft.marker_ok(detail) == (True, '')


def test_prep_script_holds_when_the_checkpoint_changed(prep_env):
  run, prefix, _ = prep_env
  assert run()[0].returncode == 0
  (prefix / '0/items/_CHECKPOINT_METADATA').write_text('other\n')
  r, line, _ = run()
  assert r.returncode == 3 and line.startswith('PREP_FAILED HOLD')
  kind, detail = itsft.parse_prep_line(line)
  assert kind == 'FAILED' and detail.startswith('HOLD')


def test_prep_script_removes_a_dead_partial_conversion(prep_env):
  run, prefix, _ = prep_env
  (prefix / '0' / 'junk').mkdir(parents=True)   # no metadata, no lock: a dead conversion's leftovers
  r, line, out = run()
  assert r.returncode == 0 and 'PREP_PHASE=remove_partial' in out and not (prefix / '0' / 'junk').exists()


def test_prep_script_holds_on_a_lock_without_a_checkpoint(prep_env):
  run, prefix, _ = prep_env
  lock = prefix.parent / (prefix.name + '.convert-lock')
  lock.parent.mkdir(parents=True, exist_ok=True)
  lock.write_text('old 1000\n')   # a conversion died holding it: never taken over
  (prefix / '0' / 'part').mkdir(parents=True)
  r, line, out = run(LOCK_WAIT='0')
  assert r.returncode == 3 and line.startswith('PREP_FAILED HOLD conversion lock') and (prefix / '0' / 'part').exists()
  assert lock.read_text() == 'old 1000\n'


def test_prep_script_skips_conversion_when_a_lock_holder_finished(prep_env):
  run, prefix, _ = prep_env
  lock = prefix.parent / (prefix.name + '.convert-lock')
  (prefix / '0' / 'items').mkdir(parents=True)
  (prefix / '0' / 'items' / '_CHECKPOINT_METADATA').write_text('meta\n')
  lock.write_text('other 1000\n')
  r, line, out = run(LOCK_WAIT='0')
  assert r.returncode == 0 and 'PREP_CONVERT_EXISTS' in out and 'PREP_PHASE=convert' not in out


def test_prep_script_metadata_read_error_is_not_a_mismatch(prep_env, tmp_path):
  run, prefix, _ = prep_env
  assert run()[0].returncode == 0
  # the metadata path lists but cannot be read (a directory stands for an unreadable object in the fake)
  meta = prefix / '0/items/_CHECKPOINT_METADATA'
  meta.unlink()
  meta.mkdir()
  r, line, _ = run()
  assert r.returncode == 3 and line.startswith('PREP_FAILED storage error reading') and 'HOLD' not in line


def test_prep_script_storage_error_is_not_absence(prep_env):
  run, prefix, _ = prep_env
  r, line, out = run(FAKE_GCS_FAIL='1')
  assert r.returncode == 3 and line.startswith('PREP_FAILED storage error') and not prefix.exists()
