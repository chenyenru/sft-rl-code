"""Run with Jobman's venv: ~/.venvs/jobman-v4/bin/python -m pytest -q controller/test_claim_assignments.py"""
import os
from pathlib import Path
import shutil
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_assignments as ca  # pylint: disable=wrong-import-position

REAL = Path(os.path.expanduser('~/.local/state/jobman/control-board.yaml'))


def registry(tmp_path, experiments):
  base = yaml.safe_load(REAL.read_text()) if REAL.exists() else {'version': 1}
  base['experiments'] = experiments
  p = tmp_path / 'control-board.yaml'
  p.write_text(yaml.safe_dump(base, sort_keys=False))
  return p


def exp(eid, assigned=(), acc=('v6e-8', 'v6e-32')):
  return {'id': eid, 'title': eid, 'allowed_regions': ['us-east5'], 'compatible_accelerators': list(acc),
          'assigned_resource_ids': list(assigned)}


def assigned(path):
  return {e['id']: e.get('assigned_resource_ids') or [] for e in yaml.safe_load(path.read_text())['experiments']}


ACTIVE = {'lifecycle': 'ACTIVE'}


def test_claim_then_close_round_trip(tmp_path):
  p = registry(tmp_path, [exp('e4b'), exp('other')])
  states = {'e4b': ACTIVE, 'other': ACTIVE}
  assert 'assigned to e4b' in ca.assign(tmp_path, p, states, 'e4b', 'slot:1', 'run-1')
  assert assigned(p)['e4b'] == ['slot:1']
  assert ca.release(tmp_path, p, states, 'slot:1', 'run-other') == 'nothing recorded for this claim'
  assert 'released' in ca.release(tmp_path, p, states, 'slot:1', 'run-1')
  assert assigned(p)['e4b'] == []
  assert (tmp_path / 'control-board.yaml.prev').exists()


def test_borrowed_slot_returns_to_its_owner(tmp_path):
  p = registry(tmp_path, [exp('codeforces', acc=('v6e-8',)), exp('vero', assigned=['named:2', 'other:0'], acc=('v6e-8',))])
  states = {'codeforces': ACTIVE, 'vero': ACTIVE}
  note = ca.assign(tmp_path, p, states, 'codeforces', 'named:2', 'run-9', allowed={'vero'})
  assert 'borrowed from vero' in note
  assert assigned(p) == {'codeforces': ['named:2'], 'vero': ['other:0']}
  ca.release(tmp_path, p, states, 'named:2', 'run-9')
  assert assigned(p) == {'codeforces': [], 'vero': ['other:0', 'named:2']}


def test_active_owner_without_approval_is_left_alone(tmp_path):
  p = registry(tmp_path, [exp('e4b'), exp('vero', assigned=['named:2'])])
  note = ca.assign(tmp_path, p, {'e4b': ACTIVE, 'vero': ACTIVE}, 'e4b', 'named:2', 'run-1')
  assert 'left alone' in note and assigned(p)['vero'] == ['named:2'] and not (tmp_path / ca.LEDGER).exists()


def test_stale_owner_loses_the_slot_for_good(tmp_path):
  p = registry(tmp_path, [exp('e4b'), exp('old', assigned=['slot:1'])])
  states = {'e4b': ACTIVE, 'old': {'lifecycle': 'COMPLETED'}}
  ca.assign(tmp_path, p, states, 'e4b', 'slot:1', 'run-1')
  ca.release(tmp_path, p, states, 'slot:1', 'run-1')
  assert assigned(p) == {'e4b': [], 'old': []}  # a finished experiment does not get it back


def test_deliberate_assignment_is_never_removed(tmp_path):
  p = registry(tmp_path, [exp('e4b', assigned=['slot:1'])])
  assert ca.assign(tmp_path, p, {'e4b': ACTIVE}, 'e4b', 'slot:1', 'run-1') == 'already assigned'
  assert ca.release(tmp_path, p, {'e4b': ACTIVE}, 'slot:1', 'run-1') == 'nothing recorded for this claim'
  assert assigned(p)['e4b'] == ['slot:1']


def test_invalid_registry_is_not_written(tmp_path):
  p = registry(tmp_path, [exp('e4b'), exp('dup', assigned=['slot:1'])])
  before = p.read_text()
  data = yaml.safe_load(before)
  data['experiments'][0]['assigned_resource_ids'] = ['slot:1']  # same slot in two experiments: Jobman rejects this
  with pytest.raises(Exception):
    ca._save(p, data)  # pylint: disable=protected-access
  assert p.read_text() == before


def test_real_registry_copy_round_trip(tmp_path):
  if not REAL.exists():
    pytest.skip('no Jobman registry on this machine')
  p = tmp_path / 'control-board.yaml'
  shutil.copy2(REAL, p)
  before = assigned(p)
  data = yaml.safe_load(p.read_text())
  states = {e['id']: ACTIVE for e in data['experiments']}
  eid = 'gemma4-e4b-openr1-codeforces-lowdata-sft'
  owner = next((k for k, v in before.items() if 'olmo3-v6e8-retry4-east5b-20260826:2' in v), None)
  if eid not in before or owner is None:
    pytest.skip('registry no longer has the codeforces slot under another owner')
  ca.assign(tmp_path, p, states, eid, 'olmo3-v6e8-retry4-east5b-20260826:2', 'run-x', allowed={owner})
  ca.release(tmp_path, p, states, 'olmo3-v6e8-retry4-east5b-20260826:2', 'run-x')
  after = assigned(p)
  assert {k: sorted(v) for k, v in after.items()} == {k: sorted(v) for k, v in before.items()}
