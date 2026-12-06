"""Offline checks for the 26K sweep supervisor's eval protocol pin and eval accelerators (sweep.json, user 2026-11-29)."""
import itertools
import json
from pathlib import Path
import sys
import types

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import supervisor as sweep  # noqa: E402

PIN = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'
PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'   # every DONE 26K eval result
EVERYTHING = [a for a in sweep.PREFERENCE if a in sweep.LAYOUTS]
V5P_EVALS = ['v5p-64', 'v5p-32', 'v5p-16']


@pytest.fixture(autouse=True)
def restore_globals(monkeypatch):
  for name in ('EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_ACCELERATORS'):
    monkeypatch.setattr(sweep, name, getattr(sweep, name))


def test_import_leaves_every_eval_accelerator():
  """Importers (eval_codeforces.py on v6e-8, supervise_60k.py, ...) never call main(), so they keep every type."""
  assert sweep.EVAL_ACCELERATORS is None
  assert sweep.SWEEP['eval_accelerators'] == V5P_EVALS


def test_protocol_comes_from_the_pinned_commit():
  tree = sweep.EVAL_SHA
  sweep.use_protocol_at(PIN)
  assert sweep.EVAL_SHA == PROTOCOL_SHA != tree
  assert sorted(sweep.EVAL_PROTOCOL['benchmarks']) == ['aime26', 'gsm8k_platinum', 'math500']
  fake = types.SimpleNamespace()
  assert sweep.Supervisor.eval_out(fake, 'full-fp32w-const-lr3e-5-ep4').endswith(f'/eval/{PROTOCOL_SHA[:12]}/full-fp32w-const-lr3e-5-ep4')
  done = sweep.HERE / 'runs' / sweep.EXPERIMENT_ID / 'results'
  for path in done.glob('eval-*.json'):
    assert json.loads(path.read_text())['protocol_sha256'] == [PROTOCOL_SHA], path


def fake_supervisor(pins, evals):
  runs = {f'r{i}': dict(pin=None if acc is None else dict(accelerator=acc)) for i, acc in enumerate(pins)}
  return types.SimpleNamespace(state=dict(runs=runs), unplaced=lambda: list(runs), eval_todo=lambda: list(evals))


def old_usable(s):
  pins = [s.state['runs'][n].get('pin') for n in s.unplaced()]
  if not pins or any(x is None for x in pins) or s.eval_todo():
    return [a for a in sweep.PREFERENCE if a in sweep.LAYOUTS]
  return [a for a in sweep.PREFERENCE if a in {x['accelerator'] for x in pins}]


CASES = [pins for n in range(3) for pins in itertools.product([None, 'v5p-64', 'v6e-32'], repeat=n)]


@pytest.mark.parametrize('pins', CASES)
@pytest.mark.parametrize('evals', [[], ['full-fp32w-const-lr3e-5-ep4']])
def test_usable_unchanged_without_eval_accelerators(pins, evals):
  s = fake_supervisor(pins, evals)
  assert sweep.Supervisor.usable(s) == old_usable(s)


@pytest.mark.parametrize('pins', CASES)
@pytest.mark.parametrize('evals', [[], ['full-fp32w-const-lr3e-5-ep4']])
def test_usable_with_eval_accelerators(monkeypatch, pins, evals):
  monkeypatch.setattr(sweep, 'EVAL_ACCELERATORS', V5P_EVALS)
  s, got = fake_supervisor(pins, evals), None
  got = sweep.Supervisor.usable(s)
  if None in pins or not (pins or evals):
    assert got == EVERYTHING                     # an untrained run starts anywhere; nothing to do changes nothing
  elif evals:
    assert got == [a for a in EVERYTHING if a in set(V5P_EVALS) | set(pins)]
    assert 'v6e-8' not in got and ('v6e-32' in got) == ('v6e-32' in pins)
  else:
    assert got == old_usable(s)                  # pinned runs alone: their own types, as before
