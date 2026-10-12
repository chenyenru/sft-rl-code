"""Broker queue and rollout metrics (CPU; the HTTP server and W&B are not started)."""
import importlib
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

WORKER = Path(__file__).resolve().parents[1] / 'worker'


@pytest.fixture()
def broker(tmp_path, monkeypatch):
  (tmp_path / 'claim.json').write_text(json.dumps(dict(run_id='abc12345', claim_token='t', coordinator='127.0.0.1',
                                                       identity=dict(accelerator='v5p-64'))))
  monkeypatch.setenv('GRPO_RUN_DIR', str(tmp_path))
  monkeypatch.syspath_prepend(str(WORKER))
  for name in ('google', 'google.cloud', 'google.cloud.storage'):
    monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or mock.MagicMock())
  for name in ('common', 'topology', 'checkpoint_policy', 'broker'):
    sys.modules.pop(name, None)
  return importlib.import_module('broker')


def group(cursor, rewards):
  return dict(cursor=cursor, prompt=[1] * 10, completions=[
      dict(tokens=[5] * (3 + i), reward=r, correct=r >= 1.0, finish_reason='length' if i == 0 else 'stop',
           match_format_exactly=0.1 if r in (0.1, 1.1) else 0.0, match_format_approximately=0.0,
           check_numbers=1.0 if r >= 1.0 else 0.0) for i, r in enumerate(rewards)])


def test_queue_hands_out_the_32_step_cursors_in_order_and_keeps_every_group(broker):
  q = broker.BatchQueue(64)
  tasks = [q.task() for _ in range(33)]
  assert [t['cursor'] for t in tasks[:32]] == list(range(64, 96)) and tasks[32] == {'wait': True}
  for c in reversed(range(64, 96)):  # arrival order does not matter
    q.result(c, group(c, [1.1] * 8))  # all-correct groups are kept (no filtering, as in the Gemma run)
  assert q.task() == {'done': True} and [g['cursor'] for g in q.accepted] == list(range(64, 96)) and q.next_cursor == 96
  with pytest.raises(ValueError):
    q.result(96, group(96, [0.0] * 8))
  with pytest.raises(ValueError):
    broker.BatchQueue(0).result(0, group(0, [0.0] * 8))  # not yet assigned


def test_queue_rejects_wrong_group_size(broker):
  q = broker.BatchQueue(0)
  q.task()
  with pytest.raises(ValueError):
    q.result(0, group(0, [0.0] * 7))


def test_rollout_metrics(broker):
  groups = [group(0, [1.1, 0.1, 0.0, 1.0, 1.1, 0.1, 0.0, 1.0]), group(1, [0.0] * 8)]
  m = broker.rollout_metrics(groups)
  assert m['rewards/accuracy'] == pytest.approx(4 / 16) and m['rewards/mean'] == pytest.approx(4.4 / 16)
  assert m['completions/max_length'] == 10 and m['completions/min_length'] == 3
  assert m['completions/truncated_fraction'] == pytest.approx(2 / 16) and m['prompts/mean_length'] == 10
  assert m['rewards/match_format_exactly'] == pytest.approx(0.4 / 16)
