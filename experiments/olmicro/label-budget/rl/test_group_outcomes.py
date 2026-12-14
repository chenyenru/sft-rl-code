"""entry.group_outcomes / install_group_outcomes: per-step all-correct and all-wrong group counts (logging only).

The wrap is tested against a stand-in tunix dapo_learner module whose _score_round has tunix's signature and return line
(tunix itself is not importable here; test_overlong_filter.py covers the real tree where it is).
  python3 -I -m pytest -q test_group_outcomes.py
"""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_rl_speedups  # noqa: F401,E402  pylint: disable=unused-import,wrong-import-position  (stubs metrax/perfetto)
import entry  # pylint: disable=wrong-import-position


def test_counts_use_the_correct_threshold_of_the_reward():
  # rewards are 0.8 x correct + 0.2 x format: 1.0 and 0.8 are correct, 0.2 and 0.0 are not
  base = [1.0, 0.8, 1.0, 0.8,    0.2, 0.0, 0.2, 0.2,    1.0, 0.2, 0.0, 0.8,    0.8, 0.8, 0.8, 0.8]
  assert entry.group_outcomes(base, 4) == (2, 1)
  assert entry.group_outcomes(np.float32([0.79999994] * 4), 4) == (1, 0)   # float32 0.8 still counts
  assert entry.group_outcomes([0.2] * 8, 8) == (0, 1)                       # all formatted, none correct: all wrong
  with pytest.raises(ValueError):
    entry.group_outcomes([1.0] * 6, 4)


class _Mode:
  TRAIN, EVAL = 'train', 'eval'


class _Learner:
  def _score_round(self, training_input, rollout_output, mode):
    agreed = (np.float32(rollout_output['base']), np.float32(rollout_output['len']))
    return agreed[0], agreed[1].astype(np.int64)


@pytest.fixture
def fake_tunix(monkeypatch):
  dl = types.ModuleType('tunix.rl.grpo.dapo_learner')
  dl.DAPOLearner = _Learner
  dl.rl_engine_lib = types.SimpleNamespace(Mode=_Mode)
  for name, mod in (('tunix', types.ModuleType('tunix')), ('tunix.rl', types.ModuleType('tunix.rl')),
                    ('tunix.rl.grpo', types.ModuleType('tunix.rl.grpo')), ('tunix.rl.grpo.dapo_learner', dl)):
    monkeypatch.setitem(sys.modules, name, mod)
  monkeypatch.setattr(sys.modules['tunix.rl.grpo'], 'dapo_learner', dl, raising=False)
  monkeypatch.setattr(_Learner, '_score_round', _Learner._score_round)   # restored after the test
  return dl


def learner(logged):
  lr = _Learner()
  lr.algo_config = types.SimpleNamespace(num_generations=2)
  lr.rl_engine = types.SimpleNamespace(buffer_metrics=lambda m, mode: logged.append((m, mode)))
  return lr


def test_the_wrap_logs_counts_and_returns_rewards_unchanged(fake_tunix):
  entry.install_group_outcomes()
  logged = []
  out = {'base': [1.0, 1.0, 0.0, 0.2, 1.0, 0.2], 'len': [5, 6, 7, 8, 9, 10]}
  base, lengths = learner(logged)._score_round({}, out, _Mode.TRAIN)
  np.testing.assert_array_equal(base, np.float32(out['base']))
  np.testing.assert_array_equal(lengths, out['len'])
  (metrics, mode), = logged
  assert mode == _Mode.TRAIN
  assert metrics['dapo/groups_all_correct'] == (1, np.sum) and metrics['dapo/groups_all_wrong'] == (1, np.sum)


def test_eval_rounds_are_not_counted_and_a_logging_error_never_stops_training(fake_tunix):
  entry.install_group_outcomes()
  logged = []
  lr = learner(logged)
  lr._score_round({}, {'base': [1.0, 1.0], 'len': [1, 2]}, _Mode.EVAL)   # pylint: disable=protected-access
  assert logged == []
  lr.algo_config.num_generations = 4   # 2 rewards are not a group of 4: logged as an error, rewards still returned
  base, _ = lr._score_round({}, {'base': [1.0, 1.0], 'len': [1, 2]}, _Mode.TRAIN)   # pylint: disable=protected-access
  assert list(base) == [1.0, 1.0] and logged == []


def test_a_different_tunix_score_round_is_left_alone_and_the_run_goes_on(fake_tunix):
  def other(self, training_input, rollout_output, mode):
    return rollout_output, None
  fake_tunix.DAPOLearner._score_round = other
  assert entry.install_group_outcomes() is False and fake_tunix.DAPOLearner._score_round is other


def test_the_install_reports_success(fake_tunix):
  assert entry.install_group_outcomes() is True


def test_any_install_error_fails_open(fake_tunix, monkeypatch):
  import inspect  # pylint: disable=import-outside-toplevel
  monkeypatch.setattr(inspect, 'getsource', lambda f: (_ for _ in ()).throw(OSError('no source')))
  assert entry.install_group_outcomes() is False
