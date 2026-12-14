"""entry.install_overlong_filter (OVERLONG_FILTER_RUNS) against tunix's own GrpoLearner._build_train_example (CPU).

Needs tunix (the RL bundle's tunix tree) importable, as for test_rl_speedups.py; skipped otherwise.
"""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_rl_speedups  # noqa: F401,E402  pylint: disable=unused-import,wrong-import-position  (stubs metrax/perfetto)
import entry  # pylint: disable=wrong-import-position

try:
  from tunix.rl.grpo import dapo_learner, grpo_learner  # pylint: disable=wrong-import-position
  import jax.numpy as jnp  # pylint: disable=wrong-import-position
except ImportError:
  dapo_learner = grpo_learner = jnp = None
pytestmark = pytest.mark.skipif(grpo_learner is None, reason='tunix not importable')

CAP, EOS, PAD = 8, 1, 0


def test_runs():
  assert entry.OVERLONG_FILTER_RUNS == ('olmicro27b-rlzero-b20k-of-e5-16k-20261213',
                                        'olmicro27b-rl-sftinit-b20k-e5-16k-20261212',
                                        'olmicro27b-rl-sftinit-b20k-lr1e-4-c1-16k-20261213',
                                        'olmicro27b-rl-sftinit-full-lr4e-5-ep2-c1-16k-20261213',
                                        'olmicro27b-rl-sftinit-b20k-r025-c1-16k-20261213',
                                        'olmicro27b-rl-sftinit-b20k-r050-c1-16k-20261213',
                                        'olmicro27b-rl-sftinit-b20k-r075-c1-16k-20261213',
                                        'olmicro27b-rl-sftinit-b20k-r100-c1-16k-20261213')
  assert entry.OVERLONG_FILTER_RUNS[0] in entry.SPEEDUP_RUNS
  # science runs never get it
  assert not [r for r in entry.OVERLONG_FILTER_RUNS if 'science' in r]


class _Engine:
  def __init__(self):
    self.cluster_config = types.SimpleNamespace(rollout_config=types.SimpleNamespace(max_tokens_to_generate=CAP))
    self.rollout = types.SimpleNamespace(eos_id=lambda: EOS, pad_id=lambda: PAD)
    self.metrics = []

  def buffer_metrics(self, metrics, mode=None):  # pylint: disable=unused-argument
    self.metrics.append(metrics)


def _fake_original(self, training_input, rollout_output, mode=None, rewards=None, compute_trainer_logps=False):  # pylint: disable=unused-argument
  """The part of tunix's _build_train_example the filter depends on: completion_mask = padded tokens != pad."""
  padded = np.array([list(t) + [PAD] * (CAP - len(t)) for t in rollout_output.tokens])
  return grpo_learner.TrainExample(
      prompt_ids=jnp.zeros((len(padded), 2), jnp.int32), prompt_mask=jnp.ones((len(padded), 2), bool),
      completion_ids=jnp.asarray(padded), completion_mask=jnp.asarray(padded != PAD),
      advantages=jnp.asarray(rewards if rewards is not None else np.zeros(len(padded))),
      ref_per_token_logps=None, old_per_token_logps=None)


@pytest.fixture(name='installed')
def fixture_installed(monkeypatch):
  saved = grpo_learner.GrpoLearner._build_train_example  # pylint: disable=protected-access
  entry.install_overlong_filter()   # checks the real tunix source and signature
  wrapped = grpo_learner.GrpoLearner._build_train_example  # pylint: disable=protected-access
  assert wrapped is not saved
  # rebind the wrapper's 'original' to the fake so the test needs no rollout engine
  cell = [c for c in wrapped.__closure__ if c.cell_contents is saved]
  assert len(cell) == 1
  cell[0].cell_contents = _fake_original
  yield wrapped
  grpo_learner.GrpoLearner._build_train_example = saved  # pylint: disable=protected-access


def _call(wrapped, tokens, mode):
  learner = types.SimpleNamespace(rl_engine=_Engine())
  out = types.SimpleNamespace(tokens=[np.asarray(t) for t in tokens])
  ex = wrapped(learner, {'prompts': ['p'] * len(tokens)}, out, mode, rewards=np.arange(len(tokens), dtype=np.float32))
  return ex, learner.rl_engine.metrics


def test_masks_only_truncated(installed):
  train = dapo_learner.rl_engine_lib.Mode.TRAIN
  tokens = [[5, 6, EOS],                       # finished
            [5] * CAP,                         # truncated: at the cap without EOS
            [5] * (CAP - 1) + [EOS],           # finished exactly at the cap
            [5, 6, 7]]                         # short without EOS (not at the cap): kept
  ex, metrics = _call(installed, tokens, train)
  mask = np.asarray(ex.completion_mask)
  assert mask[1].sum() == 0
  assert mask[0].sum() == 3 and mask[2].sum() == CAP and mask[3].sum() == 3
  np.testing.assert_array_equal(np.asarray(ex.advantages), [0, 1, 2, 3])   # rewards/advantages untouched
  assert metrics[-1]['dapo/frac_overlong_filtered'][0] == 0.25
  assert metrics[-1]['dapo/loss_tokens_kept'][0] == 3 + CAP + 3


def test_no_truncation_returns_same_example(installed):
  train = dapo_learner.rl_engine_lib.Mode.TRAIN
  tokens = [[5, EOS], [6, 7, EOS]]
  learner = types.SimpleNamespace(rl_engine=_Engine())
  out = types.SimpleNamespace(tokens=[np.asarray(t) for t in tokens])
  seen = []
  cell = [c for c in installed.__closure__ if c.cell_contents is _fake_original][0]

  def recording(*a, **k):
    seen.append(_fake_original(*a, **k))
    return seen[-1]
  cell.cell_contents = recording
  try:
    ex = installed(learner, {'prompts': ['p'] * 2}, out, train, rewards=np.zeros(2, np.float32))
  finally:
    cell.cell_contents = _fake_original
  assert ex is seen[0]   # the builder's own example, not a copy
  assert np.asarray(ex.completion_mask).sum() == 5


def test_eval_mode_untouched(installed):
  ev = dapo_learner.rl_engine_lib.Mode.EVAL
  ex, metrics = _call(installed, [[5] * CAP, [5, EOS]], ev)
  assert np.asarray(ex.completion_mask)[0].sum() == CAP and not metrics


def test_token_mean_loss_ignores_masked_rows(installed):
  """The masked row adds nothing to tunix's token-mean numerator or denominator."""
  from tunix.rl import common  # pylint: disable=import-outside-toplevel
  train = dapo_learner.rl_engine_lib.Mode.TRAIN
  ex, _ = _call(installed, [[5, 6, EOS], [5] * CAP], train)
  per_token = jnp.ones((2, CAP)) * jnp.asarray([[1.0], [100.0]])
  loss = common.aggregate_loss(per_token, ex.completion_mask, 'token-mean')
  assert float(loss.unreduced_sum) == pytest.approx(3.0)   # row 0's 3 tokens x 1.0; row 1's 8 x 100.0 masked
  assert float(loss.denominator) == pytest.approx(3.0)


def test_main_installs_only_for_listed_runs():
  src = open(entry.__file__, encoding='utf-8').read()
  assert "if values.get('RUN_NAME') in OVERLONG_FILTER_RUNS:" in src
  assert src.count('    install_overlong_filter()\n') == 1   # one call, in main()
