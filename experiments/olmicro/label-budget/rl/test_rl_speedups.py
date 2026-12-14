"""entry.py speed-ups (SPEEDUP_RUNS): install_pad_trim against tunix itself (CPU), mismatch_off, the max_num_seqs override.

Needs tunix (the RL bundle's tunix tree) importable, as on the TPU hosts or the controller's AOT env; skipped otherwise.
metrax and perfetto (tunix's metrics and tracing dependencies, unused here) are stubbed when they are missing.
"""
import os
import sys
import types

import numpy as np
import pytest

os.environ.setdefault('JAX_PLATFORMS', 'cpu')


def _stub_missing(names=('metrax', 'perfetto')):
  import importlib  # pylint: disable=import-outside-toplevel

  class _Any(types.ModuleType):
    __path__ = []   # a package, so 'import name.sub' works

    def __getattr__(self, k):
      if k.startswith('__'):
        raise AttributeError(k)
      m = _Any(f'{self.__name__}.{k}')
      setattr(self, k, m)
      sys.modules[m.__name__] = m
      return m

    def __call__(self, *a, **k):
      return self

  class _Finder:   # any submodule of a stubbed package resolves to a stub
    @staticmethod
    def find_spec(fullname, path=None, target=None):  # pylint: disable=unused-argument
      root = fullname.split('.')[0]
      if root in stubbed and fullname not in sys.modules:
        return importlib.util.spec_from_loader(fullname, _Loader())
      return None

  class _Loader:
    @staticmethod
    def create_module(spec):
      return _Any(spec.name)

    @staticmethod
    def exec_module(module):  # pylint: disable=unused-argument
      return None

  import importlib.util  # pylint: disable=import-outside-toplevel,redefined-outer-name
  stubbed = set()
  for name in names:
    try:
      importlib.import_module(name)
    except ImportError:
      stubbed.add(name)
  if stubbed:
    sys.meta_path.insert(0, _Finder())


_stub_missing()
try:
  from tunix.rl import rl_learner  # pylint: disable=wrong-import-position
  from tunix.rl import common  # pylint: disable=wrong-import-position
  import jax.numpy as jnp  # pylint: disable=wrong-import-position
except ImportError:   # tunix-only tests skip; the recipe/entry tests below still run
  rl_learner = common = jnp = None
needs_tunix = pytest.mark.skipif(rl_learner is None, reason='tunix not importable')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import entry  # pylint: disable=wrong-import-position

T, G, PROMPTS = 16384, 8, 32
TRAIN = rl_learner.rl_engine_lib.Mode.TRAIN if rl_learner else None


@pytest.fixture(name='process')
def fixture_process():
  saved = rl_learner.RLLearner._process_accumulated_batches  # pylint: disable=protected-access
  entry.install_pad_trim()
  yield rl_learner.RLLearner._process_accumulated_batches  # pylint: disable=protected-access
  rl_learner.RLLearner._process_accumulated_batches = saved  # pylint: disable=protected-access


def _batch(seed, lengths=None):
  rng = np.random.default_rng(seed)
  n = PROMPTS * G
  if lengths is None:
    lengths = np.where(rng.random(n) < 0.3, T, rng.integers(0, 6000, n))   # 30% truncated at 16,384
  ids = rng.integers(1, 1000, (n, T)).astype(np.int32)
  mask = np.arange(T)[None, :] < lengths[:, None]
  ids[~mask] = 0
  old = rng.normal(size=(n, T)).astype(np.float32)    # nonzero garbage in the pad columns too: it must not count
  return common.TrainExample(prompt_ids=jnp.asarray(rng.integers(1, 1000, (n, 64)), jnp.int32),
                             prompt_mask=jnp.ones((n, 64), bool), completion_ids=jnp.asarray(ids),
                             completion_mask=jnp.asarray(mask), advantages=jnp.asarray(rng.normal(size=n), jnp.float32),
                             ref_per_token_logps=None, old_per_token_logps=jnp.asarray(old),
                             sampler_is_weights=jnp.asarray(rng.random((n, T)), jnp.float32))


class _Learner:
  def __init__(self, batch):
    self.batch = batch

  def _generate_and_compute_advantage(self, merged, mode):  # pylint: disable=unused-argument
    return self.batch


def _token_mean(parts):
  """sum(masked loss sums) / sum(mask counts) over micro-batches, as the gradient accumulator weighs them."""
  num = den = 0.0
  for p in parts:
    per_token = p.old_per_token_logps * p.advantages[:, None] * p.sampler_is_weights + 0.01 * p.completion_ids
    m = common.aggregate_loss(per_token, p.completion_mask, 'token-mean')
    num, den = num + float(m.unreduced_sum), den + float(m.denominator)
  return num / den


def _call(process, batch, mode=TRAIN):
  micro = [{'prompts': np.arange(1)} for _ in range(PROMPTS)]
  return process(_Learner(batch), micro_batches=micro, micro_batch_sizes=[G] * PROMPTS, mode=mode)


def _full_split(batch):
  from tunix.rl import utils as rl_utils  # pylint: disable=import-outside-toplevel
  return [rl_utils.get_batch_slice(batch, slice(i * G, (i + 1) * G)) for i in range(PROMPTS)]


@needs_tunix
def test_same_loss_fewer_columns(process):
  batch = _batch(0)
  parts = _call(process, batch)
  assert len(parts) == PROMPTS and all(p.completion_ids.shape[0] == G for p in parts)
  widths = [p.completion_ids.shape[1] for p in parts]
  assert set(widths) <= {2048, 4096, 8192, 16384} and sum(widths) < PROMPTS * T
  for p in parts:   # every per-token array cut to the same width, and no completion token cut off
    w = p.completion_ids.shape[1]
    assert p.completion_mask.shape[1] == p.old_per_token_logps.shape[1] == p.sampler_is_weights.shape[1] == w
  lengths = np.asarray(batch.completion_mask).sum(1)
  assert sum(int(np.asarray(p.completion_mask).sum()) for p in parts) == int(lengths.sum())
  np.testing.assert_allclose(_token_mean(parts), _token_mean(_full_split(batch)), rtol=1e-5)
  # rows are a permutation of the original rows (same advantages multiset, same prompt rows)
  np.testing.assert_allclose(np.sort(np.concatenate([np.asarray(p.advantages) for p in parts])),
                             np.sort(np.asarray(batch.advantages)))


@needs_tunix
def test_widths_follow_longest_row(process):
  lengths = np.full(PROMPTS * G, 100)
  lengths[5] = 2049     # one row just over 2,048
  lengths[77] = T       # one truncated row
  parts = _call(process, _batch(1, lengths))
  assert int(np.asarray(parts[0].completion_mask).sum(1).max()) == T and int(np.asarray(parts[0].completion_mask).sum(1)[1]) == 2049
  widths = [p.completion_ids.shape[1] for p in parts]
  assert widths[0] == T and set(widths[1:]) == {2048}   # longest first: both long rows share the first micro-batch


def _assert_full_split(parts, batch):
  assert all(p.completion_ids.shape == (G, T) for p in parts)
  for p, f in zip(parts, _full_split(batch)):
    np.testing.assert_array_equal(np.asarray(p.completion_ids), np.asarray(f.completion_ids))


@needs_tunix
def test_eval_mode_keeps_tunix_split(process):
  batch = _batch(2)
  _assert_full_split(_call(process, batch, mode=rl_learner.rl_engine_lib.Mode.EVAL), batch)


def _fake_controllers(monkeypatch, other):
  """Two controllers: this one, and one whose gathered row is other(local)."""
  import jax  # pylint: disable=import-outside-toplevel
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
  calls = []

  def allgather(local):
    calls.append(local.shape)
    return np.stack([local, other(np.array(local))])
  monkeypatch.setattr(jax, 'process_count', lambda: 2)
  monkeypatch.setattr(multihost_utils, 'process_allgather', allgather)
  return calls


@needs_tunix
def test_controllers_agree_trims(process, monkeypatch):
  batch = _batch(3)
  calls = _fake_controllers(monkeypatch, lambda v: v)
  parts = _call(process, batch)
  assert calls == [(PROMPTS * G + 1,)] and sum(p.completion_ids.shape[1] for p in parts) < PROMPTS * T
  np.testing.assert_allclose(_token_mean(parts), _token_mean(_full_split(batch)), rtol=1e-5)


@needs_tunix
def test_controllers_disagree_or_fail_keep_tunix_split(process, monkeypatch):
  batch = _batch(4)

  def longer(v):
    v[7] = v[7] + 1
    return v
  # a different length on one row; a controller that failed
  for other in (longer, lambda v: np.full_like(v, -1)):
    calls = _fake_controllers(monkeypatch, other)
    _assert_full_split(_call(process, batch), batch)
    assert calls == [(PROMPTS * G + 1,)]


@needs_tunix
def test_padded_width_disagreement_stops_every_controller(process, monkeypatch):
  batch = _batch(6)

  def narrower(v):
    v[-1] = v[-1] - 1    # same lengths, another padded width: even the untrimmed split would differ in shape
    return v
  _fake_controllers(monkeypatch, narrower)
  with pytest.raises(RuntimeError):
    _call(process, batch)
  import jax  # pylint: disable=import-outside-toplevel
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel

  def three(local):   # readable widths 16,384 and 16,383 plus a controller that could not read: still raise
    other, failed = np.array(local), np.full_like(local, -1)
    other[-1] -= 1
    return np.stack([local, other, failed])
  monkeypatch.setattr(jax, 'process_count', lambda: 3)
  monkeypatch.setattr(multihost_utils, 'process_allgather', three)
  with pytest.raises(RuntimeError):
    _call(process, batch)


@needs_tunix
def test_unreadable_local_lengths_still_join_the_gather(process, monkeypatch):
  batch = _batch(5)
  calls = _fake_controllers(monkeypatch, lambda v: v)
  micro = [{'prompts': np.arange(1)} for _ in range(PROMPTS)]
  sizes = [G] * (PROMPTS - 1) + [G + 1]    # one row more than the batch holds: this controller cannot read lengths
  parts = process(_Learner(batch), micro_batches=micro, micro_batch_sizes=sizes, mode=TRAIN)
  assert calls == [(PROMPTS * G + 2,)]     # joined with a fixed-shape vector of -1
  assert all(p.completion_ids.shape[1] == T for p in parts)


@needs_tunix
def test_refuses_another_tunix_version(monkeypatch):
  saved = rl_learner.RLLearner._process_accumulated_batches  # pylint: disable=protected-access

  def other(self, micro_batches, micro_batch_sizes, mode):  # pylint: disable=unused-argument
    return []
  monkeypatch.setattr(rl_learner.RLLearner, '_process_accumulated_batches', other)
  with pytest.raises(RuntimeError):
    entry.install_pad_trim()
  assert rl_learner.RLLearner._process_accumulated_batches is other  # pylint: disable=protected-access
  monkeypatch.setattr(rl_learner.RLLearner, '_process_accumulated_batches', saved)


HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = 'olmicro27b-rlzero-science-e5-16k-20261208'


def test_speedup_runs_are_the_us_east5_v6e32_runs():
  assert entry.SPEEDUP_RUNS == ('olmicro27b-rlzero-science-e5-16k-20261208', 'olmicro27b-rlzero-full-e5-16k-20261208',
                                'olmicro27b-rlzero-b20k-e5-16k-20261208', 'olmicro27b-rl-sftinit-b20k-e5-16k-20261212',
                                'olmicro27b-rl-sftinit-science-c1-16k-20261213',
                                'olmicro27b-rl-sftinit-science-full-c1-16k-20261213',
                                'olmicro27b-rl-sftinit-b20k-lr1e-4-c1-16k-20261213',
                                'olmicro27b-rl-sftinit-science-full-ep2-c1-16k-20261213',
                                'olmicro27b-rlzero-science-full-c1-16k-20261206',
                                'olmicro27b-rlzero-b20k-of-e5-16k-20261213',
                                'olmicro27b-rl-sftinit-full-lr4e-5-ep2-c1-16k-20261213',
                                'olmicro27b-rl-sftinit-b20k-r025-c1-16k-20261213',
                                'olmicro27b-rl-sftinit-b20k-r050-c1-16k-20261213',
                                'olmicro27b-rl-sftinit-b20k-r075-c1-16k-20261213',
                                'olmicro27b-rl-sftinit-b20k-r100-c1-16k-20261213')
  assert entry.GDN_PLACEMENT_RUNS == entry.SPEEDUP_RUNS   # every speed-up run also keeps its GDN states placed
  assert entry.SPEEDUP_MAX_NUM_SEQS == {'v6e-32': 96, 'v5p-64': 96, 'v5p-32': 192}
  assert entry.SPEEDUP_HBM == {}


def _main_block(start, lines):
  src = open(os.path.join(HERE, 'entry.py')).read()
  i = src.index(start)
  return '\n'.join(line[2:] for line in src[i:].split('\n')[:lines])   # dedented


def test_max_num_seqs_override_only_for_speedup_runs():
  import importlib.util  # pylint: disable=import-outside-toplevel
  spec = importlib.util.spec_from_file_location('_olmicro_rl_layouts_speedup_test', os.path.join(HERE, 'layouts.py'))
  layouts = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(layouts)
  block = _main_block('  layout = layouts.LAYOUTS[acc]\n', 9)
  saved = {a: dict(layouts.LAYOUTS[a]) for a in ('v6e-32', 'v6e-8', 'v5p-16', 'v5p-64', 'v5p-32')}
  try:
    for acc, run, want in (('v6e-32', 'olmicro27b-rlzero-science-c1-x', saved['v6e-32']['max_num_seqs']),
                           ('v6e-8', LIVE, saved['v6e-8']['max_num_seqs']),
                           ('v6e-8', 'olmicro27b-rlzero-b20k-euw4-v6e8-16k-20261211', saved['v6e-8']['max_num_seqs']),
                           ('v6e-32', 'olmicro27b-rlzero-full-e5-16k-20261208', 96), ('v6e-32', LIVE, 96),
                           ('v6e-32', 'olmicro27b-rlzero-profile-e5-20261211', 96),   # a decode profile: the same settings
                           ('v6e-8', 'olmicro27b-rlzero-profile-euw4-20261211', saved['v6e-8']['max_num_seqs']),
                           ('v5p-16', LIVE, saved['v5p-16']['max_num_seqs']),   # 384 tested, no gain: reverted
                           ('v5p-16', 'olmicro27b-rlzero-science-c1-x', saved['v5p-16']['max_num_seqs']),
                           ('v5p-64', 'olmicro27b-rlzero-full-e5-16k-20261208', 96),   # 'apply it to v5p-64 and v5p-32 too'
                           ('v5p-32', 'olmicro27b-rlzero-b20k-e5-16k-20261208', 192),
                           ('v5p-64', 'olmicro27b-rlzero-full-c1-16k-20261206', saved['v5p-64']['max_num_seqs']),
                           ('v5p-32', 'olmicro27b-rlzero-science-c1-x', saved['v5p-32']['max_num_seqs'])):
      g = {'layouts': layouts, 'acc': acc, 'values': {'RUN_NAME': run}, 'SPEEDUP_RUNS': entry.SPEEDUP_RUNS,
           'SPEEDUP_MAX_NUM_SEQS': entry.SPEEDUP_MAX_NUM_SEQS, 'SPEEDUP_HBM': entry.SPEEDUP_HBM,
           'is_profile_run': entry.is_profile_run}
      exec(block, g)  # pylint: disable=exec-used
      assert f'max_num_seqs={want}' in layouts.command_args(acc)
      hbm = saved[acc].get('hbm')
      assert ([a for a in layouts.command_args(acc) if a.startswith('hbm_utilization_vllm=')] ==
              ([f'hbm_utilization_vllm={hbm}'] if hbm is not None else []))
      assert g['speedup'] == (run in entry.SPEEDUP_RUNS or '-profile-' in run)
      layouts.LAYOUTS[acc].clear(); layouts.LAYOUTS[acc].update(saved[acc])
  finally:
    for a, d in saved.items():
      layouts.LAYOUTS[a].clear(); layouts.LAYOUTS[a].update(d)


def test_mismatch_off_only_for_speedup_runs(tmp_path):
  block = _main_block("  if speedup:   # no sampler-mismatch pass\n", 3)
  import science_recipe  # pylint: disable=import-outside-toplevel
  for recipe in (open(os.path.join(HERE, 'recipe.yml')).read(), science_recipe.derive(open(os.path.join(HERE, 'recipe.yml')).read())):
    for speedup, want in ((True, 'false'), (False, 'true')):
      resolved = tmp_path / 'r.yml'
      resolved.write_text(recipe)
      exec(block, {'speedup': speedup, 'resolved': resolved, 'mismatch_off': entry.mismatch_off})  # pylint: disable=exec-used
      got = resolved.read_text()
      assert [l for l in got.split('\n') if l.strip().startswith('measure_sampler_mismatch:')] == [f'  measure_sampler_mismatch: {want}']
      assert got.replace('measure_sampler_mismatch: false', 'measure_sampler_mismatch: true') == recipe   # nothing else


def test_mismatch_off_refuses_outside_the_rl_block():
  recipe = open(os.path.join(HERE, 'recipe.yml')).read()
  gone = recipe.replace('  measure_sampler_mismatch: true\n', '')
  elsewhere = gone.replace('vllm_hf_overrides:\n', 'vllm_hf_overrides:\n  measure_sampler_mismatch: true\n')
  deeper = gone.replace('\nrl:\n', '\nrl:\n  x:\n    measure_sampler_mismatch: true\n')
  twice = recipe.replace('\nrl:\n', '\nrl:\n  measure_sampler_mismatch: true\n')
  dup_comment = recipe.replace('\nrl:\n', '\nrl:\n  measure_sampler_mismatch: true # duplicate\n')
  dup_block = recipe + '\nrl: # duplicate\n  measure_sampler_mismatch: true\n'
  for text in (gone, elsewhere, deeper, twice, dup_comment, dup_block):
    with pytest.raises(RuntimeError):
      entry.mismatch_off(text)


def test_padtrim_call_only_for_speedup_runs():
  src = open(os.path.join(HERE, 'entry.py')).read()
  assert src.count('install_pad_trim()') == 1
  assert '  if speedup:   # update on fewer padding columns\n    install_pad_trim()\n' in src
  assert src.index('def install_pad_trim(') < src.index('def main():') < src.index('    install_pad_trim()')
