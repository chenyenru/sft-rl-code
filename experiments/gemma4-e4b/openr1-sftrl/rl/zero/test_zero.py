"""Local checks for the E4B RL-Zero launcher (no TPU). Run here:
  uv run --no-project --with pytest --with pyyaml --with pyarrow python -I -m pytest -q test_zero.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layouts  # noqa: E402  pylint: disable=wrong-import-position

spec = importlib.util.spec_from_file_location('e4b_entry', HERE / 'entry.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)

VALUES = dict(TOKENIZER='/t', BASE_CKPT='gs://rebecca_east5/afterpretraining/gemma4-e4b/base-maxtext-11b8250e/0/items',
              PROMPTS='/p', DATA='/d/train.parquet', RLDIR='/r', NUM_BATCHES='2', MAX_TARGET='17408',
              OUTPUT='gs://rebecca_east5/gemma4-e4b-openr1-sftrl/rl-zero', RUN_NAME='x', BUCKET='rebecca_east5',
              JAX_CACHE='gs://rebecca_east5/gemma4-e4b-openr1-sftrl/rl-zero/jax-cache/v5p-32')


def resolved(acc):
  """The recipe as MaxText would see it: filled yaml, then the layout's key=value overrides (flat or rl.*)."""
  cfg = yaml.safe_load(entry.fill((HERE / 'recipe.yml').read_text(), VALUES))
  for arg in layouts.command_args(acc):
    k, v = arg.split('=', 1)
    cfg[k] = {'true': True, 'false': False}.get(v, int(v) if v.isdigit() else float(v) if v.replace('.', '', 1).isdigit()
                                                   else v)
  cfg['pure_nnx_decoder'] = True   # rl.yml default in the fork (checked on the TPU)
  return cfg


@pytest.mark.parametrize('acc', sorted(layouts.LAYOUTS))
def test_recipe_and_layout_pass_the_entry_check(acc):
  entry.check(resolved(acc), layouts.LAYOUTS[acc], VALUES)


@pytest.mark.parametrize('acc', sorted(layouts.LAYOUTS))
def test_layout_shapes(acc):
  l = layouts.LAYOUTS[acc]
  assert l['devices'] == 4 * l['hosts']                                    # v5p, v6e-32: 4 chips per worker
  assert l['fsdp'] * l['tp'] == l['devices']
  assert l['rollout_dp'] * l['rollout_tp'] * l['rollout_ep'] == l['devices']
  assert 8 % l['rollout_tp'] == 0 and (l['rollout_tp'] % 2 == 0 or 2 % l['rollout_tp'] == 0)  # 8 query, 2 KV heads
  assert 8 % l['tp'] == 0 and 2 % l['tp'] == 0                             # trainer TP over the same heads
  assert (l['micro'] * 8) % l['fsdp'] == 0 and 32 % l['micro'] == 0         # completions over FSDP; prompts per step
  ranks = l['rollout_ep'] * (l['rollout_tp'] // 2)                         # attn_dp_expert x attn_dp (TP / KV heads)
  assert l['max_num_seqs'] * ranks == (32 + 16) * 8                        # one dynamic-sampling round's sequences


def test_check_rejects_a_wrong_bucket_and_lr():
  cfg = resolved('v5p-32')
  cfg['learning_rate'] = 3e-6
  cfg['base_output_directory'] = VALUES['OUTPUT'] + '-other'   # same bucket, wrong prefix
  with pytest.raises(ValueError, match='learning_rate.*base_output_directory|base_output_directory.*learning_rate'):
    entry.check(cfg, layouts.LAYOUTS['v5p-32'], VALUES)


def test_check_requires_the_regional_compile_cache():
  cfg = resolved('v5p-32')
  assert cfg['jax_cache_dir'] == VALUES['JAX_CACHE']
  for wrong in ('~/jax_cache', 'gs://rebecca_europe_west4/gemma4-e4b-openr1-sftrl/rl-zero/jax-cache/v5p-32'):
    cfg['jax_cache_dir'] = wrong
    with pytest.raises(ValueError, match='jax_cache_dir'):
      entry.check(cfg, layouts.LAYOUTS['v5p-32'], VALUES)
  other_bucket = dict(VALUES, JAX_CACHE='gs://rebecca_central1/c')   # a value outside the run's bucket fails even if it matches
  cfg['jax_cache_dir'] = other_bucket['JAX_CACHE']
  with pytest.raises(ValueError, match='jax_cache_dir'):
    entry.check(cfg, layouts.LAYOUTS['v5p-32'], other_bucket)


def test_cache_off_needs_no_directory():
  off = dict(VALUES, JAX_CACHE='')
  cfg = yaml.safe_load(entry.fill((HERE / 'recipe.yml').read_text(), off))
  assert cfg['jax_cache_dir'] == ''
  full = resolved('v5p-32')
  full['jax_cache_dir'] = ''
  entry.check(full, layouts.LAYOUTS['v5p-32'], off)
  full['jax_cache_dir'] = '~/jax_cache'   # MaxText's default would bring back a per-host cache
  with pytest.raises(ValueError, match='jax_cache_dir'):
    entry.check(full, layouts.LAYOUTS['v5p-32'], off)


def test_fill_refuses_unfilled_values():
  with pytest.raises(KeyError):
    entry.fill('a: ${NOPE}', VALUES)


def test_pool_fits_the_prefill_and_matches_its_record():
  t = pq.read_table(HERE / 'pool.parquet').to_pylist()
  rec = json.loads((HERE / 'pool.json').read_text())
  assert len(t) == rec['rows'] and max(r['sft_prompt_tokens'] for r in t) <= 1024
  assert len({r['problem_id'] for r in t}) == len(t)
  assert all(r['answer'].lstrip('-').isdigit() for r in t)


def test_v6e32_sets_split_axes_and_check_requires_it():
  cfg = resolved('v6e-32')
  assert cfg['allow_split_physical_axes'] is True and cfg['hbm_utilization_vllm'] == 0.5
  assert resolved('v5p-32')['hbm_utilization_vllm'] == 0.4
  del cfg['allow_split_physical_axes']
  with pytest.raises(ValueError, match='allow_split_physical_axes'):
    entry.check(cfg, layouts.LAYOUTS['v6e-32'], VALUES)


def test_config_dumps_carry_no_credentials():
  """resolved-trainer.json / resolved-sampler.json: MaxText fills hf_access_token from HF_TOKEN on the worker."""
  dumped = entry.redacted({'hf_access_token': 'hf_secret', 'tokenizer_path': '/t', 'max_num_batched_tokens': 2048,
                           'wandb_api_key': 'k', 'nested': dict(some_token='x', learning_rate=1e-6), 'empty_token': '',
                           'listed': [dict(api_key='k2', name='n'), 3],
                           # special-token settings are not secrets; other spellings of a secret are
                           'reasoning_start_token': '<think>', 'solution_end_token': '</answer>', 'eos_token': '<eos>',
                           'Authorization': 'Bearer abc', 'password': 'p', 'token': 't',
                           # integer keys (a nested override such as a logit bias) must not raise on the worker
                           'overrides': {7: 'seven', 8: dict(client_secret='s')},
                           # a Hugging Face token under a key that says nothing
                           'extra_headers': ['x-auth: hf_' + 'A' * 34], 'note': 'hf_short'})
  assert dumped == {'hf_access_token': '<redacted>', 'tokenizer_path': '/t', 'max_num_batched_tokens': 2048,
                    'wandb_api_key': '<redacted>', 'nested': dict(some_token='<redacted>', learning_rate=1e-6),
                    'empty_token': '', 'listed': [dict(api_key='<redacted>', name='n'), 3],
                    'reasoning_start_token': '<think>', 'solution_end_token': '</answer>', 'eos_token': '<eos>',
                    'Authorization': '<redacted>', 'password': '<redacted>', 'token': '<redacted>',
                    'overrides': {7: 'seven', 8: dict(client_secret='<redacted>')},
                    'extra_headers': ['<redacted>'], 'note': 'hf_short'}
  more = entry.redacted({'x-api-key': 'k', 'backend_token': 'b', 'padding_token': '<pad>', 'image_token_id': 5,
                         'hf_' + 'B' * 30: 'v', 'secret_arr': Truthless(), 'plain_arr': Truthless()})
  assert more['x-api-key'] == more['backend_token'] == more['secret_arr'] == '<redacted>'
  assert more['padding_token'] == '<pad>' and more['image_token_id'] == 5 and isinstance(more['plain_arr'], Truthless)
  assert '<redacted key 4>' in more and not any(str(k).startswith('hf_') for k in more)
  # whole-key matches only: a secret whose name merely contains a special-token name is still hidden
  assert entry.redacted({'stop_token_secret': 's', 'service_image_token': 't'}) == {
      'stop_token_secret': '<redacted>', 'service_image_token': '<redacted>'}
  clash = entry.redacted({'<redacted key 1>': 'kept', 'hf_' + 'C' * 30: 'v'})
  assert clash['<redacted key 1>'] == 'kept' and len(clash) == 2
  body = (HERE / 'entry.py').read_text()
  assert "json.dumps(redacted(config)" in body and "json.dumps(redacted(sampler.model_dump())" in body
  assert 'json.dumps(config,' not in body and 'json.dumps(sampler.model_dump(),' not in body

class Truthless:
  """An array-like override value: testing it for truth raises, as a numpy array of more than one element does."""
  def __bool__(self):
    raise ValueError('truth value of an array is ambiguous')
