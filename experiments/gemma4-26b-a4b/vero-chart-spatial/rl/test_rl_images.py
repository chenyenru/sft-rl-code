"""Local checks for the Vero RL launcher with images (no TPU, no vLLM).

Needs the MaxText and Tunix fork worktrees with the RL image changes and a CPU JAX environment:

    MAXTEXT=~/repo/maxtext-rl-images TUNIX=~/repo/tunix-rl-images JAX_PLATFORMS=cpu \\
      python -m pytest -q test_rl_images.py        (jax 0.11.0, flax 0.12.8, transformers 5.15.1, math-verify 0.9.0)

What is checked here, and what is not:
  - the sampler's prompt ids, built as tunix's vLLM sampler builds them from the real Gemma 4 26B tokenizer, equal
    MaxText's SFT expansion of the same prompt token for token (the vLLM engine itself needs a TPU host);
  - the recipe, resolved by MaxText's own config code with the layout's overrides, passes entry.check, including
    equality with the validated 26B settings;
  - process_data, the Vero reward and the layout arithmetic.
"""
import hashlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
MAXTEXT = Path(os.environ.get('MAXTEXT', Path.home() / 'repo/maxtext-rl-images'))
TUNIX = Path(os.environ.get('TUNIX', Path.home() / 'repo/tunix-rl-images'))
ASSETS = Path(os.environ.get('GEMMA4_26B_ASSETS',
                             Path.home() / 'jobman-controller/experiments/gemma4-26b-gsm8k-20260911/model-assets'))
VERO_CODE = Path(os.environ.get('VERO_REWARD_DIR',
                                Path.home() / 'jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/code'))
GUARDS = REPO / 'experiments/gemma4-26b-a4b/deepscaler-dapo/runtime'
for p in (HERE, REPO / 'data/prompts', MAXTEXT / 'src', TUNIX, VERO_CODE):
  sys.path.insert(0, str(p))
os.environ.setdefault('VERO_REWARD_DIR', str(VERO_CODE))

import layouts  # noqa: E402  pylint: disable=wrong-import-position
import process_data  # noqa: E402  pylint: disable=wrong-import-position
import shared_format  # noqa: E402  pylint: disable=wrong-import-position
import vero_grading  # noqa: E402  pylint: disable=wrong-import-position


def load(name):
  spec = importlib.util.spec_from_file_location(f'vero_rl_{name}', HERE / f'{name}.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


entry = load('entry')
BUCKET = 'rebecca_east5'
BASE = f'gs://{BUCKET}/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-vision/0/items'   # stage 0 names the real one


def values(domain):
  prefix = f'gs://{BUCKET}/gemma4-26b-vero-chart-spatial/rl-zero-{domain}'
  return dict(TOKENIZER='/t', BASE_CKPT=BASE, PROMPTS='/p', DATA='/d/rl-*.parquet', RLDIR='/r', NUM_BATCHES='2',
              MAX_PROMPT=str(layouts.PROMPT_TOKENS[domain]), MAX_TARGET=str(layouts.max_target(domain)), OUTPUT=prefix,
              RUN_NAME='x', BUCKET=BUCKET, JAX_CACHE=f'{prefix}/jax-cache/v1/v5p-32')


# ---------------------------------------------------------------- layout

def test_layout_shapes():
  l = layouts.LAYOUTS['v5p-32']
  assert l['devices'] == 4 * l['hosts'] == l['fsdp'] * l['tp'] == l['rollout_tp'] * l['rollout_ep']
  assert (l['micro'] * layouts.GENERATIONS) % l['fsdp'] == 0 and layouts.PROMPTS_PER_UPDATE % l['micro'] == 0
  assert layouts.grad_accumulation(l) == 32
  # max_num_seqs is per attention rank: the two ranks together hold one round
  assert l['max_num_seqs'] * l['attention_ranks'] == (
      layouts.PROMPTS_PER_UPDATE + layouts.EXTRA_PROMPTS) * layouts.GENERATIONS == 384
  assert l['offload'] is True   # the first 26B update does not fit beside a resident vLLM


def test_lengths_are_the_sft_prompt_caps_plus_the_response_cap():
  # ../DESIGN.md "Lengths": chart 1,280 and spatial 3,072 prompt tokens (image included), 16,384 response tokens
  assert layouts.PROMPT_TOKENS == {'chart': 1280, 'spatial': 3072} and layouts.RESPONSE_TOKENS == 16384
  assert layouts.max_target('chart') == 17664 and layouts.max_target('spatial') == 19456
  for domain in ('chart', 'spatial'):
    assert layouts.max_target(domain) % 256 == 0   # attention tiles of 256 must divide the context (October check)


def test_kv_page_size_follows_the_runtime_rule():
  """tpu-inference: 16 tokens for a context over 8,192, raised until a request's page table fits 2**19 / seqs / 4."""
  assert layouts.kv_page_tokens(9216, 256) == 32      # October's layout, where 32-token pages were observed
  assert layouts.kv_page_tokens(17664, 192) == 32 and layouts.kv_page_tokens(19456, 192) == 32
  assert layouts.kv_page_tokens(17664, 384) == 64     # why max_num_seqs is per rank here, not the whole round
  assert layouts.kv_page_tokens(4096, 16) == 16


def test_kv_blocks_hold_a_quarter_of_a_round_at_full_length():
  per_rank = layouts.LAYOUTS['v5p-32']['max_num_seqs']
  for domain in ('chart', 'spatial'):
    m = layouts.max_target(domain)
    page = layouts.kv_page_tokens(m, per_rank)
    blocks = layouts.kv_blocks(m)
    need = layouts.FULL_LENGTH_SEQUENCES * (m + layouts.KV_BUFFER)
    assert (blocks - 1) * page < need <= blocks * page
  assert 4 * layouts.FULL_LENGTH_SEQUENCES == 384     # the October quarter rule, for one round
  assert layouts.kv_blocks(17664) == 53760 and layouts.kv_blocks(19456) == 59136


def test_current_reads_the_layout_from_the_environment(monkeypatch):
  monkeypatch.setenv('VERO_RL_LAYOUT', 'v5p-32')
  assert layouts.current()['accelerator'] == 'v5p-32'
  monkeypatch.setenv('VERO_RL_LAYOUT', 'v6e-32')
  with pytest.raises(RuntimeError, match='Unsupported placement'):
    layouts.current()


# ---------------------------------------------------------------- recipe and entry.check

def plain(domain):
  """The recipe as yaml plus the layout overrides, without MaxText (flat keys only)."""
  v = values(domain)
  cfg = yaml.safe_load(entry.fill((HERE / 'recipe.yml').read_text(), v))
  for arg in layouts.command_args('v5p-32', int(v['MAX_TARGET'])):
    k, val = arg.split('=', 1)
    cfg[k] = {'true': True, 'false': False}.get(val, int(val) if val.isdigit() else
                                                    float(val) if val.replace('.', '', 1).isdigit() else val)
  # rl.yml / base.yml defaults the check reads (the MaxText-resolved test below has the real ones)
  cfg.update(pure_nnx_decoder=True, image_placeholder='<|image|>', train_fraction=1.0, num_epoch=1)
  return cfg, v


@pytest.mark.parametrize('domain', ['chart', 'spatial'])
def test_recipe_and_layout_pass_the_entry_check(domain):
  cfg, v = plain(domain)
  entry.check(cfg, layouts.LAYOUTS['v5p-32'], v)


@pytest.mark.parametrize('domain', ['chart', 'spatial'])
def test_resolved_by_maxtext_the_recipe_equals_the_validated_26b_settings(domain, tmp_path):
  """MaxText's own config resolution on CPU: every validated model, attention, kernel, precision and sharding
  setting, plus the image settings, as the TPU entry checks them."""
  pyconfig = pytest.importorskip('maxtext.configs.pyconfig')
  from maxtext.configs import types  # pylint: disable=import-outside-toplevel
  v = values(domain)
  recipe = tmp_path / 'recipe.resolved.yml'
  recipe.write_text(entry.fill((HERE / 'recipe.yml').read_text(), v))
  config = pyconfig.initialize(['', str(recipe)] + layouts.command_args('v5p-32', int(v['MAX_TARGET'])),
                               config_class=types.RLConfig)
  resolved = json.loads(json.dumps(dict(config.get_keys()), default=str))
  reference = json.loads((GUARDS / entry.VALIDATED).read_text())
  entry.check(resolved, layouts.LAYOUTS['v5p-32'], v, reference)
  assert 'gemma4' in str(resolved['vision_encoder_block']).lower() and resolved['use_multimodal'] is True


def test_check_rejects_what_would_break_the_image_path():
  layout = layouts.LAYOUTS['v5p-32']
  for key, wrong, match in [('attention', 'dot_product', 'attention'), ('use_multimodal', False, 'use_multimodal'),
                            ('freeze_vision_encoder_params', True, 'freeze_vision_encoder_params'),   # it trains
                            ('enable_prefix_caching', True, 'enable_prefix_caching'),
                            ('rl_offload_to_cpu', False, 'rl_offload_to_cpu'), ('learning_rate', 3e-6, 'learning_rate'),
                            ('warmup_steps_fraction', 0.025, 'warmup_steps_fraction'),
                            ('reward_functions', '', 'reward_functions'),   # MaxText's built-in rewards otherwise
                            ('hf_train_files', '/elsewhere/rl-*.parquet', 'hf_train_files'),
                            ('train_fraction', 0.5, 'train_fraction'),   # M_TRAIN_FRACTION would halve the updates
                            ('vllm_hf_config_path', '/other/config', 'vllm_hf_config_path'),
                            ('max_num_seqs', 96, 'max_num_seqs')]:
    cfg, v = plain('chart')
    cfg[key] = wrong
    with pytest.raises(ValueError, match=match):
      entry.check(cfg, layout, v)
  cfg, v = plain('chart')
  cfg['rl']['dynamic_sampling_max_rounds'] = 5
  with pytest.raises(ValueError, match='dynamic_sampling_max_rounds'):
    entry.check(cfg, layout, v)
  cfg, v = plain('chart')
  cfg['vllm_hf_overrides'] = {'architectures': ['MaxTextForCausalLM']}   # the text model would sample without the image
  with pytest.raises(ValueError, match='architectures'):
    entry.check(cfg, layout, v)
  cfg, v = plain('chart')
  cfg['vllm_additional_config']['maxtext_config']['use_multimodal'] = True
  with pytest.raises(ValueError, match='maxtext_config'):
    entry.check(cfg, layout, v)
  cfg, v = plain('chart')
  cfg['base_output_directory'] = v['OUTPUT'].replace(BUCKET, 'rebecca_central1')
  with pytest.raises(ValueError, match='base_output_directory'):
    entry.check(cfg, layout, v)
  cfg, v = plain('chart')
  v['MAX_TARGET'] = str(1280 + 8192)
  cfg['max_target_length'] = 1280 + 8192
  with pytest.raises(ValueError, match='lengths'):
    entry.check(cfg, layout, v)


def test_validated_differences_allow_only_the_hardware_mapping():
  reference = dict(allowed_differences=['ici_fsdp_parallelism'], settings=dict(attention='flash', ici_fsdp_parallelism=16))
  assert entry.validated_differences(dict(attention='flash', ici_fsdp_parallelism=8), reference) == {}
  assert entry.validated_differences(dict(attention='dot_product', ici_fsdp_parallelism=8), reference) == {
      'attention': ('dot_product', 'flash')}


def test_transformers_5_15_gemma4_config_gets_both_full_attention_sizes_back():
  """The staged config as the pinned transformers loads it: without the fix, `num_global_key_value_heads` and
  `global_head_dim` are gone and the sampler would be built with 2 full-attention KV heads on an 8-way head mesh."""
  transformers = pytest.importorskip('transformers')
  import shutil  # pylint: disable=import-outside-toplevel
  import tempfile  # pylint: disable=import-outside-toplevel
  with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(HERE / 'hf-config-24548b62.json', Path(tmp) / 'config.json')
    entry.restore_gemma4_global_attributes()
    entry.restore_gemma4_global_attributes()   # installing twice wraps once
    config = transformers.AutoConfig.from_pretrained(tmp)
  assert entry.probe_text_config(config) == dict(global_head_dim=512, num_global_key_value_heads=2, head_dim=256,
                                                 num_key_value_heads=8)
  text = config.get_text_config()
  # what MaxText's vLLM adapter and tpu-inference read
  assert getattr(text, 'num_global_key_value_heads', None) == 2 and getattr(text, 'global_head_dim', None) == 512
  text.__dict__.pop('num_global_key_value_heads')
  with pytest.raises(RuntimeError, match='num_global_key_value_heads'):
    entry.probe_text_config(config)


def test_config_dumps_carry_no_credentials():
  dumped = entry.redacted(dict(hf_access_token='hf_secret', tokenizer_path='/t', max_num_batched_tokens=2048,
                               wandb_api_key='k', nested=dict(some_token='x', learning_rate=1e-6), empty_token='',
                               listed=[dict(api_key='k2', name='n'), 3]))
  assert dumped == dict(hf_access_token='<redacted>', tokenizer_path='/t', max_num_batched_tokens=2048,
                        wandb_api_key='<redacted>', nested=dict(some_token='<redacted>', learning_rate=1e-6),
                        empty_token='', listed=[dict(api_key='<redacted>', name='n'), 3])
  # special-token settings stay readable, integer keys do not raise, and a Hugging Face token is hidden under any key
  assert entry.redacted({'reasoning_start_token': '<think>', 'eos_token': '<eos>', 'Authorization': 'Bearer abc',
                         'password': 'p', 'token': 't', 'overrides': {7: 'seven', 8: dict(client_secret='s')},
                         'extra_headers': ['x-auth: hf_' + 'A' * 34]}) == {
      'reasoning_start_token': '<think>', 'eos_token': '<eos>', 'Authorization': '<redacted>', 'password': '<redacted>',
      'token': '<redacted>', 'overrides': {7: 'seven', 8: dict(client_secret='<redacted>')}, 'extra_headers': ['<redacted>']}
  more = entry.redacted({'x-api-key': 'k', 'backend_token': 'b', 'padding_token': '<pad>', 'image_token_id': 5,
                         'stop_token_secret': 's', 'service_image_token': 't'})
  assert more == {'x-api-key': '<redacted>', 'backend_token': '<redacted>', 'padding_token': '<pad>', 'image_token_id': 5,
                  'stop_token_secret': '<redacted>', 'service_image_token': '<redacted>'}


def test_fill_refuses_unfilled_values():
  with pytest.raises(KeyError):
    entry.fill('a: ${NOPE}', values('chart'))


def test_the_staged_hf_config_is_the_base_config_plus_the_attribute_flag():
  staged = json.loads((HERE / 'hf-config-24548b62.json').read_text())
  source = json.loads((ASSETS / 'config.json').read_text())
  assert staged.pop('allow_global_per_layer_attribute_access') is True
  assert staged['text_config'].pop('allow_global_per_layer_attribute_access') is True
  assert staged == source
  assert (source['boi_token_id'], source['image_token_id'], source['eoi_token_id'],
          source['vision_soft_tokens_per_image']) == (255999, 258880, 258882, 280)


# ---------------------------------------------------------------- prompt ids: sampler == MaxText's expansion

@pytest.fixture(scope='module')
def tokenizer():
  transformers = pytest.importorskip('transformers')
  if not (ASSETS / 'tokenizer.json').exists():
    pytest.skip(f'no Gemma 4 26B tokenizer in {ASSETS}')
  assert hashlib.sha256((ASSETS / 'tokenizer.json').read_bytes()).hexdigest().startswith('12bac982b793c44b')
  return transformers.AutoTokenizer.from_pretrained(str(ASSETS))


QUESTIONS = ['What is the legend title in the chart?',
             'Rules:\n1. Player can only walk on top of cubes\n2. Blue cube is start position\nWhich point is nearest?',
             'In the table, what is 3 × 4 minus the value in row “Total”? Answer with a number.']


@pytest.mark.parametrize('question', QUESTIONS)
def test_sampler_prompt_ids_equal_maxtext_expanded_ids_token_for_token(tokenizer, question):
  rl_images = pytest.importorskip('maxtext.multimodal.rl_images')
  from maxtext.multimodal import processor as mm_processor, processor_gemma4, utils as mm_utils  # pylint: disable=import-outside-toplevel
  from tunix.generate import tokenizer_adapter  # pylint: disable=import-outside-toplevel
  from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
  config = SimpleNamespace(model_name='gemma4-26b', vision_encoder_block='gemma4', decoder_block='gemma4')
  prompt = process_data.prompt(question)

  # The sampler: tunix VllmSampler.tokenize (encode, prepend BOS, dedup), then MaxTextVllmSampler's expansion.
  adapter = tokenizer_adapter.TokenizerAdapter(tokenizer)
  ids = adapter.encode(prompt)
  sampler_ids = rl_images.expand_image_tokens(adapter.dedup_bos_ids([adapter.bos_id()] + ids), config)

  # MaxText SFT: the prompt's ids (one BOS, one <|image|>, checked by shared_format), expanded by the SFT pipeline.
  sft_ids = shared_format.prompt_ids([{'type': 'image'}, {'type': 'text', 'text': question}], tokenizer)
  assert sft_ids.count(processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER) == 1
  expanded = mm_processor.prepare_text_for_image_fusion(
      np.asarray(sft_ids), config, processor_output=mm_utils.PreprocessorOutput(num_images=1))
  assert sampler_ids == [int(t) for t in expanded]

  # One image, right after "User: ", and the count train_rl's prompt-length filter uses.
  at = sampler_ids.index(processor_gemma4.GEMMA4_BEGIN_IMAGE_TOKEN)
  assert sampler_ids[at:at + 282] == rl_images.image_tokens(config).run
  assert rl_images.num_images_in(sampler_ids, config) == 1
  assert sampler_ids[0] == 2 and sampler_ids.count(2) == 1 and 1 not in sampler_ids
  pieces = tokenizer.tokenize(prompt)
  assert len(sampler_ids) == rl_images.prompt_length_with_images(len(pieces), pieces.count('<|image|>'), config)
  assert len(sampler_ids) <= layouts.PROMPT_TOKENS['chart']


def test_the_maxtext_vllm_sampler_tokenize_expands_the_same_way(tokenizer):
  """With vLLM installed (a TPU host's runtime): the sampler class itself, without an engine."""
  pytest.importorskip('vllm')
  from maxtext.integration.vllm import maxtext_vllm_rollout  # pylint: disable=import-outside-toplevel
  from maxtext.multimodal import rl_images  # pylint: disable=import-outside-toplevel
  from tunix.generate import tokenizer_adapter  # pylint: disable=import-outside-toplevel
  from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
  config = SimpleNamespace(model_name='gemma4-26b', vision_encoder_block='gemma4', decoder_block='gemma4')
  sampler = object.__new__(maxtext_vllm_rollout.MaxTextVllmSampler)
  sampler.tokenizer = tokenizer_adapter.TokenizerAdapter(tokenizer)
  sampler._image_config = config   # pylint: disable=protected-access
  prompt = process_data.prompt(QUESTIONS[0])
  sft_ids = shared_format.prompt_ids([{'type': 'image'}, {'type': 'text', 'text': QUESTIONS[0]}], tokenizer)
  assert list(sampler.tokenize(prompt)) == rl_images.expand_image_tokens(sft_ids, config)


# ---------------------------------------------------------------- process_data

def png(seed, size=(300, 200)):
  from PIL import Image  # pylint: disable=import-outside-toplevel
  rng = np.random.default_rng(seed)
  image = Image.fromarray(rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8))
  out = io.BytesIO()
  image.save(out, format='PNG')
  return image, out.getvalue()


def row(question='What is the value of the tallest bar?', **kw):
  _, data = png(0)
  return dict(dict(question=question, image={'bytes': data, 'path': None}, ground_truth='42', reward_type='numeric',
                   tolerance=None), **kw)


def data_config(cap=1280):
  from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
  return SimpleNamespace(model_name='gemma4-26b', vision_encoder_block='gemma4', decoder_block='gemma4',
                         image_placeholder='<|image|>', max_prefill_predict_length=cap)


def test_process_data_renders_the_sft_prompt_and_the_sft_pixels(tokenizer):
  pytest.importorskip('maxtext.multimodal.rl_images')
  from maxtext.multimodal import processor_gemma4  # pylint: disable=import-outside-toplevel
  config = data_config()
  image, _ = png(0)
  out = process_data.process_data('ds', tokenizer, None, config, row())
  assert out['prompts'] == shared_format.render([{'type': 'image'}, {'type': 'text', 'text': row()['question']}])
  assert out['prompts'].endswith('User: <|image|>What is the value of the tallest bar?\n\nAssistant: <think>\n')
  assert out['prompts'].count('<|image|>') == 1
  assert out['images'].shape == (672, 960, 3) and out['images'].dtype == np.uint8
  sft_pixels = processor_gemma4.preprocess_mm_data_gemma4(np.array(image)).pixel_values[0, 0]
  np.testing.assert_array_equal(out['images'].astype(np.float32) / 255.0, sft_pixels)
  assert json.loads(out['answer']) == dict(ground_truth='42', reward_type='numeric', tolerance=None)
  # a decoded PIL image (what datasets yields for an Image column) gives the same pixels
  same = process_data.process_data('ds', tokenizer, None, config, row(image=image))
  np.testing.assert_array_equal(same['images'], out['images'])


def test_process_data_refuses_a_prompt_over_the_cap_instead_of_letting_it_be_filtered(tokenizer):
  pytest.importorskip('maxtext.multimodal.rl_images')
  from maxtext.multimodal import rl_images  # pylint: disable=import-outside-toplevel
  question = row()['question']
  pieces = tokenizer.tokenize(process_data.prompt(question))
  length = rl_images.prompt_length_from_pieces(pieces, data_config(), tokenizer.bos_token)
  assert 909 < length < 1024   # system prompt, frame and image alone are 909 tokens (../DESIGN.md)
  process_data.process_data('ds', tokenizer, None, data_config(cap=length), row())          # exactly at the cap
  with pytest.raises(ValueError, match='the cap is'):
    process_data.process_data('ds', tokenizer, None, data_config(cap=length - 1), row())


def test_process_data_refuses_special_tokens_and_missing_images():
  for question in ('', 'see <|image|> here', 'x <bos> y', 'done <eos>'):
    with pytest.raises(ValueError, match='question'):
      process_data.prompt(question)
  with pytest.raises(ValueError, match='no bytes'):
    process_data._image({'bytes': None, 'path': '/x.png'})   # pylint: disable=protected-access


# ---------------------------------------------------------------- reward

def completion(answer_text, eos=True, think='Looking at the chart, the tallest bar reaches the value.'):
  return f'{think}</think>\n<answer>\n{answer_text}\n</answer>' + (shared_format.EOS if eos else '')


def spec(ground_truth, reward_type, tolerance=None):
  return json.dumps(dict(ground_truth=ground_truth, reward_type=reward_type, tolerance=tolerance))


def test_vero_reward_package_is_the_vendored_one():
  manifest = json.loads((VERO_CODE / 'manifest.json').read_text())['vero_reward']
  assert manifest['commit'].startswith('025ca3c')
  for name, sha in manifest['files'].items():
    assert hashlib.sha256((VERO_CODE / name).read_bytes()).hexdigest() == sha, name


def test_reward_is_correct_and_format_scored_independently():
  pytest.importorskip('math_verify')
  g = vero_grading.grade(completion('The tallest bar is \\boxed{42}'), spec('42', 'numeric'))
  assert (g['reward'], g['correct'], g['valid'], g['predicted']) == (1.0, True, True, '42')
  g = vero_grading.grade(completion('The tallest bar is \\boxed{41}'), spec('42', 'numeric'))
  assert (g['reward'], g['correct'], g['valid']) == (pytest.approx(0.2), False, True)
  g = vero_grading.grade(completion('The tallest bar is \\boxed{42}', eos=False), spec('42', 'numeric'))   # truncated
  assert (g['reward'], g['correct'], g['valid']) == (pytest.approx(0.8), True, False)
  g = vero_grading.grade('no structure at all, the answer is 42', spec('42', 'numeric'))
  assert (g['reward'], g['correct'], g['valid']) == (0.0, False, False)
  g = vero_grading.grade(completion('Two boxes \\boxed{42} and \\boxed{42}'), spec('42', 'numeric'))   # last box graded
  assert (g['reward'], g['correct'], g['valid']) == (pytest.approx(0.8), True, False)


WEB_ACTION = '{"ACTION": "CLICK", "MARK": 12, "VALUE": "None"}'   # Vero scores ACTION and MARK here (VALUE is None)


def test_each_reward_type_of_the_pool_uses_veros_grader():
  pytest.importorskip('math_verify')
  cases = [('\\boxed{Analysis Type}', spec('analysis type', 'string_match'), True),
           ('\\boxed{Sales}', spec('analysis type', 'string_match'), False),
           ('\\boxed{B}', spec('B', 'multiple_choice'), True),
           ('\\boxed{C}', spec('B', 'multiple_choice'), False),
           ('\\boxed{3.14}', spec('3.14159', 'numeric', '0.01'), True),
           ('\\boxed{3.3}', spec('3.14159', 'numeric', '0.01'), False),
           ('\\boxed{3, 1, 2}', spec('3, 1, 2', 'number_list'), True),
           ('\\boxed{' + WEB_ACTION + '}', spec(WEB_ACTION, 'web_action'), True),
           ('\\boxed{' + WEB_ACTION.replace('CLICK', 'TYPE') + '}', spec(WEB_ACTION, 'web_action'), False)]
  for text, answer, want in cases:
    assert vero_grading.grade(completion(text), answer)['correct'] is want, (text, answer)


def test_partial_credit_is_not_correct_and_unknown_types_are_refused():
  pytest.importorskip('math_verify')
  g = vero_grading.grade(completion('\\boxed{3, 2, 1}'), spec('3, 1, 2', 'number_list'))
  assert 0.0 < g['accuracy'] < 1.0 and g['correct'] is False and g['reward'] == pytest.approx(0.2)
  half = vero_grading.grade(completion('\\boxed{' + WEB_ACTION.replace('CLICK', 'TYPE') + '}'), spec(WEB_ACTION, 'web_action'))
  assert half['accuracy'] == pytest.approx(0.5) and half['correct'] is False   # the mark is right, the action is not
  with pytest.raises(ValueError, match='reward type'):
    vero_grading.grade(completion('\\boxed{[1, 2, 3, 4]}'), spec('[1, 2, 3, 4]', 'grounding'))


def test_an_ungraded_row_keeps_its_format_reward_and_is_reported(capsys):
  reward = load('reward')
  good, bad = completion('\\boxed{42}'), 'no end'
  assert reward._failed('timeout', good)['reward'] == pytest.approx(0.2)   # pylint: disable=protected-access
  assert reward._failed('timeout', bad)['reward'] == 0.0                   # pylint: disable=protected-access

  class Future:
    def __init__(self, error):
      self.error = error

    def result(self, timeout=None):
      raise self.error

  class Pool:
    def submit(self, fn, c, a):
      import concurrent.futures.process as cfp  # pylint: disable=import-outside-toplevel
      return Future(cfp.BrokenProcessPool('a worker died') if c == good else TimeoutError())

  resets = []
  reward._pool, reward._reset_pool = Pool, lambda: resets.append(1)   # pylint: disable=protected-access
  grades = reward.grade_all([good, bad], [spec('42', 'numeric')] * 2)
  assert [g['reward'] for g in grades] == [pytest.approx(0.2), 0.0] and [g['correct'] for g in grades] == [None, None]
  assert grades[0]['reason'].startswith('worker died') and grades[1]['reason'] == 'timeout'
  assert resets == [1]                                     # the broken pool is replaced once
  assert 'VERO_RL_REWARD ungraded=2 of 2' in capsys.readouterr().out


def test_a_pool_that_breaks_at_submission_is_replaced_and_the_batch_still_graded(capsys):
  import concurrent.futures.process as cfp  # pylint: disable=import-outside-toplevel
  reward = load('reward')
  good = completion('\\boxed{42}')

  class Done:
    def result(self, timeout=None):
      return dict(reward=1.0, correct=True, valid=True, reason='ok', predicted='42', accuracy=1.0, reward_type='numeric')

  class Pool:
    def __init__(self, broken):
      self.broken = broken

    def submit(self, fn, c, a):
      if self.broken:
        raise cfp.BrokenProcessPool('a worker died earlier')
      return Done()

  pools = [Pool(True), Pool(False)]
  resets = []
  reward._pool, reward._reset_pool = lambda: pools[len(resets)], lambda: resets.append(1)   # pylint: disable=protected-access
  assert [g['reward'] for g in reward.grade_all([good, good], [spec('42', 'numeric')] * 2)] == [1.0, 1.0]
  assert resets == [1]
  # the replacement breaks too: nothing is graded, the format part is still scored, and it is reported
  pools[:] = [Pool(True), Pool(True)]
  resets.clear()
  grades = reward.grade_all([good, 'no end'], [spec('42', 'numeric')] * 2)
  assert [g['reward'] for g in grades] == [pytest.approx(0.2), 0.0] and len(resets) == 2
  assert 'VERO_RL_REWARD ungraded=2 of 2' in capsys.readouterr().out
  with pytest.raises(ValueError, match='completions for'):
    reward.grade_all([good], [])


def test_the_reward_function_grades_a_batch_in_worker_processes():
  pytest.importorskip('math_verify')
  reward = load('reward')
  reward.WORKERS = 2
  try:
    out = reward.shared_format_vero(prompts=['p'] * 3, completions=[completion('\\boxed{42}'), completion('\\boxed{7}'),
                                                                  'runs on with no end'],
                                    answer=[spec('42', 'numeric')] * 3, images=None, mode='train')
  finally:
    reward._reset_pool()   # pylint: disable=protected-access
  assert out == [pytest.approx(1.0), pytest.approx(0.2), 0.0]
  assert [g['correct'] for g in reward.LAST_GRADES] == [True, False, False]
