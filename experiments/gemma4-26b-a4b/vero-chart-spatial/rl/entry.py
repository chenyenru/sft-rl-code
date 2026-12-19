#!/usr/bin/env python3
"""Gemma 4 26B-A4B RL-Zero with images, worker entry (one process per TPU host): fills the recipe, installs the patches
and memory guards the run needs, checks the resolved config, and runs MaxText's train_rl.

Built from the E4B RL-Zero entry (experiments/gemma4-e4b/openr1-sftrl/rl/zero/entry.py: recipe fill, config check,
drgrpo, chunked log-probabilities, bf16 rollout engine, bucket compile cache) on the same host runtime, plus what the
26B needs:

  - the October memory guards, unchanged, from experiments/gemma4-26b-a4b/deepscaler-dapo/runtime (staged beside this
    file): bounded parameter init, the strict direct weight sync, rollout ownership (with rl_offload_to_cpu tunix
    would otherwise "sync" an empty state into vLLM before every rollout, which the strict sync rejects), separate
    accumulate and optimizer programs, and serial residency (vLLM's weights to host memory and its KV cache freed
    before the update, restored at the sync). The first 26B update does not fit beside a resident vLLM (attempt
    99b68b0a, 2026-10-09);
  - every model, attention, kernel, precision and sharding setting must equal the validated fp32 26B run's
    (validated-gsm8k-settings.json), as the October entry required;
  - the image path: the trainer model has the vision tower and trains it, encoder and projector (use_multimodal,
    freeze_vision_encoder_params=false; user 2026-12-06), the sampler is
    MaxTextForConditionalGeneration, attention is flash (the only kernel that is causal over image tokens on both
    sides), and both forks carry the image code (checked before anything is built).

The October audit, kernel-contract and rollout-cache modules are not installed: they record provenance, they do not
change memory. Not run on a TPU yet; ../DESIGN-RL-IMAGES.md lists what the gate checks.

Env: VERO_RL_RECIPE (recipe.yml), VERO_RL_VALUES (JSON of ${KEY} -> value), VERO_RL_LAYOUT (accelerator),
     VERO_RL_RUN_DIR (resolved config and audit files).
"""
import dataclasses
import functools
import json
import os
from pathlib import Path
import re
import sys
import types

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EOS_ID = 1          # Gemma 4 <eos>
IMAGE_ARCHITECTURE = 'MaxTextForConditionalGeneration'
# Settings of the validated run that this recipe may change: the October entry's own list (hardware mapping), and
# nothing else. The image settings (use_multimodal, the vision sizes) are not in the validated file.
VALIDATED = 'validated-gsm8k-settings.json'


def fill(text, values):
  out = re.sub(r'\$\{([A-Z_]+)\}', lambda m: str(values[m.group(1)]), text)
  left = re.findall(r'\$\{[A-Z_]+\}', out)
  if left:
    raise ValueError(f'unfilled recipe values: {left}')
  return out


def validated_differences(config, reference):
  """Settings that differ from the validated 26B run, outside its allowed (hardware-mapping) differences."""
  allowed = set(reference['allowed_differences'])
  return {k: (config.get(k), v) for k, v in reference['settings'].items()
          if k not in allowed and json.dumps(config.get(k), default=str) != json.dumps(v, default=str)}


def check(config, layout, values, reference=None):
  """The resolved trainer config must match the recipe, the layout and the image design."""
  import layouts  # pylint: disable=import-outside-toplevel
  max_target, max_prompt = int(values['MAX_TARGET']), int(values['MAX_PROMPT'])
  expected = dict(model_name='gemma4-26b', scan_layers=False, packing=False, pure_nnx_decoder=True, batch_size=32,
                  num_batches=int(values['NUM_BATCHES']), max_prefill_predict_length=max_prompt,
                  max_target_length=max_target, rollout_micro_batch_size=32,
                  learning_rate=1e-6, adam_weight_decay=0.0, weight_dtype='float32', mu_dtype='float32',
                  grad_dtype='float32', dtype='bfloat16', decode_sampling_temperature=1.0, decode_sampling_nucleus_p=1.0,
                  use_weight_converter=False, ici_fsdp_parallelism=layout['fsdp'], ici_tensor_parallelism=layout['tp'],
                  rl_offload_to_cpu=layout['offload'], enable_dp_attention=layout['dp_attention'],
                  skip_jax_distributed_system=True, use_pathways=False, hbm_utilization_vllm=layout['hbm'],
                  vllm_num_gpu_blocks_override=layouts.kv_blocks(max_target),
                  # the rest of the RL-Zero recipe, and the files this launch staged (an environment override such as
                  # M_HF_TRAIN_FILES would otherwise pass unnoticed)
                  warmup_steps_fraction=0.0, adam_b1=0.9, adam_b2=0.999, gradient_clipping_threshold=1.0,
                  decode_sampling_top_k=0, num_test_batches=0, hf_train_files=values['DATA'],
                  train_fraction=1.0, num_epoch=1,   # either would change how many updates NUM_BATCHES gives
                  dataset_processor_path=f"{values['RLDIR']}/process_data.py",
                  reward_functions_path=f"{values['RLDIR']}/reward.py", reward_functions='shared_format_vero',
                  tokenizer_path=values['TOKENIZER'],
                  # the image path
                  use_multimodal=True, freeze_vision_encoder_params=False, attention='flash',
                  enable_prefix_caching=False, image_placeholder='<|image|>')
  bad = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
  if max_target - max_prompt != layouts.RESPONSE_TOKENS or max_prompt not in layouts.PROMPT_TOKENS.values():
    bad['lengths'] = ((max_prompt, max_target), f'a prompt cap of {sorted(layouts.PROMPT_TOKENS.values())} + '
                      f'{layouts.RESPONSE_TOKENS} response tokens')
  nested = dict(train_micro_batch_size=layout['micro'], rollout_tensor_parallelism=layout['rollout_tp'],
                rollout_expert_parallelism=layout['rollout_ep'], rollout_data_parallelism=1,
                max_num_seqs=layout['max_num_seqs'])
  for k, v in nested.items():
    found = [d[k] for d in (config, config.get('dataset') or {}, config.get('cluster') or {}) if k in d]
    if not found:
      bad[k] = ('missing from the resolved config', v)
    elif any(x != v for x in found):
      bad[k] = (found, v)
  rl = config.get('rl') or {}
  rl_expected = dict(learner='dapo', num_generations=layouts.GENERATIONS, num_iterations=1, grpo_beta=0.0,
                     grpo_epsilon=0.2, epsilon_high=0.272, loss_agg_mode='token-mean',
                     mini_batch_size=layouts.PROMPTS_PER_UPDATE, dynamic_sampling=True,
                     dynamic_sampling_extra_prompts=layouts.EXTRA_PROMPTS, dynamic_sampling_max_rounds=4,
                     dynamic_sampling_seed=20261203, overlong_buffer_length=0, return_rollout_logprobs=True,
                     loss_algo='grpo', lr_schedule='warmup_constant', measure_sampler_mismatch=True,
                     use_agentic_rollout=False)
  bad.update({f'rl.{k}': (rl.get(k), v) for k, v in rl_expected.items() if rl.get(k) != v})
  architectures = list((config.get('vllm_hf_overrides') or {}).get('architectures') or [])
  if architectures != [IMAGE_ARCHITECTURE]:
    bad['vllm_hf_overrides.architectures'] = (architectures, [IMAGE_ARCHITECTURE])
  # The engine's Hugging Face config is the staged one, which main() probed (the tokenizer folder holds it).
  if config.get('vllm_hf_config_path') not in (None, '', values['TOKENIZER']):
    bad['vllm_hf_config_path'] = (config.get('vllm_hf_config_path'), values['TOKENIZER'])
  sampler = ((config.get('vllm_additional_config') or {}).get('maxtext_config') or {})
  if sampler.get('model_name') != 'gemma4-26b' or sampler.get('use_multimodal'):
    # the sampler holds no vision weights: images reach it as soft tokens
    bad['vllm_additional_config.maxtext_config'] = (sampler, 'gemma4-26b, text-only')
  if (layout['micro'] * layouts.GENERATIONS) % layout['fsdp'] or layouts.PROMPTS_PER_UPDATE % layout['micro']:
    bad['micro'] = (layout['micro'], 'a micro-batch that divides over the FSDP axis and the update')
  if layout['max_num_seqs'] * layout['attention_ranks'] < (
      layouts.PROMPTS_PER_UPDATE + layouts.EXTRA_PROMPTS) * layouts.GENERATIONS:
    bad['max_num_seqs'] = (layout['max_num_seqs'], 'one dynamic-sampling round over the attention ranks')
  paths = [('load_parameters_path', values['BASE_CKPT']), ('base_output_directory', values['OUTPUT'])]
  if values['JAX_CACHE']:
    paths.append(('jax_cache_dir', values['JAX_CACHE']))
  elif config.get('jax_cache_dir'):
    bad['jax_cache_dir'] = (config.get('jax_cache_dir'), '')
  for key, want in paths:
    if str(config.get(key)).rstrip('/') != want.rstrip('/') or not want.startswith(f"gs://{values['BUCKET']}/"):
      bad[key] = (config.get(key), want)
  if reference is not None:
    bad.update({f'validated.{k}': v for k, v in validated_differences(config, reference).items()})
  if bad:
    raise ValueError(f'resolved config differs from the recipe: {bad}')


GEMMA4_26B_TEXT = dict(global_head_dim=512, num_global_key_value_heads=2, head_dim=256, num_key_value_heads=8)


def restore_gemma4_global_attributes():
  """Puts Gemma 4's full-attention sizes back on the Hugging Face text config (transformers 5.15.1).

  transformers 5.15.1 keeps `global_head_dim` (512) and `num_global_key_value_heads` (2) only in the per-layer
  configs. tpu-inference sizes the full-attention KV caches from `global_head_dim` (it would fall back to the local
  256), and MaxText's vLLM adapter pads the full-attention KV heads to the sampler's head mesh only when it finds
  `num_global_key_value_heads` (it would leave 2 heads on an 8-way mesh, which the projection's sharding rejects).
  Both come back from the first full-attention layer's config. The October 26B runs used transformers 5.12.1,
  which still had the top-level fields; E4B RL-Zero restores `global_head_dim` the same way (Codex c20261203-193832).
  """
  from transformers.models.gemma4 import configuration_gemma4  # pylint: disable=import-outside-toplevel
  text_init = configuration_gemma4.Gemma4TextConfig.__init__
  if getattr(text_init, '_vero_rl_restores_global_attributes', False):
    return

  @functools.wraps(text_init)
  def gemma4_text_init(self, *args, **kwargs):
    text_init(self, *args, **kwargs)
    per_layer = getattr(self, 'per_layer_config', None)
    kinds = self.__dict__.get('layer_types') or []
    full = [i for i, k in enumerate(kinds) if k == 'full_attention']
    if per_layer and full:
      for name, source in (('global_head_dim', 'head_dim'), ('num_global_key_value_heads', 'num_key_value_heads')):
        if name not in self.__dict__:
          self.__dict__[name] = getattr(per_layer[full[0]], source)
  gemma4_text_init._vero_rl_restores_global_attributes = True   # pylint: disable=protected-access
  configuration_gemma4.Gemma4TextConfig.__init__ = gemma4_text_init


def probe_text_config(hf_config):
  """The four sizes the sampler is built from, read the way tpu-inference and the adapter read them."""
  text = hf_config.get_text_config()
  found = {name: getattr(text, name, None) for name in GEMMA4_26B_TEXT}
  if found != GEMMA4_26B_TEXT:
    raise RuntimeError(f'Gemma 4 26B text config {found}; expected {GEMMA4_26B_TEXT}')
  return found


# Settings that name a special token of the text (reasoning_start_token = '<think>'): not credentials, kept readable.
# Whole-key matches only, so backend_token or padding_secret_token are still hidden.
SPECIAL_TOKEN_KEY = re.compile(r'((reasoning|solution|answer|think|thinking)_(start|end)|eos|bos|pad|padding|unk|sep|'
                               r'mask|stop|image|boi|eoi|audio|video)_token(_id)?')
HF_TOKEN_TEXT = re.compile(r'hf_[A-Za-z0-9]{20,}')


def is_credential(key):
  """Whether a config key names a credential. Keys of any type (a nested override can have integer keys); '-' reads as
  '_' (x-api-key)."""
  k = str(key).lower().replace('-', '_')
  if SPECIAL_TOKEN_KEY.fullmatch(k):
    return False
  return (k == 'token' or k.endswith(('_token', '_secret', '_password', '_key'))
          or any(w in k for w in ('access_token', 'credential', 'password', 'passwd', 'secret', 'authorization',
                                  'api_key', 'apikey')))


def _empty(value):
  """None or an empty string or container: left as it is. Anything else (an array too) is never tested for truth."""
  return value is None or (isinstance(value, (str, bytes, list, tuple, dict, set)) and len(value) == 0)


def redacted(config):
  """A resolved config without credentials, for the audit files (MaxText fills hf_access_token from HF_TOKEN). A string
  that holds a Hugging Face token is hidden under any key, and a key that is one is renamed."""
  def clean(value):
    if isinstance(value, dict):
      return redacted(value)
    if isinstance(value, (list, tuple)):
      return [clean(x) for x in value]
    if isinstance(value, str) and HF_TOKEN_TEXT.search(value):
      return '<redacted>'
    return value
  out = {}
  for i, (k, v) in enumerate(config.items()):
    key = k
    if isinstance(k, str) and HF_TOKEN_TEXT.search(k):
      key = f'<redacted key {i}>'
      while key in config or key in out:   # never over an existing field
        key += '*'
    out[key] = '<redacted>' if is_credential(k) and not _empty(v) else clean(v)
  return out


def check_image_code():
  """Both forks must carry the image path; a text-only tree would sample and train without the image."""
  import inspect  # pylint: disable=import-outside-toplevel
  from tunix.rl import common, rl_cluster  # pylint: disable=import-outside-toplevel
  from tunix.rl.rollout import base_rollout  # pylint: disable=import-outside-toplevel
  from maxtext.integration.tunix import tunix_adapter  # pylint: disable=import-outside-toplevel
  from maxtext.integration.vllm import maxtext_vllm_adapter, maxtext_vllm_rollout  # pylint: disable=import-outside-toplevel
  from maxtext.models import models  # pylint: disable=import-outside-toplevel
  missing = []
  if 'images' not in {f.name for f in dataclasses.fields(common.TrainExample)}:
    missing.append('tunix TrainExample.images')
  if 'images' not in {f.name for f in dataclasses.fields(base_rollout.RolloutOutput)}:
    missing.append('tunix RolloutOutput.images')
  for fn, name in ((rl_cluster.RLEngine.generate, 'tunix RLEngine.generate(images=)'),
                   (rl_cluster.RLEngine.get_actor_per_token_logps, 'tunix get_actor_per_token_logps(images=)'),
                   (tunix_adapter.TunixMaxTextAdapter.__call__, 'MaxText TunixMaxTextAdapter(images=)'),
                   (maxtext_vllm_rollout.MaxTextVllmRollout.generate, 'MaxText MaxTextVllmRollout.generate(images=)')):
    if 'images' not in inspect.signature(fn).parameters:
      missing.append(name)
  for arg in ('encoder_image_features', 'decoder_input_embeddings'):
    if arg not in inspect.signature(models.Transformer.__call__).parameters:
      missing.append(f'MaxText Transformer({arg}=)')
  if not hasattr(maxtext_vllm_adapter, IMAGE_ARCHITECTURE):
    missing.append(f'MaxText {IMAGE_ARCHITECTURE}')
  if not hasattr(tunix_adapter.TunixMaxTextAdapter, 'compute_final_logits'):
    missing.append('MaxText chunked log-probabilities (compute_final_logits)')
  if missing:
    raise RuntimeError(f'fork trees without the RL image path: {missing}')
  print('VERO_RL image code present in both forks', flush=True)


def main():
  import layouts  # pylint: disable=import-outside-toplevel
  values = json.loads(os.environ['VERO_RL_VALUES'])
  acc = os.environ['VERO_RL_LAYOUT']
  layout = layouts.current()
  reference = json.loads((HERE / VALIDATED).read_text())
  cache = values['JAX_CACHE']   # '' turns the persistent cache off (rl_host.sh)
  if cache and not cache.startswith(f"gs://{values['BUCKET']}/"):
    raise ValueError(f"JAX_CACHE {cache} is not in gs://{values['BUCKET']}/")
  # Every reader of the cache path gets the same value before JAX is imported (as in the E4B entry).
  os.environ['JAX_COMPILATION_CACHE_DIR'] = cache
  os.environ['M_JAX_CACHE_DIR'] = cache
  os.environ['VLLM_XLA_CACHE_PATH'] = cache
  if not cache:
    os.environ['VLLM_DISABLE_COMPILE_CACHE'] = '1'
  # The guard modules are scoped by these flags (deepscaler-dapo/runtime).
  os.environ['GEMMA_GRPO_HOST_OPTIMIZER'] = '0'
  os.environ['GEMMA_GRPO_MEMORY_FIXES'] = '1'
  import jax  # pylint: disable=import-outside-toplevel
  jax.config.update('jax_enable_compilation_cache', bool(cache))
  jax.config.update('jax_compilation_cache_dir', cache or None)
  jax.config.update('jax_share_binary_between_hosts', False)
  jax.config.update('jax_compilation_cache_max_size', -1)
  jax.config.update('jax_raise_persistent_cache_errors', False)
  print(f'VERO_RL jax_compilation_cache_dir={cache or "off"}', flush=True)
  if layout['hosts'] > 1:   # before anything can initialize the JAX backend
    os.environ['MAXTEXT_VLLM_GLOBAL_MESH'] = '1'
    os.environ['NUM_PRECOMPILE_WORKERS'] = '1'
    jax.distributed.initialize(initialization_timeout=600)
    print(f'VERO_RL distributed process {jax.process_index()} of {jax.process_count()}', flush=True)
  run_dir = Path(os.environ['VERO_RL_RUN_DIR'])
  run_dir.mkdir(parents=True, exist_ok=True)
  os.environ.setdefault('GRPO_AUDIT_DIR', str(run_dir))   # the precision census of gemma_split_train_step
  resolved = run_dir / 'recipe.resolved.yml'
  resolved.write_text(fill(Path(os.environ['VERO_RL_RECIPE']).read_text(), values))
  os.environ.setdefault('NEW_MODEL_DESIGN', '1')
  os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

  restore_gemma4_global_attributes()
  from transformers import AutoConfig  # pylint: disable=import-outside-toplevel
  hf_config = AutoConfig.from_pretrained(values['TOKENIZER'])
  probe = probe_text_config(hf_config)
  # The sampler locates an image by these ids (the vLLM processor reads them from this config); they must be
  # MaxText's, which expand the prompt.
  from maxtext.multimodal import rl_images  # pylint: disable=import-outside-toplevel
  tokens = rl_images.image_tokens(types.SimpleNamespace(model_name='gemma4-26b', vision_encoder_block='gemma4'))
  hf_tokens = (hf_config.boi_token_id, hf_config.image_token_id, hf_config.eoi_token_id,
               hf_config.vision_soft_tokens_per_image)
  if hf_tokens != (tokens.begin, tokens.placeholder, tokens.end, tokens.soft_tokens):
    raise RuntimeError(f'image tokens: Hugging Face config {hf_tokens}, MaxText {tokens}')
  print(f'VERO_RL text_config {probe} image_tokens={hf_tokens}', flush=True)
  check_image_code()

  from tunix.rl.grpo import dapo_learner  # pylint: disable=import-outside-toplevel
  original_post_init = dapo_learner.DAPOConfig.__post_init__

  def drgrpo_post_init(self):
    self.advantage_estimator = 'drgrpo'
    original_post_init(self)
    if self.advantage_estimator != 'drgrpo':
      raise RuntimeError(f'advantage estimator reset to {self.advantage_estimator}')
    print(f'VERO_RL advantage_estimator={self.advantage_estimator} beta={self.beta} '
          f'epsilon={self.epsilon}/{self.epsilon_high}', flush=True)
  dapo_learner.DAPOConfig.__post_init__ = drgrpo_post_init

  chunk = int(values.get('LOGPS_CHUNK', 1024))
  if chunk <= 0:
    raise ValueError(f'LOGPS_CHUNK must be positive, got {chunk}')
  from tunix.rl import rl_cluster as rl_cluster_lib  # pylint: disable=import-outside-toplevel
  from tunix.rl import rl_learner  # pylint: disable=import-outside-toplevel
  training_init = rl_cluster_lib.RLTrainingConfig.__init__

  @functools.wraps(training_init)
  def chunked_training_init(self, *args, **kwargs):
    kwargs.setdefault('compute_logps_chunk_size', chunk)
    training_init(self, *args, **kwargs)
    if self.compute_logps_chunk_size != chunk:
      raise RuntimeError(f'compute_logps_chunk_size={self.compute_logps_chunk_size}, expected {chunk}')
    print(f'VERO_RL compute_logps_chunk_size={self.compute_logps_chunk_size}', flush=True)
  rl_cluster_lib.RLTrainingConfig.__init__ = chunked_training_init
  if layout['hosts'] > 1:
    import inspect  # pylint: disable=import-outside-toplevel
    from tunix.rl import trainer as rl_trainer  # pylint: disable=import-outside-toplevel
    from tunix.sft import sharding_utils  # pylint: disable=import-outside-toplevel
    if ('host_replicated' not in inspect.signature(sharding_utils.shard_input).parameters
        or getattr(rl_trainer.Trainer, 'host_replicated_inputs', False) is not True):
      raise RuntimeError('tunix tree without host-replicated RL batch placement; multi-host RL would mix hosts\' rows')
    print('VERO_RL host_replicated_inputs=True', flush=True)

  # The October memory guards, in the October order (deepscaler-dapo/runtime/entry.py).
  import gemma_bounded_init  # pylint: disable=import-outside-toplevel
  gemma_bounded_init.install()
  from maxtext.trainers.post_train.rl import train_rl  # pylint: disable=import-outside-toplevel
  original_setup = train_rl.model_creation_utils.setup_configs_and_devices

  @functools.wraps(original_setup)
  def setup(*args, **kwargs):
    result = original_setup(*args, **kwargs)
    topo = (jax.process_count(), jax.device_count())
    print(f'VERO_RL topology processes={topo[0]} devices={topo[1]} local={jax.local_device_count()} '
          f'process_index={jax.process_index()}', flush=True)
    if topo != (layout['hosts'], layout['devices']):
      raise RuntimeError(f'JAX sees {topo[0]} processes and {topo[1]} devices; layout {acc} needs '
                         f'{layout["hosts"]} and {layout["devices"]}')
    trainer, sampler, training, sampling = result
    if set(training) != set(sampling) or len(set(training)) != layout['devices']:
      raise RuntimeError('the actor and the rollout must use the same physical devices (serial residency)')
    config = trainer.model_dump()
    (run_dir / 'resolved-trainer.json').write_text(json.dumps(redacted(config), default=str, indent=1) + '\n')
    (run_dir / 'resolved-sampler.json').write_text(
        json.dumps(redacted(sampler.model_dump()), default=str, indent=1) + '\n')
    check(config, layout, values, reference)
    print(f'VERO_RL_CONFIG_OK layout={acc}', flush=True)
    return result
  train_rl.model_creation_utils.setup_configs_and_devices = setup
  import gemma_direct_sync_guard  # pylint: disable=import-outside-toplevel
  gemma_direct_sync_guard.install()
  import gemma_production_safe_transfer  # pylint: disable=import-outside-toplevel
  gemma_production_safe_transfer.install()

  from maxtext.integration.vllm import maxtext_vllm_rollout  # pylint: disable=import-outside-toplevel
  rollout_init = maxtext_vllm_rollout.MaxTextVllmRollout.__init__

  @functools.wraps(rollout_init)
  def rollout(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config, cache_config_or_size=None):
    sampling = dict(rollout_config.rollout_vllm_sampling_kwargs or {}, stop_token_ids=[EOS_ID])
    engine = dict(rollout_config.rollout_vllm_kwargs or {}, dtype='bfloat16')
    for key, want in (('enable_mm_embeds', True), ('limit_mm_per_prompt', {'image': 1}), ('mm_processor_cache_gb', 0)):
      if engine.get(key) != want:   # set by train_rl for use_multimodal; without them vLLM refuses or caches images
        raise RuntimeError(f'vLLM engine argument {key}={engine.get(key)!r}, expected {want!r}')
    rollout_config = dataclasses.replace(rollout_config, rollout_vllm_logprobs_mode='raw_logprobs',
                                         rollout_vllm_sampling_kwargs=sampling, rollout_vllm_kwargs=engine)
    print(f'VERO_RL rollout stop_token_ids={sampling["stop_token_ids"]} engine_dtype={engine["dtype"]}', flush=True)
    out = rollout_init(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config,
                       cache_config_or_size=cache_config_or_size)
    if self._vision is None:   # pylint: disable=protected-access
      raise RuntimeError('the rollout has no vision pass: images would not reach the sampler')
    runner = self._sampler._model_runner   # pylint: disable=protected-access
    if not runner.is_multimodal_model or type(runner.model).__name__ != IMAGE_ARCHITECTURE:
      raise RuntimeError(f'vLLM runs {type(runner.model).__name__} with multimodal={runner.is_multimodal_model}; '
                         f'expected {IMAGE_ARCHITECTURE} with the multimodal path on')
    # The KV sizing in layouts.py assumes this many attention ranks and this page size.
    ranks = runner.vllm_config.sharding_config.total_dp_size
    page = runner.cache_config.block_size
    want_page = layouts.kv_page_tokens(int(values['MAX_TARGET']), layout['max_num_seqs'])
    if ranks != layout['attention_ranks'] or page != want_page:
      raise RuntimeError(f'vLLM has {ranks} attention ranks and {page}-token KV pages; layouts.py assumes '
                         f"{layout['attention_ranks']} and {want_page}")
    print(f'VERO_RL_TRACE rollout init done, multimodal runner on, attention_ranks={ranks} kv_page_tokens={page}',
          flush=True)
    return out
  maxtext_vllm_rollout.MaxTextVllmRollout.__init__ = rollout

  # Phase markers and the image checks on the first calls.
  import time  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel
  generate = maxtext_vllm_rollout.MaxTextVllmRollout.generate
  calls = [0]

  @functools.wraps(generate)
  def traced_generate(self, prompts, rollout_config, images=None, **kwargs):
    calls[0] += 1
    if images is None:
      raise RuntimeError('a rollout call without images: every prompt of this pool has one')
    t0 = time.time()
    out = generate(self, prompts, rollout_config, images=images, **kwargs)
    # The encoder trains, so the learner must get each sequence's pixels ([n, 1, H, W, 3] uint8) and run the encoder
    # in its loss; encoder features here would leave the encoder without a gradient.
    learner = np.asarray(out.images) if out.images is not None else None
    if learner is None or learner.ndim != 5 or learner.dtype != np.uint8 or len(learner) != len(out.tokens):
      raise RuntimeError(f'the learner\'s image input is {None if learner is None else (learner.shape, learner.dtype)}; '
                         'a trained encoder needs uint8 pixels, one image per sequence')
    if calls[0] <= 3:
      lengths = [len(t) for t in out.tokens]
      print(f'VERO_RL_TRACE generate #{calls[0]} sequences={len(prompts)} seconds={time.time() - t0:.1f} '
            f'completion_tokens mean={np.mean(lengths):.0f} max={max(lengths)} '
            f'at_cap={np.mean([n >= rollout_config.max_tokens_to_generate for n in lengths]):.3f} '
            f'learner_images={tuple(learner.shape)} vision_refreshes={self._vision.refreshes}', flush=True)   # pylint: disable=protected-access
    return out
  maxtext_vllm_rollout.MaxTextVllmRollout.generate = traced_generate

  # Rollout ownership rewrites RLEngine.generate and get_old_per_token_logps from their source, so it goes first:
  # with offload on, tunix calls rollout.update_params(nnx.state(None)) around every rollout, an empty state that
  # the strict sync above rejects (vLLM owns its weights; only sync_weights may write them).
  import gemma_rollout_ownership  # pylint: disable=import-outside-toplevel
  gemma_rollout_ownership.install(rl_cluster_lib.RLEngine, run_dir)
  import gemma_split_train_step  # pylint: disable=import-outside-toplevel
  gemma_split_train_step.install()
  import gemma_serial_residency  # pylint: disable=import-outside-toplevel
  gemma_serial_residency.install(rl_cluster_lib, rl_learner, run_dir)

  from absl import app  # pylint: disable=import-outside-toplevel
  argv = [sys.argv[0], str(resolved)] + layouts.command_args(acc, int(values['MAX_TARGET']))
  print('VERO_RL_ARGV ' + ' '.join(argv), flush=True)
  app.run(train_rl.main, argv=argv)


if __name__ == '__main__':
  main()
