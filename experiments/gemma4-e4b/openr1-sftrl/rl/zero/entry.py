#!/usr/bin/env python3
"""Gemma 4 E4B RL-Zero worker entry (one process per TPU host): fills the recipe, installs the patches the run needs,
checks the resolved config, and runs MaxText's train_rl. Adapted from the OLMicro RL entry
(experiments/olmicro/label-budget/rl/entry.py) on the same runtime (tpu-parity host_setup.sh: MaxText fork 543a9ca8 +
the chunked-logprob port, vLLM 0ba2aa35, tpu-inference 0.0.0.post2, the tunix fork).

What it changes, and why (each one is checked or logged):
  - jax.distributed.initialize() first thing on a multi-host slice (MaxText's train_rl.main initializes the JAX backend
    in print_system_information before any distributed init could run; recipe skip_jax_distributed_system: true, as in
    the Gemma 4 26B GRPO on v5p), MAXTEXT_VLLM_GLOBAL_MESH=1 (the tpu-inference worker resolves the global sampler
    device ids) and NUM_PRECOMPILE_WORKERS=1; the run stops before training unless JAX sees the layout's process and
    device counts, and unless the tunix tree places host-replicated RL batches with shard_input(host_replicated=True)
    (without it every host's full batch is read as its local slice: the 26B GRPO's gemma_shard_input_fix.py);
  - tunix DAPOConfig.advantage_estimator = "drgrpo": group mean-centering without std normalization (the OLMicro RL-Zero
    recipe); train_rl does not expose the estimator;
  - tunix RLTrainingConfig.compute_logps_chunk_size = LOGPS_CHUNK (default 1024 tokens): log-probabilities in sequence
    chunks through the adapter's skip_lm_head / compute_final_logits, so no full-vocabulary logits tensor is built
    (E4B's vocabulary is 262,144: one 17,408-token sequence of fp32 logits is 18 GB);
  - the vLLM rollout: engine dtype bf16 (train_rl copies weight_dtype=float32 into the engine otherwise), raw logprobs
    (the sampler/trainer mismatch metrics compare raw logps at T=1), stop on <eos> (id 1) only;
  - the persistent XLA compilation cache at JAX_CACHE (this region's bucket, one folder per layout), set before anything
    can compile: JAX's cache directory is fixed by the first compile, MaxText's jax_cache_dir (recipe) and tpu-inference's
    VLLM_XLA_CACHE_PATH (its CompilationManager sets jax_compilation_cache_dir again) are pointed at the same path, and
    the check requires the recipe's value. JAX writes entries from process 0 only and every process reads them; with the
    default jax_compilation_cache_max_size (-1) reads take no lock and write nothing, and a failed read or write is a
    warning, not an error. E4B_RL_TRACE lines carry the running hit count (jax.monitoring events).
The 26B GRPO's memory guards (bounded init, serial residency, split train step, safe transfer) are not ported: E4B's
fp32 trainer state is ~7.5 GB per chip on a v5p-32, and the smoke test decides whether any is needed.

Env: E4B_RL_RECIPE (recipe.yml), E4B_RL_VALUES (JSON of ${KEY} -> value), E4B_RL_LAYOUT (accelerator),
     E4B_RL_RUN_DIR (resolved config and audit files).
"""
import dataclasses
import functools
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EOS_ID = 1          # Gemma 4 <eos> (tokenizer_config eos_token, config eos_token_id)


def fill(text, values):
  out = re.sub(r'\$\{([A-Z_]+)\}', lambda m: str(values[m.group(1)]), text)
  left = re.findall(r'\$\{[A-Z_]+\}', out)
  if left:
    raise ValueError(f'unfilled recipe values: {left}')
  return out


def check(config, layout, values):
  """The resolved trainer config must match the recipe and layout; RL fields may live in nested sub-configs."""
  expected = dict(model_name='gemma4-e4b', scan_layers=False, packing=False, pure_nnx_decoder=True, batch_size=32,
                  num_batches=int(values['NUM_BATCHES']), max_prefill_predict_length=1024,
                  max_target_length=int(values['MAX_TARGET']), rollout_micro_batch_size=32,
                  learning_rate=1e-6, adam_weight_decay=0.0, weight_dtype='float32', mu_dtype='float32',
                  grad_dtype='float32', dtype='bfloat16', decode_sampling_temperature=1.0, decode_sampling_nucleus_p=1.0,
                  use_weight_converter=False, ici_fsdp_parallelism=layout['fsdp'], ici_tensor_parallelism=layout['tp'],
                  rl_offload_to_cpu=layout['offload'], enable_dp_attention=layout['dp_attention'],
                  skip_jax_distributed_system=True, use_pathways=False, vllm_num_gpu_blocks_override=108000)
  if layout.get('split_axes'):   # the v6e-32 trainer mesh (16 x 2 on a 4 x 8 topology)
    expected['allow_split_physical_axes'] = True
  expected['hbm_utilization_vllm'] = layout.get('hbm', 0.4)   # recipe 0.4 unless the layout overrides it (v6e-32)
  bad = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
  nested = dict(train_micro_batch_size=layout['micro'], rollout_data_parallelism=layout['rollout_dp'],
                rollout_tensor_parallelism=layout['rollout_tp'], rollout_expert_parallelism=layout['rollout_ep'],
                max_num_seqs=layout['max_num_seqs'])
  for k, v in nested.items():
    found = [d[k] for d in (config, config.get('dataset') or {}, config.get('cluster') or {}) if k in d]
    if not found:   # the pinned schema has every one of these; a missing field means an unexpected tree
      bad[k] = ('missing from the resolved config', v)
    elif any(x != v for x in found):
      bad[k] = (found, v)
  rl = config.get('rl') or {}
  rl_expected = dict(learner='dapo', num_generations=8, num_iterations=1, grpo_beta=0.0, grpo_epsilon=0.2,
                     epsilon_high=0.272, loss_agg_mode='token-mean', mini_batch_size=32, dynamic_sampling=True,
                     overlong_buffer_length=0, return_rollout_logprobs=True)
  bad.update({f'rl.{k}': (rl.get(k), v) for k, v in rl_expected.items() if rl.get(k) != v})
  paths = [('load_parameters_path', values['BASE_CKPT']), ('base_output_directory', values['OUTPUT'])]
  if values['JAX_CACHE']:
    paths.append(('jax_cache_dir', values['JAX_CACHE']))
  elif config.get('jax_cache_dir'):   # cache off: MaxText must not set a directory either
    bad['jax_cache_dir'] = (config.get('jax_cache_dir'), '')
  for key, want in paths:
    if str(config.get(key)).rstrip('/') != want.rstrip('/') or not want.startswith(f"gs://{values['BUCKET']}/"):
      bad[key] = (config.get(key), want)
  if bad:
    raise ValueError(f'resolved config differs from the recipe: {bad}')


def main():
  import layouts  # pylint: disable=import-outside-toplevel
  values = json.loads(os.environ['E4B_RL_VALUES'])
  acc = os.environ['E4B_RL_LAYOUT']
  layout = layouts.LAYOUTS[acc]
  cache = values['JAX_CACHE']   # '' turns the persistent cache off (rl_host.sh), e.g. if the cache prefix is unhealthy
  if cache and not cache.startswith(f"gs://{values['BUCKET']}/"):   # the run's own regional bucket only
    raise ValueError(f"JAX_CACHE {cache} is not in gs://{values['BUCKET']}/")
  # Every reader of the cache path gets the same value before JAX is imported: JAX's flag default (read at import),
  # MaxText (the recipe's jax_cache_dir, and M_JAX_CACHE_DIR for any config whose yaml carries the key; train_rl's
  # inference/vllm.yml loads have no raw key, so MaxText skips set_cache_dir for them) and tpu-inference's
  # VLLM_XLA_CACHE_PATH (vllm.envs reads it lazily; its CompilationManager sets jax_compilation_cache_dir again).
  os.environ['JAX_COMPILATION_CACHE_DIR'] = cache
  os.environ['M_JAX_CACHE_DIR'] = cache
  os.environ['VLLM_XLA_CACHE_PATH'] = cache
  if not cache:
    os.environ['VLLM_DISABLE_COMPILE_CACHE'] = '1'
  import jax  # pylint: disable=import-outside-toplevel
  jax.config.update('jax_enable_compilation_cache', bool(cache))
  jax.config.update('jax_compilation_cache_dir', cache or None)
  # A host that misses while another hits compiles for itself; with binary sharing on, it would wait for process 0 to
  # publish a binary that a hitting process 0 never sends (Codex c20261205-181024). Eviction off: readers take no lock
  # and write nothing. Cache errors stay warnings.
  jax.config.update('jax_share_binary_between_hosts', False)
  jax.config.update('jax_compilation_cache_max_size', -1)
  jax.config.update('jax_raise_persistent_cache_errors', False)
  import threading  # pylint: disable=import-outside-toplevel
  stats_lock = threading.Lock()
  cache_stats = dict(requests=0, hits=0, saved=0.0)

  def on_event(event, **_):
    if event in ('/jax/compilation_cache/compile_requests_use_cache', '/jax/compilation_cache/cache_hits'):
      with stats_lock:
        cache_stats['requests' if event.endswith('use_cache') else 'hits'] += 1

  def on_duration(event, duration, **_):
    if event == '/jax/compilation_cache/compile_time_saved_sec':
      with stats_lock:
        cache_stats['saved'] += duration
  jax.monitoring.register_event_listener(on_event)
  jax.monitoring.register_event_duration_secs_listener(on_duration)

  def cache_line():
    with stats_lock:
      line = f"cache_hits={cache_stats['hits']}/{cache_stats['requests']} saved={cache_stats['saved']:.0f}s"
    try:   # JAX-private: whether the persistent cache object exists (None until the first lookup, or if init failed)
      from jax._src import compilation_cache as jcc  # pylint: disable=import-outside-toplevel
      missing = object()
      live_cache = getattr(jcc, '_cache', missing)
      line += ' cache_init=' + ('unknown' if live_cache is missing else 'no' if live_cache is None else 'yes')
    except Exception:  # pylint: disable=broad-except
      line += ' cache_init=unknown'
    live = jax.config.jax_compilation_cache_dir or ''
    return line if live == cache else f'{line} CACHE_DIR_CHANGED={live}'
  print(f'E4B_RL jax_compilation_cache_dir={cache or "off"}', flush=True)
  if layout['hosts'] > 1:   # before anything can initialize the JAX backend
    os.environ['MAXTEXT_VLLM_GLOBAL_MESH'] = '1'
    os.environ['NUM_PRECOMPILE_WORKERS'] = '1'
    jax.distributed.initialize(initialization_timeout=600)
    print(f'E4B_RL distributed process {jax.process_index()} of {jax.process_count()}', flush=True)
  run_dir = Path(os.environ['E4B_RL_RUN_DIR'])
  run_dir.mkdir(parents=True, exist_ok=True)
  resolved = run_dir / 'recipe.resolved.yml'
  resolved.write_text(fill(Path(os.environ['E4B_RL_RECIPE']).read_text(), values))
  os.environ.setdefault('NEW_MODEL_DESIGN', '1')
  os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

  # transformers 5.15.1 moves Gemma 4's global_head_dim (512) into per_layer_config and drops the attribute, and
  # tpu-inference sizes the full-attention KV caches from getattr(text_config, 'global_head_dim') or the base head_dim
  # (256): the 4 global layers would get 256-wide caches against MaxText's 512-wide K/V (Codex c20261203-193832). Put
  # the attribute back from the first full-attention layer's config. (vLLM's own head_dim read is allowed by
  # allow_global_per_layer_attribute_access in the staged config.json.)
  from transformers.models.gemma4 import configuration_gemma4  # pylint: disable=import-outside-toplevel
  text_init = configuration_gemma4.Gemma4TextConfig.__init__

  @functools.wraps(text_init)
  def gemma4_text_init(self, *args, **kwargs):
    text_init(self, *args, **kwargs)
    if 'global_head_dim' not in self.__dict__:
      layers = getattr(self, 'per_layer_config', None)
      kinds = self.__dict__.get('layer_types') or []
      full = [i for i, k in enumerate(kinds) if k == 'full_attention']
      if layers and full:
        self.__dict__['global_head_dim'] = layers[full[0]].head_dim
  configuration_gemma4.Gemma4TextConfig.__init__ = gemma4_text_init
  from transformers import AutoConfig  # pylint: disable=import-outside-toplevel
  probe = AutoConfig.from_pretrained(values['TOKENIZER']).get_text_config()
  if probe.__dict__.get('global_head_dim') != 512 or probe.head_dim != 256 or probe.num_key_value_heads != 2:
    raise RuntimeError(f"Gemma 4 E4B text config: global_head_dim={probe.__dict__.get('global_head_dim')} "
                       f'head_dim={probe.head_dim} kv_heads={probe.num_key_value_heads}; expected 512 / 256 / 2')
  print('E4B_RL text_config global_head_dim=512 head_dim=256 kv_heads=2', flush=True)

  from tunix.rl.grpo import dapo_learner  # pylint: disable=import-outside-toplevel
  original_post_init = dapo_learner.DAPOConfig.__post_init__

  def drgrpo_post_init(self):
    self.advantage_estimator = 'drgrpo'
    original_post_init(self)
    if self.advantage_estimator != 'drgrpo':
      raise RuntimeError(f'advantage estimator reset to {self.advantage_estimator}')
    print(f'E4B_RL advantage_estimator={self.advantage_estimator} beta={self.beta} '
          f'epsilon={self.epsilon}/{self.epsilon_high}', flush=True)
  dapo_learner.DAPOConfig.__post_init__ = drgrpo_post_init

  chunk = int(values.get('LOGPS_CHUNK', 1024))
  if chunk <= 0:   # tunix uses skip_lm_head only for a positive chunk; 0 would bring back the full logits tensor
    raise ValueError(f'LOGPS_CHUNK must be positive, got {chunk}')
  from tunix.rl import rl_cluster as rl_cluster_lib  # pylint: disable=import-outside-toplevel
  training_init = rl_cluster_lib.RLTrainingConfig.__init__

  @functools.wraps(training_init)
  def chunked_training_init(self, *args, **kwargs):
    kwargs.setdefault('compute_logps_chunk_size', chunk)
    training_init(self, *args, **kwargs)
    if self.compute_logps_chunk_size != chunk:
      raise RuntimeError(f'compute_logps_chunk_size={self.compute_logps_chunk_size}, expected {chunk}')
    print(f'E4B_RL compute_logps_chunk_size={self.compute_logps_chunk_size}', flush=True)
  rl_cluster_lib.RLTrainingConfig.__init__ = chunked_training_init
  if layout['hosts'] > 1:
    import inspect  # pylint: disable=import-outside-toplevel
    from tunix.rl import trainer as rl_trainer  # pylint: disable=import-outside-toplevel
    from tunix.sft import sharding_utils  # pylint: disable=import-outside-toplevel
    if ('host_replicated' not in inspect.signature(sharding_utils.shard_input).parameters
        or getattr(rl_trainer.Trainer, 'host_replicated_inputs', False) is not True):
      raise RuntimeError('tunix tree without host-replicated RL batch placement; multi-host RL would mix hosts\' rows')
    print('E4B_RL host_replicated_inputs=True', flush=True)
  from maxtext.integration.tunix import tunix_adapter  # pylint: disable=import-outside-toplevel
  if not hasattr(tunix_adapter.TunixMaxTextAdapter, 'compute_final_logits'):
    raise RuntimeError('MaxText tree without the chunked log-probability port (skip_lm_head / compute_final_logits)')

  from maxtext.trainers.post_train.rl import train_rl  # pylint: disable=import-outside-toplevel
  original_setup = train_rl.model_creation_utils.setup_configs_and_devices

  @functools.wraps(original_setup)
  def setup(*args, **kwargs):
    result = original_setup(*args, **kwargs)
    import jax  # pylint: disable=import-outside-toplevel
    topo = (jax.process_count(), jax.device_count())
    print(f'E4B_RL topology processes={topo[0]} devices={topo[1]} local={jax.local_device_count()} '
          f'process_index={jax.process_index()}', flush=True)
    if topo != (layout['hosts'], layout['devices']):
      raise RuntimeError(f'JAX sees {topo[0]} processes and {topo[1]} devices; layout {acc} needs '
                         f'{layout["hosts"]} and {layout["devices"]}')
    trainer, sampler = result[0], result[1]
    config = trainer.model_dump()
    (run_dir / 'resolved-trainer.json').write_text(json.dumps(config, default=str, indent=1) + '\n')
    (run_dir / 'resolved-sampler.json').write_text(json.dumps(sampler.model_dump(), default=str, indent=1) + '\n')
    check(config, layout, values)
    print(f'E4B_RL_CONFIG_OK layout={acc} {cache_line()}', flush=True)
    return result
  train_rl.model_creation_utils.setup_configs_and_devices = setup

  from maxtext.integration.vllm import maxtext_vllm_rollout  # pylint: disable=import-outside-toplevel
  rollout_init = maxtext_vllm_rollout.MaxTextVllmRollout.__init__

  @functools.wraps(rollout_init)
  def rollout(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config, cache_config_or_size=None):
    sampling = dict(rollout_config.rollout_vllm_sampling_kwargs or {}, stop_token_ids=[EOS_ID])
    engine = dict(rollout_config.rollout_vllm_kwargs or {}, dtype='bfloat16')
    rollout_config = dataclasses.replace(rollout_config, rollout_vllm_logprobs_mode='raw_logprobs',
                                         rollout_vllm_sampling_kwargs=sampling, rollout_vllm_kwargs=engine)
    print(f'E4B_RL rollout stop_token_ids={sampling["stop_token_ids"]} engine_dtype={engine["dtype"]}', flush=True)
    out = rollout_init(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config,
                       cache_config_or_size=cache_config_or_size)
    print(f'E4B_RL_TRACE rollout init done {cache_line()}', flush=True)
    return out
  maxtext_vllm_rollout.MaxTextVllmRollout.__init__ = rollout

  # Phase markers (first 3 calls of each), to place a device halt after vLLM warm-up (smoke 2026-12-04: a TensorCore
  # assertion on one worker 0.3 s after warm-up, before any training log line)
  import time  # pylint: disable=import-outside-toplevel
  from tunix.generate import vllm_sampler  # pylint: disable=import-outside-toplevel

  def trace(cls, name, label):
    fn = getattr(cls, name)
    calls = [0]

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
      calls[0] += 1
      show = calls[0] <= 3
      t0 = time.time()
      if show:
        print(f'E4B_RL_TRACE {label} #{calls[0]} start {cache_line()}', flush=True)
      result = fn(*args, **kwargs)
      if show:
        print(f'E4B_RL_TRACE {label} #{calls[0]} end {time.time() - t0:.1f}s {cache_line()}', flush=True)
      return result
    setattr(cls, name, wrapped)
  trace(maxtext_vllm_rollout.MaxTextVllmRollout, 'update_params', 'rollout.update_params')
  trace(maxtext_vllm_rollout.MaxTextVllmSampler, 'update_params', 'sampler.update_params')
  trace(vllm_sampler.VllmSampler, '__call__', 'sampler.generate')

  from absl import app  # pylint: disable=import-outside-toplevel
  argv = [sys.argv[0], str(resolved)] + layouts.command_args(acc)
  print('E4B_RL_ARGV ' + ' '.join(argv), flush=True)
  app.run(train_rl.main, argv=argv)


if __name__ == '__main__':
  main()
