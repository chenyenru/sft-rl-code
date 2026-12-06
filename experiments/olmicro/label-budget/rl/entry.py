#!/usr/bin/env python3
"""OLMicro-2.7B RL worker entry (one process per TPU host): fills the recipe, installs the few patches the run needs,
checks the resolved config, and runs MaxText's train_rl.

What it changes, and why (each one is checked or logged):
  - transformers_plugin.register_config(): vLLM parses the checkpoint's config.json (model_type "olmicro");
  - tunix DAPOConfig.advantage_estimator = "drgrpo": group mean-centering without std normalization, the OLMicro /
    Olmo 3 recipe ("no std normalization"); train_rl does not expose the estimator;
  - the vLLM rollout: engine dtype bf16 (train_rl copies weight_dtype=float32 into the engine otherwise), raw logprobs
    (the sampler/trainer mismatch metrics compare raw logps at T=1), stop on <|endoftext|> (100257) only;
  - packing must be off (RLConfig does not run the olmicro guards; tpu-parity RESULTS.md follow-ups);
  - tunix RLTrainingConfig.compute_logps_chunk_size = LOGPS_CHUNK (default 1024 tokens): log-probabilities in sequence
    chunks through the adapter's skip_lm_head / compute_final_logits (ported from upstream MaxText 02df2579 into the
    fork), so no full-vocabulary logits tensor is built (smoke attempt 3: 31.69 GB of HLO temporaries on a 31.24 GB
    chip); train_rl does not expose the setting.
  - multi-host layouts (v6e-32): jax.distributed.initialize() first thing (MaxText's train_rl.main initializes the JAX
    backend in print_system_information before its own distributed init could run), MAXTEXT_VLLM_GLOBAL_MESH=1 (the
    tpu-inference worker resolves the 32 global sampler device ids and keeps the controllers' dispatch order) and
    NUM_PRECOMPILE_WORKERS=1, as in the 2026-09/10 multi-host Gemma GRPO launches; the run stops before training unless
    JAX sees the layout's process and device counts and the tunix tree places host-replicated RL batches with shard_input(host_replicated=True) (without it every host's
    full rollout batch is read as its local slice, which scored other hosts' completions in the 2026-10 Gemma GRPO on
    v5p-64, gemma_shard_input_fix.py).
The Gemma DAPO entry's 26B-A4B memory guards (bounded init, serial residency, safe transfer, kernel contract) are not
ported: they target a 26B MoE on v5p, and a smoke test on this model decides whether any is needed.

Env: OLMICRO_RL_RECIPE (recipe.yml), OLMICRO_RL_VALUES (JSON of ${KEY} -> value), OLMICRO_RL_LAYOUT (accelerator),
     OLMICRO_RL_RUN_DIR (resolved config and audit files), OLMICRO_PROMPTS_DIR (data/prompts).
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
EOS_ID = 100257


def fill(text, values):
  out = re.sub(r'\$\{([A-Z_]+)\}', lambda m: str(values[m.group(1)]), text)
  left = re.findall(r'\$\{[A-Z_]+\}', out)
  if left:
    raise ValueError(f'unfilled recipe values: {left}')
  return out


def check(config, layout, values):
  # pure_nnx_decoder: the chunked log-probability head runs only on the NNX decoder (the Linen bridge advances RNG
  # counters inside tunix's rematerialized scan; Codex 2026-12-03)
  expected = dict(model_name='olmicro-2.7b', scan_layers=False, packing=False, pure_nnx_decoder=True, batch_size=32,
                  num_batches=int(values['NUM_BATCHES']), max_prefill_predict_length=1024,
                  max_target_length=int(values['MAX_TARGET']), rollout_micro_batch_size=32,
                  learning_rate=1e-6, adam_weight_decay=0.0, weight_dtype='float32', mu_dtype='float32',
                  grad_dtype='float32', dtype='bfloat16', decode_sampling_temperature=1.0, decode_sampling_nucleus_p=1.0,
                  use_weight_converter=False, ici_fsdp_parallelism=layout['fsdp'], ici_tensor_parallelism=layout['tp'],
                  rl_offload_to_cpu=layout['offload'], enable_dp_attention=layout.get('dp_attention', False),
                  skip_jax_distributed_system=layout['hosts'] == 1)
  bad = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
  if layout['hosts'] > 1:
    # RL fields live in nested sub-configs (dataset, cluster) of the dump; a key not found is reported, not fatal
    nested = dict(train_micro_batch_size=layout['micro'], rollout_data_parallelism=layout['rollout_dp'],
                  rollout_tensor_parallelism=layout['rollout_tp'], rollout_expert_parallelism=layout.get('rollout_ep', 1))
    for k, v in nested.items():
      found = [d[k] for d in (config, config.get('dataset') or {}, config.get('cluster') or {}) if k in d]
      if not found:
        print(f'OLMICRO_RL check: {k} not in the resolved config dump', flush=True)
      elif any(x != v for x in found):
        bad[k] = (found, v)
  rl = config.get('rl') or {}
  rl_expected = dict(learner='dapo', num_generations=8, num_iterations=1, grpo_epsilon=0.2, epsilon_high=0.272,
                     loss_agg_mode='token-mean', mini_batch_size=32, dynamic_sampling=True, overlong_buffer_length=0,
                     return_rollout_logprobs=True)
  bad.update({f'rl.{k}': (rl.get(k), v) for k, v in rl_expected.items() if rl.get(k) != v})
  for key in ('load_parameters_path', 'base_output_directory'):
    if not str(config.get(key)).startswith(f"gs://{values['BUCKET']}/"):
      bad[key] = (config.get(key), f"gs://{values['BUCKET']}/...")
  if bad:
    raise ValueError(f'resolved config differs from the recipe: {bad}')


def main():
  import layouts  # pylint: disable=import-outside-toplevel
  values = json.loads(os.environ['OLMICRO_RL_VALUES'])
  acc = os.environ['OLMICRO_RL_LAYOUT']
  layout = layouts.LAYOUTS[acc]
  if layout['hosts'] > 1:   # before anything can initialize the JAX backend
    os.environ['MAXTEXT_VLLM_GLOBAL_MESH'] = '1'
    os.environ['NUM_PRECOMPILE_WORKERS'] = '1'
    import jax  # pylint: disable=import-outside-toplevel
    jax.distributed.initialize(initialization_timeout=600)
    print(f'OLMICRO_RL distributed process {jax.process_index()} of {jax.process_count()}', flush=True)
  run_dir = Path(os.environ['OLMICRO_RL_RUN_DIR'])
  run_dir.mkdir(parents=True, exist_ok=True)
  resolved = run_dir / 'recipe.resolved.yml'
  resolved.write_text(fill(Path(os.environ['OLMICRO_RL_RECIPE']).read_text(), values))
  os.environ.setdefault('NEW_MODEL_DESIGN', '1')
  os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

  import transformers_plugin  # pylint: disable=import-outside-toplevel
  transformers_plugin.register_config()
  from tunix.rl.grpo import dapo_learner  # pylint: disable=import-outside-toplevel
  original_post_init = dapo_learner.DAPOConfig.__post_init__

  def drgrpo_post_init(self):
    self.advantage_estimator = 'drgrpo'
    original_post_init(self)
    if self.advantage_estimator != 'drgrpo':
      raise RuntimeError(f'advantage estimator reset to {self.advantage_estimator}')
    print(f'OLMICRO_RL advantage_estimator={self.advantage_estimator} beta={self.beta} '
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
    print(f'OLMICRO_RL compute_logps_chunk_size={self.compute_logps_chunk_size}', flush=True)
  rl_cluster_lib.RLTrainingConfig.__init__ = chunked_training_init
  if layout['hosts'] > 1:
    import inspect  # pylint: disable=import-outside-toplevel
    from tunix.rl import trainer as rl_trainer  # pylint: disable=import-outside-toplevel
    from tunix.sft import sharding_utils  # pylint: disable=import-outside-toplevel
    if ('host_replicated' not in inspect.signature(sharding_utils.shard_input).parameters
        or getattr(rl_trainer.Trainer, 'host_replicated_inputs', False) is not True):
      raise RuntimeError('tunix tree without host-replicated RL batch placement; multi-host RL would mix hosts\' rows')
    print('OLMICRO_RL host_replicated_inputs=True', flush=True)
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
    print(f'OLMICRO_RL topology processes={topo[0]} devices={topo[1]} local={jax.local_device_count()} '
          f'process_index={jax.process_index()}', flush=True)
    if topo != (layout['hosts'], layout['devices']):
      raise RuntimeError(f'JAX sees {topo[0]} processes and {topo[1]} devices; layout {acc} needs '
                         f'{layout["hosts"]} and {layout["devices"]}')
    trainer, sampler = result[0], result[1]
    config = trainer.model_dump()
    (run_dir / 'resolved-trainer.json').write_text(json.dumps(config, default=str, indent=1) + '\n')
    (run_dir / 'resolved-sampler.json').write_text(json.dumps(sampler.model_dump(), default=str, indent=1) + '\n')
    check(config, layout, values)
    print(f'OLMICRO_RL_CONFIG_OK layout={acc}', flush=True)
    return result
  train_rl.model_creation_utils.setup_configs_and_devices = setup

  from maxtext.integration.vllm import maxtext_vllm_rollout  # pylint: disable=import-outside-toplevel
  rollout_init = maxtext_vllm_rollout.MaxTextVllmRollout.__init__

  @functools.wraps(rollout_init)
  def rollout(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config, cache_config_or_size=None):
    sampling = dict(rollout_config.rollout_vllm_sampling_kwargs or {}, stop_token_ids=[EOS_ID])
    engine = dict(rollout_config.rollout_vllm_kwargs or {}, dtype='bfloat16')
    if layout.get('block_size'):   # an explicit page size (layouts.py block_size): tpu-inference's default is 16 above 8K
      engine['block_size'] = int(layout['block_size'])
    rollout_config = dataclasses.replace(rollout_config, rollout_vllm_logprobs_mode='raw_logprobs',
                                         rollout_vllm_sampling_kwargs=sampling, rollout_vllm_kwargs=engine)
    print(f'OLMICRO_RL rollout stop_token_ids={sampling["stop_token_ids"]} engine_dtype={engine["dtype"]} '
          f'block_size={engine.get("block_size")}', flush=True)
    return rollout_init(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config,
                        cache_config_or_size=cache_config_or_size)
  maxtext_vllm_rollout.MaxTextVllmRollout.__init__ = rollout

  # Compact GDN cache sizing (tpu-inference KVCacheManager._maybe_set_compact_mamba_num_blocks_override) sets
  # num_gpu_blocks_override from each host's measured free HBM; on several hosts slightly different readings give
  # different block counts and so different allocation programs, and a chip halts (E4B RL-Zero smoke 2026-12-04, as the
  # 26B GRPO before). On multi-host, every host sizes from the same reading: the most used and the smallest limit per
  # device over all hosts (one allgather, made by every host in that call at engine start).
  if layout['hosts'] > 1:
    from tpu_inference.runner import kv_cache_manager as tpu_kv  # pylint: disable=import-outside-toplevel
    compact = tpu_kv.KVCacheManager._maybe_set_compact_mamba_num_blocks_override  # pylint: disable=protected-access

    @functools.wraps(compact)
    def compact_same_on_all_hosts(self, *a, **k):
      import numpy as np  # pylint: disable=import-outside-toplevel
      from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
      original_usage = tpu_kv.utils.hbm_usage_bytes
      failed = []

      def usage(devices):
        devices = list(devices)
        try:   # every host joins the allgather, with a status, even when its own reading fails
          local = original_usage(devices)
          mine = [1, -(-max(u for u, _ in local) // 1024), min(l for _, l in local) // 1024]   # KiB: fits int32
        except Exception as e:  # pylint: disable=broad-except
          local, mine = [], [0, 0, 0]
          failed.append(f'local reading: {e!r}')
        every = np.asarray(multihost_utils.process_allgather(np.array(mine, dtype=np.int32)))
        if every.ndim != 2 or (every[:, 0] != 1).any():
          failed.append(f'some host could not read HBM: {every.tolist()}')
          raise RuntimeError(failed[-1])
        used, limit = int(every[:, 1].max()) * 1024, int(every[:, 2].min()) * 1024
        print(f'OLMICRO_RL compact cache sizing from all {every.shape[0]} hosts: used {used} limit {limit} per device, '
              f'{len(devices)} devices', flush=True)
        # one reading per device the manager prices (the global mesh), not just this host's local chips
        return [(used, limit)] * len(devices)
      tpu_kv.utils.hbm_usage_bytes = usage
      try:
        out = compact(self, *a, **k)
      finally:
        tpu_kv.utils.hbm_usage_bytes = original_usage
      if failed:   # the manager swallows exceptions and falls back to per-host sizing: fail every host instead
        raise RuntimeError('compact cache sizing failed on some host: ' + '; '.join(failed))
      if getattr(self.runner.cache_config, 'num_gpu_blocks_override', None) is None:
        raise RuntimeError('compact cache sizing set no num_gpu_blocks_override (budget too small?); refusing per-host sizing')
      print(f'OLMICRO_RL compact cache sizing: num_gpu_blocks_override={self.runner.cache_config.num_gpu_blocks_override}',
            flush=True)
      return out
    tpu_kv.KVCacheManager._maybe_set_compact_mamba_num_blocks_override = compact_same_on_all_hosts  # pylint: disable=protected-access

  # Without offload, vLLM's KV/GDN cache (~7.5-8 GB of 31.24 per v6e chip at hbm 0.30) stays on the chips while the
  # trainer runs: tunix frees it only inside the weight sync (VllmSampler.update_params: delete_kv_cache, sync,
  # reinitialize_kv_cache). The first TP4 v6e-32 train step then failed to load its program (XLA E0101, all 8 workers,
  # 2026-12-05 11:59Z). Free the cache, as that sync does (reset_prefix_cache, then delete_kv_cache), before trainer-side
  # work (update_actor, actor/ref log-probs) and reallocate it from its stored config before vLLM generates again; a
  # weight sync reallocates it itself. Only when actor and rollout use the same chips (their meshes differ in shape:
  # MaxText FSDP/TP vs vLLM's attention mesh); there tunix's async rollout (rl_learner can_enable_async_rollout, which
  # compares the Mesh objects and so turns it on) is turned off, so the producer thread finishes a batch's rollouts before
  # the trainer starts on it, the order a colocated layout needs anyway. A vLLM call during trainer work, or the reverse,
  # raises instead of racing. Settings (batch, LR, lengths, sampling) unchanged. (Codex c20261205-041031)
  import threading  # pylint: disable=import-outside-toplevel
  from tunix.rl import rl_learner  # pylint: disable=import-outside-toplevel
  kv_lock = threading.Lock()
  kv = {'freed': False, 'vllm': 0, 'trainer': 0}

  def same_chips(meshes):
    ids = [{d.id for d in meshes[r].devices.flat} for r in (rl_cluster_lib.Role.ACTOR, rl_cluster_lib.Role.ROLLOUT)]
    return ids[0] == ids[1]

  learner_init = rl_learner.RLLearner.__init__

  @functools.wraps(learner_init)
  def colocated_learner_init(self, *a, **k):
    learner_init(self, *a, **k)
    if same_chips(self.rl_engine.cluster_config.role_to_mesh):
      self.can_enable_async_rollout = False
    print(f'OLMICRO_RL can_enable_async_rollout={self.can_enable_async_rollout}', flush=True)
  rl_learner.RLLearner.__init__ = colocated_learner_init

  def engine(rollout):
    sampler = rollout._sampler  # pylint: disable=protected-access
    if sampler.llm is not None:
      return sampler.llm
    if sampler._driver is not None:  # pylint: disable=protected-access
      return sampler._driver.llm_engine  # pylint: disable=protected-access
    raise RuntimeError('vLLM sampler has neither llm nor driver; cannot free its KV cache')

  def mem(tag):   # diagnostics only: per-chip HBM in use / largest free block (GiB) on this host; never raises
    try:
      import jax  # pylint: disable=import-outside-toplevel
      cells = []
      for d in jax.local_devices():
        try:
          st = d.memory_stats() or {}
          f = lambda key: 'na' if st.get(key, -1) < 0 else f'{st[key] / 2**30:.2f}'
          cells.append(f'{d.id}:{f("bytes_in_use")}/{f("largest_free_block_bytes")}/{f("bytes_limit")}')
        except Exception as e:  # pylint: disable=broad-except
          cells.append(f'{d.id}:err {type(e).__name__}')
      print(f'OLMICRO_RL mem {tag}: chip:in_use/largest_free/limit GiB ' + ' '.join(cells), flush=True)
    except Exception as e:  # pylint: disable=broad-except
      try:
        print(f'OLMICRO_RL mem {tag}: readout failed: {e!r}', flush=True)
      except Exception:  # pylint: disable=broad-except
        pass

  def trainer_side(name):
    original = getattr(rl_cluster_lib.RLCluster, name)

    @functools.wraps(original)
    def wrapped(self, *a, **k):
      if not same_chips(self.cluster_config.role_to_mesh):   # disjoint meshes: tunix may overlap them; leave it be
        return original(self, *a, **k)
      freed = False
      with kv_lock:
        if kv['vllm']:
          raise RuntimeError(f'{name} while vLLM is generating; refusing to free its KV cache')
        if not kv['freed']:
          import jax  # pylint: disable=import-outside-toplevel
          try:
            llm = engine(self.rollout)
            llm.reset_prefix_cache()
            llm.collective_rpc('delete_kv_cache')
            jax.effects_barrier()
          except Exception as e:
            try:
              print(f'OLMICRO_RL kv free failed before {name}: {e!r}'[:300], flush=True)
            except Exception:  # pylint: disable=broad-except
              pass
            raise
          kv['freed'] = freed = True
        kv['trainer'] += 1
      try:
        if freed:
          print(f'OLMICRO_RL kv cache freed before {name}', flush=True)
          mem(f'after kv free ({name})')
        return original(self, *a, **k)
      except Exception:
        mem(f'at failure in {name}')
        raise
      finally:
        with kv_lock:
          kv['trainer'] -= 1
    setattr(rl_cluster_lib.RLCluster, name, wrapped)
  for name in ('update_actor', 'get_actor_per_token_logps', 'get_ref_per_token_logps'):
    trainer_side(name)

  rollout_generate = maxtext_vllm_rollout.MaxTextVllmRollout.generate

  @functools.wraps(rollout_generate)
  def generate(self, *a, **k):   # every vLLM generation (RLCluster.generate, DAPO regeneration, eval) comes here
    restored = False
    with kv_lock:
      if kv['trainer']:   # counted only on a colocated layout
        raise RuntimeError('vLLM generate during trainer-side work (eval inside update_actor?); the KV cache is freed')
      if kv['freed']:
        engine(self).collective_rpc('reinitialize_kv_cache')
        kv['freed'], restored = False, True
      kv['vllm'] += 1
    try:
      if restored:
        print('OLMICRO_RL kv cache reallocated before generate', flush=True)
      return rollout_generate(self, *a, **k)
    finally:
      with kv_lock:
        kv['vllm'] -= 1
  maxtext_vllm_rollout.MaxTextVllmRollout.generate = generate

  rollout_update = maxtext_vllm_rollout.MaxTextVllmRollout.update_params

  @functools.wraps(rollout_update)
  def update_params(self, *a, **k):   # the sync deletes (a no-op once freed) and reallocates the cache
    with kv_lock:
      if kv['vllm']:
        raise RuntimeError('weight sync while vLLM is generating; it would delete a live KV cache')
      out = rollout_update(self, *a, **k)
      kv['freed'] = False
    return out
  maxtext_vllm_rollout.MaxTextVllmRollout.update_params = update_params

  # tpu-inference's reinitialize_kv_cache (KVCacheManager.initialize_kv_cache) builds a new InputBatch when the cache
  # groups' block sizes differ from the engine's (the hybrid GDN cache) but, unlike TPUModelRunner.initialize_kv_cache,
  # does not then set its has_mamba_layers or size its mamba slot pools to the allocated block count: after every
  # weight sync the pools would follow the default estimate, not the compact block count. Redo those two steps.
  from tpu_inference.runner import kv_cache_manager as tpu_kvm  # pylint: disable=import-outside-toplevel
  kvm_reinit = tpu_kvm.KVCacheManager.reinitialize_kv_cache

  @functools.wraps(kvm_reinit)
  def reinit_with_mamba_pools(self, *a, **k):
    before = self.runner.input_batch
    out = kvm_reinit(self, *a, **k)
    batch = self.runner.input_batch
    if batch is not before:
      batch.has_mamba_layers = self.runner.kv_cache_config.has_mamba_layers
      if self.actual_mamba_num_blocks is not None:
        batch.init_mamba_pools(self.actual_mamba_num_blocks)
      print(f'OLMICRO_RL reinit input batch: has_mamba_layers={batch.has_mamba_layers} '
            f'mamba_blocks={self.actual_mamba_num_blocks}', flush=True)
    return out
  tpu_kvm.KVCacheManager.reinitialize_kv_cache = reinit_with_mamba_pools

  # vLLM is built from the base actor before the trainer restores an RL checkpoint, and train_rl resyncs the rollout
  # engine only inside its pre-training eval (num_test_batches > 0, 0 here): after a resume the first rollout would sample
  # from the base weights. Sync it from the (restored) actor right after the components are built (Codex 2026-12-04).
  original_create = train_rl.create_rl_components

  @functools.wraps(original_create)
  def create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs):
    out = original_create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs)
    trainer = out[0].actor_trainer   # with offload the cluster restores its own actor copy, not actor_model
    restored = int(getattr(trainer, 'train_steps', 0) or 0)
    if trainer_config.num_test_batches <= 0 and restored > 0:
      from flax import nnx  # pylint: disable=import-outside-toplevel
      out[0].rollout.update_params(nnx.state(trainer.model, nnx.Param))
      print(f'OLMICRO_RL rollout resynced from the restored actor (update {restored})', flush=True)
    return out
  train_rl.create_rl_components = create

  from absl import app  # pylint: disable=import-outside-toplevel
  argv = [sys.argv[0], str(resolved)] + layouts.command_args(acc)
  print('OLMICRO_RL_ARGV ' + ' '.join(argv), flush=True)
  app.run(train_rl.main, argv=argv)


if __name__ == '__main__':
  main()
