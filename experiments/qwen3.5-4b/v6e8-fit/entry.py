#!/usr/bin/env python3
"""Qwen3.5-4B v6e-8 fit smoke, RL worker entry (one TPU host): experiments/olmicro/rlzero-1.4b/entry.py (the
OLMicro-1.4B entry) with the changes below. Fills the recipe, installs the few patches the run needs, checks the resolved
config, and runs train_rl.

Changes from the OLMicro-1.4B entry, and why:
  - check(): model_name qwen3.5-4b; rl.mini_batch_size etc. unchanged (the same RL recipe);
  - EOS_ID 248044 (Qwen's <|endoftext|>, the base model's end of text; the 2026-10 Qwen3.5 GRPO runs stopped on it alone);
  - no transformers_plugin.register_config(): vLLM parses Qwen3.5's config.json (model_type qwen3_5) natively;
  - smoke measurements: each trainer-side call and each vLLM generate prints its wall time (QWEN_SMOKE time ...), and
    after train_rl returns every chip's peak HBM is printed (QWEN_SMOKE peak_hbm ...), for rl_host.sh's summary.

The OLMicro-1.4B entry's own notes follow (OLMicro-specific parts do not apply here).

Changes from label-budget/rl/entry.py, and why:
  - check(): model_name olmicro-1.4b;
  - after train_rl returns, the actor's update count is printed (OLMICRO_RL_UPDATES n, restored updates included), and
    rl_host.sh requires it to equal NUM_BATCHES: tunix ends without an error when the data runs out (Codex
    c20261205-205638); a resume whose restored count already reached NUM_BATCHES prints it and exits before training,
    since tunix would run one more step before checking its limit (Codex c20261205-213217).
  Since 2026-12-06 it also carries the 2.7B entry's resume fix, patch_restore_shardings() (copied unchanged).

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
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EOS_ID = 248044   # <|endoftext|> in Qwen/Qwen3.5-4B-Base's tokenizer (rl_host.sh checks it)


def fill(text, values):
  out = re.sub(r'\$\{([A-Z_]+)\}', lambda m: str(values[m.group(1)]), text)
  left = re.findall(r'\$\{[A-Z_]+\}', out)
  if left:
    raise ValueError(f'unfilled recipe values: {left}')
  return out


def check(config, layout, values):
  # pure_nnx_decoder: the chunked log-probability head runs only on the NNX decoder (the Linen bridge advances RNG
  # counters inside tunix's rematerialized scan; Codex 2026-12-03)
  expected = dict(model_name='qwen3.5-4b', scan_layers=False, packing=False, pure_nnx_decoder=True, batch_size=32,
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


def patch_restore_shardings():
  """Resume fix: restore the actor's optimizer state onto the live state's shardings when tunix's own targets repeat a
  size-1 mesh axis.

  tunix CheckpointManager.maybe_restore builds the optimizer-state restore target with _fix_sharding, which recomputes
  every leaf's sharding from its logical-axis metadata (nnx.get_named_sharding: a plain rule lookup per dimension, no
  de-duplication), only to give unsharded scalars a replicated sharding. On the OLMicro NNX decoder a kernel whose two
  dimensions map to rules that both list fsdp_transpose (e.g. embed_attn / gdn_head in post_train/rl.yml) gets a spec
  with fsdp_transpose twice, and jax rejects it: DuplicateSpecError on every resume (olmicro27b-rlzero-full-c1-16k,
  2026-12-06, all 8 workers). Training never builds that spec (MaxText's sharding drops the duplicate, and tunix's
  _shard_optimizer drops repeated size-1 axes), so fresh starts work. Same fix as openr1-sftrl sft/worker/run_sft.py
  (OLMicro SFT resumes, verified on TPU 2026-12-04). Only on that error, and only when every axis that any leaf's spec
  repeats has size 1 (a no-op for placement): each leaf keeps the NamedSharding it has in the live optimizer state, rank-0 leaves are
  replicated (as tunix does), and any other leaf without a NamedSharding raises. The checkpoint format and the values
  are unchanged; only the restore target's sharding differs.
  """
  import jax  # pylint: disable=import-outside-toplevel
  from tunix.sft import checkpoint_manager as tunix_checkpoint_manager  # pylint: disable=import-outside-toplevel
  original_fix_sharding = tunix_checkpoint_manager._fix_sharding  # pylint: disable=protected-access
  if getattr(original_fix_sharding, 'olmicro_live_targets', False):
    return

  def live_sharding_targets(state):
    leaves = jax.tree_util.tree_leaves(state)
    mesh = next((x.sharding.mesh for x in leaves if isinstance(getattr(x, 'sharding', None), jax.sharding.NamedSharding)),
                None)
    if mesh is None:
      return state
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def target(path, x):
      shd, shape = getattr(x, 'sharding', None), getattr(x, 'shape', ())
      if not isinstance(shd, jax.sharding.NamedSharding):
        if shape:   # only scalars may be replicated: a full tensor would land unsharded
          raise ValueError(f'optimizer-state leaf {jax.tree_util.keystr(path)} {shape} has no NamedSharding')
        shd = replicated
      return jax.ShapeDtypeStruct(shape, getattr(x, 'dtype', jax.numpy.asarray(x).dtype), sharding=shd)
    return jax.tree_util.tree_map_with_path(target, state)

  def repeated_axes(pspec):   # skips None and UNCONSTRAINED, as jax's own duplicate check does
    free = (None, jax.sharding.PartitionSpec.UNCONSTRAINED)
    axes = [a for d in pspec if not any(d is f for f in free) for a in (d if isinstance(d, tuple) else (d,))]
    return {a for a in axes if axes.count(a) > 1}

  def size_one_duplicates(e, state):
    """True when every mesh axis that any optimizer-state leaf's metadata spec repeats has size 1 (jax reports only the
    first bad leaf; a later leaf repeating a real axis must still fail, Codex c20261206-021857)."""
    pspec, mesh = getattr(e, 'pspec', None), getattr(e, 'mesh', None)
    if pspec is None or mesh is None or not repeated_axes(pspec):
      return False
    from flax import nnx  # pylint: disable=import-outside-toplevel
    sizes = dict(mesh.shape)
    specs = jax.tree_util.tree_leaves(nnx.get_partition_spec(state),
                                      is_leaf=lambda x: isinstance(x, jax.sharding.PartitionSpec))
    return all(sizes.get(a) == 1 for p in [pspec, *specs] if isinstance(p, jax.sharding.PartitionSpec)
               for a in repeated_axes(p))

  def fix_sharding(state):
    try:
      return original_fix_sharding(state)
    except Exception as e:  # pylint: disable=broad-except
      if type(e).__name__ != 'DuplicateSpecError' or not size_one_duplicates(e, state):
        raise
      print(f'OLMICRO_RL_RESTORE optimizer-state targets from live shardings (tunix metadata: {str(e)[:160]})',
            flush=True)
      return live_sharding_targets(state)
  fix_sharding.olmicro_live_targets = True
  tunix_checkpoint_manager._fix_sharding = fix_sharding  # pylint: disable=protected-access


def peak_hbm():
  """Every local chip's peak HBM in use since the process started (GiB), and the limit; diagnostics only, never raises."""
  try:
    import jax  # pylint: disable=import-outside-toplevel
    stats = [d.memory_stats() or {} for d in jax.local_devices()]
    peaks = [s.get('peak_bytes_in_use', 0) / 2**30 for s in stats]
    limit = min(s.get('bytes_limit', 0) for s in stats) / 2**30
    print(f'QWEN_SMOKE peak_hbm max={max(peaks):.2f}GiB limit={limit:.2f}GiB per_chip=' +
          ','.join(f'{x:.2f}' for x in peaks), flush=True)
  except Exception as e:  # pylint: disable=broad-except
    print(f'QWEN_SMOKE peak_hbm unavailable: {e!r}'[:200], flush=True)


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
  patch_restore_shardings()   # resume from an RL checkpoint (DuplicateSpecError in tunix's restore target)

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
    (run_dir / 'resolved-trainer.json').write_text(json.dumps(redacted(config), default=str, indent=1) + '\n')
    (run_dir / 'resolved-sampler.json').write_text(
        json.dumps(redacted(sampler.model_dump()), default=str, indent=1) + '\n')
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
        t0 = time.time()
        out = original(self, *a, **k)
        print(f'QWEN_SMOKE time {name} {time.time() - t0:.1f}s', flush=True)
        if name == 'update_actor':
          mem('after update_actor')
        return out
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
      t0 = time.time()
      out = rollout_generate(self, *a, **k)
      print(f'QWEN_SMOKE time generate {time.time() - t0:.1f}s', flush=True)
      return out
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
  built = {}

  @functools.wraps(original_create)
  def create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs):
    out = original_create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs)
    trainer = out[0].actor_trainer   # with offload the cluster restores its own actor copy, not actor_model
    built['trainer'] = trainer
    restored = int(getattr(trainer, 'train_steps', 0) or 0)
    if restored > int(values['NUM_BATCHES']):
      raise RuntimeError(f'restored update {restored} is past NUM_BATCHES {values["NUM_BATCHES"]}: another run\'s checkpoint?')
    if restored == int(values['NUM_BATCHES']):
      # a retry after the final checkpoint: tunix would run one more step before checking the limit (Codex
      # c20261205-213217); report the restored count and stop here
      print(f'OLMICRO_RL restored update {restored} >= NUM_BATCHES {values["NUM_BATCHES"]}: nothing left to train', flush=True)
      print(f'OLMICRO_RL_UPDATES {restored}', flush=True)
      sys.stdout.flush()
      sys.stderr.flush()
      os._exit(0)   # vLLM and JAX threads are up; a normal exit could wait on them
    if trainer_config.num_test_batches <= 0 and restored > 0:
      from flax import nnx  # pylint: disable=import-outside-toplevel
      out[0].rollout.update_params(nnx.state(trainer.model, nnx.Param))
      print(f'OLMICRO_RL rollout resynced from the restored actor (update {restored})', flush=True)
    return out
  train_rl.create_rl_components = create

  from absl import app  # pylint: disable=import-outside-toplevel
  argv = [sys.argv[0], str(resolved)] + layouts.command_args(acc)
  print('OLMICRO_RL_ARGV ' + ' '.join(argv), flush=True)

  def main_then_count(args):
    t0 = time.time()
    out = train_rl.main(args)
    print(f'QWEN_SMOKE train_rl_wall {time.time() - t0:.1f}s', flush=True)
    trainer = built.get('trainer')
    n = int(getattr(trainer, 'train_steps', -1)) if trainer is not None else -1
    print(f'OLMICRO_RL_UPDATES {n}', flush=True)
    peak_hbm()
    return out
  app.run(main_then_count, argv=argv)


if __name__ == '__main__':
  main()
