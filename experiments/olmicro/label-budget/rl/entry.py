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


def patch_restore_shardings(training_placement=False):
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

  training_placement (single-host layouts, v6e-8): build each leaf's target exactly as tunix's _shard_optimizer places
  the optimizer state when training starts (sharding_utils.get_sharding over the leaf's metadata partition spec, which
  drops repeated size-1 axes and replicates scalars and non-divisible leaves) instead of copying the live state's
  sharding. At restore time (PeftTrainer.__init__) the live optimizer state is not yet sharded (_shard_optimizer runs in
  train()), and restoring onto it ran a v6e-8 out of HBM: 12.1 of 31.24 GiB in use, then RESOURCE_EXHAUSTED inside
  orbax's device_put of the step-1 checkpoint (europe B=20K run, 2026-12-11 18:05Z). The v6e-32 layouts resume on the
  live shardings as before.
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

  def training_targets(state):
    """Targets on the shardings _shard_optimizer gives the state when training starts (tunix sharding_utils)."""
    import math  # pylint: disable=import-outside-toplevel
    import numpy as np  # pylint: disable=import-outside-toplevel
    from flax import nnx  # pylint: disable=import-outside-toplevel
    from tunix.sft import sharding_utils  # pylint: disable=import-outside-toplevel
    leaves = jax.tree_util.tree_leaves(state)
    mesh = next((x.sharding.mesh for x in leaves if isinstance(getattr(x, 'sharding', None), jax.sharding.NamedSharding)),
                None)
    if mesh is None:
      raise ValueError('no NamedSharding on any optimizer-state leaf: no mesh to place the restore on')
    moved, per_chip = [0], [0, 0]   # leaves whose placement changes; bytes per chip: live, training placement

    def chip_bytes(x, shd):   # diagnostics only: a NamedSharding splits the leaf over the mesh axes its spec names
      try:
        n = int(np.dtype(x.dtype).itemsize) * int(math.prod(x.shape))
        if not isinstance(shd, jax.sharding.NamedSharding):
          return n
        axes = [a for d in shd.spec if d is not None for a in (d if isinstance(d, tuple) else (d,))]
        return n // max(1, int(math.prod(shd.mesh.shape[a] for a in axes)))
      except Exception:  # pylint: disable=broad-except
        return 0

    def target(x, p):
      if not hasattr(x, 'shape'):
        return x
      p = p if isinstance(p, jax.sharding.PartitionSpec) else jax.sharding.PartitionSpec()
      shd = sharding_utils.get_sharding(x, mesh, p)
      live = getattr(x, 'sharding', None)
      per_chip[0] += chip_bytes(x, live)
      per_chip[1] += chip_bytes(x, shd)
      if live != shd:
        moved[0] += 1
      return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=shd)
    out = jax.tree.map(target, state, nnx.get_partition_spec(state))
    try:   # diagnostics never stop the restore
      print(f'OLMICRO_RL_RESTORE optimizer-state targets on the training placement: {moved[0]} leaves moved; per chip '
            f'{per_chip[0] / 2**30:.2f} GiB live -> {per_chip[1] / 2**30:.2f} GiB', flush=True)
    except Exception:  # pylint: disable=broad-except
      pass
    return out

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
      if training_placement:
        return training_targets(state)
      print(f'OLMICRO_RL_RESTORE optimizer-state targets from live shardings (tunix metadata: {str(e)[:160]})',
            flush=True)
      return live_sharding_targets(state)
  fix_sharding.olmicro_live_targets = True
  tunix_checkpoint_manager._fix_sharding = fix_sharding  # pylint: disable=protected-access
  if training_placement:   # diagnostics for the v6e-8 resume: per-chip HBM right before and after the restore
    original_restore = tunix_checkpoint_manager.CheckpointManager.maybe_restore

    def hbm(tag):   # never raises
      try:
        cells = []
        for d in jax.local_devices():
          st = d.memory_stats() or {}
          cells.append(f"{st.get('bytes_in_use', -1) / 2**30:.2f}/{st.get('largest_free_block_bytes', -1) / 2**30:.2f}")
        print(f'OLMICRO_RL_RESTORE hbm {tag} (in use/largest free GiB per chip): ' + ' '.join(cells), flush=True)
      except Exception as e:  # pylint: disable=broad-except
        try:
          print(f'OLMICRO_RL_RESTORE hbm {tag}: readout failed {e!r}'[:200], flush=True)
        except Exception:  # pylint: disable=broad-except
          pass

    def maybe_restore(self, *a, **k):
      hbm('before restore')
      out = original_restore(self, *a, **k)
      hbm('after restore')
      return out
    tunix_checkpoint_manager.CheckpointManager.maybe_restore = maybe_restore


# Speed-ups for the named runs only (user 2026-12-11: science 'Live science run', 'apply the padding fix to science too',
# 'yes turn it off for science'; then 'apply the speedups to full and b20k too'): the us-east5 v6e-32 RL-Zero runs.
# Same update math; other runs (us-central1, the europe v6e-8 run, smoke tests) run exactly as before.
#   1. SPEEDUP_MAX_NUM_SEQS: vLLM sequences in flight per attention-DP rank. The v6e-32 layout admits 64 x 4 ranks = 256 of
#      the (32 + 16 extra) x 8 = 384 sequences a generation call sends; 96 x 4 raises the ceiling to all of them (the DP
#      scheduler routes by pending prefill tokens, so a rank can still queue; long responses can make vLLM preempt and
#      recompute). The extra GDN slots (388 vs 260) come out of the attention pages inside the same hbm budget (~6.1 of
#      132.6 GiB summed over 32 chips, measured 2026-12-11). Applied to the shared LAYOUTS dict, so command_args sees it.
#   2. mismatch_off: rl.measure_sampler_mismatch false in the resolved recipe. It ran one extra actor forward over every
#      sequence at the full 16,384 width each step only to log sampler_trainer/* metrics; the loss uses the sampler's
#      log-probs either way (tunix use_rollout_logps True, sampler_is None).
#   3. install_pad_trim: the update runs on fewer padding columns (docstring).
# Codex c20261211-085109/-085716 (1), c20261211-091612 .. -093307 (2, 3). Revert: SPEEDUP_RUNS = ().
SPEEDUP_RUNS = ('olmicro27b-rlzero-science-e5-16k-20261208', 'olmicro27b-rlzero-full-e5-16k-20261208',
                'olmicro27b-rlzero-b20k-e5-16k-20261208',
                # the B=20K run from the SFT checkpoint gets what its RL-Zero counterpart gets (user 2026-12-13 'ask codex
                # and antigravity about how to speed this up': both found it was left out; its first launches ran without)
                'olmicro27b-rl-sftinit-b20k-e5-16k-20261212',
                # science RL from the science / full-science SFT checkpoints, us-central1 (user 2026-12-13 'Use them for
                # the science continuation runs')
                'olmicro27b-rl-sftinit-science-c1-16k-20261213', 'olmicro27b-rl-sftinit-science-full-c1-16k-20261213',
                # math B=20K RL from the us-central1 SFT lr 1e-4 epoch 3 (user 2026-12-13 'Yes do the continuation runs')
                'olmicro27b-rl-sftinit-b20k-lr1e-4-c1-16k-20261213',
                # full-science RL from the full-science SFT epoch 2, the best science SFT eval (user 2026-12-13)
                'olmicro27b-rl-sftinit-science-full-ep2-c1-16k-20261213',
                # full-science RL-Zero, the only copy of that arm, resumed from step 10 (user 2026-12-13 'Yes, start it')
                'olmicro27b-rlzero-science-full-c1-16k-20261206',
                # math RL-Zero B=20K with overlong filtering (user 2026-12-13; see OVERLONG_FILTER_RUNS), the same
                # rollout settings as the B=20K run it is compared with
                'olmicro27b-rlzero-b20k-of-e5-16k-20261213',
                # math full-pool RL from the full-pool SFT lr 4e-5 epoch 2, us-central1 (user 2026-12-13 'start it now from
                # epoch 2'), with overlong filtering like the other math RL-from-SFT runs
                'olmicro27b-rl-sftinit-full-lr4e-5-ep2-c1-16k-20261213',
                # the r sweep's RL stages: math B=20K RL from the SFT epoch 3 of r = 0.25 / 0.5 / 0.75 / 1, all from the
                # us-central1 SFT copies, with overlong filtering (user 2026-12-13 'start RL stages when each SFT finishes')
                'olmicro27b-rl-sftinit-b20k-r025-c1-16k-20261213', 'olmicro27b-rl-sftinit-b20k-r050-c1-16k-20261213',
                'olmicro27b-rl-sftinit-b20k-r075-c1-16k-20261213', 'olmicro27b-rl-sftinit-b20k-r100-c1-16k-20261213')
SPEEDUP_MAX_NUM_SEQS = {'v6e-32': 96, 'v5p-64': 96, 'v5p-32': 192}
# v5p-64 and v5p-32 (user 2026-12-12 'apply it to v5p-64 and v5p-32 too'): the same all-384-at-once ceiling. v5p-64 is
# the v6e-32 layout (4 attention-DP ranks x 64 = 256), so 96 per rank as on v6e-32; v5p-32 has 2 ranks x 128 = 256, so
# 192 per rank. No hbm change: at the layouts' 0.30 of a 95.74 GiB chip (~21-23 GiB of cache per chip after the resident
# state) each rank's cache is several times what v6e-32 holds for the same 384 sequences (~33 GiB per rank of 132.6
# summed over 32 chips, measured 2026-12-11).
# v5p-16 was tested at 384 sequences and hbm 0.45 (user 2026-12-12 'Yes, test on science'; Codex c20261212-085100):
# rollouts 6:00-6:39 and steps 7:26-7:53 against 5:51-6:38 and ~7:10-7:57 at 256, so no gain (admitting the last 128 at
# once makes every decode step slower by about as much as the shorter tail saves). Reverted to the layout's 256 / 0.30.
# SPEEDUP_HBM stays for per-layout cache shares; it is empty now.
SPEEDUP_HBM = {}

# Decode-step profile (user 2026-12-11 'Yes, profile it', after the rollouts measured ~15-22 tokens/s per sequence, so a
# 16,384-token completion sets each step's ~12-18 min rollout). Only a run whose name holds PROFILE_TAG: it builds the
# components exactly as a run of SPEEDUP_RUNS would, runs decode_profile() on the vLLM engine (no RL step, nothing saved),
# and exits. Every other run is unchanged.
PROFILE_TAG = '-profile-'
# scheduler controls for a profile's 8 controllers (remote.sh sci_env): entry.main re-execs once unless all are set
PROFILE_ENV = {'PYTHONHASHSEED': '0', 'VLLM_DISABLE_REQUEST_ID_RANDOMIZATION': '1', 'DP_SCHED_BATCH_PREFILL': '0'}


def is_profile_run(run_name):
  return isinstance(run_name, str) and PROFILE_TAG in run_name


# GDN cache placement (user 2026-12-12 'Yes fix it', after the decode profile of 2026-12-12 00:03Z on a v6e-8: ~44 ms of
# TPU time per decode step, ~35 ms of it in two all-to-alls per Gated DeltaNet layer, 24 + 24 per step whatever the batch
# or context). tpu-inference's run_model jit (models/common/model_loader.py) gives every KV-cache leaf one out_sharding,
# P(BATCH, KV_CONTEXT, KV_HEAD). A GDN layer's cache is a (conv_state, recurrent_state) tuple that kv_cache_manager
# allocates as P(ATTN_DATA, None, ATTN_HEAD) and P(ATTN_DATA, ATTN_HEAD, None, None), the GDN kernel's in/out specs. For
# the recurrent state (slots, heads, d_k, d_v) the single out_sharding splits d_k instead of the heads, so each step moves
# the layer's whole state pool into the kernel's layout and back out (8 emulated CPU devices: 2 all-to-alls per GDN layer
# in the steady state, 0 with per-leaf out_shardings). install_gdn_cache_placement re-jits run_model (same function,
# donation, static args and compiler options) with out_shardings that keep each GDN state on its allocation sharding;
# attention caches keep tpu-inference's. It moves data only: the same values reach the same kernel.
# Profile runs always get it (decode_profile compares greedy tokens with and without it). GDN_PLACEMENT_RUNS: the live runs
# that get it. Revert: GDN_PLACEMENT_RUNS = ().
# On (user 2026-12-12 'Yes, if it passes'): profile olmicro27b-rlzero-profile-gdn-v5p16-e5-20261212 (v5p-16, 2 hosts,
# rollout TP 8) gave equal greedy tokens with and without it (1024/1024, B=4, 256 new), 0 all-to-alls in the decode
# trace, and a 30.3 -> 6.9 ms decode step on the same slice. The live layouts (TP 16 with dp_attention) were not profiled.
GDN_PLACEMENT_RUNS = ('olmicro27b-rlzero-science-e5-16k-20261208', 'olmicro27b-rlzero-full-e5-16k-20261208',
                      'olmicro27b-rlzero-b20k-e5-16k-20261208',
                      'olmicro27b-rl-sftinit-b20k-e5-16k-20261212',   # user 2026-12-13, see SPEEDUP_RUNS
                      'olmicro27b-rl-sftinit-science-c1-16k-20261213', 'olmicro27b-rl-sftinit-science-full-c1-16k-20261213',
                      'olmicro27b-rl-sftinit-b20k-lr1e-4-c1-16k-20261213',
                      'olmicro27b-rl-sftinit-science-full-ep2-c1-16k-20261213',
                      'olmicro27b-rlzero-science-full-c1-16k-20261206',
                      'olmicro27b-rlzero-b20k-of-e5-16k-20261213',
                      'olmicro27b-rl-sftinit-full-lr4e-5-ep2-c1-16k-20261213',
                      # the r sweep's RL stages (user 2026-12-13 'start RL stages when each SFT finishes')
                      'olmicro27b-rl-sftinit-b20k-r025-c1-16k-20261213', 'olmicro27b-rl-sftinit-b20k-r050-c1-16k-20261213',
                      'olmicro27b-rl-sftinit-b20k-r075-c1-16k-20261213', 'olmicro27b-rl-sftinit-b20k-r100-c1-16k-20261213')

# Overlong filtering (user 2026-12-13 'add overlong filtering to the math RL-Zero recipe', answering: a new B=20K RL-Zero
# run, the two math RL-from-SFT runs too; DAPO, Yu et al. 2025, 'Overlong Filtering'). Both math RL-Zero runs peaked near
# step 65 and then lost reward while mean length fell from 4-5K to ~1.5K tokens (journal 2026-12-12 23:57 PST). The
# recipe has no overlong shaping (overlong_buffer_length 0), so a completion cut at the 16,384-token cap loses the 0.2
# format bonus (no EOS) and scores 0.8 only if its extracted answer is still correct (reward.py), usually 0; under
# token-mean loss these long, mostly negatively-advantaged completions supply many tokens. install_overlong_filter drops such
# completions from the loss: their completion_mask is zeroed after tunix builds the TrainExample, so their tokens leave
# both the sum and the denominator of the token-mean loss. Their rewards stay in the group baseline (advantages are
# computed before the mask changes), as in DAPO. Only these runs; every other run is unchanged. Revert: ().
OVERLONG_FILTER_RUNS = ('olmicro27b-rlzero-b20k-of-e5-16k-20261213',
                        'olmicro27b-rl-sftinit-b20k-e5-16k-20261212',
                        'olmicro27b-rl-sftinit-b20k-lr1e-4-c1-16k-20261213',
                        'olmicro27b-rl-sftinit-full-lr4e-5-ep2-c1-16k-20261213',   # user 2026-12-13 'start it now from epoch 2'
                        # the r sweep's RL stages, math B=20K from each SFT share's epoch 3 (user 2026-12-13 'start RL stages
                        # when each SFT finishes'; the r sweep's RL recipe has overlong filtering)
                        'olmicro27b-rl-sftinit-b20k-r025-c1-16k-20261213', 'olmicro27b-rl-sftinit-b20k-r050-c1-16k-20261213',
                        'olmicro27b-rl-sftinit-b20k-r075-c1-16k-20261213', 'olmicro27b-rl-sftinit-b20k-r100-c1-16k-20261213')
# the tpu-inference 0.0.0.post2 source this relies on: run_model's jit, and the wrapped_model_fn the runner holds as
# model_fn (it drops two keywords, then calls run_model). A loader that lacks either text: the placement stays off.
RUN_MODEL_JIT_SOURCE = '''    @jax.jit(
        out_shardings=(
            kv_cache_sharding,
            hidden_states_sharding,
            hidden_states_sharding,  # aux hidden states
            None,  # expert ids
        ),
        donate_argnums=1,  # 0 is state_leaves, 1 is kv_cache
        static_argnums=(
            6, 9, 10
        ),  # 6 is layer_name_to_kvcache_index, 9 is is_first_rank, 10 is is_last_rank
        compiler_options=get_step_fn_compiler_options(),
    )
    def run_model(state_leaves, *args):
'''
MODEL_FN_WRAPPER_SOURCE = '''    def wrapped_model_fn(*args, **kwargs):
        if not model_supports_spec_step:
            kwargs.pop("spec_step_idx", None)
        kwargs.pop("shared_attention_metadata", None)
        return jitted_model_fn(*args, **kwargs)
'''


def gdn_cache_out_shardings(kv_caches, default):
  """run_model's out_shardings entry for the KV caches: `default` for each attention cache (an array), each GDN
  (conv_state, recurrent_state) tuple's own shardings for that tuple. None (leave run_model alone) when the list holds
  no GDN tuple or some GDN leaf has no sharding."""
  if not isinstance(kv_caches, list) or not any(isinstance(c, tuple) for c in kv_caches):
    return None
  tree = []
  for c in kv_caches:
    if isinstance(c, tuple):
      shardings = tuple(getattr(x, 'sharding', None) for x in c)
      if not shardings or any(s is None for s in shardings):
        return None
      tree.append(shardings)
    else:
      tree.append(default)
  return tree


class GdnPlacementMismatch(RuntimeError):
  """Raised while the placed run_model is traced, so before any KV buffer is donated: the model's KV output is not shaped
  like the allocated caches (an array for each attention cache, a pair for each GDN cache)."""


def _normalized(py, pairs):
  """run_model's Python function, its KV output rebuilt as the allocation's containers (a list; a tuple per GDN cache),
  so the per-leaf out_shardings always match it; anything else raises GdnPlacementMismatch while tracing. pairs[i]:
  the leaf count of cache i's tuple, 0 for an array."""
  @functools.wraps(py)
  def run_model(state_leaves, *args):
    res = py(state_leaves, *args)
    if not isinstance(res, tuple) or len(res) != 4 or not isinstance(res[0], (list, tuple)) or len(res[0]) != len(pairs):
      raise GdnPlacementMismatch(f'run_model returned {type(res).__name__} of {len(res) if hasattr(res, "__len__") else "?"}'
                                 f', caches {len(res[0]) if isinstance(res, tuple) and res and hasattr(res[0], "__len__") else "?"}'
                                 f' for {len(pairs)} allocated')
    kv = []
    for i, (c, n) in enumerate(zip(res[0], pairs)):
      if n and (not isinstance(c, (tuple, list)) or len(c) != n or not all(hasattr(x, 'shape') for x in c)):
        raise GdnPlacementMismatch(f'cache {i}: {type(c).__name__}, not a GDN pair of {n} arrays')
      if not n and not hasattr(c, 'shape'):
        raise GdnPlacementMismatch(f'cache {i}: {type(c).__name__}, not an attention cache array')
      kv.append(tuple(c) if n else c)
    return (kv,) + tuple(res[1:])
  return run_model


def _placed_model_fn(runner, st, model_loader):
  """(model_fn, '') with run_model re-jitted for this runner's caches, or (None, why not). Made once per (mesh, sharding
  tree) and kept in st['fns'], so a reallocation reuses its compiled programs."""
  import jax  # pylint: disable=import-outside-toplevel
  from jax.sharding import NamedSharding, PartitionSpec  # pylint: disable=import-outside-toplevel
  from tpu_inference.layers.common.sharding import ShardingAxisName as axis  # pylint: disable=import-outside-toplevel
  wrapper = st['orig']
  code = getattr(wrapper, '__code__', None)
  if code is None or code.co_name != 'wrapped_model_fn' or not getattr(wrapper, '__closure__', None):
    return None, f'model_fn is {wrapper!r}, not tpu-inference\'s wrapped_model_fn'
  cells = dict(zip(code.co_freevars, (c.cell_contents for c in wrapper.__closure__)))
  run_model, spec_step = cells.get('jitted_model_fn'), cells.get('model_supports_spec_step')
  py = getattr(run_model, '__wrapped__', None)
  if getattr(py, '__name__', None) != 'run_model' or not isinstance(spec_step, bool):
    return None, f'wrapped_model_fn calls {py!r}, not run_model'
  mesh = runner.mesh
  default = NamedSharding(mesh, PartitionSpec(axis.BATCH, axis.KV_CONTEXT, axis.KV_HEAD))
  hidden = NamedSharding(mesh, PartitionSpec(axis.ATTN_DATA, None))
  tree = gdn_cache_out_shardings(runner.kv_caches, default)
  if tree is None:
    return None, 'no GDN cache tuples'
  key = (id(mesh), tuple(t if isinstance(t, tuple) else None for t in tree))
  if key in st['fns']:
    return st['fns'][key], ''
  pairs = tuple(len(t) if isinstance(t, tuple) else 0 for t in tree)
  jitted = jax.jit(_normalized(py, pairs), out_shardings=(tree, hidden, hidden, None), donate_argnums=1,
                   static_argnums=(6, 9, 10), compiler_options=model_loader.get_step_fn_compiler_options())

  def placed_model_fn(*args, **kwargs):   # wrapped_model_fn's keyword handling around the re-jitted run_model
    if not spec_step:
      kwargs.pop('spec_step_idx', None)
    kwargs.pop('shared_attention_metadata', None)
    try:
      return jitted(*args, **kwargs)
    except GdnPlacementMismatch as e:   # raised while tracing: no buffer donated yet
      if jax.process_count() > 1:   # a host-local switch could split the controllers' programs: fail instead
        raise
      st['broken'] = True
      runner.model_fn = st['orig']
      print(f'OLMICRO_RL gdn cache placement dropped, back to tpu-inference run_model: {e}'[:400], flush=True)
      return st['orig'](*args, **kwargs)
  placed_model_fn.jitted = jitted
  st['fns'][key] = placed_model_fn
  gdn = [t for t in tree if isinstance(t, tuple)]
  print(f'OLMICRO_RL gdn cache placement: run_model re-jitted; {len(gdn)} GDN caches keep '
        f'{[s.spec for s in gdn[0]]}, {len(tree) - len(gdn)} attention caches keep {default.spec}', flush=True)
  return placed_model_fn, ''


def install_gdn_cache_placement():
  """After every KVCacheManager.initialize_kv_cache (engine start, before tpu-inference's warmup compiles the model, and
  each reallocation after a weight sync or a KV free), point the runner's model_fn at _placed_model_fn's. The original
  stays on runner._olmicro_gdn['orig'] (a caller may put it back for a while). The hook goes in whatever the source check says, so on
  several hosts every host joins the same vote (one allgather per allocation) and all use the placement or none does.
  A failed source check or vote keeps tpu-inference's model_fn. A trace-time GdnPlacementMismatch puts it back on one
  host, and is raised on several (a host-local switch could split the controllers' programs)."""
  from tpu_inference.runner import kv_cache_manager as tpu_kvm  # pylint: disable=import-outside-toplevel
  model_loader, off = None, ''
  try:
    import inspect  # pylint: disable=import-outside-toplevel
    from tpu_inference.models.common import model_loader  # pylint: disable=import-outside-toplevel
    src = inspect.getsource(model_loader)
    if RUN_MODEL_JIT_SOURCE not in src or MODEL_FN_WRAPPER_SOURCE not in src:
      off = 'tpu-inference model_loader is not the expected source'
  except Exception as e:  # pylint: disable=broad-except
    off = f'source check failed: {e!r}'
  if off:
    print(f'OLMICRO_RL gdn cache placement off: {off}'[:300], flush=True)
  init = tpu_kvm.KVCacheManager.initialize_kv_cache

  @functools.wraps(init)
  def initialize_kv_cache(self, *a, **k):
    out = init(self, *a, **k)
    runner = self.runner
    st = runner.__dict__.get('_olmicro_gdn')
    fn, why = None, off
    if not off:
      try:
        if st is None or (runner.model_fn is not st['orig']
                          and all(runner.model_fn is not f for f in st['fns'].values())):
          st = runner._olmicro_gdn = {'orig': runner.model_fn, 'fns': {}}   # first call, or the model was reloaded
        fn, why = (None, 'dropped earlier') if st.get('broken') else _placed_model_fn(runner, st, model_loader)
      except Exception as e:  # pylint: disable=broad-except
        fn, why = None, f'failed: {e!r}'
    import jax  # pylint: disable=import-outside-toplevel
    if jax.process_count() > 1:   # every host takes the same program, or none switches
      import numpy as np  # pylint: disable=import-outside-toplevel
      from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
      every = np.asarray(multihost_utils.process_allgather(np.array([0 if fn is None else 1], dtype=np.int32)))
      if fn is not None and not every.all():
        fn, why = None, f'not on every host ({int(every.sum())} of {every.size})'
    if fn is None:
      if st is not None:
        runner.model_fn = st['orig']
      print(f'OLMICRO_RL gdn cache placement: run_model unchanged ({why})'[:400], flush=True)
    else:
      runner.model_fn = fn
    return out
  tpu_kvm.KVCacheManager.initialize_kv_cache = initialize_kv_cache


def _trace_summary(trace_dir):
  """One line from the perfetto trace jax.profiler wrote under trace_dir (this host's): the host's execute_model
  annotations, and for each TPU device plane the summed time of its top-level XLA modules (busy time) inside the
  decode window (from the second execute_model, so the prefill step is left out, to the end of the last). Never raises."""
  import glob  # pylint: disable=import-outside-toplevel
  import gzip  # pylint: disable=import-outside-toplevel
  try:
    paths = sorted(glob.glob(os.path.join(trace_dir, '**', '*perfetto_trace.json.gz'), recursive=True))
    if not paths:
      return f'no perfetto trace under {trace_dir} ({len(glob.glob(os.path.join(trace_dir, "**", "*"), recursive=True))} files)'
    with gzip.open(paths[-1], 'rt') as f:
      doc = json.load(f)
    events = doc['traceEvents'] if isinstance(doc, dict) else doc
    pname, tname = {}, {}
    for e in events:
      if e.get('ph') == 'M' and e.get('name') == 'process_name':
        pname[e.get('pid')] = str((e.get('args') or {}).get('name', ''))
      elif e.get('ph') == 'M' and e.get('name') == 'thread_name':
        tname[(e.get('pid'), e.get('tid'))] = str((e.get('args') or {}).get('name', ''))
    steps = sorted((float(e.get('ts', 0)), float(e.get('dur', 0))) for e in events
                   if e.get('ph') == 'X' and str(e.get('name', '')).startswith('execute_model:'))
    if len(steps) < 2:
      return f'execute_model={len(steps)}: too few steps in the trace; planes={sorted(set(pname.values()))[:4]}'
    lo, decode = steps[1][0], len(steps) - 1
    lanes = {k for k, v in tname.items() if 'XLA Modules' in v and 'TPU' in pname.get(k[0], '')}
    op_lanes = {k for k, v in tname.items() if 'XLA Ops' in v and 'TPU' in pname.get(k[0], '')}
    op_events = []   # (plane, start, duration, is all-to-all) of the TPU planes' XLA ops; the window is applied below
    busy = {v: 0.0 for v in pname.values() if 'TPU' in v}   # every TPU plane counts, idle ones too (same test as lanes)
    mods, hi = {}, max(t + d for t, d in steps)
    gaps = sorted(b[0] - a[0] for a, b in zip(steps, steps[1:]))
    # the last step's device work starts within its own step (an asynchronous dispatch can start it after the host's
    # execute_model ends): modules starting later than 1.5 usual step intervals after the last step's start are not decode
    med = gaps[(len(gaps) - 1) // 2]
    cap = max(steps[-1][0] + 1.5 * med, steps[-1][0] + steps[-1][1] + 0.5 * med)   # also past a long last execute_model
    counted = {}   # plane pid -> [(start, end)] of the modules counted below: their ops are the decode's ops
    for e in events:   # every module that starts in the decode window, through the last one after the last host step
      if e.get('ph') == 'X' and (e.get('pid'), e.get('tid')) in op_lanes:
        op_events.append((e.get('pid'), float(e.get('ts', 0)), float(e.get('dur', 0)),
                          str(e.get('name', '')).startswith('all-to-all')))
      if e.get('ph') != 'X' or (e.get('pid'), e.get('tid')) not in lanes or not lo <= float(e.get('ts', 0)) < cap:
        continue
      plane = pname[e.get('pid')]
      hi = max(hi, float(e.get('ts', 0)) + float(e.get('dur', 0)))
      counted.setdefault(e.get('pid'), []).append((float(e.get('ts', 0)), float(e.get('ts', 0)) + float(e.get('dur', 0))))
      busy[plane] += float(e.get('dur', 0))
      key = str(e.get('name', '')).split('(')[0][:40]
      n, t = mods.get(key, (0, 0.0))
      mods[key] = (n + 1, t + float(e.get('dur', 0)))
    per = sorted(v / 1e3 / decode for v in busy.values())
    top = sorted(mods.items(), key=lambda kv: -kv[1][1])[:6]
    np_ = max(len(per), 1)
    op_events = [o for o in op_events if any(a <= o[1] < b for a, b in counted.get(o[0], ()))]   # inside a counted module
    a2a = [o[2] for o in op_events if o[3]]   # all-to-all ops: the GDN cache placement's target
    op_planes = {o[0] for o in op_events}   # planes with XLA ops in the window
    a2a_text = (f'{len(a2a) / len(op_planes) / decode:.1f}x{sum(a2a) / 1e3 / len(op_planes) / decode:.2f}ms/step '
                f'over {len(op_planes)} planes' if op_planes else 'n/a (no XLA ops in the decode modules)')
    return (f'decode_steps={decode} wall_ms/step={(hi - lo) / 1e3 / decode:.2f} '
            f'device_busy_ms/step min={per[0] if per else 0:.2f} max={per[-1] if per else 0:.2f} over {len(per)} TPU planes '
            f'| all-to-all (mean per plane) {a2a_text} '
            '| modules (mean per plane)=' + ';'.join(
                f'{k}:{n / max(len(per), 1):.0f}x{t / 1e3 / decode / max(len(per), 1):.2f}ms/step' for k, (n, t) in top))
  except Exception as e:  # pylint: disable=broad-except
    return f'trace summary failed: {type(e).__name__}: {e}'[:300]


def decode_profile(llm, work_dir):
  """Times vLLM decode steps on the built engine, then returns. Every controller runs the same generate calls (the
  engine is SPMD across hosts); process 0 prints one OLMICRO_PROFILE line per scenario:
    per LLMEngine.step wall time, split into the engine core's schedule / execute_model / sample_tokens /
    update_from_output, the runner's _prepare_inputs (host input preparation), and the rest (output processing);
    scenarios vary batch size, sampling (production T=1 with logprobs=1, no logprobs, greedy) and context length;
    then a jax.profiler trace of a short batch-1 decode gives the TPU's busy time per step.
  Only decode steps with the whole batch in flight count (scheduled tokens == requests == the scenario's batch), less the
  first 3. Where the time lands: execute_model runs the runner inline (UniProc) but only dispatches the TPU forward, so
  'execute' is host work (input preparation 'prep' included); the TPU wait lands in 'sample' (sample_tokens reads the
  sampled ids and logprobs back); 'other' is the engine's output processing. Detokenization is off, as in tunix's rollout.
  A per-host trace failure does not stop that host's generate calls (every controller must issue them), and all
  controllers meet at a barrier before returning."""
  import time  # pylint: disable=import-outside-toplevel
  import jax  # pylint: disable=import-outside-toplevel
  from vllm import SamplingParams  # pylint: disable=import-outside-toplevel

  lead = jax.process_index() == 0

  def say(msg):   # process 0 only; a failed write (full disk) must not stop this controller's generate calls
    if lead:
      try:
        print(f'OLMICRO_PROFILE {msg}', flush=True)
      except Exception:  # pylint: disable=broad-except
        pass
  llm_engine = llm.llm_engine
  core = llm_engine.engine_core.engine_core   # InprocClient -> EngineCore (VLLM_ENABLE_V1_MULTIPROCESSING=0)
  sched, execu = core.scheduler, core.model_executor
  runner = None
  try:
    runner = execu.driver_worker.worker.model_runner
  except AttributeError:
    pass
  cfg = llm_engine.vllm_config
  say(f'config async_scheduling={getattr(cfg.scheduler_config, "async_scheduling", None)} '
      f'max_num_seqs={cfg.scheduler_config.max_num_seqs} tp={cfg.parallel_config.tensor_parallel_size} '
      f'scheduler={type(sched).__name__} executor={type(execu).__name__} runner={type(runner).__name__} '
      f'continue_decode={getattr(runner, "enable_continue_decode", None)} processes={jax.process_count()}')

  cur, rows, saved = {}, [], []

  def timed(obj, name, key):
    if obj is None or not hasattr(obj, name):
      return
    orig = getattr(obj, name)

    @functools.wraps(orig)
    def wrapper(*a, **k):
      t = time.perf_counter()
      try:
        return orig(*a, **k)
      finally:
        cur[key] = cur.get(key, 0.0) + time.perf_counter() - t
    saved.append((obj, name))
    setattr(obj, name, wrapper)

  timed(sched, 'schedule', 'schedule')
  timed(sched, 'update_from_output', 'update')
  timed(execu, 'execute_model', 'execute')
  timed(execu, 'sample_tokens', 'sample')
  timed(runner, '_prepare_inputs', 'prep')
  orig_schedule = sched.schedule

  def schedule_counting(*a, **k):
    out = orig_schedule(*a, **k)
    cur['tokens'] = float(getattr(out, 'total_num_scheduled_tokens', 0) or 0)
    cur['reqs'] = float(len(getattr(out, 'num_scheduled_tokens', {}) or {}))
    return out
  sched.schedule = schedule_counting
  orig_step = llm_engine.step

  def step(*a, **k):
    cur.clear()
    t = time.perf_counter()
    out = orig_step(*a, **k)
    cur['total'] = time.perf_counter() - t
    rows.append(dict(cur))
    return out
  llm_engine.step = step

  tok = llm.get_tokenizer()
  base = tok.encode('Let x be a real number such that x^2 - 5x + 6 = 0. Find the sum of all possible values of x, '
                    'and explain each step of the reasoning carefully before giving the final answer. ')

  def prompt(n_tokens, i):
    ids = (base * (n_tokens // len(base) + 1))[:n_tokens - 1]
    return {'prompt_token_ids': [ids[0]] + [i % 997 + 1000] + ids[1:]}   # distinct per request: no prefix-cache reuse

  def scenario(name, batch, prompt_len, max_tokens, **sampling):
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True, min_tokens=max_tokens, detokenize=False, **sampling)
    rows.clear()
    t = time.perf_counter()
    outs = llm.generate([prompt(prompt_len, i) for i in range(batch)], sampling_params=params, use_tqdm=False)
    wall = time.perf_counter() - t
    dec = [r for r in rows if r.get('tokens', 0) == r.get('reqs', 0) == batch][3:]
    if not dec:
      say(f'{name} B={batch} no full-batch decode steps ({len(rows)} steps, max requests in flight '
          f'{max((r.get("reqs", 0) for r in rows), default=0):.0f}, wall {wall:.1f} s)')
      return outs
    mean = lambda k: 1e3 * sum(r.get(k, 0.0) for r in dec) / len(dec)
    tot = sorted(1e3 * r['total'] for r in dec)
    parts = {k: mean(k) for k in ('schedule', 'execute', 'sample', 'update', 'prep')}
    rest = mean('total') - sum(parts[k] for k in ('schedule', 'execute', 'sample', 'update'))
    say(f'{name} B={batch} prompt={prompt_len} new={max_tokens} decode_steps={len(dec)} step_ms p50={tot[len(tot) // 2]:.1f} '
        f'mean={mean("total"):.1f} p90={tot[int(len(tot) * 0.9)]:.1f} | schedule={parts["schedule"]:.1f} '
        f'execute(host)={parts["execute"]:.1f} (prep={parts["prep"]:.1f}) sample(+TPU wait)={parts["sample"]:.1f} '
        f'update={parts["update"]:.1f} other={rest:.1f} | tokens/s/seq={1e3 / mean("total"):.1f} wall_s={wall:.1f}')
    return outs

  prod = dict(temperature=1.0, top_p=1.0, logprobs=1)   # the rollout's settings (recipe T 1, nucleus 1, logprobs=1)
  try:
    scenario('warmup', 4, 256, 64, **prod)
    scenario('prod_b1', 1, 512, 384, **prod)
    scenario('nolp_b1', 1, 512, 384, temperature=1.0, top_p=1.0)
    scenario('greedy_b1', 1, 512, 384, temperature=0.0)
    scenario('prod_b8', 8, 512, 256, **prod)
    scenario('prod_b64', 64, 512, 192, **prod)
    scenario('prod_b256', 256, 512, 128, **prod)
    ctx = min(12288, int(cfg.model_config.max_model_len) - 256 - 64)   # prompt + 256 new tokens inside the context
    if ctx >= 2048:
      scenario(f'prod_b1_ctx{ctx}', 1, ctx, 256, **prod)
    else:
      say(f'long-context scenario skipped: max_model_len {cfg.model_config.max_model_len}')
    trace_dir = os.path.join(work_dir, f'profile-trace-p{jax.process_index()}')
    tracing = None
    try:   # a host whose trace fails still runs the generate below: every controller must
      os.makedirs(trace_dir, exist_ok=True)
      try:
        opts = jax.profiler.ProfileOptions()
        opts.python_tracer_level = 0
        jax.profiler.start_trace(trace_dir, create_perfetto_trace=True, profiler_options=opts)
      except (TypeError, AttributeError):
        jax.profiler.start_trace(trace_dir, create_perfetto_trace=True)
      tracing = True
    except Exception as e:  # pylint: disable=broad-except
      tracing = f'{type(e).__name__}: {e}'[:200]
    try:
      scenario('trace_b1', 1, 512, 48, **prod)
    finally:
      if tracing is True:
        try:
          jax.profiler.stop_trace()
        except Exception as e:  # pylint: disable=broad-except
          tracing = f'stop_trace {type(e).__name__}: {e}'[:200]
    if lead:
      say('trace_b1 ' + (_trace_summary(trace_dir) + f' (kept on this host: {trace_dir})' if tracing is True
                         else f'no trace: {tracing}'))
    # GDN cache placement A/B (install_gdn_cache_placement): the same greedy requests with tpu-inference's run_model,
    # then with the re-jitted one (so the caches end in the placed layout); moving data only, the tokens must match. The
    # original compiles here, on first use, for the placed layout as input. The prefix cache is reset before each arm so
    # neither reuses the other's prompt work (reset: what reset_prefix_cache returned).
    gdn = runner.__dict__.get('_olmicro_gdn') if runner is not None else None
    if gdn and runner.model_fn is not gdn['orig']:
      placed, toks, resets = runner.model_fn, {}, []
      try:
        for label, fn in (('original', gdn['orig']), ('placed', placed)):
          runner.model_fn = fn
          try:
            resets.append(llm.reset_prefix_cache())
          except Exception as e:  # pylint: disable=broad-except
            resets.append(type(e).__name__)
          outs = scenario(f'gdn_ab_{label}', 4, 512, 256, temperature=0.0)
          toks[label] = [list(o.outputs[0].token_ids) for o in outs or []]
      finally:   # the placed function stays unless it dropped itself (then it already put the original back)
        runner.model_fn = gdn['orig'] if gdn.get('broken') else placed
      a, b = toks.get('placed') or [], toks.get('original') or []
      diff = next(((i, j) for i, (x, y) in enumerate(zip(a, b)) for j, (u, v) in enumerate(zip(x, y)) if u != v), None)
      say(f'gdn_ab greedy B=4 new=256 tokens_equal={bool(a) and a == b} requests={len(a)}/{len(b)} '
          f'tokens={sum(map(len, a))}/{sum(map(len, b))} first_diff(request,position)={diff} reset={resets} '
          f'placed_ran={not gdn.get("broken")} comparable={all(r is True for r in resets) and not gdn.get("broken")}')
    else:
      say('gdn_ab skipped: GDN cache placement not installed')
    if jax.process_count() > 1:   # no controller leaves (and shuts JAX down) while another still works
      from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
      multihost_utils.sync_global_devices('olmicro decode profile done')
  finally:
    for obj, name in ((llm_engine, 'step'), (sched, 'schedule')):
      try:
        delattr(obj, name)
      except AttributeError:
        pass
    for obj, name in reversed(saved):
      try:
        delattr(obj, name)   # instance attribute: the class method shows through again
      except AttributeError:
        pass


def mismatch_off(text):
  """text (a resolved recipe) with rl.measure_sampler_mismatch true -> false; raises unless the top-level rl: block holds
  exactly one '  measure_sampler_mismatch: true' line (a same-looking line elsewhere does not count)."""
  lines = text.split('\n')
  code = [line.split('#')[0].rstrip() for line in lines]   # inline comments do not hide a duplicate key
  starts = [i for i, c in enumerate(code) if c == 'rl:']
  if len(starts) != 1:
    raise RuntimeError(f'entry: {len(starts)} top-level rl: blocks in the resolved recipe')
  end = next((i for i in range(starts[0] + 1, len(lines)) if lines[i][:1] not in ('', ' ', '#')), len(lines))
  keys = [i for i in range(starts[0] + 1, end) if code[i].strip().startswith('measure_sampler_mismatch:')]
  if len(keys) != 1 or code[keys[0]] != '  measure_sampler_mismatch: true':
    raise RuntimeError(f'entry: rl block has {len(keys)} measure_sampler_mismatch keys, not one direct "true"')
  at = keys
  lines[at[0]] = '  measure_sampler_mismatch: false'
  return '\n'.join(lines)


def install_pad_trim(min_width=2048):
  """Update on fewer padding columns (user 2026-12-11: 'apply the padding fix to science too'), same math.

  Called from main() for SPEEDUP_RUNS only. tunix pads
  every completion to max_tokens_to_generate (16,384; grpo_learner.py ~296-356), so each update micro-batch runs the
  actor forward/backward over 16,384 completion columns whatever the responses' lengths. This replaces
  RLLearner._process_accumulated_batches (same merge -> _generate_and_compute_advantage -> split) and, in TRAIN mode,
  (1) orders the rows of the step's batch by completion length, longest first, so the micro-batches hold rows of similar
  length, and (2) cuts each micro-batch's per-token arrays to the smallest power-of-two width >= min_width holding its
  longest completion (at most 4 widths, 2,048..16,384, so at most 4 compiled train steps).
  Same math: the columns cut are pad (completion_mask 0 from there on; completions are right-padded and the actor is
  causal, so earlier positions see the same inputs), and with loss_agg_mode token-mean the update is
  sum(grad of masked loss sums) / sum(mask counts) over the step's micro-batches (peft_trainer GradientAccumulator with
  the loss's WeightedMetric denominator), which does not depend on which rows share a micro-batch. Advantages are
  computed before this, per group. Multi-host: every controller always joins one fixed-shape all-gather of its per-row
  lengths (-1 where it could not read them; the row count is sum(micro_batch_sizes), known without reading arrays), and
  trims only when all controllers read the same lengths; otherwise every controller splits exactly as tunix does (the
  decision is made from the same gathered array everywhere, Codex c20261211-091612; the padded width is gathered too, so
  every controller cuts the same widths, c20261211-092231). A failing collective raises. A controller that raises inside
  _generate_and_compute_advantage (before the gather) stops the run as it would without this patch.
  Logged loss and clip fraction (means of the 32 micro-batch means) shift when rows are regrouped; the gradient does not.
  """
  import collections  # pylint: disable=import-outside-toplevel,redefined-outer-name
  import inspect as inspect_lib  # pylint: disable=import-outside-toplevel
  import jax  # pylint: disable=import-outside-toplevel,redefined-outer-name
  import numpy as np  # pylint: disable=import-outside-toplevel,redefined-outer-name
  from tunix.rl import rl_learner  # pylint: disable=import-outside-toplevel
  from tunix.rl import utils as rl_utils  # pylint: disable=import-outside-toplevel
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel

  original = rl_learner.RLLearner._process_accumulated_batches  # pylint: disable=protected-access
  expected = ('merged = rl_utils.merge_micro_batches(micro_batches)',
              'combined_batch = self._generate_and_compute_advantage(merged, mode)',
              'training_example = rl_utils.get_batch_slice(combined_batch, cur_slice)')
  source = inspect_lib.getsource(original)
  if not all(e in source for e in expected):
    raise RuntimeError('tunix RLLearner._process_accumulated_batches is not the version install_pad_trim replaces')
  per_token = ('completion_ids', 'completion_mask', 'ref_per_token_logps', 'old_per_token_logps', 'sampler_is_weights')
  train = rl_learner.rl_engine_lib.Mode.TRAIN
  logged = {'fallback': False}

  def gather(local):   # [processes, rows] on every controller
    if jax.process_count() == 1:
      return local[None]
    return np.asarray(multihost_utils.process_allgather(local))

  def take(tree, rows):
    return jax.tree_util.tree_map(lambda x: x[rows] if getattr(x, 'ndim', 0) >= 1 else x, tree,
                                  is_leaf=lambda node: node is None)

  def width(longest, full):
    w = min_width
    while w < longest:
      w *= 2
    return min(w, full)

  def process(self, micro_batches, micro_batch_sizes, mode):
    if not micro_batches:
      return []
    merged = rl_utils.merge_micro_batches(micro_batches)
    combined = self._generate_and_compute_advantage(merged, mode)  # pylint: disable=protected-access
    lengths = None
    if mode == train:
      rows = int(sum(micro_batch_sizes))
      local, why = np.full(rows + 1, -1, np.int32), None   # per-row lengths, then the padded width
      full = None
      try:   # local only: no collective inside, so a controller that fails here still joins the gather below
        mask = np.asarray(combined.completion_mask).astype(bool)
        if mask.ndim != 2 or mask.shape[0] != rows:
          raise ValueError(f'completion_mask {mask.shape} for {rows} rows')
        full = mask.shape[1]
        last = full - np.argmax(mask[:, ::-1], axis=1)   # one past the last completion token; 0 for an empty row
        local[:rows] = np.where(mask.any(axis=1), last, 0)
        local[rows] = full
      except Exception as e:  # pylint: disable=broad-except
        why = f'{type(e).__name__}: {str(e)[:160]}'
      everyone = gather(local)   # every controller, every step (TRAIN): same shape, same call order
      widths = everyone[:, rows][everyone[:, rows] >= 0]   # the widths of every controller that read its batch
      if widths.size and (widths != widths[0]).any():
        # every controller sees this same array, so all raise together: different padded widths would hand the actor
        # different shapes even untrimmed (tunix pads to the same max_tokens_to_generate everywhere, so not expected)
        raise RuntimeError(f'OLMICRO_RL padtrim: controllers padded to different widths {sorted(set(everyone[:, rows]))}')
      if (everyone >= 0).all() and (everyone == everyone[0]).all():
        lengths, full = everyone[0][:rows], int(everyone[0][rows])
      elif not logged['fallback']:
        print(f'OLMICRO_RL padtrim off this step (controllers unreadable or disagree; local: {why or "read"}); '
              'full-width split', flush=True)
        logged['fallback'] = True
    if lengths is None:   # exactly tunix's split
      produced, offset = [], 0
      for n in micro_batch_sizes:
        produced.append(rl_utils.get_batch_slice(combined, slice(offset, offset + n)))
        offset += n
      return produced
    order = np.argsort(-lengths, kind='stable')
    combined, lengths = take(combined, order), lengths[order]
    produced, offset, widths = [], 0, []
    for n in micro_batch_sizes:
      part = rl_utils.get_batch_slice(combined, slice(offset, offset + n))
      w = width(int(lengths[offset:offset + n].max(initial=0)), full)
      cut = {k: getattr(part, k)[:, :w] for k in per_token
             if getattr(part, k, None) is not None and getattr(part, k).ndim == 2 and getattr(part, k).shape[1] == full}
      produced.append(part.replace(**cut))
      widths.append(w)
      offset += n
    kept = sum(w * n for w, n in zip(widths, micro_batch_sizes))
    print(f'OLMICRO_RL padtrim widths {dict(sorted(collections.Counter(widths).items()))} columns '
          f'{kept}/{full * sum(micro_batch_sizes)} longest {int(lengths.max(initial=0))}', flush=True)
    return produced

  rl_learner.RLLearner._process_accumulated_batches = process  # pylint: disable=protected-access
  print(f'OLMICRO_RL padtrim installed (min width {min_width})', flush=True)


CORRECT_MIN = 0.8 - 1e-6   # every OLMicro reward is 0.8 x correct + 0.2 x format: correct iff base reward >= 0.8


def group_outcomes(base, g):
  """(all_correct, all_wrong) group counts of one dynamic-sampling round: BASE holds the round's unshaped rewards in group
  order (G rollouts per prompt, as dapo_learner groups them), a rollout is correct when its reward is at least 0.8."""
  import numpy as np  # pylint: disable=import-outside-toplevel,redefined-outer-name
  base = np.asarray(base, np.float64)
  if g <= 0 or base.size % g:
    raise ValueError(f'{base.size} rewards are not whole groups of {g}')
  correct = (base >= CORRECT_MIN).reshape(-1, g).sum(axis=1)
  return int((correct == g).sum()), int((correct == 0).sum())


def _note(msg):
  try:
    print(msg, flush=True)
  except Exception:  # pylint: disable=broad-except
    pass   # a closed stdout must not stop the run


def install_group_outcomes():
  """Fail-open wrapper of _install_group_outcomes: any error skips the metrics and returns False (Codex
  c20261213-235759)."""
  try:
    return _install_group_outcomes()
  except Exception as e:  # pylint: disable=broad-except
    _note(f'OLMICRO_RL group outcomes not installed: {type(e).__name__}: {e}')
    return False


def _install_group_outcomes():
  """Logging only (user 2026-12-14 'Yes, add logging'): per step, the generated groups whose rollouts are all correct and
  all wrong, as dapo/groups_all_correct and dapo/groups_all_wrong (summed over the step's dynamic-sampling rounds, like
  dapo/groups_generated, so the fractions are these over that). frac_groups_mixed alone cannot tell the constant groups
  apart (a group can also be non-constant on format alone). Wraps DAPOLearner._score_round, which returns each round's
  host-agreed base rewards and lengths; the return value is passed through unchanged, so training is unaffected. TRAIN
  mode only."""
  import inspect as inspect_lib  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel,redefined-outer-name
  from tunix.rl.grpo import dapo_learner  # pylint: disable=import-outside-toplevel

  original = dapo_learner.DAPOLearner._score_round  # pylint: disable=protected-access
  if list(inspect_lib.signature(original).parameters) != ['self', 'training_input', 'rollout_output', 'mode'] or \
      'return agreed[0], agreed[1]' not in inspect_lib.getsource(original):
    # logging only: another tunix version skips the metrics and never stops the run
    _note('OLMICRO_RL group outcomes not installed: tunix DAPOLearner._score_round is not the wrapped version')
    return False
  train = dapo_learner.rl_engine_lib.Mode.TRAIN

  def wrapped(self, training_input, rollout_output, mode):
    base, lengths = original(self, training_input, rollout_output, mode)
    if mode == train:
      try:
        correct, wrong = group_outcomes(base, int(self.algo_config.num_generations))
        self.rl_engine.buffer_metrics({'dapo/groups_all_correct': (correct, np.sum),
                                       'dapo/groups_all_wrong': (wrong, np.sum)}, mode=mode)
      except Exception as e:  # pylint: disable=broad-except
        _note(f'OLMICRO_RL group outcomes not logged: {type(e).__name__}: {e}')   # never stops training
    return base, lengths
  dapo_learner.DAPOLearner._score_round = wrapped  # pylint: disable=protected-access
  _note('OLMICRO_RL group outcomes logged (dapo/groups_all_correct, dapo/groups_all_wrong); known limit: a W&B logger '
        'error at the step flush would hit these as it would the existing dapo metrics')
  return True


def install_overlong_filter():
  """Overlong filtering for OVERLONG_FILTER_RUNS (see there): truncated completions get no loss.

  Wraps GrpoLearner._build_train_example, which DAPOLearner inherits and calls once per step with the selected rollouts
  and their (shaped) rewards. In TRAIN mode, a completion is truncated when it holds max_tokens_to_generate tokens and its
  last token is not EOS (tunix's vLLM sampler keeps the EOS it stops on). Those rows' completion_mask is set to False.
  Everything tunix computes inside _build_train_example (advantages from all rewards, old log-probs, the completion-length
  and reward metrics) is computed before and is unchanged. Multi-host: the flags are process 0's on every controller
  (dapo_learner._same_on_all_hosts, the broadcast DAPO itself uses for rewards and lengths), so every controller masks
  the same rows; the broadcast runs on every TRAIN call. With install_pad_trim a masked row reads as length 0 and is cut
  to the narrowest width, which changes nothing since none of its tokens count. A micro-batch whose rows are all masked
  adds 0 to the loss sum and 0 to its denominator (token-mean, tunix common.aggregate_loss).
  Known limits (Codex c20261213-014229), accepted: (1) if every completion of a step is truncated, the gradient is 0 but
  tunix still calls Adam, whose momentum moves the weights (as for any zero-gradient step; dynamic sampling keeps only
  mixed-reward groups, so a step of only truncated completions is very unlikely). (2) tunix applies the mask after the
  ratio and clipping, so a non-finite old log-prob on a masked row would still reach the gradient, exactly as it would
  unmasked; the filter does not add that exposure. (3) Truncation is read from the tokens (cap reached, no EOS) because
  tunix drops vLLM's finish_reason; correct while EOS is the only stop token (recipe and sampler today).
  """
  import inspect as inspect_lib  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel,redefined-outer-name
  from tunix.rl.grpo import dapo_learner  # pylint: disable=import-outside-toplevel
  from tunix.rl.grpo import grpo_learner  # pylint: disable=import-outside-toplevel

  original = grpo_learner.GrpoLearner._build_train_example  # pylint: disable=protected-access
  params = list(inspect_lib.signature(original).parameters)
  if params[:4] != ['self', 'training_input', 'rollout_output', 'mode'] or 'completion_mask=jax_completion_mask' not in \
      inspect_lib.getsource(original):
    raise RuntimeError('tunix GrpoLearner._build_train_example is not the version install_overlong_filter wraps')
  if dapo_learner.DAPOLearner._build_train_example is not original:  # pylint: disable=protected-access
    raise RuntimeError('DAPOLearner overrides _build_train_example; install_overlong_filter would not apply')
  train = dapo_learner.rl_engine_lib.Mode.TRAIN

  def wrapped(self, training_input, rollout_output, mode=train, *args, **kwargs):
    example = original(self, training_input, rollout_output, mode, *args, **kwargs)
    if mode != train:
      return example
    rollout_config = self.rl_engine.cluster_config.rollout_config
    if isinstance(rollout_config, dict):
      rollout_config = rollout_config[mode]
    cap, eos = int(rollout_config.max_tokens_to_generate), int(self.rl_engine.rollout.eos_id())
    local = np.asarray([len(t) >= cap and int(t[-1]) != eos for t in rollout_output.tokens], np.int32)
    truncated = dapo_learner._same_on_all_hosts(local).astype(bool)  # pylint: disable=protected-access
    mask = np.asarray(example.completion_mask).astype(bool)
    if truncated.shape != (mask.shape[0],):
      raise RuntimeError(f'OLMICRO_RL overlong filter: {truncated.shape} flags for completion_mask {mask.shape}')
    kept_tokens = int(mask[~truncated].sum())
    self.rl_engine.buffer_metrics({'dapo/frac_overlong_filtered': (float(truncated.mean()), np.mean),
                                   'dapo/loss_tokens_kept': (kept_tokens, np.mean)}, mode=mode)
    print(f'OLMICRO_RL overlong filter: {int(truncated.sum())}/{len(truncated)} completions masked, '
          f'{kept_tokens}/{int(mask.sum())} loss tokens kept', flush=True)
    if not truncated.any():
      return example
    return example.replace(completion_mask=jnp.asarray(mask & ~truncated[:, None]))

  grpo_learner.GrpoLearner._build_train_example = wrapped  # pylint: disable=protected-access
  print('OLMICRO_RL overlong filter installed (truncated completions get no loss)', flush=True)


# Durable per-step metrics (user 2026-12-12 'Yes, save them', then 'we want to do minute check'). W&B on the spot hosts
# can be lost: offline runs (rl_host.sh without the W&B key) live only on each launch's host and go with a deleted slice,
# and an online run misses whatever its host never uploaded. DurableMetrics is one more jax.monitoring scalar listener,
# the channel tunix's MetricsLogger already feeds its W&B backend. On process 0 it keeps every scalar per (axis, step),
# with tunix's axes: actor_step for actor/*, rollout_step otherwise. A daemon thread writes every step that changed,
# whole, every flush_s (30) seconds, the step in progress too, as one JSON object per launch and step:
# OUTPUT/RUN_NAME/metrics/<axis>/<step>.<launch>.json, beside the checkpoints in the run's own bucket. A lost host costs
# what arrived since the last pass took its snapshot: up to flush_s plus the uploads of that pass and the next (each
# bounded by write_timeout; a hung upload holds later ones back), plus whatever tunix itself still buffers (it logs an
# update's actor metrics during the next update). A step replayed by a later launch gets its own object and never
# overwrites an earlier launch's. A failed write stays pending and is retried on the next pass. Only the latest KEEP_STEPS
# steps per axis stay in memory once written; a late event for a step already dropped is counted and skipped, never
# written over the fuller object. Non-finite values are written as the strings "nan", "inf", "-inf" (strict JSON).
# Nothing raises into training. Profile runs are left out.
# A write the client gave up on can still land on the server after a newer one and overwrite it (rare; W&B and the minute sync hold the same numbers).
# Codex c20261212-045213 .. -061746. Revert: drop the install_durable_metrics call in main().
class DurableMetrics:
  """jax.monitoring scalar listener; process 0 writes ROOT/<axis>/<step>.<launch>.json every flush_s seconds."""
  KEEP_STEPS = 8

  def __init__(self, root, run, write=None, is_lead=None, flush_s=30, launch=None, write_timeout=60):
    import os as os_lib  # pylint: disable=import-outside-toplevel
    import threading  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel
    self.root, self.run = root.rstrip('/'), run
    self.launch = launch or f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os_lib.getpid()}-{os_lib.urandom(3).hex()}"
    self._write = write or self._gcs_write
    self._client = None
    self._init_lock = threading.Lock()   # the first event's setup runs once even if events race
    self._is_lead = is_lead
    self.flush_s, self.write_timeout = flush_s, write_timeout
    self.hung = None   # a write thread that outlived write_timeout (Codex c20261212-052535)
    self.active = None
    self.data, self.dirty, self.dropped, self.late = {}, set(), set(), 0
    self.lock = threading.Lock()
    self.flush_lock = threading.Lock()   # one flush at a time: an older snapshot never lands last
    self.stop = threading.Event()
    self.thread = None
    self.failures = 0
    self.listener_errors, self.listener_errors_reported, self.listener_error = 0, 0, ''

  @staticmethod
  def axis(event):
    return 'actor_step' if event.startswith('actor/') else 'rollout_step'

  @staticmethod
  def scalar(value):
    import numpy as np  # pylint: disable=import-outside-toplevel
    try:
      a = np.asarray(value)
      return float(a.reshape(())) if a.size == 1 and a.dtype.kind in 'biuf' else None
    except (TypeError, ValueError):
      return None

  @staticmethod
  def finite(v):
    import math  # pylint: disable=import-outside-toplevel
    return v if math.isfinite(v) else ('nan' if math.isnan(v) else ('inf' if v > 0 else '-inf'))

  def _gcs_write(self, path, text):
    """google-cloud-storage, pure Python with a per-request timeout; not etils/TensorFlow's GCS file system, whose native
    retries can hold the GIL and stall training (Codex c20261212-053534)."""
    from google.cloud import storage  # pylint: disable=import-outside-toplevel
    if not path.startswith('gs://'):
      raise ValueError(f'not a gs:// path: {path}')
    bucket, _, name = path[len('gs://'):].partition('/')
    if self._client is None:
      self._client = storage.Client()
    blob = self._client.bucket(bucket).blob(name)
    blob.upload_from_string(text, content_type='application/json', timeout=min(30, self.write_timeout))

  def _lead(self):
    if self._is_lead is not None:
      return self._is_lead()
    import jax  # pylint: disable=import-outside-toplevel
    return jax.process_index() == 0

  def listener(self, event, value, **kwargs):
    try:
      if kwargs.get('step') is None:
        return
      if self.active is None:   # first event with a step: the JAX backend is up by now
        with self._init_lock:   # one writer and one exit handler even if first events race (Codex c20261212-053534)
          if self.active is None:
            if not self._lead():
              self.active = False
            else:
              import atexit  # pylint: disable=import-outside-toplevel
              import threading  # pylint: disable=import-outside-toplevel
              thread = threading.Thread(target=self._loop, name='olmicro-metrics', daemon=True)
              thread.start()   # a failure leaves active None: the next event tries again (Codex c20261212-053325)
              self.thread, self.active = thread, True
              atexit.register(self.close)
      if not self.active:
        return
      v = self.scalar(value)
      if v is None:
        return
      event, step = str(event).lstrip('/'), int(kwargs['step'])
      key = (self.axis(event), step)
      with self.lock:
        if key in self.dropped:   # its object holds more than this event: leave it
          self.late += 1
          kept = [k for k in self.data if k[0] == key[0]]
          if kept:   # the newest step of the axis is rewritten, so late_skipped reaches the bucket
            self.dirty.add(max(kept))
          return
        self.data.setdefault(key, {}).setdefault(event, []).append(v)
        self.dirty.add(key)
    except Exception as e:  # pylint: disable=broad-except
      try:   # no print on the training thread (a blocked log write would stall it): the writer thread reports it
        self.listener_errors += 1
        self.listener_error = f'{type(e).__name__}: {e}'[:200]
      except Exception:  # pylint: disable=broad-except
        pass

  def _loop(self):
    while not self.stop.wait(self.flush_s):
      self.flush()

  def flush(self):
    """Writes every changed step whole; a failed write stays pending. Never raises."""
    with self.flush_lock:
      if self.listener_errors != self.listener_errors_reported:
        self.listener_errors_reported = self.listener_errors
        self._fail(f'listener errors so far {self.listener_errors}, last {self.listener_error}')
      try:
        self._flush()
      except Exception as e:  # pylint: disable=broad-except
        self._fail(f'flush {type(e).__name__}: {e}')

  def _flush(self):
    if self.hung is not None:
      t, hkey, box = self.hung
      if t.is_alive():   # storage still stuck: keep everything pending, start no more writes
        return
      self.hung = None
      if not box.get('ok'):   # the late write failed after all: that step is written again (Codex c20261212-052941)
        with self.lock:
          self.dirty.add(hkey)
    with self.lock:
      keys = sorted(self.dirty)
      self.dirty.clear()
      snap = {k: {name: list(vals) for name, vals in self.data[k].items()} for k in keys}
    done = 0
    try:
      for key in keys:
        err = self._write_step(key, snap[key])
        done += 1
        if err == 'timeout':   # this step is in flight (self.hung); the rest wait for it
          break
        if err is not None:
          with self.lock:
            self.dirty.add(key)   # its data is still held: retried on the next pass
    finally:
      with self.lock:   # whatever was not attempted (a timeout, or an error such as a failed thread start) stays pending
        self.dirty.update(keys[done:])
        hung_key = self.hung[1] if self.hung is not None else None
        for ax in {k[0] for k in self.data}:   # memory: once written, keep only the latest KEEP_STEPS steps per axis
          steps = sorted(k[1] for k in self.data if k[0] == ax)
          for old in steps[:-self.KEEP_STEPS]:
            if (ax, old) not in self.dirty and (ax, old) != hung_key:
              del self.data[(ax, old)]
              self.dropped.add((ax, old))

  def _write_step(self, key, snap):
    """Writes one step's object: None, 'timeout' (left in flight as self.hung), or the error text (reported)."""
    import json as json_lib  # pylint: disable=import-outside-toplevel
    import math  # pylint: disable=import-outside-toplevel
    import socket  # pylint: disable=import-outside-toplevel
    import threading  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel
    metrics = {}
    for name, vals in snap.items():
      try:   # one bad metric never stops the step (Codex c20261212-054003, -054903)
        f = [self.finite(x) for x in vals]
        if len(vals) == 1:
          metrics[name] = f[0]
          continue
        ok = [x for x in vals if x == x and abs(x) != float('inf')]
        if not ok:
          mean = 'nan'
        else:
          try:
            mean = math.fsum(ok) / len(ok)
          except OverflowError:   # sums past the float range: a running mean stays in range
            mean = 0.0
            for i, x in enumerate(ok):
              mean += x / (i + 1) - mean / (i + 1)
          mean = self.finite(mean)
        metrics[name] = dict(n=len(vals), last=f[-1], mean=mean, min=min(ok) if ok else 'nan',
                             max=max(ok) if ok else 'nan', nonfinite=len(vals) - len(ok))
      except Exception as e:  # pylint: disable=broad-except
        metrics[name] = dict(error=f'{type(e).__name__}', n=len(vals))
    payload = dict(run=self.run, launch=self.launch, axis=key[0], step=key[1], metrics=metrics,
                   written_at=time.time(), host=socket.gethostname(), late_skipped=self.late)
    path = f'{self.root}/{key[0]}/{key[1]:07d}.{self.launch}.json'
    try:
      text = json_lib.dumps(payload, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as e:   # would fail on every pass: dropped, so later steps are not held up
      self._fail(f'step {key} not serializable, dropped: {type(e).__name__}: {e}')
      return None
    box = {}

    def run():
      try:
        self._write(path, text)
        box['ok'] = True
      except Exception as e:  # pylint: disable=broad-except
        box['err'] = f'{type(e).__name__}: {e}'
    t = threading.Thread(target=run, name='olmicro-metrics-write', daemon=True)
    t.start()
    t.join(self.write_timeout)
    if t.is_alive():
      self.hung = (t, key, box)
      self._fail(f'write {path}: still running after {self.write_timeout} s; later steps wait for it')
      return 'timeout'
    if box.get('ok'):
      return None
    self._fail(f'write {path}: {box.get("err", "no result")}')
    return box.get('err', 'no result')

  def _fail(self, msg):
    try:
      self.failures += 1
      if self.failures <= 5 or self.failures % 100 == 0:
        print(f'OLMICRO_METRICS ({self.failures}) {msg}'[:400], flush=True)
    except Exception:  # pylint: disable=broad-except
      pass

  def close(self, timeout=60):
    """Stops the thread and flushes what is pending (one retry), all within `timeout` seconds even if a write hangs: the
    final flush runs on its own daemon thread (Codex c20261212-052153). A SIGTERM'd process skips this (atexit): it
    loses what arrived since the last pass took its snapshot: up to flush_s plus that pass's writes plus the
    next pass's, each write bounded by write_timeout."""
    if not self.active:
      return
    import threading  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel
    deadline = time.monotonic() + timeout
    self.stop.set()

    def final():   # until nothing is pending or the budget is spent (Codex c20261212-052941, -053325)
      while time.monotonic() < deadline:
        hung = self.hung
        if hung is not None:   # let an in-flight write finish if the budget allows
          hung[0].join(max(0.0, deadline - time.monotonic()))
        self.flush()
        with self.lock:
          if not self.dirty and self.hung is None:
            return
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    try:
      if self.thread is not None:
        self.thread.join(max(0.0, deadline - time.monotonic()))
      t = threading.Thread(target=final, name='olmicro-metrics-final', daemon=True)
      t.start()
      t.join(max(0.0, deadline - time.monotonic()))
      # past the deadline: no report (a blocked log write must not hold exit; Codex c20261212-053534)
    except Exception:  # pylint: disable=broad-except
      pass


def install_durable_metrics(values):
  """Registers a DurableMetrics listener for this run (see above); returns it, or None without OUTPUT and RUN_NAME."""
  import jax  # pylint: disable=import-outside-toplevel
  out, run = values.get('OUTPUT'), values.get('RUN_NAME')
  if not out or not run:
    print('OLMICRO_METRICS off: no OUTPUT or RUN_NAME in the values', flush=True)
    return None
  dm = DurableMetrics(f'{out.rstrip("/")}/{run}/metrics', run)
  jax.monitoring.register_scalar_listener(dm.listener)
  print(f'OLMICRO_METRICS per-step scalars -> {dm.root}/<axis>/<step>.<launch>.json (process 0)', flush=True)
  return dm


class CheckpointPinner:
  """Keeps the weights of every RL checkpoint whose step is divisible by one of PERIODS (user 2026-12-13 'Yes, keep every
  10th', after the math RL-Zero runs' reward peaked near step 65 and fell while each run keeps only its 2 latest
  checkpoints, so the peak could not be evaluated; user 2026-12-14 'Pin every 20th step' to cut storage cost, plus
  every 50th because rl_auto_eval.py evaluates every 50th pinned step: 6 pins per 100 steps instead of 10). On JAX process 0, a daemon thread finds CKPT/<step>/commit_success.txt every POLL_S seconds and, for each
  finalized step divisible by one of PERIODS that has no PINNED marker yet, server-side copies (GCS rewrite, nothing leaves the
  bucket) <step>/model_params/**, commit_success.txt and _CHECKPOINT_METADATA to PINS/<step>/, then writes
  PINS/<step>/PINNED only if every source object was copied with its size. Weights only (~11 GB a step, not the ~43 GB
  train state with Adam moments): at 400 steps that is 24 pins, ~0.26 TB a run (was 40, ~0.43 TB). A step deleted by the trainer's keep-2
  rule mid-copy leaves no PINNED marker and is retried while the source exists. A destination step that has its root
  commit_success.txt is complete even without PINNED (the root marker is copied only after every check passed). Nothing here can raise into training,
  block it or hold the GIL on I/O for long (google-cloud-storage, per-request timeouts)."""
  PERIODS = (20, 50)   # rl_auto_eval.py PERIOD (50) must stay in this set
  LEGACY_PERIOD = 10   # the period before 2026-12-14: such copies only get a missing PINNED marker recovered
  POLL_S = 60   # a step can be pruned once step+2 finalizes (keep 2): two RL steps take minutes, so 60 s still finds it
               # (was 15 s; user 2026-12-14 cut polling)
  KEEP = ('commit_success.txt', '_CHECKPOINT_METADATA')

  def __init__(self, ckpt, pins, client=None, is_lead=None, poll_s=None, timeout=120, periods=None):
    import threading  # pylint: disable=import-outside-toplevel
    for p in (ckpt, pins):
      if not p.startswith('gs://'):
        raise ValueError(f'not a gs:// path: {p}')
    self.bucket_name, _, self.ckpt = ckpt[len('gs://'):].rstrip('/').partition('/')
    pb, _, self.pins = pins[len('gs://'):].rstrip('/').partition('/')
    if pb != self.bucket_name:
      raise ValueError(f'pins must be in the checkpoint bucket {self.bucket_name}, not {pb}')
    self._client, self._is_lead = client, is_lead
    self.poll_s = self.POLL_S if poll_s is None else poll_s
    self.periods = tuple(self.PERIODS if periods is None else periods)
    self.timeout = timeout
    self.done, self.missed, self.errors, self.last_error = set(), set(), 0, ''
    self.legacy_checked = set()
    self.stop = threading.Event()
    self.thread = None

  def _bucket(self):
    if self._client is None:
      from google.cloud import storage  # pylint: disable=import-outside-toplevel
      self._client = storage.Client()
    return self._client.bucket(self.bucket_name)

  def finalized_steps(self, bucket):
    """Steps whose <step>/commit_success.txt exists. One delimited listing (step folders only, one Class A request)
    plus one metadata read per step folder (Class B), instead of listing every object of the ~43 GB train states every
    poll (user 2026-12-14 'go straight to cutting polling and pin copies', after a $10.84 day of mostly bucket requests
    and storage). Keep-2 leaves 2-3 step folders, so a poll is ~1 listing and ~3 reads."""
    import re  # pylint: disable=import-outside-toplevel
    pat = re.compile(re.escape(self.ckpt) + r'/(\d+)/$')
    it = self._client.list_blobs(self.bucket_name, prefix=self.ckpt + '/', delimiter='/', timeout=self.timeout)
    for _ in it:   # objects directly under the prefix (none expected); iterating fills it.prefixes page by page
      pass
    steps = set()
    for p in it.prefixes:
      m = pat.match(p)
      if m and bucket.blob(f'{self.ckpt}/{m.group(1)}/commit_success.txt').exists(timeout=self.timeout):
        steps.add(int(m.group(1)))
    return steps

  @classmethod
  def complete(cls, names):
    """Whether a step's listing (names relative to the step) holds a whole Orbax OCDBT model_params item: the root
    files, the item's own index files, and for every writer process seen its array metadata, OCDBT manifest and at
    least one data file (layout of rl-eval-pins/.../70, 2026-12-13). A shard pruned before the first listing then shows
    as a missing index file in most cases; data files under d/ cannot be counted (Codex c20261213-001012)."""
    import re  # pylint: disable=import-outside-toplevel
    need = set(cls.KEEP) | {f'model_params/{f}' for f in ('_METADATA', 'manifest.ocdbt', 'commit_success.txt', '_sharding')}
    if not need <= names:
      return False
    # writer processes = those with an OCDBT manifest: a host that Orbax's replica selection gave no shards may have
    # array metadata but no manifest or data, so only manifests demand data (Codex c20261213-002146). Known limit: a
    # pruned data file under d/ is not detectable from names alone; the before/after listings catch an ongoing prune.
    writers = {m.group(1) for n in names for m in [re.match(r'model_params/ocdbt\.process_(\d+)/manifest\.ocdbt$', n)] if m}
    return bool(writers) and all(any(n.startswith(f'model_params/ocdbt.process_{p}/d/') for n in names) for p in writers)

  def pin(self, bucket, step):
    """Copies one step; True when its PINNED marker exists afterwards."""
    import json as json_lib  # pylint: disable=import-outside-toplevel
    src, dst = f'{self.ckpt}/{step}/', f'{self.pins}/{step}/'
    marker = bucket.blob(dst + 'PINNED')
    if marker.exists(timeout=self.timeout):
      return True
    def listing():
      return [b for b in self._client.list_blobs(self.bucket_name, prefix=src, timeout=self.timeout)
              if b.name[len(src):].startswith('model_params/') or b.name[len(src):] in self.KEEP]
    objs = listing()
    if not self.complete({b.name[len(src):] for b in objs}):
      return False   # an incomplete listing (the step is being deleted): nothing written
    # the weights first, then the metadata, the commit marker last: an interrupted copy never looks committed to a
    # loader that does not read PINNED (Codex c20261213-000229)
    rank = {'model_params/commit_success.txt': 1, '_CHECKPOINT_METADATA': 2, 'commit_success.txt': 3}   # markers last (c20261213-003106)
    objs.sort(key=lambda b: (rank.get(b.name[len(src):], 0), b.name))
    total = 0
    first_marker = next(b for b in objs if rank.get(b.name[len(src):], 0))   # objs is sorted: data, then markers
    for b in objs:
      if b is first_marker:
        # before any marker file: the source must still be the same complete step (a prune that began before or
        # during the copy changes the listing), so a rejected copy never shows commit_success.txt (Codex c20261213-000715)
        after = {(x.name, x.size) for x in listing()}
        if after != {(x.name, x.size) for x in objs}:
          raise RuntimeError(f'source step {step} changed during the copy ({len(objs)} -> {len(after)} objects); not pinned')
        # still one of the two newest finalized steps: then step+2 has not committed, so Orbax has not started pruning
        # this step at any point of the copy (Codex c20261213-002751)
        if step not in sorted(self.finalized_steps(bucket))[-2:]:
          raise RuntimeError(f'step {step} became older than the two newest finalized steps during the copy; not pinned')
      d = bucket.blob(dst + b.name[len(src):])
      token = None
      while True:   # rewrite returns a token until a large object is fully copied
        token, _, _ = d.rewrite(b, token=token, timeout=self.timeout)
        if token is None:
          break
      d.reload(timeout=self.timeout)
      if d.size != b.size:
        raise RuntimeError(f'size mismatch for {d.name}: {d.size} != {b.size}')
      total += b.size or 0
    marker.upload_from_string(json_lib.dumps(dict(step=step, source=f'gs://{self.bucket_name}/{src}', objects=len(objs),
                                                  bytes=total)), content_type='application/json', timeout=self.timeout)
    print(f'OLMICRO_PIN step {step}: {len(objs)} objects, {total / 2**30:.1f} GiB -> gs://{self.bucket_name}/{dst}',
          flush=True)
    return True

  def poll_once(self):
    bucket = self._bucket()
    steps = sorted(self.finalized_steps(bucket))
    newest = set(steps[-2:])   # Orbax prunes a step only after two newer ones finalize: these two are not being pruned
    for step in steps:
      if step in self.done:
        continue
      if all(step % q for q in self.periods):
        # a tenth step pinned under the old every-10th rule (before 2026-12-14) whose PINNED upload failed: publish the
        # marker for the complete copy, never copy weights for it (Codex c20261214-091422); checked once per launch
        if step % self.LEGACY_PERIOD == 0 and step not in self.legacy_checked:
          try:
            if bucket.blob(f'{self.pins}/{step}/commit_success.txt').exists(timeout=self.timeout) and \
                not bucket.blob(f'{self.pins}/{step}/PINNED').exists(timeout=self.timeout):
              bucket.blob(f'{self.pins}/{step}/PINNED').upload_from_string(
                  '{"step": %d, "recovered": true}' % step, content_type='application/json', timeout=self.timeout)
            self.legacy_checked.add(step)
          except Exception as e:  # pylint: disable=broad-except
            self.errors += 1
            self.last_error = f'legacy step {step} marker: {type(e).__name__}: {e}'[:300]
        continue
      if step not in newest:   # possibly mid-prune: never copy it (Codex c20261213-002611); a missed pin step is logged
        if step not in self.missed and bucket.blob(f'{self.pins}/{step}/PINNED').exists(timeout=self.timeout):
          self.done.add(step)   # pinned by an earlier launch
          continue
        # the destination's root commit marker is copied only after every check passed: such a copy is complete even
        # if its PINNED upload failed, so publish PINNED now (Codex c20261213-003106)
        if step not in self.missed and bucket.blob(f'{self.pins}/{step}/commit_success.txt').exists(timeout=self.timeout):
          try:
            bucket.blob(f'{self.pins}/{step}/PINNED').upload_from_string(
                '{"step": %d, "recovered": true}' % step, content_type='application/json', timeout=self.timeout)
            self.done.add(step)
            continue
          except Exception as e:  # pylint: disable=broad-except
            self.errors += 1
            self.last_error = f'step {step} marker: {type(e).__name__}: {e}'[:300]
            continue   # retried on the next poll, never marked missed (Codex c20261213-003442)
        if step not in self.missed:
          self.missed.add(step)
          print(f'OLMICRO_PIN step {step} missed: already older than the two newest finalized steps', flush=True)
        continue
      try:
        if self.pin(bucket, step):
          self.done.add(step)
      except Exception as e:  # pylint: disable=broad-except
        self.errors += 1
        self.last_error = f'step {step}: {type(e).__name__}: {e}'[:300]
        if self.errors <= 5 or self.errors % 50 == 0:
          print(f'OLMICRO_PIN error {self.errors}: {self.last_error}', flush=True)

  def _loop(self):
    while not self.stop.is_set():
      try:
        self.poll_once()
      except Exception as e:  # pylint: disable=broad-except
        self.errors += 1
        self.last_error = f'poll: {type(e).__name__}: {e}'[:300]
        if self.errors <= 5 or self.errors % 50 == 0:
          print(f'OLMICRO_PIN error {self.errors}: {self.last_error}', flush=True)
      self.stop.wait(self.poll_s)

  def start(self):
    import threading  # pylint: disable=import-outside-toplevel
    lead = self._is_lead() if self._is_lead is not None else __import__('jax').process_index() == 0
    if not lead:
      return False
    self.thread = threading.Thread(target=self._loop, name='olmicro-pin', daemon=True)
    self.thread.start()
    # no exit hook: a pass at interpreter exit could hold process 0 past JAX's multi-host shutdown barrier (Codex
    # c20261213-000715), and a finished run's last checkpoints are never pruned, so its final step stays available
    return True

  def close(self):
    """Stops the loop (tests); the daemon thread is otherwise left to end with the process."""
    self.stop.set()


def install_checkpoint_pinner(values):
  """Starts a CheckpointPinner for this run (OUTPUT/RUN/checkpoints/actor -> <OUTPUT's parent>/rl-eval-pins/RUN, the
  folder the manual step-70 pin used); None without OUTPUT and RUN_NAME, or for a non-gs:// OUTPUT."""
  out, run = (values.get('OUTPUT') or '').rstrip('/'), values.get('RUN_NAME')
  if not out.startswith('gs://') or not run or '/' not in out[len('gs://'):]:
    print('OLMICRO_PIN off: no gs:// OUTPUT or RUN_NAME in the values', flush=True)
    return None
  pins = f'{out.rsplit("/", 1)[0]}/rl-eval-pins/{run}'
  p = CheckpointPinner(f'{out}/{run}/checkpoints/actor', pins)
  if p.start():
    print(f'OLMICRO_PIN finalized steps divisible by {" or ".join(map(str, p.periods))}: weights -> {pins}/<step>/ (process 0)', flush=True)
  return p


def main():
  import layouts  # pylint: disable=import-outside-toplevel
  values = json.loads(os.environ['OLMICRO_RL_VALUES'])
  if is_profile_run(values.get('RUN_NAME')) and any(os.environ.get(k) != v for k, v in PROFILE_ENV.items()):
    # the multi-host scheduler controls the science launch sets (remote.sh sci_env; Codex c20261211-130442): one string
    # hash order on every controller, no random request-id suffix, no wall-clock prefill batching. PYTHONHASHSEED only
    # takes effect at interpreter start, so re-exec once, before JAX or vLLM is imported.
    env = dict(os.environ, **PROFILE_ENV)
    os.execve(sys.executable, [sys.executable] + sys.argv, env)
  acc = os.environ['OLMICRO_RL_LAYOUT']
  layout = layouts.LAYOUTS[acc]
  profile = is_profile_run(values.get('RUN_NAME'))
  speedup = values.get('RUN_NAME') in SPEEDUP_RUNS or profile   # a profile measures the speed-up runs' settings
  if speedup and acc in SPEEDUP_MAX_NUM_SEQS:
    layout['max_num_seqs'] = SPEEDUP_MAX_NUM_SEQS[acc]
  if speedup and acc in SPEEDUP_HBM:
    layout['hbm'] = SPEEDUP_HBM[acc]
  print(f"OLMICRO_RL layout {acc} max_num_seqs={layout['max_num_seqs']} hbm={layout.get('hbm')} "
        f"speedups={'on' if speedup else 'off'}", flush=True)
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
  if speedup:   # no sampler-mismatch pass
    resolved.write_text(mismatch_off(resolved.read_text()))
    print('OLMICRO_RL measure_sampler_mismatch off (speed-up)', flush=True)
  os.environ.setdefault('NEW_MODEL_DESIGN', '1')
  os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
  if not profile:   # each step's scalars to the run's bucket (W&B here is offline and lost with the host)
    install_durable_metrics(values)
    try:   # every 20th and 50th step's weights kept for evals (user 2026-12-13, 2026-12-14); never stops a launch
      install_checkpoint_pinner(values)
    except Exception as e:  # pylint: disable=broad-except
      print(f'OLMICRO_PIN not started: {type(e).__name__}: {e}'[:300], flush=True)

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
  if speedup:   # update on fewer padding columns
    install_pad_trim()
  if values.get('RUN_NAME') in OVERLONG_FILTER_RUNS:   # truncated completions get no loss
    install_overlong_filter()
  install_group_outcomes()   # logging only: all-correct / all-wrong groups per step
  # resume from an RL checkpoint (DuplicateSpecError in tunix's restore target); single host: the training placement
  patch_restore_shardings(training_placement=layout['hosts'] == 1)

  chunk =int(values.get('LOGPS_CHUNK', 1024))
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
  if profile or values.get('RUN_NAME') in GDN_PLACEMENT_RUNS:   # GDN states keep their layout across decode steps
    install_gdn_cache_placement()

  # vLLM is built from the base actor before the trainer restores an RL checkpoint, and train_rl resyncs the rollout
  # engine only inside its pre-training eval (num_test_batches > 0, 0 here): after a resume the first rollout would sample
  # from the base weights. Sync it from the (restored) actor right after the components are built (Codex 2026-12-04).
  original_create = train_rl.create_rl_components

  @functools.wraps(original_create)
  def create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs):
    out = original_create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs)
    if profile:   # time the engine's decode steps, then stop: no RL step, no checkpoint
      llm = out[0].rollout._sampler.llm  # pylint: disable=protected-access
      if llm is None:
        raise RuntimeError('decode profile: the vLLM sampler runs in server mode (no LLM object to drive)')
      decode_profile(llm, str(run_dir))
      try:
        print('OLMICRO_PROFILE done', flush=True)
      except Exception:  # pylint: disable=broad-except   (a full log disk: the profile itself completed)
        pass
      raise SystemExit(0)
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
