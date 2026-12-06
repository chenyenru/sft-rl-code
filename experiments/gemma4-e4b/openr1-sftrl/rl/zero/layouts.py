"""Hardware layouts for the Gemma 4 E4B RL-Zero recipe (32 prompts x 8 rollouts per step, 1,024 + 16,384 tokens).

E4B has ~7.5B stored parameters (4B effective; the per-layer embedding table is 262,144 x 42 x 256 = 2.8B of them), so
fp32 weights, gradients and two Adam moments are ~120 GB: FSDP over all chips of a v5p-32 (16 chips of 95 GB) is ~7.5 GB
per chip. Multi-host v5p, run as ordinary multi-controller JAX (one entry.py per host, no Pathways): entry.py calls
jax.distributed.initialize itself (recipe skip_jax_distributed_system: true) and sets MAXTEXT_VLLM_GLOBAL_MESH, as the Gemma 4 26B GRPO did on v5p-32/64
(~/jobman-controller/experiments/grpo-gsm8k-20260912, 233 steps on v5p-64 with fp32 weights).

Rollout: one vLLM scheduler (rollout DP 1; replicated schedulers on multi-controller JAX can enqueue different programs),
vLLM TP 2 x rollout EP (devices / 2) with enable_dp_attention, the 26B GRPO's v5p shape (TP 2 x EP 8 on v5p-32, TP 2 x
EP 16 on v5p-64). E4B has 8 query heads and 2 KV heads, so TP 2 holds 1 KV head and 4 query heads per chip; tunix
passes EP only to tpu-inference's sharding strategy, which turns it into attention data parallelism (attn_dp_expert),
splitting the batch devices/2 ways. max_num_seqs is per attention-DP rank and admits a whole dynamic-sampling round,
(32 + 16 extra prompts) x 8 = 384 sequences in one tunix call (Codex 2026-12-04): 48 x 8 ranks (v5p-32) = 24 x 16 ranks
(v5p-64). The dense MLP is sharded over the TP axis only (bf16 E4B is ~15 GB, ~7.5 GB per
chip at TP 2). Not verified on hardware for E4B; the smoke test decides.

rl_offload_to_cpu is off: with it on, tunix keeps the trainer state in pinned host memory and the first weight sync's
cross-mesh device_put rejects it ('PjRtBuffer's memory kind ... pinned_host vs ... device', smoke 2026-12-04; the 26B
GRPO needed a serial-residency patch for this). E4B's fp32 trainer state is ~7.5 GB per chip, so it stays on device.

Training microbatches count prompts (x 8 completions), and flash attention needs the microbatch's completions to divide
over FSDP: micro 2 on v5p-32 (16 completions, one per chip), micro 4 on v5p-64. hosts is the TPU worker count, devices
the JAX device count (v5p: one device per chip).
"""
LAYOUTS = {
    'v5p-32': dict(hosts=4, devices=16, micro=2, fsdp=16, tp=1, rollout_dp=1, rollout_tp=2, rollout_ep=8, max_num_seqs=48,
                   offload=False, dp_attention=True),
    'v5p-64': dict(hosts=8, devices=32, micro=4, fsdp=32, tp=1, rollout_dp=1, rollout_tp=2, rollout_ep=16, max_num_seqs=24,
                   offload=False, dp_attention=True),
    # v6e-32 (user 2026-12-05, 'one v6e-32 has become available', after the v5ps stayed gone 27 h): 8 hosts of 4 chips of
    # 31.25 GiB, us-east5-b (same region and bucket). Not run on hardware.
    # Rollout vLLM TP 8 x EP 4 with dp-attention: at TP 2 the bf16 copy (MLP sharded over TP only) is ~7.5 GB per chip,
    # which with the ~3.75 GB of fp32 trainer state leaves almost nothing of the 0.4 x 31.25 GiB vLLM budget for KV.
    # tpu-inference turns TP 8 with 2 KV heads into attention DP 4 x TP 2 (still 1 KV head per chip) and EP 4 into
    # attn_dp_expert, so 16 attention ranks x 24 = 384 sequences, the same round as v5p-64. The 108,000-block KV override
    # is spread over 16 ranks instead of 8, so its per-chip share is about half of v5p-32's.
    # Trainer FSDP 16 x TP 2, micro 2 (16 completions, one per FSDP rank): OLMicro's FSDP-only v6e-64 layout ran out of
    # HBM in its first train step (34 GB of temporaries for one 33,792-token sequence per chip, chunked log-probs on);
    # TP 2 splits the MLP, attention heads (8 query, 2 KV) and vocab chunks over 2 chips. A 16 x 2 mesh on the 4 x 8
    # physical topology needs allow_split_physical_axes (OLMicro's v6e layouts set it for the same reason).
    # hbm_utilization_vllm 0.5: tpu-inference sizes the cache from the worker's 4 local chips (4 x 31.25 GiB x util) minus
    # what is resident (~3.5 GiB trainer state + ~7.8 GiB bf16 sampler weights per chip, the per-layer embeddings
    # replicated), which at 0.4 leaves ~5 GiB per worker, and a nonpositive result aborts before the 108,000-block override
    # applies (Codex c20261205-012647). The override then fixes the cache at ~2.9 GiB per chip, so 0.5 changes the startup
    # check, not the memory used.
    'v6e-32': dict(hosts=8, devices=32, micro=2, fsdp=16, tp=2, rollout_dp=1, rollout_tp=8, rollout_ep=4, max_num_seqs=24,
                   offload=False, dp_attention=True, split_axes=True, hbm=0.5),
}


def command_args(acc):
  l = LAYOUTS[acc]
  return ['train_micro_batch_size=%d' % l['micro'], 'ici_fsdp_parallelism=%d' % l['fsdp'],
          'ici_tensor_parallelism=%d' % l['tp'], 'rollout_data_parallelism=%d' % l['rollout_dp'],
          'rollout_tensor_parallelism=%d' % l['rollout_tp'], 'rollout_expert_parallelism=%d' % l['rollout_ep'],
          'max_num_seqs=%d' % l['max_num_seqs'], 'rl_offload_to_cpu=%s' % str(l['offload']).lower(),
          'enable_dp_attention=%s' % str(l['dp_attention']).lower()] + (
              ['allow_split_physical_axes=true'] if l.get('split_axes') else []) + (
              ['hbm_utilization_vllm=%s' % l['hbm']] if 'hbm' in l else [])
