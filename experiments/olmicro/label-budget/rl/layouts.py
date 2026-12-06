"""Hardware layouts for the OLMicro-2.7B RL recipe (32 prompts x 8 rollouts per step, 1,024 + 32,768 tokens).

v6e-8, one host, 8 chips of 32 GB (v5p-8: 4 chips of 95 GB). fp32 weights, Adam moments and gradients for 2.7B parameters are ~43 GB, so the
trainer is FSDP over all 8 chips (~5.4 GB per chip); vLLM holds a bf16 copy per data-parallel replica (5.4 GB) and is
offloaded during the update (every completed GRPO run here used offload). The step-0 probe measured 1,129 tok/s per
v6e chip at 4K tokens with 200 sequences per chip. A smoke test checks that the update fits at 33,792 tokens.

v6e-32 is 8 hosts of 4 chips, run as ordinary multi-controller JAX (one entry.py per host, no Pathways; entry.py calls
jax.distributed.initialize and sets MAXTEXT_VLLM_GLOBAL_MESH). Rollout data parallelism stays 1 there: replicated vLLM
schedulers sample independently on each controller and can enqueue different programs (Gemma GRPO, run_nonpathways.sh,
2026-09). MaxText needs rollout dp x tp x ep = 32 devices, and vLLM needs its TP to divide the 16 query heads, so the
one scheduler runs as vLLM TP 16 with rollout EP 2 and enable_dp_attention. Tunix passes EP only to tpu-inference's
sharding strategy, which turns TP 16 into attention DP 2 x TP 8 (8 KV heads, bf16 cache) and moves EP 2 to attn_dp_expert:
each chip holds 2 of the 16 GDN heads and 1 KV head as on v6e-8, and attention batches are split 4 ways (the MaxText
adapter shards the dense MLP 16 ways, attn_dp x model, replicated over attn_dp_expert). max_num_seqs is per attention-DP
rank (tpu-inference max_num_reqs = ranks x max_num_seqs, one GDN state slot each): 64 x 4 ranks = the 256 sequences of a
step; 256 per rank would reserve ~1,028 slots, more than the pool budget, which global-mesh telemetry computes from the
host's 4 local chips (Codex 2026-12-03). Not verified on hardware. Training microbatches count prompts (x 8 completions) and flash attention needs the
microbatch to divide over FSDP, so v6e-32 uses micro 4 (32 completions, one per chip, like micro 1 on v6e-8).
hosts is the TPU worker count and devices the JAX device count.
"""
# block_size: vLLM's attention page in tokens. tpu-inference picks 16 for any max_model_len > 8,192 (a VMEM workaround),
# and the hybrid KV manager (MaxText adapter) pads every page to all GDN groups' recurrent state (~24 MB at TP 1), so
# vLLM's startup check charged ~52 GiB for one 34,048-token request on v6e-32 (2026-12-04). The state is per request, so
# 256-token pages cut that 16x (133 pages). 256 is the largest page tpu-inference itself uses (max_model_len <= 8,192).
LAYOUTS = {
    # rollout TP 8 (one replica over all chips): the adapter pads every hybrid cache page to hold the full GDN recurrent
    # state, ~3 MB per token per replica at 16-token pages, so a 1-chip replica could not hold one 9,472-token request
    # (smoke attempt 2026-12-03: 28.8 GiB needed, 21.4 GiB free). TP 8 splits the 16 GDN heads and 8 KV heads evenly.
    'v6e-8': dict(hosts=1, devices=8, micro=1, fsdp=8, tp=1, rollout_dp=1, rollout_tp=8, max_num_seqs=256, offload=True,
                  block_size=256),
    # v5p-8: one host, 4 chips of 95 GB (380 GB in all vs 256 GB). Trainer FSDP 4 (~10.8 GB of fp32 state per chip);
    # rollout TP 4, one replica over all chips (16 GDN heads and 8 KV heads split evenly). Not yet run on v5p.
    'v5p-8': dict(hosts=1, devices=4, micro=1, fsdp=4, tp=1, rollout_dp=1, rollout_tp=4, max_num_seqs=256, offload=True,
                  block_size=256),
    # v6e-32: trainer FSDP 32 (~1.35 GB of fp32 state per chip); rollout as described above. Not yet run.
    # offload off: on multi-host the first trainer -> vLLM sync from host-offloaded state fails (E4B RL-Zero smoke,
    # 2026-12-04, v5p-32); the fp32 trainer state is ~1.35 GB per chip here, so it stays on the TPU
    # Trainer FSDP 8 x TP 4, micro 1 (8 completions, one per FSDP rank; 32 accumulation steps), split physical axes and
    # vLLM hbm 0.30: the same memory fix as v6e-64 (that layout's FSDP-only trainer ran out of HBM in its first train step
    # with one 33,792-token sequence per chip, 2026-12-04 21:07Z; user 'Also allow v6e-32' after 'TP 4 on the v6e-64').
    'v6e-32': dict(hosts=8, devices=32, micro=1, fsdp=8, tp=4, rollout_dp=1, rollout_tp=16, rollout_ep=2, max_num_seqs=64,
                   offload=False, dp_attention=True, block_size=256, hbm=0.30, split_axes=True),
    # v6e-64 (user 2026-12-04: 'use rebecca-jobman-east5b-v6e64-one-...', cap 600): 16 hosts of 4 chips, the v6e-32 recipe
    # scaled. Trainer FSDP 64 (~0.68 GB of fp32 state per chip), micro 8 (64 completions, one per chip). Rollout: MaxText
    # needs dp x tp x ep = 64, vLLM TP must divide the 16 query heads, so TP 16 with rollout EP 4 and dp_attention:
    # tpu-inference makes that attention DP 2 x TP 8 with EP 4 on attn_dp_expert, so attention batches split 8 ways and
    # max_num_seqs 32 per rank x 8 = the 256 sequences of a step; each chip still holds 2 of the 16 GDN heads and 1 KV
    # head. Not run on hardware (neither is v6e-32).
    # Trainer FSDP 16 x TP 4, micro 2 (16 completions, one per FSDP rank): the first v6e-64 attempt (2026-12-04 21:07Z,
    # FSDP 64 / micro 8) finished its rollout and then ran out of HBM in the first train step (HLO temporaries 34.02G >
    # 31.24G per chip), likely the full-vocab logits of one 33,792-token sequence per chip with vLLM resident; TP 4 shards
    # logits (vocab), attention heads and the MLP 4 ways (user 2026-12-04: 'TP 4 on the v6e-64').
    # The 8x8 physical topology needs allow_split_physical_axes for a 16 x 4 mesh (JAX's mesh builder refuses it otherwise;
    # Codex c20261204-141017). vLLM stays resident through the update, so its share drops from 0.45 to 0.30 (~4.7 GiB per
    # chip back for the train step; each attention rank holds only 32 sequences).
    'v6e-64': dict(hosts=16, devices=64, micro=2, fsdp=16, tp=4, rollout_dp=1, rollout_tp=16, rollout_ep=4, max_num_seqs=32,
                   offload=False, dp_attention=True, block_size=256, hbm=0.30, split_axes=True),
}


def command_args(acc):
  l = LAYOUTS[acc]
  return ['train_micro_batch_size=%d' % l['micro'], 'ici_fsdp_parallelism=%d' % l['fsdp'],
          'ici_tensor_parallelism=%d' % l['tp'], 'rollout_data_parallelism=%d' % l['rollout_dp'],
          'rollout_tensor_parallelism=%d' % l['rollout_tp'], 'max_num_seqs=%d' % l['max_num_seqs'],
          'rl_offload_to_cpu=%s' % str(l['offload']).lower()] + (
              ['enable_dp_attention=true'] if l.get('dp_attention') else []) + (
              ['rollout_expert_parallelism=%d' % l['rollout_ep']] if 'rollout_ep' in l else []) + (
              ['skip_jax_distributed_system=false'] if l['hosts'] > 1 else []) + (
              ['hbm_utilization_vllm=%s' % l['hbm']] if 'hbm' in l else []) + (
              ['allow_split_physical_axes=true'] if l.get('split_axes') else [])
