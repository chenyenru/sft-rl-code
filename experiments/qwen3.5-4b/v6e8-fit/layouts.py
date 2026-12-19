"""Hardware layouts for the Qwen3.5-4B v6e-8 fit check (DESIGN.md): one us-east5 v6e-8 (1 host, 8 chips of 31.25 GB).

RL (entry.py, recipe.yml; 32 prompts x 8 completions per step): the trainer is FSDP over all 8 chips (fp32 weights,
gradients and both Adam moments of 4.21B parameters are ~67 GB, ~8.4 GB per chip). Micro 1 prompt = 8 completions, one
sequence per chip. tunix's micro batch counts prompts, so 8 chips cannot hold less than one sequence each.
vLLM: one scheduler (rollout DP 1), TP 4 x rollout EP 2 with enable_dp_attention. Qwen3.5 has 4 KV heads, which TP 8
cannot split. tpu-inference turns EP into attention data parallelism (2 ranks), as the E4B RL layouts do (TP 2 x EP 8
on v5p) and the OLMicro v6e-32 layout (TP 16 x EP 2). 16 key / 32 value GDN heads, 16 query heads, hidden 2,560 and MLP
9,216 all divide by 4. max_num_seqs is per attention-DP rank and admits a whole dynamic-sampling round,
(32 + 16 extra prompts) x 8 = 384 = 192 x 2. hbm 0.35 is ~10.9 GB per chip for vLLM; entry.py frees its KV/GDN cache
before trainer-side work. The trainer state stays on the chips (offload off, as on the OLMicro v6e-32 and E4B layouts).
SFT (sft_smoke.py, sft_recipe.json): FSDP 8 x TP 1, per_device_batch_size 1 (fsdp8-pdbs1, the E4B v6e-8 SFT layout):
8 rows per microbatch, 16 microbatches per 128-row update.
hosts is the TPU worker count and devices the JAX device count.
"""
LAYOUTS = {
    'v6e-8': dict(hosts=1, devices=8, micro=1, fsdp=8, tp=1, rollout_dp=1, rollout_tp=4, rollout_ep=2, dp_attention=True,
                  split_axes=True, max_num_seqs=192, offload=False, hbm=0.35, block_size=256),
}
SFT_LAYOUTS = {
    'v6e-8': dict(name='fsdp8-pdbs1', devices=8, processes=1, ici_fsdp_parallelism=8, ici_tensor_parallelism=1,
                  per_device_batch_size=1.0, extra_args=[]),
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
