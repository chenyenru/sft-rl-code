"""Hardware layout for the OLMicro-1.4B RL-Zero replication (32 prompts x 8 rollouts per step, 1,024 + 32,768 tokens).

One europe-west4-a v6e-8 (1 host, 8 chips of 31.25 GB): the OLMicro-2.7B v6e-8 layout of label-budget/rl/layouts.py
unchanged. fp32 weights, Adam moments and gradients for 1.42B parameters are ~22.8 GB, so the trainer is FSDP over all 8
chips (~2.84 GB per chip, against ~5.4 GB at 2.7B); micro 1 prompt = 8 completions, one per chip. vLLM runs one replica at
TP 8 (16 GDN heads and 8 KV heads split evenly), 256-token pages (tpu-inference uses 16 above 8K, and the adapter pads
every page to the full GDN state), and stays resident during the update (offload is a no-op for MaxTextVllmSampler):
the recipe's hbm_utilization_vllm 0.35 is ~10.9 GB per chip. The 2.7B smoke on this layout failed its first train step at
a 9,216-token cap with 22.37 of 31.24 GB in use (E0101, 2026-12-04); 1.4B frees ~2.6 GB per chip. Whether the update fits
at 33,792 tokens is what the smoke checks (DESIGN.md: fallbacks hbm 0.25, then a 16K cap).
Multi-host us-central1-b v6e-32 (8 workers x 4 chips) and v6e-64 (16 workers x 4 chips), added 2026-12-06 after the
v6e-8 update failed at 17,408 tokens (33.23 of 31.24 GiB of per-sequence activations; DESIGN.md): the OLMicro-2.7B
layouts of src/sftrl/hw/layouts/olmicro-2.7b-rl.json copied unchanged (the 2.7B completed 2 updates at 16K on a
central1 v6e-32 with them). The 1.4B has the 2.7B's attention and GDN head counts, so rollout TP 16 splits the same
way, and hidden 1,280 / intermediate 10,240 / vocab 100,352 divide by trainer TP 4 and FSDP 8 or 16. Trainer TP 4 splits
each sequence's MLP and head activations four ways, where the v6e-8 layout kept a whole sequence on one chip.
hosts is the TPU worker count and devices the JAX device count.
"""
LAYOUTS = {
    'v6e-8': dict(hosts=1, devices=8, micro=1, fsdp=8, tp=1, rollout_dp=1, rollout_tp=8, max_num_seqs=256, offload=True,
                  block_size=256),
    'v6e-32': dict(hosts=8, devices=32, micro=1, fsdp=8, tp=4, rollout_dp=1, rollout_tp=16, max_num_seqs=64, offload=False,
                   rollout_ep=2, dp_attention=True, split_axes=True, hbm=0.3, block_size=256),
    'v6e-64': dict(hosts=16, devices=64, micro=2, fsdp=16, tp=4, rollout_dp=1, rollout_tp=16, max_num_seqs=32, offload=False,
                   rollout_ep=4, dp_attention=True, split_axes=True, hbm=0.3, block_size=256),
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
