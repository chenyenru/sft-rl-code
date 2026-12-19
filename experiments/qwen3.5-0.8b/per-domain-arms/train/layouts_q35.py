"""Hardware layouts for the Qwen3.5-0.8B per-domain runs (TRACK-T.md): one us-east5 v6e-8 per run (DESIGN.md, Platform).

The interface of experiments/olmicro/label-budget/rl/layouts.py (LAYOUTS[acc], command_args(acc)), which the
label-budget RL entry reads as the module `layouts` (rl_entry_q35.py installs this one under that name), plus
SFT_LAYOUTS for sft_q35.py / run_sft.py.

RL, v6e-8 (one host, 8 chips of 31.25 GB): the trainer is FSDP 8 x TP 1 (fp32 weights, gradients and both Adam moments of
~0.85B text-decoder parameters are ~14 GB, ~1.7 GB per chip), micro 1 prompt (its 8 completions, one sequence per
chip). vLLM: TP 2 x expert-parallel 4 with enable_dp_attention, so 4 attention-data-parallel ranks: Qwen3.5-0.8B has 2 KV
heads, which a larger TP cannot split (the 4B smoke's lesson: TP must divide the KV heads); its 8 query heads, 16 GDN
key/value heads, hidden 1,024 and MLP 3,584 all divide by 2. max_num_seqs is per attention rank and admits a whole
dynamic-sampling round, (32 + 16 extra prompts) x 8 = 384 = 96 x 4. hbm 0.35 (~10.9 GB per chip): weights ~0.9 GB per
chip, KV ~6 KB per token per chip (6 attention layers x 1 KV head x 256 x 2 x bf16), GDN state ~9.4 MB per sequence, so
96 sequences of ~12K tokens fit. The label-budget entry frees vLLM's cache before trainer-side work; nothing is offloaded.
SFT, v6e-8: FSDP 8 x TP 1, per_device_batch_size 2 (16 rows per microbatch, 4 microbatches per 64-row update).
v6e-32 (8 hosts x 4 chips; us-east5 has more of these than v6e-8s): worker 0 alone, as a standalone 4-chip slice
(TPU_CHIPS_PER_PROCESS_BOUNDS 2,2,1, t_host.sh exports the environment; the other 7 hosts stay idle). For the gate and
the smokes, and for a run that names it in its job's accs (a run keeps the layout it started on: run_sft refuses a
restore under another). RL: FSDP 4, micro 1 prompt (2 sequences per chip), vLLM TP 2 x EP 2 (2 attention ranks, 192
sequences each). SFT: FSDP 4, per_device_batch_size 2 (8 rows per microbatch, 8 microbatches per update).
hosts is the TPU worker count and devices the JAX device count.
"""
LAYOUTS = {
    'v6e-8': dict(hosts=1, devices=8, micro=1, fsdp=8, tp=1, rollout_dp=1, rollout_tp=2, rollout_ep=4, dp_attention=True,
                  split_axes=True, max_num_seqs=96, offload=False, hbm=0.35, block_size=256),
    'v6e-32': dict(hosts=1, devices=4, micro=1, fsdp=4, tp=1, rollout_dp=1, rollout_tp=2, rollout_ep=2, dp_attention=True,
                   split_axes=True, max_num_seqs=192, offload=False, hbm=0.35, block_size=256),
}
SFT_LAYOUTS = {
    'v6e-8': dict(name='fsdp8-pdbs2', devices=8, processes=1, ici_fsdp_parallelism=8, ici_tensor_parallelism=1,
                  per_device_batch_size=2.0, extra_args=[]),
    'v6e-32': dict(name='w0-fsdp4-pdbs2', devices=4, processes=1, ici_fsdp_parallelism=4, ici_tensor_parallelism=1,
                   per_device_batch_size=2.0, extra_args=[]),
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
