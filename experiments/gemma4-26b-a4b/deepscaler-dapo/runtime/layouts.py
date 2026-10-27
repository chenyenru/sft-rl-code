"""Hardware layouts for the Gemma 4 26B-A4B DeepScaleR DAPO recipe.

The recipe (16 prompts x 16 samples per rollout step, 8 prompts per optimizer
update, 1,024 prompt + 8,192 response tokens) is identical on every layout;
only its mapping onto the TPU differs. Each host has 4 chips.
"""
import os

PROMPT_TOKENS = 1024
RESPONSE_TOKENS = 8192
TOTAL_TOKENS = PROMPT_TOKENS + RESPONSE_TOKENS
KV_BUFFER = 256
PROMPTS_PER_UPDATE = 8
GENERATIONS = 16
EXTRA_PROMPTS = 8  # dynamic-sampling replacement prompts generated with each mini-batch
# vLLM's TPU KV page size: 16 tokens by default, raised to 32 at 256 sequences ("Increase the page size
# from 16 to 32 to avoid SMEM OOM"). vllm_num_gpu_blocks_override counts these pages, not 128-token blocks.
KV_BLOCK_TOKENS = 32

LAYOUTS = {
    # 4 hosts x 4 chips, 95.7 GiB HBM per chip. New for this recipe (2026-10-09).
    # Resident vLLM (offload=False). Attempt 132385e6: 9,472 x 16-token pages = 151,552 KV tokens,
    # i.e. 16 full-length sequences for 128 requested, so vLLM preempted and recomputed constantly
    # (~500 tok/s); 41.6 GiB/chip in use at rollout. Attempt 88bff6ed: (8 + 8) x 16 = 256 sequences per
    # call over 18,944 x 32-token pages = 606,208 KV tokens (64 full-length sequences), about the cache
    # vLLM sizes itself at hbm_utilization 0.6. Attempt 99b68b0a: the first training micro-batch
    # (16 sequences x 9,216 tokens) needs 55.98 GB of scratch ('jit_accumulate'); with resident vLLM
    # only 50.13 GB were free. So vLLM is offloaded during training (as in every GSM8K production
    # run); gemma_serial_residency resumes it between mini-batches of a rollout step.
    'v5p-32': dict(zones=('us-east5-a',), hosts=4, devices=16, micro=1, fsdp=8, tp=2,
                   rollout_ep=8, max_num_seqs=256, offload=True, kv_blocks=18944, logps_chunk=0),
    # 8 hosts x 4 chips, 31.25 GiB HBM per chip (2026-10-10). Same recipe and micro-batch (one prompt group,
    # 16 x 9,216 tokens), now one sequence per FSDP shard. fp32 state is ~14 GiB/chip (v5p-32: 27.7 GiB over
    # half the chips), and the full-logits training step needed ~28 GB of scratch per sequence on v5p-32
    # (56 GB for 2), dominated by [tokens, 262,144-vocab] fp32 logits. Trainer log-probs are therefore
    # computed from hidden states in 512-token chunks (tunix compute_logps_chunk_size; same values).
    # The KV cache keeps the v5p-32 token count (606,208), spread over twice the chips.
    'v6e-32': dict(zones=('us-east5-b',), hosts=8, devices=32, micro=1, fsdp=16, tp=2,
                   rollout_ep=16, max_num_seqs=256, offload=True, kv_blocks=18944, logps_chunk=512),
}
LAYOUT_KEYS = ('train_micro_batch_size', 'ici_fsdp_parallelism', 'ici_tensor_parallelism',
               'rollout_expert_parallelism', 'rollout_tensor_parallelism', 'max_num_seqs',
               'rl_offload_to_cpu', 'vllm_num_gpu_blocks_override')


def current():
  """The layout for this process's TPU; refuses any other placement."""
  accelerator, zone = os.environ.get('TPU_ACCELERATOR'), os.environ.get('TPU_ZONE')
  layout = LAYOUTS.get(accelerator)
  if (layout is None or zone not in layout['zones'] or os.environ.get('GEMMA_GRPO_PRODUCTION') != '1'
      or os.environ.get('TPU_WORKER_COUNT') != str(layout['hosts'])):
    raise RuntimeError('Unsupported placement: %s in %s' % (accelerator, zone))
  return dict(layout, accelerator=accelerator)


def grad_accumulation(layout):
  """Micro-batches per optimizer update."""
  return PROMPTS_PER_UPDATE // layout['micro']


def command_args(layout):
  return ['train_micro_batch_size=%d' % layout['micro'], 'ici_fsdp_parallelism=%d' % layout['fsdp'],
          'ici_tensor_parallelism=%d' % layout['tp'], 'rollout_expert_parallelism=%d' % layout['rollout_ep'],
          'rollout_tensor_parallelism=2', 'max_num_seqs=%d' % layout['max_num_seqs'],
          'rl_offload_to_cpu=%s' % str(layout['offload']).lower(),
          'vllm_num_gpu_blocks_override=%d' % layout['kv_blocks']]


def kv_full_length_sequences(blocks, block_tokens=KV_BLOCK_TOKENS):
  """Sequences that fit in the KV cache at the full context length, without preemption."""
  return blocks * block_tokens // (TOTAL_TOKENS + KV_BUFFER)


def kv_capacity_ok(layout, blocks, block_tokens=KV_BLOCK_TOKENS):
  """At least a quarter of the concurrent sequences fit at full length.

  Sequences grow during a call and most stop well before the limit, so the
  cache need not hold every sequence at full length; vLLM preempts (and
  recomputes) only when it runs out. Below a quarter, preemption dominates
  (attempt 132385e6: 16 of 128).
  """
  return 4 * kv_full_length_sequences(blocks, block_tokens) >= layout['max_num_seqs']
