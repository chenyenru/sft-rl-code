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

LAYOUTS = {
    # 4 hosts x 4 chips, 95.7 GiB HBM per chip. New for this recipe (2026-10-09).
    # Resident vLLM (offload=False). Measured 2026-10-09 (attempt 132385e6): 41.6 GiB/chip during
    # rollout with a 128-sequence KV cache (~19 GiB). Decode is latency-bound (~4 steps/s at 128
    # sequences), so a rollout call now holds the mini-batch plus EXTRA_PROMPTS replacement prompts:
    # (8 + 8) x 16 = 256 sequences, KV ~38 GiB/chip; estimated training peak ~86 GiB/chip.
    'v5p-32': dict(zones=('us-east5-a',), hosts=4, devices=16, micro=1, fsdp=8, tp=2,
                   rollout_ep=8, max_num_seqs=256, offload=False, kv_blocks=18944),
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


def kv_capacity_ok(layout, blocks, block_tokens=128):
  return blocks * block_tokens >= layout['max_num_seqs'] * (TOTAL_TOKENS + KV_BUFFER)
