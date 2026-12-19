"""Hardware layout for Gemma 4 26B-A4B RL-Zero with images (Vero chart and spatial), one v5p-32.

The recipe (32 prompts x 8 samples per rollout step, one update per step, responses up to 16,384 tokens) is fixed; this
is its mapping onto the TPU. It is the October 26B layout (deepscaler-dapo/runtime/layouts.py, verified on a v5p-32 for
text at 9,216 tokens) with the sampler sized for this recipe. Memory reasoning: ../DESIGN-RL-IMAGES.md.

This file is local to the experiment for now. src/sftrl/hw/layouts/ is being consolidated by another session; this
layout moves there once that lands (it needs per-layout KV blocks, which the shared loader refuses until its step 3).

The October guard modules staged beside this file (gemma_split_train_step, gemma_production_safe_transfer) import
`layouts` and call current() and grad_accumulation(); those two functions keep that interface.
"""
import os

PROMPTS_PER_UPDATE = 32          # rl.mini_batch_size: one optimizer update per rollout step
GENERATIONS = 8
EXTRA_PROMPTS = 16               # dynamic-sampling replacement prompts generated with each round
KV_BUFFER = 256                  # recipe kv_cache_buffer
FULL_LENGTH_SEQUENCES = 96       # a quarter of one round's 384 sequences fit the KV cache at full length
# The SFT prompt caps (../DESIGN.md "Lengths"; the image's 282 tokens included), so RL keeps every prompt SFT trains
# on: chart 1,280 (longest prompt 1,116), spatial 3,072 (user 2026-12-06).
PROMPT_TOKENS = {'chart': 1280, 'spatial': 3072}
RESPONSE_TOKENS = 16384          # user 2026-12-05

LAYOUTS = {
    # 4 hosts x 4 chips, 95.7 GiB HBM per chip.
    # Trainer: FSDP 8 x TP 2, one prompt per micro-batch: 8 sequences, one per FSDP group, 32 accumulation steps per
    #   update. The October run trained 16 x 9,216 tokens per micro-batch here (56 GB of scratch); this is
    #   8 x 17,664 (chart) or 8 x 19,456 (spatial), about the same token count (spatial 6% more).
    # Rollout: one vLLM engine, TP 2 x EP 8 with dp-attention (the October rollout mesh). tpu-inference turns that
    #   into 2 attention ranks for this model (8 KV heads, bf16 cache: sharding.py), each with its own scheduler, and
    #   max_num_seqs is the limit per rank: 2 x 192 = 384 = one round, (32 + 16) x 8. (October: 256 per rank for
    #   256-sequence rounds.) entry.py checks the rank count and the KV page size on the live engine.
    # offload: vLLM leaves the chips during the update (gemma_serial_residency) and the actor during rollouts. With
    #   vLLM resident the first update does not fit (October attempt 99b68b0a).
    'v5p-32': dict(zones=('us-east5-a',), hosts=4, devices=16, micro=1, fsdp=8, tp=2, rollout_tp=2, rollout_ep=8,
                   max_num_seqs=192, attention_ranks=2, offload=True, dp_attention=True, hbm=0.6),
}


def max_target(domain):
  return PROMPT_TOKENS[domain] + RESPONSE_TOKENS


def kv_page_tokens(max_target_length, max_num_seqs):
  """Tokens per KV page, as tpu-inference 0.0.0.post2 picks it (tpu_platform.py, flash_attn.py).

  16 for a context over 8,192 tokens, raised to the smallest power of two for which one request's page table fits
  the kernel's scalar memory: at most 2**19 / max_num_seqs / 4 pages per request. (October: 9,472 tokens and 256
  sequences per rank gave 32.)
  """
  model_len = max_target_length + KV_BUFFER
  pages_per_request = (1 << 19) // max_num_seqs // 4
  needed = -(-model_len // pages_per_request)
  return max(16, 1 << (needed - 1).bit_length())


def kv_blocks(max_target_length, acc='v5p-32'):
  """KV pages (vllm_num_gpu_blocks_override) for FULL_LENGTH_SEQUENCES sequences at the full context.

  The count is the engine's total: tpu-inference splits it evenly over the attention ranks (dp_scheduler.py).
  """
  tokens = FULL_LENGTH_SEQUENCES * (max_target_length + KV_BUFFER)
  return -(-tokens // kv_page_tokens(max_target_length, LAYOUTS[acc]['max_num_seqs']))


def current():
  """The layout of this process's TPU (VERO_RL_LAYOUT, set by rl_host.sh); refuses any other placement."""
  acc = os.environ.get('VERO_RL_LAYOUT')
  if acc not in LAYOUTS:
    raise RuntimeError(f'Unsupported placement: VERO_RL_LAYOUT={acc!r}')
  return dict(LAYOUTS[acc], accelerator=acc)


def grad_accumulation(layout):
  """Micro-batches per optimizer update."""
  return PROMPTS_PER_UPDATE // layout['micro']


def command_args(acc, max_target_length):
  l = LAYOUTS[acc]
  return ['train_micro_batch_size=%d' % l['micro'], 'ici_fsdp_parallelism=%d' % l['fsdp'],
          'ici_tensor_parallelism=%d' % l['tp'], 'rollout_tensor_parallelism=%d' % l['rollout_tp'],
          'rollout_expert_parallelism=%d' % l['rollout_ep'], 'max_num_seqs=%d' % l['max_num_seqs'],
          'rl_offload_to_cpu=%s' % str(l['offload']).lower(), 'enable_dp_attention=%s' % str(l['dp_attention']).lower(),
          'hbm_utilization_vllm=%s' % l['hbm'],
          'vllm_num_gpu_blocks_override=%d' % kv_blocks(max_target_length, acc)]
