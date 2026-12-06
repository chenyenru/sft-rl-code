"""A layout maps a fixed recipe onto one TPU slice. Only layouts change across hardware; recipes never do.

Fields fall into two groups:
- TRAINER_FIELDS decide the microbatch, the number of microbatches per update and the per-host data split (plus the
  physical mesh flag). A run that has trained resumes only on a layout with the same values (resume_key). This is the
  trainer-shape part of OLMicro's compatible(); admission still needs what resume_key leaves out: the run's pinned host
  count, the target being allowed for that run, the same recipe and data, and the checkpoint in the target's region.
- Everything else (rollout parallelism, vLLM memory share, page size, offload) may change between attempts without
  changing the recipe. RL samples are not bit-reproducible across such a change.
"""
from __future__ import annotations   # TPU workers import this under their system python3

from dataclasses import dataclass, field, fields


@dataclass(frozen=True)
class SftRecipe:
  global_batch: int             # sequences per optimizer update


@dataclass(frozen=True)
class RlRecipe:
  prompts_per_update: int       # mini_batch_size
  generations: int              # completions per prompt
  extra_prompts: int = 0        # dynamic-sampling replacement prompts generated with each mini-batch

  @property
  def call_sequences(self):
    """Sequences in one generation call: (prompts + extra prompts) x generations."""
    return (self.prompts_per_update + self.extra_prompts) * self.generations


@dataclass(frozen=True)
class Layout:
  name: str
  accelerator: str
  kind: str                     # 'sft' or 'rl'
  hosts: int
  devices: int
  fsdp: int
  tp: int = 1
  per_device_batch: float | None = None   # sft: sequences per device per microbatch
  micro: int | None = None      # rl: prompts per training microbatch (x generations completions)
  rollout_dp: int = 1
  rollout_tp: int = 1
  rollout_ep: int = 1
  max_num_seqs: int | None = None  # per attention-DP rank when dp_attention is on
  offload: bool = False         # rl_offload_to_cpu
  dp_attention: bool = False
  split_axes: bool = False      # allow_split_physical_axes
  hbm_vllm: float | None = None   # hbm_utilization_vllm
  block_size: int | None = None   # vLLM page size in tokens (engine kwarg, not a MaxText arg)
  kv_blocks: int | None = None    # vllm_num_gpu_blocks_override
  extra_args: tuple = ()
  zones: tuple = ()             # placement restriction (empty = any zone in the run's region)
  verified: tuple = field(default=(), compare=False)  # runs it trained or sampled in: ({run, evidence, differs}, ...)
  notes: str = field(default='', compare=False)       # why the layout is what it is (failures, measurements)
  source: str = field(default='', compare=False)


TRAINER_FIELDS = ('kind', 'hosts', 'devices', 'fsdp', 'tp', 'per_device_batch', 'micro', 'split_axes', 'extra_args')
ROLLOUT_FIELDS = tuple(f.name for f in fields(Layout)
                       if f.name not in TRAINER_FIELDS + ('name', 'accelerator', 'zones', 'verified', 'notes', 'source'))


def resume_key(layout):
  """Two layouts with equal keys give the same microbatches and per-host data split, so a pinned run may move between
  them if the rest of admission allows (e.g. v6e-32 and v5p-64 both run fsdp32-pdbs1 on 8 hosts, user 2026-12-04)."""
  return tuple(getattr(layout, f) for f in TRAINER_FIELDS)
