"""One translator from a Layout to MaxText / tunix arguments, replacing each experiment's command_args().

Experiment-specific settings that are not about the hardware (for example skip_jax_distributed_system, which E4B's
entry handles itself and OLMicro passes per host count) stay with the experiment's entry, not here.
"""


# Every key a layout owns, whether or not a given layout sets it; extra_args may not set any of them.
LAYOUT_KEYS = frozenset({
    'ici_fsdp_parallelism', 'ici_tensor_parallelism', 'per_device_batch_size', 'train_micro_batch_size',
    'rollout_data_parallelism', 'rollout_tensor_parallelism', 'rollout_expert_parallelism', 'rl_offload_to_cpu',
    'enable_dp_attention', 'max_num_seqs', 'hbm_utilization_vllm', 'vllm_num_gpu_blocks_override',
    'allow_split_physical_axes', 'block_size'})


def _bool(v):
  return 'true' if v else 'false'


def _num(v):
  return str(int(v)) if float(v).is_integer() else str(v)


def maxtext_args(layout):
  """key=value arguments for MaxText (SFT) or MaxText's RL trainer (RL)."""
  args = [f'ici_fsdp_parallelism={layout.fsdp}', f'ici_tensor_parallelism={layout.tp}']
  if layout.kind == 'sft':
    if layout.per_device_batch is not None:
      args.append(f'per_device_batch_size={_num(layout.per_device_batch)}')
  else:
    args += [f'train_micro_batch_size={layout.micro}',
             f'rollout_data_parallelism={layout.rollout_dp}',
             f'rollout_tensor_parallelism={layout.rollout_tp}',
             f'rollout_expert_parallelism={layout.rollout_ep}',
             f'rl_offload_to_cpu={_bool(layout.offload)}',
             f'enable_dp_attention={_bool(layout.dp_attention)}']
    if layout.max_num_seqs is not None:
      args.append(f'max_num_seqs={layout.max_num_seqs}')
    if layout.hbm_vllm is not None:
      args.append(f'hbm_utilization_vllm={layout.hbm_vllm}')
    if layout.kv_blocks is not None:
      args.append(f'vllm_num_gpu_blocks_override={layout.kv_blocks}')
  args.append(f'allow_split_physical_axes={_bool(layout.split_axes)}')   # explicit: a recipe may set it otherwise
  return args + list(layout.extra_args)


def vllm_engine_overrides(layout):
  """vLLM engine kwargs that MaxText does not expose as arguments (set by the RL entry)."""
  return {'block_size': layout.block_size} if layout.block_size else {}
