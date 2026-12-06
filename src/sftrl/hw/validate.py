"""Checks a layout against the slice, the model and the recipe before any slice is claimed.

Each rule below was until now enforced by hand, in a review, or by a failed attempt on a TPU. check() returns
Findings; level 'error' means the layout cannot run as written, 'warn' means it may not, 'info' is context.

The memory figure is a rough estimate: trainer state at a flat bytes-per-parameter, split evenly over all devices, plus
the sampler's bf16 weights. rl_offload_to_cpu moves trainer state to host memory between updates, not the sampler
(vLLM stays resident with MaxText's sampler), and the update brings the state back, so the peak counts both. The
estimate leaves out activations, logits and the KV cache, which caused the OOMs seen so far (OLMicro v6e-64, 34 GB of
temporaries in the first step), and tpu-inference sizes its cache from measured usage. So a layout that passes can
still run out of memory. Only trainer state alone above HBM is an error (even perfect sharding cannot fit it);
trainer plus sampler above HBM is a warning, since sampler sharding is approximate.
That is what the fallback list and the 'verified' field are for.
"""
from dataclasses import dataclass
import itertools

from . import accelerators, maxtext
from .layout import RlRecipe, SftRecipe

GIB = 2 ** 30
# ~16 bytes per parameter: fp32 weights, gradients and both Adam moments (the RL recipes set mu_dtype and grad_dtype
# float32); the SFT recipe's bf16 mu plus fp32 accumulator lands near the same figure
TRAINER_BYTES_PER_PARAM = 16
SAMPLER_BYTES_PER_PARAM = 2     # bf16 vLLM copy
RESIDENT_WARN_FRACTION = 0.6    # of HBM, before activations


@dataclass(frozen=True)
class Finding:
  level: str                    # 'error', 'warn' or 'info'
  code: str
  message: str


def needs_split_axes(topology, mesh):
  """True when the mesh axes (sizes > 1) cannot be formed by giving each physical axis whole to one mesh axis.

  This is the condition under which JAX's mesh builder refuses the mesh unless allow_split_physical_axes is set
  (e.g. FSDP 16 x TP 2 on v6e-32's 4 x 8 grid, or 16 x 4 on v6e-64's 8 x 8). Heuristic: JAX's own assignment also
  depends on axis order, so a False here is necessary, not sufficient.
  """
  logical = [m for m in mesh if m > 1]
  physical = [p for p in topology if p > 1]
  if not logical:
    return False
  for assign in itertools.product(range(len(logical)), repeat=len(physical)):
    prod = [1] * len(logical)
    for p, i in zip(physical, assign):
      prod[i] *= p
    if prod == logical:
      return False
  return True


def attention_ranks(layout, model):
  """Attention data-parallel ranks in the vLLM sampler, or None when this rule cannot derive them.

  With dp_attention and rollout TP at or above the KV head count, tpu-inference keeps kv_heads-way TP for attention,
  turns the rest of TP into attention DP, and uses rollout EP of a dense model as further attention DP (attn_dp_expert).
  max_num_seqs applies per rank. Below the KV head count, tpu-inference's split depends on a threshold from the cache
  dtype and head size (part of EP can stay on the expert axis), and MoE models split EP between attn_dp_expert and
  expert; both return None rather than a guess.
  """
  if not layout.dp_attention:
    return layout.rollout_dp
  if model.kv_heads is None or model.moe or layout.rollout_tp < model.kv_heads:
    return None
  return layout.rollout_dp * layout.rollout_ep * (layout.rollout_tp // model.kv_heads)


def _count(v, minimum=1):
  return isinstance(v, int) and not isinstance(v, bool) and v >= minimum


def check(layout, model, recipe):
  out = []

  def add(level, code, msg):
    out.append(Finding(level, code, msg))

  try:
    acc = accelerators.get(layout.accelerator)
  except KeyError as e:
    add('error', 'accelerator', str(e))
    return out
  for f in ('hosts', 'devices', 'fsdp', 'tp', 'rollout_dp', 'rollout_tp', 'rollout_ep'):
    if not _count(getattr(layout, f)):
      add('error', 'positive', f'{f} must be an integer of at least 1, not {getattr(layout, f)!r}')
      return out
  for f in ('micro', 'max_num_seqs', 'kv_blocks', 'block_size'):
    if getattr(layout, f) is not None and not _count(getattr(layout, f)):
      add('error', 'positive', f'{f} must be an integer of at least 1 when set, not {getattr(layout, f)!r}')
      return out
  if layout.hbm_vllm is not None and not 0 < layout.hbm_vllm <= 1:
    add('error', 'hbm_vllm', f'hbm_utilization_vllm must be in (0, 1], not {layout.hbm_vllm}')
  clash = sorted(maxtext.LAYOUT_KEYS & {a.split('=', 1)[0] for a in layout.extra_args})
  if clash:
    add('error', 'extra_args', f'extra_args set {clash}, which the layout fields own; set the fields instead')
  if layout.hosts != acc.hosts:
    add('error', 'hosts', f'{layout.hosts} hosts, but {acc.name} has {acc.hosts}')
  if layout.devices != acc.devices:
    add('error', 'devices', f'{layout.devices} devices, but {acc.name} has {acc.devices}')
  if layout.fsdp * layout.tp != acc.devices:
    add('error', 'trainer_mesh', f'FSDP {layout.fsdp} x TP {layout.tp} = {layout.fsdp * layout.tp}, '
        f'not the {acc.devices} devices')

  split = needs_split_axes(acc.topology, (layout.fsdp, layout.tp))
  if split and not layout.split_axes:
    add('error', 'split_axes', f'mesh {layout.fsdp} x {layout.tp} on the {acc.topology} grid needs '
        'allow_split_physical_axes')
  elif layout.split_axes and not split:
    add('info', 'split_axes', f'allow_split_physical_axes is set but mesh {layout.fsdp} x {layout.tp} fits the '
        f'{acc.topology} grid without it')

  if layout.kind == 'sft':
    _check_sft(layout, recipe, add)
  elif layout.kind == 'rl':
    _check_rl(layout, model, recipe, add)
  else:
    add('error', 'kind', f'kind must be sft or rl, not {layout.kind!r}')

  _check_memory(layout, model, acc, add)
  return out


def _check_sft(layout, recipe, add):
  if not isinstance(recipe, SftRecipe):
    add('error', 'recipe', 'an sft layout needs an SftRecipe')
    return
  if not _count(recipe.global_batch):
    add('error', 'recipe', f'global batch must be at least 1, not {recipe.global_batch}')
    return
  if layout.per_device_batch is None or layout.per_device_batch <= 0:
    add('error', 'per_device_batch', 'an sft layout needs a positive per_device_batch')
    return
  per_micro = layout.per_device_batch * layout.devices
  if per_micro != int(per_micro) or per_micro < 1:
    add('error', 'microbatch', f'{layout.per_device_batch} per device x {layout.devices} devices is not a whole '
        'number of sequences')
  elif recipe.global_batch % int(per_micro):
    add('error', 'microbatch', f'global batch {recipe.global_batch} is not a multiple of the {int(per_micro)}-sequence '
        'microbatch')
  else:
    add('info', 'microbatch', f'{recipe.global_batch // int(per_micro)} microbatches of {int(per_micro)} per update')
  if layout.per_device_batch < 1:
    add('warn', 'fractional_batch', 'per-device batch below 1 reads a full device batch and trains on part of it, so '
        'the data order differs from whole-batch layouts (OLMicro excludes these)')


def _check_rl(layout, model, recipe, add):
  if not isinstance(recipe, RlRecipe):
    add('error', 'recipe', 'an rl layout needs an RlRecipe')
    return
  if layout.micro is None:
    add('error', 'micro', 'an rl layout needs micro (prompts per training microbatch)')
    return
  if not (_count(recipe.prompts_per_update) and _count(recipe.generations) and _count(recipe.extra_prompts, 0)):
    add('error', 'recipe', 'prompts per update and generations must be at least 1, extra prompts at least 0')
    return
  if recipe.prompts_per_update % layout.micro:
    add('error', 'microbatch', f'{recipe.prompts_per_update} prompts per update is not a multiple of micro '
        f'{layout.micro}')
  completions = layout.micro * recipe.generations
  if completions % layout.fsdp:
    add('error', 'flash_fsdp', f'{completions} completions per microbatch do not divide over FSDP {layout.fsdp} '
        '(flash attention shards the batch over FSDP)')

  rollout = layout.rollout_dp * layout.rollout_tp * layout.rollout_ep
  if rollout != layout.devices:
    add('error', 'rollout_mesh', f'rollout DP {layout.rollout_dp} x TP {layout.rollout_tp} x EP {layout.rollout_ep} '
        f'= {rollout}, not the {layout.devices} devices')
  if layout.hosts > 1 and layout.rollout_dp != 1:
    add('error', 'rollout_dp', 'multi-host runs need rollout DP 1: replicated vLLM schedulers on multi-controller JAX '
        'can enqueue different programs (a rule of these launchers, which run without Pathways)')
  if layout.hosts > 1 and layout.offload:
    add('warn', 'offload', 'rl_offload_to_cpu on a multi-host slice: the first trainer -> vLLM weight sync failed this '
        'way in the E4B smoke (2026-12-04); DeepScaleR runs it only with its serial-residency patch')
  if model.q_heads is not None and model.q_heads % layout.rollout_tp:
    add('error', 'rollout_tp_heads', f'vLLM TP {layout.rollout_tp} does not divide the {model.q_heads} query heads')

  if layout.max_num_seqs is None:
    add('warn', 'max_num_seqs', 'max_num_seqs not set; the sampler default decides how many sequences run at once')
  else:
    ranks = attention_ranks(layout, model)
    if ranks is None:
      add('warn', 'capacity', 'attention ranks not derivable for this model or TP (see attention_ranks); cannot check '
          'that one generation call runs at once')
    else:
      cap = ranks * layout.max_num_seqs
      if cap < recipe.call_sequences:
        add('warn', 'capacity', f'{ranks} attention ranks x max_num_seqs {layout.max_num_seqs} = {cap} slots for the '
            f'{recipe.call_sequences} sequences of one generation call; the other {recipe.call_sequences - cap} queue '
            'until slots free up')
      else:
        add('info', 'capacity', f'{ranks} attention ranks x {layout.max_num_seqs} = {cap} slots for '
            f'{recipe.call_sequences} sequences per call')


def _check_memory(layout, model, acc, add):
  trainer = model.params * TRAINER_BYTES_PER_PARAM / acc.devices / GIB
  sampler = 0.0
  if layout.kind == 'rl':
    shards = layout.rollout_tp * (layout.rollout_ep if model.moe else 1)
    sharded = model.params - model.replicated_params
    sampler = SAMPLER_BYTES_PER_PARAM * (sharded / shards + model.replicated_params) / GIB
    if layout.hbm_vllm is not None and 0 < layout.hbm_vllm <= 1:   # an out-of-range share is already an error
      margin = layout.hbm_vllm * acc.hbm_gib - (trainer + sampler)
      if margin <= 0:
        add('warn', 'vllm_budget', f'hbm_utilization_vllm {layout.hbm_vllm} x {acc.hbm_gib} GiB leaves {margin:.1f} '
            'GiB after the estimated weights; tpu-inference aborts at startup when the budget left after measured usage '
            'is nonpositive')
  resident = trainer + sampler
  msg = (f'estimate {resident:.1f} of {acc.hbm_gib} GiB per device for weights and optimizer state, excluding '
         f'activations, logits and KV cache (trainer state {trainer:.1f}' + (f', sampler {sampler:.1f}' if sampler else '')
         + ')')
  if trainer > acc.hbm_gib:
    add('error', 'memory', msg)
  elif resident > RESIDENT_WARN_FRACTION * acc.hbm_gib:
    add('warn', 'memory', msg)
  else:
    add('info', 'memory', msg)
