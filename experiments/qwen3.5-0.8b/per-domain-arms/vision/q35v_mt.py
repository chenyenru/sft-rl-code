"""MaxText side of the Qwen3.5-0.8B vision path (TRACK-V.md): HF -> MaxText conversion with the vision tower, and a
teacher-forced forward with slot-packed images. Shared by the CPU test (tiny random model) and the TPU parity gate.

Needs the qwen35-08b-vision MaxText branch on PYTHONPATH (src/).
"""
import numpy as np

SKIP_PREFIXES = ('mtp.',)  # the MTP head is not part of the model we train


def convert_state(hf_state, hf_cfg, config):
  """{hf name: fp32 array} -> MaxText weights pytree (unscanned), driven by MaxText's own Qwen3.5 mapping and hooks
  (the vision tower included when config.use_multimodal). Every HF tensor outside SKIP_PREFIXES must be used once
  and every MaxText parameter written, else RuntimeError."""
  import jax  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion import to_maxtext as tm  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.param_mapping import HOOK_FNS, PARAM_MAPPING  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.utils import validate_and_filter_param_map_keys  # pylint: disable=import-outside-toplevel
  state = {k: v for k, v in hf_state.items() if not k.startswith(SKIP_PREFIXES)}
  param_map = PARAM_MAPPING[config.model_name](hf_cfg, config, config.scan_layers)
  hooks = HOOK_FNS[config.model_name](hf_cfg, config, config.scan_layers, saving_to_hf=False)
  abstract, treedef = tm.get_maxtext_model_info(config)
  keys = validate_and_filter_param_map_keys(param_map.keys(), abstract.keys())
  used = []

  def getter(k):
    if k not in state:
      raise KeyError(f'HF key {k} not in checkpoint')
    used.append(k)
    return np.asarray(state[k], dtype=np.float32)

  final = [None] * len(abstract)
  for key in keys:
    idx, shape = tm._get_maxtext_indices_and_shapes(key, abstract)  # pylint: disable=protected-access
    load_fn = tm._get_hf_loading_function(param_map[key], getter, hooks.get(key), shape, config, key)  # pylint: disable=protected-access
    tm._get_maxtext_weight(load_fn, idx, shape, key, final, 'float32', False)  # pylint: disable=protected-access
  missing = [k for k, (i, _) in abstract.items() if final[i] is None]
  unused = sorted(set(state) - set(used))
  dup = sorted({k for k in used if used.count(k) > 1 and not _shared_qkv(k)})
  if missing or unused or dup:
    raise RuntimeError(f'conversion coverage: missing MaxText {missing[:5]}, unused HF {unused[:5]}, reused HF {dup[:5]}')
  return jax.tree_util.tree_unflatten(treedef, final), len(set(used))


def _shared_qkv(k):
  # the vision attention's fused qkv weight and bias feed three MaxText tensors (query, key, value)
  return k.startswith('model.visual.blocks.') and '.attn.qkv.' in k


def make_forward(config, mesh):
  """jit forward(state, ids [B,S], pos [B,S,3], seg [B,S], images uint8 [B,N,P,3,16,16] or None, grid [B,N,3]) ->
  logits, for a model built from `config` (load_parameters_path set)."""
  import jax  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  model = model_creation_utils.from_pretrained(config, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  graphdef, state = nnx.split(model)

  @jax.jit
  def fwd(state, ids, pos, seg, images, grid):
    m = nnx.merge(graphdef, state)
    return m(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, encoder_images=images,
             encoder_image_masks=grid, enable_dropout=False)

  return fwd, state
