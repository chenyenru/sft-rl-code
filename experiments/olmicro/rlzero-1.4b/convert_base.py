#!/usr/bin/env python3
"""An OLMicro base (HF safetensors) -> MaxText checkpoint, unscanned, fp32 (the RL start point): label-budget/runtime/
convert_base.py with the preset as an argument (--model olmicro-2.7b | olmicro-1.4b; the config check compares the
checkpoint's config.json with that preset's dict).

The conversion of experiments/olmicro/tpu-parity/tools/parity.py convert() (M1: 100% top-1 against the plugin at 275M,
both revisions), with the preset (--model) instead of overrides. MaxText's stock to_maxtext CLI is not used: its
safetensors loader treats the tuple of HF keys of a fused GDN weight as one key (Codex 2026-12-03).
Every HF tensor must be used exactly once and every MaxText parameter written, or nothing is saved.

  convert_base.py HF_DIR OUT_DIR MAXTEXT_ROOT --model NAME [--scan 0|1]
OUT_DIR may be a gs:// prefix (written by orbax from the TPU VM, in the bucket's own region); the checkpoint lands at
OUT_DIR/0/items. Run with JAX_PLATFORMS=cpu.
"""
import argparse
import json
import pathlib

import numpy as np

PRESET_DICTS = {'olmicro-2.7b': 'olmicro_2_7b_dict', 'olmicro-1.4b': 'olmicro_1_4b_dict'}


def load_safetensors_fp32(hf_dir):
  from safetensors import safe_open  # pylint: disable=import-outside-toplevel
  state = {}
  for f in sorted(pathlib.Path(hf_dir).glob('*.safetensors')):
    with safe_open(str(f), framework='pt') as fh:
      for k in fh.keys():
        state[k] = fh.get_tensor(k).float().numpy()
  return state


def check_config(hf_cfg, model):
  """The checkpoint must be the architecture the preset describes."""
  from maxtext.checkpoint_conversion.utils import hf_model_configs  # pylint: disable=import-outside-toplevel
  preset = getattr(hf_model_configs, PRESET_DICTS[model])
  keys = ('hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'head_dim',
          'vocab_size', 'layer_types', 'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
          'linear_value_head_dim', 'linear_conv_kernel_dim', 'linear_allow_neg_eigval', 'embed_scale', 'rms_norm_eps',
          'embedding_norm_eps', 'tie_word_embeddings', 'use_attention_gate', 'use_head_qk_norm', 'eos_token_id',
          'bos_token_id', 'pad_token_id')
  bad = {k: (hf_cfg.get(k), preset.get(k)) for k in keys if hf_cfg.get(k) != preset.get(k)}
  if bad:
    raise RuntimeError(f'config.json differs from the {model} preset: {bad}')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('hf_dir')
  ap.add_argument('out_dir')
  ap.add_argument('maxtext_root')
  ap.add_argument('--scan', type=int, default=0)
  ap.add_argument('--model', required=True, choices=sorted(PRESET_DICTS))
  a = ap.parse_args()
  import jax  # pylint: disable=import-outside-toplevel
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion import to_maxtext as tm  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.param_mapping import HOOK_FNS, PARAM_MAPPING  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.utils import (  # pylint: disable=import-outside-toplevel
      save_weights_to_checkpoint, validate_and_filter_param_map_keys)
  hf_cfg = json.loads((pathlib.Path(a.hf_dir) / 'config.json').read_text())
  check_config(hf_cfg, a.model)
  config = pyconfig.initialize([
      'convert', f'{a.maxtext_root}/src/maxtext/configs/base.yml', f'model_name={a.model}', f'scan_layers={str(bool(a.scan)).lower()}',
      'dtype=float32', 'weight_dtype=float32', 'skip_jax_distributed_system=true', 'enable_checkpointing=false',
      'async_checkpointing=false', 'checkpoint_storage_use_ocdbt=false', 'checkpoint_storage_use_zarr3=false',
      'per_device_batch_size=1', 'max_target_length=256', 'max_prefill_predict_length=128', 'ici_fsdp_parallelism=1',
      'run_name=convert', f'base_output_directory={a.out_dir}'])
  state = load_safetensors_fp32(a.hf_dir)
  param_map = PARAM_MAPPING[a.model](hf_cfg, config, config.scan_layers)
  hooks = HOOK_FNS[a.model](hf_cfg, config, config.scan_layers, saving_to_hf=False)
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
  dup = sorted({k for k in used if used.count(k) > 1})
  if missing or unused or dup:
    raise RuntimeError(f'conversion coverage: missing MaxText {missing[:5]}, unused HF {unused[:5]}, reused HF {dup[:5]}')
  weights = jax.tree_util.tree_unflatten(treedef, final)
  save_weights_to_checkpoint(a.out_dir, weights, 1, config.checkpoint_storage_use_ocdbt, config.checkpoint_storage_use_zarr3,
                             config=config)
  n = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(weights))
  print(f'CONVERT_OK {a.out_dir}/0/items params={n} tensors={len(used)} scan={a.scan}', flush=True)


if __name__ == '__main__':
  main()
