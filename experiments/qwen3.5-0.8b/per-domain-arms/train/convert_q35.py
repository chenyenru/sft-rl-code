#!/usr/bin/env python3
"""Qwen/Qwen3.5-0.8B (post-trained, HF safetensors) -> MaxText checkpoint, text decoder only, unscanned, fp32: the start
point of every SFT and RL run of the per-domain study (TRACK-T.md).

The OLMicro converter (experiments/olmicro/label-budget/runtime/convert_base.py: MaxText's to_maxtext mapping and hooks
driven tensor by tensor, every HF tensor used once, every MaxText parameter written) with the qwen3.5-0.8b preset. The
vision tower (model.visual.*) and the MTP head (mtp.*) are not part of the text decoder and are left out by prefix; every
other tensor must be used. Before anything is converted, every text_config field of the preset's HF config
(hf_model_configs.qwen3_5_0_8b_dict) must equal the downloaded config.json's.

  convert_q35.py HF_DIR OUT_DIR MAXTEXT_ROOT
OUT_DIR may be a gs:// prefix (written by orbax from the TPU VM, inside the bucket's own region); the checkpoint lands
at OUT_DIR/0/items. Run with JAX_PLATFORMS=cpu. Prints CONVERT_OK ... or raises.
"""
import argparse
import json
import pathlib

import numpy as np

MODEL = 'qwen3.5-0.8b'
SKIP_PREFIXES = ('model.visual.', 'mtp.')   # vision tower and MTP head: not in the text decoder


def load_safetensors_fp32(hf_dir):
  from safetensors import safe_open  # pylint: disable=import-outside-toplevel
  state = {}
  for f in sorted(pathlib.Path(hf_dir).glob('*.safetensors')):
    with safe_open(str(f), framework='pt') as fh:
      for k in fh.keys():
        if not k.startswith(SKIP_PREFIXES):
          state[k] = fh.get_tensor(k).float().numpy()
  return state


def config_diff(hf_cfg, preset):
  """{field: (downloaded, preset)} for every text_config field of the preset that the download does not match, plus
  the top-level token ids and tie flag."""
  got, want = hf_cfg.get('text_config', {}), preset['text_config']
  bad = {f'text_config.{k}': (got.get(k), v) for k, v in want.items() if got.get(k) != v}
  for k in ('tie_word_embeddings', 'image_token_id', 'video_token_id', 'vision_start_token_id', 'vision_end_token_id'):
    if hf_cfg.get(k) != preset.get(k):
      bad[k] = (hf_cfg.get(k), preset.get(k))
  return bad


def convert(hf_dir, out_dir, maxtext_root, overrides=None, check_config=True):
  """Converts and saves; returns (OUT_DIR/0/items, parameter count, tensors used). overrides: extra MaxText settings
  (tests: a tiny model through override_model_config); check_config=False skips the preset comparison (tests only)."""
  hf_cfg = json.loads((pathlib.Path(hf_dir) / 'config.json').read_text())
  if check_config:
    from maxtext.checkpoint_conversion.utils.hf_model_configs import qwen3_5_0_8b_dict  # pylint: disable=import-outside-toplevel
    bad = config_diff(hf_cfg, qwen3_5_0_8b_dict)
    if bad:
      raise RuntimeError(f'config.json differs from the {MODEL} preset: {json.dumps(bad, default=str)}')
  import jax  # pylint: disable=import-outside-toplevel
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion import to_maxtext as tm  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.param_mapping import HOOK_FNS, PARAM_MAPPING  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.utils import (  # pylint: disable=import-outside-toplevel
      save_weights_to_checkpoint, validate_and_filter_param_map_keys)
  o = {'model_name': MODEL, 'scan_layers': 'false', 'use_multimodal': 'false', 'dtype': 'float32',
       'weight_dtype': 'float32', 'skip_jax_distributed_system': 'true', 'enable_checkpointing': 'false',
       'async_checkpointing': 'false', 'checkpoint_storage_use_ocdbt': 'false', 'checkpoint_storage_use_zarr3': 'false',
       'per_device_batch_size': 1, 'max_target_length': 256, 'max_prefill_predict_length': 128,
       'ici_fsdp_parallelism': 1, 'run_name': 'convert', 'base_output_directory': out_dir}
  o.update(overrides or {})
  config = pyconfig.initialize(['convert', f'{maxtext_root}/src/maxtext/configs/base.yml'] + [f'{k}={v}' for k, v in o.items()])
  state = load_safetensors_fp32(hf_dir)
  # the Qwen3.5 mapping reads config['text_config'] (the full HF config, as MaxText's own loader passes it)
  param_map = PARAM_MAPPING[MODEL](hf_cfg, config, config.scan_layers)
  hooks = HOOK_FNS[MODEL](hf_cfg, config, config.scan_layers, saving_to_hf=False)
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
  save_weights_to_checkpoint(out_dir, weights, 1, config.checkpoint_storage_use_ocdbt, config.checkpoint_storage_use_zarr3,
                             config=config)
  n = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(weights))
  return f'{out_dir}/0/items', n, len(used)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('hf_dir')
  ap.add_argument('out_dir')
  ap.add_argument('maxtext_root')
  a = ap.parse_args()
  items, n, used = convert(a.hf_dir, a.out_dir, a.maxtext_root)
  print(f'CONVERT_OK {items} params={n} tensors={used}', flush=True)


if __name__ == '__main__':
  main()
