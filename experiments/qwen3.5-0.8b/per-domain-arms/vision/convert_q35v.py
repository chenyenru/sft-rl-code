#!/usr/bin/env python3
"""Qwen/Qwen3.5-0.8B (post-trained, HF safetensors) -> MaxText checkpoint WITH the vision tower, unscanned, fp32: the start
point of the image runs (TRACK-V.md). Track T's converter (train/convert_q35.py) with use_multimodal=true: the text
decoder's tensors map exactly as there, plus model.visual.* through MaxText's own Qwen3.5 vision mapping and hooks.
Every HF tensor except the MTP head (mtp.*) is used, every MaxText parameter written. Before anything is converted,
every text_config and vision_config field of the preset's HF config (hf_model_configs.qwen3_5_0_8b_dict) must equal the
downloaded config.json's.

  convert_q35v.py HF_DIR OUT_DIR MAXTEXT_ROOT        (JAX_PLATFORMS=cpu; OUT_DIR may be a gs:// prefix in-region)
Prints CONVERT_OK ... or raises.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q35v_mt  # noqa: E402

MODEL = 'qwen3.5-0.8b'


def config_diff(hf_cfg, preset):
  bad = {}
  for sub in ('text_config', 'vision_config'):
    got, want = hf_cfg.get(sub, {}), preset[sub]
    bad.update({f'{sub}.{k}': (got.get(k), v) for k, v in want.items() if got.get(k) != v})
  for k in ('tie_word_embeddings', 'image_token_id', 'video_token_id', 'vision_start_token_id', 'vision_end_token_id'):
    if hf_cfg.get(k) != preset.get(k):
      bad[k] = (hf_cfg.get(k), preset.get(k))
  return bad


def load_safetensors_fp32(hf_dir):
  from safetensors import safe_open  # pylint: disable=import-outside-toplevel
  state = {}
  for f in sorted(pathlib.Path(hf_dir).glob('*.safetensors')):
    with safe_open(str(f), framework='pt') as fh:
      for k in fh.keys():
        if not k.startswith(q35v_mt.SKIP_PREFIXES):
          state[k] = fh.get_tensor(k).float().numpy()
  return state


def mt_config(maxtext_root, out_dir):
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  return pyconfig.initialize([
      'convert', f'{maxtext_root}/src/maxtext/configs/base.yml', f'model_name={MODEL}', 'scan_layers=false',
      'use_multimodal=true', 'use_mrope=true', 'dtype=float32', 'weight_dtype=float32', 'skip_jax_distributed_system=true',
      'enable_checkpointing=false', 'async_checkpointing=false', 'checkpoint_storage_use_ocdbt=false',
      'checkpoint_storage_use_zarr3=false', 'per_device_batch_size=1', 'max_target_length=256',
      'max_prefill_predict_length=128', 'ici_fsdp_parallelism=1', 'run_name=convert', f'base_output_directory={out_dir}'])


def main():
  hf_dir, out_dir, maxtext_root = sys.argv[1:4]
  hf_cfg = json.loads((pathlib.Path(hf_dir) / 'config.json').read_text())
  from maxtext.checkpoint_conversion.utils.hf_model_configs import qwen3_5_0_8b_dict  # pylint: disable=import-outside-toplevel
  bad = config_diff(hf_cfg, qwen3_5_0_8b_dict)
  if bad:
    raise RuntimeError(f'config.json differs from the {MODEL} preset: {json.dumps(bad, default=str)}')
  import jax  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.utils import save_weights_to_checkpoint  # pylint: disable=import-outside-toplevel
  config = mt_config(maxtext_root, out_dir)
  state = load_safetensors_fp32(hf_dir)
  if 'lm_head.weight' in state:
    if not np.array_equal(state['lm_head.weight'], state['model.language_model.embed_tokens.weight']):
      raise RuntimeError('lm_head.weight differs from the embedding, but the preset ties them')
    del state['lm_head.weight']
  weights, used = q35v_mt.convert_state(state, hf_cfg, config)
  save_weights_to_checkpoint(out_dir, weights, 1, config.checkpoint_storage_use_ocdbt, config.checkpoint_storage_use_zarr3,
                             config=config)
  leaves = jax.tree_util.tree_leaves(weights)
  n = sum(int(np.prod(x.shape)) for x in leaves)
  nv = sum(int(np.prod(x.shape)) for p, x in jax.tree_util.tree_flatten_with_path(weights)[0]
           if 'vision_encoder' in jax.tree_util.keystr(p))
  print(f'CONVERT_OK {out_dir}/0/items params={n} vision_params={nv} hf_tensors={used}', flush=True)


if __name__ == '__main__':
  main()
