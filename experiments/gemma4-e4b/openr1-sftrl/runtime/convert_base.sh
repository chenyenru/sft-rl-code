#!/usr/bin/env bash
# Base checkpoint only (the second half of prepare.sh), for a region whose bucket lacks it: google/gemma-4-E4B @
# $MODEL_REVISION from Hugging Face -> MaxText (scan_layers=false, text only) -> $CKPT_PREFIX/0/items, create-once.
# Runs on worker 0 of a slice in the bucket's own region, so the checkpoint never crosses regions.
# Env: REPO RUNTIME CKPT_PREFIX MODEL_REVISION
set -Eeuo pipefail
umask 022
repo=${REPO:?}; runtime=${RUNTIME:?}; py=$runtime/venv/bin/python
ckpt_prefix=${CKPT_PREFIX:?}; revision=${MODEL_REVISION:?}
work=$HOME/e4b-openr1-convert
mkdir -p "$work"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$work/hf-cache
if gcloud storage ls "$ckpt_prefix/0/items/_CHECKPOINT_METADATA" >/dev/null 2>&1 \
   || gcloud storage ls "$ckpt_prefix/0/_CHECKPOINT_METADATA" >/dev/null 2>&1; then
  echo "CONVERT_EXISTS $ckpt_prefix"
else
  echo CONVERT_PHASE=download_model
  hf=$work/gemma-4-E4B-$revision
  "$py" -u -c "from huggingface_hub import snapshot_download as s; s('google/gemma-4-E4B', revision='$revision', local_dir='$hf', allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'], token=False, max_workers=8)"
  echo CONVERT_PHASE=convert
  cd "$repo/third_party/maxtext"
  JAX_PLATFORMS=cpu PYTHONPATH="$repo/third_party/maxtext/src" "$py" -u -m maxtext.checkpoint_conversion.to_maxtext \
    src/maxtext/configs/base.yml model_name=gemma4-e4b use_multimodal=false scan_layers=false skip_jax_distributed_system=true \
    checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false base_output_directory="$ckpt_prefix" \
    --hf_model_path="$hf" --lazy_load_tensors=false --eager_load_method=safetensors
  rm -rf "$hf"
  echo "CONVERT_DONE $ckpt_prefix/0/items"
fi
echo CONVERT_READY
