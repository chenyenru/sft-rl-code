#!/usr/bin/env bash
# One-time preparation on worker 0 of the first slice; both outputs are create-once in the us-east5 bucket, so later
# slices and the full SFT / RL runs reuse them. The controller's egress budget rules out uploading from it, so the data
# is built here, from Hugging Face, with the cloned code.
#   1. data: selection.py (OpenR1-Math-220k @ e4e141ec, traces_per_problem) -> build_data.py (held-out set, then the
#      SFT/RL split) -> $DATA_PREFIX/{selection.parquet,selection.parquet.manifest.json,heldout/,sft/,rl/,stats.json}
#   2. base checkpoint: google/gemma-4-E4B @ $MODEL_REVISION -> MaxText (scan_layers=false, text only) -> $CKPT_PREFIX/0/items
# Env: REPO RUNTIME DATA_PREFIX CKPT_PREFIX MODEL_REVISION TRACES_PER_PROBLEM HELDOUT RL_FRACTION SPLIT_SEED
set -Eeuo pipefail
umask 022
repo=${REPO:?}; runtime=${RUNTIME:?}; py=$runtime/venv/bin/python
data_prefix=${DATA_PREFIX:?}; ckpt_prefix=${CKPT_PREFIX:?}; revision=${MODEL_REVISION:?}
work=$HOME/e4b-openr1-prepare
mkdir -p "$work"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$work/hf-cache

if gcloud storage ls "$data_prefix/stats.json" >/dev/null 2>&1; then
  echo "PREPARE_DATA_EXISTS $data_prefix"
else
  echo PREPARE_PHASE=selection
  JAX_PLATFORMS=cpu "$py" -u "$repo/data/prompts/math/selection.py" "$work/selection.parquet" \
    --traces-per-problem "${TRACES_PER_PROBLEM:?}"
  echo PREPARE_PHASE=build_data
  JAX_PLATFORMS=cpu "$py" -u "$repo/experiments/gemma4-e4b/openr1-sftrl/build_data.py" "$work/selection.parquet" \
    "$repo/data/prompts" "$work/out" --heldout "${HELDOUT:?}" --rl-fraction "${RL_FRACTION:?}" --seed "${SPLIT_SEED:?}"
  cp "$work/selection.parquet" "$work/selection.parquet.manifest.json" "$work/out/"
  # stats.json last: its presence marks a complete upload
  gcloud storage cp -r "$work/out/sft" "$work/out/rl" "$work/out/heldout" "$work/out/selection.parquet" \
    "$work/out/selection.parquet.manifest.json" "$data_prefix/"
  gcloud storage cp "$work/out/stats.json" "$data_prefix/stats.json"
  echo "PREPARE_DATA_DONE $data_prefix"
fi

if gcloud storage ls "$ckpt_prefix/0/items/_CHECKPOINT_METADATA" >/dev/null 2>&1 \
   || gcloud storage ls "$ckpt_prefix/0/_CHECKPOINT_METADATA" >/dev/null 2>&1; then
  echo "PREPARE_CKPT_EXISTS $ckpt_prefix"
else
  echo PREPARE_PHASE=download_model
  hf=$work/gemma-4-E4B-$revision   # local disk: /dev/shm files are removed when the SSH session ends
  "$py" -u -c "from huggingface_hub import snapshot_download as s; s('google/gemma-4-E4B', revision='$revision', local_dir='$hf', allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'], token=False, max_workers=8)"
  echo PREPARE_PHASE=convert
  cd "$repo/third_party/maxtext"
  JAX_PLATFORMS=cpu PYTHONPATH="$repo/third_party/maxtext/src" "$py" -u -m maxtext.checkpoint_conversion.to_maxtext \
    src/maxtext/configs/base.yml model_name=gemma4-e4b use_multimodal=false scan_layers=false skip_jax_distributed_system=true \
    checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false base_output_directory="$ckpt_prefix" \
    --hf_model_path="$hf" --lazy_load_tensors=false --eager_load_method=safetensors
  rm -rf "$hf"
  echo "PREPARE_CKPT_DONE $ckpt_prefix/0/items"
fi
echo PREPARE_READY
