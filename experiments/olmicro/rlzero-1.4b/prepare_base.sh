#!/usr/bin/env bash
# The OLMicro-1.4B base as a MaxText checkpoint in this region's bucket, create-once (CPU): label-budget/runtime/
# prepare_base.sh with the repo and preset as parameters (MODEL_REPO, MODEL_NAME):
# $MODEL_REPO @ $MODEL_REVISION from Hugging Face (SHA256SUMS checked) -> convert_base.py --model $MODEL_NAME (unscanned,
# fp32) -> $CKPT_PREFIX/0/items. A generation-match lock object keeps two slices from converting at once. Runs on a
# slice in the bucket's own region, so nothing crosses regions.
# Env: RUNTIME CKPT_PREFIX MODEL_REPO MODEL_NAME MODEL_REVISION MAXTEXT CONVERTER
set -Eeuo pipefail
umask 022
runtime=${RUNTIME:?}; py=$runtime/venv/bin/python
ckpt=${CKPT_PREFIX:?}; revision=${MODEL_REVISION:?}; maxtext=${MAXTEXT:?}; converter=${CONVERTER:?}
repo=${MODEL_REPO:?}; model=${MODEL_NAME:?}
work=$HOME/olmicro-convert
mkdir -p "$work"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$work/hf-cache
# completion = our own marker, written only after the save returned and the metadata is there (orbax can write metadata
# before a save is finalized, so metadata alone is not proof)
marker=$ckpt/CONVERTED.json
done_() { gcloud storage ls "$marker" >/dev/null 2>&1; }
if done_; then echo "CONVERT_EXISTS $ckpt"; echo CONVERT_READY; exit 0; fi
lock=$ckpt.lock
token="$(hostname)-$$-$(date -u +%s%N)"
if ! echo "$token" | gcloud storage cp --if-generation-match=0 - "$lock" 2> "$work/lock.err" >/dev/null; then
  if grep -qiE 'precondition|412' "$work/lock.err"; then
    # a lock older than 3 h is a preempted converter's (a conversion takes well under an hour): delete exactly that
    # generation (a newer lock has another generation and survives) and stop; the next attempt takes the lock
    meta=$(gcloud storage objects describe "$lock" --format='value(generation,update_time)' 2>/dev/null) || meta=''
    g=${meta%%[[:space:]]*}; t=${meta##*[[:space:]]}
    if [ -n "$g" ] && [ -n "$t" ] && [ $(( $(date -u +%s) - $(date -u -d "$t" +%s 2>/dev/null || date -u +%s) )) -gt 10800 ]; then
      gcloud storage rm -q --if-generation-match="$g" "$lock" >/dev/null 2>&1 && echo "CONVERT_LOCKED stale lock $g removed; retry"
      exit 3
    fi
    echo "CONVERT_LOCKED $lock: $(gcloud storage cat "$lock" 2>/dev/null)"; exit 3
  fi
  echo "CONVERT_FAIL lock: $(tail -c 200 "$work/lock.err")"; exit 1
fi
# the lock is deleted only while it still holds our token, at the generation read just before (a hand-made replacement
# in between keeps its own lock)
unlock() {
  local g; g=$(gcloud storage objects describe "$lock" --format='value(generation)' 2>/dev/null) || return 0
  [ "$(gcloud storage cat "$lock" 2>/dev/null)" = "$token" ] && gcloud storage rm -q --if-generation-match="$g" "$lock" >/dev/null 2>&1
  return 0
}
trap unlock EXIT
if done_; then echo "CONVERT_EXISTS $ckpt"; echo CONVERT_READY; exit 0; fi
# a partial save from a preempted slice: clear it before converting again
gcloud storage rm -r -q "$ckpt/0" >/dev/null 2>&1 || true
if gcloud storage ls "$ckpt/0/" >/dev/null 2>&1; then echo "CONVERT_FAIL could not clear the partial $ckpt/0"; exit 1; fi
echo CONVERT_PHASE=download
hf=$work/$model-$revision
"$py" -u -c "from huggingface_hub import snapshot_download as s; s('$repo', revision='$revision', local_dir='$hf', allow_patterns=['config.json', 'model.safetensors', 'SHA256SUMS', 'tokenizer.json', 'tokenizer_config.json'], token=False, max_workers=8)"
(cd "$hf" && grep -E ' (config.json|model.safetensors|tokenizer.json|tokenizer_config.json)$' SHA256SUMS | sha256sum --check --quiet) \
  || { echo "CONVERT_FAIL checksum"; exit 1; }
echo CONVERT_PHASE=convert
if ! JAX_PLATFORMS=cpu PYTHONPATH="$maxtext/src" "$py" -u "$converter" "$hf" "$ckpt" "$maxtext" --scan 0 --model "$model"; then
  echo "CONVERT_FAIL convert"; exit 1
fi
{ gcloud storage ls "$ckpt/0/_CHECKPOINT_METADATA" >/dev/null 2>&1 || gcloud storage ls "$ckpt/0/items/_CHECKPOINT_METADATA" >/dev/null 2>&1; } \
  || { echo "CONVERT_FAIL no metadata"; exit 1; }
echo "{\"repo\": \"$repo\", \"model\": \"$model\", \"revision\": \"$revision\", \"converter_sha256\": \"$(sha256sum "$converter" | cut -c1-64)\", \"host\": \"$(hostname)\", \"at\": \"$(date -u +%FT%TZ)\"}" \
  | gcloud storage cp - "$marker" >/dev/null
rm -rf "$hf"
echo "CONVERT_DONE $ckpt/0/items"
echo CONVERT_READY
