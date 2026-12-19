#!/usr/bin/env bash
# The Gemma 4 E4B base as a MaxText checkpoint in this region's bucket, create-once (CPU), for a region whose bucket lacks
# it (us-central1; us-east5 already has base-maxtext-11b8250e and never runs this): google/gemma-4-E4B @ $MODEL_REVISION
# from Hugging Face (read-only, no token) -> MaxText to_maxtext with runtime/convert_base.sh's arguments
# (model_name=gemma4-e4b, use_multimodal=false, scan_layers=false) -> $CKPT_PREFIX/0. The converter is the staged MaxText
# fork's, whose Gemma 4 conversion and save code equal the pinned MaxText 551217de's (Codex c20261205-224822).
#
# Every worker of the slice runs this at once. A generation-match lock object makes one of them the converter; the others
# exit 3 and rl_host.sh retries them until CONVERTED.json exists (written only after the save returned and its checkpoint
# metadata is there).
# Nothing is ever deleted here, and no lock is ever taken over (Codex c20261205-225407; deleting bucket objects is the
# user's call): a lock held by another slice (a preempted earlier attempt, or another driver) and output under
# $CKPT_PREFIX/0 without a CONVERTED marker both stop with CONVERT_HOLD for a person to check.
# Storage lookups fail closed: only gcloud's own "matched no objects" / "not found: 404" answers count as absent.
# Ready means the marker and Orbax's step-0 commit record both exist; the marker is written create-only.
# Prints CONVERT_PHASE=... and ends with CONVERT_READY, or CONVERT_FAIL / CONVERT_HOLD <why> (exit 1), or exit 3 (retry).
# Env: RUNTIME CKPT_PREFIX MODEL_REVISION MAXTEXT BUCKET
set -Euo pipefail
umask 022
runtime=${RUNTIME:?}; py=$runtime/venv/bin/python
ckpt=${CKPT_PREFIX:?}; revision=${MODEL_REVISION:?}; maxtext=${MAXTEXT:?}; bucket=${BUCKET:?}
work=$HOME/e4b-convert
mkdir -p "$work"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$work/hf-cache
[[ $ckpt == gs://$bucket/afterpretraining/gemma4-e4b/base-maxtext-* ]] || { echo "CONVERT_FAIL $ckpt is not under gs://$bucket"; exit 1; }
marker=$ckpt/CONVERTED.json
lock=$ckpt.lock
me=$(hostname); slice=${me%-w-*}
# exists URL: 0 present, 1 absent (gcloud's own answers: "matched no objects" / "not found: 404"), 2 any other failure
exists() {
  local err
  if err=$(gcloud storage objects describe "$1" --format='value(name)' 2>&1 >/dev/null); then return 0; fi
  if grep -qE 'matched no objects|not found: 404' <<< "$err"; then return 1; fi
  echo "storage lookup of $1 failed: $(tail -n 1 <<< "$err" | cut -c1-200)" >&2
  return 2
}
# under PREFIX: 0 nothing (gcloud says it matched no objects), 1 something, 2 any other failure
under() {
  local out
  if out=$(gcloud storage ls "$1/" 2>&1); then [ -n "$out" ] && return 1 || return 0; fi
  grep -q 'matched no objects' <<< "$out" && return 0
  echo "storage listing of $1 failed: $(tail -n 1 <<< "$out" | cut -c1-200)" >&2
  return 2
}
# ready = our marker and Orbax's commit record for step 0; a marker without the commit record is for a person to check
check_done() {
  exists "$marker"; local rc=$?
  [ $rc -eq 2 ] && { echo "CONVERT_FAIL marker lookup"; exit 1; }
  [ $rc -eq 1 ] && return 0
  exists "$ckpt/0/commit_success.txt"; rc=$?
  [ $rc -eq 0 ] && { echo "CONVERT_EXISTS $ckpt"; echo CONVERT_READY; exit 0; }
  [ $rc -eq 1 ] && { echo "CONVERT_HOLD $marker exists but $ckpt/0/commit_success.txt does not"; exit 1; }
  echo "CONVERT_FAIL commit record lookup"; exit 1
}
check_done
token="$me:$$:$(date -u +%s%N)"   # host:pid:time (hostnames have no colon)
if ! echo "$token" | gcloud storage cp --if-generation-match=0 - "$lock" 2> "$work/lock.err" >/dev/null; then
  if grep -qiE 'precondition|412' "$work/lock.err"; then
    holder=$(gcloud storage cat "$lock" 2>/dev/null) || holder=''
    hslice=${holder%%:*}; hslice=${hslice%-w-*}
    if [ -n "$holder" ] && [ "$hslice" != "$slice" ]; then
      echo "CONVERT_HOLD $lock is held by another slice ($holder): check that it stopped, then remove the lock and any output by hand"
      exit 1
    fi
    echo "CONVERT_LOCKED $lock: ${holder:-unreadable}"; exit 3
  fi
  echo "CONVERT_FAIL lock: $(tail -c 200 "$work/lock.err")"; exit 1
fi
# the lock is released only while it still holds our token, at the generation read just before
unlock() {
  local g; g=$(gcloud storage objects describe "$lock" --format='value(generation)' 2>/dev/null) || return 0
  [ "$(gcloud storage cat "$lock" 2>/dev/null)" = "$token" ] && gcloud storage rm -q --if-generation-match="$g" "$lock" >/dev/null 2>&1
  return 0
}
trap unlock EXIT
check_done
# the whole prefix must be empty: the converter's checkpoint manager (LatestN retention) acts on everything under it
under "$ckpt"; urc=$?
[ $urc -eq 2 ] && { echo "CONVERT_FAIL listing $ckpt"; exit 1; }
[ $urc -eq 1 ] && { echo "CONVERT_HOLD $ckpt has output but no ready CONVERTED marker: check it by hand"; exit 1; }
echo CONVERT_PHASE=download
hf=$work/gemma-4-E4B-$revision
"$py" -u -c "from huggingface_hub import snapshot_download as s; s('google/gemma-4-E4B', revision='$revision', local_dir='$hf', allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'], token=False, max_workers=8)" \
  || { echo "CONVERT_FAIL download"; exit 1; }
echo CONVERT_PHASE=convert
if ! (cd "$maxtext" && JAX_PLATFORMS=cpu PYTHONPATH="$maxtext/src" "$py" -u -m maxtext.checkpoint_conversion.to_maxtext \
      src/maxtext/configs/base.yml model_name=gemma4-e4b use_multimodal=false scan_layers=false skip_jax_distributed_system=true \
      checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false base_output_directory="$ckpt" \
      --hf_model_path="$hf" --lazy_load_tensors=false --eager_load_method=safetensors); then
  echo "CONVERT_FAIL convert"; exit 1
fi
# Orbax's commit record for step 0 (written last on GCS) and its metadata, then the marker
exists "$ckpt/0/commit_success.txt" || { echo "CONVERT_FAIL no commit record $ckpt/0/commit_success.txt"; exit 1; }
exists "$ckpt/0/_CHECKPOINT_METADATA" || exists "$ckpt/0/items/_CHECKPOINT_METADATA" \
  || { echo "CONVERT_FAIL no checkpoint metadata under $ckpt/0"; exit 1; }
echo "{\"repo\": \"google/gemma-4-E4B\", \"model\": \"gemma4-e4b\", \"revision\": \"$revision\", \"converter\": \"maxtext.checkpoint_conversion.to_maxtext\", \"host\": \"$me\", \"at\": \"$(date -u +%FT%TZ)\"}" \
  | gcloud storage cp --if-generation-match=0 - "$marker" >/dev/null || { echo "CONVERT_FAIL marker write (create-only)"; exit 1; }
rm -rf "$hf"
echo "CONVERT_DONE $ckpt/0/items"
echo CONVERT_READY
