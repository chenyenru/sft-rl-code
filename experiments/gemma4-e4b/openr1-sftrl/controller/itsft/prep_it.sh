#!/usr/bin/env bash
# IT start checkpoint for controller/itsft.py, on worker 0 of a claimed us-east5-a slice (bucket rebecca_east5, same region):
#   0. if the verified record $CKPT_PREFIX/itsft-prep.json exists: check that the checkpoint metadata still has the SHA-256 the
#      record verified, print the record and stop (every placement runs this quick path);
#   1. google/gemma-4-E4B-it @ the recipe's "it" revision from Hugging Face to this host, every file SHA-256 checked
#      (controller/gap_check/it_snapshot.py, anonymous download, as the gap check and eval/host_setup.sh do);
#   2. unless the checkpoint metadata is already there: take the create-once conversion lock $CKPT_PREFIX.convert-lock, remove
#      what a lock-less earlier attempt left under $CKPT_PREFIX (every conversion takes the lock first, so nothing live wrote
#      it), then MaxText conversion (scan_layers=false, text only) to $CKPT_PREFIX/0/items with runtime/convert_base.sh's
#      arguments. The lock stays after success (the metadata then short-circuits this step). A lock found without a finished
#      checkpoint is waited for up to LOCK_WAIT; then this is a HOLD: a conversion died holding it, and a person removes the
#      lock and the partial output. Never taken over automatically (two takers, or a slow old writer, could share the prefix);
#   3. prep_check.py: IT text config and vocabulary equal the base's (training keeps the base tokenizer, evals the base snapshot
#      shell), and a MaxText -> HF round trip through eval/convert.py reproduces the IT snapshot's text weights;
#   4. the check record to $CKPT_PREFIX/itsft-prep.json (written last: it marks the checkpoint verified).
# Prints PREP_PHASE=<phase> lines, then one PREP_READY <json> line, or PREP_FAILED <why> (PREP_FAILED HOLD <why>: a person must
# look; the controller stops retrying). The controller reads only that line. A storage error is never taken for "absent".
# Env: REPO RUNTIME CKPT_PREFIX FILES (the staged files) WORK TOKENIZER (the base tokenizer directory of host_setup.sh) SESSION
set -Eeuo pipefail
umask 022
repo=${REPO:?}; py=${RUNTIME:?}/venv/bin/python; prefix=${CKPT_PREFIX:?}; files=${FILES:?}; work=${WORK:?}; tok=${TOKENIZER:?}
session=${SESSION:?}
trap 'echo "PREP_FAILED line $LINENO: $BASH_COMMAND"' ERR
expected=gs://rebecca_east5/afterpretraining/gemma4-e4b/it-maxtext-ee0ef602
[[ $prefix == "$expected" ]] || { echo "PREP_FAILED CKPT_PREFIX $prefix is not $expected"; exit 3; }
marker=$prefix/itsft-prep.json
lock=$prefix.convert-lock
LOCK_WAIT=${LOCK_WAIT:-2700}   # seconds: a conversion takes ~15 min after it takes the lock
mkdir -p "$work"
rm -f "$work/marker.json" "$work/marker.json.tmp"
# Other sessions' work directories are left alone (one may belong to a preparation still running on this host); a failed
# attempt's 16 GB snapshot stays until a person removes it. prep_check.py refuses to start with too little disk.

gs_exists() {   # 0: the object or prefix exists; 1: it does not; a storage error ends the script
  local out
  out=$(gcloud storage ls "$1" 2>&1) && return 0
  if grep -qF 'matched no objects' <<<"$out"; then return 1; fi   # gcloud storage ls: One or more URLs matched no objects.
  echo "PREP_FAILED storage error listing $1: $(tail -c 240 <<<"$out" | tr '\n' ' ')"
  exit 3
}

meta_sha() {   # sets META_SHA: SHA-256 of the checkpoint metadata in eval/convert.py's order (step directory, then items)
  local d                     # (called directly, not in $(...), so a storage error ends the script with its own line)
  META_SHA=none
  for d in "$prefix/0" "$prefix/0/items"; do
    if gs_exists "$d/_CHECKPOINT_METADATA"; then
      gcloud storage cat "$d/_CHECKPOINT_METADATA" > "$work/metadata" \
        || { echo "PREP_FAILED storage error reading $d/_CHECKPOINT_METADATA"; exit 3; }
      META_SHA=$(sha256sum "$work/metadata" | cut -c1-64)
      return 0
    fi
  done
}

converted() { gs_exists "$prefix/0/items/_CHECKPOINT_METADATA" || gs_exists "$prefix/0/_CHECKPOINT_METADATA"; }

if gs_exists "$marker"; then
  gcloud storage cat "$marker" > "$work/marker.json.tmp"
  recorded=$("$py" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["round_trip"]["checkpoint_metadata_sha256"])' "$work/marker.json.tmp")
  meta_sha
  if [[ $recorded != "$META_SHA" ]]; then
    echo "PREP_FAILED HOLD checkpoint metadata sha256 $META_SHA differs from the verified record's $recorded"
    exit 3
  fi
  mv "$work/marker.json.tmp" "$work/marker.json"
  echo "PREP_READY $(tr -d '\n' < "$work/marker.json")"
  exit 0
fi

echo PREP_PHASE=snapshot
export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$work/hf-cache
HF_HUB_OFFLINE=0 "$py" -I "$files/it_snapshot.py" "$files/recipe-itsft.json" "$work/it" \
  || { echo "PREP_FAILED snapshot (see the EVAL_FAILED line above)"; exit 3; }

if converted; then
  echo PREP_CONVERT_EXISTS
else
  waited=0
  while gs_exists "$lock" && ! converted; do
    if (( waited >= LOCK_WAIT )); then
      echo "PREP_FAILED HOLD conversion lock $lock ($(gcloud storage cat "$lock" 2>/dev/null | tr -d '\n')) without a finished checkpoint after ${waited}s: remove the lock and $prefix/ after checking that no conversion runs"
      exit 3
    fi
    echo "PREP_PHASE=wait_lock (${waited}s)"
    sleep 60
    waited=$((waited + 60))
  done
  if converted; then
    echo PREP_CONVERT_EXISTS
  else
    echo "$session $(date +%s)" > "$work/lock"
    gcloud storage cp -q --if-generation-match=0 "$work/lock" "$lock" \
      || { echo "PREP_FAILED could not take the conversion lock (another preparation took it first)"; exit 3; }
    if gs_exists "$prefix/"; then   # a dead earlier conversion's leftovers: we hold the lock, no live writer is older than it
      echo PREP_PHASE=remove_partial
      gcloud storage rm -r -q "$prefix/"
    fi
    echo PREP_PHASE=convert
    (cd "$repo/third_party/maxtext" && JAX_PLATFORMS=cpu PYTHONPATH="$repo/third_party/maxtext/src" "$py" -u -m maxtext.checkpoint_conversion.to_maxtext \
      src/maxtext/configs/base.yml model_name=gemma4-e4b use_multimodal=false scan_layers=false skip_jax_distributed_system=true \
      checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false base_output_directory="$prefix" \
      --hf_model_path="$work/it" --lazy_load_tensors=false --eager_load_method=safetensors)
  fi
fi

echo PREP_PHASE=check
"$py" -I "$files/prep_check.py" --recipe "$files/recipe-itsft.json" --it "$work/it" --tokenizer "$tok" \
  --checkpoint "$prefix/0/items" --convert "$files/convert.py" --maxtext "$repo/third_party/maxtext" --work "$work" \
  --out "$work/marker.json" || exit 3   # prep_check.py printed its own PREP_FAILED line
gcloud storage cp -q --if-generation-match=0 "$work/marker.json" "$marker"
rm -rf "$work/it" "$work/hf-cache"
echo "PREP_READY $(tr -d '\n' < "$work/marker.json")"
