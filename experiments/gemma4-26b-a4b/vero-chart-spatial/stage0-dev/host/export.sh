#!/usr/bin/env bash
# Step `export` (worker 0 only, CPU): MaxText -> Hugging Face WITH the vision tower and projector, for the multimodal
# base and for the `sft` step's final checkpoint, then the checks that make the result fit to serve.
#
#   1. conversion  MaxText's to_huggingface (gemma4-26b, use_multimodal=true, scan_layers=false, weight_dtype=bfloat16,
#                  --hf_model_path = the local snapshot) writes straight into the region's bucket, under a fresh
#                  <attempt>/: nothing 52 GB large is kept on the worker's disk (the local snapshot stays, for the
#                  comparison). base: load_parameters_path = the base's items, with ocdbt/zarr3 off as it was saved;
#                  trained: <final checkpoint>/model_params (the sft step's DONE.json names it), Orbax defaults.
#                  MaxText stages up to four 3 GB shards in its temp directory: TMPDIR points into this step's work
#                  directory, which is where the free space is checked.
#   2. checks      host/export_check.py, one 3 GB shard at a time (downloaded in-region, compared with the snapshot,
#                  removed): all 1,013 snapshot tensors exported, same shape and dtype, no NaN or infinity anywhere;
#                  the exported model.safetensors.index.json lists exactly those tensors at their shards; base round
#                  trip within two adjacent bf16 values per element; trained: vision tower bit-identical to the base
#                  export, language model changed.
#                  host/export_projector.py reads the projector as each checkpoint STORES it: the trained one must be
#                  stored in float32 and differ from the base checkpoint's (float32 against float32: it trained), and
#                  the exported bf16 projector must equal it rounded to bf16 in every element.
#   3. files       the snapshot's OWN config.json, generation_config.json, processor_config.json, tokenizer.json and
#                  tokenizer_config.json are stored beside the weights (<model>/snapshot-files/); to_huggingface's
#                  generated config stays in <model>/weights/ and its difference from the snapshot's is recorded.
#                  The directory to serve = snapshot-files/* + weights/*.safetensors + weights/model.safetensors.index.json.
# $S0_RUN_PREFIX/export/<step key>/EXPORT.json (create-once) names the attempt and carries the result; a later attempt
# that finds it does nothing. An attempt cut short leaves its <attempt>/ unused in the bucket. Never published anywhere.
# Result: S0_DONE step=export tensors= lm= vision= proj= base_roundtrip_max_steps= base_roundtrip_max=
#   base_roundtrip_differ= base_index_entries= vision_same= lm_changed= trained_index_entries= proj_fp32_changed=
#   proj_changed_elems= proj_export_exact= proj_stored=<trained>/<base> config_diff_keys= base_convert_s= base_rss_gb=
#   trained_convert_s= trained_rss_gb= dir=<gs path> ckpt=<gs path> wall_s=
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/export
mkdir -p "$work"
t_start=$(date +%s)
check_py="$S0_FILES/host/export_check.py"
SMALL=(config.json generation_config.json processor_config.json tokenizer.json tokenizer_config.json)
MIN_FREE_GB=${S0_EXPORT_MIN_FREE_GB:-20}     # to_huggingface stages up to 4 x 3 GB shards locally; the checks hold one

s0_is_w0 || s0_fail not_worker0 "the export runs on worker 0 only, this is worker $S0_WORKER"
[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[[ ${S0_STEP_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_step_key "S0_STEP_KEY names this step's bucket prefix and must come from the driver"
sft_key=$(tr '/' '\n' <<< "${S0_KEYS:-}" | sed -n 's/^sft:\([0-9a-f]\{12\}\)$/\1/p')
[ -n "$sft_key" ] || s0_fail no_keys "S0_KEYS (every step's key, from the driver) does not name the sft step's"
root=$S0_RUN_PREFIX/export/$S0_STEP_KEY
jget() { python3 -I -c 'import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]: v = v[k]
print(" ".join(v) if isinstance(v, list) else v)' "$@"; }

# ---- an earlier attempt's finished export ---------------------------------------------------------------------------------
s0_gs_get "$root/EXPORT.json" "$work/EXPORT.json" 2> "$work/need.err"; rc=$?
[ $rc -le 1 ] || s0_fail bucket "$(cat "$work/need.err")"
if [ $rc -eq 0 ]; then
  # shellcheck disable=SC2046
  s0_done $(jget "$work/EXPORT.json" tokens) "dir=$(jget "$work/EXPORT.json" dir)" result=stored
fi

# ---- inputs -----------------------------------------------------------------------------------------------------------------
s0_phase phase=inputs
s0_gs_get "$S0_RUN_PREFIX/sft/$sft_key/DONE.json" "$work/sft-done.json" 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail sft_missing "no DONE.json under $S0_RUN_PREFIX/sft/$sft_key: run the sft step"
[ $rc -eq 0 ] || s0_fail bucket "$(cat "$work/need.err")"
ckpt=$(jget "$work/sft-done.json" final_checkpoint) || s0_fail sft_record "unreadable DONE.json of the sft step"
[[ $ckpt == "$S0_RUN_PREFIX/sft/$sft_key/"*/checkpoints/[0-9]* ]] || s0_fail sft_record "final checkpoint '$ckpt' is not under this run's sft prefix"
s0_gs_exists "$ckpt/commit_success.txt" 2> "$work/need.err" || s0_fail sft_checkpoint "$ckpt has no commit record: $(cat "$work/need.err")"
s0_need_base 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail base_missing "no CONVERTED.json under $S0_BASE_ROOT: run the base step"
[ $rc -eq 0 ] || s0_fail base_marker "$(cat "$work/need.err")"
s0_phase phase=snapshot_full
s0_snapshot_or_fail full
free_gb=$(df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9')
[ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || s0_fail disk "${free_gb:-?} GB free under $S0_WORK beside the snapshot; the export needs $MIN_FREE_GB"
"$S0_PY" -I "$check_py" index "$S0_SNAPSHOT" "$work/snapshot-index.json" > "$work/index.out" 2>&1 \
  || s0_fail snapshot_index "$(tail -n 1 "$work/index.out" | cut -c1-250)"

attempt=$(s0_attempt)
dest=$root/$attempt
tokens=()
fail_check() {   # the EXPORT_FAIL line of a check's output as the step's failure (top level callers only)
  local line; line=$(grep -a '^EXPORT_FAIL ' "$1" | tail -n 1)
  if [ -n "$line" ]; then line=${line#EXPORT_FAIL }; s0_fail "${line%% *}" "$2: ${line#* }"; fi
  s0_fail export_check "$2: $(tail -n 1 "$1" | cut -c1-250)"
}

# one model: convert into the bucket, then check it shard by shard. $1 = base|trained, $2 = load_parameters_path,
# further arguments go to to_huggingface. Leaves $work/$1.jsonl (a record per tensor) and $work/measure-$1.json.
export_model() {
  local m=$1 src=$2 crc url n=0 total; shift 2
  fail_reason=export_$m
  s0_phase phase=convert model="$m" attempt="$attempt" from="$src"
  rm -rf "$work/tmp"; mkdir -p "$work/tmp"     # MaxText's shard staging (tempfile): on the disk the check above measured
  (cd "$S0_MAXTEXT" && python3 -I "$S0_FILES/host/measure.py" "$work/measure-$m.json" -- \
     env TMPDIR="$work/tmp" JAX_PLATFORMS=cpu PYTHONPATH="$S0_MAXTEXT/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     "$S0_PY" -u -m maxtext.checkpoint_conversion.to_huggingface src/maxtext/configs/base.yml "model_name=$S0_MODEL_NAME" \
     use_multimodal=true scan_layers=false "load_parameters_path=$src" "base_output_directory=$dest/$m/weights" \
     weight_dtype=bfloat16 skip_jax_distributed_system=true "jax_cache_dir=${S0_JAX_CACHE:-$work/jax-cache}" "$@" \
     "--hf_model_path=$S0_SNAPSHOT") > "$work/convert-$m.log" 2>&1
  crc=$?
  rm -rf "$work/tmp"
  if [ $crc -ne 0 ]; then
    if grep -aq 'No space left' "$work/convert-$m.log"; then fail_reason=disk; fi
    fail_why="$m rc $crc: $(grep -aE 'Error|Killed|No space|not found|MemoryError' "$work/convert-$m.log" | tail -n 1 | cut -c1-220)"; return 1
  fi
  gcloud storage ls "$dest/$m/weights/*.safetensors" > "$work/shards-$m.txt" 2> "$work/ls.err" \
    || { fail_why="no safetensors under $dest/$m/weights: $(tail -n 1 "$work/ls.err" | cut -c1-200)"; return 1; }
  total=$(grep -c '^gs://' "$work/shards-$m.txt")
  rm -f "$work/$m.jsonl" "$work/shard.safetensors"
  while read -r url; do
    n=$((n + 1))
    s0_phase phase=check model="$m" shard="$n" of="$total"
    gcloud storage cp "$url" "$work/shard.safetensors" > /dev/null 2> "$work/cp.err" \
      || { fail_why="download of $url: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
    "$S0_PY" -I "$check_py" shard "$m" "$work/shard.safetensors" "${url##*/}" "$S0_SNAPSHOT" "$work/snapshot-index.json" "$work/$m.jsonl" "$work" \
      > "$work/check-$m.out" 2>&1 || { fail_why="shard $n: $(tail -n 1 "$work/check-$m.out" | cut -c1-220)"; return 1; }
    rm -f "$work/shard.safetensors"
  done < <(grep '^gs://' "$work/shards-$m.txt")
  # the index file serving loads by: exactly the exported tensors, each at the shard that holds it
  gcloud storage cat "$dest/$m/weights/model.safetensors.index.json" > "$work/exported-index-$m.json" 2> "$work/cp.err" \
    || { fail_reason=export_index; fail_why="$m: no exported model.safetensors.index.json: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
  if ! "$S0_PY" -I "$check_py" exported-index "$m" "$work/exported-index-$m.json" "$work/$m.jsonl" > "$work/index-$m.out" 2>&1; then
    fail_reason=export_index; fail_why="$m: $(grep -a '^EXPORT_FAIL ' "$work/index-$m.out" | tail -n 1 | cut -d' ' -f3- | cut -c1-220)"
    [ "$fail_why" != "$m: " ] || fail_why="$m: $(tail -n 1 "$work/index-$m.out" | cut -c1-220)"
    return 1
  fi
  # the snapshot's own small files beside the weights, and the generated config's difference from the snapshot's
  gcloud storage cp --if-generation-match=0 "${SMALL[@]/#/$S0_SNAPSHOT/}" "$dest/$m/snapshot-files/" > /dev/null 2> "$work/cp.err" \
    || { fail_why="upload of the snapshot's files: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
  gcloud storage cat "$dest/$m/weights/config.json" > "$work/generated-config-$m.json" 2> "$work/cp.err" \
    || { fail_why="no generated config.json: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
  "$S0_PY" -I "$check_py" config "$work/generated-config-$m.json" "$S0_SNAPSHOT/config.json" "$work/config-diff-$m.json" > "$work/config-$m.out" 2>&1 \
    || { fail_why="config diff: $(tail -n 1 "$work/config-$m.out" | cut -c1-200)"; return 1; }
}
measured() { python3 -I -c 'import json, sys; m = json.load(open(sys.argv[1])); print(m["wall_s"], m["rss_peak_gb"])' "$work/measure-$1.json"; }

# ---- base ---------------------------------------------------------------------------------------------------------------------
fail_why=''; fail_reason=''
export_model base "$S0_BASE_ITEMS" checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false || s0_fail "$fail_reason" "$fail_why"
"$S0_PY" -I "$check_py" verdict base "$work/snapshot-index.json" "$work/base.jsonl" > "$work/verdict-base.out" 2>&1 \
  || fail_check "$work/verdict-base.out" base
read -r -a part < "$work/verdict-base.out"; tokens+=("${part[@]}" "$(cat "$work/index-base.out")")
read -r secs rss < <(measured base); tokens+=("base_convert_s=$secs" "base_rss_gb=$rss")

# ---- trained --------------------------------------------------------------------------------------------------------------------
export_model trained "$ckpt/model_params" || s0_fail "$fail_reason" "$fail_why"
"$S0_PY" -I "$check_py" verdict trained "$work/snapshot-index.json" "$work/trained.jsonl" "$work/base.jsonl" > "$work/verdict-trained.out" 2>&1 \
  || fail_check "$work/verdict-trained.out" trained
read -r -a part < "$work/verdict-trained.out"; tokens+=("${part[@]}" "$(cat "$work/index-trained.out")")
# the projector as each checkpoint stores it (nothing is cast): the trained one must be float32
s0_phase phase=projector
projector() {   # $1 = trained|base, $2 = the checkpoint item, further arguments go to export_projector.py
  local m=$1 item=$2; shift 2
  JAX_PLATFORMS=cpu "$S0_PY" -u "$S0_FILES/host/export_projector.py" "$item" "$work/projector-$m-ckpt.safetensors" "$@" \
    > "$work/projector-$m.log" 2>&1
}
projector trained "$ckpt/model_params" --require float32 \
  || s0_fail projector_fp32 "trained checkpoint: $(grep -a '^PROJECTOR_FAIL' "$work/projector-trained.log" | tail -n 1 | cut -c1-200) $(tail -n 1 "$work/projector-trained.log" | cut -c1-120)"
projector base "$S0_BASE_ITEMS" --ocdbt false --zarr3 false \
  || s0_fail projector_fp32 "base checkpoint: $(grep -a '^PROJECTOR_FAIL' "$work/projector-base.log" | tail -n 1 | cut -c1-200) $(tail -n 1 "$work/projector-base.log" | cut -c1-120)"
"$S0_PY" -I "$check_py" projector "$work/projector-trained-ckpt.safetensors" "$work/projector-base-ckpt.safetensors" "$work" \
  > "$work/verdict-projector.out" 2>&1 || fail_check "$work/verdict-projector.out" projector
read -r -a part < "$work/verdict-projector.out"; tokens+=("${part[@]}")
tokens+=("$(cat "$work/config-trained.out")")
read -r secs rss < <(measured trained); tokens+=("trained_convert_s=$secs" "trained_rss_gb=$rss")

# ---- the records, then the marker -------------------------------------------------------------------------------------------------
s0_phase phase=record attempt="$attempt"
gcloud storage cp --if-generation-match=0 "$work/base.jsonl" "$work/trained.jsonl" "$work/projector-trained-ckpt.safetensors" \
  "$work/projector-base-ckpt.safetensors" "$work/config-diff-base.json" "$work/config-diff-trained.json" "$dest/checks/" \
  > /dev/null 2> "$work/cp.err" \
  || s0_fail upload "the check records: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
tokens+=("ckpt=$ckpt")
python3 -I - "$dest" "$ckpt" "$S0_BASE_ITEMS" "$S0_HOSTNAME" "$work/marker.json" "${tokens[@]}" << 'PY' || s0_fail marker_make "EXPORT.json could not be written"
import json, sys, time
dest, ckpt, base, host, out = sys.argv[1:6]
model = lambda m: dict(weights=f'{dest}/{m}/weights', files=f'{dest}/{m}/snapshot-files')
json.dump(dict(dir=dest, models=dict(base=model('base'), trained=model('trained')), checkpoint=ckpt, base_items=base,
               serve='a model directory = files/* + weights/*.safetensors + weights/model.safetensors.index.json',
               tokens=sys.argv[6:], host=host, at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
          open(out, 'w'), indent=1, sort_keys=True)
PY
s0_gs_put_once "$work/marker.json" "$root/EXPORT.json" 2> "$work/marker.err"; prc=$?
[ $prc -le 1 ] || s0_fail marker_write "$(cat "$work/marker.err")"
if [ $prc -eq 1 ]; then   # another attempt's marker was there first: its export is the one to serve
  s0_gs_get "$root/EXPORT.json" "$work/EXPORT.json" 2> "$work/need.err" || s0_fail bucket "$(cat "$work/need.err")"
  # shellcheck disable=SC2046
  s0_done $(jget "$work/EXPORT.json" tokens) "dir=$(jget "$work/EXPORT.json" dir)" result=stored "unused_attempt=$attempt"
fi
s0_done "${tokens[@]}" "dir=$dest" "wall_s=$(( $(date +%s) - t_start ))"
