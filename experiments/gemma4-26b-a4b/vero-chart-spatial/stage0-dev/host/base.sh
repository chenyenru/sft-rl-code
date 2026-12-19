#!/usr/bin/env bash
# Step `base` (every worker): the Gemma 4 26B-A4B base as a MaxText checkpoint WITH its vision tower, create-once in the
# bucket of the slice's region under $S0_BASE_ROOT (in us-east5 a sibling of the text-only
# base-maxtext-24548b62-v5p16-a2, which is never written). Each region converts its own copy from Hugging Face; no
# checkpoint is copied between regions. google/gemma-4-26B-A4B @ 24548b62 (public, read-only) -> MaxText to_maxtext
# with use_multimodal=true, eager load (lazy loading is refused for multimodal), scan_layers=false, bf16 as the
# snapshot stores it: the arguments of the October text-only conversions
# (grpo-gsm8k-20260912/gemma_reconvert_eager.sh), plus the vision tower.
#
#   every worker   the snapshot's tokenizer and config files, each checked against the pinned SHA-256
#   worker 0       if CONVERTED.json is not there: the weights (~52 GB, checked), the conversion (CPU, timed, memory
#                  recorded) into a fresh <root>/<attempt>/, Orbax's commit record checked, then CONVERTED.json written
#                  create-once (it records the snapshot hashes, the MaxText tarball, the arguments, RAM and time)
#   other workers  wait for CONVERTED.json
#
# The step runs on every claim (it leaves the tokenizer files on each worker) and is quick once the marker exists.
# A finished conversion is never redone: any worker that finds a valid CONVERTED.json uses it, and "valid" means the
# pinned snapshot, the same conversion settings, a checkpoint under this root, and its commit record still there.
# Nothing is deleted or overwritten and no lock is taken over: a conversion cut short by a preemption leaves its
# partial <attempt>/ in the bucket (no marker points at it; a person may remove it), and the next attempt converts
# into a new <attempt>/. If two conversions ever finish, the first marker wins and the other checkpoint is unused.
# Result: S0_DONE step=base role=converter|existing|waiter items=<gs path> convert_s= rss_peak_gb= host_used_peak_gb=
#         mem_total_gb= maxtext= converted_at= [download_s=] wall_s=
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/base
mkdir -p "$work"
t_start=$(date +%s)
WAIT_S=${S0_BASE_WAIT_S:-10800}        # other workers: download + conversion on worker 0 took ~30 min for text only
marker_py="$S0_FILES/host/base_marker.py"
# The conversion's settings are common.sh's S0_BASE_SETTINGS (recorded in the marker, checked on reuse). Checkpoint
# sharding is the converter's default 16 on every slice type, so the conversion does not depend on where it ran.

[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[ -d "$S0_MAXTEXT/src/maxtext" ] || s0_fail no_maxtext "$S0_MAXTEXT/src/maxtext is missing"
[[ $S0_BASE_TAG =~ ^[A-Za-z0-9._-]+$ ]] || s0_fail bad_base_tag "$S0_BASE_TAG"
[[ ${S0_MT_SHA:-} =~ ^[0-9a-f]{64}$ ]] || s0_fail no_bundle_sha "S0_MT_SHA is not set"
[ "$(sha256sum "$S0_BUNDLE_TGZ" | cut -c1-64)" = "$S0_MT_SHA" ] \
  || s0_fail bundle_mismatch "$S0_BUNDLE_TGZ is not the bundle the driver built (S0_MT_SHA)"

s0_phase phase=snapshot_small
s0_snapshot_or_fail small

elapsed() { echo $(( $(date +%s) - t_start )); }
# done_with ROLE [key=value ...]: the result line from the verified local marker (s0_need_base wrote it)
done_with() {
  local role=$1; shift
  # shellcheck disable=SC2046
  s0_done "role=$role" $(python3 -I "$marker_py" show "$S0_BASE_MARKER_LOCAL") "$@" "wall_s=$(elapsed)"
}

s0_need_base 2> "$work/need-base.err"; rc=$?
[ $rc -eq 0 ] && done_with existing
[ $rc -eq 1 ] || s0_fail base_marker "$(cat "$work/need-base.err")"

if ! s0_is_w0; then
  s0_phase phase=wait_for_worker0 limit_s="$WAIT_S"
  waited=0
  while :; do
    sleep 60; waited=$((waited + 60))
    s0_need_base 2> "$work/need-base.err"; rc=$?
    [ $rc -eq 0 ] && done_with waiter
    [ $rc -eq 1 ] || s0_fail base_marker "$(cat "$work/need-base.err")"
    [ "$waited" -lt "$WAIT_S" ] || s0_fail base_wait "no CONVERTED.json after ${waited}s"
  done
fi

# ---- worker 0 converts ------------------------------------------------------------------------------------------------
mem_total_gb=$(awk '/^MemTotal:/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)
mem_avail_gb=$(awk '/^MemAvailable:/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)
disk_free_gb=$(df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9')
s0_phase phase=snapshot_full mem_total_gb="$mem_total_gb" mem_avail_gb="$mem_avail_gb" disk_free_gb="$disk_free_gb"
t_dl=$(date +%s)
s0_snapshot_or_fail full
download_s=$(( $(date +%s) - t_dl ))

attempt=$(s0_attempt)
out=$S0_BASE_ROOT/$attempt
# MaxText settings as key=value, the converter's own flags as --key=value; the compile cache is named explicitly (local)
args=(src/maxtext/configs/base.yml skip_jax_distributed_system=true "jax_cache_dir=$S0_JAX_CACHE"
      "base_output_directory=$out" "--hf_model_path=$S0_SNAPSHOT")
for kv in $S0_BASE_SETTINGS; do
  case ${kv%%=*} in
    save_dtype|lazy_load_tensors|eager_load_method|simulated_cpu_devices_count) args+=("--$kv");;
    *) args+=("$kv");;
  esac
done
s0_phase phase=convert attempt="$attempt" download_s="$download_s"
(cd "$S0_MAXTEXT" && python3 -I "$S0_FILES/host/measure.py" "$work/measure.json" -- \
   env JAX_PLATFORMS=cpu PYTHONPATH="$S0_MAXTEXT/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
   "$S0_PY" -u -m maxtext.checkpoint_conversion.to_maxtext "${args[@]}") > "$work/convert.log" 2>&1
crc=$?
[ $crc -eq 0 ] || s0_fail convert "rc $crc: $(grep -aE 'Error|Killed|No space|not found' "$work/convert.log" | tail -n 1 | cut -c1-200)"
[ -s "$work/measure.json" ] || s0_fail convert "no measurement record"

# Orbax's commit record for step 0 (written last on Cloud Storage) and the checkpoint metadata, then the marker
s0_phase phase=verify_commit attempt="$attempt"
s0_gs_exists "$out/0/commit_success.txt" 2> "$work/commit.err" || s0_fail no_commit_record "$out/0/commit_success.txt: $(cat "$work/commit.err")"
if ! s0_gs_exists "$out/0/_CHECKPOINT_METADATA" 2> "$work/commit.err" \
   && ! s0_gs_exists "$out/0/items/_CHECKPOINT_METADATA" 2>> "$work/commit.err"; then
  s0_fail no_checkpoint_metadata "under $out/0: $(tail -n 1 "$work/commit.err")"
fi
python3 -I "$marker_py" make "$S0_SNAPSHOT_PIN" "$out/0/items" "$S0_MT_SHA" "$work/measure.json" "$S0_HOSTNAME" \
  "$S0_BASE_SETTINGS" "${args[@]}" > "$work/marker.json" || s0_fail marker_make "base_marker.py make failed"
python3 -I "$marker_py" check "$work/marker.json" "$S0_SNAPSHOT_PIN" "$S0_BASE_ROOT" "$S0_BASE_SETTINGS" > /dev/null \
  || s0_fail marker_make "the new marker fails its own check"
s0_gs_put_once "$work/marker.json" "$S0_BASE_MARKER" 2> "$work/marker.err"; prc=$?
[ $prc -le 1 ] || s0_fail marker_write "$(cat "$work/marker.err")"

# read it back through the same check every other worker and every later step uses
s0_need_base 2> "$work/need-base.err" || s0_fail base_marker "$(cat "$work/need-base.err")"
if [ $prc -eq 1 ] || [ "$S0_BASE_ITEMS" != "$out/0/items" ]; then
  # another conversion's marker was there first: use it; this attempt's checkpoint stays unused in the bucket
  done_with existing "unused_attempt=$attempt" "download_s=$download_s"
fi
done_with converter "download_s=$download_s"
