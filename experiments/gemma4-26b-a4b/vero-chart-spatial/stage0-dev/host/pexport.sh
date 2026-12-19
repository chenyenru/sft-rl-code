#!/usr/bin/env bash
# Step `pexport` (worker 0 only, CPU; a run profile's): ONE committed checkpoint of a profile SFT run (psft), named by
# the eval profile (S0_EVAL_*: chart-sft/auto_eval.py writes it from the training driver's OUT_DIR/checkpoints.json),
# MaxText -> Hugging Face WITH the vision tower and projector, then stage 0's export checks (host/export_check.py,
# host/export_projector.py; host/export.sh describes them).
#
#   checkpoint   S0_EVAL_CKPT must be the training run's own: $S0_EXP_PREFIX/<train group>/<train run>/psft/<train key>/
#                train/checkpoints/<step>, with the create-once record psft wrote for it (committed/u<update>.json
#                naming that path and step; or, without one, a checkpoint of the run's PLAN.json: record=absent),
#                Orbax's commit record, model_params and _CHECKPOINT_METADATA (whose sha256 is the checkpoint's identity
#                in the result line)
#   base export  shared by every eval with the same base tag, MaxText tarball and export code: $S0_EXP_PREFIX/
#                base-export/<base tag>-<base export key>/ (BASE_EXPORT.json create-once: the base model converted once,
#                its round trip checked against the snapshot, its check records, projector files and the base
#                checkpoint's vision-tower fingerprint kept: tower-base.json, float32 hashes per tower tensor). The first
#                eval that finds none makes it; any later one reads its records (a race: the first marker wins, the
#                other's attempt stays unused)
#   vision       the training run's PLAN.json (always read; none yet: not_yet) says whether the encoder trained
#                (vision_encoder=trained, the profile's sft.train_vision_encoder) or stayed frozen
#   trained      converted into this eval's own prefix, checked shard by shard against the snapshot; language model
#                changed; the projector stored in float32, changed against the base checkpoint's, and exported exactly
#                as its bf16 rounding. Frozen encoder: vision tower bit-identical to the base export. Trained encoder
#                (export_check.py `verdict vision`): the checkpoint's tower read as stored before the export (every
#                tensor float32), each exported tower tensor equal to it rounded to bf16 in every element, and every
#                tower tensor changed against the base checkpoint's, float32 against float32
#   files        the snapshot's own config, processor and tokenizer files beside the weights (what gets served)
# $S0_RUN_PREFIX/pexport/<step key>/EXPORT.json (create-once) names the attempt and carries the result; a later attempt
# that finds it does nothing. Never published anywhere; nothing in the bucket is deleted or overwritten.
# Result: S0_DONE step=pexport tensors= lm= vision= proj= base_roundtrip_max_steps= base_roundtrip_max= base_roundtrip_differ=
#   base_index_entries= base_export=made|shared vision_same= lm_changed= (frozen) | vision_fp32_changed= vision_export_exact=
#   vision_bf16_changed= lm_changed= vision_stored= (trained) trained_index_entries= vision_encoder=trained|frozen
#   proj_fp32_changed= proj_changed_elems= proj_export_exact= proj_stored= config_diff_keys= trained_convert_s=
#   trained_rss_gb= train_run= update= step= ckpt=<gs path> ckpt_meta_sha= record=present|absent dir=<gs path> wall_s=
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/pexport
mkdir -p "$work"
t_start=$(date +%s)
check_py="$S0_FILES/host/export_check.py"
SMALL=(config.json generation_config.json processor_config.json tokenizer.json tokenizer_config.json)
MIN_FREE_GB=${S0_EXPORT_MIN_FREE_GB:-20}     # to_huggingface stages up to 4 x 3 GB shards locally; the checks hold one
CHECKS=(base.jsonl projector-base-ckpt.safetensors projector-base.bin projector-base.json config-diff-base.json index-base.out verdict-base.out
        tower-base.json)

s0_is_w0 || s0_fail not_worker0 "the export runs on worker 0 only, this is worker $S0_WORKER"
[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[[ ${S0_STEP_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_step_key "S0_STEP_KEY must come from the driver"
[[ ${S0_BASE_EXPORT_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_step_key "S0_BASE_EXPORT_KEY must come from the driver"
[[ ${S0_EVAL_TRAIN_GROUP:-} =~ ^[a-z0-9][a-z0-9-]*$ && ${S0_EVAL_TRAIN_RUN:-} =~ ^[A-Za-z0-9._-]+$ && ${S0_EVAL_TRAIN_KEY:-} =~ ^[0-9a-f]{12}$ \
   && ${S0_EVAL_UPDATE:-} =~ ^[1-9][0-9]*$ && ${S0_EVAL_STEP:-} =~ ^[1-9][0-9]*$ ]] \
  || s0_fail bad_profile "S0_EVAL_TRAIN_GROUP, _TRAIN_RUN, _TRAIN_KEY, _UPDATE and _STEP must come from the eval profile"
train=$S0_EXP_PREFIX/$S0_EVAL_TRAIN_GROUP/$S0_EVAL_TRAIN_RUN/psft/$S0_EVAL_TRAIN_KEY
ckpt=$train/train/checkpoints/$S0_EVAL_STEP
[ "${S0_EVAL_CKPT:-}" = "$ckpt" ] || s0_fail bad_profile "S0_EVAL_CKPT '${S0_EVAL_CKPT:-}' is not $ckpt"
# psft's rule: a checkpoint's trainer step is its optimizer update x mpu (microbatches per update; the training index's,
# from psft's own lines). Given, the eval's step must be that, whatever the record says
if [ -n "${S0_EVAL_MPU:-}" ]; then
  [[ $S0_EVAL_MPU =~ ^[1-9][0-9]*$ ]] && [ "$S0_EVAL_STEP" -eq $((S0_EVAL_UPDATE * S0_EVAL_MPU)) ] \
    || s0_fail bad_profile "S0_EVAL_STEP $S0_EVAL_STEP is not S0_EVAL_UPDATE $S0_EVAL_UPDATE x S0_EVAL_MPU ${S0_EVAL_MPU}"
fi
root=$S0_RUN_PREFIX/pexport/$S0_STEP_KEY
broot=$S0_EXP_PREFIX/base-export/$S0_BASE_TAG-$S0_BASE_EXPORT_KEY
jget() { python3 -I -c 'import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]: v = v[k]
print(" ".join(v) if isinstance(v, list) else v)' "$@"; }

# ---- an earlier attempt's finished export ---------------------------------------------------------------------------------
s0_gs_get "$root/EXPORT.json" "$work/EXPORT.json" 2> "$work/need.err"; rc=$?
[ $rc -le 1 ] || s0_fail_infra bucket "$(cat "$work/need.err")"   # a Storage read that failed: rerun in place
if [ $rc -eq 0 ]; then
  # shellcheck disable=SC2046
  s0_done $(jget "$work/EXPORT.json" tokens) "dir=$(jget "$work/EXPORT.json" dir)" result=stored
fi

# ---- the checkpoint: the training run's own, recorded by it (or planned), committed and whole ------------------------------
# The record psft wrote (committed/u<update>.json) names the path and step. Without one (worker 0 died between Orbax's
# commit and its record, e.g. a preemption right after the final save), a checkpoint of the training run's own plan
# (PLAN.json under the train prefix: the update planned, the step update x its mpu) whose Orbax commit is whole under
# that prefix is taken as well: record=absent in the result and EXPORT.json; no PLAN.json yet: not_yet. In neither place: not_yet (the watcher retries a bounded
# number of times). A listing of a recorded checkpoint that answered without its committed objects: checkpoint_missing
# (retried alike). A Storage call that failed otherwise: infra=1 (rerun in place).
s0_phase phase=checkpoint update="$S0_EVAL_UPDATE" step="$S0_EVAL_STEP"
record=$train/committed/u$(printf %05d "$S0_EVAL_UPDATE").json
record_how=present
rm -f "$work/committed.json" "$work/plan.json"   # only this attempt's reads may exist (the record is uploaded with the checks)
s0_gs_get "$record" "$work/committed.json" 2> "$work/need.err"; rc=$?
[ $rc -le 1 ] || s0_fail_infra checkpoint_record_read "$(cat "$work/need.err")"
# The training run's own plan, PLAN.json, which psft writes create-once under the train prefix at its first start, before
# any record (never the eval profile or the controller's index alone): whether the vision encoder trained (which tower
# check applies) and, without a record, the binding of the update to the step folder
s0_gs_get "$train/PLAN.json" "$work/plan.json" 2> "$work/need.err"; prc=$?
if [ $prc -eq 1 ]; then
  [ $rc -eq 1 ] && s0_fail not_yet "the training run wrote no record $record and no PLAN.json (yet)"
  s0_fail not_yet "the training run wrote $record but no PLAN.json under $train (yet)"
fi
[ $prc -eq 0 ] || s0_fail_infra checkpoint_plan_read "$(cat "$work/need.err")"
[ $rc -eq 1 ] && record_how=absent
python3 -I - "$work/plan.json" "$S0_EVAL_UPDATE" "$S0_EVAL_STEP" "${S0_EVAL_MPU:-}" "$S0_EVAL_TRAIN_KEY" "$record_how" > "$work/plan.check" 2>&1 << 'PY' \
  || s0_fail plan_mismatch "$(tail -n 1 "$work/plan.check" | cut -c1-250)"
import json, sys
p = json.load(open(sys.argv[1]))
u, step, mpu, key, how = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
if p.get('train_key') != key:
    raise SystemExit(f"PLAN.json is train key {p.get('train_key')}, not {key}")
if p.get('vision_encoder') not in ('trained', 'frozen'):
    raise SystemExit(f"PLAN.json names no vision_encoder (trained or frozen): {p.get('vision_encoder')!r}")
if how == 'absent':
    if u not in (p.get('planned') or []):
        raise SystemExit(f"update {u} is not in the training plan {p.get('planned')}")
    if not isinstance(p.get('mpu'), int) or step != u * p['mpu']:
        raise SystemExit(f"step {step} is not update {u} x the plan's mpu {p.get('mpu')}")
    if mpu and int(mpu) != p['mpu']:
        raise SystemExit(f"the eval profile's mpu {mpu} is not the plan's {p['mpu']}")
print(p['vision_encoder'])
PY
vision=$(tail -n 1 "$work/plan.check")
if [ "$record_how" = absent ]; then
  rm -f "$work/committed.json"
else
  python3 -I - "$work/committed.json" "$ckpt" "$S0_EVAL_STEP" "$S0_EVAL_UPDATE" > "$work/committed.check" 2>&1 << 'PY' || s0_fail checkpoint_record "$(tail -n 1 "$work/committed.check" | cut -c1-250)"
import json, sys
r = json.load(open(sys.argv[1]))
want = dict(path=sys.argv[2], step=int(sys.argv[3]), update=int(sys.argv[4]))
bad = {k: r.get(k) for k, v in want.items() if r.get(k) != v}
if bad:
    raise SystemExit(f'the record names {bad}, the eval profile {want}')
if r.get('mpu') is not None and r['step'] != r['update'] * r['mpu']:
    raise SystemExit(f"the record's step {r['step']} is not update {r['update']} x mpu {r['mpu']}")
PY
fi
missing=checkpoint_missing
[ "$record_how" = present ] || missing=not_yet   # no record and no whole commit: in neither place
if ! items=$(gcloud storage ls "$ckpt/" 2> "$work/ls.err"); then
  if grep -qE 'matched no objects|not found: 404|No URLs matched' "$work/ls.err"; then
    s0_fail "$missing" "$ckpt: $(tail -n 1 "$work/ls.err" | cut -c1-200)"
  fi
  s0_fail_infra checkpoint_list "$ckpt: $(tail -n 1 "$work/ls.err" | cut -c1-200)"
fi
for want in model_params/ _CHECKPOINT_METADATA commit_success.txt; do
  grep -q "/$want\$" <<< "$items" || s0_fail "$missing" "$ckpt has no $want (record $record_how)"
done
gcloud storage cat "$ckpt/_CHECKPOINT_METADATA" > "$work/ckpt-meta" 2> "$work/cp.err" \
  || s0_fail_infra checkpoint_read "$(tail -n 1 "$work/cp.err" | cut -c1-200)"
meta_sha=$(sha256sum "$work/ckpt-meta" | cut -c1-64)

# ---- inputs -----------------------------------------------------------------------------------------------------------------
s0_need_base 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail base_missing "no CONVERTED.json under $S0_BASE_ROOT (tag $S0_BASE_TAG)"
[ $rc -eq 0 ] || s0_fail base_marker "$(cat "$work/need.err")"
s0_phase phase=snapshot_full
scratch=$S0_CACHE/export-scratch   # MaxText's staged shards and the shard in check: the profile cache, so what a lost
rm -rf "$scratch"                  # export left on this VM (of any eval run) is cleared here and by s0_make_room
room=$MIN_FREE_GB
[ -f "$S0_SNAPSHOT/.complete-full" ] || room=$((MIN_FREE_GB + 56))   # the snapshot's weights (52 GB) still to come
s0_make_room "$room" keep-snapshot > "$work/room.log" 2>&1 || true   # (the profile cache's downloads; the disk check follows)
mkdir -p "$scratch"
s0_snapshot_or_fail full
free_gb=$(df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9')
[ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || s0_fail disk "${free_gb:-?} GB free under $S0_WORK beside the snapshot; the export needs $MIN_FREE_GB"
"$S0_PY" -I "$check_py" index "$S0_SNAPSHOT" "$work/snapshot-index.json" > "$work/index.out" 2>&1 \
  || s0_fail snapshot_index "$(tail -n 1 "$work/index.out" | cut -c1-250)"

attempt=$(s0_attempt)
tokens=()
fail_check() {   # the EXPORT_FAIL line of a check's output as the step's failure (top level callers only)
  local line; line=$(grep -a '^EXPORT_FAIL ' "$1" | tail -n 1)
  if [ -n "$line" ]; then line=${line#EXPORT_FAIL }; s0_fail "${line%% *}" "$2: ${line#* }"; fi
  s0_fail export_check "$2: $(tail -n 1 "$1" | cut -c1-250)"
}

# one model: convert into the bucket under $3, then check it shard by shard (host/export.sh's export_model). $1 =
# base|trained, $2 = load_parameters_path, $3 = the destination prefix; further arguments go to to_huggingface.
export_model() {
  local m=$1 src=$2 dest=$3 crc url n=0 total; shift 3
  fail_reason=export_$m
  s0_phase phase=convert model="$m" attempt="$attempt" from="$src"
  rm -rf "$scratch/tmp"; mkdir -p "$scratch/tmp"
  (cd "$S0_MAXTEXT" && python3 -I "$S0_FILES/host/measure.py" "$work/measure-$m.json" -- \
     env TMPDIR="$scratch/tmp" JAX_PLATFORMS=cpu PYTHONPATH="$S0_MAXTEXT/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     "$S0_PY" -u -m maxtext.checkpoint_conversion.to_huggingface src/maxtext/configs/base.yml "model_name=$S0_MODEL_NAME" \
     use_multimodal=true scan_layers=false "load_parameters_path=$src" "base_output_directory=$dest/weights" \
     weight_dtype=bfloat16 skip_jax_distributed_system=true "jax_cache_dir=${S0_JAX_CACHE:-$work/jax-cache}" "$@" \
     "--hf_model_path=$S0_SNAPSHOT") > "$work/convert-$m.log" 2>&1
  crc=$?
  rm -rf "$scratch/tmp"
  if [ $crc -ne 0 ]; then
    if grep -aq 'No space left' "$work/convert-$m.log"; then fail_reason=disk; fi
    fail_why="$m rc $crc: $(grep -aE 'Error|Killed|No space|not found|MemoryError' "$work/convert-$m.log" | tail -n 1 | cut -c1-220)"; return 1
  fi
  gcloud storage ls "$dest/weights/*.safetensors" > "$work/shards-$m.txt" 2> "$work/ls.err" \
    || { fail_why="no safetensors under $dest/weights: $(tail -n 1 "$work/ls.err" | cut -c1-200)"; return 1; }
  total=$(grep -c '^gs://' "$work/shards-$m.txt")
  rm -f "$work/$m.jsonl" "$scratch/shard.safetensors"
  while read -r url; do
    n=$((n + 1))
    s0_phase phase=check model="$m" shard="$n" of="$total"
    gcloud storage cp "$url" "$scratch/shard.safetensors" > /dev/null 2> "$work/cp.err" \
      || { fail_why="download of $url: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
    "$S0_PY" -I "$check_py" shard "$m" "$scratch/shard.safetensors" "${url##*/}" "$S0_SNAPSHOT" "$work/snapshot-index.json" "$work/$m.jsonl" "$work" \
      ${shard_tower:+"$shard_tower"} > "$work/check-$m.out" 2>&1 || { fail_why="shard $n: $(tail -n 1 "$work/check-$m.out" | cut -c1-220)"; return 1; }
    rm -f "$scratch/shard.safetensors"
  done < <(grep '^gs://' "$work/shards-$m.txt")
  gcloud storage cat "$dest/weights/model.safetensors.index.json" > "$work/exported-index-$m.json" 2> "$work/cp.err" \
    || { fail_reason=export_index; fail_why="$m: no exported model.safetensors.index.json: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
  if ! "$S0_PY" -I "$check_py" exported-index "$m" "$work/exported-index-$m.json" "$work/$m.jsonl" > "$work/index-$m.out" 2>&1; then
    fail_reason=export_index; fail_why="$m: $(grep -a '^EXPORT_FAIL ' "$work/index-$m.out" | tail -n 1 | cut -d' ' -f3- | cut -c1-220)"
    return 1
  fi
  gcloud storage cp --if-generation-match=0 "${SMALL[@]/#/$S0_SNAPSHOT/}" "$dest/snapshot-files/" > /dev/null 2> "$work/cp.err" \
    || { fail_why="upload of the snapshot's files: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
  gcloud storage cat "$dest/weights/config.json" > "$work/generated-config-$m.json" 2> "$work/cp.err" \
    || { fail_why="no generated config.json: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
  "$S0_PY" -I "$check_py" config "$work/generated-config-$m.json" "$S0_SNAPSHOT/config.json" "$work/config-diff-$m.json" > "$work/config-$m.out" 2>&1 \
    || { fail_why="config diff: $(tail -n 1 "$work/config-$m.out" | cut -c1-200)"; return 1; }
}
projector() {   # $1 = trained|base, $2 = the checkpoint item, further arguments go to export_projector.py
  local m=$1 item=$2; shift 2
  JAX_PLATFORMS=cpu "$S0_PY" -u "$S0_FILES/host/export_projector.py" "$item" "$work/projector-$m-ckpt.safetensors" "$@" \
    > "$work/projector-$m.log" 2>&1
}
projector_fail() {   # the step's failure for a projector / tower read that failed: $1 = trained|base, $2 = what for
  local why
  why=$(grep -aE '^(PROJECTOR|TOWER)_FAIL' "$work/projector-$1.log" | tail -n 1 | cut -c1-200)
  if [[ $why == TOWER_FAIL* ]]; then s0_fail vision_tower "$2: $why $(tail -n 1 "$work/projector-$1.log" | cut -c1-120)"; fi
  s0_fail projector_fp32 "$2: $why $(tail -n 1 "$work/projector-$1.log" | cut -c1-120)"
}
# a checkpoint's vision tower as it stores it (export_projector.py --tower), in HF names and orientation: kept only while
# the checks need it (about 2.3 GB in float32), in the profile cache's export scratch, which the next export of any eval
# run on this VM clears first (and s0_make_room may clear), so a failed or preempted export leaves nothing behind for long
tower_args() { printf '%s\n' --tower "$scratch/tower-$1-ckpt.safetensors" --index "$work/snapshot-index.json"; }
measured() { python3 -I -c 'import json, sys; m = json.load(open(sys.argv[1])); print(m["wall_s"], m["rss_peak_gb"])' "$work/measure-$1.json"; }

# ---- the base export: shared, made once -------------------------------------------------------------------------------------
fail_why=''; fail_reason=''; shard_tower=''
rm -f "$work/tower-trained.json"   # an earlier attempt's tower fingerprint is never read (its dumps went with the scratch)
rm -f "${CHECKS[@]/#/$work/}"
s0_gs_get "$broot/BASE_EXPORT.json" "$work/BASE_EXPORT.json" 2> "$work/need.err"; rc=$?
[ $rc -le 1 ] || s0_fail bucket "$(cat "$work/need.err")"
base_how=shared
if [ $rc -eq 1 ]; then
  base_how=made
  bdest=$broot/$attempt
  export_model base "$S0_BASE_ITEMS" "$bdest/base" checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false \
    || s0_fail "$fail_reason" "$fail_why"
  "$S0_PY" -I "$check_py" verdict base "$work/snapshot-index.json" "$work/base.jsonl" > "$work/verdict-base.out" 2>&1 \
    || fail_check "$work/verdict-base.out" base
  s0_phase phase=projector model=base
  mapfile -t targs < <(tower_args base)
  projector base "$S0_BASE_ITEMS" --ocdbt false --zarr3 false "${targs[@]}" || projector_fail base "base checkpoint"
  # the base checkpoint's tower, kept as a fingerprint (float32 hashes) for every eval of a trained encoder
  "$S0_PY" -I "$check_py" tower-fingerprint "$scratch/tower-base-ckpt.safetensors" "$work/snapshot-index.json" "$work/tower-base.json" \
    > "$work/tower-base.out" 2>&1 || fail_check "$work/tower-base.out" base_tower
  rm -f "$scratch/tower-base-ckpt.safetensors"
  gcloud storage cp --if-generation-match=0 "${CHECKS[@]/#/$work/}" "$bdest/checks/" > /dev/null 2> "$work/cp.err" \
    || s0_fail upload "the base check records: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
  python3 -I - "$bdest" "$S0_BASE_ITEMS" "$S0_BASE_TAG" "$S0_MT_SHA" "$S0_HOSTNAME" "$work/BASE_EXPORT.new" "${CHECKS[@]}" << 'PY' \
    || s0_fail marker_make "BASE_EXPORT.json could not be written"
import json, sys, time
dest, base, tag, mt, host, out = sys.argv[1:7]
json.dump(dict(dir=dest, weights=f'{dest}/base/weights', files=f'{dest}/base/snapshot-files', checks=f'{dest}/checks',
               check_files=sys.argv[7:], base_items=base, base_tag=tag, maxtext_tarball_sha256=mt, host=host,
               at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), open(out, 'w'), indent=1, sort_keys=True)
PY
  s0_gs_put_once "$work/BASE_EXPORT.new" "$broot/BASE_EXPORT.json" 2> "$work/marker.err"; prc=$?
  [ $prc -le 1 ] || s0_fail marker_write "$(cat "$work/marker.err")"
  [ $prc -eq 0 ] || base_how=shared_after_race
  s0_gs_get "$broot/BASE_EXPORT.json" "$work/BASE_EXPORT.json" 2> "$work/need.err" || s0_fail bucket "$(cat "$work/need.err")"
fi
bchecks=$(jget "$work/BASE_EXPORT.json" checks) || s0_fail base_export "unreadable BASE_EXPORT.json"
[[ $bchecks == "$broot/"*/checks ]] || s0_fail base_export "BASE_EXPORT.json names $bchecks, not a prefix of $broot"
if [ "$base_how" != made ]; then   # the shared export's records stand in for this eval's own base export
  rm -f "${CHECKS[@]/#/$work/}"
  gcloud storage cp "${CHECKS[@]/#/$bchecks/}" "$work/" > /dev/null 2> "$work/cp.err" \
    || s0_fail base_export "the base check records under $bchecks: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
  "$S0_PY" -I "$check_py" verdict base "$work/snapshot-index.json" "$work/base.jsonl" > "$work/verdict-base.out" 2>&1 \
    || fail_check "$work/verdict-base.out" base_shared
fi
read -r -a part < "$work/verdict-base.out"; tokens+=("${part[@]}" "$(cat "$work/index-base.out")" "base_export=$base_how")

# ---- the trained checkpoint ---------------------------------------------------------------------------------------------------
# Its projector (and, for a trained encoder, its whole vision tower) as the checkpoint stores it, read before the export
# so the shard checks can compare each exported tower tensor with it (PLAN.json's vision_encoder decides which check)
dest=$root/$attempt
s0_phase phase=projector model=trained vision="$vision"
targs=()
[ "$vision" = trained ] && mapfile -t targs < <(tower_args trained)
projector trained "$ckpt/model_params" --require float32 "${targs[@]}" || projector_fail trained "trained checkpoint"
if [ "$vision" = trained ]; then
  "$S0_PY" -I "$check_py" tower-fingerprint "$scratch/tower-trained-ckpt.safetensors" "$work/snapshot-index.json" "$work/tower-trained.json" \
    > "$work/tower-trained.out" 2>&1 || fail_check "$work/tower-trained.out" trained_tower
  shard_tower=$scratch/tower-trained-ckpt.safetensors
fi
export_model trained "$ckpt/model_params" "$dest/trained" || s0_fail "$fail_reason" "$fail_why"
shard_tower=''
rm -f "$scratch/tower-trained-ckpt.safetensors"
if [ "$vision" = trained ]; then
  "$S0_PY" -I "$check_py" verdict vision "$work/snapshot-index.json" "$work/trained.jsonl" "$work/base.jsonl" "$work/tower-trained.json" \
    "$work/tower-base.json" > "$work/verdict-trained.out" 2>&1 || fail_check "$work/verdict-trained.out" trained
else
  "$S0_PY" -I "$check_py" verdict trained "$work/snapshot-index.json" "$work/trained.jsonl" "$work/base.jsonl" > "$work/verdict-trained.out" 2>&1 \
    || fail_check "$work/verdict-trained.out" trained
fi
read -r -a part < "$work/verdict-trained.out"; tokens+=("${part[@]}" "$(cat "$work/index-trained.out")" "vision_encoder=$vision")
"$S0_PY" -I "$check_py" projector "$work/projector-trained-ckpt.safetensors" "$work/projector-base-ckpt.safetensors" "$work" \
  > "$work/verdict-projector.out" 2>&1 || fail_check "$work/verdict-projector.out" projector
read -r -a part < "$work/verdict-projector.out"; tokens+=("${part[@]}")
tokens+=("$(cat "$work/config-trained.out")")
read -r secs rss < <(measured trained); tokens+=("trained_convert_s=$secs" "trained_rss_gb=$rss")

# ---- the records, then the marker -------------------------------------------------------------------------------------------------
s0_phase phase=record attempt="$attempt"
uploads=("$work/trained.jsonl" "$work/projector-trained-ckpt.safetensors" "$work/config-diff-trained.json" "$work/plan.json")
[ "$vision" = trained ] && uploads+=("$work/tower-trained.json")
[ "$record_how" = absent ] || uploads+=("$work/committed.json")   # this attempt's read of psft's record, when there is one
gcloud storage cp --if-generation-match=0 "${uploads[@]}" "$dest/checks/" > /dev/null 2> "$work/cp.err" \
  || s0_fail upload "the check records: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
tokens+=("train_run=$S0_EVAL_TRAIN_RUN" "update=$S0_EVAL_UPDATE" "step=$S0_EVAL_STEP" "ckpt=$ckpt" "ckpt_meta_sha=$meta_sha"
         "record=$record_how")
python3 -I - "$dest" "$ckpt" "$meta_sha" "$broot" "$S0_HOSTNAME" "$work/marker.json" "${tokens[@]}" << 'PY' || s0_fail marker_make "EXPORT.json could not be written"
import json, sys, time
dest, ckpt, meta, broot, host, out = sys.argv[1:7]
json.dump(dict(dir=dest, models=dict(trained=dict(weights=f'{dest}/trained/weights', files=f'{dest}/trained/snapshot-files')),
               checkpoint=ckpt, checkpoint_metadata_sha256=meta, base_export=broot,
               serve='a model directory = files/* + weights/*.safetensors + weights/model.safetensors.index.json',
               tokens=sys.argv[7:], host=host, at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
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
