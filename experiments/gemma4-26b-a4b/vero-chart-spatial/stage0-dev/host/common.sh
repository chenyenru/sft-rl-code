# Shared paths, names and helpers for every stage-0 host step (Gemma 4 26B-A4B image SFT gate, DESIGN.md stage 0), on
# one multi-host slice: v5p-32, v6e-32 or v6e-64, in us-east5 or us-central1.
# Sourced by s0_host.sh and by each host/<step>.sh:   . "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# Sourcing only sets variables and creates the run's local directories; it calls no bucket and no network.
# Two runs (say us-east5 v5p-32 and us-central1 v6e-32) share nothing: each has its own run name, hence its own
# ~/vero-s0/runs/<run>/ on its workers and its own stage0/<run>/ prefix, in its own region's bucket.
# This file is part of every step's key (driver.py step_keys): editing it makes the driver run every step again
# (the converted base and the data parquet are still found in the bucket and not rebuilt). Step-specific settings
# belong in the step's own host/<step>* files.
#
# Environment the driver passes at launch (remote_s0.sh run): S0_RUN, S0_ATTEMPT (this launch's id: it names the
# step's log and markers), S0_STEP_KEY, S0_STEP_LIMIT_S, S0_MT_SHA, S0_BASE_TAG, and the placement S0_ACC, S0_HOSTS,
# S0_CHIPS, S0_BUCKET (driver.py's ACCELERATORS and BUCKETS tables are their one source; nothing here assumes a worker
# or chip count), plus S0_LOGIT_WEIGHT_DTYPE, S0_KL_GATE and S0_LOGIT_MAX_LEN for the logit check.
# A run profile (driver.py --profile) may add, all opt-in (unset: stage 0's gate exactly, the same names and data key):
#   S0_RUN_GROUP             the run's bucket prefix group (default stage0): .../<group>/<run>/
#   S0_ROWS_FILE             the staged rows file the data steps read (default rows/gate-rows.parquet)
#   S0_MAX_PROMPT_TOKENS, S0_MAX_RESPONSE_TOKENS, S0_MIN_ROWS   the caps and the row floor (default 3,072, 16,384, 640)
#   S0_DATA_TAG, S0_DATA_NUM_SHARDS, S0_DATA_EXCLUDE   the data build's name tag (default gate), equal shards, and the
#                            test set its rows must not match (chartqa: the pinned ChartQA test parquet below); the last
#                            two enter the data key only when set
#   S0_REQUIRE_DONE          GROUP/RUN:STEP[:STEP...]: steps another run must have recorded first (s0_require_done)
#   S0_EVICT_RUNS            RUN[:RUN...]: finished runs whose downloads s0_make_room may remove (default: none)

# ---- inherited settings that could reach past this run's region or identity ----------------------------------------
# MaxText reads any M_<SETTING> environment variable as a config override (pyconfig), so an inherited M_JAX_CACHE_DIR
# or M_BASE_OUTPUT_DIRECTORY could point a step at another region's bucket behind the zone check: none is kept. Steps
# pass every such setting on the command line (the compile cache as jax_cache_dir=$S0_JAX_CACHE, a local directory).
for _v in $(compgen -e | grep -E '^M_[A-Z0-9_]+$' || true); do unset "$_v"; done
# Hugging Face is read anonymously (public model and dataset): no token from the environment or a login file is used.
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
# Nothing in the bucket is deleted: gcloud's parallel composite upload (a large file, a bucket that allows it) writes
# component objects and deletes them after composing, so it is off for every gcloud storage call of a step.
export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False

# ---- where things are on a worker -----------------------------------------------------------------------------------
S0_FILES=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # the staged, hash-named file set (remote_s0.sh stage)
S0_ROOT=${S0_ROOT:-$HOME/vero-s0}                           # files/<hash>/, runs/<run>/ and runtime/
S0_RUN=${S0_RUN:-}                                          # the run's name (driver default: s0-<region>-<accelerator>)
S0_ATTEMPT=${S0_ATTEMPT:-manual}                            # this launch of the step (the driver makes one per launch)
S0_HOME=${S0_HOME:-$S0_ROOT/runs/${S0_RUN:-RUN-NOT-SET}}    # this run's own logs and scratch on this worker
S0_LOGS=$S0_HOME/logs                                       # <step>.<attempt>.log, .done|.fail, .sid, .result
S0_WORK=$S0_HOME/work                                       # scratch of all steps (one sub-directory per step)
# The runtime: stage 0's own directory, built by the `setup` step with tpu-parity's host_setup.sh and pipeline.sh
# (staged unchanged in bundle/tools, run with OLMICRO_BASE pointing here). Not ~/olmicro-parity: another workload's
# runtime on the same machine is never replaced.
S0_BUNDLE=$S0_FILES/bundle                                  # the staged tarballs and setup scripts (hashes in MANIFEST)
S0_RT_BASE=${S0_RT_BASE:-$S0_ROOT/runtime}
S0_PY=$S0_RT_BASE/rt/venv/bin/python                        # venv: MaxText [tpu-post-train], transformers, vLLM, tunix
S0_UV=$HOME/.local/bin/uv
S0_MAXTEXT=$S0_RT_BASE/src/maxtext                          # the MaxText fork tree (src/maxtext, tests, ...)
S0_TUNIX=$S0_RT_BASE/src/tunix
S0_BUNDLE_TGZ=$S0_BUNDLE/maxtext-patched.tar.gz             # its sha256 is the bundle's identity (S0_MT_SHA)
S0_JAX_CACHE=$S0_WORK/jax-cache                             # compile cache of this run on this worker (local disk)
# A profile's runs (S0_RUN_GROUP set, not stage0) keep the downloads every run of the same inputs shares (the base
# snapshot, the parquet shards) in one place per worker, $S0_ROOT/cache: many evals and training runs follow each other
# on one VM under different run names, and a 52 GB snapshot per run name would fill its disk. The gate keeps its own.
case ${S0_RUN_GROUP:-stage0} in stage0) S0_CACHE=$S0_WORK;; *) S0_CACHE=$S0_ROOT/cache;; esac
S0_PROMPTS=$S0_FILES/prompts                                # data/prompts: shared_format.py, template, system prompt
S0_ROWS_FILE=${S0_ROWS_FILE:-rows/gate-rows.parquet}        # a profile names its own staged rows file
case $S0_ROWS_FILE in rows/*.parquet) ;; *) S0_ROWS_FILE=rows/NOT-A-ROWS-FILE.parquet;; esac
case $S0_ROWS_FILE in *..*|*/*/*) S0_ROWS_FILE=rows/NOT-A-ROWS-FILE.parquet;; esac
S0_ROWS=$S0_FILES/$S0_ROWS_FILE                             # the 704 gate rows (no images), or the profile's rows
S0_SNAPSHOT_PIN=$S0_FILES/snapshot.json                     # per-file SHA-256 of the base snapshot

# ---- model ----------------------------------------------------------------------------------------------------------
S0_MODEL_REPO=google/gemma-4-26B-A4B
S0_MODEL_REVISION=24548b62aa021d562695c04aaf7758a1ea47990b
S0_MODEL_NAME=gemma4-26b                                    # MaxText model_name
S0_SNAPSHOT=$S0_CACHE/snapshot/gemma-4-26B-A4B-24548b62     # HF snapshot: tokenizer and configs on every worker
                                                            # (s0_need_snapshot small), weights too after `full`
S0_IMAGE_TOKENS=280                                         # soft tokens per image (672x960)
S0_IMAGE_EXTRA_TOKENS=281                                   # <|image|> -> begin + 280 + end

# ---- placement (from the driver; s0_host.sh refuses a step when a value is missing or does not fit this worker) ------
S0_ACC=${S0_ACC:-}                                          # v5p-32: 4 workers, 16 chips, ~95 GB HBM per chip (default)
S0_LAYOUT=$S0_ACC                                           # v6e-32: 8 workers, 32 chips, 31.25 GB HBM per chip
                                                            # v6e-64: 16 workers, 64 chips, the same chips as v6e-32
S0_HOSTS=${S0_HOSTS:-}                                      # TPU workers of the slice
S0_CHIPS=${S0_CHIPS:-}                                      # chips of the slice (what chip-hours count)
S0_CHIPS_PER_HOST=
if [[ $S0_HOSTS =~ ^[1-9][0-9]*$ && $S0_CHIPS =~ ^[1-9][0-9]*$ ]]; then S0_CHIPS_PER_HOST=$((S0_CHIPS / S0_HOSTS)); fi
S0_BUCKET=${S0_BUCKET:-}                                    # the bucket of the slice's own region, nothing else
# The host's own zone-to-bucket table (as rl_host.sh keeps one): s0_host.sh checks S0_BUCKET against the VM's zone
# before every step and state read, so nothing here reads or writes another region's bucket.
s0_bucket_of_zone() {
  case $1 in us-east5-*) echo rebecca_east5;; us-central1-*) echo rebecca_central1;; *) return 1;; esac
}
S0_HOSTNAME=$(hostname)
case $S0_HOSTNAME in *-w-[0-9]|*-w-[0-9][0-9]) S0_WORKER=${S0_HOSTNAME##*-w-};; *) S0_WORKER=;; esac
S0_SLICE=${S0_HOSTNAME%-w-*}
# One JAX process on this worker's own chips, apart from the slice's other workers (the 26B engines ran this way on
# v5p-32 in October; v5p-32 and v6e-32 workers both hold 4 chips, 2x2x1):
#   env "${S0_SPLIT_ENV[@]}" JAX_PLATFORMS=tpu python ...
S0_SPLIT_ENV=(TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_CHIPS=0,1,2,3 TPU_PROCESS_PORT=8476
              TPU_PROCESS_ADDRESSES=127.0.0.1:8476 CLOUD_TPU_TASK_ID=0)

# ---- bucket prefixes (all in the region's bucket: rebecca_east5 or rebecca_central1) ----------------------------------
S0_GS=gs://${S0_BUCKET:-BUCKET-NOT-SET}
S0_EXP_PREFIX=$S0_GS/gemma4-26b-a4b-vero-chart-spatial
S0_RUN_GROUP=${S0_RUN_GROUP:-stage0}                        # a profile's own group (chart-sft, chart-sft-eval, ...)
[[ $S0_RUN_GROUP =~ ^[a-z0-9][a-z0-9-]*$ ]] || S0_RUN_GROUP=GROUP-NOT-VALID
S0_RUN_PREFIX=$S0_EXP_PREFIX/$S0_RUN_GROUP/${S0_RUN:-RUN-NOT-SET}  # everything this run writes besides the base and the data
S0_STATE_PREFIX=$S0_RUN_PREFIX/state                        # <step>-<key>.line: result lines of finished steps
S0_JAX_CACHE_BUCKET=$S0_RUN_PREFIX/jax-cache                # a compile cache every worker shares, in this region's bucket
                                                            # (for a step that wants one; pass it as jax_cache_dir=)
# The multimodal conversion, made in this region from the Hugging Face snapshot (never copied between regions): a
# sibling of the region's text-only conversions (us-east5: base-maxtext-24548b62-v5p16-a2, which no step writes), named
# after the bundle's MaxText tarball (mt + 12 hex of its sha256, or the driver's --base-tag).
# CONVERTED.json (create-once) names the checkpoint: <root>/<attempt>/0/items.
if [ -z "${S0_BASE_TAG:-}" ] && [ -f "$S0_BUNDLE_TGZ" ]; then S0_BASE_TAG=mt$(sha256sum "$S0_BUNDLE_TGZ" | cut -c1-12); fi
S0_BASE_TAG=${S0_BASE_TAG:-TAG-NOT-SET}
S0_BASE_ROOT=$S0_GS/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-multimodal-$S0_BASE_TAG
# How the base is converted. host/base.sh builds the converter's arguments from these, CONVERTED.json records them, and
# s0_need_base refuses a marker made with other settings (a --base-tag pointing at another kind of conversion).
S0_BASE_SETTINGS="model_name=$S0_MODEL_NAME use_multimodal=true scan_layers=false save_dtype=bfloat16 lazy_load_tensors=false eager_load_method=safetensors simulated_cpu_devices_count=16 checkpoint_storage_use_ocdbt=false checkpoint_storage_use_zarr3=false"
S0_BASE_MARKER=$S0_BASE_ROOT/CONVERTED.json
S0_BASE_MARKER_LOCAL=$S0_WORK/base/CONVERTED.json           # verified copy, written by s0_need_base
S0_BASE_ITEMS=                                              # set by s0_need_base: load_parameters_path

# ---- data -----------------------------------------------------------------------------------------------------------
S0_MAX_PROMPT_TOKENS=${S0_MAX_PROMPT_TOKENS:-3072}          # the prompt budget (raised from 2,048; a profile's own)
S0_MAX_RESPONSE_TOKENS=${S0_MAX_RESPONSE_TOKENS:-16384}
S0_MIN_ROWS=${S0_MIN_ROWS:-640}                             # 20 updates of 32; 697 of the 704 rows fit the caps
for _v in S0_MAX_PROMPT_TOKENS S0_MAX_RESPONSE_TOKENS S0_MIN_ROWS; do
  [[ ${!_v} =~ ^[1-9][0-9]{0,6}$ ]] || printf -v "$_v" '%s' 1   # never a value a shell would expand; 1 fails every check
done
S0_MAX_TARGET_LENGTH=$((S0_MAX_PROMPT_TOKENS + S0_MAX_RESPONSE_TOKENS))   # the full training length (19,456 by default)
# The ChartQA test parquet the serve steps read and a profile's data build excludes (S0_DATA_EXCLUDE=chartqa): public,
# read-only, pinned (host/serve.sh pins the same file)
S0_CHARTQA_REPO=lmms-lab-encoder/ChartQA
S0_CHARTQA_REV=9e63b7df1592a1c2158e735cc1725454aef0d6d9
S0_CHARTQA_FILE=data/test-00000-of-00001.parquet
S0_CHARTQA_SHA=${S0_CHARTQA_SHA:-165263505f2998aba65d819b44be832edecd92d676fee2c030645f784cd55d06}   # override: tests only
# The data build of a profile (opt-in): equal shards and a test set to exclude. Unset, nothing below changes the key.
S0_DATA_TAG=${S0_DATA_TAG:-gate}
[[ $S0_DATA_TAG =~ ^[a-z0-9]+$ ]] || S0_DATA_TAG=TAG-NOT-VALID
S0_DATA_NUM_SHARDS=${S0_DATA_NUM_SHARDS:-}
[[ $S0_DATA_NUM_SHARDS =~ ^([1-9][0-9]{0,3})?$ ]] || S0_DATA_NUM_SHARDS=NOT-VALID
S0_DATA_EXCLUDE=${S0_DATA_EXCLUDE:-}
case $S0_DATA_EXCLUDE in ''|chartqa) ;; *) S0_DATA_EXCLUDE=NOT-VALID;; esac
S0_DATA_BUILD=''                                            # what the profile adds to the data key
[ -z "$S0_DATA_NUM_SHARDS" ] || S0_DATA_BUILD+="num_shards=$S0_DATA_NUM_SHARDS "
[ -z "$S0_DATA_EXCLUDE" ] || S0_DATA_BUILD+="exclude=$S0_DATA_EXCLUDE:$S0_CHARTQA_SHA "
# Keyed by the rows file's sha256, plus the builder, the prompt files, the tokenizer and the caps
S0_ROWS_SHA=
S0_DATA_KEY=NOT-STAGED
if [ -f "$S0_ROWS" ] && [ -f "$S0_FILES/build_sft_parquet.py" ] && [ -f "$S0_SNAPSHOT_PIN" ]; then
  S0_ROWS_SHA=$(sha256sum "$S0_ROWS" | cut -c1-64)
  S0_DATA_KEY=${S0_ROWS_SHA:0:12}-$( { sha256sum < "$S0_FILES/build_sft_parquet.py"
      for _f in shared_format.py chat_template.jinja shared_system_prompt.txt; do sha256sum < "$S0_PROMPTS/$_f"; done
      grep -oE '"tokenizer\.json": *"[0-9a-f]{64}"' "$S0_SNAPSHOT_PIN"
      echo "$S0_MAX_PROMPT_TOKENS $S0_MAX_RESPONSE_TOKENS"
      [ -z "$S0_DATA_BUILD" ] || echo "$S0_DATA_BUILD"; } 2>&1 | sha256sum | cut -c1-12)
fi
S0_DATA_ROOT=$S0_EXP_PREFIX/data/$S0_DATA_TAG-$S0_DATA_KEY  # DATA.json (create-once) names <root>/<attempt>/
S0_DATA_MARKER=$S0_DATA_ROOT/DATA.json
S0_DATA_DIR=$S0_CACHE/data/$S0_DATA_TAG-$S0_DATA_KEY        # local copy after s0_need_data: train-*.parquet,
                                                            # report.json, DATA.json

if [ -n "$S0_RUN" ]; then mkdir -p "$S0_LOGS" "$S0_WORK" "$S0_CACHE"; fi
: "${S0_STEP:=manual}"
: "${S0_RESULT_FILE:=/dev/stdout}"                          # s0_host.sh points this at logs/<step>.<attempt>.result

# ---- result and progress lines --------------------------------------------------------------------------------------
# Every value is one token: whitespace becomes '_', non-printable bytes are dropped.
_s0_clean() { LC_ALL=C tr -s '[:space:]' '_' | LC_ALL=C tr -cd '\41-\176' | cut -c1-"${1:-300}"; }

# s0_phase key=value ...      a progress line in the step's log (the driver's status poll shows the last one)
s0_phase() { echo "S0_PHASE step=$S0_STEP $*"; }

# s0_done key=value ...       the step's result line; ends the step script with exit 0. Call it at top level only
# (not inside $(...) or a pipeline, where exit would leave just the subshell).
s0_done() {
  local line="S0_DONE step=$S0_STEP" kv
  for kv in "$@"; do line+=" $(printf '%s' "$kv" | _s0_clean 400)"; done
  printf '%s\n' "$line" > "$S0_RESULT_FILE"
  exit 0
}

# s0_fail REASON [detail ...] the step's failure line; ends the step script with exit 1. Top level only.
# The driver stops on it: releases the claim and reports. It never reruns a step that failed this way (out of memory,
# a failed gate, a code error, a bad input).
s0_fail() {
  local reason line
  reason=$(printf '%s' "${1:-unknown}" | _s0_clean 60); shift || true
  line="S0_FAIL step=$S0_STEP reason=$reason${S0_FAIL_INFRA:+ infra=1}"
  if [ $# -gt 0 ]; then line+=" detail=$(printf '%s' "$*" | _s0_clean 300)"; fi
  # S0_FAIL_EXTRA (opt-in, a profile step's): further key=value tokens the driver reads off a failed step's line, e.g.
  # psft's committed=482/964 mpu=1 (the checkpoints committed before the failure). Only well-formed tokens are kept.
  local kv
  for kv in ${S0_FAIL_EXTRA:-}; do
    [[ $kv =~ ^[a-z_]+=[A-Za-z0-9._/:-]{1,200}$ ]] && line+=" $kv"
  done
  printf '%s\n' "$line" > "$S0_RESULT_FILE"
  exit 1
}

# s0_fail_infra REASON [detail ...]   the same, marked infra=1: ONLY for a failure that a rerun can fix with nothing
# changed, i.e. a download that did not arrive (Hugging Face, PyPI), or (pexport) a Storage call that failed without
# saying the object is absent. The driver reruns the step in place, at most 3
# such reruns in a row for the whole run, then stops as for s0_fail. When in doubt, use s0_fail.
s0_fail_infra() { S0_FAIL_INFRA=1 s0_fail "$@"; }

s0_is_w0() { [ "$S0_WORKER" = 0 ]; }
# a fresh bucket sub-prefix name: this slice, this second, and a random part so two calls never share one
s0_attempt() { echo "a-$S0_SLICE-$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"; }

# ---- Cloud Storage (this VM's region's bucket only). Lookups fail closed: only gcloud's own "no such object" answers count
# as absent; any other failure is an error, never "absent". Nothing here deletes or overwrites an object. ----------------
# s0_gs_exists URL        0 present, 1 absent, 2 any other failure (message on stderr)
s0_gs_exists() {
  local err
  if err=$(gcloud storage objects describe "$1" --format='value(name)' 2>&1 >/dev/null); then return 0; fi
  if grep -qE 'matched no objects|not found: 404' <<< "$err"; then return 1; fi
  echo "storage lookup of $1 failed: $(tail -n 1 <<< "$err" | cut -c1-200)" >&2
  return 2
}
# s0_gs_get URL FILE      0 copied to FILE, 1 absent, 2 any other failure
s0_gs_get() {
  local rc
  s0_gs_exists "$1"; rc=$?
  [ $rc -eq 0 ] || return $rc
  if gcloud storage cp "$1" "$2" > /dev/null 2> "$S0_WORK/gs-get.err"; then return 0; fi
  echo "storage read of $1 failed: $(tail -n 1 "$S0_WORK/gs-get.err" | cut -c1-200)" >&2
  return 2
}
# s0_gs_put_once FILE URL 0 created, 1 the object already exists (kept as it is), 2 any other failure
s0_gs_put_once() {
  local err
  if err=$(gcloud storage cp --if-generation-match=0 "$1" "$2" 2>&1 >/dev/null); then return 0; fi
  if grep -qiE 'precondition|412' <<< "$err"; then return 1; fi
  echo "storage write of $2 failed: $(tail -n 1 <<< "$err" | cut -c1-200)" >&2
  return 2
}

# ---- inputs a step asks for (idempotent; each makes the local copy on THIS worker, whatever earlier attempt or slice
# produced the bucket copy). Call them in the step's own shell, not in $(...). -----------------------------------------
# s0_need_snapshot small|full   $S0_SNAPSHOT holds the pinned tokenizer and config files (small), or those and the
#   weights (full, ~52 GB, local disk), every file checked against $S0_SNAPSHOT_PIN. Log: $S0_WORK/snapshot.log
#   Returns 0, 4 when the download itself failed (a rerun may fix it), 3 for anything else (disk, a hash mismatch).
s0_need_snapshot() {
  mkdir -p "$S0_SNAPSHOT"
  ( flock 8
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 HF_HOME=$S0_WORK/hf-cache \
      "$S0_PY" -I "$S0_FILES/host/snapshot.py" "$S0_SNAPSHOT_PIN" "$S0_SNAPSHOT" "${1:?small|full}"
  ) 8> "$S0_CACHE/snapshot.lock" >> "$S0_WORK/snapshot.log" 2>&1
}
# s0_snapshot_or_fail small|full   s0_need_snapshot, ending the step on a failure: a download failure as infra=1
# (the driver reruns the step), anything else as a plain failure. Top level only.
s0_snapshot_or_fail() {
  local rc
  s0_need_snapshot "$1"; rc=$?
  [ $rc -eq 0 ] && return 0
  if [ $rc -eq 4 ]; then s0_fail_infra snapshot_download "$(tail -n 1 "$S0_WORK/snapshot.log")"; fi
  s0_fail snapshot "$(tail -n 1 "$S0_WORK/snapshot.log")"
}

# s0_need_base   0: the multimodal base is converted (marker, commit record and checkpoint metadata all there); sets
#                   S0_BASE_ITEMS and writes $S0_BASE_MARKER_LOCAL
#                1: no CONVERTED.json yet      2: error (message on stderr)
s0_need_base() {
  local d=$S0_WORK/base rc items
  mkdir -p "$d"
  s0_gs_get "$S0_BASE_MARKER" "$d/marker.tmp"; rc=$?
  [ $rc -eq 0 ] || return $rc
  if ! items=$(python3 -I "$S0_FILES/host/base_marker.py" check "$d/marker.tmp" "$S0_SNAPSHOT_PIN" "$S0_BASE_ROOT" \
               "$S0_BASE_SETTINGS" 2>&1); then
    echo "$S0_BASE_MARKER fails its check: $items" >&2; return 2
  fi
  s0_gs_exists "${items%/items}/commit_success.txt"; rc=$?
  if [ $rc -ne 0 ]; then
    # the reason first: the step's failure line keeps 300 characters of this
    echo "HOLD: no commit record for the checkpoint CONVERTED.json names (lookup rc $rc): ${items%/items}/commit_success.txt" >&2
    return 2
  fi
  # and the checkpoint's own metadata, as host/base.sh requires of a fresh conversion: the commit record alone does
  # not show that the checkpoint's objects are still there
  if ! s0_gs_exists "${items%/items}/_CHECKPOINT_METADATA" 2> /dev/null \
     && ! s0_gs_exists "$items/_CHECKPOINT_METADATA" 2> /dev/null; then
    echo "HOLD: no checkpoint metadata for the checkpoint CONVERTED.json names: $items/_CHECKPOINT_METADATA" >&2
    return 2
  fi
  mv -f "$d/marker.tmp" "$S0_BASE_MARKER_LOCAL"
  S0_BASE_ITEMS=$items
}

# s0_need_data   0: $S0_DATA_DIR holds train-*.parquet and report.json, each shard checked against report.json
#                1: no DATA.json yet           2: error (message on stderr)
s0_need_data() {
  local d=$S0_WORK/data-marker rc dir out
  mkdir -p "$d" "$S0_DATA_DIR"
  s0_gs_get "$S0_DATA_MARKER" "$d/marker.tmp"; rc=$?
  [ $rc -eq 0 ] || return $rc
  if ! dir=$(python3 -I "$S0_FILES/host/data_check.py" marker "$d/marker.tmp" "$S0_ROWS_SHA" "$S0_DATA_ROOT" "$S0_MIN_ROWS" \
             "$S0_MAX_PROMPT_TOKENS" "$S0_MAX_RESPONSE_TOKENS" 2>&1); then
    echo "$S0_DATA_MARKER fails its check: $dir" >&2; return 2
  fi
  if ! python3 -I "$S0_FILES/host/data_check.py" local "$d/marker.tmp" "$S0_DATA_DIR" > /dev/null 2>&1; then
    # not the marker's exact file set (nothing yet, a changed shard, or a shard report.json does not list): this
    # worker's own copy is emptied and fetched again, so no stray train-*.parquet survives beside the listed ones
    rm -f "$S0_DATA_DIR"/train-*.parquet "$S0_DATA_DIR/report.json" "$S0_DATA_DIR/DATA.json"
    if ! gcloud storage cp "$dir/*" "$S0_DATA_DIR/" > "$d/download.log" 2>&1; then
      echo "download of $dir failed: $(tail -n 1 "$d/download.log" | cut -c1-200)" >&2; return 2
    fi
    if ! out=$(python3 -I "$S0_FILES/host/data_check.py" local "$d/marker.tmp" "$S0_DATA_DIR" 2>&1); then
      echo "shards from $dir fail the hash check: $out" >&2; return 2
    fi
  fi
  mv -f "$d/marker.tmp" "$S0_DATA_DIR/DATA.json"
}

# s0_require_done   0: every step S0_REQUIRE_DONE names (GROUP/RUN:STEP[:STEP...], e.g. stage0/s0-us-central1-v6e-64:sft:
#                   export:serve) has a recorded result line in that run's state prefix of this region's bucket (any key);
#                   also 0 when nothing is required. 1: one is missing (the reason on stdout). 2: a bucket error (stderr).
s0_require_done() {
  local req=${S0_REQUIRE_DONE:-} run steps s out
  [ -n "$req" ] || return 0
  [[ $req =~ ^[a-z0-9][a-z0-9-]*/[A-Za-z0-9._-]+(:[a-z][a-z0-9_]*)+$ ]] || { echo "bad S0_REQUIRE_DONE '$req'" >&2; return 2; }
  run=${req%%:*}; steps=${req#*:}
  if ! out=$(gcloud storage ls "$S0_EXP_PREFIX/$run/state/" 2>&1); then
    if grep -qE 'matched no objects|not found: 404' <<< "$out"; then out=''
    else echo "storage listing of $S0_EXP_PREFIX/$run/state/ failed: $(tail -n 1 <<< "$out" | cut -c1-200)" >&2; return 2; fi
  fi
  for s in ${steps//:/ }; do
    grep -qE "/$s-[0-9a-f]{12}\.line\$" <<< "$out" || { echo "$run has no recorded $s step (needed first: $req)"; return 1; }
  done
}

# s0_make_room NEED_GB [keep-snapshot]   a profile step's room on this worker's disk. Only downloads in the profile
#                runs' shared cache ($S0_ROOT/cache) are ever removed, never a file of another run (the gate's included)
#                and never one the calling step uses: when less than NEED_GB is free under $S0_ROOT, in this order, until
#                it is: earlier data builds (cache/build/*), an earlier eval's model copy (cache/serve-model), an earlier
#                export's scratch (cache/export-scratch), the parquet shards of other data builds (cache/data/*, never
#                this step's $S0_DATA_DIR), the files of runs a profile names as finished (S0_EVICT_RUNS, colon-separated:
#                their snapshot weights, served-model copies and data), and unless keep-snapshot the shared snapshot's
#                weights. A step calls it before it creates its own scratch. Everything removed is fetched again (and
#                checked) when needed. The gate (no profile group) gets the check only. Prints what it removed; returns 1
#                when NEED_GB is still not free.
_s0_free_gb() { df -BG --output=avail "$S0_ROOT" | tail -n 1 | tr -cd '0-9'; }
_s0_room_ok() { [ "$(_s0_free_gb)" -ge "$1" ]; }
s0_make_room() {
  local need=$1 keep=${2:-} p r cache=$S0_ROOT/cache evict=${S0_EVICT_RUNS:-}
  _s0_room_ok "$need" && return 0
  [ "$S0_CACHE" = "$cache" ] || return 1          # the gate's own caches are its business
  for p in "$cache"/build/* "$cache/serve-model" "$cache/export-scratch" "$cache"/data/*; do
    [ -e "$p" ] && [ "$p" != "$S0_DATA_DIR" ] || continue
    rm -rf "$p"; echo "removed $p"
    _s0_room_ok "$need" && return 0
  done
  for r in ${evict//:/ }; do
    [[ $r =~ ^[A-Za-z0-9._-]+$ && $r != "$S0_RUN" ]] || continue
    for p in "$S0_ROOT/runs/$r"/work/serve/model-* "$S0_ROOT/runs/$r"/work/cserve/model "$S0_ROOT/runs/$r"/work/data/*; do
      [ -e "$p" ] || continue
      rm -rf "$p"; echo "removed $p"
      _s0_room_ok "$need" && return 0
    done
    for p in "$S0_ROOT/runs/$r"/work/snapshot/*; do
      [ -d "$p" ] || continue
      ( flock 8; rm -f "$p"/*.safetensors "$p/.complete-full" ) 8> "$S0_ROOT/runs/$r/work/snapshot.lock"; echo "removed $p/*.safetensors"
      _s0_room_ok "$need" && return 0
    done
  done
  if [ "$keep" != keep-snapshot ] && ls "$S0_SNAPSHOT"/*.safetensors > /dev/null 2>&1; then
    ( flock 8; rm -f "$S0_SNAPSHOT"/*.safetensors "$S0_SNAPSHOT/.complete-full" ) 8> "$S0_CACHE/snapshot.lock"; echo "removed $S0_SNAPSHOT/*.safetensors"
  fi
  _s0_room_ok "$need"
}

# s0_kill_tree PID...   a step's own background helpers (children of the step) and everything under them: the whole
#                tree is listed by parent links first, then signalled, so a helper's `sleep` or `gcloud` is not orphaned
#                (the dispatcher's end of session would catch it later, but it should not outlive the helper)
s0_kill_tree() {
  local all=() queue=("$@") p
  while [ ${#queue[@]} -gt 0 ]; do
    p=${queue[0]}; queue=("${queue[@]:1}")
    [[ $p =~ ^[0-9]+$ ]] || continue
    all+=("$p")
    # shellcheck disable=SC2207
    queue+=($(pgrep -P "$p" 2> /dev/null))
  done
  [ ${#all[@]} -eq 0 ] || kill "${all[@]}" 2> /dev/null || true
}

# s0_tpu_unlock   remove a stale libtpu lock file when no process holds this worker's chips (as rl_host.sh does)
s0_tpu_unlock() {
  local f
  f=$(ls /dev/vfio 2>/dev/null | grep -E '^[0-9]+$' | sed 's|^|/dev/vfio/|')
  # shellcheck disable=SC2086
  if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $f > /dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi
}
