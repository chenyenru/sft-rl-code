#!/usr/bin/env bash
# Step `cserve` (every worker; the chart eval profile's; staged as chart/cserve.sh): the checkpoint the `pexport` step
# exported, served WITH images by the RL runtime's engine (stage 0's serve step: vLLM 0ba2aa35 + tpu-inference
# 0.0.0.post2), ONE TP4 engine per worker on its own four chips (16 engines on a v6e-64), the questions split across
# the workers (chart/ceval_tasks.py): the full ChartQA test set (2,500 rows of type human_test / augmented_test, the
# parquet stage 0's serve step pins) and the 1,000 chart dev rows. Decoding as stage 0's: temperature 0.6, top-p 0.95,
# up to 16,384 new tokens, stop on <eos>, images pre-resized to 960x672.
#
#   inputs       pexport's EXPORT.json (this eval run's own prefix; S0_KEYS names its key): the served directory is its
#                snapshot-files/* + weights/*.safetensors + weights/model.safetensors.index.json, downloaded in-region to
#                each worker's disk; the ChartQA test parquet from Hugging Face (pinned, sha256 checked) on every worker
#   dev images   built once per region by worker 0 (chart/dev_images.py: the original Vero-600k images, sha256-checked,
#                create-once under $S0_EXP_PREFIX/chart-sft/dev-images/<key>/DEV.json), in the background while the engines
#                answer ChartQA; every worker downloads the one parquet when DEV.json appears
#   engines      chart/ceval_run.py (stage 0's checks: the native model class, MaxText's prompt ids on every request,
#                the image evidence); each worker uploads its generations create-once ($root/gen/<launch>/w<k>.jsonl)
#   scoring      worker 0, once every worker's file is there: merged (every question exactly once), ChartQA with Vero's
#                relaxed accuracy (host/serve_score.py, the vendored vero/ files), the dev set with chart/dev_score.py
#                (the Vero reward, in a process of its own, so its signal-based time limits run in a main thread); the
#                scores, the summaries and EVAL.json (create-once) under $root
# A later launch finds EVAL.json and does nothing; a launch cut short leaves its gen/<launch>/ files unused.
# Failures: protocol_stale (the staged files or settings are not eval/visual_protocol.json's), engine_oom, model_class, prompt_ids, image_not_consumed, probe_logprobs, dev_images_missing, dev_images,
# generations_missing, merge, score, disk, export_missing, chartqa_download (infra=1) / chartqa_missing, deps_download
# (infra=1) / deps_*, model_download (infra=1) / export_objects_missing, upload, record.
# Result (worker 0): S0_DONE step=cserve dev=<correct>/<rows> dev_acc= dev_se= dev_valid= dev_correct_valid= dev_trunc=
#   dev_reward= dev_tokens_mean= chartqa=<correct>/<total> chartqa_acc= chartqa_se= chartqa_human= chartqa_aug=
#   chartqa_valid= chartqa_trunc= chartqa_tokens_mean= label= train_run= update= step= lr= ckpt= ckpt_meta_sha= engines=
#   gen_s_max= visual_protocol=<sha256 of the staged protocol, 12 hex> dir= wall_s=
# Other workers: S0_DONE step=cserve role=engine worker= chartqa= dev= tokens= gen_s=
set -Euo pipefail
# shellcheck source=../host/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/../host/common.sh"
work=$S0_WORK/cserve
mkdir -p "$work"
t_start=$(date +%s)
MODEL_GB=${S0_SERVE_MODEL_GB:-58}             # disk one served model needs (52 GB of weights and room to spare)
DEV_WAIT_S=${S0_CSERVE_DEV_WAIT_S:-10800}      # an engine waits this long for the dev images after its ChartQA share
GATHER_S=${S0_CSERVE_GATHER_S:-14400}          # worker 0 waits this long for every worker's generations
MAX_SEQS=${S0_CSERVE_MAX_SEQS:-16}
HBM=${S0_CSERVE_HBM:-0.70}
POLL_S=${S0_CSERVE_POLL_S:-30}                # how often DEV.json and the workers' generations are looked for
OOM='RESOURCE_EXHAUSTED|[Oo]ut of memory|Ran out of memory|OutOfMemory|not enough HBM|No available memory for the cache blocks|larger than the available KV cache memory|total_hbm_used_gb[^ ]* exceeds total_hbm_limit_cap_gb'
tasks_py="$S0_FILES/chart/ceval_tasks.py"
dev_rows=$S0_FILES/rows/dev-rows.parquet

failure_kind() {   # host/serve.sh's: disk, missing, conflict, else transient
  if grep -aqiE 'No space left|Errno 28|disk quota' "$1"; then echo disk
  elif grep -aqE '\b404\b|EntryNotFound|RepositoryNotFound|RevisionNotFound|GatedRepo|\b40[13] (Client|Forbidden|Unauthorized)|matched no objects' "$1"; then echo missing
  elif grep -aqiE 'No solution found|unsatisfiable|ResolutionImpossible|conflict' "$1"; then echo conflict
  else echo transient; fi
}

[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[[ ${S0_STEP_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_step_key "S0_STEP_KEY must come from the driver"
[[ ${S0_ATTEMPT:-} =~ ^[A-Za-z0-9._-]{6,40}$ && $S0_ATTEMPT != manual ]] \
  || s0_fail no_attempt "S0_ATTEMPT (this launch's id, the same on every worker) must come from the driver"
export_key=$(tr '/' '\n' <<< "${S0_KEYS:-}" | sed -n 's/^pexport:\([0-9a-f]\{12\}\)$/\1/p')
[ -n "$export_key" ] || s0_fail no_keys "S0_KEYS (every step's key, from the driver) does not name the pexport step's"
[ "$S0_CHIPS_PER_HOST" -ge 4 ] || s0_fail chips "the engine is TP4; this worker has $S0_CHIPS_PER_HOST chips"
[[ $MAX_SEQS =~ ^[1-9][0-9]*$ && $HBM =~ ^0\.[0-9]+$ && $DEV_WAIT_S =~ ^[1-9][0-9]*$ && $POLL_S =~ ^[1-9][0-9]*$ ]] || s0_fail bad_profile "serve settings"
for f in chart/ceval_run.py chart/ceval_tasks.py chart/dev_images.py chart/dev_score.py chart/vero_chart_reward.py host/serve_run.py \
         host/serve_score.py host/serve_gemma4_compat.py vero/lmms_eval/tasks/chartqa/utils.py prompts/shared_format.py rows/dev-rows.parquet build_sft_parquet.py \
         protocol/visual_protocol.json; do
  [ -f "$S0_FILES/$f" ] || s0_fail staged_files "$f is not staged"
done
# the eval's visual protocol (eval/visual_protocol.json, staged by the driver), checked before anything is generated:
# every file it names for this step is the staged one (MANIFEST.sha256, which the dispatcher has checked), no other
# cserve-own or bundle file is staged, its cserve inputs digest (which adds host/setup.sh) recomputes, and the serve
# settings (defaults filled in on both sides), ChartQA pin and chip split are its own. Otherwise
# protocol_stale (not infra: the watcher marks the eval failed; the protocol is rebuilt and reviewed). Its sha256,
# computed here and never written into a file it names, goes into EVAL.json and the result line (visual_protocol=)
check=$(python3 -I "$tasks_py" protocol-check "$S0_FILES/protocol/visual_protocol.json" "$S0_FILES/MANIFEST.sha256" "$MAX_SEQS" "$HBM" \
          "$DEV_WAIT_S" "$S0_CHARTQA_REPO" "$S0_CHARTQA_REV" "$S0_CHARTQA_FILE" "$S0_CHARTQA_SHA" "${S0_SPLIT_ENV[@]}" 2>&1) \
  || s0_fail protocol_stale "$(tail -n 1 <<< "$check" | cut -c1-250)"
# (the sha256 of the very bytes the check read: the file is read once)
[[ $check =~ ^PROTOCOL_OK\ sha256=([0-9a-f]{64})$ ]] || s0_fail protocol_stale "the protocol check said: $(tail -n 1 <<< "$check" | cut -c1-200)"
protocol_sha=${BASH_REMATCH[1]}
root=$S0_RUN_PREFIX/cserve/$S0_STEP_KEY
gen=$root/gen/$S0_ATTEMPT
jget() { python3 -I -c 'import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]: v = v[k]
print(" ".join(v) if isinstance(v, list) else v)' "$@"; }

# ---- an earlier launch's finished eval ------------------------------------------------------------------------------------
s0_gs_get "$root/EVAL.json" "$work/EVAL.json" 2> "$work/need.err"; rc=$?
[ $rc -le 1 ] || s0_fail bucket "$(cat "$work/need.err")"
if [ $rc -eq 0 ]; then
  if s0_is_w0; then
    # shellcheck disable=SC2046
    s0_done $(jget "$work/EVAL.json" tokens) "dir=$(jget "$work/EVAL.json" dir)" result=stored
  fi
  s0_done role=engine "worker=$S0_WORKER" result=stored
fi

# ---- inputs -----------------------------------------------------------------------------------------------------------------
s0_phase phase=inputs
s0_gs_get "$S0_RUN_PREFIX/pexport/$export_key/EXPORT.json" "$work/EXPORT.json" 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail export_missing "no EXPORT.json under $S0_RUN_PREFIX/pexport/$export_key: run the pexport step"
[ $rc -eq 0 ] || s0_fail bucket "$(cat "$work/need.err")"
if s0_is_w0 && ! "$S0_PY" -I -c 'from math_verify import parse; assert parse("14")' > /dev/null 2>&1; then
  # the scorers need math_verify with its antlr4 runtime (host/serve.sh installs it the same way); nothing else is moved
  tv=$("$S0_PY" -I -c 'import importlib.metadata as m; print(m.version("transformers"))') || s0_fail deps "transformers version unreadable"
  s0_phase phase=install packages=math-verify keep="transformers==$tv"
  if ! UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu "$S0_UV" pip install --python "$S0_PY" \
       'math-verify[antlr4_9_3]==0.9.0' "transformers==$tv" > "$work/deps-install.log" 2>&1; then
    why="uv pip install math-verify: $(tail -n 1 "$work/deps-install.log" | cut -c1-200)"
    case $(failure_kind "$work/deps-install.log") in
      disk) s0_fail disk "$why";; conflict) s0_fail deps_conflict "$why";; missing) s0_fail deps_missing "$why";;
      *) s0_fail_infra deps_download "$why";;
    esac
  fi
  "$S0_PY" -I -c 'from math_verify import parse; assert parse("14")' > "$work/deps-check.log" 2>&1 \
    || s0_fail deps "math_verify does not work after its install: $(tail -n 1 "$work/deps-check.log" | cut -c1-200)"
fi
chartqa=$work/chartqa/$S0_CHARTQA_FILE
if [ ! -f "$chartqa" ] || [ "$(sha256sum "$chartqa" | cut -c1-64)" != "$S0_CHARTQA_SHA" ]; then
  s0_phase phase=chartqa_download revision="${S0_CHARTQA_REV:0:8}"
  if ! HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 HF_HOME=$S0_WORK/hf-cache "$S0_PY" -I -c '
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset", revision=sys.argv[3], local_dir=sys.argv[4], token=False)
' "$S0_CHARTQA_REPO" "$S0_CHARTQA_FILE" "$S0_CHARTQA_REV" "$work/chartqa" > "$work/chartqa.log" 2>&1; then
    why="$S0_CHARTQA_REPO@${S0_CHARTQA_REV:0:8}: $(tail -n 1 "$work/chartqa.log" | cut -c1-200)"
    case $(failure_kind "$work/chartqa.log") in
      disk) s0_fail disk "$why";; missing) s0_fail chartqa_missing "$why";; *) s0_fail_infra chartqa_download "$why";;
    esac
  fi
  [ "$(sha256sum "$chartqa" | cut -c1-64)" = "$S0_CHARTQA_SHA" ] || s0_fail chartqa_sha256 "the downloaded ChartQA test parquet is not the pinned file"
fi
"$S0_PY" -I "$tasks_py" tasks "$chartqa" "$dev_rows" "$S0_HOSTS" "$S0_WORKER" "$work/tasks.jsonl" > "$work/tasks.out" 2>&1 \
  || s0_fail tasks "$(tail -n 1 "$work/tasks.out" | cut -c1-250)"
s0_phase phase=tasks "$(cat "$work/tasks.out")"

# ---- the dev images: once per region (worker 0 builds when missing), fetched by every worker in the background ------------
dkey=$( { sha256sum < "$dev_rows"; sha256sum < "$S0_FILES/chart/dev_images.py"; sha256sum < "$S0_FILES/build_sft_parquet.py"; } | sha256sum | cut -c1-12)
droot=$S0_EXP_PREFIX/chart-sft/dev-images/$dkey
dev_dir=$work/dev-$dkey
rm -f "$work/dev.ready" "$work/dev.failed"
mkdir -p "$dev_dir"
dev_fetch() {   # a child of this step: wait for DEV.json, download the parquet, check it, then dev.ready (or dev.failed)
  local waited=0 dir sha
  until s0_gs_get "$droot/DEV.json" "$dev_dir/DEV.json" 2> "$dev_dir/need.err"; do
    [ $? -eq 1 ] || { cat "$dev_dir/need.err" > "$work/dev.failed"; return; }
    [ -e "$work/dev.failed" ] && return
    [ "$waited" -lt "$DEV_WAIT_S" ] || { echo "no DEV.json after ${waited}s" > "$work/dev.failed"; return; }
    sleep "$POLL_S"; waited=$((waited + POLL_S))
  done
  dir=$(jget "$dev_dir/DEV.json" dir) && sha=$(jget "$dev_dir/DEV.json" report parquet_sha256) \
    || { echo "unreadable DEV.json" > "$work/dev.failed"; return; }
  [[ $dir == "$droot/"* ]] || { echo "DEV.json names $dir, not a prefix of $droot" > "$work/dev.failed"; return; }
  if [ ! -f "$dev_dir/dev-images.parquet" ] || [ "$(sha256sum "$dev_dir/dev-images.parquet" | cut -c1-64)" != "$sha" ]; then
    gcloud storage cp "$dir/dev-images.parquet" "$dev_dir/dev-images.parquet" > /dev/null 2> "$dev_dir/cp.err" \
      || { echo "download: $(tail -n 1 "$dev_dir/cp.err" | cut -c1-200)" > "$work/dev.failed"; return; }
  fi
  [ "$(sha256sum "$dev_dir/dev-images.parquet" | cut -c1-64)" = "$sha" ] || { echo "the dev images are not the parquet DEV.json lists" > "$work/dev.failed"; return; }
  touch "$work/dev.ready"
}
dev_build() {   # worker 0, only when no DEV.json exists: build, upload create-once, then DEV.json create-once
  local a out rc
  a=$(s0_attempt); out=$work/dev-build-$a
  if ! HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 HF_HOME=$S0_WORK/hf-cache "$S0_PY" -I "$S0_FILES/chart/dev_images.py" "$dev_rows" \
       "$S0_FILES/build_sft_parquet.py" "$out" > "$work/dev-build.log" 2>&1; then
    echo "dev_images.py: $(tail -n 1 "$work/dev-build.log" | cut -c1-200)" > "$work/dev.failed"; return
  fi
  gcloud storage cp --if-generation-match=0 "$out/dev-images.parquet" "$out/report.json" "$droot/$a/" > /dev/null 2> "$work/dev-up.err" \
    || { echo "upload: $(tail -n 1 "$work/dev-up.err" | cut -c1-200)" > "$work/dev.failed"; return; }
  python3 -I - "$droot/$a" "$out/report.json" "$S0_HOSTNAME" > "$work/DEV.new" << 'PY' || { echo "DEV.json could not be made" > "$work/dev.failed"; return; }
import json, sys, time
print(json.dumps(dict(dir=sys.argv[1], report=json.load(open(sys.argv[2])), host=sys.argv[3],
                      at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=1, sort_keys=True))
PY
  s0_gs_put_once "$work/DEV.new" "$droot/DEV.json" 2> "$work/dev-marker.err"; rc=$?   # 1: another eval's came first
  [ $rc -le 1 ] || echo "DEV.json: $(cat "$work/dev-marker.err")" > "$work/dev.failed"
}
bg=()
if s0_is_w0; then
  s0_gs_exists "$droot/DEV.json" 2> "$work/need.err"; rc=$?
  [ $rc -le 1 ] || s0_fail bucket "$(cat "$work/need.err")"
  if [ $rc -eq 1 ]; then s0_phase phase=dev_build key="$dkey"; dev_build & bg+=($!); fi
fi
dev_fetch & bg+=($!)
trap 's0_kill_tree "${bg[@]}"' EXIT

# ---- the model, then this worker's engine ---------------------------------------------------------------------------------
weights=$(jget "$work/EXPORT.json" models trained weights) && files=$(jget "$work/EXPORT.json" models trained files) \
  || s0_fail export_record "EXPORT.json does not name the trained model"
[[ $weights == "$S0_RUN_PREFIX/pexport/$export_key/"* && $files == "$S0_RUN_PREFIX/pexport/$export_key/"* ]] \
  || s0_fail export_record "the trained model's paths are not under this run's pexport prefix"
dir=$S0_CACHE/serve-model      # the profile cache: an earlier eval's copy on this VM (lost with its slice) is replaced
rm -rf "$dir" "$work/out"
# room for the model: earlier downloads in the profile cache (the snapshot weights pexport left on worker 0, another
# data build) are removed first when the disk is short; they are fetched again when needed. No other run's files
s0_make_room "$MODEL_GB" > "$work/room.log" 2>&1 || true
free=$(df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9')
[ "${free:-0}" -ge "$MODEL_GB" ] || s0_fail disk "${free:-?} GB free under $S0_WORK, the model needs $MODEL_GB ($(tail -n 1 "$work/room.log"))"
s0_phase phase=download free_gb="$free"
mkdir -p "$dir" "$work/out"
if ! gcloud storage cp "$weights/*.safetensors" "$weights/model.safetensors.index.json" "$files/*" "$dir/" > "$work/download.log" 2>&1; then
  why=$(tail -n 1 "$work/download.log" | cut -c1-200)
  case $(failure_kind "$work/download.log") in
    disk) s0_fail disk "$why";; missing) s0_fail export_objects_missing "$why";; *) s0_fail_infra model_download "$why";;
  esac
fi
s0_phase phase=engine max_num_seqs="$MAX_SEQS"
s0_tpu_unlock
env "${S0_SPLIT_ENV[@]}" JAX_PLATFORMS=tpu,cpu VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_XLA_CACHE_PATH="$work/xla-cache" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "$S0_PY" -u "$S0_FILES/chart/ceval_run.py" --tasks "$work/tasks.jsonl" --chartqa "$chartqa" --chartqa-sha256 "$S0_CHARTQA_SHA" \
  --dev-images "$dev_dir/dev-images.parquet" --dev-ready "$work/dev.ready" --dev-failed "$work/dev.failed" --dev-wait-s "$DEV_WAIT_S" \
  --model-dir "$dir" --prompts "$S0_PROMPTS" --out "$work/out" --max-num-seqs "$MAX_SEQS" --hbm "$HBM" > "$work/engine.log" 2>&1
erc=$?
if [ $erc -ne 0 ]; then
  line=$(grep -a '^SERVE_FAIL ' "$work/engine.log" | tail -n 1); line=${line#SERVE_FAIL }
  if grep -aqE "$OOM" "$work/engine.log"; then
    s0_fail engine_oom "worker $S0_WORKER on $S0_ACC (its 4 chips): $(grep -aE "$OOM" "$work/engine.log" | tail -n 1 | cut -c1-200)"
  fi
  case $erc in
    3) s0_fail prompt_ids "${line#* }";; 4) s0_fail model_class "${line#* }";; 5) s0_fail probe_logprobs "${line#* }";;
    6) s0_fail image_not_consumed "${line#* }";; 7) s0_fail dev_images_missing "${line#* }";;
    *) s0_fail engine "rc $erc: $(grep -aE 'Error|error|Traceback|Killed' "$work/engine.log" | tail -n 1 | cut -c1-200)";;
  esac
fi
rm -rf "$dir"
summary=$(grep -a '^SERVE ' "$work/engine.log" | tail -n 1 | cut -d' ' -f2- | LC_ALL=C tr -cd '\40-\176' | cut -c1-200)
gcloud storage cp --if-generation-match=0 "$work/out/generations.jsonl" "$gen/w$S0_WORKER.jsonl" > /dev/null 2> "$work/cp.err" \
  || s0_fail upload "generations: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
gcloud storage cp --if-generation-match=0 "$work/out/meta.json" "$gen/meta-w$S0_WORKER.json" > /dev/null 2> "$work/cp.err" \
  || s0_fail upload "meta: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
if ! s0_is_w0; then
  # shellcheck disable=SC2086
  s0_done role=engine "worker=$S0_WORKER" $summary
fi

# ---- worker 0: every worker's generations, merged and scored ----------------------------------------------------------------
s0_phase phase=gather workers="$S0_HOSTS" limit_s="$GATHER_S"
waited=0
while :; do   # every worker's generations AND its engine record (its timing goes into the result)
  listing=$(gcloud storage ls "$gen/" 2> /dev/null || true)
  n=$(grep -cE '/w[0-9]+\.jsonl$' <<< "$listing" || true); m=$(grep -cE '/meta-w[0-9]+\.json$' <<< "$listing" || true)
  [ "${n:-0}" -lt "$S0_HOSTS" ] || [ "${m:-0}" -lt "$S0_HOSTS" ] || break
  [ "$waited" -lt "$GATHER_S" ] || s0_fail generations_missing "$n generations and $m engine records of $S0_HOSTS workers under $gen after ${waited}s"
  sleep "$POLL_S"; waited=$((waited + POLL_S))
done
rm -rf "$work/gen" "$work/scored"; mkdir -p "$work/gen" "$work/scored"
gcloud storage cp "$gen/*" "$work/gen/" > /dev/null 2> "$work/cp.err" || s0_fail bucket "generations: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
"$S0_PY" -I "$tasks_py" merge "$chartqa" "$dev_rows" "$S0_HOSTS" "$work/gen" "$work/scored" > "$work/merge.out" 2>&1 \
  || s0_fail merge "$(tail -n 1 "$work/merge.out" | cut -c1-250)"
gen_s=$(python3 -I -c 'import json, sys
fs = sys.argv[2:]
assert len(fs) == int(sys.argv[1]), f"{len(fs)} engine records"
print(max(json.load(open(f))["generate_seconds"] for f in fs))' "$S0_HOSTS" "$work"/gen/meta-w*.json) || s0_fail merge "the engine records: $gen_s"
s0_phase phase=score "$(cat "$work/merge.out")"
"$S0_PY" -I "$tasks_py" score-chartqa "$work/scored/chartqa.jsonl" "$S0_FILES/vero" "$S0_PROMPTS" "$gen_s" "$work/scored/chartqa" \
  > "$work/score-chartqa.out" 2> "$work/score-chartqa.err" || s0_fail score "chartqa: $(tail -n 1 "$work/score-chartqa.err" | cut -c1-200)"
"$S0_PY" -I "$S0_FILES/chart/dev_score.py" "$dev_rows" "$work/scored/dev-completions.jsonl" "$work/scored/dev.scored.jsonl" \
  --prompts "$S0_PROMPTS" --summary "$work/scored/dev.summary.json" > "$work/score-dev.out" 2> "$work/score-dev.err" \
  || s0_fail score "dev: $(tail -n 1 "$work/score-dev.err" | cut -c1-200)"
tokens=$("$S0_PY" -I "$tasks_py" tokens "$work/scored/chartqa.summary.json" "$work/scored/dev.summary.json") || s0_fail score "tokens: $tokens"
read -r -a toks <<< "$tokens"
toks+=("label=${S0_EVAL_LABEL:-}" "train_run=${S0_EVAL_TRAIN_RUN:-}" "update=${S0_EVAL_UPDATE:-}" "step=${S0_EVAL_STEP:-}"
       "lr=${S0_EVAL_LR:-}" "ckpt=$(jget "$work/EXPORT.json" checkpoint)" "ckpt_meta_sha=$(jget "$work/EXPORT.json" checkpoint_metadata_sha256)"
       "engines=$S0_HOSTS" "gen_s_max=${gen_s%.*}" "visual_protocol=${protocol_sha:0:12}")
attempt=$(s0_attempt)
gcloud storage cp --if-generation-match=0 "$work/scored/"* "$root/$attempt/" > /dev/null 2> "$work/cp.err" \
  || s0_fail upload "scores: $(tail -n 1 "$work/cp.err" | cut -c1-200)"
python3 -I - "$root/$attempt" "$gen" "$work/EXPORT.json" "$S0_HOSTNAME" "$work/EVAL.new" "$protocol_sha" "${toks[@]}" << 'PY' \
  || s0_fail record "EVAL.json could not be made"
import json, sys, time
d, gen, export, host, out, protocol = sys.argv[1:7]
e = json.load(open(export))
json.dump(dict(dir=d, generations=gen, checkpoint=e['checkpoint'], checkpoint_metadata_sha256=e['checkpoint_metadata_sha256'],
               export=e['dir'], visual_protocol_sha256=protocol, tokens=sys.argv[7:], host=host,
               at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
          open(out, 'w'), indent=1, sort_keys=True)
PY
s0_gs_put_once "$work/EVAL.new" "$root/EVAL.json" 2> "$work/marker.err"; prc=$?
[ $prc -le 1 ] || s0_fail record "$(cat "$work/marker.err")"
if [ $prc -eq 1 ]; then
  s0_gs_get "$root/EVAL.json" "$work/EVAL.json" 2> "$work/need.err" || s0_fail bucket "$(cat "$work/need.err")"
  # shellcheck disable=SC2046
  s0_done $(jget "$work/EVAL.json" tokens) "dir=$(jget "$work/EVAL.json" dir)" result=stored "unused_attempt=$attempt"
fi
s0_done "${toks[@]}" "dir=$root/$attempt" "wall_s=$(( $(date +%s) - t_start ))"
