#!/usr/bin/env bash
# Step `serve` (worker 0 only): the exported base and the exported trained checkpoint served WITH images by the RL
# runtime's engine (vLLM 0ba2aa35 + tpu-inference 0.0.0.post2, installed by the driver's runtime setup), one TP4 engine
# on this worker's four chips, one model after the other, on 64 ChartQA test questions.
#
#   model      the `export` step's EXPORT.json names both: a served directory is its snapshot-files/* (the snapshot's own
#              config, processor and tokenizer files) + weights/*.safetensors + weights/model.safetensors.index.json,
#              downloaded in-region to this worker's disk (one model at a time; the local snapshot's weights are
#              removed first if the disk is short: they are a cache and this is the last step)
#   engine     host/serve_run.py: tpu-inference's native JAX Gemma4ForConditionalGeneration (the registry's class AND
#              the class of the model the engine's runner holds; a runner that cannot be inspected fails), images
#              pre-resized to 960x672 BICUBIC (exactly 280 image tokens, MaxText's pixels), the shared prompt format
#              with an image part sent as token ids, the engine's prompt token ids asserted equal to MaxText's
#              expansion, temperature 0.6, top-p 0.95, up to 16,384 new tokens, stop on <eos>
#   image use  matching prompt ids do not show the model used the image, so three questions are decoded greedily with
#              top-20 log-probabilities with their image, with it again, and with another image under the same prompt
#              ids: the other image must change the output distribution (image-evidence.json), else image_not_consumed
#   probe      a greedy 64-token top-20 log-probability probe on one image prompt, kept in the bucket for a later
#              comparison with MaxText (not made here); an engine that returns no log-probabilities fails
#   questions  lmms-lab-encoder/ChartQA @ 9e63b7df, data/test-00000-of-00001.parquet (sha256 pinned below), public,
#              read-only: 32 rows of type human_test + 32 of type augmented_test, chosen by sha256 of the row index
#   scoring    Vero's ChartQA rule (vero/, vendored) for accuracy; shared_format.parse for the format, credited only
#              when the generation ended on the end token
# Each model's finished result is kept in the bucket ($S0_RUN_PREFIX/serve/<step key>/<model>.json, create-once), so a
# later attempt serves only what is missing.
# Failures: an engine that does not fit the worker's chips (tpu-inference's own table lists this model with images as
# "not enough HBM" on v6e) is reason=engine_oom. infra=1 (the driver reruns the step in place) is used only for a
# download that did not arrive for a passing reason: deps_download, chartqa_download, model_download. What a rerun
# cannot fix is a plain failure: disk (no space), deps_conflict, deps_missing / chartqa_missing /
# export_objects_missing (a 404 or a refusal), model_class, prompt_ids, image_not_consumed, probe_logprobs.
# Result: S0_DONE step=serve engine= questions= and for <m> in base, trained: <m>_acc=<correct>/<total> <m>_human=
#   <m>_aug= <m>_trunc= <m>_valid= <m>_tokens_mean= <m>_tok_s= <m>_prompt_ids= <m>_image_gap= <m>_load_s=;
#   probe=<gs path> wall_s=
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/serve
mkdir -p "$work"
t_start=$(date +%s)
CHARTQA_REPO=lmms-lab-encoder/ChartQA
CHARTQA_REV=9e63b7df1592a1c2158e735cc1725454aef0d6d9
CHARTQA_FILE=data/test-00000-of-00001.parquet
CHARTQA_SHA=165263505f2998aba65d819b44be832edecd92d676fee2c030645f784cd55d06
MODEL_GB=${S0_SERVE_MODEL_GB:-58}        # disk one served model needs (52 GB of weights and room to spare)
OOM='RESOURCE_EXHAUSTED|[Oo]ut of memory|Ran out of memory|OutOfMemory|not enough HBM|No available memory for the cache blocks|larger than the available KV cache memory|total_hbm_used_gb[^ ]* exceeds total_hbm_limit_cap_gb'

# What a failed download or install was, from its log: disk (no space), missing (the thing does not exist or is not
# allowed: a 404 will be a 404 again), conflict (the resolver cannot satisfy the packages), else transient. Only a
# transient failure is infra=1 (the driver reruns the step in place); the others are plain failures.
failure_kind() {
  if grep -aqiE 'No space left|Errno 28|disk quota' "$1"; then echo disk
  elif grep -aqE '\b404\b|EntryNotFound|RepositoryNotFound|RevisionNotFound|GatedRepo|\b40[13] (Client|Forbidden|Unauthorized)|matched no objects' "$1"; then echo missing
  elif grep -aqiE 'No solution found|unsatisfiable|ResolutionImpossible|conflict' "$1"; then echo conflict
  else echo transient; fi
}

s0_is_w0 || s0_fail not_worker0 "serving runs on worker 0 only, this is worker $S0_WORKER"
[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[ -x "$S0_UV" ] || s0_fail no_uv "$S0_UV is missing"
[[ ${S0_STEP_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_step_key "S0_STEP_KEY names this step's bucket prefix and must come from the driver"
export_key=$(tr '/' '\n' <<< "${S0_KEYS:-}" | sed -n 's/^export:\([0-9a-f]\{12\}\)$/\1/p')
[ -n "$export_key" ] || s0_fail no_keys "S0_KEYS (every step's key, from the driver) does not name the export step's"
[ "$S0_CHIPS_PER_HOST" -ge 4 ] || s0_fail chips "the engine is TP4; this worker has $S0_CHIPS_PER_HOST chips"
for f in host/serve_run.py host/serve_score.py host/serve_gemma4_compat.py vero/lmms_eval/tasks/chartqa/utils.py vero/lmms_eval/tasks/_task_utils/answer_extraction.py \
         prompts/shared_format.py; do
  [ -f "$S0_FILES/$f" ] || s0_fail staged_files "$f is not staged"
done
root=$S0_RUN_PREFIX/serve/$S0_STEP_KEY
jget() { python3 -I -c 'import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]: v = v[k]
print(" ".join(v) if isinstance(v, list) else v)' "$@"; }

# ---- inputs -----------------------------------------------------------------------------------------------------------------
s0_phase phase=inputs
s0_gs_get "$S0_RUN_PREFIX/export/$export_key/EXPORT.json" "$work/EXPORT.json" 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail export_missing "no EXPORT.json under $S0_RUN_PREFIX/export/$export_key: run the export step"
[ $rc -eq 0 ] || s0_fail bucket "$(cat "$work/need.err")"

# Vero's rule needs math_verify with its antlr4 runtime (as the RL launchers install it); nothing else is moved
if ! "$S0_PY" -I -c 'from math_verify import parse; assert parse("14")' > /dev/null 2>&1; then
  tv=$("$S0_PY" -I -c 'import importlib.metadata as m; print(m.version("transformers"))') || s0_fail deps "transformers version unreadable"
  s0_phase phase=install packages=math-verify keep="transformers==$tv"
  if ! UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu "$S0_UV" pip install --python "$S0_PY" \
       'math-verify[antlr4_9_3]==0.9.0' "transformers==$tv" > "$work/deps-install.log" 2>&1; then
    why="uv pip install math-verify: $(tail -n 1 "$work/deps-install.log" | cut -c1-200)"
    case $(failure_kind "$work/deps-install.log") in
      disk) s0_fail disk "$why";;
      conflict) s0_fail deps_conflict "$why";;
      missing) s0_fail deps_missing "$why";;
      *) s0_fail_infra deps_download "$why";;
    esac
  fi
  "$S0_PY" -I -c 'from math_verify import parse; assert parse("14")' > "$work/deps-check.log" 2>&1 \
    || s0_fail deps "math_verify does not work after its install: $(tail -n 1 "$work/deps-check.log" | cut -c1-200)"
fi

chartqa=$work/chartqa/$CHARTQA_FILE
if [ ! -f "$chartqa" ] || [ "$(sha256sum "$chartqa" | cut -c1-64)" != "$CHARTQA_SHA" ]; then
  s0_phase phase=chartqa_download revision="${CHARTQA_REV:0:8}"
  if ! HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 HF_HOME=$S0_WORK/hf-cache "$S0_PY" -I -c '
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset", revision=sys.argv[3], local_dir=sys.argv[4], token=False)
' "$CHARTQA_REPO" "$CHARTQA_FILE" "$CHARTQA_REV" "$work/chartqa" > "$work/chartqa.log" 2>&1; then
    why="$CHARTQA_REPO@${CHARTQA_REV:0:8} $CHARTQA_FILE: $(tail -n 1 "$work/chartqa.log" | cut -c1-200)"
    case $(failure_kind "$work/chartqa.log") in
      disk) s0_fail disk "$why";;
      missing) s0_fail chartqa_missing "$why";;       # a permanent answer: the file, revision or repository is not there
      *) s0_fail_infra chartqa_download "$why";;
    esac
  fi
  [ "$(sha256sum "$chartqa" | cut -c1-64)" = "$CHARTQA_SHA" ] || s0_fail chartqa_sha256 "the downloaded ChartQA test parquet is not the pinned file"
fi

# ---- one model: served, scored, recorded. Sets tok_<model> (its result tokens); on failure fail_reason / fail_why -------------
attempt=$(s0_attempt)
serve_model() {
  local m=$1 dir=$work/model-$1 out=$work/out-$1 weights files free erc line
  fail_infra=''
  rm -rf "$dir" "$out"                            # this step's own scratch, also what an earlier attempt on this VM left
  s0_gs_get "$root/$m.json" "$work/$m.json" 2> "$work/need.err"; rc=$?
  [ $rc -le 1 ] || { fail_reason=bucket; fail_why=$(cat "$work/need.err"); return 1; }
  [ $rc -ne 0 ] || return 0                      # an earlier attempt served this model
  weights=$(jget "$work/EXPORT.json" models "$m" weights) && files=$(jget "$work/EXPORT.json" models "$m" files) \
    || { fail_reason=export_record; fail_why="EXPORT.json does not name the $m model"; return 1; }
  [[ $weights == "$S0_RUN_PREFIX/export/$export_key/"* && $files == "$S0_RUN_PREFIX/export/$export_key/"* ]] \
    || { fail_reason=export_record; fail_why="the $m model's paths are not under this run's export prefix"; return 1; }
  free=$(df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9')
  if [ "${free:-0}" -lt "$MODEL_GB" ] && ls "$S0_SNAPSHOT"/*.safetensors > /dev/null 2>&1; then
    ( flock 8; rm -f "$S0_SNAPSHOT"/*.safetensors "$S0_SNAPSHOT/.complete-full" ) 8> "$S0_WORK/snapshot.lock"
    s0_phase phase=freed_local_snapshot_weights free_gb_before="$free"
    free=$(df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9')
  fi
  [ "${free:-0}" -ge "$MODEL_GB" ] || { fail_reason=disk; fail_why="${free:-?} GB free under $S0_WORK, one model needs $MODEL_GB"; return 1; }
  s0_phase phase=download model="$m" free_gb="$free"
  mkdir -p "$dir" "$out"
  if ! gcloud storage cp "$weights/*.safetensors" "$weights/model.safetensors.index.json" "$files/*" "$dir/" > "$work/download-$m.log" 2>&1; then
    fail_why="$m: $(tail -n 1 "$work/download-$m.log" | cut -c1-200)"
    case $(failure_kind "$work/download-$m.log") in
      disk) fail_reason=disk;;
      missing) fail_reason=export_objects_missing;;
      *) fail_reason=model_download; fail_infra=1;;   # an in-region read that did not arrive: a rerun can fix it
    esac
    return 1
  fi
  s0_phase phase=engine model="$m"
  s0_tpu_unlock
  env "${S0_SPLIT_ENV[@]}" JAX_PLATFORMS=tpu,cpu VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_XLA_CACHE_PATH="$work/xla-cache" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    "$S0_PY" -u "$S0_FILES/host/serve_run.py" --name "$m" --model-dir "$dir" --chartqa "$chartqa" --chartqa-sha256 "$CHARTQA_SHA" \
    --prompts "$S0_PROMPTS" --out "$out" --hbm 0.70 > "$work/engine-$m.log" 2>&1
  erc=$?
  if [ $erc -ne 0 ]; then
    line=$(grep -a '^SERVE_FAIL ' "$work/engine-$m.log" | tail -n 1)
    if grep -aqE "$OOM" "$work/engine-$m.log"; then
      fail_reason=engine_oom
      fail_why="$m on $S0_ACC (4 chips of this worker): $(grep -aE "$OOM" "$work/engine-$m.log" | tail -n 1 | cut -c1-200)"
    elif [ $erc -eq 3 ]; then fail_reason=prompt_ids; fail_why="$m: ${line#SERVE_FAIL prompt_ids }"
    elif [ $erc -eq 4 ]; then fail_reason=model_class; fail_why="$m: ${line#SERVE_FAIL model_class }"
    elif [ $erc -eq 5 ]; then fail_reason=probe_logprobs; fail_why="$m: ${line#SERVE_FAIL probe_logprobs }"
    elif [ $erc -eq 6 ]; then fail_reason=image_not_consumed; fail_why="$m: ${line#SERVE_FAIL image_not_consumed }"
    else fail_reason=engine; fail_why="$m rc $erc: $(grep -aE 'Error|error|Traceback|Killed' "$work/engine-$m.log" | tail -n 1 | cut -c1-200)"; fi
    return 1
  fi
  # shellcheck disable=SC2046
  s0_phase phase=score $(grep -a '^SERVE ' "$work/engine-$m.log" | tail -n 1 | cut -d' ' -f2- | LC_ALL=C tr -cd '\40-\176' | cut -c1-200)
  "$S0_PY" -I "$S0_FILES/host/serve_score.py" score "$out/generations.jsonl" "$out/meta.json" "$S0_FILES/vero" "$S0_PROMPTS" "$out/$m" \
    > "$work/score-$m.out" 2> "$work/score-$m.err" \
    || { fail_reason=score; fail_why="$m: $(tail -n 1 "$work/score-$m.err" | cut -c1-200)"; return 1; }
  gcloud storage cp --if-generation-match=0 "$out/$m.scored.jsonl" "$out/$m.summary.json" "$out/meta.json" "$out/probe.json" \
    "$out/image-evidence.json" "$root/$attempt/$m/" > /dev/null 2> "$work/cp.err" \
    || { fail_reason=upload; fail_why="$m: $(tail -n 1 "$work/cp.err" | cut -c1-200)"; return 1; }
  python3 -I - "$m" "$root/$attempt/$m" "$out/meta.json" "$work/$m.new.json" $(cat "$work/score-$m.out") << 'PY' || { fail_reason=record; fail_why="$m: its record could not be written"; return 1; }
import json, sys
m, url, meta, out = sys.argv[1:5]
meta = json.load(open(meta))
assert meta['loaded_class'], 'the engine run recorded no loaded model class'
assert meta['image_evidence'] and all(e['consumed'] for e in meta['image_evidence']), 'no evidence that the engine used the images'
gap = meta['image_gap_min']                     # a number, or the text "inf" (another image changed the first token outright)
tokens = [f'{m}_{t}' for t in sys.argv[5:]] + [f"{m}_prompt_ids={meta['prompt_ids_match']}/{meta['questions']}",
                                              f"{m}_image_gap={gap if isinstance(gap, str) else format(gap, '.3g')}",
                                              f"{m}_load_s={meta['load_seconds']:.0f}"]
json.dump(dict(model=m, dir=url, probe=f'{url}/probe.json', tokens=tokens, engine=meta['loaded_class'],
               questions=meta['questions']), open(out, 'w'), indent=1)
PY
  s0_gs_put_once "$work/$m.new.json" "$root/$m.json" 2> "$work/marker.err"; rc=$?
  [ $rc -le 1 ] || { fail_reason=record; fail_why="$m: $(cat "$work/marker.err")"; return 1; }
  s0_gs_get "$root/$m.json" "$work/$m.json" 2> "$work/need.err" || { fail_reason=bucket; fail_why=$(cat "$work/need.err"); return 1; }
  rm -rf "$dir"                                   # the next model needs the disk
}

fail_reason=''; fail_why=''; fail_infra=''
for model in base trained; do
  if ! serve_model "$model"; then
    [ -z "$fail_infra" ] || s0_fail_infra "$fail_reason" "$fail_why"
    s0_fail "$fail_reason" "$fail_why"
  fi
done
engine=$(jget "$work/trained.json" engine | sed 's/.*\.//')
# shellcheck disable=SC2046
s0_done "engine=$engine" "questions=$(jget "$work/trained.json" questions)" $(jget "$work/base.json" tokens) \
  $(jget "$work/trained.json" tokens) "probe=$(jget "$work/trained.json" probe)" "acc=$S0_ACC" "wall_s=$(( $(date +%s) - t_start ))"
