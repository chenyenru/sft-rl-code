#!/usr/bin/env bash
# Stage 0 rollout census (controller/census.py): one vLLM engine on chip CHIP of this host for run RUN; staged to the host clone.
# controller/gap_check/engine.sh with one change: each chunk is graded and uploaded as soon as generate.py has written it (a
# grader loop beside the running engine), not after the engine has generated every assigned chunk, so a slice lost to spot
# preemption keeps the chunks it finished (the census runs ~25-50 min of generation per chunk-set per chip).
#   $1  the clone's census directory: $1/$RUN holds the run's protocol.json, benchmarks.jsonl and generate.py (staged by the
#       controller; their SHA-256 is checked here before anything else), $1/it_snapshot.py the IT snapshot fetcher
#   $2  this attempt's directory (controller/eval_60k.py: <work>/run-<attempt>.data); a "$2.cancelled" marker stops a late start
# Env (census.py engine_env): REPO RUNTIME HOST_BASE RUN LABEL CKPT WORKER CHIP HOSTS OUT_PREFIX EVAL_KEY MODEL_REVISION
#   PROTOCOL_KEY PROTOCOL_SHA BENCHMARKS_SHA GENERATE_SHA CHUNKS. HOSTS counts the slice's engines (4 per host): engine WORKER takes
#   chunks c with c % HOSTS == WORKER.
# Steps: list the done chunks (fail closed) -> setup (eval/host_setup.sh at the pin: eval venv + base snapshot, once per host)
#   -> model: an SFT protocol converts CKPT once per attempt (eval/convert.py, the pinned conversion, shared by the host's engines);
#      an IT protocol (key "it") serves the Hugging Face snapshot it.repo @ it.revision, fetched once per host (it_snapshot.py)
#   -> generate (the run's generate.py, vLLM on this chip, all todo chunks in order, in the background) while grade (eval/grade.py,
#      pinned: Math-Verify) uploads each chunk once its raw file exists; a chunk is done when <out>/chunk-NN.json exists. Raw and
#      graded chunks are cached per host by run and protocol for a retry.
set -Eeuo pipefail
umask 022
gap=${1:?}
attempt_dir=${2:?}
run_dir=$gap/${RUN:?}
here=${REPO:?}/experiments/gemma4-e4b/openr1-sftrl/eval
shared=${HOST_BASE:?}
test ! -e "$attempt_dir.cancelled" || exit 1
for spec in "protocol.json:${PROTOCOL_SHA:?}" "benchmarks.jsonl:${BENCHMARKS_SHA:?}" "generate.py:${GENERATE_SHA:?}"; do
  file=${spec%%:*}
  want=${spec#*:}
  if ! actual=$(sha256sum "$run_dir/$file") || [[ ${actual%% *} != "$want" ]]; then
    echo "EVAL_FAILED data: $run_dir/$file does not match its SHA-256"; exit 3
  fi
done
proto=$run_dir/protocol.json
kind=$(python3 -c 'import json, sys; print("it" if "it" in json.load(open(sys.argv[1])) else "sft")' "$proto")

mkdir -p "$attempt_dir"
listing_err=$attempt_dir/ls-$WORKER.err
# a failed listing is not an empty one: regenerating would overwrite a chunk another attempt already finished
if ! done_chunks=$(gcloud storage ls "$OUT_PREFIX/chunk-*.json" 2>"$listing_err"); then
  [[ -z $done_chunks ]] && grep -qi "matched no objects" "$listing_err" ||
    { echo "EVAL_FAILED listing: $(tail -c 300 "$listing_err" | tr '\n' ' ')"; exit 3; }
fi
todo=()
for ((c = WORKER; c < CHUNKS; c += HOSTS)); do
  grep -Fxq "$OUT_PREFIX/chunk-$(printf %02d "$c").json" <<<"$done_chunks" || todo+=("$c")
done
echo "EVAL_TODO generate=${todo[*]:-none}"
if (( ${#todo[@]} == 0 )); then echo EVAL_HOST_DONE; exit 0; fi
chunks=$(IFS=,; echo "${todo[*]}")

echo EVAL_PHASE=setup
flock "$shared/.eval-setup.lock" bash "$here/host_setup.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
epy=$shared/runtime/venv-eval-$EVAL_KEY/bin/python
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

if [[ $kind == sft ]]; then
  echo EVAL_PHASE=convert
  model=$attempt_dir/model
  (
    flock 9
    if ! test -f "$model/.merged"; then
      if (( $(free_gb "$attempt_dir") < 40 )); then
        # Room for the conversion. No other gap-check attempt runs on this slice now (one at a time), so these are leftovers:
        # converted models of earlier attempts of the gap-check runs (their cleanup SSH may have failed), and an IT snapshot of
        # an earlier run (16 GB; fetched again when an IT run needs it; .complete goes first, so an interrupted removal is
        # never taken as complete).
        for d in "$gap"/*/; do
          for old in "$shared/eval/$(basename "$d")"/run-*.data; do
            if test -d "$old" && [[ $old != "$attempt_dir" ]]; then rm -rf -- "$old/model" "$old/model.hf-tmp" "$old/model.staging"; fi
          done
        done
        (
          flock 8
          for d in "$shared"/models/gemma-4-E4B-it-*; do
            if test -d "$d"; then rm -f -- "$d/.complete"; rm -rf -- "$d"; fi
          done
        ) 8>"$shared/.gap-check-it.lock"
        # vLLM's torch.compile cache: entries are keyed by model path and every SFT attempt converts to a new path, so earlier
        # attempts' entries (of any experiment that used this host) are never reused (2026-11-29: 27 GB on a v5p-32 host). No
        # engine runs on this slice while this attempt converts (the other chips wait on this lock).
        rm -rf -- "${VLLM_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/vllm}/torch_compile_cache"
      fi
      gb=$(free_gb "$attempt_dir")
      (( gb >= 40 )) || { echo "EVAL_FAILED disk: ${gb} GB free < 40 GB (conversion output + merged model)"; exit 3; }
      "$RUNTIME/venv/bin/python" -u "$here/convert.py" --checkpoint "$CKPT" \
        --base-model "$shared/models/gemma-4-E4B-$MODEL_REVISION" --out "$model" --maxtext "$REPO/third_party/maxtext"
    fi
  ) 9>"$attempt_dir/convert.lock"
  gcloud storage cp -q "$model/conversion.json" "$OUT_PREFIX/conversion-$WORKER.json"
else
  echo EVAL_PHASE=download
  revision=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["it"]["revision"])' "$proto")
  model=$shared/models/gemma-4-E4B-it-$revision
  ( flock 9; HF_HUB_OFFLINE=0 "$epy" -u "$gap/it_snapshot.py" "$proto" "$model" ) 9>"$shared/.gap-check-it.lock"
fi

# one engine per chip (split-host environment, as controller/run_eval_chips.sh); torch_tpu caches live in /dev/shm
split=(env TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=$CHIP TPU_PROCESS_PORT=$((8476 + CHIP))
       TPU_PROCESS_ADDRESSES=127.0.0.1:$((8476 + CHIP)) CLOUD_TPU_TASK_ID=0)
mkdir -p /dev/shm/torch_tpu_cache/default
cache=$shared/eval/$LABEL/$PROTOCOL_KEY
mkdir -p "$cache/raw" "$cache/graded"
echo EVAL_PHASE=generate
"${split[@]}" "$epy" -u "$run_dir/generate.py" --model "$model" --problems "$run_dir/benchmarks.jsonl" --chunks "$chunks" \
  --out-dir "$cache/raw" --protocol "$proto" --src "$REPO" &
gen=$!
trap 'kill "$gen" 2>/dev/null || true' EXIT   # a grading failure stops the engine too
# One grader at a time per host (pinned grade.py spawns 32 workers and counts a sample unfinished at its chunk deadline, 30 s x
# (samples / 32 + 1), as wrong): the host's 4 engines keep running while one chunk is graded, as they did in gap_check/engine.sh.
grade_chunk() {
  echo "EVAL_PHASE=grade $1"
  ( flock 7
    JAX_PLATFORMS=cpu "$RUNTIME/venv/bin/python" -u "$here/grade.py" --raw-dir "$cache/raw" --graded-dir "$cache/graded" \
      --chunks "$1" --out-prefix "$OUT_PREFIX" --label "$LABEL" --protocol "$proto" --src "$REPO"
  ) 7>"$shared/.census-grade.lock"
  echo EVAL_PHASE=generate
}
graded=0
for c in "${todo[@]}"; do   # generate.py writes the chunks in this order, each atomically (tmp file, then rename)
  raw=$cache/raw/chunk-$(printf %02d "$c").raw.jsonl
  while [[ ! -e $raw ]] && kill -0 "$gen" 2>/dev/null; do sleep "${GRADE_POLL_SECONDS:-20}"; done
  [[ -e $raw ]] || break
  grade_chunk "$c"
  graded=$((graded + 1))
done
gen_status=0
wait "$gen" || gen_status=$?
trap - EXIT
(( gen_status == 0 )) || { echo "EVAL_FAILED generate: exit $gen_status"; exit 3; }
for c in "${todo[@]:graded}"; do   # written after the loop gave up waiting (the engine exited between two checks)
  raw=$cache/raw/chunk-$(printf %02d "$c").raw.jsonl
  [[ -e $raw ]] || { echo "EVAL_FAILED generate: no raw chunk $c"; exit 3; }
  grade_chunk "$c"
done
echo EVAL_HOST_DONE
