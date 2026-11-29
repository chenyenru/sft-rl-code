#!/usr/bin/env bash
# Benchmark eval (AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500; eval/protocol.json) of one checkpoint (LABEL) on host WORKER of a
# HOSTS-host slice. Resumable: chunks already in OUT_PREFIX are skipped, so a later placement of any size finishes what a lost
# one started.
#   setup (eval venv + base snapshot) -> data (eval/benchmarks.jsonl from the clone) -> convert (MaxText runtime)
#   -> generate (vLLM, chip 0) -> grade + upload
# Env: REPO RUNTIME HOST_BASE LABEL CKPT COMPARE WORKER HOSTS OUT_PREFIX EVAL_KEY MODEL_REVISION (DATA_PREFIX is unused)
#   CKPT=hf: evaluate the base snapshot itself (no MaxText checkpoint, no conversion; the base eval run outside us-east5).
#   CHIP (default 0): the chip this engine uses; several processes on one host (WORKER=CHIP=0..7, HOSTS=8 on a v6e-8) run
#   one engine per chip.
set -Eeuo pipefail
umask 022
repo=${REPO:?}; runtime=${RUNTIME:?}; base=${HOST_BASE:?}; label=${LABEL:?}; ckpt=${CKPT:?}; w=${WORKER:?}; hosts=${HOSTS:?}
out=${OUT_PREFIX:?}; key=${EVAL_KEY:?}; rev=${MODEL_REVISION:?}
here=$repo/experiments/gemma4-e4b/openr1-sftrl/eval
proto=$here/protocol.json
rpy=$runtime/venv/bin/python
epy=$base/runtime/venv-eval-$key/bin/python
basemodel=$base/models/gemma-4-E4B-$rev
# keyed by the protocol: raw chunks of an earlier protocol (the held-out eval) on this host are never reused
work=$base/eval/$label/$(sha256sum "$proto" | cut -c1-12)
mkdir -p "$work/raw" "$work/graded"
nchunks=$(python3 -c "import json;print(json.load(open('$proto'))['chunks'])")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1

chip=${CHIP:-0}
echo EVAL_PHASE=setup
flock "$base/.eval-setup.lock" bash "$here/host_setup.sh"   # one setup per host when several engines share it

echo EVAL_PHASE=data
problems=$here/benchmarks.jsonl
want=$(python3 -c "import json;print(json.load(open('$proto'))['benchmarks_sha256'])")
test "$(sha256sum "$problems" | cut -d' ' -f1)" = "$want" || { echo "EVAL_FAILED data: $problems does not match benchmarks_sha256"; exit 3; }

todo=()
done_chunks=$(gcloud storage ls "$out/chunk-*.json" 2>/dev/null || true)
for ((c = 0; c < nchunks; c++)); do
  (( c % hosts == w )) || continue
  n=$(printf %02d "$c")
  grep -q "/chunk-$n.json$" <<<"$done_chunks" || todo+=("$c")
done
echo "EVAL_TODO generate=${todo[*]:-none}"
if (( ${#todo[@]} == 0 )); then echo EVAL_HOST_DONE; exit 0; fi
join() { local IFS=,; echo "$*"; }

echo EVAL_PHASE=convert
rm -rf "$base/eval/$label/model"   # a converted model left by a lost held-out attempt (old layout): free its disk
free_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
model=$work/model
if test "$ckpt" = hf; then
  model=$basemodel
  test -f "$model/conversion.json" || echo '{"checkpoint": "hf snapshot (no conversion)", "converted": 0}' > "$model/conversion.json"
elif ! test -f "$model/.merged"; then
  (( free_gb >= 40 )) || { echo "EVAL_FAILED disk: ${free_gb} GB free < 40 GB (conversion output + merged model)"; exit 3; }
  "$rpy" -u "$here/convert.py" --checkpoint "$ckpt" --base-model "$basemodel" --out "$model" --maxtext "$repo/third_party/maxtext" \
    ${COMPARE:+--compare}
fi
gcloud storage cp -q "$model/conversion.json" "$out/conversion-$w.json"

# one engine per host on chip 0 (split-host environment, as the E4B MATH-500 eval); torch_tpu caches live in /dev/shm
split=(env TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=$chip TPU_PROCESS_PORT=$((8476 + chip))
       TPU_PROCESS_ADDRESSES=127.0.0.1:$((8476 + chip)) CLOUD_TPU_TASK_ID=0)
mkdir -p /dev/shm/torch_tpu_cache/default
if (( ${#todo[@]} )); then
  echo EVAL_PHASE=generate
  "${split[@]}" "$epy" -u "$here/generate.py" --model "$model" --problems "$problems" --chunks "$(join "${todo[@]}")" \
    --out-dir "$work/raw" --protocol "$proto" --src "$repo"
  echo EVAL_PHASE=grade
  JAX_PLATFORMS=cpu "$rpy" -u "$here/grade.py" --raw-dir "$work/raw" --graded-dir "$work/graded" --chunks "$(join "${todo[@]}")" \
    --out-prefix "$out" --label "$label" --protocol "$proto" --src "$repo"
fi
test "$ckpt" = hf || rm -rf "$model"
echo EVAL_HOST_DONE
