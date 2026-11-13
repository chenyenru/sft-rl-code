#!/usr/bin/env bash
# Held-out eval of one checkpoint (LABEL) on host WORKER of a HOSTS-host slice (eval/protocol.json). Resumable: chunks already
# in OUT_PREFIX are skipped, so a later placement of any size finishes what a lost one started.
#   setup (eval venv + base snapshot) -> data -> convert (MaxText runtime) -> generate (vLLM, chip 0) -> grade + upload -> loss
# Env: REPO RUNTIME HOST_BASE LABEL CKPT COMPARE WORKER HOSTS DATA_PREFIX OUT_PREFIX EVAL_KEY MODEL_REVISION
set -Eeuo pipefail
umask 022
repo=${REPO:?}; runtime=${RUNTIME:?}; base=${HOST_BASE:?}; label=${LABEL:?}; ckpt=${CKPT:?}; w=${WORKER:?}; hosts=${HOSTS:?}
data_prefix=${DATA_PREFIX:?}; out=${OUT_PREFIX:?}; key=${EVAL_KEY:?}; rev=${MODEL_REVISION:?}
here=$repo/experiments/gemma4-e4b/openr1-sftrl/eval
proto=$here/protocol.json
rpy=$runtime/venv/bin/python
epy=$base/runtime/venv-eval-$key/bin/python
basemodel=$base/models/gemma-4-E4B-$rev
work=$base/eval/$label
mkdir -p "$work/raw" "$work/graded"
nchunks=$(python3 -c "import json;print(json.load(open('$proto'))['chunks'])")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1

echo EVAL_PHASE=setup
bash "$here/host_setup.sh"

echo EVAL_PHASE=data
d=$base/eval/data/$(basename "$data_prefix")
if ! test -f "$d/heldout.jsonl"; then
  mkdir -p "$d"
  gcloud storage cp -q "$data_prefix/heldout/problems.parquet" "$data_prefix/heldout/sft_eval.jsonl" "$d/"
  "$rpy" -c "
import json, pyarrow.parquet as pq
rows = pq.read_table('$d/problems.parquet').to_pylist()
with open('$d/heldout.jsonl.tmp', 'w') as f:
  for i, r in enumerate(rows):
    f.write(json.dumps(dict(idx=i, **r), ensure_ascii=False) + '\n')
"
  mv "$d/heldout.jsonl.tmp" "$d/heldout.jsonl"
fi

todo=(); losstodo=()
done_chunks=$(gcloud storage ls "$out/chunk-*.json" 2>/dev/null || true)
done_loss=$(gcloud storage ls "$out/loss/chunk-*.json" 2>/dev/null || true)
for ((c = 0; c < nchunks; c++)); do
  (( c % hosts == w )) || continue
  n=$(printf %02d "$c")
  grep -q "/chunk-$n.json$" <<<"$done_chunks" || todo+=("$c")
  grep -q "/loss/chunk-$n.json$" <<<"$done_loss" || losstodo+=("$c")
done
echo "EVAL_TODO generate=${todo[*]:-none} loss=${losstodo[*]:-none}"
if (( ${#todo[@]} == 0 && ${#losstodo[@]} == 0 )); then echo EVAL_HOST_DONE; exit 0; fi
join() { local IFS=,; echo "$*"; }

echo EVAL_PHASE=convert
free_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
model=$work/model
if ! test -f "$model/.merged"; then
  (( free_gb >= 40 )) || { echo "EVAL_FAILED disk: ${free_gb} GB free < 40 GB (conversion output + merged model)"; exit 3; }
  "$rpy" -u "$here/convert.py" --checkpoint "$ckpt" --base-model "$basemodel" --out "$model" --maxtext "$repo/third_party/maxtext" \
    ${COMPARE:+--compare}
fi
gcloud storage cp -q "$model/conversion.json" "$out/conversion-$w.json"

# one engine per host on chip 0 (split-host environment, as the E4B MATH-500 eval); torch_tpu caches live in /dev/shm
split=(env TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=0 TPU_PROCESS_PORT=8476
       TPU_PROCESS_ADDRESSES=127.0.0.1:8476 CLOUD_TPU_TASK_ID=0)
mkdir -p /dev/shm/torch_tpu_cache/default
if (( ${#todo[@]} )); then
  echo EVAL_PHASE=generate
  "${split[@]}" "$epy" -u "$here/generate.py" --model "$model" --problems "$d/heldout.jsonl" --chunks "$(join "${todo[@]}")" \
    --out-dir "$work/raw" --protocol "$proto" --src "$repo"
  echo EVAL_PHASE=grade
  JAX_PLATFORMS=cpu "$rpy" -u "$here/grade.py" --raw-dir "$work/raw" --graded-dir "$work/graded" --chunks "$(join "${todo[@]}")" \
    --out-prefix "$out" --label "$label" --protocol "$proto" --src "$repo"
fi
if (( ${#losstodo[@]} )); then
  echo EVAL_PHASE=loss
  "${split[@]}" "$epy" -u "$here/loss.py" --model "$model" --problems "$d/heldout.jsonl" --sft-eval "$d/sft_eval.jsonl" \
    --chunks "$(join "${losstodo[@]}")" --out-prefix "$out" --work "$work/graded" --protocol "$proto" --src "$repo" \
    || echo "EVAL_LOSS_FAILED rc=$?"
fi
rm -rf "$model"
echo EVAL_HOST_DONE
