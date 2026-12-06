#!/usr/bin/env bash
# Engine wrapper for eval_60k.py, staged to the host clone (systemd-run expands $ in inline arguments).
set -Eeuo pipefail
umask 022
script=$1
here=${script%/*}
shared=$HOST_BASE
attempt_dir=$2
test ! -e "$attempt_dir.cancelled" || exit 1
for file in protocol.json benchmarks.jsonl; do
  case $file in
    protocol.json) want=$PROTOCOL_SHA ;;
    benchmarks.jsonl) want=$BENCHMARKS_SHA ;;
  esac
  if ! actual=$(sha256sum "$here/$file") || [[ ${actual%% *} != "$want" ]]; then
    echo "EVAL_FAILED data: $here/$file does not match the pinned SHA-256"; exit 3
  fi
done
export HOST_BASE=$attempt_dir/chip-$CHIP
work=$HOST_BASE/eval/$LABEL/$PROTOCOL_KEY
mkdir -p "$work"
if ! done_chunks=$(gcloud storage ls "$OUT_PREFIX/chunk-*.json" 2>"$work/ls.err"); then
  [[ -z $done_chunks ]] && grep -qi "matched no objects" "$work/ls.err" || { echo "EVAL_FAILED listing: $(tail -c 300 "$work/ls.err" | tr '\n' ' ')"; exit 3; }
fi
for ((c = WORKER; c < CHUNKS; c += HOSTS)); do
  n=$(printf %02d "$c")
  grep -Fxq "$OUT_PREFIX/chunk-$n.json" <<<"$done_chunks" || break
done
if (( c >= CHUNKS )); then
  echo EVAL_TODO generate=none
  echo EVAL_HOST_DONE
  exit 0
fi

cache=$shared/eval/$LABEL/$PROTOCOL_KEY
mkdir -p "$shared/runtime" "$shared/models" "$cache/raw" "$cache/graded"
ln -s "$shared/runtime" "$HOST_BASE/runtime"
ln -s "$shared/models" "$HOST_BASE/models"
ln -s "$shared/.eval-setup.lock" "$HOST_BASE/.eval-setup.lock"
ln -s "$cache/raw" "$work/raw"
ln -s "$cache/graded" "$work/graded"

echo EVAL_PHASE=setup
HOST_BASE=$shared flock "$shared/.eval-setup.lock" bash "$here/host_setup.sh"
echo EVAL_PHASE=convert
(
  flock 9
  model=$attempt_dir/model
  if ! test -f "$model/.merged"; then
    free_gb=$(df -BG --output=avail "$attempt_dir" | tail -1 | tr -dc 0-9)
    if (( free_gb < 40 )); then
      # vLLM's torch.compile cache keys each entry by the model path, and every attempt converts to a new path
      # (run-<id>.data/model), so entries of earlier attempts are never reused: about 1.3 GB per chip per attempt plus the
      # shared AOT cache, until the disk fills (2026-11-29: 27 GB on a v5p-32 host). No engine runs on this slice while this
      # attempt converts (the other chips wait on this lock), so the cache can go; this attempt's engines rebuild theirs.
      rm -rf -- "${VLLM_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/vllm}/torch_compile_cache"
      free_gb=$(df -BG --output=avail "$attempt_dir" | tail -1 | tr -dc 0-9)
    fi
    (( free_gb >= 40 )) || { echo "EVAL_FAILED disk: ${free_gb} GB free < 40 GB (conversion output + merged model)"; exit 3; }
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
    "$RUNTIME/venv/bin/python" -u "$here/convert.py" --checkpoint "$CKPT" \
      --base-model "$shared/models/gemma-4-E4B-$MODEL_REVISION" --out "$model" --maxtext "$REPO/third_party/maxtext"
  fi
) 9>"$attempt_dir/convert.lock"
ln -s "$attempt_dir/model" "$work/model"
exec bash "$script"
