#!/usr/bin/env bash
# Engine wrapper for experiments/scp116k-science/eval_science.py (Europe site), staged to the host clone by SHA-256. A copy of
# controller/eval_engine.sh (left untouched: other controllers stage it by its SHA-256) with one change: CKPT=hf:<repo>@<rev>
# evaluates the base snapshot itself. The attempt's model directory then holds symlinks to the snapshot's model files, a
# .merged marker (run_eval_chips.sh skips its own conversion) and a conversion.json with "converted": 0 and a SHA-256 over
# the linked files; nothing is written into the shared snapshot. (systemd-run expands $ in inline arguments.)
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
  if [[ $CKPT == hf:* ]]; then
    if ! test -f "$model/.merged"; then
      snap=$shared/models/gemma-4-E4B-$MODEL_REVISION
      [[ $CKPT == "hf:google/gemma-4-E4B@$MODEL_REVISION" ]] || { echo "EVAL_FAILED convert: CKPT $CKPT is not this snapshot"; exit 3; }
      test -f "$snap/.complete" || { echo "EVAL_FAILED convert: base snapshot $snap is not complete"; exit 3; }
      # no weights are written here, but vLLM's compile cache still grows by about 1.3 GB per chip per attempt (eval_engine.sh's
      # note): reclaim it when the disk is short, as the conversion branch does (no engine runs while this lock is held)
      free_gb=$(df -BG --output=avail "$attempt_dir" | tail -1 | tr -dc 0-9)
      if (( free_gb < 20 )); then
        rm -rf -- "${VLLM_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/vllm}/torch_compile_cache"
        free_gb=$(df -BG --output=avail "$attempt_dir" | tail -1 | tr -dc 0-9)
      fi
      (( free_gb >= 10 )) || { echo "EVAL_FAILED disk: ${free_gb} GB free < 10 GB (vLLM compile caches)"; exit 3; }
      rm -rf -- "$model.staging" "$model.files"
      mkdir -p "$model.staging"
      # the files host_setup.sh downloads (allow_patterns), minus markers an earlier eval may have written into the snapshot;
      # listed to a file first so a failed find stops here (set -e) instead of leaving a partial list
      (cd "$snap" && find . -maxdepth 1 -type f \( -name '*.json' -o -name '*.safetensors' -o -name '*.model' \
        -o -name '*.jinja' -o -name '*.txt' \) ! -name conversion.json -printf '%f\n') > "$model.files"
      mapfile -t files < <(LC_ALL=C sort "$model.files")
      rm -f -- "$model.files"
      (( ${#files[@]} )) || { echo "EVAL_FAILED convert: no model files in $snap"; exit 3; }
      printf '%s\n' "${files[@]}" | grep -q '\.safetensors$' || { echo "EVAL_FAILED convert: no weights in $snap"; exit 3; }
      for f in "${files[@]}"; do ln -s "$snap/$f" "$model.staging/$f"; done
      digest=$(cd "$snap" && sha256sum -- "${files[@]}" | sha256sum | cut -c1-64)
      printf '{"checkpoint": "%s", "checkpoint_metadata_sha256": "%s", "converted": 0, "files": %d, "note": "hf snapshot, no conversion"}\n' \
        "$CKPT" "$digest" "${#files[@]}" > "$model.staging/conversion.json"
      touch "$model.staging/.merged"
      mv -- "$model.staging" "$model"
    fi
  elif ! test -f "$model/.merged"; then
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
