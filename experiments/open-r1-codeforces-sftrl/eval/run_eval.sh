#!/usr/bin/env bash
# Held-out Codeforces eval (eval/protocol.json) of one checkpoint (LABEL) by engine WORKER of HOSTS engines. The launcher runs one
# engine per chip on a v6e-8 (WORKER=CHIP=0..7, HOSTS=8, all on host 0). Resumable: chunks already in OUT_PREFIX are skipped,
# so a later attempt finishes what a lost one started (each chunk summary records the commit that made it).
#   setup (the math eval venv + base snapshot, bubblewrap, judge self-test) -> data (eval/problems.jsonl from the clone and the
#   fixtures DB the launcher copied, both sha256-checked) -> convert (MaxText runtime, once per host under a lock)
#   -> generate (vLLM on chip CHIP) -> grade (grade_code.py) + upload
# Reuses host_setup.sh, convert.py and generate.py of experiments/gemma4-e4b/openr1-sftrl/eval. The converted model stays on the
# host for the other engines; the launcher deletes it once the label's summary is in. Every engine holds a shared lock on its
# label's work directory, so the low-disk cleanup never deletes a model a live engine uses.
# Env: REPO RUNTIME HOST_BASE LABEL CKPT COMPARE WORKER HOSTS CHIP OUT_PREFIX EVAL_KEY MODEL_REVISION FIXTURES PROTOCOL_SHA256
#      COMMIT (the clone's commit) ATTEMPT (shared by the engines of one attempt) GRADE_WORKERS (default 8) MIN_FREE_GB (default 40)
# Host layout under $HOST_BASE/eval/<label>/<protocol sha12>/: raw-<commit12>-<ckpt8> (generated text), graded-<attempt>
# (local copies), model-<ckpt8>-<commit12> (the converted model; one per checkpoint and code, so attempts never share one).
set -Eeuo pipefail
umask 022
repo=${REPO:?}; runtime=${RUNTIME:?}; base=${HOST_BASE:?}; label=${LABEL:?}; ckpt=${CKPT:?}; w=${WORKER:?}; hosts=${HOSTS:?}
out=${OUT_PREFIX:?}; key=${EVAL_KEY:?}; rev=${MODEL_REVISION:?}; fixtures=${FIXTURES:?}; want=${PROTOCOL_SHA256:?}; commit=${COMMIT:?}
chip=${CHIP:-0}; attempt=${ATTEMPT:-manual}; min_gb=${MIN_FREE_GB:-40}
here=$repo/experiments/open-r1-codeforces-sftrl/eval
math=$repo/experiments/gemma4-e4b/openr1-sftrl/eval
proto=$here/protocol.json
problems=$here/problems.jsonl
rpy=$runtime/venv/bin/python
epy=$base/runtime/venv-eval-$key/bin/python
basemodel=$base/models/gemma-4-E4B-$rev
sha=$(sha256sum "$proto" | cut -d' ' -f1)
test "$sha" = "$want" || { echo "EVAL_FAILED protocol: $proto has sha256 $sha, the launcher expects $want"; exit 3; }
head=$(git -C "$repo" rev-parse HEAD 2>/dev/null || echo none)   # hosts run a clone; a plain copy (tests) has no git
test "$head" = none || test "$head" = "$commit" || { echo "EVAL_FAILED commit: $repo is at $head, the launcher expects $commit"; exit 3; }
work=$base/eval/$label/${sha:0:12}
ckey=$(printf %s "$ckpt" | sha256sum | cut -c1-8)
raw=$work/raw-${commit:0:12}-$ckey   # generated text is reused only by the same code and checkpoint
graded=$work/graded-$attempt
mkdir -p "$raw" "$graded"
exec 7>"$work/.inuse"
flock -s 7   # held until this engine exits (inherited by its children)
field() { python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$proto" "$1"; }
nchunks=$(field chunks)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1

echo EVAL_PHASE=setup
# One setup per host when several engines share it. host_setup.sh installs the math protocol's runtime (the launcher checks the
# two protocols' "runtime" blocks are equal, so EVAL_KEY names the same venv).
flock "$base/.eval-setup.lock" bash -c '
  set -Eeuo pipefail
  bash "$1/host_setup.sh"
  if ! command -v bwrap >/dev/null; then
    echo EVAL_SETUP_PHASE=bubblewrap
    apt=(sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 -y -qq)
    "${apt[@]}" install bubblewrap || { "${apt[@]}" update && "${apt[@]}" install bubblewrap; }
  fi
' _ "$math"
JAX_PLATFORMS=cpu "$rpy" -u "$here/grade_code.py" --src "$repo" --selftest   # sandbox + judge work on this host

echo EVAL_PHASE=data
test "$(sha256sum "$problems" | cut -d' ' -f1)" = "$(field benchmarks_sha256)" || { echo "EVAL_FAILED data: $problems does not match benchmarks_sha256"; exit 3; }
test -f "$fixtures" && test "$(sha256sum "$fixtures" | cut -d' ' -f1)" = "$(field fixtures_sha256)" \
  || { echo "EVAL_FAILED data: $fixtures is missing or does not match fixtures_sha256"; exit 3; }

# a failed listing is not an empty one: regenerating would overwrite a chunk another attempt already finished
if ! done_chunks=$(gcloud storage ls "$out/chunk-*.json" 2>"$work/ls-$w.err"); then
  grep -qi "matched no objects" "$work/ls-$w.err" || { echo "EVAL_FAILED listing: $(tail -c 300 "$work/ls-$w.err" | tr '\n' ' ')"; exit 3; }
  done_chunks=
fi
todo=()
for ((c = 0; c < nchunks; c++)); do
  (( c % hosts == w )) || continue
  n=$(printf %02d "$c")
  grep -q "/chunk-$n.json$" <<<"$done_chunks" || todo+=("$c")
done
echo "EVAL_TODO generate=${todo[*]:-none}"
if (( ${#todo[@]} == 0 )); then echo EVAL_HOST_DONE; exit 0; fi
join() { local IFS=,; echo "$*"; }

echo EVAL_PHASE=convert
model=$work/model-$ckey-${commit:0:12}
failed=$work/.convert-failed-$attempt
started=$work/.convert-started-$attempt
exec 8>"$work/.convert.lock"
flock 8   # the first engine converts; the others wait and reuse its model
test -f "$failed" && { echo "EVAL_FAILED convert: another engine of attempt $attempt failed to convert: $(tail -c 300 "$failed")"; exit 3; }
if ! test -f "$model/.merged"; then
  # an engine of this attempt began converting and vanished without a result (killed): do not start over 7 times
  test -f "$started" && { echo "EVAL_FAILED convert: an engine of attempt $attempt started converting and stopped without a result" | tee "$failed"; exit 3; }
  touch "$started"
  rm -rf "$model" "$model.hf-tmp" "$model.staging"   # an interrupted conversion's leftovers (no .merged: not a model)
  avail() { df -BG --output=avail "$base" | tail -1 | tr -dc 0-9; }
  if (( $(avail) < min_gb )); then   # other converted models (left by failed attempts) go first
    for m in "$work"/model-*; do   # this label's, of another checkpoint or commit: this engine holds the label's lock
      test "$m" = "$model" || rm -rf "$m"
    done
    for d in "$base"/eval/*/*; do   # other labels' and other protocols', unless an engine of theirs still holds them
      test "$d" = "$work" && continue
      ls -d "$d"/model-* >/dev/null 2>&1 || continue   # (the math eval's dirs have no model-*)
      ( flock -n -x 9 || exit 0; rm -rf "$d"/model-* ) 9>"$d/.inuse"
    done
  fi
  free_gb=$(avail)
  (( free_gb >= min_gb )) || { echo "EVAL_FAILED disk: ${free_gb} GB free < ${min_gb} GB (conversion output + merged model)" | tee "$failed"; exit 3; }
  "$rpy" -u "$math/convert.py" --checkpoint "$ckpt" --base-model "$basemodel" --out "$model" --maxtext "$repo/third_party/maxtext" \
    ${COMPARE:+--compare} || { echo "convert.py exited $?" | tee "$failed"; exit 3; }
fi
flock -u 8
gcloud storage cp -q "$model/conversion.json" "$out/conversion-$w.json"

# split-host environment for one chip, as the math eval; torch_tpu caches live in /dev/shm
split=(env TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=$chip TPU_PROCESS_PORT=$((8476 + chip))
       TPU_PROCESS_ADDRESSES=127.0.0.1:$((8476 + chip)) CLOUD_TPU_TASK_ID=0)
mkdir -p /dev/shm/torch_tpu_cache/default
echo EVAL_PHASE=generate
"${split[@]}" "$epy" -u "$math/generate.py" --model "$model" --problems "$problems" --chunks "$(join "${todo[@]}")" \
  --out-dir "$raw" --protocol "$proto" --src "$repo"
echo EVAL_PHASE=grade
JAX_PLATFORMS=cpu "$rpy" -u "$here/grade_code.py" --raw-dir "$raw" --graded-dir "$graded" --chunks "$(join "${todo[@]}")" \
  --out-prefix "$out" --label "$label" --protocol "$proto" --src "$repo" --fixtures "$fixtures" --problems "$problems" \
  --commit "$commit" --checkpoint "$ckpt" --workers "${GRADE_WORKERS:-8}"
echo EVAL_HOST_DONE
