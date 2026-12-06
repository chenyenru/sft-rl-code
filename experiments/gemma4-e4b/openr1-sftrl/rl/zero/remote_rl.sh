#!/usr/bin/env bash
# Controller-side launch of one Gemma 4 E4B RL-Zero attempt on every worker of a claimed multi-host v5p slice: the E4B
# counterpart of `tpu-parity/tools/remote.sh rl` (which stays OLMicro-only). Every other step (stage, pipe setup-base
# setup-vllm, status, sh, shall) goes through the shared remote.sh unchanged. Code goes controller -> VM only (ingress);
# each worker prints one tagged line and the folded result is one line.
#   remote_rl.sh rl CLAIM_JSON RUN NUM_BATCHES BUCKET DATA_PARQUET MAX_TARGET ACCELERATOR      (env OLMICRO_HOSTS = workers)
set -Euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
op=${1:?op}; claim=${2:?claim json}; shift 2
[ "$op" = rl ] || { echo "unknown op $op" >&2; exit 2; }
read -r TPU ZONE < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'])" "$claim")
KEY=/home/chenyenru/.ssh/google_compute_engine
U=rebecca
B=/home/$U/olmicro-parity
HOSTS=${OLMICRO_HOSTS:-1}
gssh() { timeout -k 30 "${T:-300}" gcloud compute tpus tpu-vm ssh "$U@$TPU" --project=vision-mix --zone="$ZONE" --worker=all \
  --ssh-key-file="$KEY" --quiet --command="$1"; }
gscp() { timeout -k 30 900 gcloud compute tpus tpu-vm scp --project=vision-mix --zone="$ZONE" --worker=all \
  --ssh-key-file="$KEY" --quiet "$@"; }
tagged() { gssh "( $1 ) 2>&1 | sed \"s/^/@@W \$(hostname) /\""; }
# fold_all PATTERN WHAT (as in remote.sh): N distinct workers printed ^PATTERN and gcloud exited 0, else WHAT_FAIL, exit 1
fold_all() {
  local out ok n; out=$(grep -oE '@@W [^ ]+ .*')
  ok=$(awk -v p="^$1" '{h=$2; $1=""; $2=""; sub(/^  /, ""); if ($0 ~ p) print h "\t" $0}' <<< "$out")
  n=$(cut -f1 <<< "$ok" | grep -v '^$' | sort -u | grep -c .)
  if [ "$n" -eq "$HOSTS" ] && [ "$rc" -eq 0 ]; then echo "$(head -n 1 <<< "$ok" | cut -f2-) on $n workers"; return 0; fi
  echo "${2}_FAIL $n of $HOSTS workers (ssh rc $rc): $(awk -v p="^$1" '{$1=""; h=$2; $2=""; sub(/^  /, ""); if ($0 !~ p) {print h ": " $0; exit}}' <<< "$out" | cut -c1-200)"
  return 1
}
run=${1:?run name}; nb=${2:?num batches}; bucket=${3:?bucket}; data=${4:?data parquet}; maxlen=${5:?max target length}; layout=${6:?accelerator}
case $layout in v5p-32) need=4;; v5p-64|v6e-32) need=8;; *) echo "STAGE_FAIL no E4B RL layout for $layout"; exit 1;; esac
[ "$HOSTS" = "$need" ] || { echo "STAGE_FAIL $layout needs OLMICRO_HOSTS=$need, got $HOSTS"; exit 1; }
case $ZONE in us-east5-*) [ "$bucket" = rebecca_east5 ] || { echo "STAGE_FAIL bucket $bucket is not this region's"; exit 1; };;
  *) echo "STAGE_FAIL E4B RL-Zero trains in us-east5 only, not $ZONE"; exit 1;; esac
[[ $run =~ ^[A-Za-z0-9._-]+$ && $nb =~ ^[0-9]+$ && $maxlen =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad run/num_batches/max_target"; exit 1; }
zero=$here; rl=$here/..
snap=$HOME/.cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd
files=("$zero/entry.py" "$zero/layouts.py" "$repo/src/sftrl/hw/layouts/gemma4-e4b-rl.json" "$zero/recipe.yml" "$zero/rl_host.sh" "$rl/process_data.py" "$rl/reward.py")
pkg=("$repo/src/sftrl/__init__.py")
hw=("$repo/src/sftrl/hw/__init__.py" "$repo/src/sftrl/hw/accelerators.py" "$repo/src/sftrl/hw/layout.py"
    "$repo/src/sftrl/hw/maxtext.py" "$repo/src/sftrl/hw/models.py" "$repo/src/sftrl/hw/rl_view.py"
    "$repo/src/sftrl/hw/store.py" "$repo/src/sftrl/hw/validate.py")   # sftrl.hw for layouts.py (SWITCH_PLAN step 3)
prompts=("$repo/data/prompts/shared_format.py" "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt")
# scp copies the snapshot symlinks' targets; the worker checks the bytes against the hash below
# config.json: the snapshot's plus allow_global_per_layer_attribute_access (top level and text_config), because
# transformers 5.15.1 raises on config.head_dim for Gemma 4 (256 local / 512 global) and vLLM reads it (smoke 2026-12-04)
toks=("$snap/tokenizer.json" "$snap/tokenizer_config.json" "$zero/hf-config-11b8250e.json")
for f in "${files[@]}" "${pkg[@]}" "${hw[@]}" "${prompts[@]}" "${toks[@]}" "$data"; do [ -f "$f" ] || { echo "STAGE_FAIL missing $f"; exit 1; }; done
h=$(cat "${files[@]}" "${pkg[@]}" "${hw[@]}" "${prompts[@]}" "${toks[@]}" "$data" | sha256sum | cut -c1-16)
d=$B/e4b-rl-data/$h
gssh "mkdir -p $d/prompts $d/data $d/tokenizer $d/sftrl/hw $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
gscp "${pkg[@]}" "$U@$TPU:$d/sftrl/" || { echo STAGE_FAIL sftrl; exit 1; }
gscp "${hw[@]}" "$U@$TPU:$d/sftrl/hw/" || { echo STAGE_FAIL sftrl/hw; exit 1; }
gscp "${prompts[@]}" "$U@$TPU:$d/prompts/" || { echo STAGE_FAIL prompts; exit 1; }
gscp "${toks[0]}" "${toks[1]}" "$U@$TPU:$d/tokenizer/" || { echo STAGE_FAIL tokenizer; exit 1; }
gscp "${toks[2]}" "$U@$TPU:$d/tokenizer/config.json" || { echo STAGE_FAIL config; exit 1; }
gscp "$data" "$U@$TPU:$d/data/train.parquet" || { echo STAGE_FAIL data; exit 1; }
names="entry.py layouts.py gemma4-e4b-rl.json recipe.yml rl_host.sh process_data.py reward.py sftrl/__init__.py sftrl/hw/__init__.py sftrl/hw/accelerators.py sftrl/hw/layout.py sftrl/hw/maxtext.py sftrl/hw/models.py sftrl/hw/rl_view.py sftrl/hw/store.py sftrl/hw/validate.py prompts/shared_format.py prompts/chat_template.jinja \
  prompts/shared_system_prompt.txt tokenizer/tokenizer.json tokenizer/tokenizer_config.json tokenizer/config.json data/train.parquet"
cmd="cd $d || exit 1; got=\$(cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; cd $B || exit 1; \
  pgrep -f '^bash [^ ]*rl_host.sh' > /dev/null && { echo ALREADY_RUNNING; exit 1; }; \
  \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' 'wandb==0.28.0' \
  > logs/rl-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/rl.done logs/rl.fail; \
  (BUCKET=$bucket RUN_NAME=$run NUM_BATCHES=$nb MAX_TARGET=$maxlen LAYOUT=$layout HOSTS=$HOSTS \
  setsid nohup bash $d/rl_host.sh $d > logs/rl.log 2>&1 < /dev/null && touch logs/rl.done || touch logs/rl.fail) \
  > /dev/null 2>&1 < /dev/null & echo started rl $h"
o=$(tagged "$cmd"); rc=$?; fold_all "started rl $h\$" RL_LAUNCH <<< "$o"
