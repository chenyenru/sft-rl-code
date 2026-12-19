#!/usr/bin/env bash
# Controller-side launch of one Qwen3.5-4B v6e-8 fit smoke attempt on a claimed us-east5 v6e-8 (one host): the
# counterpart of experiments/olmicro/rlzero-1.4b/remote_rl.sh (single-host path), starting smoke_host.sh instead of
# rl_host.sh. Every other step (stage, pipe setup-base setup-vllm, status, sh) goes through the shared tpu-parity
# remote.sh unchanged. Code and data go controller -> VM only (GCP ingress; this controller is outside GCP); one line
# comes back.
#   remote_smoke.sh rl CLAIM_JSON RUN NUM_BATCHES BUCKET DATA_PARQUET MAX_TARGET ACCELERATOR
#   env: QWEN_SFT_DATA (the 512-row SFT jsonl), QWEN_SMOKE_PHASES (sft,rl | sft | rl)
set -Euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
op=${1:?op}; claim=${2:?claim json}; shift 2
[ "$op" = rl ] || { echo "unknown op $op" >&2; exit 2; }
read -r TPU ZONE CACC < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'],c.get('accelerator') or '-')" "$claim")
KEY=/home/chenyenru/.ssh/google_compute_engine
U=rebecca
B=/home/$U/olmicro-parity
gssh() { timeout -k 30 "${T:-300}" gcloud compute tpus tpu-vm ssh "$U@$TPU" --project=vision-mix --zone="$ZONE" --worker=0 \
  --ssh-key-file="$KEY" --quiet --command="$1"; }
gscp() { timeout -k 30 900 gcloud compute tpus tpu-vm scp --project=vision-mix --zone="$ZONE" --worker=0 \
  --ssh-key-file="$KEY" --quiet "$@"; }
run=${1:?run name}; nb=${2:?num batches}; bucket=${3:?bucket}; data=${4:?data parquet}; maxlen=${5:?max target length}; layout=${6:?accelerator}
sft=${QWEN_SFT_DATA:?QWEN_SFT_DATA}
phases=${QWEN_SMOKE_PHASES:-sft,rl}
[ "$layout" = v6e-8 ] || { echo "STAGE_FAIL the Qwen3.5 smoke runs a v6e-8, not $layout"; exit 1; }
[ "$CACC" = "$layout" ] || { echo "STAGE_FAIL claim is a $CACC, not the $layout of the layout"; exit 1; }
case $ZONE in us-east5-*) [ "$bucket" = rebecca_east5 ] || { echo "STAGE_FAIL bucket $bucket is not this region's"; exit 1; };;
  *) echo "STAGE_FAIL the Qwen3.5 smoke runs in us-east5, not $ZONE"; exit 1;; esac
[[ $run =~ ^[A-Za-z0-9._-]+$ && $nb =~ ^[0-9]+$ && $maxlen =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad run/num_batches/max_target"; exit 1; }
[[ $phases =~ ^(sft,rl|sft|rl)$ ]] || { echo "STAGE_FAIL bad QWEN_SMOKE_PHASES=$phases"; exit 1; }
lb=$repo/experiments/olmicro/label-budget/rl            # the OLMicro RL-Zero data processor and reward, unchanged
worker=$repo/experiments/gemma4-e4b/openr1-sftrl/sft/worker   # the E4B SFT worker, unchanged
files=("$here/entry.py" "$here/layouts.py" "$here/recipe.yml" "$here/sft_smoke.py" "$here/sft_recipe.json"
       "$here/smoke_host.sh" "$lb/process_data.py" "$lb/reward.py" "$worker/run_sft.py" "$worker/batch_checks.py")
prompts=("$repo/data/prompts/shared_format.py" "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt")
for f in "${files[@]}" "${prompts[@]}" "$data" "$sft"; do [ -f "$f" ] || { echo "STAGE_FAIL missing $f"; exit 1; }; done
h=$(cat "${files[@]}" "${prompts[@]}" "$data" "$sft" | sha256sum | cut -c1-16)
d=$B/qwen35-data/$h
gssh "mkdir -p $d/prompts $d/data $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
gscp "${prompts[@]}" "$U@$TPU:$d/prompts/" || { echo STAGE_FAIL prompts; exit 1; }
gscp "$data" "$U@$TPU:$d/data/train.parquet" || { echo STAGE_FAIL data; exit 1; }
gscp "$sft" "$U@$TPU:$d/data/sft.jsonl" || { echo STAGE_FAIL sft data; exit 1; }
names="entry.py layouts.py recipe.yml sft_smoke.py sft_recipe.json smoke_host.sh process_data.py reward.py run_sft.py \
  batch_checks.py prompts/shared_format.py prompts/chat_template.jinja prompts/shared_system_prompt.txt data/train.parquet data/sft.jsonl"
cmd="cd $d || exit 1; got=\$(cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; cd $B || exit 1; \
  pgrep -f '^bash [^ ]*(smoke_host|rl_host).sh' > /dev/null && { echo ALREADY_RUNNING; exit 1; }; \
  \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' 'wandb==0.28.0' \
  > logs/rl-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/rl.done logs/rl.fail logs/smoke.sid; \
  (BUCKET=$bucket RUN_NAME=$run NUM_BATCHES=$nb MAX_TARGET=$maxlen LAYOUT=$layout PHASES=$phases \
  setsid nohup bash $d/smoke_host.sh $d > logs/rl.log 2>&1 < /dev/null && touch logs/rl.done || touch logs/rl.fail) \
  > /dev/null 2>&1 < /dev/null & echo started rl $h"
gssh "$cmd"
