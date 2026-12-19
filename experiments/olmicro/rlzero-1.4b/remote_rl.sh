#!/usr/bin/env bash
# Controller-side launch of one OLMicro-1.4B RL-Zero attempt on a claimed europe-west4 v6e-8 (one host) or, since
# 2026-12-06, a us-central1 v6e-32 / v6e-64 (8 / 16 workers; OLMICRO_HOSTS, every step on all workers with their lines
# folded as tpu-parity remote.sh does): the 1.4B counterpart of `tpu-parity/tools/remote.sh rl` (which stays 2.7B-only), in the pattern of the E4B
# rl/zero/remote_rl.sh. Every other step (stage, pipe setup-base setup-vllm, status, sh) goes through the shared remote.sh
# unchanged. Code goes controller -> VM only (GCP ingress; this controller is outside GCP); one line comes back.
#   remote_rl.sh rl CLAIM_JSON RUN NUM_BATCHES BUCKET DATA_PARQUET MAX_TARGET ACCELERATOR
set -Euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
op=${1:?op}; claim=${2:?claim json}; shift 2
[ "$op" = rl ] || { echo "unknown op $op" >&2; exit 2; }
read -r TPU ZONE CACC < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'],c.get('accelerator') or '-')" "$claim")
KEY=/home/chenyenru/.ssh/google_compute_engine
U=rebecca
B=/home/$U/olmicro-parity
HOSTS=${OLMICRO_HOSTS:-1}
case $HOSTS in 1) W=0;; 8|16) W=all;; *) echo "STAGE_FAIL bad OLMICRO_HOSTS=$HOSTS"; exit 1;; esac
gssh() { timeout -k 30 "${T:-300}" gcloud compute tpus tpu-vm ssh "$U@$TPU" --project=vision-mix --zone="$ZONE" --worker="$W" \
  --ssh-key-file="$KEY" --quiet --command="$1"; }
gscp() { timeout -k 30 "$([ "$HOSTS" = 1 ] && echo 900 || echo 1700)" gcloud compute tpus tpu-vm scp --project=vision-mix \
  --zone="$ZONE" --worker="$W" --ssh-key-file="$KEY" --quiet "$@"; }
# tagged CMD / fold_all PATTERN WHAT: tpu-parity remote.sh's, unchanged (every worker's lines prefixed '@@W HOSTNAME ';
# success only when HOSTS distinct workers printed ^PATTERN and gcloud exited 0)
tagged() { gssh "( $1 ) 2>&1 | sed \"s/^/@@W \$(hostname) /\""; }
fold_all() {
  local out ok n; out=$(grep -oE '@@W [^ ]+ .*')
  ok=$(awk -v p="^$1" '{h=$2; $1=""; $2=""; sub(/^  /, ""); if ($0 ~ p) print h "\t" $0}' <<< "$out")
  n=$(cut -f1 <<< "$ok" | grep -v '^$' | sort -u | grep -c .)
  if [ "$n" -eq "$HOSTS" ] && [ "$rc" -eq 0 ]; then echo "$(head -n 1 <<< "$ok" | cut -f2-) on $n workers"; return 0; fi
  echo "${2}_FAIL $n of $HOSTS workers (ssh rc $rc): $(awk -v p="^$1" '{$1=""; h=$2; $2=""; sub(/^  /, ""); if ($0 !~ p) {print h ": " $0; exit}}' <<< "$out" | cut -c1-200)"
  return 1
}
run=${1:?run name}; nb=${2:?num batches}; bucket=${3:?bucket}; data=${4:?data parquet}; maxlen=${5:?max target length}; layout=${6:?accelerator}
case $layout in v6e-8) need=1;; v6e-32) need=8;; v6e-64) need=16;; *) echo "STAGE_FAIL no OLMicro-1.4B layout for $layout"; exit 1;; esac
[ "$HOSTS" = "$need" ] || { echo "STAGE_FAIL $layout needs OLMICRO_HOSTS=$need, got $HOSTS"; exit 1; }
# the claim receipt's accelerator (claim_slot.py writes it) must be the layout's (Codex c20261206-065352)
[ "$CACC" = "$layout" ] || { echo "STAGE_FAIL claim is a $CACC, not the $layout of the layout"; exit 1; }
# v6e-8 in europe-west4, v6e-32 / v6e-64 in us-central1, each with its own region's bucket
case $ZONE/$layout in
  europe-west4-*/v6e-8) [ "$bucket" = rebecca_europe_west4 ] || { echo "STAGE_FAIL bucket $bucket is not this region's"; exit 1; };;
  us-central1-*/v6e-32|us-central1-*/v6e-64) [ "$bucket" = rebecca_central1 ] || { echo "STAGE_FAIL bucket $bucket is not this region's"; exit 1; };;
  *) echo "STAGE_FAIL the OLMicro-1.4B RL-Zero runs a v6e-8 in europe-west4 or a v6e-32/64 in us-central1, not $layout in $ZONE"; exit 1;; esac
[[ $run =~ ^[A-Za-z0-9._-]+$ && $nb =~ ^[0-9]+$ && $maxlen =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad run/num_batches/max_target"; exit 1; }
tools=$repo/experiments/olmicro/tpu-parity/tools
lb=$repo/experiments/olmicro/label-budget/rl   # the 2.7B RL-Zero's data processor and reward, unchanged
files=("$here/entry.py" "$here/layouts.py" "$here/recipe.yml" "$lb/process_data.py" "$lb/reward.py"
       "$here/rl_host.sh" "$here/prepare_base.sh" "$here/convert_base.py" "$here/gate14.py" "$tools/parity.py")
prompts=("$repo/data/prompts/shared_format.py" "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt")
for f in "${files[@]}" "${prompts[@]}" "$data"; do [ -f "$f" ] || { echo "STAGE_FAIL missing $f"; exit 1; }; done
h=$(cat "${files[@]}" "${prompts[@]}" "$data" | sha256sum | cut -c1-16)
d=$B/rl14-data/$h
gssh "mkdir -p $d/prompts $d/data $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
gscp "${prompts[@]}" "$U@$TPU:$d/prompts/" || { echo STAGE_FAIL prompts; exit 1; }
gscp "$data" "$U@$TPU:$d/data/train.parquet" || { echo STAGE_FAIL data; exit 1; }
names="entry.py layouts.py recipe.yml process_data.py reward.py rl_host.sh prepare_base.sh convert_base.py gate14.py \
  parity.py prompts/shared_format.py prompts/chat_template.jinja prompts/shared_system_prompt.txt data/train.parquet"
cmd="cd $d || exit 1; got=\$(cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; cd $B || exit 1; \
  pgrep -f '^bash [^ ]*rl_host.sh' > /dev/null && { echo ALREADY_RUNNING; exit 1; }; \
  \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' 'wandb==0.28.0' \
  > logs/rl-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/rl.done logs/rl.fail; \
  (BUCKET=$bucket RUN_NAME=$run NUM_BATCHES=$nb MAX_TARGET=$maxlen LAYOUT=$layout HOSTS=$HOSTS \
  setsid nohup bash $d/rl_host.sh $d > logs/rl.log 2>&1 < /dev/null && touch logs/rl.done || touch logs/rl.fail) \
  > /dev/null 2>&1 < /dev/null & echo started rl $h"
if [ "$HOSTS" = 1 ]; then gssh "$cmd"; else o=$(tagged "$cmd"); rc=$?; fold_all "started rl $h\$" RL_LAUNCH <<< "$o"; fi
