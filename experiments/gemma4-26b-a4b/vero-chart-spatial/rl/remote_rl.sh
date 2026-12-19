#!/usr/bin/env bash
# Controller-side launch of one Gemma 4 26B Vero RL attempt (with images) on every worker of a claimed v5p-32: the
# counterpart of experiments/gemma4-e4b/openr1-sftrl/rl/zero/remote_rl.sh. Every other step (stage, setup, status, sh,
# shall) goes through tpu-parity's remote.sh unchanged, with a bundle built by build_bundle.sh. Code goes controller ->
# VM only (ingress); each worker prints one tagged line and the folded result is one line. This script makes no Cloud
# Storage call: the bucket is read and written by the workers, in their own region (rl_host.sh).
#   remote_rl.sh rl CLAIM_JSON RUN NUM_BATCHES BUCKET LAUNCH_JSON MAX_TARGET ACCELERATOR     (env OLMICRO_HOSTS = workers)
# LAUNCH_JSON (launch.template.json): domain, base_marker (stage 0's CONVERTED.json) and pool (build_pool.py's output),
# the last two in this region's bucket.
set -Euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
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
run=${1:?run name}; nb=${2:?num batches}; bucket=${3:?bucket}; launch=${4:?launch json}; maxlen=${5:?max target length}; layout=${6:?accelerator}
[ "$layout" = v5p-32 ] || { echo "STAGE_FAIL no Vero RL layout for $layout"; exit 1; }
[ "$HOSTS" = 4 ] || { echo "STAGE_FAIL v5p-32 needs OLMICRO_HOSTS=4, got $HOSTS"; exit 1; }
case $ZONE in us-east5-*) want_bucket=rebecca_east5;; *) echo "STAGE_FAIL Vero RL trains in us-east5, not $ZONE"; exit 1;; esac
[ "$bucket" = "$want_bucket" ] || { echo "STAGE_FAIL bucket $bucket is not this region's ($want_bucket)"; exit 1; }
[[ $run =~ ^[A-Za-z0-9._-]+$ && $nb =~ ^[0-9]+$ && $maxlen =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad run/num_batches/max_target"; exit 1; }
[ -f "$launch" ] || { echo "STAGE_FAIL missing $launch"; exit 1; }
# domain, base marker and pool from the launch file: both paths in this region's bucket, the length the domain's
read -r domain marker pool < <(python3 - "$launch" "$bucket" "$maxlen" "$here" <<'PY'
import json, re, sys
launch, bucket, maxlen, here = sys.argv[1:5]
sys.path.insert(0, here)
import layouts
c = json.load(open(launch))
domain, marker, pool = c.get('domain'), str(c.get('base_marker', '')), str(c.get('pool', '')).rstrip('/')
in_bucket = r'gs://%s/[A-Za-z0-9._/-]+' % re.escape(bucket)
ok = (domain in layouts.PROMPT_TOKENS and int(maxlen) == layouts.max_target(domain)
      and re.fullmatch(in_bucket, marker) and marker.endswith('/CONVERTED.json') and re.fullmatch(in_bucket, pool))
print(domain, marker, pool) if ok else print('BAD BAD BAD')
PY
)
[ "$domain" != BAD ] && [ -n "$pool" ] || { echo "STAGE_FAIL launch file: domain chart|spatial, max target = its prompt cap + 16,384, base_marker (.../CONVERTED.json) and pool in this region's bucket"; exit 1; }
guards=$repo/experiments/gemma4-26b-a4b/deepscaler-dapo/runtime
vero=$HOME/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/code
assets=$HOME/jobman-controller/experiments/gemma4-26b-gsm8k-20260911/model-assets
files=("$here/entry.py" "$here/layouts.py" "$here/recipe.yml" "$here/rl_host.sh" "$here/process_data.py" "$here/reward.py"
  "$here/vero_grading.py" "$launch" "$guards/gemma_bounded_init.py" "$guards/gemma_direct_sync_guard.py"
  "$guards/gemma_production_safe_transfer.py" "$guards/gemma_rollout_ownership.py" "$guards/gemma_split_train_step.py"
  "$guards/gemma_serial_residency.py" "$guards/memory_kind_transfer.py" "$guards/validated-gsm8k-settings.json")
prompts=("$repo/data/prompts/shared_format.py" "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt")
# config.json: the base snapshot's plus allow_global_per_layer_attribute_access (transformers 5.15.1; hf-config-24548b62.json)
toks=("$assets/tokenizer.json" "$assets/tokenizer_config.json" "$here/hf-config-24548b62.json")
reward=("$vero/vero_reward/__init__.py" "$vero/vero_reward/click_reward.py" "$vero/vero_reward/grounding_reward.py"
  "$vero/vero_reward/instructions.py" "$vero/vero_reward/math_verify_reward_type_boxed.py" "$vero/vero_reward/string_match.py"
  "$vero/vero_reward/text_normalization.py")
for f in "${files[@]}" "${prompts[@]}" "${toks[@]}" "${reward[@]}"; do [ -f "$f" ] || { echo "STAGE_FAIL missing $f"; exit 1; }; done
# the vendored Vero graders must be the trace run's (its manifest records each file's sha256)
python3 - "$vero" <<'PY' || { echo "STAGE_FAIL vero_reward differs from the trace run's manifest"; exit 1; }
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
want = json.loads((root / 'manifest.json').read_text())['vero_reward']['files']
have = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / 'vero_reward').glob('*.py'))}
sys.exit(0 if have == want else 1)
PY
h=$(cat "${files[@]}" "${prompts[@]}" "${toks[@]}" "${reward[@]}" | sha256sum | cut -c1-16)
d=$B/vero-rl-data/$h
gssh "mkdir -p $d/prompts $d/tokenizer $d/vero_reward $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
gscp "${files[@]:0:7}" "${files[@]:8}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
gscp "$launch" "$U@$TPU:$d/launch.json" || { echo STAGE_FAIL launch; exit 1; }
gscp "${prompts[@]}" "$U@$TPU:$d/prompts/" || { echo STAGE_FAIL prompts; exit 1; }
gscp "${toks[0]}" "${toks[1]}" "$U@$TPU:$d/tokenizer/" || { echo STAGE_FAIL tokenizer; exit 1; }
gscp "${toks[2]}" "$U@$TPU:$d/tokenizer/config.json" || { echo STAGE_FAIL config; exit 1; }
gscp "${reward[@]}" "$U@$TPU:$d/vero_reward/" || { echo STAGE_FAIL vero_reward; exit 1; }
# the same order as $h above: files (the launch file under its staged name), prompts, tokenizer, vero_reward
names="entry.py layouts.py recipe.yml rl_host.sh process_data.py reward.py vero_grading.py launch.json gemma_bounded_init.py \
  gemma_direct_sync_guard.py gemma_production_safe_transfer.py gemma_rollout_ownership.py gemma_split_train_step.py \
  gemma_serial_residency.py memory_kind_transfer.py validated-gsm8k-settings.json prompts/shared_format.py \
  prompts/chat_template.jinja prompts/shared_system_prompt.txt tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  tokenizer/config.json vero_reward/__init__.py vero_reward/click_reward.py vero_reward/grounding_reward.py \
  vero_reward/instructions.py vero_reward/math_verify_reward_type_boxed.py vero_reward/string_match.py \
  vero_reward/text_normalization.py"
cmd="cd $d || exit 1; got=\$(cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; cd $B || exit 1; \
  pgrep -f '^bash [^ ]*rl_host.sh' > /dev/null && { echo ALREADY_RUNNING; exit 1; }; \
  \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' 'wandb==0.28.0' \
  'langdetect==1.0.9' 'nltk==3.10.4' > logs/rl-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/rl.done logs/rl.fail; \
  (BUCKET=$bucket RUN_NAME=$run NUM_BATCHES=$nb MAX_TARGET=$maxlen LAYOUT=$layout HOSTS=$HOSTS DOMAIN=$domain \
  BASE_MARKER=$marker POOL=$pool setsid nohup bash $d/rl_host.sh $d > logs/rl.log 2>&1 < /dev/null && touch logs/rl.done || touch logs/rl.fail) \
  > /dev/null 2>&1 < /dev/null & echo started rl $h"
o=$(tagged "$cmd"); rc=$?; fold_all "started rl $h\$" RL_LAUNCH <<< "$o"
