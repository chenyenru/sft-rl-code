#!/usr/bin/env bash
# Launch label-budget/eval/score_eval.py (teacher-forced entropy, opening entropy, self-perplexity and KL from base of a
# finished OLMicro eval; user 2026-12-13) on every worker of a claimed slice. A separate script so that remote.sh, which
# live drivers run all the time, stays byte-identical; status, shall and the kill go through remote.sh's generic ops
# (`remote.sh status CLAIM score`, `remote.sh shall CLAIM CMD`).
#   remote_score.sh CLAIM_JSON LABEL EVAL_PREFIX DEADLINE_S MAX_SCORE_TOKENS
# OLMICRO_HOSTS=8 with a v6e-32 claim (one multi-controller JAX job over 32 chips), or unset/1 with a v6e-8 or v5p-8.
# Needs remote.sh stage and the setup-base + setup-vllm pipeline (MaxText, tunix) on every worker first.
# EVAL_PREFIX: gs://BUCKET/olmicro-label-budget/eval/<sha12>[-v6e32]/LABEL in the bucket of the slice's region; the job
# reads it and writes only the sibling .../eval-metrics/<sha12>[-v6e32]/LABEL/ (samples-*.jsonl.gz, scores.json).
# Staged: the eval's files (olmicro_eval.py, step0_probe.py, parity.py, protocol.json, benchmarks.jsonl, the three prompt
# files; OLMICRO_EVAL_DATA swaps in the science protocol and benchmarks, as for remote.sh eval/evalmh) plus
# score_eval.py, into ~/olmicro-parity/eval-data/score-HASH. Host files: logs/score.{lock,sid,log,done,fail}, work/score.
# Prints 'started score HASH' (several hosts: '... on N workers'), else a STAGE_FAIL / ..._FAIL line, exit 1.
set -Euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
claim=${1:?claim json}; label=${2:?label}; prefix=${3:?eval prefix}; deadline=${4:?deadline seconds}; maxs=${5:?max score tokens}
read -r TPU ZONE < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'])" "$claim")
KEY=/home/chenyenru/.ssh/google_compute_engine
U=rebecca
B=/home/$U/olmicro-parity
HOSTS=${OLMICRO_HOSTS:-1}
case $HOSTS in 1) W=0;; 8) W=all;; *) echo "STAGE_FAIL score runs on 1 host or the 8 of a v6e-32, not OLMICRO_HOSTS=$HOSTS"; exit 1;; esac
gssh() { timeout -k 30 "${T:-300}" gcloud compute tpus tpu-vm ssh "$U@$TPU" --project=vision-mix --zone="$ZONE" --worker="$W" \
  --ssh-key-file="$KEY" --quiet --command="$1"; }
gscp() { timeout -k 30 1700 gcloud compute tpus tpu-vm scp --project=vision-mix --zone="$ZONE" --worker="$W" \
  --ssh-key-file="$KEY" --quiet "$@"; }
# remote.sh's tagged / fold_all: every worker's lines tagged '@@W HOSTNAME'; success needs HOSTS distinct workers
tagged() { gssh "( $1 ) 2>&1 | sed \"s/^/@@W \$(hostname) /\""; }
fold_all() {
  local out ok n; out=$(grep -oE '@@W [^ ]+ .*')
  ok=$(awk -v p="^$1" '{h=$2; $1=""; $2=""; sub(/^  /, ""); if ($0 ~ p) print h "\t" $0}' <<< "$out")
  n=$(cut -f1 <<< "$ok" | grep -v '^$' | sort -u | grep -c .)
  if [ "$n" -eq "$HOSTS" ] && [ "$rc" -eq 0 ]; then echo "$(head -n 1 <<< "$ok" | cut -f2-) on $n workers"; return 0; fi
  echo "${2}_FAIL $n of $HOSTS workers (ssh rc $rc): $(awk -v p="^$1" '{$1=""; h=$2; $2=""; sub(/^  /, ""); if ($0 !~ p) {print h ": " $0; exit}}' <<< "$out" | cut -c1-200)"
  return 1
}
[[ $deadline =~ ^[1-9][0-9]{0,6}$ ]] || { echo "STAGE_FAIL bad deadline $deadline"; exit 1; }
[[ $maxs =~ ^[1-9][0-9]{0,5}$ ]] && [ "$maxs" -le 1048576 ] || { echo "STAGE_FAIL bad max score tokens $maxs"; exit 1; }
[[ $label =~ ^[A-Za-z0-9._-]+$ ]] || { echo "STAGE_FAIL bad label $label"; exit 1; }
acc=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('accelerator',''))" "$claim")
case $HOSTS:$acc in 8:v6e-32|1:v6e-8|1:v5p-8) ;; *) echo "STAGE_FAIL score with OLMICRO_HOSTS=$HOSTS does not run on '$acc'"; exit 1;; esac
case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; us-central1-*) bkt=rebecca_central1;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
tail=${prefix#"gs://$bkt/olmicro-label-budget/eval/"}
[[ $prefix =~ ^[A-Za-z0-9_:/.=-]+$ && $prefix == "gs://$bkt/olmicro-label-budget/eval/$tail" \
   && $tail =~ ^[0-9a-f]{12}(-v6e32)?/[A-Za-z0-9._-]+$ && ${tail#*/} == "$label" ]] \
  || { echo "STAGE_FAIL $prefix is not gs://$bkt/olmicro-label-budget/eval/<sha12>[-v6e32]/$label"; exit 1; }
lb=$repo/experiments/olmicro/label-budget
pf=$lb/eval/protocol.json; bf=$repo/experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl
if [ -n "${OLMICRO_EVAL_DATA:-}" ]; then
  pf=$OLMICRO_EVAL_DATA/protocol.json; bf=$OLMICRO_EVAL_DATA/benchmarks.jsonl
  [ -f "$pf" ] && [ -f "$bf" ] || { echo "STAGE_FAIL OLMICRO_EVAL_DATA lacks protocol.json or benchmarks.jsonl"; exit 1; }
fi
files=("$lb/eval/olmicro_eval.py" "$here/step0_probe.py" "$here/parity.py" "$pf"
       "$bf" "$repo/data/prompts/shared_format.py"
       "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt" "$lb/eval/score_eval.py")
names="olmicro_eval.py step0_probe.py parity.py protocol.json benchmarks.jsonl shared_format.py chat_template.jinja shared_system_prompt.txt score_eval.py"
h=$(set -o pipefail; cat "${files[@]}" | sha256sum | cut -c1-16) || { echo "STAGE_FAIL unreadable files"; exit 1; }
d=$B/eval-data/score-$h
xla=gs://$bkt/olmicro-label-budget/xla-cache/score
gssh "mkdir -p $d $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
# per worker: the lock first (fd 9, inherited by the job's session, held until every score process exits), the staged
# files checked, then markers; the job runs detached in its own session (id in logs/score.sid)
cmd="cd $B || exit 1; exec 9> logs/score.lock; flock -n 9 || { echo ALREADY_RUNNING; exit 1; }; \
  got=\$(cd $d && cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; \
  rm -f logs/score.done logs/score.fail logs/score.sid; \
  RUN_NAME=olmicro-score-$label M_JAX_CACHE_DIR=$xla OLMICRO_MAXTEXT=$B/src/maxtext \
  setsid nohup sh -c 'echo \$\$ > logs/score.sid; rt/venv/bin/python $d/score_eval.py all \
  $B/work/score --maxtext $B/src/maxtext --data $d --label $label --prefix $prefix --hosts $HOSTS \
  --max-score-tokens $maxs --deadline-s $deadline > logs/score.log 2>&1 < /dev/null \
  && touch logs/score.done || touch logs/score.fail' > /dev/null 2>&1 < /dev/null & echo started score $h"
if [ "$HOSTS" = 1 ]; then
  o=$(gssh "$cmd"); rc=$?; echo "$o" | tail -n 1; [ "$rc" -eq 0 ] && grep -q "^started score $h\$" <<< "$o"
else
  o=$(tagged "$cmd"); rc=$?; fold_all "started score $h\$" SCORE_LAUNCH <<< "$o"
fi
