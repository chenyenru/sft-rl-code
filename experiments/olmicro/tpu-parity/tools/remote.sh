#!/usr/bin/env bash
# Controller-side helper for the OLMicro parity prototype (a us-east5 slice claimed with claim_slot.py).
# Every remote command returns one short line; nothing is copied back from the VM. Code goes controller -> VM only.
# Multi-host slices (OLMICRO_HOSTS=N > 1, e.g. 8 for a v6e-32; default 1): stage, pipe, status, shall and rl run on
# every worker (gcloud --worker=all); each worker's lines are tagged '@@W HOSTNAME' and folded into one line by distinct
# hostname (STAGED/started only when N distinct workers report it and gcloud exits 0, else ..._FAIL and exit 1; status
# DONE only when N distinct workers are done, FAIL as soon as one fails); sh stays on worker 0; tools, setup, run and
# probe are single-host only. With one host every op runs exactly the old single-host commands.
#   remote.sh stage   CLAIM_JSON STAGE_DIR     scp the code bundle (patched + pristine MaxText, plugin, tools, patches)
#   remote.sh tools   CLAIM_JSON               re-copy parity.py and host_setup.sh only
#   remote.sh setup   CLAIM_JSON PHASE         start host_setup.sh PHASE (base|vllm) detached (job setup-PHASE)
#   remote.sh pipe    CLAIM_JSON STEP...       start tools/pipeline.sh STEP... detached (job pipeline)
#   remote.sh run     CLAIM_JSON NAME CMD...   start `parity.py CMD...` detached as job NAME
#   remote.sh status  CLAIM_JSON NAME          one line: DONE/FAIL/running + the log's last line
#   remote.sh sh      CLAIM_JSON 'command'     run a short command on worker 0, print its last line
#   remote.sh shall   CLAIM_JSON 'command'     run a short command on every worker, print '@@W HOST <its last line>' each
#   remote.sh probe   CLAIM_JSON               stage step0_probe.py + its inputs, install math-verify, start the OLMicro-2.7B
#                                              step-0 prompt probe detached (job probe; needs setup-base and setup-vllm)
#   remote.sh eval    CLAIM_JSON LABEL CKPT_ITEMS OUT_PREFIX DEADLINE_S   stage label-budget/eval + inputs, start olmicro_eval.py all detached (job eval; one host)
#   remote.sh rl      CLAIM_JSON RUN NUM_BATCHES BUCKET DATA_PARQUET MAX_TARGET ACCELERATOR (v6e-8|v5p-8|v6e-32|v6e-64)   stage the label-budget RL files, start
#                                              rl_host.sh detached (job rl; needs setup-base and setup-vllm)
set -Euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
op=${1:?op}; claim=${2:?claim json}; shift 2
read -r TPU ZONE < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'])" "$claim")
KEY=/home/chenyenru/.ssh/google_compute_engine
U=rebecca
B=/home/$U/olmicro-parity
HOSTS=${OLMICRO_HOSTS:-1}
case $HOSTS in 1) W=0;; [2-9]|[1-9][0-9]) W=all;; *) echo "bad OLMICRO_HOSTS=$HOSTS" >&2; exit 2;; esac
gssh() { timeout -k 30 "${T:-300}" gcloud compute tpus tpu-vm ssh "$U@$TPU" --project=vision-mix --zone="$ZONE" --worker="${WK:-$W}" \
  --ssh-key-file="$KEY" --quiet --command="$1"; }
gscp() { timeout -k 30 900 gcloud compute tpus tpu-vm scp --project=vision-mix --zone="$ZONE" --worker="$W" \
  --ssh-key-file="$KEY" --quiet "$@"; }
# tagged CMD: CMD on every worker, each output line prefixed '@@W HOSTNAME '; callers keep gcloud's exit status in rc:
#   o=$(tagged "$cmd"); rc=$?; fold_all PATTERN WHAT <<< "$o"
tagged() { gssh "( $1 ) 2>&1 | sed \"s/^/@@W \$(hostname) /\""; }
# fold_all PATTERN WHAT (tagged output on stdin, rc set): when HOSTS distinct workers printed a line matching ^PATTERN and
# gcloud exited 0, print the first such line + ' on N workers'; else print WHAT_FAIL with the first other line, exit 1
fold_all() {
  local out ok n; out=$(grep -oE '@@W [^ ]+ .*')
  ok=$(awk -v p="^$1" '{h=$2; $1=""; $2=""; sub(/^  /, ""); if ($0 ~ p) print h "\t" $0}' <<< "$out")
  n=$(cut -f1 <<< "$ok" | grep -v '^$' | sort -u | grep -c .)
  if [ "$n" -eq "$HOSTS" ] && [ "$rc" -eq 0 ]; then echo "$(head -n 1 <<< "$ok" | cut -f2-) on $n workers"; return 0; fi
  echo "${2}_FAIL $n of $HOSTS workers (ssh rc $rc): $(awk -v p="^$1" '{$1=""; h=$2; $2=""; sub(/^  /, ""); if ($0 !~ p) {print h ": " $0; exit}}' <<< "$out" | cut -c1-200)"
  return 1
}
case $op in
  tools|setup|run|probe)
    [ "$HOSTS" = 1 ] || { echo "$op is single-host only" >&2; exit 2; } ;;&
  stage)
    s=${1:?stage dir}
    gssh "mkdir -p $B/src $B/tools $B/work $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    gscp "$s"/maxtext-patched.tar.gz "$s"/maxtext-d1e1677.tar.gz "$s"/olmicro-plugin.tar.gz "$s"/tunix.tar.gz \
      "$HOME/grpo-gsm8k-20260912/tpu_inference-0.0.0.post2.tar.gz" "$U@$TPU:$B/src/" || { echo STAGE_FAIL src; exit 1; }
    gscp "$here"/parity.py "$here"/host_setup.sh "$here"/pipeline.sh "$U@$TPU:$B/tools/" || { echo STAGE_FAIL tools; exit 1; }
    gscp "$repo"/patches/tpu_inference.py "$U@$TPU:$B/src/tpu_inference_patch.py" || { echo STAGE_FAIL patch; exit 1; }
    # a new bundle invalidates earlier step results: clear every done/fail marker
    cmd="set -e; rm -f $B/logs/*.done $B/logs/*.fail; cd $B/src; for t in maxtext:maxtext-patched maxtext-d1e1677:maxtext-d1e1677 olmicro-plugin:olmicro-plugin tunix:tunix; do \
      d=\${t%%:*}; f=\${t##*:}.tar.gz; rm -rf \$d; mkdir -p \$d; tar xzf \$f -C \$d; done; mkdir -p patches; \
      mv -f tpu_inference_patch.py patches/tpu_inference.py; h=\$(sha256sum $B/tools/parity.py | cut -c1-12); \
      test \${#h} -eq 12 || exit 1; echo STAGED \$(du -sh $B/src | cut -f1) \$h"
    if [ "$HOSTS" = 1 ]; then gssh "$cmd" | tail -1
    else   # every worker staged, and all hold the same parity.py
      o=$(tagged "$cmd"); rc=$?
      line=$(fold_all 'STAGED [^ ]+ [0-9a-f]{12}$' STAGE <<< "$o") || { echo "$line"; exit 1; }
      hs=$(grep -oE 'STAGED [^ ]+ [0-9a-f]{12}$' <<< "$o" | awk '{print $3}' | sort -u | grep -c .)
      [ "$hs" -eq 1 ] || { echo "STAGE_FAIL workers hold $hs different parity.py"; exit 1; }
      echo "${line% on * workers}"   # the driver reads exactly 'STAGED SIZE HASH'
    fi
    ;;
  tools)
    # re-copy only the tools (after a fix), leaving the staged code trees and the venv alone
    gscp "$here"/parity.py "$here"/host_setup.sh "$here"/pipeline.sh "$U@$TPU:$B/tools/"
    gssh "h=\$(sha256sum $B/tools/parity.py $B/tools/host_setup.sh $B/tools/pipeline.sh) && echo TOOLS \$(echo \"\$h\" | cut -c1-12 | tr '\n' ' ')" | tail -1
    ;;
  setup)
    phase=${1:?phase}
    case $phase in base|vllm) ;; *) echo "unknown setup phase $phase" >&2; exit 2;; esac
    # same done/fail markers as `run`, so `status CLAIM setup-PHASE` works
    gssh "cd $B || exit 1; rm -f logs/setup-$phase.done logs/setup-$phase.fail; (setsid nohup bash tools/host_setup.sh $phase \
      > logs/setup-$phase.log 2>&1 < /dev/null && touch logs/setup-$phase.done || touch logs/setup-$phase.fail) \
      > /dev/null 2>&1 < /dev/null & echo started setup-$phase"
    ;;
  run)
    name=${1:?name}; shift
    gssh "cd $B || exit 1; rm -f logs/$name.done logs/$name.fail; (OLMICRO_MAXTEXT=$B/src/maxtext setsid nohup rt/venv/bin/python \
      tools/parity.py $* > logs/$name.log 2>&1 < /dev/null && touch logs/$name.done || touch logs/$name.fail) \
      > /dev/null 2>&1 < /dev/null & echo started $name"
    ;;
  pipe)
    # pipeline.sh STEP... detached; progress in logs/pipeline.log (`status CLAIM pipeline` shows its tail)
    [ $# -gt 0 ] || { echo "pipe needs at least one step" >&2; exit 2; }
    for st in "$@"; do case $st in setup-base|setup-vllm|m0|m0-diag|m1-fetch|m1|m2) ;; *) echo "unknown step $st" >&2; exit 2;; esac; done
    cmd="cd $B || exit 1; mkdir -p logs; rm -f logs/pipeline.done logs/pipeline.fail; (setsid nohup bash tools/pipeline.sh $* \
      >> logs/pipeline.log 2>&1 < /dev/null && touch logs/pipeline.done || touch logs/pipeline.fail) > /dev/null 2>&1 < /dev/null & \
      echo started pipeline $*"
    if [ "$HOSTS" = 1 ]; then gssh "$cmd"; else o=$(tagged "$cmd"); rc=$?; fold_all 'started pipeline' PIPE <<< "$o"; fi
    ;;
  status)
    name=${1:?name}
    if [ "$HOSTS" = 1 ]; then
      T=120 gssh "cd $B/logs || { echo NOT_STAGED; exit 1; }; s=running; test -e $name.done && s=DONE; test -e $name.fail && s=FAIL; \
      echo \"\$s: \$(tail -c 400 $name.log 2>/dev/null | tr '\n' ' ' | tail -c 300)\""
    else   # one line per worker, folded: any FAIL/NOT_STAGED wins, DONE needs every worker
      out=$(T=150 gssh "h=\$(hostname); cd $B/logs 2>/dev/null || { echo \"@@W \$h NOT_STAGED:\"; exit 0; }; s=running; test -e $name.done && s=DONE; \
        test -e $name.fail && s=FAIL; echo \"@@W \$h \$s: \$(tail -c 400 $name.log 2>/dev/null | tr '\n' ' ' | tail -c 300)\""); rc=$?
      ws=$(grep -oE '@@W [^ ]+ (DONE|FAIL|running|NOT_STAGED):.*' <<< "$out" | awk '{last[$2]=$0} END {for (h in last) print last[h]}' | sort)
      n=$(grep -c . <<< "$ws"); nd=$(grep -cE '^@@W [^ ]+ DONE:' <<< "$ws")
      bad=$(grep -m1 -E '^@@W [^ ]+ (FAIL|NOT_STAGED):' <<< "$ws")
      if [ -n "$bad" ]; then read -r _ h rest <<< "$bad"; echo "${rest%%:*}: worker $h:${rest#*:}"
      elif [ "$rc" -ne 0 ]; then echo "running: ssh rc $rc ($n of $HOSTS workers answered, $nd done)"
      elif [ "$nd" -eq "$HOSTS" ]; then echo "DONE: all $HOSTS workers;$(head -n 1 <<< "$ws" | cut -d: -f2-)"
      elif [ "$n" -lt "$HOSTS" ]; then echo "running: $n of $HOSTS workers answered ($nd done)"
      else echo "running: $nd of $HOSTS done;$(grep -m1 -E '^@@W [^ ]+ running:' <<< "$ws" | cut -d: -f2-)"; fi
    fi
    ;;
  sh)
    WK=0 gssh "${1:?command}" | tail -1
    ;;
  shall)   # exit status: gcloud's (non-zero when any worker's ssh failed)
    o=$(tagged "( ${1:?command} ) 2>&1 | tail -n 1"); rc=$?
    grep -oE '@@W [^ ]+ .*' <<< "$o"; exit "$rc"
    ;;
  probe)
    # each launch reads its own input directory, named by the hash of all six staged files
    files=(experiments/olmicro/tpu-parity/tools/step0_probe.py experiments/olmicro/tpu-parity/tools/parity.py
           data/prompts/shared_format.py data/prompts/chat_template.jinja data/prompts/shared_system_prompt.txt
           experiments/gemma4-e4b/openr1-sftrl/rl/census/benchmarks.jsonl)
    h=$(cd "$repo" && cat "${files[@]}" | sha256sum | cut -c1-16)
    d=$B/probe-data/$h
    gssh "mkdir -p $d $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    gscp "$repo/${files[0]}" "$repo/${files[1]}" "$repo/${files[2]}" "$repo/${files[3]}" "$repo/${files[4]}" \
      "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
    gscp "$repo/${files[5]}" "$U@$TPU:$d/census.jsonl" || { echo STAGE_FAIL census; exit 1; }
    gssh "cd $B || exit 1; pgrep -f '^rt/venv/bin/python [^ ]*step0_probe.py all' > /dev/null && { echo ALREADY_RUNNING; exit 1; }; got=\$(cd $d && cat step0_probe.py parity.py shared_format.py chat_template.jinja \
      shared_system_prompt.txt census.jsonl | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; \
      \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' \
      > logs/probe-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/probe.done logs/probe.fail; \
      (OLMICRO_MAXTEXT=$B/src/maxtext setsid nohup rt/venv/bin/python $d/step0_probe.py all $B/work/probe \
      --maxtext $B/src/maxtext --data $d > logs/probe.log 2>&1 < /dev/null && touch logs/probe.done || touch logs/probe.fail) \
      > /dev/null 2>&1 < /dev/null & echo started probe $h"
    ;;
  eval)
    # OLMicro checkpoint eval (label-budget/eval/olmicro_eval.py, protocol.json): one host; CKPT and OUT must be in the
    # bucket of the VM's region (evals may run anywhere, but nothing is copied across regions)
    label=${1:?label}; ckpt=${2:?checkpoint items}; out=${3:?output prefix}; deadline=${4:?deadline seconds}
    [[ $deadline =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad deadline $deadline"; exit 1; }
    [ "$HOSTS" = 1 ] || { echo "STAGE_FAIL eval runs on one host"; exit 1; }
    acc=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('accelerator',''))" "$claim")
    case $acc in v6e-8|v5p-8) ;; *) echo "STAGE_FAIL eval runs on a single-host v6e-8/v5p-8, not '$acc'"; exit 1;; esac
    [[ $label =~ ^[A-Za-z0-9._-]+$ ]] || { echo "STAGE_FAIL bad label $label"; exit 1; }
    case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
    for u in "$ckpt" "$out"; do
      [[ $u == gs://$bkt/* && $u =~ ^[A-Za-z0-9_:/.=-]+$ ]] || { echo "STAGE_FAIL $u is not in gs://$bkt"; exit 1; }
    done
    lb=$repo/experiments/olmicro/label-budget
    files=("$lb/eval/olmicro_eval.py" "$here/step0_probe.py" "$here/parity.py" "$lb/eval/protocol.json"
           "$repo/experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl" "$repo/data/prompts/shared_format.py"
           "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt")
    names="olmicro_eval.py step0_probe.py parity.py protocol.json benchmarks.jsonl shared_format.py chat_template.jinja shared_system_prompt.txt"
    h=$(cat "${files[@]}" | sha256sum | cut -c1-16)
    d=$B/eval-data/$h
    gssh "mkdir -p $d $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
    # the lock first (fd 9, inherited by the eval's session, so it is held until every eval process exits), then markers
    gssh "cd $B || exit 1; exec 9> logs/eval.lock; flock -n 9 || { echo ALREADY_RUNNING; exit 1; }; \
      got=\$(cd $d && cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; \
      \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' \
      > logs/eval-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/eval.done logs/eval.fail logs/eval.sid; \
      OLMICRO_MAXTEXT=$B/src/maxtext setsid nohup sh -c 'echo \$\$ > logs/eval.sid; rt/venv/bin/python $d/olmicro_eval.py all \
      $B/work/eval --maxtext $B/src/maxtext --data $d --ckpt $ckpt --label $label --out $out --deadline-s $deadline > logs/eval.log 2>&1 < /dev/null \
      && touch logs/eval.done || touch logs/eval.fail' > /dev/null 2>&1 < /dev/null & echo started eval $h"
    ;;
  evalsplit)
    # one region's part of a cross-region split eval (label-budget/eval/split_eval.py beside olmicro_eval.py, same key and
    # prefix layout; user 2026-12-04 'Yes, merge results'). Same checks as eval; its own host files (logs/evalsplit.*,
    # split-skip.txt, split-done.txt) so it never mixes with the eval case on a host. SKIP: shards committed in the
    # other region ('-' for none), written to logs/split-skip.txt before the launch.
    label=${1:?label}; ckpt=${2:?checkpoint items}; out=${3:?output prefix}; deadline=${4:?deadline seconds}
    order=${5:?shard order}; skip=${6:?skip list or -}
    [[ $deadline =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad deadline $deadline"; exit 1; }
    [[ $order =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "STAGE_FAIL bad order $order"; exit 1; }
    [[ $skip == - || $skip =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "STAGE_FAIL bad skip $skip"; exit 1; }
    [ "$HOSTS" = 1 ] || { echo "STAGE_FAIL eval runs on one host"; exit 1; }
    acc=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('accelerator',''))" "$claim")
    case $acc in v6e-8|v5p-8) ;; *) echo "STAGE_FAIL eval runs on a single-host v6e-8/v5p-8, not '$acc'"; exit 1;; esac
    [[ $label =~ ^[A-Za-z0-9._-]+$ ]] || { echo "STAGE_FAIL bad label $label"; exit 1; }
    case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
    for u in "$ckpt" "$out"; do
      [[ $u == gs://$bkt/* && $u =~ ^[A-Za-z0-9_:/.=-]+$ ]] || { echo "STAGE_FAIL $u is not in gs://$bkt"; exit 1; }
    done
    lb=$repo/experiments/olmicro/label-budget
    files=("$lb/eval/olmicro_eval.py" "$here/step0_probe.py" "$here/parity.py" "$lb/eval/protocol.json"
           "$repo/experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl" "$repo/data/prompts/shared_format.py"
           "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt" "$lb/eval/split_eval.py")
    names="olmicro_eval.py step0_probe.py parity.py protocol.json benchmarks.jsonl shared_format.py chat_template.jinja shared_system_prompt.txt split_eval.py"
    h=$(cat "${files[@]}" | sha256sum | cut -c1-16)
    d=$B/eval-data/split-$h
    gssh "mkdir -p $d $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
    gssh "cd $B || exit 1; exec 9> logs/evalsplit.lock; flock -n 9 || { echo ALREADY_RUNNING; exit 1; }; \
      got=\$(cd $d && cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; \
      \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' \
      > logs/evalsplit-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/evalsplit.done logs/evalsplit.fail logs/evalsplit.sid logs/split-done.txt; \
      echo $skip > logs/split-skip.txt.tmp && mv logs/split-skip.txt.tmp logs/split-skip.txt || { echo STAGE_FAIL skip; exit 1; }; \
      OLMICRO_MAXTEXT=$B/src/maxtext setsid nohup sh -c 'echo \$\$ > logs/evalsplit.sid; rt/venv/bin/python $d/split_eval.py all \
      $B/work/eval --maxtext $B/src/maxtext --data $d --ckpt $ckpt --label $label --out $out --order $order \
      --skip-file $B/logs/split-skip.txt --done-file $B/logs/split-done.txt --deadline-s $deadline > logs/evalsplit.log 2>&1 < /dev/null \
      && touch logs/evalsplit.done || touch logs/evalsplit.fail' > /dev/null 2>&1 < /dev/null & echo started evalsplit $h"
    ;;
  hfsplit)
    # evalsplit for a Hugging Face chat model (label-budget/eval/hf_split_eval.py, protocol-qwen25-7b-instruct.json staged
    # as protocol.json; user 2026-12-04 'also do eval on qwen2.5-7b-instruct'). CKPT is hf:REPO@REVISION: the host
    # downloads the weights from Hugging Face (read-only, no token); OUT must be in the bucket of the VM's region. Same host
    # files as evalsplit (logs/evalsplit.*, split-skip.txt, split-done.txt), so status, the skip/done exchange, the counts
    # fetch and the evalsplit kill all apply unchanged; the evalsplit lock keeps the two from running at once on a host.
    label=${1:?label}; ckpt=${2:?hf:REPO@REVISION}; out=${3:?output prefix}; deadline=${4:?deadline seconds}
    order=${5:?shard order}; skip=${6:?skip list or -}
    [[ $deadline =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad deadline $deadline"; exit 1; }
    [[ $order =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "STAGE_FAIL bad order $order"; exit 1; }
    [[ $skip == - || $skip =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "STAGE_FAIL bad skip $skip"; exit 1; }
    [ "$HOSTS" = 1 ] || { echo "STAGE_FAIL eval runs on one host"; exit 1; }
    acc=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('accelerator',''))" "$claim")
    case $acc in v6e-8|v5p-8) ;; *) echo "STAGE_FAIL eval runs on a single-host v6e-8/v5p-8, not '$acc'"; exit 1;; esac
    [[ $label =~ ^[A-Za-z0-9._-]+$ ]] || { echo "STAGE_FAIL bad label $label"; exit 1; }
    [[ $ckpt =~ ^hf:[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@[0-9a-f]{40}$ ]] || { echo "STAGE_FAIL bad hf model $ckpt"; exit 1; }
    case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
    [[ $out == gs://$bkt/* && $out =~ ^[A-Za-z0-9_:/.=-]+$ ]] || { echo "STAGE_FAIL $out is not in gs://$bkt"; exit 1; }
    lb=$repo/experiments/olmicro/label-budget
    files=("$lb/eval/olmicro_eval.py" "$here/step0_probe.py" "$here/parity.py"
           "$repo/experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl" "$repo/data/prompts/shared_format.py"
           "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt" "$lb/eval/split_eval.py"
           "$lb/eval/hf_split_eval.py")
    proto=$lb/eval/protocol-qwen25-7b-instruct.json
    names="olmicro_eval.py step0_probe.py parity.py benchmarks.jsonl shared_format.py chat_template.jinja shared_system_prompt.txt split_eval.py hf_split_eval.py protocol.json"
    h=$(cat "${files[@]}" "$proto" | sha256sum | cut -c1-16)
    d=$B/eval-data/hfsplit-$h
    gssh "mkdir -p $d $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
    gscp "$proto" "$U@$TPU:$d/protocol.json" || { echo STAGE_FAIL protocol; exit 1; }
    gssh "cd $B || exit 1; exec 9> logs/evalsplit.lock; flock -n 9 || { echo ALREADY_RUNNING; exit 1; }; \
      got=\$(cd $d && cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; \
      \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' \
      > logs/evalsplit-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/evalsplit.done logs/evalsplit.fail logs/evalsplit.sid logs/split-done.txt; \
      echo $skip > logs/split-skip.txt.tmp && mv logs/split-skip.txt.tmp logs/split-skip.txt || { echo STAGE_FAIL skip; exit 1; }; \
      OLMICRO_MAXTEXT=$B/src/maxtext setsid nohup sh -c 'echo \$\$ > logs/evalsplit.sid; rt/venv/bin/python $d/hf_split_eval.py all \
      $B/work/eval --maxtext $B/src/maxtext --data $d --ckpt $ckpt --label $label --out $out --order $order \
      --skip-file $B/logs/split-skip.txt --done-file $B/logs/split-done.txt --deadline-s $deadline > logs/evalsplit.log 2>&1 < /dev/null \
      && touch logs/evalsplit.done || touch logs/evalsplit.fail' > /dev/null 2>&1 < /dev/null & echo started hfsplit $h"
    ;;
  rl)
    run=${1:?run name}; nb=${2:?num batches}; bucket=${3:?bucket}; data=${4:?data parquet}; maxlen=${5:?max target length}; layout=${6:?accelerator}
    case $layout in v6e-8|v5p-8) need=1;; v6e-32) need=8;; v6e-64) need=16;; *) echo "STAGE_FAIL no RL layout for $layout"; exit 1;; esac
    [ "$HOSTS" = "$need" ] || { echo "STAGE_FAIL $layout needs OLMICRO_HOSTS=$need, got $HOSTS"; exit 1; }
    lb=$repo/experiments/olmicro/label-budget
    files=("$lb/rl/entry.py" "$lb/rl/layouts.py" "$repo/src/sftrl/hw/layouts/olmicro-2.7b-rl.json" "$lb/rl/recipe.yml" "$lb/rl/process_data.py" "$lb/rl/reward.py"
           "$lb/rl/rl_host.sh" "$lb/runtime/prepare_base.sh" "$lb/runtime/convert_base.py")
    pkg=("$repo/src/sftrl/__init__.py")
    hw=("$repo/src/sftrl/hw/__init__.py" "$repo/src/sftrl/hw/accelerators.py" "$repo/src/sftrl/hw/layout.py"
        "$repo/src/sftrl/hw/maxtext.py" "$repo/src/sftrl/hw/models.py" "$repo/src/sftrl/hw/rl_view.py"
        "$repo/src/sftrl/hw/store.py" "$repo/src/sftrl/hw/validate.py")   # sftrl.hw for layouts.py (SWITCH_PLAN step 3)
    prompts=("$repo/data/prompts/shared_format.py" "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt")
    h=$(cat "${files[@]}" "${pkg[@]}" "${hw[@]}" "${prompts[@]}" "$data" | sha256sum | cut -c1-16)
    d=$B/rl-data/$h
    gssh "mkdir -p $d/prompts $d/data $d/sftrl/hw $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
    gscp "${pkg[@]}" "$U@$TPU:$d/sftrl/" || { echo STAGE_FAIL sftrl; exit 1; }
    gscp "${hw[@]}" "$U@$TPU:$d/sftrl/hw/" || { echo STAGE_FAIL sftrl/hw; exit 1; }
    gscp "${prompts[@]}" "$U@$TPU:$d/prompts/" || { echo STAGE_FAIL prompts; exit 1; }
    gscp "$data" "$U@$TPU:$d/data/train.parquet" || { echo STAGE_FAIL data; exit 1; }
    names="entry.py layouts.py olmicro-2.7b-rl.json recipe.yml process_data.py reward.py rl_host.sh prepare_base.sh convert_base.py \
      sftrl/__init__.py sftrl/hw/__init__.py sftrl/hw/accelerators.py sftrl/hw/layout.py sftrl/hw/maxtext.py sftrl/hw/models.py sftrl/hw/rl_view.py sftrl/hw/store.py sftrl/hw/validate.py"
    cmd="cd $d || exit 1; got=\$(cat $names prompts/shared_format.py prompts/chat_template.jinja prompts/shared_system_prompt.txt \
      data/train.parquet | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; cd $B || exit 1; \
      pgrep -f '^bash [^ ]*rl_host.sh' > /dev/null && { echo ALREADY_RUNNING; exit 1; }; \
      \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' 'wandb==0.28.0' \
      > logs/rl-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/rl.done logs/rl.fail; \
      (BUCKET=$bucket RUN_NAME=$run NUM_BATCHES=$nb MAX_TARGET=$maxlen REVISION=7a7826f1f95306b8e8f11da69a4ae6905dceab89 LAYOUT=$layout \
      HOSTS=$HOSTS setsid nohup bash $d/rl_host.sh $d > logs/rl.log 2>&1 < /dev/null && touch logs/rl.done || touch logs/rl.fail) \
      > /dev/null 2>&1 < /dev/null & echo started rl $h"
    if [ "$HOSTS" = 1 ]; then gssh "$cmd"; else o=$(tagged "$cmd"); rc=$?; fold_all "started rl $h\$" RL_LAUNCH <<< "$o"; fi
    ;;
  *) echo "unknown op $op" >&2; exit 2;;
esac
