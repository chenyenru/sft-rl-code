#!/usr/bin/env bash
# Controller-side helper for the OLMicro parity prototype (a us-east5 slice claimed with claim_slot.py).
# Every remote command returns one short line; nothing is copied back from the VM. Code goes controller -> VM only.
# Multi-host slices (OLMICRO_HOSTS=N > 1, e.g. 8 for a v6e-32; default 1): stage, pipe, status, shall and rl run on
# every worker (gcloud --worker=all); each worker's lines are tagged '@@W HOSTNAME' and folded into one line by distinct
# hostname (STAGED/started only when N distinct workers report it and gcloud exits 0, else ..._FAIL and exit 1; status
# DONE only when N distinct workers are done, FAIL as soon as one fails); sh stays on worker 0; tools, setup, run and
# probe are single-host only. With one host every op runs exactly the old single-host commands.
#   remote.sh stage   CLAIM_JSON STAGE_DIR     stage the code bundle (patched + pristine MaxText, plugin, tools, patches);
#                                              the tarballs through the region's bucket (bundle_stage), else scp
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
#   remote.sh evalmh  CLAIM_JSON LABEL CKPT_ITEMS OUT_PREFIX DEADLINE_S   eval on all 8 workers of a v6e-32 (OLMICRO_HOSTS=8): stage, start mh_eval.py all (job evalmh)
#   remote.sh rl      CLAIM_JSON RUN NUM_BATCHES BUCKET DATA_PARQUET MAX_TARGET ACCELERATOR (v6e-8|v5p-8|v6e-32|v6e-64|v5p-16|v5p-32|v5p-64) [TASK [INIT]]   stage the label-budget RL files, start
#                                              rl_host.sh detached (job rl; needs setup-base and setup-vllm); TASK math (default), science or science-full;
#                                              INIT a parameter item in BUCKET to start from instead of the base (runs named *sftinit* only)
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
gscp() { timeout -k 30 1700 gcloud compute tpus tpu-vm scp --project=vision-mix --zone="$ZONE" --worker="$W" \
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
# Bundle staging through the region's bucket (user 2026-12-06 "Yes, build it"): the controller uploads at ~3 MB/s, so the
# stage tarballs (~113 MB) go from here to worker 0 at most once per content, and every worker pulls them from
# gs://BUCKET/olmicro-label-budget/bundles/KEY/ in its own region and checks each file's sha256. KEY = sha256 of the
# manifest, the sorted 'SHA256  NAME' lines of exactly the staged files. On a miss (every worker finds no MANIFEST)
# worker 0 checks its scp copy, installs it, uploads it create-only (an object already there must hold the same bytes),
# writes MANIFEST last and reads it back; then every worker pulls. Any failure (sha mismatch, bucket error, timeout)
# falls back to scp to every worker, as before; one host only skips that when the scp to its only worker itself failed
# (the fallback would repeat it), and keeps its checked copy when only the upload fails. A worker that holds a newer
# attempt (BUNDLE_SUPERSEDED) means another stage owns the slice: STAGE_FAIL src, no scp.
# Attempts: ATT is the controller's clock in ns. Under flock $B/src/.bundle.lock a worker records ATT in
# $B/src/.bundle-attempt only when it is newer than the one there, and renames files into src only while the record still
# names its ATT, so a late command of an older attempt never installs over a newer one (a record that is not a
# 1-18 digit number or a 19-digit one below 9e18 counts as none).
# Time: several hosts share OLMICRO_BUNDLE_BUDGET_S (default 600 s) of the driver's 1,800 s across the bucket legs, so the
# fallback keeps most of its time; one host's legs end by 1,140 s of the driver's 1,200 (its seed scp by 1,100), so a slow
# seed ends in STAGE_FAIL src instead of the driver's kill. Each attempt's $B/bundle-in/ATT is removed by that attempt;
# another attempt removes only ones older than 2 hours.
# OLMICRO_BUNDLE_BUCKET=0 skips the bucket.
bundle_bucket() {   # the same zone -> bucket map as the eval ops
  case $ZONE in us-east5-*) echo rebecca_east5;; europe-west4-*) echo rebecca_europe_west4;; us-central1-*) echo rebecca_central1;; *) return 1;; esac
}
gscp0() { timeout -k 30 "$1" gcloud compute tpus tpu-vm scp --project=vision-mix --zone="$ZONE" --worker=0 \
  --ssh-key-file="$KEY" --quiet "${@:2}"; }
bundle_leg() {   # CAP: seconds for the next leg, at most CAP and what is left before bundle_stage's dl; fails under 20 s
  local l=$((dl - SECONDS)); [ "$l" -lt "$1" ] || l=$1; [ "$l" -ge 20 ] || return 1; echo "$l"
}
# bundle_all STATUS (tagged output on stdin): exactly HOSTS status lines '@@W HOST BUNDLE_X ...' from HOSTS distinct
# hosts, each BUNDLE_STATUS
bundle_all() {
  local s; s=$(sed -nE 's/^[^@]*@@W ([^ ]+) (BUNDLE_[A-Z_]+)( .*)?$/\1 \2/p')
  [ "$(grep -c . <<< "$s")" -eq "$HOSTS" ] && [ "$(cut -d' ' -f1 <<< "$s" | sort -u | grep -c .)" -eq "$HOSTS" ] \
    && ! grep -qv " BUNDLE_$1\$" <<< "$s"
}
# bundle_stage FILE...: 0 when every worker holds every FILE in $B/src, sha256 checked; 1: scp them to every worker;
# 2: failed, and the scp must not run (it failed already, or a newer stage owns the slice)
bundle_stage() {
  [ "${OLMICRO_BUNDLE_BUCKET:-1}" = 1 ] || { echo "bundle: bucket off" >&2; return 1; }
  local bkt want key p pairs names urls att lock mark pull up o rc t f dl budget=${OLMICRO_BUNDLE_BUDGET_S:-600}
  [[ $budget =~ ^[1-9][0-9]{0,4}$ ]] || { echo "bundle: bad OLMICRO_BUNDLE_BUDGET_S $budget" >&2; return 1; }
  bkt=$(bundle_bucket) || { echo "bundle: no bucket for zone $ZONE" >&2; return 1; }
  if [ "$HOSTS" = 1 ]; then dl=1140; else dl=$((SECONDS + budget)); fi   # SECONDS counts from the script's start
  want=$(for f in "$@"; do
      n=${f##*/}; [[ -f $f && $n =~ ^[A-Za-z0-9._-]+$ && $n != MANIFEST ]] || exit 1
      h=$(sha256sum < "$f") || exit 1; h=${h%% *}; [[ $h =~ ^[0-9a-f]{64}$ ]] || exit 1
      printf '%s  %s\n' "$h" "$n"
    done | LC_ALL=C sort) || { echo "bundle: cannot hash the files" >&2; return 1; }
  [ "$(awk '{print $2}' <<< "$want" | sort -u | grep -c .)" -eq $# ] || { echo "bundle: duplicate file names" >&2; return 1; }
  key=$(printf '%s\n' "$want" | sha256sum); key=${key%% *}
  p=gs://$bkt/olmicro-label-budget/bundles/$key
  pairs=$(tr '\n' ' ' <<< "$want"); names=$(awk '{printf "%s ", $2}' <<< "$want"); urls=$(awk -v p="$p" '{printf "%s/%s ", p, $2}' <<< "$want")
  att=$(date +%s%N); [[ $att =~ ^[1-9][0-9]{18}$ ]] || { echo "bundle: no ns clock" >&2; return 1; }
  lock=$B/src/.bundle.lock
  mark="[ \"\$(cat $B/src/.bundle-attempt 2> /dev/null)\" = $att ]"
  # per worker: MANIFEST must equal the wanted bytes (a missing one is BUNDLE_ABSENT, any other read error BUNDLE_ERR);
  # download to this attempt's temp dir, check every sha256, then, under the lock and while this attempt is current,
  # rename the files into src
  pull="cd $B/src || { echo BUNDLE_BAD no src; exit 0; }; t=.bundle-dl-$att; rm -rf \$t; mkdir \$t || { echo BUNDLE_BAD mkdir; exit 0; }; \
    printf '%s  %s\n' $pairs > \$t/.want || { echo BUNDLE_BAD want; rm -rf \$t; exit 0; }; \
    gcloud storage cat $p/MANIFEST > \$t/.got 2> \$t/.err || { if grep -qE 'matched no objects|No URLs matched' \$t/.err; \
      then echo BUNDLE_ABSENT; else echo BUNDLE_ERR \$(tail -c 120 \$t/.err | tr '\n' ' '); fi; rm -rf \$t; exit 0; }; \
    cmp -s \$t/.got \$t/.want || { echo BUNDLE_BAD manifest differs; rm -rf \$t; exit 0; }; \
    gcloud storage cp $urls \$t/ > \$t/.err 2>&1 || { echo BUNDLE_BAD download \$(tail -c 120 \$t/.err | tr '\n' ' '); rm -rf \$t; exit 0; }; \
    (cd \$t && sha256sum -c --strict --quiet .want) > /dev/null 2>&1 || { echo BUNDLE_BAD sha256; rm -rf \$t; exit 0; }; \
    ( flock -w 60 9 || exit 3; $mark || exit 4; for f in $names; do mv -f \$t/\$f \$f || exit 5; done ) 9> $lock; r=\$?; \
    rm -rf \$t; [ \$r -ne 4 ] || { echo BUNDLE_SUPERSEDED; exit 0; }; [ \$r -eq 0 ] || { echo BUNDLE_BAD install \$r; exit 0; }; echo BUNDLE_OK"
  # hit: every worker records this attempt (if newer), removes bundle-in dirs older than 2 hours, and pulls
  if [ "$HOSTS" = 1 ]; then t=$(bundle_leg 90) || return 1; else t=$(bundle_leg 150) || return 1; fi
  o=$(T=$t tagged "( flock -w 60 9 || exit 3; c=\$(cat $B/src/.bundle-attempt 2> /dev/null); case \$c in ''|*[!0-9]*|9??????????????????|????????????????????*) c=0;; esac; \
    [ $att -gt \$c ] || exit 4; echo $att > $B/src/.bundle-attempt.tmp && mv -f $B/src/.bundle-attempt.tmp $B/src/.bundle-attempt || exit 5; \
    mkdir -p $B/bundle-in/$att || exit 6; { find $B/bundle-in -mindepth 1 -maxdepth 1 -mmin +120 -exec rm -rf {} + 2> /dev/null; true; } ) 9> $lock \
    || { r=\$?; [ \$r -eq 4 ] && echo BUNDLE_SUPERSEDED || echo BUNDLE_BAD attempt \$r; exit 0; }; $pull"); rc=$?
  if [ "$rc" -eq 0 ] && bundle_all OK <<< "$o"; then echo "bundle: hit ${key:0:12} on $HOSTS workers" >&2; return 0; fi
  if grep -qE '^[^@]*@@W [^ ]+ BUNDLE_SUPERSEDED$' <<< "$o"; then echo "bundle: a newer stage owns the slice" >&2; return 2; fi
  if ! { [ "$rc" -eq 0 ] && bundle_all ABSENT <<< "$o"; }; then   # seed only when every worker finds no MANIFEST
    echo "bundle: no hit (ssh rc $rc): $(grep -oE 'BUNDLE_[A-Z_]+.*' <<< "$o" | grep -vE '^BUNDLE_(OK|ABSENT)' | head -n 1 | cut -c1-160)" >&2
    return 1
  fi
  # miss: the files to worker 0 only (one host: the old transfer, 40 s kept for the install; several: an eighth of it)
  if [ "$HOSTS" = 1 ]; then
    dl=$((dl - 40)); t=$(bundle_leg 1700) || return 2; dl=$((dl + 40))
    gscp0 "$t" "$@" "$U@$TPU:$B/bundle-in/$att/" || { echo "bundle: scp to the only worker failed" >&2; return 2; }
  else
    t=$(bundle_leg 420) || return 1
    gscp0 "$t" "$@" "$U@$TPU:$B/bundle-in/$att/" || { echo "bundle: scp to worker 0 failed" >&2; return 1; }
  fi
  # worker 0: check the copy, install it in src (under the lock, while current), upload it create-only from the checked
  # copy (an existing object must have the same sha256), MANIFEST last, read back byte for byte
  up="cd $B/bundle-in/$att || { echo BUNDLE_BAD no bundle-in; exit 0; }; printf '%s  %s\n' $pairs > .want || { echo BUNDLE_BAD want; exit 0; }; \
    sha256sum -c --strict --quiet .want > /dev/null 2>&1 || { echo BUNDLE_BAD sha256 of the scp copy; cd $B && rm -rf bundle-in/$att; exit 0; }; \
    ( flock -w 60 9 || exit 3; $mark || exit 4; for f in $names; do cp \$f $B/src/.\$f.$att && mv -f $B/src/.\$f.$att $B/src/\$f || exit 5; done ) 9> $lock \
    || { r=\$?; [ \$r -eq 4 ] && echo BUNDLE_SUPERSEDED || echo BUNDLE_BAD install \$r; exit 0; }; \
    echo BUNDLE_LOCAL; export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False; \
    for f in $names; do if ! gcloud storage cp --if-generation-match=0 \$f $p/\$f > .err 2>&1; then rm -f .check; \
      gcloud storage cp $p/\$f .check > /dev/null 2>&1 && a=\$(sha256sum < .check) && b=\$(sha256sum < \$f) && [ \"\$a\" = \"\$b\" ] \
      || { echo BUNDLE_UPLOAD_FAIL \$f \$(tail -c 120 .err | tr '\n' ' '); exit 0; }; fi; done; \
    gcloud storage cp --if-generation-match=0 .want $p/MANIFEST > /dev/null 2>&1; \
    gcloud storage cat $p/MANIFEST > .got 2> /dev/null && cmp -s .got .want || { echo BUNDLE_UPLOAD_FAIL manifest; exit 0; }; \
    cd $B && rm -rf bundle-in/$att; echo BUNDLE_UPLOADED"
  if [ "$HOSTS" = 1 ]; then t=$(bundle_leg 150) || t=20; else t=$(bundle_leg 180) || return 1; fi
  o=$(T=$t WK=0 gssh "$up"); rc=$?
  if [ "$HOSTS" = 1 ] && grep -qx BUNDLE_LOCAL <<< "$o"; then   # the only worker holds the checked files
    echo "bundle: miss ${key:0:12} (ssh rc $rc); $(grep -m1 -oE '^BUNDLE_UPLOAD[A-Z_]*.*' <<< "$o" | cut -c1-160)" >&2; return 0
  fi
  grep -qx BUNDLE_SUPERSEDED <<< "$o" && { echo "bundle: a newer stage owns the slice" >&2; return 2; }
  [ "$rc" -eq 0 ] && grep -qx BUNDLE_UPLOADED <<< "$o" \
    || { echo "bundle: upload failed (ssh rc $rc): $(grep -m1 -oE '^BUNDLE_(BAD|UPLOAD_FAIL).*' <<< "$o" | cut -c1-160)" >&2; return 1; }
  t=$(bundle_leg 150) || return 1
  o=$(T=$t tagged "$pull"); rc=$?
  if [ "$rc" -eq 0 ] && bundle_all OK <<< "$o"; then echo "bundle: miss ${key:0:12} uploaded, pulled on $HOSTS workers" >&2; return 0; fi
  if grep -qE '^[^@]*@@W [^ ]+ BUNDLE_SUPERSEDED$' <<< "$o"; then echo "bundle: a newer stage owns the slice" >&2; return 2; fi
  echo "bundle: pull failed (ssh rc $rc): $(grep -oE 'BUNDLE_[A-Z_]+.*' <<< "$o" | grep -v '^BUNDLE_OK' | head -n 1 | cut -c1-160)" >&2
  return 1
}
case $op in
  tools|setup|run|probe)
    [ "$HOSTS" = 1 ] || { echo "$op is single-host only" >&2; exit 2; } ;;&
  stage)
    s=${1:?stage dir}
    gssh "mkdir -p $B/src $B/tools $B/work $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    srcs=("$s"/maxtext-patched.tar.gz "$s"/maxtext-d1e1677.tar.gz "$s"/olmicro-plugin.tar.gz "$s"/tunix.tar.gz
          "$HOME/grpo-gsm8k-20260912/tpu_inference-0.0.0.post2.tar.gz")
    bundle_stage "${srcs[@]}"; bs=$?   # 0 staged, 1 scp to every worker as before, 2 failed
    if [ "$bs" -ne 0 ]; then { [ "$bs" -eq 1 ] && gscp "${srcs[@]}" "$U@$TPU:$B/src/"; } || { echo STAGE_FAIL src; exit 1; }; fi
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
    case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; us-central1-*) bkt=rebecca_central1;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
    for u in "$ckpt" "$out"; do
      [[ $u == gs://$bkt/* && $u =~ ^[A-Za-z0-9_:/.=-]+$ ]] || { echo "STAGE_FAIL $u is not in gs://$bkt"; exit 1; }
    done
    lb=$repo/experiments/olmicro/label-budget
    # OLMICRO_EVAL_DATA (optional): a directory whose protocol.json and benchmarks.jsonl replace the math ones (the
    # science eval, label-budget/eval/build_science_protocol.py; user 2026-12-05). Unset: exactly the files as before.
    pf=$lb/eval/protocol.json; bf=$repo/experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl
    if [ -n "${OLMICRO_EVAL_DATA:-}" ]; then
      pf=$OLMICRO_EVAL_DATA/protocol.json; bf=$OLMICRO_EVAL_DATA/benchmarks.jsonl
      [ -f "$pf" ] && [ -f "$bf" ] || { echo "STAGE_FAIL OLMICRO_EVAL_DATA lacks protocol.json or benchmarks.jsonl"; exit 1; }
    fi
    files=("$lb/eval/olmicro_eval.py" "$here/step0_probe.py" "$here/parity.py" "$pf"
           "$bf" "$repo/data/prompts/shared_format.py"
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
    case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; us-central1-*) bkt=rebecca_central1;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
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
    case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; us-central1-*) bkt=rebecca_central1;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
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
  evalmh)
    # The OLMicro checkpoint eval on the 8 workers of a v6e-32 (label-budget/eval/mh_eval.py beside olmicro_eval.py: the
    # same protocol, one vLLM engine over all 32 chips; user 2026-12-06 'also build eval for v6e-32'). Needs
    # OLMICRO_HOSTS=8 and a v6e-32 claim. Same checks and staged files as eval (OLMICRO_EVAL_DATA too) plus mh_eval.py, on
    # every worker; its own host files (logs/evalmh.*), so it never mixes with eval or evalsplit on a host. The JAX/vLLM
    # compile cache lives in this region's bucket (olmicro-label-budget/xla-cache/evalmh), as the RL's does.
    label=${1:?label}; ckpt=${2:?checkpoint items}; out=${3:?output prefix}; deadline=${4:?deadline seconds}
    [[ $deadline =~ ^[0-9]+$ ]] || { echo "STAGE_FAIL bad deadline $deadline"; exit 1; }
    [ "$HOSTS" = 8 ] || { echo "STAGE_FAIL evalmh runs on the 8 workers of a v6e-32 (OLMICRO_HOSTS=8), got $HOSTS"; exit 1; }
    acc=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('accelerator',''))" "$claim")
    [ "$acc" = v6e-32 ] || { echo "STAGE_FAIL evalmh runs on a v6e-32, not '$acc'"; exit 1; }
    [[ $label =~ ^[A-Za-z0-9._-]+$ ]] || { echo "STAGE_FAIL bad label $label"; exit 1; }
    case $ZONE in us-east5-*) bkt=rebecca_east5;; europe-west4-*) bkt=rebecca_europe_west4;; us-central1-*) bkt=rebecca_central1;; *) echo "STAGE_FAIL no bucket for $ZONE"; exit 1;; esac
    for u in "$ckpt" "$out"; do
      [[ $u == gs://$bkt/* && $u =~ ^[A-Za-z0-9_:/.=-]+$ ]] || { echo "STAGE_FAIL $u is not in gs://$bkt"; exit 1; }
    done
    lb=$repo/experiments/olmicro/label-budget
    pf=$lb/eval/protocol.json; bf=$repo/experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl
    if [ -n "${OLMICRO_EVAL_DATA:-}" ]; then
      pf=$OLMICRO_EVAL_DATA/protocol.json; bf=$OLMICRO_EVAL_DATA/benchmarks.jsonl
      [ -f "$pf" ] && [ -f "$bf" ] || { echo "STAGE_FAIL OLMICRO_EVAL_DATA lacks protocol.json or benchmarks.jsonl"; exit 1; }
    fi
    files=("$lb/eval/olmicro_eval.py" "$here/step0_probe.py" "$here/parity.py" "$pf"
           "$bf" "$repo/data/prompts/shared_format.py"
           "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt" "$lb/eval/mh_eval.py")
    names="olmicro_eval.py step0_probe.py parity.py protocol.json benchmarks.jsonl shared_format.py chat_template.jinja shared_system_prompt.txt mh_eval.py"
    h=$(cat "${files[@]}" | sha256sum | cut -c1-16)
    d=$B/eval-data/mh-$h
    xla=gs://$bkt/olmicro-label-budget/xla-cache/evalmh
    gssh "mkdir -p $d $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
    gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
    # per worker: the lock first (fd 9, inherited by the eval's session, held until every eval process exits), then markers
    cmd="cd $B || exit 1; exec 9> logs/evalmh.lock; flock -n 9 || { echo ALREADY_RUNNING; exit 1; }; \
      got=\$(cd $d && cat $names | sha256sum | cut -c1-16); [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; \
      \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' \
      > logs/evalmh-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; rm -f logs/evalmh.done logs/evalmh.fail logs/evalmh.sid; \
      RUN_NAME=olmicro-evalmh-$label M_JAX_CACHE_DIR=$xla VLLM_XLA_CACHE_PATH=$xla OLMICRO_MAXTEXT=$B/src/maxtext \
      setsid nohup sh -c 'echo \$\$ > logs/evalmh.sid; rt/venv/bin/python $d/mh_eval.py all \
      $B/work/eval --maxtext $B/src/maxtext --data $d --ckpt $ckpt --label $label --out $out --deadline-s $deadline > logs/evalmh.log 2>&1 < /dev/null \
      && touch logs/evalmh.done || touch logs/evalmh.fail' > /dev/null 2>&1 < /dev/null & echo started evalmh $h"
    o=$(tagged "$cmd"); rc=$?; fold_all "started evalmh $h\$" EVALMH_LAUNCH <<< "$o"
    ;;
  rl|rl-stage|rl-staged)
    # rl-stage (user 2026-12-11 'Yes, cut it': startup overhead): the same staging as rl (files, prompts, data parquet to
    # rl-data/HASH on every worker, verified), without the launch. rl_driver.py runs it right after starting the host setup
    # pipeline, so the ~10 MB copy to 8 workers overlaps setup, then launches with rl-staged, which skips the copies when
    # every worker already holds the files. rl itself (older driver processes) copies and launches exactly as before.
    run=${1:?run name}; nb=${2:?num batches}; bucket=${3:?bucket}; data=${4:?data parquet}; maxlen=${5:?max target length}; layout=${6:?accelerator}
    task=${7:-math}
    case $task in math|science|science-full) ;; *) echo "STAGE_FAIL unknown RL task $task (math, science or science-full)"; exit 1;; esac
    # INIT (rl_driver.py --init-ckpt; user 2026-12-12 'have another that does Math B=20k but starting fro the finished SFT
    # checkpoint'): a parameter item inside this run's own bucket (no gs://, so never another region's) that rl_host.sh
    # loads instead of the converted base. Only a run named *sftinit* takes one, and every such run needs one. Without
    # it, the host command is exactly as before.
    init=${8:-}
    if [ -n "$init" ]; then
      [[ $init =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*$ && $init != *..* && $init != *//* ]] || { echo "STAGE_FAIL bad init checkpoint path $init"; exit 1; }
      # the item is read from BUCKET, so BUCKET must be the claimed TPU's own region's (Codex c20261212-120640)
      case ${ZONE%-*} in
        us-east5) want=rebecca_east5;; europe-west4) want=rebecca_europe_west4;; us-central1) want=rebecca_central1;;
        us-central2) want=rebecca_central2;; asia-northeast1) want=rebecca_asia_northeast1;; *) want=;;
      esac
      [ "$bucket" = "$want" ] || { echo "STAGE_FAIL init checkpoint in bucket $bucket, but the TPU is in $ZONE"; exit 1; }
    fi
    if [ -n "$init" ] && [[ $run != *sftinit* ]]; then echo "STAGE_FAIL init checkpoint for run $run, not named *sftinit*"; exit 1; fi
    if [ -z "$init" ] && [[ $run == *sftinit* ]]; then echo "STAGE_FAIL run $run needs an init checkpoint"; exit 1; fi
    # a science run's checkpoints (the bucket's olmicro-label-budget/rl/RUN) are never resumed with the math recipe
    [ "$task" != math ] || [[ $run != *science* ]] || { echo "STAGE_FAIL run $run names a science run; pass TASK science"; exit 1; }
    case $layout in v6e-8|v5p-8) need=1;; v6e-32) need=8;; v6e-64) need=16;; v5p-16) need=2;; v5p-32) need=4;; v5p-64) need=8;; *) echo "STAGE_FAIL no RL layout for $layout"; exit 1;; esac
    [ "$HOSTS" = "$need" ] || { echo "STAGE_FAIL $layout needs OLMICRO_HOSTS=$need, got $HOSTS"; exit 1; }
    lb=$repo/experiments/olmicro/label-budget
    # TASK science (rl_driver.py --task science; user 2026-12-06 "Mirror the science SFT"): recipe.yml and entry.py are
    # staged as rl/science_recipe.py derives them (reward file and function swapped, prompt cap 2,048 instead of 1,024),
    # and the science reward, its grader and the rules that selected the science SFT data are staged too (their imports
    # are checked on the host before the launch). TASK math (the default): exactly the files, names and host command as before.
    entry=$lb/rl/entry.py; recipe=$lb/rl/recipe.yml; extra=(); extra_names=""; sci_check=""; sci_env=""
    # TASK science-full (rl_driver.py --task science-full; user 2026-12-06 "also do full science sft and rl-zero"): the same
    # derivation with the full-science reward (reward_science_full.py, science_full_grade.py, verify_rules_full.py)
    if [ "$task" != math ]; then
      # its checkpoints must never share a math run's prefix, nor one task's another's (rl_driver.py checks the same)
      if [ "$task" = science ]; then
        [[ $run == *science* && $run != *science-full* ]] || { echo "STAGE_FAIL science run name $run lacks 'science' or names a science-full run"; exit 1; }
      else
        [[ $run == *science-full* ]] || { echo "STAGE_FAIL science-full run name $run lacks 'science-full'"; exit 1; }
      fi
      tmp=$(mktemp -d) || { echo "STAGE_FAIL mktemp"; exit 1; }
      trap 'rm -rf "$tmp"' EXIT
      entry=$tmp/entry.py; recipe=$tmp/recipe.yml
      python3 "$lb/rl/science_recipe.py" "$lb/rl" "$tmp" "$task" || { echo "STAGE_FAIL science recipe"; exit 1; }
      # the science prompt cap is science_recipe.PREFILL (2,048) and the response at most 16,384: MAX_TARGET 18,432
      # (forwarded as the validated decimal, so a leading zero cannot reach the YAML as an octal literal)
      m=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import science_recipe as r; v = int(sys.argv[2]) if sys.argv[2].isdigit() else 0; print(v) if r.PREFILL < v <= r.MAX_TARGET else sys.exit(1)" \
        "$lb/rl" "$maxlen") || { echo "STAGE_FAIL science max target $maxlen must be above 2,048 and at most 18,432"; exit 1; }
      maxlen=$m
      if [ "$task" = science ]; then
        extra=("$lb/rl/reward_science.py" "$lb/rl/science_grade.py" "$lb/rl/verify_rules_v6.py")
        extra_names=" reward_science.py science_grade.py verify_rules_v6.py"
      else
        extra=("$lb/rl/reward_science_full.py" "$lb/rl/science_full_grade.py" "$lb/rl/verify_rules_full.py")
        extra_names=" reward_science_full.py science_full_grade.py verify_rules_full.py"
      fi
      # the multi-host scheduler controls of label-budget/eval/mh_eval.py: one string-hash order on every host
      # (tpu-inference walks finished request ids as a set when it frees cache slots), no random vLLM request-id suffix,
      # no wall-clock prefill batching, so the 8 controllers of a v6e-32 schedule alike (Codex c20261206-012425); science
      # only, so the live math run's host command is unchanged
      sci_env="PYTHONHASHSEED=0 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 DP_SCHED_BATCH_PREFILL=0 "
    fi
    files=("$entry" "$lb/rl/layouts.py" "$repo/src/sftrl/hw/layouts/olmicro-2.7b-rl.json" "$recipe" "$lb/rl/process_data.py" "$lb/rl/reward.py"
           "$lb/rl/rl_host.sh" "$lb/runtime/prepare_base.sh" "$lb/runtime/convert_base.py" ${extra[@]+"${extra[@]}"})
    prompts=("$repo/data/prompts/shared_format.py" "$repo/data/prompts/chat_template.jinja" "$repo/data/prompts/shared_system_prompt.txt")
    h=$(cat "${files[@]}" "${prompts[@]}" "$data" | sha256sum | cut -c1-16) || { echo "STAGE_FAIL unreadable run files"; exit 1; }
    d=$B/rl-data/$h
    if [ "$task" = science ]; then   # the grader imports (verify_rules_v6: pyarrow, sympy; Math-Verify) in the host venv
      sci_check="(cd $d && OLMICRO_PROMPTS_DIR=$d/prompts JAX_PLATFORMS=cpu $B/rt/venv/bin/python -c 'import reward_science, science_grade, verify_rules_v6, pyarrow.parquet, sympy, math_verify') \
      >> logs/rl-deps.log 2>&1 || { echo DEPS_FAIL science imports; exit 1; }; "
    elif [ "$task" = science-full ]; then
      sci_check="(cd $d && OLMICRO_PROMPTS_DIR=$d/prompts JAX_PLATFORMS=cpu $B/rt/venv/bin/python -c 'import reward_science_full, science_full_grade, verify_rules_full, pyarrow.parquet, sympy, math_verify') \
      >> logs/rl-deps.log 2>&1 || { echo DEPS_FAIL science-full imports; exit 1; }; "
    fi
    names="entry.py layouts.py olmicro-2.7b-rl.json recipe.yml process_data.py reward.py rl_host.sh prepare_base.sh convert_base.py$extra_names"
    # every staged file, in this order, hashes to $h (the launch command below checks the same before starting)
    # (every file must read: a failed cat would still give a digest over what it did read; Codex c20261211-101127)
    have="set -o pipefail; cd $d 2>/dev/null && got=\$(cat $names prompts/shared_format.py prompts/chat_template.jinja \
      prompts/shared_system_prompt.txt data/train.parquet 2>/dev/null | sha256sum | cut -c1-16) && [ \"\$got\" = $h ] && echo HAVE $h"
    staged() {   # the files are already on every worker (an earlier rl-stage on this slice); 60 s at most, then copy
      if [ "$HOSTS" = 1 ]; then T=60 gssh "$have" 2>/dev/null | grep -qx "HAVE $h"
      else o=$(T=60 tagged "$have"); rc=$?; fold_all "HAVE $h\$" HAVE <<< "$o" > /dev/null; fi
    }
    already=0
    if [ "$op" = rl ] || ! staged; then   # rl: always copy (the launch path older drivers expect)
      gssh "mkdir -p $d/prompts $d/data $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }
      gscp "${files[@]}" "$U@$TPU:$d/" || { echo STAGE_FAIL files; exit 1; }
      gscp "${prompts[@]}" "$U@$TPU:$d/prompts/" || { echo STAGE_FAIL prompts; exit 1; }
      gscp "$data" "$U@$TPU:$d/data/train.parquet" || { echo STAGE_FAIL data; exit 1; }
    else
      already=1
      if [ "$op" = rl-staged ]; then gssh "mkdir -p $B/logs" >/dev/null || { echo STAGE_FAIL mkdir; exit 1; }; fi
    fi
    if [ "$op" = rl-stage ]; then   # verify on every worker and stop: no launch
      if [ "$already" = 1 ] || staged; then echo "PRESTAGED $h"; exit 0; fi
      echo "PRESTAGE_FAIL $h"; exit 1
    fi
    cmd="set -o pipefail; cd $d || exit 1; got=\$(cat $names prompts/shared_format.py prompts/chat_template.jinja prompts/shared_system_prompt.txt \
      data/train.parquet | sha256sum | cut -c1-16) || { echo STAGE_MISMATCH unreadable; exit 1; }; \
      [ \"\$got\" = $h ] || { echo STAGE_MISMATCH \$got; exit 1; }; cd $B || exit 1; \
      pgrep -f '^bash [^ ]*rl_host.sh' > /dev/null && { echo ALREADY_RUNNING; exit 1; }; \
      \$HOME/.local/bin/uv pip install --python rt/venv/bin/python 'math-verify[antlr4_9_3]==0.9.0' 'wandb==0.28.0' \
      > logs/rl-deps.log 2>&1 || { echo DEPS_FAIL; exit 1; }; ${sci_check}rm -f logs/rl.done logs/rl.fail; \
      (${sci_env}BUCKET=$bucket RUN_NAME=$run NUM_BATCHES=$nb MAX_TARGET=$maxlen ${init:+INIT_CKPT=$init }REVISION=7a7826f1f95306b8e8f11da69a4ae6905dceab89 LAYOUT=$layout \
      HOSTS=$HOSTS setsid nohup bash $d/rl_host.sh $d > logs/rl.log 2>&1 < /dev/null && touch logs/rl.done || touch logs/rl.fail) \
      > /dev/null 2>&1 < /dev/null & echo started rl $h"
    if [ "$HOSTS" = 1 ]; then gssh "$cmd"; else o=$(tagged "$cmd"); rc=$?; fold_all "started rl $h\$" RL_LAUNCH <<< "$o"; fi
    ;;
  *) echo "unknown op $op" >&2; exit 2;;
esac
