#!/usr/bin/env bash
# Controller-side helper for the Vero stage-0 gate on a claimed multi-host slice (v5p-32, v6e-32 or v6e-64: 4, 8 or 16
# workers; us-east5 or us-central1): the stage-0 counterpart of rl/zero/remote_rl.sh. Everything the driver sends to a slice goes through
# this file; tpu-parity's remote.sh is not used (its host_setup.sh and pipeline.sh are staged as files and run by the
# `setup` step). Code and inputs go controller -> VM only. Every reply is capped on the worker before it crosses SSH
# (at most two lines of 1,600 characters per worker) and nothing is copied back. No Cloud Storage call is made here:
# bucket work happens in s0_host.sh on the VM, in the VM's region.
# On a worker: ~/vero-s0/files/HASH/ (the staged file set), ~/vero-s0/runs/RUN/{logs,work} (one run's own files) and
# ~/vero-s0/runtime (the venv and code trees the setup step builds).
#
#   remote_s0.sh probe  CLAIM_JSON CHIPS_PER_WORKER      slice_probe.sh on every worker, before anything is staged
#                                                        -> '@@W HOST CHIPS_IDLE | CHIPS_BUSY ... | PROBE_ERROR ...'
#   remote_s0.sh stage  CLAIM_JSON TAR HASH              copy the staged file set (driver.py build_stage: one tar with
#                                                        MANIFEST.sha256; the stage-0 files and the runtime bundle) to
#                                                        every worker, unpack it into ~/vero-s0/files/HASH and check
#                                                        every file's sha256 there -> S0_STAGED HASH on N workers.
#                                                        The tar goes to worker 0 only, which puts it in the zone's
#                                                        bucket (gs://BUCKET/vero-s0/stage/, create-once); the other
#                                                        workers pull it in-region. Skipped when the bucket has it.
#   remote_s0.sh run    CLAIM_JSON STEP all|w0 HASH ATTEMPT S0_RUN=run S0_BUCKET=bucket [S0_NAME=value ...]
#                                                        start `s0_host.sh STEP` detached on every worker or on worker
#                                                        0, with the given environment (S0_BUCKET must be the zone's);
#                                                        ATTEMPT names this launch's log and markers
#                                                        -> started STEP HASH ATTEMPT [on N workers]
#   remote_s0.sh status CLAIM_JSON STEP all|w0 RUN ATTEMPT   DONE: | FAIL: | running: | NOT_STAGED: + that launch's last
#                                                        S0_ line (all: DONE needs every worker, one FAIL is enough)
#   remote_s0.sh lines  CLAIM_JSON STEP all|w0 RUN ATTEMPT   '@@W HOST <that launch's final S0_DONE / S0_FAIL line, or S0_NONE>'
#   remote_s0.sh record CLAIM_JSON HASH RUN BUCKET STEP KEY ATTEMPT   worker 0 stores that launch's S0_DONE line in the
#                                                        bucket (create-once) -> S0_RECORDED step= key= state=
#   remote_s0.sh state  CLAIM_JSON HASH RUN BUCKET [NAME]  worker 0: S0_STATE run=RUN objs=...  (or the stored line NAME)
#   remote_s0.sh stop   CLAIM_JSON RUN                   slice_stop.sh on every worker: end what THIS run started there
#                                                        -> '@@W HOST KILLED | STILL_RUNNING n'
# env: S0_HOSTS = TPU workers of the slice (from the driver's accelerator table; there is no default)
set -Euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
op=${1:?op}; claim=${2:?claim json}; shift 2
read -r TPU ZONE < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'])" "$claim")
[[ ${TPU:-} =~ ^[a-z0-9-]+$ && ${ZONE:-} =~ ^[a-z0-9-]+$ ]] || { echo "S0_REMOTE_FAIL unreadable claim $claim"; exit 1; }
KEY=/home/chenyenru/.ssh/google_compute_engine
U=rebecca
S=${S0_REMOTE_ROOT:-/home/$U/vero-s0}   # S0_REMOTE_ROOT: test_stage0.py only (its stand-in for the workers)
[[ $S =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "S0_REMOTE_FAIL the remote root has characters a shell would split"; exit 1; }
HOSTS=${S0_HOSTS:?S0_HOSTS: the workers of the slice}
[[ $HOSTS =~ ^[1-9][0-9]?$ ]] || { echo "S0_REMOTE_FAIL bad S0_HOSTS=$HOSTS"; exit 1; }
# the zone's own bucket (the host checks it again from the metadata server before any bucket call)
case $ZONE in us-east5-*) ZONE_BUCKET=rebecca_east5;; us-central1-*) ZONE_BUCKET=rebecca_central1;;
  *) echo "S0_REMOTE_FAIL stage 0 runs in us-east5 or us-central1, not $ZONE"; exit 1;; esac
gssh() { timeout -k 30 "${T:-300}" gcloud compute tpus tpu-vm ssh "$U@$TPU" --project=vision-mix --zone="$ZONE" --worker="${WK:-all}" \
  --ssh-key-file="$KEY" --quiet --command="$1"; }
gscp() { timeout -k 30 900 gcloud compute tpus tpu-vm scp --project=vision-mix --zone="$ZONE" --worker="${WK:-all}" \
  --ssh-key-file="$KEY" --quiet "$@"; }
# What a worker may send back for one call: its last two lines, 1,600 characters each (16 workers: about 51 KB at most).
CAP="tail -n 2 | cut -c1-1600"
# tagged CMD: CMD on the chosen workers, each output line prefixed '@@W HOSTNAME '; callers keep gcloud's status in rc
tagged() { gssh "( $1 ) 2>&1 | $CAP | sed \"s/^/@@W \$(hostname) /\""; }
# one CMD: on worker 0, its last line (the exit status is ssh's, not CMD's: callers read the line)
one() { WK=0 gssh "( $1 ) 2>&1 | $CAP" | tail -n 1; }
# inline FILE ARG...: a command that runs a local script on the worker from text on the command line (base64), for the
# two scripts that must work before anything is staged
inline() { local f=$1; shift; echo "echo $(base64 -w0 "$here/$f") | base64 -d | bash -s -- $*"; }
# fold_all PATTERN WHAT (as in remote.sh; tagged output on stdin, rc set): HOSTS distinct workers printed ^PATTERN and
# gcloud exited 0 -> the line + ' on N workers'; else WHAT_FAIL with the first other line, exit 1
fold_all() {
  local out ok n; out=$(grep -oE '@@W [^ ]+ .*')
  ok=$(awk -v p="^$1" '{h=$2; $1=""; $2=""; sub(/^  /, ""); if ($0 ~ p) print h "\t" $0}' <<< "$out")
  n=$(cut -f1 <<< "$ok" | grep -v '^$' | sort -u | grep -c .)
  if [ "$n" -eq "$HOSTS" ] && [ "$rc" -eq 0 ]; then echo "$(head -n 1 <<< "$ok" | cut -f2-) on $n workers"; return 0; fi
  echo "${2}_FAIL $n of $HOSTS workers (ssh rc $rc): $(awk -v p="^$1" '{$1=""; h=$2; $2=""; sub(/^  /, ""); if ($0 !~ p) {print h ": " $0; exit}}' <<< "$out" | cut -c1-200)"
  return 1
}
scope_ok() { case $1 in all|w0) ;; *) echo "S0_REMOTE_FAIL scope '$1' is not all or w0"; exit 2;; esac; }
name_ok() { [[ $1 =~ ^[a-z][a-z0-9_]*$ && $2 =~ ^[A-Za-z0-9._-]+$ ]] || { echo "S0_REMOTE_FAIL bad step '$1' or run '$2'"; exit 2; }; }
attempt_ok() { [[ $1 =~ ^[A-Za-z0-9._-]+$ ]] || { echo "S0_REMOTE_FAIL bad attempt '$1'"; exit 2; }; }

case $op in
  probe)
    n=${1:?chips per worker}
    [[ $n =~ ^[1-9][0-9]?$ ]] || { echo "S0_REMOTE_FAIL bad chip count"; exit 2; }
    o=$(T=180 tagged "$(inline slice_probe.sh "$n")"); rc=$?
    grep -oE '@@W [^ ]+ .*' <<< "$o"; exit "$rc"
    ;;
  stop)
    run=${1:?run}
    name_ok stop "$run"
    o=$(T=150 tagged "$(inline slice_stop.sh "$run" "$S")"); rc=$?
    grep -oE '@@W [^ ]+ .*' <<< "$o"; exit "$rc"
    ;;
  stage)
    tar=${1:?tar}; h=${2:?hash}
    [[ $h =~ ^[0-9a-f]{16}$ ]] || { echo "S0_STAGE_FAIL bad hash $h"; exit 1; }
    [ -f "$tar" ] || { echo "S0_STAGE_FAIL missing $tar"; exit 1; }
    [ "$(tar xOf "$tar" MANIFEST.sha256 2> /dev/null | sha256sum | cut -c1-16)" = "$h" ] \
      || { echo "S0_STAGE_FAIL $tar is not the file set $h"; exit 1; }
    gssh "mkdir -p $S/files $S/runs 2>&1 | $CAP" > /dev/null || { echo S0_STAGE_FAIL mkdir; exit 1; }
    # The controller's uplink is slow (about 3 MB/s, shared by every claim staging at once), so the tar crosses it at
    # most once per region: worker 0 receives it and puts it in the zone's bucket (create-once, named by the tar's
    # sha256), and every worker pulls it from there inside the region. A later claim in the same region finds the
    # object and copies nothing from here. Each worker checks the VM's zone against the bucket before any bucket call
    # (as s0_host.sh does) and the sha256 of the whole tar after the copy.
    ts=$(sha256sum "$tar" | cut -c1-64)
    obj="gs://$ZONE_BUCKET/vero-s0/stage/s0-files-$h-${ts:0:16}.tar"
    zchk="z=\$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) || { echo S0_STAGE_ZONE unreadable; exit 1; }; \
      z=\${z##*/}; case \$z in us-east5-*) want=rebecca_east5;; us-central1-*) want=rebecca_central1;; *) want=none;; esac; \
      [ \"\$want\" = $ZONE_BUCKET ] || { echo S0_STAGE_ZONE \$z; exit 1; }"
    have=$(one "$zchk; gcloud storage objects describe $obj > /dev/null 2>&1 && echo S0_OBJ_HAVE || echo S0_OBJ_MISSING")
    case $have in
      S0_OBJ_HAVE) ;;
      S0_OBJ_MISSING)
        WK=0 gscp "$tar" "$U@$TPU:$S/files/s0-files-$h.tar.up" || { echo S0_STAGE_FAIL scp to worker 0; exit 1; }
        up=$(T=600 one "$zchk; cd $S/files || exit 1; [ \"\$(sha256sum s0-files-$h.tar.up | cut -c1-64)\" = $ts ] || { echo S0_STAGE_MISMATCH upload; exit 1; }; \
          gcloud storage cp --if-generation-match=0 s0-files-$h.tar.up $obj > up-$h.err 2>&1 \
            || gcloud storage objects describe $obj > /dev/null 2>&1 || { echo S0_STAGE_FAIL bucket upload; exit 1; }; rm -f up-$h.err; echo S0_UPLOADED")
        [ "$up" = S0_UPLOADED ] || { echo "S0_STAGE_FAIL ${up:-bucket upload: no reply}"; exit 1; };;
      *) echo "S0_STAGE_FAIL ${have:-bucket check: no reply}"; exit 1;;
    esac
    # every worker: the tar from the bucket (worker 0 keeps the copy it received when it is intact), checked whole
    pull="$zchk; cd $S/files || exit 1; \
      if [ -f s0-files-$h.tar.up ] && [ \"\$(sha256sum s0-files-$h.tar.up | cut -c1-64)\" = $ts ]; then mv s0-files-$h.tar.up s0-files-$h.tar; \
      else rm -f s0-files-$h.tar.up s0-files-$h.tar.part; gcloud storage cp $obj s0-files-$h.tar.part > pull-$h.err 2>&1 || { echo S0_STAGE_MISMATCH pull; exit 1; }; \
        [ \"\$(sha256sum s0-files-$h.tar.part | cut -c1-64)\" = $ts ] || { echo S0_STAGE_MISMATCH pulled; exit 1; }; mv s0-files-$h.tar.part s0-files-$h.tar; fi; rm -f pull-$h.err"
    # unpack beside the target, check the manifest's own hash and every file against it, then put it in place (an
    # existing, intact copy of the same set is kept: a step may be reading it). tar's and sha256sum's own messages stay
    # on the worker (a full disk would print one per file); one short line comes back.
    cmd="$pull; cd $S/files || exit 1; rm -rf $h.tmp; mkdir $h.tmp && tar xf s0-files-$h.tar -C $h.tmp 2> $h.err && cd $h.tmp || { echo S0_STAGE_MISMATCH untar; exit 1; }; \
      got=\$(sha256sum MANIFEST.sha256 | cut -c1-16); [ \"\$got\" = $h ] || { echo S0_STAGE_MISMATCH manifest \$got; exit 1; }; \
      sha256sum -c --strict --quiet MANIFEST.sha256 > /dev/null 2>&1 || { echo S0_STAGE_MISMATCH files; exit 1; }; cd ..; \
      if [ -d $h ] && (cd $h && sha256sum -c --strict --quiet MANIFEST.sha256 > /dev/null 2>&1) && cmp -s $h/MANIFEST.sha256 $h.tmp/MANIFEST.sha256; \
      then rm -rf $h.tmp; else rm -rf $h; mv $h.tmp $h || { echo S0_STAGE_MISMATCH move; exit 1; }; fi; rm -f s0-files-$h.tar $h.err; echo S0_STAGED $h"
    o=$(T=600 tagged "$cmd"); rc=$?; fold_all "S0_STAGED $h\$" S0_STAGE <<< "$o"
    ;;
  run)
    step=${1:?step}; scope=${2:?all|w0}; h=${3:?hash}; attempt=${4:?attempt}; shift 4
    scope_ok "$scope"; attempt_ok "$attempt"
    [[ $h =~ ^[0-9a-f]{16}$ ]] || { echo "S0_LAUNCH_FAIL bad hash"; exit 1; }
    envs="S0_ATTEMPT=$attempt "; bucket=''; run=''
    for kv in "$@"; do
      [[ $kv =~ ^S0_[A-Z0-9_]+=[A-Za-z0-9._:/=-]*$ ]] || { echo "S0_LAUNCH_FAIL bad environment '$kv'"; exit 1; }
      [[ $kv != S0_ATTEMPT=* ]] || { echo "S0_LAUNCH_FAIL bad environment '$kv' (the attempt is an argument)"; exit 1; }
      envs+="$kv "
      case $kv in S0_BUCKET=*) bucket=${kv#S0_BUCKET=};; S0_RUN=*) run=${kv#S0_RUN=};; esac
    done
    name_ok "$step" "$run"
    [ "$bucket" = "$ZONE_BUCKET" ] || { echo "S0_LAUNCH_FAIL bucket '$bucket' is not $ZONE's ($ZONE_BUCKET)"; exit 1; }
    # The lock (fd 9) is inherited by the step's session and held until its last process exits. The log and the
    # .sid/.done/.fail markers carry the attempt id, so nothing an earlier launch left can be read as this one's.
    # The step starts in the run's own directory as the leader of a new session, whose id goes into <attempt>.sid;
    # everything it starts stays in that session. slice_stop.sh finds a run's processes by those recorded sessions
    # and by the run's directory, never by a command name.
    f=logs/$step.$attempt
    cmd="[ \"\$(sha256sum $S/files/$h/MANIFEST.sha256 2> /dev/null | cut -c1-16)\" = $h ] || { echo NOT_STAGED $h; exit 1; }; \
      mkdir -p $S/runs/$run/logs && cd $S/runs/$run || { echo NOT_STAGED; exit 1; }; \
      exec 9> logs/$step.lock; flock -n 9 || { echo ALREADY_RUNNING $step; exit 1; }; \
      [ ! -e $f.log ] || { echo ALREADY_LAUNCHED $step $attempt; exit 1; }; \
      : > $f.log || { echo NOT_STAGED log; exit 1; }; \
      (${envs}setsid nohup sh -c 'echo \$\$ > $f.sid; exec bash $S/files/$h/s0_host.sh $step' > $f.log 2>&1 < /dev/null \
      && touch $f.done || touch $f.fail) > /dev/null 2>&1 < /dev/null & echo started $step $h $attempt"
    if [ "$scope" = all ]; then o=$(tagged "$cmd"); rc=$?; fold_all "started $step $h $attempt\$" S0_LAUNCH <<< "$o"
    else one "$cmd"; fi
    ;;
  status)
    step=${1:?step}; scope=${2:?all|w0}; run=${3:?run}; attempt=${4:?attempt}
    scope_ok "$scope"; name_ok "$step" "$run"; attempt_ok "$attempt"
    f=$step.$attempt
    q="s=running; test -e $f.done && s=DONE; test -e $f.fail && s=FAIL; test -e $f.log || s=NOT_STAGED; \
      l=\$(grep -aE '^S0_(PHASE|DONE|FAIL) ' $f.log 2> /dev/null | tail -n 1 | LC_ALL=C tr -cd '\\40-\\176' | cut -c1-300)"
    if [ "$scope" = w0 ]; then
      T=120 one "cd $S/runs/$run/logs 2> /dev/null || { echo NOT_STAGED:; exit 0; }; $q; echo \"\$s: \$l\""
    else   # one line per worker, folded: any FAIL/NOT_STAGED wins, DONE needs every worker (worker 0's line is shown)
      out=$(T=150 gssh "h=\$(hostname); cd $S/runs/$run/logs 2> /dev/null || { echo \"@@W \$h NOT_STAGED:\"; exit 0; }; $q; echo \"@@W \$h \$s: \$l\" | $CAP"); rc=$?
      ws=$(grep -oE '@@W [^ ]+ (DONE|FAIL|running|NOT_STAGED):.*' <<< "$out" | awk '{last[$2]=$0} END {for (h in last) print last[h]}' | sort)
      n=$(grep -c . <<< "$ws"); nd=$(grep -cE '^@@W [^ ]+ DONE:' <<< "$ws")
      bad=$(grep -m1 -E '^@@W [^ ]+ (FAIL|NOT_STAGED):' <<< "$ws")
      if [ -n "$bad" ]; then read -r _ h rest <<< "$bad"; echo "${rest%%:*}: worker $h:${rest#*:}"
      elif [ "$rc" -ne 0 ]; then echo "running: ssh rc $rc ($n of $HOSTS workers answered, $nd done)"
      elif [ "$nd" -eq "$HOSTS" ]; then echo "DONE: all $HOSTS workers;$(grep -m1 -E '^@@W [^ ]+-w-0 DONE:' <<< "$ws" | cut -d: -f2-)"
      elif [ "$n" -lt "$HOSTS" ]; then echo "running: $n of $HOSTS workers answered ($nd done)"
      else echo "running: $nd of $HOSTS done;$(grep -m1 -E '^@@W [^ ]+ running:' <<< "$ws" | cut -d: -f2-)"; fi
    fi
    ;;
  lines)
    step=${1:?step}; scope=${2:?all|w0}; run=${3:?run}; attempt=${4:?attempt}
    scope_ok "$scope"; name_ok "$step" "$run"; attempt_ok "$attempt"
    q="l=\$(grep -aE '^S0_(DONE|FAIL) step=$step( |\$)' $S/runs/$run/logs/$step.$attempt.log 2> /dev/null | tail -n 1 | LC_ALL=C tr -cd '\\40-\\176' | cut -c1-1500); echo \"\${l:-S0_NONE}\""
    if [ "$scope" = all ]; then o=$(T=180 tagged "$q"); rc=$?; else o=$(T=180 WK=0 tagged "$q"); rc=$?; fi
    grep -oE '@@W [^ ]+ .*' <<< "$o"; exit "$rc"
    ;;
  record)
    # after the driver has seen S0_DONE from every worker of the step: worker 0 stores that launch's line, create-once
    h=${1:?hash}; run=${2:?run}; bucket=${3:?bucket}; step=${4:?step}; key=${5:?key}; attempt=${6:?attempt}
    name_ok "$step" "$run"; attempt_ok "$attempt"
    [[ $h =~ ^[0-9a-f]{16}$ && $key =~ ^[0-9a-f]{12}$ ]] || { echo "S0_RECORD_FAIL bad hash or key"; exit 1; }
    [ "$bucket" = "$ZONE_BUCKET" ] || { echo "S0_RECORD_FAIL bucket '$bucket' is not $ZONE's ($ZONE_BUCKET)"; exit 1; }
    T=180 one "S0_RUN=$run S0_BUCKET=$bucket bash $S/files/$h/s0_host.sh record $step $key $attempt"
    ;;
  state)
    h=${1:?hash}; run=${2:?run}; bucket=${3:?bucket}; name=${4:-}
    [[ $h =~ ^[0-9a-f]{16}$ && $run =~ ^[A-Za-z0-9._-]+$ ]] || { echo "S0_STATE_FAIL bad hash or run"; exit 1; }
    [ "$bucket" = "$ZONE_BUCKET" ] || { echo "S0_STATE_FAIL bucket '$bucket' is not $ZONE's ($ZONE_BUCKET)"; exit 1; }
    sub=state
    if [ -n "$name" ]; then
      [[ $name =~ ^[a-z0-9_]+-[0-9a-f]{12}$ ]] || { echo "S0_STATE_FAIL bad name"; exit 1; }
      sub="state-line $name"
    fi
    T=180 one "S0_RUN=$run S0_BUCKET=$bucket bash $S/files/$h/s0_host.sh $sub"
    ;;
  *) echo "unknown op $op" >&2; exit 2;;
esac
