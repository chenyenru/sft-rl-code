#!/usr/bin/env bash
# Controller-side helper for the Vero stage-0 gate on a claimed multi-host slice (v5p-32, v6e-32 or v6e-64: 4, 8 or 16
# workers; us-east5 or us-central1): the stage-0 counterpart of rl/zero/remote_rl.sh. Everything the driver sends to a slice goes through
# this file; tpu-parity's remote.sh is not used (its host_setup.sh and pipeline.sh are staged as files and run by the
# `setup` step). Code and inputs go controller -> VM only. Every reply is capped on the worker before it crosses SSH
# (at most two lines of 1,600 characters per worker) and nothing is copied back. No Cloud Storage call is made from the
# controller: bucket work happens on the VM, in the VM's region (s0_host.sh, and the staged tar's copy into and out of
# the zone's bucket, sent over SSH by `stage`).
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
#                                                        (The form an earlier driver uses; a driver of this version
#                                                        stages in two parts with the four calls below.)
#   Split staging, one remote call per sub-operation so that the driver asks Jobman before each. PART is `bundle` (the
#   runtime bundle: large, rarely changed; driver.py build_split_stage: BUNDLE.sha256 + bundle/...) or `code` (the
#   stage-0 files: small; MANIFEST.sha256, which lists the bundle's files too, + everything else). Each part is one
#   object in the zone's bucket, gs://BUCKET/vero-s0/stage/s0-PART-HASH-<16 hex of the tar's sha256>.tar, create-once.
#   CALL names this staging call's own directory on the workers (~/vero-s0/files/.stage-CALL).
#   remote_s0.sh stage-check  CLAIM_JSON PART TAR HASH CALL   worker 0: is the part's object in the bucket
#                                                        -> S0_OBJ_HAVE | S0_OBJ_MISSING (only "not found" is a miss)
#   remote_s0.sh stage-send   CLAIM_JSON PART TAR HASH CALL   the tar to worker 0 (scp) -> S0_SENT PART HASH
#   remote_s0.sh stage-upload CLAIM_JSON PART TAR HASH CALL RUN ATTEMPT   worker 0 uploads it create-once
#                                                        -> S0_UPLOADED PART HASH
#   remote_s0.sh stage-pull   CLAIM_JSON CODE_TAR CODE_HASH BUNDLE_TAR BUNDLE_HASH CALL RUN ATTEMPT   every worker:
#                                                        the bundle into ~/vero-s0/bundles/BUNDLE_HASH (kept when an
#                                                        intact copy is there: a code change pulls only the code part),
#                                                        the code into ~/vero-s0/files/CODE_HASH with `bundle` linked to
#                                                        it, every file checked -> S0_STAGED CODE_HASH on N workers
#   stage-upload and stage-pull run on the worker as the leader of a session of their own, recorded in the run's logs
#   as stage-<op>.ATTEMPT.sid (number and start time) like a step launch: the stop finds and ends them, and one whose
#   stop marker exists does not start.
#   remote_s0.sh run    CLAIM_JSON STEP all|w0 HASH ATTEMPT S0_RUN=run S0_BUCKET=bucket [S0_NAME=value ...]
#                                                        start `s0_host.sh STEP` detached on every worker or on worker
#                                                        0, with the given environment (S0_BUCKET must be the zone's);
#                                                        ATTEMPT names this launch's log and markers
#                                                        -> started STEP HASH ATTEMPT [on N workers]
#   remote_s0.sh status CLAIM_JSON STEP all|w0 RUN ATTEMPT   DONE: | FAIL: | DEAD: | running: | NOT_STAGED: + that launch's
#                                                        last S0_ line (all: DONE needs every worker, one FAIL is enough).
#                                                        DEAD: no result and the launch's dispatcher is no longer running
#   remote_s0.sh lines  CLAIM_JSON STEP all|w0 RUN ATTEMPT   '@@W HOST <that launch's final S0_DONE / S0_FAIL line, or S0_NONE>'
#   remote_s0.sh record CLAIM_JSON HASH RUN BUCKET STEP KEY ATTEMPT   worker 0 stores that launch's S0_DONE line in the
#                                                        bucket (create-once) -> S0_RECORDED step= key= state=
#   remote_s0.sh state  CLAIM_JSON HASH RUN BUCKET [NAME]  worker 0: S0_STATE run=RUN objs=...  (or the stored line NAME)
#   remote_s0.sh ckpts  CLAIM_JSON HASH RUN BUCKET TRAIN_KEY  worker 0, a profile run: S0_CKPTS_PART lines, then
#                                                        S0_CKPTS run=RUN parts= count= sha= [mpu=] end=1 (s0_host.sh ckpts)
#                                                        (the psft step's committed-checkpoint records, one line)
#   remote_s0.sh stop   CLAIM_JSON RUN [ATTEMPT...]      slice_stop.sh on every worker: mark those launches as stopped (one
#                                                        that arrives later does not start), then end what THIS run
#                                                        started there -> '@@W HOST KILLED | STILL_RUNNING n [unverified=u] | STILL_RUNNING scan_failed'
# env: S0_HOSTS = TPU workers of the slice (from the driver's accelerator table; there is no default)
#      S0_RUN_GROUP = a run profile's bucket prefix group (record and state pass it to s0_host.sh; absent: stage0)
#      S0_EXPECT_TPU, S0_EXPECT_ZONE = the TPU name and zone the driver recorded when it claimed: a receipt that names
#      another one is refused before anything is sent (absent, as from a driver of the earlier version: not checked)
# Every call form and environment of the earlier driver version keeps working (test_stage0.py runs them), so this file
# can replace that version's while such a driver still runs.
# This file, slice_probe.sh and slice_stop.sh are read from the directory this file is in: a driver calls its own
# copies in OUT_DIR/helpers/<hash>/, so an edit to the working tree does not change a running driver's calls.
set -Euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
op=${1:?op}; claim=${2:?claim json}; shift 2
read -r TPU ZONE < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'])" "$claim")
[[ ${TPU:-} =~ ^[a-z0-9-]+$ && ${ZONE:-} =~ ^[a-z0-9-]+$ ]] || { echo "S0_REMOTE_FAIL unreadable claim $claim"; exit 1; }
if [ -n "${S0_EXPECT_TPU:-}${S0_EXPECT_ZONE:-}" ] && [ "$TPU $ZONE" != "${S0_EXPECT_TPU:-} ${S0_EXPECT_ZONE:-}" ]; then
  echo "S0_REMOTE_FAIL the receipt names another TPU or zone than the one recorded at claim time"; exit 1
fi
KEY=/home/chenyenru/.ssh/google_compute_engine
U=rebecca
S=${S0_REMOTE_ROOT:-/home/$U/vero-s0}   # S0_REMOTE_ROOT: test_stage0.py only (its stand-in for the workers)
[[ $S =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "S0_REMOTE_FAIL the remote root has characters a shell would split"; exit 1; }
HOSTS=${S0_HOSTS:?S0_HOSTS: the workers of the slice}
# a run profile's group: passed to the record and state reads, which build the run's bucket prefix from it
GROUP=${S0_RUN_GROUP:-}
[[ -z $GROUP || $GROUP =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "S0_REMOTE_FAIL bad S0_RUN_GROUP=$GROUP"; exit 1; }
GENV=${GROUP:+S0_RUN_GROUP=$GROUP }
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
# The worker side of stage-upload and stage-pull, sent as text and started under setsid: it leads a session of its own.
#   bash w.sh ROOT RUN ATTEMPT BUCKET CALL upload PART HASH TS
#   bash w.sh ROOT RUN ATTEMPT BUCKET CALL pull CODE_HASH CODE_TS BUNDLE_HASH BUNDLE_TS
# It records its session first, then checks the stop marker (a stop that came before the record sees nothing to end,
# and then the marker stops this), then the VM's zone against the bucket. Every copy, unpack and check has a deadline,
# and the whole call another (remote_s0.sh). Every mv is checked.
read -r -d '' STAGE_WORKER << 'WORKER'
set -u
root=$1 run=$2 att=$3 bucket=$4 call=$5 op=$6
shift 6
logs=$root/runs/$run/logs
D=$root/files/.stage-$call
mkdir -p "$logs" "$D" || { echo "S0_STAGE_FAIL cannot make $D"; exit 1; }
read -r line < "/proc/$$/stat"
rest=${line##*) }
read -r -a f <<< "$rest"
echo "$$ ${f[19]}" > "$logs/stage-$op.$att.sid" || { echo "S0_STAGE_FAIL cannot record the session"; exit 1; }
if [ -e "$logs/stop.$att" ]; then echo "S0_STAGE_STOPPED $att"; exit 1; fi
trap 'trap "" TERM; kill -TERM 0 2> /dev/null; exit 143' TERM
z=$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) \
  || { echo "S0_STAGE_ZONE unreadable"; exit 1; }
z=${z##*/}
case $z in us-east5-*) want=rebecca_east5;; us-central1-*) want=rebecca_central1;; *) want=none;; esac
[ "$want" = "$bucket" ] || { echo "S0_STAGE_ZONE $z"; exit 1; }
obj() { echo "gs://$bucket/vero-s0/stage/s0-$1-$2-${3:0:16}.tar"; }
sha() { sha256sum "$1" 2> /dev/null | cut -c1-64; }
tail1() { tail -n 1 "$1" 2> /dev/null | LC_ALL=C tr -cd '\40-\176' | cut -c1-160; }
intact() { [ -d "$1" ] && (cd "$1" && timeout -k 10 300 sha256sum -c --strict --quiet "$2" > /dev/null 2>&1); }
# place SRC DEST LIST: the checked SRC becomes DEST, unless an intact DEST of the same LIST is there (kept: a step may
# be reading it). mv -T never moves into a directory another call put there meanwhile.
place() {
  if intact "$2" "$3" && cmp -s "$2/$3" "$1/$3"; then return 0; fi
  rm -rf "$2"
  mv -T "$1" "$2" 2> /dev/null && return 0
  intact "$2" "$3" && cmp -s "$2/$3" "$1/$3"
}
# get PART HASH TS: the part's tar as $D/PART.tar, the copy received from the controller if intact, else the bucket's
get() {
  if [ -f "$D/$1.up" ] && [ "$(sha "$D/$1.up")" = "$3" ]; then
    mv -f "$D/$1.up" "$D/$1.tar" || { echo "S0_STAGE_MISMATCH move_received $1"; return 1; }
    return 0
  fi
  rm -f "$D/$1.up" "$D/$1.part"
  timeout -k 30 300 gcloud storage cp "$(obj "$1" "$2" "$3")" "$D/$1.part" > "$D/$1.pull.err" 2>&1 \
    || { echo "S0_STAGE_FAIL pull $1: $(tail1 "$D/$1.pull.err")"; return 1; }
  [ "$(sha "$D/$1.part")" = "$3" ] \
    || { echo "S0_STAGE_MISMATCH cached_object_differs: the bucket's copy $(obj "$1" "$2" "$3") is not this $1 tar (create-once: it is not replaced; check it by hand)"; return 1; }
  mv -f "$D/$1.part" "$D/$1.tar" || { echo "S0_STAGE_MISMATCH move_pulled $1"; return 1; }
}
case $op in
  upload)
    k=$1 h=$2 t=$3
    [ "$(sha "$D/$k.up")" = "$t" ] || { echo "S0_STAGE_MISMATCH upload $k"; exit 1; }
    o=$(obj "$k" "$h" "$t")
    # create-once, and no parallel composite upload (it creates and deletes component objects). A failed write is
    # accepted only when it failed on the precondition (412: the object exists) and the object is then there.
    if CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False timeout -k 30 300 gcloud storage cp --if-generation-match=0 \
         "$D/$k.up" "$o" > "$D/$k.up.err" 2>&1; then echo "S0_UPLOADED $k $h"
    elif grep -qiE 'precondition|412' "$D/$k.up.err" && timeout -k 10 60 gcloud storage objects describe "$o" > /dev/null 2>&1; then
      echo "S0_UPLOADED $k $h"
    else echo "S0_STAGE_FAIL bucket upload $k: $(tail1 "$D/$k.up.err")"; exit 1; fi
    ;;
  pull)
    ch=$1 ct=$2 bh=$3 bt=$4
    trap 'cd "$root/files" 2> /dev/null && rm -rf "$D"' EXIT          # this call's directory goes, whatever the outcome
    find "$root/files" -mindepth 1 -maxdepth 1 \( -name '.stage-*' -o -name 's0-files-*.tar*' -o -name '*.tmp' -o -name '*.err' \
      -o -name 'up-*' -o -name 'pull-*' \) -mmin +60 -exec rm -rf {} + 2> /dev/null
    F=$root/files/$ch
    B=$root/bundles/$bh
    if [ -L "$F/bundle" ] && [ "$(readlink "$F/bundle")" = "$B/bundle" ] && intact "$F" MANIFEST.sha256; then
      echo "S0_STAGED $ch"; exit 0
    fi
    if ! { intact "$B" BUNDLE.sha256 && [ "$(sha256sum "$B/BUNDLE.sha256" | cut -c1-16)" = "$bh" ]; }; then
      get bundle "$bh" "$bt" || exit 1
      mkdir "$D/b" && timeout -k 30 300 tar xf "$D/bundle.tar" -C "$D/b" 2> "$D/b.err" || { echo "S0_STAGE_MISMATCH untar bundle"; exit 1; }
      [ "$(sha256sum "$D/b/BUNDLE.sha256" 2> /dev/null | cut -c1-16)" = "$bh" ] || { echo "S0_STAGE_MISMATCH bundle_list"; exit 1; }
      intact "$D/b" BUNDLE.sha256 || { echo "S0_STAGE_MISMATCH bundle_files"; exit 1; }
      mkdir -p "$root/bundles" && place "$D/b" "$B" BUNDLE.sha256 || { echo "S0_STAGE_MISMATCH move bundle"; exit 1; }
    fi
    get code "$ch" "$ct" || exit 1
    mkdir "$D/x" && timeout -k 30 300 tar xf "$D/code.tar" -C "$D/x" 2> "$D/x.err" || { echo "S0_STAGE_MISMATCH untar code"; exit 1; }
    [ ! -e "$D/x/bundle" ] && ln -s "$B/bundle" "$D/x/bundle" || { echo "S0_STAGE_MISMATCH code_link"; exit 1; }
    [ "$(sha256sum "$D/x/MANIFEST.sha256" 2> /dev/null | cut -c1-16)" = "$ch" ] || { echo "S0_STAGE_MISMATCH manifest"; exit 1; }
    intact "$D/x" MANIFEST.sha256 || { echo "S0_STAGE_MISMATCH files"; exit 1; }
    place "$D/x" "$F" MANIFEST.sha256 || { echo "S0_STAGE_MISMATCH move code"; exit 1; }
    echo "S0_STAGED $ch"
    ;;
  *) echo "S0_STAGE_FAIL unknown worker op $op"; exit 2;;
esac
WORKER
SWB64=$(printf '%s\n' "$STAGE_WORKER" | base64 -w0)
# sw RUN ATTEMPT CALL OP ARG...: the worker command that runs the script above in a session of its own, under one
# deadline for the whole call (paths stay in clear text on the command line)
sw() {
  local run=$1 att=$2 call=$3; shift 3
  echo "mkdir -p $S/files/.stage-$call && echo $SWB64 | base64 -d > $S/files/.stage-$call/w.sh \
    && timeout -k 30 900 setsid -w bash $S/files/.stage-$call/w.sh $S $run $att $ZONE_BUCKET $call $*"
}
# part_ok PART TAR HASH: the local tar is that part with that hash (its list's sha256); sets TS (the tar's sha256) and
# OBJ (its object in the zone's bucket)
part_ok() {
  local list
  case $1 in code) list=MANIFEST.sha256;; bundle) list=BUNDLE.sha256;; *) echo "S0_STAGE_FAIL bad part '$1'"; exit 2;; esac
  [[ $3 =~ ^[0-9a-f]{16}$ ]] || { echo "S0_STAGE_FAIL bad hash $3"; exit 1; }
  [ -f "$2" ] || { echo "S0_STAGE_FAIL missing $2"; exit 1; }
  [ "$(tar xOf "$2" "$list" 2> /dev/null | sha256sum | cut -c1-16)" = "$3" ] || { echo "S0_STAGE_FAIL $2 is not the $1 part $3"; exit 1; }
  TS=$(sha256sum "$2" | cut -c1-64)
  OBJ="gs://$ZONE_BUCKET/vero-s0/stage/s0-$1-$3-${TS:0:16}.tar"
}
call_ok() { [[ $1 =~ ^[A-Za-z0-9._-]+$ ]] || { echo "S0_STAGE_FAIL bad call id '$1'"; exit 2; }; }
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
    run=${1:?run}; shift
    name_ok stop "$run"
    for a in "$@"; do attempt_ok "$a"; done
    o=$(T=150 tagged "$(inline slice_stop.sh "$run" "$S" "$@")"); rc=$?
    grep -oE '@@W [^ ]+ .*' <<< "$o"; exit "$rc"
    ;;
  stage)
    tar=${1:?tar}; h=${2:?hash}
    [[ $h =~ ^[0-9a-f]{16}$ ]] || { echo "S0_STAGE_FAIL bad hash $h"; exit 1; }
    [ -f "$tar" ] || { echo "S0_STAGE_FAIL missing $tar"; exit 1; }
    [ "$(tar xOf "$tar" MANIFEST.sha256 2> /dev/null | sha256sum | cut -c1-16)" = "$h" ] \
      || { echo "S0_STAGE_FAIL $tar is not the file set $h"; exit 1; }
    # The controller's uplink is slow (about 3 MB/s, shared by every claim staging at once), so the tar crosses it at
    # most once per region: worker 0 receives it and puts it in the zone's bucket (create-once, named by the tar's
    # sha256), and every worker pulls it from there inside the region. A later claim in the same region finds the
    # object and copies nothing from here. Each worker checks the VM's zone against the bucket before any bucket call
    # (as s0_host.sh does) and the sha256 of the whole tar after the copy.
    # Every file this call makes on a worker is in its own directory D (.stage-<hash>-<call id>), so a call that timed
    # out on the controller while its copy or unpack went on on a worker never shares a path with the retry. Each
    # worker-side copy, unpack and check has its own deadline (300 s), every mv is checked, and leftovers of earlier
    # calls older than an hour are removed (no call lives that long).
    ts=$(sha256sum "$tar" | cut -c1-64)
    obj="gs://$ZONE_BUCKET/vero-s0/stage/s0-files-$h-${ts:0:16}.tar"
    D=$S/files/.stage-$h-$(date -u +%Y%m%dT%H%M%SZ)-$$-$RANDOM
    zchk="z=\$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) || { echo S0_STAGE_ZONE unreadable; exit 1; }; \
      z=\${z##*/}; case \$z in us-east5-*) want=rebecca_east5;; us-central1-*) want=rebecca_central1;; *) want=none;; esac; \
      [ \"\$want\" = $ZONE_BUCKET ] || { echo S0_STAGE_ZONE \$z; exit 1; }"
    clean="find $S/files -mindepth 1 -maxdepth 1 \\( -name '.stage-*' -o -name 's0-files-*.tar*' -o -name '*.tmp' -o -name '*.err' -o -name 'up-*' -o -name 'pull-*' \\) -mmin +60 -exec rm -rf {} + 2> /dev/null"
    gssh "( $clean; mkdir -p $S/runs $D ) 2>&1 | $CAP" > /dev/null || { echo S0_STAGE_FAIL mkdir; exit 1; }
    # Only "not found" is a cache miss: any other answer (no permission, no gcloud, a timeout) stops here, before the
    # tar is sent
    have=$(T=180 one "$zchk; e=\$(timeout -k 10 60 gcloud storage objects describe $obj --format='value(name)' 2>&1 > /dev/null) && { echo S0_OBJ_HAVE; exit 0; }; \
      if grep -qE 'matched no objects|not found: 404' <<< \"\$e\"; then echo S0_OBJ_MISSING; \
      else echo \"S0_STAGE_FAIL bucket check: \$(tail -n 1 <<< \"\$e\" | LC_ALL=C tr -cd '\\40-\\176' | cut -c1-200)\"; fi")
    case $have in
      S0_OBJ_HAVE) ;;
      S0_OBJ_MISSING)
        WK=0 gscp "$tar" "$U@$TPU:$D/up" || { echo S0_STAGE_FAIL scp to worker 0; exit 1; }
        # create-once, and no parallel composite upload (it creates and deletes component objects). A failed write is
        # accepted only when it failed on the precondition (412: the object exists) and the object is then there.
        up=$(T=420 one "$zchk; cd $D || exit 1; [ \"\$(sha256sum up | cut -c1-64)\" = $ts ] || { echo S0_STAGE_MISMATCH upload; exit 1; }; \
          if CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False timeout -k 30 300 gcloud storage cp --if-generation-match=0 up $obj > up.err 2>&1; then echo S0_UPLOADED; \
          elif grep -qiE 'precondition|412' up.err && timeout -k 10 60 gcloud storage objects describe $obj > /dev/null 2>&1; then echo S0_UPLOADED; \
          else echo \"S0_STAGE_FAIL bucket upload: \$(tail -n 1 up.err | LC_ALL=C tr -cd '\\40-\\176' | cut -c1-200)\"; fi")
        case $up in
          S0_UPLOADED) ;;
          S0_STAGE_*) echo "$up"; exit 1;;
          *) echo "S0_STAGE_FAIL ${up:-bucket upload: no reply}"; exit 1;;
        esac;;
      S0_STAGE_*) echo "$have"; exit 1;;
      *) echo "S0_STAGE_FAIL ${have:-bucket check: no reply}"; exit 1;;
    esac
    # every worker: the tar from the bucket (worker 0 keeps the copy it received when it is intact), checked whole
    pull="$zchk; cd $D || { echo S0_STAGE_MISMATCH no_call_directory; exit 1; }; \
      if [ -f up ] && [ \"\$(sha256sum up | cut -c1-64)\" = $ts ]; then mv -f up tar || { echo S0_STAGE_MISMATCH move_received; exit 1; }; \
      else rm -f up part; timeout -k 30 300 gcloud storage cp $obj part > pull.err 2>&1 \
          || { echo \"S0_STAGE_FAIL pull: \$(tail -n 1 pull.err | LC_ALL=C tr -cd '\\40-\\176' | cut -c1-160)\"; exit 1; }; \
        [ \"\$(sha256sum part | cut -c1-64)\" = $ts ] \
          || { echo \"S0_STAGE_MISMATCH cached_object_differs: the bucket's copy $obj is not this tar (create-once: it is not replaced; check it by hand)\"; exit 1; }; \
        mv -f part tar || { echo S0_STAGE_MISMATCH move_pulled; exit 1; }; fi"
    # unpack beside the target, check the manifest's own hash and every file against it, then put it in place (an
    # existing, intact copy of the same set is kept: a step may be reading it; mv -T never moves into a directory that
    # another call put there meanwhile). tar's and sha256sum's own messages stay on the worker (a full disk would print
    # one per file); one short line comes back.
    intact="(cd $S/files/$h && sha256sum -c --strict --quiet MANIFEST.sha256 > /dev/null 2>&1) && cmp -s $S/files/$h/MANIFEST.sha256 $D/x/MANIFEST.sha256"
    cmd="( $pull; mkdir x && timeout -k 30 300 tar xf tar -C x 2> tar.err && cd x || { echo S0_STAGE_MISMATCH untar; exit 1; }; \
      got=\$(sha256sum MANIFEST.sha256 | cut -c1-16); [ \"\$got\" = $h ] || { echo S0_STAGE_MISMATCH manifest \$got; exit 1; }; \
      timeout -k 30 300 sha256sum -c --strict --quiet MANIFEST.sha256 > /dev/null 2>&1 || { echo S0_STAGE_MISMATCH files; exit 1; }; \
      cd $S/files || exit 1; \
      if [ -d $h ] && $intact; then :; \
      else rm -rf $h; mv -T $D/x $h 2> /dev/null || { [ -d $h ] && $intact; } || { echo S0_STAGE_MISMATCH move; exit 1; }; fi; \
      echo S0_STAGED $h ); r=\$?; rm -rf $D; exit \$r"   # this call's directory goes, whatever the outcome
    o=$(T=900 tagged "$cmd"); rc=$?; fold_all "S0_STAGED $h\$" S0_STAGE <<< "$o"
    ;;
  stage-check)
    part=${1:?part}; tar=${2:?tar}; h=${3:?hash}; call=${4:?call}
    part_ok "$part" "$tar" "$h"; call_ok "$call"
    zchk="z=\$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) || { echo S0_STAGE_ZONE unreadable; exit 1; }; \
      z=\${z##*/}; case \$z in us-east5-*) want=rebecca_east5;; us-central1-*) want=rebecca_central1;; *) want=none;; esac; \
      [ \"\$want\" = $ZONE_BUCKET ] || { echo S0_STAGE_ZONE \$z; exit 1; }"
    # read-only but for this call's (empty) directory, which stage-send copies into; only "not found" is a miss
    have=$(T=180 one "mkdir -p $S/files/.stage-$call $S/runs || { echo S0_STAGE_FAIL mkdir; exit 1; }; $zchk; \
      e=\$(timeout -k 10 60 gcloud storage objects describe $OBJ --format='value(name)' 2>&1 > /dev/null) && { echo S0_OBJ_HAVE; exit 0; }; \
      if grep -qE 'matched no objects|not found: 404' <<< \"\$e\"; then echo S0_OBJ_MISSING; \
      else echo \"S0_STAGE_FAIL bucket check $part: \$(tail -n 1 <<< \"\$e\" | LC_ALL=C tr -cd '\\40-\\176' | cut -c1-200)\"; fi")
    case $have in
      S0_OBJ_HAVE|S0_OBJ_MISSING) echo "$have";;
      S0_STAGE_*) echo "$have"; exit 1;;
      *) echo "S0_STAGE_FAIL ${have:-bucket check: no reply}"; exit 1;;
    esac
    ;;
  stage-send)
    part=${1:?part}; tar=${2:?tar}; h=${3:?hash}; call=${4:?call}
    part_ok "$part" "$tar" "$h"; call_ok "$call"
    WK=0 gscp "$tar" "$U@$TPU:$S/files/.stage-$call/$part.up" || { echo "S0_STAGE_FAIL scp of the $part part to worker 0"; exit 1; }
    echo "S0_SENT $part $h"
    ;;
  stage-upload)
    part=${1:?part}; tar=${2:?tar}; h=${3:?hash}; call=${4:?call}; run=${5:?run}; attempt=${6:?attempt}
    part_ok "$part" "$tar" "$h"; call_ok "$call"; name_ok stage "$run"; attempt_ok "$attempt"
    up=$(T=1000 one "$(sw "$run" "$attempt" "$call" upload "$part" "$h" "$TS")")
    case $up in
      "S0_UPLOADED $part $h") echo "$up";;
      S0_STAGE_*) echo "$up"; exit 1;;
      *) echo "S0_STAGE_FAIL ${up:-bucket upload: no reply}"; exit 1;;
    esac
    ;;
  stage-pull)
    ctar=${1:?code tar}; ch=${2:?code hash}; btar=${3:?bundle tar}; bh=${4:?bundle hash}; call=${5:?call}; run=${6:?run}
    attempt=${7:?attempt}
    part_ok bundle "$btar" "$bh"; bts=$TS; part_ok code "$ctar" "$ch"; cts=$TS
    call_ok "$call"; name_ok stage "$run"; attempt_ok "$attempt"
    o=$(T=1000 tagged "$(sw "$run" "$attempt" "$call" pull "$ch" "$cts" "$bh" "$bts")"); rc=$?
    fold_all "S0_STAGED $ch\$" S0_STAGE <<< "$o"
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
    # A launch whose stop marker exists (logs/stop.<attempt>, written by slice_stop.sh) does not start.
    # The step starts in the run's own directory as the leader of a new session. <attempt>.sid records that session's
    # id and the leader's start time (field 22 of its /proc stat), which together name one process; everything the
    # step starts stays in that session. slice_stop.sh finds a run's processes by those records and by the run's
    # directory, never by a command name.
    f=logs/$step.$attempt
    cmd="[ \"\$(sha256sum $S/files/$h/MANIFEST.sha256 2> /dev/null | cut -c1-16)\" = $h ] || { echo NOT_STAGED $h; exit 1; }; \
      mkdir -p $S/runs/$run/logs && cd $S/runs/$run || { echo NOT_STAGED; exit 1; }; \
      exec 9> logs/$step.lock; flock -n 9 || { echo ALREADY_RUNNING $step; exit 1; }; \
      [ ! -e logs/stop.$attempt ] || { echo STOPPED $step $attempt; exit 1; }; \
      [ ! -e $f.log ] || { echo ALREADY_LAUNCHED $step $attempt; exit 1; }; \
      : > $f.log || { echo NOT_STAGED log; exit 1; }; \
      (${envs}setsid nohup sh -c 's=\$(cat /proc/\$\$/stat); s=\${s##*) }; set -- \$s; echo \$\$ \${20} > $f.sid; exec bash $S/files/$h/s0_host.sh $step' > $f.log 2>&1 < /dev/null \
      && touch $f.done || touch $f.fail) > /dev/null 2>&1 < /dev/null & echo started $step $h $attempt"
    if [ "$scope" = all ]; then o=$(tagged "$cmd"); rc=$?; fold_all "started $step $h $attempt\$" S0_LAUNCH <<< "$o"
    else one "$cmd"; fi
    ;;
  status)
    step=${1:?step}; scope=${2:?all|w0}; run=${3:?run}; attempt=${4:?attempt}
    scope_ok "$scope"; name_ok "$step" "$run"; attempt_ok "$attempt"
    f=$step.$attempt
    # running with a session record whose process is gone (or is another process now) and still no marker: DEAD. The
    # dispatcher writes its marker before it exits, so this is a dispatcher that was killed or a worker that restarted
    q="s=running; test -e $f.done && s=DONE; test -e $f.fail && s=FAIL; test -e $f.log || s=NOT_STAGED; \
      if [ \$s = running ] && read -r p b 2> /dev/null < $f.sid && [ -n \"\$b\" ]; then \
        n=\$(cat /proc/\$p/stat 2> /dev/null); n=\${n##*) }; set -- \$n; \
        if [ \"\${20:-}\" != \"\$b\" ]; then sleep 2; test -e $f.done -o -e $f.fail || s=DEAD; test -e $f.done && s=DONE; test -e $f.fail && s=FAIL; fi; \
      fi; \
      l=\$(grep -aE '^S0_(PHASE|DONE|FAIL) ' $f.log 2> /dev/null | tail -n 1 | LC_ALL=C tr -cd '\\40-\\176' | cut -c1-300)"
    if [ "$scope" = w0 ]; then
      T=120 one "cd $S/runs/$run/logs 2> /dev/null || { echo NOT_STAGED:; exit 0; }; $q; echo \"\$s: \$l\""
    else   # one line per worker, folded: any FAIL/NOT_STAGED wins, DONE needs every worker (worker 0's line is shown)
      out=$(T=150 gssh "h=\$(hostname); cd $S/runs/$run/logs 2> /dev/null || { echo \"@@W \$h NOT_STAGED:\"; exit 0; }; $q; echo \"@@W \$h \$s: \$l\" | $CAP"); rc=$?
      ws=$(grep -oE '@@W [^ ]+ (DONE|FAIL|DEAD|running|NOT_STAGED):.*' <<< "$out" | awk '{last[$2]=$0} END {for (h in last) print last[h]}' | sort)
      n=$(grep -c . <<< "$ws"); nd=$(grep -cE '^@@W [^ ]+ DONE:' <<< "$ws")
      bad=$(grep -m1 -E '^@@W [^ ]+ (FAIL|NOT_STAGED):' <<< "$ws")
      [ -n "$bad" ] || bad=$(grep -m1 -E '^@@W [^ ]+ DEAD:' <<< "$ws")      # a real failure line comes first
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
    T=180 one "${GENV}S0_RUN=$run S0_BUCKET=$bucket bash $S/files/$h/s0_host.sh record $step $key $attempt"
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
    T=180 one "${GENV}S0_RUN=$run S0_BUCKET=$bucket bash $S/files/$h/s0_host.sh $sub"
    ;;
  ckpts)
    h=${1:?hash}; run=${2:?run}; bucket=${3:?bucket}; key=${4:?train key}
    [[ $h =~ ^[0-9a-f]{16}$ && $run =~ ^[A-Za-z0-9._-]+$ && $key =~ ^[0-9a-f]{12}$ ]] || { echo "S0_CKPTS_FAIL bad hash, run or key"; exit 1; }
    [ "$bucket" = "$ZONE_BUCKET" ] || { echo "S0_CKPTS_FAIL bucket '$bucket' is not $ZONE's ($ZONE_BUCKET)"; exit 1; }
    # its whole reply (chunked lines and a closing summary; driver.py parse_ckpts checks the parts, count and hash)
    T=180 WK=0 gssh "( ${GENV}S0_RUN=$run S0_BUCKET=$bucket bash $S/files/$h/s0_host.sh ckpts $key ) 2>&1 | tail -n 64 | cut -c1-1600"
    ;;
  *) echo "unknown op $op" >&2; exit 2;;
esac
