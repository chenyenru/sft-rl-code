#!/usr/bin/env bash
# Host dispatcher for the Vero stage-0 image SFT gate (Gemma 4 26B-A4B base on one multi-host slice: v5p-32, v6e-32 or
# v6e-64; us-east5 or us-central1). Runs on a TPU worker from the staged file set (remote_s0.sh stage);
# remote_s0.sh run starts it detached with its output in ~/vero-s0/runs/<run>/logs/<step>.<attempt>.log.
#
#   s0_host.sh <step>           step: setup base data logits sft export serve  -> host/<step>.sh
#                               (a run profile's steps pdata psft pexport -> host/<step>.sh; cserve -> chart/<step>.sh,
#                               staged from the profile; a step's script is host/<step>.sh when that exists)
#   s0_host.sh <step> checks    only the worker checks of a step: nothing, or "REASON detail" and exit 1
#   s0_host.sh state            one line: S0_STATE run=<run> objs=<step>-<key>,...   (result lines kept in the bucket)
#   s0_host.sh state-line NAME  the result line stored as <NAME>.line
#   s0_host.sh ckpts TRAIN_KEY  worker 0, a profile run: lines S0_CKPTS_PART <i> committed=<up to 200 updates>, then
#                               S0_CKPTS run=<run> parts=<n> count=<updates> sha=<16 hex> [mpu=<n>] end=1
#                               from the psft step's create-once records <run prefix>/psft/<TRAIN_KEY>/committed/u*.json
#   s0_host.sh record STEP KEY ATTEMPT   worker 0: store that attempt's S0_DONE line as <STEP>-<KEY>.line, create-once
#                               -> S0_RECORDED step= key= state=recorded|kept   (the driver calls this only after EVERY
#                               worker of the step reported S0_DONE; a step never records itself)
#   env: S0_RUN and S0_BUCKET (always); for a step also S0_ATTEMPT (this launch's id), S0_ACC, S0_HOSTS, S0_CHIPS (the
#        slice, from the driver's table), S0_STEP_KEY (the driver's key for this step), S0_STEP_LIMIT_S (the step's
#        time limit: the step is ended here when it is reached), S0_MT_SHA, S0_BASE_TAG, and for logits
#        S0_LOGIT_WEIGHT_DTYPE, S0_KL_GATE, S0_LOGIT_MAX_LEN
#
# A step: this script checks the worker (hostname *-w-N with N below the slice's worker count, the VM's zone against
# the bucket, the staged files, no stop marker for this launch), then runs host/<step>.sh. The checks and the step
# share the step's time limit, counted from the dispatcher's start. The step prints S0_PHASE step=<step> ... progress
# lines and leaves its result through s0_done / s0_fail (host/common.sh). The dispatcher then ends whatever is left in
# its own session (when it leads one, as under remote_s0.sh run) and prints exactly one final line
#     S0_DONE step=<step> key=value ...        or        S0_FAIL step=<step> reason=<why> [detail=<text>]
# and writes ~/vero-s0/runs/<run>/logs/<step>.<attempt>.done or .fail. Every value is one token without spaces. The
# markers carry the attempt id, so a marker left by an earlier launch never stands in for this one.
# Bucket calls happen only here on the VM, against the bucket of the VM's own region after the zone check (us-east5 ->
# rebecca_east5, us-central1 -> rebecca_central1); nothing is deleted.
set -Euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
step=${1:?step, state, state-line or record}
STEPS='setup base data logits sft export serve pdata psft pexport cserve'
export S0_STEP=$step
# the run's name is part of every local and bucket path: checked before common.sh builds them
[[ ${S0_RUN:-} =~ ^[A-Za-z0-9._-]+$ ]] || { echo "S0_FAIL step=$step reason=no_run detail=S0_RUN_is_not_set_or_not_a_plain_name"; exit 1; }
# shellcheck source=host/common.sh
. "$here/host/common.sh"

# the VM's zone decides the bucket (as rl_host.sh): the bucket the driver named must be this zone's
zone_check() {
  local zone want
  zone=$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) \
    || { echo "cannot read this VM's zone from the metadata server"; return 1; }
  zone=${zone##*/}
  want=$(s0_bucket_of_zone "$zone") || { echo "this VM is in $zone; stage 0 runs in us-east5 or us-central1"; return 1; }
  [ "$S0_BUCKET" = "$want" ] || { echo "bucket '$S0_BUCKET' is not $zone's ($want)"; return 1; }
}

case $step in
  state)
    why=$(zone_check) || { echo "S0_STATE_FAIL $(printf '%s' "$why" | _s0_clean 200)"; exit 1; }
    if out=$(gcloud storage ls "$S0_STATE_PREFIX/" 2>&1); then :
    elif grep -q 'matched no objects' <<< "$out"; then out=''
    else echo "S0_STATE_FAIL $(tail -n 1 <<< "$out" | _s0_clean 200)"; exit 1; fi
    names=$(sed -n 's|^.*/\([a-z0-9_]*-[0-9a-f]\{12\}\)\.line$|\1|p' <<< "$out" | LC_ALL=C sort -u | paste -sd, -)
    echo "S0_STATE run=$S0_RUN objs=$names"
    exit 0;;
  state-line)
    name=${2:?name}
    [[ $name =~ ^[a-z0-9_]+-[0-9a-f]{12}$ ]] || { echo "S0_STATE_FAIL bad_name"; exit 1; }
    why=$(zone_check) || { echo "S0_STATE_FAIL $(printf '%s' "$why" | _s0_clean 200)"; exit 1; }
    line=$(gcloud storage cat "$S0_STATE_PREFIX/$name.line" 2> /dev/null | head -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-1500)
    [[ $line == "S0_DONE step=${name%-*} "* || $line == "S0_DONE step=${name%-*}" ]] \
      || { echo "S0_STATE_FAIL $name.line is not readable as an S0_DONE line of step ${name%-*}"; exit 1; }
    echo "$line"
    exit 0;;
  ckpts)
    ckey=${2:?train key}
    [[ $ckey =~ ^[0-9a-f]{12}$ ]] || { echo "S0_CKPTS_FAIL bad_key"; exit 1; }
    why=$(zone_check) || { echo "S0_CKPTS_FAIL $(printf '%s' "$why" | _s0_clean 200)"; exit 1; }
    croot=$S0_RUN_PREFIX/psft/$ckey
    mkdir -p "$S0_WORK"
    # the records listed, then each read on its own, 16 at a time (a long plan stays inside the SSH deadline), every
    # output line tagged with its object's name: only a listing that says there are none gives an empty reply; any other
    # error of the listing or of a read is a failure, and so is an object that does not hold exactly one JSON object of
    # its own update (checked below): never an empty or partial list that looks whole
    if listing=$(gcloud storage ls "$croot/committed/" 2> "$S0_WORK/ckpts.err"); then :
    elif grep -qE 'matched no objects|No URLs matched' "$S0_WORK/ckpts.err"; then listing=''
    else echo "S0_CKPTS_FAIL listing: $(tail -n 1 "$S0_WORK/ckpts.err" | _s0_clean 200)"; exit 1; fi
    urls=$(grep -E '/committed/u[0-9]+\.json$' <<< "$listing" || true)
    printf '%s\n' "$urls" > "$S0_WORK/ckpts.urls"   # (to the check as a file: a long listing is no single argument)
    out=''
    if [ -n "$urls" ]; then
      out=$(xargs -P 16 -n 1 bash -c 'r=$(gcloud storage cat "$1" 2>> "$0") || exit 1; printf "%s\t%s\n" "${1##*/}" "${r//$'"'"'\n'"'"'/ }"' \
              "$S0_WORK/ckpts.err" <<< "$urls") \
        || { echo "S0_CKPTS_FAIL read: $(tail -n 1 "$S0_WORK/ckpts.err" | _s0_clean 200)"; exit 1; }
    fi
    # every record must be one of this prefix's checkpoints (its path, its trainer step = update x mpu)
    line=$(python3 -I -c '
import hashlib, json, sys
root, listed = sys.argv[1], sorted(u.rsplit("/", 1)[1] for u in open(sys.argv[3]).read().split("\n") if u)
read = [l.split("\t", 1) for l in sys.stdin.read().split("\n") if l]
names = sorted(n for n, _ in read)
assert names == listed, f"{len(names)} reads for {len(listed)} listed records"
recs = []
for name, text in read:
    r = json.loads(text)   # an empty object, or two JSON values in one, is not a record
    u = r.get("update") if isinstance(r, dict) else None
    assert isinstance(u, int) and name == f"u{u:05d}.json", f"{name} holds no record of its own update"
    recs.append(r)
mpus = {r["mpu"] for r in recs}
assert len(mpus) <= 1, f"records disagree on mpu: {mpus}"
for r in recs:
    step = r["step"]
    assert r["path"] == f"{root}/train/checkpoints/{step}" and step == r["update"] * r["mpu"], r
ups = sorted(r["update"] for r in recs)
assert len(set(ups)) == len(ups), f"two records of one update: {ups}"
# chunked (200 updates a line, whatever the count) and closed by a summary with the count, a hash and an end sentinel:
# the driver takes the list only when every part, the count and the hash check out (a cut reply is never reconciled)
parts = [ups[i:i + 200] for i in range(0, len(ups), 200)]
for i, part in enumerate(parts, 1):
    print(f"S0_CKPTS_PART {i} committed=" + "/".join(map(str, part)))
sha = hashlib.sha256("/".join(map(str, ups)).encode()).hexdigest()[:16]
print(f"S0_CKPTS run={sys.argv[2]} parts={len(parts)} count={len(ups)} sha={sha}" + (f" mpu={mpus.pop()}" if mpus else "") + " end=1")
' "$croot" "$S0_RUN" "$S0_WORK/ckpts.urls" <<< "$out" 2>&1) || { echo "S0_CKPTS_FAIL $(printf '%s' "$line" | tail -n 1 | _s0_clean 200)"; exit 1; }
    printf '%s\n' "$line"
    exit 0;;
  record)
    rstep=${2:?step}; rkey=${3:?key}; rattempt=${4:?attempt}
    [[ " $STEPS " == *" $rstep "* && $rkey =~ ^[0-9a-f]{12}$ && $rattempt =~ ^[A-Za-z0-9._-]+$ ]] \
      || { echo "S0_RECORD_FAIL bad_arguments"; exit 1; }
    s0_is_w0 || { echo "S0_RECORD_FAIL not_worker0"; exit 1; }
    why=$(zone_check) || { echo "S0_RECORD_FAIL $(printf '%s' "$why" | _s0_clean 200)"; exit 1; }
    final=$S0_LOGS/$rstep.$rattempt.final
    line=$(head -n 1 "$final" 2> /dev/null | LC_ALL=C tr -cd '\40-\176' | cut -c1-1500)
    [[ $line == "S0_DONE step=$rstep "* && " $line " == *" key=$rkey "* ]] \
      || { echo "S0_RECORD_FAIL no S0_DONE line of step $rstep with key $rkey for attempt $rattempt on this worker"; exit 1; }
    s0_gs_put_once "$final" "$S0_STATE_PREFIX/$rstep-$rkey.line" 2> "$final.err"; src=$?
    case $src in
      0) echo "S0_RECORDED step=$rstep key=$rkey state=recorded";;
      1) echo "S0_RECORDED step=$rstep key=$rkey state=kept";;
      *) echo "S0_RECORD_FAIL $(_s0_clean 200 < "$final.err")"; exit 1;;
    esac
    exit 0;;
esac

case " $STEPS " in *" $step "*) ;; *) echo "S0_FAIL step=$step reason=unknown_step"; exit 1;; esac
[[ $S0_ATTEMPT =~ ^[A-Za-z0-9._-]+$ ]] || { echo "S0_FAIL step=$step reason=bad_attempt"; exit 1; }
stop_marker=$S0_LOGS/stop.$S0_ATTEMPT   # written by slice_stop.sh: the driver stopped this launch
# the step's script: host/<step>.sh, else chart/<step>.sh (a profile's staged step; covered by MANIFEST.sha256 alike)
script=$here/host/$step.sh
[ -f "$script" ] || [ ! -f "$here/chart/$step.sh" ] || script=$here/chart/$step.sh

# The worker checks. `s0_host.sh STEP checks` runs them: nothing and exit 0 when all pass, else one line
# "REASON detail" and exit 1. A step runs them through that call, under the step's time limit like the step itself.
checks() {
  local why
  [[ -n $S0_ACC && -n $S0_CHIPS_PER_HOST ]] || { echo "no_placement S0_ACC, S0_HOSTS and S0_CHIPS must come from the driver"; return 1; }
  [ $((S0_CHIPS_PER_HOST * S0_HOSTS)) -eq "$S0_CHIPS" ] || { echo "no_placement $S0_CHIPS chips do not divide over $S0_HOSTS workers"; return 1; }
  [ -n "$S0_WORKER" ] || { echo "hostname hostname $S0_HOSTNAME does not end in -w-<worker index>"; return 1; }
  [ "$S0_WORKER" -lt "$S0_HOSTS" ] || { echo "hostname worker $S0_WORKER on a slice the driver says has $S0_HOSTS workers"; return 1; }
  why=$(zone_check) || { echo "zone $why"; return 1; }
  [ -f "$script" ] || { echo "no_script host/$step.sh is not staged"; return 1; }
  (cd "$here" && sha256sum -c --strict --quiet MANIFEST.sha256 > /dev/null 2>&1) \
    || { echo "staged_files the staged files differ from MANIFEST.sha256"; return 1; }
  command -v gcloud > /dev/null || { echo "no_gcloud gcloud is not on PATH"; return 1; }
  [[ ${S0_STEP_KEY:-} =~ ^([0-9a-f]{12})?$ ]] || { echo "bad_key S0_STEP_KEY is not 12 hex digits"; return 1; }
  [ ! -e "$stop_marker" ] || { echo "stopped the driver stopped this launch before it started"; return 1; }
}
if [ "${2:-}" = checks ]; then checks; exit $?; fi

result=$S0_LOGS/$step.$S0_ATTEMPT.result
rm -f "$result" "$S0_LOGS/$step.$S0_ATTEMPT.done" "$S0_LOGS/$step.$S0_ATTEMPT.fail" "$S0_LOGS/$step.$S0_ATTEMPT.final"

# The other live processes of this dispatcher's session, when it leads one (remote_s0.sh run starts it that way).
# While the leader lives the session's number cannot belong to anyone else, so these are its own.
session_mates() {
  local p line
  { read -r line < /proc/$$/stat; } 2> /dev/null || return 0
  line=${line##*) }
  # shellcheck disable=SC2086
  set -- $line
  [ "${4:-}" = "$$" ] || return 0          # not a session leader (a direct call): nothing here is its to end
  for p in $(pgrep -s "$$" 2> /dev/null); do
    [ "$p" != "$$" ] && [ "$p" != "$BASHPID" ] || continue
    { read -r line < "/proc/$p/stat"; } 2> /dev/null || continue
    line=${line##*) }
    # shellcheck disable=SC2086
    set -- $line
    if [ "${1:-}" != Z ] && [ "${4:-}" = "$$" ]; then echo "$p"; fi
  done
}
# Nothing the step started outlives the dispatcher: slice_stop.sh can identify a session only by its live leader.
end_session() {
  local left
  left=$(session_mates)
  [ -n "$left" ] || return 0
  # shellcheck disable=SC2086
  kill -TERM $left 2> /dev/null
  for _ in 1 2 3 4 5; do
    sleep 1
    left=$(session_mates)
    [ -n "$left" ] || return 0
  done
  # shellcheck disable=SC2086
  kill -KILL $left 2> /dev/null
}

# print the final line, end what is left of the session, then the marker: when the driver sees the marker, the line is
# in the log and nothing of the launch is running
finish() {   # $1 = DONE|FAIL, $2 = the line
  trap '' TERM INT
  echo "$2"
  end_session
  if [ "$1" = DONE ]; then
    printf '%s\n' "$2" > "$S0_LOGS/$step.$S0_ATTEMPT.final"
    touch "$S0_LOGS/$step.$S0_ATTEMPT.done"; exit 0
  fi
  touch "$S0_LOGS/$step.$S0_ATTEMPT.fail"; exit 1
}
refuse() { finish FAIL "S0_FAIL step=$step reason=$1 detail=$(printf '%s' "$2" | _s0_clean 300)"; }
trap 'finish FAIL "S0_FAIL step=$step reason=terminated"' TERM INT

echo "S0_PHASE step=$step phase=check worker=${S0_WORKER:-?} of=${S0_HOSTS:-?} acc=${S0_ACC:-?} bucket=${S0_BUCKET:-?} files=$(basename "$here")"
limit=${S0_STEP_LIMIT_S:-}
[[ $limit =~ ^([1-9][0-9]*)?$ ]] || refuse bad_limit "S0_STEP_LIMIT_S is not a number of seconds"
t_start=$(date +%s)

# bounded GRACE CMD...: CMD in the background (so the TERM trap above runs at once), under what is left of the step's
# time limit: `timeout` ends it (TERM to it and everything it started, KILL GRACE seconds later) when the limit is
# reached, so the checks and the step end on the worker even if the controller is gone. Sets rc.
bounded() {
  local grace=$1 left; shift
  if [ -n "$limit" ]; then
    left=$(( limit - ($(date +%s) - t_start) ))
    if [ "$left" -lt 1 ]; then rc=124; return; fi
    timeout -k "$grace" "$left" "$@" &
  else
    "$@" &
  fi
  child=$!
  wait "$child"; rc=$?
}
past_limit() { [ -n "$limit" ] && { [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; }; }

pre=$S0_LOGS/$step.$S0_ATTEMPT.checks
bounded 10 bash "$here/s0_host.sh" "$step" checks > "$pre" 2>&1
if past_limit; then
  finish FAIL "S0_FAIL step=$step reason=host_deadline detail=the_worker_checks_did_not_end_within_the_limit_of_${limit}s"
fi
if [ "$rc" -ne 0 ]; then
  reason=''; detail=''
  read -r reason detail < "$pre" || true
  [[ $reason =~ ^[a-z_]+$ ]] || { reason=checks; detail="the worker checks ended with rc $rc"; }
  refuse "$reason" "$detail"
fi
# once more, right before the step starts: a stop may have come while the checks ran
[ ! -e "$stop_marker" ] || refuse stopped "the driver stopped this launch before it started"

S0_RESULT_FILE=$result bounded 60 bash "$script"
line=$(grep -aE "^S0_(DONE|FAIL) step=$step( |\$)" "$result" 2> /dev/null | tail -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-1500)
# The driver stopped this launch (slice_stop.sh writes the marker before it signals anything) and the step left no
# result: it was ended by the stop, in whatever order the stop's signals reached the step and this dispatcher (a
# KILL that reached `timeout` first would otherwise read as the time limit)
if [ -e "$stop_marker" ] && [ -z "$line" ]; then
  finish FAIL "S0_FAIL step=$step reason=terminated detail=the_driver_stopped_this_launch"
fi
if past_limit; then
  finish FAIL "S0_FAIL step=$step reason=host_deadline detail=ended_on_the_worker_after_its_limit_of_${limit}s"
fi

if [ "$rc" -eq 0 ] && [[ $line == "S0_DONE step=$step"* ]]; then
  # Worker 0's line carries the step's key. Nothing is recorded in the bucket here: the driver does that with
  # `record`, once every worker the step runs on has reported S0_DONE.
  if [ -n "${S0_STEP_KEY:-}" ] && s0_is_w0; then line="$line key=$S0_STEP_KEY"; fi
  finish DONE "$line"
fi
[[ $line == "S0_FAIL step=$step"* ]] || line="S0_FAIL step=$step reason=no_result detail=host/$step.sh_ended_with_rc_${rc}_and_no_result_line"
finish FAIL "$line"
