#!/usr/bin/env bash
# Host dispatcher for the Vero stage-0 image SFT gate (Gemma 4 26B-A4B base on one multi-host slice: v5p-32, v6e-32 or
# v6e-64; us-east5 or us-central1). Runs on a TPU worker from the staged file set (remote_s0.sh stage);
# remote_s0.sh run starts it detached with its output in ~/vero-s0/runs/<run>/logs/<step>.<attempt>.log.
#
#   s0_host.sh <step>           step: setup base data logits sft export serve  -> host/<step>.sh
#   s0_host.sh state            one line: S0_STATE run=<run> objs=<step>-<key>,...   (result lines kept in the bucket)
#   s0_host.sh state-line NAME  the result line stored as <NAME>.line
#   s0_host.sh record STEP KEY ATTEMPT   worker 0: store that attempt's S0_DONE line as <STEP>-<KEY>.line, create-once
#                               -> S0_RECORDED step= key= state=recorded|kept   (the driver calls this only after EVERY
#                               worker of the step reported S0_DONE; a step never records itself)
#   env: S0_RUN and S0_BUCKET (always); for a step also S0_ATTEMPT (this launch's id), S0_ACC, S0_HOSTS, S0_CHIPS (the
#        slice, from the driver's table), S0_STEP_KEY (the driver's key for this step), S0_STEP_LIMIT_S (the step's
#        time limit: the step is ended here when it is reached), S0_MT_SHA, S0_BASE_TAG, and for logits
#        S0_LOGIT_WEIGHT_DTYPE, S0_KL_GATE, S0_LOGIT_MAX_LEN
#
# A step: this script checks the worker (hostname *-w-N with N below the slice's worker count, the VM's zone against
# the bucket, the staged files), runs host/<step>.sh under the step's time limit, which prints S0_PHASE step=<step> ...
# progress lines and leaves its result through s0_done / s0_fail (host/common.sh), then prints exactly one final line
#     S0_DONE step=<step> key=value ...        or        S0_FAIL step=<step> reason=<why> [detail=<text>]
# and writes ~/vero-s0/runs/<run>/logs/<step>.<attempt>.done or .fail. Every value is one token without spaces. The
# markers carry the attempt id, so a marker left by an earlier launch never stands in for this one.
# Bucket calls happen only here on the VM, against the bucket of the VM's own region after the zone check (us-east5 ->
# rebecca_east5, us-central1 -> rebecca_central1); nothing is deleted.
set -Euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
step=${1:?step, state, state-line or record}
STEPS='setup base data logits sft export serve'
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
result=$S0_LOGS/$step.$S0_ATTEMPT.result
rm -f "$result" "$S0_LOGS/$step.$S0_ATTEMPT.done" "$S0_LOGS/$step.$S0_ATTEMPT.fail" "$S0_LOGS/$step.$S0_ATTEMPT.final"

# print the final line, then the marker: when the driver sees the marker, the line is already in the log
finish() {   # $1 = DONE|FAIL, $2 = the line
  echo "$2"
  if [ "$1" = DONE ]; then
    printf '%s\n' "$2" > "$S0_LOGS/$step.$S0_ATTEMPT.final"
    touch "$S0_LOGS/$step.$S0_ATTEMPT.done"; exit 0
  fi
  touch "$S0_LOGS/$step.$S0_ATTEMPT.fail"; exit 1
}
refuse() { finish FAIL "S0_FAIL step=$step reason=$1 detail=$(printf '%s' "$2" | _s0_clean 300)"; }
trap 'finish FAIL "S0_FAIL step=$step reason=terminated"' TERM INT

echo "S0_PHASE step=$step phase=check worker=${S0_WORKER:-?} of=${S0_HOSTS:-?} acc=${S0_ACC:-?} bucket=${S0_BUCKET:-?} files=$(basename "$here")"
[[ -n $S0_ACC && -n $S0_CHIPS_PER_HOST ]] || refuse no_placement "S0_ACC, S0_HOSTS and S0_CHIPS must come from the driver"
[ $((S0_CHIPS_PER_HOST * S0_HOSTS)) -eq "$S0_CHIPS" ] || refuse no_placement "$S0_CHIPS chips do not divide over $S0_HOSTS workers"
[ -n "$S0_WORKER" ] || refuse hostname "hostname $S0_HOSTNAME does not end in -w-<worker index>"
[ "$S0_WORKER" -lt "$S0_HOSTS" ] || refuse hostname "worker $S0_WORKER on a slice the driver says has $S0_HOSTS workers"
why=$(zone_check) || refuse zone "$why"
[ -f "$here/host/$step.sh" ] || refuse no_script "host/$step.sh is not staged"
(cd "$here" && sha256sum -c --strict --quiet MANIFEST.sha256 > /dev/null 2>&1) || refuse staged_files "the staged files differ from MANIFEST.sha256"
command -v gcloud > /dev/null || refuse no_gcloud "gcloud is not on PATH"
[[ ${S0_STEP_KEY:-} =~ ^([0-9a-f]{12})?$ ]] || refuse bad_key "S0_STEP_KEY is not 12 hex digits"
limit=${S0_STEP_LIMIT_S:-}
[[ $limit =~ ^([1-9][0-9]*)?$ ]] || refuse bad_limit "S0_STEP_LIMIT_S is not a number of seconds"

# The step, in the background so the TERM trap above runs at once instead of after the step. With a time limit it
# runs under `timeout`, which ends it (TERM to the step and everything it started, KILL a minute later) when the
# limit is reached: the step ends itself even if the controller is gone.
if [ -n "$limit" ]; then
  S0_RESULT_FILE=$result timeout -k 60 "$limit" bash "$here/host/$step.sh" &
else
  S0_RESULT_FILE=$result bash "$here/host/$step.sh" &
fi
child=$!
wait "$child"; rc=$?
line=$(grep -aE "^S0_(DONE|FAIL) step=$step( |\$)" "$result" 2> /dev/null | tail -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-1500)
if [ -n "$limit" ] && { [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; }; then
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
