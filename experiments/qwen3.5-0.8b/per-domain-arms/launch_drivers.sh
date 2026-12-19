#!/usr/bin/env bash
# Runs N stage-0 drivers (stage0/driver.py runs/stage0-drivers/dNN) as children of one registered user unit, so they
# share one lifetime: started together, stopped together.
#
#   systemd-run --user --unit q35s0-drivers.service --collect -p KillMode=mixed -p TimeoutStopSec=7200 \
#     --working-directory=$ARMS bash $ARMS/launch_drivers.sh 16
#
# Stopping the unit sends TERM to this main process only (KillMode=mixed): it starts no more drivers and forwards TERM
# to every driver, which kills its slice's work and releases its claim (probe_driver's cleanup, up to ~20 min); this
# script waits for all of them. Their helpers (claim_slot.py, gcloud) are not signalled by systemd mid-call. Whatever
# is left after TimeoutStopSec (2 h, above the release retries) is SIGKILLed. Exit status 0: each driver's own status is
# in the log (2 is normal: the run was finished by another driver, so it claimed nothing more).
set -u
# stage0/driver.py's kills are fenced, so its claims release at once (probe_driver RELEASE_FENCED; user 2026-12-18
# 'change jobman to support this release')
export OLMICRO_RELEASE_FENCED=1
N=${1:?number of drivers}
ARMS=$(cd "$(dirname "$0")" && pwd)
OUT=${Q35S0_DRIVERS_DIR:-$ARMS/runs/stage0-drivers}   # a second run at the same time needs its own folder (state.json per driver)
mkdir -p "$OUT"
pids=()
stopping=0
stop() {
  local q
  stopping=1
  echo "$(date -u +%FT%TZ) TERM: forwarding to ${#pids[@]} drivers"
  for q in "${pids[@]}"; do kill -TERM "$q" 2>/dev/null; done
}
trap stop TERM INT
for i in $(seq -f %02g 1 "$N"); do
  [ "$stopping" = 1 ] && break
  mkdir -p "$OUT/d$i"
  /usr/bin/python3 "$ARMS/stage0/driver.py" "$OUT/d$i" >> "$OUT/d$i/nohup.out" 2>&1 &
  pids+=($!)
  echo "$(date -u +%FT%TZ) driver d$i pid $!"
  [ "$stopping" = 1 ] && kill -TERM "$!" 2>/dev/null   # TERM came between the check and the start
  sleep 20 & wait $!
done
bad=0
for idx in "${!pids[@]}"; do
  p=${pids[$idx]}
  while true; do   # wait returns early (>128) when a trapped signal arrives; wait again until the driver has exited
    wait "$p"; rc=$?
    kill -0 "$p" 2>/dev/null || break
  done
  [ "$rc" -gt 128 ] && { wait "$p" 2>/dev/null; rc=$?; }   # the interrupted wait's 128+n is not the driver's status
  echo "$(date -u +%FT%TZ) driver d$(printf %02d $((idx + 1))) pid $p exited $rc"
  case $rc in 0|2) ;; *) bad=$((bad + 1));; esac
done
echo "$(date -u +%FT%TZ) all drivers exited; $bad with a status other than 0 or 2"
exit 0
