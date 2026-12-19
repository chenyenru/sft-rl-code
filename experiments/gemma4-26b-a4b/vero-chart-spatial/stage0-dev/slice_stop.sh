#!/usr/bin/env bash
# End what ONE stage-0 run started on this TPU worker, and nothing else. Sent by `remote_s0.sh stop` (as text on the ssh
# command line) when the driver stops a run, reruns a step, or recovers a claim, each time right after Jobman confirmed
# the claim is still that run's. Prints exactly one line:
#   KILLED                              nothing of the run is left, nothing was left unidentified, every scan worked
#   STILL_RUNNING <n> [unverified=<u>]  <n> processes remain; <u> of them could not be identified and were not signalled
#   STILL_RUNNING scan_failed           the process table could not be read: nothing is known, so nothing is confirmed
#
#   slice_stop.sh RUN ROOT [ATTEMPT...]      ROOT: the stage-0 directory on the worker (~/vero-s0)
#
# In this order:
#   1. Stop markers. For every ATTEMPT (the ids of the launches and staging calls the driver made on this claim) the
#      file ROOT/runs/RUN/logs/stop.<attempt> is written before anything else. remote_s0.sh's launch and staging calls
#      and s0_host.sh refuse to start what such a marker names, so one that reaches the worker after this stop does
#      not start.
#   2. What is signalled. Only processes this run started, each identified as a process (number and start time, from
#      one read of the process table) and checked again right before every signal:
#        a. the members of a session a launch or a staging call recorded in ROOT/runs/RUN/logs/<name>.<attempt>.sid as
#           "<session id> <start time of its leader>". The record counts only while the process with that number still
#           has that start time: then it is the launch's dispatcher (or the staging call's worker script) and the
#           session is the launch's. A session checked this way stays the launch's for the rest of this call, after its
#           leader has gone. A record with the number only (written by an earlier version of remote_s0.sh) counts while
#           its leader is alive, this user's, and started within 5 seconds of the record's own time (the leader writes
#           the record as it starts);
#        b. processes that descend, parent by parent, from a process identified in a. (one that left the session is
#           still the child of its parent), and any process identified earlier in this call while it still has its
#           start time.
#      Nothing else: where a process sits (its working directory), its command name or command line count for nothing,
#      and no process's environment is read.
#   3. What is only counted. A recorded session whose leader is gone while processes still carry its number cannot be
#      told from a later, unrelated session that got the same number: those processes are not signalled and the
#      answer is STILL_RUNNING (the driver then keeps the claim for a person to look at). s0_host.sh ends everything
#      in its own session before it exits, so this only happens when a dispatcher was killed outright.
#      A record whose session has no member left, or whose number now belongs to another live process, is retired
#      (renamed to .sid.gone).
#   4. A scan of the process table that fails (no process could be read at all) is never taken for "nothing left".
run=${1:?run}
given=${2:?root}
shift 2
[[ $run =~ ^[A-Za-z0-9._-]+$ && $run != . && $run != .. ]] || { echo "STILL_RUNNING bad_run_name"; exit 1; }
[[ $given =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "STILL_RUNNING bad_root"; exit 1; }
for a in "$@"; do [[ $a =~ ^[A-Za-z0-9._-]+$ ]] || { echo "STILL_RUNNING bad_attempt"; exit 1; }; done
given=${given%/}

# 1. the stop markers, first
if [ $# -gt 0 ]; then
  mkdir -p "$given/runs/$run/logs" 2> /dev/null || { echo "STILL_RUNNING cannot_write_stop_marker"; exit 1; }
  for a in "$@"; do
    : > "$given/runs/$run/logs/stop.$a" || { echo "STILL_RUNNING cannot_write_stop_marker"; exit 1; }
  done
fi

dir=$given/runs/$run
me=$$
P=${S0_TEST_PROC:-/proc}   # S0_TEST_PROC: test_stage0.py only (an unreadable process table)
boot=$(awk '/^btime / {print $2}' "$P/stat" 2> /dev/null)
hz=$(getconf CLK_TCK 2> /dev/null)
[[ $hz =~ ^[1-9][0-9]*$ ]] || hz=100
uid=$(id -u)

declare -A ppid_of sid_of st_of uid_of   # the process table as one scan read it
declare -A trusted    # session id -> 1: checked against its live leader in this call
declare -A ours       # pid -> start time: this run's processes, as identified in this call
declare -A unsure     # members of a recorded session that could not be checked
unverified=0
scan_ok=1

# scan: one read of /proc/<pid>/stat for every live process (world-readable; nothing else of a process is read).
# Returns 1 when not one process could be read (this script itself always can).
scan() {
  local f line p rest n=0
  ppid_of=(); sid_of=(); st_of=(); uid_of=()
  [[ $boot =~ ^[0-9]+$ ]] || return 1                    # without the boot time no record can be checked
  for f in "$P"/[0-9]*/stat; do
    { read -r line < "$f"; } 2> /dev/null || continue     # the process ended while it was scanned
    p=${f#"$P"/}; p=${p%/stat}
    rest=${line##*) }
    # shellcheck disable=SC2086
    set -- $rest
    [ "${1:-}" != Z ] || continue                        # a zombie is not a live process
    ppid_of[$p]=$2; sid_of[$p]=$4; st_of[$p]=${20}
    n=$((n + 1))
  done
  [ "$n" -gt 0 ] && [ -n "${st_of[$me]:-}" ]
}

owner_of() { stat -c %u "$P/$1" 2> /dev/null; }

snapshot() {
  local f sid start members p m changed rec_t abs
  if ! scan; then scan_ok=0; return; fi
  for p in "${!ours[@]}"; do                             # identified earlier: still the same process?
    [ "${st_of[$p]:-}" = "${ours[$p]}" ] || unset "ours[$p]"
  done
  unsure=()
  for f in "$dir/logs"/*.sid; do
    [ -f "$f" ] || continue
    rec_t=$(stat -c %Y "$f" 2> /dev/null || echo 0)
    [[ $boot =~ ^[0-9]+$ ]] && [ "$rec_t" -ge "$boot" ] || continue   # this boot only
    sid=''; start=''
    read -r sid start < "$f" || true
    [[ ${sid:-} =~ ^[0-9]+$ ]] && [ "$sid" -gt 1 ] || continue
    members=()
    for p in "${!sid_of[@]}"; do [ "${sid_of[$p]}" = "$sid" ] && members+=("$p"); done
    if [ ${#members[@]} -eq 0 ]; then mv -f "$f" "$f.gone" 2> /dev/null; continue; fi   # the session is over
    if [ -z "${trusted[$sid]:-}" ]; then
      if [[ ${start:-} =~ ^[0-9]+$ ]]; then
        if [ "${st_of[$sid]:-}" = "$start" ]; then
          trusted[$sid]=1                                # the launch's dispatcher itself: the session is the launch's
        elif [ -n "${st_of[$sid]:-}" ]; then
          mv -f "$f" "$f.gone" 2> /dev/null; continue    # the number is another live process's now: not this launch
        fi
      elif [ -n "${st_of[$sid]:-}" ] && [ "$(owner_of "$sid")" = "$uid" ]; then
        # a record with the number only: the leader wrote it as it started, so their times agree if it is the leader
        abs=$(( boot + ${st_of[$sid]} / hz ))
        if [ $(( abs > rec_t ? abs - rec_t : rec_t - abs )) -le 5 ]; then trusted[$sid]=1; fi
      fi
    fi
    for m in "${members[@]}"; do
      [ "$m" != "$me" ] || continue
      if [ -n "${trusted[$sid]:-}" ]; then ours[$m]=${st_of[$m]}; else unsure[$m]=1; fi
    done
  done
  # b. descendants of this run's processes, parent by parent
  changed=1
  while [ $changed = 1 ]; do
    changed=0
    for p in "${!ppid_of[@]}"; do
      [ -z "${ours[$p]:-}" ] && [ "$p" != "$me" ] || continue
      if [ -n "${ours[${ppid_of[$p]}]:-}" ]; then ours[$p]=${st_of[$p]}; changed=1; fi
    done
  done
  for p in "${!ours[@]}"; do unset "unsure[$p]"; done
  unverified=${#unsure[@]}
}

# signal SIG: to each identified process, after checking that the number still names the same process
signal() {
  local sig=$1 p line rest
  for p in "${!ours[@]}"; do
    { read -r line < "$P/$p/stat"; } 2> /dev/null || continue
    rest=${line##*) }
    # shellcheck disable=SC2086
    set -- $rest
    if [ "${20:-}" = "${ours[$p]}" ]; then kill "-$sig" "$p" 2> /dev/null; fi
  done
}

snapshot
if [ ${#ours[@]} -gt 0 ]; then
  signal TERM
  for _ in 1 2 3 4 5 6; do sleep 1; snapshot; [ ${#ours[@]} -gt 0 ] || break; done
fi
if [ ${#ours[@]} -gt 0 ]; then
  signal KILL
  sleep 2
  snapshot
fi
scan_ok=1
snapshot                                                 # the answer comes from a scan that worked, or from none
if [ $scan_ok = 0 ]; then echo "STILL_RUNNING scan_failed"; exit 0; fi
left=$(( ${#ours[@]} + unverified ))
if [ "$left" -eq 0 ]; then echo KILLED
elif [ "$unverified" -gt 0 ]; then echo "STILL_RUNNING $left unverified=$unverified"
else echo "STILL_RUNNING $left"; fi
