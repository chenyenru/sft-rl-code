#!/usr/bin/env bash
# End what ONE stage-0 run started on this TPU worker, and nothing else. Sent by `remote_s0.sh stop` (as text on the ssh
# command line) when the driver stops a run, reruns a step, or recovers a claim that Jobman confirmed is still its own.
# Prints exactly one line: KILLED (nothing of the run is left) or STILL_RUNNING <count>.
#
# What belongs to the run (RUN's own directory is ROOT/runs/RUN):
#   1. every process in a session the run recorded there: remote_s0.sh run writes logs/<step>.<attempt>.sid for each
#      launch, and everything a step starts stays in that session (no step starts another one; test_stage0.py checks
#      the step files for it). A recorded number counts only while it is still that launch's session:
#        - written since this machine booted (process numbers start over at a boot);
#        - its leader is gone and processes still carry the number: they are the launch's, because the kernel gives
#          a number to no new process while it is still some process's session id;
#        - its leader is alive: only when the leader is the launch's own dispatcher, that is, it runs
#          ROOT/files/<hash>/s0_host.sh and its working directory is the run's directory. Any other live leader means
#          the number was reused by someone else's session, which is left alone.
#   2. every process of this user whose working directory is in the run's directory or whose command line names it
#      (ROOT/runs/RUN/): what a launch left behind outside its session, a status or log reader of this run.
# No command name is matched and no process's environment is read: another experiment's pipeline.sh, uv, gcloud or
# converter on the same machine is never touched, whoever owns the machine now.
#   slice_stop.sh RUN [ROOT]        ROOT: the stage-0 directory on the worker (default ~/vero-s0)
run=${1:?run}
given=${2:-$HOME/vero-s0}
[[ $run =~ ^[A-Za-z0-9._-]+$ && $run != . && $run != .. ]] || { echo "STILL_RUNNING bad_run_name"; exit 1; }
[[ $given =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "STILL_RUNNING bad_root"; exit 1; }
given=${given%/}
root=$(cd "$given" 2> /dev/null && pwd -P) || root=$given   # as /proc shows it (no symbolic links)
dir=$root/runs/$run
me=$$
boot=$(awk '/^btime / {print $2}' /proc/stat 2> /dev/null)

# live PID: the process exists and is not a zombie
live() { [ -d "/proc/$1" ] && ! grep -qE '^[0-9]+ \(.*\) Z ' "/proc/$1/stat" 2> /dev/null; }

# ours PID: the live process is one of this run's launches (the dispatcher from this root's staged files, started in
# the run's directory by remote_s0.sh run)
ours() {
  local cwd cmd
  cwd=$(readlink "/proc/$1/cwd" 2> /dev/null) || return 1
  [ "$cwd" = "$dir" ] || return 1
  cmd=$(tr '\0' ' ' < "/proc/$1/cmdline" 2> /dev/null) || return 1
  case $cmd in *"$root/files/"*"/s0_host.sh "*|*"$given/files/"*"/s0_host.sh "*) return 0;; esac
  return 1
}

targets() {
  local f sid p
  {
    for f in "$dir/logs"/*.sid; do
      [ -f "$f" ] || continue
      [[ $boot =~ ^[0-9]+$ ]] && [ "$(stat -c %Y "$f" 2> /dev/null || echo 0)" -ge "$boot" ] || continue
      sid=$(tr -cd '0-9' < "$f" | cut -c1-10)
      [ -n "$sid" ] && [ "$sid" -gt 1 ] || continue
      if live "$sid" && ! ours "$sid"; then continue; fi
      pgrep -s "$sid" 2> /dev/null
    done
    find /proc/[0-9]*/cwd -maxdepth 0 \( -lname "$dir" -o -lname "$dir/*" \) 2> /dev/null | cut -d/ -f3
    grep -lzF -f <(printf '%s\n' "$dir/" "$given/runs/$run/") /proc/[0-9]*/cmdline 2> /dev/null | cut -d/ -f3
  } | sort -un | while read -r p; do
    # this user's, still there (the scans above name themselves; they are gone by now), and not this script
    if [ "$p" != "$me" ] && [ "$p" != "$PPID" ] && [ -O "/proc/$p" ] && live "$p"; then echo "$p"; fi
  done
}

t=$(targets)
if [ -n "$t" ]; then
  # shellcheck disable=SC2086
  kill -TERM $t 2> /dev/null
  for _ in 1 2 3 4 5 6; do sleep 1; t=$(targets); [ -z "$t" ] && break; done
fi
if [ -n "$t" ]; then
  # shellcheck disable=SC2086
  kill -KILL $t 2> /dev/null
  sleep 2
  t=$(targets)
fi
if [ -z "$t" ]; then echo KILLED; else echo "STILL_RUNNING $(wc -w <<< "$t")"; fi
