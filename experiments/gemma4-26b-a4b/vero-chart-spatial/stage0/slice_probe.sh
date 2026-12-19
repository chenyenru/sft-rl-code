#!/usr/bin/env bash
# Is this TPU worker free for stage 0? Sent to every worker of a newly claimed slice by `remote_s0.sh probe` (as text on
# the ssh command line, before anything is staged or started). Read-only. Prints exactly one line:
#   CHIPS_IDLE                  the worker lists its chips, root can read every live process's open files, none of them
#                               holds a TPU chip, and no setup or job process of the TPU user is running
#   CHIPS_BUSY <what>           a process holds a chip, or a setup / job process is running (someone's work is here)
#   PROBE_ERROR <why>           the answer is not known: wrong chip count, no sudo, or a scan that could not read every
#                               live process. The driver treats this as "not idle".
# It fails closed: only a complete scan with nothing found is CHIPS_IDLE. A process that exits while it is scanned (its
# /proc entry is gone, or it is a zombie) is not an error; a live process whose open files cannot be read is.
#   slice_probe.sh CHIPS_PER_WORKER
want=${1:?chips per worker}
chips=$(ls /dev/vfio 2> /dev/null | grep -cE '^[0-9]+$')
if [ "$chips" != "$want" ]; then echo "PROBE_ERROR chips=$chips wanted=$want"; exit 0; fi
if ! sudo -n true 2> /dev/null; then echo "PROBE_ERROR no_sudo"; exit 0; fi
# one line "SCAN <holders> <unreadable>": every /proc/<pid>/fd as root
scan=$(sudo -n sh -c '
  b=0; e=0
  for d in /proc/[0-9]*; do
    if o=$(ls -l "$d/fd" 2> /dev/null); then
      case "$o" in *"/dev/vfio/"[0-9]*) b=$((b + 1));; esac
    elif [ -d "$d" ] && ! grep -qE "^[0-9]+ \(.*\) Z " "$d/stat" 2> /dev/null; then
      e=$((e + 1))
    fi
  done
  echo "SCAN $b $e"' 2> /dev/null) || scan=''
case $scan in
  "SCAN 0 0") ;;
  "SCAN 0 "*) echo "PROBE_ERROR scan_incomplete unreadable=${scan#SCAN 0 }"; exit 0;;
  "SCAN "[1-9]*) set -- $scan; echo "CHIPS_BUSY holders=$2"; exit 0;;
  *) echo "PROBE_ERROR scan_failed"; exit 0;;
esac
# A CPU-only setup holds no chip: a runtime being built or a job starting up also means the worker is in use. The
# bracketed first letters keep this command line itself from matching.
busy=$(pgrep -u "$(id -u)" -fc '[v]ero-s0/(files|runs|runtime)/|[o]lmicro-parity/|[e]4b-openr1/|[p]ipeline[.]sh|[h]ost_setup[.]sh|[u]v pip install' 2> /dev/null)
case $? in   # pgrep: 0 some process matched, 1 none did, anything else is an error
  0) echo "CHIPS_BUSY setup_or_job_processes=$busy";;
  1) echo CHIPS_IDLE;;
  *) echo "PROBE_ERROR process_scan_failed";;
esac
