#!/usr/bin/env bash
# Run parity steps in order on one host, detached, so a short-lived spot slice needs a single launch after `stage`.
#   pipeline.sh STEP...      steps: setup-base setup-vllm m0 m0-diag m1-fetch m1 m2
# Each step writes logs/STEP.log and logs/STEP.done or logs/STEP.fail, and a done step is skipped on a re-run.
# m0 and m0-diag are soft (a miss is a result to read, not a reason to stop); any other failed step stops the run.
# logs/pipeline.log gets one line per step.
set -uo pipefail
B=${OLMICRO_BASE:-$HOME/olmicro-parity}
cd "$B" || exit 1
py=$B/rt/venv/bin/python
mt=$B/src/maxtext
export OLMICRO_MAXTEXT=$mt
mkdir -p logs work

note() { echo "$(date -u +%H:%M:%S) $*" >> logs/pipeline.log; }

# step SOFT NAME CMD...: run CMD unless logs/NAME.done exists
step() {
  local soft=$1 name=$2; shift 2
  if test -e "logs/$name.done"; then note "skip $name (done)"; return 0; fi
  rm -f "logs/$name.fail"
  note "start $name"
  if "$@" > "logs/$name.log" 2>&1 < /dev/null; then
    touch "logs/$name.done"; note "done $name"
  else
    touch "logs/$name.fail"; note "FAIL $name"
    if [ "$soft" = hard ]; then note "PIPELINE_STOP $name"; exit 1; fi
  fi
}

# one TPU chip for a JAX process (same variables as parity.py chip_env)
chip0() {
  env TPU_VISIBLE_CHIPS=0 TPU_VISIBLE_DEVICES=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
    TPU_PROCESS_PORT=8476 CLOUD_TPU_TASK_ID=0 TPU_PROCESS_ADDRESSES=localhost:8476 JAX_PLATFORMS=tpu "$@"
}

m0_diag() {
  # needs work/m0/{A,B}/hf and hf_ref.npz from m0; A and B on CPU, A on one TPU chip, in parallel
  local rc=0 pids=()
  JAX_PLATFORMS=cpu "$py" tools/parity.py m0-diag A "$B/work/m0" --platform cpu --maxtext "$mt" > logs/m0-diag-A-cpu.log 2>&1 &
  pids+=($!)
  JAX_PLATFORMS=cpu "$py" tools/parity.py m0-diag B "$B/work/m0" --platform cpu --maxtext "$mt" > logs/m0-diag-B-cpu.log 2>&1 &
  pids+=($!)
  # the TPU run starts after the CPU runs have written hf64_ref.npz for A (both write it atomically; this avoids
  # computing it twice)
  wait "${pids[0]}" || rc=1
  chip0 "$py" tools/parity.py m0-diag A "$B/work/m0" --platform tpu --maxtext "$mt" > logs/m0-diag-A-tpu.log 2>&1 || rc=1
  wait "${pids[1]}" || rc=1
  for f in logs/m0-diag-A-cpu.log logs/m0-diag-B-cpu.log logs/m0-diag-A-tpu.log; do grep -h 'M0-DIAG' "$f" | tail -1; done
  return $rc
}

for s in "$@"; do
  case $s in
    setup-base) step hard setup-base bash tools/host_setup.sh base;;
    setup-vllm) step hard setup-vllm bash tools/host_setup.sh vllm;;
    m0)         step soft m0 "$py" tools/parity.py m0 "$B/work/m0" --maxtext "$mt" --pristine "$B/src/maxtext-d1e1677";;
    m0-diag)    step soft m0-diag m0_diag;;
    m1-fetch)   step hard m1-fetch "$py" tools/parity.py m1-fetch "$B/work/m1" --maxtext "$mt";;
    m1)         step hard m1 "$py" tools/parity.py m1 "$B/work/m1" --maxtext "$mt";;
    m2)         step hard m2 "$py" tools/parity.py m2 "$B/work/m1" --maxtext "$mt";;
    *) note "unknown step $s"; exit 2;;
  esac
done
note "PIPELINE_END $*"
