#!/usr/bin/env bash
# Controller side of the stage-2 build: claim a us-east5 slot through Jobman, stage the small inputs to worker 0, start
# run_build.sh detached, and watch it with one short SSH line every 10 minutes. If the slice is preempted or deleted
# (spot), release the claim and start over on the next free slot. Ends with one line: BUILD_DONE ..., BUILD_FAIL ...,
# or GAVE_UP. Run from experiments/gemma4-e4b/openr1-sftrl/ with the staged files in $STAGE:
#   STAGE=<dir with refs-build.json.gz tokenizer.json prompts.tgz> bash bigsft/launch_build.sh
# No Cloud Storage calls here: the VM reads and writes the bucket itself.
set -uo pipefail
STAGE=${STAGE:?}
A=runs/gemma4-e4b-openr1-sftrl-20261112/analysis
CLAIM_FILE=$A/claim-bigsft-build.json
ACCS=${ACCS:-v5p-32,v5p-16,v6e-8,v5p-8,v6e-32,v5p-64}
TRIES=${TRIES:-8}
for f in refs-build.json.gz tokenizer.json prompts.tgz; do test -s "$STAGE/$f" || { echo "GAVE_UP missing $STAGE/$f"; exit 1; }; done
exec 8> "$A/claim-bigsft-build.lock"   # next to the shared claim file: one launcher at a time
flock -n 8 || { echo "GAVE_UP another launch_build.sh is running"; exit 1; }
tpu=""; zone=""
PROBE='pgrep -fc "^bash run_build\.sh$" || true'   # anchored: the probe's own shell is "bash -c ...", not matched

stop_remote() {   # stop a build still running on the slice; succeed only if it is confirmed gone (or the slice is)
  [ -n "$tpu" ] || return 0
  local out
  for attempt in 1 2 3; do
    out=$(timeout 180 gcloud compute tpus tpu-vm ssh "$tpu" --zone="$zone" --project=vision-mix --worker=0 \
      --command='pkill -TERM -f "^bash run_build\.sh$"; sleep 5; pkill -KILL -f "build_set\.py --refs"; sleep 2; echo "LEFT $(pgrep -fc "^bash run_build\.sh$" || true)"' 2>&1)
    if grep -E '^ERROR: \(gcloud' <<<"$out" | grep -qE 'PREEMPTED|NOT_FOUND|terminal state|was not found'; then return 0; fi
    grep -q '^LEFT 0$' <<<"$out" && return 0
    sleep 60
  done
  echo "GAVE_UP could not confirm the build stopped on $tpu; claim kept in $CLAIM_FILE for a manual check"
  trap - EXIT
  exit 1
}

release() {   # observe ABSENT until Jobman closes the claim (it needs two observations >= 30 s apart, claim age >= 10 min)
  [ -s "$CLAIM_FILE" ] || return 0
  for i in $(seq 1 30); do
    r=$(python3 $A/claim_slot.py release bigsft-build 2>&1 | tail -1)
    if grep -qE '"(CLOSED|LOST)"' <<<"$r"; then rm -f "$CLAIM_FILE"; return 0; fi
    sleep 40
  done
  echo "GAVE_UP claim in $CLAIM_FILE not closed after 20 min: $r"
  trap - EXIT
  exit 1   # never take a new claim over one we could not close (the token file would be overwritten)
}
done_ok=0
trap '[ $done_ok = 1 ] || stop_remote; release' EXIT
trap 'exit 143' TERM INT HUP

ssh_vm() {   # ssh_vm TPU ZONE CMD -> CMD's stdout; returns 2 only when gcloud itself says the slice is gone
  local out rc
  out=$(timeout 180 gcloud compute tpus tpu-vm ssh "$1" --zone="$2" --project=vision-mix --worker=0 --command="$3" 2>&1)
  rc=$?
  if grep -E '^ERROR: \(gcloud' <<<"$out" | grep -qE 'PREEMPTED|NOT_FOUND|terminal state|was not found'; then return 2; fi
  grep -E '^(STATE|started|RUNNING_BUILD) ' <<<"$out"
  return $rc
}

if [ -s "$CLAIM_FILE" ]; then   # a claim left by an earlier run: stop its build, then release it, before a new claim
  tpu=$(python3 -c "import json;print(json.load(open('$CLAIM_FILE'))['tpu'])")
  zone=$(python3 -c "import json;print(json.load(open('$CLAIM_FILE'))['zone'])")
  stop_remote
  release
fi
for try in $(seq 1 "$TRIES"); do
  tpu=""; zone=""; claim=""
  for i in $(seq 1 36); do   # up to 6 h for a free slot
    claim=$(python3 $A/claim_slot.py claim us-east5 bigsft-build "$ACCS" 2>/dev/null | tail -1)
    [ -n "$claim" ] && break
    sleep 600
  done
  [ -z "$claim" ] && { echo "GAVE_UP no free slot in 6 h (try $try)"; exit 1; }
  tpu=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['tpu'])" "$claim")
  zone=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['zone'])" "$claim")
  echo "try $try: claimed $tpu ($zone)" >&2
  # A build already running there (an earlier launch whose acknowledgement was lost): watch it, don't restage.
  running=$(ssh_vm "$tpu" "$zone" "echo \"RUNNING_BUILD \$($PROBE)\"" | awk '{print $2}')
  if ! [[ "$running" =~ ^[0-9]+$ ]]; then
    echo "try $try: could not probe $tpu; not staging, watching instead" >&2   # never restage over an unknown state
  elif [ "$running" -gt 0 ]; then
    echo "try $try: a build is already running on $tpu; watching it" >&2
  else
    ok=1
    ssh_vm "$tpu" "$zone" 'mkdir -p ~/bigsft && rm -f ~/bigsft/selection-60k.parquet && echo "started ok"' | grep -q started || ok=0
    if [ $ok = 1 ]; then
      timeout 900 gcloud compute tpus tpu-vm scp --zone="$zone" --project=vision-mix --worker=0 \
        bigsft/run_build.sh bigsft/build_set.py bigsft/survey_sources.py eval/devset/overlap.py \
        "$STAGE/refs-build.json.gz" "$STAGE/tokenizer.json" "$STAGE/prompts.tgz" "$tpu:~/bigsft/" >/dev/null 2>&1 || ok=0
    fi
    if [ $ok = 1 ]; then
      ssh_vm "$tpu" "$zone" 'cd ~/bigsft && rm -rf prompts && tar xzf prompts.tgz && rm -f BUILD_DONE BUILD_FAIL && (setsid nohup bash run_build.sh >/dev/null 2>&1 < /dev/null &) && echo "started build"' | grep -q started || ok=0
    fi
    if [ $ok = 0 ]; then echo "try $try: staging failed on $tpu; releasing" >&2; stop_remote; release; continue; fi
    echo "try $try: build started on $tpu" >&2
  fi
  errors=0; dead=0
  while true; do
    sleep 600
    st=$(ssh_vm "$tpu" "$zone" "cd ~/bigsft; if [ -e BUILD_DONE ]; then echo \"STATE BUILD_DONE \$(cat BUILD_DONE)\"; elif [ -e BUILD_FAIL ]; then echo \"STATE BUILD_FAIL \$(cat BUILD_FAIL)\"; else echo \"STATE RUNNING \$($PROBE)\"; fi")
    rc=$?
    if [ $rc = 2 ]; then echo "try $try: $tpu preempted during the build; releasing" >&2; release; continue 2; fi
    if [ $rc != 0 ] || [ -z "$st" ]; then
      errors=$((errors + 1))
      if [ $errors -ge 6 ]; then echo "try $try: no answer from $tpu for an hour; releasing" >&2; stop_remote; release; continue 2; fi
      continue
    fi
    errors=0
    case "$st" in
      "STATE BUILD_DONE"*) done_ok=1; echo "${st#STATE } tpu=$tpu"; exit 0 ;;
      "STATE BUILD_FAIL"*) done_ok=1; echo "${st#STATE } tpu=$tpu"; exit 1 ;;
      "STATE RUNNING 0")
        dead=$((dead + 1))
        if [ $dead -ge 2 ]; then echo "BUILD_FAIL build process gone without a marker tpu=$tpu"; exit 1; fi ;;
      *) dead=0 ;;
    esac
  done
done
echo "GAVE_UP after $TRIES tries"
exit 1
