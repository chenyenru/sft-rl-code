#!/usr/bin/env bash
# Stage 0 of the Qwen3.5-0.8B per-domain study on one TPU slice of us-east5 (v6e-8: 1 host x 8 chips; v6e-32: 8 hosts x
# 4 chips; v5p-8/16/32/64: 1/2/4/8 hosts x 4 chips), one of any number of slices working on the same run at once
# (user 2026-12-17: "use all tpus i have for these experiments", "launch more drivers, use every free slot").
#
#   run_stage0.sh RUN_ID HOST_INDEX NUM_HOSTS DRIVER_ID SLICE_TAG DEADLINE ACCELERATOR
#
# DEADLINE (epoch seconds): the script does nothing when started after it (a launch that arrived late, after the
# driver had already given up on the slice).
#
# driver.py starts it on each worker as the transient system unit q35s0-SLICE_TAG (sudo systemd-run, as this user), so
# stopping that unit stops every process of the run on the worker (vLLM engines, Chromium, uploads) at once.
# DRIVER_ID names the controller driver (one slice at a time), SLICE_TAG the claim (unique per slice).
#
# Every worker of every slice runs the same loop until the run's final result exists (final.ok): take generation shards
# by lease, one process per chip; when every shard is done, one slice's worker 0 takes the gate lease and scores.
# Leases (create-only objects, gcs --if-generation-match) name "DRIVER SLICE HOST CHIP EPOCH"; the holder
# renews a running lease every RENEW seconds. A lease is taken over by the same driver's next slice at once (its old
# slice is gone) or by anyone once it is LEASE_TTL old (its holder stopped renewing). Leased work has a hard time limit.
# Publication is commit-once: an attempt uploads into its own folder att/SLICE-wH[-cC]/..., then creates the step's
# commit object (create-only) naming that folder; the first commit wins and nothing else is ever read, so a late or
# displaced attempt can never overwrite a result. The serving check and the data pack are leased the same way.
#
# On the VM: $B/src (per-domain-arms/{stage0,runs/splits,runs/items}), $B/venv-<pins>, $B/model-<revision>,
# $B/runs/RUN_ID/{data,items,splits,gens,final}, $B/logs, $B/status (worker 0, polled by driver.py: one line
# "SLICE_TAG STATE": "running: ...", "DONE" (then $B/final.line, $B/summary.line, $B/serving.line) or "FAIL: why"),
# $B/exit-ok-SLICE_TAG (this worker stopped because the run was finished).
# Bucket $GS = gs://rebecca_east5/qwen35-08b-per-domain/stage0/$RUN_ID (us-east5, this host's region; VMs only):
#   leases/NAME; commits (create-only, content = what they commit): serving.ok (the SERVING json line); serving.fail-SLICE-wH (one per failed attempt, plain writes; two stop the run),
#   pack.ok (the pack object), done/PASS-K (the shard's folder), final.ok (the gate's folder with final/, final.line,
#   summary.line); att/... (attempt folders); partial/PASS/... (running shards, read only to resume); fail-SLICE-wH. RUN_ID covers the staged code, items and the runtime pins (driver.py): a code change is a new run.
set -uo pipefail
RUN_ID=${1:?run id}; H=${2:?host index}; NH=${3:?number of hosts}; DRIVER_ID=${4:?driver id}; SLICE_TAG=${5:?slice tag}
DEADLINE=${6:?launch deadline}; ACC=${7:?accelerator type}
case $ACC in v6e-8|v6e-32|v6e-64|v5p-8|v5p-16|v5p-32|v5p-64) ;; *) exit 0;; esac
[ "$(date +%s)" -le "$DEADLINE" ] || exit 0
B=$HOME/q35s0
GS=gs://rebecca_east5/qwen35-08b-per-domain/stage0/$RUN_ID
SRC=$B/src/per-domain-arms
S0=$SRC/stage0
SHARDS=64
RUN_MODES=$(python3 -c "import json;print(','.join(json.load(open('$S0/protocol.json'))['run_modes']))") || exit 1
LEASE_TTL=1200
RENEW=300
LIMIT_SERVING=3600; LIMIT_PACK=14400; LIMIT_SHARD=7200; LIMIT_GATE=7200   # seconds; past them the work counts as failed
VLLM_TPU=vllm-tpu==0.35.0
DEPS=("math-verify[antlr4_9_3]==0.9.0" sympy pyarrow jinja2 pillow "tokenizers>=0.22,<1" rapidfuzz fuzzysearch tqdm
      beautifulsoup4 playwright pyyaml huggingface_hub)
RT_KEY=$(echo "$VLLM_TPU ${DEPS[*]}" | sha256sum | cut -c1-12)   # the venv and its marker follow the pins
PY=$B/venv-$RT_KEY/bin/python
# compile cache (user 2026-12-18, the shared-cache proposal): every engine is the protocol's one configuration, so the
# programs vLLM compiles (VLLM_XLA_CACHE_PATH) are the same for every process on the same runtime and accelerator type.
# The cache is seeded from the bucket before the first engine on a host and published once (create-only, first wins)
# after a host's first engine has compiled. Keyed by runtime pins, accelerator type, model revision and engine config.
ENG_KEY=$(python3 -c "import json;p=json.load(open('$B/src/per-domain-arms/stage0/protocol.json'));print(json.dumps([p['engine'],p['model']['revision']],sort_keys=True))" 2>/dev/null | sha256sum | cut -c1-12)
XC=$B/xla_cache-$RT_KEY-$ACC-$ENG_KEY
export VLLM_XLA_CACHE_PATH=$XC
XC_GS=gs://rebecca_east5/qwen35-08b-per-domain/xla_cache/$RT_KEY/$ACC/$ENG_KEY/cache.tar
RD=$B/runs/$RUN_ID
D=$RD/data; I=$RD/items; SP=$RD/splits
mkdir -p "$B/logs" "$B/state" "$B/work" "$RD"
exec 9> "$B/run.lock"
flock -n 9 || exit 0   # a second launch on the same worker (driver restart) leaves the running one alone
[ -e "$B/fence-$SLICE_TAG" ] && exit 0   # the driver has already killed this claim (driver.py fenced_kill)
# a new claim on a reused VM: nothing of an earlier claim's status or results is read as this one's
if [ "$(cat "$B/claim" 2>/dev/null)" != "$SLICE_TAG" ]; then
  rm -rf "$B/status" "$B/final.line" "$B/summary.line" "$B/serving.line" "$B/work"/* "$RD/final" "$B"/exit-ok-*
  echo "$SLICE_TAG" > "$B/claim"
fi
echo "ACK $SLICE_TAG $H" > "$B/ack"
exec >> "$B/logs/run.log" 2>&1
CHIPS=$(ls /dev/vfio/ 2>/dev/null | grep -c '^[0-9]' || true)
[ "${CHIPS:-0}" -gt 0 ] 2>/dev/null || CHIPS=$(ls /dev/accel* 2>/dev/null | wc -l)

say() { echo "$(date -u +%FT%TZ) w$H $*"; }
# timeout puts the call in a process group of its own and, at its deadline, signals that whole group (gcloud and its
# helpers); stop_tree tracks those groups too (it records the group of every process it has seen)
# A gcloud call that dies from a signal (exit >= 128: "Terminated", 143, seen on pack and cache downloads, uploads and
# create-only writes on 2026-12-18; never reproduced by hand) is retried, up to 3 attempts; an ordinary failure (not
# found, a failed precondition: exit 1) returns at once. A retried create-only write that had landed fails its
# precondition the second time, which commit() and lease() already read as "exists".
gcs_try() {   # gcs_try KILL_AFTER LIMIT ARGS...
  local k=$1 lim=$2 rc i; shift 2
  for i in 1 2 3; do
    timeout -k "$k" "$lim" gcloud storage "$@"; rc=$?
    { [ $rc -lt 128 ] || [ $i = 3 ]; } && return $rc
    echo "$(date -u +%FT%TZ) w${H:-?} gcloud storage $1 died (exit $rc); retry $i" >&2; sleep 5
  done
}
gcs() { gcs_try 30 1800 "$@"; }   # no bucket call may hang the run
gcs_short() { gcs_try 10 120 "$@"; }   # lease renewal: bounded, so the work's limit holds
export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False   # single-object uploads (as Vero's stage 0 does)
put() {   # put OBJ GEN CONTENT [short]: CONTENT (one line) uploaded from a file, not a stream (Vero's stage 0 does
          # conditional writes this way on these VMs; the first launch's stdin create-only probe was refused):
          # create-only when GEN is 0, only over generation GEN when GEN is a number, unconditionally when GEN is empty.
          # The error of a failed call is kept in $B/work/put.err.
  local f rc g=gcs; [ "${4:-}" = short ] && g=gcs_short
  f=$(mktemp "$B/work/put.XXXXXX") || { echo "mktemp failed in $B/work" > "$B/work/put.err" 2>/dev/null; return 1; }
  # a local write that fails (disk full) uploads nothing: a create-only object must never be empty or cut short
  if ! printf '%s\n' "$3" > "$f" || [ "$(cat "$f")" != "$3" ]; then
    echo "local write of the upload failed" > "$B/work/put.err" 2>/dev/null; rm -f "$f"; return 1
  fi
  if [ -n "$2" ]; then $g cp "$f" "$1" --if-generation-match="$2" > /dev/null 2> "$f.err"; else $g cp "$f" "$1" > /dev/null 2> "$f.err"; fi
  rc=$?; [ $rc = 0 ] || cp -f "$f.err" "$B/work/put.err" 2>/dev/null; rm -f "$f" "$f.err"; return $rc
}
status() {   # one line, keyed to the claim
  local one; one=$(echo "$*" | tr '\n\r' '  ' | head -c 900)
  if [ "$H" = 0 ]; then echo "$SLICE_TAG $one" > "$B/status.tmp" && mv -f "$B/status.tmp" "$B/status"; fi
  say "STATUS $one"
}
fail() { status "FAIL: $*"; put "$GS/fail-$SLICE_TAG-w$H" "" "$SLICE_TAG w$H $*"; exit 1; }
gexists() { gcs ls "$1" >/dev/null 2>&1; }
commit() {   # commit NAME CONTENT: create-only; 0 when this call created it, 2 when it already existed, 1 on an error
  put "$GS/$1" 0 "$2" && return 0
  gexists "$GS/$1" && return 2
  return 1
}
committed() { gcs cat "$GS/$1" 2>/dev/null; }
finished() { gexists "$GS/final.ok"; }

lease() {   # lease NAME [CHIP]: 0 when this worker (chip) holds NAME now (created, or taken over), else 1
  local obj="$GS/leases/$1" c=${2:-x} me now gen info od os oh oc ot
  now=$(date +%s); me="$DRIVER_ID $SLICE_TAG $H $c $now"
  put "$obj" 0 "$me" && return 0
  gen=$(gcs objects describe "$obj" --format='value(generation)' 2>/dev/null) || return 1
  info=$(gcs cat "$obj#$gen" 2>/dev/null) || return 1   # the content of exactly that generation
  read -r od os oh oc ot <<< "$info"
  [ "$od $os $oh $oc" = "$DRIVER_ID $SLICE_TAG $H $c" ] && return 0   # ours (this worker relaunched)
  if { [ "$od" = "$DRIVER_ID" ] && [ "$os" != "$SLICE_TAG" ]; } || [ $((now - ${ot:-0})) -gt $LEASE_TTL ]; then
    put "$obj" "$gen" "$me" && return 0
  fi
  return 1
}
renew() {   # renew NAME CHIP: 0 when the lease is still this worker's and its epoch was moved forward (atomically:
           # the write matches the generation just read). Each call is bounded to 2 min, so a renewal takes at most ~7 min.
  local obj="$GS/leases/$1" c=$2 gen info od os oh oc ot
  gen=$(gcs_short objects describe "$obj" --format='value(generation)' 2>/dev/null) || return 1
  info=$(gcs_short cat "$obj#$gen" 2>/dev/null) || return 1
  read -r od os oh oc ot <<< "$info"
  [ "$od $os $oh $oc" = "$DRIVER_ID $SLICE_TAG $H $c" ] || return 1
  put "$obj" "$gen" "$DRIVER_ID $SLICE_TAG $H $c $(date +%s)" short
}
holds() {   # holds NAME CHIP: the lease names this worker's chip
  local info od os oh oc ot
  info=$(gcs cat "$GS/leases/$1" 2>/dev/null) || return 1
  read -r od os oh oc ot <<< "$info"
  [ "$od $os $oh $oc" = "$DRIVER_ID $SLICE_TAG $H $2" ]
}
tree() {   # tree PID: the process and all its descendants, one per line
  local ch; echo "$1"; for ch in $(pgrep -P "$1"); do tree "$ch"; done
}
MYPG=$(ps -o pgid= -p $$ | tr -d ' ')   # this script's own process group: never signalled by stop_tree
STOP_GROUPS=""
live_of() {   # live_of: sets LIVE to the live processes of every group in STOP_GROUPS and the live descendants of each
              # of them, and adds every group seen among them to STOP_GROUPS (a timeout'ed storage call or a browser
              # moves to a group of its own, and stays reachable through it after its parent is gone). Called directly,
              # never in $(...), so that STOP_GROUPS keeps what it learns.
  local g p q
  LIVE=$(for g in $STOP_GROUPS; do for p in $(pgrep -g "$g"); do tree "$p"; done; done | sort -u | grep -v '^$')
  for p in $LIVE; do
    q=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')
    [ -n "$q" ] && [ "$q" != "$MYPG" ] && case " $STOP_GROUPS " in *" $q "*) ;; *) STOP_GROUPS="$STOP_GROUPS $q";; esac
  done
}
signal_all() {   # signal_all SIG: every live process of the tracked groups, and the groups themselves
  local g p
  live_of
  for p in $LIVE; do kill "-$1" "$p" 2>/dev/null; done
  for g in $STOP_GROUPS; do kill "-$1" -- "-$g" 2>/dev/null; done
}
stop_tree() {   # stop_tree PGID: the job runs in its own process group (run_leased starts it with set -m): TERM it and
                # every group seen in it, KILL what is left after 30 s (3 tries); 0 only when nothing of it is alive.
                # Never blocks on a leader that survived KILL.
  local i
  STOP_GROUPS=$1; live_of
  signal_all TERM
  for i in $(seq 30); do live_of; [ -z "$LIVE" ] && break; sleep 1; done
  for i in 1 2 3; do
    live_of; [ -z "$LIVE" ] && break
    signal_all KILL; sleep 2
  done
  kill -0 "$1" 2>/dev/null || wait "$1" 2>/dev/null
  live_of; [ -z "$LIVE" ]
}
run_leased() {   # run_leased NAME CHIP LIMIT CMD...: CMD in the background, its lease renewed, at most LIMIT seconds of
                 # wall time; 0 ok, 1 CMD failed, 3 displaced (lease lost), 4 ran out of time
  local name=$1 c=$2 limit=$3 pid t0 last; shift 3
  set -m; "$@" & pid=$!; set +m   # its own process group (pgid = pid): stop_tree reaches every process it forks
  t0=$(date +%s); last=$t0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 10
    if [ $(( $(date +%s) - t0 )) -ge "$limit" ]; then
      say "$name ran past ${limit}s: stopping it"; stop_tree "$pid" || fail "$name: processes left after stopping it"; return 4
    fi
    if [ $(( $(date +%s) - last )) -ge $RENEW ]; then
      if ! renew "$name" "$c"; then
        say "lease $name lost: stopping it"; stop_tree "$pid" || fail "$name: processes left after stopping it"; return 3
      fi
      last=$(date +%s)
    fi
  done
  wait "$pid" || return 1
  holds "$name" "$c" || return 3
}
chip_env() {   # one chip of this host for one process (base-eval's chip_env, single-chip bounds)
  local c=$1 port=$((8476 + $1))
  echo "TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=$c TPU_PROCESS_PORT=$port" \
       "TPU_PROCESS_ADDRESSES=127.0.0.1:$port CLOUD_TPU_TASK_ID=0"
}
serving_failed() {   # a committed success always wins. Failures are recorded per attempt (serving.fail-SLICE-wH); the run
                     # stops only once two different attempts have failed, so one failure (a flaky host, or a holder
                     # displaced while failing) stops nobody else, and the next lease holder tries again.
  local fails n
  fails=$(gcs ls "$GS/serving.fail-*" 2>/dev/null) || return 0
  n=$(echo "$fails" | grep -c 'serving.fail-')
  [ "$n" -ge 2 ] && ! gexists "$GS/serving.ok" && fail "serving check failed in $n attempts: $(gcs cat "$(echo "$fails" | tail -1)" 2>/dev/null | head -c 400)"
}
report_done() {   # worker 0: the run's lines (from the committed gate folder), then DONE
  local att; att=$(committed final.ok) || fail "final.ok unreadable"
  gcs cp "$GS/$att/final.line" "$GS/$att/summary.line" "$B/" >/dev/null || fail "final lines download"
  { printf 'SERVING '; committed serving.ok | head -c 3000; } > "$B/serving.line"
  status "DONE"; say "$(cat "$B/final.line")"
}

say "start run=$RUN_ID host=$H/$NH chips=$CHIPS driver=$DRIVER_ID slice=$SLICE_TAG"
if finished; then   # the run is already finished: report it, no setup
  touch "$B/exit-ok-$SLICE_TAG"
  [ "$H" = 0 ] && report_done
  exit 0
fi
[ "${CHIPS:-0}" -gt 0 ] || fail "no TPU chips visible"
command -v gcloud > /dev/null || fail "gcloud not on PATH ($PATH)"

# ---- setup (every worker) ----------------------------------------------------------------------------------------
if [ ! -e "$B/state/setup-$RT_KEY.done" ]; then
  status "running: setup"
  command -v pdftoppm >/dev/null || { sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq poppler-utils; } \
    || fail "poppler-utils install"
  command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ] || { curl -LsSf https://astral.sh/uv/install.sh | sh; } || fail "uv install"
  export PATH=$HOME/.local/bin:$PATH
  [ -x "$PY" ] || uv venv --python 3.12 "$B/venv-$RT_KEY" || fail "venv"
  timeout -k 60 3600 uv pip install --python "$PY" "$VLLM_TPU" "${DEPS[@]}" || fail "pip install"
  if [ "$H" = 0 ]; then   # olmOCR's MathTest renders with Chromium; a slice's worker 0 may run the gate
    sudo "$PY" -m playwright install-deps chromium && "$PY" -m playwright install chromium || fail "chromium"
  fi
  # the leases need create-only writes: a second create of the same object must be refused
  p="$GS/leases/_probe-$SLICE_TAG-$H"
  # a fresh VM's snapd refreshes google-cloud-cli in its first minutes and kills running gcloud calls ("Terminated",
  # the 2026-12-18 07:54 launch): hold snap refreshes for the run, and give the probe three tries
  command -v snap > /dev/null && { sudo snap refresh --hold=72h > /dev/null 2>&1 || true; }
  for try in 1 2 3; do put "$p" 0 a && break; [ $try = 3 ] && fail "bucket create-only write refused: $(tail -2 "$B/work/put.err" 2>/dev/null | tr '\n' ' ' | head -c 400)"; gcs rm "$p" > /dev/null 2>&1; sleep 30; done
  if put "$p" 0 b; then fail "bucket preconditions not enforced"; fi
  gcs rm "$p" >/dev/null 2>&1
  touch "$B/state/setup-$RT_KEY.done"
fi
export PATH=$HOME/.local/bin:$PATH HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false

# ---- model (every worker): the pinned snapshot in a folder of its own revision, every file hashed ---------------
MREV=$("$PY" -c "import json;print(json.load(open('$S0/protocol.json'))['model']['revision'])")
M=$B/model-${MREV:0:12}
if [ ! -e "$B/state/model-$MREV.done" ]; then
  status "running: model"
  rm -rf "$M"
  timeout -k 60 3600 "$PY" "$S0/fetch.py" model --dir "$M" || fail "model fetch"
  touch "$B/state/model-$MREV.done"
fi

# ---- compile cache: seed this host's from the bucket once (a missing or unreadable cache only costs compile time) ---
cache_seed() {   # until this host has a copy of the published cache: called before its first engine and again
                 # before generation (the serving check may have published it in between)
  mkdir -p "$XC"
  [ -e "$XC/.from_bucket" ] && return 0
  if gexists "$XC_GS" && gcs cp "$XC_GS" "$B/work/xla_cache.tar" >/dev/null 2>&1 \
     && tar -C "$XC" -xf "$B/work/xla_cache.tar" 2>/dev/null; then
    touch "$XC/.from_bucket"; say "compile cache seeded from the bucket ($(du -sh "$XC" | cut -f1))"
  fi
  rm -f "$B/work/xla_cache.tar"; return 0
}
cache_publish() {   # only where no engine on this host is running (after the serving check, after this host's
                    # generation): no entry is half-written while it is archived; create-only, the first publisher wins
  [ -e "$XC/.published" ] && return 0
  # nothing compiled here yet (every shard was taken elsewhere): publish nothing, so an empty archive never takes the key
  [ -n "$(find "$XC" -type f ! -name .from_bucket ! -name .published -print -quit 2>/dev/null)" ] || return 0
  gexists "$XC_GS" && { touch "$XC/.published"; return 0; }
  if tar -C "$XC" --exclude=.from_bucket --exclude=.published -cf "$B/work/xla_cache.tar" . 2>/dev/null \
     && gcs cp "$B/work/xla_cache.tar" "$XC_GS" --if-generation-match=0 >/dev/null 2>&1; then
    touch "$XC/.published"; say "compile cache published ($(du -sh "$B/work/xla_cache.tar" | cut -f1))"
  fi
  rm -f "$B/work/xla_cache.tar"; return 0
}
cache_seed

# ---- serving check (once per run: one worker 0 takes the lease; chip 0, as every generation process runs) --------
if [ "$("$PY" -c "import json;print(json.load(open('$S0/protocol.json'))['serving'].get('enabled', True))")" = False ]; then
  # user 2026-12-18 'yes skip it and launch now': no serving check; the marker records that it was skipped
  until gexists "$GS/serving.ok"; do commit serving.ok '{"skipped": true}'; [ $? = 1 ] && sleep 30; done
fi
until gexists "$GS/serving.ok"; do
  serving_failed
  if [ "$H" = 0 ] && lease serving 0; then
    status "running: serving check"
    serve() { env $(chip_env 0) "$PY" "$S0/serving_check.py" --model-dir "$M" --data "$B/work/serving-data" \
                > "$B/work/serving.out" 2>&1; local rc=$?; echo $rc > "$B/work/serving.rc"; return $rc; }
    run_leased serving 0 $LIMIT_SERVING serve; rc=$?
    [ $rc = 3 ] && continue                                   # displaced: another worker's check counts
    if [ "$(cat "$B/work/serving.rc" 2>/dev/null)" = 3 ]; then   # the ChartQA inputs, not the model: no failure record
      fail "serving check could not run its ChartQA inputs: $(grep '^SERVING ' "$B/work/serving.out" | tail -1 | head -c 400)"
    fi
    line=$(grep '^SERVING ' "$B/work/serving.out" | tail -1)
    [ $rc = 4 ] && line="serving check ran past ${LIMIT_SERVING}s"   # a timeout is a failed attempt too
    say "$line"
    if [ $rc = 0 ] && [ -n "$line" ]; then
      commit serving.ok "${line#SERVING }"; [ $? = 1 ] && fail "bucket write"
      cache_publish
    else
      # this attempt's failure (serving_failed stops the run once two attempts have failed); this slice stops either way
      gexists "$GS/serving.ok" && continue
      put "$GS/serving.fail-$SLICE_TAG-w$H" "" "${line:-$(tail -3 "$B/work/serving.out" | tr '\n' ' ' | head -c 600)}" \
        || fail "bucket write"
      fail "serving check: $(echo "${line:-$(tail -3 "$B/work/serving.out")}" | head -c 600)"
    fi
  else
    status "running: waiting for the serving check"; sleep 30
  fi
done

# ---- data pack (once per run; every worker unpacks it into its run folder) ----------------------------------------
# data cache (user 2026-12-18 'save the done one to bucket'): fetch.py and splits.py output, shared across runs in the
# region's bucket under data_cache/KEY (data_cache_key.py): base.tar (splits/ and data/ without the PaperScorer-Vision
# pages) and psv.tar (data/paperscorer-vision). A hit downloads them and runs only items.py; a miss builds everything
# and then publishes both, create-only.
DC_GS=${GS%/stage0/*}/data_cache/$(python3 "$S0/data_cache_key.py" "$SRC") || exit 1
build_pack() {
  if gexists "$DC_GS/base.tar" && gexists "$DC_GS/psv.tar"; then
    say "data cache hit: $DC_GS"
    gcs cp "$DC_GS/base.tar" "$DC_GS/psv.tar" "$B/work/" >/dev/null && tar -C "$RD" -xf "$B/work/base.tar" \
      && tar -C "$RD" -xf "$B/work/psv.tar" && rm -f "$B/work/base.tar" "$B/work/psv.tar" || return 1
    cp -f "$SRC"/runs/splits/*.json "$SP/" && cp -f "$SRC"/runs/items/*.jsonl "$I/" || return 1
    "$PY" "$S0/items.py" host --splits "$SP" --data "$D" --out "$I" --model-dir "$M" && pack_tar
    return
  fi
  say "data cache miss: $DC_GS"
  fetch_all && pack_tar || return 1
  # publish for later runs; a failure here costs only the next run's time
  (cd "$RD" && tar -cf "$B/work/base.tar" splits $(ls data | grep -v '^paperscorer-vision$' | sed 's#^#data/#') \
     data/paperscorer-vision/ids.json && tar -cf "$B/work/psv.tar" data/paperscorer-vision) \
    && gcs cp "$B/work/base.tar" "$DC_GS/base.tar" --if-generation-match=0 >/dev/null 2>&1 \
    && gcs cp "$B/work/psv.tar" "$DC_GS/psv.tar" --if-generation-match=0 >/dev/null 2>&1 && say "data cache published"
  rm -f "$B/work/base.tar" "$B/work/psv.tar"; return 0
}
pack_tar() {
  tar -C "$RD" -cf "$B/work/pack.tar" items splits data/chartqa data/vero_images data/olmocr-synthmix/bench_data \
    data/olmocr-bench/bench_data data/paperscorer-vision
}
fetch_all() {
  "$PY" "$S0/fetch.py" base --data "$D" && "$PY" "$S0/fetch.py" vision-ids --data "$D" \
  && "$PY" "$S0/splits.py" ocr --synthmix "$D/olmocr-synthmix" --out "$SP" \
  && "$PY" "$S0/splits.py" paperscorer --text-dir "$D/paperscorer-text" --vision-ids "$D/paperscorer-vision/ids.json" --out "$SP" \
  && "$PY" "$S0/fetch.py" rows --data "$D" --items "$I" --splits "$SP" \
  && "$PY" "$S0/items.py" host --splits "$SP" --data "$D" --out "$I" --model-dir "$M"
}
until [ -e "$RD/pack.done" ]; do
  if gexists "$GS/pack.ok"; then
    status "running: unpack"
    rm -rf "$I" "$SP" "$D"
    obj=$(committed pack.ok) || fail "pack.ok unreadable"
    gcs cp "$GS/$obj" "$B/work/pack.tar" >/dev/null && tar -C "$RD" -xf "$B/work/pack.tar" || fail "pack download"
    rm -f "$B/work/pack.tar"
    touch "$RD/pack.done"
  elif [ "$H" = 0 ] && lease pack 0; then
    status "running: data"
    rm -rf "$D" "$I" "$SP"; mkdir -p "$D" "$I" "$SP"
    cp -f "$SRC"/runs/splits/*.json "$SP/" && cp -f "$SRC"/runs/items/*.jsonl "$I/" || fail "staged splits/items"
    run_leased pack 0 $LIMIT_PACK build_pack; rc=$?
    if [ $rc = 3 ]; then rm -f "$B/work/pack.tar"; continue; fi   # displaced: another worker builds it
    [ $rc = 0 ] || fail "data build failed or ran out of time (rc $rc; see logs/run.log)"
    obj="att/$SLICE_TAG-w$H-$(date +%s)/pack.tar"
    gcs cp "$B/work/pack.tar" "$GS/$obj" >/dev/null || fail "pack upload"
    commit pack.ok "$obj"; [ $? = 1 ] && fail "pack commit"
    rm -f "$B/work/pack.tar"
    continue   # unpack the committed pack: this one, or the one whose commit came first
  else
    serving_failed
    status "running: waiting for the data pack"; sleep 30
  fi
done

# ---- generation and gate: loop until the run's final result exists -------------------------------------------------
cache_seed   # the serving check may have published the cache since this host's first look
gen_shard() {   # gen_shard PASS K CHIP: 0 published, 1 failed, 3 displaced
  local pass=$1 k=$2 c=$3 out=$RD/gens/$1 items modes rc
  # protocol run_modes (user 2026-12-18 'only run on thinking mode btw. no need to testing non-thinking')
  if [ "$pass" = subset ]; then items="$I/*.subset.jsonl"; else items="$I/*.bench.jsonl"; fi
  modes=$RUN_MODES
  mkdir -p "$out"
  rm -f "$out"/gen-*-"${k}of$SHARDS".jsonl
  gcs cp "$GS/partial/$pass/gen-*-${k}of$SHARDS.jsonl" "$out/" >/dev/null 2>&1 || true   # resume a lost slice's lines
  run_leased "$pass-$k" "$c" $LIMIT_SHARD env $(chip_env "$c") "$PY" "$S0/gen.py" --items "$items" --model-dir "$M" \
    --data "$D" --out "$out" --modes "$modes" --shard "$k/$SHARDS" >> "$B/logs/gen-$pass-$k.log" 2>&1; rc=$?
  [ $rc = 4 ] && return 1
  [ $rc = 0 ] || return $rc
  local att="att/$SLICE_TAG-w$H-c$c-$(date +%s)/$pass-$k"
  gcs cp "$out"/gen-*-"${k}of$SHARDS".jsonl "$GS/$att/" >/dev/null || return 1
  commit "done/$pass-$k" "$att"; [ $? = 1 ] && return 1   # 2: another attempt committed first; its files count
  return 0
}
chip_worker() {   # chip_worker CHIP: one sweep over every shard, taking each one it can lease; 1 on a failed shard
  local c=$1 pass k j rc
  for pass in subset bench; do
    for ((j = 0; j < SHARDS; j++)); do
      k=$(( (j + c + H * CHIPS) % SHARDS ))   # each chip starts at a different shard
      gexists "$GS/done/$pass-$k" && continue
      lease "$pass-$k" "$c" || continue
      gexists "$GS/done/$pass-$k" && continue
      say "chip $c: shard $pass-$k"
      gen_shard "$pass" "$k" "$c"; rc=$?
      if [ $rc = 1 ]; then
        # the error's last lines reach the driver's log through the FAIL status (the VM and its logs may be gone later)
        # the log's last lines that are not warnings (an exception's last lines, or a SystemExit message)
        grep -av 'WARNING' "$B/logs/gen-$pass-$k.log" | grep -av '^\s*$' | tail -4 | tr '\n' ' ' | tail -c 500 \
          > "$B/work/genfail-c$c" 2>/dev/null
        say "chip $c: shard $pass-$k FAILED: $(cat "$B/work/genfail-c$c" 2>/dev/null)"; return 1
      fi
      if finished; then return 0; fi
    done
  done
  return 0
}
sync_loop() {   # every 10 min, upload running shards' lines to partial/ (read only to resume; never the final gen/)
  local pass f k
  while sleep 600; do
    for pass in subset bench; do
      for f in "$RD/gens/$pass"/gen-*.jsonl; do
        [ -e "$f" ] || continue
        k=$(basename "$f" | sed -E "s/.*-([0-9]+)of$SHARDS[.]jsonl/\\1/")
        gexists "$GS/done/$pass-$k" || gcs cp "$f" "$GS/partial/$pass/" >/dev/null 2>&1
      done
    done
  done
}
all_done() { local pass k; for pass in subset bench; do for ((k = 0; k < SHARDS; k++)); do
  gexists "$GS/done/$pass-$k" || return 1; done; done; }
run_gate() {   # every shard's committed folder, scored
  rm -rf "$RD/gens-all" && mkdir -p "$RD/gens-all/subset" "$RD/gens-all/bench" || return 1
  local pass k att
  for pass in subset bench; do for ((k = 0; k < SHARDS; k++)); do
    att=$(committed "done/$pass-$k") || return 1
    gcs cp "$GS/$att/*.jsonl" "$RD/gens-all/$pass/" >/dev/null || return 1
  done; done
  "$PY" "$S0/gate.py" --items "$I/*.jsonl" --gens "$RD/gens-all/*/gen-*.jsonl" --data "$D" --out "$RD/final" --modes "$RUN_MODES" \
    > "$B/work/gate.out" 2>&1 || return 1
  grep '^FINAL ' "$B/work/gate.out" | tail -1 > "$B/work/final.line"
  "$PY" - "$RD/final/summary.json" > "$B/work/summary.line" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))['summary']
r = lambda x: None if x is None else round(100 * x, 1)
print('SUMMARY ' + json.dumps({k: [r(v['accuracy']), r(v['se']), r(v['cap_rate']), r(v['loop_rate']),
                                   r(v['extractable_rate'])] + ([round(v['auc'], 3)] if v.get('auc') is not None else [])
                                   + ([r(v['olmocr_bench_score'])] if v.get('olmocr_bench_score') is not None else [])
                               for k, v in s.items()}, separators=(',', ':')))
EOF
}
status "running: generation"
rm -f "$B"/work/genfail-c*   # an earlier claim's error on this VM is not this one's
sync_loop & SYNC=$!
trap 'kill $SYNC 2>/dev/null' EXIT
until finished; do
  cache_seed   # a no-op once seeded; otherwise picks up a cache another host published since the last sweep
  pids=()
  for ((c = 0; c < CHIPS; c++)); do chip_worker "$c" & pids+=($!); done
  for p in "${pids[@]}"; do
    wait "$p" || fail "generation failed: $(cat "$B"/work/genfail-c* 2>/dev/null | head -c 600)"
  done
  cache_publish   # every engine on this host has exited: nothing is writing to the cache
  finished && break
  if all_done; then
    if [ "$H" = 0 ] && ! finished && lease gate 0 && ! finished; then
      status "running: gate"
      run_leased gate 0 $LIMIT_GATE run_gate; rc=$?
      [ $rc = 1 ] || [ $rc = 4 ] && fail "gate (rc $rc): $(tail -3 "$B/work/gate.out" 2>/dev/null | head -c 600)"
      if [ $rc = 0 ] && ! finished; then
        att="att/$SLICE_TAG-w$H-$(date +%s)/gate"
        gcs cp "$RD/final/*" "$GS/$att/final/" >/dev/null \
          && gcs cp "$B/work/final.line" "$B/work/summary.line" "$GS/$att/" >/dev/null || fail "final upload"
        commit final.ok "$att"; [ $? = 1 ] && fail "final commit"
      fi
    else
      status "running: waiting for the gate"
    fi
  else
    status "running: generation (waiting for shards other slices hold)"
  fi
  sleep 60
done
kill $SYNC 2>/dev/null; wait $SYNC 2>/dev/null
touch "$B/exit-ok-$SLICE_TAG"
if [ "$H" = 0 ]; then report_done; fi
say "worker done"
