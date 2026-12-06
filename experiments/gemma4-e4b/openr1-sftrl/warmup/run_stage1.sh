#!/usr/bin/env bash
# Warmup stage 1 (DESIGN-WARMUP.md) on one host of a us-east5 TPU VM, or of a europe-west4 v6e with
# WARMUP_REGION=europe-west4, started detached with setsid by the controller (README.md).
#   run_stage1.sh survey RUN                   worker 0: survey_sources.py; uploads pilot-prompts.jsonl early
#   run_stage1.sh pilot RUN ACC                worker 1: the Qwen3.8-27B teacher, one vLLM engine over the host's
#                                              4 chips (tensor parallel 4), then score. ACC: v5p-16, v5p-32,
#                                              v6e-16 or v6e-32 (Vero's per-host split on all four; max_num_seqs
#                                              64 on v5p, 32 on v6e, retried once at 16 on RESOURCE_EXHAUSTED)
#   run_stage1.sh distill RUN ACC              stage 2 (stage2.py) on this host, one of any number of hosts on any
#                                              number of slices sharing the run's chunk ledger: the same teacher and
#                                              engine over the survey's kept prompts, chunk by chunk, until the run's
#                                              targets are met. ACC: v5p-8..512 or v6e-16..256 (4 chips per host).
#                                              Needs WARMUP_PROMPTS_RUN (the stage-1 survey) and WARMUP_LAUNCH.
#                                              Outputs under .../warmup/stage2/RUN/
# RUN names this attempt: every output goes under gs://<region bucket>/gemma4-e4b-openr1-sftrl/warmup/stage1/RUN/ and
# ~/warmup/<role dir>-RUN, so an earlier attempt's files are never read. Each region reads and writes only its own
# bucket (rebecca_east5 or rebecca_europe_west4); the VM's zone must be in WARMUP_REGION. The survey downloads from
# Hugging Face. The teacher is copied from the bucket copy in us-east5, and in europe-west4 downloaded from Hugging Face
# at the pinned revision (no cross-region copy; user 2026-11-30: "try europe-west4 v6e slices too"). Each host leaves one line in ~/warmup/DONE-RUN, or a
# reason in ~/warmup/FAIL-RUN. Both are written only after every child process has exited and the teacher snapshot is
# deleted (or FAIL says it wasn't), so the controller may release the slice as soon as either exists.
# Deadlines: the pilot prompts must appear within 2.5 h of the start, the engine gets 75 min, scoring 20 min, the
# survey 3 h; one absolute limit per host covers setup through cleanup (survey 3.5 h, pilot 4.5 h). Every step that
# can take long runs as a background job that the script waits on, so the deadline's TERM is handled at once. The
# script leads its own process group (it re-executes itself under setsid if needed), every timeout runs with
# --foreground so its children stay in that group, and cleanup waits until the group is empty before writing FAIL.
# Staged layout: ~/warmup/{run_stage1.sh, survey_sources.py, pilot.py, domain.py, overlap.py, teacher_qwen38.json,
# refs.json.gz, prompts/ (shared_format.py, shared_system_prompt.txt, chat_template.jinja)}
# errexit without -E: an ERR trap inherited by $(...) subshells would run cleanup inside them. A failure exits the
# script, and the EXIT handler (on_exit) writes FAIL for any exit that left neither marker.
set -euo pipefail
# lead our own process group, so cleanup can stop every descendant (vLLM's worker processes included) as one group.
# A descendant that starts its own session (setsid) would escape it: README's check confirms none is left.
if [[ $(ps -o pgid= $$ | tr -d ' ') != "$$" ]]; then exec setsid bash "$0" "$@"; fi
dir=$HOME/warmup
role=${1:?survey, pilot or distill}; run=${2:?RUN id}; acc=${3:-}
# both RUN ids name bucket prefixes and local files: a UTC stamp only (no marker can be written for a bad one; the
# controller's check then shows no .err line)
for id in "$run" "${WARMUP_PROMPTS_RUN:-$run}"; do
  [[ $id =~ ^[0-9]{8}T[0-9]{6}Z$ ]] || { echo "bad RUN id '$id' (expected YYYYMMDDTHHMMSSZ)" >&2; exit 2; }
done
[[ $role == survey || $role == pilot || $role == distill ]] || { echo "bad role '$role'" >&2; exit 2; }
# a stage-2 RUN is relaunched under the same RUN (its bucket resume key), so its local markers, log and work dir carry
# the launch's own tag too (WARMUP_LAUNCH, required for distill): a relaunch on the same host never reads an old marker
launch=${WARMUP_LAUNCH:-}
if [[ $role == distill && ! $launch =~ ^[0-9]{6}$ ]]; then echo "distill needs WARMUP_LAUNCH=HHMMSS, got '$launch'" >&2; exit 2; fi
if [[ $role == distill ]]; then tag=$run-$launch; else tag=$run; fi   # survey and pilot ignore WARMUP_LAUNCH
# one stage-2 worker per RUN per host: the lock is taken before anything is cleared, and every child inherits it, so
# a second start (a retried SSH) exits here while the first worker or any of its processes is alive
if [[ $role == distill ]]; then
  exec 9>> "$dir/distill-$run.lock"
  flock -n 9 || { echo "another stage-2 worker of $run is running on this host" >&2; exit 3; }
fi
if [[ $role == distill ]]; then   # (no marker yet: these exit before the traps, like a bad RUN id)
  (( $# == 3 )) || { echo "distill takes RUN and ACC only, got $# arguments" | tee -a "$dir/$role-$tag.err" "$dir/FAIL-$tag" >&2; exit 2; }
  # WARMUP_KEY_PART=MOD:R[,R...]: this region's part of the prompt pool (regions get disjoint parts)
  keypart=${WARMUP_KEY_PART:-1:0}
  [[ $keypart =~ ^([0-9]+):([0-9]+(,[0-9]+)*)$ ]] \
    || { echo "bad WARMUP_KEY_PART '$keypart'" | tee -a "$dir/$role-$tag.err" "$dir/FAIL-$tag" >&2; exit 2; }
  # this host's name in the run's leases and records: the VM's hostname (unique per host and slice) and the launch
  worker=$(hostname -s | tr -c 'A-Za-z0-9._\n-' '-' | head -c 60)-$launch
  [[ -n ${WARMUP_PROMPTS_RUN:-} ]] \
    || { echo "distill needs WARMUP_PROMPTS_RUN (the stage-1 survey)" | tee -a "$dir/$role-$tag.err" "$dir/FAIL-$tag" >&2; exit 2; }
fi
region=${WARMUP_REGION:-us-east5}
case $region in
  us-east5) bucket=rebecca_east5 ;;
  europe-west4) bucket=rebecca_europe_west4 ;;
  *) # nothing has started yet, so FAIL can be written at once (the controller's check reads it)
     echo "bad WARMUP_REGION '$region' (us-east5 or europe-west4)" | tee -a "$dir/$role-$tag.err" "$dir/FAIL-$tag" >&2
     exit 2 ;;
esac
err=$dir/$role-$tag.err
model=""
start=$(date +%s)
# DONE-RUN / FAIL-RUN: this attempt's markers only, so a marker left by an earlier attempt is never read as this one's
done_f=$dir/DONE-$tag; fail_f=$dir/FAIL-$tag
others() {   # every live process in our process group but this shell and the subshell running this listing
  local p ppid stat
  for p in $(pgrep -g "$$"); do   # pgrep leaves itself out
    # skip this shell, the listing's subshell and its own children (the subshell that ran pgrep), and zombies
    [[ $p == "$$" || $p == "$BASHPID" ]] && continue
    read -r ppid stat < <(ps -o ppid=,stat= -p "$p" 2>/dev/null) || continue   # already gone
    [[ $ppid == "$BASHPID" || $stat == Z* ]] || echo "$p"
  done
}
drain() {   # stop every other process in our group (TERM, up to 90 s, then KILL); sets $left_n to how many remain.
  # Runs in this shell (never as $(drain)), which ignores TERM from then on: every caller exits right after.
  local n
  trap '' TERM INT HUP
  kill -TERM -- -$$ 2>/dev/null || true   # we ignore TERM here; every descendant gets it, timeout's children too
  for _ in $(seq 1 90); do [[ -z $(others) ]] && break; sleep 1; done
  n=$(others)
  [[ -z $n ]] || kill -KILL $n 2>/dev/null || true   # (an empty kill would fail and, on the success path, trip errexit)
  sleep 2
  n=$(others); left_n=$(wc -w <<< "$n")
}
die() {   # stop the whole process group, wait until it is empty (bounded), clean up (bounded), then always write FAIL
  set +e
  local left=""
  drain
  (( left_n > 0 )) && left="; $left_n processes still running after KILL"
  if [[ -n $model ]] && ! timeout -k 10 300 rm -rf "$model"; then left="$left; snapshot $model NOT deleted"; fi
  echo "$1$left; $(tail -c 300 "$err" 2>/dev/null | tr '\n' ' ')" > "$fail_f"
}
# every caller exits right after die: it turns errexit off so its own cleanup can't stop it before FAIL is written
watchdog="" err_line=""
on_exit() {   # every exit: FAIL if no marker was written (an errexit failure), then stop the watchdog
  local rc=$?
  trap - EXIT
  if [[ ! -e $done_f && ! -e $fail_f ]]; then die "exit $rc${err_line:+ after line $err_line}"; fi
  [[ -z $watchdog ]] || kill "$watchdog" 2>/dev/null || true
}
trap 'err_line=$LINENO' ERR   # top-level failures only (no -E); tells FAIL where it stopped
trap on_exit EXIT
trap 'die "terminated"; exit 143' TERM INT HUP
cd "$dir"
rm -f "$done_f" "$fail_f" "$done_f.tmp"
: > "$err"
# run a command as a background job and wait for it: bash runs the TERM trap as soon as a signal interrupts `wait`,
# but only after a foreground command finishes
bg() { "$@" & wait $!; }
# The absolute deadline. The watchdog is disowned (die's job kill and wait skip it); it kills its own sleep when
# this script exits (EXIT trap), and before signalling it checks that our pid still runs this script.
watch() {
  trap - ERR
  set +e
  local s
  trap 'kill "$s" 2>/dev/null; exit 0' TERM
  sleep "$1" & s=$!
  wait "$s"
  if tr '\0' ' ' < "/proc/$2/cmdline" 2>/dev/null | grep -q run_stage1.sh; then kill -TERM "$2"; fi
}
# WARMUP_LIMIT_S: tests, and the stage-2 fleet, which sets each slice's limit from the chip-hours left in the budget
limit=${WARMUP_LIMIT_S:-$(case $role in survey) echo 12600 ;; pilot) echo 16200 ;; *) echo 43200 ;; esac)}
[[ $limit =~ ^[0-9]+$ ]] && (( limit >= 60 && limit <= 43200 )) || { die "bad WARMUP_LIMIT_S '$limit'"; exit 1; }
watch "$limit" $$ &
watchdog=$!
disown "$watchdog"
root=gs://$bucket/gemma4-e4b-openr1-sftrl/warmup
if [[ $role == distill ]]; then dest=$root/stage2/$run; else dest=$root/stage1/$run; fi
md() {   # one metadata value, or empty: a failed or timed-out read may hold a partial answer, so it counts as empty.
  # -q skips any curlrc and --noproxy keeps a proxy from answering for the metadata server
  local v
  v=$(timeout --foreground -k 5 20 curl -q -sf --noproxy '*' -H 'Metadata-Flavor: Google' \
    "http://metadata.google.internal/computeMetadata/v1/instance/$1" 2>/dev/null) || v=""
  printf '%s' "$v"
}
# the bucket must be this VM's region's: a wrong WARMUP_REGION would write across regions. An unreadable zone is fatal.
zone=$(md zone)
if [[ ! $zone =~ ^projects/[0-9]+/zones/${region}-[a-z]$ ]]; then die "VM zone '$zone' is not in $region (WARMUP_REGION)"; exit 1; fi
# a re-pilot (new RUN, new teacher-side settings) may reuse an earlier RUN's survey: WARMUP_PROMPTS_RUN names it, and the
# prompts, shortfall note and pool counts are read from that prefix (same bucket); outputs still go under this RUN
src_run=${WARMUP_PROMPTS_RUN:-$run}
if [[ ! $src_run =~ ^[0-9]{8}T[0-9]{6}Z$ ]]; then die "bad WARMUP_PROMPTS_RUN '$src_run'"; exit 1; fi
pdest=$root/stage1/$src_run
gemma_rev=11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd
uv=$HOME/.local/bin/uv
if ! test -x "$uv"; then
  bg timeout --foreground -k 30 300 curl -LsSf --max-time 280 -o "$dir/uv-install.sh" https://astral.sh/uv/install.sh >> "$err" 2>&1
  bg timeout --foreground -k 30 600 sh "$dir/uv-install.sh" >> "$err" 2>&1
fi
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1 UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3
free_bytes() { df --output=avail -B1 "$HOME" | tail -1 | tr -dc 0-9; }
gemma_tok() {   # $1 = python with huggingface_hub
  bg timeout --foreground -k 30 15m "$1" -c "from huggingface_hub import snapshot_download as s; s('google/gemma-4-E4B', \
revision='$gemma_rev', local_dir='$dir/gemma-tok', allow_patterns=['tokenizer.json', 'tokenizer_config.json', \
'special_tokens_map.json'])" >> "$err" 2>&1
  test -s "$dir/gemma-tok/tokenizer.json"
}

if [[ $role == survey ]]; then
  free=$(free_bytes)
  if (( free < 40 * 10**9 )); then die "only $((free / 10**9)) GB free (need 40)"; exit 1; fi
  out=$dir/survey-$run
  bg timeout --foreground -k 10 300 rm -rf "$out"
  bg timeout --foreground -k 30 10m "$uv" venv -q --python 3.12 "$dir/venv-survey" >> "$err" 2>&1
  py=$dir/venv-survey/bin/python
  bg timeout --foreground -k 30 30m "$uv" pip install -q --python "$py" pyarrow huggingface_hub zstandard tokenizers >> "$err" 2>&1
  gemma_tok "$py"
  bg timeout --foreground -k 60 3h "$py" -u survey_sources.py --refs refs.json.gz --tokenizer gemma-tok/tokenizer.json \
    --out "$out" --dest "$dest" > "$out.log" 2>> "$err"
  grep '^SURVEY ' "$out.log" > "$done_f.tmp"
  bg timeout --foreground -k 10 300 rm -rf "$out/work"
  drain   # nothing may outlive DONE
  (( left_n == 0 )) || { die "$left_n processes still running after the survey"; exit 1; }
  mv "$done_f.tmp" "$done_f"
  exit 0
fi

# The one teacher: Qwen3.8-27B at the Vero run's revision, checked file by file against teacher_qwen38.json. In us-east5
# it is copied from the bucket copy; in europe-west4 it is downloaded from Hugging Face at that revision (read only).
if [[ $role == distill ]]; then   # stage 2 runs on any slice whose hosts have 4 chips each
  case $region:$acc in
    us-east5:v5p-8|us-east5:v5p-16|us-east5:v5p-32|us-east5:v5p-64|us-east5:v5p-128|us-east5:v5p-256|us-east5:v5p-512) seqs=64 ;;
    us-east5:v6e-16|us-east5:v6e-32|us-east5:v6e-64|us-east5:v6e-128|us-east5:v6e-256) seqs=32 ;;
    europe-west4:v6e-16|europe-west4:v6e-32|europe-west4:v6e-64|europe-west4:v6e-128|europe-west4:v6e-256) seqs=32 ;;
    *) die "distill needs a v5p-8..512 or v6e-16..256 slice type as its third argument (only v6e in europe-west4), got '$acc' in $region"; exit 1 ;;
  esac
else
  case $region:$acc in
    us-east5:v5p-16|us-east5:v5p-32) seqs=64 ;;
    us-east5:v6e-16|us-east5:v6e-32|europe-west4:v6e-16|europe-west4:v6e-32) seqs=32 ;;
    *) die "pilot needs the slice type as its third argument (v5p-16, v5p-32, v6e-16 or v6e-32; only v6e in europe-west4), got '$acc' in $region"; exit 1 ;;
  esac
fi
# the VM's own metadata must agree (a wrong argument would mislabel gate 1's chip-hours); unreachable metadata is not fatal
meta=$(md attributes/accelerator-type)
if [[ -n $meta && $meta != "$acc" ]]; then die "slice is $meta, not $acc"; exit 1; fi
name=qwen38
tjson=$dir/teacher_qwen38.json
if [[ $role == distill ]]; then out=$dir/distill-$tag; else out=$dir/pilot-$name-$run; fi
prompts=$out/pilot-prompts.jsonl
bg timeout --foreground -k 10 300 rm -rf "$out"
mkdir -p "$out"
export UV_TORCH_BACKEND=cpu
bg timeout --foreground -k 10 120 "$uv" python find 3.12.14 >/dev/null 2>&1 \
  || bg timeout --foreground -k 30 15m "$uv" python install 3.12.14 >> "$err" 2>&1
test -x "$dir/venv/bin/python" || bg timeout --foreground -k 30 10m "$uv" venv -q --python 3.12.14 "$dir/venv" >> "$err" 2>&1
py=$dir/venv/bin/python
bg timeout --foreground -k 30 30m "$uv" pip install -q --python "$py" vllm-torchtpu==0.29.0 huggingface_hub jinja2 pyarrow >> "$err" 2>&1
bg timeout --foreground -k 5 30 sudo -n loginctl enable-linger "$(id -un)" >> "$err" 2>&1 || true   # torch_tpu /dev/shm
mkdir -p /dev/shm/torch_tpu_cache/default
gemma_tok "$py"
tq() { "$py" -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$tjson" "$1"; }
model=$dir/models/$(tq local_name)-$tag   # per attempt (and per launch for stage 2): a retry never deletes a live snapshot
if [[ $region == us-east5 ]]; then
  # the copy's bucket is this region's (guarded above); the manifest must name the same one
  [[ $(tq bucket) == "$bucket" ]] || { die "teacher manifest bucket $(tq bucket) is not $bucket"; exit 1; }
  src="gs://$bucket/$(tq prefix)"
else
  src="hf:$(tq repo)@$(tq revision)"
fi
mkdir -p "$model"
# a survey that already failed to reach 500 prompts stops the pilot before the 55 GB copy (stage 2 instead needs the
# survey's pilot-prompts.jsonl, to leave those prompts out, and fails below without it)
if [[ $role == pilot ]] && bg timeout --foreground -k 10 120 gcloud storage cp -q "$pdest/pilot-prompts.shortfall" "$out/shortfall.txt" \
     2>/dev/null; then
  die "survey shortfall: $(head -c 100 "$out/shortfall.txt")"; exit 1
fi
# a re-pilot reuses a finished survey: its prompts must already be in this region's bucket, before the 55 GB teacher
# (5 tries, 30 s apart, so a transient read failure doesn't end it)
have_prompts=""
if [[ -n ${WARMUP_PROMPTS_RUN:-} ]]; then
  for try in 1 2 3 4 5; do
    if bg timeout --foreground -k 10 120 gcloud storage cp -q "$pdest/pilot-prompts.jsonl" "$prompts" 2>/dev/null; then
      have_prompts=1; break
    fi
    (( try < 5 )) && bg sleep 30
  done
  [[ -n $have_prompts ]] || { die "no pilot-prompts.jsonl under $pdest after 5 tries (WARMUP_PROMPTS_RUN must name a finished survey in $region)"; exit 1; }
fi
# stage 2 also needs the survey's kept prompts, before the teacher too
if [[ $role == distill ]]; then
  got=""
  for try in 1 2 3 4 5; do
    if bg timeout --foreground -k 10 600 gcloud storage cp -q "$pdest/kept-prompts.parquet" "$out/kept-prompts.parquet" 2>> "$err"; then
      got=1; break
    fi
    (( try < 5 )) && bg sleep 30
  done
  [[ -n $got ]] || { die "no kept-prompts.parquet under $pdest after 5 tries"; exit 1; }
fi
need=$(( $(tq bytes) + 15 * 10**9 ))   # the snapshot plus 15 GB spare for caches and outputs, in bytes
free=$(free_bytes)
if (( free < need )); then die "only $((free / 10**9)) GB free (need $((need / 10**9)) GB for the teacher)"; exit 1; fi
if [[ $region == us-east5 ]]; then
  bg timeout --foreground -k 60 1h gcloud storage cp -q "$src/*" "$model/" 2>> "$err" || { die "teacher copy from $src failed"; exit 1; }
  rm -f "$model"/*_.gstmp
else   # only the manifest's files, at the pinned revision, read only; the sha256 check below decides
  bg timeout --foreground -k 60 90m "$py" -c "import json, sys
from huggingface_hub import snapshot_download
t = json.load(open(sys.argv[1]))
snapshot_download(t['repo'], revision=t['revision'], local_dir=sys.argv[2], allow_patterns=sorted(t['files']), max_workers=8, token=False)" \
    "$tjson" "$model" >> "$err" 2>&1 || { die "teacher download from $src failed or timed out"; exit 1; }
fi
"$py" - "$tjson" "$model" "$out/teacher.json" "${src#gs://}" >> "$err" 2>&1 <<'PY' &
import concurrent.futures, hashlib, json, pathlib, sys
tjson, model, record, source = sys.argv[1:5]
t = json.load(open(tjson))
files = t["files"]
def sha(name):
  p = pathlib.Path(model) / name
  if not p.is_file():
    return None
  h = hashlib.sha256()
  with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
      h.update(b)
  return h.hexdigest()
with concurrent.futures.ThreadPoolExecutor(16) as ex:
  got = dict(zip(files, ex.map(sha, files)))
bad = sorted(f for f, want in files.items() if got[f] != want)
if bad:
  raise SystemExit(f"teacher files missing or not matching teacher_qwen38.json: {bad[:5]} ({len(bad)}/{len(files)})")
json.dump(dict(repo=t["repo"], sha=t["revision"], bytes=t["bytes"], files=len(files), source=source, verified="sha256 of every file"), open(record, "w"))
PY
wait $! || { die "teacher verification failed"; exit 1; }
if [[ $role == pilot ]]; then   # (stage 2 has its prompts already)
  # the survey host uploads the pilot prompts once the route-A pools are done, or a shortfall note if it can't
  left_s() { local s=$(( 9000 - ($(date +%s) - start) )); (( s > 300 )) && s=300; (( s < 20 )) && s=20; echo "$s"; }
  until [[ -n $have_prompts ]] || bg timeout --foreground -k 10 "$(left_s)" gcloud storage cp -q "$pdest/pilot-prompts.jsonl" "$prompts" 2>/dev/null; do
    if bg timeout --foreground -k 10 "$(left_s)" gcloud storage cp -q "$pdest/pilot-prompts.shortfall" "$out/shortfall.txt" \
         2>/dev/null; then
      die "survey shortfall: $(head -c 100 "$out/shortfall.txt")"; exit 1
    fi
    if (( $(date +%s) - start > 9000 )); then die "no $pdest/pilot-prompts.jsonl within 2.5 h"; exit 1; fi
    bg sleep "$(( $(left_s) < 60 ? $(left_s) : 60 ))"
  done
  # a fresh pilot keeps the original 2.5 h cutoff after a successful fetch too; a re-pilot fetched its prompts up front
  if [[ -z $have_prompts ]] && (( $(date +%s) - start > 9000 )); then die "pilot prompts arrived after the 2.5 h deadline"; exit 1; fi
  # the clean pool's counts (uploaded before the prompts), for gate 1's yield and cost in score
  bg timeout --foreground -k 10 120 gcloud storage cp -q "$pdest/pilot-pool.json" "$out/pilot-pool.json" 2>> "$err" \
    || { die "no $pdest/pilot-pool.json next to the prompts"; exit 1; }
  "$py" pilot.py check-pool --pool "$out/pilot-pool.json" >/dev/null 2>> "$err" \
    || { die "bad pilot-pool.json: $(tail -c 200 "$err" | tr '\n' ' ')"; exit 1; }
fi
# one engine over this host's 4 chips (tensor parallel 4): the Vero run's single-host layout on a multi-host v5p or
# v6e. generate checks the cohort (500 unique prompts) before it starts the engine.
settle() {   # before a retry: the first engine's processes must be gone (90 s, then KILL), the watchdog kept.
  # Runs in this shell (never as $(settle)); unlike drain it keeps TERM handling, so the deadline still applies.
  local n w p i
  for i in $(seq 1 92); do
    n=$(others); w=" $watchdog $(pgrep -P "$watchdog" | tr '\n' ' ') "
    left=""; for p in $n; do [[ $w == *" $p "* ]] || left+=" $p"; done
    [[ -z $left ]] && return 0
    (( i == 90 )) && { kill -KILL $left 2>/dev/null || true; }
    sleep 1
  done
  die "first engine's processes still running before the retry:$left"; exit 1
}
if [[ $role == distill ]]; then
  # stage 2: one stage2.py process keeps one engine for all of this host's chunks; finished chunks are in the bucket,
  # so the v6e retry at 16 sequences (and any relaunch) resumes where it stopped
  dengine() {   # $1 = max_num_seqs, $2 = log
    local left=$(( limit - ($(date +%s) - start) - 1800 ))   # 30 min kept for log upload (15 min), snapshot
    # deletion (5 min) and process cleanup (~2 min) before the deadline
    (( left > 600 )) || { echo "no time left for stage 2 ($left s)" > "$2"; return 1; }
    bg env TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_CHIPS=0,1,2,3 TPU_PROCESS_PORT=8476 \
      TPU_PROCESS_ADDRESSES=127.0.0.1:8476 CLOUD_TPU_TASK_ID=0 \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      timeout --foreground -k 60 "$left" "$py" -u stage2.py run --kept "$out/kept-prompts.parquet" --pilot-prompts "$prompts" \
        --dest "$dest" --teacher-dir "$model" --gemma-tokenizer gemma-tok/tokenizer.json --prompts-dir "$dir/prompts" \
        --out-dir "$out/work" --worker-id "$worker" --key-mod "${keypart%%:*}" --key-keep "${keypart#*:}" --tp 4 --accelerator "$acc" --max-num-seqs "$1" \
        > "$2" 2>&1
  }
  push_logs() {   # diagnostics only, bounded (15 min) and best effort: a failed upload changes nothing committed
    local logs=("$out/teacher.json") f
    for f in gen.log gen.first.log; do
      if [[ -e $out/$f ]]; then tail -c 200000 "$out/$f" > "$out/$f.tail"; logs+=("$out/$f.tail"); fi
    done
    bg timeout --foreground -k 30 15m gcloud storage cp -q "${logs[@]}" "$dest/logs/$worker/" 2>> "$err" \
      || echo "log upload failed" >> "$err"
  }
  if ! dengine "$seqs" "$out/gen.log"; then
    if [[ $acc == v6e-* ]] && grep -q RESOURCE_EXHAUSTED "$out/gen.log" && (( seqs > 16 )); then
      mv "$out/gen.log" "$out/gen.first.log"; settle; seqs=16
      dengine "$seqs" "$out/gen.log" || { push_logs; die "stage 2 failed at 16 seqs: $(tail -c 300 "$out/gen.log" | tr '\n' ' ')"; exit 1; }
    else
      push_logs; die "stage 2 failed: $(tail -c 300 "$out/gen.log" | tr '\n' ' ')"; exit 1
    fi
  fi
  push_logs
  bg timeout --foreground -k 10 300 rm -rf "$model"
  model=""
  grep '^DISTILL ' "$out/gen.log" > "$done_f.tmp"
  drain
  (( left_n == 0 )) || { die "$left_n processes still running after stage 2"; exit 1; }
  mv "$done_f.tmp" "$done_f"
  exit 0
fi
engine() {   # $1 = max_num_seqs
  bg env TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_CHIPS=0,1,2,3 TPU_PROCESS_PORT=8476 \
    TPU_PROCESS_ADDRESSES=127.0.0.1:8476 CLOUD_TPU_TASK_ID=0 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    timeout --foreground -k 60 75m "$py" -u pilot.py generate --teacher-dir "$model" --prompts "$prompts" --engine 0 \
      --engines 1 --tp 4 --accelerator "$acc" --max-num-seqs "$1" --out-dir "$out" --prompts-dir "$dir/prompts" \
      > "$out/gen-0.log" 2>&1
}
if ! engine "$seqs"; then
  # Vero's v6e fallback: 32 concurrent sequences can exhaust v6e memory; one retry at 16 (raw/timing are written only
  # at the end, so nothing of the first try is left to be read)
  if [[ $acc == v6e-* ]] && grep -q RESOURCE_EXHAUSTED "$out/gen-0.log" && (( seqs > 16 )); then
    mv "$out/gen-0.log" "$out/gen-0.first.log"; settle; seqs=16
    engine "$seqs" || { die "engine failed at 16 seqs: $(tail -c 300 "$out/gen-0.log" | tr '\n' ' ')"; exit 1; }
  else
    die "engine failed: $(tail -c 300 "$out/gen-0.log" | tr '\n' ' ')"; exit 1
  fi
fi
bg env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 JAX_PLATFORMS=cpu timeout --foreground -k 30 20m "$py" -u pilot.py score \
  --teacher "$name" --teacher-dir "$model" --prompts "$prompts" --engines 1 --tp 4 \
  --gemma-tokenizer gemma-tok/tokenizer.json --out-dir "$out" --prompts-dir "$dir/prompts" --pool "$out/pilot-pool.json" > "$out/score.log" 2>> "$err"
tail -c 200000 "$out/gen-0.log" > "$out/gen-0.log.tail"   # log capped at 200 KB
bg timeout --foreground -k 30 15m gcloud storage cp -q "$out/pilot-$name.json" "$out/teacher.json" "$out/accepted.jsonl" \
  "$out/raw-0.jsonl" "$out/timing-0.json" "$out/pilot-pool.json" "$out/template-sample-0.txt" "$out/score.log" "$out/gen-0.log.tail" \
  "$dest/pilot-$name/" 2>> "$err"
bg timeout --foreground -k 10 300 rm -rf "$model"
model=""
grep '^PILOT ' "$out/score.log" > "$done_f.tmp"
drain   # nothing (a stray vLLM worker, say) may outlive DONE
(( left_n == 0 )) || { die "$left_n processes still running after the pilot"; exit 1; }
mv "$done_f.tmp" "$done_f"
