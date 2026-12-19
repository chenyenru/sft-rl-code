#!/usr/bin/env bash
# Step `pdata` (every worker; a run profile's): the profile's image SFT parquet, built ONCE per region and shared by
# every run with the same inputs (the chart learning-rate runs differ only in the learning rate, which is not part of
# the data key: host/common.sh S0_DATA_KEY covers the rows file, the builder, the prompt files, the tokenizer, the caps,
# the shard count and the excluded test set). Kept in the region's bucket under $S0_DATA_ROOT
# (.../data/<tag>-<rows 12>-<key 12>/).
#
#   worker 0       if the profile names a prerequisite (S0_REQUIRE_DONE), it must be recorded first. Then, while no
#                  DATA.json is there, the build lease: one create-once object per generation at a fixed path,
#                  lease/LEASE-<n>.json (its attempt and start time). Creating LEASE-<n> is what makes a worker the
#                  builder of generation <n>, so only one contender can win it. A lease is free to take (as generation
#                  n+1) when there is none, when its holder released it (lease/end-<n>, written when the builder exits
#                  for any reason) or when it is stale: no heartbeat (lease/hb-<n>-<t>, every 5 minutes) and no start
#                  for S0_DATA_LEASE_STALE_S (default 20 minutes: a lost builder). Otherwise the worker waits for the
#                  holder's DATA.json. The holder's generation is its fencing token: before uploading the shards and
#                  again right before writing DATA.json it checks that no later LEASE exists. A builder that was taken
#                  over (it went silent and someone took a later generation) publishes nothing, releases its generation
#                  and contests again like any other worker: it waits for DATA.json, or for the newest generation to be
#                  released or go stale and then tries the next one (within its wait limit), keeping its build for a
#                  generation it wins later (each generation publishes into its own <root>/<attempt>-g<n>/).
#                  The builder: the disk and RAM checked (earlier downloads in the profile cache are removed first when
#                  short: s0_make_room, the snapshot weights included, which this step does not need; then
#                  S0_DATA_MIN_DISK_GB free, S0_DATA_MIN_RAM_GB available: the builder holds every kept image in memory
#                  until its shards fill at the end), the excluded test parquet from Hugging Face (pinned, sha256
#                  checked), data/build_sft_parquet.py with --num-shards and --exclude-test into the profile cache
#                  (cache/build/<attempt>/: an earlier attempt's build on this worker is removed first), both reports
#                  checked (data_check.py report, pdata_check.py report), shards and report.json uploaded create-once
#                  into a fresh <root>/<attempt>-g<n>/, then DATA.json create-once (with each shard's size). The build's own
#                  shards become this worker's local copy (moved, not downloaded back).
#   other workers  wait for DATA.json
#   every worker   the disk checked against the marker's shard sizes, then every shard downloaded in-region and checked
#                  against report.json (s0_need_data) into the profile cache (one copy per worker for every run of the same
#                  data). Every worker takes all shards: MaxText's HF pipeline counts the shards from the hf_train_files
#                  glob (16) and splits them by data-loading host (host r of 8 reads shards r and r+8), but which processes
#                  load real rows (8 of 16 at per-device batch 0.5) and their order are decided by the mesh at run time,
#                  and the overlay worker hashes every listed shard at start.
# Limits: a builder's build must end 2 hours inside the step's limit (S0_STEP_LIMIT_S; build_timeout otherwise), and a
# waiting worker or run waits until 30 minutes before its own limit (the download and checks need the rest). With the
# same limit for every run, a run that started waiting up to 1.5 hours before the builder took the lease still gets
# the data; with the staggered launch the other runs start once the data exists and do not wait at all.
# Nothing is deleted or overwritten in the bucket; a build cut short leaves an unused <attempt>/ behind.
# Result: S0_DONE step=pdata role=builder|existing|reader rows_in= rows_out= max_prompt_tokens= max_response_tokens=
#         max_total_tokens= shards= num_shards= rows_per_shard= trimmed= test_rows_dropped= test_by_image=
#         test_by_question= dir=<gs path> local_gb= [lease=<generation>] [build_s=] [waited_s=] wall_s=
# Failures: prerequisite_missing, data_disk, data_ram, too_few_rows, build, build_timeout, build_download (infra=1: a Hugging Face
# read that did not arrive), exclude_download (infra=1) / exclude_missing / exclude_sha256, report, upload,
# marker_write, data_marker, data_wait, disk, bucket.
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/pdata
mkdir -p "$work"
t_start=$(date +%s)
limit=${S0_STEP_LIMIT_S:-}
WAIT_S=${S0_DATA_WAIT_S:-$(( ${limit:-28800} > 3600 ? ${limit:-28800} - 1800 : ${limit:-28800} / 2 ))}   # see "Limits" above
build_cap=()                                    # the build's own deadline: 2 hours inside the step's limit
if [[ $limit =~ ^[0-9]+$ ]] && [ "$limit" -gt 10800 ]; then build_cap=(timeout -k 60 $((limit - 7200))); fi
STALE_S=${S0_DATA_LEASE_STALE_S:-1200}          # a lease without a heartbeat for this long belongs to a lost builder
BEAT_S=${S0_DATA_HEARTBEAT_S:-300}
POLL_S=${S0_DATA_POLL_S:-30}               # how often a waiting worker looks for DATA.json (the lease: twice that)
MIN_DISK_GB=${S0_DATA_MIN_DISK_GB:-60}           # the chart build holds ~61,575 images (~35 GiB, measured on the real row
MIN_RAM_GB=${S0_DATA_MIN_RAM_GB:-100}            # order) in RAM until its shards fill at the end, then writes all 16 here
                                                 # (~38 GB); a v6e-64 worker has 708 GB of RAM and 81 GB of disk free after
                                                 # setup. The 16 shards are worker 0's own training copy, so they stay
check_py="$S0_FILES/host/data_check.py"
pcheck="$S0_FILES/host/pdata_check.py"
lease=$S0_DATA_ROOT/lease
exclude_sha=-

[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[[ $S0_ROWS_SHA =~ ^[0-9a-f]{64}$ ]] || s0_fail no_rows "the staged rows file $S0_ROWS is missing"
[[ $S0_DATA_NUM_SHARDS =~ ^[1-9][0-9]*$ ]] || s0_fail no_profile "pdata builds equal shards: S0_DATA_NUM_SHARDS must come from the profile"
[ "$S0_DATA_TAG" != gate ] || s0_fail no_profile "pdata needs the profile's own data tag (S0_DATA_TAG)"
[ "$S0_CACHE" = "$S0_ROOT/cache" ] || s0_fail no_profile "pdata keeps its data in the profile cache (S0_RUN_GROUP must be the profile's)"
if [ -n "$S0_DATA_EXCLUDE" ]; then
  [ "$S0_DATA_EXCLUDE" = chartqa ] || s0_fail no_profile "S0_DATA_EXCLUDE '$S0_DATA_EXCLUDE' is not a known test set"
  exclude_sha=$S0_CHARTQA_SHA
fi

elapsed() { echo $(( $(date +%s) - t_start )); }
free_gb() { df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9'; }
# fetch_marker: $work/marker.json from the bucket and the profile's checks on it. 0 present and fit, 1 absent, else
# ends the step (top level callers only)
fetch_marker() {
  local rc
  s0_gs_get "$S0_DATA_MARKER" "$work/marker.json" 2> "$work/marker.err"; rc=$?
  [ $rc -le 1 ] || s0_fail data_marker "$(cat "$work/marker.err")"
  [ $rc -eq 0 ] || return 1
  python3 -I "$pcheck" marker "$work/marker.json" "$S0_DATA_NUM_SHARDS" "$exclude_sha" > "$work/marker-check.txt" \
    || s0_fail data_marker "$S0_DATA_MARKER: $(cat "$work/marker-check.txt")"
}
# local_copy: the shards on this worker (s0_need_data), after the disk is checked against their sizes (a copy that is
# already complete needs no room; earlier builds and other downloads in the profile cache make room first)
local_copy() {
  local need have
  need=$(python3 -I "$pcheck" need-gb "$work/marker.json") || s0_fail data_marker "$need"
  if ! python3 -I "$check_py" local "$work/marker.json" "$S0_DATA_DIR" > /dev/null 2>&1; then
    s0_make_room $((need + 5)) > "$work/room.log" 2>&1 || true      # (the snapshot's weights too: this step needs none)
    have=$(free_gb)
    [ "${have:-0}" -ge $((need + 5)) ] || s0_fail disk "${have:-?} GB free under $S0_ROOT; the shards take $need GB (+5)"
  fi
  s0_need_data 2> "$work/need-data.err" || s0_fail data_marker "$(cat "$work/need-data.err")"
  local_gb=$need
}
# done_with ROLE [key=value ...]: the result line from the verified local copy
done_with() {
  local role=$1 dir; shift
  dir=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["dir"])' "$S0_DATA_DIR/DATA.json")
  # shellcheck disable=SC2046
  s0_done "role=$role" $(python3 -I "$check_py" local "$S0_DATA_DIR/DATA.json" "$S0_DATA_DIR") $(cat "$work/marker-check.txt") \
    "dir=$dir" "local_gb=$local_gb" "$@" "wall_s=$(elapsed)"
}
# wait_marker ROLE [key=value ...]: wait (until WAIT_S) for DATA.json, then the local copy and the result line
wait_marker() {
  local role=$1 waited=0; shift
  s0_phase phase=wait_for_data limit_s="$WAIT_S"
  while :; do
    if fetch_marker; then local_copy; done_with "$role" "waited_s=$waited" "$@"; fi
    [ "$waited" -lt "$WAIT_S" ] || s0_fail data_wait "no DATA.json after ${waited}s"
    sleep "$POLL_S"; waited=$((waited + POLL_S))
  done
}
local_gb=0

if fetch_marker; then local_copy; done_with existing; fi
s0_is_w0 || wait_marker reader

# ---- worker 0 ------------------------------------------------------------------------------------------------------------
s0_require_done > "$work/require.txt" 2> "$work/require.err"; rc=$?
[ $rc -ne 1 ] || s0_fail prerequisite_missing "$(cat "$work/require.txt")"
[ $rc -eq 0 ] || s0_fail bucket "$(cat "$work/require.err")"

# lease_names: the lease objects' names (ends the step on a bucket error; top level callers only)
lease_names() {
  local out
  if out=$(gcloud storage ls "$lease/" 2>&1); then sed -n 's|^.*/||p' <<< "$out" > "$work/lease.names"
  elif grep -qE 'matched no objects|not found: 404' <<< "$out"; then : > "$work/lease.names"
  else s0_fail bucket "listing $lease/: $(tail -n 1 <<< "$out" | cut -c1-200)"; fi
}
# lease_state: "take <n>" or "live <n> <attempt> <age>" from the listing and the newest LEASE's own record
lease_state() {
  local n
  n=$(python3 -I "$pcheck" top "$work/lease.names")
  rm -f "$work/lease.top"
  if [ "$n" -gt 0 ]; then
    gcloud storage cat "$lease/LEASE-$n.json" > "$work/lease.top" 2> "$work/lease.err" \
      || s0_fail bucket "reading $lease/LEASE-$n.json: $(tail -n 1 "$work/lease.err" | cut -c1-200)"
  fi
  python3 -I "$pcheck" lease "$(date +%s)" "$STALE_S" "$work/lease.top" "$work/lease.names"
}
# fenced: 0 while generation $token is still the newest lease; 1 once a later one exists (this builder was taken over)
fenced() {
  lease_names
  [ "$(python3 -I "$pcheck" top "$work/lease.names")" = "$token" ]
}

# check_host: room for the build (an earlier attempt's build in the profile cache goes first, then other downloads there,
# the snapshot weights included: this step needs none) and the RAM. Run once, right before a lease is taken, so a worker
# that cannot build never holds the lease.
check_host() {
  s0_phase phase=check_host
  rm -rf "$S0_CACHE"/build/*                      # earlier attempts' builds on this worker (of any profile run)
  s0_make_room "$MIN_DISK_GB" > "$work/room.log" 2>&1 || true   # never next to a 52 GB snapshot an export left here
  have=$(free_gb)
  [ "${have:-0}" -ge "$MIN_DISK_GB" ] || s0_fail data_disk "${have:-?} GB free under $S0_ROOT; the build needs $MIN_DISK_GB"
  ram=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo)
  [ "${ram:-0}" -ge "$MIN_RAM_GB" ] || s0_fail data_ram "${ram:-?} GB of RAM available; the build holds its images in memory and needs $MIN_RAM_GB"
}

attempt=$(s0_attempt)
out=$S0_CACHE/build/$attempt           # the builder refuses a directory that holds a build: a fresh one per attempt
token=''; checked=''; waited=0; hb_pid=''; build_s=''
# contest: until this worker holds a lease generation (token), or DATA.json appears (the reader's result line), or WAIT_S
# runs out. Waits while the newest generation is live; tries the next one when it is absent, released or stale.
contest() {
  while [ -z "$token" ]; do
    lease_names
    state=$(lease_state) || s0_fail bucket "lease: $state"
    case $state in
      take\ *)
        n=${state#take }
        [[ $n =~ ^[1-9][0-9]*$ ]] || s0_fail bucket "lease: $state"
        [ -n "$checked" ] || { check_host; checked=1; }
        printf '{"attempt": "%s", "host": "%s", "t": %s}\n' "$attempt" "$S0_HOSTNAME" "$(date +%s)" > "$work/lease.json"
        s0_gs_put_once "$work/lease.json" "$lease/LEASE-$n.json" 2> "$work/lease.err"; prc=$?
        [ $prc -le 1 ] || s0_fail bucket "lease: $(cat "$work/lease.err")"
        [ $prc -ne 0 ] || token=$n          # 1: another worker created this generation first; read the lease again
        ;;
      live\ *)
        read -r _ n holder age <<< "$state"
        s0_phase phase=wait_for_builder lease="$n" builder="$holder" heartbeat_age_s="$age"
        sleep $((2 * POLL_S)); waited=$((waited + 2 * POLL_S))
        if fetch_marker; then rm -rf "$out"; local_copy; done_with reader "waited_s=$waited" ${build_s:+"unused_attempt=$attempt"}; fi
        [ "$waited" -lt "$WAIT_S" ] || s0_fail data_wait "lease $n held by $holder for ${waited}s and no DATA.json came"
        ;;
      *) s0_fail bucket "lease: $state";;
    esac
  done
}
heartbeat() {   # a child of this step (stopped with it): a fresh create-once object every BEAT_S seconds
  local t
  while :; do
    sleep "$BEAT_S"
    t=$(date +%s)
    echo "$attempt $t" > "$work/lease.hb"
    gcloud storage cp --if-generation-match=0 "$work/lease.hb" "$lease/hb-$token-$t" > /dev/null 2>&1 || true
  done
}
release() {     # the heartbeat stops and this worker's generation is released (lease/end-<n>): on any exit of the builder,
  local t       # and when it was taken over. A builder that is lost (preempted) leaves a lease that goes stale.
  if [ -n "$hb_pid" ]; then s0_kill_tree "$hb_pid"; hb_pid=''; fi
  if [ -n "$token" ]; then
    t=$(date +%s)
    echo "$attempt $t" > "$work/lease.end"
    gcloud storage cp --if-generation-match=0 "$work/lease.end" "$lease/end-$token" > /dev/null 2>&1 || true
  fi
}
trap release EXIT
# build_once: the parquet in $out (kept across a lost lease: a later generation this worker wins publishes it)
build_once() {
  local brc last t_build
  s0_phase phase=tokenizer lease="$token"
  s0_snapshot_or_fail small
  exclude=()
  if [ "$exclude_sha" != - ]; then
    s0_phase phase=exclude_download repo="$S0_CHARTQA_REPO" revision="${S0_CHARTQA_REV:0:8}"
    test_file=$work/exclude/$S0_CHARTQA_FILE
    if [ ! -f "$test_file" ] || [ "$(sha256sum "$test_file" | cut -c1-64)" != "$exclude_sha" ]; then
      if ! HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 HF_HOME=$S0_WORK/hf-cache "$S0_PY" -I -c '
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset", revision=sys.argv[3], local_dir=sys.argv[4], token=False)
' "$S0_CHARTQA_REPO" "$S0_CHARTQA_FILE" "$S0_CHARTQA_REV" "$work/exclude" > "$work/exclude.log" 2>&1; then
        why="$S0_CHARTQA_REPO@${S0_CHARTQA_REV:0:8}: $(tail -n 1 "$work/exclude.log" | cut -c1-200)"
        if grep -aqE '\b404\b|EntryNotFound|RepositoryNotFound|RevisionNotFound|GatedRepo' "$work/exclude.log"; then
          s0_fail exclude_missing "$why"
        fi
        s0_fail_infra exclude_download "$why"
      fi
    fi
    [ "$(sha256sum "$test_file" | cut -c1-64)" = "$exclude_sha" ] || s0_fail exclude_sha256 "the downloaded test parquet is not the pinned file"
    exclude=(--exclude-test "$test_file")
  fi
  mkdir -p "$S0_CACHE/build"
  s0_phase phase=build attempt="$attempt" lease="$token" rows_sha="${S0_ROWS_SHA:0:12}" shards="$S0_DATA_NUM_SHARDS" free_gb="$have" ram_gb="$ram"
  t_build=$(date +%s)
  HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 HF_HOME=$S0_WORK/hf-cache TOKENIZERS_PARALLELISM=false \
    "${build_cap[@]}" "$S0_PY" -I "$S0_FILES/build_sft_parquet.py" "$S0_ROWS" "$S0_PROMPTS" "$S0_SNAPSHOT/tokenizer.json" "$out" \
    --max-prompt-tokens "$S0_MAX_PROMPT_TOKENS" --max-response-tokens "$S0_MAX_RESPONSE_TOKENS" --min-rows "$S0_MIN_ROWS" \
    --num-shards "$S0_DATA_NUM_SHARDS" "${exclude[@]}" > "$work/build.log" 2>&1
  brc=$?
  last=$(tail -n 1 "$work/build.log" | cut -c1-250)
  [ $brc -ne 2 ] || s0_fail too_few_rows "min $S0_MIN_ROWS: $last"
  [ $brc -ne 124 ] && [ $brc -ne 137 ] || [ ${#build_cap[@]} -eq 0 ] \
    || s0_fail build_timeout "the build did not end within ${build_cap[3]}s (2 hours inside the step's limit, so the runs waiting for it get it)"
  if [ $brc -ne 0 ]; then
    if grep -aqE 'No space left|Errno 28' "$work/build.log"; then s0_fail data_disk "rc $brc: $last"; fi
    if grep -aqE 'MemoryError|Killed|Cannot allocate memory' "$work/build.log"; then s0_fail data_ram "rc $brc: $last"; fi
    if grep -qE 'HfHubHTTPError|ConnectionError|ConnectTimeout|ReadTimeout|TimeoutError|ChunkedEncodingError|ProtocolError|Temporary failure in name resolution|50[0234] (Server|Bad|Service|Gateway)|429 ' <<< "$last"; then
      s0_fail_infra build_download "rc $brc: $last"
    fi
    s0_fail build "rc $brc: $last"
  fi
  build_s=$(( $(date +%s) - t_build ))
  python3 -I "$check_py" report "$out" "$S0_ROWS_SHA" "$S0_MIN_ROWS" "$S0_MAX_PROMPT_TOKENS" "$S0_MAX_RESPONSE_TOKENS" \
    > "$work/report-check.txt" 2>&1 || s0_fail report "$(cat "$work/report-check.txt")"
  python3 -I "$pcheck" report "$out" "$S0_DATA_NUM_SHARDS" "$exclude_sha" > "$work/marker-check.txt" 2>&1 \
    || s0_fail report "$(cat "$work/marker-check.txt")"
}

# ---- worker 0: contest the lease, build once, publish under the fence; taken over: release and contest again ----------------
while :; do
  contest
  heartbeat &
  hb_pid=$!
  # the data may have been published by a builder that finished meanwhile
  if fetch_marker; then rm -rf "$out"; local_copy; done_with existing "lease=$token"; fi
  [ -n "$build_s" ] || build_once            # (the host was checked right before the first lease was taken)
  if fenced; then
    s0_phase phase=upload attempt="$attempt" lease="$token" "$(cat "$work/report-check.txt")" build_s="$build_s"
    dir=$S0_DATA_ROOT/$attempt-g$token        # a fresh prefix per generation: a publication after a lost one is never refused
    gcloud storage cp --if-generation-match=0 "$out"/train-*.parquet "$out/report.json" "$dir/" > "$work/upload.log" 2>&1 \
      || s0_fail upload "$(tail -n 1 "$work/upload.log" | cut -c1-200)"
    python3 -I "$pcheck" make-marker "$out" "$dir" "$S0_HOSTNAME" "$attempt" "$token" > "$work/new-marker.json" \
      || s0_fail marker_make "pdata_check.py make-marker failed"
    if fenced; then
      s0_gs_put_once "$work/new-marker.json" "$S0_DATA_MARKER" 2> "$work/marker.err"; prc=$?
      [ $prc -le 1 ] || s0_fail marker_write "$(cat "$work/marker.err")"
      fetch_marker || s0_fail data_marker "DATA.json is not readable right after it was written"
      if [ $prc -eq 0 ]; then
        # the build's own files are this worker's copy (the same bytes the marker lists): moved, not downloaded back
        mkdir -p "$S0_DATA_DIR"
        rm -f "$S0_DATA_DIR"/train-*.parquet "$S0_DATA_DIR/report.json" "$S0_DATA_DIR/DATA.json"
        mv "$out"/train-*.parquet "$out/report.json" "$S0_DATA_DIR/" || s0_fail disk "moving the build into $S0_DATA_DIR failed"
        rm -rf "$out"
        local_copy
        done_with builder "lease=$token" "build_s=$build_s"
      fi
      rm -rf "$out"                          # another builder's marker was there first: its shards are the ones to use
      local_copy
      done_with existing "unused_attempt=$attempt" "lease=$token" "build_s=$build_s"
    fi
  fi
  # taken over (this builder went silent past the stale limit and someone took a later generation): it published
  # nothing; it releases its generation and contests again, keeping its build for a later generation it may win
  s0_phase phase=lease_lost lease="$token" newest="$(python3 -I "$pcheck" top "$work/lease.names")"
  release
  token=''
done
