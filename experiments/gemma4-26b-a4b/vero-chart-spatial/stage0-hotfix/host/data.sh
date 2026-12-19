#!/usr/bin/env bash
# Step `data` (every worker): the 704-row image SFT parquet for the gate, built once and kept in the bucket of the
# slice's region under $S0_DATA_ROOT (keyed by the rows file's sha256, the builder, the prompt files, the tokenizer and
# the caps).
#
#   worker 0       if DATA.json is not there: data/build_sft_parquet.py on the staged gate-rows.parquet (images come
#                  from the pinned public Vero-600k dataset on Hugging Face, read-only, each checked against the row's
#                  sha256; caps 3,072 prompt + 16,384 response tokens = 19,456; --min-rows 640, and 697 of the 704 rows
#                  are expected to survive), the report checked again here (at least 640 rows, the caps, the shard
#                  hashes), shards and report.json uploaded into a fresh <root>/<attempt>/, then DATA.json written
#                  create-once
#   other workers  wait for DATA.json
#   every worker   download the shards in-region and check each against the SHA-256 in report.json (s0_need_data);
#                  worker 0 reads its own upload back the same way
# Nothing is deleted or overwritten; a build cut short leaves an unused <attempt>/ behind.
# Result: S0_DONE step=data role=builder|existing|reader rows_in= rows_out= max_prompt_tokens= max_response_tokens=
#         max_total_tokens= shards= dir=<gs path> [build_s=] wall_s=
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/data-build
mkdir -p "$work"
t_start=$(date +%s)
WAIT_S=${S0_DATA_WAIT_S:-3600}
check_py="$S0_FILES/host/data_check.py"

[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[[ $S0_ROWS_SHA =~ ^[0-9a-f]{64}$ ]] || s0_fail no_rows "the staged rows file $S0_ROWS is missing"

elapsed() { echo $(( $(date +%s) - t_start )); }
# done_with ROLE [key=value ...]: the result line from the verified local copy (s0_need_data made it)
done_with() {
  local role=$1 dir; shift
  dir=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["dir"])' "$S0_DATA_DIR/DATA.json")
  # shellcheck disable=SC2046
  s0_done "role=$role" $(python3 -I "$check_py" local "$S0_DATA_DIR/DATA.json" "$S0_DATA_DIR") "dir=$dir" "$@" "wall_s=$(elapsed)"
}

s0_need_data 2> "$work/need-data.err"; rc=$?
[ $rc -eq 0 ] && done_with existing
[ $rc -eq 1 ] || s0_fail data_marker "$(cat "$work/need-data.err")"

if ! s0_is_w0; then
  s0_phase phase=wait_for_worker0 limit_s="$WAIT_S"
  waited=0
  while :; do
    sleep 30; waited=$((waited + 30))
    s0_need_data 2> "$work/need-data.err"; rc=$?
    [ $rc -eq 0 ] && done_with reader
    [ $rc -eq 1 ] || s0_fail data_marker "$(cat "$work/need-data.err")"
    [ "$waited" -lt "$WAIT_S" ] || s0_fail data_wait "no DATA.json after ${waited}s"
  done
fi

# ---- worker 0 builds --------------------------------------------------------------------------------------------------
s0_phase phase=tokenizer
s0_snapshot_or_fail small
attempt=$(s0_attempt)
out=$work/$attempt                     # the builder refuses a directory that holds a build: a fresh one per attempt
rm -rf "$out"                          # (this step's own scratch; a same-second rerun must not find the old one)
s0_phase phase=build attempt="$attempt" rows_sha="${S0_ROWS_SHA:0:12}"
t_build=$(date +%s)
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 HF_HOME=$S0_WORK/hf-cache TOKENIZERS_PARALLELISM=false \
  "$S0_PY" -I "$S0_FILES/build_sft_parquet.py" "$S0_ROWS" "$S0_PROMPTS" "$S0_SNAPSHOT/tokenizer.json" "$out" \
  --max-prompt-tokens "$S0_MAX_PROMPT_TOKENS" --max-response-tokens "$S0_MAX_RESPONSE_TOKENS" --min-rows "$S0_MIN_ROWS" \
  > "$work/build.log" 2>&1
brc=$?
# exit 2: fewer than --min-rows rows survive (the builder still wrote report.json and printed its summary line)
last=$(tail -n 1 "$work/build.log" | cut -c1-250)
[ $brc -ne 2 ] || s0_fail too_few_rows "min $S0_MIN_ROWS: $last"
if [ $brc -ne 0 ]; then
  # the image fetch from Hugging Face did not arrive (the traceback's last line names a network error): a rerun may
  # fix it. Anything else (a format error, a wrong image hash, a missing package) is a plain failure.
  if grep -qE 'HfHubHTTPError|ConnectionError|ConnectTimeout|ReadTimeout|TimeoutError|ChunkedEncodingError|ProtocolError|Temporary failure in name resolution|50[0234] (Server|Bad|Service|Gateway)|429 ' <<< "$last"; then
    s0_fail_infra build_download "rc $brc: $last"
  fi
  s0_fail build "rc $brc: $last"
fi
build_s=$(( $(date +%s) - t_build ))
python3 -I "$check_py" report "$out" "$S0_ROWS_SHA" "$S0_MIN_ROWS" "$S0_MAX_PROMPT_TOKENS" "$S0_MAX_RESPONSE_TOKENS" \
  > "$work/report-check.txt" 2>&1 || s0_fail report "$(cat "$work/report-check.txt")"

s0_phase phase=upload attempt="$attempt" "$(cat "$work/report-check.txt")"
dir=$S0_DATA_ROOT/$attempt
gcloud storage cp --if-generation-match=0 "$out"/train-*.parquet "$out/report.json" "$dir/" > "$work/upload.log" 2>&1 \
  || s0_fail upload "$(tail -n 1 "$work/upload.log" | cut -c1-200)"
python3 -I "$check_py" make-marker "$out" "$dir" "$S0_HOSTNAME" > "$work/marker.json" || s0_fail marker_make "data_check.py make-marker failed"
s0_gs_put_once "$work/marker.json" "$S0_DATA_MARKER" 2> "$work/marker.err"; prc=$?
[ $prc -le 1 ] || s0_fail marker_write "$(cat "$work/marker.err")"

# read it back through the same download and hash check every other worker uses
s0_phase phase=read_back
s0_need_data 2> "$work/need-data.err" || s0_fail data_marker "$(cat "$work/need-data.err")"
if [ $prc -eq 1 ]; then done_with existing "unused_attempt=$attempt" "build_s=$build_s"; fi
done_with builder "build_s=$build_s"
