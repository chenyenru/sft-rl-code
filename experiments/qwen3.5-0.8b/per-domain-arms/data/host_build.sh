#!/usr/bin/env bash
# Build track D on one us-east5 TPU VM (worker 0 only; no TPU chip is used): every domain's data into rebecca_east5.
#
#   host_build.sh TAG STEP...  STEP in: math sql charts ps (all run in parallel), or variant (alone: upgrade every
#                              published domain to schema v2, add_trace_variant.py); TAG = the claim's tag
#
# run_build.py starts it as the transient unit q35d-TAG (sudo systemd-run, KillMode=control-group), so stopping that
# unit stops every process of the build (python workers, gcloud uploads). It refuses to start once $B/fence-TAG exists
# (run_build.py writes the fence before stopping the unit), so a launch that arrives late starts nothing.
#
# Layout on the VM: $B=~/q35d: src/ (the staged per-domain-arms code + inputs, see run_build.py), venv/, work/<domain>,
# out/<domain>, logs/<domain>.log, status-<domain> (one line: "running: ...", "DONE <summary json>" or "FAIL: ...").
# Bucket: $GS = gs://rebecca_east5/qwen35-08b-per-domain/data/<domain>/ (manifest.json last, so its presence means the
# domain is complete); a domain whose manifest.json is already in the bucket is skipped (DONE from the bucket copy's
# summary line, data/<domain>/summary.line).
set -uo pipefail
TAG=${1:?tag}; shift
B=$HOME/q35d
[ -e "$B/fence-$TAG" ] && exit 0
SRC=$B/src/per-domain-arms/data
GS=gs://rebecca_east5/qwen35-08b-per-domain/data
TOKJ=$B/src/tokenizer.json
mkdir -p "$B/logs" "$B/work" "$B/out"
exec 9> "$B/run.lock"
flock -n 9 || { echo "already running"; exit 0; }
DEPS=("math-verify[antlr4_9_3]==0.9.0" sympy pyarrow jinja2 pillow "tokenizers>=0.22,<1" huggingface_hub pyyaml
      "SQaLe>=0.2.1,<0.3" datasets)
PY=$B/venv/bin/python
st() { echo "$2" > "$B/status-$1.tmp" && mv "$B/status-$1.tmp" "$B/status-$1"; }
gcs() { local i; for i in 1 2 3; do timeout -k 30 7200 gcloud storage "$@" && return 0; local r=$?; [ $r -ge 128 ] || return $r; sleep 10; done; return 1; }

setup() {
  if [ ! -x "$PY" ] || [ ! -e "$B/venv/.ok" ]; then
    rm -rf "$B/venv"
    python3 -m venv "$B/venv" || return 1
    "$PY" -m pip install -q --upgrade pip || return 1
    "$PY" -m pip install -q "${DEPS[@]}" || return 1
    touch "$B/venv/.ok"
  fi
  [ "$(sha256sum "$TOKJ" | cut -c1-64)" = 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42 ] || { echo "tokenizer sha differs"; return 1; }
  "$PY" -c "import sqale, math_verify, tokenizers; print('deps ok', tokenizers.__version__)"
}

# 0: the domain's manifest.json is in the bucket; 1: it is not; 2: the lookup failed (the step stops)
done_in_bucket() {
  local o r
  o=$(gcloud storage ls "$GS/$1/manifest.json" 2>&1); r=$?
  [ $r -eq 0 ] && return 0
  echo "$o" | grep -q 'matched no objects' && return 1
  echo "ls $1: rc $r $o" >> "$B/logs/setup.log"; return 2
}

# upload OUT/<domain> (+ extra dirs) with manifest.json last; then the summary line
publish() {
  local d=$1 line=$2; shift 2
  local o=$B/out/$d
  for extra in "$@"; do gcs rsync -r "${extra%%=*}" "$GS/$d/${extra#*=}" || return 1; done
  # the parquets: stale objects of an earlier partial publish are deleted; manifest, summary and the extra dirs kept
  gcs rsync -r --delete-unmatched-destination-objects -x '^(manifest\.json|summary\.line|dbs/.*|images/.*|pages/.*)$' \
    "$o" "$GS/$d" || return 1
  echo "$line" > "$o/summary.line"
  gcs cp "$o/summary.line" "$GS/$d/summary.line" || return 1
  gcs cp "$o/manifest.json" "$GS/$d/manifest.json" || return 1
}

V2=qwen35-08b-per-domain-data-v2
variant() {   # every published domain -> schema v2 in place (rows unchanged); one status line, status-variant
  local d line all="" log=$B/logs/variant.log s
  for d in math sql charts paperscorer_vision; do
    st variant "running: $d"
    s=$(gcloud storage cat "$GS/$d/manifest.json" 2>>"$log" | "$PY" -c "import json,sys;print(json.load(sys.stdin)['schema'])") \
      || { st variant "FAIL: read $d manifest"; return 1; }
    rm -rf "$B/variant/$d" && mkdir -p "$B/variant/$d"
    if [ "$s" != "$V2" ]; then
      gcs rsync -r -x '^(summary\.line|dbs/.*|images/.*|pages/.*)$' "$GS/$d" "$B/variant/$d" >> "$log" 2>&1 \
        || { st variant "FAIL: download $d"; return 1; }
      line=$(cd "$SRC" && "$PY" add_trace_variant.py "$B/variant/$d" "$TOKJ" 2>>"$log" | grep '^VARIANT ') \
        || { st variant "FAIL: upgrade $d $(tail -c 200 "$log" | tr '\n' ' ')"; return 1; }
      gcs rsync -r -x '^(manifest\.json|summary\.line|dbs/.*|images/.*|pages/.*)$' "$B/variant/$d" "$GS/$d" >> "$log" 2>&1 \
        || { st variant "FAIL: upload $d"; return 1; }
      gcs cp "$B/variant/$d/manifest.json" "$GS/$d/manifest.json" >> "$log" 2>&1 || { st variant "FAIL: manifest $d"; return 1; }
      echo "$line" >> "$log"
    else
      line="VARIANT {\"domain\": \"$d\", \"already\": \"v2\"}"
    fi
    all="$all ${line#VARIANT }"
  done
  st variant "DONE$all"
}

step() {   # step DOMAIN: build and publish one domain, status line kept current
  local d=$1 log=$B/logs/$1.log line bd=$1 r
  [ "$d" = ps ] && bd=paperscorer_vision
  done_in_bucket "$bd"; r=$?
  if [ $r -eq 0 ]; then st "$d" "DONE (in bucket) $(gcloud storage cat "$GS/$bd/summary.line" 2>/dev/null | head -c 3000)"; return 0; fi
  [ $r -eq 1 ] || { st "$d" "FAIL: bucket lookup failed"; return 1; }
  st "$d" "running: build"
  case $d in
    math)
      # built on the controller (local inputs); staged under src/out/math
      rm -rf "$B/out/math" && cp -r "$B/src/out/math" "$B/out/math" || { st "$d" "FAIL: no staged math output"; return 1; }
      line=$(cat "$B/out/math/summary.line" 2>/dev/null) || line="MATH staged"
      st "$d" "running: upload"
      publish math "$line" >> "$log" 2>&1 || { st "$d" "FAIL: upload"; return 1; } ;;
    sql)
      (cd "$SRC" && "$PY" build_sql.py fetch --hf "$B/work/sql/hf" && \
        "$PY" build_sql.py build --hf "$B/work/sql/hf" --dbs "$B/work/sql/dbs" --tokenizer "$TOKJ" \
          --out "$B/out" --workers 48 --train-schemas 5200) >> "$log" 2>&1 || { st "$d" "FAIL: $(tail -c 300 "$log" | tr '\n' ' ')"; return 1; }
      line=$(grep '^SQL {' "$log" | tail -1)
      # only the DBs the rows use
      "$PY" -c "
import json,sys,shutil,os
m=json.load(open('$B/out/sql/manifest.json')); os.makedirs('$B/work/sql/dbs-used',exist_ok=True)
for s in m['dbs']['sha256']:
  dst='$B/work/sql/dbs-used/'+s+'.db'
  if not os.path.exists(dst): os.link('$B/work/sql/dbs/'+s+'.db', dst)
print(len(m['dbs']['sha256']))" >> "$log" 2>&1 || { st "$d" "FAIL: dbs-used"; return 1; }
      st "$d" "running: upload"
      publish sql "$line" "$B/work/sql/dbs-used=dbs" >> "$log" 2>&1 || { st "$d" "FAIL: upload"; return 1; } ;;
    charts)
      (cd "$SRC" && "$PY" build_charts.py --merged "$B/src/chart_ocr" --work "$B/work/charts" --tokenizer "$TOKJ" \
        --out "$B/out" --threads 16) >> "$log" 2>&1 || { st "$d" "FAIL: $(tail -c 300 "$log" | tr '\n' ' ')"; return 1; }
      line=$(grep '^CHARTS {' "$log" | tail -1)
      st "$d" "running: upload"
      publish charts "$line" "$B/work/charts/images=images" >> "$log" 2>&1 || { st "$d" "FAIL: upload"; return 1; } ;;
    ps)
      (cd "$SRC" && "$PY" build_paperscorer.py --work "$B/work/ps" --tokenizer "$TOKJ" --out "$B/out" --workers 24) \
        >> "$log" 2>&1 || { st "$d" "FAIL: $(tail -c 300 "$log" | tr '\n' ' ')"; return 1; }
      line=$(grep '^PS {' "$log" | tail -1)
      st "$d" "running: upload"
      d=paperscorer_vision
      publish paperscorer_vision "$line" "$B/work/ps/paperscorer-vision/pages=pages" >> "$log" 2>&1 \
        || { st ps "FAIL: upload"; return 1; }
      d=ps ;;
  esac
  st "$d" "DONE $(echo "$line" | head -c 3000)"
}

if ! setup >> "$B/logs/setup.log" 2>&1; then
  for s in "$@"; do st "$s" "FAIL: setup $(tail -c 200 "$B/logs/setup.log" | tr '\n' ' ')"; done
  exit 1
fi
if [ "$*" = variant ]; then
  variant; r=$?
  echo "$(date -u +%FT%TZ) variant ended ($r)" >> "$B/logs/setup.log"
  exit $r
fi
pids=()
for s in "$@"; do
  step "$s" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "$(date -u +%FT%TZ) all steps ended" >> "$B/logs/setup.log"
