#!/usr/bin/env bash
# Stage-2 build of the bigger packed SFT set (DESIGN-BIG-PACKED-SFT.md) on worker 0 of one us-east5 TPU VM. Started
# detached with setsid by the controller (README.md). Reads the 60K train.jsonl from the us-east5 bucket, downloads
# sources from Hugging Face in-region, writes the set to the bucket, and leaves one line in ~/bigsft/BUILD_DONE or a
# reason in ~/bigsft/BUILD_FAIL. Staged by the controller:
#   ~/bigsft/{run_build.sh, build_set.py, survey_sources.py, overlap.py, refs-build.json.gz, tokenizer.json,
#             prompts/ (the repo's data/prompts); selection-60k.parquet optional (else fetched from the bucket)}
set -Eeuo pipefail
dir=$HOME/bigsft
fail() { trap - ERR; kill ${syncer:-} 2>/dev/null || true; echo "$1; $( (tail -c 300 "$dir/build.err" | tr '\n' ' ') 2>/dev/null || true)" > "$dir/BUILD_FAIL"; }
trap 'fail "exit $? at line $LINENO"' ERR
trap 'fail "terminated"; trap - TERM; kill -- -$$ 2>/dev/null; exit 143' TERM INT HUP
cd "$dir"
exec 9> build.lock
if ! flock -n 9; then echo "another build holds $dir/build.lock" >&2; trap - ERR; exit 1; fi   # leave its markers alone
rm -f BUILD_DONE BUILD_FAIL BUILD_DONE.tmp
rm -rf build
src=gs://rebecca_east5/gemma4-e4b-openr1-sftrl/data/openr1-math-sft-gemma-16384-seed0/sft/train.jsonl
root=gs://rebecca_east5/gemma4-e4b-openr1-sftrl/data/big-sft-v1   # outputs go to $root/<sha12 of train.jsonl>/
free=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)
if [ "$free" -lt 40 ]; then fail "only ${free}G free (need 40)"; exit 1; fi
gcloud storage cp "$src" base-60k.jsonl 2> build.err &
wait $!
if [ ! -s selection-60k.parquet ]; then   # not staged: the 60K build's own copy (build_set.py checks it row by row)
  gcloud storage cp "${src%/sft/train.jsonl}/selection.parquet" selection-60k.parquet 2>> build.err &
  wait $!
fi
# Resume cache: finished collection steps (OMR shards, OpenR1, SYNTHETIC-1 shards) live in build/work/cache and are
# synced to the bucket every 5 min, keyed by the code and prompts, so a build on a new slice skips them.
key=$(cat build_set.py survey_sources.py prompts.tgz | sha256sum | cut -c1-16)
cache=$root/cache/$key
excl='.*\.tmp$|.*download/.*'
mkdir -p build/work/cache
if gcloud storage ls "$cache/KEY.json" > /dev/null 2>> build.err; then
  gcloud storage rsync -r "$cache" build/work/cache 2>> build.err &
  wait $!
fi
echo "resume cache $key: $(find build/work/cache -name '*.pkl.gz' -o -name '*.stats.json' | wc -l) files" >> build.err
( trap - ERR TERM INT HUP; set +e; while sleep 300; do gcloud storage rsync -r --exclude="$excl" build/work/cache "$cache" > /dev/null 2>&1; done ) &
syncer=$!
uv=$HOME/.local/bin/uv
test -x "$uv" || curl -LsSf https://astral.sh/uv/install.sh | sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 PYTHONHASHSEED=0
"$uv" run -q --no-project --python 3.12 --with pyarrow --with huggingface_hub --with jinja2 --with tokenizers \
  --with "math-verify[antlr4_13_2]" python -u build_set.py --refs refs-build.json.gz --base-jsonl base-60k.jsonl \
  --base-selection selection-60k.parquet --tokenizer tokenizer.json --prompts-dir prompts --out build \
  > build.log 2>> build.err &
wait $!
kill $syncer 2>/dev/null || true
grep '^BUILD ' build.log > BUILD_DONE.tmp
gzip -kf build/flags.jsonl
sha=$(python3 -c "import json;print(json.load(open('build/summary.json'))['train_jsonl_sha256'][:12])")
dest=$root/$sha-$(date -u +%Y%m%dT%H%M%SZ)-$(head -c4 /dev/urandom | od -An -tx1 | tr -d ' \n')   # one prefix per publication
gcloud storage cp build/train.jsonl "$dest/sft/train.jsonl" 2>> build.err &
wait $!
gcloud storage cp build/selection.parquet build/summary.json build/flags.jsonl.gz build/audit-samples.json \
  build.log build.err "$dest/" 2>> build.err &
wait $!
echo "$sha" > build/COMPLETE   # readers use a prefix only once COMPLETE is there
gcloud storage cp build/COMPLETE "$dest/COMPLETE" 2>> build.err &
wait $!
rm -rf build/work base-60k.jsonl
echo "$(cat BUILD_DONE.tmp) dest=$dest" > BUILD_DONE
rm -f BUILD_DONE.tmp
