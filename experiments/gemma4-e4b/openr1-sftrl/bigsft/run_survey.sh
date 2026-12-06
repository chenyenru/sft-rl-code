#!/usr/bin/env bash
# Stage-1 source survey (DESIGN-BIG-PACKED-SFT.md) on worker 0 of one us-east5 TPU VM. Started detached by the
# controller (see README.md); downloads from Hugging Face in-region, writes results to the us-east5 bucket, and leaves
# one summary line in ~/bigsft/SURVEY_DONE, or a reason in ~/bigsft/SURVEY_FAIL. Expected layout, staged by the
# controller:
#   ~/bigsft/{run_survey.sh, survey_sources.py, overlap.py, refs.json.gz, prompts/ (the repo's data/prompts)}
set -Eeuo pipefail
dir=$HOME/bigsft
fail() { trap - ERR; echo "$1; $( (tail -c 300 "$dir/survey.err" | tr '\n' ' ') 2>/dev/null || true)" > "$dir/SURVEY_FAIL"; }
trap 'fail "exit $? at line $LINENO"' ERR
# Children run in the background and are waited on, so a TERM is handled at once; the job was started with setsid,
# so killing our process group stops the survey, its OMR workers and the SYNTHETIC-1 selector.
trap 'fail "terminated"; trap - TERM; kill -- -$$ 2>/dev/null; exit 143' TERM INT HUP
cd "$dir"
rm -f SURVEY_DONE SURVEY_FAIL SURVEY_DONE.tmp out/survey.json out/problems-*.parquet
dest=gs://rebecca_east5/gemma4-e4b-openr1-sftrl/big-sft/survey
free=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)
if [ "$free" -lt 30 ]; then fail "only ${free}G free (need 30)"; exit 1; fi
uv=$HOME/.local/bin/uv
test -x "$uv" || curl -LsSf https://astral.sh/uv/install.sh | sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3
"$uv" run -q --no-project --python 3.12 --with pyarrow --with huggingface_hub --with jinja2 \
  --with "math-verify[antlr4_13_2]" python -u survey_sources.py --refs refs.json.gz --prompts-dir prompts \
  --out out > survey.log 2> survey.err &
wait $!
grep '^SURVEY ' survey.log > SURVEY_DONE.tmp
gcloud storage cp out/survey.json out/problems-*.parquet survey.log survey.err "$dest/" 2>> survey.err &
wait $!
rm -rf out/work/hf    # downloaded shards (deleted one by one already; this clears any leftovers)
mv SURVEY_DONE.tmp SURVEY_DONE
