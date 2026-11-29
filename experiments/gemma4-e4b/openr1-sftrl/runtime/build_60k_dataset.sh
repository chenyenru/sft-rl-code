#!/usr/bin/env bash
# Run on the TPU VM's CPU. Fetch all dataset inputs from HF or the us-east5 bucket.
set -euo pipefail
cd "${1:?pass the build workspace}"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
export HF_HOME="$PWD/hf-cache"
export RAYON_NUM_THREADS=12
bucket=gs://rebecca_east5/gemma4-e4b-openr1-sftrl
old="$bucket/data/1b22ce843fa4-t1-h500-rl0.5-s0"
dest="$bucket/data/openr1-math-sft-gemma-16384-seed0"
exp=experiments/gemma4-e4b/openr1-sftrl
expected=6aaf53524caec734576e1584d66b927e686fe1d05ee618422354857b21842e25
hf_rev=e4e141ec9dea9f8326f4d347be56105859b2bd68
model_rev=11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd

echo BUILD_PHASE=check_bucket
if gcloud storage ls "$dest/summary.json" >/dev/null 2>&1; then
  remote_hash=$(gcloud storage cat "$dest/sft/train.jsonl" | sha256sum)
  test "${remote_hash%% *}" = "$expected"
  echo "BUILD_DONE $dest"
  exit 0
fi

echo BUILD_PHASE=dependencies
uv="$HOME/.local/bin/uv"
test -x .venv/bin/python || "$uv" venv --python 3.12.14 .venv
py=.venv/bin/python
"$uv" pip install --python "$py" 'numpy<2' 'pyarrow==14.0.2' 'huggingface_hub==2.5.0' 'tokenizers==0.23.3' jinja2

echo BUILD_PHASE=exclusions
mkdir -p inputs
gcloud storage cp "$old/rl/problems.txt" inputs/rl-problems.txt
gcloud storage cp "$old/heldout/problems.txt" inputs/heldout-problems.txt
"$py" "$exp/eval/build_benchmarks.py"
sha256sum --check <<EOF
b77259300cbd7aaeac79357a33077e4e507d9e226707a8a7aa8de654ae1b233a  inputs/rl-problems.txt
9d917660d881ff2313785a959f57dc7157c8c71ab2842403f634e7f40842f8e4  inputs/heldout-problems.txt
03ca57eaa4527c8d6a7fa6f39ba6c0f95bffd28347dac2b0f29fc6274cffaf9a  $exp/eval/benchmarks.jsonl
EOF

echo BUILD_PHASE=hf_download
export SFT60K_HF_REV="$hf_rev"
"$py" -u - <<'PY'
import hashlib
import os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

repo = 'open-r1/OpenR1-Math-220k'
revision = os.environ['SFT60K_HF_REV']
paths = {f'all/{split}-{i:05d}-of-00010.parquet'
         for split in ('default', 'extended') for i in range(10)}
files = {entry.path: entry for entry in HfApi().list_repo_tree(
    repo, path_in_repo='all', revision=revision, repo_type='dataset')
    if entry.path in paths}
assert files.keys() == paths
root = Path(snapshot_download(repo, revision=revision, repo_type='dataset',
    allow_patterns=sorted(paths), local_dir='inputs/openr1', max_workers=4))
for name, entry in sorted(files.items()):
    with (root / name).open('rb') as handle:
        assert hashlib.file_digest(handle, 'sha256').hexdigest() == entry.lfs.sha256, name
print('Verified all 20 pinned shard checksums', flush=True)
PY

echo BUILD_PHASE=filter_and_sample
tokenizer="$HOME/e4b-openr1/runtime/tokenizer-$model_rev/tokenizer.json"
test -f "$tokenizer"
if ! test -f dataset/summary.json; then
  "$py" -u "$exp/build_balanced_sft.py" dataset --shards inputs/openr1 --tokenizer "$tokenizer" \
    --size 60000 --seed 0 --cutoff-gemma-tokens 16384 \
    --exclude-problems inputs/rl-problems.txt --exclude-problems inputs/heldout-problems.txt
fi
echo "$expected  dataset/sft/train.jsonl" | sha256sum --check
"$py" - <<'PY'
from pathlib import Path
import json
import pyarrow.parquet as pq

root = Path('dataset')
ids = (root / 'sft/problems.txt').read_text().splitlines()
summary = json.loads((root / 'summary.json').read_text())
assert len(ids) == len(set(ids)) == summary['selected']['total'] == 60000
assert pq.ParquetFile(root / 'selection.parquet').metadata.num_rows == 60000
assert summary['stages']['eligible']['total'] == 65012
assert summary['cutoff_gemma_tokens'] == 16384
PY

echo BUILD_PHASE=upload
gcloud storage cp dataset/sft/train.jsonl dataset/sft/problems.txt "$dest/sft/"
gcloud storage cp dataset/selection.parquet "$dest/selection.parquet"
remote_hash=$(gcloud storage cat "$dest/sft/train.jsonl" | sha256sum)
test "${remote_hash%% *}" = "$expected"
gcloud storage cp dataset/summary.json "$dest/summary.json"
echo "BUILD_DONE $dest"
