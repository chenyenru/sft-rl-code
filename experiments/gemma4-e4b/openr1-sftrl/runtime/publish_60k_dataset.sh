#!/usr/bin/env bash
# Run on a us-east5 host with bucket access and an authenticated Hugging Face CLI.
set -euo pipefail
repo_id=${1:?pass the Hugging Face dataset repository ID}
prefix=gs://rebecca_east5/gemma4-e4b-openr1-sftrl/data/openr1-math-sft-gemma-16384-seed0
expected=6aaf53524caec734576e1584d66b927e686fe1d05ee618422354857b21842e25
runtime="$HOME/e4b-openr1/runtime/venv/bin"
hf="$runtime/hf"
py="$runtime/python"
"$hf" auth whoami

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/sft"
gcloud storage cp "$prefix/summary.json" "$prefix/selection.parquet" "$work/"
gcloud storage cp "$prefix/sft/train.jsonl" "$prefix/sft/problems.txt" "$work/sft/"
echo "$expected  $work/sft/train.jsonl" | sha256sum --check
"$py" - "$work" <<'PY'
import json
import sys
from pathlib import Path
import pyarrow.parquet as pq

root = Path(sys.argv[1])
summary = json.loads((root / 'summary.json').read_text())
ids = (root / 'sft/problems.txt').read_text().splitlines()
with (root / 'sft/train.jsonl').open('rb') as f:
    count = sum(1 for _ in f)
assert len(ids) == len(set(ids)) == count == summary['selected']['total'] == 60000
assert pq.ParquetFile(root / 'selection.parquet').metadata.num_rows == count
assert summary['cutoff_gemma_tokens'] == 16384
PY

cat > "$work/README.md" <<'CARD'
---
license: apache-2.0
language:
- en
task_categories:
- text-generation
pretty_name: OpenR1 Math 60K for Gemma SFT
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: sft/train.jsonl
- config_name: selection
  data_files:
  - split: train
    path: selection.parquet
---

# OpenR1 Math 60K for Gemma SFT

60,000 unique math problems with one DeepSeek-R1 trace per problem, drawn from the pinned [OpenR1-Math-220k dataset](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/tree/e4e141ec9dea9f8326f4d347be56105859b2bd68/all). This release combines the `default` and `extended` splits. It contains SFT examples only.

The build retained problems with at least one complete Math-Verify-correct trace, a nonempty and consistent gold answer, and a per-problem median of at most 16,384 Gemma tokens across correct, complete raw traces. The chosen response passed the shared-format checks and fit the 16,384-token response and 17,408-token total limits. The build excluded benchmark matches and problems reserved for a prior RL or held-out split. It sampled proportionally by source from the 65,012 eligible problems using seed 0. Upstream question-type labels were used for filtering.

- `sft/train.jsonl` contains the system, user, and assistant messages, in training order.
- `selection.parquet` contains selected problem text, gold answers, source, trace targets and token counts.
- `sft/problems.txt` contains one selected problem ID per training row.
- `summary.json` records the revisions, checksums, filter counts, and source quotas.

Gold answers and the Math-Verify labels originate upstream. The release does not independently verify each gold answer or proof.
CARD

"$py" - "$repo_id" "$work" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

repo, folder = sys.argv[1:]
api = HfApi()
try:
    api.repo_info(repo, repo_type='dataset')
except RepositoryNotFoundError:
    pass
else:
    raise SystemExit(f'Choose an unused dataset repository ID: {repo}')
api.create_repo(repo, repo_type='dataset', private=False)
commit = api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=folder,
                           commit_message='Publish verified 60K OpenR1-Math SFT dataset')
expected = {'README.md', 'summary.json', 'selection.parquet', 'sft/train.jsonl', 'sft/problems.txt'}
assert expected <= set(api.list_repo_files(repo, repo_type='dataset', revision=commit.oid))
files = api.get_paths_info(repo, sorted(expected), repo_type='dataset', revision=commit.oid)
assert {file.path: file.size for file in files} == {
    name: (Path(folder) / name).stat().st_size for name in expected}
train = next(file for file in files if file.path == 'sft/train.jsonl')
if train.lfs is not None:
    assert train.lfs.sha256 == '6aaf53524caec734576e1584d66b927e686fe1d05ee618422354857b21842e25'
print(f'PUBLISHED https://huggingface.co/datasets/{repo} revision={commit.oid}', flush=True)
PY
