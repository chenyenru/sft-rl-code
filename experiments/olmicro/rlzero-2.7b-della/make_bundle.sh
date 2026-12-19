#!/bin/bash
# Builds the stage-0 bundle on the controller: this folder's job files, data/prompts/ and the census parquet. Nothing
# here touches GCP or Hugging Face. One bundle serves both clusters (env.sh picks the paths). The user copies it over:
#   bash experiments/olmicro/rlzero-2.7b-della/make_bundle.sh <out_dir>
# Della:
#   (laptop)     scp olmicro-rlzero-2.7b-della-stage0.tar.gz <netid>@della-vis1.princeton.edu:/scratch/gpfs/ZHUANGL/<netid>/
#   (della-vis1) cd /scratch/gpfs/ZHUANGL/<netid> && tar xzf olmicro-rlzero-2.7b-della-stage0.tar.gz \
#                && cd olmicro-rlzero-2.7b-della-stage0 && sha256sum -c SHA256SUMS && bash setup_env.sh
#   (login node) cd /scratch/gpfs/ZHUANGL/<netid>/olmicro-rlzero-2.7b-della-stage0 && sbatch stage0.slurm
# Neuronic:
#   (laptop)     scp olmicro-rlzero-2.7b-della-stage0.tar.gz <netid>@neuronic.cs.princeton.edu:~
#   (login)      tar xzf olmicro-rlzero-2.7b-della-stage0.tar.gz && cd olmicro-rlzero-2.7b-della-stage0 && sha256sum -c SHA256SUMS
#                salloc --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=02:00:00
#   (in salloc)  srun bash setup_env.sh; exit
#   (login)      sbatch stage0-neuronic.slurm
# Prints the tarball path and its sha256.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
out_dir=${1:?usage: make_bundle.sh <out_dir>}
name=olmicro-rlzero-2.7b-della-stage0
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
b="$stage/$name"
mkdir -p "$b/prompts" "$b/data"
cp "$here"/{DESIGN.md,env.sh,constraints.txt,setup_env.sh,stage0.slurm,stage0-neuronic.slurm,stage0_check.py,reward_verl.py,recipe.py,prepare_data.py} "$b/"
cp "$repo/data/prompts"/{shared_format.py,chat_template.jinja,shared_system_prompt.txt} "$b/prompts/"
cp "$repo/experiments/olmicro/label-budget/rl/data/census-smoke.parquet" "$b/data/"
chmod +x "$b/setup_env.sh"
commit=$(git -C "$repo" rev-parse --short HEAD)
dirty=$(git -C "$repo" status --porcelain -- "$here" "$repo/data/prompts" | wc -l)
printf 'built %s from %s (%s uncommitted paths in the bundle sources)\n' "$(date -u +%FT%TZ)" "$commit" "$dirty" > "$b/BUNDLE_INFO"
(cd "$b" && sha256sum $(find . -type f ! -name SHA256SUMS | sort) > SHA256SUMS)
mkdir -p "$out_dir"
tar -C "$stage" -czf "$out_dir/$name.tar.gz" "$name"
echo "$out_dir/$name.tar.gz $(sha256sum "$out_dir/$name.tar.gz" | cut -c1-16)"
