#!/usr/bin/env bash
# The stage bundle of the Qwen3.5-0.8B training path (TRACK-T.md): the OLMicro-1.4B RL bundle
# (runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro14b-rl/bundle: pristine MaxText d1e1677, the OLMicro transformers
# plugin, tunix) with maxtext-patched.tar.gz rebuilt from one commit of the MaxText fork worktree ~/repo/maxtext-q35-08b
# (branch qwen35-08b: the olmicro-proto tree the OLMicro RL bundle carried, plus the qwen3.5-0.8b preset). The tarball
# holds exactly the commit's files (git archive), so uncommitted work in the worktree (track V shares it) never ships.
# tpu-parity remote.sh stage takes OUT_DIR as its STAGE_DIR. Prints one line with the commit and the tarball's sha256.
#   build_bundle.sh OUT_DIR [COMMIT]     (default: the worktree's qwen35-08b branch head)
set -Eeuo pipefail
out=${1:?out dir}
mt=$HOME/repo/maxtext-q35-08b
commit=$(git -C "$mt" rev-parse "${2:-qwen35-08b}")
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
src=$repo/experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro14b-rl/bundle
git -C "$mt" cat-file -e "$commit:src/maxtext/configs/models/qwen3.5-0.8b.yml" \
  || { echo "commit $commit has no qwen3.5-0.8b preset"; exit 1; }
mkdir -p "$out"
git -C "$mt" archive --format=tar "$commit" | gzip -n > "$out/maxtext-patched.tar.gz.tmp"
mv -f "$out/maxtext-patched.tar.gz.tmp" "$out/maxtext-patched.tar.gz"
for f in maxtext-d1e1677.tar.gz olmicro-plugin.tar.gz tunix.tar.gz; do cp -p "$src/$f" "$out/$f"; done
echo "$commit" > "$out/COMMIT"
n=$(tar tzf "$out/maxtext-patched.tar.gz" | grep -vc '/$')
echo "BUNDLE $out commit=${commit:0:8} maxtext-patched files=$n sha256=$(sha256sum "$out/maxtext-patched.tar.gz" | cut -c1-16)"
