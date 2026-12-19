#!/usr/bin/env bash
# The stage bundle for the OLMicro-1.4B RL-Zero replication: the OLMicro RL bundle (analysis/olmicro-rl/bundle) with
# maxtext-patched.tar.gz rebuilt from the MaxText fork working tree (~/repo/maxtext-olmicro, sft-rl/olmicro-proto), which
# adds the olmicro-1.4b preset. Packed as the old one was: the tracked files' working-tree contents (git ls-files), plus
# the new, untracked preset yml. The other tarballs are copied unchanged. Prints one line with the tarball's sha256.
#   build_bundle.sh OUT_DIR
set -Eeuo pipefail
out=${1:?out dir}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
src=$repo/experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro-rl/bundle
mt=$HOME/repo/maxtext-olmicro
extra=src/maxtext/configs/models/olmicro-1.4b.yml
[ -f "$mt/$extra" ] || { echo "no $extra in $mt"; exit 1; }
grep -q '"olmicro-1.4b": olmicro_1_4b_config' "$mt/src/maxtext/checkpoint_conversion/utils/hf_model_configs.py" \
  || { echo "fork tree without the olmicro-1.4b registration"; exit 1; }
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd "$mt" && { git ls-files; echo "$extra"; } | sort -u | while IFS= read -r f; do [ -e "$f" ] && printf '%s\0' "$f"; done \
  | tar --null -T - -cf - ) | tar -xf - -C "$tmp"
tar -C "$tmp" -czf "$out/maxtext-patched.tar.gz" .
for f in maxtext-d1e1677.tar.gz olmicro-plugin.tar.gz tunix.tar.gz; do cp -p "$src/$f" "$out/$f"; done
n=$(tar tzf "$out/maxtext-patched.tar.gz" | grep -vc '/$')
echo "BUNDLE $out maxtext-patched files=$n sha256=$(sha256sum "$out/maxtext-patched.tar.gz" | cut -c1-16)"
