#!/usr/bin/env bash
# The stage bundle for Vero RL with images: the OLMicro RL bundle (analysis/olmicro-rl/bundle) with maxtext-patched.tar.gz
# and tunix.tar.gz rebuilt from the fork worktrees that carry the RL image code (~/repo/maxtext-rl-images and
# ~/repo/tunix-rl-images, branches vero-rl-images; neither is committed or pushed). Packed as build_bundle.sh of
# experiments/olmicro/rlzero-1.4b packs MaxText: the tracked files' working-tree contents plus the new, untracked files.
# The other tarballs are copied unchanged. Prints one line with both tarballs' sha256.
#   build_bundle.sh OUT_DIR
set -Eeuo pipefail
out=${1:?out dir}
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
src=$repo/experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro-rl/bundle
mt=${MAXTEXT:-$HOME/repo/maxtext-rl-images}
tx=${TUNIX:-$HOME/repo/tunix-rl-images}
for f in src/maxtext/multimodal/rl_images.py src/maxtext/integration/vllm/maxtext_vllm_adapter/mm_processing.py; do
  [ -f "$mt/$f" ] || { echo "no $f in $mt"; exit 1; }
done
grep -q 'skip_lm_head' "$mt/src/maxtext/integration/tunix/tunix_adapter.py" || { echo "MaxText tree without the chunked log-probability port"; exit 1; }
grep -q 'encoder_image_features' "$mt/src/maxtext/models/models.py" || { echo "MaxText tree without the RL image code"; exit 1; }
grep -q 'images: jax.Array | None = flax.struct.field(default=None, kw_only=True)' "$tx/tunix/rl/common.py" || { echo "tunix tree without TrainExample.images"; exit 1; }
mkdir -p "$out"
pack() {   # pack TREE TARBALL: tracked files as they are in the working tree, plus untracked files that git would add
  local tmp; tmp=$(mktemp -d)
  (cd "$1" && { git ls-files; git ls-files --others --exclude-standard; } | sort -u \
    | while IFS= read -r f; do [ -e "$f" ] && printf '%s\0' "$f"; done | tar --null -T - -cf - ) | tar -xf - -C "$tmp"
  tar -C "$tmp" -czf "$2" .
  rm -rf "$tmp"
}
pack "$mt" "$out/maxtext-patched.tar.gz"
pack "$tx" "$out/tunix.tar.gz"
for f in maxtext-d1e1677.tar.gz olmicro-plugin.tar.gz; do cp -p "$src/$f" "$out/$f"; done
echo "BUNDLE $out maxtext-patched sha256=$(sha256sum "$out/maxtext-patched.tar.gz" | cut -c1-16) files=$(tar tzf "$out/maxtext-patched.tar.gz" | grep -vc '/$') tunix sha256=$(sha256sum "$out/tunix.tar.gz" | cut -c1-16) files=$(tar tzf "$out/tunix.tar.gz" | grep -vc '/$')"
