#!/usr/bin/env bash
# The runtime bundle for the Vero stage-0 image SFT gate: everything the `setup` step needs to build the runtime on a
# worker, as files in OUT_DIR. driver.py stages all of it with the stage-0 files (one tar, every file's sha256 checked
# on every worker) and every step's key covers it.
#   maxtext-patched.tar.gz   rebuilt here from the MaxText fork worktree ~/repo/maxtext-vero-sft (branch
#                            vero-image-sft off 543a9ca8), packed as experiments/olmicro/rlzero-1.4b/build_bundle.sh
#                            packs its tree: the working-tree contents of the tracked files (git ls-files, so
#                            uncommitted edits ship) plus every untracked file git does not ignore
#                            (tests/unit/sft_multimodal_preformatted_test.py must be among them or tracked). The fork
#                            tree is only read.
#   olmicro-plugin.tar.gz, tunix.tar.gz        copied unchanged from the bundle the E4B RL-Zero driver stages
#                                              (analysis/olmicro-rl/bundle)
#   tpu_inference-0.0.0.post2.tar.gz           copied unchanged from ~/grpo-gsm8k-20260912 (as tpu-parity's remote.sh
#                                              stage takes it)
#   tools/host_setup.sh, tools/pipeline.sh     tpu-parity's runtime setup, copied unchanged from its tools folder as it
#                                              is now; the setup step runs them with OLMICRO_BASE=~/vero-s0/runtime
#   patches/tpu_inference.py                   the repository's patches/tpu_inference.py, which host_setup.sh applies
#
# The MaxText tarball is reproducible: members sorted by name, fixed mtime, owner and group, gzip without a timestamp.
# The same working tree always gives the same sha256, which is the bundle's identity (the converted-base prefix carries
# its first 12 hex digits), so a rebuild after a driver restart does not change that name unless the fork tree changed.
#   build_bundle.sh OUT_DIR        env: S0_MAXTEXT_TREE (default ~/repo/maxtext-vero-sft), S0_BUNDLE_SRC,
#                                  S0_TPU_INFERENCE (the tpu-inference tarball)
# Prints one line: BUNDLE <out> maxtext-patched files=<n> sha256=<64 hex>
set -Eeuo pipefail
out=${1:?out dir}
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
src=${S0_BUNDLE_SRC:-$repo/experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro-rl/bundle}
mt=${S0_MAXTEXT_TREE:-$HOME/repo/maxtext-vero-sft}
tpu_inference=${S0_TPU_INFERENCE:-$HOME/grpo-gsm8k-20260912/tpu_inference-0.0.0.post2.tar.gz}
parity=$repo/experiments/olmicro/tpu-parity/tools
base=543a9ca8
need=(tests/unit/sft_multimodal_preformatted_test.py tests/utils/forward_pass_logit_checker.py tests/assets/test_image.jpg
      src/maxtext/checkpoint_conversion/to_maxtext.py src/maxtext/multimodal/processor_gemma4.py
      src/maxtext/configs/models/gemma4-26b.yml)
[ "$(git -C "$mt" rev-parse --abbrev-ref HEAD)" = vero-image-sft ] || { echo "BUNDLE_FAIL $mt is not on branch vero-image-sft"; exit 1; }
git -C "$mt" merge-base --is-ancestor "$base" HEAD || { echo "BUNDLE_FAIL $mt HEAD does not descend from $base"; exit 1; }
for f in "${need[@]}"; do [ -f "$mt/$f" ] || { echo "BUNDLE_FAIL no $f in $mt"; exit 1; }; done
grep -q '^sft_multimodal_preformatted:' "$mt/src/maxtext/configs/base.yml" \
  || { echo "BUNDLE_FAIL fork tree without the sft_multimodal_preformatted setting"; exit 1; }
for f in "$src/olmicro-plugin.tar.gz" "$src/tunix.tar.gz" "$tpu_inference" "$parity/host_setup.sh" "$parity/pipeline.sh" \
         "$repo/patches/tpu_inference.py"; do
  [ -f "$f" ] || { echo "BUNDLE_FAIL no $f"; exit 1; }
done
mkdir -p "$out/tools" "$out/patches"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# tracked files and untracked-but-not-ignored files that exist in the working tree, sorted bytewise
(cd "$mt" && { git ls-files -z; git ls-files -z --others --exclude-standard; } | LC_ALL=C sort -zu \
  | while IFS= read -r -d '' f; do if [ -e "$f" ]; then printf '%s\0' "$f"; fi; done) > "$tmp/list"
for f in "${need[@]}"; do   # grep reads the file itself: a pipe into `grep -q` can fail under pipefail (SIGPIPE)
  grep -qzxF "$f" "$tmp/list" || { echo "BUNDLE_FAIL $f would not ship (ignored by git?)"; exit 1; }
done
(cd "$mt" && tar --no-recursion --format=gnu --mtime='2020-01-01 00:00:00 UTC' --owner=0 --group=0 --numeric-owner \
  -cf - --null -T "$tmp/list") | gzip -n > "$tmp/maxtext-patched.tar.gz"
n=$(tar tzf "$tmp/maxtext-patched.tar.gz" | grep -vc '/$')
[ "$n" -eq "$(tr -cd '\0' < "$tmp/list" | wc -c)" ] || { echo "BUNDLE_FAIL tarball holds $n files, the list has another count"; exit 1; }
mv -f "$tmp/maxtext-patched.tar.gz" "$out/maxtext-patched.tar.gz"
cp -p "$src/olmicro-plugin.tar.gz" "$src/tunix.tar.gz" "$out/"
cp -p "$tpu_inference" "$out/tpu_inference-0.0.0.post2.tar.gz"
cp -p "$parity/host_setup.sh" "$parity/pipeline.sh" "$out/tools/"
cp -p "$repo/patches/tpu_inference.py" "$out/patches/tpu_inference.py"
echo "BUNDLE $out maxtext-patched files=$n sha256=$(sha256sum "$out/maxtext-patched.tar.gz" | cut -c1-64)"
