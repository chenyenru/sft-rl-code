#!/usr/bin/env bash
# Step `setup` (every worker): the host environment for the gate, built in stage 0's own directory ~/vero-s0/runtime
# (not ~/olmicro-parity, so another workload's runtime on the machine is never touched).
#   - the worker shows the chips the driver's accelerator table gives it (S0_CHIPS / S0_HOSTS), and the staged MaxText
#     tarball is the one the driver built (S0_MT_SHA);
#   - the runtime trees: the staged bundle (bundle/ in the staged file set, every file's sha256 already checked
#     against MANIFEST.sha256) is laid out as tpu-parity's `remote.sh stage` lays it out: MaxText fork, OLMicro
#     plugin and tunix trees, the tpu-inference tarball and patch, host_setup.sh and pipeline.sh. Done again only
#     when the bundle differs from the one this worker's runtime was built from;
#   - the runtime itself: tpu-parity's pipeline.sh setup-base setup-vllm, unchanged, with OLMICRO_BASE pointing at
#     that directory (MaxText fork [tpu-post-train], transformers 5.15.1, vLLM, tpu-inference, tunix), as the E4B
#     RL-Zero hosts are set up. It runs as a child of this step: in its session, under its time limit, and stopped
#     with it. A failure whose log ends in a download error is marked infra=1 (the driver reruns the step); any other
#     failure (an import, a version check) is a plain failure and is not rerun;
#   - the MaxText tree is the vero-image-sft fork (multimodal SFT setting and test, the logit checker and its image);
#   - Python packages of the data builder and the golden-logit script: datasets, pyarrow, Pillow, huggingface_hub,
#     tokenizers >= 0.22, torch, transformers, jinja2, safetensors, psutil. Missing ones are installed with uv, with
#     the installed transformers version pinned in the same resolution so it is not moved. An install that fails on
#     the network is marked infra=1; one that fails to resolve is a plain failure (deps_install);
#   - imports: maxtext from the staged tree, the gemma4-26b preset, the 672x960 image constants, the Hugging Face
#     auto classes.
# Per slice, never recorded in the bucket: it runs again on every claim and is quick once the venv is built.
# Result: S0_DONE step=setup worker=<n> acc= chips= runtime=built|kept jax= libtpu= torch= transformers= tokenizers=
#         datasets= ... installed=<list|none> mem_total_gb= disk_free_gb= cpus=
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/setup
mkdir -p "$work"
rt=$S0_RT_BASE
# network_failure (text on stdin): the text names a failure of the network or of the package index, which a rerun may
# fix. Anything else (a version conflict, no matching distribution, a build or import error) is the same every time.
network_failure() {
  grep -qiE 'failed to (download|fetch)|connection (reset|refused|timed out|aborted)|timed out|timeout|temporary failure|could not resolve|dns error|error sending request|unexpected eof|http (status|error)[^0-9]*(429|50[0-9])|(429|502|503|504) '
}

s0_phase phase=check_slice
chips=$(ls /dev/vfio 2> /dev/null | grep -cE '^[0-9]+$')
[ "$chips" = "$S0_CHIPS_PER_HOST" ] \
  || s0_fail chips "this worker shows $chips chips; $S0_ACC is $S0_CHIPS chips on $S0_HOSTS workers, $S0_CHIPS_PER_HOST each"
[[ ${S0_MT_SHA:-} =~ ^[0-9a-f]{64}$ ]] || s0_fail no_bundle_sha "S0_MT_SHA is not set"
for f in maxtext-patched.tar.gz olmicro-plugin.tar.gz tunix.tar.gz tpu_inference-0.0.0.post2.tar.gz \
         tools/host_setup.sh tools/pipeline.sh patches/tpu_inference.py; do
  [ -f "$S0_BUNDLE/$f" ] || s0_fail no_bundle "$S0_BUNDLE/$f is not staged"
done
[ "$(sha256sum "$S0_BUNDLE_TGZ" | cut -c1-64)" = "$S0_MT_SHA" ] \
  || s0_fail bundle_mismatch "$S0_BUNDLE_TGZ is not the bundle the driver built (S0_MT_SHA)"

# ---- the runtime trees, from the staged bundle -------------------------------------------------------------------------
bundle_id=$(cd "$S0_BUNDLE" && find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)
runtime=kept
mkdir -p "$rt/src" "$rt/tools" "$rt/logs"
if [ "$(cat "$rt/.bundle" 2> /dev/null)" != "$bundle_id" ]; then
  s0_phase phase=runtime_files bundle="$bundle_id"
  runtime=built
  # another bundle's trees (or none): replace them and forget that bundle's finished setup phases
  rm -f "$rt/.bundle" "$rt"/logs/*.done "$rt"/logs/*.fail
  for t in maxtext:maxtext-patched olmicro-plugin:olmicro-plugin tunix:tunix; do
    d=${t%%:*}
    rm -rf "$rt/src/$d"
    mkdir -p "$rt/src/$d"
    tar xzf "$S0_BUNDLE/${t##*:}.tar.gz" -C "$rt/src/$d" 2> "$work/untar.err" \
      || s0_fail runtime_untar "$d: $(tail -n 1 "$work/untar.err" | cut -c1-200)"
  done
  mkdir -p "$rt/src/patches"
  cp -f "$S0_BUNDLE/patches/tpu_inference.py" "$rt/src/patches/tpu_inference.py" \
    && cp -f "$S0_BUNDLE/tpu_inference-0.0.0.post2.tar.gz" "$rt/src/" \
    && cp -f "$S0_BUNDLE/tools/host_setup.sh" "$S0_BUNDLE/tools/pipeline.sh" "$rt/tools/" \
    || s0_fail runtime_files "copying the bundle's files into $rt failed"
  echo "$bundle_id" > "$rt/.bundle"
fi

# ---- the runtime: tpu-parity's own setup, unchanged, in this directory -------------------------------------------------
s0_phase phase=runtime_setup runtime="$runtime"
OLMICRO_BASE=$rt bash "$rt/tools/pipeline.sh" setup-base setup-vllm > "$work/pipeline.out" 2>&1
prc=$?
if [ $prc -ne 0 ]; then
  phase=$(cd "$rt/logs" 2> /dev/null && ls -t setup-*.fail 2> /dev/null | head -n 1)
  phase=${phase%.fail}
  log=$rt/logs/${phase:-setup-base}.log
  last=$(tail -n 20 "$log" 2> /dev/null)
  why="${phase:-pipeline} rc $prc: $(tail -n 2 <<< "$last" | tr '\n' ' ' | cut -c1-220)"
  # host_setup.sh installs from PyPI and GitHub; only a failure that names the network is a download that a rerun
  # may fix. An import error or a failed version check comes back the same every time and is not rerun.
  if network_failure <<< "$last"; then s0_fail_infra runtime_download "$why"; fi
  s0_fail runtime_setup "$why"
fi

s0_phase phase=check_runtime
[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing after the runtime setup"
[ -x "$S0_UV" ] || s0_fail no_uv "$S0_UV is missing"
for f in src/maxtext/configs/base.yml src/maxtext/configs/models/gemma4-26b.yml src/maxtext/multimodal/processor_gemma4.py \
         src/maxtext/checkpoint_conversion/to_maxtext.py tests/unit/sft_multimodal_preformatted_test.py \
         tests/utils/forward_pass_logit_checker.py tests/assets/test_image.jpg; do
  [ -f "$S0_MAXTEXT/$f" ] || s0_fail fork_tree "$S0_MAXTEXT lacks $f"
done
grep -q '^sft_multimodal_preformatted:' "$S0_MAXTEXT/src/maxtext/configs/base.yml" \
  || s0_fail fork_tree "base.yml has no sft_multimodal_preformatted setting: not the vero-image-sft tree"
[ -d "$S0_TUNIX" ] || s0_fail no_tunix "$S0_TUNIX is missing"

s0_phase phase=deps
missing=$(JAX_PLATFORMS=cpu "$S0_PY" - << 'PY' 2> "$work/deps-check.err"
import importlib
need = []
for mod, req in [('torch', 'torch'), ('transformers', 'transformers'), ('datasets', 'datasets'), ('pyarrow', 'pyarrow'),
                 ('PIL', 'Pillow'), ('huggingface_hub', 'huggingface_hub'), ('jinja2', 'jinja2'),
                 ('safetensors', 'safetensors'), ('psutil', 'psutil'), ('numpy', 'numpy')]:
  try:
    importlib.import_module(mod)
  except Exception:  # pylint: disable=broad-except
    need.append(req)
try:
  import tokenizers
  if tuple(int(x) for x in tokenizers.__version__.split('.')[:2]) < (0, 22):   # build_sft_parquet.py needs 0.22
    need.append('tokenizers>=0.22')
except Exception:  # pylint: disable=broad-except
  need.append('tokenizers>=0.22')
print(' '.join(need))
PY
) || s0_fail deps_check "$(tail -n 1 "$work/deps-check.err")"
installed=none
if [ -n "$missing" ]; then
  case " $missing " in *" transformers "*) s0_fail deps "transformers is not installed: the runtime setup did not finish";; esac
  tv=$("$S0_PY" -c 'import importlib.metadata as m; print(m.version("transformers"))') || s0_fail deps "transformers version unreadable"
  s0_phase phase=install packages="$(printf '%s' "$missing" | tr ' ' ',')" keep="transformers==$tv"
  # shellcheck disable=SC2086
  if ! UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu "$S0_UV" pip install --python "$S0_PY" $missing "transformers==$tv" \
       > "$work/deps-install.log" 2>&1; then
    why="uv pip install $missing: $(tail -n 1 "$work/deps-install.log" | cut -c1-200)"
    # a download that did not arrive is rerun; a resolution failure (no version fits beside transformers==$tv, no
    # matching distribution) is not: it would fail the same way again
    if tail -n 20 "$work/deps-install.log" | network_failure; then s0_fail_infra deps_download "$why"; fi
    s0_fail deps_install "$why"
  fi
  installed=$(printf '%s' "$missing" | tr ' ' ',')
fi

s0_phase phase=verify
versions=$(JAX_PLATFORMS=cpu "$S0_PY" - "$S0_MAXTEXT" << 'PY' 2> "$work/verify.err"
import importlib.metadata as m, pathlib, sys
import maxtext
root = pathlib.Path(sys.argv[1]).resolve()
assert pathlib.Path(maxtext.__file__).resolve().is_relative_to(root), f'maxtext is imported from {maxtext.__file__}'
from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS
from maxtext.utils.globals import HF_IDS
assert 'gemma4-26b' in HF_MODEL_CONFIGS and 'gemma4-26b' in HF_IDS, 'no gemma4-26b preset'
from maxtext.multimodal import processor_gemma4 as p
assert (p.GEMMA4_IMAGE_HEIGHT, p.GEMMA4_IMAGE_WIDTH, p.GEMMA4_PATCH_SIZE, p.GEMMA4_POOLING_KERNEL,
        p.GEMMA4_TOKEN_PLACEHOLDER) == (672, 960, 16, 3, 258880), 'image constants differ from 672x960 / 280 tokens'
import datasets, huggingface_hub, jinja2, PIL, psutil, pyarrow, safetensors, tokenizers, torch, transformers  # noqa: F401
from transformers import AutoModelForCausalLM, AutoProcessor  # noqa: F401
assert tuple(int(x) for x in tokenizers.__version__.split('.')[:2]) >= (0, 22), f'tokenizers {tokenizers.__version__} < 0.22'
names = ['jax', 'jaxlib', 'libtpu', 'flax', 'torch', 'transformers', 'tokenizers', 'datasets', 'pyarrow', 'pillow',
         'huggingface-hub', 'safetensors']
print(' '.join(f"{n.replace('-', '_')}={m.version(n)}" for n in names))
PY
) || s0_fail verify "$(tail -n 1 "$work/verify.err")"

mem_total_gb=$(awk '/^MemTotal:/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)
disk_free_gb=$(df -BG --output=avail "$S0_WORK" | tail -n 1 | tr -cd '0-9')
# shellcheck disable=SC2086
s0_done "worker=$S0_WORKER" "acc=$S0_ACC" "chips=$chips" "runtime=$runtime" $versions "installed=$installed" \
  "mem_total_gb=$mem_total_gb" "disk_free_gb=$disk_free_gb" "cpus=$(nproc)"
