#!/usr/bin/env bash
# Build the pinned runtime on one TPU host (idempotent; keyed by SETUP_KEY).
# Same install recipe as the Gemma 4 DAPO hosts (MaxText and tunix forks from this
# repo), plus the isolated scorer venv and the pinned Qwen3.5-4B-Base / DeepScaleR files.
set -Eeuo pipefail
umask 022
repo=${REPO:?}
base=${GRPO_BASE:?}
key=${SETUP_KEY:?}
runtime=$base/runtime
maxtext=$repo/third_party/maxtext
tunix=$repo/third_party/tunix
experiment=$repo/experiments/qwen3.5-4b/deepscaler-grpo
ready=$runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu VLLM_TARGET_DEVICE=tpu
mkdir -p "$runtime"
if ! test -x /home/rebecca/.local/bin/uv; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
fi
uv=/home/rebecca/.local/bin/uv
if ! "$uv" python find 3.12.14 >/dev/null 2>&1 && ! "$uv" python install 3.12.14 >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
  "$uv" python install 3.12.14
fi
venv=$runtime/venv
test -x "$venv/bin/python" || "$uv" venv --python 3.12.14 "$venv"
py=$venv/bin/python
echo SETUP_PHASE=maxtext
"$uv" pip install --python "$py" -e "$maxtext[tpu-post-train]" --resolution=lowest
echo SETUP_PHASE=tunix
"$uv" pip install --python "$py" -e "$tunix" --no-deps
echo SETUP_PHASE=vllm
"$uv" pip install --python "$py" 'vllm @ git+https://github.com/vllm-project/vllm@0ba2aa35a81dcc3246b26291368b53fa2389c7d7' --no-deps --no-build-isolation
echo SETUP_PHASE=tpu_inference
"$uv" pip install --python "$py" "$runtime/tpu_inference-0.0.0.post2.tar.gz" "$maxtext/src/maxtext/integration/vllm" --no-deps --no-build-isolation
"$uv" pip install --python "$py" 'wandb==0.28.0' 'pyarrow' 'google-cloud-storage'
site=$("$py" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
"$py" "$repo/patches/tpu_inference.py" --site-packages "$site"

echo SETUP_PHASE=scorer
# The reference verifier needs ANTLR 4.11, which conflicts with MaxText's 4.9.3.
scorer=$runtime/scorer-venv
test -x "$scorer/bin/python" || "$uv" venv --python 3.12.14 "$scorer"
"$uv" pip install --python "$scorer/bin/python" 'sympy==1.14.0' 'antlr4-python3-runtime==4.11.0'

echo SETUP_PHASE=assets
# Public, ungated downloads at pinned revisions; no token on the host.
HF_HUB_DISABLE_TELEMETRY=1 "$py" - "$base" <<'PY'
import hashlib, json, pathlib, sys
from huggingface_hub import hf_hub_download, snapshot_download
base = pathlib.Path(sys.argv[1])
snapshot_download('Qwen/Qwen3.5-4B-Base', revision='1001bb4d826a52d1f399e183466143f4da7b741b',
                  local_dir=base / 'model', token=False, max_workers=4)
f = hf_hub_download('mnoukhov/deepscaler-10k-rlvr', 'data/train-00000-of-00001.parquet', repo_type='dataset',
                    revision='15ed42da39102688b5191028d2b9602e68bddb34', local_dir=base / 'data', token=False)
digest = hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
assert digest == '407820b08c0aef5630588269585ad12c25059b831f0cd46d7301a3274414a857', digest
print('ASSETS_READY', f)
PY

echo SETUP_PHASE=verify
JAX_PLATFORMS=cpu "$py" - "$ready" "$tunix" "$maxtext" "$base" <<'PY'
import importlib.metadata as m, json, pathlib, sys
ready, tunix_root, maxtext_root, base = sys.argv[1:5]
import tunix, tpu_inference, vllm, transformers
from maxtext.models import qwen3_5
from transformers import AutoTokenizer
assert pathlib.Path(qwen3_5.__file__).resolve().is_relative_to(pathlib.Path(maxtext_root).resolve()), qwen3_5.__file__
assert pathlib.Path(tunix.__file__).resolve().is_relative_to(pathlib.Path(tunix_root).resolve()), tunix.__file__
assert m.version('jax') == '0.11.0' and m.version('flax') == '0.12.8', (m.version('jax'), m.version('flax'))
tok = AutoTokenizer.from_pretrained(pathlib.Path(base) / 'model', local_files_only=True)
assert tok.convert_tokens_to_ids('<|endoftext|>') == 248044, tok.convert_tokens_to_ids('<|endoftext|>')
assert len(tok.encode('<|im_start|>user', add_special_tokens=False)) == 2
versions = {n: m.version(n) for n in ['jax', 'flax', 'google-tunix', 'vllm', 'tpu-inference', 'transformers', 'torch']}
pathlib.Path(ready).write_text(json.dumps(versions, indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
