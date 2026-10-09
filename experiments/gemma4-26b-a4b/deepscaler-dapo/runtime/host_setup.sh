#!/usr/bin/env bash
# Build the pinned runtime on one TPU host (idempotent; keyed by SETUP_KEY).
# Same install recipe as the Gemma 4 GSM8K GRPO hosts, with the MaxText and
# tunix forks from this repo in place of runtime patching.
set -Eeuo pipefail
umask 022
repo=${REPO:?}
runtime=${RUNTIME:?}
key=${SETUP_KEY:?}
maxtext=$repo/third_party/maxtext
tunix=$repo/third_party/tunix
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
"$uv" pip install --python "$py" 'wandb==0.28.0' 'pylatexenc==2.10' 'sympy==1.14.0'
site=$("$py" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
"$py" "$repo/patches/tpu_inference.py" --site-packages "$site"
echo SETUP_PHASE=verify
JAX_PLATFORMS=cpu "$py" - "$ready" "$tunix" "$maxtext" <<'PY'
import hashlib, importlib.metadata as m, json, pathlib, sys
ready, tunix_root, maxtext_root = sys.argv[1:4]
import tunix, tpu_inference, vllm
from maxtext.layers import moe
from tpu_inference.layers.common import fused_moe_gmm
def sha(module): return hashlib.sha256(pathlib.Path(module.__file__).read_bytes()).hexdigest()
assert sha(moe) == '6f8c38e0d4b43c2c0730481a1a5ed71f441c55c15c9746ec87a527802a5de28a', 'moe.py differs from the audited kernel'
assert sha(fused_moe_gmm) == '98d5cb0f385f5a3a633ec2617642469e888f8d9858f4740e4c1868a876a18ecf', 'fused_moe_gmm differs'
assert pathlib.Path(tunix.__file__).resolve().is_relative_to(pathlib.Path(tunix_root).resolve()), tunix.__file__
assert pathlib.Path(moe.__file__).resolve().is_relative_to(pathlib.Path(maxtext_root).resolve()), moe.__file__
assert m.version('jax') == '0.11.0' and m.version('flax') == '0.12.8', (m.version('jax'), m.version('flax'))
from tunix.rl.grpo import dapo_learner
assert hasattr(dapo_learner, 'ResampleFn'), 'tunix fork without DAPO dynamic sampling'
versions = {n: m.version(n) for n in ['jax', 'flax', 'google-tunix', 'vllm', 'tpu-inference', 'sympy', 'pylatexenc']}
pathlib.Path(ready).write_text(json.dumps(versions, indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
