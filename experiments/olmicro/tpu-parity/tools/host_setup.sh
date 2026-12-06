#!/usr/bin/env bash
# Build the OLMicro parity runtime on one TPU host (idempotent per phase).
#   host_setup.sh base   MaxText (the patched olmicro-proto tree) [tpu-post-train], lowest-resolved pins, plus
#                        transformers 5.15.1 and AI2's transformers plugin (7bb974d) for the reference model
#   host_setup.sh vllm   adds vLLM 0ba2aa35, tpu-inference 0.0.0.post2 (+ patches/tpu_inference.py --gdn-beta-scale)
#                        and the tunix fork (sft-rl-code submodule pin 02fd222) for M2
# The code trees are staged from the controller with scp (nothing is cloned from GitHub); PyPI and the vLLM git
# commit are the only downloads. Prints SETUP_PHASE=... lines and finishes with SETUP_READY <versions json>.
set -Eeuo pipefail
umask 022
phase=${1:?base|vllm}
base=${OLMICRO_BASE:-$HOME/olmicro-parity}
src=$base/src
rt=$base/rt
mkdir -p "$rt"
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu
uv=$HOME/.local/bin/uv
if ! test -x "$uv"; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh; fi
"$uv" python find 3.12.14 >/dev/null 2>&1 || "$uv" python install 3.12.14
venv=$rt/venv
test -x "$venv/bin/python" || "$uv" venv --python 3.12.14 "$venv"
py=$venv/bin/python

if [ "$phase" = base ]; then
  echo SETUP_PHASE=maxtext
  "$uv" pip install --python "$py" -e "$src/maxtext[tpu-post-train]" --resolution=lowest
  # the lowest resolution picks tensorflow-text 2.21.0, whose .so fails to import against tensorflow 2.21.0 (undefined
  # symbol icudt77_dat; seen on a v6e-8 2026-12-02); 2.21.1 (same tensorflow>=2.21,<2.22 range) imports. MaxEngine needs
  # it: JetStream's token utils import seqio, which imports tensorflow_text
  "$uv" pip install --python "$py" 'tensorflow-text==2.21.1'
  # MaxEngine needs JetStream (in MaxText's requirements.txt, not in the tpu-post-train set); its imports (seqio,
  # tensorflow, tiktoken, protobuf, ...) are already installed above
  "$uv" pip install --python "$py" --no-deps \
    'google-jetstream @ https://github.com/AI-Hypercomputer/JetStream/archive/29329e8e73820993f77cfc8efe34eb2a73f5de98.zip'
  echo SETUP_PHASE=reference
  # the plugin is tested on transformers 5.12.1-5.15.1; the design pins 5.15.1 (MaxText needs >= 5.12.1)
  "$uv" pip install --python "$py" 'transformers==5.15.1'
  "$uv" pip install --python "$py" --no-deps "$src/olmicro-plugin"
  echo SETUP_PHASE=verify
  JAX_PLATFORMS=cpu "$py" - "$src/maxtext" <<'PY'
import importlib.metadata as m, json, pathlib, sys
import maxtext, transformers_plugin
import tensorflow_text, seqio  # noqa: F401  (MaxEngine -> JetStream -> seqio -> tensorflow_text)
from maxtext.models import olmicro  # noqa: F401
assert pathlib.Path(maxtext.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve()), maxtext.__file__
from maxtext.inference.maxengine import maxengine
assert not getattr(maxengine.engine_api, '_IS_STUB', True), 'MaxEngine is using the JetStream stub'
from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS
assert HF_MODEL_CONFIGS['olmicro-275m'].to_dict()['model_type'] == 'olmicro', HF_MODEL_CONFIGS['olmicro-275m'].to_dict()
transformers_plugin.register()
from transformers_plugin import OlmicroForCausalLM  # noqa: F401
v = {n: m.version(n) for n in ['jax', 'jaxlib', 'libtpu', 'flax', 'orbax-checkpoint', 'torch', 'transformers',
                              'safetensors', 'huggingface-hub', 'tokenizers', 'olmicro-transformers-plugin',
                              'google-jetstream', 'tensorflow', 'tensorflow-text']}
assert v['transformers'] == '5.15.1', v
print('SETUP_READY ' + json.dumps(v))
PY
elif [ "$phase" = vllm ]; then
  export VLLM_TARGET_DEVICE=tpu
  echo SETUP_PHASE=vllm
  "$uv" pip install --python "$py" 'vllm @ git+https://github.com/vllm-project/vllm@0ba2aa35a81dcc3246b26291368b53fa2389c7d7' --no-deps --no-build-isolation
  echo SETUP_PHASE=tpu_inference
  "$uv" pip install --python "$py" "$src/tpu_inference-0.0.0.post2.tar.gz" "$src/maxtext/src/maxtext/integration/vllm" --no-deps --no-build-isolation
  site=$("$py" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
  "$py" "$src/patches/tpu_inference.py" --site-packages "$site" --gdn-beta-scale
  echo SETUP_PHASE=tunix
  "$uv" pip install --python "$py" -e "$src/tunix" --no-deps
  echo SETUP_PHASE=verify
  JAX_PLATFORMS=cpu "$py" - "$src/tunix" <<'PY'
import importlib.metadata as m, inspect, json, pathlib, sys
import tpu_inference, vllm, tunix  # noqa: F401
from tpu_inference.layers.common.gdn_attention import run_jax_gdn_attention
from tpu_inference.kernels.gdn.v3 import config as gdn_config
assert 'beta_scale' in inspect.signature(run_jax_gdn_attention).parameters, 'GDN beta_scale patch missing'
assert 'beta_scale' in gdn_config.GDNConfig.__dataclass_fields__
assert pathlib.Path(tunix.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve()), tunix.__file__
from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmSampler  # noqa: F401
print('SETUP_READY ' + json.dumps({n: m.version(n) for n in ['jax', 'vllm', 'tpu-inference', 'transformers', 'google-tunix']}))
PY
else
  echo "unknown phase $phase" >&2; exit 2
fi
