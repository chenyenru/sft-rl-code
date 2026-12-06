#!/usr/bin/env bash
# OLMicro SFT runtime on one TPU host (idempotent; keyed by SETUP_KEY = sft-rl-code pin + MaxText fork commit).
# The openr1-sftrl runtime recipe (MaxText [tpu-post-train] lowest-resolved, tunix --no-deps) on the MaxText fork
# checkout (sft-rl/olmicro-proto, with the olmicro-2.7b preset), plus transformers 5.15.1 (the OLMicro tokenizer class
# TokenizersBackend needs transformers 5) and the 2.7B tokenizer files. No vLLM.
# Env: REPO (the clone: third_party/maxtext checked out at the fork commit) RUNTIME SETUP_KEY MODEL_REVISION
set -Eeuo pipefail
umask 022
repo=${REPO:?}; runtime=${RUNTIME:?}; key=${SETUP_KEY:?}; revision=${MODEL_REVISION:?}
maxtext=$repo/third_party/maxtext
tunix=$repo/third_party/tunix
ready=$runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu
mkdir -p "$runtime"
uv=$HOME/.local/bin/uv
if ! test -x "$uv"; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh; fi
"$uv" python find 3.12.14 >/dev/null 2>&1 || "$uv" python install 3.12.14
venv=$runtime/venv
test -x "$venv/bin/python" || "$uv" venv --python 3.12.14 "$venv"
py=$venv/bin/python
echo SETUP_PHASE=maxtext
"$uv" pip install --python "$py" -e "$maxtext[tpu-post-train]" --resolution=lowest
echo SETUP_PHASE=tunix
"$uv" pip install --python "$py" -e "$tunix" --no-deps
echo SETUP_PHASE=extras
# antlr 4.9.3 for MaxText's omegaconf (see openr1-sftrl runtime/host_setup.sh); transformers 5.15.1 as in the parity runtime
"$uv" pip install --python "$py" 'wandb==0.28.0' 'math-verify[antlr4_9_3]==0.9.0' 'antlr4-python3-runtime==4.9.3' pyarrow \
  'transformers==5.15.1'
echo SETUP_PHASE=tokenizer
tok=$runtime/tokenizer-$revision
# tokenizer files only: config.json would make transformers ask for the model's remote code
"$py" -c "from huggingface_hub import snapshot_download as s; s('allenai/olmicro-2.7b-base', revision='$revision', local_dir='$tok', allow_patterns=['tokenizer.json', 'tokenizer_config.json'], token=False)"
echo SETUP_PHASE=verify
JAX_PLATFORMS=cpu "$py" - "$ready" "$tunix" "$maxtext" "$repo" "$tok" <<'PY'
import importlib.metadata as m, json, pathlib, sys
ready, tunix_root, maxtext_root, repo, tok_dir = sys.argv[1:6]
import tunix
from omegaconf import OmegaConf
assert OmegaConf.to_container(OmegaConf.create({'a': 1, 'b': '${a}'}), resolve=True)['b'] == 1
from maxtext.trainers.post_train.sft import train_sft  # noqa: F401
from maxtext.models import olmicro
assert pathlib.Path(olmicro.__file__).resolve().is_relative_to(pathlib.Path(maxtext_root).resolve()), olmicro.__file__
from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS
assert 'olmicro-2.7b' in HF_MODEL_CONFIGS, 'MaxText fork without the olmicro-2.7b preset'
assert pathlib.Path(tunix.__file__).resolve().is_relative_to(pathlib.Path(tunix_root).resolve()), tunix.__file__
assert m.version('jax') == '0.11.0' and m.version('flax') == '0.12.8', (m.version('jax'), m.version('flax'))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(tok_dir)
assert tok.bos_token_id is None and tok.eos_token_id == 100257 and tok.pad_token_id == 100277, (
    tok.bos_token_id, tok.eos_token_id, tok.pad_token_id)
template = pathlib.Path(repo, 'data/prompts/chat_template.jinja').read_text()
msgs = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': 'r</think>\n<answer>\n\\boxed{5}\n</answer>'}]
text = tok.apply_chat_template(msgs, chat_template=template, tokenize=False)
assert text.startswith('S\n\nUser: Q\n\nAssistant: <think>\n') and text.endswith('</answer><|endoftext|>'), repr(text)
def version(name):
  try:
    return m.version(name)
  except m.PackageNotFoundError:
    return None
versions = {n: version(n) for n in ['jax', 'jaxlib', 'libtpu', 'flax', 'optax', 'orbax-checkpoint', 'google-tunix', 'transformers',
                                    'datasets', 'wandb', 'math-verify', 'pyarrow', 'antlr4-python3-runtime', 'omegaconf']}
pathlib.Path(ready).write_text(json.dumps(versions, indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
