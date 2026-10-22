#!/usr/bin/env bash
# Build the pinned SFT runtime on one TPU host (idempotent; keyed by SETUP_KEY).
# The install recipe of the Qwen3.5 GSM8K CoT SFT hosts (MaxText and tunix forks from this repo, same lowest-resolved
# tpu-post-train pins), without vLLM/tpu-inference (SFT does not sample) and without any download of model or data:
# the Gemma tokenizer comes in the staged bundle, the training data (sha256-checked) and base weights from the regional bucket.
set -Eeuo pipefail
umask 022
repo=${REPO:?}
runtime=${RUNTIME:?}
key=${SETUP_KEY:?}
maxtext=$repo/third_party/maxtext
tunix=$repo/third_party/tunix
experiment=$repo/experiments/gemma4-26b-a4b/openr1-math-sft
ready=$runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu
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
"$uv" pip install --python "$py" 'wandb==0.28.0'

echo SETUP_PHASE=verify
JAX_PLATFORMS=cpu "$py" - "$ready" "$tunix" "$maxtext" "$experiment" "${SFT_DATA:?}" <<'PY'
import hashlib, importlib.metadata as m, json, pathlib, sys
ready, tunix_root, maxtext_root, experiment, data = sys.argv[1:6]
recipe = json.loads((pathlib.Path(experiment) / 'recipe.json').read_text())
import tunix
from maxtext.trainers.post_train.sft import train_sft  # the trainer imports cleanly without vLLM
from maxtext.models import gemma4
assert pathlib.Path(gemma4.__file__).resolve().is_relative_to(pathlib.Path(maxtext_root).resolve()), gemma4.__file__
assert pathlib.Path(tunix.__file__).resolve().is_relative_to(pathlib.Path(tunix_root).resolve()), tunix.__file__
assert m.version('jax') == '0.11.0' and m.version('flax') == '0.12.8', (m.version('jax'), m.version('flax'))
h = hashlib.sha256()
with open(data, 'rb') as f:
  for chunk in iter(lambda: f.read(1 << 22), b''):
    h.update(chunk)
assert h.hexdigest() == recipe['train_jsonl_sha256'], 'training data hash'
tok_dir = pathlib.Path(experiment) / 'assets/tokenizer'
assert hashlib.sha256((tok_dir / 'tokenizer.json').read_bytes()).hexdigest() == recipe['tokenizer_json_sha256']
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(tok_dir, add_bos_token=False, add_eos_token=False, legacy=False, extra_special_tokens={})
assert [tok.convert_tokens_to_ids(t) for t in ('<bos>', '<eos>', '<turn|>')] == [2, 1, 106], [tok.convert_tokens_to_ids(t) for t in ('<bos>', '<eos>', '<turn|>')]
def version(name):
  try:
    return m.version(name)
  except m.PackageNotFoundError:
    return None
versions = {n: version(n) for n in ['jax', 'jaxlib', 'libtpu', 'flax', 'optax', 'orbax-checkpoint', 'google-tunix', 'transformers',
                                    'datasets', 'wandb']}
pathlib.Path(ready).write_text(json.dumps(versions, indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
