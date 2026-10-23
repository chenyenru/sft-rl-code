#!/usr/bin/env bash
# Build the pinned eval runtime on one TPU host (idempotent; keyed by SETUP_KEY).
# The SFT host recipe (runtime/host_setup.sh: this repo's MaxText and tunix forks, lowest-resolved tpu-post-train
# pins, wandb 0.28.0) plus JetStream at the commit every earlier Gemma 4 OfflineEngine eval used. No model, data
# or credential is downloaded here: the tokenizer and rendered prompts come in the staged bundle, weights from the
# regional bucket at run time.
set -Eeuo pipefail
umask 022
repo=${REPO:?}
runtime=${RUNTIME:?}
key=${SETUP_KEY:?}
manifest_name=${EVAL_MANIFEST:?}   # the in-force manifest (its MaxText file pins are checked below)
maxtext=$repo/third_party/maxtext
tunix=$repo/third_party/tunix
experiment=$repo/experiments/gemma4-26b-a4b/rlzero-behavior-sampling
ready=$runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu
mkdir -p "$runtime"
uv=${UV:-/home/rebecca/.local/bin/uv}
if ! test -x "$uv"; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
fi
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
echo SETUP_PHASE=jetstream
"$uv" pip install --python "$py" --no-deps \
  'google-jetstream @ https://github.com/AI-Hypercomputer/JetStream/archive/29329e8e73820993f77cfc8efe34eb2a73f5de98.zip'
# JetStream's token_utils imports seqio -> tensorflow_text. The lowest-resolved tensorflow-text 2.21.0 wheel references
# icudt77_dat but defines icudt77l_dat, so the import fails; 2.20.0/2.20.1 is the pair every earlier Gemma 4
# OfflineEngine eval ran with (checked on CPU 2026-10-20: JetStream loads, the eval configs build).
"$uv" pip install --python "$py" 'tensorflow==2.20.0' 'tensorflow-text==2.20.1'

echo SETUP_PHASE=verify
JAX_PLATFORMS=cpu "$py" - "$ready" "$tunix" "$maxtext" "$experiment" "$manifest_name" <<'PY'
import hashlib, importlib.metadata as m, json, pathlib, sys
ready, tunix_root, maxtext_root, experiment, manifest_name = sys.argv[1:6]
import tunix
from maxtext.inference.offline_engine import OfflineEngine, InputData  # noqa: F401  (JetStream real, not stubbed)
from maxtext.common.gcloud_stub import jetstream
from maxtext.models import gemma4
assert not getattr(jetstream()[1], '_IS_STUB', True), 'JetStream resolved to stubs'
assert pathlib.Path(gemma4.__file__).resolve().is_relative_to(pathlib.Path(maxtext_root).resolve()), gemma4.__file__
assert pathlib.Path(tunix.__file__).resolve().is_relative_to(pathlib.Path(tunix_root).resolve()), tunix.__file__
assert m.version('jax') == '0.11.0' and m.version('flax') == '0.12.8', (m.version('jax'), m.version('flax'))
manifest = json.loads((pathlib.Path(experiment) / 'eval' / manifest_name).read_text())
tok_dir = pathlib.Path(experiment) / 'assets/tokenizer'
assert hashlib.sha256((tok_dir / 'tokenizer.json').read_bytes()).hexdigest() == manifest['prompt']['tokenizer_json_sha256']
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(tok_dir, add_bos_token=False, add_eos_token=False, legacy=False, extra_special_tokens={})
ids = [tok.convert_tokens_to_ids(t) for t in ('<bos>', '<eos>', '<turn|>', '<|turn>')]
assert ids[:3] == [2, 1, 106], ids
src = pathlib.Path(maxtext_root) / 'src/maxtext'
for rel, want in manifest['evaluator']['maxtext_file_sha256'].items():
  assert hashlib.sha256((src / rel).read_bytes()).hexdigest() == want, rel
def version(name):
  try:
    return m.version(name)
  except m.PackageNotFoundError:
    return None
versions = {n: version(n) for n in ['jax', 'jaxlib', 'libtpu', 'flax', 'optax', 'orbax-checkpoint', 'google-tunix', 'google-jetstream',
                                    'transformers', 'tokenizers', 'numpy', 'tensorflow', 'tensorflow-text', 'wandb']}
assert (versions['tensorflow'], versions['tensorflow-text']) == ('2.20.0', '2.20.1'), versions
pathlib.Path(ready).write_text(json.dumps(versions, indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
