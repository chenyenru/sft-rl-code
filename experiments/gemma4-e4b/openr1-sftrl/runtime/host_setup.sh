#!/usr/bin/env bash
# Build the pinned SFT runtime on one TPU host (idempotent; keyed by SETUP_KEY = the cloned commit).
# The install recipe of the Gemma 4 26B OpenR1-Math SFT hosts (branch openr1-math-full-sft, runtime/host_setup.sh):
# MaxText and tunix forks from this repo's submodules, lowest-resolved tpu-post-train pins, no vLLM. Adds what the data
# build and the grader need on worker 0 (math-verify, pyarrow). Code comes from the clone at $REPO (the launcher clones
# it over a forwarded ssh-agent); nothing is downloaded from the controller.
set -Eeuo pipefail
umask 022
repo=${REPO:?}
runtime=${RUNTIME:?}
key=${SETUP_KEY:?}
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
# antlr 4.9.3: MaxText's config loader (omegaconf 2.3) needs the 4.9 runtime; math-verify's antlr4_13_2 extra replaced it
# and broke `import maxtext...` (OmegaConfGrammarLexer ATN deserialize error, 2026-11-12 first attempt).
"$uv" pip install --python "$py" 'wandb==0.28.0' 'math-verify[antlr4_9_3]==0.9.0' 'antlr4-python3-runtime==4.9.3' pyarrow

echo SETUP_PHASE=tokenizer
tok=$runtime/tokenizer-${MODEL_REVISION:?}
"$py" -c "from huggingface_hub import snapshot_download as s; s('google/gemma-4-E4B', revision='$MODEL_REVISION', local_dir='$tok', allow_patterns=['tokenizer*', 'special_tokens_map.json', 'config.json', 'generation_config.json'], token=False)"
echo SETUP_PHASE=verify
JAX_PLATFORMS=cpu "$py" - "$ready" "$tunix" "$maxtext" "$repo" "$tok" <<'PY'
import importlib.metadata as m, json, pathlib, sys
ready, tunix_root, maxtext_root, repo, tok_dir = sys.argv[1:6]
import tunix
from omegaconf import OmegaConf
assert OmegaConf.to_container(OmegaConf.create({'a': 1, 'b': '${a}'}), resolve=True)['b'] == 1  # antlr runtime matches omegaconf
from maxtext.trainers.post_train.sft import train_sft  # noqa: F401  the trainer imports cleanly without vLLM
from maxtext.models import gemma4
assert pathlib.Path(gemma4.__file__).resolve().is_relative_to(pathlib.Path(maxtext_root).resolve()), gemma4.__file__
assert pathlib.Path(tunix.__file__).resolve().is_relative_to(pathlib.Path(tunix_root).resolve()), tunix.__file__
assert m.version('jax') == '0.11.0' and m.version('flax') == '0.12.8', (m.version('jax'), m.version('flax'))
sys.path.insert(0, f'{repo}/data/prompts')
import shared_format, math_verify  # noqa: F401
assert shared_format.grade_math('r</think>\n<answer>\n\\boxed{5}\n</answer><eos>', ['5'])['reward'] == 1.0
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(tok_dir)
assert [tok.convert_tokens_to_ids(t) for t in ('<bos>', '<eos>')] == [2, 1]
assert shared_format.prompt_ids('What is 2+3?', tok)[0] == 2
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
