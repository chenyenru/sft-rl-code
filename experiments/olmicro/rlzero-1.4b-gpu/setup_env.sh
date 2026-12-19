#!/bin/bash
# Stage 0, part 1: build the Python environment and fetch the pinned model on Neuronic (DESIGN.md "Stages").
#
# Run it on a compute node, not the login node (the cluster guide: installs that compile or download a lot belong on
# a compute node). From this bundle's folder:
#   salloc --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=02:00:00
#   bash setup_env.sh
# It logs itself to setup_env.log. It is safe to rerun: an existing environment is reused, and pip and the model
# download skip what is already there. Last line on success: SETUP_DONE <env> <model dir>; any failure stops it.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec > >(tee -a "$here/setup_env.log") 2>&1
trap 'echo "SETUP_FAILED at line $LINENO (exit $?)"' ERR
# shellcheck source=env.sh
source "$here/env.sh"

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "SETUP_FAILED run this inside salloc on a compute node, not on the login node"; exit 2; }
[[ -d "$NEURONIC_PROJ" ]] || { echo "SETUP_FAILED $NEURONIC_PROJ does not exist (ask Taiming for a project dir, or export NEURONIC_PROJ)"; exit 2; }
mkdir -p "$RLGPU_ROOT/models" "$RLGPU_OUT" "$HF_HOME" "$PIP_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME"

echo "== GPU and driver"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
df -h "$NEURONIC_PROJ" | tail -1

echo "== uv $UV_VERSION -> $RLGPU_ROOT/bin (pinned, sha256-checked)"
# Not conda: in a non-interactive shell, Neuronic's anaconda module doesn't put `conda` on PATH (first run,
# 2026-12-11: "conda: command not found"). uv is one static binary and installs its own Python 3.12.
uv="$RLGPU_ROOT/bin/uv"
if [[ ! -x "$uv" ]] || [[ "$("$uv" --version | cut -d' ' -f2)" != "$UV_VERSION" ]]; then
  mkdir -p "$RLGPU_ROOT/bin"
  tgz="$RLGPU_SCRATCH/uv-$UV_VERSION.tar.gz"
  curl -fsSL -o "$tgz" "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
  echo "$UV_SHA256  $tgz" | sha256sum -c -
  tar -xzf "$tgz" -C "$RLGPU_ROOT/bin" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
fi
"$uv" --version

echo "== Python 3.12 venv at $RLGPU_ENV"
py="$RLGPU_ENV/bin/python"
# Reuse an existing venv only when pip works in it and its base interpreter is uv's managed Python on shared storage
# (a node-local system Python would break stage 0 on another node; an interrupted seed leaves python without pip).
venv_ok() {   # one isolated probe (-I: no PYTHONPATH or user site); its exit status is the answer
  [[ -x "$py" ]] && env -u PYTHONPATH "$py" -I - "$UV_PYTHON_INSTALL_DIR" > /dev/null 2>&1 <<'EOF'
import importlib.util, os, sys
base, managed = os.path.realpath(sys.base_prefix), os.path.realpath(sys.argv[1])
sys.exit(0 if importlib.util.find_spec('pip') and base.startswith(managed + os.sep) else 1)
EOF
}
if ! venv_ok; then
  # --managed-python: never a system or module Python; --seed: pip in the venv; --clear: replaces a partial one
  "$uv" venv --clear --managed-python --python 3.12 --seed "$RLGPU_ENV"
  venv_ok || { echo "SETUP_FAILED the new venv at $RLGPU_ENV has no pip or isn't on uv's managed Python"; exit 1; }
fi
"$py" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
"$py" -m pip install --upgrade pip

echo "== packages (versions pinned in constraints.txt)"
# verl[verl-core] brings the trainer's runtime deps (TransferQueue, ray, tensordict, ...). verl's `vllm` extra isn't
# used because it also pulls Megatron, TransformerEngine, DeepEP, apex and flash-attn, which this FSDP run doesn't
# need (use_remove_padding=false); its vLLM, torch and transformers versions are pinned in constraints.txt instead.
"$py" -m pip install -c "$here/constraints.txt" \
  "verl[verl-core]" vllm torch torchvision torchaudio transformers flash-linear-attention "math-verify[antlr4_9_3]" \
  pyarrow pandas jinja2 tokenizers huggingface_hub hydra-core

echo "== OLMicro plugins from allenai/olmicro@$OLMICRO_REF (no deps: their declared vLLM <0.26 / transformers <5.16"
echo "   would move the pins above; stage 0 checks they work on these versions)"
"$py" -m pip install --no-deps --force-reinstall \
  "olmicro-transformers-plugin @ git+https://github.com/allenai/olmicro.git@${OLMICRO_REF}#subdirectory=plugins/transformers_plugin" \
  "olmicro-vllm-plugin @ git+https://github.com/allenai/olmicro.git@${OLMICRO_REF}#subdirectory=plugins/vllm_plugin"

echo "== pip check (the two OLMicro plugins' declared ranges are expected to be the only complaints)"
if ! "$py" -m pip check > "$RLGPU_ROOT/pip-check.txt" 2>&1; then
  cat "$RLGPU_ROOT/pip-check.txt"
  expected='^(olmicro-transformers-plugin [^ ]+ has requirement transformers[<>=!,.0-9 ]*, but you have transformers '
  expected+='|olmicro-vllm-plugin [^ ]+ has requirement vllm[<>=!,.0-9 ]*(; [^,]+)?, but you have vllm )'
  unexpected=$(grep -c -v -E "$expected" "$RLGPU_ROOT/pip-check.txt" || true)   # no pipe: no SIGPIPE under pipefail
  if (( unexpected > 0 )); then
    echo "SETUP_FAILED pip check found conflicts beyond the OLMicro plugins' declared ranges"
    exit 1
  fi
fi

echo "== CUDA from torch"
"$py" - <<'EOF'
import torch
assert torch.cuda.is_available(), 'torch sees no GPU: the driver may be too old for this torch build (see nvidia-smi above)'
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
EOF

echo "== model $MODEL_REPO @ $MODEL_REV -> $RLGPU_MODEL"
"$py" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$MODEL_REPO", revision="$MODEL_REV", local_dir="$RLGPU_MODEL")
EOF
"$py" - <<EOF
import json, pathlib
c = json.loads(pathlib.Path("$RLGPU_MODEL/config.json").read_text())
assert c.get('model_type') == 'olmicro' and c.get('architectures') == ['OlmicroForCausalLM'], c
print('config ok:', c['model_type'], c.get('hidden_size'), c.get('num_hidden_layers'))
EOF

echo "== tokenizer with the shared chat template -> $RLGPU_TOKENIZER"
"$py" - <<EOF
import pathlib, shutil
from transformers import AutoTokenizer
out = pathlib.Path("$RLGPU_TOKENIZER")
shutil.rmtree(out, ignore_errors=True)
tok = AutoTokenizer.from_pretrained("$RLGPU_MODEL")
tok.chat_template = pathlib.Path("$here/prompts/chat_template.jinja").read_text()
tok.save_pretrained(out)
back = AutoTokenizer.from_pretrained(out)
assert back.chat_template == tok.chat_template, 'chat template did not round-trip'
print('tokenizer ok:', type(back).__name__, sorted(p.name for p in out.iterdir()))
EOF

echo "SETUP_DONE $RLGPU_ENV $RLGPU_MODEL"
