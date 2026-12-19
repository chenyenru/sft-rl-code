# Sourced by the Neuronic scripts in this bundle (setup_env.sh, stage0.slurm). Paths and pins in one place.
# The project directory defaults to the lab's project space. To use another one, export NEURONIC_PROJ before running.
# shellcheck shell=bash

: "${NEURONIC_PROJ:=/n/fs/vision-mix/$USER}"
export NEURONIC_PROJ
export RLGPU_ROOT="$NEURONIC_PROJ/olmicro-rlzero-gpu"
export RLGPU_ENV="$RLGPU_ROOT/env"                                   # Python 3.12 venv made by uv
export RLGPU_MODEL="$RLGPU_ROOT/models/olmicro-1.4b-base-fa0993b5"   # local snapshot at MODEL_REV
export RLGPU_TOKENIZER="$RLGPU_ROOT/models/tokenizer-shared-format"  # its tokenizer + data/prompts/chat_template.jinja
export RLGPU_OUT="$RLGPU_ROOT/stage0"                                # one folder per stage-0 job

# Pins (DESIGN.md "Software"). The plugins come from allenai/olmicro at OLMICRO_REF, both at the same ref.
export MODEL_REPO="allenai/olmicro-1.4b-base"
export MODEL_REV="fa0993b51e6b1d0152332f4988edb7ddf9c66aeb"
export OLMICRO_REF="7bb974d2687be22a6d3b8f43d82e1c66dab600b9"
export UV_VERSION="0.13.14"   # github.com/astral-sh/uv release; sha256 of uv-x86_64-unknown-linux-gnu.tar.gz below
export UV_SHA256="7102a7a85acbd33cd847451ead0b1e955ce28029e17ddb6bcc2bbc35f8fa2595"

# Caches on the node's local scratch (purged, not backed up; per node, so each node fills its own).
export RLGPU_SCRATCH="/scratch/$USER/olmicro-rlzero-gpu"
export HF_HOME="$RLGPU_SCRATCH/hf"
export PIP_CACHE_DIR="$RLGPU_SCRATCH/pip"
export TRITON_CACHE_DIR="$RLGPU_SCRATCH/triton"
export VLLM_CACHE_ROOT="$RLGPU_SCRATCH/vllm"
export XDG_CACHE_HOME="$RLGPU_SCRATCH/xdg"
export UV_CACHE_DIR="$RLGPU_SCRATCH/uv"
export UV_PYTHON_INSTALL_DIR="$RLGPU_ROOT/python"   # the venv's interpreter lives here: shared storage, every node
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # AI2's vllm_generate.py: FlashInfer's sampler needs nvcc at startup
export PYTHONUNBUFFERED=1
