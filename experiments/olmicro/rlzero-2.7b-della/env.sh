# Sourced by the scripts in this bundle (setup_env.sh, stage0.slurm, stage0-neuronic.slurm): paths and pins in one
# place, for both clusters (DESIGN.md "Where it runs", "Stage 0 on Neuronic too").
#   della     /scratch/gpfs/ZHUANGL/$USER/olmicro-rlzero-2.7b on GPFS, caches next to it; compute nodes offline.
#   neuronic  /n/fs/vision-mix/$USER/olmicro-rlzero-2.7b (the lab's project space); caches on the node's /scratch;
#             compute nodes online. A separate folder from the 1.4B port's olmicro-rlzero-gpu, which stays untouched.
# The cluster is detected from the filesystem (exactly one of the two mounts must exist), or set with RLGPU_CLUSTER.
# The root always follows the cluster; to use another folder, export RLGPU_ROOT_OVERRIDE. Sourcing returns 1, with a
# message, when the cluster is unknown, so callers stop instead of running with empty paths.
# shellcheck shell=bash

if [[ -z "${RLGPU_CLUSTER:-}" ]]; then
  _della=0; _neuronic=0
  [[ -d /scratch/gpfs/ZHUANGL ]] && _della=1
  [[ -d /n/fs/vision-mix ]] && _neuronic=1
  if (( _della && !_neuronic )); then RLGPU_CLUSTER=della
  elif (( _neuronic && !_della )); then RLGPU_CLUSTER=neuronic
  fi
  unset _della _neuronic
fi
case "${RLGPU_CLUSTER:-}" in
  della)    RLGPU_ROOT="${RLGPU_ROOT_OVERRIDE:-/scratch/gpfs/ZHUANGL/$USER/olmicro-rlzero-2.7b}"
            RLGPU_CACHE="$RLGPU_ROOT/cache" ;;                    # shared GPFS: kernels compiled once serve later jobs
  neuronic) RLGPU_ROOT="${RLGPU_ROOT_OVERRIDE:-/n/fs/vision-mix/$USER/olmicro-rlzero-2.7b}"
            RLGPU_CACHE="/scratch/$USER/olmicro-rlzero-2.7b" ;;   # per node, purged (as the 1.4B port)
  *) echo "env.sh: unknown cluster '${RLGPU_CLUSTER:-}' (detected from /scratch/gpfs/ZHUANGL or /n/fs/vision-mix," \
          "exactly one of which must exist); export RLGPU_CLUSTER=della or neuronic" >&2
     return 1 ;;
esac
export RLGPU_CLUSTER RLGPU_ROOT RLGPU_CACHE
export RLGPU_ENV="$RLGPU_ROOT/env"                                   # Python 3.12 venv made by uv
export RLGPU_MODEL="$RLGPU_ROOT/models/olmicro-2.7b-base-7a7826f1"   # local snapshot at MODEL_REV
export RLGPU_TOKENIZER="$RLGPU_ROOT/models/tokenizer-shared-format"  # its tokenizer + data/prompts/chat_template.jinja
export RLGPU_OUT="$RLGPU_ROOT/stage0"                                # one folder per stage-0 job

# Pins (DESIGN.md "Model, data and recipe", "Software"). The plugins come from allenai/olmicro at OLMICRO_REF.
export MODEL_REPO="allenai/olmicro-2.7b-base"
export MODEL_REV="7a7826f1f95306b8e8f11da69a4ae6905dceab89"          # the TPU 2.7B runs' revision (supervise_sft.py REVISION)
export OLMICRO_REF="7bb974d2687be22a6d3b8f43d82e1c66dab600b9"
export UV_VERSION="0.13.14"   # github.com/astral-sh/uv release; sha256 of uv-x86_64-unknown-linux-gnu.tar.gz below
export UV_SHA256="7102a7a85acbd33cd847451ead0b1e955ce28029e17ddb6bcc2bbc35f8fa2595"

export HF_HOME="$RLGPU_CACHE/hf"
export PIP_CACHE_DIR="$RLGPU_CACHE/pip"
export UV_CACHE_DIR="$RLGPU_CACHE/uv"
export TRITON_CACHE_DIR="$RLGPU_CACHE/triton"
export VLLM_CACHE_ROOT="$RLGPU_CACHE/vllm"
export TORCHINDUCTOR_CACHE_DIR="$RLGPU_CACHE/inductor"
export XDG_CACHE_HOME="$RLGPU_CACHE/xdg"
export UV_PYTHON_INSTALL_DIR="$RLGPU_ROOT/python"   # the venv's interpreter: shared storage, the same file on every node
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # AI2's vllm_generate.py: FlashInfer's sampler needs nvcc at startup
export RLGPU_REWARD_TIMEOUT=15         # seconds per graded item (the TPU reward's per-item coefficient)
export PYTHONUNBUFFERED=1
