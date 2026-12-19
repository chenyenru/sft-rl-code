#!/bin/bash -l
# Stage 0, part 2: the checks in stage0_check.py on one Della A100 80 GB, offline (DESIGN.md "Stages", stage 0).
# Run setup_env.sh on della-vis1 first. Submit from this bundle's folder (the job finds its files through
# SLURM_SUBMIT_DIR), on a Della login node:
#   sbatch stage0.slurm
#   (if the zhuangl-gpu account is refused or its queue is long: sbatch --account=zhuangl stage0.slurm)
# Results: stage0-<jobid>.out (one "STAGE0 <check> PASS|FAIL" line per check, then STAGE0_SUMMARY) and the JSON files,
# the tiny verl run's log and its metrics in $RLGPU_OUT/<jobid>/.
# 12 CPUs: Della's published share per A100. No --partition: Della refuses one and routes GPU jobs by --gres and
# --constraint (sbatch 2026-12-11: "You specified a partition of gpu.  This is not allowed").
#SBATCH --job-name=olmicro27b-stage0
#SBATCH --account=zhuangl-gpu
#SBATCH --constraint=gpu80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=stage0-%j.out
set -uo pipefail

here="${SLURM_SUBMIT_DIR:?submit with sbatch from the bundle folder}"
[[ -f "$here/env.sh" && -f "$here/stage0_check.py" ]] || { echo "STAGE0_SUMMARY FAIL not submitted from the bundle folder: $here"; exit 2; }
export RLGPU_CLUSTER=della RLGPU_TINY_GPUS=1
# shellcheck source=env.sh
source "$here/env.sh" || { echo "STAGE0_SUMMARY FAIL env.sh could not set the paths (see above)"; exit 2; }
py="$RLGPU_ENV/bin/python"
[[ -x "$py" ]] || { echo "STAGE0_SUMMARY FAIL no environment at $RLGPU_ENV (run setup_env.sh on della-vis1 first)"; exit 2; }
[[ -f "$RLGPU_MODEL/config.json" && -d "$RLGPU_TOKENIZER" ]] || { echo "STAGE0_SUMMARY FAIL no model or tokenizer under $RLGPU_ROOT/models (run setup_env.sh first)"; exit 2; }
export OLMICRO_PROMPTS_DIR="$here/prompts"
# Compute nodes are offline: everything is local after setup_env.sh. A library that still tries the network fails here.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export PATH="$RLGPU_ENV/bin:$PATH"   # Ray workers and vLLM subprocesses use this environment's python
unset RAY_ADDRESS                    # verl starts its own Ray on this node; never attach to an inherited cluster
out="$RLGPU_OUT/$SLURM_JOB_ID"
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$out" && cd "$here" \
  || { echo "STAGE0_SUMMARY FAIL could not create $out or the caches under $RLGPU_CACHE"; exit 2; }

echo "job $SLURM_JOB_ID on $(hostname), account ${SLURM_JOB_ACCOUNT:-?}, out $out"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /dev/shm "$RLGPU_ROOT" | tail -2
# Fail fast and say why when the driver is too old for this torch build (DESIGN.md "Risks" 1).
"$py" -c "import torch; assert torch.cuda.is_available(), 'torch (CUDA ' + str(torch.version.cuda) + ') cannot use the GPU: the NVIDIA driver above may be too old'; \
torch.ones(1, device='cuda').add_(1); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'ok')" \
  || { echo "STAGE0_SUMMARY FAIL torch cannot use the GPU (driver vs CUDA build; see above)"; exit 1; }

failed=()
run() {
  echo "== $1 ($(date -u +%H:%M:%SZ))"
  "$py" stage0_check.py "$1" --out "$out" || failed+=("$1")
}
has_failed() { [[ " ${failed[*]} " == *" $1 "* ]]; }

run env
run template
run reward
run vllm
if has_failed vllm; then
  failed+=("hf(skipped)" "compare(skipped)")
else
  run hf
  if has_failed hf; then failed+=("compare(skipped)"); else run compare; fi
fi
run tiny

if (( ${#failed[@]} )); then
  echo "STAGE0_SUMMARY FAIL ${failed[*]} (details in $out)"
  exit 1
fi
echo "STAGE0_SUMMARY PASS (details in $out)"
