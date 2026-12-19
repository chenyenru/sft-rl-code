#!/bin/bash -l
# Geo3K v3 GRPO (Qwen3-VL-8B-Instruct) in verl v0.9.1 on one Della node: 4x A100 80GB.
# Wraps the geo3k-v3-verl package's run.sh. Same recipe as its README; only GPU count,
# memory and checkpoint frequency differ (optimizer offload, save every 16, Ray CPU count).
#
# ONE-TIME SETUP, on della-vis1 (it has internet; compute nodes do not):
#   ROOT=/scratch/gpfs/ZHUANGL/$USER/geo3k-verl; mkdir -p $ROOT && cd $ROOT
#   curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env   # if no uv
#   git clone https://github.com/volcengine/verl.git && cd verl && git checkout v0.9.1
#   UV_CACHE_DIR=$ROOT/cache/uv uv sync --python 3.12 --frozen --all-packages --extra vllm --extra fsdp
#   source .venv/bin/activate && cd $ROOT
#   tar -xzf geo3k-v3-verl.tar.gz && cd geo3k-v3-verl     # copy the tarball to $ROOT first
#   HF_HOME=$ROOT/hf python prepare_data.py --out data --model-dir model
#   python check_config.py $ROOT/verl                      # must end with CONFIG OK
#   PYTHONPATH=$ROOT/verl python check_prompts.py --model-dir model --data-dir data
#                                                          # must end with PROMPTS OK: 2133 ...
#   cp /path/to/geo3k_v3_della.slurm $ROOT/
# The verl lock uses CUDA 13 wheels, which need an NVIDIA driver of version 580 or newer;
# the job prints the driver and stops early if PyTorch cannot use the GPUs.
#
# RUN, from a Della login node, in $ROOT:
#   TRIAL=1 sbatch --time=03:00:00 geo3k_v3_della.slurm   # 2 updates + one checkpoint, no eval
#   sbatch --array=1-8%1 geo3k_v3_della.slurm             # full run, 24 h chunks, one at a time
# Each array task resumes from the latest checkpoint; when step 384 and its held-out eval are
# both saved, the remaining tasks exit within a minute. A 24 h cut redoes up to 15 updates,
# and each resume first re-runs the held-out eval at the step it loads (about 10-20 minutes).
# If the array runs out before step 384, submit it again. After a trial, delete its
# out-trial-<jobid> folder (about 105 GB). Checkpoints are about 105 GB each; verl keeps two
# per process, but a restart can leave older global_step_* folders behind: delete all but
# the newest two by hand if scratch fills up.
# W&B logs offline; sync later from della-vis1:
#   $ROOT/verl/.venv/bin/wandb sync $ROOT/wandb/wandb/offline-run-*
#
#SBATCH --job-name=geo3k-v3-verl
#SBATCH --account=zhuangl-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

set -Eeuo pipefail

ROOT=${ROOT:-/scratch/gpfs/ZHUANGL/${USER:?}/geo3k-verl}
VERL_DIR=$ROOT/verl
PKG_DIR=$ROOT/geo3k-v3-verl
TRIAL=${TRIAL:-0}
TOTAL_STEPS=384
TEST_PROBLEMS=601
NGPUS=4
ROLLOUT_TP=1
ROLLOUT_GPU_MEMORY=0.5

# Compute nodes are offline: everything must already be downloaded (setup above).
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline WANDB_DIR=$ROOT/wandb VLLM_NO_USAGE_STATS=1
# Keep compile caches off the small /home.
export XDG_CACHE_HOME=$ROOT/cache TRITON_CACHE_DIR=$ROOT/cache/triton \
  VLLM_CACHE_ROOT=$ROOT/cache/vllm TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
# verl starts its own Ray instance on this node; never attach to an inherited cluster.
unset RAY_ADDRESS
mkdir -p "$WANDB_DIR" "$XDG_CACHE_HOME"

for path in "$VERL_DIR/.venv/bin/activate" "$PKG_DIR/run.sh" "$PKG_DIR/model" \
            "$PKG_DIR/data/train.parquet" "$PKG_DIR/data/test.parquet"; do
  [[ -e $path ]] || { echo "missing $path: do the one-time setup first" >&2; exit 1; }
done
# shellcheck disable=SC1091
source "$VERL_DIR/.venv/bin/activate"
cd "$PKG_DIR"

# GPU count, memory and checkpointing for 4x A100 80GB, as Hydra overrides so the config
# check below composes exactly what the job runs. None of them changes what is trained.
OVERRIDES=(
  trainer.n_gpus_per_node=$NGPUS
  actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP
  actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  trainer.save_freq=16
  ray_kwargs.ray_init.num_cpus="${SLURM_CPUS_PER_TASK:-32}"
)

# Number of lines in a validation dump (one per test problem), 0 if it is missing.
val_lines() { [[ -f $1 ]] && wc -l < "$1" || echo 0; }
# The step in verl's tracker file, with surrounding whitespace removed and nothing else.
read_step() {
  local s; s=$(< "$1")
  s=${s#"${s%%[![:space:]]*}"}; s=${s%"${s##*[![:space:]]}"}
  printf '%s' "$s"
}

if [[ $TRIAL == 1 ]]; then
  # A fresh folder per trial: nothing is resumed from, or written into, a real run.
  OUT_DIR=$ROOT/out-trial-${SLURM_JOB_ID:-$$}
  [[ ! -e $OUT_DIR ]] || { echo "$OUT_DIR already exists" >&2; exit 1; }
  NAME=geo3k-v3-verl-della-trial
  RUN_OVERRIDES=(trainer.total_training_steps=2 trainer.val_before_train=False
                 trainer.test_freq=-1 trainer.save_freq=2 trainer.resume_mode=disable)
else
  OUT_DIR=$ROOT/out
  NAME=geo3k-v3-verl-della-4xa100
  RUN_OVERRIDES=()
  CKPT_DIR=$OUT_DIR/checkpoints
  TRACKER=$CKPT_DIR/latest_checkpointed_iteration.txt
  if [[ -f $TRACKER ]]; then
    step=$(read_step "$TRACKER")
    # A canonical decimal (no leading zero, no inner spaces), as verl's int() parse needs.
    if [[ ! $step =~ ^[1-9][0-9]*$ ]] || (( 10#$step > TOTAL_STEPS )) \
       || [[ ! -f $CKPT_DIR/global_step_$step/data.pt || ! -d $CKPT_DIR/global_step_$step/actor ]]; then
      echo "checkpoint tracker $TRACKER says '$step', but no complete global_step_$step folder" >&2
      echo "exists. Write the newest complete step (it has actor/ and data.pt) into it and resubmit." >&2
      exit 1
    fi
    if (( step == TOTAL_STEPS )); then
      final_val=$OUT_DIR/validation/$TOTAL_STEPS.jsonl
      if (( $(val_lines "$final_val") == TEST_PROBLEMS )); then
        echo "step $TOTAL_STEPS and its held-out eval are saved in $OUT_DIR; nothing to do"
        exit 0
      fi
      echo "step $TOTAL_STEPS is saved but its held-out eval is incomplete: running the eval only"
      RUN_OVERRIDES=(trainer.val_only=True)
    else
      echo "resuming after step $step"
    fi
  elif compgen -G "$CKPT_DIR/global_step_*" > /dev/null; then
    echo "$CKPT_DIR has checkpoint folders but no latest_checkpointed_iteration.txt, so verl" >&2
    echo "would start over. Write the newest complete step number into that file and resubmit." >&2
    exit 1
  fi
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname), out $OUT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /dev/shm | tail -1
python -c "import torch; assert torch.cuda.device_count() == $NGPUS, torch.cuda.device_count(); \
torch.ones(1, device='cuda').add_(1); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'ok')"

# Recheck the v3 settings with this job's overrides before using the GPUs. The trial's own
# overrides (2 steps, no eval) are left out on purpose: the check asserts the full recipe.
if [[ $TRIAL == 1 ]]; then CHECK_ARGS=("${OVERRIDES[@]}"); else CHECK_ARGS=("${OVERRIDES[@]}" "${RUN_OVERRIDES[@]}"); fi
python check_config.py "$VERL_DIR" "${CHECK_ARGS[@]}" | tail -1

NGPUS=$NGPUS NNODES=1 ROLLOUT_TP=$ROLLOUT_TP ROLLOUT_GPU_MEMORY=$ROLLOUT_GPU_MEMORY \
MODEL_DIR="$PKG_DIR/model" DATA_DIR="$PKG_DIR/data" OUT_DIR="$OUT_DIR" \
WANDB_PROJECT=${WANDB_PROJECT:-qwen3vl-8b-geo3k-verl} EXPERIMENT_NAME=$NAME \
  bash run.sh "${OVERRIDES[@]}" "${RUN_OVERRIDES[@]}"

if [[ $TRIAL != 1 && -f $TRACKER && $(read_step "$TRACKER") == "$TOTAL_STEPS" ]]; then
  got=$(val_lines "$OUT_DIR/validation/$TOTAL_STEPS.jsonl")
  if (( got != TEST_PROBLEMS )); then
    echo "step $TOTAL_STEPS saved, but its held-out eval has $got of $TEST_PROBLEMS answers" >&2
    exit 1
  fi
  echo "DONE: step $TOTAL_STEPS and its held-out eval ($TEST_PROBLEMS answers) are saved"
fi
if [[ $TRIAL == 1 ]]; then
  [[ -f $OUT_DIR/checkpoints/global_step_2/data.pt ]] \
    && echo "TRIAL OK: 2 updates and a checkpoint in $OUT_DIR (delete it when done)" \
    || { echo "TRIAL: no checkpoint at step 2 in $OUT_DIR" >&2; exit 1; }
fi
