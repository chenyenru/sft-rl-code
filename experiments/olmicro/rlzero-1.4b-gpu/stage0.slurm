#!/bin/bash
# Stage 0, part 2: the checks in stage0_check.py on one L40 (DESIGN.md "Stages"). Run setup_env.sh first.
# Submit from this bundle's folder (the job finds its files through SLURM_SUBMIT_DIR):
#   sbatch stage0.slurm
# Results: stage0-<jobid>.out (one "STAGE0 <check> PASS|FAIL" line per check, then STAGE0_SUMMARY) and the JSON files,
# the tiny verl run's log and its metrics in $RLGPU_OUT/<jobid>/.
#SBATCH --job-name=stage0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=stage0-%j.out
set -uo pipefail

here="${SLURM_SUBMIT_DIR:?submit with sbatch from the bundle folder}"
[[ -f "$here/env.sh" && -f "$here/stage0_check.py" ]] || { echo "STAGE0_SUMMARY FAIL not submitted from the bundle folder: $here"; exit 2; }
# shellcheck source=env.sh
source "$here/env.sh"
py="$RLGPU_ENV/bin/python"
[[ -x "$py" ]] || { echo "STAGE0_SUMMARY FAIL no environment at $RLGPU_ENV (run setup_env.sh first)"; exit 2; }
[[ -f "$RLGPU_MODEL/config.json" && -d "$RLGPU_TOKENIZER" ]] || { echo "STAGE0_SUMMARY FAIL no model or tokenizer under $RLGPU_ROOT/models (run setup_env.sh first)"; exit 2; }
export OLMICRO_PROMPTS_DIR="$here/prompts"
export HF_HUB_OFFLINE=1   # everything is local after setup_env.sh
export PATH="$RLGPU_ENV/bin:$PATH"   # Ray workers and vLLM subprocesses use this environment's python
out="$RLGPU_OUT/$SLURM_JOB_ID"
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" "$HF_HOME" "$out" && cd "$here" \
  || { echo "STAGE0_SUMMARY FAIL could not create $out or the caches under $RLGPU_SCRATCH"; exit 2; }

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
