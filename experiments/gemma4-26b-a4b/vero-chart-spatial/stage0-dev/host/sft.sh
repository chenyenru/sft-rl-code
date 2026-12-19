#!/usr/bin/env bash
# Step `sft` (every worker; multi-host JAX): the image SFT gate. Trains Gemma 4 26B-A4B from the multimodal base the
# `base` step recorded, on the parquet the `data` step left on each worker, at the full length 19,456 (3,072 prompt +
# 16,384 response): floor(rows / 32) updates of 32 examples, never fewer than 20 (697 rows: 21), fp32 master weights,
# constant LR 1e-5, a checkpoint at update 10, 20 and the end, and ONE deliberate resume: as soon as the update-10
# checkpoint is committed, every worker's trainer is stopped (by its worker, or aborting by itself after the stop
# marker: any exit after the marker is fine, one before it fails), whatever update it is in, and the identical command
# is started again; it must restore update 10, skip that many microbatches and load the same data again (every worker
# compares a digest of each microbatch across the resume).
#
#   host/sft_recipe.json     the recipe: MaxText arguments, the gate's numbers (in optimizer updates), the layout per
#                            accelerator. No layout: refused.
#                              v5p-32  fsdp16, per-device batch 1                 micro-batch 16, MultiSteps 2   (us-east5 run)
#                              v6e-64  fsdp32 x tp2, per-device batch 0.5 (*)     micro-batch 32, MultiSteps 1   (us-central1 run)
#                              v6e-32  fsdp16 x tp2, per-device batch 0.5 (*)     micro-batch 16, MultiSteps 2   (supported option)
#                            (*) allow_split_physical_axes=true; MaxText loads one row per chip and trains on half:
#                            half the workers supply placeholder rows with zero images. Trainer steps (update x the
#                            MultiSteps factor: update 10 is trainer step 20 on v5p-32, 10 on v6e-64), placeholder rows
#                            and the total_weights constant (v6e-64: 32 x 19,456) come from the layout.
#   worker/                  the overlay copy of the E4B SFT worker (run_sft.py, batch_checks.py, tracked.py); its
#                            opt-in changes are listed at the top of each file (among them: EVERY batch must carry
#                            a real image, and a digest line per loaded microbatch)
#   host/sft_preflight.py    worker 0, CPU, before any TPU process: the parquet through MaxText's
#                            vision_sft_preprocessing_pipeline (shards `datasets` sees, image array shape, the 282-token
#                            expansion, one <bos> and one <eos> per row). A batch without images fails the step.
#   host/sft_run.py          every worker: publishes the hash of its plan, starts its trainer when worker 0 says go
#                            for that plan (create-once objects in the bucket), the deliberate stop and resume, the
#                            records a later attempt needs, the result. Its header describes the bucket layout under
#                            $S0_RUN_PREFIX/sft/<step key>/.
# After a preemption the step starts again on a new slice: the trainer restores the latest committed checkpoint, and
# STOPPED-<seq>.json (a clean stop every worker acknowledged) / RESUMED.json in the bucket say whether the
# deliberate resume has already been made and proven. A reserved stop number (STOP-<seq>.json) counts for nothing. If
# the last checkpoint is already committed and only the result is missing, nothing is trained, and the result is made
# from the records only with the proof that every worker of the launch that trained the last update finished cleanly
# (finished=from_records finished_by=...; otherwise final_unverified).
# Needs from the driver: S0_STEP_KEY (names the bucket prefix) and S0_ATTEMPT (this launch's id, the same on every
# worker: it names the workers' control objects).
# Result (worker 0): S0_DONE step=sft role=trainer updates= rows= loss_first= loss_last= sec_per_update= ckpt_save_s=
#   hbm_peak_gb= hbm_in_use_gb= hbm_limit_gb= (worker 0's chips) layout= micro_batch= mpu= load_rows= stop_seq=
#   stop_update= restored_update= resume_skipped_mb= resume_tw_match=<same>/<compared>
#   resume_digest_match=<same>/<compared> resume_workers= tw_inflation= tw_data_match= ckpt=<gs path> ckpt_gib=
#   checkpoints= launches= acc= [finished=from_records finished_by=] preflight= n_shards= image_shape= image_tokens=
#   bos_eos= wall_s=
# Other workers: S0_DONE step=sft role=worker worker= launches= restored_update=
# Failures are never infra=1: oom (a trainer log shows RESOURCE_EXHAUSTED / out of memory), nonfinite_loss,
# images_missing, image_check_missing, resume_restored_<n>, resume_data_skip, resume_data_differs,
# resume_data_unchecked, data_count_differs, plan_mismatch, another_leader, stale_trainer, stop_unclean,
# trainer_not_stopped, final_unverified, workers_not_stopped / _resumed / _finished,
# no_layout, too_few_rows, preflight, trainer_failed, ... (host/sft_run.py lists them)
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/sft
mkdir -p "$work"
t_start=$(date +%s)
run_py="$S0_FILES/host/sft_run.py"
recipe="$S0_FILES/host/sft_recipe.json"

[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
for f in worker/run_sft.py worker/batch_checks.py worker/tracked.py prompts/chat_template.jinja host/sft_run.py \
         host/sft_preflight.py host/sft_recipe.json; do
  [ -f "$S0_FILES/$f" ] || s0_fail staged_files "$f is not staged"
done
[ -f "$S0_MAXTEXT/src/maxtext/configs/post_train/sft.yml" ] || s0_fail no_maxtext "$S0_MAXTEXT has no post_train/sft.yml"
[[ ${S0_STEP_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_step_key "S0_STEP_KEY names this step's bucket prefix and must come from the driver"
# common.sh's default "manual" would let two launches share control objects: the id has to be the driver's
[[ ${S0_ATTEMPT:-} =~ ^[A-Za-z0-9._-]{6,40}$ && $S0_ATTEMPT != manual ]] \
  || s0_fail no_attempt "S0_ATTEMPT (this launch's id, the same on every worker) must come from the driver"

s0_phase phase=inputs
s0_snapshot_or_fail small
s0_need_base 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail base_missing "no CONVERTED.json under $S0_BASE_ROOT: run the base step"
[ $rc -eq 0 ] || s0_fail base_marker "$(cat "$work/need.err")"
s0_need_data 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail data_missing "no DATA.json under $S0_DATA_ROOT: run the data step"
[ $rc -eq 0 ] || s0_fail data_marker "$(cat "$work/need.err")"

out=$S0_RUN_PREFIX/sft/$S0_STEP_KEY
if ! plan=$(python3 -I "$run_py" plan "$recipe" "$S0_DATA_DIR/report.json" "$S0_ACC" "$S0_HOSTS" "$S0_CHIPS" "${S0_SFT_MAX_UPDATES:-}" 2> "$work/plan.err"); then
  [ -n "$plan" ] || s0_fail plan "$(tail -n 1 "$work/plan.err")"
  s0_fail "${plan%% *}" "${plan#* }"       # no_layout, layout_mismatch, too_few_rows, bad_gate
fi
printf '%s\n' "$plan" > "$work/plan.json"
field() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$work/plan.json" "$1"; }
s0_phase phase=plan layout="$(field layout)" updates="$(field updates)" rows="$(field rows)" micro_batch="$(field micro)" \
  mpu="$(field mpu)" load_rows="$(field load_rows)" checkpoint_update="$(field ckpt_update)" checkpoint_step="$(field ckpt_step)"

# ---- worker 0: the CPU preflight, unless an earlier attempt already stored the step's result ------------------------------
preflight=''
if s0_is_w0; then
  s0_gs_exists "$out/DONE.json" 2> "$work/need.err"; rc=$?
  [ $rc -le 1 ] || s0_fail bucket "$(cat "$work/need.err")"
  if [ $rc -eq 1 ]; then
    s0_phase phase=preflight
    JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$S0_MAXTEXT/src" \
      "$S0_PY" -u "$S0_FILES/host/sft_preflight.py" --data-dir "$S0_DATA_DIR" --report "$S0_DATA_DIR/report.json" \
      --snapshot "$S0_SNAPSHOT" --recipe "$recipe" --plan "$work/plan.json" --maxtext "$S0_MAXTEXT" \
      --worker-dir "$S0_FILES/worker" --prompts "$S0_PROMPTS" --work "$work/preflight" --out "$work/preflight.json" \
      > "$work/preflight.log" 2>&1
    prc=$?
    if [ $prc -ne 0 ] || [ ! -s "$work/preflight.json" ]; then
      why=$(grep -a '^PREFLIGHT_FAIL ' "$work/preflight.log" | tail -n 1)
      s0_fail preflight "rc $prc: ${why:-$(tail -n 1 "$work/preflight.log" | cut -c1-250)}"
    fi
    preflight=$work/preflight.json
    # shellcheck disable=SC2046
    s0_phase phase=preflight_done $(grep -a '^PREFLIGHT ' "$work/preflight.log" | tail -n 1 | cut -d' ' -f2- | LC_ALL=C tr -cd '\40-\176' | cut -c1-250)
  fi
fi

# ---- every worker: the trainer, under host/sft_run.py (it prints the S0_PHASE lines) ---------------------------------------
rm -f "$work/result.status" "$work/result.tokens"
python3 -I "$run_py" run --recipe "$recipe" --report "$S0_DATA_DIR/report.json" --acc "$S0_ACC" --hosts "$S0_HOSTS" \
  --chips "$S0_CHIPS" --worker "$S0_WORKER" --slice "$S0_SLICE" --launch "$S0_ATTEMPT" --run "$S0_RUN" --out "$out" \
  --files "$S0_FILES" --work "$work" --py "$S0_PY" --maxtext "$S0_MAXTEXT" --snapshot "$S0_SNAPSHOT" \
  --data-dir "$S0_DATA_DIR" --base-items "$S0_BASE_ITEMS" --result "$work/result" --max-updates "${S0_SFT_MAX_UPDATES:-}" \
  --preflight "$preflight" --jax-cache "${S0_JAX_CACHE:-$work/jax-cache}" 2> "$work/run.err"
rrc=$?
[ -s "$work/result.status" ] || s0_fail no_result "sft_run.py ended with rc $rrc: $(tail -n 1 "$work/run.err" | cut -c1-250)"
mapfile -t tok < "$work/result.tokens"
if [ "$(cat "$work/result.status")" = done ]; then
  s0_done "${tok[@]}" "step_wall_s=$(( $(date +%s) - t_start ))"
fi
s0_fail "${tok[0]:-failed}" "${tok[1]:-}"
