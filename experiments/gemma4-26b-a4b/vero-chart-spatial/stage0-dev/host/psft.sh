#!/usr/bin/env bash
# Step `psft` (every worker; multi-host JAX; a run profile's): SFT of Gemma 4 26B-A4B from the multimodal base the base
# step recorded (the profile pins its tag: it is never converted again here), on the parquet the `pdata` step left on
# each worker, with the gate's recipe changed only where the profile says (host/sft_run.py recipe: the constant
# learning rate, the token caps and training length, a checkpoint every ceil(updates / k) updates and at the end, no
# deliberate stop and resume). Everything else is the gate's sft step: the same launcher (host/sft_run.py run), the
# same overlay worker (worker/), the same layout per accelerator, the CPU preflight on worker 0, the per-update records
# and the result from the bucket.
#
#   prerequisite   S0_REQUIRE_DONE (the profile's require_done, e.g. the gate run's sft and export recorded) is
#                  checked on worker 0 before anything else
#   bucket prefix  $S0_RUN_PREFIX/psft/$S0_TRAIN_KEY: the driver's train key covers the data, the base, the slice, the
#                  gate recipe and the sft settings, never the code, so a relaunch after a launcher fix resumes the same
#                  checkpoints; checkpoints in <prefix>/train/checkpoints/<trainer step>/, every one kept
#   checkpoints    worker 0 records each committed planned checkpoint create-once as <prefix>/committed/u<update>.json
#                  and names them in its phase lines (committed=482/964 mpu=1): the driver keeps them in
#                  OUT_DIR/checkpoints.json for the auto-eval
#   resume         after a preemption every launch restores the latest committed checkpoint and skips the data it
#                  consumed (the overlay worker); a trainer that stops making progress fails the step (trainer_stalled)
#   vision encoder S0_SFT_TRAIN_VISION=1 (the profile's sft.train_vision_encoder, part of the train key): the encoder
#                  trains with the language model at the same learning rate, each block rematerialized (needs a bundle
#                  whose MaxText tree has the per-block vision remat; the overlay worker refuses one without it)
#   W&B            online from worker 0's trainer when the run's own bucket holds olmicro-secrets/wandb-api-key, offline
#                  otherwise: project vero26b-<group>, one run per train prefix (id <run>-<train key>-<region>, resumed by
#                  every launch); see the W&B block below and host/sft_run.py
# Needs from the driver: S0_STEP_KEY, S0_TRAIN_KEY, S0_ATTEMPT, and the profile's S0_SFT_LR, S0_SFT_CKPT_PER_EPOCH,
# S0_SFT_MIN_UPDATES [S0_SFT_MAX_UPDATES S0_SFT_KEEP_EXTRA S0_SFT_STALL_S S0_SFT_FIRST_STEP_S S0_SFT_TRAIN_VISION] and
# the data settings.
# Result (worker 0): S0_DONE step=psft role=trainer updates= rows= loss_first= loss_last= sec_per_update=
#   sec_per_update_mean= [ckpt_save_s=] hbm_peak_gb= ... layout= micro_batch= mpu= load_rows= lr= max_length=
#   checkpoint_every= tw_inflation= tw_data_match= record_launches= ckpt=<gs path> ckpt_gib= checkpoints=<trainer steps>
#   launches= acc= preflight= n_shards= image_shape= image_tokens= bos_eos= committed=<updates> [checkpoints_missing=] wall_s=
# Failures are never infra=1: prerequisite_missing, oom, nonfinite_loss, images_missing, image_check_missing,
# trainer_stalled, trainer_failed, plan_mismatch, stale_trainer, workers_not_ready / _finished, final_unverified,
# checkpoint_record, no_layout, too_few_rows, preflight, bad_profile, ... (host/sft_run.py lists them)
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
unset WANDB_API_KEY   # as rl_host.sh: no inherited W&B key reaches any command here (host/sft_run.py reads its own)
work=$S0_WORK/psft
mkdir -p "$work"
t_start=$(date +%s)
run_py="$S0_FILES/host/sft_run.py"
base_recipe="$S0_FILES/host/sft_recipe.json"
recipe=$work/recipe.json

[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
for f in worker/run_sft.py worker/batch_checks.py worker/tracked.py prompts/chat_template.jinja host/sft_run.py \
         host/sft_preflight.py host/sft_recipe.json; do
  [ -f "$S0_FILES/$f" ] || s0_fail staged_files "$f is not staged"
done
[ -f "$S0_MAXTEXT/src/maxtext/configs/post_train/sft.yml" ] || s0_fail no_maxtext "$S0_MAXTEXT has no post_train/sft.yml"
[[ ${S0_STEP_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_step_key "S0_STEP_KEY must come from the driver"
[[ ${S0_TRAIN_KEY:-} =~ ^[0-9a-f]{12}$ ]] || s0_fail no_train_key "S0_TRAIN_KEY names the training's bucket prefix and must come from the driver"
[[ ${S0_ATTEMPT:-} =~ ^[A-Za-z0-9._-]{6,40}$ && $S0_ATTEMPT != manual ]] \
  || s0_fail no_attempt "S0_ATTEMPT (this launch's id, the same on every worker) must come from the driver"
[[ ${S0_SFT_LR:-} =~ ^[0-9.eE+-]+$ && ${S0_SFT_CKPT_PER_EPOCH:-} =~ ^[1-9][0-9]*$ && ${S0_SFT_MIN_UPDATES:-} =~ ^[1-9][0-9]*$ ]] \
  || s0_fail bad_profile "S0_SFT_LR, S0_SFT_CKPT_PER_EPOCH and S0_SFT_MIN_UPDATES must come from the profile"
[[ ${S0_SFT_MAX_UPDATES:-} =~ ^([1-9][0-9]*)?$ && ${S0_SFT_KEEP_EXTRA:-0} =~ ^[0-9]+$ ]] \
  || s0_fail bad_profile "S0_SFT_MAX_UPDATES / S0_SFT_KEEP_EXTRA are not counts"
[[ ${S0_SFT_STALL_S:-3600} =~ ^[1-9][0-9]*$ && ${S0_SFT_FIRST_STEP_S:-10800} =~ ^[1-9][0-9]*$ ]] \
  || s0_fail bad_profile "S0_SFT_STALL_S / S0_SFT_FIRST_STEP_S are not seconds"
# the profile's sft.train_vision_encoder: 1 trains the vision encoder with the language model; unset keeps it frozen
[[ ${S0_SFT_TRAIN_VISION:-} =~ ^1?$ ]] || s0_fail bad_profile "S0_SFT_TRAIN_VISION is '${S0_SFT_TRAIN_VISION:-}', not 1 or unset"
vision_args=()
[ "${S0_SFT_TRAIN_VISION:-}" = 1 ] && vision_args=(--train-vision-encoder)

if s0_is_w0; then
  s0_require_done > "$work/require.txt" 2> "$work/require.err"; rc=$?
  [ $rc -ne 1 ] || s0_fail prerequisite_missing "$(cat "$work/require.txt")"
  [ $rc -eq 0 ] || s0_fail bucket "$(cat "$work/require.err")"
fi

s0_phase phase=inputs
s0_snapshot_or_fail small
s0_need_base 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail base_missing "no CONVERTED.json under $S0_BASE_ROOT (tag $S0_BASE_TAG): the profile's base is never converted here"
[ $rc -eq 0 ] || s0_fail base_marker "$(cat "$work/need.err")"
s0_need_data 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail data_missing "no DATA.json under $S0_DATA_ROOT: run the pdata step"
[ $rc -eq 0 ] || s0_fail data_marker "$(cat "$work/need.err")"

# the profile's recipe, derived the same way on every worker (its sha256 is part of the plan hash they agree on)
if ! python3 -I "$run_py" recipe "$base_recipe" --lr "$S0_SFT_LR" --max-prompt "$S0_MAX_PROMPT_TOKENS" \
     --max-response "$S0_MAX_RESPONSE_TOKENS" --min-updates "$S0_SFT_MIN_UPDATES" --checkpoints-per-epoch "$S0_SFT_CKPT_PER_EPOCH" \
     --keep-extra "${S0_SFT_KEEP_EXTRA:-0}" --max-updates "${S0_SFT_MAX_UPDATES:-}" "${vision_args[@]}" > "$work/recipe.new" 2> "$work/recipe.err"; then
  s0_fail bad_profile "$(head -c 250 "$work/recipe.new") $(tail -n 1 "$work/recipe.err" | cut -c1-200)"
fi
mv -f "$work/recipe.new" "$recipe"

out=$S0_RUN_PREFIX/psft/$S0_TRAIN_KEY
if ! plan=$(python3 -I "$run_py" plan "$recipe" "$S0_DATA_DIR/report.json" "$S0_ACC" "$S0_HOSTS" "$S0_CHIPS" "" 2> "$work/plan.err"); then
  [ -n "$plan" ] || s0_fail plan "$(tail -n 1 "$work/plan.err")"
  s0_fail "${plan%% *}" "${plan#* }"       # no_layout, layout_mismatch, too_few_rows, bad_gate
fi
printf '%s\n' "$plan" > "$work/plan.json"
field() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$work/plan.json" "$1"; }
s0_phase phase=plan layout="$(field layout)" updates="$(field updates)" rows="$(field rows)" micro_batch="$(field micro)" \
  mpu="$(field mpu)" checkpoint_every="$(field checkpoint_every)" keep="$(field keep)" lr="$(field lr)" max_length="$(field max_length)"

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

# ---- W&B (user 2026-12-13 'launch all three now. remember to have wandb logging'), the OLMicro RL hosts' pattern ---------
# (experiments/olmicro/label-budget/rl/rl_host.sh). The runtime (tpu-parity's host_setup.sh) has no wandb: each worker
# installs the version tpu-parity's remote.sh rl installs into the same runtime for RL-Zero when it lacks it, with every
# package already installed pinned to its installed version (Codex c20261213-015828: the install may only add packages;
# one that would change an installed package fails instead). Without an importable wandb of that version (the install
# failed) W&B is left out, as the gate has it (offline), and the training runs anyway. Otherwise host/sft_run.py reads the
# key object (olmicro-secrets/wandb-api-key of the bucket $out is in, this run's own) on worker 0 alone and passes it to
# worker 0's trainer alone: online when the read succeeded, offline otherwise; the other workers run offline without a
# key. No key passes through this script. One W&B run per train prefix: project vero26b-<group>, run id
# <run>-<train key>-<region>, resumed by every later launch (a preemption, a new slice). Never under the gate's group
# (its sft step stays offline under vero26b-stage0).
wandb_pin=0.28.0
wandb_ok() { "$S0_PY" -I -c 'import sys, wandb; sys.exit(wandb.__version__ != sys.argv[1])' "$wandb_pin" > /dev/null 2>&1 < /dev/null; }
if wandb_ok; then
  wandb_pkg=present
elif "$S0_PY" -I -c 'import importlib.metadata as m; [print(d.metadata["Name"] + "==" + d.version) for d in m.distributions() if d.metadata["Name"] and d.metadata["Name"].lower() != "wandb"]' \
       > "$work/wandb-constraints.txt" 2> /dev/null < /dev/null \
     && UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu timeout -k 10 900 "$S0_UV" pip install --python "$S0_PY" \
          -c "$work/wandb-constraints.txt" "wandb==$wandb_pin" > "$work/wandb-install.log" 2>&1 < /dev/null \
     && wandb_ok; then
  wandb_pkg=installed
else
  wandb_pkg=unavailable
fi
wandb_args=()
[ "${S0_RUN_GROUP:-stage0}" = stage0 ] || [ "$wandb_pkg" = unavailable ] \
  || wandb_args=(--wandb-project "vero26b-$S0_RUN_GROUP" --wandb-run "$S0_RUN-$S0_TRAIN_KEY-${S0_BUCKET#rebecca_}")
s0_phase phase=wandb package="$wandb_pkg" wandb="$wandb_pin"

# ---- every worker: the trainer, under host/sft_run.py (it prints the S0_PHASE lines) ---------------------------------------
rm -f "$work/result.status" "$work/result.tokens"
python3 -I "$run_py" run --recipe "$recipe" --report "$S0_DATA_DIR/report.json" --acc "$S0_ACC" --hosts "$S0_HOSTS" \
  --chips "$S0_CHIPS" --worker "$S0_WORKER" --slice "$S0_SLICE" --launch "$S0_ATTEMPT" --run "$S0_RUN" --out "$out" \
  --files "$S0_FILES" --work "$work" --py "$S0_PY" --maxtext "$S0_MAXTEXT" --snapshot "$S0_SNAPSHOT" \
  --data-dir "$S0_DATA_DIR" --base-items "$S0_BASE_ITEMS" --result "$work/result" --max-updates "" \
  --preflight "$preflight" --jax-cache "${S0_JAX_CACHE:-$work/jax-cache}" --step-name psft \
  --stall-s "${S0_SFT_STALL_S:-3600}" --first-step-s "${S0_SFT_FIRST_STEP_S:-10800}" "${wandb_args[@]}" 2> "$work/run.err"
rrc=$?
[ -s "$work/result.status" ] || s0_fail no_result "sft_run.py ended with rc $rrc: $(tail -n 1 "$work/run.err" | cut -c1-250)"
mapfile -t tok < "$work/result.tokens"
if [ "$(cat "$work/result.status")" = done ]; then
  s0_done "${tok[@]}" "step_wall_s=$(( $(date +%s) - t_start ))"
fi
# a failure still names the committed checkpoints (committed=... mpu=... planned=..., worker 0's) and the step key (the
# driver replays a stored line only for its own psft key): the driver keeps them for the eval
S0_FAIL_EXTRA="${tok[*]:2} key=${S0_STEP_KEY:-none}" s0_fail "${tok[0]:-failed}" "${tok[1]:-}"
