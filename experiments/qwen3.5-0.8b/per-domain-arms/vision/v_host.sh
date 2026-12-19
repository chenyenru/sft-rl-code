#!/usr/bin/env bash
# Track V's gate job on a us-east5 v6e-8 (TRACK-V.md): conversion with the vision tower, the image logit parity gate,
# and two image SFT smokes (charts-like: one image per row; paper-like: 22 pages per row, PaperScorer-Vision length).
# Started by vision/driver_v.py exactly as train/t_host.sh is by train/driver.py (same unit, status, result and fence
# files under ~/q35t); the first part of t_host.sh (checks, runtime setup, model files, tokenizer) is run unchanged from
# the staged copy, up to its conversion section.
#
#   v_host.sh TAG DEADLINE ACCELERATOR
set -uo pipefail
TH=$HOME/q35t/src/per-domain-arms/train/t_host.sh
MARK='^# ---- the converted start checkpoint'
grep -q "$MARK" "$TH" || { echo "$(date -u +%FT%TZ) $1 FAIL: t_host.sh has no '$MARK' section" > "$HOME/q35t/status"; exit 1; }
# shellcheck disable=SC1090
source <(sed -n "1,/$MARK/p" "$TH" | sed '$d')
V=$SRC/vision
CKPTV=$GS/ckpt/$MODEL-${REV:0:8}-vl-unscanned
VIMG=$W/v-images

# ---- conversion with the vision tower (create-once, its own lock and marker; track T's text checkpoint is not touched)
gexists "$CKPTV/CONVERTED.json"; crc=$?
[ $crc = 2 ] && fail "cannot tell whether $CKPTV/CONVERTED.json exists"
if [ $crc = 1 ]; then
  status "running: convert (vision)"
  # t_host.sh's lock rule: a create-only object with this claim's tag, released on every exit at the generation that
  # still holds our tag; one older than 2 h is a lost slice's and is removed (that generation only)
  LOCKV=$CKPTV/CONVERT.lock
  echo "$TAG $(hostname) $(date -u +%FT%TZ)" > "$W/convertv.lock"
  release_lockv() {
    local g; g=$(timeout -k 10 120 gcloud storage objects describe "$LOCKV" --format='value(generation)' 2>/dev/null) || return 0
    [ "$(gcs cat "$LOCKV" 2>/dev/null | cut -d' ' -f1)" = "$TAG" ] && gcs rm -q --if-generation-match="$g" "$LOCKV" > /dev/null 2>&1
    return 0
  }
  if ! gcs cp "$W/convertv.lock" "$LOCKV" --if-generation-match=0 > "$W/lockv.err" 2>&1; then
    meta=$(timeout -k 10 120 gcloud storage objects describe "$LOCKV" --format='value(generation,update_time)' 2>/dev/null) || meta=''
    g=${meta%%[[:space:]]*}; t=${meta##*[[:space:]]}
    if [ -n "$g" ] && [ -n "$t" ] && [ $(( $(date -u +%s) - $(date -u -d "$t" +%s 2>/dev/null || date -u +%s) )) -gt 7200 ]; then
      gcs rm -q --if-generation-match="$g" "$LOCKV" > /dev/null 2>&1
      fail "removed a stale conversion lock ($g, $t); the next attempt converts"
    fi
    fail "conversion lock $LOCKV held: $(gcs cat "$LOCKV" 2>/dev/null | head -c 200)"
  fi
  trap release_lockv EXIT
  gexists "$CKPTV/CONVERTED.json"; [ $? = 1 ] || fail "CONVERTED.json appeared or is unreadable after taking the lock"
  gcs rm -r -q "$CKPTV/0" > /dev/null 2>&1 || true
  JAX_PLATFORMS=cpu PYTHONPATH=$V:$P/src/maxtext/src "$py" -u "$V/convert_q35v.py" "$HF" "$CKPTV" "$P/src/maxtext" \
    > "$W/convertv.log" 2>&1 || fail "convert (vision): $(grep -aE 'Error|error' "$W/convertv.log" | tail -n 1 | cut -c1-300)"
  { gcs ls "$CKPTV/0/_CHECKPOINT_METADATA" > /dev/null 2>&1 || gcs ls "$CKPTV/0/items/_CHECKPOINT_METADATA" > /dev/null 2>&1; } \
    || fail "convert finished but $CKPTV/0 has no checkpoint metadata"
  python3 -c "import json,sys;print(json.dumps(dict(revision=sys.argv[1], converter_sha256=sys.argv[2], line=sys.argv[3])))" \
    "$REV" "$(cat "$V/convert_q35v.py" "$V/q35v_mt.py" | sha256sum | cut -c1-64)" \
    "$(grep -a CONVERT_OK "$W/convertv.log" | tail -n 1 | cut -c1-200)" > "$W/convertedv.json" \
    && gcs cp "$W/convertedv.json" "$CKPTV/CONVERTED.json" > /dev/null 2>&1 || fail "cannot write $CKPTV/CONVERTED.json"
  release_lockv
  say "$(grep -a CONVERT_OK "$W/convertv.log")"
fi
VITEMS=$CKPTV/0/items

# ---- the image parity gate (one chip; HF on CPU)
status "running: parity (images)"
unlock
env TPU_VISIBLE_CHIPS=0 TPU_VISIBLE_DEVICES=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
  TPU_PROCESS_PORT=8476 CLOUD_TPU_TASK_ID=0 TPU_PROCESS_ADDRESSES=localhost:8476 JAX_PLATFORMS=tpu \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$V \
  "$py" -u "$V/parity_q35v.py" "$HF" "$VITEMS" "$P/src/maxtext" "$W/parityv-run" "$W/parityv.json" "$SRC/stage0" \
  > "$W/parityv.log" 2>&1; prc=$?
PARITY_LINE=$(grep -aE '^PARITY(_FAIL)? ' "$W/parityv.log" | tail -n 1)
[ -n "$PARITY_LINE" ] || { result "VGATE_FAIL parity rc=$prc $(grep -aE 'Error|error' "$W/parityv.log" | tail -n 1 | cut -c1-400)"; fail "parity rc=$prc"; }
gcs cp "$W/parityv.json" "$GS/gate/parity-vision-$TAG.json" > /dev/null 2>&1 || true
if [ $prc -ne 0 ] || [[ $PARITY_LINE != PARITY\ * ]]; then result "VGATE_FAIL $PARITY_LINE"; fail "$PARITY_LINE"; fi
gcs cat "$CKPTV/CONVERTED.json" > "$W/convertedv-now.json" 2>/dev/null || fail "cannot read $CKPTV/CONVERTED.json"
python3 -c "import json,sys;print(json.dumps(dict(converted=json.load(open(sys.argv[1])), parity=sys.argv[2], tag=sys.argv[3])))" \
  "$W/convertedv-now.json" "$PARITY_LINE" "$TAG" > "$W/parityv-pass.json" \
  && gcs cp "$W/parityv-pass.json" "$CKPTV/PARITY_PASS.json" > /dev/null 2>&1 || fail "cannot write $CKPTV/PARITY_PASS.json"
say "$PARITY_LINE"

# ---- SFT smokes with images: sft_data_q35v.py -> sft_q35v.py (track T's sft_q35.py / run_sft.py, vision iterator)
vsft() {   # vsft KIND ROWS GLOBAL PDBS VITREMAT -> sets VS_LINE
  local kind=$1 rows=$2 gb=$3 pdbs=$4 vremat=$5 rd=$W/vsft-$1 argv
  rm -rf "$rd"; mkdir -p "$rd"
  "$py" "$V/smoke_data_q35v.py" "$kind" "$rows" "$rd/smoke.parquet" "$VIMG" "$SRC/stage0" > "$rd/smoke.log" 2>&1 \
    || { VS_LINE="fail smoke data: $(tail -n 1 "$rd/smoke.log" | cut -c1-200)"; return 1; }
  PYTHONPATH=$V "$py" "$V/sft_data_q35v.py" "$rd/smoke.parquet" "$TOK/tokenizer.json" "$VIMG" "$rd/in" --mode "$MODE" \
    --epochs 1 --global-batch "$gb" --lr 1e-5 --max-length auto --vit-remat "$vremat" > "$rd/data.log" 2>&1 \
    || { VS_LINE="fail data: $(tail -n 1 "$rd/data.log" | cut -c1-300)"; return 1; }
  local data_line; data_line=$(grep -a '^SFT_DATA ' "$rd/data.log" | tail -n 1)
  argv=$("$py" - "$P" "$TOK" "$VITEMS" "$rd/out" "q35v-smoke-$kind" "$rd/in" "$T/sft_template" "$pdbs" <<'PY'
import json, sys
base, tok, items, out, run, din, tmpl, pdbs = sys.argv[1:]
recipe = json.load(open(f'{din}/recipe.json'))
lay = dict(name=f'fsdp8-pdbs{pdbs}', devices=8, processes=1, ici_fsdp_parallelism=8, ici_tensor_parallelism=1,
           per_device_batch_size=float(pdbs), extra_args=[])
mpu = recipe['global_batch_size'] // int(lay['per_device_batch_size'] * lay['devices'])
updates = recipe['training_rows'] // recipe['global_batch_size'] * recipe['epochs']
override = dict(learning_rate=recipe['learning_rate'], num_epoch=1, steps=updates * mpu, learning_rate_schedule_steps=updates,
                checkpoint_period=updates * mpu, gradient_clipping_threshold=0.0, gradient_accumulation_steps=1,
                ici_fsdp_parallelism=8, ici_tensor_parallelism=1, per_device_batch_size=lay['per_device_batch_size'],
                tokenizer_path=tok, tokenizer_type='huggingface', chat_template_path=f'{tmpl}/chat_template.jinja',
                hf_train_files=f'{din}/train.jsonl', load_parameters_path=items, base_output_directory=out, run_name=run,
                async_checkpointing='false', grain_worker_count=0, enable_checkpointing='true')
args = [f'{base}/src/maxtext/src/maxtext/configs/post_train/sft.yml']
args += [a for a in recipe['maxtext_args'] if a.split('=', 1)[0] not in override]
args += [f'{k}={v}' for k, v in override.items()]
print(json.dumps(dict(updates=updates, mpu=mpu, rows=recipe['training_rows'], layout=lay, args=args)))
PY
) || { VS_LINE="fail launch values"; return 1; }
  local supd rws slay
  supd=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['updates'])" "$argv")
  rws=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['rows'])" "$argv")
  slay=$(python3 -c "import json,sys;print(json.dumps(json.loads(sys.argv[1])['layout']))" "$argv")
  mapfile -t sargs < <(python3 -c "import json,sys;print('\n'.join(json.loads(sys.argv[1])['args']))" "$argv")
  unlock
  mkdir -p "$rd/wandb"
  HOME=$HOME PYTHONUNBUFFERED=1 JAX_PLATFORMS=tpu NEW_MODEL_DESIGN=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTHONPATH=$V:$T Q35V_TRAIN_DIR=$T Q35V_IMAGE_CHECK=1 WANDB_MODE=offline WANDB_SILENT=true WANDB_DIR=$rd/wandb \
  SFT_WANDB_PROJECT=qwen35-08b-per-domain SFT_RUN_NAME=q35v-smoke-$kind SFT_DATA=$rd/in/train.jsonl SFT_RUN_DIR=$rd \
  SFT_LR=1e-5 SFT_EPOCHS=1 SFT_TRAIN_ROWS=$rws SFT_LAYOUT=$slay SFT_CHECKPOINT_EVERY=$supd SFT_KEEP=1 SFT_SAVE_STEPS= \
  SFT_MAXTEXT_OVERRIDES='{}' SFT_RECIPE_PATH=$rd/in/recipe.json SFT_WORKER=0 SFT_MODEL_NAME=$MODEL \
  SFT_EOS_ID=$EOT_ID SFT_BOS_ID=none SFT_ACCELERATOR=$ACC \
  LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+$LIBTPU_INIT_ARGS }--xla_tpu_enable_windowed_einsum_for_reduce_scatter=false --xla_tpu_enable_windowed_einsum_for_all_gather=false" \
    "$py" -u "$V/sft_q35v.py" "${sargs[@]}" > "$rd/train.log" 2>&1; local src=$?
  local times peak done_upd loss med
  times=$(grep -aoE 'update_s=[0-9.]+s' "$rd/train.log" | cut -d= -f2 | tr -d s | tr '\n' ' ')
  peak=$(grep -aoE 'peak_hbm_max=[0-9.]+GiB limit=[0-9.]+GiB' "$rd/train.log" | tail -n 1)
  done_upd=$(grep -aoE '^Q35_SFT update=[0-9]+' "$rd/train.log" | tail -n 1 | grep -oE '[0-9]+$')
  loss=$(grep -aoE '^Q35_SFT update=[0-9]+ update_s=[^ ]+ loss=[0-9.]+' "$rd/train.log" | awk '{print $4}' | sed -n '1p;$p' | tr '\n' ' ')
  med=$(python3 -c "import sys,statistics as s;v=[float(x) for x in sys.argv[1:]];print(f'{s.median(v):.1f}' if v else '?')" $times)
  local imgchk; imgchk=$(grep -aoE '^Q35V_IMAGE_CHECK ok .*' "$rd/train.log" | tail -n 1 | cut -c1-200)
  if [ "$src" -eq 0 ] && [ "${done_upd:-0}" = "$supd" ] && [ -n "$imgchk" ]; then
    VS_LINE="ok $kind updates=$done_upd/$supd update_s=[${times% }] ${peak:-peak?} loss=[${loss% }] pdbs=$pdbs ${imgchk#Q35V_IMAGE_CHECK }; $data_line"
    return 0
  fi
  local oom err
  oom=$(grep -a -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|exceeds the|Attempting to reserve' "$rd/train.log" | LC_ALL=C tr -cd '\40-\176' | cut -c1-260)
  err=$(grep -aE 'Error|error' "$rd/train.log" | tail -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-240)
  VS_LINE="fail rc=$src $kind updates=${done_upd:-0}/$supd ${peak:-} pdbs=$pdbs ${oom:-$err}"
  return 1
}
status "running: sft smoke (charts)"
vsft charts 32 16 1 minimal; C_LINE=$VS_LINE
say "SFT charts: $C_LINE"
status "running: sft smoke (paper, 22 pages)"
vsft paper 16 8 1 full; Pp_LINE=$VS_LINE
say "SFT paper: $Pp_LINE"
result "VGATE $PARITY_LINE || sft_charts: $C_LINE || sft_paper: $Pp_LINE"
case "$C_LINE$Pp_LINE" in *fail*) fail "smoke: charts [$C_LINE] paper [$Pp_LINE]";; esac
touch "$B/exit-ok-$TAG"
status "DONE"
