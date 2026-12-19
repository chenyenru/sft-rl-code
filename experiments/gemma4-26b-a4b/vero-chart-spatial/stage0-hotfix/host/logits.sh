#!/usr/bin/env bash
# Step `logits` (worker 0 only): MaxText forward-pass logits of the converted multimodal base against Hugging Face on
# image prompts. Needs the `base` and `data` steps' bucket results (it fetches its own local copies).
#
#   1. golden   Hugging Face float32 logits on the host CPU for three prompts (host/logits_golden.py): MaxText's own
#               test prompt and image, and two gate rows as full training examples (prompt + response in the shared
#               format, their real images, cut at S0_LOGIT_MAX_LEN = 2,048 tokens so the longer one crosses the
#               1,024-token sliding window). The token ids are built exactly as the SFT pipeline builds them and are
#               the ones both models get; every image is pre-resized to 960x672 as the upstream script does, and the
#               processor's pixels are checked against MaxText's own preprocessing before the weights load. Kept in
#               the bucket ($S0_RUN_PREFIX/logits/) so a retry on a new slice does not download 52 GB and run the 26B
#               on CPU again.
#   2. gate     tests/utils/forward_pass_logit_checker.py with the upstream recipe (convert_gemma4_pt.sh,
#               USE_MULTIMODAL=true): attention=dot_product dtype=float32 matmul_precision=highest,
#               --max_kl_div=$S0_KL_GATE (0.03). Passes when the checker exits 0 with all three prompts measured and
#               every position's KL under the gate.
#   3. flash    the same run with attention=flash and no threshold (with flash, image tokens attend causally instead
#               of bidirectionally). Training uses flash, so the run itself must work: the checker must exit 0 with a
#               finite KL for all three prompts, or the step fails. How large that KL is is a measurement, reported
#               and not gated.
# S0_LOGIT_DEVICE says where the checker runs, as one JAX process on worker 0:
#   tpu   v5p-32: on worker 0's own chips ($S0_SPLIT_ENV), weights sharded over them (~103 GB float32 over 4 x ~95 GB).
#   cpu   v6e-32, v6e-64: on worker 0's CPU (JAX_PLATFORMS=cpu, hardware=cpu, about 708 GB of RAM). One v6e worker
#         (4 x 31.25 GB) ran out of HBM (XLA E0100, 2026-12-06) even with bfloat16 weights. On the CPU the MoE runs
#         dense (megablox and sparse_matmul are TPU kernels), and only the dot_product gate runs: flash is a TPU
#         kernel, so step 3 is skipped and reported as kl_flash=not_measured_cpu.
# S0_LOGIT_WEIGHT_DTYPE is the dtype the weights are held in (MaxText weight_dtype): float32, the gate as specified,
# on both; bfloat16 is accepted for a TPU check that does not fit otherwise (activations stay float32).
# The device and dtype are in the result line. Each finished check's numbers are kept in the bucket under this step's
# key (which covers the device, the dtype, the gate and the accelerator), so a retry repeats only what is missing.
# Result: S0_DONE step=logits prompts=3 tokens=a/b/c pix_maxdiff= ids=sft_pipeline rows=<id>,<id> hf_s=
#         golden=local|cached|generated device= weight_dtype= kl_gate= kl_dot= kl_dot_each=a/b/c kl_flash=
#         kl_flash_each=a/b/c dot_s= flash_s= max_len= acc= wall_s=
set -Euo pipefail
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
work=$S0_WORK/logits
mkdir -p "$work"
t_start=$(date +%s)
KL_GATE=${S0_KL_GATE:-0.03}
WEIGHT_DTYPE=${S0_LOGIT_WEIGHT_DTYPE:-}
DEVICE=${S0_LOGIT_DEVICE:-tpu}
N_PROMPTS=3
MAX_LEN=${S0_LOGIT_MAX_LEN:-2048}
TEST_PROMPT='Describe image <|image|>'          # convert_gemma4_pt.sh TEST_PROMPT
TEST_IMAGE=tests/assets/test_image.jpg          # convert_gemma4_pt.sh TEST_IMAGE, relative to the MaxText tree
kl_py="$S0_FILES/host/logits_kl.py"
cache=$S0_RUN_PREFIX/logits

s0_is_w0 || s0_fail not_worker0 "the logit check runs on worker 0 only, this is worker $S0_WORKER"
[ -x "$S0_PY" ] || s0_fail no_runtime "$S0_PY is missing: run the setup step first"
[[ $MAX_LEN =~ ^[0-9]+$ ]] && [ "$MAX_LEN" -ge 512 ] || s0_fail bad_max_len "$MAX_LEN"
case $WEIGHT_DTYPE in float32|bfloat16) ;; *) s0_fail no_weight_dtype "S0_LOGIT_WEIGHT_DTYPE must be float32 or bfloat16, got '$WEIGHT_DTYPE'";; esac
case $DEVICE in tpu|cpu) ;; *) s0_fail bad_device "S0_LOGIT_DEVICE must be tpu or cpu, got '$DEVICE'";; esac
[[ $KL_GATE =~ ^[0-9]*\.?[0-9]+([eE]-?[0-9]+)?$ ]] || s0_fail bad_kl_gate "$KL_GATE"
[ -f "$S0_MAXTEXT/$TEST_IMAGE" ] && [ -f "$S0_MAXTEXT/tests/utils/forward_pass_logit_checker.py" ] \
  || s0_fail no_checker "the MaxText tree lacks the checker or its test image"

s0_phase phase=inputs
s0_snapshot_or_fail small
s0_need_base 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail base_missing "no CONVERTED.json under $S0_BASE_ROOT: run the base step"
[ $rc -eq 0 ] || s0_fail base_marker "$(cat "$work/need.err")"
s0_need_data 2> "$work/need.err"; rc=$?
[ $rc -ne 1 ] || s0_fail data_missing "no DATA.json under $S0_DATA_ROOT: run the data step"
[ $rc -eq 0 ] || s0_fail data_marker "$(cat "$work/need.err")"

# ---- 1. golden logits (bucket copy keyed by everything they depend on) --------------------------------------------------
gk=$( { sha256sum < "$S0_FILES/host/logits_golden.py"; sha256sum < "$S0_DATA_DIR/report.json"
        sha256sum < "$S0_MAXTEXT/$TEST_IMAGE"; sha256sum < "$S0_SNAPSHOT_PIN"
        sha256sum < "$S0_MAXTEXT/src/maxtext/multimodal/processor_gemma4.py"
        cat "$S0_MAXTEXT/src/maxtext/input_pipeline/input_pipeline_utils.py" 2> /dev/null | sha256sum
        echo "$TEST_PROMPT|$MAX_LEN|$N_PROMPTS"; } | sha256sum | cut -c1-16)
golden=$work/golden-$gk.pickle
meta=$work/golden-$gk.json
pickle_sha() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["pickle_sha256"])' "$1"; }
golden_src=cached
if [ -s "$golden" ] && [ -s "$meta" ] && [ "$(sha256sum "$golden" | cut -c1-64)" = "$(pickle_sha "$meta")" ]; then
  golden_src=local
else
  s0_gs_get "$cache/golden-$gk.json" "$meta.tmp" 2> "$work/need.err"; rc=$?
  if [ $rc -eq 0 ]; then
    want=$(pickle_sha "$meta.tmp") || s0_fail golden_cache "unreadable $cache/golden-$gk.json"
    s0_phase phase=golden_download key="$gk"
    s0_gs_get "$cache/golden-$gk-${want:0:16}.pickle" "$golden" 2> "$work/need.err" \
      || s0_fail golden_cache "$cache/golden-$gk-${want:0:16}.pickle: $(cat "$work/need.err")"
    [ "$(sha256sum "$golden" | cut -c1-64)" = "$want" ] || s0_fail golden_cache "the downloaded golden pickle fails its sha256"
    mv -f "$meta.tmp" "$meta"
  elif [ $rc -eq 1 ]; then
    golden_src=generated
    s0_phase phase=golden_snapshot key="$gk"
    s0_snapshot_or_fail full
    s0_phase phase=golden_hf_forward key="$gk" max_len="$MAX_LEN"
    rm -f "$golden" "$meta"
    JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$S0_MAXTEXT/src" \
      "$S0_PY" -u "$S0_FILES/host/logits_golden.py" --snapshot "$S0_SNAPSHOT" --data-dir "$S0_DATA_DIR" \
      --test-image "$S0_MAXTEXT/$TEST_IMAGE" --test-prompt "$TEST_PROMPT" --max-len "$MAX_LEN" --out "$golden" --meta "$meta" \
      > "$work/golden.log" 2>&1
    grc=$?
    if [ $grc -ne 0 ] || [ ! -s "$meta" ]; then
      why=$(grep -a '^GOLDEN_FAIL ' "$work/golden.log" | tail -n 1)
      s0_fail golden "rc $grc: ${why:-$(tail -n 1 "$work/golden.log" | cut -c1-250)}"
    fi
    want=$(pickle_sha "$meta") || s0_fail golden "unreadable $meta"
    # the pickle first, under its own hash; the small json last: it is what a later attempt looks for
    s0_gs_put_once "$golden" "$cache/golden-$gk-${want:0:16}.pickle" 2> "$work/put.err"; prc=$?
    if [ $prc -le 1 ]; then s0_gs_put_once "$meta" "$cache/golden-$gk.json" 2>> "$work/put.err"; prc=$?; fi
    [ $prc -le 1 ] || s0_phase phase=golden_not_cached why="$(_s0_clean 150 < "$work/put.err")"
  else
    s0_fail golden_cache "$(cat "$work/need.err")"
  fi
fi
meta_tokens=$(python3 -I "$kl_py" meta "$meta" 2> /dev/null) \
  || s0_fail golden "$meta is unreadable, or its token ids were not built as the SFT pipeline builds them"
s0_phase phase=golden_ready source="$golden_src" "$meta_tokens"

# ---- 2 and 3. the checker ----------------------------------------------------------------------------------------------
field() { sed -n "s/.*\\b$1=\\([^ ]*\\).*/\\1/p" <<< "$2"; }
# check ATTENTION THRESHOLD: sets kl_line ("max= each= n= finite= pass=") and kl_s. Returns 0 only when the checker
# exited 0 with a finite KL for every prompt; 2 when it stopped at its own KL assert; 1 for anything else (a crash,
# a non-finite value, a prompt not measured). Only a run that returned 0 is kept in the bucket (under this step's key)
# and reused by a later attempt.
check() {
  local att=$1 thr=$2 log=$work/check-$1.log res=$work/kl-$1.txt url='' rc t0 crc complete
  [ -z "${S0_STEP_KEY:-}" ] || url=$cache/kl-$att-$S0_STEP_KEY.txt
  if [ -n "$url" ]; then
    s0_gs_get "$url" "$res" 2> "$work/need.err"; rc=$?
    if [ $rc -eq 0 ]; then
      kl_line=$(head -n 1 "$res" | LC_ALL=C tr -cd '\40-\176'); kl_s=$(sed -n 2p "$res" | tr -cd '0-9')
      if [ "$(field finite "$kl_line")" = 1 ] && [ "$(field n "$kl_line")" = "$N_PROMPTS" ]; then
        s0_phase phase=check_cached attention="$att" "$kl_line"
        return 0
      fi
      kl_line="cache_unusable=$(printf '%s' "$kl_line" | _s0_clean 150)"; return 1
    fi
    [ $rc -eq 1 ] || { kl_line="cache_error=$(_s0_clean 150 < "$work/need.err")"; return 1; }
  fi
  s0_phase phase=check attention="$att" device="$DEVICE" weight_dtype="$WEIGHT_DTYPE" max_kl_div="$thr"
  local -a where devflags
  if [ "$DEVICE" = cpu ]; then
    # worker 0's CPU: no chips are touched; the MoE runs dense (megablox / sparse_matmul are TPU Pallas kernels)
    where=(JAX_PLATFORMS=cpu); devflags=(hardware=cpu megablox=false sparse_matmul=false)
  else
    s0_tpu_unlock
    where=("${S0_SPLIT_ENV[@]}" JAX_PLATFORMS=tpu); devflags=()
  fi
  t0=$(date +%s)
  # the upstream recipe's arguments (convert_gemma4_pt.sh, multimodal branch), plus: weight_dtype (float32 is MaxText's
  # default, so on v5p-32 this is the recipe unchanged); max_target_length to cover the longest golden prompt;
  # ocdbt/zarr3 off as the conversion saved it; the tokenizer from the local snapshot; the compile cache named
  # explicitly (this run's local directory; common.sh has dropped every inherited M_* override)
  (cd "$S0_MAXTEXT" && env "${where[@]}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     TOKENIZERS_PARALLELISM=false PYTHONPATH="$S0_MAXTEXT/src" \
     "$S0_PY" -u -m tests.utils.forward_pass_logit_checker src/maxtext/configs/base.yml \
     "tokenizer_path=$S0_SNAPSHOT" "load_parameters_path=$S0_BASE_ITEMS" "model_name=$S0_MODEL_NAME" \
     use_multimodal=true scan_layers=false dtype=float32 "weight_dtype=$WEIGHT_DTYPE" matmul_precision=highest \
     per_device_batch_size=1 "jax_cache_dir=$S0_JAX_CACHE" \
     "attention=$att" wi_tile_fwd_embed_dim=512 wi_tile_fwd_mlp_dim=512 wo_tile_fwd_embed_dim=512 wo_tile_fwd_mlp_dim=512 \
     "max_target_length=$MAX_LEN" skip_jax_distributed_system=true checkpoint_storage_use_ocdbt=false "${devflags[@]}" \
     checkpoint_storage_use_zarr3=false "prompt=$TEST_PROMPT" "image_path=$TEST_IMAGE" \
     "--max_kl_div=$thr" "--golden_logits_path=$golden" "--hf_model_path=$S0_SNAPSHOT") > "$log" 2>&1
  crc=$?
  kl_s=$(( $(date +%s) - t0 ))
  complete=1
  kl_line=$(python3 -I "$kl_py" kl "$log" "$N_PROMPTS" "$thr") || complete=0
  if [ $crc -eq 0 ] && [ $complete = 1 ] && [ "$(field finite "$kl_line")" = 1 ]; then
    if [ -n "$url" ]; then
      printf '%s\n%s\n' "$kl_line" "$kl_s" > "$res"
      s0_gs_put_once "$res" "$url" 2> /dev/null || true
    fi
    return 0
  fi
  # the checker stopped at its own KL assert on a finite value: the threshold (2). Anything else is a run that did
  # not work: a crash, a non-finite KL, a prompt that was not measured (1)
  kl_line="$kl_line rc=$crc"
  if grep -aq 'exceed the specified threshold' "$log" && ! grep -qiE 'nan|inf' <<< "$(field each "$kl_line")"; then return 2; fi
  kl_line="$kl_line last=$(grep -aE 'Error|error|RESOURCE_EXHAUSTED|Traceback' "$log" | tail -n 1 | _s0_clean 180)"
  return 1
}

kl_line=''; kl_s=0
check dot_product "$KL_GATE"; rc=$?
[ $rc -ne 2 ] || s0_fail kl_gate "attention=dot_product gate=$KL_GATE $kl_line"
[ $rc -eq 0 ] || s0_fail checker_dot_product "$kl_line"
dot_line=$kl_line; dot_s=$kl_s
[ "$(field pass "$dot_line")" = 1 ] || s0_fail kl_gate "attention=dot_product gate=$KL_GATE $dot_line"

# flash: no threshold (1e9), but the run must work and every prompt's KL must be a finite number. Flash is a TPU
# kernel, so a CPU check has no flash run (training's own finite, falling loss is then the flash check).
if [ "$DEVICE" = cpu ]; then
  flash_line='max=not_measured_cpu each=not_measured_cpu'; flash_s=0
else
  check flash 1e9 || s0_fail flash_failed "attention=flash $kl_line"
  flash_line=$kl_line; flash_s=$kl_s
fi

# shellcheck disable=SC2086
s0_done $meta_tokens "golden=$golden_src" "device=$DEVICE" "weight_dtype=$WEIGHT_DTYPE" "kl_gate=$KL_GATE" "kl_dot=$(field max "$dot_line")" \
  "kl_dot_each=$(field each "$dot_line")" "kl_flash=$(field max "$flash_line")" "kl_flash_each=$(field each "$flash_line")" \
  "dot_s=$dot_s" "flash_s=$flash_s" "max_len=$MAX_LEN" "acc=$S0_ACC" "wall_s=$(( $(date +%s) - t_start ))"
