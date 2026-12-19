#!/usr/bin/env bash
# One Qwen3.5-4B v6e-8 fit smoke attempt on a us-east5 TPU VM set up by tpu-parity's host_setup.sh (base + vllm, in
# ~/olmicro-parity; the patched MaxText tree carries the qwen3.5-4b preset, fork commit d1e1677e). DESIGN.md in this
# folder. Phases (PHASES, comma-separated, default sft,rl), both on this VM, one after the other:
#   sft  sft_smoke.py (run_sft.py + per-update peak HBM): 4 updates of 128 rows at 17,408 tokens from the 512-row file,
#        fsdp8-pdbs1, checkpoint at the last update; then the checkpoint's commit is checked in the bucket.
#   rl   entry.py -> MaxText train_rl: NUM_BATCHES RL steps at MAX_TARGET tokens; the actor's update count must reach
#        NUM_BATCHES; then the last RL checkpoint's commit is checked in the bucket.
# A failed sft phase does not stop the rl phase (one claim measures both); the attempt passes only when every phase
# passes. Reads the base checkpoint and writes outputs in this region's bucket only (rebecca_east5; the VM checks its own
# zone first). Tokenizer files come from Hugging Face read-only (no token; nothing is uploaded).
# Prints RL_PHASE=... lines, SMOKE_SFT / SMOKE_RL summary lines, and ends with
#   RL_DONE run=RUN updates=N sft=... rl=...     (every phase passed)   or   RL_FAIL <why>
#   smoke_host.sh STAGED_DIR    env: BUCKET RUN_NAME NUM_BATCHES LAYOUT MAX_TARGET [PHASES]
set -Euo pipefail
d=${1:?staged dir}
B=${OLMICRO_BASE:-$HOME/olmicro-parity}
# first thing: this session's id, so the controller's kill can stop every process this attempt starts (inline python,
# multiprocessing helpers), not only the ones its patterns name (Codex c20261209-181249, -182256)
mkdir -p "$B/logs" && ps -o sid= -p $$ | tr -d ' ' > "$B/logs/smoke.sid"
py=$B/rt/venv/bin/python
bucket=${BUCKET:?}; run=${RUN_NAME:?}; nb=${NUM_BATCHES:?}; layout=${LAYOUT:?}; maxlen=${MAX_TARGET:?}
phases=${PHASES:-sft,rl}
repo=Qwen/Qwen3.5-4B-Base
rev=1001bb4d826a52d1f399e183466143f4da7b741b
model=qwen3.5-4b
eos_id=248044
prefix=gs://$bucket/qwen35-v6e8-fit
ckpt=gs://$bucket/afterpretraining/qwen3.5-4b/base-maxtext-${rev:0:8}
work=$B/work/qwen35
mkdir -p "$work"
fail() { echo "RL_FAIL $*"; exit 1; }
[[ $run =~ ^[A-Za-z0-9._-]+$ && $nb =~ ^[0-9]+$ && $maxlen =~ ^[0-9]+$ ]] || fail "bad RUN_NAME/NUM_BATCHES/MAX_TARGET"
case ,$phases, in *,sft,*|*,rl,*) ;; *) fail "PHASES=$phases names neither sft nor rl";; esac
for p in ${phases//,/ }; do case $p in sft|rl) ;; *) fail "unknown phase $p";; esac; done
want() { case ,$phases, in *,$1,*) return 0;; esac; return 1; }
echo RL_PHASE=check
zone=$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) \
  || fail "cannot read this VM's zone from the metadata server"
zone=${zone##*/}
case $zone in us-east5-*) [ "$bucket" = rebecca_east5 ] || fail "bucket $bucket is not us-east5's";;
  *) fail "this VM is in $zone; the Qwen3.5 v6e-8 smoke runs in us-east5 only";; esac
[ "$layout" = v6e-8 ] || fail "layout $layout: this smoke is v6e-8 only"
chips=$(ls /dev/vfio | grep -cE '^[0-9]+$')
[ "$chips" = 8 ] || fail "this VM has $chips chips, a v6e-8 has 8"
JAX_PLATFORMS=cpu "$py" -c "from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS as H; assert '$model' in H" \
  || fail "MaxText tree without the $model preset"
echo RL_PHASE=tokenizer
hf=$work/hf-$rev
"$py" -c "from huggingface_hub import snapshot_download as s; s('$repo', revision='$rev', local_dir='$hf', allow_patterns=['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'config.json', 'vocab.json', 'merges.txt', 'generation_config.json'], token=False)" \
  || fail tokenizer
# Qwen's tokenizer pads with its EOS (<|endoftext|> 248044 is both pad_token and eos_token). MaxText's SFT pipeline pads
# with the pad id and drops it from the loss (ShiftData ignored_ids), and tunix masks pad ids out of RL completions, so
# the EOS would never be trained (Codex c20261209-181249). The run's tokenizer is a copy with pad_token <|fim_pad|>
# (248063, a special token the text never contains); ids, vocabulary and EOS are unchanged. config.json and
# generation_config.json go with it (vLLM reads the model config from the tokenizer path).
pad_id=248063
tok=$work/tokenizer-$rev-fimpad
rm -rf "$tok"
"$py" -c "
import shutil, sys; from pathlib import Path; from transformers import AutoTokenizer
src, dst = sys.argv[1], sys.argv[2]
t = AutoTokenizer.from_pretrained(src)
assert t.eos_token == '<|endoftext|>' and t.eos_token_id == $eos_id and t.bos_token is None, (t.eos_token, t.eos_token_id, t.bos_token)
assert t.convert_tokens_to_ids('<|fim_pad|>') == $pad_id
t.pad_token = '<|fim_pad|>'
t.save_pretrained(dst)
for f in ('config.json', 'generation_config.json'):
    if Path(src, f).exists():
        shutil.copy(Path(src, f), Path(dst, f))
u = AutoTokenizer.from_pretrained(dst)
assert (u.pad_token_id, u.eos_token_id, u.bos_token, len(u)) == ($pad_id, $eos_id, None, len(t)), (u.pad_token_id, u.eos_token_id, u.bos_token, len(u), len(t))
probe = 'Solve \\\\boxed{42} <think>x</think>'
assert u(probe)['input_ids'] == t(probe)['input_ids']
print('TOKENIZER_OK pad', u.pad_token_id, 'eos', u.eos_token_id)
" "$hf" "$tok" > "$work/tokenizer-check.log" 2>&1 || fail "tokenizer: $(tail -n 1 "$work/tokenizer-check.log" | cut -c1-200)"
echo RL_PHASE=base
n=$(gcloud storage ls "$ckpt/0/items/" 2>"$work/base-ls.err" | wc -l)
[ "$n" -gt 0 ] || fail "no base checkpoint at $ckpt/0/items ($(tail -n 1 "$work/base-ls.err" | cut -c1-160))"
unlock() {
  local f
  f=$(ls /dev/vfio | grep -E '^[0-9]+$' | sed 's|^|/dev/vfio/|')
  if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $f >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi
}
# committed CKPT_DIR STEP: 'yes' when step STEP holds Orbax's commit marker (commit_success.txt, written last on GCS),
# else 'no' (Codex c20261209-181249: the exact expected step, and _CHECKPOINT_METADATA alone is not a commit)
committed() {
  if gcloud storage ls "$1/$2/commit_success.txt" > /dev/null 2>&1; then echo yes; else echo no; fi
}
sft_line=skipped; sft_ok=1; rl_line=skipped; rl_ok=1; upd=skipped

if want sft; then
  echo RL_PHASE=sft
  unlock
  srun=$run-sft
  rundir=$work/$srun
  mkdir -p "$rundir"
  rows=$(wc -l < "$d/data/sft.jsonl")
  summary=$prefix/sft/$srun/smoke-sft.txt
  # the E4B supervisor's train command (start_train), with this smoke's values; run_sft.py checks them against the recipe
  argv=$("$py" - "$d" "$B" "$tok" "$ckpt" "$prefix" "$srun" "$rows" <<'PY'
import json, shlex, sys
d, base, tok, ckpt, prefix, srun, rows = sys.argv[1:]
sys.path.insert(0, d)
import layouts
recipe = json.load(open(f'{d}/sft_recipe.json'))
lay = layouts.SFT_LAYOUTS['v6e-8']
mpu = recipe['global_batch_size'] // int(lay['per_device_batch_size'] * lay['devices'])
updates = int(rows) // recipe['global_batch_size'] * recipe['epochs']
override = dict(learning_rate=recipe['learning_rate'], num_epoch=recipe['epochs'], steps=updates * mpu,
                learning_rate_schedule_steps=updates, checkpoint_period=updates * mpu, gradient_clipping_threshold=0.0,
                gradient_accumulation_steps=1, ici_fsdp_parallelism=lay['ici_fsdp_parallelism'],
                ici_tensor_parallelism=lay['ici_tensor_parallelism'], per_device_batch_size=lay['per_device_batch_size'],
                tokenizer_path=tok, tokenizer_type='huggingface', chat_template_path=f'{d}/prompts/chat_template.jinja',
                hf_train_files=f'{d}/data/sft.jsonl', load_parameters_path=f'{ckpt}/0/items',
                base_output_directory=f'{prefix}/sft', run_name=srun, async_checkpointing='false', grain_worker_count=0,
                jax_cache_dir=f'{prefix}/xla-cache/sft', enable_checkpointing='true')
args = [f'{base}/src/maxtext/src/maxtext/configs/post_train/sft.yml']
args += [a for a in recipe['maxtext_args'] if a.split('=', 1)[0] not in override]
args += [f'{k}={v}' for k, v in override.items()] + lay['extra_args']
print(json.dumps(dict(updates=updates, layout=lay, args=args)))
PY
) || fail "sft launch values"
  supd=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['updates'])" "$argv")
  slay=$(python3 -c "import json,sys;print(json.dumps(json.loads(sys.argv[1])['layout']))" "$argv")
  mapfile -t sargs < <(python3 -c "import json,sys;print('\n'.join(json.loads(sys.argv[1])['args']))" "$argv")
  [ "${#sargs[@]}" -gt 10 ] && [ -n "$supd" ] || fail "sft launch values: ${#sargs[@]} args, updates '$supd'"
  sstep=$((supd * 16))   # trainer steps count microbatches: 16 per update (128 rows / 8 per microbatch)
fi
if want sft && [ "$(committed "$prefix/sft/$srun/checkpoints" "$sstep")" = yes ]; then
  # a retry after the SFT phase finished on a lost VM: tunix would restore the final step and train nothing, so reuse
  # that attempt's summary (written next to its checkpoints) instead of running it again
  sft_line="$(gcloud storage cat "$summary" 2>/dev/null | head -c 400)"
  [ -n "$sft_line" ] || sft_line="ok ckpt=$sstep committed by an earlier attempt (its measurements were not saved)"
  sft_line="$sft_line [earlier attempt]"
  echo "SMOKE_SFT $sft_line"
elif want sft; then
  HOME=$HOME PYTHONUNBUFFERED=1 JAX_PLATFORMS=tpu NEW_MODEL_DESIGN=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTHONPATH=$d WANDB_MODE=offline WANDB_SILENT=true WANDB_DIR=$rundir \
  SFT_WANDB_PROJECT=qwen35-v6e8-fit SFT_RUN_NAME=$srun SFT_DATA=$d/data/sft.jsonl SFT_RUN_DIR=$rundir SFT_LR=3e-5 \
  SFT_EPOCHS=1 SFT_TRAIN_ROWS=$rows SFT_LAYOUT=$slay SFT_CHECKPOINT_EVERY=$supd SFT_KEEP=1 SFT_SAVE_STEPS= \
  SFT_MAXTEXT_OVERRIDES='{}' SFT_RECIPE_PATH=$d/sft_recipe.json SFT_WORKER=0 SFT_MODEL_NAME=$model \
  SFT_EOS_ID=$eos_id SFT_BOS_ID=none \
    "$py" -u "$d/sft_smoke.py" "${sargs[@]}" > "$work/$srun.log" 2>&1; src=$?
  last=$(grep -aE '^QWEN_SMOKE sft ' "$work/$srun.log" | tail -n 1)
  times=$(grep -aoE 'update_s=[0-9.]+s' "$work/$srun.log" | cut -d= -f2 | tr '\n' ' ')
  peak=$(grep -aoE 'peak_hbm_max=[0-9.]+GiB limit=[0-9.]+GiB' <<< "$last")
  done_upd=$(grep -aoE '^QWEN_SMOKE sft update=[0-9]+' "$work/$srun.log" | tail -n 1 | grep -oE '[0-9]+$')
  if [ "$src" -eq 0 ] && [ "${done_upd:-0}" = "$supd" ]; then
    if [ "$(committed "$prefix/sft/$srun/checkpoints" "$sstep")" = yes ]; then
      sft_line="ok updates=$supd ${peak:-peak?} update_s=[${times% }] ckpt=$sstep committed"
      echo "$sft_line" | gcloud storage cp - "$summary" > /dev/null 2>&1 || true
    else
      sft_ok=0; sft_line="ok updates=$supd ${peak:-peak?} update_s=[${times% }] but no commit_success.txt at step $sstep"
    fi
  else
    sft_ok=0
    oom=$(grep -a -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|exceeds the|Attempting to reserve' "$work/$srun.log" | LC_ALL=C tr -cd '\40-\176' | cut -c1-260)
    err=$(grep -aE 'Error|error' "$work/$srun.log" | tail -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-200)
    sft_line="fail rc=$src updates=${done_upd:-0}/$supd ${peak:-} ${oom:-$err}"
  fi
  echo "SMOKE_SFT $sft_line"
fi

if want rl; then
  echo RL_PHASE=rl
  unlock
  values=$(python3 -c "import json,sys;print(json.dumps(dict(TOKENIZER=sys.argv[1], BASE_CKPT=sys.argv[2] + '/0/items', PROMPTS=sys.argv[3], DATA=sys.argv[4], RLDIR=sys.argv[5], NUM_BATCHES=sys.argv[6], MAX_TARGET=sys.argv[9], OUTPUT=sys.argv[10] + '/rl', RUN_NAME=sys.argv[8], BUCKET=sys.argv[7])))" \
    "$tok" "$ckpt" "$d/prompts" "$d/data/train.parquet" "$d" "$nb" "$bucket" "$run" "$maxlen" "$prefix") || fail "rl launch values"
  xla_cache=$prefix/xla-cache/rl
  OLMICRO_RL_RECIPE=$d/recipe.yml OLMICRO_RL_VALUES=$values OLMICRO_RL_LAYOUT=$layout OLMICRO_RL_RUN_DIR=$work/$run \
  OLMICRO_PROMPTS_DIR=$d/prompts OLMICRO_MAXTEXT=$B/src/maxtext WANDB_MODE=offline WANDB_DIR=$work/$run \
  M_JAX_CACHE_DIR=$xla_cache VLLM_XLA_CACHE_PATH=$xla_cache \
  TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 \
    "$py" -u "$d/entry.py" > "$work/$run.log" 2>&1; rrc=$?
  peak=$(grep -aoE '^QWEN_SMOKE peak_hbm max=[0-9.]+GiB limit=[0-9.]+GiB' "$work/$run.log" | tail -n 1 | cut -d' ' -f3-)
  gen=$(grep -aoE '^QWEN_SMOKE time generate [0-9.]+s' "$work/$run.log" | awk '{print $4}' | tr '\n' ' ')
  updt=$(grep -aoE '^QWEN_SMOKE time update_actor [0-9.]+s' "$work/$run.log" | awk '{print $4}' | tr '\n' ' ')
  wall=$(grep -aoE '^QWEN_SMOKE train_rl_wall [0-9.]+s' "$work/$run.log" | tail -n 1 | awk '{print $3}')
  upd=$(grep -oE '^OLMICRO_RL_UPDATES -?[0-9]+' "$work/$run.log" | tail -n 1 | cut -d' ' -f2)
  if [ "$rrc" -eq 0 ] && [ "${upd:-}" = "$nb" ]; then
    rl_line="ok updates=$upd max_target=$maxlen ${peak:-peak?} generate_s=[${gen% }] update_s=[${updt% }] wall=${wall:-?}"
    if [ "$(committed "$prefix/rl/$run/checkpoints/actor" "$nb")" = yes ]; then rl_line="$rl_line ckpt=$nb committed"
    else rl_ok=0; rl_line="$rl_line but no commit_success.txt at actor step $nb"; fi
  else
    rl_ok=0
    # a few diagnostic lines for the controller (rl_host.sh of the OLMicro-1.4B smoke): how far it got, the first
    # allocation failure with its sizes, vLLM's cache handling, and XLA's largest allocations for the failing program
    echo "RL_DIAG markers: $(grep -oE 'OLMICRO_RL[A-Z_]*|QWEN_SMOKE time [a-z_]+|Successfully applied KVCacheManager patch|Actor Training|Rollout|step [0-9]+' "$work/$run.log" | sort | uniq -c | tr '\n' ' ' | cut -c1-400)"
    echo "RL_DIAG oom: $(grep -a -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|Allocator|exceeds the|Attempting to reserve' "$work/$run.log" | cut -c1-500)"
    echo "RL_DIAG kv: $(grep -aE 'OLMICRO_RL (kv|mem|can_enable|rollout)|Deleting kv-cache|KV cache delete complete|No KV cache to delete' "$work/$run.log" | tail -n 6 | LC_ALL=C tr -cd '\12\40-\176' | sed -E 's/.*(OLMICRO_RL|Deleting kv-cache|KV cache delete complete|No KV cache to delete)/\1/' | LC_ALL=C cut -c1-220 | tr '\n' ' ')"
    echo "RL_DIAG hbm: $(grep -aoE 'hbm=\[[^]]*\]|Total hbm[^,]*|HBM[^,]{0,80}' "$work/$run.log" | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
    alloc=$({ for lf in "$work/$run.log" $(find /tmp/tpu_logs -maxdepth 1 -name 'tpu_driver*.INFO*' -newer "$work/tokenizer-check.log" 2>/dev/null); do
                [ -f "$lf" ] && LC_ALL=C cut -c1-400 "$lf" | awk '/Program hbm requirement|Largest program allocations/ && !s {s=NR} s && NR >= s + 120 {exit} s'; done; true; } \
      | grep -aE 'Size:|Shape:|op_name|XLA label|Program hbm|HLO temp|Total hbm|program |arguments ' \
      | sed -E 's/source_file=[^ ]*//; s/source_line=[0-9]+//; s/[[:space:]]+/ /g' | head -n 80 | tr '\n' '|' | LC_ALL=C cut -c1-1600)
    echo "RL_DIAG alloc: ${alloc:-no allocation report found}"
    echo "RL_DIAG ctx: $(grep -a -A14 -m1 'RESOURCE_EXHAUSTED' "$work/$run.log" | LC_ALL=C cut -c1-300 | grep -avE '^ *File |^Traceback|^ +[a-z_]+\(' | tr '\n' '|' | sed -E 's/[[:space:]]+/ /g' | LC_ALL=C cut -c1-800)"
    err=$(grep -aE 'Error|error' "$work/$run.log" | tail -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-200)
    rl_line="fail rc=$rrc updates=${upd:-unknown}/$nb max_target=$maxlen ${peak:-} generate_s=[${gen% }] $err"
  fi
  echo "SMOKE_RL $rl_line"
fi

if [ "$sft_ok" = 1 ] && [ "$rl_ok" = 1 ]; then
  echo "RL_DONE run=$run updates=$upd sft=$sft_line rl=$rl_line" | LC_ALL=C cut -c1-600
else
  fail "sft=$(cut -c1-250 <<< "$sft_line") rl=$(cut -c1-300 <<< "$rl_line")"
fi
