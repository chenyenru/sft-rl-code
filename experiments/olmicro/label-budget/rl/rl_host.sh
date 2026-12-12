#!/usr/bin/env bash
# One OLMicro RL attempt on a TPU VM set up by tpu-parity's host_setup.sh (base + vllm, in ~/olmicro-parity):
# tokenizer files from Hugging Face (read-only), the base checkpoint in this region's bucket (prepare_base.sh,
# create-once), then entry.py -> MaxText train_rl. A rerun with the same RUN_NAME resumes from its latest checkpoint.
# Prints RL_PHASE=... lines and ends with RL_DONE (or RL_FAIL <why>).
# Multi-host (HOSTS > 1, e.g. v6e-32 = 8 workers): every worker runs this script at once (remote.sh rl with
# OLMICRO_HOSTS); each checks its chip count against the layout, and a worker that finds the base conversion locked by
# another worker waits for it instead of failing.
#   rl_host.sh STAGED_DIR    env: BUCKET RUN_NAME NUM_BATCHES REVISION LAYOUT MAX_TARGET [HOSTS, default 1]
set -Euo pipefail
unset WANDB_API_KEY wk   # no inherited W&B key reaches any step; the W&B block below sets one for the trainer only
d=${1:?staged dir}
B=${OLMICRO_BASE:-$HOME/olmicro-parity}
py=$B/rt/venv/bin/python
bucket=${BUCKET:?}; run=${RUN_NAME:?}; nb=${NUM_BATCHES:?}; rev=${REVISION:?}; layout=${LAYOUT:?}; maxlen=${MAX_TARGET:?}
hosts=${HOSTS:-1}
work=$B/work/rl
mkdir -p "$work"
fail() { echo "RL_FAIL $*"; exit 1; }
echo RL_PHASE=check
if [ "$hosts" -gt 1 ]; then
  want=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import layouts; l = layouts.LAYOUTS[sys.argv[2]]; print(l['hosts'], l['devices'] // l['hosts'])" "$d" "$layout") \
    || fail "no layout $layout"
  have="$hosts $(ls /dev/vfio | grep -cE '^[0-9]+$')"
  [ "$want" = "$have" ] || fail "layout $layout wants hosts/local chips $want, this worker has $have"
fi
# the staged MaxText tree must be the fork commit with the olmicro-2.7b preset (an older parity bundle passes staging)
JAX_PLATFORMS=cpu "$py" -c "from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS as H; assert 'olmicro-2.7b' in H" \
  || fail "MaxText tree without the olmicro-2.7b preset (stage the 543a9ca8 bundle)"
echo RL_PHASE=tokenizer
tok=$work/tokenizer-$rev
"$py" -c "from huggingface_hub import snapshot_download as s; s('allenai/olmicro-2.7b-base', revision='$rev', local_dir='$tok', allow_patterns=['tokenizer.json', 'tokenizer_config.json', 'config.json'], token=False)" \
  || fail tokenizer
echo RL_PHASE=base
ckpt=gs://$bucket/afterpretraining/olmicro-2.7b/base-maxtext-${rev:0:8}-unscanned
tries=2; [ "$hosts" -gt 1 ] && tries=90   # multi-host: up to ~90 min waiting for the worker that holds the lock
for attempt in $(seq "$tries"); do   # a removed stale lock exits 3 asking for a retry
  RUNTIME=$B/rt CKPT_PREFIX=$ckpt MODEL_REVISION=$rev MAXTEXT=$B/src/maxtext CONVERTER=$d/convert_base.py \
    bash "$d/prepare_base.sh" > "$work/prepare-base.log" 2>&1; prc=$?   # exit 3 = stale lock removed; the log decides
  grep -q 'stale lock .* removed; retry' "$work/prepare-base.log" && continue
  # multi-host: exit 3 is a lock held (or a stale lock another worker deleted first): wait for whoever converts
  if [ "$hosts" -gt 1 ] && [ "$prc" -eq 3 ]; then sleep 60; continue; fi
  break
done
grep -q '^CONVERT_READY' "$work/prepare-base.log" || fail "base: $(tail -n 2 "$work/prepare-base.log" | tr '\n' ' ')"
echo RL_PHASE=train
values=$(python3 -c "import json,sys;print(json.dumps(dict(TOKENIZER=sys.argv[1], BASE_CKPT=sys.argv[2] + '/0/items', PROMPTS=sys.argv[3], DATA=sys.argv[4], RLDIR=sys.argv[5], NUM_BATCHES=sys.argv[6], MAX_TARGET=sys.argv[9], OUTPUT='gs://' + sys.argv[7] + '/olmicro-label-budget/rl', RUN_NAME=sys.argv[8], BUCKET=sys.argv[7])))" \
  "$tok" "$ckpt" "$d/prompts" "$d/data/train.parquet" "$d" "$nb" "$bucket" "$run" "$maxlen")
f=$(ls /dev/vfio | grep -E '^[0-9]+$' | sed 's|^|/dev/vfio/|')
if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $f >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi
# one compile cache in this region's bucket for MaxText (M_JAX_CACHE_DIR) and vLLM (VLLM_XLA_CACHE_PATH): both set the same
# process-wide JAX option, so they share one path; a new spot slice of the same layout skips recompiling (user 2026-12-06)
xla_cache=gs://$bucket/olmicro-label-budget/xla-cache/rl
# W&B online when this host can read the key object (user 2026-12-12 'in the future i want wandb logging'; Secret Manager
# cannot be enabled on vision-mix, so 'Key file in each bucket'): olmicro-secrets/wandb-api-key in this run's own regional
# bucket, uploaded by the user (this script never writes it). The key stays in an unexported shell variable and is passed
# to the trainer's environment only (not to other commands, not to a file, a command line or the log); tracing and gcloud
# HTTP logging are off for the read, and any inherited key (or wk) is cleared so offline mode carries none. Console
# capture, system stats, host metadata and the package list are off, so W&B gets the metrics plus the run's identity (it
# still sends the hostname). W&B init waits at most ~60 s for the server, ~90 s in all (tunix then runs without its W&B
# backend). One W&B run per experiment run (WANDB_RUN_ID from the run name, resume allow): relaunches continue it, and
# steps replayed after a resume appear twice there (entry.py DurableMetrics keeps one object per launch and step).
# Without the object (not uploaded, no access, timeout), offline as before. Only this region's bucket is read (no
# override, so never across regions). Codex c20261212-050251, -050801, -051538.
{ set +x; } 2> /dev/null
unset WANDB_API_KEY wk
wandb_mode=offline wk=''
wandb_key_uri=gs://$bucket/olmicro-secrets/wandb-api-key
if wk=$(CLOUDSDK_CORE_LOG_HTTP=false timeout -k 10 60 gcloud storage cat "$wandb_key_uri" 2> /dev/null < /dev/null \
          | tr -d '[:space:]') && [ -n "$wk" ]; then
  wandb_mode=online
else
  wk=''
fi
export WANDB_RUN_ID=$(printf %s "$run" | tr -c 'A-Za-z0-9_-' '-' | cut -c1-120) WANDB_RESUME=allow WANDB_INIT_TIMEOUT=60
export WANDB_CONSOLE=off WANDB_X_DISABLE_STATS=true WANDB__DISABLE_STATS=true WANDB__DISABLE_META=true \
  WANDB__SAVE_REQUIREMENTS=false
echo "OLMICRO_RL wandb $wandb_mode run_id=$WANDB_RUN_ID"
WANDB_API_KEY="$wk" OLMICRO_RL_RECIPE=$d/recipe.yml OLMICRO_RL_VALUES=$values OLMICRO_RL_LAYOUT=$layout OLMICRO_RL_RUN_DIR=$work/$run \
OLMICRO_PROMPTS_DIR=$d/prompts OLMICRO_MAXTEXT=$B/src/maxtext WANDB_MODE=$wandb_mode WANDB_DIR=$work/$run \
M_JAX_CACHE_DIR=$xla_cache VLLM_XLA_CACHE_PATH=$xla_cache \
TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 \
  "$py" -u "$d/entry.py" > "$work/$run.log" 2>&1 || {
    # a few diagnostic lines for the controller: how far it got, and the first allocation failure with its sizes
    echo "RL_DIAG markers: $(grep -oE 'OLMICRO_RL[A-Z_]*|Successfully applied KVCacheManager patch|Actor Training|Rollout|step [0-9]+' "$work/$run.log" | sort | uniq -c | tr '\n' ' ' | cut -c1-400)"
    echo "RL_DIAG oom: $(grep -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|Allocator|exceeds the' "$work/$run.log" | cut -c1-500)"
    echo "RL_DIAG kv: $(grep -E 'OLMICRO_RL (kv|mem|can_enable)|Deleting kv-cache|KV cache delete complete|No KV cache to delete' "$work/$run.log" | tail -n 6 | LC_ALL=C tr -cd '\12\40-\176' | sed -E 's/.*(OLMICRO_RL|Deleting kv-cache|KV cache delete complete|No KV cache to delete)/\1/' | LC_ALL=C cut -c1-220 | tr '\n' ' ')"
    echo "RL_DIAG hbm: $(grep -oE 'hbm=\[[^]]*\]|Total hbm[^,]*|HBM[^,]{0,80}' "$work/$run.log" | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
    fail "train: $(grep -E 'Error|error' "$work/$run.log" | tail -n 1 | cut -c1-200)"; }
echo "RL_DONE run=$run $(grep -c 'OLMICRO_RL_CONFIG_OK' "$work/$run.log") config-ok"
