#!/usr/bin/env bash
# One OLMicro-1.4B RL-Zero attempt on a TPU VM set up by tpu-parity's host_setup.sh (base + vllm, in
# ~/olmicro-parity): label-budget/rl/rl_host.sh for allenai/olmicro-1.4b-base on the 60K pool. Steps: check the VM's
# zone and bucket; tokenizer files from Hugging Face read-only (no token; nothing is uploaded); the base checkpoint in
# this region's bucket (prepare_base.sh, create-once); the port gate (gate14.py: preset checkpoint vs the HF plugin, fp32
# logits; once per VM and staged code; it passes or the attempt fails); then entry.py -> MaxText train_rl. A rerun with
# the same RUN_NAME resumes from its latest checkpoint. Prints RL_PHASE=... lines and ends with RL_DONE run=RUN
# updates=N (only when the actor reached NUM_BATCHES updates) or RL_FAIL <why>.
# Regions: europe-west4 (v6e-8, one host) and, since 2026-12-06, us-central1 (v6e-32 / v6e-64, 8 / 16 workers). Each
# region converts its own base into its own bucket; nothing crosses regions. Multi-host (HOSTS > 1): every worker runs
# this script at once (remote_rl.sh rl with OLMICRO_HOSTS), checks its chip count against the layout, waits for whichever
# worker holds the base-conversion lock (as label-budget/rl/rl_host.sh), and runs the port gate on its own chip 0.
#   rl_host.sh STAGED_DIR    env: BUCKET RUN_NAME NUM_BATCHES LAYOUT MAX_TARGET [HOSTS, default 1]
set -Euo pipefail
d=${1:?staged dir}
B=${OLMICRO_BASE:-$HOME/olmicro-parity}
py=$B/rt/venv/bin/python
bucket=${BUCKET:?}; run=${RUN_NAME:?}; nb=${NUM_BATCHES:?}; layout=${LAYOUT:?}; maxlen=${MAX_TARGET:?}
hosts=${HOSTS:-1}
[[ $hosts =~ ^[1-9][0-9]*$ ]] || { echo "RL_FAIL bad HOSTS=$hosts"; exit 1; }
repo=allenai/olmicro-1.4b-base
rev=fa0993b51e6b1d0152332f4988edb7ddf9c66aeb
model=olmicro-1.4b
work=$B/work/rl14
mkdir -p "$work"
fail() { echo "RL_FAIL $*"; exit 1; }
echo RL_PHASE=check
# the bucket must be this VM's own region's, checked here too (not only by the controller's launcher), before any
# Cloud Storage call: europe-west4 uses rebecca_europe_west4, us-central1 rebecca_central1
zone=$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) \
  || fail "cannot read this VM's zone from the metadata server"
zone=${zone##*/}
case $zone in europe-west4-*) [ "$bucket" = rebecca_europe_west4 ] || fail "bucket $bucket is not europe-west4's";;
  us-central1-*) [ "$bucket" = rebecca_central1 ] || fail "bucket $bucket is not us-central1's";;
  *) fail "this VM is in $zone; the OLMicro-1.4B RL-Zero runs in europe-west4 or us-central1 only";; esac
# hosts and chips on this worker: the layout's worker count must be HOSTS, and its devices per worker this VM's chips
want=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import layouts; l = layouts.LAYOUTS[sys.argv[2]]; print(l['hosts'], l['devices'] // l['hosts'])" "$d" "$layout") \
  || fail "no layout $layout"
have="$hosts $(ls /dev/vfio | grep -cE '^[0-9]+$')"
[ "$want" = "$have" ] || fail "layout $layout wants hosts/local chips $want, this worker has $have"
# the staged MaxText tree must carry the olmicro-1.4b preset (an older bundle passes staging)
JAX_PLATFORMS=cpu "$py" -c "from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS as H; assert '$model' in H" \
  || fail "MaxText tree without the $model preset (stage the olmicro14b-rl bundle)"
echo RL_PHASE=tokenizer
tok=$work/tokenizer-$rev
"$py" -c "from huggingface_hub import snapshot_download as s; s('$repo', revision='$rev', local_dir='$tok', allow_patterns=['tokenizer.json', 'tokenizer_config.json', 'config.json'], token=False)" \
  || fail tokenizer
# the tokenizer files training uses: allenai/olmicro-1.4b-base @ fa0993b5 (their SHA256SUMS entries)
printf '%s  %s\n' 18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300 "$tok/tokenizer.json" \
  2317ca4e61ec1f0d8b0f578cbf621ed6aa42e3299f538a58a67e1a89dd32ab04 "$tok/tokenizer_config.json" | sha256sum --check --quiet \
  || fail "tokenizer files are not olmicro-1.4b-base @ ${rev:0:8}"
echo RL_PHASE=base
ckpt=gs://$bucket/afterpretraining/$model/base-maxtext-${rev:0:8}-unscanned
tries=2; [ "$hosts" -gt 1 ] && tries=90   # multi-host: up to ~90 min waiting for the worker that holds the lock
for attempt in $(seq "$tries"); do   # a removed stale lock exits 3 asking for a retry
  RUNTIME=$B/rt CKPT_PREFIX=$ckpt MODEL_REPO=$repo MODEL_NAME=$model MODEL_REVISION=$rev MAXTEXT=$B/src/maxtext \
    CONVERTER=$d/convert_base.py bash "$d/prepare_base.sh" > "$work/prepare-base.log" 2>&1; prc=$?
  grep -q 'stale lock .* removed; retry' "$work/prepare-base.log" && continue
  # multi-host: exit 3 is a lock held (or a stale lock another worker deleted first): wait for whoever converts
  if [ "$hosts" -gt 1 ] && [ "$prc" -eq 3 ]; then sleep 60; continue; fi
  break
done
grep -q '^CONVERT_READY' "$work/prepare-base.log" || fail "base: $(tail -n 2 "$work/prepare-base.log" | tr '\n' ' ')"
f=$(ls /dev/vfio | grep -E '^[0-9]+$' | sed 's|^|/dev/vfio/|')
if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $f >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi
echo RL_PHASE=gate
if [ "$hosts" -gt 1 ]; then
  # multi-host: no gate. Workers would leave their gates at different times and the early ones could time out in
  # jax.distributed.initialize (600 s), and a one-chip JAX process on a pod-slice worker is unverified (Codex
  # c20261206-065352). The port passed this gate on the europe-west4 v6e-8 on 2026-12-06 (top-1 1.0, mean KL -2.7e-9,
  # max KL 4.1e-7) with the same olmicro14b-rl bundle (preset) and convert_base.py; this region's conversion itself is
  # not gated.
  # gate.log still marks this attempt's start for the failure readout's TPU-log cutoff (find -newer)
  echo "gate skipped on multi-host $(date -u +%FT%TZ)" > "$work/gate.log"
  echo "RL_PHASE=gate-skip multi-host: passed on the europe-west4 v6e-8 with the same preset and converter"
else
# every attempt (a few minutes on one chip; the HF snapshot is reused on the same VM): no pass is carried over, so a new
# runtime, bundle or checkpoint is always the one gated (Codex c20261205-213217)
rm -f "$work/gate/gate14.json"
OLMICRO_MAXTEXT=$B/src/maxtext TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  "$py" -u "$d/gate14.py" all "$work/gate" --maxtext "$B/src/maxtext" --ckpt "$ckpt/0/items" > "$work/gate.log" 2>&1 \
  || fail "gate: $(grep -E 'GATE_FAIL|Error' "$work/gate.log" | tail -n 1 | cut -c1-300)"
gate=$(grep -E '^GATE ' "$work/gate.log" | tail -n 1)
[ -n "$gate" ] || fail "gate printed no GATE line"
echo "RL_PHASE=gate-pass $gate"
fi
echo RL_PHASE=train
values=$(python3 -c "import json,sys;print(json.dumps(dict(TOKENIZER=sys.argv[1], BASE_CKPT=sys.argv[2] + '/0/items', PROMPTS=sys.argv[3], DATA=sys.argv[4], RLDIR=sys.argv[5], NUM_BATCHES=sys.argv[6], MAX_TARGET=sys.argv[9], OUTPUT='gs://' + sys.argv[7] + '/olmicro-rlzero-1.4b/rl', RUN_NAME=sys.argv[8], BUCKET=sys.argv[7])))" \
  "$tok" "$ckpt" "$d/prompts" "$d/data/train.parquet" "$d" "$nb" "$bucket" "$run" "$maxlen") || fail "launch values"
# one compile cache in this region's bucket for MaxText (M_JAX_CACHE_DIR) and vLLM (VLLM_XLA_CACHE_PATH), as the 2.7B
# rl_host.sh: both set the same process-wide JAX option, so they share one path; a later spot slice skips recompiling
xla_cache=gs://$bucket/olmicro-rlzero-1.4b/xla-cache/rl
OLMICRO_RL_RECIPE=$d/recipe.yml OLMICRO_RL_VALUES=$values OLMICRO_RL_LAYOUT=$layout OLMICRO_RL_RUN_DIR=$work/$run \
OLMICRO_PROMPTS_DIR=$d/prompts OLMICRO_MAXTEXT=$B/src/maxtext WANDB_MODE=offline WANDB_DIR=$work/$run \
M_JAX_CACHE_DIR=$xla_cache VLLM_XLA_CACHE_PATH=$xla_cache \
TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 \
  "$py" -u "$d/entry.py" > "$work/$run.log" 2>&1 || {
    # a few diagnostic lines for the controller: how far it got, and the first allocation failure with its sizes
    echo "RL_DIAG markers: $(grep -oE 'OLMICRO_RL[A-Z_]*|Successfully applied KVCacheManager patch|Actor Training|Rollout|step [0-9]+' "$work/$run.log" | sort | uniq -c | tr '\n' ' ' | cut -c1-400)"
    echo "RL_DIAG oom: $(grep -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|Allocator|exceeds the' "$work/$run.log" | cut -c1-500)"
    echo "RL_DIAG kv: $(grep -E 'OLMICRO_RL (kv|mem|can_enable|rollout)|Deleting kv-cache|KV cache delete complete|No KV cache to delete' "$work/$run.log" | tail -n 6 | LC_ALL=C tr -cd '\12\40-\176' | sed -E 's/.*(OLMICRO_RL|Deleting kv-cache|KV cache delete complete|No KV cache to delete)/\1/' | LC_ALL=C cut -c1-220 | tr '\n' ' ')"
    echo "RL_DIAG hbm: $(grep -oE 'hbm=\[[^]]*\]|Total hbm[^,]*|HBM[^,]{0,80}' "$work/$run.log" | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
    # XLA's memory report for the failing program (largest allocations: size, shape, op), from the run log or the TPU
    # runtime's logs, compacted to one line for the controller (the 1.4B update needs ~27 GB that does not scale with
    # the sequence length; this finds which buffers)
    # TPU runtime logs only from this attempt (newer than its gate log); awk stops after its window; lines cut early
    alloc=$({ for lf in "$work/$run.log" $(find /tmp/tpu_logs -maxdepth 1 -name 'tpu_driver*.INFO*' -newer "$work/gate.log" 2>/dev/null); do
                [ -f "$lf" ] && LC_ALL=C cut -c1-400 "$lf" | awk '/Program hbm requirement|Largest program allocations/ && !s {s=NR} s && NR >= s + 120 {exit} s'; done; true; } \
      | grep -aE 'Size:|Shape:|op_name|XLA label|Program hbm|HLO temp|Total hbm|program |arguments ' \
      | sed -E 's/source_file=[^ ]*//; s/source_line=[0-9]+//; s/[[:space:]]+/ /g' | head -n 80 | tr '\n' '|' | LC_ALL=C cut -c1-1600)
    echo "RL_DIAG alloc: ${alloc:-no allocation report found}"
    echo "RL_DIAG ctx: $(grep -a -A14 -m1 'RESOURCE_EXHAUSTED' "$work/$run.log" | LC_ALL=C cut -c1-300 | grep -avE '^ *File |^Traceback|^ +[a-z_]+\(' | tr '\n' '|' | sed -E 's/[[:space:]]+/ /g' | LC_ALL=C cut -c1-800)"
    fail "train: $(grep -E 'Error|error' "$work/$run.log" | tail -n 1 | cut -c1-200)"; }
# a zero exit is not enough: tunix ends normally when the data runs out, so the actor's update count must reach
# NUM_BATCHES (entry.py prints it after train_rl returns; it counts restored updates too)
upd=$(grep -oE '^OLMICRO_RL_UPDATES -?[0-9]+' "$work/$run.log" | tail -n 1 | cut -d' ' -f2)
[ "${upd:-}" = "$nb" ] || fail "train ended after ${upd:-unknown} of $nb updates"
echo "RL_DONE run=$run updates=$upd $(grep -c 'OLMICRO_RL_CONFIG_OK' "$work/$run.log") config-ok"
