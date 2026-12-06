#!/usr/bin/env bash
# One Gemma 4 E4B RL-Zero attempt on every worker of a v5p slice set up by tpu-parity's host_setup.sh (base + vllm, in
# ~/olmicro-parity): checks the worker against the layout, checks the staged tokenizer files (google/gemma-4-E4B @
# 11b8250e, copied from the controller, so nothing comes from Hugging Face) and that the MaxText base checkpoint exists in
# this region's bucket (the one the E4B SFT runs load), then entry.py -> MaxText train_rl. A rerun with the same RUN_NAME
# resumes from its latest checkpoint. Prints RL_PHASE=... lines and ends with RL_DONE (or RL_FAIL <why>).
#   rl_host.sh STAGED_DIR    env: BUCKET RUN_NAME NUM_BATCHES MAX_TARGET LAYOUT HOSTS
set -Euo pipefail
d=${1:?staged dir}
B=${OLMICRO_BASE:-$HOME/olmicro-parity}
py=$B/rt/venv/bin/python
bucket=${BUCKET:?}; run=${RUN_NAME:?}; nb=${NUM_BATCHES:?}; layout=${LAYOUT:?}; maxlen=${MAX_TARGET:?}; hosts=${HOSTS:?}
work=$B/work/e4b-rlzero
mkdir -p "$work"
fail() { echo "RL_FAIL $*"; exit 1; }
echo RL_PHASE=check
want=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import layouts; l = layouts.LAYOUTS[sys.argv[2]]; print(l['hosts'], l['devices'] // l['hosts'])" "$d" "$layout") \
  || fail "no layout $layout"
have="$hosts $(ls /dev/vfio | grep -cE '^[0-9]+$')"
[ "$want" = "$have" ] || fail "layout $layout wants hosts/local chips $want, this worker has $have"
JAX_PLATFORMS=cpu "$py" -c "from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS as H; assert 'gemma4-e4b' in H" \
  || fail "MaxText tree without the gemma4-e4b preset"
echo RL_PHASE=tokenizer
tok=$d/tokenizer
echo "7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a  $tok/tokenizer.json" | sha256sum -c --quiet \
  || fail "tokenizer.json is not google/gemma-4-E4B @ 11b8250e"
echo RL_PHASE=base
ckpt=gs://$bucket/afterpretraining/gemma4-e4b/base-maxtext-11b8250e
# one metadata listing, in the VM's own region; the checkpoint is never copied
gcloud storage ls "$ckpt/0/items/" > "$work/base-ls.txt" 2>&1 || fail "base checkpoint $ckpt/0/items not listable: $(tail -n 1 "$work/base-ls.txt")"
echo RL_PHASE=train
# JAX_CACHE: the persistent XLA compilation cache, shared by every attempt on this layout in this region's bucket (JAX
# writes entries from process 0 only and every process reads them, so a per-host ~/jax_cache would help host 0 alone
# and is lost with the VM on preemption). JAX's key covers the lowered program, compile options, XLA/LIBTPU_INIT_ARGS
# flags, the jaxlib and backend versions and the device topology; it does not cover the Python package versions or the
# libtpu binary, so the folder is versioned by a fingerprint of every installed distribution (name==version: jax, jaxlib,
# libtpu, vllm, tpu-inference, ...) plus the sha256 of the libtpu binary JAX loads (TPU_LIBRARY_PATH, else the libtpu
# package's library). Patched source trees with an unchanged version are not in the fingerprint: change CACHE_VERSION
# when a runtime patch could change native behaviour without changing the lowered program. use_cache=0 (this file is
# staged from the controller tree at every attempt) runs without the persistent cache; entry.py then disables it
# everywhere. A fingerprint failure also runs without the cache rather than failing the attempt.
CACHE_VERSION=1
use_cache=1
cache_tag=""
if [ "$use_cache" = 1 ]; then
  rt=$(timeout 300 "$py" -c '
import hashlib, importlib.metadata as m, os
rows = []
for d in m.distributions():
    md = d.metadata
    name, version = md.get("Name"), md.get("Version")
    if not name or not version:
        raise SystemExit("distribution without name/version at %s" % getattr(d, "_path", "?"))
    rows.append("%s==%s" % (name.lower(), version))
lib = os.environ.get("TPU_LIBRARY_PATH")
if not lib or not os.path.isfile(lib):   # JAX 0.11 falls back to the packaged libtpu when the override is not a file
    import libtpu
    lib = libtpu.get_library_path()
h = hashlib.sha256()
with open(lib, "rb") as f:
    for block in iter(lambda: f.read(1 << 24), b""):
        h.update(block)
rows.append("libtpu-binary=" + h.hexdigest())
print(hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()[:12])
' 2> "$work/cache-fingerprint.err")
  rt_rc=$?
  if [ "$rt_rc" = 0 ] && [[ $rt =~ ^[0-9a-f]{12}$ ]]; then
    cache_tag="v$CACHE_VERSION-rt$rt/$layout"
  else
    echo "RL_WARN compile cache off: runtime fingerprint failed (rc $rt_rc): $(tail -n 1 "$work/cache-fingerprint.err" | cut -c1-200)"
  fi
fi
values=$(python3 -c "import json,sys;print(json.dumps(dict(TOKENIZER=sys.argv[1], BASE_CKPT=sys.argv[2] + '/0/items', PROMPTS=sys.argv[3], DATA=sys.argv[4], RLDIR=sys.argv[5], NUM_BATCHES=sys.argv[6], MAX_TARGET=sys.argv[9], OUTPUT='gs://' + sys.argv[7] + '/gemma4-e4b-openr1-sftrl/rl-zero', RUN_NAME=sys.argv[8], BUCKET=sys.argv[7], JAX_CACHE=('gs://' + sys.argv[7] + '/gemma4-e4b-openr1-sftrl/rl-zero/jax-cache/' + sys.argv[10]) if sys.argv[10] else '')))" \
  "$tok" "$ckpt" "$d/prompts" "$d/data/train.parquet" "$d" "$nb" "$bucket" "$run" "$maxlen" "$cache_tag") \
  || fail "launch values"
echo "RL_PHASE=cache ${cache_tag:-off}"
f=$(ls /dev/vfio | grep -E '^[0-9]+$' | sed 's|^|/dev/vfio/|')
if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $f >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi
# process_data.py and reward.py find data/prompts at parents[4] of their own path; the staged copy has it at $d/prompts
E4B_RL_RECIPE=$d/recipe.yml E4B_RL_VALUES=$values E4B_RL_LAYOUT=$layout E4B_RL_RUN_DIR=$work/$run \
PYTHONPATH=$d/prompts WANDB_MODE=offline WANDB_DIR=$work/$run TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu,cpu \
PYTHONUNBUFFERED=1 "$py" -u "$d/entry.py" > "$work/$run.log" 2>&1 || {
    # a few diagnostic lines for the controller: how far it got, and the first allocation failure with its sizes
    echo "RL_DIAG markers: $(grep -oE 'E4B_RL[A-Z_]*|Actor Training|Rollout|step [0-9]+' "$work/$run.log" | sort | uniq -c | tr '\n' ' ' | cut -c1-400)"
    echo "RL_DIAG trace: $(grep -E 'E4B_RL_TRACE' "$work/$run.log" | tail -n 3 | tr '\n' ' ' | cut -c1-300)"
    echo "RL_DIAG halt: $(grep -h -m1 -E 'Core halted unexpectedly|Halt is unexpected' /tmp/tpu_logs/tpu_driver*ERROR* 2>/dev/null | cut -c1-200)"
    echo "RL_DIAG oom:$(grep -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|Allocator|exceeds the' "$work/$run.log" | cut -c1-500)"
    echo "RL_DIAG hbm: $(grep -oE 'hbm=\[[^]]*\]|Total hbm[^,]*|HBM[^,]{0,80}' "$work/$run.log" | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
    fail "train: $(grep -E 'Error|error' "$work/$run.log" | tail -n 1 | cut -c1-200)"; }
echo "RL_DONE run=$run $(grep -c 'E4B_RL_CONFIG_OK' "$work/$run.log") config-ok"
