#!/usr/bin/env bash
# One Gemma 4 26B Vero RL attempt (with images) on every worker of a v5p-32 set up by tpu-parity's host_setup.sh (base +
# vllm, in ~/olmicro-parity) from a bundle built by build_bundle.sh: checks the worker against the layout, the fork
# trees for the RL image code, the staged tokenizer and Hugging Face config (google/gemma-4-26B-A4B @ 24548b62, copied
# from the controller), the base checkpoint and the RL pool in this region's bucket, copies the pool onto this worker
# (in region), then entry.py -> MaxText train_rl. A rerun with the same RUN_NAME resumes from its latest checkpoint.
# Prints RL_PHASE=... lines and ends with RL_DONE (or RL_FAIL <why>). Not run on a TPU yet.
#   rl_host.sh STAGED_DIR    env: BUCKET RUN_NAME NUM_BATCHES MAX_TARGET LAYOUT HOSTS DOMAIN BASE_MARKER POOL
set -Euo pipefail
d=${1:?staged dir}
B=${OLMICRO_BASE:-$HOME/olmicro-parity}
py=$B/rt/venv/bin/python
bucket=${BUCKET:?}; run=${RUN_NAME:?}; nb=${NUM_BATCHES:?}; layout=${LAYOUT:?}; maxlen=${MAX_TARGET:?}; hosts=${HOSTS:?}
domain=${DOMAIN:?}; marker=${BASE_MARKER:?}; pool=${POOL:?}
work=$B/work/vero-rl
mkdir -p "$work"
fail() { echo "RL_FAIL $*"; exit 1; }
echo RL_PHASE=check
want=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import layouts; l = layouts.LAYOUTS[sys.argv[2]]; print(l['hosts'], l['devices'] // l['hosts'], layouts.max_target(sys.argv[3]), layouts.PROMPT_TOKENS[sys.argv[3]])" "$d" "$layout" "$domain") \
  || fail "no layout $layout or domain $domain"
read -r want_hosts want_chips want_len maxprompt <<< "$want"
have_chips=$(ls /dev/vfio | grep -cE '^[0-9]+$')
[ "$want_hosts $want_chips" = "$hosts $have_chips" ] || fail "layout $layout wants hosts/local chips $want_hosts $want_chips, this worker has $hosts $have_chips"
[ "$want_len" = "$maxlen" ] || fail "max target $maxlen is not $domain's ($want_len)"
JAX_PLATFORMS=cpu "$py" -c "
from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS as H
assert 'gemma4-26b' in H
from maxtext.multimodal import rl_images
from maxtext.integration.tunix import tunix_adapter
import inspect, dataclasses
from tunix.rl import common
assert 'images' in inspect.signature(tunix_adapter.TunixMaxTextAdapter.__call__).parameters
assert 'images' in {f.name for f in dataclasses.fields(common.TrainExample)}
" || fail "fork trees without the gemma4-26b preset or the RL image code (stage a bundle from build_bundle.sh)"
echo RL_PHASE=tokenizer
tok=$d/tokenizer
echo "12bac982b793c44b03d52a250a9f0d0b666813da566b910c24a6da0695fd11e6  $tok/tokenizer.json" | sha256sum -c --quiet \
  || fail "tokenizer.json is not google/gemma-4-26B-A4B @ 24548b62"
echo RL_PHASE=base
zone=$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) \
  || fail "cannot read this VM's zone from the metadata server"
zone=${zone##*/}
case $zone in us-east5-*) want_bucket=rebecca_east5;; *) fail "this VM is in $zone; Vero RL runs in us-east5";; esac
[ "$bucket" = "$want_bucket" ] || fail "bucket $bucket is not $zone's ($want_bucket)"
case $marker in gs://$bucket/*/CONVERTED.json) ;; *) fail "base marker $marker is not a CONVERTED.json in gs://$bucket/";; esac
case $pool in gs://$bucket/*) ;; *) fail "pool $pool is not in gs://$bucket/";; esac
# The base is named by the marker stage 0 wrote beside its conversion (stage0/host/base_marker.py): it must be the
# multimodal conversion of the pinned base revision, and its checkpoint must lie under the marker's own folder. One
# small read and one metadata listing, in the VM's own region; the checkpoint is never copied.
gcloud storage cat "$marker" > "$work/CONVERTED.json" 2> "$work/base-marker.err" || fail "base marker $marker not readable: $(tail -n 1 "$work/base-marker.err" | cut -c1-200)"
ckpt=$(python3 - "$work/CONVERTED.json" "$marker" <<'PY'
import json, sys
m, marker = json.load(open(sys.argv[1])), sys.argv[2]
root = marker[:-len('/CONVERTED.json')]
items = str(m.get('items', '')).rstrip('/')
problems = []
if m.get('repo') != 'google/gemma-4-26B-A4B' or not str(m.get('revision', '')).startswith('24548b62'):
    problems.append(f"repo {m.get('repo')!r} revision {m.get('revision')!r}")
if m.get('model') != 'gemma4-26b' or m.get('use_multimodal') is not True:
    problems.append(f"model {m.get('model')!r} use_multimodal {m.get('use_multimodal')!r}")
# how it was converted: the recipe loads an unscanned multimodal checkpoint (stage 0's own check, base_marker.py,
# is stricter: it also compares the snapshot's file hashes and every conversion setting)
settings = m.get('settings') if isinstance(m.get('settings'), dict) else {}
want = {'model_name': 'gemma4-26b', 'use_multimodal': 'true', 'scan_layers': 'false'}
if any(settings.get(k) != v for k, v in want.items()):
    problems.append(f"conversion settings {({k: settings.get(k) for k in want})} are not {want}")
if not (items.startswith(root + '/') and items.endswith('/0/items')):
    problems.append(f'checkpoint {items!r} is not .../0/items under the marker')
if problems:
    sys.exit('; '.join(problems))
print(items)
PY
) || fail "base marker: not the multimodal conversion of google/gemma-4-26B-A4B @ 24548b62 (see $work/CONVERTED.json)"
gcloud storage ls "$ckpt/" > "$work/base-ls.txt" 2>&1 || fail "base checkpoint $ckpt not listable: $(tail -n 1 "$work/base-ls.txt")"
echo RL_PHASE=pool
# The RL pool (rl-*.parquet with images, and report.json with each shard's sha256) is copied from this region's bucket
# to this worker's disk once per pool path; every worker reads its own copy.
pdir=$work/pool-$(printf %s "$pool" | sha256sum | cut -c1-12)
mkdir -p "$pdir"
gcloud storage cp "$pool/report.json" "$pdir/report.json.new" > "$work/pool-cp.log" 2>&1 || fail "pool: no $pool/report.json"
if ! cmp -s "$pdir/report.json.new" "$pdir/report.json"; then
  rm -f "$pdir"/rl-*.parquet "$pdir/report.json"
  gcloud storage cp "$pool/rl-*.parquet" "$pdir/" >> "$work/pool-cp.log" 2>&1 || fail "pool: copy failed: $(tail -n 1 "$work/pool-cp.log" | cut -c1-200)"
  mv "$pdir/report.json.new" "$pdir/report.json"
fi
rows=$(python3 - "$pdir" "$domain" 2> "$work/pool-check.err" <<'PY'
import hashlib, json, pathlib, sys
root, domain = pathlib.Path(sys.argv[1]), sys.argv[2]
report = json.loads((root / 'report.json').read_text())
# the pool must be this launch's domain and nothing else (build_pool.py records the rows per domain)
want = {'chart': 'chart_ocr', 'spatial': 'spatial_action'}[domain]
if set(report.get('by_domain') or {}) != {want}:
    sys.exit(f"the pool's domains are {sorted(report.get('by_domain') or {})}, this launch is {want}")
names = {s['path'] for s in report['shards']}
if names != {p.name for p in root.glob('rl-*.parquet')}:
    sys.exit('shards on disk differ from report.json')
for s in report['shards']:
    h = hashlib.sha256()
    with open(root / s['path'], 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    if h.hexdigest() != s['sha256']:
        sys.exit(f"{s['path']}: sha256 differs from report.json")
print(report['rows'])
PY
) || { rm -f "$pdir/report.json"   # the next attempt copies the pool again instead of reusing a bad local copy
       fail "pool: $(tail -n 1 "$work/pool-check.err" | cut -c1-200)"; }
# one round is 32 prompts plus 16 replacements; the pool must hold the run's prompts and a round of replacements
[ "$rows" -ge $((nb * 32 + 16)) ] 2>/dev/null || fail "pool has $rows rows; $nb batches of 32 prompts plus replacements need at least $((nb * 32 + 16))"
echo "RL_PHASE=pool rows=$rows"
echo RL_PHASE=train
# The persistent XLA compilation cache, as in the E4B RL-Zero launcher (rl/zero/rl_host.sh has the reasoning): one
# folder per runtime fingerprint and layout in this region's bucket; a failed fingerprint runs without the cache.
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
if not lib or not os.path.isfile(lib):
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
    cache_tag="v$CACHE_VERSION-rt$rt/$layout-$domain"
  else
    echo "RL_WARN compile cache off: runtime fingerprint failed (rc $rt_rc): $(tail -n 1 "$work/cache-fingerprint.err" | cut -c1-200)"
  fi
fi
out=gs://$bucket/gemma4-26b-vero-chart-spatial/rl-zero-$domain
values=$(python3 -c "import json,sys;a=sys.argv;print(json.dumps(dict(TOKENIZER=a[1], BASE_CKPT=a[2], PROMPTS=a[3], DATA=a[4], RLDIR=a[5], NUM_BATCHES=a[6], MAX_PROMPT=a[7], MAX_TARGET=a[8], OUTPUT=a[9], RUN_NAME=a[10], BUCKET=a[11], JAX_CACHE=(a[9] + '/jax-cache/' + a[12]) if a[12] else '')))" \
  "$tok" "$ckpt" "$d/prompts" "$pdir/rl-*.parquet" "$d" "$nb" "$maxprompt" "$maxlen" "$out" "$run" "$bucket" "$cache_tag") \
  || fail "launch values"
echo "RL_PHASE=cache ${cache_tag:-off}"
f=$(ls /dev/vfio | grep -E '^[0-9]+$' | sed 's|^|/dev/vfio/|')
if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $f >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi
# process_data.py and reward.py find shared_format in VERO_PROMPTS_DIR and the vero_reward package in VERO_REWARD_DIR;
# the guard modules and layouts.py are beside entry.py
VERO_RL_RECIPE=$d/recipe.yml VERO_RL_VALUES=$values VERO_RL_LAYOUT=$layout VERO_RL_RUN_DIR=$work/$run \
VERO_PROMPTS_DIR=$d/prompts VERO_REWARD_DIR=$d PYTHONPATH=$d:$d/prompts WANDB_MODE=offline WANDB_DIR=$work/$run \
TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu,cpu PYTHONUNBUFFERED=1 "$py" -u "$d/entry.py" > "$work/$run.log" 2>&1 || {
    echo "RL_DIAG markers: $(grep -oE 'VERO_RL[A-Z_]*|GEMMA_SERIAL_RESIDENCY|GRPO_SPLIT[A-Z_]*|Actor Training|Rollout|step [0-9]+' "$work/$run.log" | sort | uniq -c | tr '\n' ' ' | cut -c1-400)"
    echo "RL_DIAG trace: $(grep -E 'VERO_RL_TRACE' "$work/$run.log" | tail -n 3 | tr '\n' ' ' | cut -c1-400)"
    echo "RL_DIAG halt: $(grep -h -m1 -E 'Core halted unexpectedly|Halt is unexpected' /tmp/tpu_logs/tpu_driver*ERROR* 2>/dev/null | cut -c1-200)"
    echo "RL_DIAG oom:$(grep -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|Allocator|exceeds the' "$work/$run.log" | cut -c1-500)"
    fail "train: $(grep -E 'Error|error' "$work/$run.log" | tail -n 1 | cut -c1-200)"; }
# What this attempt did, from its own log: optimizer updates (gemma_split_train_step prints one line per update),
# rollout calls, and rows the grader could not grade. An attempt that exits cleanly without an update is not done.
updates=$(grep -c 'GRPO_SPLIT_OPTIMIZER_UPDATE_COMPLETE' "$work/$run.log")
rollouts=$(grep -c 'VERO_RL_TRACE generate #' "$work/$run.log")
ungraded=$(grep -c 'VERO_RL_REWARD ungraded' "$work/$run.log")
# (A retry of a run whose last attempt saved its final checkpoint and died before this line also ends here, with no
# update of its own: that needs a look by hand, not a silent RL_DONE. entry.py pins train_fraction and num_epoch, so
# NUM_BATCHES cannot quietly mean fewer updates.)
[ "$updates" -ge 1 ] || fail "train: exited without an optimizer update (rollout calls logged: $rollouts)"
echo "RL_DONE run=$run $(grep -c 'VERO_RL_CONFIG_OK' "$work/$run.log") config-ok updates_this_attempt=$updates of $nb rollout_calls_logged=$rollouts rounds_with_ungraded_rows=$ungraded"
