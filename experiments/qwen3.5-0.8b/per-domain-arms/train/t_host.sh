#!/usr/bin/env bash
# One Qwen3.5-0.8B training job on a us-east5 TPU VM (TRACK-T.md): the gate (conversion + logit parity), the smokes, or
# one SFT / RL run of the per-domain arms. driver.py stages per-domain-arms/{train,data,stage0} and job.json to ~/q35t/src
# and starts this script as the transient unit q35t-TAG (sudo systemd-run, as this user) after the OLMicro runtime setup
# (tpu-parity remote.sh stage + host_setup.sh base/vllm in ~/olmicro-parity: MaxText fork branch qwen35-08b, tunix,
# vLLM + tpu-inference).
#
#   t_host.sh TAG DEADLINE ACCELERATOR
#
# Writes ~/q35t/status ("TAG running: ...", "TAG DONE", "TAG FAIL: why"), ~/q35t/result-TAG.line (one line, read by the
# driver) and logs in ~/q35t/logs. Every bucket path is in rebecca_east5 (this VM's region; checked first). Model and
# tokenizer files come from Hugging Face read-only (token=False, pinned revision); nothing is uploaded to it.
# job.json: {"kind": "smoke"|"sft"|"rl", "run": NAME, "mode": "thinking"|"nonthinking", ...} (driver.py job_spec).
# A rerun of the same job resumes: the conversion is create-once, SFT and RL resume from their latest checkpoint, and
# a run whose final checkpoint is committed is not trained again.
set -uo pipefail
TAG=${1:?tag}; DEADLINE=${2:?deadline}; ACC=${3:?accelerator}
[ "$(date +%s)" -le "$DEADLINE" ] || exit 0
B=$HOME/q35t
P=$HOME/olmicro-parity
py=$P/rt/venv/bin/python
SRC=$B/src/per-domain-arms
T=$SRC/train
JOB=$B/src/job.json
GS=gs://rebecca_east5/qwen35-08b-per-domain
REPO_ID=Qwen/Qwen3.5-0.8B
REV=2fc06364715b967f1860aea9cf38778875588b17
MODEL=qwen3.5-0.8b
CKPT=$GS/ckpt/$MODEL-${REV:0:8}-unscanned
EOT_ID=248046
mkdir -p "$B/logs" "$B/work"
exec 9> "$B/run.lock"
flock -n 9 || exit 0
[ -e "$B/fence-$TAG" ] && exit 0
if [ "$(cat "$B/claim" 2>/dev/null)" != "$TAG" ]; then
  rm -f "$B/status" "$B"/result-*.line
  echo "$TAG" > "$B/claim"
fi
echo "ACK $TAG 0" > "$B/ack"
exec >> "$B/logs/run-$TAG.log" 2>&1
say() { echo "$(date -u +%FT%TZ) $*"; }
status() {   # a status that cannot be published stops the job (the driver then sees the unit dead, not a stale line)
  local one; one=$(echo "$*" | tr '\n\r' '  ' | head -c 900)
  { echo "$TAG $one" > "$B/status.tmp" && mv -f "$B/status.tmp" "$B/status"; } || { say "STATUS_WRITE_FAILED $one"; exit 1; }
  say "STATUS $one"
}
fail() { status "FAIL: $*"; exit 1; }
result() {
  { echo "$*" | tr '\n\r' '  ' | head -c 3000 > "$B/result-$TAG.line.tmp" && mv -f "$B/result-$TAG.line.tmp" "$B/result-$TAG.line"; } \
    || fail "cannot write the result line"
}
gcs() { timeout -k 30 1800 gcloud storage "$@"; }
# gexists OBJECT: 0 exists, 1 absent (the bucket said not found), 2 unknown (any other error: never read as absent,
# Codex c20261218-120441: a transient error must not start a conversion over a valid checkpoint)
gexists() {
  local e rc
  e=$(timeout -k 10 120 gcloud storage objects describe "$1" --format='value(name)' 2>&1 > /dev/null); rc=$?
  [ $rc = 0 ] && return 0
  # absent only on gcloud's own not-found error for exactly this object, as its only ERROR line, exit 1 (Codex
  # c20261218-125406: a 403 or a timeout that mentions 404 elsewhere must stay unknown)
  # (the SDK prints the object name URL-encoded: '/' as %2F; Codex c20261218-190904)
  if [ $rc = 1 ] && [ "$(grep -c '^ERROR' <<< "$e")" = 1 ] \
     && grep -qxF "ERROR: (gcloud.storage.objects.describe) $1 not found: 404." <<< "${e//%2F//}"; then
    return 1
  fi
  # unknown: the raw reply goes to the run log (one line), so the cause can be read on the VM
  echo "$(date -u +%FT%TZ) GEXISTS_UNKNOWN rc=$rc $1: $(tr '\n' '|' <<< "$e" | LC_ALL=C tr -cd '\40-\176' | cut -c1-800)" >&2
  return 2
}
need() {   # need OBJECT WHAT: exists, else fail (absent or unknown)
  gexists "$1"; case $? in 0) return 0;; 1) fail "$2: $1 not found";; *) fail "$2: cannot tell whether $1 exists";; esac
}
committed() { gexists "$1/commit_success.txt"; }   # Orbax writes it last on GCS; 0 yes, 1 no, 2 unknown
# bind PREFIX FILE: PREFIX/JOB.json holds FILE's content, created once (create-only); a run name reused for another job
# (other data, mode, LR, init) stops instead of resuming or skipping on that run's checkpoints (Codex c20261218-120441)
bind() {
  local obj=$1/JOB.json f=$2 rc
  gexists "$obj"; rc=$?
  if [ $rc = 1 ]; then
    gcs cp "$f" "$obj" --if-generation-match=0 > /dev/null 2>&1 || true   # a lost race leaves the other's: compared below
    gexists "$obj"; rc=$?
  fi
  [ $rc = 0 ] || fail "cannot read or create $obj"
  gcs cat "$obj" > "$f.bucket" 2>/dev/null || fail "cannot read $obj"
  cmp -s "$f" "$f.bucket" || fail "$obj belongs to another job (run name reused): $(head -c 300 "$f.bucket")"
}
unlock() {
  local f; f=$(ls /dev/vfio | grep -E '^[0-9]+$' | sed 's|^|/dev/vfio/|')
  if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $f > /dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi
}
jq_() { python3 -c "import json,sys;j=json.load(open('$JOB'));v=j.get(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None);print('' if v is None else v)" "$@"; }

status "running: check"
zone=$(curl -sf -m 10 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone) \
  || fail "cannot read this VM's zone"
case ${zone##*/} in us-east5-*) ;; *) fail "this VM is in ${zone##*/}; the runs use us-east5 / rebecca_east5 only";; esac
chips=$(ls /dev/vfio | grep -cE '^[0-9]+$')
case $ACC in
  v6e-8) [ "$chips" = 8 ] || fail "this VM has $chips chips, a v6e-8 has 8";;
  v6e-32)   # worker 0 alone as a standalone 4-chip slice (layouts_q35.py); every JAX process below inherits this
    [ "$chips" = 4 ] || fail "this v6e-32 worker has $chips chips, not 4"
    export TPU_VISIBLE_CHIPS=0,1,2,3 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_PORT=8476 \
      CLOUD_TPU_TASK_ID=0 TPU_PROCESS_ADDRESSES=localhost:8476;;
  *) fail "accelerator $ACC: v6e-8 or v6e-32 (layouts_q35.py)";;
esac
# the runtime, inside this unit (so the driver's fenced kill stops it too; Codex c20261218-120441): tpu-parity
# host_setup.sh base and vllm on the tree remote.sh stage unpacked (idempotent, ~2 min when the venv exists), then the
# reward's and logger's packages (the pins of label-budget's remote.sh rl)
status "running: setup"
[ -e "$P/tools/host_setup.sh" ] || fail "no staged runtime at $P (remote.sh stage)"
for ph in base vllm; do
  bash "$P/tools/host_setup.sh" "$ph" > "$B/logs/setup-$ph-$TAG.log" 2>&1 \
    || fail "setup $ph: $(tail -n 1 "$B/logs/setup-$ph-$TAG.log" | cut -c1-300)"
done
"$HOME/.local/bin/uv" pip install --python "$py" 'math-verify[antlr4_9_3]==0.9.0' 'wandb==0.28.0' > "$B/logs/deps-$TAG.log" 2>&1 \
  || fail "deps: $(tail -n 1 "$B/logs/deps-$TAG.log" | cut -c1-300)"
[ -x "$py" ] || fail "no OLMicro runtime at $P"
JAX_PLATFORMS=cpu "$py" -c "from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS as H; assert '$MODEL' in H" \
  || fail "staged MaxText tree has no $MODEL preset"
KIND=$(jq_ kind); RUN=$(jq_ run); MODE=$(jq_ mode)
[[ $RUN =~ ^[A-Za-z0-9._-]+$ ]] || fail "bad run name $RUN"
case $KIND in smoke|sft|rl) ;; *) fail "bad kind $KIND";; esac
case $MODE in thinking|nonthinking) ;; *) fail "bad mode $MODE";; esac
W=$B/work/$RUN
mkdir -p "$W"

# ---- model files (once per VM): the pinned snapshot, its protocol hashes checked; a tokenizer copy padding with
# <|fim_pad|> (Qwen pads with its EOS; MaxText's SFT and tunix drop pad ids from the loss, so the EOS would never train)
status "running: model"
HF=$B/model-${REV:0:8}
if [ ! -e "$HF/.complete" ]; then
  rm -rf "$HF"
  "$py" - "$HF" "$SRC/stage0/protocol.json" <<'PY' || fail "model download"
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
d, proto = sys.argv[1], json.load(open(sys.argv[2]))['model']
p = Path(snapshot_download(proto['repo'], revision=proto['revision'], token=False, local_dir=d))
bad = [n for n, h in proto['files_sha256'].items() if hashlib.sha256((p / n).read_bytes()).hexdigest() != h]
if bad:
  raise SystemExit(f'{bad} differ from the protocol pins')
(p / '.complete').write_text(proto['revision'] + '\n')
print('MODEL_OK', p)
PY
fi
TOK=$B/tokenizer-${REV:0:8}-fimpad
if [ ! -e "$TOK/.complete" ]; then
  rm -rf "$TOK"
  "$py" - "$HF" "$TOK" <<'PY' || fail "tokenizer copy"
import shutil, sys
from pathlib import Path
from transformers import AutoTokenizer
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
t = AutoTokenizer.from_pretrained(src)
assert t.eos_token == '<|im_end|>' and t.eos_token_id == 248046 and t.bos_token is None, (t.eos_token, t.eos_token_id, t.bos_token)
pad = t.convert_tokens_to_ids('<|fim_pad|>')
assert isinstance(pad, int) and pad not in (248044, 248046) and t.convert_ids_to_tokens(pad) == '<|fim_pad|>', pad
t.pad_token = '<|fim_pad|>'
t.save_pretrained(dst)
for f in src.iterdir():   # every small file (config, generation and processor configs) beside it: vLLM reads the model
  if f.is_file() and f.suffix != '.safetensors' and not (dst / f.name).exists():   # config from the tokenizer path
    shutil.copy(f, dst / f.name)
u = AutoTokenizer.from_pretrained(dst)
assert (u.pad_token_id, u.eos_token_id, u.bos_token, len(u)) == (pad, 248046, None, len(t))
probe = '<|im_start|>user\nSolve \\boxed{42}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
assert u(probe)['input_ids'] == t(probe)['input_ids']
(dst / '.complete').write_text('ok\n')
print('TOKENIZER_OK pad', pad)
PY
fi

# ---- the converted start checkpoint (create-once, one converter: only the smoke / gate job converts, runs require it).
# Done = our own marker CONVERTED.json, written after the save returned and its metadata is there (prepare_base.sh's rule:
# orbax can write metadata before a save is finalized)
gexists "$CKPT/CONVERTED.json"; crc=$?
[ $crc = 2 ] && fail "cannot tell whether $CKPT/CONVERTED.json exists"
if [ $crc = 1 ]; then
  [ "$KIND" = smoke ] || fail "no converted checkpoint at $CKPT (CONVERTED.json; run the smoke / gate job first)"
  status "running: convert"
  # one converter at a time: a create-only lock object holding this claim's tag. Released on every exit of this script
  # (only at the generation that still holds our tag); a lock older than 2 h is a lost slice's and is removed (that
  # generation only), as prepare_base.sh does; a younger one stops this job, which the next attempt retries.
  echo "$TAG $(hostname) $(date -u +%FT%TZ)" > "$W/convert.lock"
  release_lock() {
    local g; g=$(timeout -k 10 120 gcloud storage objects describe "$CKPT.lock" --format='value(generation)' 2>/dev/null) || return 0
    [ "$(gcs cat "$CKPT.lock" 2>/dev/null | cut -d' ' -f1)" = "$TAG" ] && gcs rm -q --if-generation-match="$g" "$CKPT.lock" > /dev/null 2>&1
    return 0
  }
  if ! gcs cp "$W/convert.lock" "$CKPT.lock" --if-generation-match=0 > "$W/lock.err" 2>&1; then
    meta=$(timeout -k 10 120 gcloud storage objects describe "$CKPT.lock" --format='value(generation,update_time)' 2>/dev/null) || meta=''
    g=${meta%%[[:space:]]*}; t=${meta##*[[:space:]]}
    # a conversion takes minutes: a lock 2 h old is a lost slice's; remove that generation and take the lock once more
    if [ -n "$g" ] && [ -n "$t" ] && [ $(( $(date -u +%s) - $(date -u -d "$t" +%s 2>/dev/null || date -u +%s) )) -gt 7200 ] \
       && gcs rm -q --if-generation-match="$g" "$CKPT.lock" > /dev/null 2>&1 \
       && gcs cp "$W/convert.lock" "$CKPT.lock" --if-generation-match=0 > "$W/lock.err" 2>&1; then
      say "removed a stale conversion lock ($g, $t) and took it"
    else
      fail "conversion lock $CKPT.lock held: $(gcs cat "$CKPT.lock" 2>/dev/null | head -c 200) $(tail -c 200 "$W/lock.err")"
    fi
  fi
  trap release_lock EXIT
  gexists "$CKPT/CONVERTED.json"; crc=$?
  [ $crc = 2 ] && fail "cannot tell whether $CKPT/CONVERTED.json exists"
fi
if [ $crc = 1 ]; then   # still absent under the lock (another converter may have finished just before)
  gcs rm -r -q "$CKPT/0" > /dev/null 2>&1 || true   # a partial save from a lost slice
  # both completion markers must be definitely absent: MaxText skips a save onto an existing committed step, which would
  # publish a fresh CONVERTED.json for an old checkpoint (Codex c20261218-195602)
  gexists "$CKPT/0/commit_success.txt"; r1=$?; gexists "$CKPT/0/items/_METADATA"; r2=$?
  [ $r1 = 1 ] && [ $r2 = 1 ] || fail "could not clear the partial $CKPT/0 ($r1/$r2)"
  JAX_PLATFORMS=cpu PYTHONPATH=$T "$py" -u "$T/convert_q35.py" "$HF" "$CKPT" "$P/src/maxtext" \
    > "$W/convert.log" 2>&1 || fail "convert: $(grep -aE 'Error|error' "$W/convert.log" | tail -n 1 | cut -c1-300)"
  # orbax on GCS writes commit_success.txt last, in the step folder (a local save of convert_q35.py shows 0/ with
  # _CHECKPOINT_METADATA and commit_success.txt, and items/ with _METADATA and commit_success.txt)
  if ! committed "$CKPT/0" || ! gexists "$CKPT/0/items/_METADATA"; then
    listing=$(gcs ls "$CKPT/0/" 2>&1 | head -n 8 | tr '\n' ' ' | cut -c1-500)
    fail "convert finished but $CKPT/0 is not committed: [$listing] $(tail -n 2 "$W/convert.log" | tr '\n' ' ' | cut -c1-300)"
  fi
  # a nonce per conversion (claim tag + time), so a pass marker can only name the conversion it checked
  python3 -c "import json,sys;print(json.dumps(dict(revision=sys.argv[1], converter_sha256=sys.argv[2], line=sys.argv[3], conversion=sys.argv[4])))" \
    "$REV" "$(sha256sum "$T/convert_q35.py" | cut -c1-64)" "$(grep -a CONVERT_OK "$W/convert.log" | tail -n 1 | cut -c1-200)" \
    "$TAG-$(date -u +%Y%m%dT%H%M%S%N)" \
    > "$W/converted.json" && gcs cp "$W/converted.json" "$CKPT/CONVERTED.json" > /dev/null 2>&1 \
    || fail "cannot write $CKPT/CONVERTED.json"
  release_lock; trap - EXIT
  say "$(grep -a CONVERT_OK "$W/convert.log")"
elif [ "$(type -t release_lock)" = function ]; then
  release_lock; trap - EXIT
fi
BASE_ITEMS=$CKPT/0/items
# runs train only from a checkpoint that passed the parity gate: PARITY_PASS.json, written by the smoke job after a
# passing parity, embeds the CONVERTED.json it checked, which must equal the current one (a rebuilt conversion under an
# old pass marker does not count; Codex c20261218-125406)
if [ "$KIND" != smoke ]; then
  need "$CKPT/PARITY_PASS.json" "the converted checkpoint has not passed the parity gate"
  gcs cat "$CKPT/PARITY_PASS.json" > "$W/parity-pass.json" 2>/dev/null && gcs cat "$CKPT/CONVERTED.json" > "$W/converted-now.json" 2>/dev/null \
    || fail "cannot read the gate markers"
  python3 -c "import json,sys;p=json.load(open(sys.argv[1]));c=json.load(open(sys.argv[2]));sys.exit(0 if p['converted'] == c and p['parity'].startswith('PARITY ') else 1)" \
    "$W/parity-pass.json" "$W/converted-now.json" || fail "PARITY_PASS.json does not name the current conversion"
fi
CONVERT_LINE=$(grep -a CONVERT_OK "$W/convert.log" 2>/dev/null | tail -n 1 | cut -c1-200)

# ---- data: track D's parquet from this region's bucket, or the smoke data built here
data_parquet() {   # data_parquet REL -> local path
  local rel=$1 out=$W/data/$(echo "$1" | tr '/' '_')
  mkdir -p "$W/data"
  if [ "$rel" = smoke ]; then
    out=$W/data/smoke.parquet
    [ -e "$out" ] || "$py" "$T/smoke_data.py" "$T/smoke/math-src.jsonl" "$TOK/tokenizer.json" "$out" > "$W/smoke-data.log" 2>&1 \
      || { echo "smoke data: $(tail -n 1 "$W/smoke-data.log")" >&2; return 1; }
  else
    [[ $rel =~ ^qwen35-08b-per-domain/data/[A-Za-z0-9._/-]+\.parquet$ && $rel != *..* ]] || { echo "bad data path $rel" >&2; return 1; }
    if [ ! -e "$out" ]; then
      gcs cp "gs://rebecca_east5/$rel" "$out.tmp" > /dev/null 2>&1 && mv -f "$out.tmp" "$out" \
        || { echo "cannot fetch gs://rebecca_east5/$rel" >&2; return 1; }
    fi
  fi
  echo "$out"
}

# ---- gate: logit parity of the converted checkpoint against HF transformers (one chip; HF on CPU)
PARITY_LINE=skipped
if [ "$KIND" = smoke ]; then
  status "running: parity"
  unlock
  # the conversion record read before the test loads the checkpoint, so a pass can only name what was tested
  gcs cat "$CKPT/CONVERTED.json" > "$W/converted-now.json" 2>/dev/null || fail "cannot read $CKPT/CONVERTED.json"
  env TPU_VISIBLE_CHIPS=0 TPU_VISIBLE_DEVICES=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
    TPU_PROCESS_PORT=8476 CLOUD_TPU_TASK_ID=0 TPU_PROCESS_ADDRESSES=localhost:8476 JAX_PLATFORMS=tpu \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    "$py" -u "$T/parity_q35.py" "$HF" "$BASE_ITEMS" "$P/src/maxtext" "$W/parity-run" "$W/parity.json" "$SRC/stage0" \
    > "$W/parity.log" 2>&1; prc=$?
  PARITY_LINE=$(grep -aE '^PARITY(_FAIL)? ' "$W/parity.log" | tail -n 1)
  [ -n "$PARITY_LINE" ] || PARITY_LINE="PARITY_CRASH $(grep -aE 'Error|error' "$W/parity.log" | tail -n 1 | cut -c1-300)"
  gcs cp "$W/parity.json" "$GS/gate/parity-$TAG.json" > /dev/null 2>&1 || true
  if [ $prc -ne 0 ] || [[ $PARITY_LINE != PARITY\ * ]]; then
    # an earlier pass no longer stands; checked gone (a failed delete must not leave it usable)
    gone=0
    for i in 1 2 3; do
      gcs rm -q "$CKPT/PARITY_PASS.json" > /dev/null 2>&1
      gexists "$CKPT/PARITY_PASS.json"; [ $? = 1 ] && { gone=1; break; }
      sleep 20
    done
    [ $gone = 1 ] || say "ALERT: could not remove $CKPT/PARITY_PASS.json after a failed parity; remove it by hand"
    result "GATE_FAIL rc=$prc $PARITY_LINE$([ $gone = 1 ] || echo ' (ALERT: the old PARITY_PASS.json is still there)')"
    fail "$PARITY_LINE"
  fi
  # the pass marker names the exact conversion it checked (read above, before the test)
  python3 -c "import json,sys;print(json.dumps(dict(converted=json.load(open(sys.argv[1])), parity=sys.argv[2], tag=sys.argv[3])))" \
    "$W/converted-now.json" "$PARITY_LINE" "$TAG" > "$W/parity-pass.json" \
    && gcs cp "$W/parity-pass.json" "$CKPT/PARITY_PASS.json" > /dev/null 2>&1 || fail "cannot write $CKPT/PARITY_PASS.json"
  say "$PARITY_LINE"
fi

# ---- SFT: sft_data_q35.py -> run_sft.py (E4B / OLMicro worker) through sft_q35.py
sft_run() {   # sft_run RUN DATA_REL ROWS EPOCHS LR  -> sets SFT_LINE, returns 0 when the final checkpoint is committed
  local run=$1 rel=$2 rows=$3 epochs=$4 lr=$5 parquet rd argv supd mpu last
  rd=$W/sft-$run; mkdir -p "$rd"
  parquet=$(data_parquet "$rel") || { SFT_LINE="fail data: $parquet"; return 1; }
  "$py" "$T/sft_data_q35.py" "$parquet" "$TOK/tokenizer.json" "$rd/in" --mode "$MODE" --epochs "$epochs" \
    --global-batch 64 --lr "$lr" --max-length "$(jq_ sft_max_length auto)" --rows "$rows" --variant "$(jq_ sft_variant final)" > "$rd/data.log" 2>&1 \
    || { SFT_LINE="fail data: $(tail -n 1 "$rd/data.log" | cut -c1-300)"; return 1; }
  local data_line; data_line=$(grep -a '^SFT_DATA ' "$rd/data.log" | tail -n 1)
  argv=$(ACC=$ACC "$py" - "$T" "$P" "$TOK" "$BASE_ITEMS" "$GS/sft" "$run" "$rd/in" "$T/sft_template" <<'PY'
import json, os, sys
t, base, tok, items, out, run, din, tmpl = sys.argv[1:]
sys.path.insert(0, t)
import layouts_q35
recipe = json.load(open(f'{din}/recipe.json'))
lay = layouts_q35.SFT_LAYOUTS[os.environ['ACC']]
mpu = recipe['global_batch_size'] // int(lay['per_device_batch_size'] * lay['devices'])
per_epoch = recipe['training_rows'] // recipe['global_batch_size']
updates = per_epoch * recipe['epochs']
every = min(10, updates)
override = dict(learning_rate=recipe['learning_rate'], num_epoch=1, steps=updates * mpu, learning_rate_schedule_steps=updates,
                checkpoint_period=every * mpu, gradient_clipping_threshold=0.0, gradient_accumulation_steps=1,
                ici_fsdp_parallelism=lay['ici_fsdp_parallelism'], ici_tensor_parallelism=lay['ici_tensor_parallelism'],
                per_device_batch_size=lay['per_device_batch_size'], tokenizer_path=tok, tokenizer_type='huggingface',
                chat_template_path=f'{tmpl}/chat_template.jinja', hf_train_files=f'{din}/train.jsonl',
                load_parameters_path=items, base_output_directory=out, run_name=run, async_checkpointing='false',
                grain_worker_count=0, enable_checkpointing='true')
args = [f'{base}/src/maxtext/src/maxtext/configs/post_train/sft.yml']
args += [a for a in recipe['maxtext_args'] if a.split('=', 1)[0] not in override]
args += [f'{k}={v}' for k, v in override.items()] + lay['extra_args']
print(json.dumps(dict(updates=updates, mpu=mpu, every=every, per_epoch=per_epoch, rows=recipe['training_rows'],
                      epochs=recipe['epochs'], layout=lay, args=args)))
PY
) || { SFT_LINE="fail launch values"; return 1; }
  supd=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['updates'])" "$argv")
  mpu=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['mpu'])" "$argv")
  local every per_epoch rws eps slay save
  every=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['every'])" "$argv")
  per_epoch=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['per_epoch'])" "$argv")
  rws=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['rows'])" "$argv")
  eps=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['epochs'])" "$argv")
  slay=$(python3 -c "import json,sys;print(json.dumps(json.loads(sys.argv[1])['layout']))" "$argv")
  save=$(python3 -c "import sys;p,e=int(sys.argv[1]),int(sys.argv[2]);print(','.join(str(p*k) for k in range(1,e+1)))" "$per_epoch" "$eps")
  mapfile -t sargs < <(python3 -c "import json,sys;print('\n'.join(json.loads(sys.argv[1])['args']))" "$argv")
  local final=$((supd * mpu)) ckdir=$GS/sft/$run/checkpoints
  # the run prefix belongs to this recipe (data sha256, mode, LR, epochs, length) and this start checkpoint
  python3 -c "import hashlib,json,sys;print(json.dumps(dict(kind='sft', run=sys.argv[1], recipe_sha256=hashlib.sha256(open(sys.argv[2],'rb').read()).hexdigest(), init=sys.argv[3], mode=sys.argv[4]), sort_keys=True))" \
    "$run" "$rd/in/recipe.json" "$BASE_ITEMS" "$MODE" > "$rd/identity.json" || { SFT_LINE="fail identity"; return 1; }
  bind "$GS/sft/$run" "$rd/identity.json"
  committed "$ckdir/$final"; local c=$?
  [ $c = 2 ] && { SFT_LINE="fail cannot tell whether $ckdir/$final is committed"; return 1; }
  if [ $c = 0 ]; then
    SFT_LINE="ok run=$run updates=$supd ckpt=$ckdir/$final committed by an earlier attempt; $data_line"
    return 0
  fi
  unlock
  local wandb_dir=$rd/wandb; mkdir -p "$wandb_dir"
  HOME=$HOME PYTHONUNBUFFERED=1 JAX_PLATFORMS=tpu NEW_MODEL_DESIGN=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 PYTHONPATH=$T WANDB_MODE=offline WANDB_SILENT=true WANDB_DIR=$wandb_dir \
  SFT_WANDB_PROJECT=qwen35-08b-per-domain SFT_RUN_NAME=$run SFT_DATA=$rd/in/train.jsonl SFT_RUN_DIR=$rd SFT_LR=$lr \
  SFT_EPOCHS=$eps SFT_TRAIN_ROWS=$rws SFT_LAYOUT=$slay SFT_CHECKPOINT_EVERY=$every SFT_KEEP=1 SFT_SAVE_STEPS=$save \
  SFT_MAXTEXT_OVERRIDES='{}' SFT_RECIPE_PATH=$rd/in/recipe.json SFT_WORKER=0 SFT_MODEL_NAME=$MODEL \
  SFT_EOS_ID=$EOT_ID SFT_BOS_ID=none SFT_ACCELERATOR=$ACC \
  LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+$LIBTPU_INIT_ARGS }--xla_tpu_enable_windowed_einsum_for_reduce_scatter=false --xla_tpu_enable_windowed_einsum_for_all_gather=false" \
    "$py" -u "$T/sft_q35.py" "${sargs[@]}" > "$rd/train.log" 2>&1; local src=$?
  local times peak done_upd loss
  times=$(grep -aoE 'update_s=[0-9.]+s' "$rd/train.log" | cut -d= -f2 | tr -d s | tr '\n' ' ')
  peak=$(grep -aoE 'peak_hbm_max=[0-9.]+GiB limit=[0-9.]+GiB' "$rd/train.log" | tail -n 1)
  done_upd=$(grep -aoE '^Q35_SFT update=[0-9]+' "$rd/train.log" | tail -n 1 | grep -oE '[0-9]+$')
  loss=$(grep -aoE '^Q35_SFT update=[0-9]+ update_s=[^ ]+ loss=[0-9.]+' "$rd/train.log" | awk '{print $4}' | sed -n '1p;$p' | tr '\n' ' ')
  local med; med=$(python3 -c "import sys,statistics as s;v=[float(x) for x in sys.argv[1:]];print(f'{s.median(v):.1f}' if v else '?')" $times)
  if [ "$src" -eq 0 ] && committed "$ckdir/$final"; then
    SFT_LINE="ok run=$run updates=${done_upd:-?}/$supd median_update_s=$med ${peak:-peak?} loss_first_last=[${loss% }] ckpt=$ckdir/$final; $data_line"
    return 0
  fi
  local oom err
  oom=$(grep -a -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|exceeds the|Attempting to reserve' "$rd/train.log" | LC_ALL=C tr -cd '\40-\176' | cut -c1-260)
  err=$(grep -aE 'Error|error' "$rd/train.log" | tail -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-240)
  SFT_LINE="fail rc=$src run=$run updates=${done_upd:-0}/$supd median_update_s=$med ${peak:-} ${oom:-$err}"
  return 1
}

# ---- RL: rl_entry_q35.py (the label-budget entry) -> MaxText train_rl
rl_run() {   # rl_run RUN DATA_REL NUM_BATCHES PASSES LR INIT  -> sets RL_LINE
  local run=$1 rel=$2 nb=$3 passes=$4 lr=$5 init=$6 parquet rd items prefill maxt steps
  rd=$W/rl-$run; mkdir -p "$rd"
  parquet=$(data_parquet "$rel") || { RL_LINE="fail data: $parquet"; return 1; }
  # The RL file holds the N rows PASSES times (one train_rl epoch over it): MaxText shuffles, takes
  # num_batches x 32 rows and repeats per epoch, so num_epoch = PASSES would leave the same N mod 32 rows out of every
  # pass (Codex c20261218-120441); over the doubled file every row is drawn PASSES times when PASSES x N is a multiple
  # of 32 (2,000 and 1,000 x 2 are), else all but PASSES x N mod 32 draws. nb 0 = PASSES x N // 32 steps.
  # The prompt cap is the longest prompt rounded up to 256 (at least 512): a longer prompt would be dropped by
  # MaxText's length filter and the run would run out of data.
  read -r n prefill sha < <("$py" - "$parquet" "$MODE" "$TOK/tokenizer.json" "$passes" "$rd/rl.parquet" <<'PY'
import hashlib, sys
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
src, mode, tok_path, passes, out = sys.argv[1:]
col = 'prompt_think' if mode == 'thinking' else 'prompt_nothink'
t = pq.read_table(src)
tok = Tokenizer.from_file(tok_path)
m = max(len(e.ids) for e in tok.encode_batch(t.column(col).to_pylist(), add_special_tokens=False))
pq.write_table(pa.concat_tables([t] * int(passes)), out)
# the identity covers the columns RL reads, not the file's bytes: track D adding SFT columns in place (schema v2) must
# not change an RL run's JOB.json (Codex c20261218-210902)
h = hashlib.sha256()
for c in ('id', 'order', col, 'grade'):
  h.update(c.encode() + b'\0' + '\x1e'.join(map(str, t.column(c).to_pylist())).encode() + b'\0')
print(t.num_rows, max(512, -(-m // 256) * 256), h.hexdigest())
PY
) || { RL_LINE="fail prompt lengths / pass file"; return 1; }
  [ "$nb" = 0 ] && nb=$((n * passes / 32))
  [ "$nb" -ge 1 ] || { RL_LINE="fail $n rows x $passes passes < 32"; return 1; }
  maxt=$((prefill + 8192)); steps=$nb
  case $init in
    base) items=$BASE_ITEMS;;
    qwen35-08b-per-domain/sft/*/checkpoints/*/model_params)
      [[ $init != *..* ]] || { RL_LINE="fail init $init"; return 1; }
      items=gs://rebecca_east5/$init
      # the SFT step must be committed, not just listable (a partial save; Codex c20261218-120441)
      committed "${items%/model_params}" || { RL_LINE="fail init step ${items%/model_params} is not committed"; return 1; };;
    *) RL_LINE="fail init $init (base or qwen35-08b-per-domain/sft/RUN/checkpoints/STEP/model_params)"; return 1;;
  esac
  local ckdir=$GS/rl/$run/checkpoints/actor
  # the reward's inputs belong to the identity too: the SQL DB tar and the grader code (Codex c20261218-125406)
  # (graders, SQL execution, stage-0 scoring with its vendored graders, this folder's reward modules; any unreadable file
  # fails the identity rather than hashing a partial list)
  local grader_sha sql_md5='' sql_gen=''
  grader_sha=$(python3 -c "
import hashlib, pathlib, sys
src = pathlib.Path(sys.argv[1])
files = [src / 'data/graders.py', src / 'data/sql_exec.py', src / 'stage0/score.py', src / 'train/q35_grade.py', src / 'train/reward_q35.py']
files += sorted(p for p in (src / 'stage0/third_party').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
h = hashlib.sha256()
for p in files:
  h.update(str(p.relative_to(src)).encode() + b'\0' + p.read_bytes() + b'\0')
print(h.hexdigest()[:16])" "$SRC") || { RL_LINE="fail grader hash"; return 1; }
  local sqltar; sqltar=$(jq_ sql_dbs)
  [ -z "$sqltar" ] || [[ $sqltar =~ ^qwen35-08b-per-domain/data/[A-Za-z0-9._/-]+$ && $sqltar != *..* ]] \
    || { RL_LINE="fail sql_dbs $sqltar"; return 1; }
  if [[ $sqltar == *.tar ]]; then   # the tar's content hash, so a replaced tar at the same path is another job
    local meta; meta=$(timeout -k 10 120 gcloud storage objects describe "gs://rebecca_east5/$sqltar" --format='value(md5_hash,generation)' 2>/dev/null)
    sql_md5=${meta%%[[:space:]]*}; sql_gen=${meta##*[[:space:]]}
    [ -n "$sql_md5" ] && [[ $sql_gen =~ ^[0-9]+$ ]] || { RL_LINE="fail cannot read gs://rebecca_east5/$sqltar"; return 1; }
  elif [ -n "$sqltar" ]; then   # a folder of <db>.db (track D's sql/dbs): the sorted (name, md5) listing's hash
    gcloud storage objects list "gs://rebecca_east5/$sqltar/*.db" --format='value(name,md5_hash)' > "$rd/sqldbs.list" 2> "$rd/sqldbs.err" \
      && [ -s "$rd/sqldbs.list" ] || { RL_LINE="fail cannot list gs://rebecca_east5/$sqltar: $(tail -c 200 "$rd/sqldbs.err")"; return 1; }
    # one live object per name (a versioned bucket would list old generations too; Codex c20261218-195602)
    [ "$(awk '{print $1}' "$rd/sqldbs.list" | sort | uniq -d | wc -l)" = 0 ] \
      || { RL_LINE="fail gs://rebecca_east5/$sqltar lists a name twice (object versions?)"; return 1; }
    sql_md5=$(sort "$rd/sqldbs.list" | sha256sum | cut -c1-32); sql_gen=folder
  fi
  python3 -c "import json,sys;a=sys.argv[1:];print(json.dumps(dict(kind='rl', run=a[0], data_sha256=a[1], mode=a[2], steps=int(a[3]), passes=int(a[4]), lr=float(a[5]), init=a[6], prefill=int(a[7]), sql_dbs=a[8], sql_md5=a[9], grader_sha256=a[10]), sort_keys=True))" \
    "$run" "$sha" "$MODE" "$steps" "$passes" "$lr" "$items" "$prefill" "$sqltar" "$sql_md5" "$grader_sha" > "$rd/identity.json" \
    || { RL_LINE="fail identity"; return 1; }
  bind "$GS/rl/$run" "$rd/identity.json"
  committed "$ckdir/$steps"; local c=$?
  [ $c = 2 ] && { RL_LINE="fail cannot tell whether $ckdir/$steps is committed"; return 1; }
  if [ $c = 0 ]; then
    RL_LINE="ok run=$run steps=$steps ckpt=$ckdir/$steps committed by an earlier attempt"
    return 0
  fi
  local sqldb=''
  if [ -n "$sqltar" ]; then
    sqldb=$B/sqldb/$(echo "$sqltar $sql_md5" | sha256sum | cut -c1-12)   # cached per path and content
    if [ ! -e "$sqldb/.complete" ]; then
      rm -rf "$sqldb"; mkdir -p "$sqldb"
      if [ "$sql_gen" = folder ]; then   # in-region copy, then every file's md5 checked against the listing
        gcs cp "gs://rebecca_east5/$sqltar/*.db" "$sqldb/" > /dev/null 2>&1 && python3 - "$rd/sqldbs.list" "$sqldb" <<'PY' \
          && touch "$sqldb/.complete" || { RL_LINE="fail sql dbs $sqltar (copy or md5 check)"; return 1; }
import base64, hashlib, pathlib, sys
want = {}
for line in open(sys.argv[1]):
  name, md5 = line.split()
  want[name.rsplit('/', 1)[-1]] = md5
d = pathlib.Path(sys.argv[2])
got = {p.name: base64.b64encode(hashlib.md5(p.read_bytes()).digest()).decode() for p in d.glob('*.db')}
bad = sorted(k for k in want if got.get(k) != want[k])
if bad or set(got) != set(want):
  raise SystemExit(f'{len(bad)} db files differ from the listing, {len(set(got) ^ set(want))} extra/missing')
PY
      else
        gcs cp "gs://rebecca_east5/$sqltar#$sql_gen" "$sqldb/dbs.tar" > /dev/null 2>&1 && tar -xf "$sqldb/dbs.tar" -C "$sqldb" \
          && rm -f "$sqldb/dbs.tar" && touch "$sqldb/.complete" || { RL_LINE="fail sql dbs $sqltar"; return 1; }
      fi
    fi
    [ -d "$sqldb/dbs" ] && sqldb=$sqldb/dbs
  fi
  local values
  values=$(python3 -c "import json,sys;a=sys.argv[1:];print(json.dumps(dict(TOKENIZER=a[0], BASE_CKPT=a[1], PROMPTS=a[2], DATA=a[3], RLDIR=a[4], NUM_BATCHES=a[5], PASSES=a[6], MAX_TARGET=a[7], PREFILL=a[8], LR=f'{float(a[9]):.6e}', CKPT_EVERY=a[10], OUTPUT=a[11], RUN_NAME=a[12], BUCKET='rebecca_east5')))" \
    "$TOK" "$items" "$T/sft_template" "$rd/rl.parquet" "$T" "$nb" "$passes" "$maxt" "$prefill" "$lr" "$(jq_ ckpt_every 5)" "$GS/rl" "$run") \
    || { RL_LINE="fail values"; return 1; }
  unlock
  # W&B online when this host can read the key object in this region's bucket (the OLMicro rl_host.sh pattern, Codex
  # c20261212-050251): the key stays in an unexported variable passed to the trainer only; otherwise offline
  { set +x; } 2> /dev/null
  unset WANDB_API_KEY wk
  local wandb_mode=offline wk=''
  if wk=$(CLOUDSDK_CORE_LOG_HTTP=false timeout -k 10 60 gcloud storage cat gs://rebecca_east5/olmicro-secrets/wandb-api-key 2> /dev/null < /dev/null \
            | tr -d '[:space:]') && [ -n "$wk" ]; then wandb_mode=online; else wk=''; fi
  local xla_cache=$GS/xla-cache/rl-${ACC/-/}-nowe
  WANDB_API_KEY="$wk" WANDB_RUN_ID=$(printf %s "$run" | tr -c 'A-Za-z0-9_-' '-' | cut -c1-120) WANDB_RESUME=allow \
  WANDB_INIT_TIMEOUT=60 WANDB_CONSOLE=off WANDB_X_DISABLE_STATS=true WANDB__DISABLE_STATS=true WANDB__DISABLE_META=true \
  WANDB__SAVE_REQUIREMENTS=false WANDB_MODE=$wandb_mode WANDB_DIR=$rd \
  OLMICRO_RL_RECIPE=$T/recipe_rl.yml OLMICRO_RL_VALUES=$values OLMICRO_RL_LAYOUT=$ACC OLMICRO_RL_RUN_DIR=$rd \
  OLMICRO_PROMPTS_DIR=$T/sft_template OLMICRO_MAXTEXT=$P/src/maxtext Q35_MODE=$MODE Q35_DATA_DIR=$SRC/data \
  SQALE_DB_ROOT=$sqldb M_JAX_CACHE_DIR=$xla_cache VLLM_XLA_CACHE_PATH=$xla_cache \
  LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+$LIBTPU_INIT_ARGS }--xla_tpu_enable_windowed_einsum_for_reduce_scatter=false --xla_tpu_enable_windowed_einsum_for_all_gather=false" \
  TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=tpu PYTHONUNBUFFERED=1 \
    "$py" -u "$T/rl_entry_q35.py" > "$rd/train.log" 2>&1; local rrc=$?
  wk=''
  local peak gen upd wall
  peak=$(grep -aoE '^Q35_RL peak_hbm max=[0-9.]+GiB limit=[0-9.]+GiB' "$rd/train.log" | tail -n 1 | cut -d' ' -f3-)
  gen=$(grep -aoE '^Q35_RL time generate [0-9.]+s' "$rd/train.log" | awk '{print $4}' | tr -d s | tr '\n' ' ')
  upd=$(grep -aoE '^Q35_RL time update_actor [0-9.]+s' "$rd/train.log" | awk '{print $4}' | tr -d s | tr '\n' ' ')
  wall=$(grep -aoE '^Q35_RL train_rl_wall [0-9.]+s' "$rd/train.log" | tail -n 1 | awk '{print $3}')
  local shape="n=$n nb=$nb passes=$passes steps=$steps prefill=$prefill max_target=$maxt lr=$lr init=$init wandb=$wandb_mode"
  if [ "$rrc" -eq 0 ] && committed "$ckdir/$steps"; then
    RL_LINE="ok run=$run $shape ${peak:-peak?} generate_s=[${gen% }] update_s=[${upd% }] wall=${wall:-?} ckpt=$ckdir/$steps"
    return 0
  fi
  echo "RL_DIAG markers: $(grep -aoE 'OLMICRO_RL[A-Z_]*|Q35_RL time [a-z_]+|Actor Training|Rollout' "$rd/train.log" | sort | uniq -c | tr '\n' ' ' | cut -c1-400)"
  echo "RL_DIAG oom: $(grep -a -m1 -iE 'RESOURCE_EXHAUSTED|out of memory|Allocator|exceeds the|Attempting to reserve' "$rd/train.log" | cut -c1-500)"
  local err; err=$(grep -aE 'Error|error' "$rd/train.log" | tail -n 1 | LC_ALL=C tr -cd '\40-\176' | cut -c1-240)
  RL_LINE="fail rc=$rrc run=$run $shape ${peak:-} generate_s=[${gen% }] update_s=[${upd% }] $err"
  return 1
}

case $KIND in
  smoke)
    status "running: sft smoke | $(cut -c1-600 <<< "$PARITY_LINE")"   # the driver logs each new status line
    SFT_LINE=skipped; sok=1
    m0=$MODE; MODE=$(jq_ sft_mode "$m0")   # the smoke's SFT may use another mode than its RL (long thinking targets)
    sft_run "$RUN-sft" smoke 128 3 1e-5 || sok=0
    MODE=$m0
    say "SMOKE_SFT $SFT_LINE"
    status "running: rl smoke | SFT $(cut -c1-700 <<< "$SFT_LINE")"
    RL_LINE=skipped; rok=1
    rl_run "$RUN-rl" smoke 2 1 1e-6 base || rok=0
    say "SMOKE_RL $RL_LINE"
    result "SMOKE gate=[$PARITY_LINE] convert=[$CONVERT_LINE] sft=[$SFT_LINE] rl=[$RL_LINE]"
    [ $sok = 1 ] && [ $rok = 1 ] || fail "smoke: sft=$(cut -c1-200 <<< "$SFT_LINE") rl=$(cut -c1-300 <<< "$RL_LINE")"
    ;;
  sft)
    status "running: sft $RUN"
    sft_run "$RUN" "$(jq_ data)" 0 "$(jq_ epochs 3)" "$(jq_ lr)" || { result "SFT_FAIL $SFT_LINE"; fail "$SFT_LINE"; }
    result "SFT_DONE $SFT_LINE"
    ;;
  rl)
    status "running: rl $RUN"
    rl_run "$RUN" "$(jq_ data)" 0 "$(jq_ passes 2)" "$(jq_ lr)" "$(jq_ init base)" || { result "RL_FAIL $RL_LINE"; fail "$RL_LINE"; }
    result "RL_DONE $RL_LINE"
    ;;
esac
status "DONE"
touch "$B/exit-ok-$TAG"   # after DONE is published: FINISHED never pairs with a stale running line
