#!/usr/bin/env bash
# Host setup for the visual base eval on one europe-west4-a v6e-8 VM (idempotent; keyed by RUNTIME_KEY). The src dir
# ($SRC) is the protocol's ROOT as the suite staged it: protocol files at their staged names, protocol/, bundle/.
#   files    every staged file and bundle file checked against the protocol by sha256, the protocol against the manifest
#   disk     the free space this setup needs beside what is already there (runtime, data, dev images, work, and the
#            model's bytes where the model dir lacks a pinned file); too little: SETUP_FAILED, nothing is deleted
#   runtime  the bundle laid out under $HOST_BASE/runtime-$RUNTIME_KEY as stage0-dev/host/setup.sh lays it out (MaxText
#            fork, OLMicro plugin and tunix trees, the tpu-inference tarball and patch, host_setup.sh and pipeline.sh),
#            then tpu-parity's pipeline.sh setup-base setup-vllm, unchanged (base phase first: the vllm phase installs
#            with --no-deps), then math-verify[antlr4_9_3]==0.9.0, pyyaml, pyarrow, pillow and jinja2 with the
#            installed transformers kept; the runtime fingerprint (vLLM commit, tpu-inference version, patch markers,
#            math-verify) checked by visual/vcommon.py
#   model    the base snapshot in base-eval/math's model dir (manifest model.dir): downloaded only where a pinned file is
#            missing (huggingface_hub.snapshot_download, token=False, implicit tokens off), then every pinned file hashed
#            and the dir marked verified (visual/vtasks.py verify-model)
#   data     every benchmark's pinned parquet files (visual/vtasks.py fetch, token=False) into $HOST_BASE/data
#   dev      the chart dev images (visual/vchart.py dev-images: chart-sft's dev_images.py, Vero-600k from Hugging Face,
#            anonymous, sha256-checked) into $HOST_BASE/dev
# Env: SRC HOST_BASE RUNTIME_KEY HOME. Writes $HOST_BASE/runtime/setup-$RUNTIME_KEY.json when ready (the worker's
# interpreter is this key's venv, suite.worker_spec). Prints SETUP_PHASE=...
# lines; a failure prints SETUP_FAILED <reason>. Uploads nothing; deletes nothing it did not make.
set -Eeuo pipefail
umask 022
src=${SRC:?}; base=${HOST_BASE:?}; key=${RUNTIME_KEY:?}
manifest=$src/visual/manifest.json
proto=$src/protocol/visual_protocol.json
ready=$base/runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
mkdir -p "$base/runtime"
exec 9>"$base/.setup-$key.lock"
flock 9
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
pyq() { python3 -c "import json,sys;m=json.load(open('$manifest'));print($1)"; }
fail() { echo "SETUP_FAILED $*"; exit 3; }

echo SETUP_PHASE=region
zone=$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')
[ "$zone" = "$(pyq "m['capacity']['zone']")" ] || fail "region: VM zone $zone, manifest zone $(pyq "m['capacity']['zone']")"

echo SETUP_PHASE=files
python3 - "$manifest" "$proto" "$src" <<'PY' || fail "files: the staged set is not the protocol's"
import hashlib, json, pathlib, sys
manifest, proto, src = sys.argv[1:4]
m, raw = json.load(open(manifest)), open(proto, 'rb').read()
assert hashlib.sha256(raw).hexdigest() == m['protocol']['sha256'], 'protocol sha256 is not the manifest\'s'
p = json.loads(raw)
bad = [n for n, f in {**p['files'], **p['runtime_files']}.items()
       if hashlib.sha256((pathlib.Path(src) / n).read_bytes()).hexdigest() != f['sha256']]
assert not bad, f'staged files differ: {bad[:5]}'
print('FILES_OK', len(p['files']) + len(p['runtime_files']))
PY

model_dir=$(pyq "m['model']['dir']"); model_repo=$(pyq "m['model']['repo']"); model_rev=$(pyq "m['model']['revision']")
# pinned model files missing, and the bytes still to download: the pin's total minus the pinned files already there
read -r missing model_need_bytes < <(python3 - "$src/snapshot.json" "$model_dir" <<'PY'
import json, pathlib, sys
pin, d = json.load(open(sys.argv[1])), pathlib.Path(sys.argv[2])
have = [d / n for n in pin['files'] if (d / n).is_file()]
print(len(pin['files']) - len(have), max(0, int(pin['bytes']) - sum(p.stat().st_size for p in have)))
PY
)
echo SETUP_PHASE=disk
rt=$base/runtime-$key
need_gb=$(pyq "sum(m['disk_gb'][k] for k in ('runtime', 'data', 'dev_images', 'work'))")
# a finished runtime build (its last pipeline step done) needs no room; a partial one is counted in full
test -e "$rt/logs/setup-vllm.done" && need_gb=$((need_gb - $(pyq "m['disk_gb']['runtime']")))
need_gb=$((need_gb + (model_need_bytes + 2**30 - 1) / 2**30))
[ "$missing" = 0 ] || mkdir -p "$(dirname "$model_dir")"
have_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
if [ "$(df --output=target "$base" | tail -1)" != "$(df --output=target "$(dirname "$model_dir")" | tail -1)" ]; then
  fail "disk: $base and the model dir are on different filesystems; the check assumes one"
fi
(( have_gb >= need_gb )) || fail "disk: ${have_gb} GB free under $base, ${need_gb} GB needed (model files missing: $missing, $((model_need_bytes / 2**30)) GB to download); nothing deleted"

echo SETUP_PHASE=runtime_files
mkdir -p "$rt/src" "$rt/tools" "$rt/logs"
bundle_id=$(cd "$src/bundle" && find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)
if [ "$(cat "$rt/.bundle" 2>/dev/null)" != "$bundle_id" ]; then
  rm -f "$rt/.bundle" "$rt"/logs/*.done "$rt"/logs/*.fail      # this setup's own runtime dir only
  for t in maxtext:maxtext-patched olmicro-plugin:olmicro-plugin tunix:tunix; do
    d=${t%%:*}
    rm -rf "${rt:?}/src/$d"
    mkdir -p "$rt/src/$d"
    tar xzf "$src/bundle/${t##*:}.tar.gz" -C "$rt/src/$d"
  done
  mkdir -p "$rt/src/patches"
  cp -f "$src/bundle/patches/tpu_inference.py" "$rt/src/patches/tpu_inference.py"
  cp -f "$src/bundle/tpu_inference-0.0.0.post2.tar.gz" "$rt/src/"
  cp -f "$src/bundle/tools/host_setup.sh" "$src/bundle/tools/pipeline.sh" "$rt/tools/"
  echo "$bundle_id" > "$rt/.bundle"
fi

echo SETUP_PHASE=runtime
sudo -n loginctl enable-linger "$(id -un)" || true
if ! OLMICRO_BASE=$rt bash "$rt/tools/pipeline.sh" setup-base setup-vllm > "$rt/logs/pipeline.out" 2>&1; then
  phase=$(cd "$rt/logs" && ls -t setup-*.fail 2>/dev/null | head -n 1)
  fail "runtime: ${phase%.fail}: $(tail -n 3 "$rt/logs/${phase%.fail}.log" 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
fi
py=$rt/rt/venv/bin/python
uv=$HOME/.local/bin/uv
tv=$("$py" -I -c 'import importlib.metadata as m; print(m.version("transformers"))')
echo SETUP_PHASE=deps
UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu "$uv" pip install --python "$py" 'math-verify[antlr4_9_3]==0.9.0' \
  "transformers==$tv" pyyaml pyarrow pillow jinja2 > "$rt/logs/deps.log" 2>&1 || fail "deps: $(tail -n 1 "$rt/logs/deps.log" | cut -c1-300)"
echo SETUP_PHASE=fingerprint
JAX_PLATFORMS=cpu "$py" -I - "$src" "$proto" <<'PY' || fail "fingerprint: the runtime is not the protocol's"
import sys
src, proto = sys.argv[1:3]
sys.path.insert(0, f'{src}/visual')
import vcommon
p, _ = vcommon.load_protocol(proto)
bad = vcommon.runtime_problems(p, 'engine') + vcommon.runtime_problems(p, 'scoring')
assert not bad, bad
import math_verify, yaml, pyarrow, PIL, jinja2, tokenizers  # noqa: F401  the scorers' and loaders' imports
print('RUNTIME_OK')
PY

echo SETUP_PHASE=model
if [ "$missing" != 0 ]; then
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=0 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
    "$py" -I -c "from huggingface_hub import snapshot_download as s; s('$model_repo', revision='$model_rev', local_dir='$model_dir', allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'], token=False, max_workers=16)" \
    > "$base/runtime/model-download.log" 2>&1 || fail "model download: $(tail -n 1 "$base/runtime/model-download.log" | cut -c1-300)"
fi
"$py" -I "$src/visual/vtasks.py" verify-model --protocol "$proto" --root "$src" --model-dir "$model_dir" > "$base/runtime/verify-model.log" 2>&1 \
  || fail "model: $(tail -n 1 "$base/runtime/verify-model.log" | cut -c1-300)"

echo SETUP_PHASE=data
mkdir -p "$base/data" "$base/hf-cache"
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=0 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME="$base/hf-cache" \
  "$py" -I "$src/visual/vtasks.py" fetch --protocol "$proto" --data-dir "$base/data" > "$base/runtime/fetch.log" 2>&1 \
  || fail "data: $(tail -n 1 "$base/runtime/fetch.log" | cut -c1-300)"

echo SETUP_PHASE=dev_images
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  "$py" -I "$src/visual/vchart.py" dev-images --protocol "$proto" --root "$src" --dev-dir "$base/dev" > "$base/runtime/dev-images.log" 2>&1 \
  || fail "dev images: $(tail -n 1 "$base/runtime/dev-images.log" | cut -c1-300)"

python3 - "$ready" "$py" "$model_dir" "$rt" <<'PY'
import json, pathlib, subprocess, sys
ready, py, model_dir, rt = sys.argv[1:5]
v = json.loads(subprocess.check_output([py, '-I', '-c', 'import importlib.metadata as m, json; print(json.dumps({n: m.version(n) for n in '
                                        '["vllm", "tpu-inference", "jax", "jaxlib", "libtpu", "transformers", "math-verify", "pyarrow"]}))']))
tmp = pathlib.Path(ready).with_name('.' + pathlib.Path(ready).name + '.tmp')   # the marker appears whole
tmp.write_text(json.dumps(dict(python=py, runtime=rt, model_dir=model_dir, versions=v), indent=1))
tmp.replace(ready)
print('SETUP_READY ' + json.dumps(v))
PY
