#!/usr/bin/env bash
# Host setup for the 26B base math eval on one europe-west4-a v6e-8 VM (idempotent; keyed by RUNTIME_KEY, a hash of the
# manifest's runtime and model pins). Adapted from the E4B eval host_setup.sh and the October 26B runner's host_setup.sh.
#   eval venv:  uv Python 3.12.14 + exactly protocol.json "runtime" packages (vllm-torchtpu==0.29.0, ...), as the E4B evals
#   grade venv: math-verify[antlr4_9_3]==0.9.0 + antlr4-python3-runtime==4.9.3 + jinja2 (the E4B grader's two pins)
#   model:      google/gemma-4-26B-A4B @ the manifest revision, from Hugging Face with token=False (implicit tokens off),
#               into $HOST_BASE/models/<local_name>, every manifest file checked by sha256. Nothing is uploaded anywhere.
# Env: SRC HOST_BASE RUNTIME_KEY. Writes $HOST_BASE/runtime/setup-$RUNTIME_KEY.json when ready. Deletes nothing it did not make.
set -Eeuo pipefail
umask 022
src=${SRC:?}; base=${HOST_BASE:?}; key=${RUNTIME_KEY:?}
manifest=$src/math/manifest.json
proto=$src/proto/experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json
ready=$base/runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
mkdir -p "$base/runtime" "$base/models"
exec 9>"$base/.setup-$key.lock"
flock 9
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
pyq() { python3 -c "import json,sys;m=json.load(open('$manifest'));print($1)"; }

echo SETUP_PHASE=region
zone=$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')
want_zone=$(pyq "m['capacity']['zone']")
if [ "$zone" != "$want_zone" ]; then echo "SETUP_FAILED region: VM zone $zone, manifest zone $want_zone"; exit 4; fi

model_repo=$(pyq "m['model']['repo']"); model_rev=$(pyq "m['model']['revision']")
model_dir=$base/models/$(pyq "m['model']['local_name']")
echo SETUP_PHASE=disk
need_gb=$(pyq "m['model']['bytes']//2**30 + 1 + 12")          # model + venvs (~10 GB) + margin
have_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
have_model_gb=$(du -s -BG "$model_dir" 2>/dev/null | cut -f1 | tr -dc 0-9 || true)
if (( have_gb + ${have_model_gb:-0} < need_gb )); then
  echo "SETUP_FAILED disk: ${have_gb} GB free + ${have_model_gb:-0} GB already downloaded < ${need_gb} GB needed"; exit 3
fi

sudo -n loginctl enable-linger "$(id -un)" || true    # keep /dev/shm segments of the TP worker processes after SSH ends
mkdir -p /dev/shm/torch_tpu_cache/default
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu
uv=$HOME/.local/bin/uv
if ! test -x "$uv"; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh; fi
"$uv" python find 3.12.14 >/dev/null 2>&1 || "$uv" python install 3.12.14

echo SETUP_PHASE=pip
evenv=$base/runtime/venv-eval-$key
gvenv=$base/runtime/venv-grade-$key
test -x "$evenv/bin/python" || "$uv" venv --python 3.12.14 "$evenv"
test -x "$gvenv/bin/python" || "$uv" venv --python 3.12.14 "$gvenv"
mapfile -t epkgs < <(python3 -c "import json;print('\n'.join(json.load(open('$proto'))['runtime']['packages']))")
mapfile -t gpkgs < <(pyq "'\n'.join(m['runtime']['grade_packages'])")
"$uv" pip install --python "$evenv/bin/python" "${epkgs[@]}"
"$uv" pip install --python "$gvenv/bin/python" "${gpkgs[@]}"

echo SETUP_PHASE=model
# token=False and HF_HUB_DISABLE_IMPLICIT_TOKEN: no credential is sent even if one exists on the VM
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=0 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
  "$evenv/bin/python" -c "from huggingface_hub import snapshot_download as s; s('$model_repo', revision='$model_rev', local_dir='$model_dir', allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'], token=False, max_workers=16)"

echo SETUP_PHASE=verify
"$evenv/bin/python" - "$manifest" "$proto" "$model_dir" "$src" "$base/runtime/eval-versions-$key.json" <<'PY'
import concurrent.futures, hashlib, importlib.metadata as md, json, pathlib, sys
manifest, proto, model_dir, src, out = sys.argv[1:6]
man, p = json.loads(open(manifest).read()), json.loads(open(proto).read())
def sha(f):
  h = hashlib.sha256()
  with open(f, 'rb') as fh:
    for b in iter(lambda: fh.read(1 << 24), b''):
      h.update(b)
  return h.hexdigest()
files = man['model']['files']
with concurrent.futures.ThreadPoolExecutor(8) as ex:
  got = dict(zip(files, ex.map(lambda f: sha(pathlib.Path(model_dir) / f), files)))
bad = [f for f, want in files.items() if got[f] != want]
assert not bad, f'model files differ from the manifest: {bad}'
def version(n):
  try:
    return md.version(n)
  except md.PackageNotFoundError:
    return None
v = {n: version(n) for n in ('vllm-torchtpu', 'vllm-torchtpu-core', 'torch', 'torch-tpu', 'jax', 'jaxlib', 'libtpu', 'transformers',
                             'tokenizers', 'jinja2', 'huggingface-hub', 'numpy')}
assert v['vllm-torchtpu'] == p['runtime']['vllm_torchtpu'], v
sys.path.insert(0, f'{src}/proto/data/prompts')
import shared_format as fmt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_dir)
ids = fmt.prompt_ids('What is 1+1?', tok)
assert ids[0] == fmt.BOS_ID and ids.count(fmt.BOS_ID) == 1 and fmt.EOS_ID not in ids, ids[:4]
assert tok.convert_ids_to_tokens([fmt.EOS_ID, fmt.BOS_ID]) == [fmt.EOS, fmt.BOS]
open(out, 'w').write(json.dumps(v))
print('EVAL_VENV_OK ' + json.dumps(v))
PY
"$gvenv/bin/python" - "$src" "$model_dir" "$base/runtime/grade-versions-$key.json" <<'PY'
import importlib.metadata as md, json, os, sys
src, model_dir, out = sys.argv[1:4]
os.environ.update(JAX_PLATFORMS='cpu')
sys.path.insert(0, f'{src}/proto/data/prompts')
import shared_format as fmt
g = fmt.grade_math('<think>x</think><answer>so \\boxed{14}</answer><eos>', ['14'])
assert g['correct'] and g['valid'], g
v = {n: md.version(n) for n in ('math-verify', 'latex2sympy2_extended', 'sympy', 'antlr4-python3-runtime', 'jinja2')}
assert v['math-verify'] == '0.9.0' and v['antlr4-python3-runtime'] == '4.9.3', v
open(out, 'w').write(json.dumps(v))
print('GRADE_VENV_OK ' + json.dumps(v))
PY
python3 - "$ready" "$model_dir" "$evenv" "$gvenv" "$base/runtime/grade-versions-$key.json" "$base/runtime/eval-versions-$key.json" <<'PY'
import json, pathlib, sys
ready, model_dir, evenv, gvenv, gv, evf = sys.argv[1:7]
ev = json.loads(open(evf).read())
tmp = pathlib.Path(ready).with_name('.' + pathlib.Path(ready).name + '.tmp')   # the marker appears whole (rename)
tmp.write_text(json.dumps(dict(model_dir=model_dir, eval_python=f'{evenv}/bin/python', grade_python=f'{gvenv}/bin/python',
                               eval_versions=ev, grade_versions=json.loads(open(gv).read())), indent=1))
tmp.replace(ready)
print('SETUP_READY ' + json.dumps(dict(eval=ev.get('vllm-torchtpu'), grade=json.loads(open(gv).read()).get('math-verify'))))
PY
