#!/usr/bin/env bash
# Eval runtime on one TPU host (idempotent; keyed by EVAL_KEY = hash of protocol.json's runtime): a uv Python 3.12.14 venv with
# vllm-torchtpu (protocol.json "runtime", as the E4B MATH-500 eval) and the base snapshot google/gemma-4-E4B @ MODEL_REVISION,
# whose config, tokenizer and non-text towers every converted checkpoint reuses (eval/convert.py).
# Env: REPO HOST_BASE EVAL_KEY MODEL_REVISION
set -Eeuo pipefail
umask 022
repo=${REPO:?}; base=${HOST_BASE:?}; key=${EVAL_KEY:?}; rev=${MODEL_REVISION:?}
proto=$repo/experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json
ready=$base/runtime/eval-setup-$key.json
model=$base/models/gemma-4-E4B-$rev
if test -f "$ready" && test -f "$model/.complete"; then echo "EVAL_SETUP_READY $ready"; exit 0; fi
mkdir -p "$base/runtime" "$base/models"
sudo -n loginctl enable-linger "$(id -un)" || true    # keep /dev/shm segments of torch_tpu after SSH sessions end
mkdir -p /dev/shm/torch_tpu_cache/default

echo EVAL_SETUP_PHASE=pip
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu
uv=$HOME/.local/bin/uv
"$uv" python find 3.12.14 >/dev/null 2>&1 || "$uv" python install 3.12.14
venv=$base/runtime/venv-eval-$key
test -x "$venv/bin/python" || "$uv" venv --python 3.12.14 "$venv"
py=$venv/bin/python
mapfile -t pkgs < <(python3 -c "import json;print('\n'.join(json.load(open('$proto'))['runtime']['packages']))")
"$uv" pip install --python "$py" "${pkgs[@]}"

echo EVAL_SETUP_PHASE=model
if ! test -f "$model/.complete"; then
  # run_eval.sh exports HF_HUB_OFFLINE=1 for the later phases; this one-time download must be online (2026-11-13: every eval
  # failed here with OfflineModeIsEnabled on hosts without the snapshot)
  HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 "$py" -c "from huggingface_hub import snapshot_download as s; s('google/gemma-4-E4B', revision='$rev', local_dir='$model', allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'], token=False, max_workers=8)"
  touch "$model/.complete"
fi

echo EVAL_SETUP_PHASE=verify
"$py" - "$proto" "$model" "$ready" "$repo" <<'PY'
import importlib.metadata as m, json, pathlib, sys
proto, model, ready, repo = sys.argv[1:5]
p = json.loads(open(proto).read())
v = {n: m.version(n) for n in ('vllm-torchtpu', 'transformers', 'jinja2')}
assert v['vllm-torchtpu'] == p['runtime']['vllm_torchtpu'], v
index_path = pathlib.Path(model) / 'model.safetensors.index.json'
if index_path.exists():
  names = set(json.loads(index_path.read_text())['weight_map'])
else:   # single-file snapshot: google/gemma-4-E4B @ 11b8250e ships one model.safetensors and no index
  import struct
  with open(pathlib.Path(model) / 'model.safetensors', 'rb') as f:
    names = set(json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))) - {'__metadata__'}
assert any(k.startswith('model.language_model.') for k in names), 'snapshot has no language-model tensors'
sys.path.insert(0, f'{repo}/data/prompts')
import shared_format as fmt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model)
ids = fmt.prompt_ids('What is 1+1?', tok)
assert ids[0] == fmt.BOS_ID and ids.count(fmt.BOS_ID) == 1 and fmt.EOS_ID not in ids, ids[:4]
assert tok.convert_ids_to_tokens([fmt.EOS_ID, fmt.BOS_ID]) == [fmt.EOS, fmt.BOS]
pathlib.Path(ready).write_text(json.dumps(dict(versions=v, model=model), indent=1))
print('EVAL_SETUP_READY ' + json.dumps(v))
PY
