"""Turn one MaxText checkpoint into the Hugging Face directory vLLM serves (eval/protocol.json "conversion"); MaxText runtime venv.

1. MaxText to_huggingface (gemma4-e4b, scan_layers=false, bf16) writes the checkpoint's text weights to <out>.hf-tmp.
   --checkpoint is a tunix SFT checkpoint item (.../checkpoints/<step>/model_params, NNX-SFT) or the MaxText base items.
2. Every converted tensor must exist in the base snapshot with the same shape and dtype, and every model.language_model.*
   tensor of the snapshot must have been converted (so no text weight silently stays at its base value), except the
   k_proj/k_norm/v_proj of KV-shared layers (the last num_kv_shared_layers), which reuse an earlier layer's keys and
   values, have no MaxText counterpart and keep the snapshot's values (counted in conversion.json).
3. <out> = the snapshot with those tensors replaced: same shards, index, config, tokenizer and non-text towers.
--compare reports how far the converted tensors are from the snapshot's (the base checkpoint round trip should be ~0).
Writes <out>/conversion.json and prints CONVERTED <json>.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

# safetensors.flax below imports JAX in this process; on a multi-host slice a TPU backend would wait for every host at
# PRE_START_SESSION_BARRIER and time out when one host's conversion lags (2026-11-15: base failed twice on host 1)
os.environ['JAX_PLATFORMS'] = 'cpu'
ap = argparse.ArgumentParser()
ap.add_argument('--checkpoint', required=True)
ap.add_argument('--base-model', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--maxtext', required=True)
ap.add_argument('--compare', action='store_true')
args = ap.parse_args()
base, out = Path(args.base_model), Path(args.out)
tmp, staging = Path(f'{out}.hf-tmp'), Path(f'{out}.staging')
t0 = time.time()


def metadata_sha():
  """sha256 of the checkpoint's _CHECKPOINT_METADATA (the step directory's, or the items directory's for the base)."""
  for d in (args.checkpoint.rsplit('/', 1)[0], args.checkpoint):
    r = subprocess.run(['gcloud', 'storage', 'cat', f'{d}/_CHECKPOINT_METADATA'], capture_output=True, timeout=120)
    if r.returncode == 0:
      return hashlib.sha256(r.stdout).hexdigest(), f'{d}/_CHECKPOINT_METADATA'
  raise SystemExit(f'no _CHECKPOINT_METADATA for {args.checkpoint}')


meta_sha, meta_uri = metadata_sha()
for d in (tmp, staging):
  shutil.rmtree(d, ignore_errors=True)
env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONPATH=f'{args.maxtext}/src')
cmd = [sys.executable, '-u', '-m', 'maxtext.checkpoint_conversion.to_huggingface', f'{args.maxtext}/src/maxtext/configs/base.yml',
       'model_name=gemma4-e4b', 'use_multimodal=false', 'scan_layers=false', f'load_parameters_path={args.checkpoint}',
       f'base_output_directory={tmp}', 'weight_dtype=bfloat16', 'skip_jax_distributed_system=true', f'--hf_model_path={base}']
print('CONVERT ' + ' '.join(cmd), flush=True)
subprocess.run(cmd, cwd=args.maxtext, env=env, check=True)

import numpy as np  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.flax import save_file  # noqa: E402

converted = {}
for f in sorted(tmp.rglob('*.safetensors')):
  with safe_open(str(f), framework='flax') as s:
    for name in s.keys():
      assert name not in converted, f'{name} twice in the conversion output'
      converted[name] = s.get_tensor(name)
assert converted, f'no safetensors under {tmp}'
if (base / 'model.safetensors.index.json').exists():
  weight_map = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
else:   # single-file snapshot (google/gemma-4-E4B @ 11b8250e ships one model.safetensors and no index)
  with safe_open(str(base / 'model.safetensors'), framework='flax') as s:
    weight_map = {name: 'model.safetensors' for name in s.keys()}
unknown = sorted(set(converted) - set(weight_map))
assert not unknown, f'converted tensors missing from the snapshot: {unknown[:10]}'
text = {n for n in weight_map if n.startswith('model.language_model.')}
# KV-shared layers (the last num_kv_shared_layers; 24-41 of 42 for gemma-4-E4B) attend with an earlier layer's keys and values:
# their k_proj/k_norm/v_proj are in the snapshot but do not affect outputs (transformers skips them; vLLM 0.29 still computes
# K/V there but attends over the shared cache), and MaxText has no such weights, so they keep the snapshot's. v_norm has no
# learned scale in Gemma 4, so there is no v_norm.weight to exempt.
tcfg = json.loads((base / 'config.json').read_text())
tcfg = tcfg.get('text_config', tcfg)
n_layers, n_shared = tcfg['num_hidden_layers'], tcfg.get('num_kv_shared_layers') or 0
assert 0 <= n_shared <= n_layers, (n_shared, n_layers)
first_shared = n_layers - n_shared
kv_unused = {n for n in text if n.split('.')[2] == 'layers' and first_shared <= int(n.split('.')[3]) < n_layers
             and n.split('.', 4)[4] in ('self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.k_norm.weight')}
missing = sorted(text - set(converted) - kv_unused)
assert not missing, f'snapshot text tensors not converted: {missing[:10]} ({len(missing)})'

staging.mkdir(parents=True)
for f in base.iterdir():   # config, tokenizer, index, chat template ...: the snapshot's own files
  if f.is_file() and f.suffix != '.safetensors' and not f.name.startswith('.'):
    shutil.copy2(f, staging / f.name)
diffs, kept = {}, []
for shard in sorted(set(weight_map.values())):
  tensors = {}
  with safe_open(str(base / shard), framework='flax') as s:
    for name in s.keys():
      ref = s.get_tensor(name)
      if name in converted:
        new = converted[name]
        assert tuple(new.shape) == tuple(ref.shape) and new.dtype == ref.dtype, (name, new.shape, new.dtype, ref.shape, ref.dtype)
        if args.compare:
          diffs[name] = float(np.max(np.abs(np.asarray(new, dtype=np.float32) - np.asarray(ref, dtype=np.float32))))
        tensors[name] = new
      else:
        kept.append(name)
        tensors[name] = ref
  save_file(tensors, str(staging / shard), metadata={'format': 'pt'})
  del tensors
report = dict(checkpoint=args.checkpoint, checkpoint_metadata=meta_uri, checkpoint_metadata_sha256=meta_sha, base_model=str(base),
              converted=len(converted), kept_from_snapshot=len(kept), kept_prefixes=sorted({'.'.join(n.split('.')[:2]) for n in kept}),
              kept_kv_shared_unused=len(kv_unused & set(kept)), kv_shared_from_layer=first_shared,
              seconds=round(time.time() - t0))
if args.compare:
  worst = sorted(diffs.items(), key=lambda kv: -kv[1])[:5]
  report.update(max_abs_diff=max(diffs.values()), tensors_differing=sum(1 for v in diffs.values() if v > 0), worst=worst)
(staging / 'conversion.json').write_text(json.dumps(report, indent=1))
shutil.rmtree(out, ignore_errors=True)
staging.rename(out)
(out / '.merged').touch()
shutil.rmtree(tmp, ignore_errors=True)
print('CONVERTED ' + json.dumps(report), flush=True)
