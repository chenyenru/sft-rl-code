"""Compare MaxText (TPU, converted checkpoint) with HF transformers (CPU, FP32) on Qwen3.5-4B-Base.

Runs on one host with its 4 local chips. Teacher-forces a few rendered DeepScaleR prompts
followed by reference text, and reports per-token log-prob differences on the scored span.
Usage: parity.py <maxtext_checkpoint_items> <out.json>
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'worker'))
BASE = Path(os.environ.get('GRPO_BASE', '/home/rebecca/qwen35-gsm8k-grpo'))
CODE = Path(__file__).resolve().parents[1] / 'worker'
checkpoint, out = sys.argv[1], Path(sys.argv[2])
protocol = json.loads((CODE / 'protocol.json').read_text())

import pyarrow.parquet as pq
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(BASE / 'model', local_files_only=True)
tok.chat_template = (CODE / 'chat-template.jinja').read_text()
rows = pq.read_table(BASE / 'data/data/train-00000-of-00001.parquet').to_pylist()
LENGTH = 512
sequences = []
for row in rows[:3]:
  rendered = tok.apply_chat_template([{'role': 'user', 'content': row['messages'][0]['content'].strip()}],
                                     tokenize=False, add_generation_prompt=True)
  prompt = tok(rendered, add_special_tokens=False)['input_ids']
  answer = tok(f"Let me solve this step by step. The final answer is $\\boxed{{{row['ground_truth']}}}$.",
               add_special_tokens=False)['input_ids']
  filler = tok(row['messages'][0]['content'], add_special_tokens=False)['input_ids']
  ids = (prompt + answer + filler * 8)[:LENGTH]
  sequences.append(dict(ids=ids, start=len(prompt) - 1))

# MaxText on the 4 local chips.
import jax
import jax.numpy as jnp
from flax import linen as nn
from maxtext.configs import pyconfig, types
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

trainer = dict(protocol['trainer'], ici_data_parallelism=1, ici_tensor_parallelism=4, ici_fsdp_parallelism=1,
               per_device_batch_size=0.25, max_target_length=LENGTH, max_prefill_predict_length=LENGTH // 2,
               base_output_directory=str(BASE / 'run/parity-output'))
args = ['', str(Path(MAXTEXT_CONFIGS_DIR) / 'base.yml')] + [
    f'{k}={str(v).lower() if isinstance(v, bool) else v}' for k, v in trainer.items()] + [
    'load_parameters_path=' + checkpoint]
cfg = pyconfig.initialize(args, config_class=types.RLConfig)
model, mesh = model_creation_utils.from_pretrained(cfg, wrap_with_tunix_adapter=False)
model.eval()
from flax import nnx
graph, params, rest = nnx.split(model, nnx.Param, ...)


@jax.jit
def maxtext_logps(params, rest, ids, targets):
  m = nnx.merge(graph, params, rest)
  positions = jnp.arange(ids.shape[1], dtype=jnp.int32)[None]
  segments = jnp.ones_like(ids)
  logits = m(decoder_input_tokens=ids, decoder_positions=positions, decoder_segment_ids=segments).astype(jnp.float32)
  return jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1)[..., 0]


mt = []
t0 = time.time()
with jax.set_mesh(mesh), nn.logical_axis_rules(cfg.logical_axis_rules):
  for s in sequences:
    ids = np.zeros((1, LENGTH), np.int32)
    targets = np.zeros((1, LENGTH), np.int32)
    n = len(s['ids']) - 1
    ids[0, :n] = s['ids'][:-1]
    targets[0, :n] = s['ids'][1:]
    mt.append(np.asarray(maxtext_logps(params, rest, ids, targets))[0, :n])
maxtext_seconds = time.time() - t0

# HF transformers reference on CPU in FP32.
import torch
import transformers

hf = transformers.AutoModelForImageTextToText.from_pretrained(BASE / 'model', dtype=torch.float32,
                                                              local_files_only=True).eval()
report = dict(checkpoint=checkpoint, length=LENGTH, maxtext_seconds=maxtext_seconds,
              transformers=transformers.__version__, sequences=[])
with torch.no_grad():
  for s, m in zip(sequences, mt):
    ids = torch.tensor([s['ids']])
    logits = hf(input_ids=ids).logits.float()
    ref = torch.log_softmax(logits[0, :-1], -1).gather(-1, ids[0, 1:, None])[:, 0].numpy()
    span = slice(s['start'], len(s['ids']) - 1)
    diff = np.abs(ref[span] - m[span])
    report['sequences'].append(dict(
        tokens=len(s['ids']), scored=int(diff.size), mean_abs=float(diff.mean()), p99_abs=float(np.quantile(diff, .99)),
        max_abs=float(diff.max()), first_token_abs=float(diff[0]), hf_mean_logp=float(ref[span].mean()),
        maxtext_mean_logp=float(m[span].mean())))
report['mean_abs'] = float(np.mean([r['mean_abs'] for r in report['sequences']]))
report['max_abs'] = float(np.max([r['max_abs'] for r in report['sequences']]))
out.write_text(json.dumps(report, indent=2))
print('PARITY', json.dumps(report))
