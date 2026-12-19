#!/usr/bin/env python3
"""Logit parity gate for the qwen3.5-0.8b MaxText preset (TRACK-T.md): the converted MaxText checkpoint against Hugging
Face transformers on the same token ids, teacher-forced, every position.

Prompts are rendered with the model's own chat template (stage0 prompts.render: the pinned byte copy, thinking and
non-thinking), each followed by a fixed reply text so positions run past the prompt; one long prompt (~3K tokens) crosses
many 64-token Gated DeltaNet chunks. HF runs on CPU in fp32 (Qwen3_5ForConditionalGeneration, text-only input). MaxText
runs on one TPU chip (the caller sets the one-chip environment), twice: fp32 everywhere (matmul precision highest,
dot-product attention) and the training compute dtype (bf16 activations, fp32 weights); the fp32 run twice, with
MaxText's tied-embedding logits as shipped (they round the embedding table to bf16, layers/embeddings.attend_on_embedding,
~1% logit noise; TRACK-V.md) and with an fp32 table (fp32-table, as the CPU tests patch it), which isolates the
conversion and the decoder.

Per precision: max and mean |logit difference| over every position and vocabulary entry, top-1 agreement, mean and
max KL(HF || MaxText) per position. Writes OUT_JSON and prints one PARITY line. Gate (fp32-table): top-1 agreement
>= 0.99 and mean KL <= 1e-3, else PARITY_FAIL (exit 1); the shipped fp32 and bf16-compute numbers are reported.

  parity_q35.py HF_DIR CKPT_ITEMS MAXTEXT_ROOT RUN_DIR OUT_JSON PROMPTS_PY_DIR
"""
import json
import os
import pathlib
import sys
import time

import numpy as np

MODEL = 'qwen3.5-0.8b'
GATE_TOP1, GATE_KL = 0.99, 1e-3
FP32 = dict(dtype='float32', weight_dtype='float32', matmul_precision='highest', float32_logits='true',
            float32_qk_product='true', activations_in_float32='true', logits_dot_in_fp32='true', attention='dot_product')
TRAIN = dict(dtype='bfloat16', weight_dtype='float32', attention='dot_product')

MATH = 'Let $f(x) = x^2 - 3x + 2$. Find the sum of all real $x$ with $f(f(x)) = 0$.'
SQL_SCHEMA = ('CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);\n'
              'CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, venue TEXT, year INTEGER, singer_id INTEGER '
              'REFERENCES singer(singer_id));\n')
SQL_Q = 'How many concerts were held in 2014 by singers older than 30?'
REPLY_MATH = ('We need $f(x) \\in \\{1, 2\\}$, since the roots of $f$ are 1 and 2. $f(x) = 1$ gives $x^2 - 3x + 1 = 0$, '
              'two real roots with sum 3; $f(x) = 2$ gives $x^2 - 3x = 0$, roots 0 and 3, sum 3. The total is '
              '$\\boxed{6}$.')
REPLY_SQL = ('SELECT COUNT(*) FROM concert AS c JOIN singer AS s ON c.singer_id = s.singer_id '
             'WHERE c.year = 2014 AND s.age > 30;')


def items():
  """(name, chat item, enable_thinking, reply text)."""
  text = lambda t: [{'type': 'text', 'text': t}]
  long_schema = ''.join(SQL_SCHEMA.replace('singer', f'singer{i}').replace('concert', f'concert{i}') for i in range(40))
  return [
      ('math-thinking', {'content': text(MATH + '\n\nPlease reason step by step, and put your final answer within '
                                     '\\boxed{}.')}, True, 'Let me think.\n</think>\n\n' + REPLY_MATH),
      ('math-nonthinking', {'content': text(MATH + '\n\nPlease reason step by step, and put your final answer within '
                                        '\\boxed{}.')}, False, REPLY_MATH),
      ('sql-nonthinking', {'system': 'You write SQLite queries.', 'content': text(SQL_SCHEMA + '\n' + SQL_Q)}, False,
       REPLY_SQL),
      ('chat-thinking', {'content': text('Write a haiku about tensor processing units.')}, True,
       'A haiku has 5-7-5 syllables.\n</think>\n\nSilicon rivers\nmatrices flow through the night\nweights learn to listen'),
      ('sql-long-nonthinking', {'content': text(long_schema + '\n' + SQL_Q)}, False, REPLY_SQL),
  ]


def fp32_table(on):
  """MaxText's tied-embedding logits with an fp32 table (on) or as shipped (off); returns nothing."""
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from maxtext.layers import decoders, nnx_decoders  # pylint: disable=import-outside-toplevel
  if not hasattr(fp32_table, 'saved'):
    fp32_table.saved = (decoders.attend_on_embedding, nnx_decoders.attend_on_embedding)

  def attend_fp32(query, table, attend_dtype, config, out_sharding=None):
    del config, out_sharding
    return jnp.dot(query, jnp.asarray(table, jnp.float32).T, preferred_element_type=attend_dtype)
  decoders.attend_on_embedding = nnx_decoders.attend_on_embedding = attend_fp32 if on else fp32_table.saved[0]
  if not on:
    nnx_decoders.attend_on_embedding = fp32_table.saved[1]


def mt_forward(maxtext_root, run_dir, ckpt, length, prec):
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
  from maxtext.utils import maxtext_utils, model_creation_utils  # pylint: disable=import-outside-toplevel
  o = dict(model_name=MODEL, scan_layers='false', use_multimodal='false', per_device_batch_size=1,
           max_target_length=length, max_prefill_predict_length=min(128, length), skip_jax_distributed_system='true',
           enable_checkpointing='true', async_checkpointing='false', run_name=f'parity-{prec}',
           base_output_directory=str(run_dir), ici_fsdp_parallelism=1, load_parameters_path=ckpt,
           **(TRAIN if prec == 'train' else FP32))
  config = pyconfig.initialize(['parity', f'{maxtext_root}/src/maxtext/configs/base.yml'] + [f'{k}={v}' for k, v in o.items()])
  devs = jax.local_devices()
  if len(devs) != 1 or devs[0].platform != 'tpu':
    raise RuntimeError(f'expected exactly one local TPU chip, got {devs}')
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  model = model_creation_utils.from_pretrained(config, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  graphdef, state = nnx.split(model)

  @jax.jit
  def fwd(state, ids):
    m = nnx.merge(graphdef, state)
    n = ids.shape[1]
    pos = jnp.arange(n, dtype=jnp.int32)[None]
    seg = jnp.ones((1, n), dtype=jnp.int32)
    return m(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, enable_dropout=False)

  def run(tokens):
    ids = np.zeros((1, length), dtype=np.int32)   # one compiled shape: right-padded, causal, so padding is never seen
    ids[0, :len(tokens)] = tokens
    with mesh:
      out = fwd(state, jnp.asarray(ids))
    return np.asarray(out, dtype=np.float32)[0, :len(tokens)]
  return run


def compare(ref, got):
  import torch  # pylint: disable=import-outside-toplevel
  diff = np.abs(ref - got)
  p = torch.log_softmax(torch.from_numpy(ref), -1)
  q = torch.log_softmax(torch.from_numpy(got), -1)
  kl = (p.exp() * (p - q)).sum(-1).numpy()
  return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()), top1=float((ref.argmax(-1) == got.argmax(-1)).mean()),
              mean_kl=float(kl.mean()), max_kl=float(kl.max()), positions=int(ref.shape[0]))


def main():
  hf_dir, ckpt, maxtext_root, run_dir, out_json, prompts_dir = sys.argv[1:7]
  sys.path.insert(0, prompts_dir)
  import prompts  # pylint: disable=import-outside-toplevel   (stage0/prompts.py + its pinned template)
  import torch  # pylint: disable=import-outside-toplevel
  import transformers  # pylint: disable=import-outside-toplevel
  torch.set_num_threads(max(8, (os.cpu_count() or 8) // 2))
  tok = transformers.AutoTokenizer.from_pretrained(hf_dir)
  seqs = []
  for name, item, think, reply in items():
    text = prompts.render(item, think) + reply + '<|im_end|>'
    ids = tok(text, add_special_tokens=False)['input_ids']
    # the template the tokenizer ships renders the same prompt (stage0 checked it on the host too)
    ref_prompt = tok.apply_chat_template(prompts.messages(item), add_generation_prompt=True, tokenize=False,
                                         enable_thinking=think)
    if ref_prompt != prompts.render(item, think):
      raise RuntimeError(f'{name}: pinned template render differs from the tokenizer chat template')
    seqs.append((name, ids))
  length = max(len(ids) for _, ids in seqs)
  length = -(-length // 256) * 256
  t0 = time.time()
  cls = getattr(transformers, 'Qwen3_5ForConditionalGeneration', None) or transformers.AutoModelForImageTextToText
  hf = cls.from_pretrained(hf_dir, dtype=torch.float32).eval()
  refs = {}
  with torch.no_grad():
    for name, ids in seqs:
      refs[name] = hf(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
  del hf
  t_hf = time.time() - t0
  res = dict(model=MODEL, ckpt=ckpt, lengths={n: len(i) for n, i in seqs}, compiled_length=length,
             hf_seconds=round(t_hf), per_prompt={}, overall={})
  for prec in ('fp32-table', 'fp32', 'train'):
    fp32_table(prec == 'fp32-table')   # active while the forward is traced (first call) and run
    run = mt_forward(maxtext_root, pathlib.Path(run_dir) / prec, ckpt, length, prec)
    per = {}
    for name, ids in seqs:
      per[name] = compare(refs[name], run(ids))
    fp32_table(False)
    res['per_prompt'][prec] = per
    w = np.array([per[n]['positions'] for n, _ in seqs], dtype=np.float64)
    res['overall'][prec] = dict(
        max_abs=max(per[n]['max_abs'] for n, _ in seqs),
        mean_abs=float(sum(per[n]['mean_abs'] * per[n]['positions'] for n, _ in seqs) / w.sum()),
        top1=float(sum(per[n]['top1'] * per[n]['positions'] for n, _ in seqs) / w.sum()),
        mean_kl=float(sum(per[n]['mean_kl'] * per[n]['positions'] for n, _ in seqs) / w.sum()),
        max_kl=max(per[n]['max_kl'] for n, _ in seqs), positions=int(w.sum()))
  o = res['overall']['fp32-table']
  res['gate'] = dict(top1_min=GATE_TOP1, mean_kl_max=GATE_KL, passed=bool(o['top1'] >= GATE_TOP1 and o['mean_kl'] <= GATE_KL))
  pathlib.Path(out_json).write_text(json.dumps(res, indent=1) + '\n')
  line = ' | '.join(f"{k} max_abs={v['max_abs']:.4g} mean_abs={v['mean_abs']:.3g} top1={v['top1']:.4f} "
                    f"mean_kl={v['mean_kl']:.3g}" for k, v in res['overall'].items())
  line += f" | positions={o['positions']} prompts={len(seqs)}"
  print(('PARITY ' if res['gate']['passed'] else 'PARITY_FAIL ') + line, flush=True)
  return 0 if res['gate']['passed'] else 1


if __name__ == '__main__':
  sys.exit(main())
