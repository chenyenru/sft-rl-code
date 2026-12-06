#!/usr/bin/env python3
"""OLMicro TPU parity gates (experiments/olmicro/tpu-parity/DESIGN.md), run on the TPU VM in the runtime venv.

M0 (random weights, no Hugging Face download):
  parity.py m0 WORK
    For two tiny OLMicro configs, builds a randomly initialised AI2 transformers-plugin model (torch, CPU, fp32),
    converts it with the MaxText converter (olmicro-275m mapping and hooks, scanned and unscanned), and checks
      - teacher-forced fp32 logits: max |dlogit| < 1e-4;
      - 32-token greedy: MaxEngine prefill + generate == HF generate;
      - MaxEngine prefill-then-decode logits == MaxText full-forward logits at the same positions (< 1e-4);
    and, in a tiny Qwen3.5 config, that the patched tree (gdn_beta_scale=1.0) gives bit-identical logits and
    decode steps to the unmodified d1e1677 tree.
  Prints one line per check; the summary is WORK/m0-summary.json.

The workers (m0-hf, m0-mt, beta1) run as subprocesses; each JAX worker owns one TPU chip.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TOL_FP32 = 1e-4

# Tiny OLMicro configs. A mirrors the 275M structure (no GQA, one value head per key head, 2 cycles of 4 GDN + 1
# attention); B adds attention GQA and two value heads per key head (the converter's per-key-head grouping).
TINY = {
    'A': dict(hidden_size=256, intermediate_size=1024, num_hidden_layers=10, num_attention_heads=4,
              num_key_value_heads=4, head_dim=64, linear_num_key_heads=4, linear_num_value_heads=4,
              linear_key_head_dim=64, linear_value_head_dim=128, vocab_size=512),
    'B': dict(hidden_size=192, intermediate_size=512, num_hidden_layers=5, num_attention_heads=4,
              num_key_value_heads=2, head_dim=48, linear_num_key_heads=2, linear_num_value_heads=4,
              linear_key_head_dim=32, linear_value_head_dim=48, vocab_size=384),
}
SEQ_LENS = (1, 7, 64, 65, 200)      # single token, chunk boundary (gdn_chunk_size 64), several chunks with padding
GREEDY_PROMPT, GREEDY_NEW = 100, 32  # the cached prefill crosses a 64-token GDN chunk boundary
GREEDY_PREFILL = 128


def log(msg):
  print(msg, flush=True)


def chip_env(chip):
  """Environment that gives a JAX process exactly one local TPU chip."""
  env = dict(os.environ)
  env.update(TPU_VISIBLE_CHIPS=str(chip), TPU_VISIBLE_DEVICES=str(chip), TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1',
             TPU_PROCESS_BOUNDS='1,1,1', TPU_PROCESS_PORT=str(8476 + chip), CLOUD_TPU_TASK_ID='0',
             TPU_PROCESS_ADDRESSES=f'localhost:{8476 + chip}', JAX_PLATFORMS='tpu')
  return env


# --------------------------------------------------------------------------------------------------------------------
# HF reference (torch only)
# --------------------------------------------------------------------------------------------------------------------
def hf_build_tiny(variant, out_dir, seed):
  import torch
  import transformers_plugin
  transformers_plugin.register()
  from transformers_plugin import OlmicroConfig, OlmicroForCausalLM
  torch.manual_seed(seed)
  # the 275M special ids (pad 100277, eos 100257) are outside the tiny vocab; nn.Embedding rejects that padding_idx
  cfg = OlmicroConfig(**TINY[variant], initializer_range=0.05, dtype='float32', pad_token_id=0, eos_token_id=None,
                      bos_token_id=None)
  model = OlmicroForCausalLM(cfg).eval().float()
  g = torch.Generator().manual_seed(seed + 1)
  with torch.no_grad():
    for name, p in model.named_parameters():
      if name.endswith('norm.weight') or 'layernorm' in name:
        # norm scales start at ones; randomise them so a swapped or dropped norm cannot hide
        p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
      elif name == 'lm_head.weight':
        p.mul_(6.0)   # larger logits: argmax margins well above fp32 noise
  model.save_pretrained(out_dir, safe_serialization=True)
  return model


def hf_greedy_nocache(model, prompt, n):
  import torch
  ids = torch.tensor([prompt])
  out = []
  with torch.no_grad():
    for _ in range(n):
      nxt = int(model(ids, use_cache=False).logits[0, -1].argmax())
      out.append(nxt)
      ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
  return out


def cmd_m0_hf(args):
  import torch
  torch.set_num_threads(16)
  work = pathlib.Path(args.work) / args.variant
  work.mkdir(parents=True, exist_ok=True)
  seed = 1000 + ord(args.variant)
  model = hf_build_tiny(args.variant, work / 'hf', seed)
  rng = np.random.default_rng(seed)
  vocab = TINY[args.variant]['vocab_size']
  out = {}
  with torch.no_grad():
    for n in SEQ_LENS:
      toks = rng.integers(0, vocab, size=n).astype(np.int32)
      out[f'tokens_{n}'] = toks
      out[f'logits_{n}'] = model(torch.tensor(toks[None]).long(), use_cache=False).logits[0].float().numpy()
    prompt = rng.integers(0, vocab, size=GREEDY_PROMPT).astype(np.int32)
    gen = model.generate(torch.tensor(prompt[None]).long(), max_new_tokens=GREEDY_NEW, do_sample=False,
                         attention_mask=torch.ones(1, GREEDY_PROMPT, dtype=torch.long), pad_token_id=0, eos_token_id=None)
    out['greedy_prompt'] = prompt
    out['greedy_cache'] = gen[0, GREEDY_PROMPT:].numpy().astype(np.int32)
  out['greedy_nocache'] = np.array(hf_greedy_nocache(model, prompt.tolist(), GREEDY_NEW), dtype=np.int32)
  np.savez(work / 'hf_ref.npz', **out)
  same = bool((out['greedy_cache'] == out['greedy_nocache']).all())
  log(f'M0-HF {args.variant}: saved {len(SEQ_LENS)} logit sets; HF generate(cache) == no-cache greedy: {same}')


# --------------------------------------------------------------------------------------------------------------------
# MaxText side (JAX, one chip)
# --------------------------------------------------------------------------------------------------------------------
def assert_one_chip():
  import jax
  devs = jax.local_devices()
  if len(devs) != 1 or devs[0].platform != 'tpu':
    raise RuntimeError(f'expected exactly one local TPU chip, got {devs}')


def mt_config(mt_root, overrides):
  from maxtext.configs import pyconfig
  argv = ['parity', f'{mt_root}/src/maxtext/configs/base.yml'] + [f'{k}={v}' for k, v in overrides.items()]
  return pyconfig.initialize(argv)


FP32 = dict(dtype='float32', weight_dtype='float32', matmul_precision='highest', float32_logits='true',
            float32_qk_product='true', activations_in_float32='true', logits_dot_in_fp32='true', attention='dot_product')


def olmicro_overrides(hf_cfg, scan, max_target, max_prefill, run_dir, ckpt=None):
  o = dict(model_name='olmicro-275m', override_model_config='true',
           base_emb_dim=hf_cfg['hidden_size'], base_num_decoder_layers=hf_cfg['num_hidden_layers'],
           base_num_query_heads=hf_cfg['num_attention_heads'], base_num_kv_heads=hf_cfg['num_key_value_heads'],
           head_dim=hf_cfg['head_dim'], base_mlp_dim=hf_cfg['intermediate_size'], vocab_size=hf_cfg['vocab_size'],
           gdn_key_head_dim=hf_cfg['linear_key_head_dim'], gdn_value_head_dim=hf_cfg['linear_value_head_dim'],
           gdn_num_key_heads=hf_cfg['linear_num_key_heads'], gdn_num_value_heads=hf_cfg['linear_num_value_heads'],
           gdn_conv_kernel_dim=hf_cfg['linear_conv_kernel_dim'],
           gdn_beta_scale=2.0 if hf_cfg['linear_allow_neg_eigval'] else 1.0,
           embedding_scale=repr(float(hf_cfg['embed_scale'])), embedding_norm_epsilon=hf_cfg['embedding_norm_eps'],
           normalization_layer_epsilon=hf_cfg['rms_norm_eps'],
           scan_layers=str(bool(scan)).lower(), per_device_batch_size=1, max_target_length=max_target,
           max_prefill_predict_length=max_prefill, skip_jax_distributed_system='true', enable_checkpointing='false',
           async_checkpointing='false', run_name='olmicro-parity', base_output_directory=str(run_dir),
           ici_fsdp_parallelism=1, **FP32)
  if hf_cfg.get('tie_word_embeddings'):
    raise ValueError('tied embeddings are not expected for OLMicro')
  assert hf_cfg['layer_types'] == ['full_attention' if i % 5 == 4 else 'linear_attention'
                                   for i in range(hf_cfg['num_hidden_layers'])], hf_cfg['layer_types']
  assert hf_cfg.get('use_attention_gate', True) and hf_cfg.get('use_head_qk_norm', True)
  if ckpt:
    o['load_parameters_path'] = str(ckpt)
    o['enable_checkpointing'] = 'true'   # MaxText refuses load_parameters_path without it
  return o


def load_safetensors_dir(hf_dir):
  from safetensors.numpy import load_file
  state = {}
  for f in sorted(pathlib.Path(hf_dir).glob('*.safetensors')):
    for k, v in load_file(str(f)).items():
      state[k] = v
  return state


def load_safetensors_fp32(hf_dir):
  """bf16 checkpoints: safetensors.numpy cannot read bf16, so go through torch."""
  from safetensors import safe_open
  state = {}
  for f in sorted(pathlib.Path(hf_dir).glob('*.safetensors')):
    with safe_open(str(f), framework='pt') as fh:
      for k in fh.keys():
        state[k] = fh.get_tensor(k).float().numpy()
  return state


def convert(hf_dir, config, out_dir):
  """HF safetensors -> MaxText orbax checkpoint with the olmicro-275m mapping/hooks; every HF tensor must be used."""
  import jax
  from maxtext.checkpoint_conversion import to_maxtext as tm
  from maxtext.checkpoint_conversion.utils.param_mapping import HOOK_FNS, PARAM_MAPPING
  from maxtext.checkpoint_conversion.utils.utils import save_weights_to_checkpoint, validate_and_filter_param_map_keys
  hf_cfg = json.loads((pathlib.Path(hf_dir) / 'config.json').read_text())
  state = load_safetensors_fp32(hf_dir)
  param_map = PARAM_MAPPING['olmicro-275m'](hf_cfg, config, config.scan_layers)
  hooks = HOOK_FNS['olmicro-275m'](hf_cfg, config, config.scan_layers, saving_to_hf=False)
  abstract, treedef = tm.get_maxtext_model_info(config)
  keys = validate_and_filter_param_map_keys(param_map.keys(), abstract.keys())
  used = []

  def getter(k):
    if k not in state:
      raise KeyError(f'HF key {k} not in checkpoint')
    used.append(k)
    return np.asarray(state[k], dtype=np.float32)

  final = [None] * len(abstract)
  for key in keys:
    idx, shape = tm._get_maxtext_indices_and_shapes(key, abstract)  # pylint: disable=protected-access
    load_fn = tm._get_hf_loading_function(param_map[key], getter, hooks.get(key), shape, config, key)  # pylint: disable=protected-access
    tm._get_maxtext_weight(load_fn, idx, shape, key, final, 'float32', False)  # pylint: disable=protected-access
  missing = [k for k, (i, _) in abstract.items() if final[i] is None]
  unused = sorted(set(state) - set(used))
  dup = sorted({k for k in used if used.count(k) > 1})
  if missing or unused or dup:
    raise RuntimeError(f'conversion coverage: missing MaxText {missing[:5]}, unused HF {unused[:5]}, reused HF {dup[:5]}')
  weights = jax.tree_util.tree_unflatten(treedef, final)
  save_weights_to_checkpoint(str(out_dir), weights, 1, config.checkpoint_storage_use_ocdbt,
                             config.checkpoint_storage_use_zarr3, config=config)
  return pathlib.Path(out_dir) / '0' / 'items'


def mt_forward_fn(config):
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from maxtext.common.common_types import MODEL_MODE_TRAIN
  from maxtext.utils import maxtext_utils, model_creation_utils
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
    with mesh:
      return np.asarray(fwd(state, jnp.asarray(np.asarray(tokens, dtype=np.int32)[None])), dtype=np.float32)[0]
  return run


def tree_sha256(tree):
  import jax
  h = hashlib.sha256()
  for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
    h.update(jax.tree_util.keystr(path).encode())
    h.update(np.asarray(leaf).tobytes())
  return h.hexdigest()


def engine_greedy(config, prompt, n_new, return_param_hash=False):
  """MaxEngine prefill + generate (greedy). Returns tokens and the logits that chose them."""
  import jax
  from maxtext.inference.maxengine import maxengine
  engine = maxengine.MaxEngine(config)
  rng = jax.random.PRNGKey(0)
  params = engine.load_params(rng)
  param_hash = tree_sha256(params) if return_param_hash else None
  padded = np.zeros(config.max_prefill_predict_length, dtype=np.int32)
  padded[:len(prompt)] = prompt
  prefix, first = engine.prefill(params=params, padded_tokens=padded, true_length=len(prompt), rng=rng, slot=0)
  tokens = [int(first.get_result_at_slot(0).tokens.item())]
  logits = [np.asarray(prefix['logits'], dtype=np.float32).reshape(-1, prefix['logits'].shape[-1])[0]]
  state = engine.init_decode_state(rng)
  state = engine.insert(prefix, state, slot=0)
  for _ in range(n_new - 1):
    state, res = engine.generate(params, state, rng=rng)
    tokens.append(int(res.get_result_at_slot(0).tokens.item()))
    logits.append(np.asarray(state['logits'], dtype=np.float32).reshape(-1, state['logits'].shape[-1])[0])
  if return_param_hash:
    return tokens, np.stack(logits), param_hash
  return tokens, np.stack(logits)


def cmd_m0_mt(args):
  assert_one_chip()
  work = pathlib.Path(args.work) / args.variant
  hf_dir = work / 'hf'
  hf_cfg = json.loads((hf_dir / 'config.json').read_text())
  ref = np.load(work / 'hf_ref.npz')
  tag = f'scan{args.scan}'
  run_dir = work / f'mt-{tag}'
  max_t = max(max(SEQ_LENS), GREEDY_PROMPT + GREEDY_NEW + 24)
  cfg0 = mt_config(args.maxtext, olmicro_overrides(hf_cfg, args.scan, max_t, GREEDY_PREFILL, run_dir))
  ckpt = convert(hf_dir, cfg0, run_dir / 'ckpt')
  cfg = mt_config(args.maxtext, olmicro_overrides(hf_cfg, args.scan, max_t, GREEDY_PREFILL, run_dir, ckpt))
  res = dict(variant=args.variant, scan=args.scan)
  fwd = mt_forward_fn(cfg)
  diffs = {}
  for n in SEQ_LENS:
    mt = fwd(ref[f'tokens_{n}'])
    diffs[n] = float(np.abs(mt - ref[f'logits_{n}']).max())
  res['max_abs_dlogit'] = diffs
  res['max_abs_logit'] = float(max(np.abs(ref[f'logits_{n}']).max() for n in SEQ_LENS))
  res['logits_pass'] = all(d < TOL_FP32 for d in diffs.values())
  if not args.scan:
    prompt = ref['greedy_prompt']
    toks, eng_logits = engine_greedy(cfg, prompt, GREEDY_NEW)
    res['greedy_engine'] = toks
    res['greedy_match_hf'] = toks == ref['greedy_cache'].tolist()
    first_div = next((i for i, (a, b) in enumerate(zip(toks, ref['greedy_cache'].tolist())) if a != b), None)
    res['greedy_first_divergence'] = first_div
    full = fwd(np.concatenate([prompt, np.array(toks[:-1], dtype=np.int32)]))
    full_at = full[len(prompt) - 1:]
    res['prefill_decode_vs_full_max_abs'] = float(np.abs(eng_logits - full_at).max())
    res['prefill_decode_pass'] = res['prefill_decode_vs_full_max_abs'] < TOL_FP32
  (work / f'mt-{tag}.json').write_text(json.dumps(res, indent=1))
  log(f'M0-MT {args.variant} {tag}: ' + json.dumps({k: v for k, v in res.items() if k != 'greedy_engine'}))


def cmd_m0_diag(args):
  """Debugging aid for an M0 logit miss (not a gate): the HF model in float64 as a reference, then the same MaxText
  forward (scan 0, fp32 settings) on --platform tpu (one chip) or cpu. Says whether the miss is the port or the
  platform's fp32 arithmetic: the HF fp32 noise floor is |HF32 - HF64|; a correct port on CPU should sit near it."""
  import torch
  work = pathlib.Path(args.work) / args.variant
  hf_dir = work / 'hf'
  hf_cfg = json.loads((hf_dir / 'config.json').read_text())
  ref = np.load(work / 'hf_ref.npz')
  f64 = work / ('hf64true_ref.npz' if args.true_fp64 else 'hf64_ref.npz')
  if not f64.exists():
    import transformers_plugin
    transformers_plugin.register()
    from transformers_plugin import OlmicroForCausalLM
    torch.set_num_threads(16)
    if args.true_fp64:
      # the plugin computes RMSNorm, the gated norm, the GDN gates/recurrence and the attention softmax in fp32 even
      # for a float64 model (explicit .to(torch.float32) / .float()); in this process only, make both mean float64
      from transformers_plugin import modeling_olmicro as mo
      real_torch = mo.torch

      class _Torch64:
        def __getattr__(self, name):
          return real_torch.float64 if name == 'float32' else getattr(real_torch, name)
      mo.torch = _Torch64()
      torch.Tensor.float = lambda self, *a, **k: self.to(torch.float64)
    m64 = OlmicroForCausalLM.from_pretrained(hf_dir, dtype=torch.float64).eval().double()
    out = {}
    with torch.no_grad():
      for n in SEQ_LENS:
        out[f'logits_{n}'] = m64(torch.tensor(ref[f'tokens_{n}'][None]).long(), use_cache=False).logits[0].numpy()
    tmp = f64.with_suffix('.tmp.npz')
    np.savez(tmp, **out)
    tmp.replace(f64)
  r64 = np.load(f64)
  import jax
  devs = jax.local_devices()
  if args.platform == 'tpu':
    assert_one_chip()
  elif len(devs) != 1 or devs[0].platform != 'cpu':
    raise RuntimeError(f'expected one CPU device (run with JAX_PLATFORMS=cpu), got {devs}')
  run_dir = work / f'diag-{args.platform}{"-true64" if args.true_fp64 else ""}'   # fresh checkpoint dir per kind
  max_t = max(max(SEQ_LENS), GREEDY_PROMPT + GREEDY_NEW + 24)
  extra = dict(hardware='cpu') if args.platform == 'cpu' else {}
  cfg0 = mt_config(args.maxtext, {**olmicro_overrides(hf_cfg, 0, max_t, GREEDY_PREFILL, run_dir), **extra})
  ckpt = convert(hf_dir, cfg0, run_dir / 'ckpt')
  cfg = mt_config(args.maxtext, {**olmicro_overrides(hf_cfg, 0, max_t, GREEDY_PREFILL, run_dir, ckpt), **extra})
  fwd = mt_forward_fn(cfg)
  res = dict(variant=args.variant, platform=args.platform, rows={})
  if args.true_fp64:
    for n in SEQ_LENS:   # the patched model must really be float64 throughout: it differs from the mixed reference
      res.setdefault('true64_vs_mixed64', {})[n] = float(np.abs(r64[f'logits_{n}'] - np.load(work / 'hf64_ref.npz')[
          f'logits_{n}']).max()) if (work / 'hf64_ref.npz').exists() else None
  for n in SEQ_LENS:
    mt, h32, h64 = fwd(ref[f'tokens_{n}']), ref[f'logits_{n}'], r64[f'logits_{n}']
    res['rows'][n] = dict(mt_vs_hf32=float(np.abs(mt - h32).max()), mt_vs_hf64=float(np.abs(mt - h64).max()),
                          hf32_vs_hf64=float(np.abs(h32 - h64).max()), max_abs_logit=float(np.abs(h64).max()))
  for k in ('mt_vs_hf32', 'mt_vs_hf64', 'hf32_vs_hf64'):
    res[k] = max(r[k] for r in res['rows'].values())
  res['reference'] = 'hf float64, plugin fp32 casts patched to float64' if args.true_fp64 else 'hf float64 (plugin fp32 casts kept)'
  (work / f'diag-{args.platform}{"-true64" if args.true_fp64 else ""}.json').write_text(json.dumps(res, indent=1))
  log(f'M0-DIAG {args.variant} {args.platform}: ' + json.dumps({k: v for k, v in res.items() if k != 'rows'}))


def cmd_m0_layers(args):
  """Debugging aid (not a gate): per-layer outputs of MaxText (scan 0, fp32) vs the HF model in fp32 and fp64 on the
  longest M0 sequence. HF layer outputs come from forward hooks on model.model.layers[i]; MaxText ones from a
  jax.debug.callback wrapped around OlmicroDecoderLayer.__call__ in this process only (the fork is not changed).
  A port error in layer i shows as |MT_i - HF64_i| well above the HF fp32 floor |HF32_i - HF64_i| from i on."""
  import torch
  import transformers_plugin
  transformers_plugin.register()
  from transformers_plugin import OlmicroForCausalLM
  torch.set_num_threads(16)
  work = pathlib.Path(args.work) / args.variant
  hf_dir = work / 'hf'
  hf_cfg = json.loads((hf_dir / 'config.json').read_text())
  ref = np.load(work / 'hf_ref.npz')
  n = max(SEQ_LENS)
  toks = ref[f'tokens_{n}']

  def hf_layers(dtype):
    m = OlmicroForCausalLM.from_pretrained(hf_dir, dtype=dtype).eval().to(dtype)
    outs = {}
    hooks = [m.model.embed_norm.register_forward_hook(lambda mod, i, o: outs.__setitem__('emb', o))]
    for i, lyr in enumerate(m.model.layers):
      hooks.append(lyr.register_forward_hook(
          lambda mod, inp, o, i=i: outs.__setitem__(i, o[0] if isinstance(o, tuple) else o)))
    with torch.no_grad():
      logits = m(torch.tensor(toks[None]).long(), use_cache=False).logits[0]
    for h in hooks:
      h.remove()
    res = {k: v[0].double().numpy() for k, v in outs.items()}
    res['logits'] = logits.double().numpy()
    return res
  h64, h32 = hf_layers(torch.float64), hf_layers(torch.float32)

  import jax
  from maxtext.models import olmicro
  if args.platform == 'tpu':
    assert_one_chip()
  elif jax.local_devices()[0].platform != 'cpu':
    raise RuntimeError('run with JAX_PLATFORMS=cpu')
  got = {}
  orig = olmicro.OlmicroDecoderLayer.__call__

  def wrapped(self, inputs, *a, **k):
    out = orig(self, inputs, *a, **k)
    jax.debug.callback(lambda x, i=self.layer_idx: got.__setitem__(i, np.asarray(x, dtype=np.float64)[0]), out[0])
    return out
  olmicro.OlmicroDecoderLayer.__call__ = wrapped
  run_dir = work / f'layers-{args.platform}'
  max_t = max(max(SEQ_LENS), GREEDY_PROMPT + GREEDY_NEW + 24)
  extra = dict(hardware='cpu') if args.platform == 'cpu' else {}
  cfg0 = mt_config(args.maxtext, {**olmicro_overrides(hf_cfg, 0, max_t, GREEDY_PREFILL, run_dir), **extra})
  ckpt = convert(hf_dir, cfg0, run_dir / 'ckpt')
  cfg = mt_config(args.maxtext, {**olmicro_overrides(hf_cfg, 0, max_t, GREEDY_PREFILL, run_dir, ckpt), **extra})
  got['logits'] = mt_forward_fn(cfg)(toks).astype(np.float64)
  jax.effects_barrier()
  rows = {}
  for key in list(range(hf_cfg['num_hidden_layers'])) + ['logits']:
    if key not in got:
      rows[str(key)] = 'missing'
      continue
    scale = float(np.abs(h64[key]).max())
    rows[str(key)] = dict(kind=('full_attention' if key != 'logits' and hf_cfg['layer_types'][key] == 'full_attention'
                                else 'gdn' if key != 'logits' else 'head'),
                          scale=scale, mt_vs_hf64=float(np.abs(got[key] - h64[key]).max()),
                          hf32_vs_hf64=float(np.abs(h32[key] - h64[key]).max()),
                          mt_vs_hf32=float(np.abs(got[key] - h32[key]).max()))
  res = dict(variant=args.variant, platform=args.platform, seq_len=n, rows=rows)
  (work / f'layers-{args.platform}.json').write_text(json.dumps(res, indent=1))
  log(f'M0-LAYERS {args.variant} {args.platform}: ' + ' '.join(
      f"{k}:{r['mt_vs_hf64'] / r['scale']:.1e}/{r['hf32_vs_hf64'] / r['scale']:.1e}" if isinstance(r, dict) else f'{k}:{r}'
      for k, r in rows.items()))


# --------------------------------------------------------------------------------------------------------------------
# gdn_beta_scale = 1.0 reproduces the unmodified Qwen GDN path (patched vs pristine tree)
# --------------------------------------------------------------------------------------------------------------------
QWEN_TINY = dict(model_name='qwen3.5-4b', override_model_config='true', base_emb_dim=256, base_num_decoder_layers=8,
                 base_num_query_heads=4, base_num_kv_heads=2, head_dim=64, base_mlp_dim=512, vocab_size=512,
                 gdn_key_head_dim=32, gdn_value_head_dim=32, gdn_num_key_heads=2, gdn_num_value_heads=4,
                 per_device_batch_size=1, max_target_length=160, max_prefill_predict_length=128,
                 skip_jax_distributed_system='true', enable_checkpointing='false', async_checkpointing='false',
                 run_name='qwen-beta1', ici_fsdp_parallelism=1, scan_layers='false', init_weights_seed=7)


def cmd_beta1(args):
  root = pathlib.Path(args.tree)
  sys.path.insert(0, str(root / 'src'))
  import maxtext
  assert pathlib.Path(maxtext.__file__).resolve().is_relative_to(root.resolve()), maxtext.__file__
  if not args.explicit:   # the pristine tree must be exactly d1e1677 (marker written when the bundle was built)
    rev = (root / 'REVISION').read_text().strip()
    assert rev.startswith('d1e1677'), rev
    assert 'gdn_beta_scale' not in (root / 'src/maxtext/models/qwen3.py').read_text()
  assert_one_chip()
  import jax
  import jax.numpy as jnp
  from flax import nnx
  from maxtext.common.common_types import MODEL_MODE_TRAIN
  from maxtext.utils import maxtext_utils, model_creation_utils
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  o = dict(QWEN_TINY, base_output_directory=str(out / 'run'), **FP32)
  if args.dtype == 'bf16':
    o.update(dtype='bfloat16', weight_dtype='bfloat16', matmul_precision='default', activations_in_float32='false')
  if args.explicit:
    o['gdn_beta_scale'] = 1.0
  config = mt_config(root, o)
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  model = model_creation_utils.from_pretrained(config, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  params = nnx.state(model, nnx.Param)
  h = hashlib.sha256()
  for leaf in jax.tree_util.tree_leaves(params):
    h.update(np.asarray(leaf, dtype=np.float32).tobytes())
  rng = np.random.default_rng(3)
  toks = rng.integers(0, 512, size=(1, 150)).astype(np.int32)
  with mesh:
    logits = model(decoder_input_tokens=jnp.asarray(toks), decoder_positions=jnp.arange(150, dtype=jnp.int32)[None],
                   decoder_segment_ids=jnp.ones((1, 150), jnp.int32), enable_dropout=False)
  # decode path (prefill chunk + jax_ar_gated_delta_rule steps): MaxEngine with its own seeded random init, which is
  # deterministic, so the patched and pristine trees decode with the same weights if their init is the same.
  # In bf16 the unmodified tree cannot insert its fp32 GDN state into a bf16 cache (fixed in the patched kvcache.py),
  # so a decode failure is recorded rather than raised.
  meta = dict(params_sha256=h.hexdigest(), maxtext=maxtext.__file__)
  arrays = dict(logits=np.asarray(logits, dtype=np.float32))
  try:
    toks_d, logits_d, eng_hash = engine_greedy(config, toks[0, :100], 8, return_param_hash=True)
    arrays.update(decode_logits=logits_d, decode_tokens=np.array(toks_d))
    meta['engine_params_sha256'] = eng_hash
  except Exception as e:  # pylint: disable=broad-except
    meta['decode_error'] = f'{type(e).__name__}: {str(e)[:300]}'
  np.savez(out / 'beta1.npz', **arrays)
  (out / 'beta1.json').write_text(json.dumps(meta))
  log(f'BETA1 {root.name} {args.dtype} explicit={args.explicit}: ' + json.dumps(meta))


# --------------------------------------------------------------------------------------------------------------------
# M1: real allenai/olmicro-275m-base weights (downloaded read-only on this VM, revision-pinned)
# --------------------------------------------------------------------------------------------------------------------
REPO_ID = 'allenai/olmicro-275m-base'
REVISIONS = ('main', 'stage1-step0161186')
M1_BUCKETS = (128, 1024, 4096, 16384)
M1_PER_BUCKET = 16                     # 16 prompts x 4 lengths = 64 prompts
M1_GREEDY_PROMPTS, M1_GREEDY_PROMPT_LEN, M1_GREEDY_NEW = 16, 256, 128
BF16 = dict(dtype='bfloat16', weight_dtype='bfloat16', attention='dot_product')
# OLMicro config.json fields our olmicro-275m.yml / hf_model_configs.py assume
CONFIG_KEYS = ('vocab_size', 'hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads',
               'num_key_value_heads', 'head_dim', 'rms_norm_eps', 'tie_word_embeddings', 'layer_types',
               'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim', 'linear_value_head_dim',
               'linear_conv_kernel_dim', 'linear_allow_neg_eigval', 'embed_scale', 'embedding_norm_eps',
               'use_attention_gate', 'use_head_qk_norm', 'hidden_act', 'attention_bias')
TOKENIZER_PROBES = ['2024', 'In 2024, 3.14159 and 1,000,000 were\tseparated\tby tabs.', 'def f(x):\n\treturn x**2  # ok?!',
                    'naïve café — “quotes” — 日本語のテキスト 🙂', "It's   multiple    spaces...and;;punctuation!!"]


def rev_sha(work, rev):
  """The commit a revision was resolved to by m1-fetch (snapshots, conversions and results are keyed by it)."""
  return json.loads((pathlib.Path(work) / 'm1-fetch.json').read_text())[rev]['commit']


def rev_dir(work, rev):
  return pathlib.Path(work) / 'hf' / rev_sha(work, rev)


def mt_dir(work, rev, scan=False):
  return pathlib.Path(work) / 'mt' / (rev_sha(work, rev) + ('-scan' if scan else ''))


def tok_load(d):
  """The model repo's tokenizer (TokenizersBackend over tokenizer.json, as AI2 recommends)."""
  import transformers_plugin
  transformers_plugin.register_config()   # config.json has model_type olmicro
  from transformers import AutoTokenizer
  return AutoTokenizer.from_pretrained(str(d))


def cmd_m1_fetch(args):
  """Resolve each revision to its commit, download it read-only (no token), and check config, code and tokenizer."""
  from huggingface_hub import HfApi, snapshot_download
  api = HfApi()
  out = {}
  for rev in REVISIONS:
    sha = api.model_info(REPO_ID, revision=rev, token=False).sha
    d = pathlib.Path(args.work) / 'hf' / sha
    snapshot_download(REPO_ID, revision=sha, local_dir=str(d), token=False)
    out[rev] = dict(commit=sha, files=sorted(p.name for p in d.iterdir() if p.is_file()))
  (pathlib.Path(args.work) / 'm1-fetch.json').write_text(json.dumps(out, indent=1))
  from maxtext.checkpoint_conversion.utils.hf_model_configs import olmicro_275m_dict
  import transformers_plugin
  plugin_dir = pathlib.Path(transformers_plugin.__file__).parent
  for rev in REVISIONS:
    d = rev_dir(args.work, rev)
    cfg = json.loads((d / 'config.json').read_text())
    out[rev]['config_mismatch'] = {k: (cfg.get(k), olmicro_275m_dict.get(k)) for k in CONFIG_KEYS
                                   if cfg.get(k, olmicro_275m_dict.get(k)) != olmicro_275m_dict.get(k)}
    out[rev]['config_missing'] = [k for k in CONFIG_KEYS if k not in cfg]
    for name in ('modeling_olmicro.py', 'configuration_olmicro.py'):
      repo_code, plugin_code = d / name, plugin_dir / name
      out[rev][f'{name}_matches_plugin'] = (repo_code.exists() and repo_code.read_bytes() == plugin_code.read_bytes())
    out[rev]['tokenizer'] = tokenizer_check(d)
  (pathlib.Path(args.work) / 'm1-fetch.json').write_text(json.dumps(out, indent=1))
  log('M1-FETCH ' + json.dumps({r: dict(commit=v['commit'][:12], config_mismatch=v['config_mismatch'],
                                        config_missing=v['config_missing'],
                                        modeling=v['modeling_olmicro.py_matches_plugin'],
                                        configuration=v['configuration_olmicro.py_matches_plugin'],
                                        tokenizer_ok=v['tokenizer']['all_equal'])
                                for r, v in out.items()}))


def tokenizer_check(d):
  """Our path (MaxText HFTokenizer, add_bos/eos off) vs the model repo's tokenizer and raw tokenizer.json."""
  import tokenizers
  from maxtext.input_pipeline.tokenizer import build_tokenizer
  repo = tok_load(d)
  ours = build_tokenizer(str(d), 'huggingface', False, False, None)
  raw = tokenizers.Tokenizer.from_file(str(d / 'tokenizer.json'))
  texts = TOKENIZER_PROBES + [t[:4000] for t in corpus_texts()[:40]]
  bad = []
  for t in texts:
    a, b, c = ours.encode(t), repo.encode(t, add_special_tokens=False), raw.encode(t, add_special_tokens=False).ids
    if not (a == b == c):
      bad.append(t[:60])
  probe = repo.convert_ids_to_tokens(repo.encode('2024', add_special_tokens=False))
  # AI2: the Olmo 3 pre-tokenizer splits "2024" as "202" + "4"; eos 100257, pad 100277, no BOS added
  expected = (probe == ['202', '4'] and repo.eos_token_id == 100257 and repo.pad_token_id == 100277
              and ours.encode('a') == raw.encode('a', add_special_tokens=False).ids)
  return dict(all_equal=not bad and expected, mismatches=bad[:5], n_texts=len(texts), tokens_2024=probe,
              tokenizer_class=type(repo).__name__, eos=repo.eos_token_id, pad=repo.pad_token_id, bos=repo.bos_token_id,
              ours_adds_bos=ours.encode('a') != raw.encode('a', add_special_tokens=False).ids)


def corpus_texts():
  """Real text available on the VM, deterministic: MaxText docs (prose) and transformers modeling files (code)."""
  import transformers
  mt_docs = sorted(pathlib.Path(os.environ.get('OLMICRO_MAXTEXT', '.')).glob('docs/**/*.md'))
  code = sorted(pathlib.Path(transformers.__file__).parent.glob('models/*/modeling_*.py'))
  prose = [p.read_text(errors='replace') for p in mt_docs if p.stat().st_size > 2000]
  code_t = [p.read_text(errors='replace') for p in code]
  out = []
  for a, b in zip(prose, code_t):   # interleave prose and code
    out += [a, b]
  return out


def make_prompts(tok, n, length, seed):
  """n prompts of exactly `length` tokens: half prose, half code, each a run of consecutive corpus files."""
  texts = corpus_texts()
  prose, code = texts[0::2], texts[1::2]
  rng = np.random.default_rng(seed)
  prompts = []
  for i in range(n):
    pool = prose if i % 2 == 0 else code
    j = int(rng.integers(len(pool)))
    ids = []
    while len(ids) < length:
      ids += tok.encode(pool[j % len(pool)], add_special_tokens=False) + [tok.eos_token_id]
      j += 1
    prompts.append(np.array(ids[:length], dtype=np.int32))
  return prompts


def hf_load(d):
  import torch
  import transformers_plugin
  transformers_plugin.register()
  from transformers_plugin import OlmicroForCausalLM
  return OlmicroForCausalLM.from_pretrained(str(d), dtype=torch.float32).eval()


def kl_top1(hf_logits, mt_logits, chunk=2048):
  """Per-position KL(HF || MaxText) and top-1 agreement, fp32 on CPU."""
  import torch
  kls, agree = [], []
  for s in range(0, hf_logits.shape[0], chunk):
    p = torch.log_softmax(torch.from_numpy(hf_logits[s:s + chunk]).float(), -1)
    q = torch.log_softmax(torch.from_numpy(mt_logits[s:s + chunk]).float(), -1)
    kls.append((p.exp() * (p - q)).sum(-1).numpy())
    agree.append((p.argmax(-1) == q.argmax(-1)).numpy())
  return np.concatenate(kls), np.concatenate(agree)


def m1_overrides(hf_cfg, prec, max_target, max_prefill, run_dir, ckpt):
  o = olmicro_overrides(hf_cfg, 0, max_target, max_prefill, run_dir, ckpt)
  for k in FP32:
    o.pop(k, None)
  o.update(FP32 if prec == 'fp32' else BF16)
  return o


def m1_convert(args, rev):
  """One converted fp32 checkpoint per revision (the bf16 weights are exact in fp32), reused by every job."""
  d = rev_dir(args.work, rev)
  ckpt_root = mt_dir(args.work, rev)
  items = ckpt_root / 'ckpt' / '0' / 'items'
  if not items.exists():
    hf_cfg = json.loads((d / 'config.json').read_text())
    cfg = mt_config(args.maxtext, olmicro_overrides(hf_cfg, 0, 256, 128, ckpt_root / 'run'))
    convert(d, cfg, ckpt_root / 'ckpt')
  return items


def cmd_m1_convert(args):
  for rev in REVISIONS:
    log(f'M1-CONVERT {rev}: {m1_convert(args, rev)}')


def cmd_m1_logits(args):
  assert_one_chip()
  import torch
  torch.set_num_threads(args.threads)
  d = rev_dir(args.work, args.rev)
  hf_cfg = json.loads((d / 'config.json').read_text())
  tok = tok_load(d)
  prompts = make_prompts(tok, M1_PER_BUCKET, args.length, seed=args.length)
  hf = hf_load(d)
  items = mt_dir(args.work, args.rev) / 'ckpt' / '0' / 'items'
  run_dir = mt_dir(args.work, args.rev) / f'run-{args.length}'
  fwds = {}
  for prec in ('fp32', 'bf16'):
    o = m1_overrides(hf_cfg, prec, args.length, 128, run_dir, items)
    o['attention'] = args.attention
    fwds[prec] = mt_forward_fn(mt_config(args.maxtext, o))
  acc = {prec: dict(kl=[], agree=[]) for prec in fwds}
  t0 = time.time()
  for ids in prompts:
    with torch.no_grad():
      ref = hf(torch.from_numpy(ids[None]).long(), use_cache=False).logits[0].float().numpy()
    for prec, fwd in fwds.items():
      kl, agree = kl_top1(ref, fwd(ids))
      acc[prec]['kl'].append(kl)
      acc[prec]['agree'].append(agree)
  res = dict(rev=args.rev, length=args.length, prompts=len(prompts), seconds=round(time.time() - t0),
             attention=args.attention)
  for prec, a in acc.items():
    kl, agree = np.concatenate(a['kl']), np.concatenate(a['agree'])
    res[prec] = dict(top1=float(agree.mean()), mean_kl=float(kl.mean()), p99_kl=float(np.quantile(kl, 0.99)),
                     max_kl=float(kl.max()), positions=int(kl.size))
  out = pathlib.Path(args.work) / f'm1-logits-{args.rev}-{args.length}.json'
  out.write_text(json.dumps(res, indent=1))
  log('M1-LOGITS ' + json.dumps(res))


def cmd_m1_greedy(args):
  assert_one_chip()
  import torch
  torch.set_num_threads(args.threads)
  d = rev_dir(args.work, args.rev)
  hf_cfg = json.loads((d / 'config.json').read_text())
  tok = tok_load(d)
  prompts = make_prompts(tok, M1_GREEDY_PROMPTS, M1_GREEDY_PROMPT_LEN, seed=7)
  hf = hf_load(d)
  items = mt_dir(args.work, args.rev) / 'ckpt' / '0' / 'items'
  run_dir = mt_dir(args.work, args.rev) / 'run-greedy'
  cfg = mt_config(args.maxtext, m1_overrides(hf_cfg, 'fp32', M1_GREEDY_PROMPT_LEN + M1_GREEDY_NEW + 64,
                                             M1_GREEDY_PROMPT_LEN, run_dir, items))
  import jax
  from maxtext.inference.maxengine import maxengine
  engine = maxengine.MaxEngine(cfg)
  rng = jax.random.PRNGKey(0)
  params = engine.load_params(rng)
  rows = []
  for ids in prompts:
    with torch.no_grad():
      gen = hf.generate(torch.from_numpy(ids[None]).long(), max_new_tokens=M1_GREEDY_NEW, do_sample=False,
                        attention_mask=torch.ones(1, len(ids), dtype=torch.long), eos_token_id=None,
                        pad_token_id=tok.pad_token_id)
    ref = gen[0, len(ids):].numpy().tolist()
    prefix, first = engine.prefill(params=params, padded_tokens=ids, true_length=len(ids), rng=rng, slot=0)
    toks = [int(first.get_result_at_slot(0).tokens.item())]
    lg = [np.asarray(prefix['logits'], dtype=np.float32).reshape(-1, prefix['logits'].shape[-1])[0]]
    state = engine.insert(prefix, engine.init_decode_state(rng), slot=0)
    for _ in range(M1_GREEDY_NEW - 1):
      state, r = engine.generate(params, state, rng=rng)
      toks.append(int(r.get_result_at_slot(0).tokens.item()))
      lg.append(np.asarray(state['logits'], dtype=np.float32).reshape(-1, state['logits'].shape[-1])[0])
    div = next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b), None)
    row = dict(match=toks == ref, first_divergence=div)
    if div is not None:
      # margin of the reference at the divergence: how close was it to a tie?
      with torch.no_grad():
        ctx = np.concatenate([ids, np.array(ref[:div], dtype=np.int32)])
        hl = hf(torch.from_numpy(ctx[None]).long(), use_cache=False).logits[0, -1].float().numpy()
      top2 = np.sort(hl)[-2:]
      row.update(hf_top2_margin=float(top2[1] - top2[0]), mt_logit_gap_at_div=float(lg[div][toks[div]] - lg[div][ref[div]]))
    rows.append(row)
  res = dict(rev=args.rev, prompts=len(rows), all_match=all(r['match'] for r in rows),
             n_match=sum(r['match'] for r in rows), rows=rows)
  (pathlib.Path(args.work) / f'm1-greedy-{args.rev}.json').write_text(json.dumps(res, indent=1))
  log(f'M1-GREEDY {args.rev}: {res["n_match"]}/{res["prompts"]} identical; divergences '
      + json.dumps([r for r in rows if not r['match']]))


# --------------------------------------------------------------------------------------------------------------------
# M2: rollout parity through MaxTextVllmSampler + tpu-inference (fused GDN kernel with beta_scale)
# --------------------------------------------------------------------------------------------------------------------
M2_PROMPTS, M2_PROMPT_LEN, M2_NEW = 16, 256, 256
M2_TPUT = {8192: 64, 32768: 64}       # max new tokens -> number of sequences submitted in the throughput batch
M2_TOPK = 5                            # vLLM log-probs returned per greedy step (to read both tokens at a divergence)


def m2_convert_scanned(args, rev='main'):
  d = rev_dir(args.work, rev)
  root = mt_dir(args.work, rev, scan=True)
  items = root / 'ckpt' / '0' / 'items'
  if not items.exists():
    hf_cfg = json.loads((d / 'config.json').read_text())
    cfg = mt_config(args.maxtext, olmicro_overrides(hf_cfg, 1, 256, 128, root / 'run'))
    convert(d, cfg, root / 'ckpt')
  return items


def _flat_params(tree):
  """{path-without-wrappers: array} for an NNX state / pure dict; drops leading 'base'/'model' wrapper keys."""
  from flax import nnx
  from flax.traverse_util import flatten_dict
  if isinstance(tree, nnx.State):
    tree = tree.to_pure_dict()
  out = {}
  for k, v in flatten_dict(tree).items():
    k = tuple(str(x) for x in k)
    while k and k[0] in ('base', 'model'):
      k = k[1:]
    if hasattr(v, 'shape') and 'rngs' not in k and 'dropout' not in k:
      out[k] = v
  return out


def m2_sampler(args, max_model_len, hbm=0.5, check_sync=False):
  """MaxTextVllmSampler (vLLM running MaxTextForCausalLM) with weights synced from a scanned MaxText model."""
  # One chip: tpu-inference builds its 2-D (data, model) mesh unless NEW_MODEL_DESIGN is set, but the MaxText adapter's
  # logical rules name the full vllm.yml mesh (attn_dp, expert, ...). VllmSampler only sets this for data parallel > 1.
  os.environ['NEW_MODEL_DESIGN'] = '1'
  import jax
  import numpy as onp
  from flax import nnx
  import transformers_plugin
  transformers_plugin.register_config()          # vLLM parses the checkpoint's config.json (model_type olmicro)
  from tunix.generate.vllm_sampler import VllmConfig
  from tunix.generate import mappings
  from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
  from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmSampler, unroll_qwen_scanned_weights
  from maxtext.utils import model_creation_utils
  d = rev_dir(args.work, 'main')
  hf_cfg = json.loads((d / 'config.json').read_text())
  items = mt_dir(args.work, 'main', scan=True) / 'ckpt' / '0' / 'items'
  o = olmicro_overrides(hf_cfg, 1, max_model_len, 256, pathlib.Path(args.work) / 'm2-run', items)
  for k in FP32:
    o.pop(k, None)
  o.update(dtype='bfloat16', weight_dtype='float32', attention='dot_product')
  trainer_cfg = mt_config(args.maxtext, o)
  devices = jax.devices()
  model, _ = model_creation_utils.from_pretrained(trainer_cfg, devices=devices, model_mode=MODEL_MODE_AUTOREGRESSIVE,
                                                  wrap_with_tunix_adapter=True)
  state = nnx.state(model, nnx.Param)
  del model
  tok = tok_load(d)
  mesh = jax.sharding.Mesh(onp.array(devices).reshape(-1, 1), ('data', 'model'))
  maxtext_overrides = dict(model_name='olmicro-275m', model_call_mode='inference', log_config=False,
                           weight_dtype='bfloat16', max_target_length=max_model_len)
  vcfg = VllmConfig(mesh=mesh, hbm_utilization=hbm, init_with_random_weights=True, tensor_parallel_size=1,
                    data_parallel_size=1, mapping_config=mappings.MappingConfig(),
                    additional_config=dict(maxtext_config=maxtext_overrides),
                    engine_kwargs=dict(model=str(d), max_model_len=max_model_len, async_scheduling=False,
                                       enable_prefix_caching=False, seed=0,
                                       hf_overrides=dict(architectures=['MaxTextForCausalLM'],
                                                         max_position_embeddings=max(max_model_len, 8192))))
  cycle = trainer_cfg.inhomogeneous_layer_cycle_interval
  sampler = MaxTextVllmSampler(tokenizer=tok, config=vcfg, converter=None, direct_maxtext_sync=True, scan_axis=1,
                               layer_pattern_length=cycle)
  sampler.update_params(state)
  sync = None
  if check_sync:
    # Direct sync only updates the intersection of source and (dummy-initialised) target: every target parameter must
    # have been written and equal the source cast to the target dtype.
    src = _flat_params(unroll_qwen_scanned_weights(state, scan_axis=1, pattern_length=cycle))
    dst = _flat_params(sampler.transformer_state)
    # the target state also holds the GDN layers' recurrent cache leaves (path component 'cache'); they are engine state,
    # not weights, and are not synced
    cache_leaves = sorted('.'.join(k) for k in dst if 'cache' in k)
    missing = sorted('.'.join(k) for k in dst if k not in src and 'cache' not in k)
    differ = []
    for k, v in dst.items():
      if k in src:
        a = onp.asarray(jax.device_get(v))
        b = onp.asarray(jax.device_get(src[k])).astype(a.dtype)
        if a.shape != b.shape or a.tobytes() != b.tobytes():
          differ.append('.'.join(k))
    sync = dict(target_params=len(dst) - len(cache_leaves), source_params=len(src), n_cache_leaves_skipped=len(cache_leaves),
                cache_leaves=cache_leaves[:5], missing_in_source=missing[:10], n_missing=len(missing),
                n_differ=len(differ), differ=differ[:10],
                n_compared=sum(1 for k in dst if k in src))
  return sampler, tok, sync


def vllm_generate(sampler, prompts, max_tokens, temperature, logprobs=None):
  """Token-id prompts through the sampler's vLLM engine (no per-request seed: tpu-inference raises 'JAX does not
  support per-request seed'; sampling draws from the engine RNG, seeded once with engine seed 0). With logprobs=k (>= 1; the pinned TPU runner collects
  nothing for 0) also returns the sampled token's log p and the top-k (token, log p) per step. logprobs_mode is
  vLLM's default raw_logprobs; at temperature 1, top-p 1, top-k -1 raw and processed agree."""
  from vllm import SamplingParams
  sp = SamplingParams(temperature=temperature, top_p=1.0, top_k=-1, max_tokens=max_tokens, ignore_eos=True,
                      logprobs=logprobs, detokenize=False)
  outs = sampler.llm.generate([{'prompt_token_ids': [int(t) for t in p]} for p in prompts], sp, use_tqdm=False)
  res = []
  for o in outs:
    c = o.outputs[0]
    r = dict(tokens=np.array(c.token_ids, dtype=np.int32), finish=c.finish_reason)
    if logprobs:
      r['logp'] = np.array([lp[t].logprob for t, lp in zip(c.token_ids, c.logprobs)], dtype=np.float32)
      top = [sorted(lp.items(), key=lambda kv: -kv[1].logprob)[:logprobs] for lp in c.logprobs]
      r['top_tok'] = np.array([[t for t, _ in row] + [-1] * (logprobs - len(row)) for row in top], dtype=np.int32)
      r['top_logp'] = np.array([[v.logprob for _, v in row] + [np.nan] * (logprobs - len(row)) for row in top],
                               dtype=np.float32)
    res.append(r)
  return res


def cmd_m2_vllm(args):
  assert_one_chip()
  work = pathlib.Path(args.work)
  d = rev_dir(work, 'main')
  prompts = make_prompts(tok_load(d), M2_PROMPTS, M2_PROMPT_LEN, seed=11)
  sampler, _, sync = m2_sampler(args, M2_PROMPT_LEN + M2_NEW + 64, check_sync=True)
  greedy = vllm_generate(sampler, prompts, M2_NEW, 0.0, logprobs=M2_TOPK)
  sampled = vllm_generate(sampler, prompts, M2_NEW, 1.0, logprobs=1)
  for r in greedy + sampled:
    if len(r['tokens']) != M2_NEW or len(r['logp']) != M2_NEW or not np.isfinite(r['logp']).all():
      raise RuntimeError(f'incomplete vLLM output: {len(r["tokens"])} tokens, finish {r["finish"]}')
  np.savez(work / 'm2-vllm.npz', prompts=np.stack(prompts), greedy=np.stack([r['tokens'] for r in greedy]),
           greedy_top_tok=np.stack([r['top_tok'] for r in greedy]),
           greedy_top_logp=np.stack([r['top_logp'] for r in greedy]),
           sampled=np.stack([r['tokens'] for r in sampled]), sampled_logp=np.stack([r['logp'] for r in sampled]))
  (work / 'm2-sync.json').write_text(json.dumps(sync, indent=1))
  log(f'M2-VLLM: greedy {len(greedy)}x{M2_NEW}, sampled {len(sampled)}x{M2_NEW}; weight sync ' + json.dumps(sync))
  if sync['n_missing'] or sync['n_differ']:
    raise RuntimeError('vLLM weights do not match the synced MaxText weights')


def cmd_m2_tput(args):
  assert_one_chip()
  work = pathlib.Path(args.work)
  d = rev_dir(work, 'main')
  n = M2_TPUT[args.new]
  prompts = make_prompts(tok_load(d), n, M2_PROMPT_LEN, seed=21)
  sampler, _, _ = m2_sampler(args, M2_PROMPT_LEN + args.new + 64, hbm=0.75)   # the synced MaxText state is resident too
  vllm_generate(sampler, prompts, 128, 1.0)          # warm-up: the same batch, so prefill and batch buckets compile
  t0 = time.time()
  outs = vllm_generate(sampler, prompts, args.new, 1.0)
  dt = time.time() - t0
  lens = [len(r['tokens']) for r in outs]
  res = dict(new_tokens=args.new, sequences=n, generated=int(sum(lens)), seconds=round(dt, 1),
             tokens_per_s=round(sum(lens) / dt, 1), chips=1, prompt_len=M2_PROMPT_LEN, min_len=min(lens),
             all_full_length=all(x == args.new for x in lens),
             finish_reasons=sorted({r['finish'] for r in outs}), engine_seed=0,
             max_num_seqs=getattr(sampler.llm.llm_engine.vllm_config.scheduler_config, 'max_num_seqs', None),
             note='wall time of one llm.generate call over all sequences; decode shapes may still compile as KV grows')
  (work / f'm2-tput-{args.new}.json').write_text(json.dumps(res))
  log('M2-TPUT ' + json.dumps(res))


def cmd_m2_ref(args):
  """MaxText references for M2: MaxEngine greedy (bf16 and fp32) and teacher-forced log p of vLLM's sampled tokens."""
  assert_one_chip()
  work = pathlib.Path(args.work)
  d = rev_dir(work, 'main')
  hf_cfg = json.loads((d / 'config.json').read_text())
  v = np.load(work / 'm2-vllm.npz')
  assert v['prompts'].shape == (M2_PROMPTS, M2_PROMPT_LEN) and v['greedy'].shape == (M2_PROMPTS, M2_NEW)
  assert v['sampled'].shape == (M2_PROMPTS, M2_NEW) and v['sampled_logp'].shape == (M2_PROMPTS, M2_NEW)
  items = mt_dir(work, 'main') / 'ckpt' / '0' / 'items'
  total = M2_PROMPT_LEN + M2_NEW
  res = {}
  import jax
  from maxtext.inference.maxengine import maxengine
  for prec in ('bf16', 'fp32'):
    o = m1_overrides(hf_cfg, prec, total + 64, M2_PROMPT_LEN, work / f'm2-ref-{prec}', items)
    cfg = mt_config(args.maxtext, o)
    fwd = mt_forward_fn(cfg)
    deltas = []
    for p, t, lp in zip(v['prompts'], v['sampled'], v['sampled_logp']):
      logits = fwd(np.concatenate([p, t[:-1]]))[len(p) - 1:]
      m = logits.max(-1, keepdims=True)
      logz = (m + np.log(np.exp(logits - m).sum(-1, keepdims=True)))[:, 0]
      deltas.append(np.abs(logits[np.arange(len(t)), t] - logz - lp))
    dl = np.concatenate(deltas)
    assert dl.size == M2_PROMPTS * M2_NEW and np.isfinite(dl).all(), dl.size
    res[f'sampled_dlogp_{prec}'] = dict(mean=float(dl.mean()), p99=float(np.quantile(dl, 0.99)), max=float(dl.max()),
                                       tokens=int(dl.size))
    engine = maxengine.MaxEngine(cfg)
    rng = jax.random.PRNGKey(0)
    params = engine.load_params(rng)
    rows = []
    for i, (p, g) in enumerate(zip(v['prompts'], v['greedy'])):
      prefix, first = engine.prefill(params=params, padded_tokens=p, true_length=len(p), rng=rng, slot=0)
      toks = [int(first.get_result_at_slot(0).tokens.item())]
      lgs = [np.asarray(prefix['logits'], dtype=np.float32).reshape(-1, prefix['logits'].shape[-1])[0]]
      st = engine.insert(prefix, engine.init_decode_state(rng), slot=0)
      for _ in range(M2_NEW - 1):
        st, r = engine.generate(params, st, rng=rng)
        toks.append(int(r.get_result_at_slot(0).tokens.item()))
        lgs.append(np.asarray(st['logits'], dtype=np.float32).reshape(-1, st['logits'].shape[-1])[0])
      assert len(toks) == len(g) == M2_NEW
      div = next((j for j in range(M2_NEW) if toks[j] != int(g[j])), None)
      row = dict(match=div is None, first_divergence=div)
      if div is not None:
        vt, mtok = int(g[div]), toks[div]
        lg = lgs[div] - np.log(np.exp(lgs[div] - lgs[div].max()).sum()) - lgs[div].max()   # MaxEngine log p
        top_tok, top_lp = v['greedy_top_tok'][i, div], v['greedy_top_logp'][i, div]
        vllm_lp = {int(a): float(b) for a, b in zip(top_tok, top_lp) if a >= 0}
        row.update(vllm_token=vt, maxtext_token=mtok,
                   maxengine_logp=dict(vllm_token=float(lg[vt]), maxtext_token=float(lg[mtok])),
                   vllm_logp=dict(vllm_token=vllm_lp.get(vt), maxtext_token=vllm_lp.get(mtok)))
      rows.append(row)
    res[f'greedy_vs_maxengine_{prec}'] = dict(n_match=sum(r['match'] for r in rows), prompts=len(rows), rows=rows)
    del engine, params
  (work / 'm2-ref.json').write_text(json.dumps(res, indent=1))
  log('M2-REF ' + json.dumps({k: ({kk: vv for kk, vv in val.items() if kk != 'rows'}) for k, val in res.items()}))


def local_chip_count():
  """Chips on this host (8 on a v6e-8, 4 on a v5p-8), probed in a throwaway process so this one never holds them."""
  out = subprocess.run([sys.executable, '-c', 'import jax; print(jax.local_device_count())'], capture_output=True,
                       text=True, check=True, env=dict(os.environ, JAX_PLATFORMS='tpu'))
  return int(out.stdout.strip().splitlines()[-1])


def run_chip_pool(jobs, logdir, n_chips=None):
  """jobs: list of (name, argv). Runs at most one job per chip at once, each pinned to its own chip."""
  import queue
  import threading
  n_chips = n_chips or local_chip_count()
  logdir.mkdir(parents=True, exist_ok=True)
  free = queue.Queue()
  for c in range(n_chips):
    free.put(c)
  rc, lock = {}, threading.Lock()

  def one(job):
    name, argv = job
    chip = free.get()
    try:
      with open(logdir / f'{name}.log', 'w') as fh:
        p = subprocess.run(argv, env=chip_env(chip), stdout=fh, stderr=subprocess.STDOUT, check=False)
      with lock:
        rc[name] = p.returncode
    finally:
      free.put(chip)
  with concurrent.futures.ThreadPoolExecutor(n_chips) as ex:
    list(ex.map(one, jobs))
  return rc


def cmd_m1(args):
  work = pathlib.Path(args.work)
  py, me = sys.executable, str(pathlib.Path(__file__).resolve())
  t0 = time.time()
  threads = max(1, (os.cpu_count() or 8) // 8 - 1)
  for f in list(work.glob('m1-logits-*.json')) + list(work.glob('m1-greedy-*.json')) + [work / 'm1-summary.json']:
    if f.exists():
      f.unlink()                                     # no result from an earlier run can be reported
  rc = run_chip_pool([('m1-convert', [py, me, 'm1-convert', str(work), '--maxtext', args.maxtext])], work / 'logs')
  if any(rc.values()):
    raise SystemExit(f'M1 conversion failed: {rc}')
  jobs = []
  for rev in REVISIONS:
    for L in sorted(M1_BUCKETS, reverse=True):        # longest first
      jobs.append((f'm1-logits-{rev}-{L}', [py, me, 'm1-logits', str(work), rev, str(L), '--threads', str(threads),
                                            '--maxtext', args.maxtext]))
    jobs.append((f'm1-greedy-{rev}', [py, me, 'm1-greedy', str(work), rev, '--threads', str(threads),
                                      '--maxtext', args.maxtext]))
  rc.update(run_chip_pool(jobs, work / 'logs'))
  summary = dict(returncodes=rc, seconds=round(time.time() - t0),
                 fetch=json.loads((work / 'm1-fetch.json').read_text()))
  for rev in REVISIONS:
    rows = [json.loads(f.read_text()) for f in sorted(work.glob(f'm1-logits-{rev}-*.json'))]
    s = {}
    for prec in ('fp32', 'bf16'):
      pos = sum(r[prec]['positions'] for r in rows) or 1
      s[prec] = dict(top1=sum(r[prec]['top1'] * r[prec]['positions'] for r in rows) / pos,
                     mean_kl=sum(r[prec]['mean_kl'] * r[prec]['positions'] for r in rows) / pos,
                     by_length={r['length']: dict(top1=r[prec]['top1'], mean_kl=r[prec]['mean_kl'],
                                                  max_kl=r[prec]['max_kl']) for r in rows})
    g = work / f'm1-greedy-{rev}.json'
    s['greedy'] = {k: v for k, v in json.loads(g.read_text()).items() if k != 'rows'} if g.exists() else None
    s['buckets_done'] = sorted(r['length'] for r in rows)
    summary[rev] = s
  checks = {'workers-ok': not any(rc.values())}
  for rev in REVISIONS:
    s, f = summary[rev], summary['fetch'][rev]
    checks[f'{rev}-config'] = not f['config_mismatch'] and not f['config_missing']
    checks[f'{rev}-code-matches-plugin'] = bool(f['modeling_olmicro.py_matches_plugin']
                                                and f['configuration_olmicro.py_matches_plugin'])
    checks[f'{rev}-tokenizer'] = bool(f['tokenizer']['all_equal'])
    checks[f'{rev}-all-buckets'] = s['buckets_done'] == sorted(M1_BUCKETS)
    checks[f'{rev}-fp32'] = s['fp32']['top1'] >= 0.999 and s['fp32']['mean_kl'] < 1e-5
    checks[f'{rev}-bf16'] = s['bf16']['top1'] >= 0.99 and s['bf16']['mean_kl'] < 1e-3
    checks[f'{rev}-greedy'] = bool(s['greedy'] and s['greedy']['all_match'])
  summary['checks'] = checks
  summary['pass'] = all(checks.values())
  (work / 'm1-summary.json').write_text(json.dumps(summary, indent=1))
  log(json.dumps({k: v for k, v in summary.items() if k != 'fetch'}))
  log(f'M1 {"PASS" if summary["pass"] else "FAIL"}: ' + ' '.join(f'{k}={int(v)}' for k, v in checks.items()))
  if not summary['pass']:
    raise SystemExit(1)


def cmd_m2_convert(args):
  log(f'M2-CONVERT main scanned: {m2_convert_scanned(args)}')


def cmd_m2(args):
  work = pathlib.Path(args.work)
  py, me = sys.executable, str(pathlib.Path(__file__).resolve())
  t0 = time.time()
  for f in list(work.glob('m2-*.json')) + list(work.glob('m2-*.npz')):
    f.unlink()                                       # no result from an earlier run can be reported
  mt = ['--maxtext', args.maxtext]
  rc = run_chip_pool([('m2-convert', [py, me, 'm2-convert', str(work)] + mt)], work / 'logs')
  if any(rc.values()):
    raise SystemExit(f'M2 conversion failed: {rc}')
  jobs = [('m2-vllm', [py, me, 'm2-vllm', str(work)] + mt)]
  jobs += [(f'm2-tput-{n}', [py, me, 'm2-tput', str(work), str(n)] + mt) for n in M2_TPUT]
  rc.update(run_chip_pool(jobs, work / 'logs'))
  if rc.get('m2-vllm') == 0:
    rc.update(run_chip_pool([('m2-ref', [py, me, 'm2-ref', str(work)] + mt)], work / 'logs'))
  summary = dict(returncodes=rc, seconds=round(time.time() - t0))
  for name in ['m2-ref'] + [f'm2-tput-{n}' for n in M2_TPUT]:
    f = work / f'{name}.json'
    if f.exists():
      summary[name] = json.loads(f.read_text())
  if (work / 'm2-sync.json').exists():
    summary['weight_sync'] = json.loads((work / 'm2-sync.json').read_text())
  expected = ['m2-ref', 'weight_sync'] + [f'm2-tput-{n}' for n in M2_TPUT]
  summary['complete'] = not any(rc.values()) and all(k in summary for k in expected)
  (work / 'm2-summary.json').write_text(json.dumps(summary, indent=1))
  log(json.dumps({k: v for k, v in summary.items() if k != 'm2-ref'}))
  if not summary['complete']:
    raise SystemExit(1)


# --------------------------------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------------------------------
def run_jobs(jobs, logdir):
  """jobs: list of (name, argv, env). Runs them in parallel; returns {name: returncode}."""
  logdir.mkdir(parents=True, exist_ok=True)

  def one(job):
    name, argv, env = job
    with open(logdir / f'{name}.log', 'w') as fh:
      p = subprocess.run(argv, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
    return name, p.returncode
  with concurrent.futures.ThreadPoolExecutor(len(jobs)) as ex:
    return dict(ex.map(one, jobs))


def same_bytes(a, b):
  a, b = np.asarray(a), np.asarray(b)
  return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def cmd_m0(args):
  work = pathlib.Path(args.work)
  if work.exists():
    raise SystemExit(f'{work} exists: use a fresh WORK so no earlier result or checkpoint is reused')
  work.mkdir(parents=True)
  py, me = sys.executable, str(pathlib.Path(__file__).resolve())
  t0 = time.time()
  cpu_env = dict(os.environ, JAX_PLATFORMS='cpu')
  rc = run_jobs([(f'hf-{v}', [py, me, 'm0-hf', v, str(work)], cpu_env) for v in TINY], work / 'logs')
  if any(rc.values()):
    raise SystemExit(f'M0 HF reference failed: {rc}')
  jobs = []
  for v in TINY:
    for scan in (0, 1):
      jobs.append((f'mt-{v}-scan{scan}', [py, me, 'm0-mt', v, str(work), '--scan', str(scan), '--maxtext', args.maxtext]))
  for dtype in ('fp32', 'bf16'):
    for name, tree, explicit in (('patched', args.maxtext, 1), ('pristine', args.pristine, 0)):
      jobs.append((f'beta1-{name}-{dtype}', [py, me, 'beta1', tree, str(work / f'beta1-{name}-{dtype}'), '--explicit',
                                             str(explicit), '--dtype', dtype]))
  rc.update(run_chip_pool(jobs, work / 'logs'))
  summary = dict(returncodes=rc, seconds=round(time.time() - t0))
  for v in TINY:
    for scan in (0, 1):
      f = work / v / f'mt-scan{scan}.json'
      summary[f'{v}-scan{scan}'] = json.loads(f.read_text()) if f.exists() else None
  for dtype in ('fp32', 'bf16'):
    b = [work / f'beta1-{name}-{dtype}' for name in ('patched', 'pristine')]
    if all((p / 'beta1.npz').exists() for p in b):
      pa, pr = (np.load(p / 'beta1.npz') for p in b)
      ja, jr = (json.loads((p / 'beta1.json').read_text()) for p in b)
      r = dict(params_identical=ja['params_sha256'] == jr['params_sha256'],
               logits_bitwise=same_bytes(pa['logits'], pr['logits']),
               decode_error_patched=ja.get('decode_error'), decode_error_pristine=jr.get('decode_error'))
      if 'decode_logits' in pa:
        dl = pa['decode_logits']
        r['patched_decode_ok'] = bool(np.isfinite(dl).all() and
                                      (dl.argmax(-1) == pa['decode_tokens']).all())
      if 'decode_logits' in pa and 'decode_logits' in pr:
        r.update(engine_params_identical=ja.get('engine_params_sha256') == jr.get('engine_params_sha256'),
                 decode_logits_bitwise=same_bytes(pa['decode_logits'], pr['decode_logits']),
                 decode_tokens_equal=same_bytes(pa['decode_tokens'], pr['decode_tokens']))
      summary[f'beta1-{dtype}'] = r
  # gate predicates (every expected result must exist and pass)
  checks = {}
  for v in TINY:
    hf_log = (work / 'logs' / f'hf-{v}.log').read_text() if (work / 'logs' / f'hf-{v}.log').exists() else ''
    checks[f'{v}-hf-cache-equals-nocache'] = 'no-cache greedy: True' in hf_log
    for scan in (0, 1):
      r = summary.get(f'{v}-scan{scan}') or {}
      checks[f'{v}-scan{scan}-logits'] = bool(r.get('logits_pass'))
      if scan == 0:
        checks[f'{v}-greedy-equals-hf'] = bool(r.get('greedy_match_hf'))
        checks[f'{v}-prefill-decode-equals-full'] = bool(r.get('prefill_decode_pass'))
  b32 = summary.get('beta1-fp32') or {}
  checks['beta1-fp32-bitwise'] = all(b32.get(k) for k in ('params_identical', 'logits_bitwise', 'engine_params_identical',
                                                           'decode_logits_bitwise', 'decode_tokens_equal'))
  b16 = summary.get('beta1-bf16') or {}
  checks['beta1-bf16-forward-bitwise'] = bool(b16.get('params_identical') and b16.get('logits_bitwise'))
  # the patched bf16 decode must run (the fp32 GDN state cache fix); the unmodified tree's error is only recorded
  checks['bf16-native-decode-runs'] = bool(b16.get('patched_decode_ok') and not b16.get('decode_error_patched'))
  checks['workers-ok'] = not any(rc.values())
  summary['checks'] = checks
  summary['pass'] = all(checks.values())
  (work / 'm0-summary.json').write_text(json.dumps(summary, indent=1))
  log(json.dumps(summary))
  log(f'M0 {"PASS" if summary["pass"] else "FAIL"}: ' + ' '.join(f'{k}={int(v)}' for k, v in checks.items()))
  if not summary['pass']:
    raise SystemExit(1)


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('m0')
  p.add_argument('work')
  p.add_argument('--maxtext', required=True)
  p.add_argument('--pristine', required=True)
  p = sub.add_parser('m0-hf')
  p.add_argument('variant', choices=sorted(TINY))
  p.add_argument('work')
  p = sub.add_parser('m0-mt')
  p.add_argument('variant', choices=sorted(TINY))
  p.add_argument('work')
  p.add_argument('--scan', type=int, default=0)
  p.add_argument('--maxtext', required=True)
  p = sub.add_parser('m0-diag')
  p.add_argument('variant', choices=sorted(TINY))
  p.add_argument('work')
  p.add_argument('--platform', choices=['tpu', 'cpu'], required=True)
  p.add_argument('--maxtext', required=True)
  p.add_argument('--true-fp64', action='store_true')
  p = sub.add_parser('m0-layers')
  p.add_argument('variant', choices=sorted(TINY))
  p.add_argument('work')
  p.add_argument('--platform', choices=['tpu', 'cpu'], required=True)
  p.add_argument('--maxtext', required=True)
  p = sub.add_parser('m1-fetch')
  p.add_argument('work')
  p.add_argument('--maxtext', required=True)
  p = sub.add_parser('m1-convert')
  p.add_argument('work')
  p.add_argument('--maxtext', required=True)
  p = sub.add_parser('m1')
  p.add_argument('work')
  p.add_argument('--maxtext', required=True)
  p = sub.add_parser('m1-logits')
  p.add_argument('work')
  p.add_argument('rev', choices=REVISIONS)
  p.add_argument('length', type=int, choices=M1_BUCKETS)
  p.add_argument('--threads', type=int, default=16)
  p.add_argument('--attention', default='dot_product')
  p.add_argument('--maxtext', required=True)
  p = sub.add_parser('m1-greedy')
  p.add_argument('work')
  p.add_argument('rev', choices=REVISIONS)
  p.add_argument('--threads', type=int, default=16)
  p.add_argument('--maxtext', required=True)
  for name in ('m2', 'm2-convert', 'm2-vllm', 'm2-ref'):
    p = sub.add_parser(name)
    p.add_argument('work')
    p.add_argument('--maxtext', required=True)
  p = sub.add_parser('m2-tput')
  p.add_argument('work')
  p.add_argument('new', type=int, choices=sorted(M2_TPUT))
  p.add_argument('--maxtext', required=True)
  p = sub.add_parser('beta1')
  p.add_argument('tree')
  p.add_argument('out')
  p.add_argument('--explicit', type=int, default=0)
  p.add_argument('--dtype', default='fp32', choices=['fp32', 'bf16'])
  args = ap.parse_args()
  if getattr(args, 'maxtext', None):
    os.environ.setdefault('OLMICRO_MAXTEXT', args.maxtext)
  {'m0': cmd_m0, 'm0-hf': cmd_m0_hf, 'm0-mt': cmd_m0_mt, 'm0-diag': cmd_m0_diag, 'm0-layers': cmd_m0_layers, 'beta1': cmd_beta1, 'm1-fetch': cmd_m1_fetch,
   'm1-convert': cmd_m1_convert, 'm1': cmd_m1, 'm1-logits': cmd_m1_logits, 'm1-greedy': cmd_m1_greedy,
   'm2': cmd_m2, 'm2-convert': cmd_m2_convert, 'm2-vllm': cmd_m2_vllm, 'm2-tput': cmd_m2_tput,
   'm2-ref': cmd_m2_ref}[args.cmd](args)


if __name__ == '__main__':
  main()
