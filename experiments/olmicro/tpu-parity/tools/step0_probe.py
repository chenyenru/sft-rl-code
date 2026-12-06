#!/usr/bin/env python3
"""Step-0 prompt probe on OLMicro-2.7B base (design doc "OLMicro SFT-then-RLVR under a label budget", protocol section).

Question: does the shared prompt and format (data/prompts/shared_format.py, OLMICRO tokens) leave the base model able to
finish and box an answer, compared with OLMicro's own R1-style template (OLMicro paper, Appendix H, Table 22)?

Problems: the first 200 rows of the E4B RL census (experiments/gemma4-e4b/openr1-sftrl/rl/census/benchmarks.jsonl:
decontaminated OpenR1 RL-half problems with integer answers, rows in sha256 order across the 4 R1-length strata).
Sampling: 4 samples per problem and template, temperature 1.0, top-p 1.0, 4,096 new tokens (the paper's probe settings),
generation stopped only by <|endoftext|>. Stopping at "\\nUser:" (OLMicro's stop string) is applied afterwards to the
same samples, since a stop string only cuts what was generated.

Runs on one single-host TPU VM after tpu-parity's setup-base and setup-vllm (same venv and code trees):
  step0_probe.py all WORK --maxtext SRC/maxtext --data DIR     fetch, convert, one generation worker per chip, grade
  (fetch / convert / gen / grade are the steps; convert and gen skip outputs already made for the same model commit,
  inputs and settings)
DIR holds shared_format.py, chat_template.jinja, shared_system_prompt.txt and census.jsonl (staged by remote.sh probe).
Prints one PROBE line at the end; everything else stays in WORK on the VM.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parity  # noqa: E402  (tpu-parity helpers: olmicro_overrides, mt_config, convert, tok_load, chip_env, _flat_params)

REPO_ID = 'allenai/olmicro-2.7b-base'
N_PROBLEMS, N_SAMPLES, MAX_NEW, TEMPERATURE = 200, 4, 4096, 1.0
MAX_PROMPT = 2048                       # every rendered prompt must fit; checked
MAX_MODEL_LEN = MAX_PROMPT + MAX_NEW + 64
EOS_ID, EOS_TEXT = 100257, '<|endoftext|>'
USER_STOP = '\nUser:'
# OLMicro's RL-Zero template as printed in the paper (Appendix H); line breaks as printed, exact whitespace unverified.
R1_TEMPLATE = ('A conversation between User and Assistant. The User asks a question, and the Assistant solves it. '
               'The Assistant first thinks about the reasoning process step by step and then provides the User with '
               'the answer. The final answer is enclosed within \\boxed{{}}.\nUser: {q}\nAssistant:')
TEMPLATES = ('shared', 'r1')


def log(msg):
  print(msg, flush=True)


def load_fmt(data):
  sys.path.insert(0, str(data))
  import shared_format  # pylint: disable=import-outside-toplevel
  return shared_format


def hf_dir(work):
  return pathlib.Path(work) / 'hf' / json.loads((pathlib.Path(work) / 'fetch.json').read_text())['commit']


def model_sha(work):
  return json.loads((pathlib.Path(work) / 'fetch.json').read_text())['commit']


CONVERTER_FILES = ('src/maxtext/checkpoint_conversion/utils/param_mapping.py',
                   'src/maxtext/checkpoint_conversion/utils/hf_shape.py',
                   'src/maxtext/checkpoint_conversion/to_maxtext.py', 'src/maxtext/models/olmicro.py',
                   'src/maxtext/configs/base.yml', 'src/maxtext/configs/inference/vllm.yml',
                   'src/maxtext/configs/models/olmicro-275m.yml')


def code_hash(maxtext):
  """This probe, the tpu-parity helpers and the MaxText conversion/model code: a change to any of them invalidates
  converted checkpoints and samples."""
  h = hashlib.sha256()
  for f in [pathlib.Path(__file__).resolve(), HERE / 'parity.py'] + [pathlib.Path(maxtext) / c
                                                                        for c in CONVERTER_FILES]:
    h.update(str(f.name).encode() + b'\0' + f.read_bytes() + b'\0')
  return h.hexdigest()[:16]


def ckpt_items(work):
  return pathlib.Path(work) / 'mt-scan' / f'{model_sha(work)}-{code_hash(os.environ["OLMICRO_MAXTEXT"])}' / 'ckpt' / '0' / 'items'


def run_dir(work, data, nchips):
  """Generation outputs live under a key of everything that determines them (model commit, inputs, settings, shards), so a
  rerun with any of them changed starts fresh instead of reusing old samples."""
  h = hashlib.sha256()
  for name in ('census.jsonl', 'shared_format.py', 'chat_template.jinja', 'shared_system_prompt.txt'):
    h.update(name.encode() + b'\0' + (pathlib.Path(data) / name).read_bytes() + b'\0')
  h.update(json.dumps(dict(model=model_sha(work), code=code_hash(os.environ['OLMICRO_MAXTEXT']), r1=R1_TEMPLATE,
                           problems=N_PROBLEMS, samples=N_SAMPLES, max_new=MAX_NEW, temperature=TEMPERATURE, top_p=1.0,
                           top_k=-1, max_prompt=MAX_PROMPT, max_model_len=MAX_MODEL_LEN, hbm=0.6, nchips=nchips),
                      sort_keys=True).encode())
  return pathlib.Path(work) / 'gen' / h.hexdigest()[:16]


def requests(work, data):
  """[(problem_idx, template, sample, prompt_ids)], deterministic; also checks the tokenizer against OLMICRO."""
  fmt = load_fmt(data)
  tok = parity.tok_load(hf_dir(work))
  if tok.eos_token_id != EOS_ID or tok.bos_token_id is not None or fmt.OLMICRO.eos_id != EOS_ID or fmt.OLMICRO.bos:
    raise RuntimeError(f'tokenizer eos {tok.eos_token_id} bos {tok.bos_token_id} vs OLMICRO {fmt.OLMICRO}')
  if tok.convert_ids_to_tokens(EOS_ID) != EOS_TEXT:
    raise RuntimeError(f'eos text {tok.convert_ids_to_tokens(EOS_ID)!r}')
  rows = [json.loads(l) for l in (pathlib.Path(data) / 'census.jsonl').read_text().splitlines()][:N_PROBLEMS]
  out = []
  for i, r in enumerate(rows):
    prompts = {'shared': fmt.prompt_ids(r['problem'], tok, tokens=fmt.OLMICRO),
               'r1': list(tok.encode(R1_TEMPLATE.format(q=r['problem']), add_special_tokens=False))}
    for t in TEMPLATES:
      if len(prompts[t]) > MAX_PROMPT or EOS_ID in prompts[t]:
        raise RuntimeError(f'problem {i} template {t}: {len(prompts[t])} prompt tokens')
      out += [(i, t, s, prompts[t]) for s in range(N_SAMPLES)]
  return rows, out


def cmd_fetch(args):
  from huggingface_hub import HfApi, snapshot_download  # pylint: disable=import-outside-toplevel
  import transformers_plugin  # pylint: disable=import-outside-toplevel
  work = pathlib.Path(args.work)
  sha = HfApi().model_info(REPO_ID, revision='main', token=False).sha
  d = work / 'hf' / sha
  snapshot_download(REPO_ID, revision=sha, local_dir=str(d), token=False)
  plugin_dir = pathlib.Path(transformers_plugin.__file__).parent
  code = {n: (d / n).exists() and (d / n).read_bytes() == (plugin_dir / n).read_bytes()
          for n in ('modeling_olmicro.py', 'configuration_olmicro.py')}
  info = dict(repo=REPO_ID, commit=sha, files=sorted(p.name for p in d.iterdir() if p.is_file()), code_matches_plugin=code)
  if not all(code.values()):
    raise RuntimeError(f'model repo code differs from the plugin: {code}')
  (work / 'fetch.json').write_text(json.dumps(info, indent=1))   # written only for an accepted revision
  log(f'FETCH {sha[:12]} code_matches_plugin={code}')


def cmd_convert(args):
  work = pathlib.Path(args.work)
  if ckpt_items(work).exists():
    log('CONVERT skip (exists)')
    return
  d = hf_dir(work)
  hf_cfg = json.loads((d / 'config.json').read_text())
  root = ckpt_items(work).parent.parent.parent
  cfg = parity.mt_config(args.maxtext, parity.olmicro_overrides(hf_cfg, 1, 256, 128, root / 'run'))
  parity.convert(d, cfg, root / 'ckpt')
  log(f'CONVERT {ckpt_items(work)}')


def arch_overrides(hf_cfg):
  """The checkpoint's architecture for the vLLM-side MaxText model, which otherwise builds the olmicro-275m preset (the
  same keys tpu-parity's olmicro_overrides gives the trainer, as Python values)."""
  return dict(override_model_config=True, base_emb_dim=hf_cfg['hidden_size'],
              base_num_decoder_layers=hf_cfg['num_hidden_layers'], base_num_query_heads=hf_cfg['num_attention_heads'],
              base_num_kv_heads=hf_cfg['num_key_value_heads'], head_dim=hf_cfg['head_dim'],
              base_mlp_dim=hf_cfg['intermediate_size'], vocab_size=hf_cfg['vocab_size'],
              gdn_key_head_dim=hf_cfg['linear_key_head_dim'], gdn_value_head_dim=hf_cfg['linear_value_head_dim'],
              gdn_num_key_heads=hf_cfg['linear_num_key_heads'], gdn_num_value_heads=hf_cfg['linear_num_value_heads'],
              gdn_conv_kernel_dim=hf_cfg['linear_conv_kernel_dim'],
              gdn_beta_scale=2.0 if hf_cfg['linear_allow_neg_eigval'] else 1.0,
              embedding_scale=float(hf_cfg['embed_scale']), embedding_norm_epsilon=hf_cfg['embedding_norm_eps'],
              normalization_layer_epsilon=hf_cfg['rms_norm_eps'])


def sampler_for(args):
  """MaxTextVllmSampler on this process's one chip, weights synced from the scanned checkpoint (tpu-parity m2_sampler,
  with bf16 trainer weights and the trainer state freed after the sync, so a 2.7B model fits next to the KV cache)."""
  os.environ['NEW_MODEL_DESIGN'] = '1'
  import jax  # pylint: disable=import-outside-toplevel
  import numpy as onp  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  import transformers_plugin  # pylint: disable=import-outside-toplevel
  transformers_plugin.register_config()
  from tunix.generate.vllm_sampler import VllmConfig  # pylint: disable=import-outside-toplevel
  from tunix.generate import mappings  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE  # pylint: disable=import-outside-toplevel
  from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmSampler, unroll_qwen_scanned_weights  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  parity.assert_one_chip()
  work = pathlib.Path(args.work)
  d = hf_dir(work)
  hf_cfg = json.loads((d / 'config.json').read_text())
  o = parity.olmicro_overrides(hf_cfg, 1, MAX_MODEL_LEN, MAX_PROMPT, work / f'gen-run-{args.chip}', ckpt_items(work))
  for k in parity.FP32:
    o.pop(k, None)
  o.update(dtype='bfloat16', weight_dtype='bfloat16', attention='dot_product')
  trainer_cfg = parity.mt_config(args.maxtext, o)
  devices = jax.devices()
  model, _ = model_creation_utils.from_pretrained(trainer_cfg, devices=devices, model_mode=MODEL_MODE_AUTOREGRESSIVE,
                                                  wrap_with_tunix_adapter=True)
  state = nnx.state(model, nnx.Param)
  del model
  tok = parity.tok_load(d)
  mesh = jax.sharding.Mesh(onp.array(devices).reshape(-1, 1), ('data', 'model'))
  vcfg = VllmConfig(mesh=mesh, hbm_utilization=0.6, init_with_random_weights=True, tensor_parallel_size=1,
                    data_parallel_size=1, mapping_config=mappings.MappingConfig(),
                    additional_config=dict(maxtext_config=dict(model_name='olmicro-275m', model_call_mode='inference',
                                                               log_config=False, weight_dtype='bfloat16',
                                                               max_target_length=MAX_MODEL_LEN, **arch_overrides(hf_cfg))),
                    engine_kwargs=dict(model=str(d), max_model_len=MAX_MODEL_LEN, async_scheduling=False,
                                       enable_prefix_caching=False, seed=args.chip,
                                       hf_overrides=dict(architectures=['MaxTextForCausalLM'],
                                                         max_position_embeddings=max(MAX_MODEL_LEN, 8192))))
  sampler = MaxTextVllmSampler(tokenizer=tok, config=vcfg, converter=None, direct_maxtext_sync=True, scan_axis=1,
                               layer_pattern_length=trainer_cfg.inhomogeneous_layer_cycle_interval)
  sampler.update_params(state)
  # Direct sync writes only the source/target intersection: every target weight must exist in the source with the same
  # shape, and the embedding must hold the synced values (tpu-parity M2 compared all 144 leaves byte for byte).
  cycle = trainer_cfg.inhomogeneous_layer_cycle_interval
  src = parity._flat_params(unroll_qwen_scanned_weights(state, scan_axis=1, pattern_length=cycle))  # pylint: disable=protected-access
  dst = {k: v for k, v in parity._flat_params(sampler.transformer_state).items() if 'cache' not in k}  # pylint: disable=protected-access
  missing = sorted('.'.join(k) for k in dst if k not in src)
  shape = sorted('.'.join(k) for k in dst if k in src and tuple(dst[k].shape) != tuple(src[k].shape))
  emb = [k for k in dst if k[-1] == 'embedding' and 'token_embedder' in k and k in src]
  emb_ok = len(emb) == 1 and all(onp.asarray(jax.device_get(dst[k])).tobytes() ==
                             onp.asarray(jax.device_get(src[k])).astype(onp.asarray(jax.device_get(dst[k])).dtype).tobytes()
                             for k in emb)
  if missing or shape or not emb_ok:
    raise RuntimeError(f'weight sync: {len(missing)} target weights missing in source {missing[:5]}, '
                       f'{len(shape)} shape mismatches {shape[:5]}, embedding synced={emb_ok}')
  del state, src
  return sampler, len(dst)


def cmd_gen(args):
  """One worker: requests chip::nchips, written to gen-CHIP.jsonl (complete file = done)."""
  from vllm import SamplingParams  # pylint: disable=import-outside-toplevel
  work = pathlib.Path(args.work)
  rd = run_dir(work, args.data, args.nchips)
  rd.mkdir(parents=True, exist_ok=True)
  out = rd / f'gen-{args.chip}.jsonl'
  if out.exists():
    log(f'GEN {args.chip} skip (exists)')
    return
  _, reqs = requests(work, args.data)
  mine = reqs[args.chip::args.nchips]
  sampler, n_target = sampler_for(args)
  sp = SamplingParams(temperature=TEMPERATURE, top_p=1.0, top_k=-1, max_tokens=MAX_NEW, stop_token_ids=[EOS_ID],
                      ignore_eos=False, detokenize=False)
  t0 = time.time()
  outs = sampler.llm.generate([{'prompt_token_ids': [int(x) for x in p]} for *_, p in mine], sp, use_tqdm=False)
  wall = time.time() - t0
  lines = []
  for (i, t, smp, p), o in zip(mine, outs):
    c = o.outputs[0]
    ids = [int(x) for x in c.token_ids]
    ok = ((c.finish_reason == 'stop' and ids and ids[-1] == EOS_ID) or
          (c.finish_reason == 'length' and len(ids) == MAX_NEW and EOS_ID not in ids))
    if not ok:
      raise RuntimeError(f'problem {i} {t} {smp}: finish {c.finish_reason!r} with {len(ids)} tokens, last {ids[-1:]}')
    lines.append(json.dumps(dict(i=i, template=t, sample=smp, prompt_tokens=len(p), tokens=ids,
                                 finish=c.finish_reason, stop_reason=c.stop_reason)))
  if len(lines) != len(mine):
    raise RuntimeError(f'{len(lines)} outputs for {len(mine)} requests')
  n_tok = sum(len(json.loads(l)['tokens']) for l in lines)
  # metadata first, the shard file last: an existing gen-CHIP.jsonl means a complete, validated shard
  (rd / f'gen-{args.chip}.meta.json').write_text(json.dumps(dict(n=len(lines), new_tokens=n_tok, wall_s=wall,
                                                                 tok_per_s=n_tok / wall, synced_params=n_target)))
  tmp = out.with_suffix('.tmp')
  tmp.write_text('\n'.join(lines) + '\n')
  tmp.rename(out)
  log(f'GEN {args.chip} n={len(lines)} new_tokens={n_tok} wall={wall:.0f}s tok/s={n_tok / wall:.0f}')


def _grade_one(task):
  """(completion, answer, eos) -> Math-Verify correct (format not required), in a grading worker's main thread."""
  import shared_format as fmt  # pylint: disable=import-outside-toplevel
  completion, answer, eos = task
  return fmt.grade_math(completion, [answer], eos=eos)['correct']


def first_prefix(tok, ids, pred):
  """Smallest n with pred(decode(ids[:n])) true (pred monotone in n), or None."""
  dec = lambda n: tok.decode(ids[:n], skip_special_tokens=False)
  if not pred(dec(len(ids))):
    return None
  lo, hi = 1, len(ids)
  while lo < hi:
    mid = (lo + hi) // 2
    if pred(dec(mid)):
      hi = mid
    else:
      lo = mid + 1
  return lo


def sample_records(g, tok, fmt):
  """Two records for one generation, one per stop rule, counted on the returned token ids.

  eos          the sample as generated: finished iff it ended on <|endoftext|> (finish 'stop', last id EOS_ID);
               format_valid is shared_format.parse on it (shared template only).
  eos_or_user  also stopped at the first "\\nUser:" before the end: tokens up to the one that completes it; the text
               before "\\nUser:" is graded. format_valid is not defined (no EOS was generated) and is left out.
  """
  ids = list(g['tokens'])
  if g['finish'] == 'stop':
    if not ids or ids[-1] != EOS_ID:
      raise RuntimeError(f"finish 'stop' without a final EOS id: problem {g['i']} {g['template']} {g['sample']}")
    finished = True
  elif g['finish'] == 'length':
    if len(ids) != MAX_NEW or EOS_ID in ids:
      raise RuntimeError(f"finish 'length' with {len(ids)} tokens: problem {g['i']} {g['template']} {g['sample']}")
    finished = False
  else:
    raise RuntimeError(f"unexpected finish {g['finish']!r}: problem {g['i']} {g['template']} {g['sample']}")
  text = tok.decode(ids, skip_special_tokens=False)
  body = text[:-len(EOS_TEXT)] if finished else text
  if finished and not text.endswith(EOS_TEXT):
    raise RuntimeError(f"EOS id did not decode to {EOS_TEXT!r}: problem {g['i']}")
  base = dict(i=g['i'], template=g['template'], sample=g['sample'])
  recs = [dict(base, rule='eos', finished=finished, new_tokens=len(ids), cut_at_user=False, graded=text,
               format_valid=((finished and fmt.parse(text, 'boxed', EOS_TEXT).valid) if g['template'] == 'shared'
                             else None))]
  cut = body.find(USER_STOP)
  if cut >= 0:
    n = first_prefix(tok, ids, lambda t: USER_STOP in t)
    recs.append(dict(base, rule='eos_or_user', finished=True, new_tokens=n, cut_at_user=True,
                     graded=body[:cut] + EOS_TEXT, format_valid=None))
  else:
    recs.append(dict(recs[0], rule='eos_or_user', format_valid=None))
  return recs


def cmd_grade(args):
  from concurrent.futures import ProcessPoolExecutor  # pylint: disable=import-outside-toplevel
  import multiprocessing as mp  # pylint: disable=import-outside-toplevel
  work = pathlib.Path(args.work)
  rd = run_dir(work, args.data, args.nchips)
  fmt = load_fmt(args.data)
  rows, reqs = requests(work, args.data)
  tok = parity.tok_load(hf_dir(work))
  gens = []
  for c in range(args.nchips):
    gens += [json.loads(l) for l in (rd / f'gen-{c}.jsonl').read_text().splitlines()]
  want = sorted((i, t, s) for i, t, s, _ in reqs)
  got = sorted((g['i'], g['template'], g['sample']) for g in gens)
  if got != want:
    raise RuntimeError(f'generations do not match the requests one to one: {len(got)} vs {len(want)}, '
                       f'{len(set(got))} distinct')
  recs = [r for g in gens for r in sample_records(g, tok, fmt)]
  tasks = [(r['graded'], rows[r['i']]['answer'], EOS_TEXT) for r in recs]
  with ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 4), mp_context=mp.get_context('spawn'),
                           initializer=_grade_init, initargs=(str(args.data),)) as ex:
    correct = list(ex.map(_grade_one, tasks, chunksize=16))
  for r, ok in zip(recs, correct):
    r['correct'] = bool(ok) and r['finished']     # a truncated sample scores 0, as in the paper's probe
    r['boxed'] = bool(fmt.boxed_contents(r['graded'].rsplit(fmt.THINK_END, 1)[-1]))
  summary = {}
  for t in TEMPLATES:
    for rule in ('eos', 'eos_or_user'):
      rs = [r for r in recs if r['template'] == t and r['rule'] == rule]
      assert len(rs) == N_PROBLEMS * N_SAMPLES, (t, rule, len(rs))
      k = {}
      for r in rs:
        k[r['i']] = k.get(r['i'], 0) + r['correct']
      s = dict(n=len(rs), truncated=round(100 * np.mean([not r['finished'] for r in rs]), 1),
               cut_at_user=round(100 * np.mean([r['cut_at_user'] for r in rs]), 1),
               boxed=round(100 * np.mean([r['boxed'] for r in rs]), 1),
               correct=round(100 * np.mean([r['correct'] for r in rs]), 1),
               mean_new_tokens=round(float(np.mean([r['new_tokens'] for r in rs]))),
               problems_any_correct=round(100 * np.mean([v > 0 for v in k.values()]), 1),
               problems_mixed=round(100 * np.mean([0 < v < N_SAMPLES for v in k.values()]), 1))
      if t == 'shared' and rule == 'eos':
        s['format_valid'] = round(100 * np.mean([r['format_valid'] for r in rs]), 1)
      summary[f'{t}/{rule}'] = s
  meta = [json.loads((rd / f'gen-{c}.meta.json').read_text()) for c in range(args.nchips)]
  summary['_gen'] = dict(new_tokens=sum(m['new_tokens'] for m in meta), max_wall_s=round(max(m['wall_s'] for m in meta)),
                         tok_per_s_per_chip=round(float(np.mean([m['tok_per_s'] for m in meta]))),
                         synced_params=sorted({m['synced_params'] for m in meta}), chips=args.nchips)
  summary['_setup'] = dict(model=REPO_ID, commit=model_sha(work), run=rd.name, problems=N_PROBLEMS, samples=N_SAMPLES,
                           max_new=MAX_NEW, temperature=TEMPERATURE)
  (rd / 'records.jsonl').write_text('\n'.join(json.dumps({k: v for k, v in r.items() if k != 'graded'})
                                               for r in recs) + '\n')
  (rd / 'summary.json').write_text(json.dumps(summary, indent=1))
  short = {k: {m: v[m] for m in ('truncated', 'cut_at_user', 'boxed', 'correct', 'format_valid', 'mean_new_tokens',
                                 'problems_mixed') if m in v} for k, v in summary.items() if not k.startswith('_')}
  log('PROBE ' + json.dumps(dict(short, gen=summary['_gen']), separators=(',', ':')))


def _grade_init(data):
  sys.path.insert(0, data)
  import shared_format as fmt  # pylint: disable=import-outside-toplevel
  fmt.init_grading_worker()


def run(cmd, env, log_path):
  with open(log_path, 'w') as f:
    return subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False)


GEN_DEADLINE_S = 3 * 3600


def cmd_all(args):
  work = pathlib.Path(args.work)
  (work / 'logs').mkdir(parents=True, exist_ok=True)
  nchips = args.nchips or parity.local_chip_count()
  me = [sys.executable, str(pathlib.Path(__file__).resolve())]
  common = [str(work), '--maxtext', args.maxtext, '--data', str(args.data), '--nchips', str(nchips)]
  cpu = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  for step in ('fetch', 'convert'):
    if run(me + [step] + common, cpu, work / 'logs' / f'{step}.log').returncode:
      raise SystemExit(f'{step} failed: {(work / "logs" / f"{step}.log").read_text()[-600:]}')
  procs = {}
  for c in range(nchips):
    f = open(work / 'logs' / f'gen-{c}.log', 'w')  # pylint: disable=consider-using-with
    procs[c] = (f, subprocess.Popen(me + ['gen'] + common + ['--chip', str(c)], env=parity.chip_env(c),
                                    stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
  t0, bad = time.time(), []
  while procs and not bad:
    for c, (f, p) in list(procs.items()):
      rc = p.poll()
      if rc is not None:
        f.close()
        del procs[c]
        if rc:
          bad.append(c)
    if time.time() - t0 > GEN_DEADLINE_S:
      bad.append('deadline')
    time.sleep(5)
  for c, (f, p) in procs.items():   # a failure or the deadline stops the other workers
    p.kill()
    p.wait()
    f.close()
  if bad:
    first = next((c for c in bad if c != 'deadline'), None)
    tail = (work / 'logs' / f'gen-{first}.log').read_text()[-600:].replace('\n', ' ') if first is not None else ''
    raise SystemExit(f'gen failed: {bad} {tail}')
  if run(me + ['grade'] + common, cpu, work / 'logs' / 'grade.log').returncode:
    raise SystemExit(f'grade failed: {(work / "logs" / "grade.log").read_text()[-600:]}')
  log([l for l in (work / 'logs' / 'grade.log').read_text().splitlines() if l.startswith('PROBE ')][-1])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['all', 'fetch', 'convert', 'gen', 'grade'])
  ap.add_argument('work')
  ap.add_argument('--maxtext', required=True)
  ap.add_argument('--data', required=True, type=pathlib.Path)
  ap.add_argument('--nchips', type=int, default=None, help='workers / shards; all: default = chips on this host')
  ap.add_argument('--chip', type=int, default=0)
  args = ap.parse_args()
  if args.cmd in ('gen', 'grade') and not args.nchips:
    ap.error(f'{args.cmd} needs --nchips (the shard count used for generation)')
  os.environ.setdefault('OLMICRO_MAXTEXT', args.maxtext)
  {'all': cmd_all, 'fetch': cmd_fetch, 'convert': cmd_convert, 'gen': cmd_gen, 'grade': cmd_grade}[args.cmd](args)


if __name__ == '__main__':
  main()
