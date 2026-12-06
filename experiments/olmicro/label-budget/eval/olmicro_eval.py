#!/usr/bin/env python3
"""OLMicro-2.7B checkpoint eval under protocol.json (AIME 2026 x16, MATH-500 x4, GSM8K-Platinum x1; temperature 1.0,
top-p 0.95, 32,768 new tokens, shared prompt with OLMICRO tokens, stop only at <|endoftext|>).

Runs on one single-host TPU VM (v6e-8 or v5p-8) after tpu-parity's setup-base and setup-vllm (same venv and code trees):
  olmicro_eval.py all WORK --maxtext SRC/maxtext --data DIR --ckpt ITEMS --label LABEL --out PREFIX
ITEMS: a MaxText/tunix parameter item in this region's bucket (an SFT checkpoint's .../checkpoints/<step>/model_params,
or the converted base's .../0/items), unscanned olmicro-2.7b. DIR holds this script, step0_probe.py, parity.py,
protocol.json, benchmarks.jsonl, shared_format.py, chat_template.jinja and shared_system_prompt.txt (remote.sh eval).

One vLLM engine per host with tensor parallelism over every chip (8 on v6e-8, 4 on v5p-8), as the RL rollout: vLLM checks
at startup that one max-length request fits, and the hybrid GDN cache sizing makes a 34,880-token request far larger
than one chip's budget (RL smoke 2026-12-03: ~29 GiB for 9,472 tokens at TP 1). Every weight is synced from ITEMS into an
engine started from random weights, and the sync is checked (keys, shapes, embedding bytes), as in the step-0 probe.
Requests fall into protocol "shards" fixed shards. Sampling is not seeded per request (the TPU backend rejects per-request
seeds), so samples are reproducible in distribution only. A shard's data goes to PREFIX under a name holding its sha256,
then its metadata (which names that object): a shard counts as done only when both are there, and local shards missing
there are uploaded again before anything else.
PREFIX/key.json pins everything that determines the samples (staged files, runtime bundle, checkpoint metadata, label,
prefix); a prefix written under a different key is refused. Prints EVAL_DONE label=... on success, EVAL_FAIL otherwise.
"""
import argparse
import functools
import gzip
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
import parity  # noqa: E402  (tpu-parity helpers)
import step0_probe as sp  # noqa: E402  (arch_overrides, hf_dir, load_fmt, _grade_init, _grade_one, run)

REPO_ID, REVISION = 'allenai/olmicro-2.7b-base', '7a7826f1f95306b8e8f11da69a4ae6905dceab89'
EOS_ID, EOS_TEXT = 100257, '<|endoftext|>'
DATA_FILES = ('olmicro_eval.py', 'step0_probe.py', 'parity.py', 'protocol.json', 'benchmarks.jsonl', 'shared_format.py',
              'chat_template.jinja', 'shared_system_prompt.txt')
BUNDLE_FILES = ('maxtext-patched.tar.gz', 'olmicro-plugin.tar.gz', 'tunix.tar.gz', 'tpu_inference-0.0.0.post2.tar.gz',
                'patches/tpu_inference.py')
HBM, MAX_NUM_SEQS = 0.8, 256
SEED = int.from_bytes(os.urandom(4), 'little')   # a fresh engine RNG per launch (a restart must not replay a stream)
GEN_DEADLINE_S = 10 * 3600


def log(msg):
  print(msg, flush=True)


def proto(data):
  return json.loads((pathlib.Path(data) / 'protocol.json').read_text())


def max_model_len(p):
  return p['max_prompt_tokens'] + p['sampling']['max_new_tokens'] + 64


def sha_file(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


def gs(*cmd, check=True):
  return subprocess.run(['gcloud', 'storage', *cmd], capture_output=True, text=True, timeout=900, check=check)


@functools.lru_cache(maxsize=None)
def ckpt_metadata_sha(ckpt):
  """sha256 of the checkpoint's _CHECKPOINT_METADATA (the step directory's, else the item's own)."""
  for d in (ckpt.rsplit('/', 1)[0], ckpt):
    r = subprocess.run(['gcloud', 'storage', 'cat', f'{d}/_CHECKPOINT_METADATA'], capture_output=True, timeout=300)
    if r.returncode == 0:
      return hashlib.sha256(r.stdout).hexdigest()
  raise RuntimeError(f'no _CHECKPOINT_METADATA for {ckpt}')


def versions():
  from importlib import metadata  # pylint: disable=import-outside-toplevel
  return {n: metadata.version(n) for n in ('vllm', 'tpu_inference', 'jax', 'jaxlib', 'libtpu')}


@functools.lru_cache(maxsize=None)
def key_parts(data, maxtext, ckpt, label, out):
  src = pathlib.Path(maxtext).parent
  return dict(files={n: sha_file(pathlib.Path(data) / n) for n in DATA_FILES},
              bundle={n: sha_file(src / n) for n in BUNDLE_FILES}, versions=versions(), ckpt=ckpt,
              ckpt_metadata=ckpt_metadata_sha(ckpt), label=label, out=out, revision=REVISION, hbm=HBM,
              max_num_seqs=MAX_NUM_SEQS)


def key(args):
  parts = key_parts(str(args.data), args.maxtext, args.ckpt, args.label, args.out)
  return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def work_dir(args):
  return pathlib.Path(args.work) / 'eval' / f'{args.label}-{key(args)}'


def requests(args):
  """[(request_id, benchmark, problem_id, sample, prompt_ids)] in a fixed order, and {problem_id: row}."""
  p = proto(args.data)
  data = pathlib.Path(args.data)
  if sha_file(data / 'benchmarks.jsonl') != p['benchmark_file_sha256']:
    raise RuntimeError('benchmarks.jsonl does not match protocol benchmark_file_sha256')
  fmt = sp.load_fmt(data)
  tok = parity.tok_load(sp.hf_dir(args.work))
  if tok.eos_token_id != EOS_ID or tok.bos_token_id is not None or fmt.OLMICRO.eos_id != EOS_ID or fmt.OLMICRO.bos:
    raise RuntimeError(f'tokenizer eos {tok.eos_token_id} bos {tok.bos_token_id} vs OLMICRO {fmt.OLMICRO}')
  rows = [json.loads(l) for l in (data / 'benchmarks.jsonl').read_text().splitlines()]
  rows = sorted((r for r in rows if r['source'] in p['benchmarks']), key=lambda r: int(r['idx']))
  out, by_pid = [], {}
  for b, spec in p['benchmarks'].items():
    mine = [r for r in rows if r['source'] == b]
    if len(mine) != spec['problems'] or any(int(r['n']) != spec['n'] for r in mine):
      raise RuntimeError(f'{b}: {len(mine)} problems (want {spec["problems"]}) or n differs from {spec["n"]}')
    for r in mine:
      ids = fmt.prompt_ids(r['problem'], tok, tokens=fmt.OLMICRO)
      if len(ids) > p['max_prompt_tokens'] or EOS_ID in ids:
        raise RuntimeError(f'{r["problem_id"]}: {len(ids)} prompt tokens')
      by_pid[r['problem_id']] = r
      out += [(f'{r["problem_id"]}#{s}', b, r['problem_id'], s, ids) for s in range(spec['n'])]
  if len({x[0] for x in out}) != len(out):
    raise RuntimeError('duplicate request ids')
  return out, by_pid


def shard_requests(reqs, p, s):
  return [r for i, r in enumerate(reqs) if i % p['shards'] == s]


def shard_name(s):
  return f'shard-{s:02d}.jsonl'


def cmd_fetch(args):
  from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
  import transformers_plugin  # pylint: disable=import-outside-toplevel
  work = pathlib.Path(args.work)
  d = work / 'hf' / REVISION
  snapshot_download(REPO_ID, revision=REVISION, local_dir=str(d), token=False,
                    allow_patterns=['*.json', '*.py', 'tokenizer*', '*.txt', '*.jinja'])
  plugin_dir = pathlib.Path(transformers_plugin.__file__).parent
  code = {n: (d / n).exists() and (d / n).read_bytes() == (plugin_dir / n).read_bytes()
          for n in ('modeling_olmicro.py', 'configuration_olmicro.py')}
  if not all(code.values()):
    raise RuntimeError(f'model repo code differs from the plugin: {code}')
  (work / 'fetch.json').write_text(json.dumps(dict(repo=REPO_ID, commit=REVISION, weights=False, code_matches_plugin=code)))
  log(f'FETCH {REVISION[:12]}')


def sampler_for(args):
  """One MaxTextVllmSampler over every local chip (TP = chips), every weight synced from ITEMS (bf16) and checked."""
  os.environ['NEW_MODEL_DESIGN'] = '1'
  import jax  # pylint: disable=import-outside-toplevel
  import numpy as onp  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  import transformers_plugin  # pylint: disable=import-outside-toplevel
  transformers_plugin.register_config()
  from tunix.generate.vllm_sampler import VllmConfig  # pylint: disable=import-outside-toplevel
  from tunix.generate import mappings  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE  # pylint: disable=import-outside-toplevel
  from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmSampler  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  p = proto(args.data)
  mml = max_model_len(p)
  devices = jax.devices()
  n = len(devices)
  if jax.process_count() != 1 or n not in (4, 8):
    raise RuntimeError(f'one host with 4 or 8 chips expected, got {jax.process_count()} processes, {n} devices')
  d = sp.hf_dir(args.work)
  hf_cfg = json.loads((d / 'config.json').read_text())
  o = parity.olmicro_overrides(hf_cfg, 0, mml, p['max_prompt_tokens'], work_dir(args) / 'run', args.ckpt)
  for k in parity.FP32:
    o.pop(k, None)
  # the checkpoints are olmicro-2.7b, unscanned (the overrides above repeat that preset's architecture); weights loaded
  # FSDP over every chip, then resharded by the sync into vLLM's tensor-parallel layout
  o.update(model_name='olmicro-2.7b', dtype='bfloat16', weight_dtype='bfloat16', attention='dot_product',
           ici_fsdp_parallelism=n)
  trainer_cfg = parity.mt_config(args.maxtext, o)
  model, _ = model_creation_utils.from_pretrained(trainer_cfg, devices=devices, model_mode=MODEL_MODE_AUTOREGRESSIVE,
                                                  wrap_with_tunix_adapter=True)
  state = nnx.state(model, nnx.Param)
  del model
  tok = parity.tok_load(d)
  mesh = jax.sharding.Mesh(onp.array(devices).reshape(1, n), ('data', 'model'))
  vcfg = VllmConfig(mesh=mesh, hbm_utilization=HBM, init_with_random_weights=True, tensor_parallel_size=n,
                    data_parallel_size=1, mapping_config=mappings.MappingConfig(),
                    additional_config=dict(maxtext_config=dict(model_name='olmicro-275m', model_call_mode='inference',
                                                               log_config=False, weight_dtype='bfloat16',
                                                               max_target_length=mml, **sp.arch_overrides(hf_cfg))),
                    engine_kwargs=dict(model=str(d), max_model_len=mml, max_num_seqs=MAX_NUM_SEQS, async_scheduling=False,
                                       enable_prefix_caching=False, seed=SEED,
                                       hf_overrides=dict(architectures=['MaxTextForCausalLM'],
                                                         max_position_embeddings=max(mml, 8192))))
  sampler = MaxTextVllmSampler(tokenizer=tok, config=vcfg, converter=None, direct_maxtext_sync=True, scan_axis=1,
                               layer_pattern_length=trainer_cfg.inhomogeneous_layer_cycle_interval)
  sampler.update_params(state)
  src = parity._flat_params(state)  # pylint: disable=protected-access  (unscanned: unroll leaves the keys as they are)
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
  log(f'GEN sampler ready: tp={n} max_model_len={mml} max_num_seqs={MAX_NUM_SEQS} synced_leaves={len(dst)}')
  return sampler, len(dst), n


def data_object(s, sha):
  return f'shard-{s:02d}-{sha[:16]}.jsonl'


def upload_shard(args, wd, s):
  """The data under its content name first, then the metadata naming it."""
  meta = json.loads((wd / f'{shard_name(s)}.meta.json').read_text())
  gs('cp', '-q', str(wd / shard_name(s)), f"{args.out}/{data_object(s, meta['sha256'])}")
  # create-once: a shard another attempt already committed is never replaced. A refused (or timed-out) create whose
  # existing metadata is this shard's with the same sha256 is our own commit (gcloud retried after a first attempt
  # that landed), so it counts as done.
  try:
    r = gs('cp', '--if-generation-match=0', str(wd / f'{shard_name(s)}.meta.json'),
           f'{args.out}/{shard_name(s)}.meta.json', check=False)
    why = None if r.returncode == 0 else f'rc {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}'
  except subprocess.TimeoutExpired as e:
    why = f'timeout: {e}'
  if why is None:
    return
  have = gs('cat', f'{args.out}/{shard_name(s)}.meta.json', check=False)
  try:
    got = json.loads(have.stdout) if have.returncode == 0 else None
  except ValueError:
    got = None
  if isinstance(got, dict) and got.get('shard') == s and got.get('sha256') == meta['sha256'] and \
     all(k in got for k in ('n', 'new_tokens', 'synced_leaves', 'tp', 'versions')):
    log(f'COMMIT shard {s}: already committed with the same sha256 (create refused: {why})')
    return
  raise RuntimeError(f'commit of shard {s} refused ({why}) and the prefix holds other or no metadata: '
                     f'cat rc {have.returncode} {(have.stdout or have.stderr)[:200]}')


def remote_done(args):
  """{shard: metadata} for shards whose metadata and the data object it names are both in PREFIX."""
  r = gs('ls', f'{args.out}/shard-*', check=False)
  if r.returncode != 0 and 'matched no objects' not in r.stderr:
    raise RuntimeError(f'listing {args.out} failed: {r.stderr[-300:]}')
  names = set(u.rsplit('/', 1)[1] for u in r.stdout.split())
  done = {}
  for name in names:
    if name.endswith('.jsonl.meta.json'):
      meta = json.loads(gs('cat', f'{args.out}/{name}').stdout)
      if data_object(int(meta['shard']), meta['sha256']) in names:
        done[int(meta['shard'])] = meta
  return done


def sync_prefix(args, p):
  """Check or create PREFIX/key.json, upload any local shard missing there, download the shards it holds. Returns the
  shards still to generate."""
  wd = work_dir(args)
  wd.mkdir(parents=True, exist_ok=True)
  k = dict(key=key(args), **key_parts(str(args.data), args.maxtext, args.ckpt, args.label, args.out))
  r = gs('cat', f'{args.out}/key.json', check=False)
  if r.returncode == 0:
    if json.loads(r.stdout).get('key') != k['key']:
      raise RuntimeError(f'{args.out} was written under other inputs: {r.stdout[:300]}')
  else:
    (wd / 'key.json').write_text(json.dumps(k, indent=1))
    gs('cp', '-q', '--if-generation-match=0', str(wd / 'key.json'), f'{args.out}/key.json')
  done = remote_done(args)
  for s in range(p['shards']):   # a local shard whose upload did not finish: upload it now
    meta = wd / f'{shard_name(s)}.meta.json'
    if s not in done and (wd / shard_name(s)).exists() and meta.exists():
      if sha_file(wd / shard_name(s)) == json.loads(meta.read_text())['sha256']:
        upload_shard(args, wd, s)
  done = remote_done(args)
  for s, meta in done.items():   # the prefix wins: its metadata and the bytes it names become the local copy
    if not ((wd / shard_name(s)).exists() and sha_file(wd / shard_name(s)) == meta['sha256']):
      gs('cp', '-q', f"{args.out}/{data_object(s, meta['sha256'])}", str(wd / shard_name(s)))
      if sha_file(wd / shard_name(s)) != meta['sha256']:
        raise RuntimeError(f'{data_object(s, meta["sha256"])} in {args.out} does not match its sha256')
    (wd / f'{shard_name(s)}.meta.json').write_text(json.dumps(meta))
  todo = [s for s in range(p['shards']) if s not in done]
  log(f'PREFIX {args.out} shards done {sorted(done)} todo {todo}')
  return todo


def check_rows(lines, expected, max_new):
  """Each generated row must be its expected request (id, benchmark, problem, sample) with a valid finish."""
  got = [json.loads(l) for l in lines]
  if [g['id'] for g in got] != [r[0] for r in expected]:
    raise RuntimeError('rows are not the shard\'s requests in order')
  for g, (rid, b, pid, k, prompt) in zip(got, expected):
    ids = g['tokens']
    ok = (g['benchmark'], g['problem_id'], g['sample'], g['prompt_tokens']) == (b, pid, k, len(prompt)) and (
        (g['finish'] == 'stop' and ids and len(ids) <= max_new and ids[-1] == EOS_ID and EOS_ID not in ids[:-1]) or
        (g['finish'] == 'length' and len(ids) == max_new and EOS_ID not in ids))
    if not ok:
      raise RuntimeError(f'{rid}: finish {g["finish"]!r} with {len(ids)} tokens or wrong request fields')
  return got


def cmd_gen(args):
  from vllm import SamplingParams  # pylint: disable=import-outside-toplevel
  p = proto(args.data)
  wd = work_dir(args)
  reqs, _ = requests(args)
  todo = sync_prefix(args, p)
  if not todo:
    log('GEN nothing to do')
    return
  sampler, n_target, tp = sampler_for(args)
  smp = p['sampling']
  for s in todo:
    mine = shard_requests(reqs, p, s)
    sps = SamplingParams(temperature=smp['temperature'], top_p=smp['top_p'], top_k=smp['top_k'],
                         max_tokens=smp['max_new_tokens'], stop_token_ids=smp['stop_token_ids'], ignore_eos=False,
                         detokenize=False)
    t0 = time.time()
    outs = sampler.llm.generate([{'prompt_token_ids': [int(x) for x in r[4]]} for r in mine], sps, use_tqdm=False)
    wall = time.time() - t0
    lines = [json.dumps(dict(id=rid, benchmark=b, problem_id=pid, sample=k, prompt_tokens=len(ids_in),
                             tokens=[int(x) for x in o.outputs[0].token_ids], finish=o.outputs[0].finish_reason))
             for (rid, b, pid, k, ids_in), o in zip(mine, outs)]
    check_rows(lines, mine, smp['max_new_tokens'])
    tmp = wd / f'{shard_name(s)}.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    n_tok = sum(len(json.loads(l)['tokens']) for l in lines)
    meta = dict(shard=s, n=len(lines), new_tokens=n_tok, wall_s=round(wall), tok_per_s=round(n_tok / wall),
                synced_leaves=n_target, sha256=sha_file(tmp), tp=tp, engine_seed=SEED, versions=versions())
    (wd / f'{shard_name(s)}.meta.json').write_text(json.dumps(meta))
    tmp.rename(wd / shard_name(s))
    upload_shard(args, wd, s)            # done only once both objects are in PREFIX
    log(f'GEN shard {s} n={len(lines)} new_tokens={n_tok} wall={wall:.0f}s tok/s={n_tok / wall:.0f}')


def cmd_grade(args):
  from concurrent.futures import ProcessPoolExecutor  # pylint: disable=import-outside-toplevel
  import multiprocessing as mp  # pylint: disable=import-outside-toplevel
  p = proto(args.data)
  wd = work_dir(args)
  fmt = sp.load_fmt(args.data)
  reqs, by_pid = requests(args)
  tok = parity.tok_load(sp.hf_dir(args.work))
  done = remote_done(args)
  gens, metas = [], []
  for s in range(p['shards']):
    meta = done.get(s)
    if meta is None or sha_file(wd / shard_name(s)) != meta['sha256']:
      raise RuntimeError(f'shard {s} is not the one in {args.out}')
    gens += check_rows((wd / shard_name(s)).read_text().splitlines(), shard_requests(reqs, p, s),
                       p['sampling']['max_new_tokens'])
    metas.append(meta)
  if sorted(g['id'] for g in gens) != sorted(r[0] for r in reqs):
    raise RuntimeError(f'generations do not match the requests one to one: {len(gens)} vs {len(reqs)}')
  recs = []
  for g in gens:
    finished = g['finish'] == 'stop'
    text = tok.decode(g['tokens'], skip_special_tokens=False)
    if finished and not text.endswith(EOS_TEXT):
      raise RuntimeError(f"{g['id']}: EOS id did not decode to {EOS_TEXT!r}")
    recs.append(dict(id=g['id'], benchmark=g['benchmark'], problem_id=g['problem_id'], sample=g['sample'],
                     finished=finished, new_tokens=len(g['tokens']), text=text,
                     format_valid=bool(finished and fmt.parse(text, 'boxed', EOS_TEXT).valid)))
  tasks = [(r['text'], by_pid[r['problem_id']]['answer'], EOS_TEXT) for r in recs]
  with ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 4), mp_context=mp.get_context('spawn'),
                           initializer=sp._grade_init, initargs=(str(args.data),)) as ex:  # pylint: disable=protected-access
    correct = list(ex.map(sp._grade_one, tasks, chunksize=16))  # pylint: disable=protected-access
  for r, ok in zip(recs, correct):
    r['correct'] = bool(ok) and r['finished']     # a truncated sample scores 0
  summary = {}
  for b, spec in p['benchmarks'].items():
    rs = [r for r in recs if r['benchmark'] == b]
    per = {}
    for r in rs:
      per.setdefault(r['problem_id'], []).append(r['correct'])
    acc = np.array([np.mean(v) for v in per.values()])
    assert len(acc) == spec['problems'] and len(rs) == spec['problems'] * spec['n'], (b, len(acc), len(rs))
    summary[b] = dict(accuracy=round(100 * float(acc.mean()), 2),
                      se=round(100 * float(acc.std(ddof=1) / np.sqrt(len(acc))), 2),
                      correct=int(sum(r['correct'] for r in rs)), samples=len(rs), problems=len(acc),
                      truncated=round(100 * float(np.mean([not r['finished'] for r in rs])), 1),
                      format_valid=round(100 * float(np.mean([r['format_valid'] for r in rs])), 1),
                      mean_new_tokens=round(float(np.mean([r['new_tokens'] for r in rs]))))
  result = dict(label=args.label, checkpoint=args.ckpt, protocol=p['schema'],
                protocol_sha256=sha_file(pathlib.Path(args.data) / 'protocol.json'), key=key(args), revision=REVISION,
                summary=summary, gen=dict(new_tokens=sum(m['new_tokens'] for m in metas), shards=len(metas),
                                          synced_leaves=sorted({m['synced_leaves'] for m in metas}),
                                          tp=sorted({m['tp'] for m in metas}), versions=metas[0]['versions']))
  (wd / 'result.json').write_text(json.dumps(result, indent=1))
  with gzip.open(wd / 'records.jsonl.gz', 'wt') as f:
    f.write('\n'.join(json.dumps(r) for r in recs) + '\n')
  gs('cp', '-q', str(wd / 'records.jsonl.gz'), str(wd / 'result.json'), f'{args.out}/')
  short = {b: f"{v['accuracy']}+-{v['se']} ({v['correct']}/{v['samples']}) trunc {v['truncated']}%"
           for b, v in summary.items()}
  log(f'EVAL_DONE label={args.label} ' + json.dumps(short, separators=(',', ':')))


def lock_fd_open():
  try:
    os.fstat(9)
    return True
  except OSError:
    return False


def cmd_all(args):
  t_all = time.time()
  work = pathlib.Path(args.work)
  (work / 'logs').mkdir(parents=True, exist_ok=True)
  me = [sys.executable, str(pathlib.Path(__file__).resolve())]
  common = [str(work), '--maxtext', args.maxtext, '--data', str(args.data), '--ckpt', args.ckpt, '--label', args.label,
            '--out', args.out]
  cpu = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  for step in ('fetch',):
    if sp.run(me + [step] + common, cpu, work / 'logs' / f'eval-{step}.log').returncode:
      raise SystemExit(f'{step} failed: {(work / "logs" / f"eval-{step}.log").read_text()[-600:]}')
  keep = (9,) if lock_fd_open() else ()   # remote.sh eval holds logs/eval.lock on fd 9: children keep it
  left = lambda: args.deadline_s - (time.time() - t_all)
  if left() <= 0:
    raise SystemExit('deadline before generation')
  with open(work / 'logs' / 'eval-gen.log', 'w') as f:
    # remote.sh eval holds logs/eval.lock on fd 9: gen keeps it, so the lock lasts as long as any eval process
    pr = subprocess.Popen(me + ['gen'] + common, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=keep)
    try:
      rc = pr.wait(timeout=max(1, left()))
    except subprocess.TimeoutExpired:
      pr.kill()
      pr.wait()
      raise SystemExit('gen failed: deadline')   # pylint: disable=raise-missing-from
  if rc:
    raise SystemExit(f'gen failed: {(work / "logs" / "eval-gen.log").read_text()[-600:]}')
  if left() <= 0:
    raise SystemExit('deadline before grading')
  with open(work / 'logs' / 'eval-grade.log', 'w') as f:   # keeps fd 9 (the lock) like gen
    grade_rc = subprocess.run(me + ['grade'] + common, env=cpu, stdout=f, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, pass_fds=keep, check=False, timeout=max(1, left())).returncode
  if grade_rc:
    raise SystemExit(f'grade failed: {(work / "logs" / "eval-grade.log").read_text()[-600:]}')
  log([l for l in (work / 'logs' / 'eval-grade.log').read_text().splitlines() if l.startswith('EVAL_DONE ')][-1])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['all', 'fetch', 'gen', 'grade'])
  ap.add_argument('work')
  ap.add_argument('--maxtext', required=True)
  ap.add_argument('--data', required=True, type=pathlib.Path)
  ap.add_argument('--ckpt', required=True)
  ap.add_argument('--label', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--deadline-s', type=int, default=GEN_DEADLINE_S,
                  help='all: stop gen and fail at this many seconds (the controller passes what its cap allows)')
  args = ap.parse_args()
  os.environ.setdefault('OLMICRO_MAXTEXT', args.maxtext)
  try:
    {'all': cmd_all, 'fetch': cmd_fetch, 'gen': cmd_gen, 'grade': cmd_grade}[args.cmd](args)
  except BaseException as e:  # pylint: disable=broad-except
    if args.cmd == 'all':
      log(f'EVAL_FAIL label={args.label} {type(e).__name__}: {str(e)[-600:]}')
    raise


if __name__ == '__main__':
  main()
