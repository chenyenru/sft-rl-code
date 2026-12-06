#!/usr/bin/env python3
"""One region's part of a split eval of a Hugging Face chat model (Qwen2.5-7B-Instruct; user 2026-12-04 'also do eval on
qwen2.5-7b-instruct', protocol-qwen25-7b-instruct.json staged as protocol.json).

Reuses olmicro_eval.py and split_eval.py unchanged (same shards, prefix layout, create-once commits, skip/done exchange,
SPLIT_COUNTS for merge_counts.py) and replaces only what is specific to an OLMicro MaxText checkpoint:
  - fetch: the model's full weights at the pinned revision from Hugging Face (read-only, no token) into WORK/hf/REV;
  - requests: Qwen's own chat template over shared_format.messages(problem) (system = shared system prompt);
  - the engine: plain vLLM over every chip (tensor parallel), weights from that snapshot, generation_config 'vllm' so it
    stops only at <|im_end|>; no MaxText model or weight sync (synced_leaves 0 in the shard metadata);
  - the key: the snapshot's config/index/tokenizer files stand in for the checkpoint metadata, and this file and
    split_eval.py are staged inputs too.
CKPT is 'hf:REPO@REVISION' and must equal the protocol's model repo and revision.

  hf_split_eval.py all WORK --maxtext SRC/maxtext --data DIR --ckpt hf:REPO@REV --label LABEL --out PREFIX
                   --order 0,1,...,7 --skip-file F --done-file F [--deadline-s N]
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olmicro_eval as oe  # noqa: E402
import split_eval as se  # noqa: E402
import step0_probe as sp  # noqa: E402

EOS_ID, EOS_TEXT = 151645, '<|im_end|>'
SNAPSHOT_FILES = ('config.json', 'generation_config.json', 'model.safetensors.index.json', 'tokenizer.json',
                  'tokenizer_config.json', 'vocab.json', 'merges.txt')
WORK = None   # set in main(): the snapshot lives in WORK/hf/REV
# Qwen2.5-7B: 28 query and 4 KV heads, so tensor parallelism over 4 chips (not 8; the slice is still charged in full).
# The engine uses vLLM's own model code (MODEL_IMPL_TYPE=vllm): the staged tpu_inference flax Qwen2 evaluates
# hf_config.text_config.hidden_size eagerly for untied embeddings and fails on this config (Codex c20261204-111504).
TP = 4
IMPL = 'vllm'
MIN_FREE_GB = 40   # the ~15.2 GB snapshot plus headroom on the VM's disk


def log(msg):
  print(msg, flush=True)


def parse_ckpt(ckpt, p):
  m = re.fullmatch(r'hf:([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)@([0-9a-f]{40})', ckpt)
  if not m or (m.group(1), m.group(2)) != (p['model']['repo'], p['model']['revision']):
    raise SystemExit(f"--ckpt {ckpt!r} must be hf:{p['model']['repo']}@{p['model']['revision']}")
  return m.group(1), m.group(2)


def snapshot_sha(ckpt):
  """Stands in for olmicro_eval.ckpt_metadata_sha: sha256 over the snapshot's config, index and tokenizer files."""
  d = sp.hf_dir(WORK)
  h = hashlib.sha256()
  for n in SNAPSHOT_FILES:
    h.update(n.encode() + b'\0' + bytes.fromhex(oe.sha_file(d / n)))
  return h.hexdigest()


def requests(args):
  """[(request_id, benchmark, problem_id, sample, prompt_ids)] in a fixed order, and {problem_id: row}."""
  p = oe.proto(args.data)
  data = pathlib.Path(args.data)
  if oe.sha_file(data / 'benchmarks.jsonl') != p['benchmark_file_sha256']:
    raise RuntimeError('benchmarks.jsonl does not match protocol benchmark_file_sha256')
  fmt = sp.load_fmt(data)
  from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
  tok = AutoTokenizer.from_pretrained(str(sp.hf_dir(args.work)))
  if tok.convert_tokens_to_ids(EOS_TEXT) != EOS_ID or p['sampling']['stop_token_ids'] != [EOS_ID]:
    raise RuntimeError(f'{EOS_TEXT} is not id {EOS_ID}, or the protocol stops elsewhere')
  tail = tok.encode('<|im_start|>assistant\n', add_special_tokens=False)
  rows = [json.loads(l) for l in (data / 'benchmarks.jsonl').read_text().splitlines()]
  rows = sorted((r for r in rows if r['source'] in p['benchmarks']), key=lambda r: int(r['idx']))
  out, by_pid = [], {}
  for b, spec in p['benchmarks'].items():
    mine = [r for r in rows if r['source'] == b]
    if len(mine) != spec['problems'] or any(int(r['n']) != spec['n'] for r in mine):
      raise RuntimeError(f'{b}: {len(mine)} problems (want {spec["problems"]}) or n differs from {spec["n"]}')
    for r in mine:
      enc = tok.apply_chat_template(fmt.messages(r['problem']), add_generation_prompt=True, tokenize=True)
      ids = [int(x) for x in (enc['input_ids'] if hasattr(enc, 'keys') else enc)]   # a dict in newer transformers
      if len(ids) > p['max_prompt_tokens'] or ids[-len(tail):] != tail:
        raise RuntimeError(f'{r["problem_id"]}: {len(ids)} prompt tokens, or the prompt does not end the user turn')
      by_pid[r['problem_id']] = r
      out += [(f'{r["problem_id"]}#{s}', b, r['problem_id'], s, ids) for s in range(spec['n'])]
  if len({x[0] for x in out}) != len(out):
    raise RuntimeError('duplicate request ids')
  return out, by_pid


def cmd_fetch(args):
  from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
  p = oe.proto(args.data)
  repo, rev = parse_ckpt(args.ckpt, p)
  work = pathlib.Path(args.work)
  d = work / 'hf' / rev
  import shutil  # pylint: disable=import-outside-toplevel
  free = shutil.disk_usage(work).free / 2**30
  have = 0.0
  if (d / 'model.safetensors.index.json').exists():   # a complete earlier download needs no room; a partial one does
    wm = set(json.loads((d / 'model.safetensors.index.json').read_text())['weight_map'].values())
    have = 1.0 if all((d / f).exists() for f in wm) else 0.0
  if free < MIN_FREE_GB and not have:
    raise RuntimeError(f'{free:.0f} GB free under {work}, need {MIN_FREE_GB} for the snapshot')
  snapshot_download(repo, revision=rev, local_dir=str(d), token=False,
                    allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json'])
  cfg = json.loads((d / 'config.json').read_text())
  idx = json.loads((d / 'model.safetensors.index.json').read_text())
  missing = sorted({f for f in idx['weight_map'].values() if not (d / f).exists()})
  if cfg.get('architectures') != [p['model']['architecture']] or missing:
    raise RuntimeError(f"architectures {cfg.get('architectures')}, missing weight files {missing}")
  (work / 'fetch.json').write_text(json.dumps(dict(repo=repo, commit=rev, weights=True)))
  log(f'FETCH {repo}@{rev[:12]}')


class StopOnlyAtImEnd:
  """The LLM as olmicro_eval.cmd_gen calls it (.generate(prompts, params, use_tqdm=False)). cmd_gen builds
  SamplingParams(ignore_eos=False, stop_token_ids=[151645]); this vLLM would then also stop at the checkpoint's other EOS
  (<|endoftext|> 151643, generation_config.json), which check_rows rejects. The protocol stops only at <|im_end|>: each
  call's params must stop exactly there, and ignore_eos is set on that instance before the real generate (the input
  processor applies the model EOS settings after this boundary; Codex c20261204-153939). vLLM's classes are untouched."""

  def __init__(self, llm):
    self._llm = llm

  def generate(self, prompts, params, **kw):
    if list(params.stop_token_ids or []) != [EOS_ID]:
      raise RuntimeError(f'unexpected stop_token_ids {params.stop_token_ids}')
    params.ignore_eos = True
    return self._llm.generate(prompts, params, **kw)


class Engine:
  """What olmicro_eval.cmd_gen uses of its sampler: .llm."""

  def __init__(self, llm):
    self.llm = StopOnlyAtImEnd(llm)


def sampler_for(args):
  import jax  # pylint: disable=import-outside-toplevel
  from vllm import LLM  # pylint: disable=import-outside-toplevel
  p = oe.proto(args.data)
  mml = oe.max_model_len(p)
  n = len(jax.devices())
  if jax.process_count() != 1 or n not in (4, 8):
    raise RuntimeError(f'one host with 4 or 8 chips expected, got {jax.process_count()} processes, {n} devices')
  d = sp.hf_dir(args.work)
  cfg = json.loads((d / 'config.json').read_text())
  if mml > cfg['max_position_embeddings']:
    raise RuntimeError(f"max_model_len {mml} > max_position_embeddings {cfg['max_position_embeddings']}")
  heads, kv = cfg['num_attention_heads'], cfg['num_key_value_heads']
  if heads % TP or kv % TP:
    raise RuntimeError(f'{heads} query / {kv} KV heads do not split over TP {TP}')
  llm = LLM(model=str(d), tensor_parallel_size=TP, max_model_len=mml, max_num_seqs=oe.MAX_NUM_SEQS,
            gpu_memory_utilization=oe.HBM, seed=oe.SEED, enable_prefix_caching=False, generation_config='vllm')
  log(f'GEN engine ready: {d.name[:12]} tp={TP} of {n} chips impl={os.environ.get("MODEL_IMPL_TYPE")} '
      f'max_model_len={mml} max_num_seqs={oe.MAX_NUM_SEQS}')
  return Engine(llm), 0, TP


def patch(args):
  global WORK  # pylint: disable=global-statement
  WORK = args.work
  os.environ['MODEL_IMPL_TYPE'] = IMPL          # before anything imports vllm / tpu_inference in this process
  os.environ.pop('NEW_MODEL_DESIGN', None)      # the OLMicro sampler's setting; not for this engine
  # sampler_for initializes JAX before LLM(); the engine must not fork a child that inherits it (Codex c20261204-112251)
  os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
  p = oe.proto(args.data)
  if p['schema'] != 'hf-qwen25-7b-instruct-math-v1':
    raise SystemExit(f"protocol.json is {p['schema']}, not the Qwen protocol")
  repo, rev = parse_ckpt(args.ckpt, p)
  oe.REPO_ID, oe.REVISION = repo, rev
  oe.EOS_ID, oe.EOS_TEXT = EOS_ID, EOS_TEXT
  oe.DATA_FILES = tuple(oe.DATA_FILES) + ('split_eval.py', 'hf_split_eval.py')
  oe.ckpt_metadata_sha = snapshot_sha
  oe.requests = requests
  oe.cmd_fetch = cmd_fetch
  oe.sampler_for = sampler_for


def cmd_all(args):
  t_all = time.time()
  work = pathlib.Path(args.work)
  (work / 'logs').mkdir(parents=True, exist_ok=True)
  me = [sys.executable, str(pathlib.Path(__file__).resolve())]
  common = [str(work), '--maxtext', args.maxtext, '--data', str(args.data), '--ckpt', args.ckpt, '--label', args.label,
            '--out', args.out, '--order', args.order, '--skip-file', args.skip_file, '--done-file', args.done_file]
  cpu = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  keep = (9,) if oe.lock_fd_open() else ()   # remote.sh hfsplit holds logs/evalsplit.lock on fd 9
  left = lambda: args.deadline_s - (time.time() - t_all)

  def step(name, env):
    if left() <= 0:
      raise SystemExit(f'deadline before {name}')
    lf = work / 'logs' / f'evalsplit-{name}.log'
    with open(lf, 'w') as f:
      pr = subprocess.Popen(me + [name] + common, env=env, stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, pass_fds=keep)
      try:
        rc = pr.wait(timeout=max(1, left()))
      except subprocess.TimeoutExpired:
        pr.kill()
        pr.wait()
        raise SystemExit(f'{name} failed: deadline')   # pylint: disable=raise-missing-from
    if rc:
      raise SystemExit(f'{name} failed: {lf.read_text()[-600:]}')
    return lf

  step('fetch', cpu)
  step('gen', None)
  lf = step('counts', cpu)
  for l in lf.read_text().splitlines():
    if l.startswith(('SPLIT_COUNTS ', 'SPLIT_DONE ')):
      log(l)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['all', 'fetch', 'gen', 'counts'])
  ap.add_argument('work')
  ap.add_argument('--maxtext', required=True)
  ap.add_argument('--data', required=True, type=pathlib.Path)
  ap.add_argument('--ckpt', required=True)
  ap.add_argument('--label', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--order', required=True)
  ap.add_argument('--skip-file', required=True)
  ap.add_argument('--done-file', required=True)
  ap.add_argument('--deadline-s', type=int, default=oe.GEN_DEADLINE_S)
  args = ap.parse_args()
  os.environ.setdefault('OLMICRO_MAXTEXT', args.maxtext)
  try:
    patch(args)
    {'all': cmd_all, 'fetch': oe.cmd_fetch, 'gen': se.cmd_gen, 'counts': se.cmd_counts}[args.cmd](args)
  except BaseException as e:  # pylint: disable=broad-except
    if args.cmd == 'all':
      log(f'SPLIT_FAIL label={args.label} {type(e).__name__}: {str(e)[-600:]}')
    raise


if __name__ == '__main__':
  main()
