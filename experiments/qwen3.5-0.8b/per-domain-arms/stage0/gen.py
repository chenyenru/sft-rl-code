"""Generation for the Qwen3.5-0.8B stage-0 eval on a TPU host: vLLM's offline LLM on the pinned HF snapshot.

    gen.py --items 'ITEMS/*.jsonl' --model-dir SNAPSHOT --data DATA --out OUT [--modes thinking,nonthinking,...]
           [--shard K/N] [--tp 1] [--limit N]

For each mode (protocol "modes") and each item of this shard (int(sha256(item_id), 16) % N == K): the prompt is
prompts.render(item, enable_thinking) with the item's images (images.Resolver) as multi_modal_data, sampled
samples_per_item times with the mode's sampling for the item's modality (common.mode_sampling: the card's settings per
mode and modality), up to the item's max_new_tokens; a mode with no sampling for a modality skips those items. The
engine is the protocol's single configuration (protocol 'engine').
Diagnostic modes (protocol modes.*.diagnostic) run on the `subset` items only. Output: OUT/gen-<mode>-<K>of<N>.jsonl,
one line per sample: item_id, mode, sample, text, finish_reason, completion_tokens, prompt_tokens, loop_period
(loops.end_loop on the completion's token ids without a trailing EOS) and sig (signature(): model revision, rendered
prompt, image refs, sampling). A rerun resumes: items with all samples at the current signature are kept and skipped;
everything else in the file (torn lines, partial items, stale signatures) is dropped and regenerated.
An item whose prompt (with images) exceeds its max_prompt_tokens is recorded once per sample with finish_reason
"prompt_too_long" and no text: it counts as unfinished.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import images  # noqa: E402
import loops  # noqa: E402
import prompts  # noqa: E402


def in_shard(item_id, k, n):
  return int(common.sha256_bytes(item_id.encode()), 16) % n == k


def load_items(pattern, k, n, limit=None):
  items = []
  for f in sorted(glob.glob(pattern)):
    items += [it for it in common.read_jsonl(f) if in_shard(it['item_id'], k, n)]
  ids = [it['item_id'] for it in items]
  if len(set(ids)) != len(ids):
    raise ValueError('duplicate item ids across item files')
  return items[:limit] if limit else items


def signature(item, mode_name, text, protocol, image_shas):
  """What a sample was generated from: model revision, seed, rendered prompt, the images' source bytes (sha256 per image,
  images.Resolver.source_sha), the caps and the sampling. Resume reuses a sample only at the current signature, and
  gate.py recomputes it and refuses any sample whose signature differs."""
  key = dict(rev=protocol['model']['revision'], seed=protocol['seed'], n=protocol['samples_per_item'], prompt=text,
             images=image_shas, max_tokens=item['max_new_tokens'], max_prompt_tokens=item['max_prompt_tokens'],
             max_pixels=protocol['image']['max_pixels'], grid=protocol['image'].get('grid'), engine=protocol['engine'],
             mode=mode_name,
             thinking=protocol['modes'][mode_name]['enable_thinking'],
             sampling=common.mode_sampling(protocol, mode_name, item['domain']))
  return common.sha256_bytes(json.dumps(key, sort_keys=True, ensure_ascii=False).encode())[:16]


def item_signature(item, mode_name, protocol, resolver):
  shas = [resolver.source_sha(r) for r in prompts.image_refs(item)] if hasattr(resolver, 'source_sha') else []
  return signature(item, mode_name, prompts.render(item, protocol['modes'][mode_name]['enable_thinking']), protocol, shas)


def resume(path, sigs, n):
  """For the items of this invocation (sigs): keep those whose n samples are all present at the current signature and
  drop their other lines (partial, stale, duplicate). Lines of items this invocation does not run (another pass on
  the same file, e.g. the subset pass before the bench pass) are kept unchanged. Lines cut by a preemption (bad
  UTF-8 or JSON) are dropped. Returns the item ids of this invocation that are done."""
  path = Path(path)
  if not path.exists():
    return set()
  by_item, others = {}, []
  with open(path, 'rb') as f:
    for raw in f:
      try:
        r = json.loads(raw.decode('utf-8'))
      except (UnicodeDecodeError, json.JSONDecodeError):
        continue
      i = r.get('item_id')
      if i not in sigs:
        others.append(r)
      elif sigs[i] == r.get('sig'):
        by_item.setdefault(i, {})[r['sample']] = r
  done = {i for i, v in by_item.items() if set(v) == set(range(n))}
  tmp = path.with_suffix('.resume.tmp')
  with open(tmp, 'w', encoding='utf-8') as f:
    for r in others:
      f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for i in sorted(done):
      for k in range(n):
        f.write(json.dumps(by_item[i][k], ensure_ascii=False) + '\n')
  tmp.replace(path)
  return done


def make_engine(model_dir, tp, protocol):
  """The protocol's one engine configuration (protocol 'engine'): the same compiled shapes in every process, so the
  shared compile cache applies. The engine runs in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0) with async
  scheduling off, and tpu_presence.install() adds the presence penalty tpu-inference otherwise ignores."""
  import os  # pylint: disable=import-outside-toplevel
  os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'   # before vllm is imported: the sampler runs in this process
  from vllm import LLM  # pylint: disable=import-outside-toplevel
  import tpu_presence  # pylint: disable=import-outside-toplevel
  e = protocol['engine']
  if e.get('presence_patch'):
    tpu_presence.install()
  return LLM(model=str(model_dir), tensor_parallel_size=tp, max_model_len=e['max_model_len'],
             max_num_seqs=e['max_num_seqs'], seed=protocol['seed'], kv_cache_dtype=e['kv_cache_dtype'],
             async_scheduling=e['async_scheduling'],
             limit_mm_per_prompt={'image': e['max_images'], 'video': 0}, trust_remote_code=False)


def sampling(s, n, max_tokens, eos_id):
  """SamplingParams from a resolved sampling dict (common.mode_sampling)."""
  from vllm import SamplingParams  # pylint: disable=import-outside-toplevel
  return SamplingParams(n=n, temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'], min_p=s['min_p'],
                        presence_penalty=s['presence_penalty'], repetition_penalty=s['repetition_penalty'],
                        max_tokens=max_tokens, stop_token_ids=[eos_id], skip_special_tokens=True)


COUNTS = {'penalised_requests': 0}


def run(items, modes, protocol, engine, resolver, out_dir, shard_tag, prompt_len, sampling_fn=sampling, batch=256):
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  n, eos = protocol['samples_per_item'], protocol['model']['eos_id']
  for mode_name in modes:
    mode = protocol['modes'][mode_name]
    todo = [it for it in items if common.mode_applies(protocol, mode_name, it)]
    rendered = {it['item_id']: prompts.render(it, mode['enable_thinking']) for it in todo}
    sigs = {it['item_id']: item_signature(it, mode_name, protocol, resolver) for it in todo}
    path = out_dir / f'gen-{mode_name}-{shard_tag}.jsonl'
    have = resume(path, sigs, n)
    todo = [it for it in todo if it['item_id'] not in have]
    t0, written = time.time(), 0
    with open(path, 'a', encoding='utf-8') as f:
      for b in range(0, len(todo), batch):
        reqs, params, kept = [], [], []
        for it in todo[b:b + batch]:
          text = rendered[it['item_id']]
          ims = [resolver(r) for r in prompts.image_refs(it)]
          if prompt_len(text, ims) > it['max_prompt_tokens']:
            for s in range(n):
              f.write(json.dumps(dict(item_id=it['item_id'], mode=mode_name, sample=s, text='',
                                      finish_reason='prompt_too_long', completion_tokens=0, prompt_tokens=None,
                                      loop_period=None, sig=sigs[it['item_id']])) + '\n')
            continue
          req = {'prompt': text}
          if ims:
            req['multi_modal_data'] = {'image': ims}
          reqs.append(req)
          s_it = common.mode_sampling(protocol, mode_name, it['domain'])
          params.append(sampling_fn(s_it, n, it['max_new_tokens'], eos))
          COUNTS['penalised_requests'] += s_it['presence_penalty'] != 0.0
          kept.append(it)
        if reqs:
          outs = engine.generate(reqs, params, use_tqdm=False)
          if protocol['engine'].get('presence_patch') and COUNTS['penalised_requests']:
            import tpu_presence  # pylint: disable=import-outside-toplevel
            if tpu_presence.installed() and tpu_presence.applied_steps() == 0:   # at the first batch, not the end
              raise SystemExit(f"{COUNTS['penalised_requests']} requests had a presence penalty, but the TPU patch "
                               'never applied it')
          if len(outs) != len(reqs):
            raise RuntimeError(f'the engine returned {len(outs)} results for {len(reqs)} requests')
          for it, o in zip(kept, outs):
            if len(o.outputs) != n:
              raise RuntimeError(f"{it['item_id']}: {len(o.outputs)} samples, expected {n}")
            if not o.prompt_token_ids:   # the gate checks the engine's prompt count; without it nothing is recorded
              raise RuntimeError(f"{it['item_id']}: the engine returned no prompt_token_ids")
            for s, c in enumerate(o.outputs):
              ids = list(c.token_ids)
              body = ids[:-1] if ids and ids[-1] == eos else ids   # vLLM may keep the stop token in token_ids
              f.write(json.dumps(dict(item_id=it['item_id'], mode=mode_name, sample=s, text=c.text,
                                      finish_reason=c.finish_reason, completion_tokens=len(ids),
                                      prompt_tokens=len(o.prompt_token_ids),
                                      loop_period=loops.end_loop(body), sig=sigs[it['item_id']]),
                                 ensure_ascii=False) + '\n')
              written += 1
        f.flush()
    complete = resume(path, sigs, n)   # every item of this mode now has all its samples at the current signature
    missing = [i for i in sigs if i not in complete]
    if missing:
      raise RuntimeError(f'{mode_name}: {len(missing)} items without all {n} samples, e.g. {missing[:3]}')
    print(f'GEN mode={mode_name} items={len(todo)} samples={written} seconds={time.time() - t0:.0f}', flush=True)


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--items', required=True)
  ap.add_argument('--model-dir', required=True)
  ap.add_argument('--data', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--modes', default='thinking')
  ap.add_argument('--shard', default='0/1')
  ap.add_argument('--tp', type=int, default=1)
  ap.add_argument('--limit', type=int)
  a = ap.parse_args(argv)
  protocol = common.load_protocol()
  import fetch  # pylint: disable=import-outside-toplevel
  import items as items_mod  # pylint: disable=import-outside-toplevel
  fetch.verify_model(a.model_dir, protocol)
  k, n = map(int, a.shard.split('/'))
  items = load_items(a.items, k, n, a.limit)
  stale = [it['item_id'] for it in items
           if {x: it[x] for x in ('max_new_tokens', 'max_prompt_tokens')} != items_mod._limits(protocol, it['domain'])]
  if stale:
    raise SystemExit(f'{len(stale)} items carry caps that differ from the protocol (rebuild them), e.g. {stale[:3]}')
  modes = a.modes.split(',')
  unknown = [m for m in modes if m not in protocol['modes']]
  if unknown:
    raise SystemExit(f'unknown modes {unknown}')
  e = protocol['engine']
  too_big = [it['item_id'] for it in items if it['max_prompt_tokens'] + it['max_new_tokens'] > e['max_model_len']
             or len(prompts.image_refs(it)) > e['max_images']]
  if too_big:
    raise SystemExit(f'{len(too_big)} items exceed the protocol engine configuration, e.g. {too_big[:3]}')
  engine = make_engine(a.model_dir, a.tp, protocol)
  tok = engine.get_tokenizer()
  image_pad = '<|image_pad|>'

  processor = protocol['image']['processor']

  def prompt_len(text, ims):
    # text tokens + each image's tokens (images.qwen_image_tokens: smart_resize) in place of its single <|image_pad|>
    base = len(tok.encode(text, add_special_tokens=False))
    extra = sum(images.qwen_image_tokens(im.size[0], im.size[1], processor) - 1 for im in ims)
    if ims and text.count(image_pad) != len(ims):
      raise ValueError('image placeholders and images differ')
    return base + extra

  run(items, modes, protocol, engine, images.Resolver(a.data, protocol), a.out, f'{k}of{n}', prompt_len)
  if protocol['engine'].get('presence_patch') and COUNTS['penalised_requests']:
    import tpu_presence  # pylint: disable=import-outside-toplevel
    if tpu_presence.applied_steps() == 0:   # the serving check is skipped: this is the guard that the patch ran
      raise SystemExit(f"{COUNTS['penalised_requests']} requests had a presence penalty, but the TPU patch never applied it")
  print(f"GEN done presence_steps={__import__('tpu_presence').applied_steps()}", flush=True)


if __name__ == '__main__':
  main()
  # Everything is written, flushed and checked. Leave without Python's exit hooks: with the engine in-process
  # (VLLM_ENABLE_V1_MULTIPROCESSING=0, for tpu_presence) vLLM 0.35's atexit cleanup raises AttributeError
  # ('VllmModelWrapper' object has no attribute 'modules') and torch then segfaults in emptyHostCache, so a finished
  # shard exited non-zero and counted as failed (2026-12-18, s0-d1366a72c575 and very likely s0-be25cb47129c).
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(0)
