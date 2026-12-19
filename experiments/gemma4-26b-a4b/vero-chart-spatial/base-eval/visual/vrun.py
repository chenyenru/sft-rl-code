"""One vLLM engine (TP4 on one chip group of a v6e-8, or TP8 on chip group all) on its shard of the visual eval's non-chart benchmarks. Staged as
visual/vrun.py; the runtime venv's python (the RL runtime: vLLM 0ba2aa35 + tpu-inference 0.0.0.post2, as the chart
eval). ChartQA and the chart dev set do not come here: vchart.py runs them through chart-sft/ceval_run.py.

    python vrun.py --protocol ROOT/protocol/visual_protocol.json --root ROOT --data-dir D --model-dir SNAPSHOT
        --benchmarks chartqa_pro,infovqa_val,... --shard K/N --chip-group 0|1 --out DIR
        [--multi-image] [--limit L [--pick first|multi]] [--chunk 256]

Every setting that changes outputs comes from the protocol, the same values chart-sft/ceval_run.py uses (the
protocol test checks ceval_run.py's literal arguments against it):
  files       every protocol file must be staged under ROOT with its sha256, and the model dir's small files must be
              the pinned snapshot's (exit 8)
  chips       the chip group's environment (protocol layouts.base_eval) is set before JAX loads: one JAX process on
              chips 0-3 or 4-7, VLLM_ENABLE_V1_MULTIPROCESSING=0, offline
  items       vtasks.load: every item whose index mod N is K, of each benchmark in the order given; --limit keeps L of
              each (smoke runs only; vtasks.limited: the first L, or with --pick multi the most images first)
  prompt      shared_format.prompt_ids([{"type": "image"}] * n_images + [{"type": "text", "text": question}]):
              <bos>{shared system prompt}\\n\\nUser: <|image|>...{question}\\n\\nAssistant: <think>\\n, as token ids
  images      vtasks.visuals: the Vero task's doc_to_visual, each image resized to 960x672 BICUBIC
  model       tpu-inference's native JAX Gemma4ForConditionalGeneration must be the class the registry gives for the
              model dir and the class the engine holds, multimodal (exit 4). The engine loads host/serve_gemma4_compat.py's
              view of the model dir (DIR/model-view: the config with transformers 5.15.1's per-layer flag), with Gemma 4's
              full-attention sizes restored and checked against the config and the K projection weights (exit 4;
              meta.json model_view), as chart/ceval_run.py and host/serve_run.py
  check       every request's prompt ids as the engine reports them must be MaxText's expansion of the ids sent:
              each <|image|> -> begin + 280 soft tokens + end (serve_score.expand; exit 3)
  image use   stage 0's check (serve_score.image_evidence) on three items of this shard: another item's images, same
              count, must move the greedy top-20 distribution (exit 6; log-probabilities missing: exit 5). With several
              images per item, the same decode with only the last image swapped is recorded too (not a gate)
  sampling    the protocol's decoding (temperature 0.6, top-p 0.95, 16,384 new tokens, stop on <eos> only, special
              tokens kept), engine seed 1. An item whose prompt leaves less than 16,384 tokens under max_model_len
              gets what is left (`budget` in its line; vLLM would stop it there anyway)
  multi-image a benchmark with max_images > 1 (BLINK, ERQA) runs only with --multi-image and alone: its engine takes
              max_images images per prompt (limit_mm_per_prompt), the one engine setting that differs
Generations are appended to DIR/generations.jsonl chunk by chunk (flushed and synced), so a run stopped by a
preemption resumes where it stopped: a new run on the same DIR (same protocol, benchmarks, shard, model dir and TP, kept in
DIR/run.json) asks only what is missing. One line per item: bench, index, native_id, question, text (special tokens
kept: a generation that stopped on the end token ends in "<eos>"), text_plain (the same token ids decoded without
special tokens: what Vero's lmms-eval scores), finish_reason, stop_reason, completion_tokens,
prompt_tokens, ended_with_eos (its last token is <eos>), budget, n_images, image_sha256, shard, chip_group.
At the end DIR/meta.json (engine, classes, image evidence, counts, timings, protocol sha256) and one line
  VRUN shard=K/N chip_group=G benchmarks=... items=... new=... tokens=... gen_s=... tok_s=... loaded=...
or VRUN_FAIL <reason> <detail> with exit 3 prompt_ids, 4 model_class, 5 probe_logprobs, 6 image_not_consumed,
8 protocol, 9 inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
EVIDENCE_QUESTIONS, EVIDENCE_TOKENS, EVIDENCE_POOL = 3, 16, 64


def log(msg):
  print(msg, flush=True)


def fail(code, reason, detail):
  log(f'VRUN_FAIL {reason} {detail}')
  return code


def read_done(path, shard, n, rewrite=False):
  """{(bench, index): row} of an earlier attempt's generations. Every record is written with its newline, so only the
  bytes after the last newline can be a record cut by a stop (even inside a UTF-8 character): they are dropped and
  that item is asked again. Any terminated line that is not a JSON record, a duplicate, or a row of another shard is a
  ValueError. rewrite=True also rewrites the file without the torn tail, so lines appended next start on their own."""
  done = {}
  p = Path(path)
  if not p.is_file():
    return done
  parts = p.read_bytes().split(b'\n')
  tail = parts.pop()                      # b'' when the file ends with a newline
  kept = []
  for i, line in enumerate(parts):
    if not line.strip():
      continue
    try:
      r = json.loads(line.decode('utf-8'))
      key = (r['bench'], int(r['index']))
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
      raise ValueError(f'{path}: line {i + 1} is not a generation record') from None
    if key in done:
      raise ValueError(f'{path}: {key} twice')
    if key[1] % n != shard:
      raise ValueError(f'{path}: {key} is not in shard {shard}/{n}')
    done[key] = r
    kept.append(line)
  if rewrite and tail:
    tmp = p.with_name('.' + p.name + '.tmp')
    tmp.write_bytes(b''.join(l + b'\n' for l in kept))
    tmp.replace(p)
  return done


def evidence_pairs(items, pixels, k):
  """[(i, j)] for the first k items that have a partner j in `items` with the same image count and other pixels
  (starting half the list away, as serve_score.other_index does)."""
  out, n = [], len(items)
  for i in range(n):
    if len(out) == k:
      break
    for step in range(n // 2, n // 2 + n):
      j = (i + step) % n
      if j != i and items[j]['n_images'] == items[i]['n_images'] and pixels[j] != pixels[i]:
        out.append((i, j))
        break
  return out


def last_image_probe(llm, greedy, pool, pool_ims, serve_score, serve_run):
  """[record]: for up to EVIDENCE_QUESTIONS multi-image items, the greedy decode with the real images, again, and with
  only the last image replaced by another item's (same image count, different last-image pixels). A diagnostic: any
  problem (no such pair, wrong prompt ids, missing log-probabilities, an engine error) is recorded, never raised."""
  try:
    last_px = [hashlib.sha256(ims[-1].tobytes()).hexdigest() for ims in pool_ims]
    pairs, n = [], len(pool)
    for i in range(n):
      if len(pairs) == EVIDENCE_QUESTIONS:
        break
      if pool[i]['n_images'] < 2:
        continue
      j = next((x for x in ((i + s) % n for s in range(1, n)) if pool[x]['n_images'] == pool[i]['n_images'] and last_px[x] != last_px[i]), None)
      if j is not None:
        pairs.append((i, j))
    if not pairs:
      return [dict(skipped='no two multi-image items with the same image count and different last images')]
    slots = [serve_score.evidence_slots(q) for q in range(len(pairs))]
    ims = {'real': lambda i, j: pool_ims[i], 'control': lambda i, j: pool_ims[i], 'other': lambda i, j: pool_ims[i][:-1] + [pool_ims[j][-1]]}
    outs = llm.generate([request(pool[i]['ids'], ims[role](i, j)) for (i, j), sl in zip(pairs, slots) for role in sl],
                        sampling_params=greedy, use_tqdm=False)
    if len(outs) != 3 * len(pairs) or any(list(o.prompt_token_ids or []) != pool[pairs[q // 3][0]]['want'] for q, o in enumerate(outs)):
      return [dict(skipped='the probe came back with another number of outputs or other prompt ids')]
    got = [serve_run.decoded(o.outputs[0]) if o.outputs else None for o in outs]
    if any(g is None for g in got):
      return [dict(skipped='the probe returned no usable log-probabilities')]
    out = []
    for q, ((i, j), sl) in enumerate(zip(pairs, slots)):
      r = {role: got[3 * q + s] for s, role in enumerate(sl)}
      ev = serve_score.image_evidence(r['real'], r['control'], r['other'])
      out.append(dict(ev, control=serve_score.finite(ev['control']), other=serve_score.finite(ev['other']), bench=pool[i]['bench'],
                      index=pool[i]['index'], other_index=pool[j]['index'], n_images=pool[i]['n_images'], swapped='last image only'))
    return out
  except Exception as ex:  # pylint: disable=broad-except
    return [dict(skipped=f'probe error {type(ex).__name__}: {str(ex)[:200]}')]


def plain_text(tok, token_ids):
  """The generation as Vero's lmms-eval scores it: vLLM's default text, special tokens skipped. vLLM detokenizes
  incrementally and never emits the bytes of an incomplete UTF-8 character at the end; a one-shot decode turns them
  into U+FFFD, so trailing U+FFFD are dropped here."""
  return tok.decode(token_ids, skip_special_tokens=True).rstrip('�')


def prompt_parts(n_images, question):
  """The user content shared_format renders: the images first, then the question (for one image exactly the parts
  chart-sft/ceval_run.py passes: [{'type': 'image'}, {'type': 'text', 'text': question}])."""
  return [{'type': 'image'} for _ in range(n_images)] + [{'type': 'text', 'text': question}]


def request(ids, ims):
  """One engine request: one image as the chart eval sends it (the image itself), several as a list."""
  return {'prompt_token_ids': ids, 'multi_modal_data': {'image': ims[0] if len(ims) == 1 else list(ims)}}


def main(argv=None):   # pylint: disable=too-many-locals,too-many-statements,too-many-return-statements,too-many-branches
  ap = argparse.ArgumentParser()
  for name in ('protocol', 'root', 'data-dir', 'model-dir', 'benchmarks', 'shard', 'chip-group', 'out'):
    ap.add_argument(f'--{name}', required=True)
  ap.add_argument('--multi-image', action='store_true')
  ap.add_argument('--limit', type=int, default=0, help='L items of each benchmark in this shard (smoke runs; vtasks.limited)')
  ap.add_argument('--pick', default='first', choices=['first', 'multi'],
                  help="with --limit: the first L, or 'multi' (the most images first, then multi-image items)")
  ap.add_argument('--chunk', type=int, default=256, help='requests per generate call (results are saved per chunk)')
  a = ap.parse_args(argv)
  root = Path(a.root)
  for p in (str(HERE), str(root / 'host'), str(root / 'prompts')):
    if p not in sys.path:
      sys.path.insert(0, p)
  import vcommon  # pylint: disable=import-outside-toplevel
  import vtasks  # pylint: disable=import-outside-toplevel
  protocol, psha = vcommon.load_protocol(a.protocol)
  problems = vcommon.verify_staged(protocol, root)
  problems = problems or (vcommon.model_problems(protocol, root, a.model_dir)
                          + vcommon.runtime_problems(protocol, 'engine') + vcommon.runtime_problems(protocol, 'scoring'))
  if problems:
    return fail(8, 'protocol', f'{len(problems)} staged files, model files or runtime packages differ from the protocol, e.g. {problems[:3]}')
  try:
    names = vtasks.benchmark_names(protocol, a.benchmarks)
    k, n = vcommon.parse_shard(a.shard)
  except ValueError as e:
    return fail(8, 'protocol', str(e))
  multi = [b for b in names if protocol['benchmarks'][b].get('max_images', 1) > 1]
  if multi and not a.multi_image:
    return fail(8, 'protocol', f'{multi} take several images per item: run them with --multi-image')
  if multi and len(names) != 1:
    return fail(8, 'protocol', 'a multi-image benchmark runs alone (its engine takes several images per prompt)')
  max_images = protocol['benchmarks'][names[0]]['max_images'] if multi else 1
  try:
    env = vcommon.chip_env(protocol, a.chip_group)
    tp = vcommon.engine_tp(protocol, a.chip_group)
    vcommon.apply_env(env)          # before JAX or vLLM is imported
  except ValueError as e:
    return fail(8, 'protocol', str(e))

  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  run = dict(protocol_sha256=psha, benchmarks=names, shard=f'{k}/{n}', model_dir=str(Path(a.model_dir).resolve()),
             limit=a.limit, pick=a.pick if a.limit else 'first', multi_image=bool(multi),
             tensor_parallel_size=tp)   # a TP4 run (chip group 0 or 1) never resumes as TP8 (all), nor the reverse
  gen_path = out / 'generations.jsonl'
  if (out / 'run.json').is_file():
    old = json.loads((out / 'run.json').read_text())
    if {k_: v for k_, v in old.items() if k_ != 'run_id'} != run:
      return fail(8, 'protocol', f'{out} holds another run ({old}); use a new --out')
    run = old
  elif gen_path.exists():
    return fail(8, 'protocol', f'{gen_path} exists without its run.json: generations of an unknown run; use a new --out')
  else:
    run = dict(run, run_id=uuid.uuid4().hex)   # every generation of this run carries it
    vcommon.atomic_write(out / 'run.json', json.dumps(run, indent=1, sort_keys=True) + '\n')
  os.environ['VLLM_XLA_CACHE_PATH'] = str(out.resolve() / 'xla-cache')   # local, per engine: never an inherited path
  try:
    done = read_done(gen_path, k, n, rewrite=True)
  except (ValueError, KeyError) as e:
    return fail(9, 'inputs', f'earlier generations unusable: {e}')

  log('VRUN_PHASE items')
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  import serve_score  # pylint: disable=import-outside-toplevel,import-error
  import serve_run  # pylint: disable=import-outside-toplevel,import-error
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  tok = Tokenizer.from_file(str(Path(a.model_dir) / 'tokenizer.json'))
  e = protocol['engine']
  items = []
  try:
    for b in names:
      mine = [it for it in vtasks.load(protocol, a.data_dir, b) if vcommon.shard_of(it['index'], n) == k]
      items += vtasks.limited(mine, a.limit, run['pick'])
  except (OSError, ValueError) as ex:
    return fail(9, 'inputs', str(ex))
  if not items:
    return fail(9, 'inputs', f'shard {k}/{n} holds no items of {names}')
  for it in items:
    it['ids'] = fmt.prompt_ids(prompt_parts(it['n_images'], it['question']), tok)
    if it['ids'].count(serve_score.IMAGE_ID) != it['n_images']:
      return fail(3, 'prompt_ids', f"{it['bench']} {it['index']}: {it['ids'].count(serve_score.IMAGE_ID)} image tokens for {it['n_images']} images")
    it['want'] = serve_score.expand(it['ids'])
    it['budget'] = min(protocol['decoding']['max_tokens'], e['max_model_len'] - len(it['want']))
    if it['budget'] < 1:
      return fail(9, 'inputs', f"{it['bench']} {it['index']}: a {len(it['want'])}-token prompt leaves no room under max_model_len")
  by_key = {(it['bench'], it['index']): it for it in items}
  stale = [key for key, r in done.items() if key not in by_key or r.get('question') != by_key[key]['question']
           or r.get('image_sha256') != by_key[key]['image_sha256'] or r.get('shard') != f'{k}/{n}' or r.get('run_id') != run['run_id']]
  if stale:
    return fail(9, 'inputs', f'{len(stale)} earlier generations are not this run\'s items (question, images or shard), e.g. {stale[:3]}')
  todo = [it for it in items if (it['bench'], it['index']) not in done]
  log(f"VRUN_PHASE items total={len(items)} done={len(items) - len(todo)} todo={len(todo)} "
      f"budget_capped={sum(it['budget'] < protocol['decoding']['max_tokens'] for it in items)}")

  registry, arch = serve_run.registry_class(a.model_dir)
  log(f'VRUN_PHASE model architectures={arch} registry={registry}')
  if registry != vcommon.NATIVE:
    return fail(4, 'model_class', f'the registry gives {registry} for {arch}, not {vcommon.NATIVE}')
  # transformers 5.15.1: the engine loads a view of the model dir with the per-layer flag in its config, and the
  # full-attention sizes are put back on the text config before the engine is built (host/serve_gemma4_compat.py,
  # as chart/ceval_run.py and host/serve_run.py)
  import serve_gemma4_compat as compat  # pylint: disable=import-outside-toplevel,import-error
  try:
    view, compat_record = compat.prepare(a.model_dir, out, root / 'snapshot.json')
  except (RuntimeError, ValueError, OSError) as ex:
    return fail(4, 'model_class', f'the Gemma 4 config fix does not hold for {a.model_dir}: {type(ex).__name__}: {str(ex)[:300]}')
  view_dir = str(view)
  log(f"VRUN_PHASE model_view view_config={compat_record['view_config_sha256'][:12]} text={json.dumps(compat_record['text'], sort_keys=True)} "
      f"k_proj_rows={json.dumps(compat_record['k_proj_rows'], sort_keys=True)}")
  import jax  # pylint: disable=import-outside-toplevel
  from vllm import LLM, SamplingParams  # pylint: disable=import-outside-toplevel
  local = [d.id for d in jax.local_devices()]
  if len(local) < tp:
    return fail(9, 'inputs', f"chip group {a.chip_group} shows {len(local)} chips to JAX, the engine needs {tp}")
  kwargs = vcommon.engine_kwargs(protocol, local[:tp], max_images, tp)
  t0 = time.time()
  llm = LLM(model=view_dir, **kwargs)
  load_s = time.time() - t0
  loaded, multimodal, why = serve_run.loaded_class(llm)
  ready_at = time.time()
  log(f'VRUN_PHASE engine_ready load_s={load_s:.0f} loaded={loaded} multimodal={multimodal}')
  if loaded is None:
    return fail(4, 'model_class', f"the engine's loaded model cannot be inspected ({why}), so it is not known to be {vcommon.NATIVE}")
  if loaded != vcommon.NATIVE or not multimodal:
    return fail(4, 'model_class', f'the engine loaded {loaded} (multimodal {multimodal}), not {vcommon.NATIVE}')
  try:
    compat_record['engine_text'] = compat.engine_check(llm)
  except RuntimeError as ex:
    return fail(4, 'model_class', str(ex))
  log(f"VRUN_PHASE engine_text {json.dumps(compat_record['engine_text'], sort_keys=True)}")

  # ---- did the model use the images? (stage 0's check, as ceval_run.py makes it on its ChartQA questions)
  log('VRUN_PHASE image_evidence')
  pool = items[:EVIDENCE_POOL]
  pool_ims = [vtasks.visuals(protocol, it) for it in pool]
  pixels = [hashlib.sha256(b''.join(im.tobytes() for im in ims)).hexdigest() for ims in pool_ims]
  pairs = evidence_pairs(pool, pixels, EVIDENCE_QUESTIONS)
  if not pairs:
    return fail(6, 'image_not_consumed', 'this shard holds no two items with the same image count and different images')
  greedy = SamplingParams(n=1, temperature=0.0, max_tokens=EVIDENCE_TOKENS, logprobs=20,
                          stop_token_ids=list(protocol['decoding']['stop_token_ids']), skip_special_tokens=False)
  slots = [serve_score.evidence_slots(q) for q in range(len(pairs))]
  pick = {'real': lambda i, j: pool_ims[i], 'control': lambda i, j: pool_ims[i], 'other': lambda i, j: pool_ims[j]}
  trio = [request(pool[i]['ids'], pick[role](i, j)) for (i, j), sl in zip(pairs, slots) for role in sl]
  outs = llm.generate(trio, sampling_params=greedy, use_tqdm=False)
  if len(outs) != len(trio) or any(list(o.prompt_token_ids or []) != pool[pairs[q // 3][0]]['want'] for q, o in enumerate(outs)):
    return fail(3, 'prompt_ids', "an image-evidence request came back with other prompt ids than MaxText's expansion")
  got = [serve_run.decoded(o.outputs[0]) for o in outs]
  if any(g is None for g in got):
    return fail(5, 'probe_logprobs', 'the engine returned no log-probabilities, or a list without the chosen token, for a greedy decode')
  by_role = [{role: got[3 * q + s] for s, role in enumerate(sl)} for q, sl in enumerate(slots)]
  evidence = [dict(serve_score.image_evidence(r['real'], r['control'], r['other']), bench=pool[i]['bench'], index=pool[i]['index'],
                   other_index=pool[j]['index']) for r, (i, j) in zip(by_role, pairs)]
  for ev in evidence:
    ev.update(control=serve_score.finite(ev['control']), other=serve_score.finite(ev['other']))
  bad = [ev for ev in evidence if not ev['consumed']]
  # several images: also swap only the LAST image (recorded, never a gate: one image may barely move 16 greedy tokens)
  last = last_image_probe(llm, greedy, pool, pool_ims, serve_score, serve_run) if not bad and max_images > 1 else []
  vcommon.atomic_write(out / 'image-evidence.json', json.dumps(dict(all_images=evidence, last_image=last), indent=1) + '\n')
  if bad:
    return fail(6, 'image_not_consumed', f"{len(bad)} of {len(evidence)} items: {bad[0]['why']}")
  del pool_ims

  # ---- the scored generations, chunk by chunk
  base = vcommon.sampling_kwargs(protocol)
  params = {}
  new_tokens, gen_s, soft = 0, 0.0, set()
  with open(gen_path, 'a', encoding='utf-8') as f:
    for c0 in range(0, len(todo), max(1, a.chunk)):
      chunk = todo[c0:c0 + max(1, a.chunk)]
      log(f'VRUN_PHASE generate {c0}/{len(todo)}')
      reqs = [request(it['ids'], vtasks.visuals(protocol, it)) for it in chunk]
      sps = [params.setdefault(it['budget'], SamplingParams(**dict(base, max_tokens=it['budget']))) for it in chunk]
      t1 = time.time()
      outs = llm.generate(reqs, sampling_params=sps, use_tqdm=False)
      gen_s += time.time() - t1
      if len(outs) != len(chunk):
        return fail(9, 'inputs', f'{len(outs)} outputs for {len(chunk)} requests')
      lines = []
      for it, o in zip(chunk, outs):
        got_ids = list(o.prompt_token_ids or [])
        if got_ids != it['want']:
          return fail(3, 'prompt_ids', f"{it['bench']} {it['index']}: the engine's {len(got_ids)} prompt ids are not MaxText's expansion ({len(it['want'])})")
        soft.add(got_ids.count(serve_score.IMAGE_ID) // it['n_images'])
        cpl = o.outputs[0]
        toks = list(cpl.token_ids)
        new_tokens += len(toks)
        lines.append(vcommon.json_line(dict(
            bench=it['bench'], index=it['index'], native_id=it['native_id'], question=it['question'],
            text=tok.decode(toks, skip_special_tokens=False), text_plain=plain_text(tok, toks),
            finish_reason=cpl.finish_reason, stop_reason=cpl.stop_reason,
            completion_tokens=len(toks), prompt_tokens=len(got_ids),
            ended_with_eos=serve_score.ended_with_eos(toks, fmt.EOS_ID), budget=it['budget'], n_images=it['n_images'],
            image_sha256=it['image_sha256'], shard=f'{k}/{n}', chip_group=str(a.chip_group), run_id=run['run_id'])))
      f.write(''.join(lines))
      f.flush()
      os.fsync(f.fileno())

  done = read_done(gen_path, k, n)
  want_keys = {(it['bench'], it['index']) for it in items}
  if set(done) != want_keys:
    return fail(9, 'inputs', f'{len(want_keys - set(done))} items without a generation, {len(set(done) - want_keys)} extra')
  import importlib.metadata as md  # pylint: disable=import-outside-toplevel

  def version(pkg):
    try:
      return md.version(pkg)
    except md.PackageNotFoundError:
      return None
  total = sum(r['completion_tokens'] for r in done.values())
  meta = dict(protocol_sha256=psha, run=run, run_json_sha256=vcommon.file_sha256(out / 'run.json'),
              generations_sha256=vcommon.file_sha256(gen_path), xla_cache=os.environ['VLLM_XLA_CACHE_PATH'],
              model_pin_sha256=protocol['files']['snapshot.json']['sha256'], model_verified=True,
              engine_ready_at=ready_at, finished_at=time.time(), benchmarks=names, shard=f'{k}/{n}', chip_group=str(a.chip_group), items=len(items),
              per_benchmark={b: sum(1 for it in items if it['bench'] == b) for b in names}, new=len(todo),
              registry_class=registry, loaded_class=loaded, multimodal=multimodal, architectures=arch, model_view=compat_record,
              load_seconds=load_s,
              generate_seconds=gen_s, new_tokens=new_tokens, completion_tokens=total, soft_tokens_per_image=sorted(soft),
              image_evidence=evidence, last_image_evidence=last, max_images=max_images, limit=a.limit, pick=run['pick'],
              chunk=a.chunk,
              engine={k_: v for k_, v in kwargs.items() if k_ != 'additional_config'} | {'device_indexes': local[:tp]},
              env=env, versions={p: version(p) for p in ('vllm', 'tpu-inference', 'jax', 'jaxlib', 'libtpu', 'transformers', 'math-verify')})
  vcommon.atomic_write(out / 'meta.json', json.dumps(meta, indent=1, default=str) + '\n')
  log(f"VRUN shard={k}/{n} chip_group={a.chip_group} benchmarks={','.join(names)} items={len(items)} new={len(todo)} "
      f"tokens={total} gen_s={gen_s:.0f} tok_s={new_tokens / max(gen_s, 1e-9):.0f} soft_tokens={','.join(map(str, sorted(soft)))} "
      f"loaded={loaded.rsplit('.', 1)[1]}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
