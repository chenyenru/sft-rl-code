"""Step `cserve`: one vLLM engine (the RL runtime: vLLM 0ba2aa35 + tpu-inference 0.0.0.post2, as stage 0's serve step)
on THIS worker's four chips, serving the exported checkpoint with images on this worker's share of the chart eval:
its ChartQA test questions first, then its dev questions once the dev images are on disk. Staged as chart/ceval_run.py;
chart/cserve.sh starts it as its own child with the split environment (one JAX process on this worker's chips) and
VLLM_ENABLE_V1_MULTIPROCESSING=0.

    python ceval_run.py --tasks TASKS.jsonl --chartqa test.parquet --chartqa-sha256 HEX --dev-images DEV.parquet
        --dev-ready FILE --dev-failed FILE --model-dir DIR --prompts DIR --out DIR [--dev-wait-s 10800]
        [--max-tokens 16384] [--max-model-len 19456] [--max-num-seqs 16] [--hbm 0.70]

Everything that makes stage 0's serve step trustworthy is kept (host/serve_run.py; the same functions of
host/serve_score.py): the engine loads host/serve_gemma4_compat.py's view of the model dir (DIR/model-view under --out:
the config with transformers 5.15.1's per-layer flag) with Gemma 4's full-attention sizes restored and checked against
the config and the K projection weights (exit 4 otherwise; meta.json model_view); the native JAX Gemma4ForConditionalGeneration must be the class tpu-inference's registry gives
and the class the engine's runner holds (exit 4); images resized to 960x672 BICUBIC before the engine (280 image tokens,
MaxText's pixels); the shared prompt with one image part sent as token ids; EVERY request's prompt ids as the engine
reports them must be MaxText's expansion (exit 3); the image-evidence check on three of this worker's ChartQA
questions (another image must move the greedy output distribution: exit 6; log-probabilities missing: exit 5);
temperature 0.6, top-p 0.95, up to 16,384 new tokens, stop on <eos> only, special tokens kept, seed 1; a generation
ended on the end token only when its last token is <eos>. No log-probability probe (stage 0 keeps one).
Dev images: chart/cserve.sh fetches them in the background and touches --dev-ready (or writes the reason to
--dev-failed); this waits for one of the two after its ChartQA questions, at most --dev-wait-s (exit 7).
Writes DIR/generations.jsonl (one line per question: kind, id (dev) or index/type (ChartQA), question, answer
(ChartQA), text, finish_reason, stop_reason, completion_tokens, prompt_tokens, ended_with_eos) and DIR/meta.json. Prints
SERVE_PHASE lines and one SERVE line, or SERVE_FAIL <reason> <detail>.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

WIDTH, HEIGHT = 960, 672
NATIVE = 'tpu_inference.models.jax.gemma4_mm.Gemma4ForConditionalGeneration'
EVIDENCE_QUESTIONS, EVIDENCE_TOKENS = 3, 16
HERE = Path(__file__).resolve().parent


def log(msg):
  print(msg, flush=True)


def resized(raw):
  from PIL import Image  # pylint: disable=import-outside-toplevel
  with Image.open(io.BytesIO(raw)) as im:
    return im.convert('RGB').resize((WIDTH, HEIGHT), resample=Image.Resampling.BICUBIC)   # PIL takes (width, height)


def wait_for(ready, failed, limit_s, sleep=time.sleep, now=time.time):
  """'ready', or the reason from `failed`, or 'timeout' after limit_s seconds."""
  t0 = now()
  while True:
    if Path(ready).exists():
      return 'ready'
    if Path(failed).exists():
      return Path(failed).read_text().strip()[:300] or 'failed'
    if now() - t0 >= limit_s:
      return 'timeout'
    sleep(10)


def output_row(task, prompt, ids_sent, want, o, tok, eos_id, ended_with_eos):
  """One generations.jsonl line, or raises ValueError when the engine's prompt ids are not MaxText's expansion."""
  got = list(o.prompt_token_ids or [])
  if got != want:
    raise ValueError(f"{task.get('id', task.get('index'))}: {len(got)} prompt tokens against MaxText's {len(want)}")
  c = o.outputs[0]
  toks = list(c.token_ids)
  row = dict(task, question=prompt['question'], text=tok.decode(toks, skip_special_tokens=False), finish_reason=c.finish_reason,
             stop_reason=c.stop_reason, completion_tokens=len(toks), prompt_tokens=len(got), ended_with_eos=ended_with_eos(toks, eos_id))
  if 'answer' in prompt:
    row.update(answer=prompt['answer'], type=prompt['type'])
  return row


def main(argv=None):   # pylint: disable=too-many-locals,too-many-statements,too-many-return-statements,too-many-branches
  ap = argparse.ArgumentParser()
  for name in ('tasks', 'chartqa', 'chartqa-sha256', 'dev-images', 'dev-ready', 'dev-failed', 'model-dir', 'prompts', 'out'):
    ap.add_argument(f'--{name}', required=True)
  ap.add_argument('--dev-wait-s', type=int, default=10800)
  ap.add_argument('--max-tokens', type=int, default=16384)
  ap.add_argument('--max-model-len', type=int, default=19456)
  ap.add_argument('--max-num-seqs', type=int, default=16)
  ap.add_argument('--hbm', type=float, default=0.70)
  ap.add_argument('--tp', type=int, default=4, choices=[4, 8],
                  help='tensor parallel size: 4 (cserve.sh, the checkpoint auto-eval) or 8 (base visual eval chip group all)')
  a = ap.parse_args(argv)
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  for p in (a.prompts, str(HERE.parent / 'host')):
    sys.path.insert(0, p)
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  import serve_score  # pylint: disable=import-outside-toplevel,import-error
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel

  log('SERVE_PHASE questions')
  mine = [json.loads(l) for l in Path(a.tasks).read_text(encoding='utf-8').split('\n') if l.strip()]   # not splitlines
  cq_tasks = [t for t in mine if t['kind'] == 'chartqa']
  dev_tasks = [t for t in mine if t['kind'] == 'dev']
  digest = hashlib.sha256(Path(a.chartqa).read_bytes()).hexdigest()
  assert digest == a.chartqa_sha256, f'ChartQA parquet sha256 {digest} is not the pinned {a.chartqa_sha256}'
  idx = [t['index'] for t in cq_tasks]
  table = pq.read_table(a.chartqa, columns=['type', 'question', 'answer'])
  cq = table.take(idx).to_pylist() if idx else []
  cq_images = [resized(r['image']['bytes']) for r in pq.read_table(a.chartqa, columns=['image']).take(idx).to_pylist()] if idx else []
  tok = Tokenizer.from_file(str(Path(a.model_dir) / 'tokenizer.json'))
  ids_of = lambda q: fmt.prompt_ids([{'type': 'image'}, {'type': 'text', 'text': q}], tok)  # noqa: E731
  cq_ids = [ids_of(r['question']) for r in cq]
  assert all(x.count(serve_score.IMAGE_ID) == 1 for x in cq_ids), 'a prompt without exactly one <|image|> token'

  arch = json.loads((Path(a.model_dir) / 'config.json').read_text()).get('architectures') or []
  from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
  from tpu_inference.models.common import model_loader  # pylint: disable=import-outside-toplevel
  cls = model_loader._get_model_architecture(SimpleNamespace(architectures=arch))  # pylint: disable=protected-access
  registry = f'{cls.__module__}.{cls.__name__}'
  log(f'SERVE_PHASE model architectures={arch} registry={registry}')
  if registry != NATIVE:
    log(f'SERVE_FAIL model_class the registry gives {registry} for {arch}, not {NATIVE}')
    return 4
  # transformers 5.15.1: the engine loads a view of the model dir with the per-layer flag in its config, and the
  # full-attention sizes are put back on the text config before the engine is built (host/serve_gemma4_compat.py)
  import serve_gemma4_compat as compat  # pylint: disable=import-outside-toplevel,import-error
  try:
    view, compat_record = compat.prepare(a.model_dir, out, HERE.parent / 'snapshot.json')
  except (RuntimeError, ValueError, OSError) as e:
    log(f'SERVE_FAIL model_class the Gemma 4 config fix does not hold for {a.model_dir}: {type(e).__name__}: {str(e)[:300]}')
    return 4
  view_dir = str(view)
  log(f"SERVE_PHASE model_view view_config={compat_record['view_config_sha256'][:12]} text={json.dumps(compat_record['text'], sort_keys=True)} "
      f"k_proj_rows={json.dumps(compat_record['k_proj_rows'], sort_keys=True)}")

  import jax  # pylint: disable=import-outside-toplevel
  from vllm import LLM, SamplingParams  # pylint: disable=import-outside-toplevel
  local = [d.id for d in jax.local_devices()]
  assert len(local) >= a.tp, f'this worker shows {len(local)} chips to JAX, the engine needs {a.tp}'
  t0 = time.time()
  llm = LLM(model=view_dir, tensor_parallel_size=a.tp, gpu_memory_utilization=a.hbm, trust_remote_code=False,
            disable_log_stats=True, max_model_len=a.max_model_len, max_num_batched_tokens=4096, max_num_seqs=a.max_num_seqs,
            seed=1, enable_prefix_caching=False, generation_config='vllm', limit_mm_per_prompt={'image': 1, 'video': 0},
            disable_chunked_mm_input=True,
            additional_config={'sharding': {'sharding_strategy': {'expert_parallelism': 1, 'device_indexes': local[:a.tp],
                                                                  'enable_dp_attention': False}}})
  load_s = time.time() - t0
  try:
    worker = llm.llm_engine.model_executor.driver_worker
    runner = getattr(worker, 'model_runner', None) or worker.worker.model_runner
    loaded, multimodal = f'{type(runner.model).__module__}.{type(runner.model).__name__}', bool(runner.is_multimodal_model)
  except Exception as e:  # pylint: disable=broad-except
    log(f"SERVE_FAIL model_class the engine's loaded model cannot be inspected ({type(e).__name__}: {str(e)[:160]})")
    return 4
  log(f'SERVE_PHASE engine_ready load_s={load_s:.0f} loaded={loaded} multimodal={multimodal}')
  if loaded != NATIVE or not multimodal:
    log(f'SERVE_FAIL model_class the engine loaded {loaded} (multimodal {multimodal}), not {NATIVE}')
    return 4
  try:
    compat_record['engine_text'] = compat.engine_check(llm)
  except RuntimeError as e:
    log(f'SERVE_FAIL model_class {e}')
    return 4
  log(f"SERVE_PHASE engine_text {json.dumps(compat_record['engine_text'], sort_keys=True)}")
  request = lambda x, im: {'prompt_token_ids': x, 'multi_modal_data': {'image': im}}  # noqa: E731
  greedy = SamplingParams(n=1, temperature=0.0, max_tokens=EVIDENCE_TOKENS, logprobs=20, stop_token_ids=[fmt.EOS_ID],
                          skip_special_tokens=False)
  params = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=a.max_tokens, stop_token_ids=[fmt.EOS_ID],
                          skip_special_tokens=False)

  # ---- did the model use the image? (stage 0's check, on this worker's ChartQA questions)
  log('SERVE_PHASE image_evidence')
  pixels = [hashlib.sha256(im.tobytes()).hexdigest() for im in cq_images]
  k = min(EVIDENCE_QUESTIONS, len(cq))
  others = [serve_score.other_index(pixels, i) for i in range(k)]
  if k < 1 or None in others:
    log('SERVE_FAIL image_not_consumed this worker\'s questions hold no second, different image to compare with')
    return 6
  slots = [serve_score.evidence_slots(i) for i in range(k)]
  pick = {'real': lambda i: cq_images[i], 'control': lambda i: cq_images[i], 'other': lambda i: cq_images[others[i]]}
  trio = [request(cq_ids[i], pick[role](i)) for i in range(k) for role in slots[i]]
  outs = llm.generate(trio, sampling_params=greedy, use_tqdm=False)
  if len(outs) != len(trio) or any(list(o.prompt_token_ids or []) != serve_score.expand(cq_ids[j // 3]) for j, o in enumerate(outs)):
    log("SERVE_FAIL prompt_ids an image-evidence request came back with other prompt ids than MaxText's expansion")
    return 3
  sys.path.insert(0, str(HERE.parent / 'host'))
  import serve_run  # pylint: disable=import-outside-toplevel,import-error   # its `decoded`: the same log-probability rules
  got = [serve_run.decoded(o.outputs[0]) for o in outs]
  if any(g is None for g in got):
    log('SERVE_FAIL probe_logprobs the engine returned no log-probabilities, or a list without the chosen token, for a greedy decode')
    return 5
  by_role = [{role: got[3 * i + s] for s, role in enumerate(slots[i])} for i in range(k)]
  evidence = [serve_score.image_evidence(r['real'], r['control'], r['other']) for r in by_role]
  (out / 'image-evidence.json').write_text(json.dumps([dict(e, control=serve_score.finite(e['control']), other=serve_score.finite(e['other']),
                                                            index=idx[i], other_index=idx[others[i]]) for i, e in enumerate(evidence)],
                                                      indent=1) + '\n')
  bad = [e for e in evidence if not e['consumed']]
  if bad:
    log(f"SERVE_FAIL image_not_consumed {len(bad)} of {len(evidence)} questions: {bad[0]['why']}")
    return 6

  rows, timings = [], {}
  try:
    log(f'SERVE_PHASE generate kind=chartqa n={len(cq)}')
    t1 = time.time()
    outs = llm.generate([request(x, im) for x, im in zip(cq_ids, cq_images)], sampling_params=params, use_tqdm=False) if cq else []
    timings['chartqa'] = time.time() - t1
    assert len(outs) == len(cq), (len(outs), len(cq))
    for t, r, x, o in zip(cq_tasks, cq, cq_ids, outs):
      rows.append(output_row(t, r, x, serve_score.expand(x), o, tok, fmt.EOS_ID, serve_score.ended_with_eos))
    if dev_tasks:
      log(f'SERVE_PHASE wait_for_dev_images limit_s={a.dev_wait_s}')
      state = wait_for(a.dev_ready, a.dev_failed, a.dev_wait_s)
      if state != 'ready':
        log(f'SERVE_FAIL dev_images_missing {state}')
        return 7
      dev = {r['id']: r for r in pq.read_table(a.dev_images).to_pylist()}
      missing = [t['id'] for t in dev_tasks if t['id'] not in dev]
      if missing:
        log(f'SERVE_FAIL dev_images_missing {len(missing)} of this worker\'s dev ids are not in the dev images, e.g. {missing[:2]}')
        return 7
      dev_rows = [dev[t['id']] for t in dev_tasks]
      dev_ids = [ids_of(r['question']) for r in dev_rows]
      assert all(x.count(serve_score.IMAGE_ID) == 1 for x in dev_ids), 'a dev prompt without exactly one <|image|> token'
      log(f'SERVE_PHASE generate kind=dev n={len(dev_rows)}')
      t2 = time.time()
      outs = llm.generate([request(x, resized(r['image']['bytes'])) for x, r in zip(dev_ids, dev_rows)], sampling_params=params,
                          use_tqdm=False)
      timings['dev'] = time.time() - t2
      assert len(outs) == len(dev_rows), (len(outs), len(dev_rows))
      for t, r, x, o in zip(dev_tasks, dev_rows, dev_ids, outs):
        rows.append(output_row(t, r, x, serve_score.expand(x), o, tok, fmt.EOS_ID, serve_score.ended_with_eos))
  except ValueError as e:
    log(f"SERVE_FAIL prompt_ids the engine's prompt token ids are not MaxText's expansion ({e})")
    return 3
  (out / 'generations.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
  total = sum(r['completion_tokens'] for r in rows)
  gen_s = sum(timings.values())
  (out / 'meta.json').write_text(json.dumps(dict(
      registry_class=registry, loaded_class=loaded, multimodal=multimodal, architectures=arch, model_view=compat_record,
      chartqa=len(cq), dev=len(dev_tasks),
      load_seconds=load_s, generate_seconds=gen_s, timings=timings, completion_tokens=total, image_evidence=evidence,
      engine=dict(tensor_parallel_size=a.tp, max_model_len=a.max_model_len, max_num_batched_tokens=4096, max_num_seqs=a.max_num_seqs,
                  hbm_utilization=a.hbm, seed=1, prefix_caching=False, limit_mm_per_prompt={'image': 1, 'video': 0},
                  disable_chunked_mm_input=True, device_indexes=local[:a.tp]),
      sampling=dict(temperature=0.6, top_p=0.95, max_tokens=a.max_tokens, stop_token_ids=[fmt.EOS_ID])), indent=1, default=str) + '\n')
  log(f"SERVE chartqa={len(cq)} dev={len(dev_tasks)} load_s={load_s:.0f} generate_s={gen_s:.0f} tokens={total} "
      f"tok_s={total / max(gen_s, 1e-9):.0f} loaded={loaded.rsplit('.', 1)[1]}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
