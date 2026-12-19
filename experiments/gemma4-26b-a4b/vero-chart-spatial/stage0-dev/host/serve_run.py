"""Step `serve`: one vLLM engine (the RL runtime: vLLM 0ba2aa35 + tpu-inference 0.0.0.post2) on this worker's four chips,
serving one exported model with images. TPU worker 0, runtime venv; host/serve.sh starts it as its own child with the
split environment (one JAX process on this worker's chips) and VLLM_ENABLE_V1_MULTIPROCESSING=0 (engine in-process).

    python serve_run.py --name base|trained --model-dir DIR --chartqa test.parquet --chartqa-sha256 HEX --prompts DIR
        --out DIR [--n-each 32] [--max-tokens 16384] [--max-model-len 19456] [--max-num-seqs 16] [--hbm 0.85]

  questions   serve_score.select: 32 human + 32 augmented rows of the ChartQA test parquet (sha256 checked);
  images      the row's image as RGB, resized with PIL to 960x672 BICUBIC: MaxText's own preprocessing
              (processor_gemma4.preprocess_mm_data_gemma4). The Hugging Face processor inside vLLM keeps an image that
              already has this size, so the engine sees 2,520 patches = 280 soft tokens and the pixels training saw;
  prompt      data/prompts/shared_format.prompt_ids([{"type": "image"}, {"type": "text", "text": question}]): the SFT
              prompt with one <|image|> token and one <bos>, sent as token ids with the image
              ({'prompt_token_ids': ids, 'multi_modal_data': {'image': image}});
  model       tpu-inference's native JAX Gemma4ForConditionalGeneration (tpu_inference.models.jax.gemma4_mm) must be
              the class its registry gives for the directory's config.json AND the class of the model the engine's
              runner holds, with multimodal input enabled. A runner that cannot be inspected fails too: exit 4. The
              engine loads serve_gemma4_compat.py's view of the directory (DIR/model-view: the config with transformers
              5.15.1's per-layer flag), with Gemma 4's full-attention sizes restored on the text config and checked
              against the config and the K projection weights before the engine is built (exit 4; meta.json model_view);
  check       every request's prompt token ids as the engine reports them must equal MaxText's expansion of those ids
              (<|image|> -> begin + 280 soft tokens + end): exit 3 otherwise;
  image       the engine expands the ids before the model runs, so that check does not show the model USED the image.
              For the first three questions a greedy 16-token decode with top-20 log-probabilities is made with the
              real image, with it again (control), and with another question's different image under the same prompt
              ids, in a slot order that changes from question to question (serve_score.evidence_slots); every one of
              these requests must come back with MaxText's expansion as its prompt ids (exit 3). The other image must
              move the output distribution by at least 0.01 in log-probability and at least 4 times what the repeat
              moved it, over tokens both top-20 lists hold; lists with no token in common prove nothing and fail
              (serve_score.image_evidence; kept in image-evidence.json): exit 6;
  sampling    temperature 0.6, top-p 0.95, up to 16,384 new tokens, stop on <eos> only (generation_config='vllm'),
              special tokens kept in the text; the engine's seed is 1 (JAX has no per-request seed). A generation
              counts as ended on <eos> only when its last token is <eos> (serve_score.ended_with_eos);
  probe       one image prompt (the first selected question) decoded greedily for 64 tokens with the top-20
              log-probabilities per position, written to probe.json for a later comparison with MaxText teacher-forced
              on the same ids and image. That comparison is not made here. Missing log-probabilities, a position whose
              list lacks the chosen token or holds a NaN, a chosen token without a finite one: exit 5 (also for the
              image-evidence decodes); the probe's returned prompt ids must be MaxText's expansion: exit 3.
Writes DIR/generations.jsonl, DIR/meta.json, DIR/probe.json, DIR/image-evidence.json. Prints SERVE_PHASE lines and one
SERVE line, or SERVE_FAIL <reason> <detail>.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

WIDTH, HEIGHT = 960, 672
NATIVE = 'tpu_inference.models.jax.gemma4_mm.Gemma4ForConditionalGeneration'
EVIDENCE_QUESTIONS, EVIDENCE_TOKENS = 3, 16


def log(msg):
  print(msg, flush=True)


def resized(raw):
  from PIL import Image  # pylint: disable=import-outside-toplevel
  with Image.open(io.BytesIO(raw)) as im:
    return im.convert('RGB').resize((WIDTH, HEIGHT), resample=Image.Resampling.BICUBIC)   # PIL takes (width, height)


def registry_class(model_dir):
  """The class tpu-inference's own registry picks for this directory's config.json (no engine needed)."""
  from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
  from tpu_inference.models.common import model_loader  # pylint: disable=import-outside-toplevel
  arch = json.loads((Path(model_dir) / 'config.json').read_text()).get('architectures') or []
  cls = model_loader._get_model_architecture(SimpleNamespace(architectures=arch))  # pylint: disable=protected-access
  return f'{cls.__module__}.{cls.__name__}', arch


def loaded_class(llm):
  """(class of the model the engine's runner holds, whether it takes multimodal input, why not) -- (None, None, why)
  when the runner cannot be reached through this vLLM's objects, which the caller treats as a failure."""
  try:
    worker = llm.llm_engine.model_executor.driver_worker
    runner = getattr(worker, 'model_runner', None) or worker.worker.model_runner
    model = runner.model
    return f'{type(model).__module__}.{type(model).__name__}', bool(runner.is_multimodal_model), ''
  except Exception as e:  # pylint: disable=broad-except
    return None, None, f'{type(e).__name__}: {str(e)[:160]}'


def decoded(output):
  """{'token_ids', 'top'} of one greedy output with log-probabilities; None when the engine returned none for some
  position, a position's list does not hold the token that was chosen there (vLLM always adds it), the chosen token's
  log-probability is not a finite number, or any listed log-probability is NaN."""
  logprobs = output.logprobs
  if not output.token_ids or not logprobs or len(logprobs) != len(output.token_ids) or not all(logprobs):
    return None
  if any(int(t) not in {int(k) for k in pos} for t, pos in zip(output.token_ids, logprobs)):
    return None
  if any(not math.isfinite(float(pos[t].logprob)) for t, pos in zip(output.token_ids, logprobs)):
    return None
  if any(math.isnan(float(v.logprob)) for pos in logprobs for v in pos.values()):
    return None
  top = [sorted(((int(t), float(v.logprob)) for t, v in pos.items()), key=lambda kv: -kv[1]) for pos in logprobs]
  return dict(token_ids=[int(t) for t in output.token_ids], top=top)


def main(argv=None):   # pylint: disable=too-many-locals,too-many-statements,too-many-return-statements,too-many-branches
  ap = argparse.ArgumentParser()
  for name in ('name', 'model-dir', 'chartqa', 'chartqa-sha256', 'prompts', 'out'):
    ap.add_argument(f'--{name}', required=True)
  ap.add_argument('--n-each', type=int, default=32)
  ap.add_argument('--max-tokens', type=int, default=16384)
  ap.add_argument('--max-model-len', type=int, default=19456)
  ap.add_argument('--max-num-seqs', type=int, default=16)
  ap.add_argument('--hbm', type=float, default=0.85)
  ap.add_argument('--probe-tokens', type=int, default=64)
  a = ap.parse_args(argv)
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  sys.path.insert(0, a.prompts)
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  import serve_score  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel

  log('SERVE_PHASE questions')
  digest = hashlib.sha256(Path(a.chartqa).read_bytes()).hexdigest()
  assert digest == a.chartqa_sha256, f'ChartQA parquet sha256 {digest} is not the pinned {a.chartqa_sha256}'
  table = pq.read_table(a.chartqa, columns=['type', 'question', 'answer'])
  picked = serve_score.select(table.column('type').to_pylist(), a.n_each)
  rows = table.take(picked).to_pylist()
  images = [resized(r['image']['bytes']) for r in pq.read_table(a.chartqa, columns=['image']).take(picked).to_pylist()]
  tok = Tokenizer.from_file(str(Path(a.model_dir) / 'tokenizer.json'))
  ids = [fmt.prompt_ids([{'type': 'image'}, {'type': 'text', 'text': r['question']}], tok) for r in rows]
  assert all(x.count(serve_score.IMAGE_ID) == 1 for x in ids), 'a prompt without exactly one <|image|> token'
  want = [serve_score.expand(x) for x in ids]

  registry, arch = registry_class(a.model_dir)
  log(f'SERVE_PHASE model architectures={arch} registry={registry}')
  if registry != NATIVE:
    log(f'SERVE_FAIL model_class the registry gives {registry} for {arch}, not {NATIVE}')
    return 4
  # transformers 5.15.1: the engine loads a view of the model dir with the per-layer flag in its config, and the
  # full-attention sizes are put back on the text config before the engine is built (serve_gemma4_compat.py)
  import serve_gemma4_compat as compat  # pylint: disable=import-outside-toplevel
  try:
    view, compat_record = compat.prepare(a.model_dir, out, Path(__file__).resolve().parent.parent / 'snapshot.json')
  except (RuntimeError, ValueError, OSError) as e:
    log(f'SERVE_FAIL model_class the Gemma 4 config fix does not hold for {a.model_dir}: {type(e).__name__}: {str(e)[:300]}')
    return 4
  view_dir = str(view)
  log(f"SERVE_PHASE model_view view_config={compat_record['view_config_sha256'][:12]} text={json.dumps(compat_record['text'], sort_keys=True)} "
      f"k_proj_rows={json.dumps(compat_record['k_proj_rows'], sort_keys=True)}")

  import jax  # pylint: disable=import-outside-toplevel
  from vllm import LLM, SamplingParams  # pylint: disable=import-outside-toplevel
  local = [d.id for d in jax.local_devices()]
  assert len(local) >= 4, f'this worker shows {len(local)} chips to JAX, the engine needs 4'
  t0 = time.time()
  llm = LLM(model=view_dir, tensor_parallel_size=4, gpu_memory_utilization=a.hbm, trust_remote_code=False,
            disable_log_stats=True, max_model_len=a.max_model_len, max_num_batched_tokens=4096, max_num_seqs=a.max_num_seqs,
            seed=1, enable_prefix_caching=False, generation_config='vllm', limit_mm_per_prompt={'image': 1, 'video': 0},
            disable_chunked_mm_input=True,
            additional_config={'sharding': {'sharding_strategy': {'expert_parallelism': 1, 'device_indexes': local[:4],
                                                                  'enable_dp_attention': False}}})
  load_s = time.time() - t0
  loaded, multimodal, why = loaded_class(llm)
  log(f'SERVE_PHASE engine_ready load_s={load_s:.0f} loaded={loaded} multimodal={multimodal}')
  if loaded is None:   # fail closed: an engine whose model cannot be inspected is not known to be the native one
    log(f"SERVE_FAIL model_class the engine's loaded model cannot be inspected ({why}), so it is not known to be {NATIVE}")
    return 4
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
  greedy = lambda n: SamplingParams(n=1, temperature=0.0, max_tokens=n, logprobs=20, stop_token_ids=[fmt.EOS_ID],  # noqa: E731
                                    skip_special_tokens=False)

  # ---- did the model use the image? real image, real image again, another question's image, same prompt ids
  log('SERVE_PHASE image_evidence')
  pixels = [hashlib.sha256(im.tobytes()).hexdigest() for im in images]
  k = min(EVIDENCE_QUESTIONS, len(rows))
  others = [serve_score.other_index(pixels, i) for i in range(k)]   # several questions share one chart: a DIFFERENT image
  if k < 1 or None in others:
    log('SERVE_FAIL image_not_consumed the selected questions hold no second, different image to compare with')
    return 6
  # each trio's slots hold real, real again and the other image in an order that changes from trio to trio, so a
  # request-routing error cannot always land on the same role
  slots = [serve_score.evidence_slots(i) for i in range(k)]
  pick = {'real': lambda i: images[i], 'control': lambda i: images[i], 'other': lambda i: images[others[i]]}
  trio = [request(ids[i], pick[role](i)) for i in range(k) for role in slots[i]]
  outs = llm.generate(trio, sampling_params=greedy(EVIDENCE_TOKENS), use_tqdm=False)
  wrong = [j for j, o in enumerate(outs) if list(o.prompt_token_ids or []) != want[j // 3]]
  if len(outs) != len(trio) or wrong:
    log(f"SERVE_FAIL prompt_ids {len(wrong)} of {len(trio)} image-evidence requests came back with other prompt ids than MaxText's "
        f'expansion (e.g. request {wrong[:1]})')
    return 3
  got = [decoded(o.outputs[0]) for o in outs]
  if any(g is None for g in got):
    log('SERVE_FAIL probe_logprobs the engine returned no log-probabilities, or a list without the chosen token, for a greedy decode')
    return 5
  by_role = [{role: got[3 * i + s] for s, role in enumerate(slots[i])} for i in range(k)]
  gaps = [serve_score.image_evidence(r['real'], r['control'], r['other']) for r in by_role]
  evidence = [dict(e, control=serve_score.finite(e['control']), other=serve_score.finite(e['other']), index=picked[i],
                   other_index=picked[others[i]], image_sha256=pixels[i], other_image_sha256=pixels[others[i]], slots=list(slots[i]),
                   tokens={role: g['token_ids'] for role, g in by_role[i].items()}) for i, e in enumerate(gaps)]
  (out / 'image-evidence.json').write_text(json.dumps(evidence, indent=1) + '\n')
  bad = [e for e in evidence if not e['consumed']]
  if bad:
    log(f"SERVE_FAIL image_not_consumed {len(bad)} of {len(evidence)} questions, e.g. row {bad[0]['index']}: {bad[0]['why']}")
    return 6

  params = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=a.max_tokens, stop_token_ids=[fmt.EOS_ID],
                          skip_special_tokens=False)
  log(f'SERVE_PHASE generate n={len(rows)}')
  t1 = time.time()
  outs = llm.generate([request(x, im) for x, im in zip(ids, images)], sampling_params=params, use_tqdm=False)
  gen_s = time.time() - t1
  assert len(outs) == len(rows), (len(outs), len(rows))
  lines, total, differ = [], 0, []
  for i, r, x, w, o in zip(picked, rows, ids, want, outs):
    got_prompt = list(o.prompt_token_ids or [])
    if got_prompt != w:
      differ.append(dict(index=i, engine=len(got_prompt), maxtext=len(w),
                         first=next((j for j, (p, q) in enumerate(zip(got_prompt, w)) if p != q), min(len(got_prompt), len(w)))))
    assert len(o.outputs) == 1
    c = o.outputs[0]
    toks = list(c.token_ids)
    total += len(toks)
    # Ended on the end token only when its LAST TOKEN is <eos> (vLLM keeps the stop token in token_ids). finish_reason
    # and stop_reason are recorded, never trusted for this: nothing is appended, and a stop for any other reason gets
    # no format credit.
    ended = serve_score.ended_with_eos(toks, fmt.EOS_ID)
    text = tok.decode(toks, skip_special_tokens=False)
    lines.append(json.dumps(dict(index=i, type=r['type'], question=r['question'], answer=r['answer'], text=text,
                                 finish_reason=c.finish_reason, stop_reason=c.stop_reason, completion_tokens=len(toks),
                                 prompt_tokens=len(got_prompt), ended_with_eos=ended), ensure_ascii=False))
  if differ:
    (out / 'prompt-ids-differ.json').write_text(json.dumps(differ, indent=1) + '\n')
    log(f"SERVE_FAIL prompt_ids {len(differ)} of {len(rows)} prompts: the engine's token ids are not MaxText's expansion "
        f"(e.g. row {differ[0]['index']}: {differ[0]['engine']} tokens against {differ[0]['maxtext']}, first difference at {differ[0]['first']})")
    return 3
  (out / 'generations.jsonl').write_text('\n'.join(lines) + '\n')

  # ---- the greedy log-probability probe on one image prompt
  log('SERVE_PHASE probe')
  probe_out = llm.generate([request(ids[0], images[0])], sampling_params=greedy(a.probe_tokens), use_tqdm=False)[0]
  if list(probe_out.prompt_token_ids or []) != want[0]:
    log(f"SERVE_FAIL prompt_ids the probe came back with other prompt ids than MaxText's expansion of row {picked[0]}")
    return 3
  p = probe_out.outputs[0]
  probe = decoded(p)
  if probe is None:
    log('SERVE_FAIL probe_logprobs the probe has no valid log-probability list (with a finite one for the chosen token) for every generated token')
    return 5
  chosen = [dict(pos).get(t) for t, pos in zip(probe['token_ids'], probe['top'])]
  (out / 'probe.json').write_text(json.dumps(dict(
      model=a.name, row_index=picked[0], question=rows[0]['question'], image_size=[WIDTH, HEIGHT],
      image_rgb_sha256=hashlib.sha256(images[0].tobytes()).hexdigest(), prompt_ids=ids[0], prompt_tokens_expanded=len(want[0]),
      token_ids=probe['token_ids'], chosen_logprob=chosen, top20=probe['top'], finish_reason=p.finish_reason,
      note='greedy (temperature 0), top-20 log-probabilities per generated position; to compare, teacher-force MaxText on '
           'expand(prompt_ids) + token_ids with the same 960x672 image'), ensure_ascii=False) + '\n')
  (out / 'meta.json').write_text(json.dumps(dict(
      model=a.name, model_dir=a.model_dir, registry_class=registry, loaded_class=loaded, multimodal=multimodal,
      architectures=arch, model_view=compat_record, questions=len(rows), indexes=picked, load_seconds=load_s, generate_seconds=gen_s,
      completion_tokens=total, prompt_ids_match=len(rows), probe_tokens=len(probe['token_ids']),
      image_evidence=evidence, image_gap_min=serve_score.finite(min(g['other'] for g in gaps)),
      image_control_max=serve_score.finite(max(g['control'] for g in gaps)),
      engine=dict(tensor_parallel_size=4, max_model_len=a.max_model_len, max_num_batched_tokens=4096,
                  max_num_seqs=a.max_num_seqs, hbm_utilization=a.hbm, seed=1, prefix_caching=False,
                  limit_mm_per_prompt={'image': 1, 'video': 0}, disable_chunked_mm_input=True, device_indexes=local[:4]),
      sampling=dict(temperature=0.6, top_p=0.95, max_tokens=a.max_tokens, stop_token_ids=[fmt.EOS_ID])), indent=1, default=str) + '\n')
  log(f'SERVE name={a.name} questions={len(rows)} load_s={load_s:.0f} generate_s={gen_s:.0f} tokens={total} '
      f"tok_s={total / max(gen_s, 1e-9):.0f} loaded={loaded.rsplit('.', 1)[1]} image_questions={len(evidence)} probe_tokens={len(probe['token_ids'])}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
