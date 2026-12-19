"""Serving check (DESIGN.md, Platform item 1): can vLLM on this TPU host serve Qwen/Qwen3.5-0.8B from its HF snapshot,
text and images, in both chat modes? ~2 chip-hours on one v6e-8; run before stage 0.

    serving_check.py --model-dir SNAPSHOT --data DIR [--tp 1]

Checks, each recorded, then one line `SERVING {...}`:
  files      the snapshot's tokenizer/template/config files match protocol model.files_sha256
  template   prompts.render equals the tokenizer's apply_chat_template for a text and an image prompt, both modes
  load       LLM(...) loads; the model class vLLM picked is printed (a TPU-native class or a fallback)
  text       "What is 17 + 25? ..." in non-thinking mode: the boxed answer is 42 (greedy, 256 tokens)
  thinking   the same prompt in thinking mode, sampled serving.thinking_samples times at the card's thinking/text
             sampling, up to serving.thinking_max_tokens: passes if any sample closes </think> with a boxed 42
  image      serving.chartqa_items real ChartQA test rows (past the 500 stage-0 benchmark rows of the same order),
             non-thinking/VL sampling, the eval's ChartQA scorer: passes at >= serving.chartqa_min_correct correct
             (user 2026-12-18 'No, use ChartQA'; the synthetic '7342' image is gone)
  params     the full sampling (top_k, min_p, presence and repetition penalties) is accepted
  presence   presence_penalty takes effect on the TPU (stage0/tpu_presence.py): "write apple 60 times", greedy,
             non-thinking: at least 20 'apple' without a penalty, at most half that with presence 2.0
  The engine is gen.make_engine: the protocol's one configuration, the same as every generation process.
  long       the production request shape of PaperScorer-Vision: 20 page-sized images (~1,000 tokens each) in one
             prompt, n=4 at the thinking mode's sampling up to 4,096 new tokens, in an engine with max_model_len
             28,672 (24,576 + 4,096) and max_num_seqs 64 (gen.py's default)
  katex      olmOCR's equation renderer (Playwright + Chromium) renders one equation
Exit status 0 only if every check passes; 3 when the ChartQA check could not run (download, pin, scorer: an input
problem, which run_stage0.sh does not count as a failed serving attempt); 1 otherwise.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import prompts  # noqa: E402
import score  # noqa: E402


def number_image(text='7342', size=(448, 224)):
  from PIL import Image, ImageDraw, ImageFont  # pylint: disable=import-outside-toplevel
  im = Image.new('RGB', size, 'white')
  d = ImageDraw.Draw(im)
  try:
    font = ImageFont.load_default(size=96)
  except TypeError:
    font = ImageFont.load_default()
  d.text((40, 50), text, fill='black', font=font)
  return im


class InfraError(RuntimeError):
  """A failure of the check's own inputs (download, pinned hash, scorer), not of the model or the runtime."""


def chartqa_check(llm, protocol, data_dir, s, eos):
  """(correct, items, first answer): the ChartQA rows chartqa_offset .. +chartqa_items of the seeded ChartQA order
  (items.chartqa_bench's order, past the 500 stage-0 benchmark rows), asked once each in non-thinking mode at sampling s,
  scored by score.score_sample (Vero's ChartQA rule). The parquet is the protocol's pin, downloaded with token=False and
  sha256-checked."""
  import huggingface_hub  # pylint: disable=import-outside-toplevel
  import images  # pylint: disable=import-outside-toplevel
  import items as items_mod  # pylint: disable=import-outside-toplevel
  ext, sv = protocol['external']['chartqa'], protocol['serving']
  dest = Path(data_dir) / 'chartqa'
  try:
    p = huggingface_hub.hf_hub_download(ext['repo'], ext['file'], revision=ext['revision'], repo_type='dataset',
                                        token=False, local_dir=dest)
    rows = items_mod.chartqa_bench(protocol, p, k=sv['chartqa_offset'] + sv['chartqa_items'])[sv['chartqa_offset']:]
    if len(rows) != sv['chartqa_items']:
      raise ValueError(f'{len(rows)} ChartQA check rows')
    resolver = images.Resolver(data_dir, protocol)
    ims = [[resolver(r) for r in prompts.image_refs(it)] for it in rows]
  except Exception as e:  # pylint: disable=broad-except
    raise InfraError(f'ChartQA inputs: {e!r}'[:300]) from e
  import gen  # pylint: disable=import-outside-toplevel
  reqs = [{'prompt': prompts.render(it, False), 'multi_modal_data': {'image': im}} for it, im in zip(rows, ims)]
  outs = llm.generate(reqs, gen.sampling(s, 1, 1024, eos), use_tqdm=False)
  if len(outs) != len(rows):
    raise RuntimeError(f'{len(outs)} ChartQA results for {len(rows)} requests')
  if any(len(o.outputs) != 1 for o in outs):   # a missing completion is the runtime's failure, not the scorer's
    raise RuntimeError('a ChartQA request returned no completion')
  samples = [dict(text=o.outputs[0].text, finish_reason=o.outputs[0].finish_reason) for o in outs]
  correct = 0
  try:
    for it, smp in zip(rows, samples):
      correct += score.score_sample(it, smp, False)['score'] >= 1.0
  except Exception as e:  # pylint: disable=broad-except
    raise InfraError(f'ChartQA scorer: {e!r}'[:300]) from e
  return correct, len(rows), outs[0].outputs[0].text


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--model-dir', required=True)
  ap.add_argument('--tp', type=int, default=1)
  ap.add_argument('--data', required=True, help='a folder for the pinned ChartQA test parquet (downloaded here)')
  a = ap.parse_args(argv)
  protocol = common.load_protocol()
  res, t0 = {}, time.time()
  mdir = Path(a.model_dir)
  try:
    import fetch  # pylint: disable=import-outside-toplevel
    fetch.verify_model(mdir, protocol)   # the snapshot fetch.py model wrote, every file at its recorded sha256
    res['files'] = True
  except (SystemExit, OSError, ValueError, KeyError) as e:
    res['files'] = f'error: {e}'[:300]
  text_item = dict(content=prompts.math_content('What is 17 + 25?'))
  image_item = dict(content=prompts.image_question_content(dict(kind='inline'), 'What is shown in the image?'))
  try:
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    tok = AutoTokenizer.from_pretrained(str(mdir))
    res['template'] = all(
        prompts.render(it, th) == tok.apply_chat_template(prompts.messages(it), tokenize=False,
                                                          add_generation_prompt=True, enable_thinking=th)
        for it in (text_item, image_item) for th in (True, False))
  except Exception as e:  # pylint: disable=broad-except
    res['template'] = f'error: {e!r}'[:300]
  try:
    from vllm import SamplingParams  # pylint: disable=import-outside-toplevel
    import gen  # pylint: disable=import-outside-toplevel
    llm = gen.make_engine(mdir, a.tp, protocol)   # the protocol's one engine configuration, as every gen process
    res['load'] = True
    try:
      res['model_class'] = type(llm.llm_engine.model_executor.driver_worker.model_runner.model).__name__
    except Exception:  # pylint: disable=broad-except
      res['model_class'] = 'unknown'
    eos = protocol['model']['eos_id']
    greedy = lambda n: SamplingParams(temperature=0.0, max_tokens=n, stop_token_ids=[eos])  # noqa: E731
    out = llm.generate([{'prompt': prompts.render(text_item, False)}], greedy(256), use_tqdm=False)[0].outputs[0]
    res['text'] = score.last_boxed(score.answer_part(out.text, False)) == '42'
    res['text_sample'] = out.text[:200]
    sv = protocol['serving']
    th_text = common.mode_sampling(protocol, 'thinking', 'math')            # the card's thinking/text sampling
    nt_vl = common.mode_sampling(protocol, 'nonthinking', 'charts')         # the card's non-thinking/VL sampling
    th_vl = common.mode_sampling(protocol, 'thinking', 'paperscorer_vision')
    # thinking: sampled as the eval samples (the card warns greedy thinking loops); passes if any sample closes its
    # reasoning with a boxed 42
    outs = llm.generate([{'prompt': prompts.render(text_item, True)}],
                        gen.sampling(th_text, sv['thinking_samples'], sv['thinking_max_tokens'], eos),
                        use_tqdm=False)[0].outputs
    ok = ['</think>' in c.text and score.last_boxed(score.answer_part(c.text, True)) == '42' for c in outs]
    res['thinking'] = len(outs) == sv['thinking_samples'] and any(ok)
    res['thinking_ok_samples'] = sum(ok)
    res['thinking_tokens'] = [len(c.token_ids) for c in outs]
    # the sampling request is accepted (tpu-inference applies temperature, top_p and top_k; the protocol's penalties
    # are the no-op values it actually uses)
    res['params'] = len(outs) == sv['thinking_samples']
    # presence: the patched TPU sampler must apply presence_penalty (tpu_presence.py). Greedy, non-thinking, a prompt
    # that invites repetition: with penalty 2.0 the word must come back far fewer times than with none.
    rep_item = dict(content=[prompts.text('Write the word apple 60 times, separated by spaces. Output nothing else.')])
    rep = {}
    for pp in (0.0, 2.0):
      o = llm.generate([{'prompt': prompts.render(rep_item, False)}],
                       SamplingParams(temperature=0.0, presence_penalty=pp, max_tokens=256, stop_token_ids=[eos]),
                       use_tqdm=False)[0].outputs[0]
      rep[pp] = o.text.lower().count('apple')
    import tpu_presence  # pylint: disable=import-outside-toplevel
    res['presence_counts'] = {str(k): v for k, v in rep.items()}
    res['presence_steps'] = tpu_presence.applied_steps()
    res['presence'] = rep[0.0] >= 20 and rep[2.0] <= rep[0.0] // 2 and tpu_presence.applied_steps() > 0
    # images: real ChartQA test rows, non-thinking VL sampling, the eval's own scorer (user 2026-12-18 'No, use ChartQA')
    try:
      correct, n_items, sample_text = chartqa_check(llm, protocol, a.data, nt_vl, eos)
    except InfraError as e:   # not counted as a failed serving attempt: run_stage0.sh stops only this slice
      res['infra'] = str(e)
      correct, n_items, sample_text = 0, 0, ''
    res['image'] = correct >= sv['chartqa_min_correct']
    res['image_correct'] = f'{correct}/{n_items}'
    res['image_sample'] = sample_text[:200]
    m = th_vl
    # 23 page images of ~1,000 tokens plus text: ~24K prompt tokens; ignore_eos makes all 4 samples run the full 4,096
    pages = [number_image(str(1000 + k), size=(1024, 1000)) for k in range(23)]
    long_item = dict(system=prompts.PS_SYSTEM,
                     content=prompts.ps_vision_content('Title\nAbstract text.\n' + '<image>' * 23,
                                                       [dict(kind='inline')] * 23))
    sp = SamplingParams(n=4, temperature=m['temperature'], top_p=m['top_p'], top_k=m['top_k'], min_p=m['min_p'],
                        presence_penalty=m['presence_penalty'], repetition_penalty=m['repetition_penalty'],
                        max_tokens=4096, ignore_eos=True)
    o = llm.generate([{'prompt': prompts.render(long_item, True), 'multi_modal_data': {'image': pages}}], sp,
                     use_tqdm=False)[0]
    res['long_prompt_tokens'] = len(o.prompt_token_ids or [])
    import images  # pylint: disable=import-outside-toplevel
    proc = protocol['image']['processor']
    expected = len(llm.get_tokenizer().encode(prompts.render(long_item, True), add_special_tokens=False)) + sum(
        images.qwen_image_tokens(p.size[0], p.size[1], proc) - 1 for p in pages)
    res['long_prompt_expected'] = expected
    # the engine's own count must equal the estimate gen.py and items.py use (~22.9K here), and all 4 samples run 4,096
    res['long'] = (len(o.outputs) == 4 and all(len(c.token_ids) == 4096 for c in o.outputs)
                   and res['long_prompt_tokens'] == expected)
  except Exception as e:  # pylint: disable=broad-except
    res['error'] = ''.join(traceback.format_exception_only(type(e), e)).strip()[:500]
  try:   # olmOCR's MathTest renders equations with Playwright + Chromium: check it before any generation
    import ocrtests  # pylint: disable=import-outside-toplevel
    ocrtests._olmocr()
    from olmocr.bench.katex.render import render_equation  # pylint: disable=import-outside-toplevel,import-error
    import random  # pylint: disable=import-outside-toplevel
    eq = f'x^{{{random.randrange(10**9)}}} + \\frac{{a}}{{b}}'   # never cached: the browser must render it
    r = render_equation(eq, use_cache=False)
    res['katex'] = r is not None and not getattr(r, 'error', None) and bool(getattr(r, 'mathml', ''))
  except Exception as e:  # pylint: disable=broad-except
    res['katex'] = f'error: {e!r}'[:300]
  checks = ('files', 'template', 'load', 'text', 'thinking', 'image', 'params', 'presence', 'long', 'katex')
  res['ok'] = all(res.get(k) is True for k in checks)
  res['seconds'] = round(time.time() - t0)
  print('SERVING ' + json.dumps(res, sort_keys=True), flush=True)
  sys.exit(0 if res['ok'] else (3 if res.get('infra') else 1))


if __name__ == '__main__':
  main()
