"""Generate AIME 2026 completions of google/gemma-4-E4B-it for some chunks with one vLLM engine (AIME gap check; eval venv).

Staged by controller/gap_check.py as the generate.py of an IT run: same arguments and raw output format as the pinned
eval/generate.py, so the pinned eval/grade.py grades it unchanged. Differences from the pinned generator, all read from the
run's protocol.json (key "it"):
  prompt    the snapshot's own chat template (tokenizer.apply_chat_template, rendered as text, add_generation_prompt=True and
            it.chat_template_kwargs = enable_thinking) over one user turn = it.instruction + "\\n\\n" + problem, as the
            2026-10-25 reference run gemma4-e4b-it-aime26-repro-20261025; tokenized without added special tokens; checked for
            one leading <bos>, no <eos>, the user turn verbatim and one <|think|> before the engine starts
  stop      sampling.stop_token_ids (<eos>, <turn|>) plus any eos_token_id of the snapshot's generation_config.json; the
            engine still ignores that file's sampling defaults (generation_config="vllm"); top_k only when the protocol has it
  output    text = the final response (final_response below), full_text = the whole completion (special tokens kept),
            think_opened / think_closed; grade.py grades text (Math-Verify on its last \\boxed{})
Writes <out-dir>/chunk-NN.raw.jsonl per chunk, as ASCII JSON lines (the pinned grade.py splits the file with splitlines(), which
would also split at a literal U+2028 inside a completion).
"""
import argparse
import json
from pathlib import Path
import sys
import time


def final_response(text, thought_open='<|channel>', thought_close='<channel|>'):
  """(final response, thought opened, thought closed) of a completion.

  The final response is the completion outside the thinking block, after it: the text after the last thought_close, cut at
  any later thought_open (a second thought that never closed). With no thought_close, it is the text before the first
  thought_open: empty when the model opened its thought and never closed it (truncated while thinking), the whole completion
  when it never opened one.
  """
  opened, closed = thought_open in text, thought_close in text
  if closed:
    final = text.rsplit(thought_close, 1)[1].split(thought_open, 1)[0]
  else:
    final = text.split(thought_open, 1)[0]
  return final, opened, closed


def render_prompt(tok, it, problem):
  """(prompt text, prompt token ids) of one problem; ValueError when the rendering is not the protocol's."""
  user = it['instruction'] + '\n\n' + problem
  text = tok.apply_chat_template([{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True,
                                 **it['chat_template_kwargs'])
  if not isinstance(text, str):
    raise ValueError(f'chat template returned {type(text).__name__}, not text')
  ids = list(tok.encode(text, add_special_tokens=False))
  bos, eos = tok.convert_tokens_to_ids(it['bos_token']), tok.convert_tokens_to_ids(it['eos_token'])
  if not text.startswith(it['bos_token']) or ids[:1] != [bos] or ids.count(bos) != 1 or eos in ids:
    raise ValueError(f'prompt must start with one {it["bos_token"]} and hold no {it["eos_token"]}: {text[:80]!r} {ids[:8]}')
  if user not in text:
    raise ValueError('the rendered prompt does not hold the user turn verbatim')
  if it['chat_template_kwargs'].get('enable_thinking') and text.count(it['think_token']) != 1:
    raise ValueError(f'thinking is on but the prompt holds {text.count(it["think_token"])} {it["think_token"]}')
  return text, ids


def stop_ids(tok, sampling, it, generation_config):
  """sampling.stop_token_ids (checked to be it.stop_tokens) plus generation_config.json's eos_token_id, sorted."""
  listed = list(sampling['stop_token_ids'])
  if tok.convert_ids_to_tokens(listed) != it['stop_tokens']:
    raise ValueError(f'stop_token_ids {listed} are {tok.convert_ids_to_tokens(listed)}, not {it["stop_tokens"]}')
  eos = generation_config.get('eos_token_id')
  eos = [] if eos is None else [eos] if isinstance(eos, int) else list(eos)
  if not all(isinstance(x, int) for x in eos):
    raise ValueError(f'generation_config.json eos_token_id {eos!r} is not a list of token ids')
  return sorted(set(listed) | set(eos))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--model', required=True)
  ap.add_argument('--problems', required=True)
  ap.add_argument('--chunks', required=True)
  ap.add_argument('--out-dir', required=True)
  ap.add_argument('--protocol', required=True)
  ap.add_argument('--src', required=True)   # unused (the pinned generator's interface; this one needs no shared_format)
  args = ap.parse_args()

  P = json.loads(Path(args.protocol).read_text())
  E, S, IT = P['engine'], P['sampling'], P['it']
  problems = [json.loads(line) for line in open(args.problems, encoding='utf-8')]
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  chunks = [int(c) for c in args.chunks.split(',') if c]
  todo = [c for c in chunks if not (out_dir / f'chunk-{c:02d}.raw.jsonl').exists()]
  if not todo:
    print('GENERATE_NOTHING_TO_DO', flush=True)
    sys.exit(0)

  # Render every prompt and check lengths before the engine compiles (about 12 minutes on a v5p chip).
  from transformers import AutoTokenizer  # noqa: E402
  tok = AutoTokenizer.from_pretrained(args.model)
  rendered = {q['idx']: render_prompt(tok, IT, q['problem']) for q in problems if q['idx'] % P['chunks'] in todo}
  longest = max(len(ids) for _, ids in rendered.values())
  if longest + S['max_tokens'] > E['max_model_len']:
    raise SystemExit(f'GENERATE_FAILED prompt of {longest} tokens + {S["max_tokens"]} new tokens > max_model_len '
                     f'{E["max_model_len"]}')
  stops = stop_ids(tok, S, IT, json.loads((Path(args.model) / 'generation_config.json').read_text()))
  print(f'GENERATE_STOP_IDS {stops} {tok.convert_ids_to_tokens(stops)}; longest prompt {longest} tokens', flush=True)

  from vllm import LLM, SamplingParams  # noqa: E402

  t0 = time.time()
  llm = LLM(model=args.model, tensor_parallel_size=1, gpu_memory_utilization=E['hbm_utilization'],
            max_model_len=E['max_model_len'], max_num_batched_tokens=E['max_num_batched_tokens'], max_num_seqs=E['max_num_seqs'],
            seed=S['seed'], enable_prefix_caching=E['prefix_caching'], generation_config='vllm', trust_remote_code=False,
            disable_log_stats=True, limit_mm_per_prompt={'image': 0, 'audio': 0})
  print(f'ENGINE_READY {time.time() - t0:.0f}s', flush=True)
  # The seed is the engine's (LLM(seed=...)): vllm-torchtpu 0.29 rejects SamplingParams.seed (pinned generate.py).
  extra = {'top_k': S['top_k']} if 'top_k' in S else {}
  params = {n: SamplingParams(n=n, temperature=S['temperature'], top_p=S['top_p'], max_tokens=S['max_tokens'], stop_token_ids=stops,
                              skip_special_tokens=False, **extra) for n in {q['n'] for q in problems}}
  for c in todo:
    mine = [q for q in problems if q['idx'] % P['chunks'] == c]
    ids = [rendered[q['idx']][1] for q in mine]
    t1 = time.time()
    outs = llm.generate([{'prompt_token_ids': x} for x in ids], sampling_params=[params[q['n']] for q in mine], use_tqdm=False)
    dt, tokens = time.time() - t1, 0
    lines = []
    for q, x, o in zip(mine, ids, outs):
      assert list(o.prompt_token_ids) == x, f'prompt changed for {q["problem_id"]}'
      assert len(o.outputs) == q['n'], (q['problem_id'], len(o.outputs), q['n'])
      samples = []
      for i, s in enumerate(o.outputs):
        got = list(s.token_ids)
        tokens += len(got)
        full = tok.decode(got, skip_special_tokens=False)
        final, opened, closed = final_response(full, IT['thought_open'], IT['thought_close'])
        samples.append(dict(sample=i, text=final, full_text=full, think_opened=opened, think_closed=closed,
                            finish_reason=s.finish_reason, stop_reason=s.stop_reason, completion_tokens=len(got), eos_appended=False))
      lines.append(json.dumps(dict(idx=q['idx'], problem_id=q['problem_id'], source=q['source'], problem=q['problem'],
                                   answer=q['answer'], prompt_tokens=len(x), rendered_prompt=rendered[q['idx']][0],
                                   samples=samples)))   # ASCII: a U+2028 in a completion stays escaped (grade.py splitlines)
    tmp = out_dir / f'.chunk-{c:02d}.raw.jsonl.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(out_dir / f'chunk-{c:02d}.raw.jsonl')
    print(f'CHUNK_GENERATED {c} problems={len(mine)} samples={sum(len(o.outputs) for o in outs)} tokens={tokens} {dt:.0f}s '
          f'{tokens / max(dt, 1e-9):.0f} tok/s', flush=True)


if __name__ == '__main__':
  main()
