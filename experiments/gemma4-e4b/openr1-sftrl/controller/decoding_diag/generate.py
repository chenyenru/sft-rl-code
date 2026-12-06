"""Generate benchmark completions for some chunks with one vLLM engine on this host's chip 0 (eval venv; eval/protocol.json).

Prompt = shared_format.prompt_ids (the SFT/RL prompt, one <bos>, ends with "Assistant: <think>\\n"); each problem's own n samples
(benchmarks.jsonl `n`: 16 for AIME 2026, 4 for MATH-500, 1 for GSM8K-Platinum);
stop only at <eos> (generation_config="vllm"). The completion text keeps special tokens and ends with <eos> when the model
stopped on it, which is the form shared_format.parse and the RL reward expect. Writes <out-dir>/chunk-NN.raw.jsonl per chunk.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--problems', required=True)
ap.add_argument('--chunks', required=True)
ap.add_argument('--out-dir', required=True)
ap.add_argument('--protocol', required=True)
ap.add_argument('--src', required=True)
args = ap.parse_args()
sys.path.insert(0, f'{args.src}/data/prompts')
import shared_format as fmt  # noqa: E402

P = json.loads(Path(args.protocol).read_text())
E, S = P['engine'], P['sampling']
problems = [json.loads(line) for line in open(args.problems)]
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
chunks = [int(c) for c in args.chunks.split(',') if c]
todo = [c for c in chunks if not (out_dir / f'chunk-{c:02d}.raw.jsonl').exists()]
if not todo:
  print('GENERATE_NOTHING_TO_DO', flush=True)
  sys.exit(0)

from vllm import LLM, SamplingParams  # noqa: E402

t0 = time.time()
llm = LLM(model=args.model, tensor_parallel_size=1, gpu_memory_utilization=E['hbm_utilization'], max_model_len=E['max_model_len'],
          max_num_batched_tokens=E['max_num_batched_tokens'], max_num_seqs=E['max_num_seqs'], seed=S['seed'],
          enable_prefix_caching=E['prefix_caching'], generation_config='vllm', trust_remote_code=False, disable_log_stats=True,
          limit_mm_per_prompt={'image': 0, 'audio': 0})
print(f'ENGINE_READY {time.time() - t0:.0f}s', flush=True)
tok = llm.get_tokenizer()
assert S['stop_token_ids'] == [fmt.EOS_ID]
# the seed is the engine's (LLM(seed=...) above): vllm-torchtpu 0.29 rejects SamplingParams.seed ("JAX does not support
# per-request seed", 2026-11-14: every eval died at its first generate call)
params = {n: SamplingParams(n=n, temperature=S['temperature'], top_p=S['top_p'], max_tokens=S['max_tokens'], top_k=S['top_k'],
                             stop_token_ids=S['stop_token_ids'], skip_special_tokens=False) for n in {q['n'] for q in problems}}
for c in todo:
  mine = [q for q in problems if q['idx'] % P['chunks'] == c]
  ids = [fmt.prompt_ids(q['problem'], tok) for q in mine]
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
      # finish_reason "stop" can only mean <eos> here; vLLM may or may not keep the stop token in token_ids
      appended = s.finish_reason == 'stop' and (not got or got[-1] != fmt.EOS_ID)
      text = tok.decode(got + ([fmt.EOS_ID] if appended else []), skip_special_tokens=False)
      samples.append(dict(sample=i, text=text, finish_reason=s.finish_reason, stop_reason=s.stop_reason, completion_tokens=len(got),
                          eos_appended=appended))
    lines.append(json.dumps(dict(idx=q['idx'], problem_id=q['problem_id'], source=q['source'], problem=q['problem'], answer=q['answer'],
                                 prompt_tokens=len(x), samples=samples), ensure_ascii=False))
  tmp = out_dir / f'.chunk-{c:02d}.raw.jsonl.tmp'
  tmp.write_text('\n'.join(lines) + '\n')
  tmp.replace(out_dir / f'chunk-{c:02d}.raw.jsonl')
  print(f'CHUNK_GENERATED {c} problems={len(mine)} samples={sum(len(o.outputs) for o in outs)} tokens={tokens} {dt:.0f}s '
        f'{tokens / max(dt, 1e-9):.0f} tok/s', flush=True)
