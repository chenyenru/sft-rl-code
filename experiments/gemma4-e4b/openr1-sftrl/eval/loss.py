"""Held-out loss for some chunks (eval venv, one vLLM engine on chip 0; best effort, eval/protocol.json "loss").

For each held-out problem of the chunk with a row in heldout/sft_eval.jsonl (one reference trace in the shared format), the
negative log-likelihood of the completion tokens (everything after the prompt, through <eos>) under the served weights, from
vLLM prompt logprobs: the SFT loss on unseen data. Uploads <out>/loss/chunk-NN.json; if the engine cannot do it, the file
records the error instead, so a retry does not repeat it.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--problems', required=True)
ap.add_argument('--sft-eval', required=True)
ap.add_argument('--chunks', required=True)
ap.add_argument('--out-prefix', required=True)
ap.add_argument('--work', required=True)
ap.add_argument('--protocol', required=True)
ap.add_argument('--src', required=True)
args = ap.parse_args()
sys.path.insert(0, f'{args.src}/data/prompts')
import shared_format as fmt  # noqa: E402

P = json.loads(Path(args.protocol).read_text())
L = P['loss_engine']
chunks = [int(c) for c in args.chunks.split(',') if c]
problems = [json.loads(line) for line in open(args.problems)]
targets = {}
for line in open(args.sft_eval):
  m = json.loads(line)['messages']
  assert [x['role'] for x in m] == ['system', 'user', 'assistant'] and m[0]['content'] == fmt.SYSTEM
  targets[m[1]['content']] = m[2]['content']
work = Path(args.work)
work.mkdir(parents=True, exist_ok=True)


def put(c, rec):
  f = work / f'loss-chunk-{c:02d}.json'
  f.write_text(json.dumps(rec))
  subprocess.run(['gcloud', 'storage', 'cp', '-q', str(f), f'{args.out_prefix}/loss/chunk-{c:02d}.json'], check=True, timeout=600)


try:
  from vllm import LLM, SamplingParams
  llm = LLM(model=args.model, tensor_parallel_size=1, gpu_memory_utilization=L['hbm_utilization'], max_model_len=L['max_model_len'],
            max_num_batched_tokens=L['max_num_batched_tokens'], max_num_seqs=L['max_num_seqs'], enable_prefix_caching=False,
            generation_config='vllm', trust_remote_code=False, disable_log_stats=True, limit_mm_per_prompt={'image': 0, 'audio': 0})
  tok = llm.get_tokenizer()
except Exception:  # pylint: disable=broad-except
  err = traceback.format_exc()[-1500:]
  print('LOSS_ENGINE_FAILED ' + err, flush=True)
  for c in chunks:
    put(c, dict(chunk=c, error='engine: ' + err, at=time.time()))
  sys.exit(0)

for c in chunks:
  t0 = time.time()
  rows = [q for q in problems if q['idx'] % P['chunks'] == c and q['problem'] in targets]
  try:
    seqs = []
    for q in rows:
      prompt = fmt.prompt_ids(q['problem'], tok)
      full = tok.encode(fmt.render(q['problem'], targets[q['problem']]), add_special_tokens=False)
      assert full[:len(prompt)] == prompt and full[-1] == fmt.EOS_ID and full.count(fmt.BOS_ID) == 1, q['problem_id']
      seqs.append((q, prompt, full))
    outs = llm.generate([{'prompt_token_ids': full} for _, _, full in seqs],
                        sampling_params=SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
    per, nll, ntok = {}, 0.0, 0
    for (q, prompt, full), o in zip(seqs, outs):
      lp = o.prompt_logprobs
      s = -sum(lp[i][full[i]].logprob for i in range(len(prompt), len(full)))
      assert math.isfinite(s), q['problem_id']
      per[q['problem_id']] = [s, len(full) - len(prompt)]
      nll += s
      ntok += len(full) - len(prompt)
    put(c, dict(chunk=c, rows=len(seqs), completion_tokens=ntok, nll_sum=nll, per_problem=per, seconds=round(time.time() - t0), at=time.time()))
    print(f'CHUNK_LOSS {c} rows={len(seqs)} tokens={ntok} nll/token={nll / max(ntok, 1):.4f}', flush=True)
  except Exception:  # pylint: disable=broad-except
    err = traceback.format_exc()[-1500:]
    print(f'CHUNK_LOSS_FAILED {c} {err}', flush=True)
    put(c, dict(chunk=c, error=err, at=time.time()))
