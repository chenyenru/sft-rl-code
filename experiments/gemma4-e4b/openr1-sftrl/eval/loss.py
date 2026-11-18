"""Held-out loss for some chunks (eval venv, transformers on the host CPU; best effort, eval/protocol.json "loss").

For each held-out problem of the chunk with a row in heldout/sft_eval.jsonl (one reference trace in the shared format), the
negative log-likelihood of the completion tokens (everything after the prompt, through <eos>) under the converted weights:
the SFT loss on unseen data. Uploads <out>/loss/chunk-NN.json; if the model cannot be loaded or a chunk fails, the file records
the error instead, so a retry does not repeat it (delete those files to retry).

Why not vLLM (2026-11-18): vllm-torchtpu 0.29 does not compute prompt logprobs. Its TPU runner returns
prompt_logprobs_dict={req_id: None} for every request (vllm_torchtpu/runner/tpu_runner.py), so RequestOutput.prompt_logprobs
holds only the leading None and every chunk failed with IndexError. protocol.json "loss_engine" (vLLM settings) is unused;
it is left in place because the eval output prefix is keyed by the protocol file's hash.

The forward pass is the transformers Gemma 4 model in bfloat16 (MaxText trains in bfloat16), one sequence at a time, no
padding, no KV cache. Logits are computed from the final hidden states in slices of LOGIT_SLICE positions, with the same
lm_head and final-logit softcapping as Gemma4ForConditionalGeneration.forward, in float32, so a 17k-token sequence never
holds its full [tokens x 262k] logits.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

LOGIT_SLICE = 1024


def load(model_dir, threads=None):
  """The converted checkpoint (a gemma4 multimodal snapshot) and its tokenizer, on the CPU."""
  # torch_tpu (installed with vllm-torchtpu) registers a torch device backend that would claim the TPU on `import torch`.
  os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
  import torch
  from transformers import AutoModelForCausalLM, AutoTokenizer
  torch.set_num_threads(threads or os.cpu_count())
  model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation='sdpa')   # CPU (no device_map: needs accelerate)
  model.eval()
  return model, AutoTokenizer.from_pretrained(model_dir)


def completion_nll(model, full, n_prompt, logit_slice=LOGIT_SLICE):
  """Sum over i in [n_prompt, len(full)) of -log p(full[i] | full[:i]) in float32."""
  import torch
  cap = model.config.get_text_config().final_logit_softcapping
  with torch.inference_mode():
    ids = torch.tensor([full], dtype=torch.long)
    hidden = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0]
    total = 0.0
    # position p predicts token p + 1: positions n_prompt - 1 .. len(full) - 2 predict the completion tokens
    for a in range(n_prompt - 1, len(full) - 1, logit_slice):
      b = min(a + logit_slice, len(full) - 1)
      logits = model.lm_head(hidden[a:b]).float()
      if cap is not None:
        logits = torch.tanh(logits / cap) * cap
      target = ids[0, a + 1:b + 1]
      total -= torch.log_softmax(logits, dim=-1).gather(1, target[:, None]).sum().item()
  return total


def main():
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
  import shared_format as fmt  # pylint: disable=import-outside-toplevel

  P = json.loads(Path(args.protocol).read_text())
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

  t0 = time.time()
  try:
    model, tok = load(args.model)
  except Exception:  # pylint: disable=broad-except
    err = traceback.format_exc()[-1500:]
    print('LOSS_ENGINE_FAILED ' + err, flush=True)
    for c in chunks:
      put(c, dict(chunk=c, error='engine: ' + err, at=time.time()))
    return
  import torch  # pylint: disable=import-outside-toplevel
  engine = dict(backend='transformers-cpu', dtype='bfloat16', logit_slice=LOGIT_SLICE, threads=torch.get_num_threads(),
                torch=torch.__version__, transformers=__import__('transformers').__version__)
  print(f'LOSS_ENGINE_READY {json.dumps(engine)} load_seconds={round(time.time() - t0)}', flush=True)

  for c in chunks:
    t0 = time.time()
    rows = [q for q in problems if q['idx'] % P['chunks'] == c and q['problem'] in targets]
    try:
      per, nll, ntok = {}, 0.0, 0
      for q in rows:
        prompt = fmt.prompt_ids(q['problem'], tok)
        full = tok.encode(fmt.render(q['problem'], targets[q['problem']]), add_special_tokens=False)
        assert full[:len(prompt)] == prompt and full[-1] == fmt.EOS_ID and full.count(fmt.BOS_ID) == 1, q['problem_id']
        s = completion_nll(model, full, len(prompt))
        assert math.isfinite(s), q['problem_id']
        per[q['problem_id']] = [s, len(full) - len(prompt)]
        nll += s
        ntok += len(full) - len(prompt)
      put(c, dict(chunk=c, rows=len(rows), completion_tokens=ntok, nll_sum=nll, per_problem=per, engine=engine,
                  seconds=round(time.time() - t0), at=time.time()))
      print(f'CHUNK_LOSS {c} rows={len(rows)} tokens={ntok} nll/token={nll / max(ntok, 1):.4f} seconds={round(time.time() - t0)}',
            flush=True)
    except Exception:  # pylint: disable=broad-except
      err = traceback.format_exc()[-1500:]
      print(f'CHUNK_LOSS_FAILED {c} {err}', flush=True)
      put(c, dict(chunk=c, error=err, at=time.time()))


if __name__ == '__main__':
  main()
