"""Greedy generation for the KL-off RL-Zero GSM8K held-out eval (eval/manifest-v1.json) with MaxText OfflineEngine.

Unchanged from the PostTraining9.8k SFT eval runner (experiments/gemma4-26b-a4b/posttraining98k-sft/eval/runner.py)
apart from this docstring. Runs on every host of one TPU slice, under worker/tracked_entry.py, for one checkpoint and
one prompt variant (budget class): rlprompt or standard, 6,144 new tokens (max_target_length 2,048 + 6,144). The
controller renders and tokenizes the prompts (eval/protocol.py) and stages them; this process re-tokenizes each prompt
with the runtime tokenizer and refuses any difference. It loads the checkpoint directly with load_parameters_path
(load_parameters_subtree=base: the GRPO actor nests the model under 'base'), then serves jobs that the controller writes
to <root>/jobs/<seq>.json on every host, in sequence order, so all hosts run identical programs. Each job's completions
go to <root>/out/<seq>.jsonl with a summary <root>/out/<seq>.json (sha256). Scoring happens on the controller. No
credential is needed here: the checkpoint is read with the VM service account; nothing is uploaded from the TPU.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

TASK = json.loads(Path(os.environ['EVAL_TASK']).read_text())
ROOT = Path(TASK['root'])
WORKER = int(os.environ.get('EVAL_WORKER', '0'))
STOPS = TASK['stop_token_ids']
NEW = int(TASK['max_new_tokens'])
PREFILL = int(TASK['max_prefill_predict_length'])


def sha256_bytes(b):
  return hashlib.sha256(b).hexdigest()


def atomic(path, value):
  tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
  tmp.write_text(json.dumps(value, ensure_ascii=False))
  os.replace(tmp, path)


class Progress:
  """Atomic per-host progress: phase, completed questions and the live decode token count (measured progress)."""

  def __init__(self):
    self.path = ROOT / f'progress-{WORKER}.json'
    self.state = dict(session=TASK['session'], label=TASK['label'], budget_class=TASK['budget_class'], worker=WORKER,
                      pid=os.getpid(), phase='STARTING', started_at=time.time(), completed_questions=0, jobs_done=[],
                      live_tokens=0)
    self.lock = threading.Lock()
    self.engine = None
    self.write()

  def write(self, **kw):
    with self.lock:
      self.state.update(kw, updated_at=time.time())
      atomic(self.path, self.state)

  def heartbeat(self):
    while True:
      time.sleep(30)
      tokens = None
      try:
        worker = getattr(self.engine, 'worker', None)
        tokens = sum(len(v) for v in list(getattr(worker, 'completion_tokens_by_id', {}).values())) if worker else 0
      except RuntimeError:  # the dict changed size while the scheduling thread emitted tokens; next beat counts
        pass
      self.write(heartbeat_at=time.time(), **({} if tokens is None else dict(live_tokens=tokens)))


def hbm(jax):
  """HBM use of this host's first device (GB): in use, peak, limit. Recorded for memory-fit decisions."""
  try:
    m = jax.local_devices()[0].memory_stats() or {}
  except Exception:  # pylint: disable=broad-except
    return {}
  return {k: round(m[v] / 2**30, 3) for k, v in (('in_use_gb', 'bytes_in_use'), ('peak_gb', 'peak_bytes_in_use'), ('limit_gb', 'bytes_limit'))
          if v in m}


def completion(raw, prompt_ids):
  """Generated tokens after the prompt, cut at the first stop token: (tokens, finish_reason, stop_token_id)."""
  if list(raw[:len(prompt_ids)]) != list(prompt_ids):
    raise ValueError('generated sequence does not start with the prompt')
  generated = list(raw[len(prompt_ids):])
  if not 0 < len(generated) <= NEW:
    raise ValueError(f'invalid completion length {len(generated)} (budget {NEW})')
  end = next((i for i, t in enumerate(generated) if t in STOPS), None)
  if end is None:
    return generated, 'length', None
  return generated[:end], 'stop', generated[end]


def main():
  progress = Progress()
  threading.Thread(target=progress.heartbeat, daemon=True).start()
  import jax
  if int(TASK['process_count']) > 1:
    jax.distributed.initialize()
  assert (jax.process_count(), jax.device_count(), jax.local_device_count()) == (
      TASK['process_count'], TASK['device_count'], TASK['local_device_count']), (
      jax.process_count(), jax.device_count(), jax.local_device_count(), TASK['accelerator'])
  progress.write(phase='VERIFYING', process_index=jax.process_index())
  import numpy as np
  from transformers import AutoTokenizer
  src = Path(TASK['src'])
  maxtext_src = src / 'third_party/maxtext/src'
  for rel, want in TASK['maxtext_file_sha256'].items():
    assert sha256_bytes((maxtext_src / 'maxtext' / rel).read_bytes()) == want, rel
  prompts_raw = Path(TASK['prompts_path']).read_bytes()
  assert sha256_bytes(prompts_raw) == TASK['prompts_sha256'], 'prompts file hash'
  prompts = json.loads(prompts_raw)
  tok = AutoTokenizer.from_pretrained(TASK['tokenizer_dir'], add_bos_token=False, add_eos_token=False, legacy=False,
                                      extra_special_tokens={})
  for ds in TASK['datasets']:
    for row in prompts['datasets'][ds]:
      ids = tok(row['prompt'], add_special_tokens=False)['input_ids']
      assert ids == row['prompt_ids'], (ds, row['index'], 'runtime tokenizer disagrees with the controller')
      assert len(ids) <= PREFILL, (ds, row['index'], len(ids))
  sys.path.insert(0, str(maxtext_src))
  from maxtext.configs import pyconfig
  from maxtext.inference.offline_engine import OfflineEngine, InputData
  overrides = TASK['maxtext_overrides']
  progress.write(phase='LOADING_CHECKPOINT', load_parameters_path=TASK['load_parameters_path'])
  cfg = pyconfig.initialize(['runner.py', str(maxtext_src / 'maxtext/configs/base.yml'), *overrides])
  resolved = cfg.model_dump() if hasattr(cfg, 'model_dump') else cfg.get_keys()
  atomic(ROOT / f'resolved-config-{WORKER}.json', json.loads(json.dumps(resolved, default=str)))
  t0 = time.time()
  engine = OfflineEngine(cfg, enable_batch_prefill=False, eos_ids=list(STOPS), synchronous_detokenization=True)
  progress.engine = engine
  assert engine.max_decode_length == NEW, (engine.max_decode_length, NEW)
  assert engine.worker.decode_batch_size == TASK['decode_batch'], (engine.worker.decode_batch_size, TASK['decode_batch'])
  progress.write(phase='READY', load_seconds=round(time.time() - t0, 1), hbm_after_init=hbm(jax))
  print(f'EVAL_READY session={TASK["session"]} label={TASK["label"]} load_seconds={time.time() - t0:.0f} hbm={hbm(jax)}', flush=True)

  by_ds = {ds: {r['index']: r for r in prompts['datasets'][ds]} for ds in TASK['datasets']}
  (ROOT / 'out').mkdir(exist_ok=True)
  seq = 0
  while True:
    job_path = ROOT / 'jobs' / f'{seq:04d}.json'
    progress.write(phase='WAITING_FOR_JOB', next_seq=seq)
    while not job_path.exists():
      time.sleep(2)
    job = json.loads(job_path.read_text())
    assert job['seq'] == seq and job['session'] == TASK['session'], job
    if job.get('drain'):
      progress.write(phase='DRAINED')
      print(f'EVAL_DRAINED session={TASK["session"]} jobs={seq}', flush=True)
      return
    ds = job['dataset']
    assert ds in TASK['datasets'], ds
    rows = [by_ds[ds][i] for i in job['indexes']]
    progress.write(phase='GENERATING', seq=seq, job_id=job['job_id'], job_started_at=time.time())
    t0 = time.time()
    inputs = [InputData(id=str(r['index']), tokens=np.asarray(r['prompt_ids'], dtype=np.int32), true_length=len(r['prompt_ids']))
              for r in rows]
    outputs = {int(o.index): o for o in engine.batch_inference(inputs, desc=job['job_id'])}
    assert set(outputs) == set(job['indexes']), (sorted(outputs), job['indexes'])
    lines = []
    for r in rows:
      o = outputs[r['index']]
      assert o.prompt_length == len(r['prompt_ids'])
      raw = [int(x) for x in o.token_ids]
      tokens, reason, stop = completion(raw, r['prompt_ids'])
      lp = np.asarray(o.logprobs).reshape(-1) if o.logprobs is not None else None
      n_gen = len(raw) - len(r['prompt_ids'])
      lp = lp[len(lp) - n_gen:][:len(tokens)] if lp is not None and len(lp) >= n_gen else None
      lines.append(dict(label=TASK['label'], dataset=ds, index=r['index'], id=r['id'], prompt_sha256=sha256_bytes(r['prompt'].encode()),
                        prompt_tokens=len(r['prompt_ids']), completion_token_ids=tokens, generated_tokens=len(tokens),
                        finish_reason=reason, stop_token_id=stop,
                        text=tok.decode(tokens, skip_special_tokens=True),
                        text_with_special=tok.decode(tokens, skip_special_tokens=False),
                        logprob_sum=None if lp is None else round(float(lp.sum()), 4),
                        manifest_sha256=TASK['manifest_sha256'], session=TASK['session']))
    body = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in lines).encode()
    out = ROOT / 'out' / f'{seq:04d}.jsonl'
    tmp = out.with_name(f'.{out.name}.tmp')
    tmp.write_bytes(body)
    os.replace(tmp, out)
    summary = dict(seq=seq, job_id=job['job_id'], lease=job['lease'], dataset=ds, indexes=job['indexes'], sha256=sha256_bytes(body),
                   bytes=len(body), seconds=round(time.time() - t0, 1), generated_tokens=sum(x['generated_tokens'] for x in lines),
                   truncated=sum(x['finish_reason'] == 'length' for x in lines), completed_at=time.time(), worker=WORKER,
                   process_index=jax.process_index(), hbm=hbm(jax))
    atomic(ROOT / 'out' / f'{seq:04d}.json', summary)
    done = progress.state['completed_questions'] + len(lines)
    progress.write(phase='JOB_DONE', completed_questions=done, jobs_done=progress.state['jobs_done'] + [job['job_id']], live_tokens=0,
                   hbm_after_job=hbm(jax))
    print(f'EVAL_PROGRESS session={TASK["session"]} seq={seq} job={job["job_id"]} completed_questions={done} '
          f'tokens={summary["generated_tokens"]} seconds={summary["seconds"]}', flush=True)
    seq += 1


if __name__ == '__main__':
  try:
    main()
  except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    raise
