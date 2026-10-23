"""Teacher-forced scoring of the RL-Zero step-233 behavior samples under the base model (eval/manifest-v1.json).

The method of gemma4-behavior-scoring-east5-20261016 (tier 2), on this repo's MaxText fork: for every sample, sequence = its
exact prompt tokens + completion tokens + its stop token (when it stopped); log P_scorer(token_t | tokens_<t) of every
completion token from MaxEngine.prefill(..., return_prompt_logp=True), padded to length buckets (one compile each, all
compiled up front so an out-of-memory shows at once), up to PIPELINE prefills in flight. No generation, no model change.

Runs on every host of one placement (single-host parts: process_count 1). Jobs (<root>/jobs/<seq>.json) name input files the
controller staged under <root>/inputs/: a sampling job's raw rows (.jsonl) and per-token arrays (.npz) from the fork sampling
run, or a v6 behavior-sampling shard (.npz with meta_json) for the base self-check / numerical floor. Per job:
<root>/out/<seq>.npz (host 0: logp = scorer log-probs, saved = generator log-probs, offsets; aligned with each sample's
completion tokens incl. its stop token), <root>/out/<seq>.jsonl (per-sample sums) and <root>/out/<seq>.json (sha256s, an arrays
hash every host computes identically, KL estimate). The first job of a placement may be the self-check job (job['self_check']):
it must reproduce the generator's saved log-probs on the base's own samples (mean |diff| <= 0.05 nats/token, corr >= 0.99)
or the runner exits non-zero.
"""
import collections
import hashlib
import io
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
BUCKETS = list(TASK['buckets'])
PIPELINE = int(TASK.get('pipeline', 4))


def sha256_bytes(b):
  return hashlib.sha256(b).hexdigest()


def atomic(path, value):
  tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
  tmp.write_text(json.dumps(value, ensure_ascii=False))
  os.replace(tmp, path)


def atomic_bytes(path, body):
  tmp = path.with_name(f'.{path.name}.tmp')
  tmp.write_bytes(body)
  os.replace(tmp, path)


class Progress:

  def __init__(self):
    self.path = ROOT / f'progress-{WORKER}.json'
    self.state = dict(session=TASK['session'], label=TASK['label'], budget_class=TASK['budget_class'], worker=WORKER, pid=os.getpid(),
                      phase='STARTING', started_at=time.time(), completed_questions=0, jobs_done=[], live_tokens=0)
    self.lock = threading.Lock()
    self.scored = 0
    self.write()

  def write(self, **kw):
    with self.lock:
      self.state.update(kw, updated_at=time.time())
      atomic(self.path, self.state)

  def heartbeat(self):
    while True:
      time.sleep(30)
      self.write(heartbeat_at=time.time(), live_tokens=self.scored)


def hbm(jax):
  try:
    m = jax.local_devices()[0].memory_stats() or {}
  except Exception:  # pylint: disable=broad-except
    return {}
  return {k: round(m[v] / 2**30, 3) for k, v in (('in_use_gb', 'bytes_in_use'), ('peak_gb', 'peak_bytes_in_use'), ('limit_gb', 'bytes_limit'))
          if v in m}


def load_samples(np, spec, by_ds):
  """[(row, prompt_ids, completion_ids incl. stop token, saved logp incl. stop token)] of one input spec."""
  if spec['kind'] == 'fork':
    z = np.load(ROOT / 'inputs' / spec['npz'])
    rows = [json.loads(x) for x in (ROOT / 'inputs' / spec['jsonl']).read_text().splitlines()]
    off = z['offsets']
    out = []
    for k, r in enumerate(rows):
      comp = [int(x) for x in z['token_ids'][off[k]:off[k + 1]]]
      assert comp == r['completion_token_ids'], (spec, k)
      saved = [float(x) for x in z['logprob'][off[k]:off[k + 1]]]
      if r.get('terminal'):
        comp.append(int(r['terminal']['token']))
        saved.append(float(r['terminal']['logprob']))
      pids = by_ds[r['dataset']][r['index']]['prompt_ids']
      assert len(pids) == r['prompt_tokens']
      out.append((dict(index=r['index'], sample=r['sample'], finish_reason=r['finish_reason'], correct=bool(r['primary']['correct'])), pids, comp, saved))
    return out
  assert spec['kind'] == 'v6'
  z = np.load(ROOT / 'inputs' / spec['npz'])
  meta = json.loads(bytes(z['meta_json']).decode())
  assert meta['experiment'] == 'gemma4-behavior-sampling-east5-20261009' and meta['protocol']['manifest_hash'] == spec['v6_manifest']
  qp = {int(x['index']): x for x in meta['questions']}
  off = z['offsets']
  out = []
  for k, r in enumerate(meta['rows']):
    q = int(r['index'])
    comp = [int(x) for x in z['token_ids'][off[k]:off[k + 1]]]
    saved = [float(x) for x in z['logprob'][off[k]:off[k + 1]]]
    if r.get('terminal'):
      comp.append(int(r['terminal']['token']))
      saved.append(float(r['terminal']['logprob']))
    pids = by_ds[spec['dataset']][q]['prompt_ids']
    assert by_ds[spec['dataset']][q]['prompt'] == qp[q]['prompt'] and len(pids) == int(qp[q]['prompt_tokens']), (spec, q)
    out.append((dict(index=q, sample=int(r['sample']), finish_reason=r['finish_reason'], correct=bool(r['correct'])), pids, comp, saved))
  return out


def main():
  progress = Progress()
  threading.Thread(target=progress.heartbeat, daemon=True).start()
  import jax
  if int(TASK['process_count']) > 1:
    jax.distributed.initialize()
  assert (jax.process_count(), jax.device_count(), jax.local_device_count()) == (TASK['process_count'], TASK['device_count'], TASK['local_device_count'])
  progress.write(phase='VERIFYING', process_index=jax.process_index())
  import numpy as np
  import jax.numpy as jnp
  src = Path(TASK['src'])
  maxtext_src = src / 'third_party/maxtext/src'
  for rel, want in TASK['maxtext_file_sha256'].items():
    assert sha256_bytes((maxtext_src / 'maxtext' / rel).read_bytes()) == want, rel
  prompts_raw = Path(TASK['prompts_path']).read_bytes()
  assert sha256_bytes(prompts_raw) == TASK['prompts_sha256'], 'prompts file hash'
  prompts = json.loads(prompts_raw)
  by_ds = {ds: {r['index']: r for r in rows} for ds, rows in prompts['datasets'].items()}
  sys.path.insert(0, str(maxtext_src))
  from maxtext.configs import pyconfig
  from maxtext.inference.offline_engine import OfflineEngine
  progress.write(phase='LOADING_CHECKPOINT', load_parameters_path=TASK['load_parameters_path'])
  cfg = pyconfig.initialize(['runner.py', str(maxtext_src / 'maxtext/configs/base.yml'), *TASK['maxtext_overrides']])
  atomic(ROOT / f'resolved-config-{WORKER}.json', json.loads(json.dumps(cfg.model_dump() if hasattr(cfg, 'model_dump') else cfg.get_keys(), default=str)))
  t0 = time.time()
  engine = OfflineEngine(cfg, enable_batch_prefill=False, eos_ids=list(TASK['stop_token_ids']), synchronous_detokenization=True)
  me, params = engine.worker.engine, engine.worker.params
  replicate = jax.jit(lambda x: x, out_shardings=me.replicated_sharding)
  progress.write(phase='COMPILING', load_seconds=round(time.time() - t0, 1), hbm_after_init=hbm(jax))

  def dispatch(ids):
    n = len(ids)
    L = next(x for x in BUCKETS if x >= n)
    padded = np.zeros(L, np.int32)
    padded[:n] = ids
    prefix, _ = me.prefill(params=params, padded_tokens=jnp.asarray(padded), true_length=n, return_prompt_logp=True)
    return n, replicate(prefix['prompt_logp'])

  def score_many(seqs):
    out = [None] * len(seqs)
    inflight = collections.deque()

    def drain_one():
      j, n, arr = inflight.popleft()
      out[j] = np.asarray(jax.device_get(arr))[0, :n].astype(np.float64)
      progress.scored += n
    for i, ids in enumerate(seqs):
      inflight.append((i,) + dispatch(ids))
      if len(inflight) >= PIPELINE:
        drain_one()
    while inflight:
      drain_one()
    return out  # out[k][t] = log P(seqs[k][t] | seqs[k][:t]); out[k][0] has no context

  t0 = time.time()
  for L in BUCKETS:
    score_many([list(range(2, 2 + L))])
  progress.write(phase='READY', warm_seconds=round(time.time() - t0, 1), hbm_after_warmup=hbm(jax))
  print(f'EVAL_READY session={TASK["session"]} buckets={BUCKETS} warm_seconds={time.time() - t0:.0f} hbm={hbm(jax)}', flush=True)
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
      return
    progress.write(phase='GENERATING', seq=seq, job_id=job['job_id'], job_started_at=time.time())
    t0 = time.time()
    items = []
    for spec in job['inputs']:
      items += [s for s in load_samples(np, spec, by_ds) if s[0]['index'] in set(job['indexes'])]
    items.sort(key=lambda s: (s[0]['index'], s[0]['sample']))
    assert [(s[0]['index'], s[0]['sample']) for s in items] == [(q, k) for q in job['indexes'] for k in range(TASK['samples'])], job['job_id']
    lps = score_many([pids + comp for _, pids, comp, _ in items])
    rows, lp_all, saved_all, offsets = [], [], [], [0]
    for (row, pids, comp, saved), full in zip(items, lps):
      lp = full[len(pids):]
      assert len(lp) == len(comp) and np.isfinite(lp).all() and (lp <= 1e-4).all(), (job['job_id'], row)
      lp_all.append(lp.astype(np.float32))
      saved_all.append(np.asarray(saved, np.float32))
      offsets.append(offsets[-1] + len(comp))
      rows.append(dict(row, label=TASK['label'], dataset=job['dataset'], generator=job['generator'], prompt_tokens=len(pids), tokens=len(comp),
                       stopped=row['finish_reason'] == 'stop', sum_logp=float(lp.sum()), sum_logp_generator=float(np.sum(saved)),
                       manifest_sha256=TASK['manifest_sha256'], session=TASK['session']))
    cat = dict(offsets=np.asarray(offsets, np.int64), logp=np.concatenate(lp_all) if lp_all else np.zeros(0, np.float32),
               saved=np.concatenate(saved_all) if saved_all else np.zeros(0, np.float32))
    arrays_sha = sha256_bytes(b''.join(cat[k].tobytes() for k in ('offsets', 'logp', 'saved')))
    d = (cat['saved'].astype(np.float64) - cat['logp'].astype(np.float64))
    check = None
    if job.get('self_check'):
      corr = float(np.corrcoef(cat['logp'], cat['saved'])[0, 1])
      check = dict(sequences=len(rows), tokens=int(len(d)), mean_abs_diff=float(np.abs(d).mean()), p99_abs_diff=float(np.percentile(np.abs(d), 99)),
                   max_abs_diff=float(np.abs(d).max()), mean_diff=float(-d.mean()), corr=corr, criteria='mean |scored - saved| <= 0.05 nats/token and corr >= 0.99',
                   passed=bool(np.abs(d).mean() <= 0.05 and corr >= 0.99), session=TASK['session'], accelerator=TASK['accelerator'], checked_at=time.time())
      atomic(ROOT / 'out' / 'self-check.json', check)
      print('SCORING_CHECK ' + json.dumps(check), flush=True)
      assert check['passed'], ('SCORING CHECK FAILED', check)
    body = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows).encode()
    atomic_bytes(ROOT / 'out' / f'{seq:04d}.jsonl', body)
    npz_sha = None
    if jax.process_index() == 0:
      buf = io.BytesIO()
      np.savez_compressed(buf, **cat)
      atomic_bytes(ROOT / 'out' / f'{seq:04d}.npz', buf.getvalue())
      npz_sha = sha256_bytes(buf.getvalue())
    summary = dict(seq=seq, job_id=job['job_id'], lease=job['lease'], dataset=job['dataset'], indexes=job['indexes'], sha256=sha256_bytes(body),
                   arrays_sha256=arrays_sha, npz_sha256=npz_sha, bytes=len(body), seconds=round(time.time() - t0, 1), tokens=int(offsets[-1]),
                   kl_per_token=float(d.mean()) if len(d) else None, self_check=check, completed_at=time.time(), worker=WORKER,
                   process_index=jax.process_index(), hbm=hbm(jax))
    atomic(ROOT / 'out' / f'{seq:04d}.json', summary)
    done = progress.state['completed_questions'] + len(job['indexes'])
    progress.write(phase='JOB_DONE', completed_questions=done, jobs_done=progress.state['jobs_done'] + [job['job_id']], hbm_after_job=hbm(jax))
    print(f'EVAL_PROGRESS session={TASK["session"]} seq={seq} job={job["job_id"]} tokens={offsets[-1]} seconds={summary["seconds"]} '
          f'kl_tok={summary["kl_per_token"]}', flush=True)
    seq += 1


if __name__ == '__main__':
  try:
    main()
  except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    raise
