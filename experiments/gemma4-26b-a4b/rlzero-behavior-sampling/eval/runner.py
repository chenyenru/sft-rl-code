"""Behavior sampling for the RL-Zero step-233 checkpoints (eval/manifest-v1.json) with the fork's behavior_sampling module.

Runs on every host of one TPU slice, under worker/tracked_entry.py, for one checkpoint and one key. The controller renders
and tokenizes the prompts (eval/protocol.py) and stages them; this process re-tokenizes each prompt with the runtime
tokenizer and refuses any difference. It loads the checkpoint directly with load_parameters_path (load_parameters_subtree
=base for the GRPO actors), then:
- before its first job, the v6 patch verification (2 questions, greedy, 256 tokens; fresh decode state each run): patch
  off, patch off again (control), patch on with the exact per-step check; the patch-on tokens must equal the patch-off
  tokens and the per-step check must be exact (written to <root>/out/verify.json; a failure exits non-zero);
- then serves jobs (<root>/jobs/<seq>.json, in order, identical on every host): each job is a list of questions; every
  question is sampled with seeds 0-7 at T=1 over the full softmax with key fold_in(fold_in(PRNGKey(seed), uid), t).
Per job: <root>/out/<seq>.jsonl (one row per sample: tokens, text, finish, terminal-token values, per-sample means),
<root>/out/<seq>.npz (host 0: token_ids int32, logprob float32, entropy float16, stop_prob float16, offsets int64, aligned
with completion_token_ids; the stop token's values are in rows[].terminal) and <root>/out/<seq>.json (sha256 of the jsonl,
an arrays hash every host computes identically, the npz sha256 on host 0, the sampling sanity statistic). Range checks are
asserted per token. Scoring happens on the controller; nothing is uploaded from the TPU.
"""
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
STOPS = tuple(TASK['stop_token_ids'])
NEW = int(TASK['max_new_tokens'])
PREFILL = int(TASK['max_prefill_predict_length'])
SEEDS = list(TASK['seeds'])
TEMPERATURE = float(TASK['temperature'])
VERIFY_NEW = 256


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
  """Atomic per-host progress: phase, completed questions and a heartbeat (measured progress)."""

  def __init__(self):
    self.path = ROOT / f'progress-{WORKER}.json'
    self.state = dict(session=TASK['session'], label=TASK['label'], budget_class=TASK['budget_class'], worker=WORKER,
                      pid=os.getpid(), phase='STARTING', started_at=time.time(), completed_questions=0, jobs_done=[],
                      live_tokens=0)
    self.lock = threading.Lock()
    self.runner = None
    self.write()

  def write(self, **kw):
    with self.lock:
      self.state.update(kw, updated_at=time.time())
      atomic(self.path, self.state)

  def heartbeat(self):
    while True:
      time.sleep(30)
      steps = getattr(self.runner, 'decode_steps', None)
      self.write(heartbeat_at=time.time(), **({} if steps is None else dict(live_tokens=steps)))


def hbm(jax):
  try:
    m = jax.local_devices()[0].memory_stats() or {}
  except Exception:  # pylint: disable=broad-except
    return {}
  return {k: round(m[v] / 2**30, 3) for k, v in (('in_use_gb', 'bytes_in_use'), ('peak_gb', 'peak_bytes_in_use'), ('limit_gb', 'bytes_limit'))
          if v in m}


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
  from maxtext.inference import behavior_sampling as BS
  overrides = TASK['maxtext_overrides']
  progress.write(phase='LOADING_CHECKPOINT', load_parameters_path=TASK['load_parameters_path'])
  cfg = pyconfig.initialize(['runner.py', str(maxtext_src / 'maxtext/configs/base.yml'), *overrides])
  resolved = cfg.model_dump() if hasattr(cfg, 'model_dump') else cfg.get_keys()
  atomic(ROOT / f'resolved-config-{WORKER}.json', json.loads(json.dumps(resolved, default=str)))
  t0 = time.time()
  engine = OfflineEngine(cfg, enable_batch_prefill=False, eos_ids=list(STOPS), synchronous_detokenization=True)
  assert engine.max_decode_length == NEW, (engine.max_decode_length, NEW)
  class CountingRunner(BS.Runner):
    """Counts decode steps so the heartbeat reports measured progress during a long job (the supervisor's stall check)."""
    decode_steps = 0

    def _decode(self, *args, **kwargs):  # pylint: disable=arguments-differ
      self.decode_steps += 1
      return super()._decode(*args, **kwargs)

  runner = CountingRunner(engine, TEMPERATURE, STOPS)
  progress.runner = runner
  assert runner.batch == TASK['decode_batch'], (runner.batch, TASK['decode_batch'])
  progress.write(phase='READY', load_seconds=round(time.time() - t0, 1), hbm_after_init=hbm(jax), patch_version=BS.PATCH_VERSION)
  print(f'EVAL_READY session={TASK["session"]} label={TASK["label"]} load_seconds={time.time() - t0:.0f} hbm={hbm(jax)}', flush=True)

  by_ds = {ds: {r['index']: r for r in prompts['datasets'][ds]} for ds in TASK['datasets']}
  (ROOT / 'out').mkdir(exist_ok=True)

  def items_for(ds, indexes, seeds):
    data = engine.prepare_data([InputData(id=f'{q}:{s}', tokens=np.asarray(by_ds[ds][q]['prompt_ids'], dtype=np.int32),
                                          true_length=len(by_ds[ds][q]['prompt_ids'])) for q in indexes for s in seeds])
    return [dict(id=d.id, tokens=d.tokens, true_length=d.true_length, seed=int(d.id.split(':')[1]), uid=by_ds[ds][int(d.id.split(':')[0])]['uid'])
            for d in data]

  seq = 0
  verified = False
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
    if not verified:
      # v6 patch verification inside the first real attempt of this placement (fresh decode state for every run).
      progress.write(phase='VERIFYING_PATCH')
      items = items_for(ds, job['indexes'][:2], [0])
      runner.reset_state(); a = runner.run(items, mode='greedy', stats_on=False, max_new=VERIFY_NEW)
      runner.reset_state(); a2 = runner.run(items, mode='greedy', stats_on=False, max_new=VERIFY_NEW)
      runner.reset_state(); runner.check_steps = True
      c = runner.run(items, mode='greedy', stats_on=True, max_new=VERIFY_NEW)
      runner.check_steps = False
      runner.reset_state()
      same = all(a[i['id']]['tokens'] == c[i['id']]['tokens'] for i in items)
      control = all(a[i['id']]['tokens'] == a2[i['id']]['tokens'] for i in items)
      step_exact = runner.step_checks > 0 and runner.step_token_mismatches == 0 and runner.step_logprob_maxdiff <= 1e-5
      ent = [x for i in items for x in c[i['id']]['entropy']]
      st = [x for i in items for x in c[i['id']]['stop_prob']]
      lp = [x for i in items for x in c[i['id']]['logprob']]
      pv = dict(identical_greedy_tokens=same, control_identical=control, step_checks=runner.step_checks,
                step_token_mismatches=runner.step_token_mismatches, step_logprob_maxdiff=runner.step_logprob_maxdiff, step_exact=step_exact,
                dataset=ds, questions=job['indexes'][:2], tokens=[len(a[i['id']]['tokens']) for i in items], logprob_max=max(lp),
                entropy_min=min(ent), stop_prob_min=min(st), stop_prob_max=max(st), patch_version=BS.PATCH_VERSION,
                session=TASK['session'], accelerator=TASK['accelerator'], decode_batch=runner.batch, checked_at=time.time())
      pv['passed'] = bool(same and step_exact and pv['entropy_min'] >= -1e-3 and -1e-5 <= pv['stop_prob_min'] and pv['stop_prob_max'] <= 1 + 1e-5
                          and pv['logprob_max'] <= 1e-5)
      atomic(ROOT / 'out' / 'verify.json', pv)
      print('PATCH_VERIFICATION ' + json.dumps(pv), flush=True)
      assert pv['passed'], ('PATCH VERIFICATION FAILED', pv)
      verified = True
    progress.write(phase='GENERATING', seq=seq, job_id=job['job_id'], job_started_at=time.time())
    t0 = time.time()
    items = items_for(ds, job['indexes'], SEEDS)
    res = runner.run(items, mode='weighted', stats_on=True)
    elapsed = time.time() - t0
    lines, arrays, offsets, all_lp, all_ent = [], dict(token_ids=[], logprob=[], entropy=[], stop_prob=[]), [0], [], []
    for it in items:
      q, s = (int(x) for x in it['id'].split(':'))
      o = res[it['id']]
      raw = o['tokens']
      assert 0 < len(raw) <= NEW, (it['id'], len(raw))
      end = next((i for i, x in enumerate(raw) if x in STOPS), len(raw))
      reason = 'stop' if end < len(raw) else 'length'
      v = np.asarray(o['logprob'] + o['entropy'] + o['stop_prob'], np.float64)
      assert np.isfinite(v).all()
      assert ((np.asarray(o['entropy']) >= -1e-3).all() and (np.asarray(o['stop_prob']) >= -1e-5).all()
              and (np.asarray(o['stop_prob']) <= 1 + 1e-5).all() and (np.asarray(o['logprob']) <= 1e-5).all()), ('per-token range check', it['id'])
      all_lp += o['logprob']
      all_ent += o['entropy']
      comp = raw[:end]
      lp = np.asarray(o['logprob'][:end], np.float32)
      en = np.asarray(o['entropy'][:end], np.float32)
      sp = np.asarray(o['stop_prob'][:end], np.float32)
      terminal = dict(token=raw[end], logprob=o['logprob'][end], entropy=o['entropy'][end], stop_prob=o['stop_prob'][end]) if reason == 'stop' else None
      arrays['token_ids'].append(np.asarray(comp, np.int32))
      arrays['logprob'].append(lp)
      arrays['entropy'].append(en.astype(np.float16))
      arrays['stop_prob'].append(sp.astype(np.float16))
      offsets.append(offsets[-1] + len(comp))
      lines.append(dict(label=TASK['label'], dataset=ds, index=q, sample=s, seed=s, uid=it['uid'], id=by_ds[ds][q]['id'],
                        prompt_sha256=sha256_bytes(by_ds[ds][q]['prompt'].encode()), prompt_tokens=len(by_ds[ds][q]['prompt_ids']),
                        completion_token_ids=comp, generated_tokens=len(comp), finish_reason=reason,
                        stop_token_id=raw[end] if reason == 'stop' else None, terminal=terminal,
                        text=tok.decode(comp, skip_special_tokens=True), text_with_special=tok.decode(comp, skip_special_tokens=False),
                        logprob_sum=round(float(lp.sum()), 4), mean_logprob=float(lp.mean()) if len(lp) else None,
                        mean_entropy=float(en.mean()) if len(en) else None, max_stop_prob=float(sp.max()) if len(sp) else None,
                        manifest_sha256=TASK['manifest_sha256'], session=TASK['session']))
    cat = {k: (np.concatenate(v) if offsets[-1] else np.zeros(0, {'token_ids': np.int32, 'logprob': np.float32}.get(k, np.float16)))
           for k, v in arrays.items()}
    cat['offsets'] = np.asarray(offsets, np.int64)
    arrays_sha = sha256_bytes(b''.join(cat[k].tobytes() for k in ('offsets', 'token_ids', 'logprob', 'entropy', 'stop_prob')))
    nl, he = -np.asarray(all_lp), np.asarray(all_ent)
    d = nl - he
    sanity = dict(tokens=int(len(d)), mean_neg_logprob=float(nl.mean()), mean_entropy=float(he.mean()), diff=float(d.mean()),
                  diff_se=float(d.std() / max(1, len(d)) ** 0.5))
    body = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in lines).encode()
    atomic_bytes(ROOT / 'out' / f'{seq:04d}.jsonl', body)
    npz_sha = None
    if jax.process_index() == 0:
      buf = io.BytesIO()
      np.savez_compressed(buf, **cat)
      atomic_bytes(ROOT / 'out' / f'{seq:04d}.npz', buf.getvalue())
      npz_sha = sha256_bytes(buf.getvalue())
    summary = dict(seq=seq, job_id=job['job_id'], lease=job['lease'], dataset=ds, indexes=job['indexes'], sha256=sha256_bytes(body),
                   arrays_sha256=arrays_sha, npz_sha256=npz_sha, bytes=len(body), seconds=round(elapsed, 1), sampling_sanity=sanity,
                   generated_tokens=int(offsets[-1]), truncated=sum(x['finish_reason'] == 'length' for x in lines), completed_at=time.time(),
                   worker=WORKER, process_index=jax.process_index(), hbm=hbm(jax), patch_version=BS.PATCH_VERSION)
    atomic(ROOT / 'out' / f'{seq:04d}.json', summary)
    done = progress.state['completed_questions'] + len(job['indexes'])
    progress.write(phase='JOB_DONE', completed_questions=done, jobs_done=progress.state['jobs_done'] + [job['job_id']], hbm_after_job=hbm(jax))
    print(f'EVAL_PROGRESS session={TASK["session"]} seq={seq} job={job["job_id"]} completed_questions={done} tokens={offsets[-1]} '
          f'seconds={elapsed:.0f} sanity_diff={sanity["diff"]:.4f}+-{sanity["diff_se"]:.4f}', flush=True)
    seq += 1


if __name__ == '__main__':
  try:
    main()
  except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    raise
