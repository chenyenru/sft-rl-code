"""Grade generated chunks and upload them (MaxText runtime venv: Math-Verify 0.9.0 on ANTLR 4.9.3, as the RL reward).

shared_format.grade_math per sample in spawned CPU workers (Math-Verify's limits are signal-based and sympy can hang; a sample
unfinished at the deadline is recorded as a timeout and counted wrong). Per chunk: <out>/chunk-NN.jsonl.gz (every sample with its
grade), then <out>/chunk-NN.json (counts), whose presence marks the chunk done.
"""
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

WORKERS, SECONDS_PER_ITEM = 32, 30.0


def grade_all(texts, golds):
  os.environ.update(JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  pool = concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context('spawn'),
                                                initializer=fmt.init_grading_worker)
  futures = [pool.submit(fmt.grade_math, t, g) for t, g in zip(texts, golds)]
  deadline = time.monotonic() + SECONDS_PER_ITEM * (len(futures) / WORKERS + 1)
  grades, stuck = [], False
  for f in futures:
    try:
      grades.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
    except concurrent.futures.TimeoutError:
      stuck = True
      grades.append(dict(reward=0.0, correct=False, valid=None, reason='timeout', predicted=None))
    except Exception as e:  # pylint: disable=broad-except
      grades.append(dict(reward=0.0, correct=False, valid=None, reason=f'grader error: {type(e).__name__}: {e}'[:300], predicted=None))
  if stuck:
    for p in list(getattr(pool, '_processes', {}).values()):
      p.kill()
  pool.shutdown(wait=not stuck, cancel_futures=True)
  return grades


def upload(local, remote):
  subprocess.run(['gcloud', 'storage', 'cp', '-q', str(local), remote], check=True, timeout=600)


def main():
  global fmt
  ap = argparse.ArgumentParser()
  ap.add_argument('--raw-dir', required=True)
  ap.add_argument('--graded-dir', required=True)
  ap.add_argument('--chunks', required=True)
  ap.add_argument('--out-prefix', required=True)
  ap.add_argument('--label', required=True)
  ap.add_argument('--protocol', required=True)
  ap.add_argument('--src', required=True)
  args = ap.parse_args()
  sys.path.insert(0, f'{args.src}/data/prompts')
  import shared_format as fmt  # noqa: E402  (grade_all's workers import it again from the inherited sys.path)
  PROTOCOL_SHA = hashlib.sha256(Path(args.protocol).read_bytes()).hexdigest()
  graded_dir = Path(args.graded_dir)
  graded_dir.mkdir(parents=True, exist_ok=True)
  for c in [int(x) for x in args.chunks.split(',') if x]:
    raw = Path(args.raw_dir) / f'chunk-{c:02d}.raw.jsonl'
    recs = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
    flat = [(r, s) for r in recs for s in r['samples']]
    t0 = time.time()
    grades = grade_all([s['text'] for _, s in flat], [[r['answer']] for r, _ in flat])
    n = collections.Counter()
    per_problem, per_source, reasons = {}, {}, collections.Counter()
    for (r, s), g in zip(flat, grades):
      s.update(correct=bool(g['correct']), valid=bool(g['valid']), reason=g['reason'], predicted=g['predicted'], reward=g['reward'])
      n['samples'] += 1
      n['correct'] += s['correct']
      n['valid'] += s['valid']
      n['correct_and_valid'] += s['correct'] and s['valid']
      n['truncated'] += s['finish_reason'] == 'length'
      n['eos_appended'] += s['eos_appended']
      n['timeouts'] += g['reason'] == 'timeout'
      n['grader_errors'] += str(g['reason']).startswith('grader error')
      n['completion_tokens'] += s['completion_tokens']
      if not s['valid']:
        reasons[str(g['reason'])[:80]] += 1
      pp = per_problem.setdefault(r['problem_id'], [0, 0, 0])
      pp[0] += s['correct']; pp[1] += s['valid']; pp[2] += 1
      ps = per_source.setdefault(r['source'], dict(problems=0, samples=0, correct=0, valid=0, truncated=0, completion_tokens=0))
      ps['samples'] += 1; ps['correct'] += s['correct']; ps['valid'] += s['valid']
      ps['truncated'] += s['finish_reason'] == 'length'; ps['completion_tokens'] += s['completion_tokens']
    for r in recs:
      per_source[r['source']]['problems'] += 1
    body = gzip.compress(('\n'.join(json.dumps(r, ensure_ascii=False) for r in recs) + '\n').encode(), mtime=0)
    gz = graded_dir / f'chunk-{c:02d}.jsonl.gz'
    gz.write_bytes(body)
    summary = dict(label=args.label, chunk=c, problems=len(recs), protocol_sha256=PROTOCOL_SHA, jsonl_gz_sha256=hashlib.sha256(body).hexdigest(),
                   grade_seconds=round(time.time() - t0), **n, per_problem=per_problem, per_source=per_source,
                   invalid_reasons=dict(reasons.most_common(12)), at=time.time())
    js = graded_dir / f'chunk-{c:02d}.json'
    if n['grader_errors']:   # do not mark the chunk done: a later attempt grades it again
      raise SystemExit(f'GRADE_FAILED chunk {c}: {n["grader_errors"]} grader errors, e.g. {reasons.most_common(1)}')
    js.write_text(json.dumps(summary))
    upload(gz, f'{args.out_prefix}/chunk-{c:02d}.jsonl.gz')
    upload(js, f'{args.out_prefix}/chunk-{c:02d}.json')   # last: marks the chunk done
    print(f'CHUNK_GRADED {c} samples={n["samples"]} correct={n["correct"]} valid={n["valid"]} truncated={n["truncated"]} '
          f'timeouts={n["timeouts"]}', flush=True)


# spawned grading workers import this file as __mp_main__: only the definitions above may run there (2026-11-15: without
# the guard every worker re-ran the script, tried to start its own pool and died, so every sample was a grader error)
if __name__ == '__main__':
  main()
