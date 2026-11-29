"""Grade generated Codeforces chunks against the official tests and upload them (MaxText runtime venv; eval/protocol.json).

Per sample, the rule of experiments/open-r1-codeforces-sftrl/reward.py (the RL reward): the program is the single ```python
block inside <answer> when the shared format is valid, else the last fenced block after the last </think>; verify_code_targets.judge
runs it in the bubblewrap sandbox on every official case and stops at the first failure. Each sample gets a status: passed,
wrong_output, timeout, execution_error or no_program. Samples are graded in a spawned process pool under a hard deadline
(eval/protocol.json "grader"); a sample the grader cannot finish leaves its chunk not done.
Per chunk, as eval/grade.py but content-addressed: <out>/chunk-NN.<sha12>.jsonl.gz (every sample with its grade; sha12 of its
bytes), then <out>/chunk-NN.json (counts, naming that file), uploaded create-once (--if-generation-match=0), whose presence
marks the chunk done. Two attempts grading the same chunk cannot overwrite each other: the first marker wins and names its own
samples file; the other attempt reports CHUNK_ALREADY_DONE. Each summary records the commit and checkpoint it was made with.
Before the marker: the raw chunk must hold exactly the chunk's problems (problems.jsonl idx % chunks), each with samples
0..n-1 (else the raw file is set aside so a retry generates it again), and the sandbox must still pass a known program.
The judge scores any nonzero exit as execution_error; eval/bwrap_status.sh, put in front of the judge's bwrap, records a run
in which bubblewrap reported no exit code (the sandbox itself failed), and that sample becomes a grader error instead.
--selftest checks the sandbox, the failure record and the judge on five tiny programs and exits.
"""
import argparse
import atexit
import collections
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

STATUSES = ('passed', 'wrong_output', 'timeout', 'execution_error', 'no_program')
GRADER_FAILURES = ('grader_error', 'grader_timeout')
SAMPLE_SECONDS, CASE_SECONDS, SLACK_SECONDS = 10.0, 4.5, 120.0   # judge: 4 s wall per case plus sandbox start
_reward = None


def load_reward(src, tmp_root=None):
  """reward.py of the clone at src (it puts data/prompts and openthoughts3-test-coverage on sys.path itself), with the judge's
  bwrap run through eval/bwrap_status.sh and a sandbox-failure log for this process (under tmp_root, which grade_all removes)."""
  global _reward
  if _reward is None:
    os.environ.update(JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
    tmp = tempfile.mkdtemp(prefix='cf-judge-', dir=tmp_root)
    if tmp_root is None:   # this process's own (pool workers' go with tmp_root)
      atexit.register(shutil.rmtree, tmp, True)
    os.environ['JUDGE_SANDBOX_LOG'] = str(Path(tmp) / 'sandbox-failures.log')
    sys.path.insert(0, f'{src}/experiments/open-r1-codeforces-sftrl')
    import reward  # pylint: disable=import-outside-toplevel
    import verify_code_targets  # pylint: disable=import-outside-toplevel  (on sys.path once reward is imported)
    if verify_code_targets.ISOLATION[0] != 'bwrap':
      raise RuntimeError(f'unexpected judge sandbox command {verify_code_targets.ISOLATION[:2]}')
    # setpriv --pdeathsig: when a pool worker is killed (grader deadline), the wrapper shell dies with it, and bwrap
    # (--die-with-parent) ends the sandbox; without it the shell would outlive the worker and keep the sandbox alive
    verify_code_targets.ISOLATION[0:1] = ['setpriv', '--pdeathsig', 'KILL', '/bin/sh',
                                          f'{src}/experiments/open-r1-codeforces-sftrl/eval/bwrap_status.sh']
    _reward = reward
  return _reward


def sandbox_failures():
  log = Path(os.environ['JUDGE_SANDBOX_LOG'])
  return log.read_text().count('\n') if log.exists() else 0


def judged(reward, program, fixtures):
  """reward.judge, or ('sandbox_failure', checked) when bubblewrap failed during it (this process's log grew)."""
  before = sandbox_failures()
  status, checked = reward.judge(program, fixtures)
  for f in Path(os.environ['JUDGE_SANDBOX_LOG']).parent.glob('*.status.*'):   # left by wrappers the judge's timeout killed
    f.unlink(missing_ok=True)
  return ('sandbox_failure', checked) if sandbox_failures() != before else (status, checked)


def extract(completion, reward):
  """(program, parsed, source): reward.grade's choice of program, with where it came from ('answer', 'fence' or None)."""
  parsed = reward.fmt.parse(completion, kind='python')
  if parsed.valid:
    return parsed.result, parsed, 'answer'
  blocks = reward.FENCE.findall(completion.rsplit('</think>', 1)[-1])
  return (blocks[-1], parsed, 'fence') if blocks else ('', parsed, None)


def grade_one(completion, problem_id, database):
  """One sample in a pool worker: status, format validity and how many official cases ran."""
  reward = _reward
  program, parsed, source = extract(completion, reward)
  out = dict(valid=bool(parsed.valid), reason=parsed.reason, checked=0)
  if not program.strip():
    return dict(out, status='no_program', program_source=None)
  fixtures = reward.fixtures(database, problem_id)
  status, checked = judged(reward, program, fixtures)
  if status == 'sandbox_failure':
    return dict(out, status='grader_error', reason='bubblewrap reported no exit code (sandbox failure)', checked=checked)
  if status not in STATUSES[:4]:
    raise RuntimeError(f'unexpected judge status {status}')
  return dict(out, status=status, program_source=source, checked=checked, cases=len(fixtures))


def deadline_seconds(cases, workers):
  """Hard deadline for one chunk: list scheduling finishes within sum / workers + the largest bound."""
  bounds = [SAMPLE_SECONDS + CASE_SECONDS * c for c in cases]
  return sum(bounds) / workers + max(bounds, default=0.0) + SLACK_SECONDS


def grade_all(items, database, src, workers, case_counts):
  """items: [(completion, problem_id)] -> one grade dict per item, in order."""
  if not items:
    return []
  tmp_root = tempfile.mkdtemp(prefix='cf-judge-pool-')
  pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                                initializer=load_reward, initargs=(src, tmp_root))
  futures = [pool.submit(grade_one, text, pid, database) for text, pid in items]
  deadline = time.monotonic() + deadline_seconds([case_counts[pid] for _, pid in items], workers)
  grades, stuck = [], False
  for f in futures:
    try:
      grades.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
    except concurrent.futures.TimeoutError:
      stuck = True
      grades.append(dict(status='grader_timeout', valid=None, reason='grader deadline', checked=None))
    except Exception as e:  # pylint: disable=broad-except
      grades.append(dict(status='grader_error', valid=None, reason=f'{type(e).__name__}: {e}'[:300], checked=None))
  if stuck:   # bwrap --die-with-parent: killing a worker ends its sandboxed program too
    for p in list(getattr(pool, '_processes', {}).values()):
      p.kill()
  pool.shutdown(wait=not stuck, cancel_futures=True)
  shutil.rmtree(tmp_root, ignore_errors=True)
  return grades


def case_counts(database):
  db = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
  try:
    return dict(db.execute('SELECT id, cases FROM fixtures'))
  finally:
    db.close()


def judge_versions():
  def first_line(cmd):
    try:
      r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
      return (r.stdout or r.stderr).strip().splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError) as e:
      return f'unavailable: {type(e).__name__}'
  return dict(python=first_line(['/usr/bin/python3', '--version']), bwrap=first_line(['bwrap', '--version']))


def upload(local, remote):
  if remote.startswith('gs://'):
    subprocess.run(['gcloud', 'storage', 'cp', '-q', str(local), remote], check=True, timeout=600)
  else:   # a local output directory (tests, or a bucket-free run)
    Path(remote).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, remote)


def summarize(recs, grades_by_sample):
  """Counts for one chunk; recs are generate.py records whose samples already carry their grades."""
  n, statuses, reasons = collections.Counter(), collections.Counter(), collections.Counter()
  per_problem = {}
  for r in recs:
    pp = per_problem.setdefault(r['problem_id'], [0, 0, 0, 0])   # passed, valid, samples, truncated
    for s in r['samples']:
      statuses[s['status']] += 1
      n['samples'] += 1
      n['passed'] += s['passed']
      n['valid'] += s['valid'] is True
      n['passed_and_valid'] += s['passed'] and s['valid'] is True
      n['truncated'] += s['finish_reason'] == 'length'
      n['eos_appended'] += bool(s.get('eos_appended'))
      n['completion_tokens'] += s['completion_tokens']
      n['grader_errors'] += s['status'] in GRADER_FAILURES
      if s['valid'] is False:
        reasons[str(s['reason'])[:80]] += 1
      pp[0] += s['passed']; pp[1] += s['valid'] is True; pp[2] += 1; pp[3] += s['finish_reason'] == 'length'
  assert n['samples'] == grades_by_sample
  return n, {k: statuses.get(k, 0) for k in STATUSES + GRADER_FAILURES}, per_problem, reasons


def chunk_problems(problems, chunks, c):
  """{problem_id: (idx, n)} the protocol puts in chunk c."""
  return {r['problem_id']: (r['idx'], r['n']) for r in problems if r['idx'] % chunks == c}


def check_raw(recs, expected):
  """Why the generated records are not exactly the chunk's problems with n samples each, or None."""
  got = [r['problem_id'] for r in recs]
  if len(got) != len(set(got)) or set(got) != set(expected):
    return f'problems {sorted(set(got) ^ set(expected))[:5]} missing or extra (or repeated)'
  bad = [r['problem_id'] for r in recs if r['idx'] != expected[r['problem_id']][0]
         or [s.get('sample') for s in r['samples']] != list(range(expected[r['problem_id']][1]))]
  if bad:
    return f'wrong idx or samples (not 0..n-1) for {bad[:5]}'
  types = dict(text=str, finish_reason=str, completion_tokens=int, eos_appended=bool)
  bad = [r['problem_id'] for r in recs for s in r['samples'] if any(not isinstance(s.get(k), t) for k, t in types.items())]
  return f'samples without {sorted(types)} for {bad[:5]}' if bad else None


def sandbox_ok(reward):
  """A known program still passes in the sandbox (run after grading, before the done marker)."""
  return judged(reward, SELFTEST[0][0], [('3 4\n', '7\n')])[0] == 'passed'


def publish_marker(local, remote):
  """Upload the done marker only if no object has that name yet. True: uploaded; False: another attempt's marker is there."""
  if not remote.startswith('gs://'):
    try:
      with open(remote, 'xb') as f:   # create-once, as the bucket precondition
        f.write(Path(local).read_bytes())
      return True
    except FileExistsError:
      return False
  r = subprocess.run(['gcloud', 'storage', 'cp', '-q', '--if-generation-match=0', str(local), remote], capture_output=True, text=True,
                     timeout=600, check=False)
  if r.returncode == 0:
    return True
  err = (r.stderr or '').lower()
  if '412' in err or 'precondition' in err:
    return False
  raise RuntimeError(f'marker upload failed: {(r.stderr or "")[-400:]}')


def marker_exists(remote):
  """Whether the chunk's done marker is already in the output (another attempt finished the chunk). A failed check that is
  not a plain 'no such object' raises: it is not evidence either way."""
  if not remote.startswith('gs://'):
    return Path(remote).exists()
  r = subprocess.run(['gcloud', 'storage', 'ls', remote], capture_output=True, text=True, timeout=300, check=False)
  if r.returncode == 0:
    return True
  if 'matched no objects' in (r.stderr or '').lower():
    return False
  raise RuntimeError(f'cannot tell whether {remote} exists: {(r.stderr or "")[-300:]}')


def grade_chunk(c, args, counts, protocol_sha, versions, problems, chunks):
  raw = Path(args.raw_dir) / f'chunk-{c:02d}.raw.jsonl'
  try:
    recs = [json.loads(line) for line in raw.read_text().split('\n') if line.strip()]   # not splitlines(): U+2028 is not a record end
    why = check_raw(recs, chunk_problems(problems, chunks, c))
  except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
    why = f'unreadable: {type(e).__name__}: {e}'[:300]
  if why:   # a generator fault, not a grading one: remove the raw file so the next attempt generates the chunk again
    raw.rename(raw.with_name(raw.name + f'.bad-{int(time.time())}'))
    raise SystemExit(f'GRADE_FAILED chunk {c}: generated chunk is malformed: {why}')
  missing = sorted({r['problem_id'] for r in recs} - set(counts))
  if missing:
    raise SystemExit(f'GRADE_FAILED chunk {c}: no fixtures for {missing[:5]}')
  flat = [(r, s) for r in recs for s in r['samples']]
  t0 = time.time()
  grades = grade_all([(s['text'], r['problem_id']) for r, s in flat], args.fixtures, args.src, args.workers, counts)
  for (r, s), g in zip(flat, grades):
    passed = g['status'] == 'passed'
    s.update(status=g['status'], passed=passed, valid=g['valid'], reason=g['reason'], program_source=g.get('program_source'),
             checked=g['checked'], cases=counts[r['problem_id']], reward=0.8 * passed + 0.2 * bool(g['valid']))
  n, statuses, per_problem, reasons = summarize(recs, len(flat))
  if n['grader_errors']:   # do not mark the chunk done: a later attempt grades it again
    bad = [s['reason'] for _, s in flat if s['status'] in GRADER_FAILURES][:2]
    raise SystemExit(f'GRADE_FAILED chunk {c}: {n["grader_errors"]} samples not graded ({statuses}), e.g. {bad}')
  if not sandbox_ok(load_reward(args.src)):
    raise SystemExit(f'GRADE_FAILED chunk {c}: the sandbox no longer passes a known program; execution_error results are suspect')
  body = gzip.compress(('\n'.join(json.dumps(r, ensure_ascii=False) for r in recs) + '\n').encode(), mtime=0)
  digest = hashlib.sha256(body).hexdigest()
  graded = Path(args.graded_dir)
  gz = graded / f'chunk-{c:02d}.{digest[:12]}.jsonl.gz'
  gz.write_bytes(body)
  summary = dict(label=args.label, chunk=c, problems=len(recs), protocol_sha256=protocol_sha, commit=args.commit,
                 checkpoint=args.checkpoint, jsonl_gz=gz.name, jsonl_gz_sha256=digest, grade_seconds=round(time.time() - t0),
                 workers=args.workers,
                 judge=versions, **n, statuses=statuses, per_problem=per_problem, invalid_reasons=dict(reasons.most_common(12)),
                 at=time.time())
  js = graded / f'chunk-{c:02d}.json'
  js.write_text(json.dumps(summary))
  marker = f'{args.out_prefix}/chunk-{c:02d}.json'
  published = False
  if not marker_exists(marker):   # saves the samples upload in the common case; the create-once marker decides
    upload(gz, f'{args.out_prefix}/{gz.name}')
    published = publish_marker(js, marker)   # last: marks the chunk done
  if not published:
    print(f'CHUNK_ALREADY_DONE {c}: another attempt published it; this grading stays local in {graded}', flush=True)
    return summary
  print(f'CHUNK_GRADED {c} samples={n["samples"]} passed={n["passed"]} valid={n["valid"]} truncated={n["truncated"]} '
        + ' '.join(f'{k}={v}' for k, v in statuses.items() if k in STATUSES), flush=True)
  return summary


SELFTEST = (   # (program, expected status); a busy loop hits the 3 s CPU limit (SIGXCPU) before the 4 s wall timeout
    ('a, b = map(int, input().split())\nprint(a + b)', 'passed'),
    ('print(0)', 'wrong_output'),
    ('raise SystemExit(1)', 'execution_error'),
    ('while True:\n    pass', 'execution_error'),
    ('import time\ntime.sleep(60)', 'timeout'),
)


def selftest(src, workers=5):
  """The sandbox and the judge work on this host: a pass, a wrong answer, a crash, a CPU-bound loop and a wall timeout."""
  reward = load_reward(src)
  import verify_code_targets  # pylint: disable=import-outside-toplevel  (on sys.path once reward is imported)
  subprocess.run([*verify_code_targets.ISOLATION, '/usr/bin/true'], check=True, timeout=60)
  cases = [('3 4\n', '7\n'), ('10 -2\n', '8\n')]
  with concurrent.futures.ThreadPoolExecutor(workers) as ex:
    got = list(ex.map(lambda p: reward.judge(p, cases)[0], [p for p, _ in SELFTEST]))
  bad = [(want, status) for (_, want), status in zip(SELFTEST, got) if want != status]
  if sandbox_failures():
    bad.append(('no sandbox failure', f'{sandbox_failures()} logged'))
  # a sandbox bwrap cannot set up must be logged as a sandbox failure, not left to look like the program's exit
  broken = [*verify_code_targets.ISOLATION, '--ro-bind', '/nonexistent-cf-judge-path', '/x', '/usr/bin/true']
  if subprocess.run(broken, capture_output=True, timeout=60, check=False).returncode == 0 or sandbox_failures() != 1:
    bad.append(('broken sandbox logged', f'{sandbox_failures()} logged'))
  shutil.rmtree(Path(os.environ['JUDGE_SANDBOX_LOG']).parent, ignore_errors=True)   # status files of the timed-out program
  if bad:
    raise SystemExit(f'JUDGE_SELFTEST_FAILED (expected, got): {bad}')
  print('JUDGE_SELFTEST ok ' + json.dumps(judge_versions()), flush=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--src', required=True)
  ap.add_argument('--selftest', action='store_true')
  ap.add_argument('--raw-dir')
  ap.add_argument('--graded-dir')
  ap.add_argument('--chunks')
  ap.add_argument('--out-prefix')
  ap.add_argument('--label')
  ap.add_argument('--protocol')
  ap.add_argument('--fixtures')
  ap.add_argument('--problems')
  ap.add_argument('--commit', help='the commit of the code that generated and grades this chunk (recorded)')
  ap.add_argument('--checkpoint', help='the checkpoint the samples were generated from (recorded)')
  ap.add_argument('--workers', type=int, default=8)
  args = ap.parse_args()
  if args.selftest:
    selftest(args.src)
    return
  for k in ('raw_dir', 'graded_dir', 'chunks', 'out_prefix', 'label', 'protocol', 'fixtures', 'problems', 'commit', 'checkpoint'):
    if not getattr(args, k):
      ap.error(f'--{k.replace("_", "-")} is required')
  protocol = Path(args.protocol).read_bytes()
  P = json.loads(protocol)
  if hashlib.sha256(Path(args.fixtures).read_bytes()).hexdigest() != P['fixtures_sha256']:
    raise SystemExit(f'GRADE_FAILED {args.fixtures} does not match fixtures_sha256')
  if hashlib.sha256(Path(args.problems).read_bytes()).hexdigest() != P['benchmarks_sha256']:
    raise SystemExit(f'GRADE_FAILED {args.problems} does not match benchmarks_sha256')
  problems = [json.loads(line) for line in Path(args.problems).read_text().split('\n') if line.strip()]
  Path(args.graded_dir).mkdir(parents=True, exist_ok=True)
  counts, versions = case_counts(args.fixtures), judge_versions()
  for c in [int(x) for x in args.chunks.split(',') if x]:
    grade_chunk(c, args, counts, hashlib.sha256(protocol).hexdigest(), versions, problems, P['chunks'])


# spawned workers import this file as __mp_main__: only the definitions above may run there (eval/grade.py, 2026-11-15)
if __name__ == '__main__':
  main()
