"""Code job kind of the base-eval worker (launcher/host/worker.py): e4b-codeforces-holdout-v1-provisional on Gemma 4 26B-A4B base.

Staged under <src>/proto/ from git at 9e3af44 (the commit of every E4B code row; sha256 from the manifest, checked in setup()):
the Codeforces eval (protocol.json, problems.jsonl, grade_code.py, aggregate_code.py, bwrap_status.sh, run_eval.sh), reward.py,
verify_code_targets.py and count_code_tests.py, the math eval's generate.py, shared_format.py and its prompt files; and the
holdout fixtures DB under <src>/fixtures/ (from the controller over SSH, never a bucket). Generation, part files and the bucket
are science/host/textgen.py's (staged with this suite).

Jobs (from base-eval/code/suite.py):
  gen    chunk c (protocol chunk rule: problem i is in chunk i % 8): textgen.gen, generate.py unmodified through the engine shim.
  grade  chunk c: the parts downloaded and sha256-checked and merged. When an earlier attempt already published the chunk
         (its create-once marker <out>/chunk-NN.json exists), the published files are what counts: downloaded and checked, no
         program runs. Otherwise the sandbox is checked (bubblewrap and its helpers present, then the protocol's own
         grade_code.py --selftest, which fails unless a broken sandbox is detected as one, and its judge versions must be the
         E4B rows' bubblewrap 0.6.1 / Python 3.10.12); then grade_code.py unmodified (8 workers, as the protocol) judges every
         program inside bubblewrap and uploads <out>/chunk-NN.<sha12>.jsonl.gz and then the marker (CHUNK_ALREADY_DONE when
         another attempt published first: then that one counts).
No code path here runs a generated program; grade_code.py never runs one outside bubblewrap (a sandbox failure is a grader
error, and a chunk with any grader error is not published).
"""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'science' / 'host'))
import textgen as tg  # noqa: E402

JobError = tg.JobError
KIND = 'code'
SCHEMA = 'e4b-codeforces-holdout-v1-provisional'
GRADE_CODE = 'experiments/open-r1-codeforces-sftrl/eval/grade_code.py'
STATUSES = ('passed', 'wrong_output', 'timeout', 'execution_error', 'no_program')
SANDBOX_TOOLS = ('bwrap', 'setpriv', 'timeout')
SANDBOX_FILES = ('/usr/bin/prlimit', '/usr/bin/python3', '/bin/sh')


def cpu_env():
  return dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_CHIPS='', TPU_VISIBLE_DEVICES='')


def sandbox_selftest(work):
  """The judge's sandbox works on this host, or JobError (and nothing is graded). Returns the judge versions it printed."""
  missing = [t for t in SANDBOX_TOOLS if shutil.which(t) is None] + [f for f in SANDBOX_FILES if not os.access(f, os.X_OK)]
  if missing:
    raise JobError(f'sandbox unavailable ({missing} missing): refusing to grade; programs never run unsandboxed')
  try:
    r = tg.run_group([tg.CFG['grade_python'], '-u', str(tg.proto_path(GRADE_CODE)), '--src', str(Path(tg.CFG['src']) / 'proto'),
                      '--selftest'], 900, cpu_env(), str(work))
  except subprocess.TimeoutExpired:
    raise JobError('judge self-test ran over 15 min: refusing to grade') from None
  ok = [x for x in r.stdout.splitlines() if x.startswith('JUDGE_SELFTEST ok ')]
  if r.returncode or not ok:
    raise JobError(f'judge self-test failed (rc {r.returncode}): {(r.stdout + r.stderr)[-600:]}; refusing to grade')
  judge = json.loads(ok[-1][len('JUDGE_SELFTEST ok '):])
  # the judged programs run under this host's bubblewrap and /usr/bin/python3: the E4B rows' versions, or no grading
  if judge != tg.CFG['judge_expected']:
    raise JobError(f'judge {judge} is not the E4B rows\' {tg.CFG["judge_expected"]}: refusing to grade (a person decides)')
  return judge


def graded_counts(gz_bytes):
  """Per source from a graded chunk file: problems, samples, passed, valid, truncated, per-status counts, answer-extraction
  failures (no_program: no program found in the completion), completion tokens."""
  per = {}
  for line in gzip.decompress(gz_bytes).decode().split('\n'):
    if not line.strip():
      continue
    r = json.loads(line)
    p = per.setdefault(r['source'], dict(problems=0, samples=0, passed=0, valid=0, truncated=0, extraction_failures=0,
                                         completion_tokens=0, statuses=dict.fromkeys(STATUSES, 0)))
    p['problems'] += 1
    for s in r['samples']:
      p['samples'] += 1
      p['passed'] += bool(s['passed'])
      p['valid'] += s['valid'] is True
      p['truncated'] += s['finish_reason'] == 'length'
      p['extraction_failures'] += s['status'] == 'no_program'
      p['completion_tokens'] += s['completion_tokens']
      if s['status'] not in STATUSES:
        raise JobError(f'{r["problem_id"]}: status {s["status"]!r} in a published chunk')
      p['statuses'][s['status']] += 1
  return per


def per_problem(gz_bytes):
  """{problem_id: [passed, valid, samples, truncated]} from a graded chunk file, as grade_code.summarize counts them."""
  out = {}
  for line in gzip.decompress(gz_bytes).decode().split('\n'):
    if line.strip():
      r = json.loads(line)
      out[r['problem_id']] = [sum(bool(s['passed']) for s in r['samples']), sum(s['valid'] is True for s in r['samples']),
                              len(r['samples']), sum(s['finish_reason'] == 'length' for s in r['samples'])]
  return out


def check_graded(gz_bytes, chunk_ids):
  recs = [json.loads(x) for x in gzip.decompress(gz_bytes).decode().split('\n') if x.strip()]
  if sorted(r['problem_id'] for r in recs) != sorted(chunk_ids) or len(recs) != len(chunk_ids):
    raise JobError('graded file does not hold exactly the chunk\'s problems')
  if any('problem' in r for r in recs):
    raise JobError('graded file carries problem text')


def setup(task, progress):
  tg.setup(task, progress, KIND)
  P = tg.PROTOCOL
  if P['schema'] != SCHEMA or P['chunks'] != tg.CFG['chunks'] or P['fixtures_sha256'] != tg.CFG['fixtures_sha256']:
    raise RuntimeError(f'protocol {P["schema"]} ({P["chunks"]} chunks) is not the manifest\'s')
  if tg.sha256_file(Path(tg.CFG['src']) / tg.CFG['fixtures_rel']) != P['fixtures_sha256']:
    raise RuntimeError('fixtures DB does not match the protocol fixtures_sha256')


def fetch_published(c, work):
  """The chunk's create-once marker and the samples file it names, from the bucket."""
  tg.gs_get(f'{tg.CFG["out_prefix"]}/chunk-{c:02d}.json', work / 'published.json')
  summ_bytes = (work / 'published.json').read_bytes()
  summ = json.loads(summ_bytes)
  tg.gs_get(f'{tg.CFG["out_prefix"]}/{summ["jsonl_gz"]}', work / 'published.jsonl.gz')
  return summ_bytes, summ, (work / 'published.jsonl.gz').read_bytes()


def grade(job, ctx):
  c = job['chunk']
  work = ctx['work']
  merged, _ = tg.merged_chunk(job, work)
  graded = work / 'graded'
  cfg = tg.CFG
  t0 = time.time()
  selftest = None
  # The marker is create-once and every grading under this output prefix judged the same create-once parts, so a chunk an
  # earlier attempt published (its result lost with its VM, say) is counted as published, without running the programs again.
  if tg.gs_exists(f'{cfg["out_prefix"]}/chunk-{c:02d}.json'):
    published = 'an earlier attempt'
    summ_bytes, summ, gz = fetch_published(c, work)
  else:
    selftest = sandbox_selftest(work)
    cmd = [cfg['grade_python'], '-u', str(tg.proto_path(GRADE_CODE)), '--raw-dir', str(work / 'raw'), '--graded-dir', str(graded),
           '--chunks', str(c), '--out-prefix', cfg['out_prefix'], '--label', cfg['label'], '--protocol', str(tg.proto_path(cfg['protocol_rel'])),
           '--src', str(Path(cfg['src']) / 'proto'), '--fixtures', str(Path(cfg['src']) / cfg['fixtures_rel']),
           '--problems', str(tg.proto_path(cfg['bench_rel'])), '--commit', cfg['commit'], '--checkpoint', cfg['checkpoint'],
           '--workers', str(cfg['grade_workers'])]
    try:
      r = tg.run_group(cmd, 4 * 3600, cpu_env(), str(work))
    except subprocess.TimeoutExpired:
      raise JobError(f'grade_code.py chunk {c} ran over 4 h') from None
    if r.returncode:
      raise JobError(f'grade_code.py chunk {c} rc {r.returncode}: {(r.stderr or r.stdout)[-800:]}')
    lines = r.stdout.splitlines()
    if any(x.startswith(f'CHUNK_GRADED {c} ') for x in lines):
      published = 'this attempt'
      summ_bytes = (graded / f'chunk-{c:02d}.json').read_bytes()   # the bytes uploaded as the marker
      summ = json.loads(summ_bytes)
      gz = (graded / summ['jsonl_gz']).read_bytes()
    elif any(x.startswith(f'CHUNK_ALREADY_DONE {c}:') for x in lines):
      published = 'an earlier attempt'   # another attempt published first; the create-once marker decides what counts
      summ_bytes, summ, gz = fetch_published(c, work)
    else:
      raise JobError(f'grade_code.py chunk {c} printed neither CHUNK_GRADED nor CHUNK_ALREADY_DONE: {r.stdout[-400:]}')
  digest = tg.sha256_bytes(gz)
  if (digest != summ['jsonl_gz_sha256'] or summ['jsonl_gz'] != f'chunk-{c:02d}.{digest[:12]}.jsonl.gz' or summ['chunk'] != c
      or summ['protocol_sha256'] != cfg['protocol_sha256'] or summ['label'] != cfg['label'] or summ['checkpoint'] != cfg['checkpoint']
      or summ['commit'] != cfg['commit'] or summ.get('grader_errors')):
    raise JobError(f'graded chunk {c} ({published}) does not match its summary, the protocol, the label, checkpoint or commit')
  if summ.get('judge') != cfg['judge_expected']:
    raise JobError(f'graded chunk {c} ({published}) was judged under {summ.get("judge")}, not the E4B rows\' {cfg["judge_expected"]}')
  ids = [tg.ROWS[i][1]['problem_id'] for i in tg.chunk_idxs(tg.ROWS, c, tg.PROTOCOL['chunks'])]
  check_graded(gz, ids)
  if summ.get('per_problem') != per_problem(gz):   # aggregate_code.py reads the marker's per-problem counts
    raise JobError(f'graded chunk {c} ({published}): marker per-problem counts differ from its samples file')
  keys = ('problems', 'samples', 'passed', 'valid', 'passed_and_valid', 'truncated', 'eos_appended', 'grader_errors', 'completion_tokens')
  return dict(op='grade', chunk=c, protocol_sha256=summ['protocol_sha256'], merged_sha256=tg.sha256_text(merged), jsonl_gz=summ['jsonl_gz'],
              jsonl_gz_sha256=digest, json_sha256=tg.sha256_bytes(summ_bytes), published=published, judge=summ.get('judge'),
              selftest_judge=selftest, commit=summ['commit'],
              checkpoint=summ['checkpoint'], statuses=summ['statuses'], grade_seconds=time.time() - t0, placement=cfg['placement'],
              # an adopted chunk was judged elsewhere: its grading packages are not this worker's to report (its judge is checked)
              versions=tg.versions('grade_versions') if published == 'this attempt' else None,
              **{k: summ.get(k, 0) for k in keys}, per_source=graded_counts(gz))


def run(job, ctx):
  return tg.run(job, ctx, KIND, grade)
