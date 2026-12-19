"""Science job kind of the base-eval worker (launcher/host/worker.py): e4b-science-gpqa-mmlupro-v1 on Gemma 4 26B-A4B base.

Staged under <src>/proto/ (sha256 from the manifest, checked in setup()), exactly where experiments/scp116k-science/
eval_science.py put them in the E4B hosts' clone of c2eeacf:
  experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json, benchmarks.jsonl   the built science protocol and rows (git-ignored
                                                                             in the repo; they reach the VM only in the SSH
                                                                             bundle and never go to a bucket)
  experiments/gemma4-e4b/openr1-sftrl/eval/generate.py, grade.py             at c2eeacf
  data/prompts/shared_format.py, shared_system_prompt.txt, chat_template.jinja   at c2eeacf

Jobs (from base-eval/science/suite.py):
  gen    chunk c, part j of J (protocol chunk rule: problem i is in chunk i % 16): textgen.gen, generate.py unmodified through
         the engine shim, the part uploaded redacted (problem text -> its sha256), create-once.
  grade  chunk c: the parts downloaded and sha256-checked, merged in benchmark order, then grade.py unmodified (grading venv:
         Math-Verify 0.9.0 / ANTLR 4.9.3, as the E4B grader) with --out-prefix this attempt's own <out>/grade-attempts/cNN-<lease>,
         where it uploads chunk-NN.jsonl.gz and then chunk-NN.json. Returns the attempt prefix, both files' sha256 and
         per-benchmark counts, answer-extraction failures included; finalize copies the collected attempt to <out>/final.
"""
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import textgen as tg  # noqa: E402

JobError = tg.JobError
KIND = 'science'
SCHEMA = 'e4b-science-gpqa-mmlupro-v1'


def extraction_failed(s):
  """No answer to grade: shared_format.extract_answer found no (or an empty) \\boxed{}. Grader timeouts and errors are
  counted apart (grade.py's reason field)."""
  reason = str(s.get('reason'))
  if reason == 'timeout' or reason.startswith('grader error'):
    return False
  pred = s.get('predicted')
  return pred is None or not str(pred).strip()


def scrub(text):
  """A diagnostic safe to send to the controller from grade.py's output: the GRADE_FAILED count or the last exception's type,
  never free text (which could quote a GPQA question or a completion repeating one)."""
  for x in reversed([x.strip() for x in (text or '').splitlines() if x.strip()]):
    m = (re.match(r'(GRADE_FAILED chunk \d+: \d+ grader errors)', x)
         or re.match(r'([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt))\b', x))
    if m:
      return m.group(1)
  return 'no recognised diagnostic line'


def records(gz_bytes):
  """The records of a graded file. Split on '\\n' only (json.dumps never writes one inside a string), not splitlines()."""
  return [json.loads(x) for x in gzip.decompress(gz_bytes).decode().split('\n') if x.strip()]


def graded_counts(gz_bytes):
  """Per benchmark (the row's source) from a graded chunk-NN.jsonl.gz: problems, samples, correct, valid, truncated,
  extraction failures, grader timeouts, completion tokens."""
  per = {}
  for r in records(gz_bytes):
    p = per.setdefault(r['source'], dict(problems=0, samples=0, correct=0, valid=0, truncated=0, extraction_failures=0, timeouts=0,
                                         completion_tokens=0))
    p['problems'] += 1
    for s in r['samples']:
      p['samples'] += 1
      p['correct'] += bool(s['correct'])
      p['valid'] += bool(s['valid'])
      p['truncated'] += s['finish_reason'] == 'length'
      p['extraction_failures'] += extraction_failed(s)
      p['timeouts'] += str(s.get('reason')) == 'timeout'
      p['completion_tokens'] += s['completion_tokens']
  return per


def check_graded(gz_bytes, chunk_ids):
  """The graded file holds exactly the chunk's problems, in order, no problem text, and no raw line-separator character (the
  pinned AGGREGATE reads it with splitlines())."""
  if any(ch in gzip.decompress(gz_bytes).decode() for ch in tg.SEPARATORS):
    raise JobError('a raw line-separator character in a graded file (the E4B AGGREGATE would split its record)')
  recs = records(gz_bytes)
  if [r['problem_id'] for r in recs] != chunk_ids:
    raise JobError('graded file does not hold exactly the chunk\'s problems')
  if any('problem' in r for r in recs):
    raise JobError('graded file carries problem text')


def escaped_graded(gz_bytes, summ):
  """(gz, summary JSON bytes, count) with every raw U+0085/U+2028/U+2029 in the graded JSONL written as its JSON escape: grade.py
  writes completions with ensure_ascii=False, and the pinned AGGREGATE's splitlines() would split such a record. The decoded
  records are unchanged; only the file bytes and the summary's jsonl_gz_sha256 change (gzip mtime 0, as grade.py)."""
  text = gzip.decompress(gz_bytes).decode()
  n = sum(text.count(ch) for ch in tg.SEPARATORS)
  out = gzip.compress(tg.escape_separators(text).encode(), mtime=0)
  if records(out) != records(gz_bytes):
    raise JobError('escaping line separators changed the graded records')
  return out, json.dumps(dict(summ, jsonl_gz_sha256=tg.sha256_bytes(out), separators_escaped=n)).encode(), n


def setup(task, progress):
  tg.setup(task, progress, KIND)
  if tg.PROTOCOL['schema'] != SCHEMA or tg.PROTOCOL['chunks'] != tg.CFG['chunks']:
    raise RuntimeError(f'protocol {tg.PROTOCOL["schema"]} with {tg.PROTOCOL["chunks"]} chunks is not the manifest\'s')


def attempt_prefix(c, lease):
  """This grade attempt's own output prefix (suite.attempt_prefix): finalize copies only the collected attempt to <out>/final."""
  return f'{tg.CFG["out_prefix"]}/grade-attempts/c{c:02d}-{lease}'


def grade(job, ctx):
  c = job['chunk']
  work = ctx['work']
  merged, _ = tg.merged_chunk(job, work)
  graded = work / 'graded'
  attempt = attempt_prefix(c, job['lease'])
  cmd = [tg.CFG['grade_python'], '-u', str(tg.proto_path(f'{tg.GEN_EVAL}/grade.py')), '--raw-dir', str(work / 'raw'),
         '--graded-dir', str(graded), '--chunks', str(c), '--out-prefix', attempt, '--label', tg.CFG['label'],
         '--protocol', str(tg.proto_path(tg.CFG['protocol_rel'])), '--src', str(Path(tg.CFG['src']) / 'proto')]
  env = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_CHIPS='', TPU_VISIBLE_DEVICES='')
  t0 = time.time()
  try:
    r = tg.run_group(cmd, 4 * 3600, env, str(work))
  except subprocess.TimeoutExpired as e:
    (work / 'grade.log').write_text(str(e.stdout or '') + str(e.stderr or ''))
    raise JobError(f'grade.py chunk {c} ran over 4 h (output in {work}/grade.log on the VM)') from None
  if r.returncode:   # the full output stays on this VM (the work dir is kept after a failed job); the controller gets a scrubbed line
    (work / 'grade.log').write_text((r.stdout or '') + (r.stderr or ''))
    raise JobError(f'grade.py chunk {c} rc {r.returncode}: {scrub(r.stderr or r.stdout)} (full output in {work}/grade.log on the VM)')
  summ_bytes = (graded / f'chunk-{c:02d}.json').read_bytes()   # the bytes grade.py uploaded to the attempt prefix
  summ = json.loads(summ_bytes)
  gz = (graded / f'chunk-{c:02d}.jsonl.gz').read_bytes()
  if (tg.sha256_bytes(gz) != summ['jsonl_gz_sha256'] or summ['protocol_sha256'] != tg.CFG['protocol_sha256'] or summ['chunk'] != c
      or summ['label'] != tg.CFG['label']):
    raise JobError(f'graded chunk {c} does not match its summary, the protocol or the label')
  escaped = 0
  if any(ch in gzip.decompress(gz).decode() for ch in tg.SEPARATORS):
    # rare: a completion holds U+0085/U+2028/U+2029. The escaped copy (same records) goes create-once to <attempt>/escaped/,
    # and that is the copy this result names, so finalize aggregates it
    gz, summ_bytes, escaped = escaped_graded(gz, summ)
    summ = json.loads(summ_bytes)
    attempt = f'{attempt}/escaped'
    (work / 'escaped').mkdir()
    for name, data in ((f'chunk-{c:02d}.jsonl.gz', gz), (f'chunk-{c:02d}.json', summ_bytes)):   # samples before the summary
      (work / 'escaped' / name).write_bytes(data)
      if not tg.gs_create(work / 'escaped' / name, f'{attempt}/{name}'):
        tg.gs_get(f'{attempt}/{name}', work / 'escaped' / 'existing')
        if tg.sha256_file(work / 'escaped' / 'existing') != tg.sha256_bytes(data):
          raise JobError(f'{attempt}/{name} already exists with other contents')
  ids = [tg.ROWS[i][1]['problem_id'] for i in tg.chunk_idxs(tg.ROWS, c, tg.PROTOCOL['chunks'])]
  check_graded(gz, ids)
  keys = ('problems', 'samples', 'correct', 'valid', 'correct_and_valid', 'truncated', 'eos_appended', 'timeouts', 'grader_errors',
          'completion_tokens')
  return dict(op='grade', chunk=c, protocol_sha256=summ['protocol_sha256'], merged_sha256=tg.sha256_text(merged),
              attempt_prefix=attempt, json_sha256=tg.sha256_bytes(summ_bytes), separators_escaped=escaped,
              jsonl_gz_sha256=summ['jsonl_gz_sha256'], grade_seconds=time.time() - t0, placement=tg.CFG['placement'],
              versions=tg.versions('grade_versions'), **{k: summ.get(k, 0) for k in keys}, per_source=graded_counts(gz))


def run(job, ctx):
  return tg.run(job, ctx, KIND, grade)
