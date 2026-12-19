"""Math job kind of the base-eval worker (launcher/host/worker.py): the E4B math protocol on Gemma 4 26B-A4B base.

The protocol files are staged byte for byte under <src>/proto/ (their sha256 come from the launcher and are checked in setup()):
  experiments/gemma4-e4b/openr1-sftrl/eval/{protocol.json,benchmarks.jsonl,generate.py,grade.py,aggregate.py}
  data/prompts/{shared_format.py,shared_system_prompt.txt,chat_template.jinja}

Jobs (from base-eval/math/suite.py):
  gen    chunk c, part j of J: the chunk's problems at positions j, j+J, ... (protocol chunk rule: problem i is in chunk i % 20).
         generate.py runs unmodified in this process (runpy), with --problems a file of those benchmarks.jsonl lines (bytes
         unchanged), so its prompt, SamplingParams and output records are the protocol's. Its LLM(...) call goes through a shim
         that checks every argument against protocol.json, changes only tensor_parallel_size (and max_num_seqs after an
         out-of-memory start), and keeps one engine for all jobs of this process. The part file goes create-once to
         <out>/raw/chunk-NN.part-J-of-K.raw.jsonl in this region's bucket; an object already there (an earlier attempt) is
         used instead of generating again.
  grade  chunk c: downloads the chunk's parts, checks their sha256, merges them in benchmarks.jsonl order into the file
         generate.py would have written for the whole chunk, and runs grade.py unmodified (grading venv), which uploads
         chunk-NN.jsonl.gz and then chunk-NN.json under this attempt's own prefix <out>/graded/<job_id>-<lease>/. Returns
         their sha256 and per-benchmark counts (with answer-extraction failures); finalize.py copies the collected attempt.

Every bucket operation runs here, on the VM, against gs://rebecca_europe_west4 only, after checking that the VM's zone is
europe-west4-a. JobError: a job failure the worker reports and survives (the engine stays loaded); any other exception
stops the worker.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import urllib.request

ZONE, BUCKET = 'europe-west4-a', 'rebecca_europe_west4'
EVAL = 'experiments/gemma4-e4b/openr1-sftrl/eval'
PREFIX = {'aime26': 'aime26', 'math500': 'math500', 'gsm8kp': 'gsm8k_platinum', 'omega500': 'omega500'}   # as aggregate.py


class JobError(Exception):
  """A failed job; the worker writes it into the job's result and takes the next job."""


# --------------------------------------------------------------------------------------------- pure helpers (tested on CPU)
def sha256_bytes(b):
  return hashlib.sha256(b).hexdigest()


def sha256_file(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for b in iter(lambda: f.read(1 << 22), b''):
      h.update(b)
  return h.hexdigest()


def load_rows(path):
  """benchmarks.jsonl as (raw line bytes, parsed row) in file order; idx must be 0..N-1 in order."""
  raw = Path(path).read_bytes().split(b'\n')
  if raw and raw[-1] == b'':
    raw = raw[:-1]
  rows = [(line + b'\n', json.loads(line)) for line in raw]
  assert [r['idx'] for _, r in rows] == list(range(len(rows))), 'benchmarks.jsonl idx is not 0..N-1 in order'
  return rows


def chunk_idxs(rows, c, chunks):
  return [r['idx'] for _, r in rows if r['idx'] % chunks == c]


def part_idxs(rows, c, j, parts, chunks):
  """Part j of `parts` of chunk c: the chunk's problems at positions j, j+parts, ... (in benchmarks.jsonl order)."""
  return chunk_idxs(rows, c, chunks)[j::parts]


def validate_part(text, want_idxs, rows, max_tokens):
  """Checks a generate.py raw file (or a merged chunk) against the problems it must hold; returns its counts."""
  if not text.endswith('\n'):
    raise JobError('raw file does not end with a newline (truncated?)')
  lines = text[:-1].split('\n')
  recs = [json.loads(x) for x in lines]
  got = [r['idx'] for r in recs]
  if got != list(want_idxs):
    raise JobError(f'raw file holds idx {got[:5]}... ({len(got)}), expected {list(want_idxs)[:5]}... ({len(want_idxs)})')
  per = {}
  for r in recs:
    row = rows[r['idx']][1]
    for k in ('problem_id', 'source', 'problem', 'answer'):
      if r.get(k) != row[k]:
        raise JobError(f'{row["problem_id"]}: {k} differs from benchmarks.jsonl')
    sm = r['samples']
    if [s['sample'] for s in sm] != list(range(row['n'])):
      raise JobError(f'{row["problem_id"]}: {len(sm)} samples, expected {row["n"]}')
    if not isinstance(r.get('prompt_tokens'), int) or r['prompt_tokens'] <= 0:
      raise JobError(f'{row["problem_id"]}: bad prompt_tokens')
    p = per.setdefault(row['source'], dict(problems=0, samples=0, truncated=0, stopped=0, completion_tokens=0, eos_appended=0))
    p['problems'] += 1
    for s in sm:
      if s['finish_reason'] not in ('stop', 'length') or not isinstance(s['text'], str):
        raise JobError(f'{row["problem_id"]}: finish_reason {s["finish_reason"]!r}')
      if not 0 <= s['completion_tokens'] <= max_tokens:
        raise JobError(f'{row["problem_id"]}: completion_tokens {s["completion_tokens"]}')
      p['samples'] += 1
      p['truncated'] += s['finish_reason'] == 'length'
      p['stopped'] += s['finish_reason'] == 'stop'
      p['completion_tokens'] += s['completion_tokens']
      p['eos_appended'] += bool(s.get('eos_appended'))
  tot = {k: sum(p[k] for p in per.values()) for k in ('problems', 'samples', 'truncated', 'stopped', 'completion_tokens', 'eos_appended')}
  return dict(tot, per_source=per)


def merge_parts(texts, chunk_want, rows, max_tokens, part_wants):
  """The whole-chunk raw file from its parts: every part checked against its own problems, lines (bytes unchanged) sorted by
  idx, the result checked against the chunk. The same layout generate.py writes ('\\n'.join(lines) + '\\n')."""
  lines = {}
  for text, want in zip(texts, part_wants, strict=True):
    validate_part(text, want, rows, max_tokens)
    for line in text[:-1].split('\n'):
      idx = json.loads(line)['idx']
      if idx in lines:
        raise JobError(f'idx {idx} in two parts')
      lines[idx] = line
  merged = '\n'.join(lines[i] for i in sorted(lines)) + '\n'
  validate_part(merged, chunk_want, rows, max_tokens)
  return merged


def extraction_failed(s):
  """No answer to grade: shared_format.extract_answer found no (or an empty) \\boxed{}. Grader timeouts and errors are
  counted apart (grade.py's reason field)."""
  reason = str(s.get('reason'))
  if reason == 'timeout' or reason.startswith('grader error'):
    return False
  pred = s.get('predicted')
  return pred is None or not str(pred).strip()


def graded_counts(gz_bytes):
  """Per benchmark from a graded chunk-NN.jsonl.gz: problems, samples, correct, valid, truncated, extraction failures,
  timeouts, completion tokens."""
  per = {}
  for line in gzip.decompress(gz_bytes).decode().splitlines():
    if not line.strip():
      continue
    r = json.loads(line)
    src = PREFIX[r['problem_id'].split('-', 1)[0]]
    p = per.setdefault(src, dict(problems=0, samples=0, correct=0, valid=0, truncated=0, extraction_failures=0, timeouts=0,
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


def expected_llm_kwargs(protocol, model_dir):
  """generate.py's LLM(...) arguments as protocol.json fixes them (the shim refuses any other call)."""
  E, S = protocol['engine'], protocol['sampling']
  return dict(model=model_dir, tensor_parallel_size=1, gpu_memory_utilization=E['hbm_utilization'], max_model_len=E['max_model_len'],
              max_num_batched_tokens=E['max_num_batched_tokens'], max_num_seqs=E['max_num_seqs'], seed=S['seed'],
              enable_prefix_caching=E['prefix_caching'], generation_config='vllm', trust_remote_code=False, disable_log_stats=True,
              limit_mm_per_prompt={'image': 0, 'audio': 0})


def engine_kwargs(got, protocol, model_dir, tensor_parallel_size, max_num_seqs):
  """The engine actually built: generate.py's arguments, checked, with only the layout settings changed."""
  want = expected_llm_kwargs(protocol, model_dir)
  if got != want:
    diff = {k: (got.get(k), want.get(k)) for k in set(got) | set(want) if got.get(k) != want.get(k)}
    raise RuntimeError(f'generate.py LLM() arguments differ from protocol.json: {diff}')
  ladder = [protocol['engine']['max_num_seqs'], 32]
  if max_num_seqs not in ladder or tensor_parallel_size not in (4, 8):
    raise RuntimeError(f'engine override outside the manifest: tp {tensor_parallel_size}, max_num_seqs {max_num_seqs}')
  return dict(got, tensor_parallel_size=tensor_parallel_size, max_num_seqs=max_num_seqs)


# ------------------------------------------------------------------------------------------------------------ host state
CFG = {}
ROWS = []
PROTOCOL = {}
_ENGINE = {}
_PROGRESS = [lambda **kw: None]


def proto_path(rel):
  return Path(CFG['src']) / 'proto' / rel


def vm_zone():
  req = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone', headers={'Metadata-Flavor': 'Google'})
  with urllib.request.urlopen(req, timeout=10) as r:
    return r.read().decode().rsplit('/', 1)[-1]


def setup(task, progress):
  """Checks the staged protocol files and the region; loads benchmarks.jsonl. The engine is built on the first gen job."""
  CFG.clear()
  CFG.update(task['kind_config'], src=task['src'])
  _PROGRESS[0] = progress
  bad = {rel: want for rel, want in CFG['files'].items() if sha256_file(proto_path(rel)) != want}
  if bad:
    raise RuntimeError(f'staged protocol files differ from the manifest: {sorted(bad)}')
  if sha256_file(proto_path(f'{EVAL}/protocol.json')) != CFG['protocol_sha256']:
    raise RuntimeError('protocol.json sha256 differs')
  zone = vm_zone()
  if zone != ZONE or not CFG['out_prefix'].startswith(f'gs://{BUCKET}/'):
    raise RuntimeError(f'region check failed: VM zone {zone}, output {CFG["out_prefix"]} (want {ZONE}, gs://{BUCKET}/)')
  PROTOCOL.clear()
  PROTOCOL.update(json.loads(proto_path(f'{EVAL}/protocol.json').read_text()))
  ROWS[:] = load_rows(proto_path(f'{EVAL}/benchmarks.jsonl'))
  if sha256_file(proto_path(f'{EVAL}/benchmarks.jsonl')) != PROTOCOL['benchmarks_sha256']:
    raise RuntimeError('benchmarks.jsonl does not match protocol benchmarks_sha256')


def _install_shim():
  import vllm  # pylint: disable=import-outside-toplevel
  if getattr(vllm.LLM, '_base_eval_shim', False):
    return
  real = vllm.LLM

  def LLM(*args, **kw):  # pylint: disable=invalid-name
    if args:
      raise RuntimeError('generate.py passed positional LLM arguments')
    actual = engine_kwargs(kw, PROTOCOL, CFG['model_dir'], CFG['tensor_parallel_size'], CFG['max_num_seqs'])
    if 'engine' not in _ENGINE:
      _PROGRESS[0](phase='LOADING_ENGINE', loading_since=time.time())
      t0 = time.time()
      _ENGINE['engine'] = real(**actual)
      _ENGINE.update(kwargs=actual, load_seconds=time.time() - t0)
      _PROGRESS[0](phase='RUNNING_JOB', engine_load_seconds=_ENGINE['load_seconds'])
      print(f'ENGINE_READY {_ENGINE["load_seconds"]:.0f}s tp={actual["tensor_parallel_size"]} max_num_seqs={actual["max_num_seqs"]}', flush=True)
    elif _ENGINE['kwargs'] != actual:
      raise RuntimeError('engine arguments changed within one worker')
    return _ENGINE['engine']

  LLM._base_eval_shim = True  # pylint: disable=protected-access
  vllm.LLM = LLM


def run_generate(problems_file, chunk, out_dir):
  """generate.py, unmodified, in this process (so the engine is kept between jobs)."""
  _install_shim()
  gen = str(proto_path(f'{EVAL}/generate.py'))
  argv = [gen, '--model', CFG['model_dir'], '--problems', str(problems_file), '--chunks', str(chunk), '--out-dir', str(out_dir),
          '--protocol', str(proto_path(f'{EVAL}/protocol.json')), '--src', str(Path(CFG['src']) / 'proto')]
  saved = sys.argv
  sys.argv = argv
  try:
    runpy.run_path(gen, run_name='__main__')
  except SystemExit as e:
    if e.code not in (0, None):
      raise
  finally:
    sys.argv = saved


# ------------------------------------------------------------------------------------------------- bucket (this region only)
def _gs(args, timeout=900):
  for a in args:
    if a.startswith('gs://') and not a.startswith(f'gs://{BUCKET}/'):
      raise RuntimeError(f'refusing a bucket path outside gs://{BUCKET}: {a}')
  return subprocess.run(['gcloud', 'storage', *args], capture_output=True, text=True, timeout=timeout)


def gs_exists(uri):
  r = _gs(['ls', uri], timeout=120)
  if r.returncode == 0 and uri in r.stdout:
    return True
  if 'matched no objects' in r.stderr or 'not found' in r.stderr.lower():
    return False
  raise JobError(f'gcloud storage ls {uri}: rc {r.returncode} {r.stderr[-300:]}')


def gs_get(uri, local):
  r = _gs(['cp', uri, str(local)])
  if r.returncode:
    raise JobError(f'download {uri}: {r.stderr[-300:]}')


def gs_create(local, uri):
  """True when this call created the object; False when one was already there (create-once)."""
  r = _gs(['cp', '--if-generation-match=0', str(local), uri])
  if r.returncode == 0:
    return True
  if 'precondition' in r.stderr.lower() or '412' in r.stderr:
    return False
  raise JobError(f'upload {uri}: {r.stderr[-300:]}')


# ------------------------------------------------------------------------------------------------------------------- jobs
def part_uri(c, j, parts):
  return f'{CFG["out_prefix"]}/raw/chunk-{c:02d}.part-{j}-of-{parts}.raw.jsonl'


def grade_attempt_prefix(job):
  return f'{CFG["out_prefix"]}/graded/{job["job_id"]}-{job["lease"]}'


def read_versions(key):
  """Package versions the host setup recorded for this venv (None when the file is missing)."""
  try:
    return json.loads(Path(CFG[key]).read_text())
  except (KeyError, OSError, ValueError):
    return None


def gen(job, ctx):
  c, j, parts, chunks = job['chunk'], job['part'], job['parts'], PROTOCOL['chunks']
  want = part_idxs(ROWS, c, j, parts, chunks)
  if want != job['idxs'] or parts != CFG['parts_per_chunk']:
    raise JobError('job problems differ from the protocol chunk rule')
  work = ctx['work']
  uri, meta_uri = part_uri(c, j, parts), part_uri(c, j, parts) + '.meta.json'
  local = work / 'part.raw.jsonl'
  t0 = time.time()
  reused = gs_exists(uri)
  if reused:
    gs_get(uri, local)
  else:
    problems = work / 'problems.jsonl'
    problems.write_bytes(b''.join(ROWS[i][0] for i in want))   # benchmarks.jsonl lines, bytes unchanged
    run_generate(problems, c, work / 'gen')
    produced = work / 'gen' / f'chunk-{c:02d}.raw.jsonl'
    validate_part(produced.read_text(), want, ROWS, PROTOCOL['sampling']['max_tokens'])
    if gs_create(produced, uri):
      shutil.copyfile(produced, local)
      meta = work / 'meta.json'
      meta.write_text(json.dumps(dict(sha256=sha256_file(produced), engine={k: v for k, v in _ENGINE['kwargs'].items() if k != 'model'},
                                      versions=read_versions('eval_versions_file'), lease=job['lease'], session=ctx['session'],
                                      group=ctx['group'], at=time.time())))
      gs_create(meta, meta_uri)
    else:
      reused = True
      gs_get(uri, local)
  data = local.read_bytes()
  stats = validate_part(data.decode(), want, ROWS, PROTOCOL['sampling']['max_tokens'])
  digest = sha256_bytes(data)
  engine = versions = None
  if reused:   # the earlier attempt's engine and runtime, when its metadata says it made these bytes (else unknown)
    try:
      if gs_exists(meta_uri):
        gs_get(meta_uri, work / 'meta.json')
        m = json.loads((work / 'meta.json').read_text())
        if m.get('sha256') == digest:
          engine, versions = m['engine'], m.get('versions')
    except (JobError, ValueError, KeyError):
      engine = versions = None
  else:
    engine = {k: v for k, v in _ENGINE['kwargs'].items() if k != 'model'}
    versions = read_versions('eval_versions_file')
  out = dict(op='gen', chunk=c, part=j, parts=parts, uri=uri, sha256=digest, bytes=len(data), reused=reused, engine=engine,
             gen_seconds=time.time() - t0, versions=versions, **stats)
  if job.get('inspect'):   # the first job's prompt and two samples' heads and tails, for the pipeline record
    first = json.loads(data.decode().split('\n', 1)[0])
    sys.path.insert(0, str(Path(CFG['src']) / 'proto' / 'data' / 'prompts'))
    import shared_format as fmt  # pylint: disable=import-outside-toplevel
    out['inspect'] = dict(problem_id=first['problem_id'], rendered_prompt_tail=fmt.render(first['problem'])[-300:],
                          samples=[dict(finish_reason=s['finish_reason'], completion_tokens=s['completion_tokens'],
                                        head=s['text'][:600], tail=s['text'][-600:]) for s in first['samples'][:2]])
  return out


def grade(job, ctx):
  c, parts, chunks = job['chunk'], job['parts'], PROTOCOL['chunks']
  if parts != CFG['parts_per_chunk'] or len(job['part_objects']) != parts:
    raise JobError('grade job parts differ from the manifest')
  work = ctx['work']
  raw, graded = work / 'raw', work / 'graded'
  raw.mkdir(parents=True, exist_ok=True)
  texts = []
  for j, po in enumerate(job['part_objects']):
    if po['uri'] != part_uri(c, j, parts):
      raise JobError(f'part {j} uri {po["uri"]} is not this chunk\'s')
    dest = work / f'part-{j}.raw.jsonl'
    gs_get(po['uri'], dest)
    if sha256_file(dest) != po['sha256']:
      raise JobError(f'part {j} of chunk {c} changed in the bucket since it was collected')
    texts.append(dest.read_text())
  wants = [part_idxs(ROWS, c, j, parts, chunks) for j in range(parts)]
  merged = merge_parts(texts, chunk_idxs(ROWS, c, chunks), ROWS, PROTOCOL['sampling']['max_tokens'], wants)
  (raw / f'chunk-{c:02d}.raw.jsonl').write_text(merged)
  # grade.py writes chunk-NN.jsonl.gz and chunk-NN.json under the prefix it is given (plain overwrites): each attempt gets
  # its own prefix, so a stale or racing attempt never touches a collected one; finalize copies the collected attempt
  attempt = grade_attempt_prefix(job)
  cmd = [CFG['grade_python'], '-u', str(proto_path(f'{EVAL}/grade.py')), '--raw-dir', str(raw), '--graded-dir', str(graded),
         '--chunks', str(c), '--out-prefix', attempt, '--label', CFG['label'],
         '--protocol', str(proto_path(f'{EVAL}/protocol.json')), '--src', str(Path(CFG['src']) / 'proto')]
  env = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_CHIPS='', TPU_VISIBLE_DEVICES='')
  t0 = time.time()
  r = subprocess.run(cmd, capture_output=True, text=True, timeout=4 * 3600, env=env, cwd=str(work))
  if r.returncode:
    raise JobError(f'grade.py chunk {c} rc {r.returncode}: {(r.stderr or r.stdout)[-800:]}')
  js = (graded / f'chunk-{c:02d}.json').read_bytes()
  summ = json.loads(js)
  gz = (graded / f'chunk-{c:02d}.jsonl.gz').read_bytes()
  if sha256_bytes(gz) != summ['jsonl_gz_sha256'] or summ['protocol_sha256'] != CFG['protocol_sha256'] or summ['chunk'] != c:
    raise JobError(f'graded chunk {c} does not match its summary or the protocol')
  keys = ('problems', 'samples', 'correct', 'valid', 'correct_and_valid', 'truncated', 'eos_appended', 'timeouts', 'grader_errors',
          'completion_tokens')
  return dict(op='grade', chunk=c, protocol_sha256=summ['protocol_sha256'], merged_sha256=sha256_bytes(merged.encode()),
              attempt_prefix=attempt, json_sha256=sha256_bytes(js), jsonl_gz_sha256=summ['jsonl_gz_sha256'],
              grade_seconds=time.time() - t0, **{k: summ.get(k, 0) for k in keys}, per_source=graded_counts(gz),
              versions=read_versions('grade_versions_file'))


def run(job, ctx):
  work = Path(ctx['work'])
  if work.exists():
    shutil.rmtree(work)
  work.mkdir(parents=True)
  ctx = dict(ctx, work=work)
  if job.get('kind') != 'math' or job.get('op') not in ('gen', 'grade'):
    raise JobError(f'not a math job: {job.get("kind")}/{job.get("op")}')
  out = (gen if job['op'] == 'gen' else grade)(job, ctx)
  shutil.rmtree(work, ignore_errors=True)
  return out
