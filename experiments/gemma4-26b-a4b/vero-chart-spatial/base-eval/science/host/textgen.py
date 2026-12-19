"""Host code shared by the base-eval science and code suites (job kinds science_kind.py and code/host/code_kind.py of
launcher/host/worker.py): the E4B generate.py through an engine shim, part files, merging, and this region's bucket.

Generation. The protocol's generate.py (experiments/gemma4-e4b/openr1-sftrl/eval/generate.py, staged byte for byte under
<src>/proto/) runs unmodified in the worker process (runpy), with --problems a file of the job's benchmark lines (bytes
unchanged), so its prompt (shared_format.prompt_ids), SamplingParams and output records are the protocol's. Its LLM(...) call
goes through a shim that checks every argument against protocol.json and changes only tensor_parallel_size (1 -> the
manifest's 8: one TP8 engine per v6e-8, the agreed placement; the 26B's 51.6 GB of bf16 weights do not fit one chip), then
keeps one engine for every job of the process.

Part files. generate.py's raw records carry the problem text. Before anything leaves the VM the problem text is replaced by
its sha256 (problem_sha256), after checking that it equals the benchmark row; the rest of each line is unchanged. Grading
reads only problem_id, source, answer and the samples, so nothing downstream changes, and no benchmark text (GPQA's authors
ask that its questions not be re-hosted) is written to a bucket by this code.

Bucket. Every bucket operation runs on the VM, against gs://rebecca_europe_west4 only, after checking that the VM is in
europe-west4-a. A part is uploaded create-once to <out>/raw/chunk-NN.part-J-of-K.raw.jsonl; an object already there (an
earlier attempt) is used instead of generating again. No staged file (protocol files, benchmark rows, fixtures) is ever
passed to gcloud storage.

JobError: a job failure the worker reports and survives; any other exception stops the worker.
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

ZONE, BUCKET = 'europe-west4-a', 'rebecca_europe_west4'
GEN_EVAL = 'experiments/gemma4-e4b/openr1-sftrl/eval'   # generate.py's directory (in the protocol commit)
RAW_KEYS = ('idx', 'problem_id', 'source', 'problem', 'answer', 'prompt_tokens', 'samples')   # generate.py's record
REDACTED_KEYS = ('idx', 'problem_id', 'source', 'problem_sha256', 'answer', 'prompt_tokens', 'samples')
SAMPLE_KEYS = ('sample', 'text', 'finish_reason', 'stop_reason', 'completion_tokens', 'eos_appended')
EOS = '<eos>'


class JobError(Exception):
  """A failed job; the worker writes it into the job's result and takes the next job."""


# --------------------------------------------------------------------------------------------- pure helpers (tested on CPU)
def sha256_bytes(b):
  return hashlib.sha256(b).hexdigest()


def sha256_text(s):
  return sha256_bytes(s.encode())


def sha256_file(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for b in iter(lambda: f.read(1 << 22), b''):
      h.update(b)
  return h.hexdigest()


def load_rows(data):
  """Benchmark file bytes -> [(raw line bytes with its newline, parsed row)] in file order; idx must be 0..N-1 in order."""
  raw = data.split(b'\n')
  if raw and raw[-1] == b'':
    raw = raw[:-1]
  rows = [(line + b'\n', json.loads(line)) for line in raw]
  if [r['idx'] for _, r in rows] != list(range(len(rows))):
    raise ValueError('benchmark rows: idx is not 0..N-1 in file order')
  return rows


def chunk_idxs(rows, c, chunks):
  """The protocol chunk rule: problem i (file order) is in chunk i % chunks."""
  return [r['idx'] for _, r in rows if r['idx'] % chunks == c]


def part_idxs(rows, c, j, parts, chunks):
  """Part j of `parts` of chunk c: the chunk's problems at positions j, j+parts, ... (file order)."""
  return chunk_idxs(rows, c, chunks)[j::parts]


def redact_line(line, row):
  """One generate.py raw line -> the same record with the problem text replaced by its sha256 (checked against the row)."""
  r = json.loads(line)
  if tuple(r) != RAW_KEYS:
    raise JobError(f'{row["problem_id"]}: raw record keys {sorted(r)} are not generate.py\'s')
  if r['idx'] != row['idx'] or r['problem'] != row['problem']:
    raise JobError(f'{row["problem_id"]}: raw record does not hold this benchmark row')
  out = {k: (sha256_text(r['problem']) if k == 'problem_sha256' else r[k]) for k in REDACTED_KEYS}
  return escape_separators(json.dumps(out, ensure_ascii=False))


# Characters str.splitlines() treats as line ends that json.dumps(ensure_ascii=False) leaves raw. The pinned grade.py reads its
# input with splitlines(), so a completion holding one would split its record; as JSON escapes they decode to the same text.
SEPARATORS = {'\x85': '\\u0085', ' ': '\\u2028', ' ': '\\u2029'}


def escape_separators(line):
  """A JSON line with every raw line-separator character (only possible inside strings) written as its \\u escape."""
  for ch, esc in SEPARATORS.items():
    line = line.replace(ch, esc)
  return line


def redact(text, rows):
  """A generate.py raw file -> the redacted file (same lines, same order, problem text replaced by its sha256)."""
  if not text.endswith('\n'):
    raise JobError('raw file does not end with a newline (truncated?)')
  lines = text[:-1].split('\n')
  out = []
  for line in lines:
    idx = json.loads(line)['idx']
    if not isinstance(idx, int) or not 0 <= idx < len(rows):
      raise JobError(f'raw record with idx {idx!r}')
    out.append(redact_line(line, rows[idx][1]))
  return '\n'.join(out) + '\n'


def validate_part(text, want_idxs, rows, max_tokens, max_model_len, redacted=True):
  """Checks a raw part (or a merged chunk) against the problems it must hold; returns its counts per source.
  Errors name problem ids only, never benchmark text."""
  if not text.endswith('\n'):
    raise JobError('raw file does not end with a newline (truncated?)')
  if redacted and any(ch in text for ch in SEPARATORS):
    raise JobError('a raw line-separator character in a part file (grade.py would split the record)')
  recs = [json.loads(x) for x in text[:-1].split('\n')]
  got = [r.get('idx') for r in recs]
  if got != list(want_idxs):
    raise JobError(f'raw file holds idx {got[:5]}... ({len(got)}), expected {list(want_idxs)[:5]}... ({len(want_idxs)})')
  per = {}
  keys = REDACTED_KEYS if redacted else RAW_KEYS
  for r in recs:
    row = rows[r['idx']][1]
    pid = row['problem_id']
    if tuple(r) != keys:
      raise JobError(f'{pid}: record keys {sorted(r)}, expected {sorted(keys)}')
    for k in ('problem_id', 'source', 'answer'):
      if r[k] != row[k]:
        raise JobError(f'{pid}: {k} differs from the benchmark row')
    if (r['problem_sha256'] != sha256_text(row['problem'])) if redacted else (r['problem'] != row['problem']):
      raise JobError(f'{pid}: problem differs from the benchmark row')
    if not isinstance(r['prompt_tokens'], int) or not 0 < r['prompt_tokens'] < max_model_len:
      raise JobError(f'{pid}: prompt_tokens {r["prompt_tokens"]!r}')
    sm = r['samples']
    if not isinstance(sm, list) or [s.get('sample') for s in sm] != list(range(row['n'])):
      raise JobError(f'{pid}: samples are not 0..{row["n"] - 1}')
    p = per.setdefault(row['source'], dict(problems=0, samples=0, truncated=0, stopped=0, completion_tokens=0, eos_appended=0))
    p['problems'] += 1
    for s in sm:
      if tuple(s) != SAMPLE_KEYS or not isinstance(s['text'], str) or not isinstance(s['eos_appended'], bool):
        raise JobError(f'{pid}: sample {s.get("sample")} fields')
      if s['finish_reason'] not in ('stop', 'length'):
        raise JobError(f'{pid}: finish_reason {s["finish_reason"]!r}')
      if s['finish_reason'] == 'stop' and not s['text'].endswith(EOS):
        raise JobError(f'{pid}: a stopped sample does not end with {EOS}')
      if type(s['completion_tokens']) is not int or not 0 <= s['completion_tokens'] <= max_tokens:  # noqa: E721
        raise JobError(f'{pid}: completion_tokens {s["completion_tokens"]!r}')
      p['samples'] += 1
      p['truncated'] += s['finish_reason'] == 'length'
      p['stopped'] += s['finish_reason'] == 'stop'
      p['completion_tokens'] += s['completion_tokens']
      p['eos_appended'] += s['eos_appended']
  tot = {k: sum(p[k] for p in per.values()) for k in ('problems', 'samples', 'truncated', 'stopped', 'completion_tokens', 'eos_appended')}
  return dict(tot, per_source=per)


def merge_parts(texts, chunk_want, rows, max_tokens, max_model_len, part_wants):
  """The whole-chunk (redacted) raw file from its parts: each part checked against its own problems, lines (bytes unchanged)
  sorted by idx, the result checked against the chunk; the layout generate.py writes ('\\n'.join(lines) + '\\n')."""
  lines = {}
  for text, want in zip(texts, part_wants, strict=True):
    validate_part(text, want, rows, max_tokens, max_model_len)
    for line in text[:-1].split('\n'):
      idx = json.loads(line)['idx']
      if idx in lines:
        raise JobError(f'idx {idx} in two parts')
      lines[idx] = line
  merged = '\n'.join(lines[i] for i in sorted(lines)) + '\n'
  validate_part(merged, chunk_want, rows, max_tokens, max_model_len)
  return merged


def expected_llm_kwargs(protocol, model_dir):
  """generate.py's LLM(...) arguments as protocol.json fixes them (the shim refuses any other call)."""
  E, S = protocol['engine'], protocol['sampling']
  return dict(model=model_dir, tensor_parallel_size=1, gpu_memory_utilization=E['hbm_utilization'], max_model_len=E['max_model_len'],
              max_num_batched_tokens=E['max_num_batched_tokens'], max_num_seqs=E['max_num_seqs'], seed=S['seed'],
              enable_prefix_caching=E['prefix_caching'], generation_config='vllm', trust_remote_code=False, disable_log_stats=True,
              limit_mm_per_prompt={'image': 0, 'audio': 0})


def engine_kwargs(got, protocol, model_dir, tensor_parallel_size, max_num_seqs, allowed_tp, seqs_ladder):
  """The engine actually built: generate.py's arguments, checked against protocol.json, with only the placement changed."""
  want = expected_llm_kwargs(protocol, model_dir)
  if got != want:
    diff = {k: (got.get(k), want.get(k)) for k in set(got) | set(want) if got.get(k) != want.get(k)}
    raise RuntimeError(f'generate.py LLM() arguments differ from protocol.json: {diff}')
  if tensor_parallel_size not in allowed_tp or max_num_seqs not in seqs_ladder or seqs_ladder[0] != protocol['engine']['max_num_seqs']:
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


def versions(key):
  """Package versions (or the judge) host setup recorded in its ready file: key eval_versions, grade_versions or judge."""
  try:
    return json.loads(Path(CFG['ready']).read_text()).get(key)
  except (OSError, ValueError, KeyError, AttributeError):
    return None


def region_check(out_prefix):
  zone = vm_zone()
  if zone != ZONE or not out_prefix.startswith(f'gs://{BUCKET}/'):
    raise RuntimeError(f'region check failed: VM zone {zone}, output {out_prefix} (want {ZONE}, gs://{BUCKET}/)')


def setup(task, progress, kind):
  """Checks every staged file against its manifest sha256, the region and the placement; loads the benchmark rows. The
  engine is built on the first gen job."""
  CFG.clear()
  CFG.update(task['kind_config'], src=task['src'])
  _PROGRESS[0] = progress
  if CFG.get('kind') != kind:
    raise RuntimeError(f'kind config is for {CFG.get("kind")}, not {kind}')
  bad = sorted(rel for rel, want in CFG['files'].items() if sha256_file(Path(CFG['src']) / rel) != want)
  if bad:
    raise RuntimeError(f'staged files differ from the manifest: {bad}')
  if sha256_file(proto_path(CFG['protocol_rel'])) != CFG['protocol_sha256']:
    raise RuntimeError('protocol.json sha256 differs')
  if CFG['tensor_parallel_size'] not in CFG['allowed_tp'] or CFG['max_num_seqs'] not in CFG['seqs_ladder']:
    raise RuntimeError(f'placement tp {CFG["tensor_parallel_size"]} / max_num_seqs {CFG["max_num_seqs"]} outside the manifest')
  region_check(CFG['out_prefix'])
  PROTOCOL.clear()
  PROTOCOL.update(json.loads(proto_path(CFG['protocol_rel']).read_bytes()))
  bench = proto_path(CFG['bench_rel']).read_bytes()
  if sha256_bytes(bench) != PROTOCOL['benchmarks_sha256']:
    raise RuntimeError('benchmark rows do not match protocol benchmarks_sha256')
  ROWS[:] = load_rows(bench)
  if not Path(CFG['grade_python']).exists():
    raise RuntimeError(f'grading python {CFG["grade_python"]} is missing (host setup incomplete)')


def _install_shim():
  import vllm  # pylint: disable=import-outside-toplevel
  if getattr(vllm.LLM, '_base_eval_shim', False):
    return
  real = vllm.LLM

  def LLM(*args, **kw):  # pylint: disable=invalid-name
    if args:
      raise RuntimeError('generate.py passed positional LLM arguments')
    actual = engine_kwargs(kw, PROTOCOL, CFG['model_dir'], CFG['tensor_parallel_size'], CFG['max_num_seqs'], CFG['allowed_tp'],
                           CFG['seqs_ladder'])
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
  """generate.py, unmodified, in this process (so the engine is kept between jobs); sys.path is restored afterwards."""
  _install_shim()
  gen_py = str(proto_path(f'{GEN_EVAL}/generate.py'))
  argv = [gen_py, '--model', CFG['model_dir'], '--problems', str(problems_file), '--chunks', str(chunk), '--out-dir', str(out_dir),
          '--protocol', str(proto_path(CFG['protocol_rel'])), '--src', str(Path(CFG['src']) / 'proto')]
  saved, saved_path = sys.argv, list(sys.path)
  sys.argv = argv
  try:
    runpy.run_path(gen_py, run_name='__main__')
  except SystemExit as e:
    if e.code not in (0, None):
      raise
  finally:
    sys.argv = saved
    sys.path[:] = saved_path


def run_group(cmd, timeout, env, cwd):
  """subprocess.run(capture_output, text) in its own process group: on timeout the whole group (a grader and the worker pool it
  spawned) is killed and reaped before subprocess.TimeoutExpired is raised, so no grader outlives its job."""
  p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=cwd, start_new_session=True)
  try:
    out, err = p.communicate(timeout=timeout)
  except subprocess.TimeoutExpired:
    try:
      os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
    try:   # bounded: a descendant in another group (e.g. a sandbox's timeout) must not hold the pipes open forever
      out, err = p.communicate(timeout=60)
    except subprocess.TimeoutExpired:
      for f in (p.stdout, p.stderr):
        f.close()
      try:
        p.wait(timeout=60)
      except subprocess.TimeoutExpired:
        pass   # SIGKILLed; the job's own deadline is what gets reported
      out = err = ''   # the output was not drained (it stays only in what the grader wrote to files)
    raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err) from None
  return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def engine_record():
  e = {k: v for k, v in _ENGINE['kwargs'].items() if k != 'model'}
  return dict(e, placement=CFG['placement'])


# ------------------------------------------------------------------------------------------------- bucket (this region only)
def _staged(arg):
  """True when a local path argument points at a staged file (under <src>): those never go to a bucket."""
  src = CFG.get('src')
  if not src or arg.startswith('-') or arg.startswith('gs://'):
    return False
  try:
    Path(arg).resolve().relative_to(Path(src).resolve())
    return True
  except ValueError:
    return False


def _gs(args, timeout=900, stdin=None):
  for a in args:
    if a.startswith('gs://') and not a.startswith(f'gs://{BUCKET}/'):
      raise RuntimeError(f'refusing a bucket path outside gs://{BUCKET}: {a}')
    if _staged(a):
      raise RuntimeError(f'refusing to pass a staged file to gcloud storage: {a}')
  return subprocess.run(['gcloud', 'storage', *args], capture_output=True, text=True, timeout=timeout, input=stdin)


def gs_exists(uri):
  r = _gs(['ls', uri], timeout=120)
  if r.returncode == 0 and uri in r.stdout.split():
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


def limits():
  return PROTOCOL['sampling']['max_tokens'], PROTOCOL['engine']['max_model_len']


def inspect_record(redacted_text):
  """The pipeline record for the first job: one problem of an allowed source (never GPQA), its rendered prompt's tail and
  two samples' heads and tails."""
  sys.path.insert(0, str(Path(CFG['src']) / 'proto' / 'data' / 'prompts'))
  try:
    import shared_format as fmt  # pylint: disable=import-outside-toplevel
  finally:
    sys.path.pop(0)
  for line in redacted_text[:-1].split('\n'):
    r = json.loads(line)
    if r['source'] in CFG['inspect_sources']:
      row = ROWS[r['idx']][1]
      return dict(problem_id=r['problem_id'], prompt_tokens=r['prompt_tokens'], rendered_prompt_tail=fmt.render(row['problem'])[-300:],
                  samples=[dict(finish_reason=s['finish_reason'], completion_tokens=s['completion_tokens'], head=s['text'][:600],
                                tail=s['text'][-600:]) for s in r['samples'][:2]])
  return dict(note=f'no problem of {CFG["inspect_sources"]} in this job')


def gen(job, ctx):
  c, j, parts, chunks = job['chunk'], job['part'], job['parts'], PROTOCOL['chunks']
  want = part_idxs(ROWS, c, j, parts, chunks)
  if want != job['idxs'] or parts != CFG['parts_per_chunk']:
    raise JobError('job problems differ from the protocol chunk rule')
  max_tokens, max_len = limits()
  work = ctx['work']
  uri, meta_uri = part_uri(c, j, parts), part_uri(c, j, parts) + '.meta.json'
  local = work / 'part.raw.jsonl'
  t0 = time.time()
  reused = gs_exists(uri)
  if reused:
    gs_get(uri, local)
  else:
    problems = work / 'problems.jsonl'
    problems.write_bytes(b''.join(ROWS[i][0] for i in want))   # benchmark lines, bytes unchanged
    run_generate(problems, c, work / 'gen')
    produced = (work / 'gen' / f'chunk-{c:02d}.raw.jsonl').read_bytes().decode()
    validate_part(produced, want, ROWS, max_tokens, max_len, redacted=False)
    local.write_bytes(redact(produced, ROWS).encode())
    del produced
    shutil.rmtree(work / 'gen')   # copies with problem text stay on this VM's disk only, and only until the job ends
    problems.unlink()
    if gs_create(local, uri):
      meta = work / 'meta.json'
      meta.write_text(json.dumps(dict(sha256=sha256_file(local), engine=engine_record(), versions=versions('eval_versions'),
                                      lease=job['lease'], session=ctx['session'], group=ctx['group'],
                                      manifest_sha256=CFG['manifest_sha256'], at=time.time())))
      gs_create(meta, meta_uri)
    else:
      reused = True
      gs_get(uri, local)
  data = local.read_bytes()
  stats = validate_part(data.decode(), want, ROWS, max_tokens, max_len)
  digest = sha256_bytes(data)
  engine = ver = None
  if reused:   # the earlier attempt's engine, placement and versions, when its metadata says it made these bytes
    try:
      if gs_exists(meta_uri):
        gs_get(meta_uri, work / 'meta.json')
        m = json.loads((work / 'meta.json').read_text())
        if m.get('sha256') == digest:
          engine, ver = m['engine'], m.get('versions')
    except (JobError, ValueError, KeyError):
      engine = ver = None
  else:
    engine, ver = engine_record(), versions('eval_versions')
  # the placement is the one that made the samples: unknown for a reused part without its metadata (never this worker's)
  out = dict(op='gen', chunk=c, part=j, parts=parts, uri=uri, sha256=digest, bytes=len(data), reused=reused, engine=engine,
             placement=engine.get('placement') if engine else 'unknown', versions=ver, gen_seconds=time.time() - t0, **stats)
  if job.get('inspect'):
    out['inspect'] = inspect_record(data.decode())
  return out


def fetch_parts(job, work):
  """The chunk's collected parts from the bucket, each checked against the sha256 the controller collected."""
  c, parts = job['chunk'], job['parts']
  if parts != CFG['parts_per_chunk'] or len(job['part_objects']) != parts:
    raise JobError('grade job parts differ from the manifest')
  texts = []
  for j, po in enumerate(job['part_objects']):
    if po['uri'] != part_uri(c, j, parts):
      raise JobError(f'part {j} uri {po["uri"]} is not this chunk\'s')
    dest = work / f'part-{j}.raw.jsonl'
    gs_get(po['uri'], dest)
    if sha256_file(dest) != po['sha256']:
      raise JobError(f'part {j} of chunk {c} changed in the bucket since it was collected')
    texts.append(dest.read_bytes().decode())
  return texts


def merged_chunk(job, work):
  """(merged redacted chunk text, its path under work/raw): what generate.py would have written for the chunk, redacted."""
  c, parts, chunks = job['chunk'], job['parts'], PROTOCOL['chunks']
  max_tokens, max_len = limits()
  texts = fetch_parts(job, work)
  wants = [part_idxs(ROWS, c, j, parts, chunks) for j in range(parts)]
  merged = merge_parts(texts, chunk_idxs(ROWS, c, chunks), ROWS, max_tokens, max_len, wants)
  raw = work / 'raw'
  raw.mkdir(parents=True, exist_ok=True)
  path = raw / f'chunk-{c:02d}.raw.jsonl'
  path.write_bytes(merged.encode())
  return merged, path


def run(job, ctx, kind, grade):
  work = Path(ctx['work'])
  if work.exists():
    shutil.rmtree(work)
  work.mkdir(parents=True)
  ctx = dict(ctx, work=work)
  if job.get('kind') != kind or job.get('op') not in ('gen', 'grade'):
    raise JobError(f'not a {kind} job: {job.get("kind")}/{job.get("op")}')
  out = (gen if job['op'] == 'gen' else grade)(job, ctx)
  shutil.rmtree(work, ignore_errors=True)
  return out
