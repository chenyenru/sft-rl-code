"""Visual job kind of the base-eval worker (launcher/host/worker.py): the Vero chart and spatial eval of Gemma 4 26B-A4B
base on one TP4 engine: a chip group of a europe-west4-a v6e-8, or chips 0-3 of one host of a us-east5-a v5p-16
(the site's manifest, suite.py configure). Staged as visual/host/visual_kind.py in the protocol's ROOT (the
src dir: protocol files at their staged names, protocol/visual_protocol.json, bundle/).

Each job runs the visual eval's own CLIs as child processes of this worker, with the runtime venv's python (this one):
visual/vchart.py (chart-sft's ceval_run.py, ceval_tasks.py, dev_score.py, unmodified) and visual/vrun.py / vscore.py.
They check the staged files, the model dir (the full snapshot pin, verified once by the host setup), the runtime
fingerprint and the chip group's environment themselves; this module adds the launcher contract around them:
  smoke_chart  vchart tasks --smoke, engine (chip group = this worker's), collect, score --smoke
  smoke_vrun   vrun --limit L [--pick multi] [--multi-image] shard 0/1, then vscore --allow-limit
  chart_gen    vchart tasks (part K of N) + engine; chart_score: the collected parts -> vchart score
  vrun_gen     vrun shard K/N; vrun_score: the collected parts -> vscore score
  every job    its files to its own attempt prefix <out>/<area>/<gen|score|smoke>/<job_id>-<lease>/ in this region's
               bucket (create-once; the result names them with their sha256), a short result dict back, its local work
               dir removed. Soft tokens per image are recounted here from the engine's prompt lengths and the prompt
               ids (MaxText's expansion: <|image|> -> begin + 280 + end, so 281 more ids per image).
Engines: a job's engine lives in its child process (one per job; the compile cache under xla_dir persists per chip
group). The child's engine_ready line is reported as progress engine_load_seconds (the launcher's engine-start mark).
Every bucket operation runs here, against the bucket of the VM's own region only (REGION_BUCKETS, from the metadata
zone), after checking that the site's zone and bucket (kind_config) and the output prefix are that zone and bucket;
before that check every bucket path is refused. JobError: a failed job the worker reports and survives; any other exception stops the worker.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

# the one bucket a VM in each region may read or write (CLAUDE.md: training and evals use their region's bucket, nothing
# crosses regions); the region comes from the VM's own metadata zone, never from the job or the controller
REGION_BUCKETS = {'europe-west4': 'rebecca_europe_west4', 'us-east5': 'rebecca_east5'}
BUCKET = None   # set by setup() once the VM's zone, the site's zone and bucket and the output prefix agree; None refuses every path
ENGINE_READY = re.compile(r'(?:SERVE|VRUN)_PHASE engine_ready load_s=(\d+)')
VSCORE = re.compile(r'^VSCORE (.*)$', re.M)


class JobError(Exception):
  """A failed job; the worker writes it into the job's result and takes the next job."""


class EngineStartFailed(RuntimeError):
  """An engine child that died before its engine was ready, without one of the eval's own failure codes (e.g. its chips
  could not be opened because the other chip group's engine holds them). Not a JobError: the worker exits, the launcher
  returns the job to the queue and restarts this chip group, and after GROUP_FAILURES such failures disables it, so the
  slice keeps working with one engine (the single-engine fallback); the job's error count is not touched."""




# --------------------------------------------------------------------------------------------- pure helpers (tested on CPU)
def sha256_file(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for b in iter(lambda: f.read(1 << 22), b''):
      h.update(b)
  return h.hexdigest()


def parse_vscore(text):
  """[{bench, metric, correct, n, acc, se, trunc, ...}] from the VSCORE lines in `text` (vscore.summarize's format)."""
  out = []
  for m in VSCORE.finditer(text):
    d = dict(kv.split('=', 1) for kv in m.group(1).split() if '=' in kv)
    num, _, den = d.get('correct', '').partition('/')
    d['n'] = int(den) if den.isdigit() else None
    out.append(d)
  return out


def soft_tokens(rows, tok, fmt, parts_of):
  """Sorted soft-token counts per image recounted from generation rows: (prompt_tokens - len(prompt ids)) / n_images - 1
  (each <|image|> becomes begin + soft + end). parts_of(row) gives the user content shared_format renders."""
  out = set()
  for r in rows:
    n = int(r.get('n_images') or 1)
    ids = fmt.prompt_ids(parts_of(r), tok)
    extra = int(r['prompt_tokens']) - len(ids)
    out.add(extra / n - 1 if extra % n == 0 else -1)
  return sorted(int(x) if float(x).is_integer() else x for x in out)


def engine_ready_seconds(paths):
  """The engine load seconds from the first engine_ready line in any of `paths` (None while there is none)."""
  for p in paths:
    try:
      m = ENGINE_READY.search(Path(p).read_text(errors='replace'))
    except OSError:
      continue
    if m:
      return float(m.group(1))
  return None


# ------------------------------------------------------------------------------------------------------------ host state
CFG = {}
_PROGRESS = [lambda **kw: None]
_RUN = {}      # tests replace the child-process runner and the bucket here


def vm_zone():
  req = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone', headers={'Metadata-Flavor': 'Google'})
  with urllib.request.urlopen(req, timeout=10) as r:
    return r.read().decode().rsplit('/', 1)[-1]


def region_bucket(zone):
  """The bucket of the region `zone` is in (REGION_BUCKETS), or None for a region this suite does not run in."""
  return REGION_BUCKETS.get(str(zone).rsplit('-', 1)[0])


def setup(task, progress):
  """Checks the staged files against the protocol, the region, the engine settings and this worker's chip environment."""
  global BUCKET  # pylint: disable=global-statement
  BUCKET = None   # first: any failed check below leaves every bucket path refused
  CFG.clear()
  CFG.update(task['kind_config'], src=task['src'], group=int(task['group']))   # group: the launcher's; chip_group: the protocol's
  _PROGRESS[0] = progress
  root = Path(CFG['src'])
  pfile = root / 'protocol' / 'visual_protocol.json'
  if sha256_file(pfile) != CFG['protocol_sha256']:
    raise RuntimeError('the staged protocol is not the one the suite sent')
  sys.path.insert(0, str(root / 'visual'))
  import vcommon  # pylint: disable=import-outside-toplevel,import-error
  protocol, _ = vcommon.load_protocol(pfile)
  bad = vcommon.verify_staged(protocol, root) + [n for n, f in protocol['runtime_files'].items()
                                                  if not (root / n).is_file() or sha256_file(root / n) != f['sha256']]
  if bad:
    raise RuntimeError(f'staged files differ from the protocol: {bad[:4]}')
  zone = _RUN.get('zone', vm_zone)()
  bucket = region_bucket(zone)
  if zone != CFG.get('zone') or bucket is None or CFG.get('bucket') != bucket or not CFG['out_prefix'].startswith(f'gs://{bucket}/'):
    raise RuntimeError(f'region check failed: VM zone {zone} (its bucket {bucket}), site zone {CFG.get("zone")} bucket '
                       f'{CFG.get("bucket")}, output {CFG["out_prefix"]}')
  e = protocol['engine']
  if CFG['tensor_parallel_size'] != vcommon.engine_tp(protocol, CFG['chip_group']) or CFG['max_num_seqs'] != e['max_num_seqs']:
    raise RuntimeError(f'engine settings {CFG["tensor_parallel_size"]}/{CFG["max_num_seqs"]} are not the protocol\'s '
                       f'(chip group {CFG["chip_group"]})')
  want = vcommon.chip_env(protocol, CFG['chip_group'])
  clash = {k: (os.environ[k], v) for k, v in want.items() if k in os.environ and os.environ[k] != v}
  if clash:
    raise RuntimeError(f'this worker\'s chip environment differs from the protocol\'s chip group {CFG["chip_group"]}: {clash}')
  for d in (CFG['engines_dir'], CFG['xla_dir']):
    Path(d).mkdir(parents=True, exist_ok=True)
  CFG['protocol'] = protocol
  BUCKET = bucket


def P():
  root = Path(CFG['src'])
  return ['--protocol', str(root / 'protocol' / 'visual_protocol.json'), '--root', str(root)]


def tool(name):
  return str(Path(CFG['src']) / 'visual' / name)


def run_child(argv, log_path, watch=(), timeout=None, cwd=None):
  """Runs a child to completion with its output in log_path; reports engine_load_seconds once an engine_ready line shows
  in log_path or a `watch` file. JobError on a timeout. Returns (rc, output text)."""
  if 'child' in _RUN:
    return _RUN['child'](argv, log_path, watch)
  timeout = timeout or CFG['job_timeout_s']
  t0, reported = time.time(), False
  with open(log_path, 'w', encoding='utf-8') as f:
    proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=dict(os.environ), start_new_session=True)
    while proc.poll() is None:
      if not reported:
        s = engine_ready_seconds([log_path, *watch])
        if s is not None:
          _PROGRESS[0](phase='RUNNING_JOB', engine_load_seconds=s)
          reported = True
      if time.time() - t0 > timeout:
        try:
          os.killpg(proc.pid, signal.SIGKILL)   # the child and its own children (vchart.py's ceval_run.py holds the chips)
        except ProcessLookupError:
          pass
        proc.wait()
        raise JobError(f'{Path(argv[2] if len(argv) > 2 else argv[0]).name} over {timeout // 60} min')
      time.sleep(5)
  if not reported:
    s = engine_ready_seconds([log_path, *watch])
    if s is not None:
      _PROGRESS[0](phase='RUNNING_JOB', engine_load_seconds=s)
  return proc.returncode, Path(log_path).read_text(errors='replace')


CHIP_ACCESS = re.compile(r'already opened by another process|TPU (?:is )?(?:already )?in use|Failed to acquire a TPU device|'
                         r'Device or resource busy|Unable to initialize backend .?tpu|No (?:visible )?TPU devices|TPU initialization failed|'
                         r'chips to JAX', re.I)


FAILED_LOGS_KEEP = 12
FAILED_LOG_HEAD, FAILED_LOG_TAIL = 256 * 1024, 2 * 1024 * 1024   # characters kept of each log: its start and its end


def keep_failed_logs(what, texts):
  """Copies a failed engine child's output (its own log, then each watched log not already copied) to
  <host base>/engines/failed-logs/, which no job cleanup removes, so an engine-start failure can be read whole after the
  job's dirs are gone (the launcher keeps only the error's last line). Each log is cut to its first FAILED_LOG_HEAD and
  last FAILED_LOG_TAIL characters; names are <UTC time to the microsecond>-<random>-g<chip group>-<what>.log, so they sort
  by time and never collide; the newest FAILED_LOGS_KEEP stay, and .tmp files left over 10 minutes are removed. Best
  effort: never raises an Exception (MemoryError included), so engine_failed's own error is the one raised."""
  try:
    d = Path(CFG['engines_dir']).parent / 'failed-logs'
    d.mkdir(parents=True, exist_ok=True)
    now = time.time()
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime(now)) + f'{int(now * 1e6) % 1000000:06d}Z'
    name = f'{stamp}-{os.urandom(4).hex()}-g{CFG.get("chip_group")}-{re.sub(r"[^a-z0-9]+", "-", str(what).lower())}.log'
    tmp = d / f'.{name}.tmp'
    seen = []
    with open(tmp, 'x', encoding='utf-8', errors='replace') as f:   # exclusive: never another writer's file
      for n, t in enumerate(texts):
        if not t or t in seen:
          continue
        seen.append(t)
        f.write(f'===== {n} ({len(t)} characters)\n')
        if len(t) > FAILED_LOG_HEAD + FAILED_LOG_TAIL:
          f.write(t[:FAILED_LOG_HEAD])
          f.write(f'\n===== [{len(t) - FAILED_LOG_HEAD - FAILED_LOG_TAIL} characters left out]\n')
          f.write(t[-FAILED_LOG_TAIL:])
        else:
          f.write(t)
        f.write('\n')
    try:
      os.link(tmp, d / name)   # fails instead of replacing a log already there
    finally:
      tmp.unlink(missing_ok=True)
  except Exception:  # pylint: disable=broad-except  (never mask the engine error; MemoryError included)
    pass
  try:
    d = Path(CFG['engines_dir']).parent / 'failed-logs'
    for old in [p for p in d.iterdir() if p.name.startswith('.') and p.name.endswith('.tmp')]:
      try:
        if time.time() - old.stat().st_mtime > 600:
          old.unlink(missing_ok=True)
      except OSError:   # another worker removed it first
        pass
    for old in sorted(p for p in d.iterdir() if p.suffix == '.log' and not p.name.startswith('.'))[:-FAILED_LOGS_KEEP]:
      old.unlink(missing_ok=True)
  except Exception:  # pylint: disable=broad-except
    pass


def engine_failed(what, rc, out, watch=()):
  """Raises for a failed engine child. EngineStartFailed only when it died before its engine was ready and its output
  names chip access or visibility (the other chip group's engine holds the chips, or fewer than four chips are visible):
  the launcher then restarts and eventually disables this chip group, the single-engine fallback. Anything else (the
  eval's own failure codes, a failure after the engine was ready, an import error or out of memory at the start) is a
  JobError, charged to the job's bounded retries."""
  texts = [out or ''] + [Path(w).read_text(errors='replace') for w in watch if Path(w).exists()]
  keep_failed_logs(what, texts)
  detail = ' '.join(fail_line(t) for t in texts if t)[:900]
  cause = cause_line(texts)
  if cause:   # last, since the launcher keeps a job error's end (600 characters in its log, 400 in a blocker)
    detail += ' cause: ' + cause
  ready = engine_ready_seconds(watch) is not None or bool(ENGINE_READY.search(out or ''))
  hit = next((m.group(0) for t in texts for m in [CHIP_ACCESS.search(t)] if m), None)
  if not ready and hit:
    raise EngineStartFailed(f'{what} rc {rc} before its engine was ready (chip group {CFG.get("chip_group")}: {hit}): {detail}')
  raise JobError(f'{what} rc {rc}: {detail}')


def fail_line(text, prefixes=('CHART_FAIL', 'VRUN_FAIL', 'MERGE_FAIL', 'SERVE_FAIL')):
  """A child's last tagged line, else its last line; at most 300 characters (a longer one keeps its first 100 and last 195,
  its tag and its end, where vchart's merge failure puts the child's output), so that a message of a few words and one
  such line keeps its start inside the 400 characters a launcher blocker keeps."""
  if not text:
    return ''
  lines = [l for l in text.splitlines() if l.startswith(prefixes)]
  line = lines[-1] if lines else (text.strip().splitlines()[-1:] or [''])[0]
  return line if len(line) <= 300 else f'{line[:100]} ... {line[-195:]}'   # ASCII: the worker may write in an ASCII locale


# Why a child died, which its last line does not say after an abort (absl's "RAW: Raising signal 6"): absl's fatal log line
# (a failed CHECK is one) or an uncaught C++ exception's "terminate called" with its what(), each at the start of a line
# (after a vLLM "(Name ... pid=N) " process prefix, if any), so that one quoted in other output does not count; else a
# Python exception line ("pkg.mod.SomeError: ...", also after a log prefix, or the bare class name alone after the process
# prefix). ANSI colour codes (vLLM colours its process prefix) are removed first.
_ANSI = re.compile(r'\x1b\[[0-9;:]*[A-Za-z]')
_PROC = r'^(?:\([^()\n]*\bpid=\d+\)\s*)?\s*'   # vLLM's "(EngineCore pid=N) ", "(VllmWorker rank=0 pid=N) "
FATAL_LINE = re.compile(_PROC + r'F\d{4} \d\d:\d\d:\d\d\.\d+ +\d+ [\w.\-]+:\d+\] ')
TERMINATE_LINE = re.compile(_PROC + r'terminate called')
WHAT_LINE = re.compile(_PROC + r'what\(\)')
PY_EXCEPTION_LINE = re.compile(r'(?:^|[\s\]])(?:[A-Za-z_]\w*\.)*\w*(?:Error|Exception): |'
                               + _PROC + r'(?:[A-Za-z_]\w*\.)*\w*(?:Error|Exception)\s*$')
CAUSE_CHARS = 300


def cause_line(texts):
  """One cause for a failed child, from its output texts in order, at most CAUSE_CHARS characters ('' if none): the first
  fatal or terminate line of any text, else the last Python exception line of the last text that has one."""
  exc = ''
  for text in texts:
    lines = _ANSI.sub('', text or '').splitlines()
    for i, l in enumerate(lines):
      if FATAL_LINE.match(l):
        return l.strip()[:CAUSE_CHARS]
      if TERMINATE_LINE.match(l):
        what = lines[i + 1].strip() if i + 1 < len(lines) and WHAT_LINE.match(lines[i + 1]) else ''
        return f'{l.strip()} {what}'.strip()[:CAUSE_CHARS]
    last = next((l for l in reversed(lines) if PY_EXCEPTION_LINE.search(l)), '')
    exc = last or exc
  return exc.strip()[:CAUSE_CHARS]


def engine_dir(name):
  """A fresh engine output dir under this chip group's engines_dir, its xla-cache a link to the group's persistent cache."""
  d = Path(CFG['engines_dir']) / name
  if d.exists() or d.is_symlink():
    shutil.rmtree(d)
  d.mkdir(parents=True)
  (d / 'xla-cache').symlink_to(Path(CFG['xla_dir']).resolve(), target_is_directory=True)
  return d


# ------------------------------------------------------------------------------------------------- bucket (this region only)
def _gs(args, timeout=900):
  for a in args:
    if a.startswith('gs://') and (BUCKET is None or not a.startswith(f'gs://{BUCKET}/')):
      raise RuntimeError(f'refusing a bucket path outside gs://{BUCKET}: {a}')
  if 'gs' in _RUN:
    return _RUN['gs'](args)
  return subprocess.run(['gcloud', 'storage', *args], capture_output=True, text=True, timeout=timeout)


def gs_put(local, uri):
  """Create-once upload (an attempt prefix is fresh: an object already there is an error)."""
  r = _gs(['cp', '--if-generation-match=0', str(local), uri])
  if r.returncode:
    raise JobError(f'upload {uri}: {r.stderr[-300:]}')


def gs_get(uri, local):
  r = _gs(['cp', uri, str(local)])
  if r.returncode:
    raise JobError(f'download {uri}: {r.stderr[-300:]}')


def attempt_prefix(job, kind):
  area = 'smoke' if kind == 'smoke' else job['area']
  return f'{CFG["out_prefix"]}/{area}/{kind}/{job["job_id"]}-{job["lease"]}'


def upload(files, prefix):
  """{name: local path} -> the attempt prefix; returns {name: sha256}."""
  out = {}
  for name, path in sorted(files.items()):
    out[name] = sha256_file(path)
    gs_put(path, f'{prefix}/{name}')
  return out


def fetch_inputs(job, dest, names_of):
  """Every collected part of a score job, each file sha256-checked against its collected record; every part must be an
  attempt under this run's output prefix."""
  for i in job['inputs']:   # every part checked before the first download
    if not str(i.get('prefix', '')).startswith(f'{CFG["out_prefix"]}/'):
      raise JobError(f'{i.get("job_id")}: input {i.get("prefix")} is not under this run\'s outputs {CFG["out_prefix"]}')
  for i in job['inputs']:
    d = Path(dest) / names_of(i)['dir']
    d.mkdir(parents=True, exist_ok=True)
    for name, want in sorted(i['files'].items()):
      local = d / names_of(i).get(name, name)
      gs_get(f'{i["prefix"]}/{name}', local)
      if sha256_file(local) != want:
        raise JobError(f'{i["job_id"]}: {name} changed in the bucket since it was collected')


# ------------------------------------------------------------------------------------------------------------------- jobs
def _tok_fmt():
  sys.path.insert(0, str(Path(CFG['src']) / 'prompts'))
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  return Tokenizer.from_file(str(Path(CFG['model_dir']) / 'tokenizer.json')), fmt


def _read_jsonl(path):
  return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').split('\n') if l.strip()]


def _common(meta_engine_class, multimodal, evidence, soft, engine_kwargs):
  return dict(protocol_sha256=CFG['protocol_sha256'], loaded_class=meta_engine_class, multimodal=multimodal, soft_tokens=soft,
              image_evidence=[dict(consumed=e.get('consumed'), other=e.get('other'), control=e.get('control')) for e in evidence],
              model_pin_sha256=CFG['protocol']['files']['snapshot.json']['sha256'],
              engine=dict(tensor_parallel_size=engine_kwargs.get('tensor_parallel_size'), max_num_seqs=engine_kwargs.get('max_num_seqs')),
              session_group=CFG['group'], layout=dict(CFG['layout'], chip_group=CFG['chip_group']))


def chart_engine(job, work, smoke):
  """vchart tasks + engine on this chip group; returns (engine dir, meta, record, rows)."""
  py, D = sys.executable, ['--data-dir', CFG['data_dir']]
  tasks = work / 'tasks.jsonl'
  targs = ['--smoke'] if smoke else ['--engines', str(job['parts']), '--engine', str(job['part'])]
  rc, out = run_child([py, '-I', tool('vchart.py'), 'tasks', *P(), *D, '--out', str(tasks), *targs], work / 'tasks.log')
  if rc:
    raise JobError(f'vchart tasks rc {rc}: {fail_line(out)}')
  if not smoke and not (Path(CFG['dev_dir']) / 'dev.ready').is_file():
    raise JobError(f'no dev images on this VM ({CFG["dev_dir"]}/dev.ready): the host setup builds them')
  e = engine_dir('chart')
  _PROGRESS[0](phase='LOADING_ENGINE', loading_since=time.time())
  rc, out = run_child([py, '-I', tool('vchart.py'), 'engine', *P(), *D, '--model-dir', CFG['model_dir'], '--tasks', str(tasks),
                       '--dev-dir', CFG['dev_dir'] if not smoke else str(work / 'no-dev'), '--chip-group', str(CFG['chip_group']),
                       '--out', str(e)], work / 'engine.out', watch=[e / 'engine.log'])
  if rc:
    engine_failed('vchart engine', rc, out, [e / 'engine.log'])
  meta, rec = json.loads((e / 'meta.json').read_text()), json.loads((e / 'vchart.json').read_text())
  return e, meta, rec, _read_jsonl(e / 'generations.jsonl')


def smoke_chart(job, work):
  e, meta, rec, rows = chart_engine(job, work, smoke=True)
  py = sys.executable
  gen = work / 'gen'
  rc, out = run_child([py, '-I', tool('vchart.py'), 'collect', *P(), '--out', str(e), '--gen', str(gen), '--engine', '0'], work / 'collect.log')
  if rc:
    raise JobError(f'vchart collect rc {rc}: {fail_line(out)}')
  rc, out = run_child([py, '-I', tool('vchart.py'), 'score', *P(), '--data-dir', CFG['data_dir'], '--gen', str(gen),
                       '--out', str(work / 'score'), '--smoke'], work / 'score.log')
  if rc:
    raise JobError(f'vchart score rc {rc}: {fail_line(out)}')
  tok, fmt = _tok_fmt()
  soft = soft_tokens(rows, tok, fmt, lambda r: [{'type': 'image'}, {'type': 'text', 'text': r['question']}])
  sc = work / 'score' / 'scored'
  files = {'generations.jsonl': e / 'generations.jsonl', 'meta.json': e / 'meta.json', 'vchart.json': e / 'vchart.json',
           'image-evidence.json': e / 'image-evidence.json', 'chartqa.summary.json': sc / 'chartqa.summary.json',
           'chartqa.scored.jsonl': sc / 'chartqa.scored.jsonl', 'summary.txt': work / 'score' / 'summary.txt'}
  prefix = attempt_prefix(job, 'smoke')
  return dict(_common(meta['loaded_class'], meta['multimodal'], meta['image_evidence'], soft, meta['engine']), op=job['op'],
              items=meta['chartqa'], per_benchmark={'chartqa': meta['chartqa']}, prefix=prefix, files=upload(files, prefix),
              vscore=parse_vscore(out), completion_tokens=meta['completion_tokens'],
              truncated=sum(r['finish_reason'] == 'length' for r in rows), engine_ready_at=rec.get('engine_ready_at'),
              engine_finished_at=rec.get('finished_at'), load_seconds=meta['load_seconds'], generate_seconds=meta['generate_seconds'])


def chart_gen(job, work):
  e, meta, rec, rows = chart_engine(job, work, smoke=False)
  tok, fmt = _tok_fmt()
  soft = soft_tokens(rows[:64], tok, fmt, lambda r: [{'type': 'image'}, {'type': 'text', 'text': r['question']}])
  files = {n: e / n for n in ('generations.jsonl', 'meta.json', 'vchart.json', 'image-evidence.json')}
  prefix = attempt_prefix(job, 'gen')
  return dict(_common(meta['loaded_class'], meta['multimodal'], meta['image_evidence'], soft, meta['engine']), op=job['op'],
              items=meta['chartqa'] + meta['dev'], samples=meta['chartqa'] + meta['dev'], per_benchmark={'chartqa': meta['chartqa'], 'chart_dev': meta['dev']},
              prefix=prefix, files=upload(files, prefix), completion_tokens=meta['completion_tokens'],
              truncated=sum(r['finish_reason'] == 'length' for r in rows), engine_ready_at=rec.get('engine_ready_at'),
              engine_finished_at=rec.get('finished_at'), load_seconds=meta['load_seconds'], generate_seconds=meta['generate_seconds'])


def vrun_engine(job, work, shard, extra):
  r = engine_dir(job['job_id'])
  _PROGRESS[0](phase='LOADING_ENGINE', loading_since=time.time())
  argv = [sys.executable, '-I', '-u', tool('vrun.py'), *P(), '--data-dir', CFG['data_dir'], '--model-dir', CFG['model_dir'],
          '--benchmarks', ','.join(job['benchmarks']), '--shard', shard, '--chip-group', str(CFG['chip_group']), '--out', str(r), *extra]
  if job.get('multi_image'):
    argv.append('--multi-image')
  rc, out = run_child(argv, work / 'vrun.out')
  if rc:
    engine_failed('vrun', rc, out, [work / 'vrun.out'])
  meta, ev = json.loads((r / 'meta.json').read_text()), json.loads((r / 'image-evidence.json').read_text())
  rows = _read_jsonl(r / 'generations.jsonl')
  return r, meta, ev, rows


def _vrun_result(job, r, meta, ev, rows, kind):
  files = {n: r / n for n in ('run.json', 'meta.json', 'generations.jsonl', 'image-evidence.json')}
  return dict(_common(meta['loaded_class'], meta['multimodal'], ev['all_images'], meta['soft_tokens_per_image'], meta['engine']),
              op=job['op'], items=meta['items'], samples=meta['items'], per_benchmark=meta['per_benchmark'], last_image=ev.get('last_image'),
              max_n_images=max(int(x['n_images']) for x in rows), completion_tokens=meta['completion_tokens'],
              truncated=sum(x['finish_reason'] == 'length' for x in rows),
              capped=sum(int(x['budget']) < CFG['protocol']['decoding']['max_tokens'] for x in rows),
              engine_ready_at=meta.get('engine_ready_at'), engine_finished_at=meta.get('finished_at'), load_seconds=meta['load_seconds'],
              generate_seconds=meta['generate_seconds'], versions=meta.get('versions'), prefix=attempt_prefix(job, kind), _files=files)


def smoke_vrun(job, work):
  r, meta, ev, rows = vrun_engine(job, work, '0/1', ['--limit', str(job['limit']), '--pick', job['pick']])
  rc, out = run_child([sys.executable, '-I', tool('vscore.py'), 'score', *P(), '--data-dir', CFG['data_dir'], '--runs', str(r),
                       '--out', str(work / 'score'), '--allow-limit'], work / 'score.log')
  if rc:
    raise JobError(f'vscore rc {rc}: {fail_line(out)}')
  res = _vrun_result(job, r, meta, ev, rows, 'smoke')
  files = dict(res.pop('_files'), **{'summary.json': work / 'score' / 'summary.json', 'scores.jsonl': work / 'score' / 'scores.jsonl'})
  return dict(res, files=upload(files, res['prefix']), vscore=parse_vscore(out))


def vrun_gen(job, work):
  r, meta, ev, rows = vrun_engine(job, work, f'{job["part"]}/{job["parts"]}', [])
  res = _vrun_result(job, r, meta, ev, rows, 'gen')
  return dict(res, files=upload(res.pop('_files'), res['prefix']))


def chart_score(job, work):
  gen = work / 'gen'
  fetch_inputs(job, gen, lambda i: {'dir': '.', 'generations.jsonl': f'w{i["part"]}.jsonl', 'meta.json': f'meta-w{i["part"]}.json',
                                    'vchart.json': f'vchart-w{i["part"]}.json', 'image-evidence.json': f'evidence-w{i["part"]}.json'})
  rc, out = run_child([sys.executable, '-I', tool('vchart.py'), 'score', *P(), '--data-dir', CFG['data_dir'], '--engines', str(job['parts']),
                       '--gen', str(gen), '--out', str(work / 'score')], work / 'score.log')
  if rc:
    raise JobError(f'vchart score rc {rc}: {fail_line(out)}')
  chart = [l for l in out.splitlines() if l.startswith('CHART ')]
  sc = work / 'score' / 'scored'
  files = {n: sc / n for n in ('chartqa.summary.json', 'dev.summary.json', 'chartqa.scored.jsonl', 'dev.scored.jsonl')}
  files['summary.txt'] = work / 'score' / 'summary.txt'
  files['chart-eval.json'] = work / 'score' / 'chart-eval.json'   # the result tokens and visual_protocol_sha256, as cserve's EVAL.json
  ev = json.loads(files['chart-eval.json'].read_text())
  if ev.get('visual_protocol_sha256') != CFG['protocol_sha256']:
    raise JobError(f'vchart score recorded visual protocol {str(ev.get("visual_protocol_sha256"))[:12]}, not the staged one')
  prefix = attempt_prefix(job, 'score')
  return dict(op=job['op'], protocol_sha256=CFG['protocol_sha256'], visual_protocol_sha256=ev['visual_protocol_sha256'],
              inputs=[dict(job_id=i['job_id'], files=i['files']) for i in job['inputs']],
              vscore=parse_vscore(out), chart_line=chart[-1] if chart else '', prefix=prefix, files=upload(files, prefix),
              summary_files=['chartqa.summary.json', 'dev.summary.json', 'summary.txt', 'chart-eval.json'])


def vrun_score(job, work):
  runs = work / 'runs'
  fetch_inputs(job, runs, lambda i: {'dir': f'p{i["part"]:03d}'})
  dirs = [str(runs / f'p{i["part"]:03d}') for i in job['inputs']]
  rc, out = run_child([sys.executable, '-I', tool('vscore.py'), 'score', *P(), '--data-dir', CFG['data_dir'], '--runs', ','.join(dirs),
                       '--out', str(work / 'score')], work / 'score.log')
  if rc:
    raise JobError(f'vscore rc {rc}: {fail_line(out)}')
  prefix = attempt_prefix(job, 'score')
  files = {'summary.json': work / 'score' / 'summary.json', 'scores.jsonl': work / 'score' / 'scores.jsonl'}
  return dict(op=job['op'], protocol_sha256=CFG['protocol_sha256'], inputs=[dict(job_id=i['job_id'], files=i['files']) for i in job['inputs']],
              vscore=parse_vscore(out), prefix=prefix, files=upload(files, prefix), summary_files=['summary.json'])


OPS = dict(smoke_chart=smoke_chart, smoke_vrun=smoke_vrun, chart_gen=chart_gen, vrun_gen=vrun_gen, chart_score=chart_score,
           vrun_score=vrun_score)


def run(job, ctx):
  if job.get('kind') != 'visual' or job.get('op') not in OPS:
    raise JobError(f'not a visual job: {job.get("kind")}/{job.get("op")}')
  free_gb = shutil.disk_usage(CFG['host_base']).free / 2 ** 30
  if free_gb < CFG['job_free_gb']:
    raise JobError(f'{free_gb:.1f} GB free under {CFG["host_base"]}, a job needs {CFG["job_free_gb"]} (nothing is deleted to make room)')
  work = Path(ctx['work'])
  if work.exists():
    shutil.rmtree(work)
  work.mkdir(parents=True)
  try:
    return OPS[job['op']](job, work)
  except (JobError, EngineStartFailed):
    raise
  except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as e:   # a missing or unreadable output
    raise JobError(f'{type(e).__name__}: {str(e)[:600]}') from e
  finally:
    shutil.rmtree(work, ignore_errors=True)
    for d in Path(CFG['engines_dir']).iterdir():   # this chip group's engine outputs (one job at a time per group)
      if d.is_symlink() or not d.is_dir():
        d.unlink()
      else:
        shutil.rmtree(d, ignore_errors=True)
