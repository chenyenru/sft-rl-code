"""Math suite of the base-eval launcher (launcher/supervisor.py): Gemma 4 26B-A4B base on the E4B math protocol.

Protocol: experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json (e4b-openr1-math-benchmarks-v1 with OMEGA-500) and the files
it names, staged byte for byte from git at manifest protocol.commit; manifest.json records every sha256 and the launcher refuses
to stage a file that differs. AIME 2026 (n=16), MATH-500 (n=4), GSM8K-Platinum (n=1), OMEGA-500 (n=4): 2,239 problems,
5,689 samples; the SFT/RL prompt (shared_format.prompt_ids), temperature 0.6, top_p 0.95, up to 16,384 new tokens, stop only at
<eos>; Math-Verify grading by grade.py; aggregate.py per benchmark. Only the engine layout differs from the E4B evals (TP4,
two engines per v6e-8; see manifest decided.layout).

Work: 20 protocol chunks x parts_per_chunk gen jobs (math/host/math_kind.py), a grade job per chunk once its parts are
collected, then finalize (math/host/finalize.py) on a VM: aggregate.py's SUMMARY plus per-benchmark answer-extraction counts.
Results: gs://rebecca_europe_west4/.../base-eval/math/<protocol sha12>/<label>/<manifest sha12>/ (stays in Europe) and, on the
controller, results/summary.json and results.txt (one line).

Suite interface: what launcher/supervisor.py reads from base-eval/<suite>/suite.py (one supervisor process per suite; each has
its own run dir base-eval/<suite>/runs/<LABEL>-<MANIFEST_SHA[:12]>/ with its own state, status and run.lock):
  NAME              str, the folder name ('math'); also in unit names, claim shards and host paths
  LABEL             str, the result label (also part of the run dir name)
  MANIFEST          dict; MANIFEST_SHA: sha256 of manifest.json's bytes (keys the run dir)
  HOST_BASE         str, the suite's base directory on the VM (math: /home/rebecca/g426b-base-eval)
  SEQS_LADDER       list of max_num_seqs to try, first = the protocol's; the launcher moves down after an out-of-memory start
  PRIORITY          optional, 'text' (default) or 'visual': a 'visual' suite claims nothing while a text suite is waiting
  PROTOCOL_SHA, OUT_PREFIX   optional, shown in the status file
  host_files()      {path under the staged src dir: bytes}; the launcher adds launcher/host/{worker.py,tracked.py}
  setup_spec()      {script: path under src, key: runtime key, ready: file on the VM that marks setup done}; the script
                    runs once per VM as a unit with env SRC, HOST_BASE, RUNTIME_KEY, HOME
  worker_spec()     {python: interpreter on the VM, kind_module: path under src} (contract in launcher/host/worker.py)
  group_config(placement, group, max_num_seqs)   the kind_config the worker passes to the kind module;
                    placement['layout'] = {name, groups, tp}
  all_job_ids()     every job id; ready_jobs(done) the jobs that may run now, in dispatch order (the launcher skips
                    outstanding and done ones); each job is a dict with job_id, kind, op and whatever the kind module needs
  check(job, result)   validate a collected result, return the record kept in done[job_id]; raise ValueError if wrong
  complete(done)    True when every job is done
  finalize_command(src)   shell command run on one VM of the region; prints one line
  finalize_input(done)    optional: a string sent as the finalize command's stdin (math: the collected grade attempts)
  finalize(line, done)    parse and check that line; return the result dict (the launcher adds placement, experiment,
                    placements and writes results/summary.json)
The kind module should put engine_load_seconds into its progress once its engine is built: the launcher treats an
out-of-memory failure before that as an engine-start OOM and moves down SEQS_LADDER.
  summary_line(result)    one line (the launcher appends '; placement=...')
"""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE_EVAL = HERE.parent
REPO = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=HERE, text=True).strip())
MANIFEST_BYTES = (HERE / 'manifest.json').read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
MANIFEST_SHA = hashlib.sha256(MANIFEST_BYTES).hexdigest()
NAME = 'math'
LABEL = MANIFEST['label']
EVAL = 'experiments/gemma4-e4b/openr1-sftrl/eval'
PROTOCOL_SHA = MANIFEST['protocol']['sha256']
PARTS = MANIFEST['parts_per_chunk']
HOST_BASE = MANIFEST['host_base']
SEQS_LADDER = MANIFEST['engine_overrides']['max_num_seqs_ladder']
PRIORITY = 'text'
OUT_PREFIX = f'{MANIFEST["outputs"]["bucket_prefix"]}/{PROTOCOL_SHA[:12]}/{LABEL}/{MANIFEST_SHA[:12]}'
HOST_FILES = ('math/host/math_kind.py', 'math/host/setup.sh', 'math/host/finalize.py', 'math/manifest.json')
# keyed by what the venvs and the model download depend on: the runtime pins, the model pins and the setup script itself
RUNTIME_KEY = hashlib.sha256(json.dumps(dict(runtime=MANIFEST['runtime'], model=MANIFEST['model'],
                                             setup=hashlib.sha256((HERE / 'host' / 'setup.sh').read_bytes()).hexdigest()),
                                        sort_keys=True).encode()).hexdigest()[:16]


def sha(b):
  return hashlib.sha256(b).hexdigest()


def protocol_blobs():
  """The protocol files from git at the manifest commit, each checked against the manifest sha256."""
  out = {}
  for rel, want in MANIFEST['protocol']['files'].items():
    b = subprocess.check_output(['git', 'show', f'{MANIFEST["protocol"]["commit"]}:{rel}'], cwd=REPO)
    if sha(b) != want:
      raise ValueError(f'{rel} at {MANIFEST["protocol"]["commit"][:12]} has sha256 {sha(b)}, manifest says {want}')
    out[rel] = b
  return out


_BLOBS = {}


def blobs():
  if not _BLOBS:
    _BLOBS.update(protocol_blobs())
  return _BLOBS


PROTOCOL = json.loads(blobs()[f'{EVAL}/protocol.json'])
assert sha(blobs()[f'{EVAL}/protocol.json']) == PROTOCOL_SHA
ROWS = [json.loads(x) for x in blobs()[f'{EVAL}/benchmarks.jsonl'].decode().splitlines()]
assert [r['idx'] for r in ROWS] == list(range(len(ROWS)))
CHUNKS = PROTOCOL['chunks']
N = {name: b['n'] for name, b in PROTOCOL['benchmarks'].items()}


def host_files():
  """{path under the staged src: bytes}: this suite's host code and the protocol files under proto/."""
  files = {rel: (BASE_EVAL / rel).read_bytes() for rel in HOST_FILES}
  files.update({f'proto/{rel}': b for rel, b in blobs().items()})
  return files


def setup_spec():
  return dict(script='math/host/setup.sh', key=RUNTIME_KEY, ready=f'{HOST_BASE}/runtime/setup-{RUNTIME_KEY}.json')


def worker_spec(key=RUNTIME_KEY):
  return dict(python=f'{HOST_BASE}/runtime/venv-eval-{key}/bin/python', kind_module='math/host/math_kind.py')


def group_config(placement, group, max_num_seqs):
  return dict(files=MANIFEST['protocol']['files'], protocol_sha256=PROTOCOL_SHA, out_prefix=OUT_PREFIX, label=LABEL,
              model_dir=f'{HOST_BASE}/models/{MANIFEST["model"]["local_name"]}', parts_per_chunk=PARTS,
              tensor_parallel_size=placement['layout']['tp'], max_num_seqs=max_num_seqs,
              grade_python=f'{HOST_BASE}/runtime/venv-grade-{RUNTIME_KEY}/bin/python',
              eval_versions_file=f'{HOST_BASE}/runtime/eval-versions-{RUNTIME_KEY}.json',
              grade_versions_file=f'{HOST_BASE}/runtime/grade-versions-{RUNTIME_KEY}.json')


# ------------------------------------------------------------------------------------------------------------------ jobs
def chunk_idxs(c):
  return [r['idx'] for r in ROWS if r['idx'] % CHUNKS == c]


def part_idxs(c, j):
  return chunk_idxs(c)[j::PARTS]


def gen_id(c, j):
  return f'gen-c{c:02d}-p{j}of{PARTS}'


def grade_id(c):
  return f'grade-c{c:02d}'


def gen_jobs():
  return [dict(kind='math', op='gen', job_id=gen_id(c, j), chunk=c, part=j, parts=PARTS, idxs=part_idxs(c, j), inspect=(c, j) == (0, 0))
          for c in range(CHUNKS) for j in range(PARTS)]


def all_job_ids():
  return [j['job_id'] for j in gen_jobs()] + [grade_id(c) for c in range(CHUNKS)]


def ready_jobs(done):
  """Jobs that may run now, grade jobs first (a chunk is graded once all its parts are collected), then gen jobs in chunk
  order. The launcher leaves out jobs that are outstanding or done."""
  grades = []
  for c in range(CHUNKS):
    ids = [gen_id(c, j) for j in range(PARTS)]
    if grade_id(c) not in done and all(i in done for i in ids):
      grades.append(dict(kind='math', op='grade', job_id=grade_id(c), chunk=c, parts=PARTS,
                         part_objects=[dict(uri=done[i]['uri'], sha256=done[i]['sha256']) for i in ids]))
  return grades + [j for j in gen_jobs() if j['job_id'] not in done]


def complete(done):
  return all(i in done for i in all_job_ids())


def expected_samples(idxs):
  return sum(ROWS[i]['n'] for i in idxs)


def check(job, s):
  """Validates a collected job result against the job; returns the record kept in the launcher state."""
  if s.get('op') != job['op'] or s.get('chunk') != job['chunk']:
    raise ValueError(f'{job["job_id"]}: result is for {s.get("op")} chunk {s.get("chunk")}')
  if job['op'] == 'gen':
    uri = f'{OUT_PREFIX}/raw/chunk-{job["chunk"]:02d}.part-{job["part"]}-of-{PARTS}.raw.jsonl'
    want = expected_samples(job['idxs'])
    per = s.get('per_source') or {}
    if (s.get('part') != job['part'] or s.get('uri') != uri or s.get('problems') != len(job['idxs']) or s.get('samples') != want
        or len(str(s.get('sha256', ''))) != 64 or sum(p['samples'] for p in per.values()) != want):
      raise ValueError(f'{job["job_id"]}: result does not match the job ({s.get("uri")}, {s.get("problems")} problems, {s.get("samples")} samples)')
    keep = ('uri', 'sha256', 'bytes', 'reused', 'engine', 'problems', 'samples', 'truncated', 'stopped', 'completion_tokens',
            'eos_appended', 'per_source', 'gen_seconds', 'versions')
    return {k: s.get(k) for k in keep}
  want = expected_samples(chunk_idxs(job['chunk']))
  if s.get('protocol_sha256') != PROTOCOL_SHA:
    raise ValueError(f'{job["job_id"]}: graded under protocol {s.get("protocol_sha256")}, not {PROTOCOL_SHA}')
  if s.get('samples') != want or s.get('problems') != len(chunk_idxs(job['chunk'])) or s.get('grader_errors'):
    raise ValueError(f'{job["job_id"]}: {s.get("samples")} samples (want {want}), grader errors {s.get("grader_errors")}')
  if s.get('attempt_prefix') != f'{OUT_PREFIX}/graded/{job["job_id"]}-{job["lease"]}' or any(len(str(s.get(k, ''))) != 64
                                                                                          for k in ('json_sha256', 'jsonl_gz_sha256')):
    raise ValueError(f'{job["job_id"]}: graded files are not this attempt\'s ({s.get("attempt_prefix")})')
  keep = ('protocol_sha256', 'merged_sha256', 'attempt_prefix', 'json_sha256', 'jsonl_gz_sha256', 'problems', 'samples', 'correct', 'valid',
          'truncated', 'timeouts', 'grader_errors', 'completion_tokens', 'per_source', 'grade_seconds', 'versions')
  return {k: s.get(k) for k in keep}


def finalize_input(done):
  """stdin of finalize.py: the collected grade attempt of each chunk (prefix and sha256 of its two files)."""
  return json.dumps(dict(chunks={f'{c:02d}': dict(prefix=done[grade_id(c)]['attempt_prefix'], json_sha256=done[grade_id(c)]['json_sha256'],
                                                  gz_sha256=done[grade_id(c)]['jsonl_gz_sha256']) for c in range(CHUNKS)}))


# -------------------------------------------------------------------------------------------------------------- finalize
def finalize_command(src):
  checkpoint = f'hf {MANIFEST["model"]["repo"]}@{MANIFEST["model"]["revision"]} (snapshot, no conversion)'
  import shlex  # pylint: disable=import-outside-toplevel
  return (f'python3 {src}/math/host/finalize.py --src {src} --out-prefix {OUT_PREFIX} --label {LABEL} '
          f'--checkpoint {shlex.quote(checkpoint)}')


def finalize(line, done):
  """FINAL line -> the result record, after checking it against the protocol and the collected grade results."""
  word, _, rest = line.partition(' ')
  if word != 'FINAL':
    raise ValueError(f'finalize printed {line[:300]!r}')
  f = json.loads(rest)
  s = f.get('summary') or {}
  if f.get('aggregate') != 'SUMMARY':
    raise ValueError(f'aggregate.py said {f.get("aggregate")}: {str(s)[:300]}')
  if s.get('protocol_sha256') != [PROTOCOL_SHA]:
    raise ValueError(f'summary protocol {s.get("protocol_sha256")}, want [{PROTOCOL_SHA}]')
  if f.get('chunks_read') != CHUNKS or s.get('problems') != len(ROWS) or s.get('samples') != sum(r['n'] for r in ROWS):
    raise ValueError(f'summary covers {s.get("problems")} problems / {s.get("samples")} samples from {f.get("chunks_read")} chunks')
  if f.get('final_prefix') != f'{OUT_PREFIX}/final':
    raise ValueError(f'aggregated {f.get("final_prefix")}, not {OUT_PREFIX}/final')
  counts = f['counts']
  collected = {}
  for c in range(CHUNKS):
    for src, p in done[grade_id(c)]['per_source'].items():
      x = collected.setdefault(src, dict.fromkeys(p, 0))
      for k, v in p.items():
        x[k] += v
  bench = {}
  for name in PROTOCOL['benchmark_order']:
    b, k = s['benchmarks'][name], counts[name]
    want_problems = PROTOCOL['benchmarks'][name]['problems']
    if b['problems'] != want_problems or b['samples'] != want_problems * N[name] or k['samples'] != b['samples']:
      raise ValueError(f'{name}: {b["problems"]} problems, {b["samples"]} samples')
    if k['correct'] != round(b['accuracy'] * b['samples']) or k['valid'] != round(b['format_valid'] * b['samples']):
      raise ValueError(f'{name}: recount correct {k["correct"]} / valid {k["valid"]} differ from aggregate.py '
                       f'({b["accuracy"] * b["samples"]:.1f} / {b["format_valid"] * b["samples"]:.1f})')
    if k != collected[name]:   # the final copies are the collected attempts (sha256-checked), so every count must agree
      raise ValueError(f'{name}: recount of the final files {k} differs from the collected grade results {collected[name]}')
    bench[name] = dict(correct=k['correct'], total=b['samples'], problems=b['problems'], n=N[name], accuracy=b['accuracy'],
                       accuracy_se=b['accuracy_se'], pass_at_n=b['pass_at_n'], all_n_correct=b['all_n_correct'],
                       format_valid=b['format_valid'], format_invalid=b['samples'] - k['valid'], truncated_rate=b['truncated'],
                       truncated=k['truncated'], mean_completion_tokens=b['mean_completion_tokens'],
                       extraction_failures=k['extraction_failures'], extraction_failure_rate=k['extraction_failures'] / b['samples'],
                       grader_timeouts=k['timeouts'])
  def distinct(prefix, key):
    return [json.loads(e) for e in sorted({json.dumps(d.get(key), sort_keys=True) for i, d in done.items() if i.startswith(prefix)})]
  gens = [d for i, d in done.items() if i.startswith('gen-')]
  return dict(label=LABEL, model=f'{MANIFEST["model"]["repo"]}@{MANIFEST["model"]["revision"]}', manifest_sha256=MANIFEST_SHA,
              protocol=dict(schema=PROTOCOL['schema'], sha256=PROTOCOL_SHA, commit=MANIFEST['protocol']['commit'],
                            files=MANIFEST['protocol']['files']),
              benchmarks=bench, samples=s['samples'], problems=s['problems'], format_valid=s['format_valid'], truncated=s['truncated'],
              mean_completion_tokens=s['mean_completion_tokens'], timeouts=s['timeouts'], grader_errors=s['grader_errors'],
              invalid_reasons=s.get('invalid_reasons'), conversion=s.get('conversion'), results_prefix=f'{OUT_PREFIX}/final',
              engines=distinct('gen-', 'engine'), eval_versions=distinct('gen-', 'versions'), grade_versions=distinct('grade-', 'versions'),
              parts_reused=sum(bool(d.get('reused')) for d in gens), generated_tokens=sum(d['completion_tokens'] for d in gens))


def summary_line(r):
  parts = [f'{name} {b["correct"]}/{b["total"]} = {100 * b["accuracy"]:.1f} +- {100 * b["accuracy_se"]:.1f}% '
           f'(trunc {100 * b["truncated_rate"]:.1f}%, valid {100 * b["format_valid"]:.1f}%, no-answer {b["extraction_failures"]}, '
           f'{b["mean_completion_tokens"]:.0f} tok)' for name, b in r['benchmarks'].items()]
  return f'{r["label"]} protocol {r["protocol"]["sha256"][:12]}: ' + '; '.join(parts)
