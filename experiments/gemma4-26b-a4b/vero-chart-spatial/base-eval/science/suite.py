"""Science suite of the base-eval launcher (launcher/supervisor.py): Gemma 4 26B-A4B base on the E4B science protocol.

Protocol e4b-science-gpqa-mmlupro-v1, protocol.json sha256 4a7228da5b2e..., exactly as the E4B science rows ran it
(experiments/scp116k-science/eval_science.py): GPQA Diamond 198 problems x n=8 and 1,000 MMLU-Pro physics/chemistry/biology
problems x n=1 (1,198 problems, 2,584 samples); the shared SFT/RL prompt (shared_format.prompt_ids, no chat template),
temperature 0.6, top_p 0.95, up to 16,384 new tokens, stop only at <eos>; Math-Verify grading by grade.py (letter answers);
the runner's AGGREGATE (with its strict letter re-score). Staged byte for byte (manifest.json records every sha256; the built
protocol/rows come from the git-ignored us-east5 run folder, the eval code from git at c2eeacf). Only the engine placement
differs from the E4B rows: one TP8 engine on all 8 chips of a v6e-8 (--layout tp8x1, the only layout: two TP4 engines per
v6e-8 fail on this runtime; manifest decided.placement); every job result carries the layout that made it and the launcher
tags the result with it.

GPQA. benchmarks.jsonl reaches the VM only in the launcher's SSH bundle (upload only; sha256-checked there by the bundle and
again by the job kind) and is never written to a bucket: part and graded files carry problem_sha256 instead of the problem
text (textgen.redact), the host's bucket guard refuses any staged file as an upload source, and nothing returned to the
controller holds GPQA text (the inspect record uses an MMLU-Pro problem).

Work: 16 protocol chunks x parts_per_chunk gen jobs (science/host/science_kind.py), a grade job per chunk once its parts are
collected, then finalize (science/host/finalize_science.py) on a VM: the E4B AGGREGATE's SUMMARY plus per-benchmark answer-
extraction counts. Each grade attempt writes under its own <out>/grade-attempts/cNN-<lease>/; finalize copies exactly the
collected attempts (sha256-checked) to <out>/final/ and aggregates that, so a late or repeated attempt can never replace a
counted one. Results: gs://rebecca_europe_west4/.../base-eval/science/<protocol sha12>/<label>/<manifest sha12>/ (stays in
Europe) and, on the controller, results/summary.json and results.txt (one line).

Suite interface: as documented in math/suite.py (NAME, LABEL, MANIFEST, MANIFEST_SHA, HOST_BASE, SEQS_LADDER, PRIORITY,
PROTOCOL_SHA, OUT_PREFIX, host_files, setup_spec, worker_spec, group_config, all_job_ids, ready_jobs, check, complete,
finalize_command, finalize_input, finalize, summary_line).
"""
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
BASE_EVAL = HERE.parent
REPO = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=HERE, text=True).strip())
MANIFEST_BYTES = (HERE / 'manifest.json').read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
MANIFEST_SHA = hashlib.sha256(MANIFEST_BYTES).hexdigest()
NAME = 'science'
LABEL = MANIFEST['label']
P = MANIFEST['protocol']
PROTOCOL_SHA = P['sha256']
PARTS = MANIFEST['parts_per_chunk']
HOST_BASE = MANIFEST['host_base']
CHECKPOINT = MANIFEST['checkpoint']
SEQS_LADDER = MANIFEST['engine_overrides']['max_num_seqs_ladder']   # the protocol's max_num_seqs only
PRIORITY = 'text'
LAYOUTS = MANIFEST['layout']['options']                             # the launcher's --layout names this suite accepts
OUT_PREFIX = f'{MANIFEST["outputs"]["bucket_prefix"]}/{PROTOCOL_SHA[:12]}/{LABEL}/{MANIFEST_SHA[:12]}'
HOST_FILES = ('science/host/textgen.py', 'science/host/science_kind.py', 'science/host/setup.sh', 'science/host/finalize_science.py',
              P['aggregate']['file'], 'science/manifest.json')
SOURCES = {'gpqa': 'gpqa_diamond', 'mmlupro': 'mmlu_pro_sci'}   # problem_id prefix -> benchmark (eval_science.SOURCES)


def sha(b):
  return hashlib.sha256(b).hexdigest()


def placement_tag(name):
  return f'placement={name} ({MANIFEST["layout"]["note"]})'


TAGS = {placement_tag(n): o['tp'] for n, o in LAYOUTS.items()}   # tag -> tensor_parallel_size


def key16(obj):
  return sha(json.dumps(obj, sort_keys=True).encode())[:16]


def staged_blobs():
  """{path under the staged src: bytes} for the protocol data and code, each checked against the manifest sha256: the built
  protocol.json and benchmarks.jsonl from the run folder (never rebuilt), the eval code from git at the protocol commit."""
  built = REPO / P['built']['dir']
  for name, want in P['built']['files'].items():
    if sha((built / name).read_bytes()) != want:
      raise ValueError(f'{P["built"]["dir"]}/{name} differs from the manifest sha256')
  out = {f'proto/{P["path"]}': (built / 'protocol.json').read_bytes(), f'proto/{P["bench_path"]}': (built / 'benchmarks.jsonl').read_bytes()}
  for rel, want in P['git_files'].items():
    b = subprocess.check_output(['git', 'show', f'{P["commit"]}:{rel}'], cwd=REPO)
    if sha(b) != want:
      raise ValueError(f'{rel} at {P["commit"][:12]} has sha256 {sha(b)}, manifest says {want}')
    out[f'proto/{rel}'] = b
  if {k: sha(v) for k, v in out.items()} != MANIFEST['staged']:
    raise ValueError('staged files differ from manifest "staged"')
  return out


_BLOBS = {}


def blobs():
  if not _BLOBS:
    _BLOBS.update(staged_blobs())
  return _BLOBS


PROTOCOL = json.loads(blobs()[f'proto/{P["path"]}'])
assert sha(blobs()[f'proto/{P["path"]}']) == PROTOCOL_SHA and PROTOCOL['schema'] == P['schema']
ROWS = [json.loads(x) for x in blobs()[f'proto/{P["bench_path"]}'].decode().splitlines()]
assert [r['idx'] for r in ROWS] == list(range(len(ROWS)))
SELECTION = json.loads((REPO / P['built']['dir'] / 'selection.json').read_bytes())
assert [r['problem_id'] for r in ROWS] == SELECTION['problem_ids']
CHUNKS = PROTOCOL['chunks']
N = {name: b['n'] for name, b in PROTOCOL['benchmarks'].items()}
assert CHUNKS == P['chunks'] and len(ROWS) == P['problems'] and sum(r['n'] for r in ROWS) == P['samples']

# host runtime: the eval venv is keyed by its packages and the setup script (the code suite, which runs the same setup.sh,
# shares it); the grading venv and the ready marker are this suite's
SETUP_SHA = sha((BASE_EVAL / 'science/host/setup.sh').read_bytes())
RT = MANIFEST['runtime']
EVAL_KEY = key16(dict(python=RT['python'], packages=RT['eval_packages'], setup=SETUP_SHA))
GRADE_KEY = key16(dict(suite=NAME, python=RT['python'], packages=RT['grade_packages'], setup=SETUP_SHA))
RUNTIME_KEY = key16(dict(suite=NAME, eval=EVAL_KEY, grade=GRADE_KEY, model=MANIFEST['model'], setup=SETUP_SHA, vllm=RT['vllm_torchtpu'],
                         shared_format=MANIFEST['staged']['proto/data/prompts/shared_format.py']))
EVAL_VENV = f'{HOST_BASE}/runtime/venv-eval-text-{EVAL_KEY}'
GRADE_VENV = f'{HOST_BASE}/runtime/venv-grade-{NAME}-{GRADE_KEY}'
MODEL_DIR = f'{HOST_BASE}/models/{MANIFEST["model"]["local_name"]}'
READY = f'{HOST_BASE}/runtime/setup-{NAME}-{RUNTIME_KEY}.json'


def host_config():
  """What science/host/setup.sh needs, generated with the keys above (part of the bundle, so a change re-stages)."""
  m = MANIFEST['model']
  return dict(suite=NAME, runtime_key=RUNTIME_KEY, eval_venv=EVAL_VENV, grade_venv=GRADE_VENV, model_dir=MODEL_DIR, ready=READY,
              python=RT['python'].split()[0], eval_packages=RT['eval_packages'], grade_packages=RT['grade_packages'],
              vllm_torchtpu=RT['vllm_torchtpu'], zone=MANIFEST['capacity']['zone'],
              model=dict(repo=m['repo'], revision=m['revision'], bytes=m['bytes'], files=m['files']),
              prompts='proto/data/prompts', grade_check='math', sandbox=None)


def host_files():
  """{path under the staged src: bytes}: this suite's host code, its manifest and host config, and the protocol files under proto/."""
  files = {rel: (BASE_EVAL / rel).read_bytes() for rel in HOST_FILES}
  if sha(files[P['aggregate']['file']]) != P['aggregate']['sha256']:
    raise ValueError(f'{P["aggregate"]["file"]} differs from the manifest (run science/make_manifest.py --check)')
  files[f'{NAME}/host-config.json'] = (json.dumps(host_config(), indent=1, sort_keys=True) + '\n').encode()
  files.update(blobs())
  return files


def setup_spec():
  return dict(script='science/host/setup.sh', key=RUNTIME_KEY, ready=READY)


def worker_spec(key=RUNTIME_KEY):  # pylint: disable=unused-argument
  return dict(python=f'{EVAL_VENV}/bin/python', kind_module='science/host/science_kind.py')


def layout_name(placement):
  """The placement's layout name when it is one of the manifest's (same groups and tp), else None."""
  lay = placement.get('layout') or {}
  o = LAYOUTS.get(lay.get('name'))
  return lay['name'] if o and lay.get('tp') == o['tp'] and lay.get('groups') == o['groups'] else None


def group_config(placement, group, max_num_seqs):
  """The job kind's config. Refuses a layout the manifest does not list (only tp8x1: start the launcher with --layout tp8x1)."""
  name = layout_name(placement)
  if name is None or not 0 <= group < len(LAYOUTS[name]['groups']):
    raise ValueError(f'science runs only the layouts {sorted(LAYOUTS)} (preferred {MANIFEST["layout"]["preferred"]}); got '
                     f'{(placement.get("layout") or {}).get("name")} group {group}: start the launcher with --layout tp8x1')
  return dict(kind=NAME, files=MANIFEST['staged'], protocol_rel=P['path'], bench_rel=P['bench_path'], protocol_sha256=PROTOCOL_SHA,
              chunks=CHUNKS, out_prefix=OUT_PREFIX, label=LABEL, model_dir=MODEL_DIR, parts_per_chunk=PARTS,
              tensor_parallel_size=LAYOUTS[name]['tp'], allowed_tp=MANIFEST['engine_overrides']['tensor_parallel_size'],
              max_num_seqs=max_num_seqs, seqs_ladder=SEQS_LADDER,
              grade_python=f'{GRADE_VENV}/bin/python', placement=placement_tag(name), inspect_sources=MANIFEST['inspect_sources'],
              ready=READY, manifest_sha256=MANIFEST_SHA)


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
  return [dict(kind=NAME, op='gen', job_id=gen_id(c, j), chunk=c, part=j, parts=PARTS, idxs=part_idxs(c, j), inspect=(c, j) == (0, 0))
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
      grades.append(dict(kind=NAME, op='grade', job_id=grade_id(c), chunk=c, parts=PARTS,
                         part_objects=[dict(uri=done[i]['uri'], sha256=done[i]['sha256']) for i in ids]))
  return grades + [j for j in gen_jobs() if j['job_id'] not in done]


def complete(done):
  return all(i in done for i in all_job_ids())


def expected_samples(idxs):
  return sum(ROWS[i]['n'] for i in idxs)


def per_source_want(idxs):
  out = {}
  for i in idxs:
    r = ROWS[i]
    x = out.setdefault(r['source'], dict(problems=0, samples=0))
    x['problems'] += 1
    x['samples'] += r['n']
  return out


def engine_ok(e):
  """None (a reused part whose metadata is missing) or the protocol engine with only a manifest placement changed."""
  if e is None:
    return True
  E = PROTOCOL['engine']
  return (e.get('placement') in TAGS and e.get('tensor_parallel_size') == TAGS[e['placement']] and e.get('max_num_seqs') == E['max_num_seqs']
          and e.get('max_model_len') == E['max_model_len'] and e.get('max_num_batched_tokens') == E['max_num_batched_tokens']
          and e.get('gpu_memory_utilization') == E['hbm_utilization'] and e.get('enable_prefix_caching') is E['prefix_caching']
          and e.get('seed') == PROTOCOL['sampling']['seed'] and e.get('generation_config') == 'vllm')


def check(job, s):
  """Validates a collected job result against the job; returns the record kept in the launcher state."""
  # a gen result carries the placement that made its samples: 'unknown' only for a reused part whose metadata was lost
  placed = s.get('placement') in TAGS or (job['op'] == 'gen' and s.get('placement') == 'unknown' and s.get('engine') is None)
  if s.get('op') != job['op'] or s.get('chunk') != job['chunk'] or not placed:
    raise ValueError(f'{job["job_id"]}: result is for {s.get("op")} chunk {s.get("chunk")} ({s.get("placement")})')
  if job['op'] == 'gen':
    uri = f'{OUT_PREFIX}/raw/chunk-{job["chunk"]:02d}.part-{job["part"]}-of-{PARTS}.raw.jsonl'
    want = per_source_want(job['idxs'])
    per = s.get('per_source') or {}
    if (s.get('part') != job['part'] or s.get('uri') != uri or s.get('problems') != len(job['idxs'])
        or s.get('samples') != expected_samples(job['idxs']) or not re.fullmatch(r'[0-9a-f]{64}', str(s.get('sha256', '')))
        or {k: dict(problems=v.get('problems'), samples=v.get('samples')) for k, v in per.items()} != want):
      raise ValueError(f'{job["job_id"]}: result does not match the job ({s.get("uri")}, {s.get("problems")} problems, {s.get("samples")} samples)')
    if not engine_ok(s.get('engine')) or (s.get('engine') and s['engine'].get('placement') != s.get('placement')):
      raise ValueError(f'{job["job_id"]}: engine {s.get("engine")} is not the protocol engine at the manifest placement')
    keep = ('uri', 'sha256', 'bytes', 'reused', 'engine', 'placement', 'problems', 'samples', 'truncated', 'stopped', 'completion_tokens',
            'eos_appended', 'per_source', 'gen_seconds', 'versions')
    return {k: s.get(k) for k in keep}
  idxs = chunk_idxs(job['chunk'])
  want = per_source_want(idxs)
  per = s.get('per_source') or {}
  if s.get('protocol_sha256') != PROTOCOL_SHA:
    raise ValueError(f'{job["job_id"]}: graded under protocol {s.get("protocol_sha256")}, not {PROTOCOL_SHA}')
  own = attempt_prefix(job['chunk'], job['lease'])   # or its escaped copy (science_kind.escaped_graded)
  if s.get('attempt_prefix') not in (own, f'{own}/escaped') or not re.fullmatch(r'[0-9a-f]{64}', str(s.get('json_sha256', ''))):
    raise ValueError(f'{job["job_id"]}: graded files at {s.get("attempt_prefix")}, not this attempt\'s {attempt_prefix(job["chunk"], job["lease"])}')
  if (s.get('samples') != expected_samples(idxs) or s.get('problems') != len(idxs) or s.get('grader_errors')
      or {k: dict(problems=v.get('problems'), samples=v.get('samples')) for k, v in per.items()} != want
      or sum(v.get('correct', 0) for v in per.values()) != s.get('correct') or not re.fullmatch(r'[0-9a-f]{64}', str(s.get('jsonl_gz_sha256', '')))):
    raise ValueError(f'{job["job_id"]}: {s.get("samples")} samples (want {expected_samples(idxs)}), grader errors {s.get("grader_errors")}')
  keep = ('protocol_sha256', 'merged_sha256', 'attempt_prefix', 'json_sha256', 'jsonl_gz_sha256', 'placement', 'problems', 'samples',
          'correct', 'valid', 'truncated', 'timeouts', 'grader_errors', 'completion_tokens', 'per_source', 'grade_seconds', 'versions',
          'separators_escaped')
  return {k: s.get(k) for k in keep}


def attempt_prefix(c, lease):
  """Where one grade attempt of chunk c (its lease) writes grade.py's chunk-NN.jsonl.gz and chunk-NN.json."""
  return f'{OUT_PREFIX}/grade-attempts/c{c:02d}-{lease}'


# -------------------------------------------------------------------------------------------------------------- finalize
def finalize_input(done):
  """stdin of finalize_science.py: the collected grade attempt of each chunk (its prefix and the sha256 of its two files)."""
  return json.dumps(dict(chunks={f'{c:02d}': dict(prefix=done[grade_id(c)]['attempt_prefix'], json_sha256=done[grade_id(c)]['json_sha256'],
                                                  gz_sha256=done[grade_id(c)]['jsonl_gz_sha256']) for c in range(CHUNKS)}))


def finalize_command(src):
  return (f'python3 {src}/science/host/finalize_science.py --src {src} --out-prefix {OUT_PREFIX} --chunks {CHUNKS} '
          f'--conversion {shlex.quote(json.dumps(MANIFEST["conversion"], sort_keys=True))} --manifest-sha256 {MANIFEST_SHA}')


def mean_se(xs):
  m = sum(xs) / len(xs)
  return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) if len(xs) > 1 else 0.0)


def summary_error(s):
  """eval_science.summary_error for this run: why AGGREGATE's SUMMARY is not this protocol's full eval of CHECKPOINT, or None.
  Recomputes every accuracy, format-valid rate, SE and letter count from the per-problem counts, which must cover each
  selected problem exactly once with exactly its n samples (no sample counted twice or left out)."""
  if not isinstance(s, dict) or not isinstance(s.get('benchmarks'), dict):
    return 'SUMMARY is not a summary object'
  if s.get('protocol_sha256') != [PROTOCOL_SHA] or s.get('labels') != [LABEL]:
    return f'protocol {s.get("protocol_sha256")} or labels {s.get("labels")} differ from the requested eval'
  conv = [json.loads(c) for c in s.get('conversion') or []]
  want_conv = {k: MANIFEST['conversion'][k] for k in ('checkpoint', 'checkpoint_metadata_sha256', 'converted')}
  if not conv or any({k: c.get(k) for k in want_conv} != want_conv for c in conv):
    return f'conversion records {conv} are not {want_conv}'
  want = {name: (b['problems'], b['problems'] * b['n']) for name, b in PROTOCOL['benchmarks'].items()}
  got = {name: (b.get('problems'), b.get('samples')) for name, b in s['benchmarks'].items() if isinstance(b, dict)}
  if got != want:
    return f'benchmarks cover {got}, not {want}'
  if s.get('problems') != len(ROWS) or s.get('samples') != sum(r['n'] for r in ROWS):
    return f'{s.get("problems")} problems / {s.get("samples")} samples, not {len(ROWS)} / {sum(r["n"] for r in ROWS)}'
  pp, lp = s.get('per_problem'), s.get('per_problem_letter')
  n = {r['problem_id']: r['n'] for r in ROWS}
  if not isinstance(pp, dict) or set(pp) != set(n) or not isinstance(lp, dict) or set(lp) != set(n):
    return 'per-problem counts do not cover the selected problems exactly'
  for pid, c in pp.items():
    if not (isinstance(c, list) and len(c) == 3 and all(type(x) is int for x in c) and c[2] == n[pid]   # noqa: E721
            and 0 <= c[0] <= c[2] and 0 <= c[1] <= c[2]):
      return f'per-problem counts {str(c)[:60]} of {pid[:60]} are not [correct, valid, {n[pid]}]'
    v = lp[pid]
    if not (isinstance(v, list) and len(v) == 2 and all(type(x) is int for x in v) and v[1] == n[pid] and 0 <= v[0] <= v[1]):   # noqa: E721
      return f'letter counts of {pid[:60]} are malformed'
  for name, b in s['benchmarks'].items():
    mine = [pid for pid in pp if SOURCES[pid.split('-', 1)[0]] == name]
    correct, valid = sum(pp[p][0] for p in mine), sum(pp[p][1] for p in mine)
    m, se = mean_se([pp[p][0] / pp[p][2] for p in mine])
    if (correct != b.get('correct') or not math.isclose(correct / b['samples'], b.get('accuracy', -1), abs_tol=1e-12)
        or not math.isclose(valid / b['samples'], b.get('format_valid', -1), abs_tol=1e-12)
        or not math.isclose(se, b.get('accuracy_se', -1), abs_tol=1e-12) or not math.isclose(m, b['accuracy'], abs_tol=1e-12)):
      return f'{name}: accuracy, format-valid rate or SE does not match the per-problem counts'
    if sum(lp[p][0] for p in mine) != b.get('letter_correct'):
      return f'{name}: letter accuracy does not match its per-problem counts'
  return None


def distinct(done, prefix, key):
  return [json.loads(e) for e in sorted({json.dumps(d.get(key), sort_keys=True) for i, d in done.items() if i.startswith(prefix)})]


def finalize(line, done):
  """FINAL line -> the result record, after checking it against the protocol and the collected grade results."""
  word, _, rest = line.partition(' ')
  if word != 'FINAL':
    raise ValueError(f'finalize printed {line[:300]!r}')
  f = json.loads(rest)
  s = f.get('summary') or {}
  if f.get('aggregate') != 'SUMMARY':
    raise ValueError(f'AGGREGATE said {f.get("aggregate")}: {str(f.get("aggregate_line"))[:300]}')
  why = summary_error(s)
  if why:
    raise ValueError(f'SUMMARY rejected: {why}')
  if f.get('chunks_read') != CHUNKS or f.get('final_prefix') != f'{OUT_PREFIX}/final':
    raise ValueError(f'finalize read {f.get("chunks_read")} graded chunks from {f.get("final_prefix")}, not {CHUNKS} from {OUT_PREFIX}/final')
  if f.get('chunk_gz_sha256') != {str(c): done[grade_id(c)]['jsonl_gz_sha256'] for c in range(CHUNKS)}:
    raise ValueError('the aggregated graded files are not the collected attempts')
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
    if (k['samples'] != b['samples'] or k['problems'] != b['problems'] or k['correct'] != b['correct']
        or k['valid'] != round(b['format_valid'] * b['samples']) or k['truncated'] != round(b['truncated'] * b['samples'])
        or not math.isclose(k['completion_tokens'] / b['samples'], b['mean_completion_tokens'], rel_tol=1e-9)):
      raise ValueError(f'{name}: recount {k} differs from AGGREGATE')
    if k != collected[name]:   # the final copies are the collected attempts (sha256-checked), so every count must agree
      raise ValueError(f'{name}: recount of the final files {k} differs from the collected grade results {collected[name]}')
    bench[name] = dict(correct=k['correct'], total=b['samples'], problems=b['problems'], n=N[name], accuracy=b['accuracy'],
                       accuracy_se=b['accuracy_se'], pass_at_n=b['pass_at_n'], all_n_correct=b['all_n_correct'],
                       format_valid=b['format_valid'], format_invalid=b['samples'] - k['valid'], truncated_rate=b['truncated'],
                       truncated=k['truncated'], mean_completion_tokens=b['mean_completion_tokens'],
                       extraction_failures=k['extraction_failures'], extraction_failure_rate=k['extraction_failures'] / b['samples'],
                       grader_timeouts=k['timeouts'], letter_correct=b['letter_correct'], letter_accuracy=b['letter_accuracy'],
                       letter_accuracy_se=b['letter_accuracy_se'], scorer_disagreements=b['scorer_disagreements'])
  tot = {x: sum(counts[name][x] for name in PROTOCOL['benchmark_order']) for x in ('samples', 'valid', 'truncated', 'completion_tokens')}
  if (tot['samples'] != s['samples'] or not math.isclose(tot['valid'] / tot['samples'], s['format_valid'], rel_tol=1e-9)
      or not math.isclose(tot['truncated'] / tot['samples'], s['truncated'], rel_tol=1e-9)
      or not math.isclose(tot['completion_tokens'] / tot['samples'], s['mean_completion_tokens'], rel_tol=1e-9)):
    raise ValueError(f'suite-wide recount {tot} differs from AGGREGATE')
  gens = {i: d for i, d in done.items() if i.startswith('gen-')}
  engines = sorted({json.dumps(d.get('engine'), sort_keys=True) for d in gens.values()})
  return dict(label=LABEL, suite=NAME, model=f'{MANIFEST["model"]["repo"]}@{MANIFEST["model"]["revision"]}', checkpoint=CHECKPOINT,
              manifest_sha256=MANIFEST_SHA, placements_used=sorted({d.get('placement') for i, d in done.items() if i.startswith('gen-')}),
              protocol=dict(schema=PROTOCOL['schema'], sha256=PROTOCOL_SHA, commit=P['commit'], staged=MANIFEST['staged'],
                            aggregate_sha256=P['aggregate']['sha256']),
              benchmarks=bench, samples=s['samples'], problems=s['problems'], format_valid=s['format_valid'], truncated=s['truncated'],
              mean_completion_tokens=s['mean_completion_tokens'], timeouts=s['timeouts'], eos_appended=s.get('eos_appended'),
              invalid_reasons=s.get('invalid_reasons'), conversion=s.get('conversion'), results_prefix=f'{OUT_PREFIX}/final',
              engines=[json.loads(e) for e in engines], layouts=MANIFEST['layout'],
              parts_reused=sum(bool(d.get('reused')) for d in gens.values()), eval_versions=distinct(done, 'gen-', 'versions'),
              grade_versions=distinct(done, 'grade-', 'versions'),
              generated_tokens=sum(d['completion_tokens'] for d in gens.values()),
              per_problem_fields=['correct', 'format_valid', 'samples'], per_problem=s['per_problem'],
              per_problem_letter=s['per_problem_letter'])


def summary_line(r):
  parts = [f'{name} {b["correct"]}/{b["total"]} = {100 * b["accuracy"]:.1f} +- {100 * b["accuracy_se"]:.1f}% '
           f'(trunc {100 * b["truncated_rate"]:.1f}%, valid {100 * b["format_valid"]:.1f}%, no-answer {b["extraction_failures"]}, '
           f'letter {100 * b["letter_accuracy"]:.1f}%, {b["mean_completion_tokens"]:.0f} tok)' for name, b in r['benchmarks'].items()]
  return f'{r["label"]} science protocol {r["protocol"]["sha256"][:12]}: ' + '; '.join(parts)   # the launcher appends the placement
