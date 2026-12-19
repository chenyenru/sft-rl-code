"""Code suite of the base-eval launcher (launcher/supervisor.py): Gemma 4 26B-A4B base on the E4B Codeforces protocol.

Protocol e4b-codeforces-holdout-v1-provisional, protocol.json sha256 2d7ed07f1532... (PROVISIONAL: the user has not confirmed
it; kept byte for byte), exactly as the E4B code rows ran it (experiments/open-r1-codeforces-sftrl/eval_codeforces.py at
9e3af44): 100 held-out Codeforces problems x n=4 (400 samples); the shared SFT/RL prompt (shared_format.prompt_ids, no chat
template), temperature 0.6, top_p 0.95, up to 16,384 new tokens, stop only at <eos>; grade_code.py judges every program on the
official cases inside bubblewrap with prlimit (pass@1 = passed every case); aggregate_code.py. Staged byte for byte from git
at 9e3af44, plus the holdout fixtures DB (1.47 MB, sha256 = the protocol's fixtures_sha256) from the git-ignored E4B run
folder, both only through the launcher's SSH bundle (never a bucket). Only the engine placement differs from the E4B rows: one
TP8 engine on all 8 chips of a v6e-8 (--layout tp8x1, the only layout: two TP4 engines per v6e-8 fail on this runtime;
manifest decided.placement); every job result carries the layout that made it and the launcher tags the result with it.

Sandbox. Host setup installs bubblewrap when missing (as the E4B run_eval.sh), checks its helpers and fails unless the
protocol's grade_code.py --selftest passes; each grade job runs the self-test again and refuses to grade without it, and
grade_code.py itself never runs a program outside bubblewrap.

Work: 8 protocol chunks x parts_per_chunk gen jobs (code/host/code_kind.py, generation by science/host/textgen.py), a grade
job per chunk once its parts are collected, then finalize (code/host/finalize_code.py) on a VM: aggregate_code.py's SUMMARY
plus counts recomputed from the published samples files. Results: gs://rebecca_europe_west4/.../base-eval/code/<protocol
sha12>/<label>/<manifest sha12>/ (stays in Europe) and, on the controller, results/summary.json and results.txt (one line).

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
NAME = 'code'
LABEL = MANIFEST['label']
P = MANIFEST['protocol']
PROTOCOL_SHA = P['sha256']
PARTS = MANIFEST['parts_per_chunk']
HOST_BASE = MANIFEST['host_base']
CHECKPOINT = MANIFEST['checkpoint']
SEQS_LADDER = MANIFEST['engine_overrides']['max_num_seqs_ladder']   # the protocol's max_num_seqs only
PRIORITY = 'text'
LAYOUTS = MANIFEST['layout']['options']                             # the launcher's --layout names this suite accepts
COMMIT_TAG = f'{P["commit"]}+g426b-base-eval-{MANIFEST_SHA[:12]}'   # grade_code.py --commit: the protocol code's commit, this launcher
OUT_PREFIX = f'{MANIFEST["outputs"]["bucket_prefix"]}/{PROTOCOL_SHA[:12]}/{LABEL}/{MANIFEST_SHA[:12]}'
HOST_FILES = ('code/host/code_kind.py', 'code/host/finalize_code.py', 'code/host/setup.sh', 'code/manifest.json',
              'science/host/textgen.py', 'science/host/setup.sh')
STATUSES = ('passed', 'wrong_output', 'timeout', 'execution_error', 'no_program')
STATUS_NOTE = 'PROVISIONAL protocol (e4b-codeforces-holdout-v1-provisional, not confirmed by the user)'


def sha(b):
  return hashlib.sha256(b).hexdigest()


def placement_tag(name):
  return f'placement={name} ({MANIFEST["layout"]["note"]})'


TAGS = {placement_tag(n): o['tp'] for n, o in LAYOUTS.items()}   # tag -> tensor_parallel_size


def key16(obj):
  return sha(json.dumps(obj, sort_keys=True).encode())[:16]


def staged_blobs():
  """{path under the staged src: bytes}: the protocol files from git at the protocol commit and the fixtures DB from the E4B run
  folder, each checked against the manifest sha256."""
  out = {}
  for rel, want in P['git_files'].items():
    b = subprocess.check_output(['git', 'show', f'{P["commit"]}:{rel}'], cwd=REPO)
    if sha(b) != want:
      raise ValueError(f'{rel} at {P["commit"][:12]} has sha256 {sha(b)}, manifest says {want}')
    out[f'proto/{rel}'] = b
  fx = (REPO / P['fixtures']['source']).read_bytes()
  if sha(fx) != P['fixtures']['sha256']:
    raise ValueError(f'{P["fixtures"]["source"]} differs from the manifest sha256')
  out[P['fixtures']['staged']] = fx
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
assert PROTOCOL['fixtures_sha256'] == P['fixtures']['sha256']
ROWS = [json.loads(x) for x in blobs()[f'proto/{P["bench_path"]}'].decode().split('\n') if x.strip()]
assert [r['idx'] for r in ROWS] == list(range(len(ROWS)))
CHUNKS = PROTOCOL['chunks']
N = PROTOCOL['n']
SOURCE = ROWS[0]['source']
assert CHUNKS == P['chunks'] and len(ROWS) == P['problems'] == PROTOCOL['problems'] and {r['n'] for r in ROWS} == {N}
assert {r['source'] for r in ROWS} == {SOURCE}

# host runtime: science/host/setup.sh (run with SUITE=code); the eval venv is shared with the science suite (same packages, same
# setup script); the grading venv and the ready marker are this suite's
SETUP_SHA = sha((BASE_EVAL / 'science/host/setup.sh').read_bytes())
RT = MANIFEST['runtime']
EVAL_KEY = key16(dict(python=RT['python'], packages=RT['eval_packages'], setup=SETUP_SHA))
GRADE_KEY = key16(dict(suite=NAME, python=RT['python'], packages=RT['grade_packages'], setup=SETUP_SHA))
RUNTIME_KEY = key16(dict(suite=NAME, eval=EVAL_KEY, grade=GRADE_KEY, model=MANIFEST['model'], setup=SETUP_SHA, vllm=RT['vllm_torchtpu'],
                         wrapper=sha((BASE_EVAL / 'code/host/setup.sh').read_bytes()), sandbox=MANIFEST['sandbox'],
                         staged=MANIFEST['staged']))
EVAL_VENV = f'{HOST_BASE}/runtime/venv-eval-text-{EVAL_KEY}'
GRADE_VENV = f'{HOST_BASE}/runtime/venv-grade-{NAME}-{GRADE_KEY}'
MODEL_DIR = f'{HOST_BASE}/models/{MANIFEST["model"]["local_name"]}'
READY = f'{HOST_BASE}/runtime/setup-{NAME}-{RUNTIME_KEY}.json'


def host_config():
  """What science/host/setup.sh needs (SUITE=code), generated with the keys above (part of the bundle, so a change re-stages)."""
  m, sb = MANIFEST['model'], MANIFEST['sandbox']
  return dict(suite=NAME, runtime_key=RUNTIME_KEY, eval_venv=EVAL_VENV, grade_venv=GRADE_VENV, model_dir=MODEL_DIR, ready=READY,
              python=RT['python'].split()[0], eval_packages=RT['eval_packages'], grade_packages=RT['grade_packages'],
              vllm_torchtpu=RT['vllm_torchtpu'], zone=MANIFEST['capacity']['zone'],
              model=dict(repo=m['repo'], revision=m['revision'], bytes=m['bytes'], files=m['files']),
              prompts='proto/data/prompts', grade_check='code',
              sandbox=dict(fixtures_rel=sb['fixtures_rel'], fixtures_sha256=sb['fixtures_sha256'], grade_code_rel=sb['grade_code_rel']))


def host_files():
  """{path under the staged src: bytes}: this suite's host code (with the shared science/host/textgen.py and setup.sh), its
  manifest and host config, the protocol files under proto/ and the fixtures DB under fixtures/."""
  files = {rel: (BASE_EVAL / rel).read_bytes() for rel in HOST_FILES}
  files[f'{NAME}/host-config.json'] = (json.dumps(host_config(), indent=1, sort_keys=True) + '\n').encode()
  files.update(blobs())
  return files


def setup_spec():
  return dict(script='code/host/setup.sh', key=RUNTIME_KEY, ready=READY)


def worker_spec(key=RUNTIME_KEY):  # pylint: disable=unused-argument
  return dict(python=f'{EVAL_VENV}/bin/python', kind_module='code/host/code_kind.py')


def layout_name(placement):
  """The placement's layout name when it is one of the manifest's (same groups and tp), else None."""
  lay = placement.get('layout') or {}
  o = LAYOUTS.get(lay.get('name'))
  return lay['name'] if o and lay.get('tp') == o['tp'] and lay.get('groups') == o['groups'] else None


def group_config(placement, group, max_num_seqs):
  """The job kind's config. Refuses a layout the manifest does not list (only tp8x1: start the launcher with --layout tp8x1)."""
  name = layout_name(placement)
  if name is None or not 0 <= group < len(LAYOUTS[name]['groups']):
    raise ValueError(f'code runs only the layouts {sorted(LAYOUTS)} (preferred {MANIFEST["layout"]["preferred"]}); got '
                     f'{(placement.get("layout") or {}).get("name")} group {group}: start the launcher with --layout tp8x1')
  return dict(kind=NAME, files=MANIFEST['staged'], protocol_rel=P['path'], bench_rel=P['bench_path'], protocol_sha256=PROTOCOL_SHA,
              chunks=CHUNKS, out_prefix=OUT_PREFIX, label=LABEL, model_dir=MODEL_DIR, parts_per_chunk=PARTS,
              tensor_parallel_size=LAYOUTS[name]['tp'], allowed_tp=MANIFEST['engine_overrides']['tensor_parallel_size'],
              max_num_seqs=max_num_seqs, seqs_ladder=SEQS_LADDER,
              grade_python=f'{GRADE_VENV}/bin/python', placement=placement_tag(name), inspect_sources=MANIFEST['inspect_sources'],
              ready=READY, manifest_sha256=MANIFEST_SHA, fixtures_rel=MANIFEST['sandbox']['fixtures_rel'],
              fixtures_sha256=MANIFEST['sandbox']['fixtures_sha256'], commit=COMMIT_TAG, checkpoint=CHECKPOINT,
              grade_workers=MANIFEST['grade_workers'], judge_expected=MANIFEST['sandbox']['judge_expected'])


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
    want = expected_samples(job['idxs'])
    per = s.get('per_source') or {}
    if (s.get('part') != job['part'] or s.get('uri') != uri or s.get('problems') != len(job['idxs']) or s.get('samples') != want
        or not re.fullmatch(r'[0-9a-f]{64}', str(s.get('sha256', ''))) or set(per) != {SOURCE}
        or per[SOURCE].get('samples') != want or per[SOURCE].get('problems') != len(job['idxs'])):
      raise ValueError(f'{job["job_id"]}: result does not match the job ({s.get("uri")}, {s.get("problems")} problems, {s.get("samples")} samples)')
    if not engine_ok(s.get('engine')) or (s.get('engine') and s['engine'].get('placement') != s.get('placement')):
      raise ValueError(f'{job["job_id"]}: engine {s.get("engine")} is not the protocol engine at the manifest placement')
    keep = ('uri', 'sha256', 'bytes', 'reused', 'engine', 'placement', 'problems', 'samples', 'truncated', 'stopped', 'completion_tokens',
            'eos_appended', 'per_source', 'gen_seconds', 'versions')
    return {k: s.get(k) for k in keep}
  idxs = chunk_idxs(job['chunk'])
  want = expected_samples(idxs)
  per = (s.get('per_source') or {}).get(SOURCE) or {}
  st = s.get('statuses') or {}
  if s.get('protocol_sha256') != PROTOCOL_SHA or s.get('checkpoint') != CHECKPOINT or s.get('commit') != COMMIT_TAG:
    raise ValueError(f'{job["job_id"]}: graded under protocol {s.get("protocol_sha256")}, checkpoint {s.get("checkpoint")}, commit {s.get("commit")}')
  if (s.get('samples') != want or s.get('problems') != len(idxs) or s.get('grader_errors') or set(s.get('per_source') or {}) != {SOURCE}
      or per.get('samples') != want or per.get('passed') != s.get('passed') or sum(st.get(k, 0) for k in STATUSES) != want
      or st.get('passed') != s.get('passed') or per.get('statuses') != {k: st.get(k, 0) for k in STATUSES}
      or not re.fullmatch(r'[0-9a-f]{64}', str(s.get('jsonl_gz_sha256', ''))) or not re.fullmatch(r'[0-9a-f]{64}', str(s.get('json_sha256', '')))):
    raise ValueError(f'{job["job_id"]}: {s.get("samples")} samples (want {want}), statuses {st}, grader errors {s.get("grader_errors")}')
  keep = ('protocol_sha256', 'merged_sha256', 'jsonl_gz', 'jsonl_gz_sha256', 'json_sha256', 'published', 'judge', 'selftest_judge', 'placement',
          'problems', 'samples', 'passed', 'valid', 'truncated', 'grader_errors', 'completion_tokens', 'statuses', 'per_source',
          'grade_seconds', 'versions')
  return {k: s.get(k) for k in keep}


# -------------------------------------------------------------------------------------------------------------- finalize
def finalize_input(done):
  """stdin of finalize_code.py: the collected grading of each chunk (its samples file's name, both files' sha256); finalize
  aggregates a local snapshot of exactly those bytes."""
  return json.dumps(dict(chunks={f'{c:02d}': dict(jsonl_gz=done[grade_id(c)]['jsonl_gz'], gz_sha256=done[grade_id(c)]['jsonl_gz_sha256'],
                                                  json_sha256=done[grade_id(c)]['json_sha256']) for c in range(CHUNKS)}))


def finalize_command(src):
  return (f'python3 {src}/code/host/finalize_code.py --src {src} --out-prefix {OUT_PREFIX} --label {LABEL} '
          f'--checkpoint {shlex.quote(CHECKPOINT)} --conversion {shlex.quote(json.dumps(MANIFEST["conversion"], sort_keys=True))} '
          f'--manifest-sha256 {MANIFEST_SHA}')


def mean_se(xs):
  m = sum(xs) / len(xs)
  return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) if len(xs) > 1 else 0.0)


def summary_error(s):
  """Why aggregate_code.py's SUMMARY is not this protocol's full eval of CHECKPOINT by this launcher, or None. Recomputes
  pass@1, its SE, format-valid and truncation rates from the per-problem counts, which must cover each problem exactly once
  with exactly n samples (no sample counted twice or left out)."""
  if not isinstance(s, dict) or not isinstance(s.get('per_problem'), dict):
    return 'SUMMARY is not a summary object'
  if s.get('protocol_sha256') != [PROTOCOL_SHA] or s.get('protocol_sha256_expected') != PROTOCOL_SHA or s.get('label') != LABEL:
    return f'protocol {s.get("protocol_sha256")} or label {s.get("label")} differ from the requested eval'
  conv = s.get('conversion') or []
  want_conv = {k: MANIFEST['conversion'][k] for k in ('checkpoint', 'checkpoint_metadata_sha256', 'converted')}
  if s.get('conversion_checkpoints') != [CHECKPOINT] or not conv or any({k: c.get(k) for k in want_conv} != want_conv for c in conv):
    return f'conversion {conv} / {s.get("conversion_checkpoints")} is not {want_conv}'
  if s.get('commits') != [COMMIT_TAG]:
    return f'chunks made by {s.get("commits")}, not {COMMIT_TAG}'
  if (s.get('problems'), s.get('samples'), s.get('samples_per_problem')) != (len(ROWS), len(ROWS) * N, N):
    return f'{s.get("problems")} problems / {s.get("samples")} samples, not {len(ROWS)} / {len(ROWS) * N}'
  pp = s['per_problem']
  if set(pp) != {r['problem_id'] for r in ROWS}:
    return 'per-problem counts do not cover the problems exactly'
  for pid, v in pp.items():
    if not (isinstance(v, list) and len(v) == 4 and all(type(x) is int for x in v) and v[2] == N and all(0 <= x <= N for x in v)):  # noqa: E721
      return f'per-problem counts {v} of {pid} are not [passed, valid, {N}, truncated]'
  st = s.get('statuses') or {}
  passed = sum(v[0] for v in pp.values())
  p1, se = mean_se([pp[r['problem_id']][0] / N for r in ROWS])
  if (sum(st.get(k, 0) for k in STATUSES) != len(ROWS) * N or st.get('passed') != passed
      or not math.isclose(p1, s.get('pass_at_1', -1), abs_tol=1e-12) or not math.isclose(se, s.get('pass_at_1_se', -1), abs_tol=1e-12)
      or not math.isclose(sum(v[1] for v in pp.values()) / (len(ROWS) * N), s.get('format_valid', -1), abs_tol=1e-12)
      or not math.isclose(sum(v[3] for v in pp.values()) / (len(ROWS) * N), s.get('truncated', -1), abs_tol=1e-12)):
    return 'pass@1, SE, statuses, format-valid or truncation rate do not match the per-problem counts'
  pn = sum(1 for v in pp.values() if v[0]) / len(pp)
  if not math.isclose(pn, s['pass_at'][str(N)]['mean'], abs_tol=1e-12):
    return f'pass@{N} does not match the per-problem counts'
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
    raise ValueError(f'aggregate_code.py said {f.get("aggregate")}: {str(f.get("aggregate_line"))[:300]}')
  why = summary_error(s)
  if why:
    raise ValueError(f'SUMMARY rejected: {why}')
  if f.get('chunks_read') != CHUNKS:
    raise ValueError(f'finalize read {f.get("chunks_read")} published chunks, not {CHUNKS}')
  k = f['counts'].get(SOURCE) or {}
  n_total = len(ROWS) * N
  if (k.get('samples') != n_total or k.get('problems') != len(ROWS) or k.get('passed') != s['statuses']['passed']
      or k.get('statuses') != {x: s['statuses'][x] for x in STATUSES} or k.get('valid') != round(s['format_valid'] * n_total)
      or k.get('truncated') != round(s['truncated'] * n_total)
      or not math.isclose(k.get('completion_tokens', -1) / n_total, s.get('mean_completion_tokens', -1), rel_tol=1e-9)):
    raise ValueError(f'recount {k} differs from aggregate_code.py')
  # each chunk's create-once marker names one samples file, and a grade job counts the published one (its own, or an earlier
  # attempt's on CHUNK_ALREADY_DONE), so the published files must be exactly the collected ones
  if f.get('chunk_gz_sha256') != {str(c): done[grade_id(c)]['jsonl_gz_sha256'] for c in range(CHUNKS)}:
    raise ValueError('the published samples files are not the collected ones')
  if f.get('marker_sha256') != {str(c): done[grade_id(c)]['json_sha256'] for c in range(CHUNKS)}:
    raise ValueError('the aggregated chunk markers are not the collected ones')
  if f.get('per_problem') != s['per_problem']:   # aggregate_code.py read the markers; the samples files must agree per problem
    raise ValueError('per-problem counts from the samples files differ from aggregate_code.py\'s')
  collected = {x: sum(done[grade_id(c)]['statuses'].get(x, 0) for c in range(CHUNKS)) for x in STATUSES}
  if collected != k['statuses'] or sum(done[grade_id(c)]['valid'] for c in range(CHUNKS)) != k['valid']:
    raise ValueError(f'published recount {k["statuses"]} differs from the collected grade results {collected}')
  expected = MANIFEST['sandbox']['judge_expected']
  judges = [json.loads(j) for j in s.get('judge') or []]
  if judges != [expected]:   # the programs ran under another bubblewrap or /usr/bin/python3 than the E4B rows'
    raise ValueError(f'judge {judges} differs from the E4B rows\' {expected}')
  gens = {i: d for i, d in done.items() if i.startswith('gen-')}
  engines = sorted({json.dumps(d.get('engine'), sort_keys=True) for d in gens.values()})
  st = s['statuses']
  bench = {SOURCE: dict(correct=st['passed'], total=n_total, problems=len(ROWS), n=N, accuracy=s['pass_at_1'], accuracy_se=s['pass_at_1_se'],
                        pass_at_n=s['pass_at'][str(N)]['mean'], pass_at_n_se=s['pass_at'][str(N)]['se'], pass_at=s['pass_at'],
                        format_valid=s['format_valid'], format_invalid=n_total - k['valid'], truncated_rate=s['truncated'],
                        truncated=k['truncated'], mean_completion_tokens=s['mean_completion_tokens'],
                        extraction_failures=st['no_program'], extraction_failure_rate=st['no_program'] / n_total, statuses=st,
                        by_rating=s['by_rating'])}
  return dict(label=LABEL, suite=NAME, model=f'{MANIFEST["model"]["repo"]}@{MANIFEST["model"]["revision"]}', checkpoint=CHECKPOINT,
              manifest_sha256=MANIFEST_SHA, placements_used=sorted({d.get('placement') for i, d in done.items() if i.startswith('gen-')}), protocol_status=STATUS_NOTE,
              protocol=dict(schema=PROTOCOL['schema'], sha256=PROTOCOL_SHA, commit=P['commit'], staged=MANIFEST['staged']),
              commit=COMMIT_TAG, benchmarks=bench, samples=n_total, problems=len(ROWS), format_valid=s['format_valid'], truncated=s['truncated'],
              mean_completion_tokens=s['mean_completion_tokens'], eos_appended=s.get('eos_appended'), invalid_reasons=s.get('invalid_reasons'),
              conversion=s.get('conversion'), judge=judges, out_prefix=OUT_PREFIX, engines=[json.loads(e) for e in engines],
              layouts=MANIFEST['layout'], parts_reused=sum(bool(d.get('reused')) for d in gens.values()), eval_versions=distinct(done, 'gen-', 'versions'),
              grade_versions=distinct(done, 'grade-', 'versions'), generated_tokens=sum(d['completion_tokens'] for d in gens.values()),
              per_problem_fields=['passed', 'valid', 'samples', 'truncated'], per_problem=s['per_problem'])


def summary_line(r):
  b = r['benchmarks'][SOURCE]
  st = b['statuses']
  return (f'{r["label"]} code protocol {r["protocol"]["sha256"][:12]} [{r["protocol_status"]}]: {SOURCE} '   # launcher appends the placement
          f'{b["correct"]}/{b["total"]} pass@1 = {100 * b["accuracy"]:.2f} +- {100 * b["accuracy_se"]:.2f}% '
          f'(pass@{b["n"]} {100 * b["pass_at_n"]:.1f}%, trunc {100 * b["truncated_rate"]:.1f}%, valid {100 * b["format_valid"]:.1f}%, '
          f'no-program {b["extraction_failures"]}, wrong {st["wrong_output"]}, exec-err {st["execution_error"]}, timeout {st["timeout"]}, '
          f'{b["mean_completion_tokens"]:.0f} tok)')
