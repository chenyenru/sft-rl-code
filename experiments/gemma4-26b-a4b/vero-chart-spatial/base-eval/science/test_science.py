"""CPU tests of the 26B base science eval: staged bytes, job split, prompts, generate.py through the shim, the whole pipeline on
fakes (gen -> grade.py -> AGGREGATE -> finalize), GPQA never in a bucket, no double counting, resume, refusals.

Run: python3 -m pytest -q base-eval/science/test_science.py   (no TPU, no bucket, no network: vllm, gcloud storage and
Math-Verify are faked; grade.py and the E4B AGGREGATE run for real against a local stand-in bucket). Failure messages name
problem ids only, never GPQA text.
"""
import ast
import collections
import contextlib
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

HERE = Path(__file__).resolve().parent
BASE_EVAL = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'host'))
import testkit as tk  # noqa: E402
import textgen as tg  # noqa: E402
import science_kind as sk  # noqa: E402


def load(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  m = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(m)
  return m


suite = load('base_eval_suite_science_test', HERE / 'suite.py')
mm = load('science_make_manifest_test', HERE / 'make_manifest.py')
REPO = suite.REPO
EVAL = 'experiments/gemma4-e4b/openr1-sftrl/eval'
C2EEACF = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'
GEMMA_TOKENIZER = Path.home() / '.cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/411aa17b749aa952df1359d2dcea73917a544d9a/tokenizer.json'
TOKENIZER_SHA = '12bac982b793c44b03d52a250a9f0d0b666813da566b910c24a6da0695fd11e6'   # = the 26B's tokenizer.json at 24548b62
LAYOUT_TP8 = dict(name='tp8x1', groups=[list(range(8))], tp=8)
LAYOUT_TP4 = dict(name='tp4x2', groups=[[0, 1, 2, 3], [4, 5, 6, 7]], tp=4)
GPQA = tk.needles(suite.ROWS, {'gpqa_diamond'})
TAG8 = 'placement=tp8x1 (E4B rows: one engine per chip)'


def git(*args):
  return subprocess.check_output(['git', *args], cwd=REPO)


# ------------------------------------------------------------------------------------------------------- staged files
def test_staged_files_are_the_source_bytes():
  files = suite.host_files()
  built = REPO / mm.BUILT_DIR
  assert tk.sha(files[f'proto/{EVAL}/protocol.json']) == suite.PROTOCOL_SHA
  assert suite.PROTOCOL_SHA.startswith('4a7228da5b2e')
  for name, staged in (('protocol.json', f'proto/{EVAL}/protocol.json'), ('benchmarks.jsonl', f'proto/{EVAL}/benchmarks.jsonl')):
    assert files[staged] == (built / name).read_bytes(), name
  for rel, want in suite.MANIFEST['protocol']['git_files'].items():
    b = git('show', f'{C2EEACF}:{rel}')
    assert tk.sha(b) == want and files[f'proto/{rel}'] == b, rel
  assert {rel: tk.sha(b) for rel, b in files.items() if rel.startswith('proto/')} == suite.MANIFEST['staged']
  assert files['science/manifest.json'] == suite.MANIFEST_BYTES
  # the science protocol keeps the pinned (c2eeacf, 062355133fcc) prompt, sampling, scoring, engine, runtime and conversion
  pinned = git('show', f'{C2EEACF}:{EVAL}/protocol.json')
  assert tk.sha(pinned).startswith('062355133fcc')
  assert all(suite.PROTOCOL[k] == json.loads(pinned)[k] for k in mm.KEPT)
  s, e = suite.PROTOCOL['sampling'], suite.PROTOCOL['engine']
  assert (s['temperature'], s['top_p'], s['max_tokens'], s['stop_token_ids'], s['seed']) == (0.6, 0.95, 16384, [1], 0)
  assert (e['max_model_len'], e['max_num_seqs'], e['max_num_batched_tokens'], e['hbm_utilization'], e['prefix_caching']) == (18560, 64, 8192, 0.85, False)
  assert tk.sha(files[f'proto/{EVAL}/benchmarks.jsonl']) == suite.PROTOCOL['benchmarks_sha256']


def test_aggregate_is_the_e4b_runners():
  runner = (REPO / mm.RUNNER).read_bytes()
  agg = (BASE_EVAL / suite.P['aggregate']['file']).read_bytes()
  assert agg == (mm.AGGREGATE_HEADER + mm.aggregate_text(runner)).encode()
  assert tk.sha(agg) == suite.P['aggregate']['sha256']
  assert tk.sha(runner) == suite.P['runner']['sha256'], 'eval_science.py changed since the manifest: check its AGGREGATE'


def test_manifest_is_current():
  r = subprocess.run([sys.executable, str(HERE / 'make_manifest.py'), '--check'], capture_output=True, text=True)
  assert r.returncode == 0, r.stdout + r.stderr


def test_placement_and_engine_settings():
  m = suite.MANIFEST
  assert suite.placement_tag('tp8x1') == 'placement=tp8x1 (E4B rows: one engine per chip)' and m['layout']['preferred'] == 'tp8x1'
  assert m['engine_overrides'] == dict(tensor_parallel_size=[8], max_num_seqs_ladder=[64]) and suite.SEQS_LADDER == [64]
  assert suite.PRIORITY == 'text'
  c8 = suite.group_config(dict(layout=LAYOUT_TP8), 0, 64)
  assert c8['tensor_parallel_size'] == 8 and c8['placement'] == TAG8 and c8['max_num_seqs'] == 64
  assert list(suite.LAYOUTS) == ['tp8x1']   # two TP4 engines per v6e-8 fail on this runtime (coordinator, live on math)
  for bad, g in ((LAYOUT_TP4, 0), (LAYOUT_TP4, 1), (dict(LAYOUT_TP8, tp=4), 0), (dict(LAYOUT_TP4, name='tp8x1'), 0), (dict(name='tp1x8', groups=[[i] for i in range(8)], tp=1), 0),
                 (LAYOUT_TP8, 1)):
    with pytest.raises(ValueError):
      suite.group_config(dict(layout=bad), g, 64)
  assert suite.OUT_PREFIX.startswith('gs://rebecca_europe_west4/') and m['capacity']['zone'] == 'europe-west4-a'


# --------------------------------------------------------------------------------------------------------------- shards
def test_shards_cover_every_problem_sample_once():
  seen = collections.Counter()
  rows = [(None, r) for r in suite.ROWS]
  for j in suite.gen_jobs():
    assert j['idxs'] == tg.part_idxs(rows, j['chunk'], j['part'], j['parts'], suite.CHUNKS)
    for i in j['idxs']:
      assert i % suite.CHUNKS == j['chunk']
      for s in range(suite.ROWS[i]['n']):
        seen[(i, s)] += 1
  want = {(r['idx'], s) for r in suite.ROWS for s in range(r['n'])}
  assert set(seen) == want and set(seen.values()) == {1}
  assert len(want) == 2584 and len(suite.ROWS) == 1198 and suite.CHUNKS == 16
  ids = suite.all_job_ids()
  assert len(ids) == len(set(ids)) == suite.CHUNKS * (suite.PARTS + 1)


def test_ready_jobs_grade_after_all_parts():
  done = {}
  ready = suite.ready_jobs(done)
  assert all(j['op'] == 'gen' for j in ready) and len(ready) == suite.CHUNKS * suite.PARTS
  done[suite.gen_id(3, 0)] = dict(uri='u0', sha256='a' * 64)
  ready = suite.ready_jobs(done)
  assert ready[0]['job_id'] == 'grade-c03' and ready[0]['part_objects'] == [dict(uri='u0', sha256='a' * 64)]
  assert suite.gen_id(3, 0) not in {j['job_id'] for j in ready}
  assert all('problem' not in j for j in ready)   # jobs (kept in the launcher state) carry indices, never text


# --------------------------------------------------------------------------------------------------------------- prompt
def load_shared_format(commit, tmp, files=None):
  d = tmp / f'sf-{commit[:8]}'
  d.mkdir()
  for n in ('shared_format.py', 'shared_system_prompt.txt', 'chat_template.jinja'):
    (d / n).write_bytes(files[f'proto/data/prompts/{n}'] if files else git('show', f'{commit}:data/prompts/{n}'))
  return load(f'shared_format_{d.name}', d / 'shared_format.py')


def sample_rows():
  by = collections.defaultdict(list)
  for r in suite.ROWS:
    by[r['source']].append(r)
  return [r for src in ('gpqa_diamond', 'mmlu_pro_sci') for r in by[src][:3] + by[src][-1:]]


def test_prompt_renders_as_the_e4b_runner(tmp_path):
  e4b = load_shared_format(C2EEACF, tmp_path)
  staged = load_shared_format('staged00', tmp_path, suite.host_files())
  for r in sample_rows():
    a, b = e4b.render(r['problem']), staged.render(r['problem'])
    assert tk.sha(a) == tk.sha(b), r['problem_id']
    assert b.startswith('<bos>' + staged.SYSTEM.strip() + '\n\nUser: ') and b.endswith('\n\nAssistant: <think>\n'), r['problem_id']
    assert e4b.prompt_ids(r['problem'], tk.FakeTok()) == staged.prompt_ids(r['problem'], tk.FakeTok())


def test_prompt_ids_with_cached_tokenizer(tmp_path):
  tokenizers = pytest.importorskip('tokenizers')
  if not GEMMA_TOKENIZER.exists() or tk.sha(GEMMA_TOKENIZER.read_bytes()) != TOKENIZER_SHA:
    pytest.skip('cached Gemma 4 tokenizer.json (the 26B tokenizer bytes) not present')
  try:
    tok = tokenizers.Tokenizer.from_file(str(GEMMA_TOKENIZER))
  except Exception as e:  # pylint: disable=broad-except
    pytest.skip(f'tokenizers {tokenizers.__version__} cannot read it: {e}')
  e4b, staged = load_shared_format(C2EEACF, tmp_path), load_shared_format('staged00', tmp_path, suite.host_files())
  for r in sample_rows():
    a, b = e4b.prompt_ids(r['problem'], tok), staged.prompt_ids(r['problem'], tok)
    assert a == b and b[0] == 2 and b.count(2) == 1 and 1 not in b, r['problem_id']


# ----------------------------------------------------------------------------------------- host fixtures and pipeline
def host_setup(tmp, mp):
  """science_kind set up as on a VM: staged src, fake vllm, fake gcloud bucket, Math-Verify stub, zone check faked."""
  root = tk.install_fake_gcloud(tmp, mp)
  tk.install_math_verify_stub(tmp, mp)
  mp.setitem(sys.modules, 'vllm', tk.fake_vllm())
  mp.setattr(tg, 'vm_zone', lambda: tg.ZONE)
  tk.FakeLLM.built.clear()
  tk.FakeLLM.body = staticmethod(tk.science_body)
  tg._ENGINE.clear()  # pylint: disable=protected-access
  src = tk.stage(suite.host_files(), tmp / 'src')
  cfg = suite.group_config(dict(layout=LAYOUT_TP8), 0, 64)   # the only layout: one TP8 engine
  cfg.update(model_dir=str(tmp / 'model'), grade_python=sys.executable, ready=str(tmp / 'ready.json'))
  (tmp / 'ready.json').write_text(json.dumps(dict(eval_versions=dict(vllm='fake-eval'), grade_versions=dict(mv='fake-grade'), judge={})))
  sk.setup(dict(src=str(src), kind_config=cfg), lambda **kw: None)
  return src, root


def run_job(job, tmp, done, results):
  j = dict(job, lease='L-' + job['job_id'])
  out = sk.run(j, dict(work=str(tmp / 'work' / job['job_id']), session='s', group=0))
  results[job['job_id']] = out
  done[job['job_id']] = suite.check(j, dict(out, job_id=job['job_id'], lease=j['lease']))
  return out


def finalize_line(src, mp, done):
  mp.setattr(sys, 'stdin', io.StringIO(suite.finalize_input(done)))
  mp.setattr(sys, 'argv', ['finalize_science.py', '--src', str(src), '--out-prefix', suite.OUT_PREFIX, '--chunks', str(suite.CHUNKS),
                           '--conversion', json.dumps(suite.MANIFEST['conversion'], sort_keys=True), '--manifest-sha256', suite.MANIFEST_SHA])
  import finalize_science  # pylint: disable=import-outside-toplevel
  buf = io.StringIO()
  with contextlib.redirect_stdout(buf):
    finalize_science.main()   # FINAL or FINAL_FAILED: suite.finalize judges the line, as in the launcher
  return buf.getvalue().strip().splitlines()[-1]


@pytest.fixture(scope='module')
def pipeline(tmp_path_factory):
  """The whole eval on fakes: every gen and grade job through science_kind (generate.py and grade.py unmodified), then
  finalize_science.py (the E4B AGGREGATE) and suite.finalize."""
  tmp = tmp_path_factory.mktemp('science')
  saved_path = list(sys.path)
  with pytest.MonkeyPatch.context() as mp:
    src, root = host_setup(tmp, mp)
    done, results = {}, {}
    while not suite.complete(done):
      run_job(suite.ready_jobs(done)[0], tmp, done, results)
    line = finalize_line(src, mp, done)
    yield dict(tmp=tmp, src=src, root=root, done=done, results=results, line=line, result=suite.finalize(line, done), mp=mp)
  sys.modules.pop('shared_format', None)
  sys.path[:] = saved_path


def test_pipeline_engine_and_prompts(pipeline):
  assert len(tk.FakeLLM.built) == 1   # one engine for the whole worker
  kw = tk.FakeLLM.built[0]
  assert kw == dict(tg.expected_llm_kwargs(suite.PROTOCOL, kw['model']), tensor_parallel_size=8, max_num_seqs=64)
  assert kw['enable_prefix_caching'] is False and kw['max_model_len'] == 18560 and kw['max_num_batched_tokens'] == 8192
  fmt = load_shared_format(C2EEACF, pipeline['tmp'])
  first = suite.ROWS[0]
  assert pipeline['results']['gen-c00-p0of1']['engine']['placement'] == TAG8 == pipeline['results']['gen-c00-p0of1']['placement']
  # every rendered prompt generate.py sent is the E4B runner's prompt_ids of a benchmark row
  rendered = {tk.sha(json.dumps(fmt.prompt_ids(r['problem'], tk.FakeTok()))) for r in suite.ROWS}
  engine = tg._ENGINE['engine']  # pylint: disable=protected-access
  assert isinstance(engine, tk.FakeLLM)
  sent = {tk.sha(json.dumps(p)) for p in engine.prompts}
  assert sent == rendered and len(engine.prompts) == len(suite.ROWS)
  assert tk.sha(json.dumps(engine.prompts[0])) == tk.sha(json.dumps(fmt.prompt_ids(first['problem'], tk.FakeTok())))


def test_pipeline_result(pipeline):
  print(suite.summary_line(pipeline['result']))
  r = pipeline['result']
  assert r['placements_used'] == [TAG8] and r['results_prefix'] == suite.OUT_PREFIX + '/final'
  assert r['eval_versions'] == [dict(vllm='fake-eval')] and r['grade_versions'] == [dict(mv='fake-grade')]
  assert list(r['benchmarks']) == ['gpqa_diamond', 'mmlu_pro_sci']
  g, m = r['benchmarks']['gpqa_diamond'], r['benchmarks']['mmlu_pro_sci']
  assert (g['total'], g['problems'], g['n'], m['total'], m['problems'], m['n']) == (1584, 198, 8, 1000, 1000, 1)
  assert r['samples'] == 2584 and r['problems'] == 1198 and r['parts_reused'] == 0
  for b in (g, m):
    assert 0 < b['extraction_failures'] < b['total'] and 0 < b['truncated'] < b['total'] and 0 <= b['format_invalid'] <= b['total']
    assert b['correct'] == b['letter_correct'] and b['scorer_disagreements'] == 0
  # the per-problem counts cover each problem once with its n samples, and they add up to the totals
  assert sum(v[2] for v in r['per_problem'].values()) == 2584 and len(r['per_problem']) == 1198
  assert r['conversion'] and json.loads(r['conversion'][0])['checkpoint'] == suite.CHECKPOINT
  assert r['generated_tokens'] == sum(d['completion_tokens'] for i, d in pipeline['done'].items() if i.startswith('gen-'))


def test_gpqa_text_never_reaches_a_bucket_or_the_controller(pipeline):
  bench = pipeline['src'] / 'proto' / EVAL / 'benchmarks.jsonl'
  assert tk.leaked(bench.read_bytes(), GPQA) == sorted(GPQA)   # the scanner finds every GPQA problem in its own file
  assert len(GPQA) == 198
  objects = [p for p in pipeline['root'].rglob('*') if p.is_file() and p.name != '.calls.jsonl']
  assert any(p.name.endswith('.raw.jsonl') for p in objects) and any(p.name.endswith('.jsonl.gz') for p in objects)
  assert any(p.name == 'summary.json' for p in objects) and any(p.name == 'conversion-0.json' for p in objects)
  hits = tk.scan_tree(pipeline['root'], GPQA)
  assert not hits, {k: len(v) for k, v in hits.items()}
  # what the controller keeps: job results (inspect included), the final record, the summary line
  kept = json.dumps([pipeline['results'], pipeline['done'], pipeline['result'], suite.summary_line(pipeline['result'])]).encode()
  assert not tk.leaked(kept, GPQA)
  insp = pipeline['results']['gen-c00-p0of1']['inspect']
  assert insp['problem_id'].startswith('mmlupro-')
  # every bucket path used is this suite's prefix in the europe-west4 bucket; the staged rows were never an argument
  calls = [json.loads(x) for x in (pipeline['root'] / '.calls.jsonl').read_text().splitlines()]
  uris = [a for c in calls for a in c if a.startswith('gs://')]
  assert uris and all(u.startswith(suite.OUT_PREFIX + '/') for u in uris)
  assert not any(str(pipeline['src']) in a for c in calls for a in c)


def test_raw_parts_are_redacted_but_otherwise_generate_pys(pipeline):
  part = (pipeline['root'] / suite.OUT_PREFIX[5:] / 'raw' / 'chunk-00.part-0-of-1.raw.jsonl').read_text()
  recs = [json.loads(x) for x in part.splitlines()]
  assert all(tuple(r) == tg.REDACTED_KEYS for r in recs)
  rows = suite.ROWS
  assert all(r['problem_sha256'] == tk.sha(rows[r['idx']]['problem']) for r in recs)
  assert [r['idx'] for r in recs] == suite.chunk_idxs(0)


def test_resume_reuses_the_part_and_collection_does_not_double_count(pipeline):
  tmp, done, mp = pipeline['tmp'], pipeline['done'], pipeline['mp']
  built, prompts = len(tk.FakeLLM.built), len(tg._ENGINE['engine'].prompts)  # pylint: disable=protected-access
  job = next(j for j in suite.gen_jobs() if j['chunk'] == 5)
  again = sk.run(dict(job, lease='retry'), dict(work=str(tmp / 'work' / 'retry'), session='s2', group=0))
  assert again['reused'] and again['sha256'] == done[job['job_id']]['sha256'] and again['engine'] == done[job['job_id']]['engine']
  assert len(tk.FakeLLM.built) == built and len(tg._ENGINE['engine'].prompts) == prompts   # nothing generated again
  # a grade job re-run (e.g. after a lost slice) grades the same merged bytes to the same file
  gjob = dict(kind='science', op='grade', job_id=suite.grade_id(5), chunk=5, parts=1,
              part_objects=[dict(uri=done[job['job_id']]['uri'], sha256=done[job['job_id']]['sha256'])])
  g2 = sk.run(dict(gjob, lease='retry'), dict(work=str(tmp / 'work' / 'retry-g'), session='s2', group=0))
  assert g2['merged_sha256'] == done[suite.grade_id(5)]['merged_sha256'] and g2['jsonl_gz_sha256'] == done[suite.grade_id(5)]['jsonl_gz_sha256']
  # the result is unchanged by the re-run, and a summary that counts any problem twice or leaves one out is refused
  assert g2['attempt_prefix'] != done[suite.grade_id(5)]['attempt_prefix']   # its own prefix: the counted attempt is untouched
  assert suite.finalize(finalize_line(pipeline['src'], mp, done), done)['benchmarks'] == pipeline['result']['benchmarks']
  # a collected attempt whose files changed after collection is refused by finalize
  att = pipeline['root'] / done[suite.grade_id(2)]['attempt_prefix'][5:] / 'chunk-02.jsonl.gz'
  saved_att = att.read_bytes()
  try:
    att.write_bytes(saved_att + b'x')
    with pytest.raises(ValueError, match='FINAL_FAILED|finalize printed'):
      suite.finalize(finalize_line(pipeline['src'], mp, done), done)
  finally:
    att.write_bytes(saved_att)
  f = json.loads(pipeline['line'][6:])
  pid = next(iter(f['summary']['per_problem']))
  bad = json.loads(json.dumps(f))
  bad['summary']['per_problem'][pid] = [c * 2 for c in bad['summary']['per_problem'][pid]]
  with pytest.raises(ValueError):
    suite.finalize('FINAL ' + json.dumps(bad), done)
  bad = json.loads(json.dumps(f))
  del bad['summary']['per_problem'][pid]
  with pytest.raises(ValueError):
    suite.finalize('FINAL ' + json.dumps(bad), done)
  # a part changed in the bucket after collection is refused by the grade job
  obj = pipeline['root'] / done[job['job_id']]['uri'][5:]
  saved = obj.read_bytes()
  try:
    obj.write_bytes(saved.replace(b'"sample": 0', b'"sample": 0 ', 1))
    with pytest.raises(tg.JobError):
      sk.run(dict(gjob, lease='x'), dict(work=str(tmp / 'work' / 'changed'), session='s2', group=0))
  finally:
    obj.write_bytes(saved)


def test_finalize_refuses_wrong_protocol_label_conversion_or_counts(pipeline):
  f, done = json.loads(pipeline['line'][6:]), pipeline['done']
  for mutate in (lambda s: s.update(protocol_sha256=['0' * 64]), lambda s: s.update(labels=['other']),
                 lambda s: s.update(conversion=[json.dumps(dict(checkpoint='gs://rebecca_east5/x', checkpoint_metadata_sha256='0' * 64, converted=3))]),
                 lambda s: s['benchmarks']['gpqa_diamond'].update(correct=s['benchmarks']['gpqa_diamond']['correct'] + 1),
                 lambda s: s['benchmarks']['mmlu_pro_sci'].update(samples=999),
                 lambda s: s['benchmarks']['gpqa_diamond'].update(mean_completion_tokens=-123.0),
                 lambda s: s.update(mean_completion_tokens=-1.0), lambda s: s.update(format_valid=0.5)):
    bad = json.loads(json.dumps(f))
    mutate(bad['summary'])
    with pytest.raises(ValueError):
      suite.finalize('FINAL ' + json.dumps(bad), done)
  bad = json.loads(json.dumps(f))
  bad['counts']['gpqa_diamond']['correct'] += 1
  with pytest.raises(ValueError):
    suite.finalize('FINAL ' + json.dumps(bad), done)
  with pytest.raises(ValueError):
    suite.finalize('FINAL ' + json.dumps(dict(f, aggregate='FAILED', summary=None)), done)
  for mutate in (lambda x: x['chunk_gz_sha256'].update({'3': '0' * 64}), lambda x: x.update(final_prefix=suite.OUT_PREFIX),
                 lambda x: x.update(chunks_read=15)):
    bad = json.loads(json.dumps(f))
    mutate(bad)
    with pytest.raises(ValueError):
      suite.finalize('FINAL ' + json.dumps(bad), done)


# ------------------------------------------------------------------------------------------------ shim, check, guards
def test_shim_refuses_other_engine_arguments():
  want = tg.expected_llm_kwargs(suite.PROTOCOL, '/m')
  for k, v in (('temperature', 1.0), ('max_model_len', 34816), ('enable_prefix_caching', True), ('generation_config', 'auto'),
               ('max_num_seqs', 128), ('tensor_parallel_size', 8)):
    with pytest.raises(RuntimeError):
      tg.engine_kwargs(dict(want, **{k: v}), suite.PROTOCOL, '/m', 8, 64, [8], [64])
  for tp, seqs in ((4, 64), (8, 32), (1, 64)):
    with pytest.raises(RuntimeError):
      tg.engine_kwargs(want, suite.PROTOCOL, '/m', tp, seqs, [8], [64])
  assert tg.engine_kwargs(want, suite.PROTOCOL, '/m', 8, 64, [8], [64])['tensor_parallel_size'] == 8


def gen_result(job):
  per = {}
  for i in job['idxs']:
    r = suite.ROWS[i]
    x = per.setdefault(r['source'], dict(problems=0, samples=0))
    x['problems'] += 1
    x['samples'] += r['n']
  return dict(op='gen', chunk=job['chunk'], part=job['part'], placement=TAG8,
              uri=f'{suite.OUT_PREFIX}/raw/chunk-{job["chunk"]:02d}.part-{job["part"]}-of-1.raw.jsonl', problems=len(job['idxs']),
              samples=suite.expected_samples(job['idxs']), sha256='f' * 64, per_source=per, engine=None)


def test_check_rejects_mismatched_results():
  job = suite.gen_jobs()[5]
  good = gen_result(job)
  assert suite.check(job, good)['sha256'] == 'f' * 64
  for k, v in (('chunk', job['chunk'] + 1), ('samples', 1), ('uri', 'gs://rebecca_east5/x'), ('part', 1), ('placement', 'tp4x2'),
               ('engine', dict(tensor_parallel_size=4)), ('sha256', 'x')):
    with pytest.raises(ValueError):
      suite.check(job, dict(good, **{k: v}))
  g = dict(op='grade', job_id='grade-c00', chunk=0, parts=1, lease='abc')
  per = {}
  for i in suite.chunk_idxs(0):
    x = per.setdefault(suite.ROWS[i]['source'], dict(problems=0, samples=0, correct=0))
    x['problems'] += 1
    x['samples'] += suite.ROWS[i]['n']
  ok = dict(op='grade', chunk=0, protocol_sha256=suite.PROTOCOL_SHA, samples=suite.expected_samples(suite.chunk_idxs(0)), correct=0,
            problems=len(suite.chunk_idxs(0)), grader_errors=0, per_source=per, placement=TAG8, jsonl_gz_sha256='e' * 64,
            json_sha256='d' * 64, attempt_prefix=suite.attempt_prefix(0, 'abc'))
  assert suite.check(g, ok)
  for k, v in (('protocol_sha256', '0' * 64), ('grader_errors', 2), ('samples', 5), ('correct', 3), ('json_sha256', None),
               ('attempt_prefix', suite.attempt_prefix(0, 'other')), ('placement', 'placement=tp2x4 (x)')):
    with pytest.raises(ValueError):
      suite.check(g, dict(ok, **{k: v}))


def test_bucket_guard_refuses_other_buckets_and_staged_files(tmp_path, monkeypatch):
  monkeypatch.setattr(tg.subprocess, 'run', lambda *a, **k: pytest.fail('no gcloud call may be made'))
  src = tk.stage({f'proto/{EVAL}/benchmarks.jsonl': b'{}\n'}, tmp_path / 'src')
  monkeypatch.setitem(tg.CFG, 'src', str(src))
  with pytest.raises(RuntimeError):
    tg._gs(['cp', '/tmp/x', 'gs://rebecca_east5/x'])  # pylint: disable=protected-access
  with pytest.raises(RuntimeError):
    tg.gs_create(src / 'proto' / EVAL / 'benchmarks.jsonl', f'{suite.OUT_PREFIX}/benchmarks.jsonl')
  with pytest.raises(RuntimeError):
    tg.gs_create(src / 'proto' / EVAL / '..' / EVAL.split('/')[-1] / 'benchmarks.jsonl', f'{suite.OUT_PREFIX}/x')


def test_controller_code_makes_no_cloud_storage_call():
  """suite.py and make_manifest.py run on the controller: no gcloud storage / gsutil in the text, no gcloud or Hugging Face
  call at all, and the only subprocess they run is git."""
  for path in (HERE / 'suite.py', HERE / 'make_manifest.py'):
    text = path.read_text()
    for bad in ('gcloud storage', 'gsutil', "'storage'", 'storage.googleapis', 'google.cloud'):
      assert bad not in text, (path.name, bad)
    for node in ast.walk(ast.parse(text)):
      if isinstance(node, (ast.Import, ast.ImportFrom)):
        names = [a.name for a in node.names] + [getattr(node, 'module', None) or '']
        assert not any(n.split('.')[0] in ('huggingface_hub', 'google', 'urllib', 'requests', 'gcsfs') for n in names), (path.name, names)
      f = getattr(node, 'func', None)
      if isinstance(node, ast.Call) and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ('subprocess', 'os'):
        assert node.args and ast.unparse(node.args[0]).startswith("['git'"), (path.name, ast.unparse(node))
      if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(('gcloud', 'gs://')):
        assert node.value.startswith('gs://rebecca_europe_west4/') and 'gcloud' not in node.value, (path.name, node.value)
  # every gcloud storage call in host code uses this region's bucket (textgen's guard) or the protocol's own scripts
  assert re.findall(r"\['gcloud', 'storage'", (HERE / 'host' / 'textgen.py').read_text()) == ["['gcloud', 'storage'"]


def test_setup_script_checks():
  text = (HERE / 'host' / 'setup.sh').read_text()
  assert 'token=False' in text and 'HF_HUB_DISABLE_IMPLICIT_TOKEN=1' in text and 'gcloud' not in text and 'gsutil' not in text
  cfg = suite.host_config()
  assert cfg['runtime_key'] == suite.setup_spec()['key'] and cfg['ready'] == suite.setup_spec()['ready'] and cfg['sandbox'] is None
  assert cfg['eval_packages'] == suite.PROTOCOL['runtime']['packages']
  r = subprocess.run(['bash', '-n', str(HERE / 'host' / 'setup.sh')], capture_output=True, text=True)
  assert r.returncode == 0, r.stderr


def test_launcher_accepts_the_suite(tmp_path, monkeypatch):
  sup, task, bundle = tk.launcher_starts(suite, tmp_path / 'a', monkeypatch, 'tp8x1')
  assert sup.seqs_for() == 64 and task['kind_module'] == 'science/host/science_kind.py'
  kc = task['kind_config']
  assert kc['tensor_parallel_size'] == 8 and kc['max_num_seqs'] == 64 and kc['placement'] == TAG8 and kc['out_prefix'] == suite.OUT_PREFIX
  assert all(tk.sha(bundle[rel]) == want for rel, want in suite.MANIFEST['staged'].items())
  assert bundle['science/host/aggregate_e4b.py'] == (BASE_EVAL / 'science/host/aggregate_e4b.py').read_bytes()
  assert json.loads(bundle['science/host-config.json'])['runtime_key'] == suite.RUNTIME_KEY
  with pytest.raises(ValueError, match='--layout tp8x1'):   # the launcher's default tp4x2 is refused at the worker start
    tk.launcher_starts(suite, tmp_path / 'b', monkeypatch, 'tp4x2')


def test_line_separators_are_escaped_for_grade_py_and_refused_for_aggregate():
  row = suite.ROWS[0]
  text = 'a\u2028b\x85c\u2029d</think><answer>\\boxed{A}</answer><eos>'
  raw = json.dumps(dict(idx=0, problem_id=row['problem_id'], source=row['source'], problem=row['problem'], answer=row['answer'],
                        prompt_tokens=5, samples=[dict(sample=i, text=text, finish_reason='stop', stop_reason=None, completion_tokens=9,
                                                       eos_appended=False) for i in range(row['n'])]), ensure_ascii=False)
  assert len(raw.splitlines()) > 1   # what grade.py's splitlines() would do to generate.py's own line
  red = tg.redact_line(raw, row)
  assert len(red.splitlines()) == 1 and not any(ch in red for ch in tg.SEPARATORS)
  assert json.loads(red)['samples'][0]['text'] == text and json.loads(red)['problem_sha256'] == tk.sha(row['problem'])
  with pytest.raises(tg.JobError):   # a part file with a raw separator is refused
    tg.validate_part(raw.replace(json.dumps(row['problem'], ensure_ascii=False)[1:-1], 'x') + '\n', [0], [(None, row)], 16384, 18560)
  graded = dict(json.loads(red), samples=[dict(s, correct=False, valid=True, reason='ok', predicted='A', reward=0.2)
                                           for s in json.loads(red)['samples']])
  gz = gzip.compress((json.dumps(graded, ensure_ascii=False) + '\n').encode())
  with pytest.raises(tg.JobError, match='AGGREGATE'):
    sk.check_graded(gz, [row['problem_id']])


def test_grader_diagnostics_are_scrubbed():
  q = suite.ROWS[0]['problem'][:80]
  assert sk.scrub(f'Traceback (most recent call last):\n  File "x"\nValueError: {q}') == 'ValueError'
  assert sk.scrub(f'GRADE_FAILED chunk 3: 2 grader errors, e.g. [({q!r}, 1)]') == 'GRADE_FAILED chunk 3: 2 grader errors'
  assert q not in sk.scrub(q) and sk.scrub('') == 'no recognised diagnostic line'


def test_reused_part_without_metadata_has_unknown_placement(pipeline):
  done = pipeline['done']
  job = next(j for j in suite.gen_jobs() if j['chunk'] == 7)
  meta = pipeline['root'] / (done[job['job_id']]['uri'][5:] + '.meta.json')
  saved = meta.read_bytes()
  try:
    meta.unlink()
    out = sk.run(dict(job, lease='nometa'), dict(work=str(pipeline['tmp'] / 'work' / 'nometa'), session='s3', group=0))
    assert out['reused'] and out['engine'] is None and out['placement'] == 'unknown' and out['versions'] is None
    assert suite.check(dict(job, lease='nometa'), dict(out, job_id=job['job_id']))['placement'] == 'unknown'
    with pytest.raises(ValueError):   # 'unknown' only with no engine record
      suite.check(job, dict(out, engine=dict(done[job['job_id']]['engine'])))
  finally:
    meta.write_bytes(saved)


def test_graded_files_with_separators_are_escaped_not_changed():
  row = suite.ROWS[200]   # an MMLU-Pro row
  rec = dict(idx=200, problem_id=row['problem_id'], source=row['source'], problem_sha256=tk.sha(row['problem']), answer=row['answer'],
             prompt_tokens=5, samples=[dict(sample=0, text='x\u2028y\x85z<eos>', finish_reason='stop', stop_reason=None, completion_tokens=3,
                                            eos_appended=False, correct=False, valid=False, reason='r', predicted=None, reward=0.0)])
  gz = gzip.compress((json.dumps(rec, ensure_ascii=False) + '\n').encode(), mtime=0)   # as grade.py writes it
  with pytest.raises(tg.JobError):
    sk.check_graded(gz, [row['problem_id']])
  summ = dict(chunk=8, jsonl_gz_sha256=tk.sha(gz), samples=1)
  out, summ_bytes, n = sk.escaped_graded(gz, summ)
  assert n == 2 and sk.records(out) == sk.records(gz) and json.loads(summ_bytes)['jsonl_gz_sha256'] == tk.sha(out)
  sk.check_graded(out, [row['problem_id']])   # passes: same records, no raw separator
  assert len(gzip.decompress(out).decode().splitlines()) == 1


def test_grade_job_escapes_separator_completions_end_to_end(tmp_path):
  """A completion holding U+2028: generate.py's line would split in grade.py, and grade.py's output in AGGREGATE. The part is
  escaped, grade.py runs, and the job names an escaped copy of its graded file (same records) under <attempt>/escaped."""
  saved_path = list(sys.path)
  with pytest.MonkeyPatch.context() as mp:
    _, root = host_setup(tmp_path, mp)
    tk.FakeLLM.body = staticmethod(lambda k: f'step {k}\x85 more</think><answer>\\boxed{{{"ABCD"[k % 4]}}}</answer>')
    done, results = {}, {}
    run_job(suite.gen_jobs()[0], tmp_path, done, results)
    g = run_job(suite.ready_jobs(done)[0], tmp_path, done, results)
    assert g['attempt_prefix'].endswith('/escaped') and g['separators_escaped'] > 0
    obj = root / g['attempt_prefix'][5:] / 'chunk-00.jsonl.gz'
    assert tk.sha(obj.read_bytes()) == g['jsonl_gz_sha256'] and not any(ch in gzip.decompress(obj.read_bytes()).decode() for ch in tg.SEPARATORS)
    assert any(' ' in s['text'] for r in sk.records(obj.read_bytes()) for s in r['samples'])   # decoded text unchanged
  tk.FakeLLM.body = staticmethod(tk.science_body)
  sys.modules.pop('shared_format', None)
  sys.path[:] = saved_path


def test_run_group_kills_the_whole_group_on_timeout(tmp_path):
  pidfile = tmp_path / 'child.pid'
  script = ('import subprocess, sys, time; c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]); '
            f'open({str(pidfile)!r}, "w").write(str(c.pid)); time.sleep(60)')
  with pytest.raises(subprocess.TimeoutExpired):
    tg.run_group([sys.executable, '-c', script], 3, dict(os.environ), str(tmp_path))
  pid = int(pidfile.read_text())
  for _ in range(50):   # the grandchild (a grader's pool worker, say) is killed with the group
    try:
      os.kill(pid, 0)
    except ProcessLookupError:
      break
    time.sleep(0.1)
  else:
    pytest.fail('the child outlived its group')
  assert tg.run_group([sys.executable, '-c', 'print(7)'], 30, dict(os.environ), str(tmp_path)).stdout.strip() == '7'
