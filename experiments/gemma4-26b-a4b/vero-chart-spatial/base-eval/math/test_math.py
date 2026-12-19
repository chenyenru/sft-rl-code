"""CPU tests of the 26B base math eval: protocol files, shards, prompt, generate.py through the shim, merge, results.

Run: python3 -m pytest -q base-eval/math/test_math.py   (the token-id test needs tokenizers >= 0.21 and the cached Gemma 4
tokenizer.json; it is skipped otherwise)
"""
import collections
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'host'))
import suite  # noqa: E402
import math_kind as mk  # noqa: E402

REPO = suite.REPO
EVAL = suite.EVAL
GEMMA_TOKENIZER = Path.home() / '.cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/411aa17b749aa952df1359d2dcea73917a544d9a/tokenizer.json'
TOKENIZER_SHA = '12bac982b793c44b03d52a250a9f0d0b666813da566b910c24a6da0695fd11e6'   # = the 26B's tokenizer.json at 24548b62


def git(*args):
  return subprocess.check_output(['git', *args], cwd=REPO)


def sha(b):
  return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------------- protocol files
def test_protocol_files_are_heads_bytes():
  files = suite.MANIFEST['protocol']['files']
  assert set(files) == {f'{EVAL}/{n}' for n in ('protocol.json', 'benchmarks.jsonl', 'generate.py', 'grade.py', 'aggregate.py',
                                                 'build_benchmarks.py')} | {'data/prompts/shared_format.py', 'data/prompts/shared_system_prompt.txt',
                                                                             'data/prompts/chat_template.jinja'}
  for rel, want in files.items():
    assert sha(git('show', f'HEAD:{rel}')) == want, rel
    assert sha((REPO / rel).read_bytes()) == want, f'{rel}: working tree differs from HEAD'
  assert suite.PROTOCOL_SHA.startswith('e7af1eda6396')
  assert suite.PROTOCOL['schema'] == 'e4b-openr1-math-benchmarks-v1'
  assert suite.PROTOCOL['benchmark_order'] == ['aime26', 'math500', 'gsm8k_platinum', 'omega500']
  assert {k: b['n'] for k, b in suite.PROTOCOL['benchmarks'].items()} == dict(aime26=16, math500=4, gsm8k_platinum=1, omega500=4)
  s = suite.PROTOCOL['sampling']
  assert (s['temperature'], s['top_p'], s['max_tokens'], s['stop_token_ids']) == (0.6, 0.95, 16384, [1])
  assert sha(suite.blobs()[f'{EVAL}/benchmarks.jsonl']) == suite.PROTOCOL['benchmarks_sha256']


def test_manifest_is_current():
  r = subprocess.run([sys.executable, str(HERE / 'make_manifest.py'), '--check'], capture_output=True, text=True)
  assert r.returncode == 0, r.stdout + r.stderr


def test_staged_files_are_the_blobs():
  files = suite.host_files()
  for rel, want in suite.MANIFEST['protocol']['files'].items():
    assert sha(files[f'proto/{rel}']) == want
  assert files['math/manifest.json'] == suite.MANIFEST_BYTES


# --------------------------------------------------------------------------------------------------------------- shards
def test_shards_cover_every_problem_sample_once():
  seen = collections.Counter()
  for j in suite.gen_jobs():
    assert j['idxs'] == mk.part_idxs([(None, r) for r in suite.ROWS], j['chunk'], j['part'], j['parts'], suite.CHUNKS)
    for i in j['idxs']:
      assert i % suite.CHUNKS == j['chunk']
      for s in range(suite.ROWS[i]['n']):
        seen[(i, s)] += 1
  want = {(r['idx'], s) for r in suite.ROWS for s in range(r['n'])}
  assert set(seen) == want and set(seen.values()) == {1}
  assert len(want) == 5689 and len(suite.ROWS) == 2239
  ids = suite.all_job_ids()
  assert len(ids) == len(set(ids)) == suite.CHUNKS * (suite.PARTS + 1)


def test_ready_jobs_grade_after_all_parts():
  done = {}
  ready = suite.ready_jobs(done)
  assert all(j['op'] == 'gen' for j in ready) and len(ready) == suite.CHUNKS * suite.PARTS
  done[suite.gen_id(3, 0)] = dict(uri='u0', sha256='a' * 64)
  assert not any(j['op'] == 'grade' for j in suite.ready_jobs(done))
  done[suite.gen_id(3, 1)] = dict(uri='u1', sha256='b' * 64)
  ready = suite.ready_jobs(done)
  assert ready[0]['job_id'] == 'grade-c03' and ready[0]['part_objects'] == [dict(uri='u0', sha256='a' * 64), dict(uri='u1', sha256='b' * 64)]
  assert suite.gen_id(3, 0) not in {j['job_id'] for j in ready}


# --------------------------------------------------------------------------------------------------------------- prompt
def load_shared_format(commit, tmp):
  d = tmp / commit[:8]
  d.mkdir()
  for n in ('shared_format.py', 'shared_system_prompt.txt', 'chat_template.jinja'):
    (d / n).write_bytes(git('show', f'{commit}:data/prompts/{n}'))
  spec = importlib.util.spec_from_file_location(f'shared_format_{commit[:8]}', d / 'shared_format.py')
  m = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(m)
  return m


def sample_problems():
  by = collections.defaultdict(list)
  for r in suite.ROWS:
    by[r['source']].append(r)
  return [r for src in ('aime26', 'math500', 'gsm8k_platinum', 'omega500') for r in by[src][:3] + by[src][-1:]]


def test_prompt_head_equals_c2eeacf(tmp_path):
  old, new = load_shared_format('c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774', tmp_path), load_shared_format(suite.MANIFEST['protocol']['commit'], tmp_path)
  for r in sample_problems():
    a, b = old.render(r['problem']), new.render(r['problem'])
    assert a == b
    assert b.startswith('<bos>' + new.SYSTEM.strip() + '\n\nUser: ') and b.endswith('\n\nAssistant: <think>\n')


def test_prompt_ids_with_cached_tokenizer(tmp_path):
  tokenizers = pytest.importorskip('tokenizers')
  if not GEMMA_TOKENIZER.exists() or sha(GEMMA_TOKENIZER.read_bytes()) != TOKENIZER_SHA:
    pytest.skip('cached Gemma 4 tokenizer.json (the 26B tokenizer bytes) not present')
  try:
    tok = tokenizers.Tokenizer.from_file(str(GEMMA_TOKENIZER))
  except Exception as e:  # pylint: disable=broad-except
    pytest.skip(f'tokenizers {tokenizers.__version__} cannot read it: {e}')
  old, new = load_shared_format('c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774', tmp_path), load_shared_format(suite.MANIFEST['protocol']['commit'], tmp_path)
  for r in sample_problems():
    a, b = old.prompt_ids(r['problem'], tok), new.prompt_ids(r['problem'], tok)
    assert a == b and b[0] == 2 and b.count(2) == 1 and 1 not in b


# ----------------------------------------------------------------------------------------- generate.py through the shim
class FakeTok:
  """Char-level stand-in: <bos> -> 2, <eos> -> 1, other characters -> ord + 10."""

  def encode(self, text, add_special_tokens=False):
    assert not add_special_tokens
    ids = []
    while text:
      if text.startswith('<bos>'):
        ids.append(2)
        text = text[5:]
      elif text.startswith('<eos>'):
        ids.append(1)
        text = text[5:]
      else:
        ids.append(ord(text[0]) + 10)
        text = text[1:]
    return ids

  def decode(self, ids, skip_special_tokens=False):
    assert not skip_special_tokens
    return ''.join('<bos>' if i == 2 else '<eos>' if i == 1 else chr(i - 10) for i in ids)


class FakeLLM:
  built = []

  def __init__(self, **kw):
    FakeLLM.built.append(kw)
    self.tok = FakeTok()
    self.prompts = []

  def get_tokenizer(self):
    return self.tok

  def generate(self, prompts, sampling_params, use_tqdm=False):
    outs = []
    for p, sp in zip(prompts, sampling_params):
      ids = p['prompt_token_ids']
      self.prompts.append(ids)
      key = sha(json.dumps(ids).encode())
      samples = []
      for i in range(sp.n):
        k = int(key[i % 60:i % 60 + 4], 16)
        body = self.tok.encode(f'reason {k}</think><answer>\\boxed{{{k % 7}}}</answer>')
        if k % 3 == 0:   # truncated
          samples.append(types.SimpleNamespace(token_ids=body[:50], finish_reason='length', stop_reason=None))
        elif k % 3 == 1:   # stopped, <eos> kept in token_ids
          samples.append(types.SimpleNamespace(token_ids=body + [1], finish_reason='stop', stop_reason=None))
        else:   # stopped, <eos> left out (generate.py appends it)
          samples.append(types.SimpleNamespace(token_ids=body, finish_reason='stop', stop_reason=None))
      outs.append(types.SimpleNamespace(prompt_token_ids=list(ids), outputs=samples))
    return outs


class FakeSamplingParams:
  def __init__(self, **kw):
    assert 'seed' not in kw and 'top_k' not in kw and 'min_p' not in kw
    self.__dict__.update(kw)


@pytest.fixture
def host(tmp_path, monkeypatch):
  """math_kind set up as on a VM (staged proto/ tree, a fake vllm), without the zone check."""
  src = tmp_path / 'src'
  for rel, b in suite.host_files().items():
    (src / rel).parent.mkdir(parents=True, exist_ok=True)
    (src / rel).write_bytes(b)
  fake = types.ModuleType('vllm')
  fake.LLM, fake.SamplingParams = FakeLLM, FakeSamplingParams
  monkeypatch.setitem(sys.modules, 'vllm', fake)
  monkeypatch.setattr(mk, 'vm_zone', lambda: mk.ZONE)
  FakeLLM.built.clear()
  mk._ENGINE.clear()  # pylint: disable=protected-access
  cfg = suite.group_config(dict(layout=dict(tp=4)), 0, 64)
  cfg['model_dir'] = str(tmp_path / 'model')
  mk.setup(dict(src=str(src), kind_config=cfg), lambda **kw: None)
  yield src
  sys.modules.pop('shared_format', None)


def run_gen(tmp_path, chunk, idxs, name):
  problems = tmp_path / f'{name}.jsonl'
  problems.write_bytes(b''.join(mk.ROWS[i][0] for i in idxs))
  out = tmp_path / name
  mk.run_generate(problems, chunk, out)
  return (out / f'chunk-{chunk:02d}.raw.jsonl').read_text()


def test_generate_through_shim_and_merge_equals_whole_chunk(host, tmp_path):
  c = 0
  parts = [run_gen(tmp_path, c, suite.part_idxs(c, j), f'p{j}') for j in range(suite.PARTS)]
  whole = run_gen(tmp_path, c, suite.chunk_idxs(c), 'whole')
  # one engine for the whole worker; generate.py's own arguments, with only tensor_parallel_size changed
  assert len(FakeLLM.built) == 1
  kw = FakeLLM.built[0]
  assert kw == dict(mk.expected_llm_kwargs(suite.PROTOCOL, mk.CFG['model_dir']), tensor_parallel_size=4, max_num_seqs=64)
  merged = mk.merge_parts(parts, suite.chunk_idxs(c), mk.ROWS, 16384, [suite.part_idxs(c, j) for j in range(suite.PARTS)])
  assert merged == whole
  stats = mk.validate_part(merged, suite.chunk_idxs(c), mk.ROWS, 16384)
  assert stats['samples'] == suite.expected_samples(suite.chunk_idxs(c))
  # the prompts generate.py sent are shared_format.prompt_ids at HEAD
  import shared_format as fmt  # pylint: disable=import-outside-toplevel
  first = json.loads(merged.split('\n', 1)[0])
  assert first['prompt_tokens'] == len(fmt.prompt_ids(first['problem'], FakeTok()))
  assert any(s['eos_appended'] for line in merged.splitlines() for s in json.loads(line)['samples'])


def test_shim_refuses_other_engine_arguments(host):
  want = mk.expected_llm_kwargs(suite.PROTOCOL, mk.CFG['model_dir'])
  for k, v in (('temperature', 1.0), ('max_model_len', 34816), ('enable_prefix_caching', True), ('generation_config', 'auto')):
    with pytest.raises(RuntimeError):
      mk.engine_kwargs(dict(want, **{k: v}), suite.PROTOCOL, mk.CFG['model_dir'], 4, 64)
  with pytest.raises(RuntimeError):
    mk.engine_kwargs(want, suite.PROTOCOL, mk.CFG['model_dir'], 4, 48)


def test_validate_and_merge_refuse_bad_parts(host, tmp_path):
  c = 1
  p0 = run_gen(tmp_path, c, suite.part_idxs(c, 0), 'a')
  p1 = run_gen(tmp_path, c, suite.part_idxs(c, 1), 'b')
  wants = [suite.part_idxs(c, j) for j in range(2)]
  with pytest.raises(mk.JobError):   # parts swapped
    mk.merge_parts([p1, p0], suite.chunk_idxs(c), mk.ROWS, 16384, wants)
  with pytest.raises(mk.JobError):   # a part missing
    mk.merge_parts([p0, p0], suite.chunk_idxs(c), mk.ROWS, 16384, [wants[0], wants[0]])
  lines = p0[:-1].split('\n')
  r = json.loads(lines[0])
  r['samples'] = r['samples'][:-1]
  with pytest.raises(mk.JobError):   # a sample short
    mk.validate_part('\n'.join([json.dumps(r)] + lines[1:]) + '\n', wants[0], mk.ROWS, 16384)
  with pytest.raises(mk.JobError):   # truncated file
    mk.validate_part(p0[:-1], wants[0], mk.ROWS, 16384)


# --------------------------------------------------------------------------------------------------------------- results
def graded_gz(recs):
  return gzip.compress(('\n'.join(json.dumps(r) for r in recs) + '\n').encode())


def test_graded_counts_and_extraction_failures():
  recs = [dict(problem_id='aime26-01', samples=[
      dict(correct=True, valid=True, finish_reason='stop', predicted='5', reason='ok', completion_tokens=10),
      dict(correct=False, valid=False, finish_reason='length', predicted=None, reason='no <eos>', completion_tokens=16384),
      dict(correct=False, valid=False, finish_reason='stop', predicted=' ', reason='x', completion_tokens=7),
      dict(correct=False, valid=None, finish_reason='stop', predicted=None, reason='timeout', completion_tokens=7)]),
      dict(problem_id='gsm8kp-0001', samples=[dict(correct=False, valid=True, finish_reason='stop', predicted='3', reason='ok', completion_tokens=4)])]
  c = mk.graded_counts(graded_gz(recs))
  assert c['aime26'] == dict(problems=1, samples=4, correct=1, valid=1, truncated=1, extraction_failures=2, timeouts=1, completion_tokens=16408)
  assert c['gsm8k_platinum']['samples'] == 1 and c['gsm8k_platinum']['extraction_failures'] == 0


def fake_done_and_final():
  """done records and a FINAL line as finalize.py would print them for a run where every sample of problem idx%5==0 is right."""
  done, counts, bench = {}, {}, {}
  per_bench = collections.defaultdict(list)
  for r in suite.ROWS:
    per_bench[r['source']].append(r)
  for c in range(suite.CHUNKS):
    for j in range(suite.PARTS):
      ids = suite.part_idxs(c, j)
      done[suite.gen_id(c, j)] = dict(uri='u', sha256='0' * 64, samples=suite.expected_samples(ids), completion_tokens=100, engine=dict(tensor_parallel_size=4))
    per = {}
    for i in suite.chunk_idxs(c):
      r = suite.ROWS[i]
      p = per.setdefault(r['source'], dict(problems=0, samples=0, correct=0, valid=0, truncated=0, extraction_failures=0, timeouts=0, completion_tokens=0))
      p['problems'] += 1
      p['samples'] += r['n']
      p['correct'] += r['n'] * (i % 5 == 0)
      p['valid'] += r['n']
      p['completion_tokens'] += r['n'] * 10
    done[suite.grade_id(c)] = dict(per_source=per, attempt_prefix=f'{suite.OUT_PREFIX}/graded/{suite.grade_id(c)}-L', json_sha256='a' * 64,
                                   jsonl_gz_sha256='b' * 64)
    for src, p in per.items():
      x = counts.setdefault(src, dict.fromkeys(p, 0))
      for k, v in p.items():
        x[k] += v
  for name, rows in per_bench.items():
    k = counts[name]
    bench[name] = dict(problems=len(rows), samples=k['samples'], accuracy=k['correct'] / k['samples'], accuracy_se=0.01, pass_at_n=0.2,
                       all_n_correct=0.2, format_valid=1.0, truncated=0.0, mean_completion_tokens=10.0)
  summary = dict(label=suite.LABEL, problems=2239, samples=5689, protocol_sha256=[suite.PROTOCOL_SHA], benchmarks=bench, format_valid=1.0,
                 truncated=0.0, mean_completion_tokens=10.0, timeouts=0, grader_errors=0)
  return done, summary, counts


def final_line(**kw):
  return 'FINAL ' + json.dumps(dict(dict(aggregate='SUMMARY', chunks_read=20, final_prefix=f'{suite.OUT_PREFIX}/final'), **kw))


def test_finalize_checks_and_reports():
  done, summary, counts = fake_done_and_final()
  r = suite.finalize(final_line(summary=summary, counts=counts), done)
  assert list(r['benchmarks']) == ['aime26', 'math500', 'gsm8k_platinum', 'omega500']
  assert r['benchmarks']['aime26']['total'] == 480 and r['protocol']['sha256'] == suite.PROTOCOL_SHA
  assert 'aime26' in suite.summary_line(r)
  bad = json.loads(json.dumps(summary))
  bad['protocol_sha256'] = ['0' * 64]
  with pytest.raises(ValueError):
    suite.finalize(final_line(summary=bad, counts=counts), done)
  bad = json.loads(json.dumps(counts))
  bad['math500']['correct'] += 1   # finalize's recount disagrees with aggregate.py
  with pytest.raises(ValueError):
    suite.finalize(final_line(summary=summary, counts=bad), done)
  bad = json.loads(json.dumps(counts))
  bad['gsm8k_platinum']['extraction_failures'] += 1   # the final files are not the collected grade attempts
  with pytest.raises(ValueError):
    suite.finalize(final_line(summary=summary, counts=bad), done)
  with pytest.raises(ValueError):
    suite.finalize(final_line(summary=summary, counts=counts, final_prefix=suite.OUT_PREFIX), done)
  with pytest.raises(ValueError):
    suite.finalize(final_line(aggregate='INCOMPLETE', summary={}, counts={}, chunks_read=19), done)


def test_check_rejects_mismatched_results():
  job = suite.gen_jobs()[5]
  per = collections.Counter()
  for i in job['idxs']:
    per[suite.ROWS[i]['source']] += suite.ROWS[i]['n']
  good = dict(op='gen', chunk=job['chunk'], part=job['part'], uri=f'{suite.OUT_PREFIX}/raw/chunk-{job["chunk"]:02d}.part-{job["part"]}-of-2.raw.jsonl',
              problems=len(job['idxs']), samples=suite.expected_samples(job['idxs']), sha256='f' * 64,
              per_source={k: dict(samples=v) for k, v in per.items()})
  assert suite.check(job, good)['sha256'] == 'f' * 64
  for k, v in (('chunk', job['chunk'] + 1), ('samples', 1), ('uri', 'gs://rebecca_east5/x'), ('part', 1 - job['part'])):
    with pytest.raises(ValueError):
      suite.check(job, dict(good, **{k: v}))
  g = dict(op='grade', job_id='grade-c00', chunk=0, parts=2, lease='L9')
  ok = dict(op='grade', chunk=0, protocol_sha256=suite.PROTOCOL_SHA, samples=suite.expected_samples(suite.chunk_idxs(0)),
            problems=len(suite.chunk_idxs(0)), grader_errors=0, per_source={}, attempt_prefix=f'{suite.OUT_PREFIX}/graded/grade-c00-L9',
            json_sha256='a' * 64, jsonl_gz_sha256='b' * 64)
  assert suite.check(g, ok)
  for k, v in (('protocol_sha256', '0' * 64), ('grader_errors', 2), ('attempt_prefix', f'{suite.OUT_PREFIX}/graded/grade-c00-OTHER'),
               ('json_sha256', None)):
    with pytest.raises(ValueError):
      suite.check(g, dict(ok, **{k: v}))


def test_bucket_guard_refuses_other_buckets():
  with pytest.raises(RuntimeError):
    mk._gs(['cp', '/tmp/x', 'gs://rebecca_east5/x'])  # pylint: disable=protected-access
  assert suite.OUT_PREFIX.startswith('gs://rebecca_europe_west4/')


class FakeBucket:
  """In-memory gs://rebecca_europe_west4 with create-once semantics, standing in for math_kind's gcloud helpers."""

  def __init__(self, monkeypatch):
    self.objects, self.creates = {}, []
    monkeypatch.setattr(mk, 'gs_exists', lambda uri: uri in self.objects)
    monkeypatch.setattr(mk, 'gs_get', self.get)
    monkeypatch.setattr(mk, 'gs_create', self.create)

  def get(self, uri, local):
    if uri not in self.objects:
      raise mk.JobError(f'missing {uri}')
    Path(local).write_bytes(self.objects[uri])

  def create(self, local, uri):
    assert uri.startswith('gs://rebecca_europe_west4/')
    self.creates.append(uri)
    if uri in self.objects:
      return False
    self.objects[uri] = Path(local).read_bytes()
    return True


def gen_job(c, j, lease='L'):
  return dict(kind='math', op='gen', job_id=suite.gen_id(c, j), chunk=c, part=j, parts=suite.PARTS, idxs=suite.part_idxs(c, j), lease=lease)


def test_gen_job_resume_reuses_the_bucket_object(host, tmp_path, monkeypatch):
  b = FakeBucket(monkeypatch)
  ctx = dict(work=str(tmp_path / 'w1'), session='s', group=0)
  first = mk.run(gen_job(2, 1), ctx)
  assert not first['reused'] and first['engine']['tensor_parallel_size'] == 4
  calls = len(FakeLLM.built[0:1])
  # a retry (the first result was lost with its slice) finds the object: no generation, same bytes and counts
  monkeypatch.setattr(mk, 'run_generate', lambda *a: pytest.fail('must not generate again'))
  again = mk.run(gen_job(2, 1, lease='M'), dict(ctx, work=str(tmp_path / 'w2')))
  assert again['reused'] and again['sha256'] == first['sha256'] and again['samples'] == first['samples']
  assert again['engine'] == first['engine'] and calls == 1   # engine settings come from the object's metadata
  assert sum(u.endswith('.raw.jsonl') for u in b.creates) == 1


def test_gen_job_lost_race_uses_the_winner(host, tmp_path, monkeypatch):
  b = FakeBucket(monkeypatch)
  winner = mk.run(gen_job(4, 0), dict(work=str(tmp_path / 'a'), session='s', group=0))
  uri = winner['uri']
  b.objects[uri] = b.objects[uri]   # the object exists, but this worker checks before another one uploads
  monkeypatch.setattr(mk, 'gs_exists', lambda u: False)
  loser = mk.run(gen_job(4, 0, lease='Z'), dict(work=str(tmp_path / 'b'), session='s', group=1))
  assert loser['reused'] and loser['sha256'] == winner['sha256']


def test_grade_job_refuses_a_changed_part(host, tmp_path, monkeypatch):
  b = FakeBucket(monkeypatch)
  parts = [mk.run(gen_job(5, j), dict(work=str(tmp_path / f'g{j}'), session='s', group=0)) for j in range(suite.PARTS)]
  job = dict(kind='math', op='grade', job_id='grade-c05', chunk=5, parts=suite.PARTS, lease='G',
             part_objects=[dict(uri=p['uri'], sha256=p['sha256']) for p in parts])
  b.objects[parts[1]['uri']] += b' '
  with pytest.raises(mk.JobError, match='changed in the bucket'):
    mk.run(job, dict(work=str(tmp_path / 'gr'), session='s', group=0))


FAKE_GCLOUD = r'''#!{python}
"""gcloud stand-in for tests: gs://BUCKET/PATH <-> $FAKE_GCS/BUCKET/PATH (storage cp/ls/cat only)."""
import glob, os, shutil, sys
root = os.environ['FAKE_GCS']
def local(u):
  return os.path.join(root, u[5:]) if u.startswith('gs://') else u
a = sys.argv[1:]
assert a[0] == 'storage', a
if a[1] == 'cp':
  args = [x for x in a[2:] if x not in ('-q',)]
  once = '--if-generation-match=0' in args
  src, dst = [x for x in args if not x.startswith('--')]
  if once and os.path.exists(local(dst)):
    sys.stderr.write('PreconditionFailed: 412\n'); sys.exit(1)
  if not os.path.exists(local(src)) and src != '-':
    sys.stderr.write('One or more URLs matched no objects.\n'); sys.exit(1)
  os.makedirs(os.path.dirname(local(dst)) or '.', exist_ok=True)
  if src == '-':
    open(local(dst), 'wb').write(sys.stdin.buffer.read())
  else:
    shutil.copyfile(local(src), local(dst))
elif a[1] == 'ls':
  hits = sorted(glob.glob(local(a[2])))
  if not hits:
    sys.stderr.write('One or more URLs matched no objects.\n'); sys.exit(1)
  print('\n'.join('gs://' + os.path.relpath(h, root) for h in hits))
elif a[1] == 'cat':
  hits = sorted(glob.glob(local(a[2])))
  if not hits:
    sys.exit(1)
  for h in hits:
    sys.stdout.write(open(h).read())
else:
  sys.exit(2)
'''


def test_grade_job_end_to_end_with_grade_py(host, tmp_path, monkeypatch):
  """gen (fake engine) -> grade job -> the protocol's grade.py (real Math-Verify) -> aggregate.py, all bucket calls through a
  local gcloud stand-in. Needs BASE_EVAL_GRADE_PYTHON: a python with math-verify[antlr4_9_3]==0.9.0 and jinja2."""
  gp = os.environ.get('BASE_EVAL_GRADE_PYTHON')
  if not gp:
    pytest.skip('BASE_EVAL_GRADE_PYTHON not set')
  bin_dir = tmp_path / 'bin'
  bin_dir.mkdir()
  (bin_dir / 'gcloud').write_text(FAKE_GCLOUD.replace('{python}', sys.executable))
  (bin_dir / 'gcloud').chmod(0o755)
  monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
  monkeypatch.setenv('FAKE_GCS', str(tmp_path / 'gcs'))
  mk.CFG['grade_python'] = gp
  c = 7
  parts = [mk.run(gen_job(c, j), dict(work=str(tmp_path / f'g{j}'), session='s', group=j)) for j in range(suite.PARTS)]
  job = dict(kind='math', op='grade', job_id=suite.grade_id(c), chunk=c, parts=suite.PARTS, lease='G',
             part_objects=[dict(uri=p['uri'], sha256=p['sha256']) for p in parts])
  res = mk.run(job, dict(work=str(tmp_path / 'gr'), session='s', group=0))
  rec = suite.check(job, dict(res, error=None))
  assert rec['samples'] == suite.expected_samples(suite.chunk_idxs(c)) and rec['protocol_sha256'] == suite.PROTOCOL_SHA
  assert sum(p['samples'] for p in rec['per_source'].values()) == rec['samples']
  assert sum(p['correct'] for p in rec['per_source'].values()) == rec['correct']
  att = tmp_path / 'gcs' / rec['attempt_prefix'][5:]
  assert sha((att / f'chunk-{c:02d}.json').read_bytes()) == rec['json_sha256']
  assert sha((att / f'chunk-{c:02d}.jsonl.gz').read_bytes()) == rec['jsonl_gz_sha256']
  assert not (tmp_path / 'gcs' / suite.OUT_PREFIX[5:] / f'chunk-{c:02d}.json').exists()   # never the shared path
  agg = subprocess.run([sys.executable, str(host / 'proto' / EVAL / 'aggregate.py'), rec['attempt_prefix'], suite.LABEL, '20'],
                       capture_output=True, text=True, timeout=300)
  assert agg.stdout.startswith('INCOMPLETE') and '"missing_chunks"' in agg.stdout and f', {c},' not in agg.stdout


def fake_grade_attempt(gcs, c, lease, right):
  """A graded chunk in grade.py's layout under its attempt prefix (samples of problems with idx % 5 == 0 right when `right`)."""
  recs, per_problem, per_source, n = [], {}, {}, collections.Counter()
  for i in suite.chunk_idxs(c):
    r = suite.ROWS[i]
    ok = right and i % 5 == 0
    samples = [dict(sample=s, text='x', finish_reason='stop', completion_tokens=10, correct=ok, valid=True, reason='ok',
                    predicted=r['answer'] if ok else '0') for s in range(r['n'])]
    recs.append(dict(idx=i, problem_id=r['problem_id'], source=r['source'], problem=r['problem'], answer=r['answer'], samples=samples))
    per_problem[r['problem_id']] = [r['n'] * ok, r['n'], r['n']]
    ps = per_source.setdefault(r['source'], dict(problems=0, samples=0, correct=0, valid=0, truncated=0, completion_tokens=0))
    ps['problems'] += 1
    ps['samples'] += r['n']
    ps['correct'] += r['n'] * ok
    ps['valid'] += r['n']
    ps['completion_tokens'] += 10 * r['n']
    n.update(samples=r['n'], correct=r['n'] * ok, valid=r['n'], correct_and_valid=r['n'] * ok, completion_tokens=10 * r['n'])
  gz = gzip.compress(('\n'.join(json.dumps(x) for x in recs) + '\n').encode(), mtime=0)
  js = json.dumps(dict(label=suite.LABEL, chunk=c, problems=len(recs), protocol_sha256=suite.PROTOCOL_SHA, jsonl_gz_sha256=sha(gz),
                       truncated=0, eos_appended=0, timeouts=0, grader_errors=0, **n, per_problem=per_problem, per_source=per_source,
                       invalid_reasons={}, at=0)).encode()
  prefix = f'{suite.OUT_PREFIX}/graded/{suite.grade_id(c)}-{lease}'
  d = gcs / prefix[5:]
  d.mkdir(parents=True, exist_ok=True)
  (d / f'chunk-{c:02d}.jsonl.gz').write_bytes(gz)
  (d / f'chunk-{c:02d}.json').write_bytes(js)
  return dict(attempt_prefix=prefix, json_sha256=sha(js), jsonl_gz_sha256=sha(gz), per_source=mk.graded_counts(gz))


def test_finalize_end_to_end_ignores_stale_attempts(host, tmp_path, monkeypatch):
  """finalize.py (in process) with a local gcloud stand-in and the real aggregate.py: copies exactly the collected attempts,
  whatever a stale attempt wrote, and its FINAL line passes suite.finalize."""
  bin_dir = tmp_path / 'bin'
  bin_dir.mkdir()
  (bin_dir / 'gcloud').write_text(FAKE_GCLOUD.replace('{python}', sys.executable))
  (bin_dir / 'gcloud').chmod(0o755)
  monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
  monkeypatch.setenv('FAKE_GCS', str(tmp_path / 'gcs'))
  gcs = tmp_path / 'gcs'
  done = {}
  for c in range(suite.CHUNKS):
    done[suite.grade_id(c)] = fake_grade_attempt(gcs, c, 'GOOD', right=True)
    fake_grade_attempt(gcs, c, 'STALE', right=False)   # a racing attempt of the same chunk, never collected
    for j in range(suite.PARTS):
      done[suite.gen_id(c, j)] = dict(completion_tokens=1, engine=None, reused=False)
  sys.path.insert(0, str(host / 'math' / 'host'))
  spec = importlib.util.spec_from_file_location('finalize_under_test', host / 'math' / 'host' / 'finalize.py')
  fin = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(fin)
  monkeypatch.setattr(fin.mk, 'vm_zone', lambda: mk.ZONE)
  import io as _io  # pylint: disable=import-outside-toplevel
  out = _io.StringIO()
  monkeypatch.setattr(sys, 'argv', ['finalize.py', '--src', str(host), '--out-prefix', suite.OUT_PREFIX, '--label', suite.LABEL,
                                    '--checkpoint', 'hf test'])
  monkeypatch.setattr(sys, 'stdin', _io.StringIO(suite.finalize_input(done)))
  monkeypatch.setattr(sys, 'stdout', out)
  assert fin.main() == 0
  line = out.getvalue().strip().splitlines()[-1]
  r = suite.finalize(line, done)
  want = sum(suite.ROWS[i]['n'] for i in range(len(suite.ROWS)) if i % 5 == 0 and suite.ROWS[i]['source'] == 'math500')
  assert r['benchmarks']['math500']['correct'] == want and r['results_prefix'] == f'{suite.OUT_PREFIX}/final'
  assert (gcs / suite.OUT_PREFIX[5:] / 'final' / 'summary.json').exists()
  # a second finalize run (e.g. after a lost answer) finds the same bytes in final/ and passes again
  out2 = _io.StringIO()
  monkeypatch.setattr(sys, 'stdin', _io.StringIO(suite.finalize_input(done)))
  monkeypatch.setattr(sys, 'stdout', out2)
  assert fin.main() == 0 and suite.finalize(out2.getvalue().strip().splitlines()[-1], done)['benchmarks'] == r['benchmarks']
  # an attempt that changed after collection is refused
  p = gcs / done['grade-c03']['attempt_prefix'][5:] / 'chunk-03.json'
  p.write_bytes(p.read_bytes() + b' ')
  out3 = _io.StringIO()
  monkeypatch.setattr(sys, 'stdin', _io.StringIO(suite.finalize_input(done)))
  monkeypatch.setattr(sys, 'stdout', out3)
  assert fin.main() == 3 and out3.getvalue().startswith('FINAL_FAILED')
