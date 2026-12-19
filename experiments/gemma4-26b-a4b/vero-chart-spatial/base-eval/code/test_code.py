"""CPU tests of the 26B base Codeforces eval: staged bytes, job split, prompts, the whole pipeline on fakes (gen -> grade_code.py in
the real bubblewrap sandbox -> aggregate_code.py -> finalize), refusal without the sandbox, no double counting, resume.

Run: python3 -m pytest -q base-eval/code/test_code.py   (no TPU, no bucket, no network: vllm and gcloud storage are faked;
grade_code.py and aggregate_code.py run unmodified against a local stand-in bucket. The judged programs are this file's own
fixed snippets (print(0), sys.exit(3)) run in bubblewrap; the pipeline tests are skipped when bubblewrap does not work here.)
"""
import ast
import collections
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
BASE_EVAL = HERE.parent
sys.path.insert(0, str(BASE_EVAL / 'science'))
sys.path.insert(0, str(BASE_EVAL / 'science' / 'host'))
sys.path.insert(0, str(HERE / 'host'))
import testkit as tk  # noqa: E402
import textgen as tg  # noqa: E402
import code_kind as ck  # noqa: E402


def load(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  m = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(m)
  return m


suite = load('base_eval_suite_code_test', HERE / 'suite.py')
science = load('base_eval_suite_science_for_code_test', BASE_EVAL / 'science' / 'suite.py')
mm = load('code_make_manifest_test', HERE / 'make_manifest.py')
REPO = suite.REPO
EVAL = 'experiments/open-r1-codeforces-sftrl/eval'
COMMIT = '9e3af44f7a2970f6e17730c77425a768a8847489'
C2EEACF = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'
LAYOUT_TP8 = dict(name='tp8x1', groups=[list(range(8))], tp=8)
LAYOUT_TP4 = dict(name='tp4x2', groups=[[0, 1, 2, 3], [4, 5, 6, 7]], tp=4)
TAG8 = 'placement=tp8x1 (E4B rows: one engine per chip)'


def git(*args):
  return subprocess.check_output(['git', *args], cwd=REPO)


def local_judge():
  def first(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (r.stdout or r.stderr).strip().splitlines()[0]
  return dict(python=first(['/usr/bin/python3', '--version']), bwrap=first(['bwrap', '--version']))


def bwrap_works():
  if not all(shutil.which(t) for t in ck.SANDBOX_TOOLS) or not all(os.access(f, os.X_OK) for f in ck.SANDBOX_FILES):
    return False
  r = subprocess.run(['bwrap', '--unshare-all', '--die-with-parent', '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib',
                      '--ro-bind', '/lib64', '/lib64', '--proc', '/proc', '--dev', '/dev', '/usr/bin/true'], capture_output=True)
  return r.returncode == 0


needs_bwrap = pytest.mark.skipif(not bwrap_works(), reason='bubblewrap does not work on this machine')


# ------------------------------------------------------------------------------------------------------- staged files
def test_staged_files_are_the_source_bytes():
  files = suite.host_files()
  for rel, want in suite.MANIFEST['protocol']['git_files'].items():
    b = git('show', f'{COMMIT}:{rel}')
    assert tk.sha(b) == want and files[f'proto/{rel}'] == b, rel
  assert suite.PROTOCOL_SHA.startswith('2d7ed07f1532') and tk.sha(files[f'proto/{EVAL}/protocol.json']) == suite.PROTOCOL_SHA
  assert tk.sha(files[f'proto/{EVAL}/problems.jsonl']) == suite.PROTOCOL['benchmarks_sha256']
  fx = files[suite.MANIFEST['sandbox']['fixtures_rel']]
  assert fx == (REPO / mm.FIXTURES).read_bytes() and tk.sha(fx) == suite.PROTOCOL['fixtures_sha256'] and len(fx) == 1470464
  assert {rel: tk.sha(b) for rel, b in files.items() if rel.startswith(('proto/', 'fixtures/'))} == suite.MANIFEST['staged']
  assert files['code/manifest.json'] == suite.MANIFEST_BYTES
  for rel in ('science/host/textgen.py', 'science/host/setup.sh'):
    assert files[rel] == (BASE_EVAL / rel).read_bytes()
  # the protocol's settings, unchanged; its runtime is the math protocol's (the eval venv the E4B code rows used)
  s, e = suite.PROTOCOL['sampling'], suite.PROTOCOL['engine']
  assert (s['temperature'], s['top_p'], s['max_tokens'], s['stop_token_ids'], s['seed']) == (0.6, 0.95, 16384, [1], 0)
  assert (e['max_model_len'], e['max_num_seqs'], e['max_num_batched_tokens'], e['hbm_utilization'], e['prefix_caching']) == (18560, 64, 8192, 0.85, False)
  assert suite.PROTOCOL['runtime'] == json.loads(git('show', f'{COMMIT}:experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json'))['runtime']
  assert (suite.PROTOCOL['problems'], suite.PROTOCOL['n'], suite.PROTOCOL['chunks']) == (100, 4, 8)
  assert 'PROVISIONAL' in suite.PROTOCOL['decided']['status']


def test_manifest_is_current():
  r = subprocess.run([sys.executable, str(HERE / 'make_manifest.py'), '--check'], capture_output=True, text=True)
  assert r.returncode == 0, r.stdout + r.stderr


def test_placement_runtime_and_shared_eval_venv():
  m = suite.MANIFEST
  assert suite.placement_tag('tp8x1') == TAG8 and m['layout']['preferred'] == 'tp8x1' and suite.SEQS_LADDER == [64] and suite.PRIORITY == 'text'
  assert m['engine_overrides'] == dict(tensor_parallel_size=[8], max_num_seqs_ladder=[64])
  for bad, g in ((LAYOUT_TP4, 0), (LAYOUT_TP4, 1), (dict(LAYOUT_TP8, tp=4), 0), (dict(name='tp1x8', groups=[[i] for i in range(8)], tp=1), 0), (LAYOUT_TP8, 1)):
    with pytest.raises(ValueError):
      suite.group_config(dict(layout=bad), g, 64)
  cfg = suite.group_config(dict(layout=LAYOUT_TP8), 0, 64)
  assert cfg['tensor_parallel_size'] == 8 and cfg['grade_workers'] == 8 and cfg['commit'].startswith(COMMIT)
  assert suite.EVAL_VENV == science.EVAL_VENV   # science and code share one eval venv (same packages, same setup script)
  assert suite.GRADE_VENV != science.GRADE_VENV and suite.READY != science.READY
  hc = suite.host_config()
  assert hc['sandbox']['fixtures_sha256'] == suite.PROTOCOL['fixtures_sha256'] and hc['runtime_key'] == suite.setup_spec()['key']
  assert suite.OUT_PREFIX.startswith('gs://rebecca_europe_west4/') and m['capacity']['zone'] == 'europe-west4-a'


# --------------------------------------------------------------------------------------------------------------- shards
def test_shards_cover_every_problem_sample_once():
  seen = collections.Counter()
  for j in suite.gen_jobs():
    for i in j['idxs']:
      assert i % suite.CHUNKS == j['chunk']
      for s in range(suite.ROWS[i]['n']):
        seen[(i, s)] += 1
  want = {(r['idx'], s) for r in suite.ROWS for s in range(r['n'])}
  assert set(seen) == want and set(seen.values()) == {1} and len(want) == 400
  ids = suite.all_job_ids()
  assert len(ids) == len(set(ids)) == suite.CHUNKS * (suite.PARTS + 1) == 16
  done = {suite.gen_id(2, 0): dict(uri='u', sha256='a' * 64)}
  assert suite.ready_jobs(done)[0]['job_id'] == 'grade-c02'


# --------------------------------------------------------------------------------------------------------------- prompt
def load_shared_format(tag, tmp, files=None, commit=None):
  d = tmp / f'sf-{tag}'
  d.mkdir()
  for n in ('shared_format.py', 'shared_system_prompt.txt', 'chat_template.jinja'):
    (d / n).write_bytes(files[f'proto/data/prompts/{n}'] if files else git('show', f'{commit}:data/prompts/{n}'))
  return load(f'shared_format_code_{tag}', d / 'shared_format.py')


def test_prompt_renders_as_the_e4b_runner(tmp_path):
  e4b = load_shared_format('e4b', tmp_path, commit=COMMIT)
  staged = load_shared_format('staged', tmp_path, suite.host_files())
  for r in suite.ROWS[:3] + suite.ROWS[-2:]:
    a, b = e4b.render(r['problem']), staged.render(r['problem'])
    assert a == b and b.startswith('<bos>' + staged.SYSTEM.strip() + '\n\nUser: ') and b.endswith('\n\nAssistant: <think>\n')
    assert e4b.prompt_ids(r['problem'], tk.FakeTok()) == staged.prompt_ids(r['problem'], tk.FakeTok())
  # the same shared format as the math and science rows (c2eeacf)
  assert git('show', f'{COMMIT}:data/prompts/shared_format.py') == git('show', f'{C2EEACF}:data/prompts/shared_format.py')


# ------------------------------------------------------------------------------------------------- pipeline on fakes
def code_body(k):
  m = k % 4
  if m == 0:
    return f'thinking {k}</think><answer>no program</answer>'
  if m == 1:
    return f'thinking {k}</think><answer>```python\nprint(0)\n```</answer>'
  if m == 2:
    return f'thinking {k}</think>here it is\n```python\nprint(1)\n```'
  return f'thinking {k}</think><answer>```python\nimport sys\nsys.exit(3)\n```</answer>'


def host_setup(tmp, mp):
  root = tk.install_fake_gcloud(tmp, mp)
  mp.setitem(sys.modules, 'vllm', tk.fake_vllm())
  mp.setattr(tg, 'vm_zone', lambda: tg.ZONE)
  tk.FakeLLM.built.clear()
  tk.FakeLLM.body = staticmethod(code_body)
  tg._ENGINE.clear()  # pylint: disable=protected-access
  src = tk.stage(suite.host_files(), tmp / 'src')
  cfg = suite.group_config(dict(layout=LAYOUT_TP8), 0, 64)   # the only layout: one TP8 engine
  cfg.update(model_dir=str(tmp / 'model'), grade_python=sys.executable, ready=str(tmp / 'ready.json'))
  (tmp / 'ready.json').write_text(json.dumps(dict(eval_versions=dict(vllm='fake'), grade_versions=dict(jinja2='fake', pyarrow='fake'))))
  ck.setup(dict(src=str(src), kind_config=cfg), lambda **kw: None)
  return src, root


def run_job(job, tmp, done, results, lease=None):
  j = dict(job, lease=lease or 'L-' + job['job_id'])
  out = ck.run(j, dict(work=str(tmp / 'work' / (job['job_id'] + (lease or ''))), session='s', group=0))
  results[job['job_id']] = out
  done[job['job_id']] = suite.check(job, dict(out, job_id=job['job_id'], lease=j['lease']))
  return out


def finalize_line(src, mp, done):
  mp.setattr(sys, 'stdin', io.StringIO(suite.finalize_input(done)))
  mp.setattr(sys, 'argv', ['finalize_code.py', '--src', str(src), '--out-prefix', suite.OUT_PREFIX, '--label', suite.LABEL,
                           '--checkpoint', suite.CHECKPOINT, '--conversion', json.dumps(suite.MANIFEST['conversion'], sort_keys=True),
                           '--manifest-sha256', suite.MANIFEST_SHA])
  import finalize_code  # pylint: disable=import-outside-toplevel
  buf = io.StringIO()
  with contextlib.redirect_stdout(buf):
    finalize_code.main()   # FINAL or FINAL_FAILED: suite.finalize judges the line, as in the launcher
  return buf.getvalue().strip().splitlines()[-1]


@pytest.fixture(scope='module')
def pipeline(tmp_path_factory):
  if not bwrap_works():
    pytest.skip('bubblewrap does not work on this machine')
  if local_judge() != suite.MANIFEST['sandbox']['judge_expected']:
    pytest.skip(f'this machine\'s judge {local_judge()} is not the E4B rows\' (grading would refuse, as on a VM)')
  tmp = tmp_path_factory.mktemp('code')
  saved_path = list(sys.path)
  with pytest.MonkeyPatch.context() as mp:
    src, root = host_setup(tmp, mp)
    done, results = {}, {}
    while not suite.complete(done):
      run_job(suite.ready_jobs(done)[0], tmp, done, results)
    line = finalize_line(src, mp, done)
    yield dict(tmp=tmp, src=src, root=root, done=done, results=results, line=line, result=suite.finalize(line, done), mp=mp)
  sys.modules.pop('shared_format', None)
  sys.modules.pop('reward', None)
  sys.modules.pop('verify_code_targets', None)
  sys.path[:] = saved_path


def test_pipeline_result(pipeline):
  print(suite.summary_line(pipeline['result']))
  r, done = pipeline['result'], pipeline['done']
  b = r['benchmarks']['codeforces-holdout']
  assert (b['total'], b['problems'], b['n']) == (400, 100, 4) and r['placements_used'] == [TAG8] and 'PROVISIONAL' in r['protocol_status']
  st = b['statuses']
  assert sum(st.values()) == 400 and st['no_program'] == b['extraction_failures'] > 0 and st['wrong_output'] > 0 and st['execution_error'] > 0
  assert 0 < b['truncated'] < 400 and b['format_valid'] > 0
  assert 'PROVISIONAL' in suite.summary_line(r) and r['parts_reused'] == 0
  local_judge = done['grade-c00']['selftest_judge']
  assert r['commit'] == suite.COMMIT_TAG and r['judge'] == [local_judge]
  assert local_judge == suite.MANIFEST['sandbox']['judge_expected'] and r['grade_versions'] == [dict(jinja2='fake', pyarrow='fake')]
  assert sum(v[2] for v in r['per_problem'].values()) == 400 and len(r['per_problem']) == 100
  assert all(d['published'] == 'this attempt' for i, d in done.items() if i.startswith('grade-'))
  assert len(tk.FakeLLM.built) == 1 and tk.FakeLLM.built[0]['tensor_parallel_size'] == 8
  assert tk.FakeLLM.built[0] == dict(tg.expected_llm_kwargs(suite.PROTOCOL, tk.FakeLLM.built[0]['model']), tensor_parallel_size=8, max_num_seqs=64)


def test_bucket_holds_no_fixtures_and_no_problem_text(pipeline):
  root, src = pipeline['root'], pipeline['src']
  fixtures = (src / suite.MANIFEST['sandbox']['fixtures_rel']).read_bytes()
  statements = tk.needles(suite.ROWS, {suite.SOURCE})
  for p in root.rglob('*'):
    if p.is_file():
      data = p.read_bytes()
      assert data != fixtures and b'SQLite format 3' not in data, p.name
  assert not tk.scan_tree(root, statements)   # graded and part files carry problem_sha256, not the statement
  calls = [json.loads(x) for x in (root / '.calls.jsonl').read_text().splitlines()]
  uris = [a for c in calls for a in c if a.startswith('gs://')]
  assert uris and all(u.startswith(suite.OUT_PREFIX + '/') for u in uris)
  assert not any(str(src) in a for c in calls for a in c)


def test_resume_and_republish_do_not_double_count(pipeline):
  tmp, done, results = pipeline['tmp'], pipeline['done'], pipeline['results']
  # gen again after a "lost slice": the part already in the bucket is reused, nothing is generated
  prompts = len(tg._ENGINE['engine'].prompts)  # pylint: disable=protected-access
  job = next(j for j in suite.gen_jobs() if j['chunk'] == 3)
  again = ck.run(dict(job, lease='retry'), dict(work=str(tmp / 'work' / 'retry'), session='s2', group=0))
  assert again['reused'] and again['sha256'] == done[job['job_id']]['sha256'] and len(tg._ENGINE['engine'].prompts) == prompts  # pylint: disable=protected-access
  # grade again: the create-once marker is there, so grade_code.py reports CHUNK_ALREADY_DONE and the published file counts
  gjob = next(j for j in suite.ready_jobs({k: v for k, v in done.items() if k != suite.grade_id(3)}) if j['op'] == 'grade')
  g2 = ck.run(dict(gjob, lease='retry'), dict(work=str(tmp / 'work' / 'retry-g'), session='s2', group=0))
  assert g2['published'] == 'an earlier attempt' and g2['jsonl_gz_sha256'] == done[suite.grade_id(3)]['jsonl_gz_sha256']
  assert g2['selftest_judge'] is None   # adopted before judging: no program ran again
  assert suite.check(gjob, dict(g2, job_id=gjob['job_id']))['passed'] == done[suite.grade_id(3)]['passed']
  assert suite.finalize(finalize_line(pipeline['src'], pipeline['mp'], done), done)['benchmarks'] == pipeline['result']['benchmarks']
  f = json.loads(pipeline['line'][6:])
  pid = next(iter(f['summary']['per_problem']))
  for mutate in (lambda s: s['per_problem'].update({pid: [x * 2 for x in s['per_problem'][pid]]}),
                 lambda s: s['per_problem'].pop(pid), lambda s: s.update(commits=[suite.COMMIT_TAG, COMMIT]),
                 lambda s: s.update(protocol_sha256=['0' * 64]), lambda s: s.update(conversion_checkpoints=['gs://rebecca_east5/x']),
                 lambda s: s['statuses'].update(passed=s['statuses']['passed'] + 1), lambda s: s.update(label='other')):
    bad = json.loads(json.dumps(f))
    mutate(bad['summary'])
    with pytest.raises(ValueError):
      suite.finalize('FINAL ' + json.dumps(bad), done)
  for mutate in (lambda x: x['counts']['codeforces-holdout']['statuses'].update(no_program=x['counts']['codeforces-holdout']['statuses']['no_program'] + 1),
                 lambda x: x['chunk_gz_sha256'].update({'3': '0' * 64}), lambda x: x.update(chunks_read=7),
                 lambda x: x['marker_sha256'].update({'2': '0' * 64}),
                 lambda x: x['summary'].update(mean_completion_tokens=-123.0),
                 lambda x: x['per_problem'].update({pid: [x['per_problem'][pid][0] + 1] + x['per_problem'][pid][1:]})):
    bad = json.loads(json.dumps(f))
    mutate(bad)
    with pytest.raises(ValueError):
      suite.finalize('FINAL ' + json.dumps(bad), done)
  # a collected result that disagrees with the published files (e.g. a different attempt's) is refused
  other = json.loads(json.dumps(done))
  other[suite.grade_id(1)]['jsonl_gz_sha256'] = 'a' * 64
  with pytest.raises(ValueError):
    suite.finalize(pipeline['line'], other)
  with pytest.raises(ValueError, match='FINAL_FAILED|finalize printed'):   # and on the VM, before anything is aggregated
    suite.finalize(finalize_line(pipeline['src'], pipeline['mp'], other), other)
  bad = json.loads(json.dumps(f))
  bad['summary']['judge'] = [json.dumps(dict(bwrap='bubblewrap 0.8.0', python='Python 3.12.3'))]
  with pytest.raises(ValueError, match='judge'):
    suite.finalize('FINAL ' + json.dumps(bad), done)
  del results


# --------------------------------------------------------------------------------------------- refusal without sandbox
def fake_broken_bwrap(tmp, monkeypatch):
  """A bwrap first on PATH that never sets up a sandbox (exits 1 without the command's exit code)."""
  d = tmp / 'brokenbin'
  d.mkdir()
  b = d / 'bwrap'
  b.write_text('#!/bin/sh\necho "bwrap: setting up uid map: Permission denied" >&2\nexit 1\n')
  b.chmod(b.stat().st_mode | stat.S_IEXEC)
  monkeypatch.setenv('PATH', f'{d}{os.pathsep}{os.environ["PATH"]}')


def staged_kind(tmp, monkeypatch):
  src = tk.stage(suite.host_files(), tmp / 'src')
  cfg = suite.group_config(dict(layout=LAYOUT_TP8), 0, 64)
  cfg.update(model_dir=str(tmp / 'model'), grade_python=sys.executable)
  monkeypatch.setattr(tg, 'vm_zone', lambda: tg.ZONE)
  ck.setup(dict(src=str(src), kind_config=cfg), lambda **kw: None)
  return src


def test_grading_refuses_without_bubblewrap(tmp_path, monkeypatch):
  staged_kind(tmp_path, monkeypatch)
  real_which = shutil.which
  monkeypatch.setattr(ck.shutil, 'which', lambda t, *a, **k: None if t == 'bwrap' else real_which(t, *a, **k))
  ran = []
  monkeypatch.setattr(ck.subprocess, 'run', lambda *a, **k: ran.append(a) or pytest.fail('nothing may run without the sandbox'))
  monkeypatch.setattr(ck.subprocess, 'Popen', lambda *a, **k: ran.append(a) or pytest.fail('nothing may run without the sandbox'))
  with pytest.raises(ck.JobError, match='sandbox unavailable'):
    ck.sandbox_selftest(tmp_path)
  # grade() checks the sandbox before grade_code.py, after merging the parts (faked here)
  monkeypatch.setattr(tg, 'merged_chunk', lambda job, work: ('x\n', work / 'raw' / 'chunk-00.raw.jsonl'))
  monkeypatch.setattr(tg, 'gs_exists', lambda uri: False)   # not published yet: the judge would have to run
  with pytest.raises(ck.JobError, match='sandbox unavailable'):
    ck.grade(dict(chunk=0, parts=1, part_objects=[]), dict(work=tmp_path))
  assert not ran


def test_grading_refuses_when_the_sandbox_cannot_start(tmp_path, monkeypatch):
  src = staged_kind(tmp_path, monkeypatch)
  fake_broken_bwrap(tmp_path, monkeypatch)
  with pytest.raises(ck.JobError, match='self-test failed'):
    ck.sandbox_selftest(tmp_path)
  # and the protocol's grader itself: a sandbox that cannot start is a grader error, never the program's execution_error,
  # and the chunk is not published
  raw, graded, out = tmp_path / 'raw', tmp_path / 'graded', tmp_path / 'out'
  raw.mkdir()
  c = 0
  recs = []
  for i in suite.chunk_idxs(c):
    r = suite.ROWS[i]
    text = '<think>x</think><answer>```python\nprint(0)\n```</answer><eos>'
    recs.append(dict(idx=i, problem_id=r['problem_id'], source=r['source'], problem_sha256=tk.sha(r['problem']), answer=r['answer'],
                     prompt_tokens=10, samples=[dict(sample=s, text=text, finish_reason='stop', stop_reason=None, completion_tokens=5,
                                                     eos_appended=False) for s in range(r['n'])]))
  (raw / f'chunk-{c:02d}.raw.jsonl').write_text('\n'.join(json.dumps(x) for x in recs) + '\n')
  proto = src / 'proto'
  r = subprocess.run([sys.executable, str(proto / EVAL / 'grade_code.py'), '--raw-dir', str(raw), '--graded-dir', str(graded),
                      '--chunks', '0', '--out-prefix', str(out), '--label', suite.LABEL, '--protocol', str(proto / EVAL / 'protocol.json'),
                      '--src', str(proto), '--fixtures', str(src / suite.MANIFEST['sandbox']['fixtures_rel']), '--problems',
                      str(proto / EVAL / 'problems.jsonl'), '--commit', 'x', '--checkpoint', 'y', '--workers', '2'],
                     capture_output=True, text=True, timeout=600, env=dict(os.environ, JAX_PLATFORMS='cpu'))
  assert r.returncode != 0 and 'GRADE_FAILED' in (r.stderr + r.stdout) and 'sandbox failure' in (r.stderr + r.stdout)
  assert not out.exists() or not list(out.glob('chunk-*.json'))


@needs_bwrap
def test_selftest_passes_with_a_working_sandbox(tmp_path, monkeypatch):
  staged_kind(tmp_path, monkeypatch)
  monkeypatch.setitem(tg.CFG, 'judge_expected', local_judge())   # this machine's versions; the mismatch case is tested below
  judge = ck.sandbox_selftest(tmp_path)
  assert set(judge) == {'bwrap', 'python'} and judge['bwrap'].startswith('bubblewrap ') and judge['python'].startswith('Python ')


# ------------------------------------------------------------------------------------------------ check, guards, setup
def test_check_rejects_mismatched_results():
  job = suite.gen_jobs()[2]
  good = dict(op='gen', chunk=job['chunk'], part=0, placement=TAG8, uri=f'{suite.OUT_PREFIX}/raw/chunk-{job["chunk"]:02d}.part-0-of-1.raw.jsonl',
              problems=len(job['idxs']), samples=4 * len(job['idxs']), sha256='f' * 64, engine=None,
              per_source={suite.SOURCE: dict(problems=len(job['idxs']), samples=4 * len(job['idxs']))})
  assert suite.check(job, good)
  for k, v in (('samples', 1), ('uri', 'gs://rebecca_east5/x'), ('placement', 'x'), ('engine', dict(tensor_parallel_size=1))):
    with pytest.raises(ValueError):
      suite.check(job, dict(good, **{k: v}))
  idxs = suite.chunk_idxs(0)
  st = dict(passed=1, wrong_output=4 * len(idxs) - 1, timeout=0, execution_error=0, no_program=0)
  g = dict(op='grade', job_id='grade-c00', chunk=0, parts=1)
  ok = dict(op='grade', chunk=0, placement=TAG8, protocol_sha256=suite.PROTOCOL_SHA, checkpoint=suite.CHECKPOINT, commit=suite.COMMIT_TAG,
            samples=4 * len(idxs), problems=len(idxs), passed=1, grader_errors=0, statuses=st, jsonl_gz_sha256='e' * 64,
            per_source={suite.SOURCE: dict(samples=4 * len(idxs), passed=1, statuses=st)}, json_sha256='c' * 64)
  assert suite.check(g, ok)
  for k, v in (('commit', COMMIT), ('checkpoint', 'gs://x'), ('grader_errors', 1), ('passed', 2), ('protocol_sha256', '0' * 64)):
    with pytest.raises(ValueError):
      suite.check(g, dict(ok, **{k: v}))


def test_guard_refuses_staged_fixtures(tmp_path, monkeypatch):
  src = staged_kind(tmp_path, monkeypatch)
  monkeypatch.setattr(tg.subprocess, 'run', lambda *a, **k: pytest.fail('no gcloud call may be made'))
  with pytest.raises(RuntimeError):
    tg.gs_create(src / suite.MANIFEST['sandbox']['fixtures_rel'], f'{suite.OUT_PREFIX}/fixtures.sqlite')
  with pytest.raises(RuntimeError):
    tg.gs_create(tmp_path / 'x', 'gs://rebecca_central1/x')


def test_controller_code_makes_no_cloud_storage_call():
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


def test_setup_wrapper_and_sandbox_steps():
  w = (HERE / 'host' / 'setup.sh').read_text()
  assert 'SUITE=code' in w and 'science/host/setup.sh' in w
  s = (BASE_EVAL / 'science' / 'host' / 'setup.sh').read_text()
  for needle in ('apt-get', 'install bubblewrap', '--selftest', 'SETUP_FAILED', 'JUDGE_SELFTEST ok', 'fixtures_sha256'):
    assert needle in s, needle
  # the ready marker is written last, after the sandbox phase (set -e: any failure above leaves no marker)
  assert s.index('SETUP_PHASE=sandbox') < s.index('SETUP_READY') and s.startswith('#!/usr/bin/env bash') and 'set -Eeuo pipefail' in s
  for f in (HERE / 'host' / 'setup.sh', BASE_EVAL / 'science' / 'host' / 'setup.sh'):
    r = subprocess.run(['bash', '-n', str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_launcher_accepts_the_suite(tmp_path, monkeypatch):
  sup, task, bundle = tk.launcher_starts(suite, tmp_path / 'a', monkeypatch, 'tp8x1')
  assert sup.seqs_for() == 64 and task['kind_module'] == 'code/host/code_kind.py'
  kc = task['kind_config']
  assert kc['tensor_parallel_size'] == 8 and kc['max_num_seqs'] == 64 and kc['placement'] == TAG8 and kc['commit'] == suite.COMMIT_TAG
  assert all(tk.sha(bundle[rel]) == want for rel, want in suite.MANIFEST['staged'].items())
  assert bundle['science/host/textgen.py'] == (BASE_EVAL / 'science/host/textgen.py').read_bytes()
  assert json.loads(bundle['code/host-config.json'])['sandbox']['fixtures_sha256'] == suite.PROTOCOL['fixtures_sha256']
  with pytest.raises(ValueError, match='--layout tp8x1'):   # the launcher's default tp4x2 is refused at the worker start
    tk.launcher_starts(suite, tmp_path / 'b', monkeypatch, 'tp4x2')


@needs_bwrap
def test_grading_refuses_another_judge(tmp_path, monkeypatch):
  staged_kind(tmp_path, monkeypatch)
  monkeypatch.setitem(tg.CFG, 'judge_expected', dict(bwrap='bubblewrap 0.6.1', python='Python 3.12.3'))
  with pytest.raises(ck.JobError, match='refusing to grade'):
    ck.sandbox_selftest(tmp_path)
