"""Held-out Codeforces eval without a TPU: inputs, grader (real sandbox, real holdout fixtures), aggregate, run_eval.sh with a fake
vLLM and a local gcloud shim, and the launcher's pure logic. Run: python3 -I -m pytest -q experiments/open-r1-codeforces-sftrl/

Needs bwrap and prlimit (the judge), and pyarrow + jinja2 (reward.py's imports). The determinism test also needs the split under
/tmp/open-r1-codeforces-lowdata; it is skipped without it.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import pytest

HERE = Path(__file__).resolve().parent
EVAL = HERE / 'eval'
REPO = HERE.parents[1]
MATH = REPO / 'experiments/gemma4-e4b/openr1-sftrl'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EVAL))
import aggregate_code  # noqa: E402
import build_problems  # noqa: E402
import eval_codeforces as ec  # noqa: E402
import grade_code  # noqa: E402

sweep = ec.sweep
ec.configure()
PROTOCOL = json.loads((EVAL / 'protocol.json').read_text())
MATH_PROTOCOL = json.loads((MATH / 'eval/protocol.json').read_text())
PROBLEMS = [json.loads(line) for line in (EVAL / 'problems.jsonl').read_text().splitlines()]
FIXTURES = ec.FIXTURES_LOCAL
needs_fixtures = pytest.mark.skipif(not FIXTURES.exists(), reason='no local holdout fixtures DB (run eval/build_problems.py)')
needs_sandbox = pytest.mark.skipif(not (shutil.which('bwrap') and shutil.which('prlimit')), reason='no bwrap/prlimit')

OKABE = 'm, b = map(int, input().split())\nbest = 0\nfor y in range(b + 1):\n    x = m * (b - y)\n    best = max(best, (x + 1) * (y + 1) * (x + y) // 2)\nprint(best)'


def valid(program):
  return f'Let me think about it.</think>\n<answer>\n```python\n{program}\n```\n</answer><eos>'


# (completion, finish_reason, expected status, expected format validity) for problem 821/B (Okabe and bananas, 36 cases)
CASES = [
    (valid(OKABE), 'stop', 'passed', True),
    (f'Reasoning.</think>\nHere is my code:\n```python\n{OKABE}\n```\n<eos>', 'stop', 'passed', False),   # fence fallback
    (valid('print(0)'), 'stop', 'wrong_output', True),
    (valid('while True:\n    pass'), 'stop', 'execution_error', True),     # 3 s CPU limit (SIGXCPU) comes before 4 s wall
    (valid('import time\ntime.sleep(30)'), 'stop', 'timeout', True),
    ('I am not sure.</think>\n<answer>\nno code today\n</answer><eos>', 'stop', 'no_program', False),
    (valid(''), 'stop', 'no_program', True),                                 # valid format, empty program
    ('Thinking forever ```python\nprint(1)\n', 'length', 'no_program', False),   # truncated, unclosed fence
]


def raw_record(idx, pid, texts_and_reasons):
  samples = [dict(sample=i, text=t, finish_reason=fr, stop_reason=None, completion_tokens=len(t), eos_appended=False)
             for i, (t, fr) in enumerate(texts_and_reasons)]
  return dict(idx=idx, problem_id=pid, source='codeforces-holdout', problem='...', answer=pid, prompt_tokens=10, samples=samples)


# ------------------------------------------------------------------------------------------------ inputs and protocol
def test_protocol_reuses_the_math_settings_and_pins_the_inputs():
  for k in ('sampling', 'runtime', 'prompt', 'conversion'):
    assert PROTOCOL[k] == MATH_PROTOCOL[k], k
  assert {k: v for k, v in PROTOCOL['engine'].items() if k != 'placement'} == \
      {k: v for k, v in MATH_PROTOCOL['engine'].items() if k != 'placement'}
  assert PROTOCOL['sampling']['temperature'] == 0.6 and PROTOCOL['sampling']['top_p'] == 0.95
  assert PROTOCOL['sampling']['max_tokens'] == 16384 and PROTOCOL['n'] == 4 and PROTOCOL['chunks'] == 8
  assert PROTOCOL['schema'].endswith('-provisional') and 'PROVISIONAL' in PROTOCOL['decided']['status']
  assert hashlib.sha256((EVAL / 'problems.jsonl').read_bytes()).hexdigest() == PROTOCOL['benchmarks_sha256']
  assert ec.EVAL_KEY == sweep.EVAL_KEY   # same eval venv as the math eval (host_setup.sh reads the math protocol)


def test_problem_rows_have_what_generate_py_reads():
  assert [r['idx'] for r in PROBLEMS] == list(range(100)) and len({r['problem_id'] for r in PROBLEMS}) == 100
  for r in PROBLEMS:
    assert {'idx', 'problem_id', 'source', 'problem', 'answer', 'n'} <= set(r) and r['n'] == 4 and r['answer'] == r['problem_id']
  assert sum(r['official_cases'] for r in PROBLEMS) == PROTOCOL['official_cases'] == 4979


@needs_fixtures
def test_fixtures_db_matches_the_protocol():
  assert hashlib.sha256(FIXTURES.read_bytes()).hexdigest() == PROTOCOL['fixtures_sha256']
  counts = grade_code.case_counts(FIXTURES)
  assert counts == {r['problem_id']: r['official_cases'] for r in PROBLEMS}


SFT_TRAIN = MATH / 'runs/gemma4-e4b-openr1-codeforces-lowdata-sft/train.jsonl'
needs_split = pytest.mark.skipif(not (build_problems.SPLIT / 'official-fixtures.sqlite').exists() or not SFT_TRAIN.exists(),
                                 reason='no /tmp split or SFT train.jsonl')


@needs_split
def test_build_is_deterministic_and_reproduces_the_committed_inputs(tmp_path):
  outs = []
  for k in range(2):
    d = tmp_path / str(k)
    outs.append(build_problems.build(build_problems.SPLIT / 'holdout/problems.jsonl', build_problems.SPLIT / 'official-fixtures.sqlite',
                                     d / 'problems.jsonl', d / 'fixtures.sqlite', build_problems.SPLIT / 'sft/problems.jsonl',
                                     build_problems.SPLIT / 'rl/problems.jsonl', SFT_TRAIN, SFT_TRAIN.with_name('recipe.json')))
    assert (d / 'problems.jsonl').read_bytes() == (EVAL / 'problems.jsonl').read_bytes()
  assert (tmp_path / '0/fixtures.sqlite').read_bytes() == (tmp_path / '1/fixtures.sqlite').read_bytes()
  assert outs[0] == outs[1]
  assert outs[0]['benchmarks_sha256'] == PROTOCOL['benchmarks_sha256']
  assert outs[0]['fixtures_sha256'] == PROTOCOL['fixtures_sha256']
  assert outs[0]['fixtures_content_sha256'] == PROTOCOL['fixtures_content_sha256']


# ------------------------------------------------------------------------------------------------ grader
@needs_fixtures
@needs_sandbox
def test_grade_statuses_on_real_fixtures_match_the_rl_reward():
  grades = grade_code.grade_all([(t, '821/B') for t, _, _, _ in CASES], str(FIXTURES), str(REPO), 4, grade_code.case_counts(FIXTURES))
  assert [(g['status'], g['valid']) for g in grades] == [(st, v) for _, _, st, v in CASES]
  assert grades[0]['checked'] == grades[0]['cases'] == 36 and grades[1]['program_source'] == 'fence'
  sys.path.insert(0, str(HERE))
  import reward  # pylint: disable=import-outside-toplevel
  for (text, _, _, _), g in zip(CASES, grades):
    assert reward.grade(text, '821/B', str(FIXTURES)) == pytest.approx(0.8 * (g['status'] == 'passed') + 0.2 * g['valid'])


def grade_cli(tmp_path, chunk):
  return subprocess.run([sys.executable, '-I', str(EVAL / 'grade_code.py'), '--raw-dir', str(tmp_path / 'raw'), '--graded-dir',
                         str(tmp_path / 'graded'), '--chunks', str(chunk), '--out-prefix', str(tmp_path / 'out'), '--label', 'ep1',
                         '--protocol', str(EVAL / 'protocol.json'), '--src', str(REPO), '--fixtures', str(FIXTURES), '--problems',
                         str(EVAL / 'problems.jsonl'), '--commit', 'c' * 40, '--checkpoint', 'gs://b/ckpt', '--workers', '4'],
                        capture_output=True, text=True, timeout=300)


@needs_fixtures
@needs_sandbox
def test_grade_code_grades_and_uploads_a_whole_chunk(tmp_path):
  (tmp_path / 'raw').mkdir()
  none = ('No idea\u2028at all.\x85</think>\n<answer>\nnone\n</answer><eos>', 'stop')   # U+2028 / U+0085: not record ends
  okabe = [(CASES[i][0], CASES[i][1]) for i in (0, 1, 2, 6)]   # passed, passed (fence), wrong_output, no_program (valid)
  recs = [raw_record(r['idx'], r['problem_id'], okabe if r['problem_id'] == '821/B' else [none] * 4) for r in PROBLEMS if r['idx'] % 8 == 0]
  # written as generate.py writes (ensure_ascii=False), so the separators are literal in the file
  (tmp_path / 'raw/chunk-00.raw.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs), encoding='utf-8')
  r = grade_cli(tmp_path, 0)
  assert r.returncode == 0, r.stderr[-2000:]
  n = 4 * len(recs)
  assert f'CHUNK_GRADED 0 samples={n} passed=2' in r.stdout
  out = tmp_path / 'out'
  summary = json.loads((out / 'chunk-00.json').read_text())
  gz = out / summary['jsonl_gz']
  assert summary['jsonl_gz'] == f'chunk-00.{summary["jsonl_gz_sha256"][:12]}.jsonl.gz'
  assert summary['jsonl_gz_sha256'] == hashlib.sha256(gz.read_bytes()).hexdigest() and summary['checkpoint'] == 'gs://b/ckpt'
  assert summary['statuses'] == dict(passed=2, wrong_output=1, timeout=0, execution_error=0, no_program=n - 3, grader_error=0,
                                     grader_timeout=0)
  assert summary['per_problem']['821/B'] == [2, 3, 4, 0] and summary['commit'] == 'c' * 40 and summary['label'] == 'ep1'
  first = json.loads(gzip.decompress(gz.read_bytes()).decode().split('\n')[0])
  assert first['problem_id'] == '821/B' and first['samples'][0]['reward'] == pytest.approx(1.0)


  marker = (out / 'chunk-00.json').read_bytes()
  (tmp_path / 'graded/chunk-00.json').unlink()
  r = grade_cli(tmp_path, 0)   # create-once: a second grading of a finished chunk is not uploaded
  assert r.returncode == 0 and 'CHUNK_ALREADY_DONE 0' in r.stdout and (out / 'chunk-00.json').read_bytes() == marker


def chunk0(sample_ids=None, drop_text=False):
  none = ('No idea.</think>\n<answer>\nnone\n</answer><eos>', 'stop')
  recs = [raw_record(r['idx'], r['problem_id'], [none] * 4) for r in PROBLEMS if r['idx'] % 8 == 0]
  if sample_ids:
    for s, i in zip(recs[0]['samples'], sample_ids):
      s['sample'] = i
  if drop_text:
    del recs[3]['samples'][2]['text']
  return ''.join(json.dumps(x) + '\n' for x in recs)


@needs_fixtures
@needs_sandbox
@pytest.mark.parametrize('raw', [
    json.dumps(raw_record(0, '821/B', [(valid(OKABE), 'stop')] * 4)) + '\n',   # one problem of the chunk's 13
    chunk0(sample_ids=[0, 0, 0, 0]),                                             # four copies of sample 0
    chunk0()[:-40] + '\n',                                                       # cut short: not JSON
    chunk0(drop_text=True),                                                      # a sample without its text
])
def test_a_malformed_generated_chunk_is_never_marked_done(tmp_path, raw):
  (tmp_path / 'raw').mkdir()
  (tmp_path / 'raw/chunk-00.raw.jsonl').write_text(raw)
  r = grade_cli(tmp_path, 0)
  assert r.returncode != 0 and 'generated chunk is malformed' in r.stderr
  assert not (tmp_path / 'out/chunk-00.json').exists()
  assert not (tmp_path / 'raw/chunk-00.raw.jsonl').exists() and list((tmp_path / 'raw').glob('chunk-00.raw.jsonl.bad-*'))


def test_the_done_marker_is_create_once(tmp_path):
  a, b = tmp_path / 'a.json', tmp_path / 'b.json'
  a.write_text('A')
  b.write_text('B')
  assert grade_code.publish_marker(a, str(tmp_path / 'chunk-00.json')) is True
  assert grade_code.publish_marker(b, str(tmp_path / 'chunk-00.json')) is False
  assert (tmp_path / 'chunk-00.json').read_text() == 'A'


@needs_fixtures
@needs_sandbox
def test_killing_a_grading_process_ends_its_sandboxes(tmp_path):
  script = tmp_path / 'judge_forever.py'
  script.write_text(f'import sys\nsys.path.insert(0, {str(EVAL)!r})\nimport grade_code\n'
                    f'r = grade_code.load_reward({str(REPO)!r})\nr.judge("import time\\ntime.sleep(3.9)", [("1\\n", "1\\n")] * 20)\n')
  count = lambda: len(subprocess.run(['pgrep', '-u', str(os.getuid()), '-f', 'candidate.py$'], capture_output=True, text=True).stdout.split())
  before = count()
  proc = subprocess.Popen([sys.executable, '-I', str(script)])
  try:
    proc.wait(timeout=2.5)
  except subprocess.TimeoutExpired:
    pass
  assert count() > before   # a sandbox is running
  proc.kill()
  proc.wait()
  subprocess.run(['sleep', '1'], check=True)
  assert count() == before


@needs_sandbox
def test_the_bwrap_wrapper_logs_only_sandbox_failures(tmp_path):
  log = tmp_path / 'sandbox.log'
  env = dict(os.environ, JUDGE_SANDBOX_LOG=str(log))
  wrapper = ['/bin/sh', str(EVAL / 'bwrap_status.sh'), '--unshare-all', '--die-with-parent', '--ro-bind', '/usr', '/usr', '--ro-bind',
             '/lib', '/lib', '--ro-bind', '/lib64', '/lib64']
  ok = subprocess.run(wrapper + ['/usr/bin/python3', '-c', 'import sys; print(input()); sys.exit(3)'], input='hi\n', env=env,
                      capture_output=True, text=True, timeout=60)
  assert ok.returncode == 3 and ok.stdout == 'hi\n' and not log.exists()   # exit status and stdio pass through
  bad = subprocess.run(wrapper + ['--ro-bind', '/nonexistent-path', '/x', '/usr/bin/true'], env=env, capture_output=True, timeout=60)
  assert bad.returncode != 0 and log.read_text().count('\n') == 1


@needs_fixtures
@needs_sandbox
def test_a_sandbox_failure_is_a_grader_error_not_the_programs(monkeypatch):
  reward = grade_code.load_reward(str(REPO))
  import verify_code_targets  # pylint: disable=import-outside-toplevel
  assert verify_code_targets.ISOLATION[:5] == ['setpriv', '--pdeathsig', 'KILL', '/bin/sh', str(EVAL / 'bwrap_status.sh')]
  monkeypatch.setattr(verify_code_targets, 'ISOLATION', verify_code_targets.ISOLATION + ['--ro-bind', '/nonexistent-path', '/x'])
  g = grade_code.grade_one(valid(OKABE), '821/B', str(FIXTURES))
  assert g['status'] == 'grader_error' and 'sandbox' in g['reason']
  assert not grade_code.sandbox_ok(reward)


@needs_fixtures
@needs_sandbox
def test_grader_deadline_leaves_the_chunk_not_done(tmp_path, monkeypatch):
  monkeypatch.setattr(grade_code, 'SAMPLE_SECONDS', 0.0)
  monkeypatch.setattr(grade_code, 'CASE_SECONDS', 0.0)
  monkeypatch.setattr(grade_code, 'SLACK_SECONDS', 1.5)
  slow = valid('import time\ntime.sleep(3.5)\nprint(1)')   # under the 4 s case timeout: ~3.5 s per case on 36 cases
  grades = grade_code.grade_all([(slow, '821/B'), (valid(OKABE), '821/B')], str(FIXTURES), str(REPO), 2, grade_code.case_counts(FIXTURES))
  assert grades[0]['status'] == 'grader_timeout'
  rec = raw_record(0, '821/B', [(slow, 'stop')])
  rec['samples'][0].update(status='grader_timeout', passed=False, valid=None, reason='grader deadline')
  n, statuses, _, _ = grade_code.summarize([rec], 1)
  assert n['grader_errors'] == 1 and statuses['grader_timeout'] == 1


def test_deadline_bounds_list_scheduling():
  assert grade_code.deadline_seconds([10, 10], 2) == pytest.approx((2 * 55) / 2 + 55 + 120)
  assert grade_code.deadline_seconds([], 8) == pytest.approx(120)


@needs_sandbox
def test_judge_selftest_passes_here():
  r = subprocess.run([sys.executable, '-I', str(EVAL / 'grade_code.py'), '--src', str(REPO), '--selftest'], capture_output=True,
                     text=True, timeout=120)
  assert r.returncode == 0 and 'JUDGE_SELFTEST ok' in r.stdout, r.stderr[-1000:]


# ------------------------------------------------------------------------------------------------ aggregate
def fake_parts(passes):
  """Chunk summaries for all 100 problems with passes[pid] passing samples of 4."""
  parts = []
  for c in range(8):
    mine = [r for r in PROBLEMS if r['idx'] % 8 == c]
    pp = {r['problem_id']: [passes.get(r['problem_id'], 0), 4, 4, 0] for r in mine}
    passed = sum(v[0] for v in pp.values())
    st = dict(passed=passed, wrong_output=4 * len(mine) - passed, timeout=0, execution_error=0, no_program=0)
    parts.append(dict(label='ep1', commit='c' * 40, checkpoint='gs://b/ckpt', jsonl_gz=f'chunk-{c:02d}.abc.jsonl.gz', chunk=c,
                      samples=4 * len(mine), passed=passed, valid=4 * len(mine),
                      passed_and_valid=passed, truncated=0,
                      eos_appended=0, completion_tokens=1000 * len(mine), grader_errors=0, statuses=st, per_problem=pp,
                      invalid_reasons={}, protocol_sha256='x', judge={'python': 'Python 3.10'}))
  return parts


def test_aggregate_pass_at_k_and_standard_errors():
  probs = {r['problem_id']: r for r in PROBLEMS}
  pids = [r['problem_id'] for r in PROBLEMS]
  passes = {pids[0]: 4, pids[1]: 2, pids[2]: 1}
  kind, s = aggregate_code.summarize('ep1', fake_parts(passes), PROTOCOL, probs, [dict(checkpoint='gs://b/ckpt')], 'gs://b/ckpt',
                                     {f'chunk-{c:02d}.abc.jsonl.gz' for c in range(8)})
  assert kind == 'SUMMARY' and s['commits'] == ['c' * 40] and s['conversion_checkpoints'] == ['gs://b/ckpt']
  assert s['samples'] == 400 and s['pass_at_1'] == pytest.approx(7 / 400)
  assert s['pass_at']['4']['mean'] == pytest.approx(3 / 100)
  assert s['pass_at']['2']['mean'] == pytest.approx((1 + (1 - 1 / 6) + 0.5) / 100)   # unbiased pass@2 with c = 4, 2, 1 of 4
  xs = [passes.get(p, 0) / 4 for p in pids]
  m = sum(xs) / 100
  assert s['pass_at_1_se'] == pytest.approx((sum((x - m) ** 2 for x in xs) / 99 / 100) ** 0.5)
  assert s['statuses']['passed'] == 7 and sum(s['statuses'].values()) == 400
  assert s['benchmarks']['codeforces-holdout']['accuracy'] == s['pass_at_1']
  assert sum(b['problems'] for b in s['by_rating'].values()) == 100 and 'unrated' in s['by_rating']
  assert len('SUMMARY ' + json.dumps(s)) < 64_000   # one SSH line


def test_aggregate_refuses_partial_or_ungraded_results():
  probs = {r['problem_id']: r for r in PROBLEMS}
  parts = fake_parts({})
  assert aggregate_code.summarize('ep1', parts[:-1], PROTOCOL, probs)[0] == 'INCOMPLETE'
  bad = json.loads(json.dumps(parts))
  bad[2]['grader_errors'] = 1
  assert aggregate_code.summarize('ep1', bad, PROTOCOL, probs)[0] == 'GRADER_ERRORS'
  short = json.loads(json.dumps(parts))
  pid = next(iter(short[0]['per_problem']))
  short[0]['per_problem'][pid][2] = 3
  assert aggregate_code.summarize('ep1', short, PROTOCOL, probs)[0] == 'INCOMPLETE'
  assert aggregate_code.summarize('ep2', parts, PROTOCOL, probs)[0] == 'INVALID'            # another label's chunks
  assert aggregate_code.summarize('ep1', parts + parts[:1], PROTOCOL, probs)[0] == 'INVALID'  # a repeated chunk
  off = json.loads(json.dumps(parts))
  off[1]['per_problem'][next(iter(off[1]['per_problem']))][0] = 4   # passes the status counts do not show
  assert aggregate_code.summarize('ep1', off, PROTOCOL, probs)[0] == 'INVALID'
  pid0, pid1 = next(iter(parts[0]['per_problem'])), next(iter(parts[1]['per_problem']))
  skew = fake_parts({pid0: 1, pid1: 1})
  skew[0]['passed'] += 1; skew[0]['statuses']['passed'] += 1; skew[0]['statuses']['wrong_output'] -= 1
  skew[1]['passed'] -= 1; skew[1]['statuses']['passed'] -= 1; skew[1]['statuses']['wrong_output'] += 1
  assert aggregate_code.summarize('ep1', skew, PROTOCOL, probs)[0] == 'INVALID'           # totals agree, chunks do not
  conv, files = [dict(checkpoint='gs://b/ckpt', checkpoint_metadata_sha256='m1')], {f'chunk-{c:02d}.abc.jsonl.gz' for c in range(8)}
  two = conv + [dict(checkpoint='gs://b/ckpt', checkpoint_metadata_sha256='m2')]   # the same URI, replaced in place
  assert aggregate_code.summarize('ep1', parts, PROTOCOL, probs, two, 'gs://b/ckpt', files)[0] == 'INVALID'
  assert aggregate_code.summarize('ep1', parts, PROTOCOL, probs, conv, 'gs://b/ckpt', files)[0] == 'SUMMARY'
  assert aggregate_code.summarize('ep1', parts, PROTOCOL, probs, conv, 'gs://b/other', files)[0] == 'INVALID'
  assert aggregate_code.summarize('ep1', parts, PROTOCOL, probs, [dict(checkpoint='gs://b/x')], 'gs://b/ckpt', files)[0] == 'INVALID'
  assert aggregate_code.summarize('ep1', parts, PROTOCOL, probs, conv, 'gs://b/ckpt', files - {'chunk-03.abc.jsonl.gz'})[0] == 'INVALID'
  neg = json.loads(json.dumps(parts))
  neg[0]['statuses']['wrong_output'] += 1
  neg[0]['statuses']['timeout'] = -1
  assert aggregate_code.summarize('ep1', neg, PROTOCOL, probs)[0] == 'INVALID'
  moved = json.loads(json.dumps(parts))
  moved[0]['per_problem'], moved[1]['per_problem'] = moved[1]['per_problem'], moved[0]['per_problem']
  assert aggregate_code.summarize('ep1', moved, PROTOCOL, probs)[0] == 'INVALID'           # problems in the wrong chunk


# ------------------------------------------------------------------------------------------------ run_eval.sh, fake TPU host
FAKE_VLLM = '''
import json, os
class SamplingParams:
  def __init__(self, n=1, **kw):
    self.n = n
class _Tok:
  def encode(self, text, add_special_tokens=False):
    out, i = [], 0
    while i < len(text):
      for s, t in (('<bos>', 2), ('<eos>', 1)):
        if text.startswith(s, i):
          out.append(t); i += len(s); break
      else:
        out.append(ord(text[i]) + 10); i += 1
    return out
  def decode(self, ids, skip_special_tokens=False):
    return ''.join({1: '<eos>', 2: '<bos>'}.get(t) or chr(t - 10) for t in ids)
class _O:
  def __init__(self, **kw):
    self.__dict__.update(kw)
class LLM:
  def __init__(self, model, **kw):
    self.tok, self.map = _Tok(), json.load(open(os.environ['FAKE_COMPLETIONS']))
  def get_tokenizer(self):
    return self.tok
  def generate(self, prompts, sampling_params, use_tqdm=False):
    outs = []
    for p, sp in zip(prompts, sampling_params):
      text = self.tok.decode(p['prompt_token_ids'])
      done = next((v for k, v in self.map.items() if k != '*' and k in text), self.map['*'])
      ids = self.tok.encode(done)
      outs.append(_O(prompt_token_ids=p['prompt_token_ids'], outputs=[
          _O(token_ids=ids, finish_reason='stop' if done.endswith('<eos>') else 'length', stop_reason=None) for _ in range(sp.n)]))
    return outs
'''
STUB_CONVERT = '''
import argparse, json, os, pathlib, time
ap = argparse.ArgumentParser(); ap.add_argument('--checkpoint'); ap.add_argument('--base-model'); ap.add_argument('--out')
ap.add_argument('--maxtext'); ap.add_argument('--compare', action='store_true'); a = ap.parse_args()
out = pathlib.Path(a.out)
with open(out.parent / 'convert-calls', 'a') as f:
  f.write(a.checkpoint + '\\n')
time.sleep(1)
if os.environ.get('FAIL_CONVERT'):
  raise SystemExit(1)
out.mkdir(parents=True)
(out / 'conversion.json').write_text(json.dumps(dict(checkpoint=a.checkpoint, converted=1)))
(out / '.merged').touch()
print('CONVERTED stub', flush=True)
'''
GCLOUD_SHIM = '''#!/usr/bin/env bash
case "$1 $2" in
  "storage ls") [ -n "$FAIL_LS" ] && { echo "ERROR: (gcloud.storage.ls) HTTPError 503: backend unavailable" >&2; exit 1; }
                ls -1 $3 2>/dev/null || { echo "ERROR: (gcloud.storage.ls) One or more URLs matched no objects." >&2; exit 1; };;
  "storage cp") shift 2; [ "$1" = -q ] && shift; mkdir -p "$(dirname "$2")"; if [ "$1" = - ]; then cat > "$2"; else cp "$1" "$2"; fi;;
  "storage cat") for f in $3; do cat "$f"; echo; done;;
  *) echo "unexpected gcloud $*" >&2; exit 1;;
esac
'''


def fake_host(tmp_path):
  """A repo copy with the real eval code (stubs for the math host_setup.sh and convert.py), a local gcloud, fake venvs."""
  repo, base = tmp_path / 'repo', tmp_path / 'host'
  copy = ['data/prompts/shared_format.py', 'data/prompts/shared_system_prompt.txt', 'data/prompts/chat_template.jinja',
          'experiments/open-r1-codeforces-sftrl/reward.py', 'experiments/openthoughts3-test-coverage/verify_code_targets.py',
          'experiments/openthoughts3-test-coverage/count_code_tests.py', 'experiments/gemma4-e4b/openr1-sftrl/eval/generate.py']
  copy += [f'experiments/open-r1-codeforces-sftrl/eval/{f}' for f in ('run_eval.sh', 'grade_code.py', 'aggregate_code.py', 'bwrap_status.sh',
                                                                       'protocol.json', 'problems.jsonl')]
  for rel in copy:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / rel, repo / rel)
  m = repo / 'experiments/gemma4-e4b/openr1-sftrl/eval'
  (m / 'host_setup.sh').write_text('echo EVAL_SETUP_READY stub\n')
  (m / 'convert.py').write_text(STUB_CONVERT)
  (tmp_path / 'fakevllm/vllm').mkdir(parents=True)
  (tmp_path / 'fakevllm/vllm/__init__.py').write_text(FAKE_VLLM)
  for py, extra in ((tmp_path / 'runtime/venv/bin/python', ''), (base / 'runtime/venv-eval-testkey/bin/python', f'PYTHONPATH={tmp_path}/fakevllm ')):
    py.parent.mkdir(parents=True)
    py.write_text(f'#!/bin/sh\n{extra}exec {sys.executable} "$@"\n')
    py.chmod(0o755)
  (tmp_path / 'bin').mkdir()
  (tmp_path / 'bin/gcloud').write_text(GCLOUD_SHIM)
  (tmp_path / 'bin/gcloud').chmod(0o755)
  (tmp_path / 'completions.json').write_text(json.dumps({'Okabe needs bananas': valid(OKABE), '*': 'No idea.</think>\n<answer>\nnone\n</answer><eos>'}))
  shutil.copyfile(FIXTURES, tmp_path / 'fixtures.sqlite')
  env = dict(os.environ, PATH=f'{tmp_path}/bin:{os.environ["PATH"]}', REPO=str(repo), RUNTIME=str(tmp_path / 'runtime'),
             HOST_BASE=str(base), LABEL='ep1', CKPT='gs://rebecca_east5/x/checkpoints/1488/model_params', COMPARE='', HOSTS='8',
             OUT_PREFIX=str(tmp_path / 'out'), EVAL_KEY='testkey', MODEL_REVISION='rev', FIXTURES=str(tmp_path / 'fixtures.sqlite'),
             PROTOCOL_SHA256=ec.PROTOCOL_SHA, COMMIT='c' * 40, ATTEMPT='a1', GRADE_WORKERS='2', MIN_FREE_GB='1',
             FAKE_COMPLETIONS=str(tmp_path / 'completions.json'))
  return repo, base, env


def run_engines(repo, env, chips, tmp_path, tag):
  procs = [subprocess.Popen(['bash', str(repo / 'experiments/open-r1-codeforces-sftrl/eval/run_eval.sh')],
                            env=dict(env, WORKER=str(c), CHIP=str(c)), stdout=open(tmp_path / f'{tag}-{c}.log', 'w'),
                            stderr=subprocess.STDOUT) for c in chips]
  return [p.wait(timeout=600) for p in procs], [(tmp_path / f'{tag}-{c}.log').read_text() for c in chips]


@needs_fixtures
@needs_sandbox
def test_run_eval_eight_engines_one_conversion_then_resume(tmp_path):
  repo, base, env = fake_host(tmp_path)
  codes, logs = run_engines(repo, env, range(8), tmp_path, 'first')
  assert codes == [0] * 8, [l[-1500:] for c, l in zip(codes, logs) if c][:1]
  for c, log in enumerate(logs):
    assert f'EVAL_TODO generate={c}' in log and 'JUDGE_SELFTEST ok' in log and log.rstrip().endswith('EVAL_HOST_DONE'), log[-800:]
  work = base / 'eval/ep1' / ec.PROTOCOL_SHA[:12]
  assert (work / 'convert-calls').read_text().splitlines() == [env['CKPT']]   # one conversion shared by eight engines
  out = Path(env['OUT_PREFIX'])
  assert sorted(p.name for p in out.glob('chunk-*.json')) == [f'chunk-{c:02d}.json' for c in range(8)]
  r = subprocess.run([sys.executable, str(repo / 'experiments/open-r1-codeforces-sftrl/eval/aggregate_code.py'), str(out), 'ep1',
                      str(repo / 'experiments/open-r1-codeforces-sftrl/eval/protocol.json'),
                      str(repo / 'experiments/open-r1-codeforces-sftrl/eval/problems.jsonl'), env['CKPT']], capture_output=True, text=True,
                     timeout=120)
  line = r.stdout.strip().splitlines()[-1]
  assert line.startswith('SUMMARY '), r.stdout[-500:] + r.stderr[-500:]
  s = json.loads(line[8:])
  assert s['samples'] == 400 and s['statuses'] == dict(passed=4, wrong_output=0, timeout=0, execution_error=0, no_program=396)
  assert s['pass_at_1'] == pytest.approx(0.01) and s['pass_at']['4']['mean'] == pytest.approx(0.01)
  assert s['format_valid'] == pytest.approx(0.01) and s['conversion'][0]['checkpoint'] == env['CKPT']
  assert (out / 'summary.json').exists() and s['commits'] == ['c' * 40]
  ckey = hashlib.sha256(env['CKPT'].encode()).hexdigest()[:8]
  assert len(list((work / f'raw-{"c" * 12}-{ckey}').glob('chunk-*.raw.jsonl'))) == 8
  assert (work / f'model-{ckey}-{"c" * 12}/.merged').exists() and (work / 'graded-a1').is_dir()   # per checkpoint+commit, per attempt
  codes, logs = run_engines(repo, env, [0], tmp_path, 'again')   # resumable: nothing left to do
  assert codes == [0] and 'EVAL_TODO generate=none' in logs[0]
  codes, logs = run_engines(repo, dict(env, FAIL_LS='1'), [0], tmp_path, 'ls')   # a failed listing is not an empty one
  assert codes == [3] and 'EVAL_FAILED listing' in logs[0]


@needs_fixtures
@needs_sandbox
def test_run_eval_refuses_bad_inputs_and_shares_a_failed_conversion(tmp_path):
  repo, base, env = fake_host(tmp_path)
  codes, logs = run_engines(repo, dict(env, PROTOCOL_SHA256='0' * 64), [0], tmp_path, 'proto')
  assert codes == [3] and 'EVAL_FAILED protocol' in logs[0]
  (tmp_path / 'fixtures.sqlite').write_bytes(b'not the fixtures')
  codes, logs = run_engines(repo, env, [0], tmp_path, 'fix')
  assert codes == [3] and 'EVAL_FAILED data' in logs[0]
  shutil.copyfile(FIXTURES, tmp_path / 'fixtures.sqlite')
  codes, logs = run_engines(repo, dict(env, FAIL_CONVERT='1'), range(3), tmp_path, 'conv')
  assert codes == [3, 3, 3]
  work = base / 'eval/ep1' / ec.PROTOCOL_SHA[:12]
  assert len((work / 'convert-calls').read_text().splitlines()) == 1   # the other engines did not retry it
  assert sum('another engine of attempt a1 failed' in log for log in logs) == 2


# ------------------------------------------------------------------------------------------------ launcher
def test_labels_checkpoints_and_outputs():
  assert ec.eval_labels() == ['base', 'ep1', 'ep2', 'ep3', 'b64-ep1', 'b64-ep2', 'b64-ep3']
  sha12 = ec.PROTOCOL_SHA[:12]
  run = 'gs://rebecca_east5/gemma4-e4b-openr1-codeforces-lowdata/sft/full-fp32w-openr1-codeforces-lowdata-sft/checkpoints'
  assert ec.checkpoint('base') == ('gs://rebecca_east5/afterpretraining/gemma4-e4b/base-maxtext-11b8250e/0/items', True)
  assert [ec.checkpoint(f'ep{k}') for k in (1, 2, 3)] == [(f'{run}/{s}/model_params', False) for s in (1488, 2976, 4464)]
  assert ec.eval_out('ep2') == f'gs://rebecca_east5/gemma4-e4b-openr1-codeforces-lowdata/eval/{sha12}/ep2'
  b64 = 'gs://rebecca_east5/gemma4-e4b-openr1-codeforces-lowdata/sft/full-fp32w-openr1-codeforces-lowdata-sft-b64/checkpoints'
  assert ec.checkpoint('b64-ep1') == (f'{b64}/1496/model_params', False)   # saved at update 187 (mpu 8); ep2/ep3 still training
  assert ec.eval_out('b64-ep1') == f'gs://rebecca_east5/gemma4-e4b-openr1-codeforces-lowdata/eval/{sha12}/b64-ep1'
  for bad in ('ep0', 'ep4', 'b64-ep0', 'b64-ep4', 'b32-ep1', 'epx', 'sweep'):
    with pytest.raises(KeyError):
      ec.checkpoint(bad)
  assert ec.verify_local() == []


def test_an_arm_in_progress_waits_for_its_checkpoints(tmp_path, monkeypatch):
  arm = tmp_path / 'b64'
  arm.mkdir()
  r = json.loads((ec.ARMS[''] / 'recipe.json').read_text())
  r.update(experiment='full-b64', updates_per_epoch=187, epoch_checkpoint_updates=[187, 374, 561], global_batch_size=64)
  (arm / 'recipe.json').write_text(json.dumps(r))
  monkeypatch.setitem(ec.ARMS, 'b64-', arm)
  assert ec.eval_labels()[-3:] == ['b64-ep1', 'b64-ep2', 'b64-ep3']
  assert ec.checkpoint('b64-ep1') is None   # no state yet

  def state(**run):
    (arm / 'supervisor-state.json').write_text(json.dumps({'runs': {'full-b64': run}}))
  state(status='PLACED', step=188, mpu=8, save_steps='187,374,561')
  assert ec.checkpoint('b64-ep1') is None   # the math supervisor's rule: 2 updates past the save
  state(status='PLACED', step=189, mpu=8, save_steps='187,374,561')
  assert ec.checkpoint('b64-ep1')[0].endswith('/full-b64/checkpoints/1496/model_params') and ec.checkpoint('b64-ep3') is None
  state(status='DONE', step=561, mpu=8, save_steps='187,374,561')
  assert ec.checkpoint('b64-ep3')[0].endswith('/checkpoints/4488/model_params')


def test_run_refuses_without_a_pushed_full_commit():
  for bad in (None, '', 'abc123', 'g' * 40):
    assert ec.verify_commit(bad, online=False)
  assert 'not a commit' in ec.verify_commit('0' * 40, online=False)[0]
  old = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'   # the math SFT pin, older than this eval
  assert any('eval/protocol.json is not in' in x for x in ec.verify_commit(old, online=False))
  r = subprocess.run([sys.executable, '-I', str(HERE / 'eval_codeforces.py'), 'run'], capture_output=True, text=True, timeout=120)
  assert r.returncode == 2 and 'run needs --commit' in r.stderr
  r = subprocess.run([sys.executable, '-I', str(HERE / 'eval_codeforces.py'), 'run', '--commit', 'deadbeef'], capture_output=True,
                     text=True, timeout=120)
  assert r.returncode == 2 and 'full 40-hex' in r.stderr


ORIG_OBSERVE = ec.Controller.observe


class FakeSSH:
  """Records (worker, command); answers like a host running eight engines that all finish (or engine `dead` dies).
  stop_ok=False: stops are not confirmed; launch_timeout: the launch SSH times out; probe_timeout: the probe SSH times out."""

  def __init__(self, dead=None, stop_ok=True, launch_timeout=False, probe_timeout=False, conversion=None):
    self.calls, self.dead, self.stop_ok, self.launch_timeout, self.probe_timeout = [], dead, stop_ok, launch_timeout, probe_timeout
    self.conversion = conversion

  def __call__(self, p, command, worker, timeout=300, check=True, agent=False):
    self.calls.append((worker, command))
    out = ''
    if 'echo VENV_CHECKED' in command:
      out = 'VENV_CHECKED\n'
    elif 'systemd-run' in command:
      if self.launch_timeout:
        raise subprocess.TimeoutExpired(command[:20], timeout)
      out = '\n'.join(re.findall(r'&& echo ([^\s;]+)', command)) + '\n'   # systemd_run prints each started unit
    elif 'systemctl stop' in command:
      out = 'STOP_DONE\n' if self.stop_ok else 'STILL_ACTIVE x\nSTOP_DONE\n'
    elif command.startswith('python3 -c'):
      if self.probe_timeout:
        raise subprocess.TimeoutExpired(command[:20], timeout)
      out = json.dumps([dict(done=c != self.dead, phase='grade', last=[], active=False, **({'tail': 'boom'} if c == self.dead else {}))
                        for c in range(8)])
    elif 'aggregate_code.py' in command:
      label = command.split('aggregate_code.py ', 1)[1].split()[1]
      out = 'SUMMARY ' + json.dumps(dict(pass_at_1=0.25, pass_at_1_se=0.04, samples_per_problem=4, pass_at={'4': {'mean': 0.4}},
                                         format_valid=0.9, truncated=0.1, statuses={'passed': 100}, mean_completion_tokens=5000.0,
                                         commits=['a' * 40], conversion_checkpoints=[self.conversion or ec.checkpoint(label)[0]]))
    return subprocess.CompletedProcess([], 0, stdout=out, stderr='')


@pytest.fixture
def controller(tmp_path, monkeypatch):
  monkeypatch.setattr(sweep, 'RUN_DIR', tmp_path)
  monkeypatch.setattr(sweep, 'STATE_PATH', tmp_path / 'state.json')
  monkeypatch.setattr(sweep, 'STATUS_PATH', tmp_path / 'status.json')
  monkeypatch.setattr(ec, 'RUN', tmp_path)
  monkeypatch.setattr(ec.Controller, 'ensure_src', lambda self, p: None)
  monkeypatch.setattr(ec.Controller, 'observe', lambda self, *a, **k: {})
  c = ec.Controller('a' * 40)
  p = dict(session='s1', resource_id='r', tpu_name='tpu-x', zone='us-east5-b', node_id='n', accelerator='v6e-8', hosts=1,
           claim=dict(claim_token='t', run_id='run'), phase='READY', phase_at=time.time(), run=None, polled_at=0, attempt=None,
           setup_key='a' * 16)
  c.state['placements']['s1'] = p
  return c, p


def test_eval_runs_eight_engines_on_host_zero_and_records_the_result(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  assert c.state['prepare']['status'] == 'READY' and set(c.state['evals']) == {'base', 'ep1', 'ep2', 'ep3', 'b64-ep1', 'b64-ep2', 'b64-ep3'}
  assert c.eval_todo()[:2] == ['base', 'ep1'] and not c.wants_slot()   # one slice at most, and it is held
  c.start_eval(p, 'ep1')
  worker, cmd = fake.calls[-1]
  units = p['attempt']['units']
  sections = cmd.split('sudo -n systemd-run')[1:]
  assert worker == 0 and len(units) == len(sections) == 8 and 'launching' not in p
  attempt = p['attempt']['id']
  for chip, (unit, sec) in enumerate(zip(units, sections)):
    assert f'--unit={unit} ' in sec and f'--setenv=WORKER={chip} ' in sec and f'--setenv=CHIP={chip} ' in sec
    assert f'--setenv=ATTEMPT={attempt} ' in sec and f'run-{attempt}-{chip}.log' in sec
    for k, v in (('HOSTS', '8'), ('CKPT', ec.checkpoint('ep1')[0]), ('OUT_PREFIX', ec.eval_out('ep1')), ('FIXTURES', ec.FIXTURES_HOST),
                 ('PROTOCOL_SHA256', ec.PROTOCOL_SHA), ('EVAL_KEY', ec.EVAL_KEY), ('COMPARE', ''), ('COMMIT', 'a' * 40)):
      assert f'--setenv={k}={v} ' in sec, (k, sec[:400])
    assert f'{c.src()}/experiments/open-r1-codeforces-sftrl/eval/run_eval.sh' in sec
  assert c.src() == f'{sweep.HOST_BASE}/src/{"a" * 12}-cfeval'
  assert p['phase'] == 'EVAL' and c.state['evals']['ep1']['status'] == 'PLACED'
  c.check_eval(p)
  assert any('aggregate_code.py ' + ec.eval_out('ep1') + ' ep1 ' in cmd for _, cmd in fake.calls)
  assert any(f'rm -rf {sweep.HOST_BASE}/eval/ep1/{ec.PROTOCOL_SHA[:12]}/model-*' in cmd and 'flock -n -x' in cmd for _, cmd in fake.calls)
  result = json.loads((ec.RUN / 'results/eval-ep1.json').read_text())
  assert result['pass_at_1'] == 0.25 and result['commit'] == 'a' * 40 and result['checkpoint'] == ec.checkpoint('ep1')[0]
  assert result['mixed_commits'] is False and result['aggregated_by_commit'] == 'a' * 40
  assert c.state['evals']['ep1']['status'] == 'DONE' and p['phase'] == 'READY' and p['eval'] is None
  c.write_status('ACTIVE')
  st = json.loads(sweep.STATUS_PATH.read_text())
  assert st['progress'] == dict(completed=1, total=7, unit='labels') and st['evals']['ep1']['status'] == 'DONE'


def test_a_dead_engine_fails_the_attempt_and_stops_all_eight_with_one_call(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH(dead=5)
  monkeypatch.setattr(sweep, 'ssh', fake)
  c.start_eval(p, 'ep2')
  units = p['attempt']['units']
  fake.calls.clear()
  c.check_eval(p)
  stops = [(w, cmd) for w, cmd in fake.calls if 'systemctl stop' in cmd]
  assert len(stops) == 1 and stops[0][0] == 0 and all(u in stops[0][1] for u in units)
  e = c.state['evals']['ep2']
  assert e['status'] == 'PENDING' and e['failures'] == 1 and 'engine 5' in e['history'][-1]['why'] and p['phase'] == 'READY'


def test_an_unconfirmed_stop_keeps_the_attempt(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(dead=0, stop_ok=False))
  c.start_eval(p, 'ep2')
  with pytest.raises(RuntimeError, match='could not confirm'):
    c.check_eval(p)
  assert p['phase'] == 'EVAL' and p['attempt']['units'] and c.state['evals']['ep2']['status'] == 'PLACED'


def test_a_timed_out_launch_is_stopped_before_the_next_one(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(launch_timeout=True, stop_ok=False))
  with pytest.raises(RuntimeError, match='started 0/8'):
    c.start_eval(p, 'ep1')
  left = p['launching']['units']
  assert len(left) == 8 and json.loads(sweep.STATE_PATH.read_text())['placements']['s1']['launching']['units'] == left
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  c.start_eval(p, 'ep1')
  first_stop = next(cmd for _, cmd in fake.calls if 'systemctl stop' in cmd)
  assert all(u in first_stop for u in left) and 'launching' not in p and p['phase'] == 'EVAL'


def test_ssh_timeouts_still_hit_the_deadline_and_an_unreachable_host_is_released(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  c.start_eval(p, 'ep3')
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(probe_timeout=True))
  p['attempt']['started_at'] -= ec.EVAL_DEADLINE + 1
  c.check_eval(p)   # probe timed out, deadline passed: failed (stops confirmed)
  assert c.state['evals']['ep3']['failures'] == 1 and p['phase'] == 'READY'
  c.start_eval(p, 'ep3')
  for _ in range(ec.MAX_PROBE_FAILURES - 1):
    c.check_eval(p)
  assert p['phase'] == 'EVAL'   # the count starts again with each attempt
  c.check_eval(p)
  assert p['phase'] == 'RELEASING' and c.state['evals']['ep3']['status'] == 'PENDING'


def test_a_claim_jobman_closed_dispatches_nothing_more(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  c.start_eval(p, 'base')
  units = p['attempt']['units']
  monkeypatch.setattr(sweep, 'jobman', lambda op, **q: {'state': 'CLOSED'})
  fake.calls.clear()
  ORIG_OBSERVE(c, p, 'RUNNING', phase='EVAL')
  assert p['closed'] and p['phase'] == 'CLOSED' and p['eval'] is None and p['attempt'] is None
  assert c.state['evals']['base']['status'] == 'PENDING' and p not in c.live()
  assert any('systemctl stop' in cmd and all(u in cmd for u in units) for _, cmd in fake.calls)


def test_release_stops_the_engines_on_host_zero(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  c.start_eval(p, 'base')
  fake.calls.clear()
  c.release(p, 'slice gone')
  assert [w for w, cmd in fake.calls if 'systemctl stop' in cmd] == [0]
  assert c.state['evals']['base']['status'] == 'PENDING' and p['phase'] == 'RELEASING'


def test_a_protocol_change_archives_results_and_requeues_every_label(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  c.start_eval(p, 'ep1')
  units = p['attempt']['units']
  c.state['evals']['base'].update(status='DONE')
  c.state['protocol_sha256'] = 'f' * 64
  c.save()
  (ec.RUN / 'results').mkdir()
  (ec.RUN / 'results/eval-base.json').write_text('{}')
  dry = ec.Controller()   # what `candidates` builds: no file moves
  assert dry.state['evals']['base']['status'] == 'DONE' and (ec.RUN / 'results/eval-base.json').exists()
  c2 = ec.Controller('a' * 40)
  c2.adopt_protocol()
  assert all(e['status'] == 'PENDING' for e in c2.state['evals'].values()) and c2.state['protocol_sha256'] == ec.PROTOCOL_SHA
  assert c2.state['previous_protocols']['f' * 64]['evals']['base']['status'] == 'DONE'
  assert (ec.RUN / 'results' / ('f' * 12) / 'eval-base.json').exists() and not (ec.RUN / 'results/eval-base.json').exists()
  p2 = c2.state['placements']['s1']
  assert p2['phase'] == 'READY' and p2['attempt'] is None and p2['leftover_units'] == units


def test_claims_only_a_us_east5_v6e8(controller):
  c, _ = controller
  for acc, zone in (('v6e-32', 'us-east5-b'), ('v6e-8', 'europe-west4-a')):
    with pytest.raises(ValueError):
      c.claim('r', dict(zone=zone, tpu_name='t'), 'n', acc, [])
  assert c.usable() == ['v6e-8']


def test_a_result_from_another_checkpoint_is_not_accepted(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(conversion='gs://rebecca_east5/other/checkpoints/1/model_params'))
  c.start_eval(p, 'ep2')
  c.check_eval(p)
  e = c.state['evals']['ep2']
  assert e['status'] == 'PENDING' and e['failures'] == 1 and 'are not of' in e['history'][-1]['why']
  assert not (ec.RUN / 'results/eval-ep2.json').exists()


def test_failed_launches_count_toward_the_label(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(launch_timeout=True))
  for k in range(sweep.MAX_EVAL_FAILURES):
    with pytest.raises(RuntimeError):
      c.start_eval(p, 'ep1')
  assert c.state['evals']['ep1']['status'] == 'FAILED' and c.state['evals']['ep1']['failures'] == sweep.MAX_EVAL_FAILURES
  assert 'launching' not in p   # stops were confirmed


def test_unconfirmed_stops_release_the_slice_after_a_few_tries(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(dead=1, stop_ok=False))
  c.start_eval(p, 'ep1')
  for _ in range(ec.MAX_STOP_FAILURES - 1):
    with pytest.raises(RuntimeError):
      c.check_eval(p)
  c.check_eval(p)
  assert p['phase'] == 'DRAINING' and c.state['evals']['ep1']['status'] == 'PENDING' and c.state['evals']['ep1']['failures'] == 1
  assert len(p['drain_units']) == 8 and p['eval'] is None and not c.wants_slot()   # the claim is kept: no second slice
  monkeypatch.setattr(ec.Controller, 'slice_ok', lambda self, p: True)
  p['polled_at'] = 0
  c.drive(p)   # still not confirmed: keeps draining
  assert p['phase'] == 'DRAINING'
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  p['polled_at'] = 0
  c.drive(p)   # confirmed: now the claim goes
  assert p['phase'] == 'RELEASING' and 'drain_units' not in p


def test_a_label_out_of_attempts_is_not_requeued_by_a_release(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  c.start_eval(p, 'ep1')
  c.state['evals']['ep1']['failures'] = sweep.MAX_EVAL_FAILURES
  c.release(p, 'slice gone')
  saved = json.loads(sweep.STATE_PATH.read_text())   # already FAILED in the state the release saved
  assert saved['evals']['ep1']['status'] == 'FAILED' and saved['placements']['s1']['phase'] == 'RELEASING'


def test_a_pause_while_draining_keeps_draining(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(stop_ok=False))
  c.start_eval(p, 'ep1')
  c.release(p, 'lifecycle PAUSED')
  assert p['phase'] == 'DRAINING'
  c.release(p, 'lifecycle PAUSED')   # what the base tick does on every tick while not ACTIVE
  assert p['phase'] == 'DRAINING' and len(p['drain_units']) == 8
  monkeypatch.setattr(ec.Controller, 'slice_ok', lambda self, p: (_ for _ in ()).throw(RuntimeError('describe 503')))
  p['drain_since'] -= ec.DRAIN_DEADLINE + 1
  p['polled_at'] = 0
  c.drive(p)   # a failing describe does not hold the claim past the deadline
  assert p['phase'] == 'RELEASING'


def test_engines_of_a_claim_jobman_closed_are_chased_until_stopped(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(stop_ok=False))
  c.start_eval(p, 'ep1')
  monkeypatch.setattr(sweep, 'jobman', lambda op, **q: {'state': 'LOST'})
  ORIG_OBSERVE(c, p, 'RUNNING', phase='EVAL')
  assert p['phase'] == 'CLOSED' and len(c.state['orphans']) == 1 and len(c.state['orphans'][0]['units']) == 8
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: {'id': 'n', 'state': 'READY'})
  c.state['orphans'][0]['polled_at'] = 0
  c.chase_orphans()
  assert len(c.state['orphans']) == 1   # still not confirmed
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  c.state['orphans'][0]['polled_at'] = 0
  c.chase_orphans()
  assert c.state['orphans'] == []


def test_a_moved_pin_rebuilds_the_runtime_before_the_next_label(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  p['setup_key'] = 'b' * 16   # built by an older commit
  c.start_eval(p, 'ep1')
  assert p['phase'] == 'SETUP' and p['setup_key'] == 'a' * 16 and p.get('eval') is None
  assert any('runtime/host_setup.sh' in cmd for _, cmd in fake.calls) and not any('systemd-run' in cmd and 'run_eval.sh' in cmd
                                                                                  for _, cmd in fake.calls)


def test_a_slice_stuck_in_clone_is_given_back(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  p.update(phase='CLONE', phase_at=time.time() - sweep.SETUP_DEADLINE - 1, error=dict(error='git clone failed'))
  c.drive(p)
  assert p['phase'] == 'RELEASING' and 'git clone failed' in p['release_reason']


def test_a_setup_launch_lost_mid_way_is_relaunched(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  p['phase'] = 'SETUP'
  assert c.setup_status(p) == ['RUNNING relaunched']
  assert p['setup_unit'].startswith('e4bcfeval-setup-') and any('runtime/host_setup.sh' in cmd for _, cmd in fake.calls)


def test_run_refuses_unless_the_jobman_experiment_is_active(controller, monkeypatch):
  c, p = controller
  p['closed'] = time.time()   # nothing placed
  for life in (None, 'COMPLETED', 'PAUSED'):
    monkeypatch.setattr(ec.Controller, 'lifecycle', lambda self, life=life: life)
    with pytest.raises(SystemExit) as e:
      c.run()
    assert e.value.code == 2


def test_a_paused_run_releases_its_slice_then_exits(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  c.start_eval(p, 'ep1')
  monkeypatch.setattr(ec.Controller, 'lifecycle', lambda self: 'PAUSED')
  monkeypatch.setattr(ec.Controller, 'observe', lambda self, *a, **k: {'state': 'LOST'})
  monkeypatch.setattr(ec.Controller, 'slice_ok', lambda self, p: True)
  monkeypatch.setattr(sweep, 'TICK', 0)
  with pytest.raises(SystemExit) as e:
    c.run()
  assert e.value.code == 2 and p['closed'] and c.state['evals']['ep1']['status'] == 'PENDING' and not c.live()


def test_a_release_during_setup_stops_the_setup_unit(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  p.update(phase='SETUP', setup_unit='e4bcfeval-setup-aaaaaaaa')
  c.release(p, 'lifecycle PAUSED')
  assert any('systemctl stop' in cmd and 'e4bcfeval-setup-aaaaaaaa' in cmd for _, cmd in fake.calls) and p['phase'] == 'RELEASING'


def test_an_expired_drain_hands_its_units_to_the_orphan_chase(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(stop_ok=False))
  c.start_eval(p, 'ep1')
  c.release(p, 'x')
  monkeypatch.setattr(ec.Controller, 'slice_ok', lambda self, p: True)
  p['drain_since'] -= ec.DRAIN_DEADLINE + 1
  p['polled_at'] = 0
  c.drive(p)
  assert p['phase'] == 'RELEASING' and len(c.state['orphans']) == 1 and len(c.state['orphans'][0]['units']) == 8


def test_the_runtime_marker_is_dropped_unless_the_venv_is_this_clones(controller, monkeypatch):
  c, p = controller
  fake = FakeSSH()
  monkeypatch.setattr(sweep, 'ssh', fake)
  c.start_setup(p)
  check = next(cmd for _, cmd in fake.calls if 'find_spec' in cmd)
  assert sweep.RUNTIME == f'{sweep.HOST_BASE}/runtime-cfeval'   # not the training supervisors' shared runtime
  assert f'case "$m" in {c.src()}/*)' in check and f'rm -f {sweep.RUNTIME}/setup-{"a" * 16}.json' in check
  assert "e4bcfeval-setup-*" in check and 'e4bcfeval-setup-aaaaaaaa.service' in check   # other commits' installers stop
  assert p['setup_unit'] == 'e4bcfeval-setup-aaaaaaaa'
  monkeypatch.setattr(sweep, 'ssh', lambda *a, **k: subprocess.CompletedProcess([], 255, stdout='', stderr='ssh: timeout'))
  p['setup_key'] = 'b' * 16   # pretend a pin change: the new launch's check fails
  with pytest.raises(RuntimeError, match='did not pass'):
    c.start_setup(p)   # an unverified venv is never trusted
  assert 'setup_key' not in p   # so the next poll checks and launches again instead of trusting a ready marker
  p['phase'] = 'SETUP'
  assert 'e4bcfeval-setup-aaaaaaaa' in ec.Controller.tracked_units(p)


def test_the_venv_check_refuses_while_another_installer_runs(tmp_path, monkeypatch):
  bin_dir = tmp_path / 'bin'
  bin_dir.mkdir()
  (bin_dir / 'systemctl').write_text('#!/bin/sh\necho "e4bcfeval-setup-bbbbbbbb.service loaded active running x"\n')
  (bin_dir / 'sudo').write_text('#!/bin/sh\nexit 1\n')   # the stop is refused
  for f in bin_dir.iterdir():
    f.chmod(0o755)
  r = subprocess.run(['bash', '-c', ec.venv_check('a' * 16, '/nowhere', 'e4bcfeval-setup-aaaaaaaa')], capture_output=True, text=True,
                     env=dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}'))
  assert r.stdout.strip().splitlines()[-1] == 'OTHER_SETUP_ACTIVE e4bcfeval-setup-bbbbbbbb.service'
  (bin_dir / 'systemctl').write_text('#!/bin/sh\nexit 1\n')   # the listing itself fails
  r = subprocess.run(['bash', '-c', ec.venv_check('a' * 16, '/nowhere', 'e4bcfeval-setup-aaaaaaaa')], capture_output=True, text=True,
                     env=dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}'))
  assert r.stdout.strip().splitlines()[-1] == 'LIST_FAILED'


def test_a_drain_ended_by_a_vanished_slice_still_chases_its_units(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH(stop_ok=False))
  c.start_eval(p, 'ep1')
  c.release(p, 'x')
  monkeypatch.setattr(ec.Controller, 'slice_ok', lambda self, p: False)   # e.g. unhealthy past the grace period
  p['polled_at'] = 0
  c.drive(p)
  assert p['phase'] == 'RELEASING' and len(c.state['orphans']) == 1


def test_a_slot_given_back_at_a_deadline_is_not_reclaimed_at_once(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  p.update(phase='WAIT_PREPARE', phase_at=time.time() - sweep.SETUP_DEADLINE - 1)
  c.drive(p)
  assert p['phase'] == 'RELEASING' and c.state['pool_skip'][p['resource_id']] > time.time() + 3600


def test_finishing_that_keeps_failing_past_the_deadline_fails_the_attempt(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(sweep, 'ssh', FakeSSH())
  c.start_eval(p, 'ep1')
  monkeypatch.setattr(ec.Controller, 'finish_eval', lambda self, *a: (_ for _ in ()).throw(OSError('results dir not writable')))
  with pytest.raises(OSError):
    c.check_eval(p)   # within the deadline: retried next poll
  p['attempt']['started_at'] -= ec.EVAL_DEADLINE + 1
  c.check_eval(p)
  assert p['phase'] == 'READY' and c.state['evals']['ep1']['failures'] == 1


def test_a_restart_needs_github_only_for_an_unverified_commit(controller, monkeypatch):
  c, p = controller
  monkeypatch.setattr(ec, 'configure', lambda: None)   # keep the test's state paths
  offline = []
  monkeypatch.setattr(ec, 'verify_commit', lambda commit, online=True: [ec.FETCH_FAILED] if online else offline)
  monkeypatch.setattr(ec.Controller, 'lifecycle', lambda self: 'ACTIVE')
  ran = []
  monkeypatch.setattr(ec.Controller, 'run', lambda self: ran.append(self.state['verified_commit']))
  monkeypatch.setattr(sys, 'argv', ['eval_codeforces.py', 'run', '--commit', 'a' * 40])
  with pytest.raises(SystemExit) as e:
    ec.main()
  assert e.value.code == 1 and not ran   # transient: systemd retries (exit 2 would not)
  c.state['verified_commit'] = 'a' * 40
  c.save()
  ec.main()
  assert ran == ['a' * 40]
  offline.append('experiments/open-r1-codeforces-sftrl/eval/protocol.json differs between aaaaaaaaaaaa and this tree')
  with pytest.raises(SystemExit) as e:
    ec.main()   # verified before, but the local checks fail now: refused
  assert e.value.code == 2 and len(ran) == 1
