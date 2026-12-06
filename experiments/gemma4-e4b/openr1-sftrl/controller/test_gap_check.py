"""Offline checks for the AIME 2026 gap check (controller/gap_check.py and controller/gap_check/)."""
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import types

import jinja2
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gap_check as gc  # noqa: E402

base, sweep = gc.base, gc.sweep
PREFIX = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl'
CKPT = f'{PREFIX}/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params'
sys.path.insert(0, str(sweep.REPO / 'data' / 'prompts'))
import shared_format as fmt  # noqa: E402


def load(name):
  spec = importlib.util.spec_from_file_location(f'gap_check_{name}', gc.FILES / f'{name}.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


gen = load('generate_it')
agg = load('aggregate')
snap = load('it_snapshot')


def sweep_state(**run):
  """A 26K sweep state: 25,909 rows (202 updates per epoch), full-fp32w-lr6e-5 done, its ep3 eval recorded."""
  default = dict(status='DONE', step=606, updates=606, mpu=4, output='sft-full', epochs=3)
  default.update(run)
  return dict(prepare=dict(status='READY', stats=dict(sft=dict(rows=25909))), runs={'full-fp32w-lr6e-5': default},
              evals={'full-fp32w-lr6e-5-ep3': dict(status='DONE', checkpoint=CKPT)})


def write(path, value):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(value if isinstance(value, str) else json.dumps(value))


@pytest.fixture
def controller(monkeypatch, tmp_path):
  for name in ('EVAL_PROTOCOL', 'EVAL_SHA', 'EVAL_KEY', 'EVAL_DEADLINE', 'EXPERIMENT_ID', 'RUN_DIR', 'STATE_PATH',
               'STATUS_PATH', 'REGION', 'ZONES', 'BUCKET', 'RUNS', 'eval_labels', 'UNIT', 'RUNTIME'):
    monkeypatch.setattr(sweep, name, getattr(sweep, name))
  for name in ('EXP', 'LABELS', 'RUN_DIR', 'ACCELERATORS'):
    monkeypatch.setattr(base, name, getattr(base, name))
  for name in ('STAGED', 'PROTOCOLS', 'SFT'):
    monkeypatch.setattr(gc, name, {})
  monkeypatch.setattr(gc, 'RUN_DIR', tmp_path / 'gap')
  monkeypatch.setattr(gc, 'SWEEP_STATE', tmp_path / 'sweep' / 'supervisor-state.json')

  def unexpected_remote_call(*args, **kwargs):
    pytest.fail(f'unstubbed remote call: {args}, {kwargs}')

  for name in ('ssh', 'describe', 'jobman', 'gcloud_json'):
    monkeypatch.setattr(sweep, name, unexpected_remote_call)
  monkeypatch.setattr(sweep, 'pool_member', lambda: False)
  write(gc.SWEEP_STATE, sweep_state())
  gc.configure()
  return gc.Supervisor()


def pinned_protocol():
  return json.loads(gc.diag.pinned('protocol.json'))


def protocol(run):
  return json.loads((gc.PROTOCOL_DIR / f'{run}.json').read_bytes())


def aime_rows():
  return [r for r in map(json.loads, gc.diag.pinned('benchmarks.jsonl').decode().splitlines()) if r['source'] == 'aime26']


# ------------------------------------------------------------------------------------------------ run table and protocols
def test_run_table_order_numbers_and_settings():
  assert gc.RUN_ORDER == ('it-32k-t1', 'sft-32k-t1', 'sft-32k-t06', 'it-16k-t1', 'it-16k-t06')
  assert [spec['no'] for spec in gc.RUNS] == [1, 4, 5, 2, 3]   # the user's numbering, run 1 first, then 4, 5, 2, 3
  by_no = {spec['no']: spec for spec in gc.RUNS}
  assert {k: by_no[1][k] for k in ('model', 'temperature', 'top_p', 'top_k', 'max_tokens')} == dict(
      model='it', temperature=1.0, top_p=0.95, top_k=64, max_tokens=32768)
  assert {k: by_no[2][k] for k in ('model', 'temperature', 'top_p', 'top_k', 'max_tokens')} == dict(
      model='it', temperature=1.0, top_p=0.95, top_k=64, max_tokens=16384)
  assert {k: by_no[3][k] for k in ('model', 'temperature', 'top_p', 'top_k', 'max_tokens')} == dict(
      model='it', temperature=0.6, top_p=0.95, top_k=None, max_tokens=16384)
  assert {k: by_no[4][k] for k in ('model', 'temperature', 'top_p', 'top_k', 'max_tokens')} == dict(
      model='sft', temperature=1.0, top_p=0.95, top_k=64, max_tokens=32768)
  assert {k: by_no[5][k] for k in ('model', 'temperature', 'top_p', 'top_k', 'max_tokens')} == dict(
      model='sft', temperature=0.6, top_p=0.95, top_k=None, max_tokens=32768)
  for spec in gc.RUNS:   # room for every prompt (SFT measured: 964 tokens) plus the new tokens; 18,560 is the pinned value
    assert spec['max_model_len'] >= spec['max_tokens'] + gc.MAX_PROMPT_TOKENS['sft']
    assert spec['max_model_len'] == (34816 if spec['max_tokens'] == 32768 else pinned_protocol()['engine']['max_model_len'])


@pytest.mark.parametrize('spec', gc.RUNS, ids=lambda s: s['run'])
def test_protocol_changes_only_the_intended_fields(spec):
  pin, p = pinned_protocol(), protocol(spec['run'])
  it = spec['model'] == 'it'
  common = {'schema', 'decided', 'benchmark_order', 'benchmarks', 'dataset', 'benchmarks_sha256', 'chunks', 'chunk_rule', 'sampling'}
  engine_changed = it or spec['max_model_len'] != pin['engine']['max_model_len']
  want = common | ({'engine'} if engine_changed else set()) | ({'prompt', 'scoring', 'conversion', 'it'} if it else set())
  assert {k for k in set(p) | set(pin) if p.get(k) != pin.get(k)} == want
  assert p['runtime'] == pin['runtime'] and gc.runtime_key(p) == gc.runtime_key(pin)
  assert p['benchmark_order'] == ['aime26'] and p['benchmarks'] == {'aime26': pin['benchmarks']['aime26']}
  assert p['chunks'] == 16
  sampling = dict(pin['sampling'], temperature=spec['temperature'], top_p=spec['top_p'], max_tokens=spec['max_tokens'])
  if spec['top_k'] is not None:
    sampling['top_k'] = spec['top_k']
  if it:
    sampling['stop_token_ids'] = [1, 106]
  assert p['sampling'] == sampling and p['sampling']['seed'] == pin['sampling']['seed']
  engine = dict(pin['engine'], max_model_len=spec['max_model_len'])
  if it:
    engine['generation_config'] = p['engine']['generation_config']
    assert p['engine']['generation_config'] != pin['engine']['generation_config']
  assert p['engine'] == engine
  for key in ('max_num_seqs', 'max_num_batched_tokens', 'hbm_utilization', 'prefix_caching', 'backend'):
    assert p['engine'][key] == pin['engine'][key]
  if it:
    assert p['it'] == gc.IT
  else:
    assert (p['prompt'], p['scoring'], p['conversion']) == (pin['prompt'], pin['scoring'], pin['conversion'])
  assert p['decided']['generate_py_sha256'] == gc.sha256(gc.generator_bytes(spec))
  assert p['schema'] == f'e4b-aime26-gap-check-{spec["run"]}-v1'


def test_built_files_are_current_and_shas_are_distinct():
  files = gc.build_files()
  assert all(path.read_bytes() == data for path, data in files.items())
  suite = json.loads(gc.SUITE_PATH.read_bytes())
  shas = [run['protocol_sha256'] for run in suite['runs']]
  assert [run['run'] for run in suite['runs']] == list(gc.RUN_ORDER) and len(set(shas)) == 5
  for run in suite['runs']:
    assert run['protocol_sha256'] == gc.sha256((gc.PROTOCOL_DIR / f'{run["run"]}.json').read_bytes())
    assert run['out'] == f'{PREFIX}/eval/{run["protocol_sha256"][:12]}/{run["run"]}'


def test_benchmarks_transform_keeps_the_30_aime_rows_in_order():
  out = gc.transformed_benchmarks(gc.diag.pinned('benchmarks.jsonl'))
  rows = [json.loads(line) for line in out.decode().splitlines()]
  pinned_rows = aime_rows()
  assert len(rows) == 30 == len(pinned_rows) and [r['idx'] for r in rows] == list(range(30))
  assert all(r['n'] == 16 and r['source'] == 'aime26' for r in rows)
  strip = lambda r: {k: v for k, v in r.items() if k not in ('idx', 'n')}   # noqa: E731
  assert [strip(r) for r in rows] == [strip(r) for r in pinned_rows]
  assert [list(r) for r in rows] == [list(r) for r in pinned_rows]
  for spec in gc.RUNS:
    assert protocol(spec['run'])['benchmarks_sha256'] == gc.sha256(out)


def test_generators():
  pinned = gc.diag.pinned('generate.py')
  by_run = {spec['run']: gc.generator_bytes(spec) for spec in gc.RUNS}
  assert by_run['sft-32k-t06'] == pinned   # no top_k: the pinned generator, byte for byte
  diff = [(a, b) for a, b in zip(pinned.decode().splitlines(), by_run['sft-32k-t1'].decode().splitlines()) if a != b]
  assert len(diff) == 1 and diff[0][1] == diff[0][0].replace("max_tokens=S['max_tokens'],",
                                                             "max_tokens=S['max_tokens'], top_k=S['top_k'],")
  assert by_run['sft-32k-t1'] == (HERE / 'decoding_diag' / 'generate.py').read_bytes()   # the diagnostic's patch
  for run in ('it-32k-t1', 'it-16k-t1', 'it-16k-t06'):
    assert by_run[run] == gc.GENERATE_IT_PATH.read_bytes()


@pytest.mark.skipif(not gc.REFERENCE_MANIFEST.exists(), reason='reference manifest not on this machine')
def test_it_settings_match_the_reference_manifest():
  m = json.loads(gc.REFERENCE_MANIFEST.read_text())
  assert gc.IT['repo'] == m['model']['repo'] and gc.IT['revision'] == m['model']['revision']
  assert gc.IT_FILES == {k: v for k, v in m['model']['files'].items() if k != 'README.md'}
  assert gc.IT['instruction'] == m['protocol']['instruction']
  assert gc.IT['chat_template_kwargs'] == m['protocol']['chat_template_kwargs'] and m['protocol']['system_prompt'] is None
  assert gc.IT['bytes'] == m['model']['bytes']
  d = m['decoding']
  assert (d['temperature'], d['top_p'], d['top_k'], d['max_new_tokens'], d['n']) == (1.0, 0.95, 64, 32768, 16)
  assert m['engine']['max_model_len'] == 34816   # the value this check's 32k runs use


def test_configure_refuses_stale_files(controller, monkeypatch, tmp_path):
  stale = tmp_path / 'protocols'
  stale.mkdir()
  for spec in gc.RUNS:
    (stale / f'{spec["run"]}.json').write_bytes((gc.PROTOCOL_DIR / f'{spec["run"]}.json').read_bytes())
  (stale / 'it-16k-t06.json').write_text('{}')
  monkeypatch.setattr(gc, 'PROTOCOL_DIR', stale)
  with pytest.raises(ValueError, match='rerun build'):
    gc.configure()


# ------------------------------------------------------------------------------------------------ prompts
def test_sft_runs_use_the_pinned_sft_prompt():
  problem = aime_rows()[0]['problem']
  text = fmt.render(problem)
  assert text.startswith('<bos>' + fmt.SYSTEM) and text.endswith(f'User: {problem}\n\nAssistant: <think>\n')
  for spec in gc.RUNS:
    if spec['model'] == 'sft':
      assert b"ids = [fmt.prompt_ids(q['problem'], tok) for q in mine]" in gc.generator_bytes(spec)


GEMMA_LIKE = ('{{ bos_token }}{% if enable_thinking %}<|turn>system\n<|think|><turn|>\n{% endif %}'
              '{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}'
              '{% if add_generation_prompt %}<|turn>model\n{% endif %}')
SPECIAL = {'<pad>': 0, '<eos>': 1, '<bos>': 2, '<|think|>': 98, '<|channel>': 100, '<channel|>': 101, '<|turn>': 105, '<turn|>': 106}


class FakeTokenizer:
  """Special tokens as Gemma 4 ids, every other character its own id; renders GEMMA_LIKE (a stand-in for the real template)."""

  def __init__(self, template=GEMMA_LIKE):
    self.template, self.calls = jinja2.Environment().from_string(template), []

  def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
    self.calls.append(dict(messages=messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs))
    return self.template.render(messages=messages, bos_token='<bos>', add_generation_prompt=add_generation_prompt, **kwargs)

  def encode(self, text, add_special_tokens=True):
    ids, i = ([2] if add_special_tokens else []), 0
    while i < len(text):
      token = next((t for t in SPECIAL if text.startswith(t, i)), None)
      ids.append(SPECIAL[token] if token else 1000 + ord(text[i]))
      i += len(token) if token else 1
    return ids

  def convert_tokens_to_ids(self, token):
    return SPECIAL[token]

  def convert_ids_to_tokens(self, ids):
    names = {v: k for k, v in SPECIAL.items()}
    return [names.get(i, f'<{i}>') for i in ids]


def test_it_prompt_is_the_chat_template_with_thinking_and_the_instruction():
  tok, problem = FakeTokenizer(), aime_rows()[3]['problem']
  text, ids = gen.render_prompt(tok, gc.IT, problem)
  user = 'Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive.\n\n' + problem
  assert tok.calls == [dict(messages=[{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True,
                            enable_thinking=True)]
  assert text == f'<bos><|turn>system\n<|think|><turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n'
  assert ids[0] == 2 and ids.count(2) == 1 and 1 not in ids and ids == tok.encode(text, add_special_tokens=False)


@pytest.mark.parametrize('template, error', [
    (GEMMA_LIKE.replace('{% if enable_thinking %}', '{% if false %}'), 'thinking is on'),
    ('{{ bos_token }}' + GEMMA_LIKE, 'one <bos>'),
    (GEMMA_LIKE.replace('{{ bos_token }}', ''), 'one <bos>'),
    (GEMMA_LIKE.replace('{{ m.content }}', '{{ m.content | trim }} '), 'verbatim'),
    (GEMMA_LIKE + '<eos>', 'no <eos>'),
])
def test_it_prompt_rendering_is_checked(template, error):
  with pytest.raises(ValueError, match=error):
    gen.render_prompt(FakeTokenizer(template), gc.IT, 'Find x.\n')


@pytest.mark.parametrize('eos, want', [(1, [1, 106]), ([1, 106], [1, 106]), ([1, 106, 50], [1, 50, 106]), (None, [1, 106])])
def test_it_stop_ids_add_the_snapshot_eos(eos, want):
  config = {} if eos is None else {'eos_token_id': eos}
  assert gen.stop_ids(FakeTokenizer(), dict(stop_token_ids=[1, 106]), gc.IT, config) == want


def test_it_stop_ids_must_be_eos_and_end_of_turn():
  with pytest.raises(ValueError, match='not'):
    gen.stop_ids(FakeTokenizer(), dict(stop_token_ids=[1, 105]), gc.IT, {})
  with pytest.raises(ValueError, match='eos_token_id'):
    gen.stop_ids(FakeTokenizer(), dict(stop_token_ids=[1, 106]), gc.IT, {'eos_token_id': ['<eos>']})


# ------------------------------------------------------------------------------------------------ IT answer extraction
@pytest.mark.parametrize('text, final, opened, closed', [
    ('<|channel>thought\nmaybe \\boxed{1}<channel|>So \\boxed{277}.<turn|>', 'So \\boxed{277}.<turn|>', True, True),
    ('<|channel>thought\n\\boxed{12} and on and on', '', True, False),            # truncated while thinking
    ('No thinking: \\boxed{5}<turn|>', 'No thinking: \\boxed{5}<turn|>', False, False),
    ('<|channel>a<channel|>first \\boxed{3}<|channel>b<channel|>last \\boxed{4}', 'last \\boxed{4}', True, True),
    ('<|channel>a<channel|>answer \\boxed{3} <|channel>again \\boxed{9}', 'answer \\boxed{3} ', True, True),   # 2nd thought open
    ('answer \\boxed{8} <|channel>then think', 'answer \\boxed{8} ', True, False),
])
def test_final_response(text, final, opened, closed):
  assert gen.final_response(text) == (final, opened, closed)


@pytest.mark.parametrize('text, predicted', [
    ('<|channel>thought \\boxed{1}<channel|>Thus \\boxed{2} then \\boxed{277}.<turn|>', '277'),   # last box of the final response
    ('<|channel>thought \\boxed{12}<channel|>The answer is 12.<turn|>', None),               # box only in the thought: failure
    ('<|channel>thought \\boxed{12} still thinking', None),                                   # never closed: failure
    ('<|channel>t<channel|>\\boxed{\\frac{1}{2}}<turn|>', '\\frac{1}{2}'),
])
def test_it_answer_extraction_uses_the_final_response(text, predicted):
  final, _, _ = gen.final_response(text)
  assert fmt.extract_answer(final) == predicted   # what grade.py's grade_math hands to Math-Verify
  assert agg.extraction_failed(dict(predicted=fmt.extract_answer(final))) == (predicted is None)


# ------------------------------------------------------------------------------------------------ aggregation and re-score
def record(pid, idx, samples):
  """samples: (correct, tokens, finish_reason, predicted) tuples."""
  return dict(idx=idx, problem_id=pid, source='aime26', answer='1', prompt_tokens=100, samples=[
      dict(sample=i, correct=c, completion_tokens=t, finish_reason=f, predicted=p, reason='ok', eos_appended=False,
           think_opened=True, think_closed=f != 'length', text='', full_text='') for i, (c, t, f, p) in enumerate(samples)])


def test_summary_metrics_and_the_16k_rescore():
  recs = [
      record('aime26-01', 0, [(True, 16384, 'stop', '1'), (True, 16385, 'stop', '1'), (False, 32768, 'length', None),
                              (True, 100, 'stop', '1')]),
      record('aime26-02', 1, [(False, 200, 'stop', '7'), (False, 32768, 'length', None), (False, 300, 'stop', ' '),
                              (False, 400, 'stop', '9')]),
  ]
  s = agg.summarize(recs, 2, 4, 32768, 16384, 'it')
  assert s['accuracy'] == 3 / 8 and s['correct'] == 3 and s['pass_at_n'] == 0.5 and s['all_n_correct'] == 0
  assert math.isclose(s['accuracy_se'], math.sqrt(((0.75 - 0.375) ** 2 + (0 - 0.375) ** 2) / 1 / 2))
  assert s['truncated'] == 2 / 8 and s['extraction_failures'] == 3 and s['length_short'] == 0
  assert s['max_completion_tokens'] == 32768 and s['median_completion_tokens'] == (400 + 16384) / 2
  assert s['think'] == dict(opened=8, closed=6, unclosed=2)
  assert s['strict']['correct'] == 0 and s['strict']['parse_failures'] == 8   # full_text is empty in these records
  r = s['rescore']   # 16,385 tokens counts wrong; exactly 16,384 tokens that stopped keeps its grade
  assert r['cap'] == 16384 and r['correct'] == 2 and r['accuracy'] == 2 / 8 and r['pass_at_n'] == 0.5 and r['cut'] == 3 / 8
  assert s['per_problem'] == {'aime26-01': [3, 4, 2], 'aime26-02': [0, 4, 0]}
  assert 'rescore' not in agg.summarize(recs, 2, 4, 32768, 0, 'sft') and 'think' not in agg.summarize(recs, 2, 4, 32768, 0, 'sft')


def test_rescore_counts_a_sample_cut_exactly_at_the_cap():
  assert agg.cut_at(dict(completion_tokens=16384, finish_reason='length'), 16384)
  assert not agg.cut_at(dict(completion_tokens=16384, finish_reason='stop'), 16384)
  assert agg.cut_at(dict(completion_tokens=16385, finish_reason='stop'), 16384)


def test_summary_finds_samples_cut_by_max_model_len_and_missing_samples():
  short = [record('aime26-01', 0, [(False, 30000, 'length', None), (True, 10, 'stop', '1')])]
  assert agg.summarize(short, 1, 2, 32768, 0, 'sft')['length_short'] == 1
  with pytest.raises(ValueError, match='samples'):
    agg.summarize([record('aime26-01', 0, [(True, 10, 'stop', '1')])], 1, 2, 32768, 0, 'sft')
  with pytest.raises(ValueError, match='twice'):
    agg.summarize(short * 2, 2, 2, 32768, 0, 'sft')
  with pytest.raises(ValueError, match='problems'):
    agg.summarize(short, 2, 2, 32768, 0, 'sft')


FAKE_GCLOUD = r'''#!/usr/bin/env python3
import glob, os, sys
root = os.environ['FAKE_BUCKET']
args = [a for a in sys.argv[1:] if a != '-q']
assert args[0] == 'storage', args
def local(uri):
    return os.path.join(root, uri[len('gs://'):])
if args[1] == 'cat':
    paths = sorted(glob.glob(local(args[2])))
    if not paths:
        sys.stderr.write('One or more URLs matched no objects.\n'); sys.exit(1)
    for p in paths:
        sys.stdout.buffer.write(open(p, 'rb').read())
elif args[1] == 'cp' and args[2] == '-':
    if os.environ.get('FAIL_UPLOAD'):
        sys.exit(1)
    os.makedirs(os.path.dirname(local(args[3])), exist_ok=True)
    open(local(args[3]), 'wb').write(sys.stdin.buffer.read())
else:
    sys.exit(f'unexpected {args}')
'''


@pytest.fixture
def bucket(tmp_path):
  (tmp_path / 'bin').mkdir()
  fake = tmp_path / 'bin' / 'gcloud'
  fake.write_text(FAKE_GCLOUD.replace('/usr/bin/env python3', sys.executable))
  fake.chmod(0o755)
  out = 'gs://bucket/eval/abc/it-32k-t1'
  env = dict(os.environ, PATH=f'{tmp_path / "bin"}:{os.environ["PATH"]}', FAKE_BUCKET=str(tmp_path / 'bucket'))
  return out, env, tmp_path / 'bucket' / 'bucket/eval/abc/it-32k-t1'


def write_chunks(root, chunks, problems, samples, protocol_sha='p' * 64, label='it-32k-t1', drop=None, corrupt=None):
  root.mkdir(parents=True, exist_ok=True)
  for c in range(chunks):
    if c == drop:
      continue
    recs = [record(f'aime26-{i:02d}', i, [(i % 2 == 0, 1000 + s, 'stop', '1') for s in range(samples)])
            for i in range(problems) if i % chunks == c]
    for r in recs:
      r['samples'][0]['full_text'] = 'line\u2028separator'   # literal in the file, as grade.py writes it
    body = gzip.compress(('\n'.join(json.dumps(r, ensure_ascii=False) for r in recs) + '\n').encode(), mtime=0)
    (root / f'chunk-{c:02d}.jsonl.gz').write_bytes(body + (b'x' if c == corrupt else b''))
    (root / f'chunk-{c:02d}.json').write_text(json.dumps(dict(
        label=label, chunk=c, problems=len(recs), protocol_sha256=protocol_sha, jsonl_gz_sha256=hashlib.sha256(body).hexdigest(),
        grader_errors=0)))


def run_aggregate(out, env, kind='it', cap=16384, protocol_sha='p' * 64):
  args = [out, 'it-32k-t1', 4, 6, 3, 32768, cap, kind, protocol_sha]
  return subprocess.run([sys.executable, str(gc.FILES / 'aggregate.py'), *map(str, args)], env=env, capture_output=True, text=True,
                        timeout=60)


def test_aggregate_program_end_to_end(bucket):
  out, env, root = bucket
  write_chunks(root, 4, 6, 3)
  proc = run_aggregate(out, env)
  assert proc.returncode == 0, proc.stdout + proc.stderr
  line = proc.stdout.strip().splitlines()[-1]
  summary = json.loads(line[len('SUMMARY '):])
  assert summary['accuracy'] == 0.5 and summary['problems'] == 6 and summary['samples'] == 18
  assert summary['protocol_sha256'] == ['p' * 64] and summary['rescore']['accuracy'] == 0.5
  stored = (root / 'summary.json').read_bytes()
  assert summary['summary_sha256'] == hashlib.sha256(stored).hexdigest()
  assert {k: v for k, v in summary.items() if k != 'summary_sha256'} == json.loads(stored)


@pytest.mark.parametrize('case', ['missing', 'corrupt', 'protocol', 'upload', 'sft_no_conversion'])
def test_aggregate_program_fails_closed(bucket, case):
  out, env, root = bucket
  write_chunks(root, 4, 6, 3, drop=1 if case == 'missing' else None, corrupt=2 if case == 'corrupt' else None)
  if case == 'upload':
    env['FAIL_UPLOAD'] = '1'
  proc = run_aggregate(out, env, protocol_sha='q' * 64 if case == 'protocol' else 'p' * 64,
                       kind='sft' if case == 'sft_no_conversion' else 'it')
  line = proc.stdout.strip().splitlines()[-1]
  if case == 'missing':
    assert line == 'INCOMPLETE ' + json.dumps(dict(label='it-32k-t1', missing_chunks=[1]))
  elif case == 'sft_no_conversion':   # finish_eval refuses it: no conversion of the requested checkpoint (test_finish_*)
    assert json.loads(line[len('SUMMARY '):])['conversion_checkpoints'] == []
  else:
    assert proc.returncode == 1 and line.startswith('FAILED ') and not (root / 'summary.json').exists()


# ------------------------------------------------------------------------------------------------ checkpoint
def test_checkpoint_follows_the_sweep_rule(tmp_path):
  path = tmp_path / 'state.json'
  write(path, sweep_state())
  assert gc.resolve_checkpoint(path) == CKPT
  assert json.loads(path.read_text()) == sweep_state()   # read-only


@pytest.mark.parametrize('change, error', [
    (dict(run=dict(status='PLACED', step=500)), 'not saved'),
    (dict(run=dict(mpu='4')), 'positive integer'),
    (dict(recorded='gs://rebecca_east5/other/model_params'), 'recorded'),
    (dict(rows=25600), 'not update 606'),
])
def test_checkpoint_refusals(tmp_path, change, error):
  state = sweep_state(**change.get('run', {}))
  if 'recorded' in change:
    state['evals']['full-fp32w-lr6e-5-ep3']['checkpoint'] = change['recorded']
  if 'rows' in change:
    state['prepare']['stats']['sft']['rows'] = change['rows']
  path = tmp_path / 'state.json'
  write(path, state)
  with pytest.raises(ValueError, match=error):
    gc.resolve_checkpoint(path)


@pytest.mark.skipif(not gc.SWEEP_STATE.exists(), reason='26K sweep state not on this machine')
def test_live_sweep_state_resolves_update_606():
  before = gc.SWEEP_STATE.stat().st_mtime_ns
  assert gc.resolve_checkpoint() == CKPT
  assert gc.SWEEP_STATE.stat().st_mtime_ns == before


def test_identity_is_separate_from_the_other_evals(controller):
  assert controller.state['commit'] == base.PIN and controller.state['runs'] == {}
  assert controller.src() == f'{sweep.HOST_BASE}/src/{base.PIN[:12]}-gap-check'
  assert controller.engine_script() == f'{controller.gap_dir()}/engine.sh' and controller.worker_script() == controller.gap_dir()
  assert sweep.UNIT == 'e4bgapchk' and sweep.RUNTIME == f'{sweep.HOST_BASE}/runtime/gemma4-e4b-aime-gap-check'
  assert sweep.EXPERIMENT_ID == gc.EXP and list(controller.state['evals']) == list(gc.RUN_ORDER)
  assert sweep.EVAL_SHA == gc.sha256(gc.SUITE_PATH.read_bytes())
  assert controller.state['sft_checkpoint'] == CKPT
  for spec in gc.RUNS:
    sha = gc.sha256((gc.PROTOCOL_DIR / f'{spec["run"]}.json').read_bytes())
    assert controller.eval_out(spec['run']) == f'{PREFIX}/eval/{sha[:12]}/{spec["run"]}'
    assert controller.eval_checkpoint(spec['run']) == ((gc.IT_MODEL_ID if spec['model'] == 'it' else CKPT), False)
  assert controller.eval_checkpoint('full-fp32w-lr6e-5-ep3') is None


def test_a_state_started_with_another_checkpoint_is_refused(controller):
  controller.state['sft_checkpoint'] = 'gs://rebecca_east5/x/model_params'
  controller.save()
  with pytest.raises(ValueError, match='SFT checkpoint'):
    gc.Supervisor()


# ------------------------------------------------------------------------------------------------ placement
@pytest.mark.parametrize('acc, zone, verdict', [
    ('v5p-64', 'us-east5-a', 'unsupported accelerator v5p-64'),
    ('v6e-32', 'us-east5-b', 'unsupported accelerator v6e-32'),
    ('v6e-8', 'us-east5-a', 'unsupported accelerator v6e-8'),
    ('v5p-32', 'us-east5-b', 'outside us-east5-a'),
    ('v5p-16', 'us-east5-c', 'outside us-east5-a'),
    ('v5p-32', 'us-east5-a', None),
    ('v5p-16', 'us-east5-a', None),
])
def test_probe_refuses_other_types_and_zones(controller, monkeypatch, acc, zone, verdict):
  allowed = []

  def probe(self, rid, accelerator, central, allowed_exps):
    allowed.append(allowed_exps)
    return dict(zone=zone, tpu_name='tpu'), 'node'

  monkeypatch.setattr(sweep.Supervisor, 'probe_slot', probe)
  got = controller.probe_slot('slot', acc, {}, {'some-pool-experiment'})
  assert got == (verdict or (dict(zone=zone, tpu_name='tpu'), 'node'))
  assert allowed in ([], [{gc.EXP}])   # central reservations: only this experiment's own


def test_claim_refuses_a_second_slice_other_types_and_stranded_claims(controller, monkeypatch):
  claims, active = [], []
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'active_claims': active}[op])
  monkeypatch.setattr(sweep.Supervisor, 'claim', lambda self, rid, ident, node_id, acc, pool_exps: claims.append((acc, pool_exps)))
  for acc, zone in (('v5p-64', 'us-east5-a'), ('v6e-32', 'us-east5-a'), ('v5p-32', 'us-east5-b')):
    with pytest.raises(ValueError, match='Cannot claim'):
      controller.claim('slot', dict(zone=zone, tpu_name='tpu'), 'node', acc, ['pool'])
  controller.claim('slot', dict(zone='us-east5-a', tpu_name='tpu'), 'node', 'v5p-16', ['pool'])
  assert claims == [('v5p-16', [])]   # never as a pool member
  controller.state['placements']['p'] = dict(session='p', phase='EVAL')
  with pytest.raises(ValueError, match='only one'):
    controller.claim('slot2', dict(zone='us-east5-a', tpu_name='tpu2'), 'node2', 'v5p-32', [])
  del controller.state['placements']['p']
  active.append(dict(experiment_id=gc.EXP, resource_id='slot0', state='LAUNCHING', run_id='lost'))
  with pytest.raises(RuntimeError, match='jobman claim failed: not claiming'):
    controller.claim('slot3', dict(zone='us-east5-a', tpu_name='tpu3'), 'node3', 'v5p-16', [])
  assert claims == [('v5p-16', [])] and controller.stranded == active


def test_capacity_considers_only_unowned_v5p32_and_v5p16(controller, monkeypatch):
  assert controller.usable() == ['v5p-32', 'v5p-16']
  slices = [('v5p64:0', 'tpu-64', 'v5p-64'), ('v6e32:0', 'tpu-v6e', 'v6e-32'), ('v5p16:0', 'tpu-16', 'v5p-16'),
            ('v5p32:0', 'tpu-32', 'v5p-32'), ('owned:0', 'tpu-owned', 'v5p-32'), ('stale:0', 'tpu-stale', 'v5p-32')]
  rows = [dict(resource_id=rid, region=base.REGION, accelerator=acc) for rid, _, acc in slices]
  rows[4]['assigned_experiment_id'] = 'gemma4-e4b-other-active'
  rows[5]['assigned_experiment_id'] = 'gemma4-e4b-paused'
  nodes = [dict(name=f'projects/p/locations/{base.ZONE}/nodes/{name}', state='READY', health='HEALTHY', acceleratorType=acc,
                networkEndpoints=[{}] * sweep.LAYOUTS[acc][0]['processes']) for _, name, acc in slices]
  answers = dict(active_claims=[], central_reservations={},
                 lifecycles={'gemma4-e4b-other-active': 'ACTIVE', 'gemma4-e4b-paused': 'PAUSED'},
                 identities={rid: dict(tpu_name=name) for rid, name, _ in slices})
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: answers[op])
  monkeypatch.setattr(sweep, 'gcloud_json', lambda args, timeout=90: (0, nodes))
  monkeypatch.setattr(controller, 'board', lambda: rows)
  probed = []
  monkeypatch.setattr(controller, 'probe_slot', lambda rid, acc, central, allowed: probed.append(rid) or 'busy')
  assert not controller.wants_slot()   # until Jobman has said which claims are active
  controller.stranded = []
  assert controller.wants_slot()
  controller.capacity(dry=True)
  assert set(probed) == {'v5p32:0', 'stale:0', 'v5p16:0'} and 'owned:0' not in controller.verdicts
  assert not {'v5p64:0', 'v6e32:0'} & set(controller.verdicts)


# ------------------------------------------------------------------------------------------------ run order and the gate
def run1_record(strict_correct, accuracy=0.5):
  return dict(accuracy=accuracy, accuracy_se=0.05, samples=480, protocol_sha256=gc.PROTOCOLS['it-32k-t1']['sha'],
              strict=dict(correct=strict_correct, accuracy=strict_correct / 480, parse_failures=20))


def finish(controller, label, strict_correct=230):
  controller.state['evals'][label]['status'] = 'DONE'
  if label == gc.VALIDATION_RUN:
    controller.validate(run1_record(strict_correct))


def test_run_order_is_1_4_5_2_3_after_validation(controller):
  assert controller.eval_todo() == ['it-32k-t1']
  controller.state['placements']['p'] = dict(session='p', phase='EVAL', eval='it-32k-t1')
  assert controller.eval_todo() == []
  del controller.state['placements']['p']
  finish(controller, 'it-32k-t1', strict_correct=226)
  assert controller.state['validation']['status'] == 'PASSED'
  assert controller.eval_todo() == ['sft-32k-t1', 'sft-32k-t06', 'it-16k-t1', 'it-16k-t06']
  finish(controller, 'sft-32k-t1')
  controller.state['evals']['sft-32k-t06']['status'] = 'FAILED'   # a failed run does not stop the ones after it
  assert controller.eval_todo() == ['it-16k-t1', 'it-16k-t06']
  assert not controller.all_done()
  finish(controller, 'it-16k-t1')
  finish(controller, 'it-16k-t06')
  assert controller.all_done() and controller.eval_todo() == []


@pytest.mark.parametrize('correct, ok', [(281, True), (185, True), (282, False), (184, False)])   # 233 +- 48 samples (10 points)
def test_validation_gate_boundaries(controller, correct, ok):
  finish(controller, 'it-32k-t1', strict_correct=correct)
  v = controller.state['validation']
  assert v['status'] == ('PASSED' if ok else 'FAILED') and v['difference'] == correct - 233 and v['strict_correct'] == correct
  assert controller.eval_todo() == (list(gc.RUN_ORDER[1:]) if ok else [])


@pytest.mark.parametrize('correct', [140, 300])
def test_validation_far_off_holds_the_rest_until_accepted(controller, correct):
  finish(controller, 'it-32k-t1', strict_correct=correct)
  v = controller.state['validation']
  assert v['status'] == 'FAILED' and v['difference'] == correct - 233
  assert [controller.state['evals'][label]['status'] for label in gc.RUN_ORDER] == ['DONE'] + ['HELD'] * 4
  assert controller.eval_todo() == [] and controller.all_done() and not controller.wants_slot()
  assert gc.accept(controller, 'user: run anyway') == list(gc.RUN_ORDER[1:])
  assert controller.eval_todo() == list(gc.RUN_ORDER[1:]) and controller.state['validation']['accepted']['note'] == 'user: run anyway'
  assert json.loads(sweep.STATE_PATH.read_text())['evals']['sft-32k-t1']['status'] == 'PENDING'
  controller.validate(run1_record(correct))   # the same result decided again (a finish repeated after a restart): accept stays
  assert controller.state['validation']['accepted']['note'] == 'user: run anyway' and controller.eval_todo()


def test_a_finished_run_is_never_requeued(controller):
  controller.state['evals']['sft-32k-t1'].update(status='DONE', failures=0)
  p = dict(session='s', attempt=dict(id='a'), eval_failure='eval attempt over 4 h')
  controller.requeue_eval(p, 'sft-32k-t1')
  assert controller.state['evals']['sft-32k-t1']['status'] == 'DONE' and 'eval_failure' not in p
  assert controller.state['evals']['sft-32k-t1']['failures'] == 0


def test_restart_after_the_result_was_committed_only_cleans_up(controller, monkeypatch):
  label = 'it-32k-t1'
  controller.state['evals'][label].update(status='DONE')
  p = dict(session='s', tpu_name='tpu', phase='EVAL', phase_at=0, eval=label, hosts=1, polled_at=0,
           attempt=dict(id='a', units=[['u']], started_at=0, log='/x/run-a'))   # long past the 4 h attempt deadline
  controller.state['placements']['s'] = p
  cleaned = []
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: cleaned.append(complete))
  monkeypatch.setattr(controller, 'fail_eval', lambda *args: pytest.fail('a finished attempt counted as a failure'))
  controller.drive(p)
  assert cleaned == [True] and p['phase'] == 'READY' and p['eval'] is None and p['attempt'] is None
  assert controller.state['evals'][label]['status'] == 'DONE'


def test_validation_run_failing_holds_the_rest(controller):
  p = dict(session='s', attempt=dict(id='a'), eval_failure='boom')
  controller.state['evals']['it-32k-t1'].update(status='PLACED', failures=sweep.MAX_EVAL_FAILURES - 1)
  controller.requeue_eval(p, 'it-32k-t1')
  assert controller.state['evals']['it-32k-t1']['status'] == 'FAILED'
  assert all(controller.state['evals'][label]['status'] == 'HELD' for label in gc.RUN_ORDER[1:]) and controller.all_done()


def test_interrupted_launch_fails_even_with_an_empty_queue(controller, monkeypatch):
  label = 'it-32k-t1'
  controller.state['evals'][label].update(status='PLACED', checkpoint=gc.IT_MODEL_ID)
  p = dict(session='s', phase='READY', phase_at=gc.time.time(), eval=label, hosts=1,
           attempt=dict(id='a', units=[['u']], started_at=gc.time.time(), log='/x/run-a'))
  controller.state['placements']['s'] = p
  failed = []
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failed.append(why))
  monkeypatch.setattr(controller, 'release', lambda *args, **kwargs: pytest.fail('released without failing the launch'))
  controller.drive(p)
  assert failed == ['controller restarted during eval launch']


# ------------------------------------------------------------------------------------------------ staging and launch
def test_stage_commands_build_the_run_files_idempotently(controller, monkeypatch, tmp_path):
  root = tmp_path / 'clone'
  subprocess.run(['git', 'init', '-q', str(root)], check=True)
  alternates = root / '.git' / 'objects' / 'info' / 'alternates'
  alternates.write_text(str(sweep.REPO / '.git' / 'objects') + '\n')   # the pinned commit's objects, read-only
  monkeypatch.setattr(controller, 'src', lambda: str(root))
  gap = Path(controller.gap_dir())
  for label in ('it-32k-t1', 'sft-32k-t1'):
    command = '; '.join(controller.stage_commands(label))
    want = {f'{label}/protocol.json': gc.PROTOCOLS[label]['sha'], f'{label}/generate.py': gc.PROTOCOLS[label]['generate_sha'],
            f'{label}/benchmarks.jsonl': gc.PROTOCOLS[label]['protocol']['benchmarks_sha256'],
            **{name: gc.sha256((gc.FILES / name).read_bytes()) for name in gc.HOST_FILES}}
    for _ in range(2):   # the second run finds every file in place
      subprocess.run(['bash', '-c', command], check=True)
      assert {n: gc.sha256((gap / n).read_bytes()) for n in want} == want
      assert not list(gap.rglob('*.staging')) and not list(gap.rglob('*.pinned'))
  (gap / 'it-32k-t1' / 'benchmarks.jsonl').write_text('{"earlier": "build"}\n')
  alternates.unlink()   # without the pinned object the build stops before replacing anything
  assert subprocess.run(['bash', '-c', '; '.join(controller.stage_commands('it-32k-t1'))], capture_output=True).returncode
  assert (gap / 'it-32k-t1' / 'benchmarks.jsonl').read_text() == '{"earlier": "build"}\n'


def test_staging_uses_the_bytes_checked_at_startup(controller, monkeypatch, tmp_path):
  edited = tmp_path / 'generate_it.py'
  edited.write_text(gc.GENERATE_IT_PATH.read_text() + '\n# edited after startup\n')
  monkeypatch.setattr(gc, 'GENERATE_IT_PATH', edited)
  command = '; '.join(controller.stage_commands('it-32k-t1'))
  assert gc.PROTOCOLS['it-32k-t1']['generate_sha'] in command and gc.sha256(edited.read_bytes()) not in command
  with pytest.raises(ValueError, match='rerun build'):   # and a restart refuses it until build records the new generator
    gc.configure()


def test_launch_stages_the_run_and_passes_its_protocol(controller, monkeypatch):
  p = dict(hosts=2, session='placement', tpu_name='fake-tpu', phase='READY')
  controller.state['placements']['placement'] = p
  launched, staged = {}, []
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: None)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  commands = {}

  def systemd_run(unit, command, env, log, work):
    launched[unit], commands[unit] = env, command
    return unit

  monkeypatch.setattr(sweep, 'systemd_run', systemd_run)

  def ssh(placement, command, host, **kwargs):
    if command.startswith('set -e'):
      staged.append(command)
      return subprocess.CompletedProcess([], 0, stdout='', stderr='')
    assert command.startswith('mkdir')
    return subprocess.CompletedProcess([], 0, stdout='\n'.join(placement['attempt']['units'][host]), stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  controller.stage(p)   # outside a launch (the base stages on WAIT_PREPARE -> READY): the shared host files only
  assert len(staged) == 2 and all('/gap-check/engine.sh' in c and '/protocol.json' not in c for c in staged)
  staged.clear()
  label = 'sft-32k-t06'
  controller.state['validation'] = dict(status='PASSED')
  controller.state['evals']['it-32k-t1']['status'] = 'DONE'
  assert controller.eval_todo()[1] == label
  controller.start_eval(p, label)
  assert p['phase'] == 'EVAL' and len(launched) == 8 and len(staged) == 2 and controller.launching is None
  assert all(f'/gap-check/{label}/protocol.json' in c and shlex.quote(gc.TRANSFORM) in c for c in staged)
  proto = gc.PROTOCOLS[label]
  for unit, env in launched.items():
    assert unit.startswith(f'e4bgapchk-eval-{label}-')
    assert env['RUN'] == label and env['LABEL'] == label and env['CKPT'] == CKPT and env['HOSTS'] == 8
    assert env['PROTOCOL_SHA'] == proto['sha'] and env['PROTOCOL_KEY'] == proto['sha'][:12] and env['CHUNKS'] == 16
    assert env['GENERATE_SHA'] == proto['generate_sha'] and env['BENCHMARKS_SHA'] == proto['protocol']['benchmarks_sha256']
    assert env['OUT_PREFIX'] == controller.eval_out(label) and env['MODEL_REVISION'] == sweep.SWEEP['model_revision']
    assert commands[unit][3:7] == ['bash', controller.engine_script(), controller.gap_dir(), p['attempt']['log'] + '.data']
  assert sorted(env['WORKER'] for env in launched.values()) == list(range(8))
  assert controller.state['evals'][label]['checkpoint'] == CKPT
  staged = [item['host_files_sha256'] for item in json.loads(sweep.STATE_PATH.read_text())['evals'][label]['host_files_staged']]
  assert staged == [{n: gc.sha256(gc.STAGED[n]) for n in gc.HOST_FILES}]   # saved with the attempt


def test_setup_to_eval_stages_shared_files_then_the_run(controller, monkeypatch):
  """WAIT_PREPARE -> READY (the base stages there, before any run is chosen) -> EVAL, through drive()."""
  now = gc.time.time()
  p = dict(session='s', resource_id='slot', tpu_name='tpu', zone=base.ZONE, node_id='1', accelerator='v5p-16', hosts=2,
           phase='WAIT_PREPARE', phase_at=now, polled_at=0, claim={'claim_token': 't'}, attempt=None, run=None)
  controller.state['placements']['s'] = p
  staged, launched = [], []
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: {})
  monkeypatch.setattr(controller, 'ensure_src', lambda placement: None)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'systemd_run', lambda unit, command, env, log, work: launched.append(unit) or unit)

  def ssh(placement, command, host, **kwargs):
    if command.startswith('set -e'):
      staged.append(command)
      return subprocess.CompletedProcess([], 0, stdout='', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='\n'.join(placement['attempt']['units'][host]), stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  controller.drive(p)
  assert p['phase'] == 'READY' and len(staged) == 2 and not launched
  assert all('/gap-check/engine.sh' in c and '/gap-check/it-32k-t1/' not in c for c in staged)
  p['polled_at'] = 0
  controller.drive(p)
  assert p['phase'] == 'EVAL' and p['eval'] == 'it-32k-t1' and len(launched) == 8
  assert all('/gap-check/it-32k-t1/protocol.json' in c for c in staged[2:]) and len(staged) == 4


# ------------------------------------------------------------------------------------------------ result
def good_summary(controller, label):
  spec = gc.RUN_BY_NAME[label]
  cap = 16384 if spec['max_tokens'] > 16384 else 0
  s = dict(label=label, kind=spec['model'], protocol_sha256=[gc.PROTOCOLS[label]['sha']], problems=30, samples=480,
           samples_per_problem=16, accuracy=0.47, accuracy_se=0.06, pass_at_n=0.8, all_n_correct=0.1, correct=226, truncated=0.01,
           mean_completion_tokens=6000.0, extraction_failures=20, length_short=0, timeouts=0, summary_sha256='s' * 64,
           per_problem={})
  if cap:
    s['rescore'] = dict(cap=cap, accuracy=0.45, accuracy_se=0.06, pass_at_n=0.8, correct=216, cut=0.02)
  if spec['model'] == 'sft':
    s['conversion_checkpoints'] = [CKPT]
  if spec['model'] == 'it':
    s['think'] = dict(opened=480, closed=478, unclosed=2)
    s['strict'] = dict(correct=230, accuracy=230 / 480, parse_failures=20, accuracy_se=0.06, pass_at_n=0.8, all_n_correct=0.1)
  return s


@pytest.mark.parametrize('case', ['ok', 'protocol', 'short', 'length_short', 'no_rescore', 'conversion', 'no_readback', 'no_strict'])
def test_finish_checks_the_summary_and_writes_the_result(controller, monkeypatch, case):
  label = 'it-32k-t1' if case != 'conversion' else 'sft-32k-t1'
  controller.state['evals'][label].update(status='PLACED', checkpoint=controller.eval_checkpoint(label)[0])
  summary = good_summary(controller, label)
  if case == 'protocol':
    summary['protocol_sha256'] = [gc.PROTOCOLS['it-16k-t1']['sha']]
  elif case == 'short':
    summary.update(samples=479)
  elif case == 'length_short':
    summary['length_short'] = 3
  elif case == 'no_rescore':
    del summary['rescore']
  elif case == 'conversion':
    summary['conversion_checkpoints'] = ['gs://rebecca_east5/other/model_params']
  elif case == 'no_readback':
    del summary['summary_sha256']
  elif case == 'no_strict':
    del summary['strict']
  p = dict(hosts=2, session='placement', tpu_name='fake-tpu', accelerator='v5p-16', phase='EVAL', eval=label,
           attempt=dict(id='a', units=[[], []], started_at=0, log='/x/run-a'))
  calls = []

  def ssh(placement, command, host, **kwargs):
    calls.append((command, host))
    return subprocess.CompletedProcess([], 0, stdout='noise\nSUMMARY ' + json.dumps(summary) + '\n', stderr='')

  failures = []
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failures.append(why))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'set_phase', lambda placement, phase, **kw: None)
  controller.finish_eval(p, label, 60)
  command, host = calls[0]
  assert host == 0 and command.startswith(f'python3 {controller.gap_dir()}/aggregate.py {controller.eval_out(label)} {label} 16 30 '
                                          f'16 32768 16384 {gc.RUN_BY_NAME[label]["model"]} {gc.PROTOCOLS[label]["sha"]}')
  result = gc.RUN_DIR / 'results' / f'gap-{label}.json'
  if case == 'ok':
    assert not failures and controller.state['evals'][label]['status'] == 'DONE'
    r = json.loads(result.read_text())
    assert r['protocol_sha256'] == gc.PROTOCOLS[label]['sha'] and r['engine']['max_model_len'] == 34816
    assert r['placement'] == dict(accelerator='v5p-16', tpu_name='fake-tpu', engines=8) and r['accuracy'] == 0.47
    assert r['attempt'] == 'a'
    assert controller.state['validation']['status'] == 'PASSED'
  else:
    assert failures and not result.exists() and controller.state['evals'][label]['status'] == 'PLACED'


def test_report_table(controller, monkeypatch, tmp_path):
  baseline = tmp_path / 'baseline.json'
  write(baseline, dict(benchmarks=dict(aime26=dict(accuracy=0.025, accuracy_se=0.0149, pass_at_n=0.1333, truncated=0.6208,
                                                   mean_completion_tokens=14278.2))))
  monkeypatch.setattr(gc, 'BASELINE_RESULT', baseline)
  results = tmp_path / 'results'
  for label in ('it-32k-t1', 'it-16k-t1', 'sft-32k-t06'):
    s = good_summary(controller, label)
    write(results / f'gap-{label}.json', dict(s, run=label, protocol_sha256=gc.PROTOCOLS[label]['sha'], out='gs://x',
                                              engine=dict(backend='vllm-torchtpu', max_model_len=1, max_num_seqs=64,
                                                          max_num_batched_tokens=8192, hbm_utilization=0.85, prefix_caching=False),
                                              placement=dict(accelerator='v5p-16', engines=8)))
  write(tmp_path / 'state.json', dict(evals={'it-16k-t06': dict(status='HELD')}, validation=dict(status='PASSED')))
  table = gc.report_table(results, tmp_path / 'state.json')
  rows = [line for line in table.splitlines() if line.startswith('| ')]
  assert 'not run (HELD)' in rows[4] and 'not run (no state)' in rows[6] and '"status": "PASSED"' in table
  assert [row.split(' | ')[0] for row in rows[1:]] == ['| ref', '| 1', '| 2', '| 3', '| base', '| 4', '| 5']
  assert '48.5 (233/480)' in rows[1] and '47.0 ± 6.0' in rows[2] and rows[2].endswith('| 45.0 |')
  assert rows[3].endswith('| run 1: 45.0 |') and 'not run' in rows[4] and '2.5 ± 1.5' in rows[5] and 'not run' in rows[6]
  assert rows[7].endswith('| 45.0 |')


def test_a_second_run_process_is_refused(controller, monkeypatch):
  import fcntl
  gc.RUN_DIR.mkdir(parents=True, exist_ok=True)
  with (gc.RUN_DIR / 'run.lock').open('a') as held:
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for action in (['run'], ['accept', 'why']):
      monkeypatch.setattr(sys, 'argv', ['gap_check.py', *action])
      monkeypatch.setattr(gc.Supervisor, 'run', lambda self: pytest.fail('a second controller ran'))
      with pytest.raises(SystemExit) as exit_info:
        gc.main()
      assert exit_info.value.code == gc.LOCKED_EXIT == 75   # retryable: RestartPreventExitStatus=2 must not stop the unit


def test_status_lists_every_run(controller, monkeypatch):
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'lifecycles': {gc.EXP: 'ACTIVE'}, 'active_claims': []}[op])
  monkeypatch.setattr(controller, 'capacity', lambda: None)
  controller.tick()
  status = json.loads(sweep.STATUS_PATH.read_text())
  assert list(status['evals']) == list(gc.RUN_ORDER) and status['queue'] == ['it-32k-t1'] and status['unrecorded_claims'] == []
  assert status['evals']['it-32k-t1']['out'] == controller.eval_out('it-32k-t1') and status['phase'] == 'PENDING_CAPACITY'


# ------------------------------------------------------------------------------------------------ host scripts
@pytest.fixture
def host(tmp_path):
  """A fake host: the clone's eval directory with stub host_setup/convert/grade, the staged gap-check files, fake gcloud and df."""
  repo = tmp_path / 'repo'
  here = repo / 'experiments/gemma4-e4b/openr1-sftrl/eval'
  here.mkdir(parents=True)
  calls = tmp_path / 'calls'
  (here / 'host_setup.sh').write_text(f'echo "setup $EVAL_KEY $MODEL_REVISION" >> {calls}\n')
  (here / 'convert.py').write_text(
      'import json, sys\nfrom pathlib import Path\nout = Path(sys.argv[sys.argv.index("--out") + 1])\nout.mkdir()\n'
      '(out / ".merged").touch()\n(out / "conversion.json").write_text("{}")\n'
      f'open({str(calls)!r}, "a").write("convert " + " ".join(sys.argv[1:]) + "\\n")\n')
  (here / 'grade.py').write_text(f'import sys\nopen({str(calls)!r}, "a").write("grade " + " ".join(sys.argv[1:]) + "\\n")\n')
  gap = tmp_path / 'clone-eval' / 'gap-check'
  gap.mkdir(parents=True)
  (gap / 'engine.sh').write_bytes((gc.FILES / 'engine.sh').read_bytes())
  (gap / 'it_snapshot.py').write_text(
      'import os, sys\nfrom pathlib import Path\nPath(sys.argv[2]).mkdir(parents=True, exist_ok=True)\n'
      f'open({str(calls)!r}, "a").write("snapshot " + os.environ["HF_HUB_OFFLINE"] + " " + sys.argv[2] + "\\n")\n')
  generate = f'import sys\nopen({str(calls)!r}, "a").write("generate " + " ".join(sys.argv[1:]) + "\\n")\n'.encode()
  bench = gc.transformed_benchmarks(gc.diag.pinned('benchmarks.jsonl'))
  for label in ('it-32k-t1', 'sft-32k-t1'):
    (gap / label).mkdir()
    (gap / label / 'protocol.json').write_bytes((gc.PROTOCOL_DIR / f'{label}.json').read_bytes())
    (gap / label / 'benchmarks.jsonl').write_bytes(bench)
    (gap / label / 'generate.py').write_bytes(generate)
  shared, runtime = tmp_path / 'shared', tmp_path / 'runtime'
  for venv in (shared / 'runtime/venv-eval-KEY/bin', runtime / 'venv/bin'):
    venv.mkdir(parents=True)
    (venv / 'python').symlink_to(sys.executable)
  binary = tmp_path / 'bin'
  binary.mkdir()
  (binary / 'gcloud').write_text(
      '#!/bin/bash\nprintf "gcloud %s\\n" "$*" >> "$CALLS"\n'
      'if [[ $2 == ls ]]; then [[ -n $LIST_OUTPUT ]] && printf "%s\\n" "$LIST_OUTPUT"; '
      '[[ -n $LIST_ERROR ]] && { printf "%s\\n" "$LIST_ERROR" >&2; exit 1; }; fi; exit 0\n')
  (binary / 'df').write_text('#!/bin/sh\nprintf "Avail\\n%sG\\n" "$FREE_GB"\n')
  for name in ('gcloud', 'df'):
    (binary / name).chmod(0o755)
  out = f'{PREFIX}/eval/abc/it-32k-t1'
  env = dict(os.environ, PATH=f'{binary}:{Path(sys.executable).parent}:/usr/bin:/bin', REPO=str(repo), RUNTIME=str(runtime),
             HOST_BASE=str(shared), RUN='it-32k-t1', LABEL='it-32k-t1', CKPT=gc.IT_MODEL_ID, WORKER='1', CHIP='1', HOSTS='8',
             OUT_PREFIX=out, EVAL_KEY='KEY', MODEL_REVISION='REV', PROTOCOL_KEY=gc.PROTOCOLS['it-32k-t1']['sha'][:12],
             PROTOCOL_SHA=gc.PROTOCOLS['it-32k-t1']['sha'], BENCHMARKS_SHA=gc.sha256(bench), GENERATE_SHA=gc.sha256(generate),
             CHUNKS='16', CALLS=str(calls), LIST_OUTPUT='', LIST_ERROR='ERROR: One or more URLs matched no objects.', FREE_GB='80',
             VLLM_CACHE_ROOT=str(tmp_path / 'vllm-cache'))   # never the test runner's own cache
  return gap, env, calls


def run_engine(gap, env, attempt):
  return subprocess.run(['bash', str(gap / 'engine.sh'), str(gap), str(attempt)], env=env, capture_output=True, text=True,
                        timeout=60)


def test_engine_it_run_fetches_the_snapshot_and_generates_its_chunks(controller, host, tmp_path):
  gap, env, calls = host
  proc = run_engine(gap, env, tmp_path / 'attempt')
  assert proc.returncode == 0, proc.stdout + proc.stderr
  assert 'EVAL_TODO generate=1 9' in proc.stdout and proc.stdout.strip().endswith('EVAL_HOST_DONE')
  lines = calls.read_text().splitlines()
  model = f'{env["HOST_BASE"]}/models/gemma-4-E4B-it-{gc.IT["revision"]}'
  cache = f'{env["HOST_BASE"]}/eval/it-32k-t1/{env["PROTOCOL_KEY"]}'
  run_dir = gap / 'it-32k-t1'
  assert lines == [
      f'gcloud storage ls {env["OUT_PREFIX"]}/chunk-*.json', 'setup KEY REV', f'snapshot 0 {model}',
      f'generate --model {model} --problems {run_dir}/benchmarks.jsonl --chunks 1,9 --out-dir {cache}/raw '
      f'--protocol {run_dir}/protocol.json --src {env["REPO"]}',
      f'grade --raw-dir {cache}/raw --graded-dir {cache}/graded --chunks 1,9 --out-prefix {env["OUT_PREFIX"]} --label it-32k-t1 '
      f'--protocol {run_dir}/protocol.json --src {env["REPO"]}']


def test_engine_sft_run_converts_once_and_frees_disk_from_an_it_snapshot(controller, host, tmp_path):
  gap, env, calls = host
  stale = Path(env['HOST_BASE']) / 'models' / 'gemma-4-E4B-it-old'
  stale.mkdir(parents=True)
  (stale / '.complete').write_text('{}')
  leftover = Path(env['HOST_BASE']) / 'eval' / 'sft-32k-t1' / 'run-old.data'   # an earlier attempt whose cleanup failed
  (leftover / 'model').mkdir(parents=True)
  other = Path(env['HOST_BASE']) / 'eval' / 'sft60k-ep1' / 'run-x.data' / 'model'   # another experiment's: not ours to remove
  other.mkdir(parents=True)
  compile_cache = Path(env['VLLM_CACHE_ROOT']) / 'torch_compile_cache' / 'aefbfaf086'   # vLLM's per-model-path entries
  compile_cache.mkdir(parents=True)
  (Path(env['VLLM_CACHE_ROOT']) / 'modelinfos').mkdir()
  env.update(RUN='sft-32k-t1', LABEL='sft-32k-t1', CKPT=CKPT, PROTOCOL_SHA=gc.PROTOCOLS['sft-32k-t1']['sha'], FREE_GB='30',
             PROTOCOL_KEY=gc.PROTOCOLS['sft-32k-t1']['sha'][:12],
             LIST_OUTPUT=f'{env["OUT_PREFIX"]}/chunk-01.json', LIST_ERROR='')
  proc = run_engine(gap, env, tmp_path / 'attempt')
  assert proc.returncode != 0 and 'EVAL_FAILED disk: 30 GB free < 40 GB' in proc.stdout   # df is fake: still 30 after freeing
  assert not stale.exists() and not (leftover / 'model').exists() and leftover.exists() and other.exists()
  assert not compile_cache.parent.exists() and (Path(env['VLLM_CACHE_ROOT']) / 'modelinfos').is_dir()
  assert 'EVAL_TODO generate=9' in proc.stdout
  env['FREE_GB'] = '80'
  proc = run_engine(gap, env, tmp_path / 'attempt')
  assert proc.returncode == 0, proc.stdout + proc.stderr
  lines = calls.read_text().splitlines()
  assert sum(line.startswith('convert ') for line in lines) == 1
  assert f'--checkpoint {CKPT} --base-model {env["HOST_BASE"]}/models/gemma-4-E4B-REV' in next(l for l in lines if l.startswith('convert'))
  assert f'gcloud storage cp -q {tmp_path}/attempt/model/conversion.json {env["OUT_PREFIX"]}/conversion-1.json' in lines
  assert any(line.startswith('generate ') and f'--model {tmp_path}/attempt/model ' in line for line in lines)
  proc = run_engine(gap, env, tmp_path / 'attempt')   # a second engine of the same attempt reuses the conversion
  assert proc.returncode == 0 and sum(line.startswith('convert ') for line in calls.read_text().splitlines()) == 1


@pytest.mark.parametrize('listing', ['denied', 'assigned_done'])
def test_engine_listing_is_fail_closed(controller, host, tmp_path, listing):
  gap, env, calls = host
  if listing == 'denied':
    env.update(LIST_ERROR='403 Permission denied', LIST_OUTPUT=f'{env["OUT_PREFIX"]}/chunk-01.json')
  else:
    env.update(LIST_ERROR='', LIST_OUTPUT='\n'.join(f'{env["OUT_PREFIX"]}/chunk-{c:02d}.json' for c in (1, 9)))
  proc = run_engine(gap, env, tmp_path / 'attempt')
  assert calls.read_text().splitlines() == [f'gcloud storage ls {env["OUT_PREFIX"]}/chunk-*.json']
  if listing == 'denied':
    assert proc.returncode == 3 and 'EVAL_FAILED listing:' in proc.stdout
  else:
    assert proc.returncode == 0 and proc.stdout.splitlines()[-2:] == ['EVAL_TODO generate=none', 'EVAL_HOST_DONE']


@pytest.mark.parametrize('name', ['protocol.json', 'benchmarks.jsonl', 'generate.py'])
def test_engine_rejects_changed_run_files_before_gcloud(controller, host, tmp_path, name):
  gap, env, calls = host
  with (gap / 'it-32k-t1' / name).open('ab') as f:
    f.write(b'\n')
  proc = run_engine(gap, env, tmp_path / 'attempt')
  assert proc.returncode == 3 and 'EVAL_FAILED data:' in proc.stdout and name in proc.stdout and not calls.exists()
  (tmp_path / 'attempt.cancelled').touch()
  assert run_engine(gap, env, tmp_path / 'attempt').returncode == 1   # a cancelled attempt never starts


def fake_hub(monkeypatch, serve, fail=None):
  """A huggingface_hub whose snapshot_download, like the real one, keeps a file it already has (it trusts its own download
  record); serve(call number) gives the bytes of each file it writes."""
  hub = types.ModuleType('huggingface_hub')
  calls = []

  def snapshot_download(repo, revision, local_dir, allow_patterns, token, max_workers):
    calls.append(dict(repo=repo, revision=revision, allow_patterns=allow_patterns, token=token))
    if fail:
      raise fail
    for name, data in serve(len(calls)).items():
      if not Path(local_dir, name).exists():
        Path(local_dir, name).write_bytes(data)

  hub.snapshot_download = snapshot_download
  monkeypatch.setitem(sys.modules, 'huggingface_hub', hub)
  return calls


FILES = {'config.json': b'{}', 'model.safetensors': b'weights'}


def snapshot_protocol(tmp_path):
  proto = tmp_path / 'protocol.json'
  proto.write_text(json.dumps(dict(it=dict(gc.IT, files={k: gc.sha256(v) for k, v in FILES.items()}, bytes=10))))
  return proto


@pytest.mark.parametrize('case', ['ok', 'repaired', 'changed', 'gated', 'disk'])
def test_it_snapshot_downloads_and_checks_every_file(monkeypatch, tmp_path, capsys, case):
  proto = snapshot_protocol(tmp_path)
  bad = dict(FILES, **{'model.safetensors': b'other'})
  serve = {'ok': lambda n: FILES, 'repaired': lambda n: bad if n == 1 else FILES, 'changed': lambda n: bad}.get(case, lambda n: FILES)
  calls = fake_hub(monkeypatch, serve, fail=OSError('401 gated repo') if case == 'gated' else None)
  if case == 'disk':
    monkeypatch.setattr(snap.shutil, 'disk_usage', lambda path: types.SimpleNamespace(free=1 << 20))
  local = tmp_path / 'models' / 'it'
  code = snap.main(['it_snapshot.py', str(proto), str(local)])
  out = capsys.readouterr().out
  call = dict(repo=gc.IT['repo'], revision=gc.IT['revision'], allow_patterns=gc.IT['allow_patterns'], token=False)
  if case in ('ok', 'repaired'):
    assert code == 0 and 'IT_SNAPSHOT_READY downloaded' in out and (local / 'model.safetensors').read_bytes() == b'weights'
    assert calls == [call] * (1 if case == 'ok' else 2) and ('IT_SNAPSHOT_REFETCH' in out) == (case == 'repaired')
  else:
    assert code == 3 and 'EVAL_FAILED it-snapshot:' in out and not (local / '.complete').exists()
    assert {'changed': 'model.safetensors has sha256', 'gated': '401 gated repo', 'disk': 'disk:'}[case] in out
    assert len(calls) == {'disk': 0, 'gated': 1, 'changed': 2}[case]


def test_it_snapshot_cache_and_repair(monkeypatch, tmp_path, capsys):
  proto = snapshot_protocol(tmp_path)
  calls = fake_hub(monkeypatch, lambda n: FILES)
  local = tmp_path / 'models' / 'it'
  assert snap.main(['it_snapshot.py', str(proto), str(local)]) == 0 and len(calls) == 1
  assert snap.main(['it_snapshot.py', str(proto), str(local)]) == 0 and len(calls) == 1   # cached
  (local / 'model.safetensors').write_bytes(b'w')   # changed size: checked, removed, fetched again
  assert snap.main(['it_snapshot.py', str(proto), str(local)]) == 0 and len(calls) == 3
  assert (local / 'model.safetensors').read_bytes() == b'weights'
  stamp = (local / 'config.json').stat()
  (local / 'config.json').write_bytes(b'[]')   # same size, new content and mtime: not taken from the cache
  os.utime(local / 'config.json', ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000))
  assert snap.main(['it_snapshot.py', str(proto), str(local)]) == 0 and (local / 'config.json').read_bytes() == b'{}'
  assert 'IT_SNAPSHOT_REFETCH' in capsys.readouterr().out


def test_unit_file_runs_the_controller():
  unit = (HERE / 'gemma4-e4b-aime-gap-check.service').read_text()
  assert f'ExecStart=/usr/bin/python3 -u {HERE / "gap_check.py"} run' in unit
  assert 'RestartPreventExitStatus=2' in unit and f'{gc.RUN_DIR}/supervisor.log' in unit


def test_strict_reference_scorer_and_timeouts():
  rec = record('aime26-01', 0, [(True, 10, 'stop', '277'), (False, 10, 'stop', None), (False, 10, 'stop', None),
                                (True, 10, 'stop', '277')])
  texts = ['<|channel>t \\boxed{1}<channel|>So \\boxed{277}.<turn|>',          # final answer: 277
           '<|channel>t \\boxed{277}<channel|>no box<turn|>',                    # the reference reads only the final answer
           '<|channel>still thinking \\boxed{277}',                              # never closed: the reference reads it all
           '<|channel>t<channel|>\\boxed{\\text{277}}<turn|>']
  for sample, text in zip(rec['samples'], texts):
    sample['full_text'] = text
  rec['samples'][2]['reason'] = 'timeout'
  rec['answer'] = '277'
  s = agg.summarize([rec], 1, 4, 32768, 0, 'it')
  assert s['strict']['correct'] == 3 and s['strict']['parse_failures'] == 1 and s['strict']['accuracy'] == 0.75
  assert s['extraction_failures'] == 1 and s['timeouts'] == 1   # the timed-out sample is not an extraction failure
  assert agg.extract_last_boxed_integer('\\boxed{1000}') is None and agg.extract_last_boxed_integer('$\\boxed{ 07 }$') == 7


@pytest.mark.skipif(not (gc.REFERENCE_MANIFEST.parent / 'aime_score.py').exists(), reason='reference scorer not on this machine')
def test_strict_scorer_is_the_reference_one():
  ref = importlib.util.spec_from_file_location('aime_score_ref', gc.REFERENCE_MANIFEST.parent / 'aime_score.py')
  module = importlib.util.module_from_spec(ref)
  ref.loader.exec_module(module)
  import random
  rng = random.Random(0)
  pieces = ['\\boxed{', '\\boxed {', '}', '{', '\\{', '\\}', '12', '277', '$', '\\text{', '\\mathbf{', ' ', 'x', '-3', '1000', '07']
  for _ in range(5000):
    text = ''.join(rng.choice(pieces) for _ in range(rng.randint(1, 12)))
    assert agg.extract_last_boxed_integer(text) == module.extract_last_boxed_integer(text), text


def test_a_written_result_of_this_attempt_is_committed_after_a_restart(controller, monkeypatch):
  """A restart between the result file and the state save, found after the 4 h attempt deadline: committed, not failed."""
  label = 'it-32k-t1'
  controller.state['evals'][label].update(status='PLACED', checkpoint=gc.IT_MODEL_ID, failures=sweep.MAX_EVAL_FAILURES - 1)
  p = dict(session='s', tpu_name='tpu', phase='EVAL', phase_at=0, eval=label, hosts=1, polled_at=0,
           attempt=dict(id='a', units=[['u']], started_at=0, log='/x/run-a'))   # past the 4 h deadline
  controller.state['placements']['s'] = p
  record = dict(good_summary(controller, label), run=label, protocol_sha256=gc.PROTOCOLS[label]['sha'], attempt='other')
  write(gc.RUN_DIR / 'results' / f'gap-{label}.json', record)
  failed = []
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'fail_eval', lambda placement, why: failed.append(why))
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: {})
  controller.drive(p)   # a result of another attempt: not this one's, so the deadline applies
  assert failed == ['eval attempt over 4 h'] and controller.state['evals'][label]['status'] == 'PLACED'
  write(gc.RUN_DIR / 'results' / f'gap-{label}.json', dict(record, attempt='a'))
  controller.drive(p)
  assert failed == ['eval attempt over 4 h'] and controller.state['evals'][label]['status'] == 'DONE'
  assert p['phase'] == 'READY' and p['attempt'] is None and controller.state['validation']['status'] == 'PASSED'
  assert json.loads(sweep.STATE_PATH.read_text())['evals'][label]['status'] == 'DONE'


def test_an_orphan_blocks_any_new_slice(controller, monkeypatch):
  controller.stranded = []
  assert controller.wants_slot()
  controller.state['orphans'] = [dict(session='old', eval='sft-32k-t1', node_id='n', since=gc.time.time())]
  assert controller.eval_todo() == ['it-32k-t1'] and not controller.wants_slot()
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: pytest.fail('asked Jobman for a claim'))
  with pytest.raises(RuntimeError, match='orphans'):
    controller.claim('slot', dict(zone='us-east5-a', tpu_name='tpu'), 'node', 'v5p-16', [])


@pytest.mark.parametrize('path', ['drive', 'poll'])
@pytest.mark.parametrize('outcome', ['complete', 'incomplete'])
def test_an_attempt_past_its_deadline_is_aggregated_before_it_fails(controller, monkeypatch, path, outcome):
  """Both eval_60k deadline paths (drive's enforce_deadline, check_eval after a poll) aggregate first; a full bucket commits."""
  assert ev_source().count(f"'{gc.DEADLINE_FAILURE}'") >= 2   # the reason this controller recognizes
  label = 'sft-32k-t1'
  controller.state['evals'][label].update(status='PLACED', checkpoint=CKPT, failures=sweep.MAX_EVAL_FAILURES - 1)
  p = dict(session='s', tpu_name='tpu', zone=base.ZONE, node_id='1', accelerator='v5p-16', phase='EVAL', phase_at=0, eval=label,
           hosts=1, polled_at=0, attempt=dict(id='a', units=[['u0', 'u1', 'u2', 'u3']], started_at=0, log='/x/run-a'))
  controller.state['placements']['s'] = p
  summary = good_summary(controller, label)
  timeouts, released = [], []
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='1', state='READY', health='HEALTHY'))

  def ssh(placement, command, host, timeout=None, **kwargs):
    if 'systemctl stop' in command:
      return subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr='')
    if 'aggregate.py' in command:
      timeouts.append(timeout)
      line = 'SUMMARY ' + json.dumps(summary) if outcome == 'complete' else 'INCOMPLETE {"missing_chunks": [3]}'
      return subprocess.CompletedProcess([], 0, stdout=line + '\n', stderr='')
    status = [dict(done=True, active=False, phase='grade', chunks=[])] * 4
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(status) + '\n', stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  monkeypatch.setattr(controller, 'release', lambda placement, why, **kw: released.append(why))
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  if path == 'drive':
    controller.drive(p)
  else:
    controller.check_eval(p)
  assert timeouts == [gc.AGGREGATE_TIMEOUT]
  if outcome == 'complete':
    assert controller.state['evals'][label]['status'] == 'DONE' and p['phase'] == 'READY' and not released
  else:
    assert released and 'INCOMPLETE' in released[0] and controller.state['evals'][label]['status'] != 'DONE'


def ev_source():
  return (HERE / 'eval_60k.py').read_text()


def test_launch_provenance_is_saved_before_dispatch(controller, monkeypatch):
  p = dict(hosts=1, session='placement', tpu_name='fake-tpu', phase='READY')
  controller.state['placements']['placement'] = p
  saved = []
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'systemd_run', lambda unit, command, env, log, work: unit)

  def ssh(placement, command, host, **kwargs):
    if command.startswith('set -e'):
      return subprocess.CompletedProcess([], 0, stdout='', stderr='')
    if 'systemctl stop' in command:
      return subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr='')   # stop_units confirms the stop
    saved.append(json.loads(sweep.STATE_PATH.read_text())['evals']['it-32k-t1'].get('host_files_staged'))
    raise subprocess.TimeoutExpired('ssh', 120)   # the launch SSH never answers (some engines may have started)

  monkeypatch.setattr(sweep, 'ssh', ssh)
  controller.start_eval(p, 'it-32k-t1')   # the real fail_eval: stops the units, clears the attempt
  want = {n: gc.sha256(gc.STAGED[n]) for n in gc.HOST_FILES}
  assert [item['host_files_sha256'] for item in saved[0]] == [want]
  assert p.get('attempt') is None and p['phase'] == 'READY'   # launch failed, units stopped, attempt cleared
  assert [i['host_files_sha256'] for i in controller.state['evals']['it-32k-t1']['host_files_staged']] == [want]   # kept


def test_it_snapshot_removes_abandoned_partial_downloads(monkeypatch, tmp_path):
  proto = snapshot_protocol(tmp_path)
  local = tmp_path / 'models' / 'it'
  partial = local / '.cache' / 'huggingface' / 'download' / 'abc.incomplete'
  partial.parent.mkdir(parents=True)
  partial.write_bytes(b'x' * 10)
  fake_hub(monkeypatch, lambda n: FILES)
  assert snap.main(['it_snapshot.py', str(proto), str(local)]) == 0 and not partial.exists()


def test_a_line_separator_in_a_completion_survives_grading_and_aggregation(tmp_path):
  line = json.dumps(dict(text='a\u2028b'))   # what generate_it.py writes (ASCII)
  assert line.splitlines() == [line] and json.loads(line)['text'] == 'a\u2028b'
  assert b'json.dumps(dict(idx=q' in gc.GENERATE_IT_PATH.read_bytes() and b'ensure_ascii=False' not in gc.GENERATE_IT_PATH.read_bytes()


def placement_in_eval(controller, label, failures, started_at=0):
  controller.state['evals'][label].update(status='PLACED', checkpoint=controller.eval_checkpoint(label)[0], failures=failures)
  p = dict(session='s', resource_id='slot', tpu_name='tpu', zone=base.ZONE, node_id='1', accelerator='v5p-16', hosts=1,
           phase='EVAL', phase_at=started_at, eval=label, polled_at=0, claim={'claim_token': 't'},
           attempt=dict(id='a', units=[['u0', 'u1', 'u2', 'u3']], started_at=started_at, log='/x/run-a'))
  controller.state['placements']['s'] = p
  return p


def test_a_last_failure_checks_the_bucket_first(controller, monkeypatch):
  """An engine that stopped without EVAL_HOST_DONE (say the reply of its last upload was lost) on the run's last attempt."""
  label = 'it-32k-t1'
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1, started_at=gc.time.time())
  aggregated = []

  def ssh(placement, command, host, timeout=None, **kwargs):
    if 'systemctl stop' in command:
      return subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr='')
    if 'aggregate.py' in command:
      aggregated.append(command)
      return subprocess.CompletedProcess([], 0, stdout='SUMMARY ' + json.dumps(good_summary(controller, label)) + '\n', stderr='')
    status = [dict(done=True, active=False, phase='grade', chunks=[])] * 3 + [dict(done=False, active=False, phase='grade',
                                                                                   chunks=[], tail='upload failed')]
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(status) + '\n', stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='1', state='READY', health='UNHEALTHY_MAINTENANCE'))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  controller.check_eval(p)   # the same node, under maintenance but reachable: identity, not health, decides
  assert len(aggregated) == 1 and controller.state['evals'][label]['status'] == 'DONE'
  assert controller.state['validation']['status'] == 'PASSED' and p['phase'] == 'READY'


def test_a_first_failure_is_charged_without_an_extra_aggregate(controller, monkeypatch):
  label = 'it-32k-t1'
  p = placement_in_eval(controller, label, 0, started_at=gc.time.time())
  charged = []
  monkeypatch.setattr(base.Supervisor, 'fail_eval', lambda self, placement, why: charged.append(why))
  monkeypatch.setattr(controller, 'finish_eval', lambda *args: pytest.fail('aggregated on a non-terminal engine failure'))
  controller.fail_eval(p, 'host 0 chip 3 stopped in generate: boom')
  assert charged == ['host 0 chip 3 stopped in generate: boom']


def test_deadline_on_a_replaced_slice_releases_without_ssh_or_charge(controller, monkeypatch):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1)
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='2', state='READY', health='HEALTHY'))   # another VM
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: dict(state='RUNNING'))
  controller.fail_eval(p, gc.DEADLINE_FAILURE)
  assert p['phase'] == 'RELEASING' and p['release_reason'] == 'slice gone or replaced'
  assert controller.state['evals'][label]['status'] == 'PENDING' and controller.state['evals'][label]['failures'] == 3


def test_a_written_result_is_committed_before_a_pause_releases_the_slice(controller, monkeypatch):
  label = 'it-32k-t1'
  p = placement_in_eval(controller, label, 0, started_at=gc.time.time())
  write(gc.RUN_DIR / 'results' / f'gap-{label}.json', dict(good_summary(controller, label), run=label, attempt='a',
                                                            protocol_sha256=gc.PROTOCOLS[label]['sha']))
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: {'active_claims': [dict(experiment_id=gc.EXP, run_id=None)],
                                                             'lifecycles': {gc.EXP: 'PAUSED'}}.get(op, dict(state='RUNNING')))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  released = []
  def release(placement, why, **kw):
    released.append((why, controller.state['evals'][label]['status']))
    placement['phase'] = 'RELEASING'

  monkeypatch.setattr(controller, 'release', release)
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: {})
  controller.tick()
  assert controller.state['evals'][label]['status'] == 'DONE' and released == [('lifecycle PAUSED', 'DONE')]


def run_fail_eval_with_remote(controller, monkeypatch, p, *, node_id='1', describe_error=False, stop_ok=True, summary=None):
  """fail_eval through the real eval_60k release/requeue paths; remote calls mocked. Returns the SSH commands, in order."""
  calls = []

  def describe(name, zone):
    if describe_error:
      raise RuntimeError('describe timed out')
    return dict(id=node_id, state='READY', health='HEALTHY')

  def ssh(placement, command, host, timeout=None, **kwargs):
    calls.append(command)
    if 'systemctl stop' in command:
      return subprocess.CompletedProcess([], 0 if stop_ok else 1, stdout='STOPPED\n' if stop_ok else '', stderr='')
    if 'aggregate.py' in command:
      line = 'SUMMARY ' + json.dumps(summary) if summary else 'INCOMPLETE {"missing_chunks": [3]}'
      return subprocess.CompletedProcess([], 0, stdout=line + '\n', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='', stderr='')   # rm -rf of attempt files

  monkeypatch.setattr(sweep, 'describe', describe)
  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: dict(state='RUNNING'))
  return calls


@pytest.mark.parametrize('failures', [0, sweep.MAX_EVAL_FAILURES - 1])
def test_deadline_stops_the_engines_then_aggregates_and_charges_once(controller, monkeypatch, failures):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, failures)   # started at 0: long past the deadline
  calls = run_fail_eval_with_remote(controller, monkeypatch, p)
  controller.fail_eval(p, gc.DEADLINE_FAILURE)
  kinds = ['stop' if 'systemctl stop' in c else 'aggregate' if 'aggregate.py' in c else 'clean' for c in calls]
  assert kinds.index('stop') < kinds.index('aggregate') and kinds.count('aggregate') == 1   # writers stopped before the check
  entry = controller.state['evals'][label]
  assert entry['failures'] == failures + 1 and len(entry['history']) == 1   # charged exactly once
  assert 'eval attempt over 4 h; then aggregate: INCOMPLETE' in entry['history'][0]['why']
  assert entry['status'] == ('FAILED' if failures + 1 >= sweep.MAX_EVAL_FAILURES else 'PENDING')
  assert p['phase'] == 'RELEASING'   # past the deadline: eval_60k releases the slice


def test_deadline_with_a_full_bucket_commits(controller, monkeypatch):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, 0)
  run_fail_eval_with_remote(controller, monkeypatch, p, summary=good_summary(controller, label))
  controller.fail_eval(p, gc.DEADLINE_FAILURE)
  assert controller.state['evals'][label]['status'] == 'DONE' and controller.state['evals'][label]['failures'] == 0
  assert p['phase'] == 'READY'


def test_an_interrupted_launch_on_the_last_attempt_checks_the_bucket(controller, monkeypatch):
  """Restart after dispatch, before EVAL was saved: the engines may have finished meanwhile."""
  label = 'it-32k-t1'
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1, started_at=gc.time.time())
  p['phase'] = 'READY'
  run_fail_eval_with_remote(controller, monkeypatch, p, summary=good_summary(controller, label))
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: {})
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  controller.drive(p)
  assert controller.state['evals'][label]['status'] == 'DONE' and p['phase'] == 'READY'


def test_unknown_node_identity_releases_without_ssh_or_charge(controller, monkeypatch):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1)
  calls = run_fail_eval_with_remote(controller, monkeypatch, p, describe_error=True)
  controller.fail_eval(p, gc.DEADLINE_FAILURE)
  assert calls == [] and p['phase'] == 'RELEASING'
  assert controller.state['evals'][label]['status'] == 'PENDING' and controller.state['evals'][label]['failures'] == 3
  assert controller.state['orphans'][0]['eval'] == label and not controller.wants_slot()


def test_engines_not_confirmed_stopped_are_not_aggregated(controller, monkeypatch):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, 0)
  calls = run_fail_eval_with_remote(controller, monkeypatch, p, stop_ok=False)
  controller.fail_eval(p, gc.DEADLINE_FAILURE)
  assert not any('aggregate.py' in c for c in calls) and p['phase'] == 'DRAINING'
  assert controller.state['evals'][label]['failures'] == 0 and controller.state['evals'][label]['status'] == 'PLACED'
  # eval_60k's drain later confirms the stop: the run is requeued without a charge, its chunks kept for the next attempt
  calls_ok = run_fail_eval_with_remote(controller, monkeypatch, p, stop_ok=True)
  monkeypatch.setattr(controller, 'slice_ok', lambda placement: True)
  monkeypatch.setattr(controller, 'observe', lambda *args, **kwargs: {})
  controller.drive(p)
  assert any('systemctl stop' in c for c in calls_ok) and p['phase'] == 'RELEASING'
  assert controller.state['evals'][label]['status'] == 'PENDING' and controller.state['evals'][label]['failures'] == 0


def test_an_interrupted_launch_on_a_replaced_node_is_not_charged(controller, monkeypatch):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, 0, started_at=gc.time.time())
  p['phase'] = 'READY'
  calls = run_fail_eval_with_remote(controller, monkeypatch, p, node_id='2')
  controller.drive(p)
  assert calls == [] and p['phase'] == 'RELEASING' and p['release_reason'] == 'slice gone or replaced'
  assert controller.state['evals'][label]['status'] == 'PENDING' and controller.state['evals'][label]['failures'] == 0


def test_a_result_written_from_ready_is_recovered_after_a_restart(controller, monkeypatch):
  """The last check of an interrupted launch wrote the result, then the controller died before saving DONE."""
  label = 'it-32k-t1'
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1, started_at=gc.time.time())
  p['phase'] = 'READY'
  write(gc.RUN_DIR / 'results' / f'gap-{label}.json', dict(good_summary(controller, label), run=label, attempt='a',
                                                            protocol_sha256=gc.PROTOCOLS[label]['sha']))
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: None)   # the TPU is gone by now
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  controller.drive(p)
  assert controller.state['evals'][label]['status'] == 'DONE' and controller.state['validation']['status'] == 'PASSED'


@pytest.mark.parametrize('error', ['raise', 'exit255', 'not_found'])
@pytest.mark.parametrize('identity, charged', [('other', 0), ('unknown', 0), ('same', 1)])
def test_a_slice_lost_while_aggregating_is_not_charged(controller, monkeypatch, identity, charged, error):
  label = 'it-32k-t1'
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1, started_at=gc.time.time())

  def ssh(placement, command, host, timeout=None, **kwargs):
    if 'aggregate.py' in command:
      if error == 'exit255':   # sweep.ssh(check=False) returns gcloud's exit status
        return subprocess.CompletedProcess([], 255, stdout='', stderr='Connection reset by peer')
      if error == 'not_found':   # gcloud's node lookup fails before SSH starts
        return subprocess.CompletedProcess([], 1, stdout='', stderr='ERROR: (gcloud.compute.tpus.tpu-vm.ssh) NOT_FOUND')
      raise RuntimeError('ssh tpu worker 0 rc=255: connection refused')
    if 'systemctl stop' in command:
      return subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='', stderr='')

  node = {'other': None, 'same': dict(id='1', state='READY', health='HEALTHY')}

  def describe(name, zone):
    if identity == 'unknown':
      raise RuntimeError('describe timed out')
    return node[identity]

  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'describe', describe)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: dict(state='RUNNING'))
  controller.finish_eval(p, label, 60)
  entry = controller.state['evals'][label]
  assert entry['failures'] == sweep.MAX_EVAL_FAILURES - 1 + charged
  assert entry['status'] == ('FAILED' if charged else 'PENDING')


def test_unknown_identity_after_a_confirmed_stop_leaves_no_orphan(controller, monkeypatch):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, 0)
  p['attempt']['units_stopped'] = True

  def describe(name, zone):
    raise RuntimeError('describe timed out')

  monkeypatch.setattr(sweep, 'ssh', lambda placement, command, host, **kw: subprocess.CompletedProcess([], 255, stdout='', stderr='x'))
  assert "print(f'FAILED " in (gc.FILES / 'aggregate.py').read_text()   # the verdict finish_eval knows
  monkeypatch.setattr(sweep, 'describe', describe)
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: dict(state='RUNNING'))
  controller.finish_eval(p, label, 60)
  assert not controller.state.get('orphans') and controller.state['evals'][label]['failures'] == 0


def test_a_confirmed_stop_is_not_sent_again(controller, monkeypatch):
  label = 'sft-32k-t1'
  p = placement_in_eval(controller, label, 0)
  stops = []

  def ssh(placement, command, host, timeout=None, **kwargs):
    if 'systemctl stop' in command:
      stops.append(command)
      if len(stops) > 1:
        raise subprocess.TimeoutExpired('ssh', 120)   # a second stop would fail: it must not be sent
      return subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr='')
    if 'aggregate.py' in command:
      return subprocess.CompletedProcess([], 0, stdout='INCOMPLETE {"missing_chunks": [3]}\n', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='', stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='1', state='READY', health='HEALTHY'))
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: dict(state='RUNNING'))
  controller.fail_eval(p, gc.DEADLINE_FAILURE)
  assert len(stops) == 1 and not controller.state.get('orphans') and controller.state['evals'][label]['failures'] == 1


def test_sft_summary_reports_the_format_valid_rate():
  rec = record('aime26-01', 0, [(True, 10, 'stop', '1'), (False, 10, 'stop', '2')])
  rec['samples'][0]['valid'] = True
  rec['samples'][1]['valid'] = False
  assert agg.summarize([rec], 1, 2, 32768, 0, 'sft')['format_valid'] == 0.5
  assert 'format_valid' not in agg.summarize([rec], 1, 2, 32768, 0, 'it')


def test_aggregate_failures_with_a_verdict_are_charged_without_a_node_check(controller, monkeypatch):
  label = 'it-32k-t1'
  p = placement_in_eval(controller, label, 0, started_at=gc.time.time())
  monkeypatch.setattr(sweep, 'ssh', lambda placement, command, host, **kw: subprocess.CompletedProcess(
      [], 1, stdout='FAILED ValueError: chunk-03.jsonl.gz is missing\n', stderr=''))
  monkeypatch.setattr(sweep, 'describe', lambda *a: pytest.fail('a verdict needs no node check'))
  failed = []
  monkeypatch.setattr(base.Supervisor, 'fail_eval', lambda self, placement, why: failed.append(why))
  controller.finish_eval(p, label, 60)
  assert failed == ['aggregate: FAILED ValueError: chunk-03.jsonl.gz is missing']


def test_a_summary_stands_when_the_ssh_exit_status_is_lost(controller, monkeypatch):
  label = 'it-32k-t1'
  controller.state['evals'][label].update(status='PLACED', checkpoint=gc.IT_MODEL_ID)
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1, started_at=gc.time.time())
  summary = good_summary(controller, label)
  monkeypatch.setattr(sweep, 'ssh', lambda placement, command, host, **kw: subprocess.CompletedProcess(
      [], 255, stdout='SUMMARY ' + json.dumps(summary) + '\n', stderr='Connection reset'))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  controller.finish_eval(p, label, 60)
  assert controller.state['evals'][label]['status'] == 'DONE'


def test_aggregate_failure_message_is_one_line(bucket):
  out, env, root = bucket
  write_chunks(root, 4, 6, 3)
  fake = Path(env['PATH'].split(':')[0]) / 'gcloud'
  fake.write_text(fake.read_text().replace("    if os.environ.get('FAIL_UPLOAD'):\n        sys.exit(1)",
                                           "    if os.environ.get('FAIL_UPLOAD'):\n        sys.stderr.write('ERROR: line one\\nline two\\n'); sys.exit(1)"))
  env['FAIL_UPLOAD'] = '1'
  proc = run_aggregate(out, env)
  lines = proc.stdout.strip().splitlines()
  assert proc.returncode == 1 and len(lines) == 1 and lines[0].startswith('FAILED ') and 'line two' in lines[0]


@pytest.mark.parametrize('case', ['timeout_with_summary', 'cut_summary_gone', 'cut_summary_same'])
def test_partial_aggregate_output(controller, monkeypatch, case):
  label = 'it-32k-t1'
  controller.state['evals'][label].update(status='PLACED', checkpoint=gc.IT_MODEL_ID)
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1, started_at=gc.time.time())
  full = 'SUMMARY ' + json.dumps(good_summary(controller, label))

  def ssh(placement, command, host, **kw):
    if 'aggregate.py' in command:
      if case == 'timeout_with_summary':   # the verdict arrived, then SSH hung
        raise subprocess.TimeoutExpired('ssh', 900, output=(full + '\n').encode())
      return subprocess.CompletedProcess([], 255, stdout=full[:200], stderr='Connection reset')
    if 'systemctl stop' in command:
      return subprocess.CompletedProcess([], 0, stdout='STOPPED\n', stderr='')
    return subprocess.CompletedProcess([], 0, stdout='', stderr='')

  monkeypatch.setattr(sweep, 'ssh', ssh)
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: None if case == 'cut_summary_gone' else dict(id='1', state='READY'))
  monkeypatch.setattr(sweep, 'per_host', lambda placement, fn: [fn(host) for host in range(placement['hosts'])])
  monkeypatch.setattr(sweep, 'jobman', lambda op, **kwargs: dict(state='RUNNING'))
  monkeypatch.setattr(controller, 'clean_attempt', lambda placement, complete=False: None)
  controller.finish_eval(p, label, 60)
  entry = controller.state['evals'][label]
  want = {'timeout_with_summary': ('DONE', 3), 'cut_summary_gone': ('PENDING', 3), 'cut_summary_same': ('FAILED', 4)}[case]
  assert (entry['status'], entry['failures']) == want


@pytest.mark.parametrize('path', ['deadline', 'cut_summary'])
def test_a_preempted_node_under_its_name_is_released_as_stopped(controller, monkeypatch, path):
  label = 'it-32k-t1'
  controller.state['evals'][label].update(status='PLACED', checkpoint=gc.IT_MODEL_ID)
  p = placement_in_eval(controller, label, sweep.MAX_EVAL_FAILURES - 1)
  calls = run_fail_eval_with_remote(controller, monkeypatch, p)
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='1', state='PREEMPTED', health='HEALTHY'))
  if path == 'deadline':
    controller.fail_eval(p, gc.DEADLINE_FAILURE)
  else:
    monkeypatch.setattr(sweep, 'ssh', lambda placement, command, host, **kw: calls.append(command) or subprocess.CompletedProcess(
        [], 255, stdout='SUMMARY {"label": "it-3', stderr='Connection reset'))
    controller.finish_eval(p, label, 60)
  entry = controller.state['evals'][label]
  assert p['phase'] == 'RELEASING' and (entry['status'], entry['failures']) == ('PENDING', 3)
  assert not controller.state.get('orphans') and not any('systemctl stop' in c for c in calls)


def orphan():
  return dict(session='old', eval='sft-32k-t1', tpu_name='tpu', zone=base.ZONE, node_id='1', since=gc.time.time(),
              attempt=dict(units=[['u']], log='/x/run-a'), hosts=1)


@pytest.mark.parametrize('state, stop, kept, stops', [
    ('PREEMPTED', False, False, 0), ('TERMINATED', False, False, 0), ('STOPPED', False, False, 0),
    ('DELETING', False, True, 1), ('STOPPING', False, True, 1),    # transitional: engines may still run
    ('READY', False, True, 1), ('READY', True, False, 1)])
def test_orphans_are_chased_with_one_describe(controller, monkeypatch, state, stop, kept, stops):
  controller.state['orphans'] = [orphan()]
  described, stopped = [], []
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: described.append(name) or dict(id='1', state=state))
  monkeypatch.setattr(controller, 'stop_units', lambda o: stopped.append(o) or stop)
  controller.chase_orphans()
  assert len(described) == 1 and len(stopped) == stops and bool(controller.state['orphans']) == kept
  assert controller.wants_slot() is False or not kept


def test_orphans_of_a_replaced_or_expired_node_are_dropped(controller, monkeypatch):
  controller.state['orphans'] = [orphan(), dict(orphan(), session='expired', since=0)]
  monkeypatch.setattr(sweep, 'describe', lambda name, zone: dict(id='2', state='READY'))
  monkeypatch.setattr(controller, 'stop_units', lambda o: pytest.fail('SSH to a replacement VM'))
  controller.chase_orphans()
  assert controller.state['orphans'] == []
