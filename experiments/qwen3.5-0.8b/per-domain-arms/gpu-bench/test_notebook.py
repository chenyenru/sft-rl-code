"""CPU test of stage0_bench_gpu.ipynb's own code (no GPU, no network, no vLLM), on math and science.

  cd experiments/qwen3.5-0.8b/per-domain-arms/gpu-bench && uv run --no-project \
    --with 'math-verify[antlr4_9_3]==0.9.0' --with sympy --with pyarrow --with jinja2 --with pillow \
    --with rapidfuzz --with fuzzysearch --with tqdm --with beautifulsoup4 --with playwright --with pyyaml \
    --with huggingface_hub python -B test_notebook.py

Runs the notebook's code cells in order in one namespace, skipping the install cells and the model download:
  - the packed code unpacks and matches ../stage0 byte for byte;
  - math items, built from MATH-500-shaped rows (the E4B copy of MATH-500 with unique_id = problem_id), equal
    ../runs/items/math.bench.jsonl in everything but the id;
  - science items from a synthetic 198-row GPQA CSV;
  - gen.make_engine with PROTO_GPU builds an LLM without the TPU patch (a stub vllm module), and with PROTO it needs
    tpu_inference;
  - generate() with a stub engine (known answers per prompt), then a rerun that generates nothing (resume);
  - report(): accuracy, cap rate and the gate bars (GPQA 35%, math 10%) as expected; show_failures runs.
Charts, OCR and PaperScorer need their Hugging Face data and are not covered.
"""
import csv
import hashlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_notebook  # noqa: E402

E4B_BENCH = HERE.parents[2] / 'gemma4-e4b' / 'openr1-sftrl' / 'eval' / 'benchmarks.jsonl'
LOCAL_ITEMS = HERE.parent / 'runs' / 'items'
CALLS = ('check_tools(DOMAINS)', 'build_items(DOMAINS)', 'generate()', 'summary, decisions = report()',
         'show_failures("math")')


def cells():
  out = []
  for kind, src in build_notebook.parse_cells((HERE / 'cells.py').read_text()):
    if kind == 'blob':
      src = build_notebook.blob_cell(build_notebook.code_files())
    if kind == 'markdown' or src.startswith('# setup') or any(l.startswith(('%', '!')) for l in src.splitlines()):
      continue
    out.append(src)
  return out


def fake_hub(tmp):
  """hf_hub_download for MATH-500 (rows from the E4B copy) and GPQA (a synthetic CSV)."""
  bench = [json.loads(l) for l in E4B_BENCH.read_text().splitlines()]
  math_rows = [dict(problem=r['problem'], answer=r['answer'], unique_id=r['problem_id'])
               for r in bench if r['source'] == 'math500']
  buf = io.StringIO()
  w = csv.DictWriter(buf, ['Record ID', 'Question', 'Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2',
                           'Incorrect Answer 3'])
  w.writeheader()
  for k in range(198):
    w.writerow({'Record ID': f'rec{k:03d}', 'Question': f'Question {k}?', 'Correct Answer': f'right {k}',
                'Incorrect Answer 1': f'wrong a{k}', 'Incorrect Answer 2': f'wrong b{k}',
                'Incorrect Answer 3': f'wrong c{k}'})
  files = {'test.jsonl': ''.join(json.dumps(r) + '\n' for r in math_rows), 'gpqa_diamond.csv': buf.getvalue()}

  def hf_hub_download(repo, file, revision=None, repo_type=None, token=None, local_dir=None):
    if file == 'gpqa_diamond.csv' and not token:
      raise PermissionError('gated')
    p = Path(local_dir) / file
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(files[file])
    return str(p)

  mod = types.ModuleType('huggingface_hub')
  mod.hf_hub_download = hf_hub_download
  mod.snapshot_download = lambda *a, **k: (_ for _ in ()).throw(AssertionError('no snapshot in this test'))
  return mod, hashlib.sha256(files['test.jsonl'].encode()).hexdigest()


class FakeLLM:
  instances = []

  def __init__(self, **kw):
    self.kw, self.calls, self.answers = kw, 0, {}
    FakeLLM.instances.append(self)

  def get_tokenizer(self):
    return types.SimpleNamespace(encode=lambda text, add_special_tokens=False: list(range(len(text) // 4)))

  def generate(self, reqs, params, use_tqdm=False):
    """Per item: samples 0 and 1 answer right, 2 wrong, 3 hits the cap. Thinking prompts end in '<think>\\n'."""
    self.calls += 1
    outs = []
    for req, p in zip(reqs, params):
      gold = self.answers[req['prompt']]
      think = '</think>\n\n' if req['prompt'].endswith('<think>\n') else ''
      texts = [(f'ok{think}\\boxed{{{gold}}}', 'stop'), (f'ok{think}\\boxed{{{gold}}}', 'stop'),
               (f'no{think}\\boxed{{zzz}}', 'stop'), ('a' * 50, 'length')]
      outs.append(types.SimpleNamespace(prompt_token_ids=[1] * 30, outputs=[
          types.SimpleNamespace(token_ids=[7, 8, 9], text=t, finish_reason=fr) for t, fr in texts[:p.n]]))
    return outs


def stub_vllm():
  mod = types.ModuleType('vllm')
  mod.LLM = FakeLLM
  mod.__version__ = '0.0-test'

  class SamplingParams:
    def __init__(self, **kw):
      self.__dict__.update(kw)
  mod.SamplingParams = SamplingParams
  return mod


def main():
  tmp = Path(tempfile.mkdtemp(prefix='nbtest-'))
  hub, math_sha = fake_hub(tmp)
  sys.modules['huggingface_hub'] = hub
  sys.modules['vllm'] = stub_vllm()
  # the notebook on disk is what cells.py + ../stage0 build now (the cells below come from the sources)
  nb = build_notebook.notebook(build_notebook.parse_cells((HERE / 'cells.py').read_text()), build_notebook.code_files())
  assert build_notebook.OUT.read_text() == nb, 'stage0_bench_gpu.ipynb is stale: run build_notebook.py'
  sys.modules['common'] = types.ModuleType('common')   # another package's `common` already loaded in the kernel
  ns = {'__name__': '__main__'}
  src = cells()
  # config
  exec(src[0], ns)
  ns.update(WORK=tmp, DOMAINS=['math', 'science'], LIMIT=None, HF_TOKEN='token')
  # packed code: unpacks byte-identical to ../stage0
  exec(src[1], ns)
  for name, data in build_notebook.code_files().items():
    assert (tmp / 'stage0' / name).read_bytes() == data, name
  assert Path(ns['common'].__file__).parent == tmp / 'stage0', ns['common'].__file__
  # folders + tools
  exec(src[2], ns)
  # src[3] is the model download: skipped (needs Hugging Face)
  assert 'fetch.model' in src[3]
  # items
  body = src[4].replace('build_items(DOMAINS)', '')
  exec(body, ns)
  ns['MATH500']['sha256'] = math_sha
  ns['build_items'](['math', 'science'])
  got = [json.loads(l) for l in (tmp / 'items' / 'math.bench.jsonl').read_text().splitlines()]
  if (LOCAL_ITEMS / 'math.bench.jsonl').exists():   # the controller's stage-0 build (git-ignored)
    want = [json.loads(l) for l in (LOCAL_ITEMS / 'math.bench.jsonl').read_text().splitlines()]
    strip = lambda it: {k: v for k, v in it.items() if k not in ('item_id', 'id')}  # noqa: E731
    assert [strip(x) for x in got] == [strip(x) for x in want], 'math items differ from the stage-0 build'
  else:
    print('no local stage-0 math items: comparison skipped')
  assert all(x['item_id'] == f"math/bench/{x['id']}" and x['id'].startswith('math500-') for x in got)
  sci = [json.loads(l) for l in (tmp / 'items' / 'science.bench.jsonl').read_text().splitlines()]
  assert len(sci) == 198 and {x['grade']['kind'] for x in sci} == {'letter'}
  ns['build_items'](['math'])   # second call: rebuilt, the same items
  assert [json.loads(l) for l in (tmp / 'items' / 'math.bench.jsonl').read_text().splitlines()] == got
  # engine: PROTO_GPU has no TPU patch; the cell builds no engine when ENGINE exists
  gen_mod, proto = ns['gen'], ns['PROTO']
  try:
    gen_mod.make_engine(tmp / 'model', 1, proto)
    raise AssertionError('the TPU patch should need tpu_inference')
  except ModuleNotFoundError as e:
    assert 'tpu_inference' in str(e), e
  exec(src[5], ns)   # helpers
  exec(src[6], ns)   # engine
  assert ns['PROTO_GPU']['engine']['presence_patch'] is False and proto['engine']['presence_patch'] is True
  engine = ns['ENGINE']
  assert isinstance(engine, FakeLLM) and engine.kw['limit_mm_per_prompt'] == {'image': 64, 'video': 0}
  # generation
  exec(src[7].replace('generate()', ''), ns)
  for d in ('math', 'science'):
    for it in ns['load_items'](d):
      for th in (True, False):
        gold = it['grade']['answer']
        engine.answers[ns['prompts'].render(it, th)] = gold
  ns['generate'](['math', 'science'])
  calls = engine.calls
  ns['generate'](['math', 'science'])
  assert engine.calls == calls, 'the rerun generated again instead of resuming'
  # report
  exec(src[8].replace('summary, decisions = report()', ''), ns)
  summary, decisions = ns['report'](['math', 'science'])
  for d in ('math', 'science'):
    for m in ('thinking', 'nonthinking'):
      s = summary[f'{d}|bench|{m}']
      lo = 0.5 if d == 'science' else 0.48   # a few MATH-500 golds may not verify against themselves
      assert lo - 1e-9 <= s['accuracy'] <= 0.5 + 1e-9 and abs(s['cap_rate'] - 0.25) < 1e-9, (d, m, s)
      if d == 'science':   # 'zzz' is no option letter, so the wrong sample is not extracted: 2 of 3 finished
        assert abs(s['extractable_rate'] - 2 / 3) < 1e-9, (d, m, s)
      else:
        assert s['extractable_rate'] >= 0.95, (d, m, s)
  assert abs(decisions['science']['detail']['thinking']['bar'] - 0.35) < 1e-9, decisions['science']
  assert abs(decisions['math']['detail']['thinking']['bar'] - 0.1) < 1e-9, decisions['math']
  assert not decisions['math']['passed'], 'a 25% cap rate must fail the gate'
  assert (tmp / 'results' / 'summary.md').exists()
  # completeness is by sample keys: sample 3 of one item replaced by a sample 4, plus a science line in the math file
  f = tmp / 'gens' / 'math' / 'gen-thinking-0of1.jsonl'
  lines = [json.loads(l) for l in f.read_text().splitlines()]
  first = lines[0]['item_id']
  lines = [dict(r, sample=4) if (r['item_id'], r['sample']) == (first, 3) else r for r in lines]
  sci_line = json.loads((tmp / 'gens' / 'science' / 'gen-thinking-0of1.jsonl').read_text().splitlines()[0])
  f.write_text(''.join(json.dumps(r) + '\n' for r in lines + [sci_line]) + '{"torn')
  summary, decisions = ns['report'](['math', 'science'])
  assert 'math|bench|thinking' not in summary and 'math' not in decisions, 'an incomplete group was summarized'
  assert summary['science|bench|thinking']['samples'] == 198 * 4
  ns['generate'](['math'])     # resume regenerates the item whose samples were broken
  summary, _ = ns['report'](['math', 'science'])
  assert summary['math|bench|thinking']['samples'] == 500 * 4
  # a vLLM upgrade in the same WORK is refused (the signatures do not include the vLLM version)
  sys.modules['vllm'].__version__ = '0.1-test'
  for run in (lambda: exec(src[6], ns), lambda: ns['generate'](['math'])):   # the engine cell, and generate() alone
    try:
      run()
      raise AssertionError('another vLLM version was accepted with the old engine')
    except RuntimeError as e:
      assert 'restart the kernel' in str(e), e
  del ns['ENGINE']
  try:
    exec(src[6], ns)
    raise AssertionError('the engine cell accepted samples from another vLLM version')
  except RuntimeError as e:
    assert 'holds samples from' in str(e), e
  sys.modules['vllm'].__version__ = '0.0-test'
  # after a kernel restart: config, code, folders, helpers and the report cell, without the engine
  ns2 = {'__name__': '__main__'}
  exec(src[0], ns2)
  ns2.update(WORK=tmp, DOMAINS=['math', 'science'], LIMIT=None, HF_TOKEN='token')
  for k in (1, 2, 5):
    exec(src[k], ns2)
  exec(src[8].replace('summary, decisions = report()', ''), ns2)
  summary2, _ = ns2['report'](['math', 'science'])
  assert summary2 == summary, 'the report after a restart differs'
  # a second WORK in the same kernel, then back: the first WORK's code is loaded again
  other = Path(tempfile.mkdtemp(prefix='nbtest-other-'))
  for w in (other, tmp):
    ns2['WORK'] = w
    exec(src[1], ns2)
    assert Path(ns2['common'].__file__).resolve().parent == (w / 'stage0').resolve()
  # LIMIT: a smaller report counts only the first items, still complete
  ns['LIMIT'] = 5
  summary, _ = ns['report'](['math'])
  assert summary['math|bench|thinking']['items'] == 5
  ns['LIMIT'] = None
  exec(src[9].replace('show_failures("math")', ''), ns)
  ns['show_failures']('math')
  print('OK: notebook cells run on math and science with a stub engine')


if __name__ == '__main__':
  main()
