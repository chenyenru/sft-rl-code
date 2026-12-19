"""Tests of the visual suite (suite.py) and its host kind module (host/visual_kind.py) for the base-eval launcher: the job
graph and the smoke gate, the result checks, the final step, the staged file set, the stale-protocol stop, and the kind
module's jobs end to end on stand-in engines (vrun.py and vscore.py run for real, with test_visual's fake vLLM) against a
stand-in bucket. No TPU, no network, no bucket, nothing claimed.

    uv run --offline --no-project --with 'math-verify[antlr4_9_3]==0.9.0' --with pyarrow --with jinja2 --with pillow \\
      --with pyyaml python -B -m unittest -v test_suite        (from this folder)
"""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE_EVAL = HERE.parent
for p in (str(HERE), str(HERE / 'host'), str(BASE_EVAL / 'launcher')):
  if p not in sys.path:
    sys.path.insert(0, p)


def load(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


suite = load('visual_suite_t', HERE / 'suite.py')
suite.RUNS = Path(tempfile.mkdtemp(prefix='visual-runs-'))   # the shared ledger reads other sites' states here, never the real run dirs
kind = load('visual_kind_t', HERE / 'host' / 'visual_kind.py')
import vcommon  # noqa: E402  pylint: disable=wrong-import-position


def good_engine(job, op, **kw):
  """A result the kind module would return for a healthy engine job."""
  area = 'smoke' if op.startswith('smoke') else job['area']
  k = 'smoke' if area == 'smoke' else 'gen'
  names = {'smoke_chart': suite.GEN_FILES['chart'] + ['chartqa.summary.json', 'chartqa.scored.jsonl', 'summary.txt'],
           'smoke_vrun': suite.GEN_FILES['vrun'] + ['summary.json', 'scores.jsonl'],
           'chart_gen': suite.GEN_FILES['chart'], 'vrun_gen': suite.GEN_FILES['vrun']}[op]
  if suite.SITE == 'use5-v5p16':
    lay = dict(launcher='tp4xhosts', visual='tp4xhosts', launcher_group=0, chips='0,1,2,3', chip_group=0, host=0, site=suite.SITE)
  elif suite.SITE == suite.DEFAULT_SITE:
    lay = dict(launcher='tp4x2', visual='tp4x2', launcher_group=0, chips='0,1,2,3', chip_group=0)
  else:   # the us-east5-b v6e-8 site: one TP8 engine (chip group all); its layout names its site, as group_config's does
    lay = dict(launcher='tp8x1', visual='tp8x1', launcher_group=0, chips='0,1,2,3,4,5,6,7', chip_group='all', site=suite.SITE)
  r = dict(op=op, protocol_sha256=suite.PROTOCOL_SHA, loaded_class=suite.NATIVE, multimodal=True, soft_tokens=[280],
           image_evidence=[dict(consumed=True, other=0.5, control=0.0)] * 3, model_pin_sha256=suite.PROTOCOL['files']['snapshot.json']['sha256'],
           engine=dict(tensor_parallel_size=8 if lay['chip_group'] == 'all' else 4, max_num_seqs=16), files={n: 'a' * 64 for n in names},
           prefix=f'{suite.OUT_PREFIX}/{area}/{k}/{job["job_id"]}-{job["lease"]}', completion_tokens=100, truncated=1, capped=0,
           layout=lay, engine_ready_at=100.0, engine_finished_at=200.0)
  r.update(kw)
  return r


def vline(bench, n):
  return dict(bench=bench, metric='accuracy', correct=f'{n // 2}/{n}', n=n, acc='50.00', se='1.00', trunc=f'0/{n}', tokens_mean='900',
              no_box=f'0/{n}', valid=f'{n}/{n}', guessed='0', capped='0')


def result_for(job):
  """A passing result for any job (the smoke gate and the checks are what is tested)."""
  op = job['op']
  if op == 'smoke_chart':
    return good_engine(job, op, items=job['n'], per_benchmark={'chartqa': job['n']}, vscore=[vline('chartqa', job['n'])])
  if op == 'smoke_vrun':
    want = {b: min(job['limit'], suite.ITEMS[b]) for b in job['benchmarks']}
    return good_engine(job, op, per_benchmark=want, max_n_images=3 if job['multi_image'] else 1,
                       vscore=[vline(b, n) for b, n in want.items()])
  if op == 'chart_gen':
    return good_engine(job, op, per_benchmark={'chartqa': job['chartqa'], 'chart_dev': job['dev']})
  if op == 'vrun_gen':
    return good_engine(job, op, per_benchmark=job['expected'])
  names = (['chartqa.summary.json', 'dev.summary.json', 'chartqa.scored.jsonl', 'dev.scored.jsonl', 'summary.txt', 'chart-eval.json']
           if op == 'chart_score' else ['summary.json', 'scores.jsonl'])
  r = dict(op=op, protocol_sha256=suite.PROTOCOL_SHA, inputs=[dict(job_id=i['job_id'], files=i['files']) for i in job['inputs']],
           vscore=[vline(b, suite.ITEMS[b]) for b in job['benchmarks']], files={n: 'b' * 64 for n in names},
           prefix=f'{suite.OUT_PREFIX}/{job["area"]}/score/{job["job_id"]}-{job["lease"]}',
           summary_files=[n for n in names if not n.endswith('.jsonl')])
  if op == 'chart_score':
    r.update(chart_line=f'CHART dev=500/1000 dev_acc=50.0 chartqa=1200/2500 chartqa_acc=48.0 engines=16 visual_protocol={suite.PROTOCOL_SHA[:12]}',
             visual_protocol_sha256=suite.PROTOCOL_SHA)
  return r


def drive(done, jobs=None):
  """Collects every ready job (as the launcher would) until nothing is ready; returns the dispatch order."""
  order = []
  with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
    while True:
      ready = [j for j in suite.ready_jobs(done) if j['job_id'] not in done]
      if jobs is not None:
        ready = [j for j in ready if j['job_id'] in jobs]
      if not ready:
        return order
      j = dict(ready[0], lease='L' + ready[0]['job_id'][-4:])
      r = result_for(j)
      g = len(order) % 2
      if 'layout' in r and suite.MANIFEST['capacity'].get('hosts', 1) > 1:   # a multi-host site: one engine per host, chips 0-3 of each
        r['layout'] = dict(r['layout'], host=g, launcher_group=g)
      elif 'layout' in r and 'layouts' in suite.MANIFEST:   # one TP8 engine per v6e-8 (use5b-v6e8)
        pass
      elif 'layout' in r:
        r['layout'] = dict(r['layout'], chip_group=g, launcher_group=g, chips=('0,1,2,3', '4,5,6,7')[g])
      done[j['job_id']] = dict(suite.check(j, r), session='s1', group=g)
      order.append(j['job_id'])


class JobGraph(unittest.TestCase):
  def test_ids_order_and_gate(self):
    ids = suite.all_job_ids()
    self.assertEqual(len(ids), len(set(ids)))
    self.assertEqual(len(ids), 4 + sum(suite.PARTS.values()) + 4)
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
      self.assertEqual([j['job_id'] for j in suite.ready_jobs({})], list(suite.SMOKE_IDS))   # only the smoke jobs at the start
    done = {}
    order = drive(done, jobs={'smoke-chart'})
    self.assertEqual(order, ['smoke-chart'])
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
      self.assertFalse(any(j['job_id'].startswith(('gen-', 'score-')) for j in suite.ready_jobs(done)))   # gate: smoke-single too
    drive(done, jobs={'smoke-single'})
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
      ready = [j['job_id'] for j in suite.ready_jobs(done)]
    self.assertFalse(any(i.startswith(('gen-blink', 'gen-erqa')) for i in ready))          # multi-image: all four smoke jobs
    # europe takes new areas strictly in its order (erqa, blink, chart, single): ERQA's closed gate holds back chart and single
    self.assertFalse(any(i.startswith('gen-') for i in ready))
    drive(done, jobs={'smoke-blink', 'smoke-erqa'})
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
      ready = [j['job_id'] for j in suite.ready_jobs(done)]
    self.assertEqual(list(dict.fromkeys(i.split('-')[1] for i in ready)), ['erqa', 'blink', 'chart', 'single'])
    order = drive(done)
    self.assertTrue(suite.complete(done))
    self.assertEqual(order.index('score-chart'), order.index(suite.gen_id('chart', suite.PARTS['chart'] - 1)) + 1)  # a score job jumps ahead
    self.assertLess(order.index('score-chart'), order.index('gen-single-p01of64'))
    # what each chart part asks adds up to the whole test set and dev set, and the vrun parts to every item
    self.assertEqual(sum(suite.gen_job('chart', k)['chartqa'] for k in range(suite.PARTS['chart'])), suite.ITEMS['chartqa'])
    self.assertEqual(sum(suite.gen_job('chart', k)['dev'] for k in range(suite.PARTS['chart'])), suite.ITEMS['chart_dev'])
    for a in ('single', 'blink', 'erqa'):
      for b in suite.AREA_BENCHMARKS[a]:
        self.assertEqual(sum(suite.gen_job(a, k)['expected'][b] for k in range(suite.PARTS[a])), suite.ITEMS[b])

  def test_score_job_reads_the_collected_parts(self):
    done = {}
    drive(done, jobs=set(suite.SMOKE_IDS) | {suite.gen_id('chart', k) for k in range(suite.PARTS['chart'])})
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
      sj = next(j for j in suite.ready_jobs(done) if j['job_id'] == 'score-chart')
    self.assertEqual([i['prefix'] for i in sj['inputs']], [done[suite.gen_id('chart', k)]['prefix'] for k in range(suite.PARTS['chart'])])
    r = result_for(dict(sj, lease='x'))
    r['inputs'][0] = dict(r['inputs'][0], files={'generations.jsonl': 'f' * 64})
    with self.assertRaisesRegex(ValueError, 'other inputs'):
      suite.check(dict(sj, lease='x'), r)

  def test_stale_protocol_stops_new_work(self):
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (False, ['stale'])):
      self.assertEqual(suite.ready_jobs({}), [])
      self.assertEqual(suite.stop_reason(), 'stale')
    self.assertEqual(suite.stop_reason(), '')
    self.assertEqual(suite.current_problems(), [], 'the current protocol should pass in this checkout')


class Checks(unittest.TestCase):
  def job(self, jid):
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
      done = {}
      if not jid.startswith('smoke'):
        drive(done, jobs=set(suite.SMOKE_IDS))
      j = next(j for j in suite.ready_jobs(done) if j['job_id'] == jid)
    return dict(j, lease='abc')

  def bad(self, job, regex, **change):
    r = result_for(job)
    r.update(change)
    with self.assertRaisesRegex(ValueError, regex):
      suite.check(job, r)

  def test_smoke_gate_checks(self):
    for jid in suite.SMOKE_IDS:
      j = self.job(jid)
      self.assertEqual(suite.check(j, result_for(j))['loaded_class'], suite.NATIVE)
      self.bad(j, 'engine loaded', loaded_class='vllm.model_executor.models.gemma4.Gemma4ForConditionalGeneration')
      self.bad(j, 'soft tokens', soft_tokens=[256])
      self.bad(j, 'image evidence', image_evidence=[dict(consumed=False)])
      self.bad(j, 'image evidence', image_evidence=[])
      self.bad(j, 'protocol', protocol_sha256='0' * 64)
      self.bad(j, 'pinned base snapshot', model_pin_sha256='0' * 64)
      self.bad(j, 'prefix', prefix=f'{suite.OUT_PREFIX}/smoke/smoke/{jid}-other')
    j = self.job('smoke-erqa')
    self.bad(j, 'no multi-image item', max_n_images=1)
    j = self.job('smoke-single')
    self.bad(j, 'items', per_benchmark={b: 7 for b in suite.SINGLE})
    self.bad(j, 'VSCORE lines', vscore=[vline('evochart', 8)])
    lines = [vline(b, 8) for b in suite.SINGLE]
    self.bad(j, 'VSCORE lines', vscore=lines + [vline('evochart', 8)])                  # a benchmark twice
    self.bad(j, 'without', vscore=[{k: v for k, v in x.items() if k != 'se'} for x in lines])
    self.bad(j, 'unreadable', vscore=[dict(x, acc='n/a') for x in lines])
    self.bad(j, 'unreadable', vscore=[dict(x, acc='nan') for x in lines])
    self.bad(j, 'unreadable', vscore=[dict(x, se='inf') for x in lines])
    self.bad(j, 'unreadable', vscore=[dict(x, trunc='0/9') for x in lines])                # a denominator other than n
    self.bad(j, 'unreadable', vscore=[dict(x, guessed='some') for x in lines])
    self.bad(j, 'unreadable', vscore=[dict(x, capped=1.5) for x in lines])

  def test_gen_checks(self):
    j = self.job('gen-chart-p03of16')
    self.assertEqual(j['chartqa'], len(range(3, 2500, 16)))
    suite.check(j, result_for(j))
    self.bad(j, 'items', per_benchmark={'chartqa': j['chartqa'] - 1, 'chart_dev': j['dev']})
    self.bad(j, 'engine', engine=dict(tensor_parallel_size=8, max_num_seqs=16))
    eight = dict(result_for(j)['layout'], chip_group='all', chips='0,1,2,3,4,5,6,7')   # europe runs no TP8 engine
    self.bad(j, 'layout', layout=eight, engine=dict(tensor_parallel_size=8, max_num_seqs=16))
    self.bad(j, 'layout', layout=dict(eight, chips='0,1,2,3'), engine=dict(tensor_parallel_size=4, max_num_seqs=16))
    self.bad(j, 'layout', layout=dict(result_for(j)['layout'], chips='4,5,6,7'))     # group 0 on group 1's chips
    self.bad(j, 'layout', layout=dict(result_for(j)['layout'], launcher_group=1))     # tp4x2 group 1 is chip group 1
    self.bad(j, 'layout', layout=dict(result_for(j)['layout'], launcher='tp8x1'))     # tp8x1 in europe is visual tp4x1
    self.bad(j, 'layout', layout=dict(result_for(j)['layout'], launcher_group=0.5))   # not a group number
    self.bad(j, 'layout', layout=dict(result_for(j)['layout'], launcher_group=False))
    self.bad(j, 'layout', session_group=1)                                            # the worker ran as another group
    self.bad(j, 'files', files={'generations.jsonl': 'a' * 64})
    j = self.job('gen-single-p05of64')
    suite.check(j, result_for(j))
    self.bad(j, 'items', per_benchmark=dict(j['expected'], evochart=0))

  def test_group_config_layouts(self):
    import supervisor as S  # pylint: disable=import-outside-toplevel,import-error
    two = dict(S.LAYOUTS['tp4x2'], name='tp4x2')
    one = dict(S.LAYOUTS['tp8x1'], name='tp8x1')
    c = suite.group_config({'layout': two}, 1, 16)
    self.assertEqual((c['chip_group'], c['xla_dir'], c['tensor_parallel_size'], c['layout']['visual'], c['layout']['chips']),
                     (1, f'{suite.HOST_BASE}/xla/g1', 4, 'tp4x2', '4,5,6,7'))
    c = suite.group_config({'layout': one}, 0, 16)   # the fallback: one TP4 engine on chips 0-3, chips 4-7 idle
    self.assertEqual((c['chip_group'], c['tensor_parallel_size'], c['layout']['visual'], c['layout']['chips']), (0, 4, 'tp4x1', '0,1,2,3'))
    with self.assertRaises(ValueError):
      suite.group_config({'layout': two}, 0, 32)
    with self.assertRaises(ValueError):
      suite.group_config({'layout': dict(tp=2, groups=[[0, 1]] * 4, name='tp2x4')}, 0, 16)


class Final(unittest.TestCase):
  def test_finalize_roundtrip(self):
    done = {}
    drive(done)
    stdin = json.loads(suite.finalize_input(done))
    self.assertEqual(sorted(stdin['scores']), sorted(suite.score_id(a) for a in suite.AREAS))
    line = 'FINAL ' + json.dumps(dict(final_prefix=f'{suite.OUT_PREFIX}/final', scores={k: v['files'] for k, v in stdin['scores'].items()}))
    r = suite.finalize(line, done)
    self.assertEqual(sorted(r['benchmarks']), sorted(b for a in suite.AREAS for b in suite.AREA_BENCHMARKS[a]))
    self.assertIn('visual_protocol=', r['chart_line'])
    self.assertEqual(r['layouts'], {'s1': 'tp4x2'})                       # both chip groups of slice s1 collected results
    self.assertGreater(r['two_engine_split']['overlapping_pairs'], 0)
    one = {i: dict(d, layout=dict(d['layout'], chip_group=0)) if isinstance(d.get('layout'), dict) else d for i, d in done.items()}
    self.assertEqual(suite.observed_layouts(one), {'s1': 'tp4x1'})        # one chip group only: one engine ran
    s = suite.summary_line(r)
    self.assertTrue(s.startswith(f'{suite.LABEL} visual protocol {suite.PROTOCOL_SHA[:12]}: '))
    bad = json.loads(line[6:])
    bad['scores']['score-chart'] = {'summary.txt': 'c' * 64}
    with self.assertRaisesRegex(ValueError, 'not the collected score attempts'):
      suite.finalize('FINAL ' + json.dumps(bad), done)
    with self.assertRaises(ValueError):
      suite.finalize('FINAL_FAILED boom', done)


class Staging(unittest.TestCase):
  def test_host_files_are_the_protocol_root(self):
    import supervisor as S  # pylint: disable=import-outside-toplevel,import-error
    files = {**{rel: (BASE_EVAL / rel).read_bytes() for rel in S.HOST_FILES}, **suite.host_files()}
    b = S.build_bundle(files)
    with tempfile.TemporaryDirectory() as d:
      with tarfile.open(fileobj=io.BytesIO(b['tar'])) as tar:
        tar.extractall(d)
      proto, psha = vcommon.load_protocol(Path(d) / 'protocol' / 'visual_protocol.json')
      self.assertEqual(psha, suite.PROTOCOL_SHA)
      self.assertEqual(vcommon.verify_staged(proto, d), [])
      for n, f in proto['runtime_files'].items():
        self.assertEqual(vcommon.file_sha256(Path(d) / n), f['sha256'])
      for rel in suite.HOST_FILES + ('launcher/host/worker.py', 'launcher/host/tracked.py'):
        self.assertTrue((Path(d) / rel).is_file(), rel)
      self.assertTrue(os.access(Path(d) / 'visual' / 'host' / 'setup.sh', os.R_OK))
    # the frozen copy, not the working tree, is staged: a working-tree edit would not change the bundle
    self.assertEqual(suite.frozen_problems(), [])

  def test_layouts_agree(self):
    spec, w = suite.setup_spec(), suite.worker_spec()
    self.assertTrue(w['python'].endswith(f'runtime-{spec["key"]}/rt/venv/bin/python'))   # OLMICRO_BASE=<HOST_BASE>/runtime-<key>
    text = (HERE / 'host' / 'setup.sh').read_text()
    self.assertIn('rt=$base/runtime-$key', text)
    self.assertIn('py=$rt/rt/venv/bin/python', text)
    self.assertIn('pipeline.sh" setup-base setup-vllm', text)
    self.assertEqual(suite.MANIFEST['model']['dir'], '/home/rebecca/g426b-base-eval/models/gemma-4-26B-A4B-24548b62aa02')
    math_manifest = json.loads((BASE_EVAL / 'math' / 'manifest.json').read_text())
    self.assertEqual(f'{math_manifest["host_base"]}/models/{math_manifest["model"]["local_name"]}', suite.MANIFEST['model']['dir'])
    self.assertEqual(math_manifest['model']['revision'], suite.MANIFEST['model']['revision'])
    self.assertNotEqual(suite.HOST_BASE, math_manifest['host_base'])
    # the chip groups the launcher gives the workers are the protocol's
    import supervisor as S  # pylint: disable=import-outside-toplevel,import-error
    for g, chips in enumerate(S.LAYOUTS['tp4x2']['groups']):
      want = vcommon.chip_env(suite.PROTOCOL, g)
      self.assertEqual({k: v for k, v in S.chip_env(chips, g).items()}, {k: want[k] for k in S.chip_env(chips, g)})


# ------------------------------------------------------------------------------------------------- the kind module's jobs
class KindHelpers(unittest.TestCase):
  def test_a_failed_engine_keeps_its_whole_log(self):
    with tempfile.TemporaryDirectory() as d:
      self.addCleanup(kind.CFG.clear)
      kind.CFG.clear()
      kind.CFG.update(engines_dir=str(Path(d) / 'engines' / 'gall'), chip_group='all')
      watched = Path(d) / 'engine.log'
      watched.write_text('Traceback\nRESOURCE_EXHAUSTED: E0101: RuntimeProgramAllocationFailure: used 30G of 31G hbm\n')
      with self.assertRaisesRegex(kind.JobError, 'RESOURCE_EXHAUSTED'):
        kind.engine_failed('vchart engine', 1, 'CHART_FAIL engine rc=1', [watched])
      kept = sorted((Path(d) / 'engines' / 'failed-logs').glob('*.log'))
      self.assertEqual(len(kept), 1)
      self.assertIn('-gall-vchart-engine.log', kept[0].name)
      self.assertIn('used 30G of 31G hbm', kept[0].read_text())
      for i in range(kind.FAILED_LOGS_KEEP + 3):   # only the newest stay
        (kept[0].parent / f'2026010{i // 10}T00000{i % 10}000000Z-00000000-g0-x.log').write_text('old')
      kind.keep_failed_logs('vrun', ['new', 'new'])                   # a text given twice is written once
      kind.keep_failed_logs('vrun', ['new'])                          # same second, same group and op: its own file
      left = sorted(kept[0].parent.glob('*.log'))
      self.assertEqual(len(left), kind.FAILED_LOGS_KEEP)
      self.assertIn(kept[0], left)                                    # today's logs outlast the 2026-01 ones
      self.assertEqual(sum('new' in x.read_text() for x in left), 2)
      self.assertEqual(left[-1].read_text().count('new'), 1)
      big = 'H' * kind.FAILED_LOG_HEAD + 'M' * 100000 + 'T' * (kind.FAILED_LOG_TAIL - 3) + 'END'
      kind.keep_failed_logs('vchart engine', [big])
      last = sorted(kept[0].parent.glob('*.log'))[-1].read_text()
      self.assertEqual((last.count('H'), last.count('M'), last.count('T')), (kind.FAILED_LOG_HEAD, 0, kind.FAILED_LOG_TAIL - 3))
      self.assertIn('[100000 characters left out]', last)
      self.assertTrue(last.rstrip().endswith('END'))
      kind.CFG.clear()
      kind.keep_failed_logs('vrun', ['no engines_dir'])   # never raises

  def test_parse_vscore_and_engine_ready(self):
    v = kind.parse_vscore('x\nVSCORE bench=evochart metric=accuracy correct=3/5 acc=60.00 se=21.91 trunc=1/5 tokens_mean=10 no_box=1/5 '
                          'valid=4/5 guessed=0 capped=0\nVSCORE bench=blink metric=macro_accuracy correct=1/2 acc=50.00 se=1 trunc=0/2 '
                          'tokens_mean=3 no_box=0/2 valid=2/2 guessed=0 capped=0 micro_acc=50.00 groups=2 smoke_limit=2 pick=multi\n')
    self.assertEqual([(x['bench'], x['n'], x['acc']) for x in v], [('evochart', 5, '60.00'), ('blink', 2, '50.00')])
    with tempfile.TemporaryDirectory() as d:
      p = Path(d) / 'log'
      p.write_text('SERVE_PHASE questions\n')
      self.assertIsNone(kind.engine_ready_seconds([p, Path(d) / 'missing']))
      p.write_text('SERVE_PHASE engine_ready load_s=812 loaded=x multimodal=True\n')
      self.assertEqual(kind.engine_ready_seconds([Path(d) / 'missing', p]), 812.0)

  def test_soft_tokens_recount(self):
    sys.path.insert(0, str(HERE.parents[4] / 'data' / 'prompts'))
    import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
    import test_visual as tv  # pylint: disable=import-outside-toplevel
    tok = tv.FakeTokenizer()
    parts = lambda r: [{'type': 'image'}] * int(r.get('n_images') or 1) + [{'type': 'text', 'text': r['question']}]  # noqa: E731
    rows = []
    for q, n in (('How many?', 1), ('Which image?', 3)):
      ids = fmt.prompt_ids(parts(dict(question=q, n_images=n)), tok)
      rows.append(dict(question=q, n_images=n, prompt_tokens=len(ids) + 281 * n))
    self.assertEqual(kind.soft_tokens(rows, tok, fmt, parts), [280])
    rows.append(dict(question='x', n_images=1, prompt_tokens=len(fmt.prompt_ids(parts(dict(question='x')), tok)) + 257))
    self.assertEqual(kind.soft_tokens(rows, tok, fmt, parts), [256, 280])

  def test_bucket_paths_stay_in_region(self):
    self.addCleanup(setattr, kind, 'BUCKET', None)
    for bucket, other in ((None, 'rebecca_europe_west4'), (None, 'rebecca_east5'), ('rebecca_europe_west4', 'rebecca_east5'),
                          ('rebecca_east5', 'rebecca_europe_west4'), ('rebecca_east5', 'rebecca_east5x')):
      kind.BUCKET = bucket   # None: before setup() checked the region, every bucket path is refused
      with self.assertRaisesRegex(RuntimeError, 'refusing'):
        kind._gs(['cp', 'x', f'gs://{other}/x'])  # pylint: disable=protected-access
      with self.assertRaisesRegex(RuntimeError, 'refusing'):
        kind._gs(['cp', f'gs://{other}/x', 'x'])  # pylint: disable=protected-access
    self.assertEqual((kind.region_bucket('us-east5-a'), kind.region_bucket('europe-west4-a'), kind.region_bucket('us-central1-a')),
                     ('rebecca_east5', 'rebecca_europe_west4', None))

  def test_engine_failure_names_the_cause_before_an_abort(self):
    raw = 'E1209 00:33:18.046238   15426 process_state.cc:708] RAW: Raising signal 6 with default behavior'
    fatal = 'F1209 00:33:17.900000   15426 tpu_client.cc:99] Check failed: chips.size() == 4 (8 vs. 4)'
    worker_end = lambda e: f'{type(e).__name__}: {e}'[-1500:]   # noqa: E731  what worker.py keeps of a job's exception
    with tempfile.TemporaryDirectory() as d:
      log = Path(d) / 'engine.log'
      log.write_text(f'SERVE_PHASE model ...\nW1209 00:30:00.000000 1 x.cc:1] earlier run said "Check failed"\n'
                     f'    raise RuntimeError("Check failed: quoted")\n{fatal}\n*** Check failure stack trace: ***\n'
                     f'    @ 0x7f00 (unknown)\n{raw}\n{raw}\n')
      out = f'CHART_FAIL engine rc=-6 {raw}\n'
      with self.assertRaises(kind.JobError) as cm:              # vchart: its own tagged line, then the engine log's cause
        kind.engine_failed('vchart engine', 250, out, [log])
      msg = str(cm.exception)
      self.assertTrue(msg.endswith(f'cause: {fatal}'), msg)     # the absl fatal line, not a quoted "Check failed"
      self.assertIn(f'CHART_FAIL engine rc=-6 {raw}', msg)      # the whole tagged line, not its first character
      out_long = 'CHART_FAIL engine rc=-6 ' + 'x' * 700 + '\n'     # long tagged and last lines: the cause is still at the end
      log.write_text(f'{fatal}\n' + 'z' * 700 + '\n')
      with self.assertRaises(kind.JobError) as cm:
        kind.engine_failed('vchart engine', 250, out_long, [log])
      self.assertIn(f'cause: {fatal}', worker_end(cm.exception)[-600:][-400:])   # the launcher's log, then its blocker
      self.assertTrue(len(' cause: ') + kind.CAUSE_CHARS <= 400)
      vrun = Path(d) / 'vrun.out'                                # vrun: the same text as its output and its watch file
      vrun.write_text('Traceback (most recent call last):\n  File "x.py", line 1\nValueError: inner\n\nDuring handling of the '
                      'above exception, another exception occurred:\n\njaxlib._jax.XlaRuntimeError: INTERNAL: Mosaic failed\n'
                      f'{raw}\n')
      with self.assertRaises(kind.JobError) as cm:
        kind.engine_failed('vrun', -6, vrun.read_text(), [vrun])
      msg = str(cm.exception)
      self.assertTrue(msg.endswith('cause: jaxlib._jax.XlaRuntimeError: INTERNAL: Mosaic failed'), msg)
      self.assertEqual(msg.count('Mosaic failed'), 1)
      log.write_text(f'SERVE_PHASE model ...\n{raw}\n')              # no cause line: the message is as before
      with self.assertRaises(kind.JobError) as cm:
        kind.engine_failed('vchart engine', 250, out, [log])
      self.assertNotIn('cause:', str(cm.exception))
      log.write_text(f'SERVE_PHASE model ...\nRuntimeError: Failed to acquire a TPU device node /dev/vfio/4 because it is already '
                     f'opened\n{raw}\n')                       # the chip-access classification is unchanged by the cause
      with self.assertRaises(kind.EngineStartFailed) as cm:
        kind.engine_failed('vchart engine', 250, out, [log])
      self.assertIn('cause: RuntimeError: Failed to acquire', str(cm.exception))
    cl = lambda *t: kind.cause_line(list(t))   # noqa: E731
    self.assertEqual(cl("terminate called after throwing an instance of 'std::runtime_error'\n  what():  bad topology\n" + raw),
                     "terminate called after throwing an instance of 'std::runtime_error' what():  bad topology")
    self.assertEqual(cl('(EngineCore pid=7) ERROR 12-09 00:33:18 [core.py:1] RuntimeError: boom\n' + raw),
                     '(EngineCore pid=7) ERROR 12-09 00:33:18 [core.py:1] RuntimeError: boom')
    self.assertEqual(cl('Exception: bare\n'), 'Exception: bare')
    self.assertEqual(cl('x\nValueError: first text\n', 'y\nKeyError: second text\n'), 'KeyError: second text')
    self.assertEqual(cl('KeyError: earlier\n', f'{fatal}\n'), fatal)   # a fatal line in any text wins
    self.assertEqual(cl('ERROR 12-09 vllm failed\nINFO ok\n    raise RuntimeError(x)\nDeprecationWarning: old\n'), '')
    self.assertEqual(cl('', None), '')
    self.assertEqual(len(cl('F1209 00:00:00.000000 1 x.cc:1] ' + 'y' * 900)), kind.CAUSE_CHARS)
    self.assertEqual((kind.fail_line('a\nVRUN_FAIL inputs x\nb\n'), kind.fail_line('a\nlast\n'), kind.fail_line('')),
                     ('VRUN_FAIL inputs x', 'last', ''))
    tasks_msg = worker_end(kind.JobError(f"vchart tasks rc 3: {kind.fail_line('CHART_FAIL inputs ' + 'q' * 900)}"))
    self.assertTrue(tasks_msg[-600:][-400:].startswith('JobError: vchart tasks rc 3: CHART_FAIL inputs'), tasks_msg)
    self.assertEqual(cl('RuntimeError: real\nWARNING 12-09 cleanup hit an Error\n    raise RuntimeError\n'), 'RuntimeError: real')
    self.assertEqual(cl('W1209 00:00:01.000000 1 x.cc:1] echo: F1209 00:00:00.000000 1 x.cc:1] fake\n' + fatal), fatal)
    pre = '(EngineCore pid=7) F1209 00:33:17.9 15426 tpu.cc:9] Check failed: x'
    self.assertEqual(cl('noise\n' + pre + '\n' + raw), pre)
    self.assertEqual(cl("(EngineCore pid=7) terminate called after throwing\n(EngineCore pid=7)   what():  bad\n"),
                     '(EngineCore pid=7) terminate called after throwing (EngineCore pid=7)   what():  bad')
    self.assertEqual(cl('AssertionError\n'), 'AssertionError')
    ansi = '\x1b[1;36m(EngineCore pid=7)\x1b[0;0m '            # vLLM's coloured process prefix
    self.assertEqual(cl(ansi + 'F1209 00:33:17.900000 15426 tpu.cc:9] Check failed: y\n' + raw),
                     '(EngineCore pid=7) F1209 00:33:17.900000 15426 tpu.cc:9] Check failed: y')
    self.assertEqual(cl('Traceback (most recent call last):\n' + ansi + 'AssertionError\n'), '(EngineCore pid=7) AssertionError')
    self.assertEqual(cl('W1209 00:00:01.000000 1 x.cc:1] saw terminate called earlier\nnote: what() was empty\n'), '')
    merge = kind.fail_line('CHART_FAIL merge ' + 'm' * 400 + ' ValueError: rows differ\n')   # vchart keeps the child's last 400
    self.assertEqual((len(merge), merge[:17], merge[-23:]), (300, 'CHART_FAIL merge ', 'ValueError: rows differ'))
    line = 'CHART_FAIL x ' + ''.join(chr(97 + i % 26) for i in range(400))
    self.assertEqual(kind.fail_line(line), f'{line[:100]} ... {line[-195:]}')
    self.assertEqual(kind.fail_line(line[:300]), line[:300])                   # 300 characters: kept whole
    self.assertEqual(len(kind.fail_line(line[:301])), 300)
    self.assertTrue(kind.fail_line(line).isascii())
    self.assertEqual(cl('RuntimeError: real\n(retrying) AssertionError\n'), 'RuntimeError: real')   # not a process prefix
    self.assertEqual(cl('(VllmWorker rank=0 pid=9) AssertionError\n'), '(VllmWorker rank=0 pid=9) AssertionError')
    self.assertEqual(cl('\x1b[38:2::255:0:0m(EngineCore pid=7)\x1b[0m F1209 00:33:17.900000 15426 tpu.cc:9] Check failed: z\n'),
                     '(EngineCore pid=7) F1209 00:33:17.900000 15426 tpu.cc:9] Check failed: z')
    with tempfile.TemporaryDirectory() as d:                  # the same text already in the detail still gets one suffix
      log = Path(d) / 'engine.log'
      log.write_text('SERVE_PHASE model ...\nModuleNotFoundError: No module named vllm\n')
      with self.assertRaises(kind.JobError) as cm:
        kind.engine_failed('vchart engine', 1, 'CHART_FAIL engine rc=1 ModuleNotFoundError: No module named vllm', [log])
      self.assertTrue(str(cm.exception).endswith(' cause: ModuleNotFoundError: No module named vllm'), str(cm.exception))


class FakeBucket:
  """gs://rebecca_europe_west4/... -> a local dir; cp with --if-generation-match=0 refuses an existing object."""

  def __init__(self, root):
    self.root = Path(root)

  def path(self, uri):
    assert uri.startswith('gs://rebecca_europe_west4/'), uri
    return self.root / uri[len('gs://'):]

  def __call__(self, args):
    once = '--if-generation-match=0' in args
    a = [x for x in args if not x.startswith('--')]
    assert a[0] == 'cp', args
    src, dst = a[1], a[2]
    ok = types.SimpleNamespace(returncode=0, stdout='', stderr='')
    if dst.startswith('gs://'):
      p = self.path(dst)
      if once and p.exists():
        return types.SimpleNamespace(returncode=1, stdout='', stderr='412 precondition failed')
      p.parent.mkdir(parents=True, exist_ok=True)
      p.write_bytes(Path(src).read_bytes())
      return ok
    p = self.path(src)
    if not p.exists():
      return types.SimpleNamespace(returncode=1, stdout='', stderr='404 not found')
    Path(dst).write_bytes(p.read_bytes())
    return ok


class KindJobs(unittest.TestCase):
  """vrun_gen x 2 shards, then vrun_score, through the kind module with vrun.py / vscore.py run in-process on test_visual's
  fake engine and a local stand-in bucket; then a broken input."""

  @classmethod
  def setUpClass(cls):
    try:
      import math_verify  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
      import pyarrow  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError as e:
      raise unittest.SkipTest(f'needs math-verify and pyarrow: {e}')

  def setUp(self):
    import test_visual as tv  # pylint: disable=import-outside-toplevel
    import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
    self.tv = tv
    self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
    d = Path(self.tmp.name)
    self.data, self.root, self.model = d / 'data', d / 'root', d / 'model'
    proto = tv.fixture_protocol(self.data, bvp.build())
    bvp.stage(bvp.render(proto), self.root)
    pfile = self.root / 'protocol' / 'visual_protocol.json'
    self.model.mkdir()
    (self.model / 'config.json').write_text(json.dumps(tv.FIXTURE_MODEL_CONFIG))
    (self.model / 'tokenizer.json').write_text('{}')
    protocol, psha = vcommon.load_protocol(pfile)
    kind.CFG.clear()
    kind.CFG.update(src=str(self.root), group=1, protocol=protocol, protocol_sha256=psha, data_dir=str(self.data),
                    model_dir=str(self.model), engines_dir=str(d / 'engines' / 'g1'), xla_dir=str(d / 'xla' / 'g1'),
                    out_prefix='gs://rebecca_europe_west4/test/visual', host_base=str(d), job_free_gb=0, job_timeout_s=600,
                    tensor_parallel_size=4, max_num_seqs=16, chip_group=1, zone='europe-west4-a', bucket='rebecca_europe_west4',
                    layout=dict(launcher='tp4x2', visual='tp4x2', launcher_group=1, chips='4,5,6,7'))
    for k in ('engines_dir', 'xla_dir'):
      Path(kind.CFG[k]).mkdir(parents=True)
    kind.BUCKET = 'rebecca_europe_west4'   # what a passed setup() sets (setup itself is tested below)
    self.bucket = FakeBucket(d / 'bucket')
    self.progress = []
    kind._PROGRESS[0] = lambda **kw: self.progress.append(kw)  # pylint: disable=protected-access
    kind._RUN.update(gs=self.bucket, child=self.child)  # pylint: disable=protected-access
    tv.FakeLLM.instances.clear()

  def tearDown(self):
    kind._RUN.clear()  # pylint: disable=protected-access
    kind.BUCKET = None
    self.tmp.cleanup()

  def child(self, argv, log_path, watch):
    """Runs vrun.py / vscore.py in this process (fake engine modules for vrun) and writes their output to log_path."""
    import vrun  # pylint: disable=import-outside-toplevel
    import vscore  # pylint: disable=import-outside-toplevel
    script = Path(argv[[i for i, a in enumerate(argv) if a.endswith('.py')][0]]).name
    args = argv[[i for i, a in enumerate(argv) if a.endswith('.py')][0] + 1:]
    out = io.StringIO()
    with contextlib.redirect_stdout(out), mock.patch.object(vcommon, 'model_problems', lambda *_: []), \
         mock.patch.object(vcommon, 'runtime_problems', lambda *_: []):
      if script == 'vrun.py':
        with mock.patch.dict(sys.modules, self.tv.fake_modules()), mock.patch.dict(os.environ, {}, clear=False):
          for k in [k for k in os.environ if k.startswith(('TPU_', 'CLOUD_TPU', 'VLLM_', 'ALLOW_MULTIPLE'))]:
            del os.environ[k]
          rc = vrun.main(args)
      elif script == 'vscore.py':
        rc = vscore.main(args)
      else:
        raise AssertionError(argv)
    Path(log_path).write_text(out.getvalue())
    return rc, out.getvalue()

  def test_vrun_gen_and_score(self):
    jobs = [dict(kind='visual', op='vrun_gen', job_id=f'gen-single-p{k:02d}of02', area='single', part=k, parts=2,
                 benchmarks=['evochart', 'cv_bench'], multi_image=False, lease=f'L{k}') for k in range(2)]
    results = []
    for j in jobs:
      r = kind.run(j, dict(work=str(Path(self.tmp.name) / 'work' / j['job_id']), session='s', group=1))
      self.assertEqual(r['loaded_class'], kind_native())
      self.assertEqual(r['soft_tokens'], [280])
      self.assertTrue(all(e['consumed'] for e in r['image_evidence']))
      self.assertEqual(sorted(r['files']), sorted(['run.json', 'meta.json', 'generations.jsonl', 'image-evidence.json']))
      self.assertEqual(r['prefix'], f'gs://rebecca_europe_west4/test/visual/single/gen/{j["job_id"]}-{j["lease"]}')
      for n, s in r['files'].items():
        self.assertEqual(hashlib.sha256(self.bucket.path(f'{r["prefix"]}/{n}').read_bytes()).hexdigest(), s)
      results.append(r)
    self.assertEqual(results[0]['per_benchmark'], {'evochart': 2, 'cv_bench': 3})
    self.assertFalse((Path(self.tmp.name) / 'work').exists() and any((Path(self.tmp.name) / 'work').iterdir()))   # work dirs removed
    self.assertEqual(list(Path(kind.CFG['engines_dir']).iterdir()), [])     # engine outputs removed once uploaded
    self.assertTrue(Path(kind.CFG['xla_dir']).is_dir())                     # the chip group's compile cache stays
    self.assertTrue(results[0]['engine_finished_at'] and 'finished_at' not in results[0])
    sj = dict(kind='visual', op='vrun_score', job_id='score-single', area='single', parts=2, benchmarks=['evochart', 'cv_bench'], lease='S',
              inputs=[dict(part=k, job_id=jobs[k]['job_id'], prefix=results[k]['prefix'], files=results[k]['files']) for k in range(2)])
    r = kind.run(sj, dict(work=str(Path(self.tmp.name) / 'work' / 'score'), session='s', group=1))
    self.assertEqual(sorted((v['bench'], v['n']) for v in r['vscore']), [('cv_bench', 5), ('evochart', 3)])
    self.assertEqual(r['inputs'], [dict(job_id=i['job_id'], files=i['files']) for i in sj['inputs']])
    self.assertEqual(r['summary_files'], ['summary.json'])
    # an input changed in the bucket after it was collected
    self.bucket.path(f'{results[1]["prefix"]}/generations.jsonl').write_text('{}\n')
    with self.assertRaisesRegex(kind.JobError, 'changed in the bucket'):
      kind.run(dict(sj, lease='S2'), dict(work=str(Path(self.tmp.name) / 'work' / 'score2'), session='s', group=1))
    # a part outside this run's outputs (another manifest's prefix in the same bucket) is refused before any download
    other = dict(sj, lease='S3', inputs=sj['inputs'][:1] + [dict(sj['inputs'][1], prefix=sj['inputs'][1]['prefix'].replace('/test/visual/', '/other/visual/'))])
    calls = []
    kind._RUN['gs'] = lambda args: calls.append(args) or self.bucket(args)  # pylint: disable=protected-access
    with self.assertRaisesRegex(kind.JobError, 'not under this run'):
      kind.run(other, dict(work=str(Path(self.tmp.name) / 'work' / 'score3'), session='s', group=1))
    self.assertEqual(calls, [])                                              # not even the good first part was downloaded

  def test_low_disk_and_unknown_jobs_are_job_errors(self):
    kind.CFG['job_free_gb'] = 10 ** 9
    with self.assertRaisesRegex(kind.JobError, 'GB free'):
      kind.run(dict(kind='visual', op='vrun_gen'), dict(work=str(Path(self.tmp.name) / 'w')))
    with self.assertRaisesRegex(kind.JobError, 'not a visual job'):
      kind.run(dict(kind='math', op='gen'), dict(work=str(Path(self.tmp.name) / 'w')))

  def test_setup_checks_the_staged_set_region_and_chips(self):
    import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
    cfg = {k: v for k, v in kind.CFG.items() if k not in ('src', 'group', 'protocol')}
    task = dict(src=str(self.root), group=1, kind_config=cfg)
    kind._RUN['zone'] = lambda: 'europe-west4-a'  # pylint: disable=protected-access
    with self.assertRaisesRegex(RuntimeError, 'staged files differ'):      # this root holds no runtime bundle
      kind.setup(copy.deepcopy(task), lambda **kw: None)
    self.assertIsNone(kind.BUCKET)                                           # cleared before the first check
    full = Path(self.tmp.name) / 'full'
    bvp.stage((self.root / 'protocol' / 'visual_protocol.json').read_text(), full, runtime=True)
    task = dict(task, src=str(full))
    kind._RUN['zone'] = lambda: 'us-east5-a'  # pylint: disable=protected-access
    with self.assertRaisesRegex(RuntimeError, 'region check failed'):
      kind.setup(copy.deepcopy(task), lambda **kw: None)
    kind._RUN['zone'] = lambda: 'europe-west4-a'  # pylint: disable=protected-access
    with mock.patch.dict(os.environ, {'TPU_VISIBLE_CHIPS': '0,1,2,3'}):      # the launcher gave chip group 0's chips
      with self.assertRaisesRegex(RuntimeError, 'chip environment differs'):
        kind.setup(copy.deepcopy(task), lambda **kw: None)
    with mock.patch.dict(os.environ, {'TPU_VISIBLE_CHIPS': '4,5,6,7', 'TPU_PROCESS_PORT': '8477'}):
      kind.setup(copy.deepcopy(task), lambda **kw: None)
    self.assertEqual(kind.CFG['chip_group'], 1)
    self.assertEqual(kind.BUCKET, 'rebecca_europe_west4')
    with self.assertRaisesRegex(RuntimeError, 'engine settings'):
      kind.setup(dict(task, kind_config=dict(cfg, max_num_seqs=8)), lambda **kw: None)
    self.assertIsNone(kind.BUCKET)                                           # a failed setup leaves every bucket path refused

    # the us-east5-a v5p-16 site: chip group 0 (chips 0-3, S0_SPLIT_ENV) on host 1, outputs in rebecca_east5 only
    east = dict(cfg, zone='us-east5-a', bucket='rebecca_east5', out_prefix='gs://rebecca_east5/test/visual', chip_group=0, host=1,
                layout=dict(launcher='tp4xhosts', visual='tp4xhosts', launcher_group=1, chips='0,1,2,3', host=1, site='use5-v5p16'))
    split = {'TPU_PROCESS_BOUNDS': '1,1,1', 'TPU_CHIPS_PER_PROCESS_BOUNDS': '2,2,1', 'TPU_VISIBLE_CHIPS': '0,1,2,3',
             'TPU_PROCESS_PORT': '8476', 'TPU_PROCESS_ADDRESSES': '127.0.0.1:8476', 'CLOUD_TPU_TASK_ID': '0'}
    with mock.patch.dict(os.environ, split):
      for vm_zone, change in (('europe-west4-a', {}),                                        # an east5 site on a europe VM
                              ('us-east5-a', dict(bucket='rebecca_europe_west4')),           # the europe bucket from an east5 VM
                              ('us-east5-a', dict(out_prefix='gs://rebecca_europe_west4/test/visual')),
                              ('us-east5-b', {}),                                            # another zone of the region
                              ('us-central1-a', dict(zone='us-central1-a', bucket='rebecca_central1',
                                                     out_prefix='gs://rebecca_central1/test/visual'))):   # a region this suite has no bucket for
        kind._RUN['zone'] = lambda z=vm_zone: z  # pylint: disable=protected-access
        with self.assertRaisesRegex(RuntimeError, 'region check failed'):
          kind.setup(dict(task, group=1, kind_config=dict(east, **change)), lambda **kw: None)
        self.assertIsNone(kind.BUCKET)
      kind._RUN['zone'] = lambda: 'us-east5-a'  # pylint: disable=protected-access
      kind.setup(dict(task, group=1, kind_config=east), lambda **kw: None)
    self.assertEqual((kind.BUCKET, kind.CFG['chip_group'], kind.CFG['host']), ('rebecca_east5', 0, 1))
    with self.assertRaisesRegex(RuntimeError, 'refusing'):
      kind._gs(['cp', 'gs://rebecca_europe_west4/test/visual/x', 'y'])  # pylint: disable=protected-access
    with mock.patch.dict(os.environ, dict(split, TPU_PROCESS_PORT='8477')):  # not chip group 0's environment
      with self.assertRaisesRegex(RuntimeError, 'chip environment differs'):
        kind.setup(dict(task, group=1, kind_config=east), lambda **kw: None)

  def test_engine_failures_are_classified(self):
    with tempfile.TemporaryDirectory() as d:
      log = Path(d) / 'engine.log'
      log.write_text('SERVE_PHASE model ...\nRuntimeError: Failed to acquire a TPU device node /dev/vfio/4 because it is already opened\n')
      with self.assertRaises(kind.EngineStartFailed):                       # chips held by the other group: the worker exits
        kind.engine_failed('vchart engine', 1, 'CHART_FAIL engine rc=1', [log])
      with self.assertRaises(kind.EngineStartFailed):                       # fewer than four chips visible (vrun's exit 9)
        kind.engine_failed('vrun', 9, 'VRUN_FAIL inputs chip group 1 shows 2 chips to JAX, the engine needs 4', [])
      log.write_text('SERVE_PHASE model ...\nModuleNotFoundError: No module named vllm\n')
      with self.assertRaises(kind.JobError):                                 # any other start failure: the job's bounded retries
        kind.engine_failed('vchart engine', 1, 'CHART_FAIL engine rc=1', [log])
      with self.assertRaises(kind.JobError):                                 # the eval's own check: the job failed
        kind.engine_failed('vchart engine', 6, 'CHART_FAIL engine rc=6 SERVE_FAIL image_not_consumed', [log])
      log.write_text('SERVE_PHASE engine_ready load_s=600 loaded=x multimodal=True\nTraceback ...\n')
      with self.assertRaises(kind.JobError):                                 # after the engine was ready: the job failed
        kind.engine_failed('vchart engine', 1, '', [log])
      self.assertFalse(issubclass(kind.EngineStartFailed, kind.JobError))


def kind_native():
  return suite.NATIVE


# ------------------------------------------------------------------------------------------------------------------ sites
def europe_manifest_sha():
  return hashlib.sha256((HERE / 'manifest.json').read_bytes()).hexdigest()


def _strings(x):
  """Every string inside a JSON-like value (keys and values)."""
  if isinstance(x, dict):
    return [s for k, v in x.items() for s in [str(k)] + _strings(v)]
  if isinstance(x, (list, tuple, set)):
    return [s for v in x for s in _strings(v)]
  return [x] if isinstance(x, str) else []


class Sites(unittest.TestCase):
  def setUp(self):
    self.addCleanup(suite.configure, None)   # every other test runs against the default (europe) site
    import supervisor as S  # pylint: disable=import-outside-toplevel,import-error
    self.S = S

  def placement(self, site, layout):
    s = self.S.SITES[site]
    lay = dict(s['layouts'][layout], name=layout, site=site)
    groups = {str(g): dict(g=g, chips=chips, host=host, slot=slot) for g, (chips, host, slot) in enumerate(self.S.layout_groups(lay))}
    return dict(site=dict(s), layout=lay, groups=groups)

  def test_manifests_are_rebuilt_and_europe_keeps_its_layout(self):
    mm = load('visual_make_manifest_t', HERE / 'make_manifest.py')
    current = mm.current_protocol()
    europe = json.loads((HERE / 'manifest.json').read_text())   # the europe manifest predates sites: no site, no layouts
    self.assertNotIn('site', europe)
    self.assertNotIn('layouts', europe)
    self.assertEqual(europe['capacity'], dict(region='europe-west4', zone='europe-west4-a', accelerator='v6e-8', bucket='rebecca_europe_west4'))
    for name, fn in mm.SITES.values():
      self.assertEqual(mm.render(fn(current)), (HERE / name).read_bytes(), f'{name}: run make_manifest.py')
    self.assertEqual({k: v[0] for k, v in mm.SITES.items()}, suite.SITES)
    e, w = (json.loads((HERE / n).read_text()) for n in ('manifest.json', 'manifest-use5-v5p16.json'))
    self.assertEqual((e['protocol'], e['jobs'], e['items'], e['engine'], e['runtime']), (w['protocol'], w['jobs'], w['items'], w['engine'], w['runtime']))

  def test_outputs_never_cross_regions(self):
    text = {n: (HERE / n).read_text() for n in ('manifest.json', 'manifest-use5-v5p16.json')}
    for word in ('europe', 'rebecca_europe_west4'):
      self.assertNotIn(word, text['manifest-use5-v5p16.json'])
    for word in ('east5', 'us-east5', 'v5p'):
      self.assertNotIn(word, text['manifest.json'])
    for site, mine, other in (('use5-v5p16', 'rebecca_east5', ('europe', 'rebecca_europe_west4')),
                              ('euw4-v6e8', 'rebecca_europe_west4', ('east5', 'us-east5'))):
      suite.configure(self.S.SITES[site])
      self.assertTrue(suite.OUT_PREFIX.startswith(f'gs://{mine}/') and suite.BUCKET == mine)
      done = {}
      drive(done)
      self.assertTrue(suite.complete(done))
      fin = json.loads(suite.finalize_input(done))
      self.assertEqual((fin['bucket'], fin['out_prefix']), (mine, suite.OUT_PREFIX))
      layout = {'use5-v5p16': 'tp4xhosts', 'use5b-v6e8': 'tp8x1'}.get(site, 'tp4x2')
      cfgs = [suite.group_config(self.placement(site, layout), g, 16) for g in ((0,) if layout == 'tp8x1' else (0, 1))]
      for s in _strings([done, fin, cfgs, suite.MANIFEST]):
        for word in other:
          self.assertNotIn(word, s, f'site {site}')
      for d in done.values():
        self.assertTrue(d['prefix'].startswith(f'{suite.OUT_PREFIX}/'))
      self.assertEqual(suite.host_files()['visual/manifest.json'], (HERE / suite.SITES[site]).read_bytes())

  def test_configure_checks_the_site(self):
    self.assertEqual(suite.configure(self.S.SITES['use5-v5p16']), hashlib.sha256((HERE / 'manifest-use5-v5p16.json').read_bytes()).hexdigest())
    self.assertEqual((suite.SITE, suite.ZONE, suite.BUCKET, suite.MANIFEST_NAME), ('use5-v5p16', 'us-east5-a', 'rebecca_east5', 'manifest-use5-v5p16.json'))
    self.assertEqual(suite.PROTOCOL_SHA, json.loads((HERE / 'manifest.json').read_text())['protocol']['sha256'])   # one protocol
    self.assertTrue(suite.worker_spec()['python'].endswith(f'runtime-{suite.RUNTIME_KEY}/rt/venv/bin/python'))     # read after configure
    east_key = suite.RUNTIME_KEY
    self.assertEqual(suite.configure('euw4-v6e8'), europe_manifest_sha())
    self.assertNotEqual(suite.RUNTIME_KEY, east_key)                          # another model dir: another runtime key
    for site, bad in (('use5-v5p16', dict(bucket='rebecca_europe_west4')), ('use5-v5p16', dict(zone='us-east5-b')),
                      ('use5-v5p16', dict(hosts=1)), ('euw4-v6e8', dict(bucket='rebecca_east5')), ('euw4-v6e8', dict(hosts=2))):
      with self.assertRaisesRegex(ValueError, 'the manifest'):
        suite.configure(dict(self.S.SITES[site], **bad))
    with self.assertRaisesRegex(ValueError, 'manifests for'):
      suite.configure(dict(name='usc1-v6e8', bucket='rebecca_central1'))
    suite.configure(self.S.SITES['use5-v5p16'])                               # a refused site leaves the loaded one as it was
    with self.assertRaises(ValueError):
      suite.configure(dict(self.S.SITES['euw4-v6e8'], bucket='rebecca_east5'))
    self.assertEqual((suite.SITE, suite.BUCKET), ('use5-v5p16', 'rebecca_east5'))
    # the launcher's sites and layouts are the ones the manifests describe
    for name, mf in suite.SITES.items():
      cap = dict(dict(hosts=1, chips_per_host=8) if name == 'euw4-v6e8' else {}, **json.loads((HERE / mf).read_text())['capacity'])
      self.assertEqual({k: self.S.SITES[name][k] for k in cap}, cap)
    lays = json.loads((HERE / 'manifest-use5-v5p16.json').read_text())['layouts']
    self.assertEqual({k: {kk: v[kk] for kk in ('groups', 'hosts', 'tp')} for k, v in self.S.SITES['use5-v5p16']['layouts'].items()}, lays)

  def test_use5b_runs_one_tp8_engine(self):
    suite.configure(self.S.SITES['use5b-v6e8'])
    c = suite.group_config(self.placement('use5b-v6e8', 'tp8x1'), 0, 16)
    self.assertEqual((c['chip_group'], c['tensor_parallel_size'], c['layout']['visual'], c['layout']['chips'], c['xla_dir']),
                     ('all', 8, 'tp8x1', '0,1,2,3,4,5,6,7', f'{suite.HOST_BASE}/xla/gall'))
    self.assertEqual(self.S.chip_env([0, 1, 2, 3, 4, 5, 6, 7], 0, self.S.SITES['use5b-v6e8']), {})   # no launcher split env
    suite.check_layout(dict(self.S.SITES['use5b-v6e8']['layouts']['tp8x1'], name='tp8x1'))
    with self.assertRaises(ValueError):                                       # use5b runs no TP4 engine
      suite.check_layout(dict(self.S.SITES['use5b-v6e8']['layouts']['tp4x2'], name='tp4x2'))
    j = suite.gen_job('single', 5)
    j = dict(j, lease='L001')
    suite.check(j, result_for(j))
    for lay, tp in ((dict(chip_group=0, chips='0,1,2,3'), 4), (dict(chip_group='all', chips='0,1,2,3,4,5,6,7'), 4),
                    (dict(chip_group='all', chips='0,1,2,3'), 8), (dict(chip_group=None), 8),
                    (dict(launcher='tp4x2', launcher_group=1), 8), (dict(launcher_group=1), 8), (dict(host=1), 8)):
      r = result_for(j)
      r.update(layout=dict(r['layout'], **lay), engine=dict(tensor_parallel_size=tp, max_num_seqs=16))
      with self.assertRaises(ValueError):
        suite.check(j, r)
    suite.configure(None)                                                     # europe: tp4x2 and its legacy tp8x1 (TP4)
    for name in ('tp4x2', 'tp8x1'):
      suite.check_layout(dict(self.S.SITES['euw4-v6e8']['layouts'][name], name=name))

  def test_group_config_on_the_v5p(self):
    suite.configure(self.S.SITES['use5-v5p16'])
    p = self.placement('use5-v5p16', 'tp4xhosts')
    cs = [suite.group_config(p, g, 16) for g in (0, 1)]
    self.assertEqual([(c['chip_group'], c['host'], c['layout']['chips'], c['layout']['visual'], c['xla_dir']) for c in cs],
                     [(0, 0, '0,1,2,3', 'tp4xhosts', f'{suite.HOST_BASE}/xla/g0'), (0, 1, '0,1,2,3', 'tp4xhosts', f'{suite.HOST_BASE}/xla/g0')])
    self.assertTrue(all((c['zone'], c['bucket'], c['site']) == ('us-east5-a', 'rebecca_east5', 'use5-v5p16') for c in cs))
    self.assertEqual(cs[0]['model_dir'], '/home/rebecca/g426b-base-eval-visual/models/gemma-4-26B-A4B-24548b62aa02')
    c = suite.group_config(self.placement('use5-v5p16', 'tp4host0'), 0, 16)
    self.assertEqual((c['host'], c['layout']['visual']), (0, 'tp4host0'))
    with self.assertRaises(ValueError):
      suite.group_config(self.placement('use5-v5p16', 'tp4host0'), 1, 16)
    # each host's worker env is the protocol's chip group 0 (stage0-dev common.sh S0_SPLIT_ENV), as the kind module checks
    want = vcommon.chip_env(suite.PROTOCOL, 0)
    for chips, host, slot in self.S.layout_groups(p['layout']):
      env = self.S.chip_env(chips, slot, self.S.SITES['use5-v5p16'])
      self.assertEqual(env, {k: want[k] for k in env})
      self.assertEqual(env['TPU_PROCESS_PORT'], '8476')
    for bad in (dict(p, site=dict(self.S.SITES['euw4-v6e8'])),                                  # another site's placement
                dict(p, groups={'0': dict(p['groups']['0']), '1': dict(p['groups']['1'], host=0)}),   # host not the layout's
                dict(p, groups={'0': dict(p['groups']['0']), '1': dict(p['groups']['1'], chips=[4, 5, 6, 7])}),
                dict(p, layout=dict(p['layout'], hosts=[0, 0])),
                self.placement('euw4-v6e8', 'tp4x2')):
      with self.assertRaises(ValueError):
        suite.group_config(bad, 1, 16)
    suite.configure(None)
    with self.assertRaisesRegex(ValueError, 'site'):                          # the europe suite refuses a v5p placement
      suite.group_config(p, 0, 16)

  def test_another_runs_records_count_for_nothing(self):
    europe = {}
    drive(europe)                                                             # a whole europe ledger
    suite.configure(self.S.SITES['use5-v5p16'])
    self.assertFalse(suite.complete(europe))
    with mock.patch.object(suite, 'protocol_current', lambda now=None: (True, [])):
      self.assertEqual([j['job_id'] for j in suite.ready_jobs(europe)], list(suite.SMOKE_IDS))   # no gate opened by them
      east = {}
      drive(east, jobs=set(suite.SMOKE_IDS) | {suite.gen_id('erqa', k) for k in range(suite.PARTS['erqa'])})
      mixed = dict(europe, **east)
      sj = next(j for j in suite.ready_jobs(mixed) if j['job_id'] == 'score-erqa')
      self.assertTrue(all(i['prefix'].startswith(f'{suite.OUT_PREFIX}/') for i in sj['inputs']))
      self.assertFalse(any(j['job_id'] == 'score-chart' for j in suite.ready_jobs(mixed)))
      self.assertIn('not attempts of this run', suite.stop_reason())        # the launcher turns this into a blocker
    suite.configure(self.S.SITES['use5-v5p16'])
    self.assertEqual(suite.stop_reason(), '')                                 # a fresh load forgets them

  def test_failed_load_keeps_the_module(self):
    suite.configure(self.S.SITES['use5-v5p16'])
    before = (suite.SITE, suite.MANIFEST_SHA, suite.OUT_PREFIX, suite.RUNTIME_KEY)
    bad = json.loads((HERE / 'manifest.json').read_text())
    bad['protocol']['sha256'] = '0' * 64                                      # a manifest whose frozen protocol pin is wrong
    with tempfile.TemporaryDirectory(dir=HERE) as d:
      p = Path(d) / 'm.json'
      p.write_text(json.dumps(bad))
      with self.assertRaisesRegex(RuntimeError, 'is not the protocol'):
        suite._load(str(p.relative_to(HERE)))  # pylint: disable=protected-access
    self.assertEqual((suite.SITE, suite.MANIFEST_SHA, suite.OUT_PREFIX, suite.RUNTIME_KEY), before)

  def test_v5p_results_and_layouts(self):
    suite.configure(self.S.SITES['use5-v5p16'])
    done = {}
    drive(done)
    self.assertEqual(suite.observed_layouts(done), {'s1': 'tp4xhosts'})
    self.assertGreater(suite.two_engine_evidence(done)['overlapping_pairs'], 0)
    one = {i: dict(d, layout=dict(d['layout'], host=0)) if isinstance(d.get('layout'), dict) else d for i, d in done.items()}
    self.assertEqual(suite.observed_layouts(one), {'s1': 'tp4host0'})
    self.assertEqual(suite.two_engine_evidence(one)['overlapping_pairs'], 0)
    j = dict(suite.smoke_jobs()[0], lease='x')
    r = result_for(j)
    for bad in (dict(r['layout'], site='euw4-v6e8'), dict(r['layout'], chips='4,5,6,7'), dict(r['layout'], host=2),
                dict(r['layout'], launcher='tp4host0', visual='tp4host0', host=1),               # tp4host0 runs host 0 only
                dict(r['layout'], visual='tp4x2'), {k: v for k, v in r['layout'].items() if k != 'site'}):
      with self.assertRaisesRegex(ValueError, 'layout'):
        suite.check(j, dict(r, layout=bad))
    fin = json.loads(suite.finalize_input(done))
    line = 'FINAL ' + json.dumps(dict(final_prefix=f'{suite.OUT_PREFIX}/final', scores={k: v['files'] for k, v in fin['scores'].items()}))
    res = suite.finalize(line, done)
    self.assertEqual((res['site'], res['capacity']['bucket'], res['layouts']), ('use5-v5p16', 'rebecca_east5', {'s1': 'tp4xhosts'}))
    self.assertEqual([res['smoke'][i]['layout']['host'] for i in suite.SMOKE_IDS[:2]], [0, 1])   # the first two smoke jobs, one per host

  def test_finalize_script_region(self):
    fin = load('visual_finalize_t', HERE / 'host' / 'finalize.py')
    calls = []
    fin.subprocess = types.SimpleNamespace(run=lambda a, **kw: calls.append(a) or types.SimpleNamespace(returncode=1, stdout='', stderr='x'))

    def run(vm_zone, spec):
      fin.BUCKET = None
      fin.zone = lambda: vm_zone
      out = io.StringIO()
      with mock.patch.object(sys, 'stdin', io.StringIO(json.dumps(spec))), contextlib.redirect_stdout(out):
        fin.main()
      return out.getvalue().strip()

    east = dict(zone='us-east5-a', bucket='rebecca_east5', out_prefix='gs://rebecca_east5/v', scores={})
    self.assertEqual(run('us-east5-a', east), 'FINAL ' + json.dumps(dict(final_prefix='gs://rebecca_east5/v/final', scores={}), sort_keys=True))
    for vm_zone, change in (('europe-west4-a', {}), ('us-east5-a', dict(bucket='rebecca_europe_west4')),
                            ('us-east5-a', dict(out_prefix='gs://rebecca_europe_west4/v')), ('us-east5-a', dict(zone='europe-west4-a'))):
      self.assertTrue(run(vm_zone, dict(east, **change)).startswith('FINAL_FAILED RuntimeError: region check failed'))
    # an attempt outside the site's outputs is refused before any copy; nothing reached gcloud
    bad = dict(east, scores={'score-chart': dict(prefix='gs://rebecca_europe_west4/v/chart', files={'summary.txt': 'a' * 64})})
    self.assertIn('is not under', run('us-east5-a', bad))
    self.assertEqual(calls, [])


# ---------------------------------------------------------------------------------------------------------- shared ledger
class Ledger(unittest.TestCase):
  """One job ledger over the three sites: each site's supervisor-state.json under a temporary RUNS."""

  def setUp(self):
    import supervisor as S  # pylint: disable=import-outside-toplevel,import-error
    self.S = S
    self.runs = Path(tempfile.mkdtemp(prefix='visual-ledger-'))
    old = suite.RUNS
    suite.RUNS = self.runs
    self.addCleanup(setattr, suite, 'RUNS', old)
    self.addCleanup(suite.configure, None)
    p = mock.patch.object(suite, 'protocol_current', lambda now=None: (True, []))
    p.start()
    self.addCleanup(p.stop)

  def at(self, site):
    suite.configure(self.S.SITES[site])

  def records(self, site, ids, session='s', score_inputs=None):
    """Collected records of `site` for these job ids (checked by that site's check()); score jobs read score_inputs."""
    self.at(site)
    out = {}
    for n, jid in enumerate(ids):
      if jid in suite.SMOKE_IDS:
        job = next(j for j in suite.smoke_jobs() if j['job_id'] == jid)
      elif jid.startswith('score-'):
        area = jid[len('score-'):]
        job = suite.score_job(area, score_inputs)
      else:
        area, k = jid.split('-')[1], int(jid.split('-p')[1][:2])
        job = suite.gen_job(area, k)
      job = dict(job, lease=f'L{n:03d}')
      r = result_for(job)
      if 'layout' in r and suite.MANIFEST['capacity'].get('hosts', 1) > 1:   # as drive(): one engine per host, or per chip group of a v6e-8
        r['layout'] = dict(r['layout'], host=n % 2, launcher_group=n % 2)
      elif 'layout' in r and 'layouts' in suite.MANIFEST:   # one TP8 engine per v6e-8 (use5b-v6e8)
        pass
      elif 'layout' in r:
        r['layout'] = dict(r['layout'], chip_group=n % 2, launcher_group=n % 2, chips=('0,1,2,3', '4,5,6,7')[n % 2])
      out[jid] = dict(suite.check(job, r), session=session, group=n % 2)
    return out

  def save(self, site, done, outstanding=(), placements=None):
    d = suite.run_dir_of(suite.PEERS[site]['manifest_sha'])
    d.mkdir(parents=True, exist_ok=True)
    pls = dict(placements or {})
    if outstanding:
      pls['open'] = dict(phase='RUNNING', groups={'0': dict(jobs={f'{n:04d}': dict(job_id=j) for n, j in enumerate(outstanding)})})
    (d / 'supervisor-state.json').write_text(json.dumps(dict(done=done, placements=pls)))

  def ids(self, site, done, busy=()):
    self.at(site)
    return [j['job_id'] for j in suite.ready_jobs(done, set(busy))]

  def test_every_site_is_one_work_with_one_prefix_per_region(self):
    keys = {s: (i['work_key'], i['out_prefix']) for s, i in suite.PEERS.items()}
    self.assertEqual(len({k for k, _ in keys.values()}), 1)
    self.assertEqual(keys['use5-v5p16'][1], keys['use5b-v6e8'][1])                     # one region: one outputs prefix
    self.assertTrue(keys['euw4-v6e8'][1].startswith('gs://rebecca_europe_west4/') and keys['use5b-v6e8'][1].startswith('gs://rebecca_east5/'))
    for site in suite.SITES:
      self.at(site)
      # the suite finds every site's run dir where the launcher puts it (RUNS is the real runs folder outside tests)
      self.assertEqual(self.S.default_run_dir(suite), HERE / 'runs' / suite.run_dir_of(suite.MANIFEST_SHA).name)
      self.assertEqual(suite.run_dir_of(suite.MANIFEST_SHA).parent, self.runs)
      self.assertNotIn(site, suite.peer_run_dirs())

  def test_no_job_taken_twice_and_an_area_stays_in_one_region(self):
    smoke_a = self.records('use5-v5p16', suite.SMOKE_IDS)
    self.save('use5-v5p16', dict(smoke_a, **self.records('use5-v5p16', ['gen-single-p01of64'])), outstanding=['gen-single-p00of64', 'smoke-chart'])
    smoke_b = self.records('use5b-v6e8', suite.SMOKE_IDS)
    got = self.ids('use5b-v6e8', smoke_b)
    self.assertNotIn('gen-single-p00of64', got)                                          # outstanding at use5-v5p16
    self.assertNotIn('gen-single-p01of64', got)                                          # done there
    self.assertEqual(got[0], 'gen-single-p02of64')                                       # the area its region holds first
    first_new = next(i for i in got if not i.startswith('gen-single'))
    self.assertTrue(first_new.startswith('gen-chart'))                                   # then use5b's order: chart, blink, erqa
    # europe never gets single (us-east5 holds it); it starts with the small areas: erqa, blink, then chart
    smoke_e = self.records('euw4-v6e8', suite.SMOKE_IDS)
    got_e = self.ids('euw4-v6e8', smoke_e)
    self.assertFalse(any(i.startswith('gen-single') for i in got_e))
    self.assertEqual(list(dict.fromkeys(i.split('-')[1] for i in got_e if i.startswith('gen-'))), ['erqa', 'blink', 'chart'])
    # europe takes a chart part: chart is europe's now, and neither us-east5 site is offered chart any more
    self.save('euw4-v6e8', smoke_e, outstanding=['gen-chart-p00of16'])
    self.assertFalse(any(i.startswith('gen-chart') for i in self.ids('use5b-v6e8', smoke_b)))
    self.assertFalse(any(i.startswith('gen-chart') for i in self.ids('use5-v5p16', smoke_a)))
    # smoke jobs are each site's own: another site's smoke records open no gate here
    self.assertEqual(self.ids('use5b-v6e8', {}), list(suite.SMOKE_IDS))

  def test_a_score_job_reads_the_parts_of_both_sites_of_its_region(self):
    a = dict(self.records('use5-v5p16', suite.SMOKE_IDS), **self.records('use5-v5p16', ['gen-erqa-p00of02'], session='a1'))
    self.save('use5-v5p16', a)
    b = dict(self.records('use5b-v6e8', suite.SMOKE_IDS), **self.records('use5b-v6e8', ['gen-erqa-p01of02'], session='b1'))
    self.at('use5b-v6e8')
    sj = next(j for j in suite.ready_jobs(b, set()) if j['job_id'] == 'score-erqa')
    self.assertEqual([i['prefix'] for i in sj['inputs']], [a['gen-erqa-p00of02']['prefix'], b['gen-erqa-p01of02']['prefix']])
    self.assertTrue(all(i['prefix'].startswith(f'{suite.OUT_PREFIX}/') for i in sj['inputs']))   # visual_kind.fetch_inputs accepts them
    self.assertNotIn('score-erqa', self.ids('use5b-v6e8', b, busy={'score-erqa'}))                 # outstanding here
    self.save('use5-v5p16', a, outstanding=['score-erqa'])
    self.assertNotIn('score-erqa', self.ids('use5b-v6e8', b))                                      # outstanding there
    self.assertFalse(any(i.endswith('erqa') or 'erqa-p' in i for i in self.ids('euw4-v6e8', self.records('euw4-v6e8', suite.SMOKE_IDS))))

  def test_an_unreadable_or_foreign_ledger_offers_only_smoke(self):
    smoke_b = self.records('use5b-v6e8', suite.SMOKE_IDS[:2])
    d = suite.run_dir_of(suite.PEERS['use5-v5p16']['manifest_sha'])
    d.mkdir(parents=True, exist_ok=True)
    (d / 'supervisor-state.json').write_text('{half')
    self.assertEqual(self.ids('use5b-v6e8', smoke_b), list(suite.SMOKE_IDS[2:]))
    self.assertFalse(suite.complete(smoke_b))
    self.assertIn('unreadable', suite.ledger_status(smoke_b)['problem'])
    europe = self.records('euw4-v6e8', ['gen-chart-p00of16'])                 # a europe record in a us-east5 site's state
    self.save('use5-v5p16', europe)
    self.assertEqual(self.ids('use5b-v6e8', smoke_b), list(suite.SMOKE_IDS[2:]))
    self.assertIn('outside its outputs', suite.ledger_status(smoke_b)['problem'])

  def test_a_job_collected_or_running_at_two_sites_stops_shared_work(self):
    smoke_b = self.records('use5b-v6e8', suite.SMOKE_IDS)
    one = self.records('use5-v5p16', ['gen-chart-p00of16'])
    self.save('use5-v5p16', one)
    mine_too = dict(smoke_b, **self.records('use5b-v6e8', ['gen-chart-p00of16']))    # the same part collected here as well
    self.assertEqual(self.ids('use5b-v6e8', mine_too), [])                          # every smoke done; nothing shared offered
    self.assertIn('two sites', suite.ledger_status(mine_too)['problem'])
    self.assertFalse(suite.complete(mine_too))
    self.save('use5b-v6e8', mine_too)
    self.assertIn('collected at two sites', suite.stop_reason())                    # a blocker, whichever record won the merge
    # collected at one site and running at another, or running at two
    self.save('use5b-v6e8', smoke_b)
    self.assertEqual(self.ids('use5b-v6e8', smoke_b, busy={'gen-chart-p00of16'}), [])
    self.save('use5-v5p16', {}, outstanding=['gen-chart-p01of16'])
    self.assertEqual(self.ids('use5b-v6e8', smoke_b, busy={'gen-chart-p01of16'}), [])
    # a held job (worker not known stopped) is outstanding for the other sites
    self.save('use5-v5p16', {}, placements={'p': dict(phase='CLOSING', groups={}, held={'gen-single-p05of64': dict(group=0)})})
    self.assertNotIn('gen-single-p05of64', self.ids('use5b-v6e8', smoke_b))

  def test_own_outstanding_duplicate_completes_nothing_and_europe_keeps_its_order(self):
    ids = lambda a: [suite.gen_id(a, k) for k in range(suite.PARTS[a])]  # noqa: E731
    a = dict(self.records('use5-v5p16', suite.SMOKE_IDS, session='a1'), **self.records('use5-v5p16', [i for a_ in suite.AREAS for i in ids(a_)], session='a1'))
    for area in suite.AREAS:
      a.update(self.records('use5-v5p16', [suite.score_id(area)], session='a1', score_inputs=a))
    self.save('use5-v5p16', a)
    smoke_b = self.records('use5b-v6e8', suite.SMOKE_IDS)
    self.assertTrue(suite.complete(smoke_b))
    self.assertFalse(suite.complete(smoke_b, {'gen-chart-p03of16'}))               # collected there, still outstanding here
    with self.assertRaisesRegex(ValueError, 'cannot be read'):
      suite.finalize_local(smoke_b, {'gen-chart-p03of16'})
    # europe with only its first two smoke jobs: ERQA's closed gate holds back every unheld area, single included
    self.save('use5-v5p16', {}, outstanding=['gen-chart-p00of16'])
    self.assertEqual(self.ids('euw4-v6e8', self.records('euw4-v6e8', suite.SMOKE_IDS[:2])), list(suite.SMOKE_IDS[2:]))

  def test_an_area_split_across_regions_is_a_blocker(self):
    self.save('euw4-v6e8', self.records('euw4-v6e8', ['gen-chart-p00of16']))
    self.save('use5-v5p16', self.records('use5-v5p16', ['gen-chart-p01of16']))
    self.at('use5b-v6e8')
    self.assertIn("['chart']", suite.stop_reason())

  def test_merged_final_names_each_benchmarks_site(self):
    ids = lambda a: [suite.gen_id(a, k) for k in range(suite.PARTS[a])]  # noqa: E731
    eu = dict(self.records('euw4-v6e8', suite.SMOKE_IDS, session='e1'), **self.records('euw4-v6e8', ids('chart') + ids('blink'), session='e1'))
    eu.update(self.records('euw4-v6e8', ['score-chart'], session='e1', score_inputs=eu))
    eu.update(self.records('euw4-v6e8', ['score-blink'], session='e1', score_inputs=eu))
    half = ids('single')[:32]
    a = dict(self.records('use5-v5p16', suite.SMOKE_IDS, session='a1'), **self.records('use5-v5p16', half + ids('erqa'), session='a1'))
    b = dict(self.records('use5b-v6e8', suite.SMOKE_IDS, session='b1'), **self.records('use5b-v6e8', ids('single')[32:], session='b1'))
    both = {**a, **b}
    a.update(self.records('use5-v5p16', ['score-erqa'], session='a1', score_inputs=both))
    b.update(self.records('use5b-v6e8', ['score-single'], session='b1', score_inputs=both))
    pl = lambda s, tpu, lay: {s: dict(tpu_name=tpu, resource_id=f'r-{s}', claimed_at=1.0, closed_at=2.0, layout=dict(name=lay), phase='CLOSED')}  # noqa: E731
    self.save('euw4-v6e8', eu, placements=pl('e1', 'rebecca-eu', 'tp4x2'))
    self.save('use5-v5p16', a, placements=pl('a1', 'rebecca-v5', 'tp4xhosts'))
    self.at('use5b-v6e8')
    self.assertFalse(suite.complete({}))                                      # its own records are still missing
    self.save('use5b-v6e8', b, placements=pl('b1', 'rebecca-b', 'tp8x1'))
    results = {}
    for site, own in (('use5b-v6e8', b), ('euw4-v6e8', eu), ('use5-v5p16', a)):
      self.at(site)
      self.assertTrue(suite.complete(own))
      results[site] = suite.finalize_local(own)
    r = results['use5b-v6e8']
    self.assertEqual({k: v['benchmarks'] for k, v in results.items()}['euw4-v6e8'], r['benchmarks'])   # the same merge at every site
    where = {b_: (v['site'], v['region']) for b_, v in r['benchmarks'].items()}
    self.assertEqual(where['chartqa'], ('euw4-v6e8', 'europe-west4'))
    self.assertEqual(where['blink'], ('euw4-v6e8', 'europe-west4'))
    self.assertEqual(where['erqa'], ('use5-v5p16', 'us-east5'))
    self.assertEqual(where['cv_bench'], ('use5b-v6e8', 'us-east5'))
    self.assertEqual(r['benchmarks']['cv_bench']['gen_sites'], {'use5-v5p16': 32, 'use5b-v6e8': 32})
    self.assertTrue(r['benchmarks']['cv_bench']['score_prefix'].startswith('gs://rebecca_east5/'))
    self.assertEqual(sorted(r['sites']), ['euw4-v6e8', 'use5-v5p16', 'use5b-v6e8'])
    self.assertEqual(r['sites']['use5-v5p16']['layouts'], {'a1': 'tp4xhosts'})
    self.assertEqual(r['sites']['euw4-v6e8']['layouts'], {'e1': 'tp4x2'})
    self.assertEqual(sorted(p['tpu'] for p in r['placements']), ['rebecca-b', 'rebecca-eu', 'rebecca-v5'])
    self.assertTrue(r['placement'].startswith('euw4-v6e8:tp4x2+use5-v5p16:tp4xhosts+use5b-v6e8:tp8x1'))
    self.assertEqual(r['sites']['use5b-v6e8']['layouts'], {'b1': 'tp8x1'})
    self.assertEqual(len(r['results_prefixes']), 2)
    line = suite.summary_line(r)
    self.assertIn('chartqa [euw4-v6e8]', line)
    self.assertIn('cv_bench [use5b-v6e8]', line)
    self.assertEqual(r['benchmarks']['erqa']['score_placement'], dict(session='a1', group=r['benchmarks']['erqa']['score_placement']['group'],
                                                                       tpu='rebecca-v5', resource_id='r-a1', layout='tp4xhosts'))
    self.at('use5b-v6e8')
    status = suite.ledger_status(b)
    self.assertEqual((status['done'], status['total'], status['scored']['single']), (94, 94, 'use5b-v6e8'))
    # the ledger's record of a part is no longer the attempt its score read: the merge refuses
    swapped = dict(b, **{ids('single')[40]: dict(b[ids('single')[40]], prefix=b[ids('single')[40]]['prefix'] + 'x')})
    with self.assertRaisesRegex(ValueError, 'the ledger holds'):
      suite.finalize_local(swapped)


if __name__ == '__main__':
  unittest.main()
