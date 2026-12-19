"""Tests of the chart SFT auto-eval: the eval tasks and their merge (ceval_tasks.py), the scoring of a merged eval, the dev
images (dev_images.py), the watcher (auto_eval.py) and the multi-engine eval step (cserve.sh) end to end on two
stand-in workers. No TPU, no network, no bucket.

    python3 -m unittest -v test_chart_eval                (from this folder; the scoring cases are skipped without math-verify)
    uv run --offline --no-project --with 'math-verify[antlr4_9_3]==0.9.0' --with pyarrow --with jinja2 --with pillow \\
      python -m unittest -v test_chart_eval               (all of it)
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DEV = EXP / 'stage0-dev'
REPO = HERE.parents[3]
for p in (str(HERE), str(DEV), str(DEV / 'host'), str(REPO / 'data' / 'prompts')):
  if p not in sys.path:
    sys.path.insert(0, p)
import ceval_tasks as ct  # noqa: E402  pylint: disable=wrong-import-position
import auto_eval as ae  # noqa: E402  pylint: disable=wrong-import-position
import driver as d  # noqa: E402  pylint: disable=wrong-import-position

GS = 'gs' + '://'


def L(run, key6, update, group='chart-sft'):
  """The watcher's label of a checkpoint (auto_eval.label)."""
  return ae.label(run, group, key6, update)
try:
  import math_verify  # noqa: F401  pylint: disable=unused-import
  import pyarrow  # noqa: F401  pylint: disable=unused-import
  SCORING = True
except ImportError:
  SCORING = False
try:
  import pyarrow as pa
  import pyarrow.parquet as pq
except ImportError:
  pa = pq = None


def gen(task, text='The bars read 12.</think>\n<answer>\n\\boxed{12}\n</answer><eos>', **kw):
  row = dict(task, question='q', text=text, finish_reason='stop', stop_reason=None, completion_tokens=40, prompt_tokens=300,
             ended_with_eos=text.endswith('<eos>'))
  if task['kind'] == 'chartqa':
    row.update(type='human_test', answer='12')
  row.update(kw)
  return row


class TasksCase(unittest.TestCase):
  TYPES = ['human_test', 'augmented_test', None, 'human_test', 'augmented_test', 'test', 'human_test'] * 3
  IDS = [f'dev-{i}' for i in range(10)]

  def test_every_question_goes_to_exactly_one_worker(self):
    asked = ct.chartqa_indexes(self.TYPES)
    self.assertEqual(len(asked), 15)                                          # None and 'test' are never asked
    hosts = 4
    shares = [ct.tasks(self.TYPES, self.IDS, hosts, w) for w in range(hosts)]
    flat = [(t['kind'], t.get('index', t.get('id'))) for s in shares for t in s]
    self.assertEqual(len(flat), len(set(flat)))
    self.assertEqual(sorted(x for k, x in flat if k == 'chartqa'), asked)
    self.assertEqual(sorted(x for k, x in flat if k == 'dev'), sorted(self.IDS))
    sizes = [len(s) for s in shares]
    self.assertLessEqual(max(sizes) - min(sizes), 2)                         # balanced: k mod hosts within each set
    self.assertEqual(ct.dev_order(self.IDS), ct.dev_order(list(reversed(self.IDS))))   # independent of the file order
    with self.assertRaises(ValueError):
      ct.tasks(self.TYPES, self.IDS, 4, 4)
    with self.assertRaises(ValueError):
      ct.dev_order(['a', 'a'])

  def test_merge_takes_each_question_once_from_its_worker(self):
    hosts = 3
    shards = {w: [gen(t) for t in ct.tasks(self.TYPES, self.IDS, hosts, w)] for w in range(hosts)}
    chartqa, dev = ct.merge(shards, self.TYPES, self.IDS, hosts)
    self.assertEqual([r['index'] for r in chartqa], ct.chartqa_indexes(self.TYPES))
    self.assertEqual([r['id'] for r in dev], ct.dev_order(self.IDS))
    line = ct.dev_completion(dev[0])
    self.assertEqual(set(line), {'id', 'text', 'finish_reason', 'completion_tokens', 'ended_with_eos'})
    bad = {w: list(v) for w, v in shards.items()}
    bad[0] = bad[0][1:]
    with self.assertRaisesRegex(ValueError, 'without a generation'):
      ct.merge(bad, self.TYPES, self.IDS, hosts)
    bad = {w: list(v) for w, v in shards.items()}
    bad[1] = bad[1] + [bad[0][0]]
    with self.assertRaisesRegex(ValueError, 'twice|not given'):
      ct.merge(bad, self.TYPES, self.IDS, hosts)
    with self.assertRaisesRegex(ValueError, 'workers'):
      ct.merge({0: shards[0], 1: shards[1]}, self.TYPES, self.IDS, hosts)
    bad = {w: [dict(r) for r in v] for w, v in shards.items()}
    del bad[2][0]['text']
    with self.assertRaisesRegex(ValueError, 'without'):
      ct.merge(bad, self.TYPES, self.IDS, hosts)

  def test_unicode_line_breaks_inside_a_generation(self):
    # the visual protocol's review: U+2028, U+2029 and U+0085 inside a generation (written with ensure_ascii=False) must
    # not split its JSONL row: the merge and the score read with read_jsonl, which splits on '\n' only
    hosts, odd = 3, 'reads 12\u2028then\u0085more\u2029end'
    tmp = Path(tempfile.mkdtemp(prefix='ctjsonl-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    for w in range(hosts):
      rows = [gen(t, text=f'{odd}</think>\n<answer>\n\\boxed{{12}}\n</answer><eos>') for t in ct.tasks(self.TYPES, self.IDS, hosts, w)]
      (tmp / f'w{w}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    self.assertGreater(len((tmp / 'w0.jsonl').read_text(encoding='utf-8').splitlines()),
                       len(ct.read_jsonl(tmp / 'w0.jsonl')))                 # what str.splitlines would have done
    with mock.patch.object(ct, '_types_and_ids', lambda *a: (self.TYPES, self.IDS)), contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(ct.main(['ceval_tasks.py', 'merge', 'cq.parquet', 'dev.parquet', str(hosts), str(tmp), str(tmp / 'out')]), 0)
    chartqa, dev = ct.read_jsonl(tmp / 'out' / 'chartqa.jsonl'), ct.read_jsonl(tmp / 'out' / 'dev-completions.jsonl')
    self.assertEqual((len(chartqa), len(dev)), (len(ct.chartqa_indexes(self.TYPES)), len(self.IDS)))
    self.assertTrue(all(r['text'].startswith(odd) for r in chartqa + dev))
    # ceval_run.py reads its tasks the same way
    self.assertIn(".split('\\n')", (HERE / 'ceval_run.py').read_text())
    self.assertNotIn('.splitlines()', (HERE / 'ceval_run.py').read_text() + (HERE / 'ceval_tasks.py').read_text())

  def test_the_protocol_check(self):
    self.assertEqual(ct.CSERVE_PREFIXES, d.PKEY_FILES['cserve'])          # the worker's check covers the step's own files
    shas = {'chart/ceval_run.py': 'a' * 64, 'vero/x.py': 'b' * 64, 'snapshot.json': 'c' * 64, 'bundle/t.tgz': 'd' * 64,
            'host/common.sh': 'e' * 64, 'host/setup.sh': '9' * 64, d.PROTOCOL_NAME: 'f' * 64}
    common = dict(chartqa=dict(repo='r', revision='v', path='p', sha256='s'), split_env=dict(A='1'))
    recorded = dict(common, env_overridable=['S0_CHARTQA_SHA'])
    proto = dict(schema=ct.PROTOCOL_SCHEMA, files={n: dict(sha256=shas[n]) for n in ('chart/ceval_run.py', 'vero/x.py', 'snapshot.json')},
                 runtime_files={'bundle/t.tgz': dict(sha256='d' * 64)},
                 checkpoint_eval=dict(cserve_own_files=['chart/ceval_run.py', 'vero/x.py'], serve=dict(hbm=0.85), common_sh=recorded,
                                      cserve_inputs_sha256=ct.cserve_digest(shas, dict(hbm=0.85), recorded)))
    full = dict(max_num_seqs=16, hbm=0.85, dev_wait_s=10800)
    self.assertEqual(ct.protocol_problems(proto, shas, full, common), [])    # defaults filled in on both sides
    self.assertEqual(ct.protocol_problems(proto, shas, dict(hbm=0.85), common), [])
    for change, why in [(lambda s, p: s.update({'chart/ceval_run.py': '0' * 64}), 'sha256'),
                        (lambda s, p: s.update({'chart/new.py': '0' * 64}), 'staged but not in the protocol'),
                        (lambda s, p: s.pop('vero/x.py'), 'not staged'),
                        (lambda s, p: s.update({'bundle/extra.py': '0' * 64}), 'staged but not in the protocol'),
                        (lambda s, p: s.update({'snapshot.json': '0' * 64}), 'snapshot.json'),
                        (lambda s, p: s.update({'host/setup.sh': '0' * 64}), 'digest'),   # Codex c20261206-204803: setup.sh
                        (lambda s, p: p['checkpoint_eval'].update(serve=dict(hbm=0.9)), 'serve'),
                        (lambda s, p: p['checkpoint_eval'].update(serve=dict(hbm=0.85, dev_wait_s=600)), 'serve'),
                        (lambda s, p: p['checkpoint_eval']['common_sh'].update(split_env=dict(A='2')), 'split_env'),
                        (lambda s, p: p.update(schema='other'), 'schema')]:
      s, pr = dict(shas), json.loads(json.dumps(proto))
      change(s, pr)
      bad = ct.protocol_problems(pr, s, full, common)
      self.assertTrue(bad and why in ' '.join(bad), (why, bad))
    self.assertEqual(ct.manifest_shas(f"{'a' * 64}  chart/ceval_run.py\n{'b' * 64}  vero/x.py\n"),
                     {'chart/ceval_run.py': 'a' * 64, 'vero/x.py': 'b' * 64})
    # cserve.sh's defaults are the table's
    sh = (HERE / 'cserve.sh').read_text()
    self.assertEqual({k: (float if k == 'hbm' else int)(re.search(rf'^{v}=\$\{{S0_CSERVE_{v}:-([0-9.]+)\}}', sh, re.M).group(1))
                      for k, v in (('max_num_seqs', 'MAX_SEQS'), ('hbm', 'HBM'), ('dev_wait_s', 'DEV_WAIT_S'))}, ct.SERVE_DEFAULTS)
    self.assertEqual(set(ct.SERVE_DEFAULTS), set(d.PROFILE_SERVE))          # every serve field a profile may set
    # the driver runs the same check before it claims: the profile's serve setting and the staged host/common.sh's
    # ChartQA pin and chip split (Codex c20261206-204803)
    tmp = Path(tempfile.mkdtemp(prefix='ctproto-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    (tmp / 'p.json').write_text(json.dumps(proto))
    (tmp / 'common.sh').write_text('S0_CHARTQA_REPO=r\nS0_CHARTQA_REV=v\nS0_CHARTQA_FILE=p\nS0_CHARTQA_SHA=${S0_CHARTQA_SHA:-s}\n'
                                   'S0_SPLIT_ENV=(A=1)\n')
    prof = {'serve': dict(hbm=0.85), 'stage': {'chart/ceval_tasks.py': str(HERE / 'ceval_tasks.py')}}
    check = lambda s=shas, **kw: d.protocol_problems(s, kw.pop('prof', prof), protocol=tmp / 'p.json', common_sh=tmp / 'common.sh', **kw)  # noqa: E731
    self.assertEqual(check(), [])
    self.assertEqual(check(prof=dict(prof, serve=dict(hbm=0.85, dev_wait_s=10800))), [])   # a default written out
    self.assertTrue(check(dict(shas, **{'chart/ceval_run.py': '0' * 64})))
    (tmp / 'common.sh').write_text((tmp / 'common.sh').read_text().replace('(A=1)', '(A=2)'))
    self.assertIn('split_env', ' '.join(check()))                           # a stale split never costs a claim
    self.assertTrue(d.protocol_problems(shas, prof, protocol=tmp / 'missing.json'))   # unreadable: a problem, not a pass

  def test_the_protocol_check_hashes_as_the_builder_does(self):
    # the digest and the host/common.sh reading are eval/build_visual_protocol.py's (read here, never edited)
    spec = importlib.util.spec_from_file_location('bvp_readonly', HERE.parent / 'eval' / 'build_visual_protocol.py')
    bvp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bvp)
    shas = {'chart/ceval_run.py': 'a' * 64, 'vero/x.py': 'b' * 64, 'prompts/p.txt': '1' * 64, 'bundle/t.tgz': 'd' * 64,
            'host/setup.sh': '9' * 64, 'host/common.sh': 'e' * 64, 'snapshot.json': 'c' * 64, d.PROTOCOL_NAME: 'f' * 64}
    common = bvp.common_sh_settings(d.HERE / 'host' / 'common.sh')
    for serve in ({}, dict(hbm=0.85, max_num_seqs=16, dev_wait_s=10800)):
      self.assertEqual(ct.cserve_digest(shas, serve, common), bvp.cserve_inputs(shas, serve, common)[1])
    self.assertEqual(bvp.SERVING_SETUP, ct.SERVING_SETUP)
    self.assertEqual({k: common[k] for k in ('chartqa', 'split_env')}, ct.common_settings((d.HERE / 'host' / 'common.sh').read_text()))

  def test_result_tokens(self):
    cq = dict(total=2500, correct=2000, human=1250, human_correct=1100, augmented=1250, augmented_correct=900, truncated=12,
              format_valid=2400, mean_completion_tokens=812.4, accuracy=0.8, accuracy_se=0.008)
    dv = dict(rows=1000, correct=612, format_valid=950, correct_and_valid=600, truncated=7, mean_completion_tokens=701.2,
              accuracy=0.612, accuracy_se=0.0154, mean_reward=0.6796)
    self.assertEqual(ct.result_tokens(cq, dv),
                     ['dev=612/1000', 'dev_acc=61.2', 'dev_se=1.5', 'dev_valid=950/1000', 'dev_correct_valid=600', 'dev_trunc=7',
                      'dev_reward=0.6796', 'dev_tokens_mean=701', 'chartqa=2000/2500', 'chartqa_acc=80.0', 'chartqa_se=0.8',
                      'chartqa_human=1100/1250', 'chartqa_aug=900/1250', 'chartqa_valid=2400/2500', 'chartqa_trunc=12',
                      'chartqa_tokens_mean=812'])
    self.assertTrue(all(d.ENV_VALUE.fullmatch(t) for t in ct.result_tokens(cq, dv)))   # one token each


@unittest.skipUnless(SCORING, 'needs math-verify and pyarrow (see the module docstring)')
class ScoringCase(unittest.TestCase):
  def test_chartqa_and_dev_scores_of_a_merged_eval(self):
    rows = [gen(dict(kind='chartqa', index=0), answer='12'), gen(dict(kind='chartqa', index=1), answer='13', type='augmented_test'),
            gen(dict(kind='chartqa', index=2), text='no answer, cut at the limit', finish_reason='length', answer='5')]
    scored, summary = ct.score_chartqa(rows, DEV / 'vero', REPO / 'data' / 'prompts', 10.0)
    self.assertEqual((summary['total'], summary['correct'], summary['truncated'], summary['format_valid']), (3, 1, 1, 2))
    self.assertEqual([r['score']['correct'] for r in scored], [True, False, False])
    dev_rows = EXP / 'runs' / 'chart-sft' / 'dev-rows.parquet'
    if not dev_rows.is_file():
      self.skipTest('no runs/chart-sft/dev-rows.parquet here')
    dev = pq.read_table(dev_rows).to_pylist()
    tmp = Path(tempfile.mkdtemp(prefix='cevalscore-'))
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    # every dev row answered with its own gold answer in the shared format: all correct and format-valid
    comp = [ct.dev_completion(gen(dict(kind='dev', id=r['id']), text=f"ok</think>\n<answer>\n\\boxed{{{r['ground_truth']}}}\n</answer><eos>"))
            for r in dev]
    (tmp / 'c.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in comp))
    p = subprocess.run([sys.executable, '-I', str(HERE / 'dev_score.py'), str(dev_rows), str(tmp / 'c.jsonl'), str(tmp / 's.jsonl'),
                        '--prompts', str(REPO / 'data' / 'prompts'), '--summary', str(tmp / 'sum.json')],
                       capture_output=True, text=True, timeout=600, check=False)
    self.assertEqual(p.returncode, 0, p.stderr[-2000:])
    dsum = json.loads((tmp / 'sum.json').read_text())
    self.assertEqual(dsum['rows'], len(dev))
    self.assertGreaterEqual(dsum['correct'], int(0.98 * len(dev)))            # a gold answer can be one Vero's rule rejects
    self.assertEqual(dsum['format_valid'], len(dev))
    toks = ct.result_tokens(summary | dict(accuracy=1 / 3, accuracy_se=0.27), dsum)
    self.assertEqual(toks[0], f"dev={dsum['correct']}/{len(dev)}")


@unittest.skipIf(pq is None, 'needs pyarrow')
class DevImagesCase(unittest.TestCase):
  def test_build_checks_hashes_and_keeps_the_question_rule(self):
    import dev_images  # pylint: disable=import-outside-toplevel
    from PIL import Image  # pylint: disable=import-outside-toplevel
    builder = dev_images.load_builder(EXP / 'data' / 'build_sft_parquet.py')

    def png(color):
      buf = io.BytesIO()
      Image.new('RGB', (8, 6), color).save(buf, format='PNG')
      return buf.getvalue()
    imgs = {'b': png('red'), 'a': png('blue')}
    rows = [dict(id=i, prompt_text=f'What is {i}?' + builder.VERO_SUFFIX, vero_file='f', vero_row=n,
                 image_original_sha256=hashlib.sha256(imgs[i]).hexdigest()) for n, i in ((5, 'b'), (2, 'a'))]
    fetched = []
    out = dev_images.build(rows, builder, lambda r: (fetched.append(r['vero_row']), imgs[r['id']])[1])
    self.assertEqual([r['id'] for r in out], ['b', 'a'])                     # the dev file's order
    self.assertEqual(fetched, [2, 5])                                        # fetched in (file, row) order
    self.assertEqual(out[0]['question'], 'What is b?')
    with self.assertRaisesRegex(ValueError, 'sha256'):
      dev_images.build(rows, builder, lambda r: png('green'))
    with self.assertRaisesRegex(ValueError, 'suffix'):
      dev_images.build([dict(rows[0], prompt_text='no suffix')], builder, lambda r: imgs[r['id']])


class WatcherCase(unittest.TestCase):
  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='autoeval-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    self.train, self.base = self.tmp / 'train', self.tmp / 'eval'
    self.base.mkdir()
    for patch in (mock.patch.object(ae, 'BASE', self.base), mock.patch.object(ae, 'TRAIN_DIR', self.train)):
      patch.start()
      self.addCleanup(patch.stop)
    self.args = mock.Mock(max_concurrent=2, max_launches=3, max_waits=2, skip='', dry_run=False)
    self.launched, self.recovered, self.clock = [], [], 1.8e9

  def checkpoints(self, run, updates, key='0123456789ab', lr=1e-5, **extra):
    root = f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/{run}/psft/{key}/train/checkpoints'
    rec = dict(run=run, group='chart-sft', train_key=key, lr=lr, ckpt_root=root, mpu=1,
               committed={str(u): dict(update=u, step=u, path=f'{root}/{u}', seen='t') for u in updates}, **extra)
    path = self.train / run / 'checkpoints.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))

  def popen(self, e, out_dir, recover=False):
    (self.recovered if recover else self.launched).append(e['label'])
    out_dir.mkdir(parents=True, exist_ok=True)
    if not recover:
      (out_dir / 'profile.json').write_text(json.dumps(ae.eval_profile(e)))
    return mock.Mock(pid=4242, poll=lambda: 0)

  def tick(self, ledger, alive=lambda o: False, step=1000, waiting=lambda: False):
    self.clock += step                                       # each pass is later than the lock's grace period
    with mock.patch.object(ae.time, 'time', lambda: self.clock):
      ae.tick(ledger, self.args, popen=self.popen, alive=alive, train_dir=self.train, waiting=waiting)

  def finish(self, label, lines, claim=None):
    out = self.base / label
    out.mkdir(parents=True, exist_ok=True)
    (out / 'result.txt').write_text(''.join(l + '\n' for l in lines))
    (out / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=claim)))

  def test_each_checkpoint_gets_one_eval_and_its_outcome_is_settled(self):
    self.checkpoints('cs-lr1e-5', [482, 964])
    self.checkpoints('cs-lr3e-5', [482], key='ba9876543210', lr=3e-5)
    ledger = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(ledger, alive=lambda o: True)
    self.assertEqual(sorted(ledger.d), sorted([L('cs-lr1e-5', '012345', 482), L('cs-lr1e-5', '012345', 964),
                                               L('cs-lr3e-5', 'ba9876', 482)]))
    self.assertEqual(len(self.launched), 2)                                  # the concurrency limit
    self.assertEqual(sum(e['status'] == 'running' for e in ledger.d.values()), 2)
    # the per-eval profile is one the driver accepts, naming the training run's checkpoint
    first = self.launched[0]
    prof = d.check_profile(d.load_profile(self.base / first / 'profile.json'))
    self.assertEqual((prof['run'], prof['plan'], prof['eval']['update'], prof['eval']['ckpt']),
                     (f'ce-{first}', ['setup', 'pexport', 'cserve'], ledger.d[first]['update'], ledger.d[first]['ckpt']))
    # a restart of the watcher: nothing is launched twice while the drivers live
    again = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(again, alive=lambda o: True)
    self.assertEqual(len(self.launched), 2)
    # outcomes: done (results.txt gets the line), a real failure (never relaunched)
    a, b = self.launched
    self.finish(a, ['S0_DONE step=setup worker=0 workers=16',
                    'S0_DONE step=cserve dev=612/1000 dev_valid=950/1000 dev_trunc=7 chartqa=2000/2500 chartqa_acc=80.0 '
                    'visual_protocol=0a1b2c3d4e5f key=abc workers=16'])
    self.finish(b, ['S0_FAIL step=cserve reason=engine_oom detail=worker_3 worker=t1v-n-1-w-3'])
    self.tick(again)
    self.assertEqual((again.d[a]['status'], again.d[b]['status']), ('done', 'failed'))
    self.assertEqual((again.d[a]['visual_protocol'], again.d[b].get('visual_protocol')), ('0a1b2c3d4e5f', None))   # recorded
    results = (self.base / 'results.txt').read_text().splitlines()
    self.assertEqual(len(results), 1)
    self.assertTrue(results[0].startswith(f'EVAL label={a} train_run='))
    self.assertIn('dev=612/1000', results[0])
    self.assertNotIn('key=abc', results[0])
    # results.txt is rewritten from the ledger: a watcher restart (or a pass repeated after a crash) never repeats a line
    third = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(third, alive=lambda o: True)
    self.tick(third, alive=lambda o: True)
    self.assertEqual((self.base / 'results.txt').read_text().splitlines(), results)
    rows = ae.report(third)
    self.assertEqual(len(rows), 3)
    self.assertTrue(any('dev=612/1000' in r for r in rows))

  def test_failures_that_a_new_launch_may_get_past(self):
    self.checkpoints('cs-lr3e-5', [482], key='ba9876543210', lr=3e-5)
    ledger = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(ledger)
    label = L('cs-lr3e-5', 'ba9876', 482)
    # used-up infrastructure retries; a download whose in-place reruns ran out (infra=1, Codex 2026-12-06); no result at all
    for lines in (['S0_FAIL step=pexport reason=infrastructure_retries_exhausted by=driver retries=3'],
                  ['S0_FAIL step=cserve reason=model_download infra=1 detail=ReadTimeout worker=t1v-n-1-w-0 retries=3']):
      self.finish(label, lines)
      n = len(self.launched)
      self.tick(ledger)
      self.assertEqual(len(self.launched), n + 1, lines)
    self.finish(label, [])
    self.tick(ledger)
    self.assertEqual(ledger.d[label]['status'], 'failed')                    # the third launch was the last (max 3)
    self.assertEqual(len(self.launched), 3)

  def test_planned_checkpoints_no_record_named(self):
    # Codex c20261206-184847: a committed checkpoint whose record the index missed (a claim-end read that gave no answer)
    # is still evaluated: a planned checkpoint the training is past is queued once the training finished, or once the
    # index is unreconciled and the training is PLANNED_MARGIN updates past it; pexport's checks decide
    plan = [482, 964, 1446, 1926]
    labels = lambda: [c['label'][-6:] for c in ae.candidates(self.train)]  # noqa: E731
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=1000, reconciled=True)
    self.assertEqual(labels(), ['u00482'])                                   # the last read answered: nothing more
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=964 + ae.PLANNED_MARGIN - 1, reconciled=False)
    self.assertEqual(labels(), ['u00482'])                                   # not far enough past 964 yet
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=964 + ae.PLANNED_MARGIN, reconciled=False)
    self.assertEqual(labels(), ['u00482', 'u00964'])
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=1500)        # never read yet (no reconciled): unreconciled
    self.assertEqual(labels(), ['u00482', 'u00964', 'u01446'])
    # the plan's last update has no later progress to wait for (Codex c20261206-194652): queued once reached
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=1925, reconciled=False)
    self.assertEqual(labels(), ['u00482', 'u00964', 'u01446'])
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=1926, reconciled=False)
    self.assertEqual(labels(), ['u00482', 'u00964', 'u01446', 'u01926'])
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=1926, reconciled=True)
    self.assertEqual(labels(), ['u00482', 'u01926'])                         # the last update: whatever the read said
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=1925, reconciled=True)
    self.assertEqual(labels(), ['u00482'])
    self.checkpoints('cs-lr1e-5', [482], planned=plan, progress=1926, finished=True, reconciled=True)
    got = ae.candidates(self.train)
    self.assertEqual([(c['label'][-6:], c['recorded']) for c in got],
                     [('u00482', True), ('u00964', False), ('u01446', False), ('u01926', False)])
    self.assertEqual(got[-1]['ckpt'], got[0]['ckpt'].rsplit('/', 1)[0] + '/1926')   # the path a record would name
    self.checkpoints('cs-lr1e-5', [482], planned=[482, 'x'], progress=1926, finished=True)
    self.assertEqual(labels(), ['u00482'])                                   # a malformed plan: only the recorded ones

  def test_labels_and_the_plan_in_the_eval_profile(self):
    # Codex c20261206-193010: two groups' runs of one name and train key never share a label
    a, b = L('cs-lr1e-5', '012345', 482), L('cs-lr1e-5', '012345', 482, group='chart-sft-b')
    self.assertNotEqual(a, b)
    self.assertRegex(a, r'^cs-lr1e-5-[0-9a-f]{8}-012345-u00482$')
    self.assertNotEqual(L('cs-test', '012345', 482, group='chart-sft-26'), L('cs-test', '012345', 482, group='chart-sft-38'))
    # every run name the driver accepts (60 characters) gives a label whose eval run name fits (Codex c20261206-194652)
    for name in ('r' * 60, 'a' * 39, 'b' * 24 + 'x', 'b' * 24 + 'y'):
      self.assertLessEqual(len('ce-' + L(name, '012345', 9_999_999)), 60)
    self.assertNotEqual(L('b' * 24 + 'x', '012345', 482), L('b' * 24 + 'y', '012345', 482))   # one prefix, two runs
    # the training plan reaches pexport (eval.planned), for a checkpoint without its record (record=absent)
    self.checkpoints('cs-lr1e-5', [482], planned=[482, 964, 1446, 1926], progress=1926, finished=True)
    got = {c['update']: c for c in ae.candidates(self.train)}
    for u in (482, 964):
      prof = ae.eval_profile(got[u])
      self.assertEqual((prof['eval']['planned'], prof['eval']['mpu']), ('482/964/1446/1926', 1))
      path = self.tmp / f'p{u}.json'
      path.write_text(json.dumps(prof))
      checked = d.check_profile(d.load_profile(path))
      self.assertIn('S0_EVAL_PLANNED=482/964/1446/1926', d.profile_env(checked, mock.Mock(keys={})))
    self.checkpoints('cs-lr1e-5', [482])
    ev = ae.eval_profile(ae.candidates(self.train)[0])['eval']
    self.assertNotIn('planned', ev)                                         # no plan known: none passed
    self.assertEqual(ev['mpu'], 1)                                          # the step rule always is
    # step = update x mpu (Codex c20261206-194652): an eval naming another step for the update is refused
    wrong = dict(prof, eval=dict(prof['eval'], update=482, step=964, ckpt=prof['eval']['ckpt'].rsplit('/', 1)[0] + '/964'))
    (self.tmp / 'wrong.json').write_text(json.dumps(wrong))
    with self.assertRaises(ValueError):
      d.check_profile(d.load_profile(self.tmp / 'wrong.json'))
    nompu = dict(prof, eval={k: v for k, v in prof['eval'].items() if k != 'mpu'})
    (self.tmp / 'nompu.json').write_text(json.dumps(nompu))
    with self.assertRaises(ValueError):
      d.check_profile(d.load_profile(self.tmp / 'nompu.json'))             # a plan without the step rule
    bad = dict(prof, eval=dict(prof['eval'], planned='482/964', update=1926, step=1926,
                               ckpt=prof['eval']['ckpt'].rsplit('/', 1)[0] + '/1926'))
    (self.tmp / 'bad.json').write_text(json.dumps(bad))
    with self.assertRaises(ValueError):
      d.check_profile(d.load_profile(self.tmp / 'bad.json'))               # the eval's update must be in the plan

  def test_not_yet_and_checkpoint_missing_are_retried_a_bounded_number_of_times(self):
    self.checkpoints('cs-lr1e-5', [482], planned=[482, 964], progress=964, finished=True)
    ledger = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(ledger)
    label = L('cs-lr1e-5', '012345', 964)
    self.assertIs(ledger.d[label]['recorded'], False)
    self.finish(label, ['S0_FAIL step=pexport reason=not_yet detail=no_record'])
    self.tick(ledger)
    self.assertEqual((ledger.d[label]['status'], ledger.d[label]['waits']), ('retry', 1))
    n = self.launched.count(label)
    self.tick(ledger, step=10)
    self.assertEqual(self.launched.count(label), n)                          # not before its wait
    self.tick(ledger, step=ae.WAIT_S)
    self.assertEqual(self.launched.count(label), n + 1)
    self.finish(label, ['S0_FAIL step=pexport reason=checkpoint_missing detail=x'])
    self.tick(ledger)
    self.assertEqual(ledger.d[label]['waits'], 2)
    self.tick(ledger, step=2 * ae.WAIT_S)
    self.assertEqual(self.launched.count(label), n + 2)
    self.finish(label, ['S0_FAIL step=pexport reason=not_yet detail=no_record'])
    self.tick(ledger)
    self.assertEqual(ledger.d[label]['status'], 'failed')                    # --max-waits 2 used up
    # waits never count against --max-launches (3 here): three launches so far, none of them a relaunch
    self.assertEqual((ledger.d[label]['launches'], ledger.d[label]['waits']), (3, 3))
    # a record names it later (it was queued from the plan): queued once more
    self.checkpoints('cs-lr1e-5', [482, 964], planned=[482, 964], progress=964, finished=True)
    self.tick(ledger)
    self.assertEqual((ledger.d[label]['status'], ledger.d[label]['recorded']), ('running', True))
    self.assertEqual(self.launched.count(label), n + 3)
    # a not_yet of another step, or one marked infra=1, is not a wait
    self.finish(label, ['S0_FAIL step=pexport reason=checkpoint_list infra=1 detail=503'])
    self.tick(ledger)
    self.assertEqual(ledger.d[label]['status'], 'running')                   # relaunched at once (launch 4 - 3 waits < 3)
    self.finish(label, ['S0_FAIL step=cserve reason=not_yet detail=x'])
    self.tick(ledger)
    self.assertEqual(ledger.d[label]['status'], 'failed')

  def test_a_stuck_eval_is_recovered_and_frees_its_place(self):
    # a controller reboot while two drivers held claims: their locks are gone, their claims still open in state.json
    self.checkpoints('cs-lr1e-5', [482, 964, 1446])
    ledger = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(ledger, alive=lambda o: True)
    a, b = self.launched
    claim = dict(name='vero-s0-x', phase='started')
    self.finish(a, [], claim=claim)
    self.finish(b, [], claim=claim)
    self.tick(ledger)
    self.assertEqual((ledger.d[a]['status'], ledger.d[b]['status']), ('stuck', 'stuck'))
    self.assertEqual(len(self.launched), 2)                                  # their places stay taken while the claims are open
    self.tick(ledger, step=ae.RECOVER_S + 1)
    self.assertEqual(sorted(self.recovered), sorted([a, b]))                 # each driver back with --recover-only
    self.assertEqual({ledger.d[a]['status'], ledger.d[b]['status']}, {'recovering'})
    # a's recovery ends its claim (Jobman had closed it, or it was released); b's cannot (it needs a person)
    self.finish(a, [], claim=None)
    self.tick(ledger)
    self.assertEqual((ledger.d[a]['status'], ledger.d[b]['status']), ('running', 'stuck'))
    self.assertEqual(self.launched.count(a), 2)                              # relaunched to finish its eval
    self.assertNotIn(L('cs-lr1e-5', '012345', 1446), self.launched)               # b still holds its place
    self.tick(ledger, step=10)
    self.assertEqual(self.recovered.count(b), 1)                             # tried again only after its back-off
    self.tick(ledger, step=2 * ae.RECOVER_S)
    self.assertEqual(self.recovered.count(b), 2)
    self.assertEqual(ledger.d[b]['recoveries'], 2)
    # someone closed b's claim by hand: the place is freed, b is relaunched, the third checkpoint waits for a place
    self.finish(b, [], claim=None)
    self.tick(ledger)
    self.assertEqual(ledger.d[b]['status'], 'running')

  def test_a_repaired_checkpoint_replaces_its_row(self):
    # Codex c20261206-203202: the index names another step for a label's update (the claim-end read repaired it)
    root = f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/cs-lr1e-5/psft/0123456789ab/train/checkpoints'
    path = self.train / 'cs-lr1e-5' / 'checkpoints.json'
    path.parent.mkdir(parents=True)
    rec = dict(run='cs-lr1e-5', group='chart-sft', train_key='0123456789ab', lr=1e-5, ckpt_root=root, mpu=2,
               committed={'482': dict(update=482, step=964, path=f'{root}/964')})
    path.write_text(json.dumps(rec))
    ledger = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(ledger, alive=lambda o: True)
    label = L('cs-lr1e-5', '012345', 482)
    self.assertEqual((ledger.d[label]['step'], ledger.d[label]['status']), (964, 'running'))
    path.write_text(json.dumps(dict(rec, mpu=1, committed={'482': dict(update=482, step=482, path=f'{root}/482')})))
    self.tick(ledger, alive=lambda o: True)
    self.assertEqual(ledger.d[label]['step'], 964)                          # its driver still runs: replaced once it ends
    self.finish(label, ['S0_FAIL step=pexport reason=checkpoint_record detail=step_964'])
    self.tick(ledger)                                                       # settled (failed), then replaced and queued
    self.assertEqual((ledger.d[label]['step'], ledger.d[label]['ckpt'], ledger.d[label]['status']), (482, f'{root}/482', 'running'))
    self.assertEqual(ledger.d[label]['replaced']['ckpt'], f'{root}/964')
    self.assertEqual(self.launched.count(label), 2)
    # a done row keeps its result (logged once)
    self.finish(label, ['S0_DONE step=cserve dev=1/1 chartqa=1/1 visual_protocol=0a1b2c3d4e5f key=abc'])
    self.tick(ledger)
    path.write_text(json.dumps(dict(rec, mpu=2, committed={'482': dict(update=482, step=964, path=f'{root}/964')})))
    self.tick(ledger)
    self.tick(ledger)
    self.assertEqual((ledger.d[label]['status'], ledger.d[label]['step']), ('done', 482))
    self.assertEqual((self.base / 'auto.log').read_text().count('the result is kept'), 1)
    # protocol_stale: failed at once and logged as an ALERT
    self.checkpoints('cs-lr3e-5', [482], key='ba9876543210', lr=3e-5)
    self.tick(ledger)
    other = L('cs-lr3e-5', 'ba9876', 482)
    self.finish(other, ['S0_FAIL step=cserve reason=protocol_stale detail=x by=driver'])
    self.tick(ledger)
    self.assertEqual(ledger.d[other]['status'], 'failed')
    self.assertIn(f'ALERT FAILED {other}', (self.base / 'auto.log').read_text())

  def test_a_result_txt_with_invalid_utf8_is_read(self):
    out = self.base / 'x'
    out.mkdir()
    (out / 'result.txt').write_bytes(b'S0_DONE step=setup \xff\xfe\nS0_FAIL step=cserve reason=engine_oom detail=\xc3(\n')
    kind, line = ae.outcome(out)
    self.assertEqual((kind, (ae.parse(line) or {}).get('reason')), ('fail', 'engine_oom'))

  def test_launch_limit_and_label_conflicts(self):
    self.checkpoints('cs-lr5e-6', [482], lr=5e-6)
    ledger = ae.Ledger(self.base / 'auto-ledger.json')
    self.args.max_launches = 1
    self.tick(ledger)
    label = L('cs-lr5e-6', '012345', 482)
    self.finish(label, [])
    self.tick(ledger)
    self.assertEqual(ledger.d[label]['status'], 'failed')                    # no result after its only launch
    # another training prefix of the same run (another train key) is another checkpoint: its own label and eval
    self.checkpoints('cs-lr5e-6', [482], key='ffffffffffff', lr=5e-6)
    self.tick(ledger)
    self.assertIn(L('cs-lr5e-6', 'ffffff', 482), ledger.d)
    self.assertEqual(ledger.d[label]['train_key'], '0123456789ab')
    (self.train / 'broken').mkdir()
    (self.train / 'broken' / 'checkpoints.json').write_text('{not json')
    self.assertEqual([c['label'] for c in ae.candidates(self.train)], [L('cs-lr5e-6', 'ffffff', 482)])

  def test_no_new_eval_while_rl_zero_waits(self):
    # user 2026-12-07 'rl-zero should come ahead of Vero'
    self.checkpoints('cs-lr1e-5', [482])
    ledger = ae.Ledger(self.base / 'auto-ledger.json')
    self.tick(ledger, waiting=lambda: True)
    self.assertEqual((self.launched, ledger.d[L('cs-lr1e-5', '012345', 482)]['status']), ([], 'pending'))
    self.assertIn('yielding to OLMicro RL-Zero', (self.base / 'auto.log').read_text())
    self.tick(ledger, waiting=lambda: False)
    self.assertEqual(self.launched, [L('cs-lr1e-5', '012345', 482)])
    # a stuck eval's recovery (it claims nothing) is not held back by the yield
    self.finish(L('cs-lr1e-5', '012345', 482), [], claim=dict(name='vero-s0-x', phase='started'))
    self.tick(ledger, waiting=lambda: True)
    self.tick(ledger, waiting=lambda: True, step=ae.RECOVER_S + 1)
    self.assertEqual(self.recovered, [L('cs-lr1e-5', '012345', 482)])
    # the real check uses the driver's own yield (no RL-Zero driver runs on this machine under these test paths)
    with mock.patch.object(d.pd, 'AN', self.tmp / 'analysis'):
      self.assertFalse(ae.rl_zero_waiting())
      with mock.patch.object(d, 'rl_driver_out', side_effect=lambda pid: os.path.realpath(self.tmp / 'analysis' / d.YIELD_TO[0])):
        self.assertTrue(ae.rl_zero_waiting())                               # live, no state.json yet: waiting

  def test_a_file_that_mixes_train_keys_yields_no_candidate(self):
    self.checkpoints('cs-lr1e-5', [482, 964])
    path = self.train / 'cs-lr1e-5' / 'checkpoints.json'
    rec = json.loads(path.read_text())
    rec['committed']['964']['path'] = rec['committed']['964']['path'].replace('/0123456789ab/', '/ffffffffffff/')
    path.write_text(json.dumps(rec))
    self.assertEqual(ae.candidates(self.train), [])
    rec = json.loads(path.read_text())
    rec['committed']['964']['path'] = rec['committed']['964']['path'].replace('/ffffffffffff/', '/0123456789ab/')
    rec['train_key'] = 'ffffffffffff'                                       # the file's key is not its root's
    path.write_text(json.dumps(rec))
    self.assertEqual(ae.candidates(self.train), [])
    self.assertIn('is not run cs-lr1e-5 train key ffffffffffff', (self.base / 'auto.log').read_text())

  def test_the_watcher_reads_only_local_files(self):
    text = (HERE / 'auto_eval.py').read_text()
    self.assertNotIn('gcloud', text)
    self.assertNotIn('gsutil', text)
    self.assertIn("'--cap', 'inf', '--max-wait-h', 'inf'", text)
    self.assertIn("'--recover-only'", text)


# ---- cserve.sh on two stand-in workers -------------------------------------------------------------------------------------
CSERVE_PY = r'''
case " $* " in
  *math_verify*) exit 0;;
  *hf_hub_download*) mkdir -p "$(dirname "$7/$5")"; cp "$FAKE_CHARTQA_SRC" "$7/$5"; exit 0;;
  *"/chart/ceval_tasks.py score-chartqa "*)
    echo "$*" >> "$FAKE_PY_LOG"
    python3 - "$@" << 'PY'
import json, sys
a = sys.argv[1:]
rows = [json.loads(l) for l in open(a[3])]
s = dict(total=len(rows), correct=len(rows) - 1, human=len(rows) - 1, human_correct=len(rows) - 2, augmented=1, augmented_correct=1,
         truncated=0, format_valid=len(rows), mean_completion_tokens=40.0, accuracy=(len(rows) - 1) / len(rows), accuracy_se=0.1,
         tokens=['acc=x'])
open(a[7] + '.summary.json', 'w').write(json.dumps(s)); open(a[7] + '.scored.jsonl', 'w').write('')
print('acc=x')
PY
    exit $?;;
  *"/chart/dev_score.py "*)
    echo "$*" >> "$FAKE_PY_LOG"
    python3 - "$@" << 'PY'
import json, sys
a = sys.argv[1:]
n = sum(1 for _ in open(a[3]))
s = dict(rows=n, correct=n - 1, format_valid=n, correct_and_valid=n - 1, truncated=0, mean_completion_tokens=40.0,
         accuracy=(n - 1) / n, accuracy_se=0.1, mean_reward=0.9)
open(a[a.index('--summary') + 1], 'w').write(json.dumps(s)); open(a[4], 'w').write('')
print(json.dumps(s))
PY
    exit $?;;
  *"/chart/ceval_tasks.py "*) exec python3 "$@";;
  *"/chart/dev_images.py "*)
    echo "$*" >> "$FAKE_PY_LOG"
    python3 - "$@" << 'PY'
import hashlib, json, os, sys
import pyarrow as pa, pyarrow.parquet as pq
a = sys.argv[1:]
dev, out = a[2], a[4]
os.makedirs(out, exist_ok=True)
ids = pq.read_table(dev, columns=['id']).column('id').to_pylist()
pq.write_table(pa.table({'id': ids, 'question': [f'q {i}' for i in ids], 'image': [{'bytes': b'png', 'path': None} for _ in ids]}),
               f'{out}/dev-images.parquet')
sha = hashlib.sha256(open(f'{out}/dev-images.parquet', 'rb').read()).hexdigest()
json.dump(dict(rows=len(ids), parquet_sha256=sha), open(f'{out}/report.json', 'w'))
PY
    exit $?;;
  *"/chart/ceval_run.py "*)
    echo "$*" >> "$FAKE_PY_LOG"
    if [ -n "${FAKE_ENGINE_OOM:-}" ]; then echo "ValueError: total_hbm_used_gb=40.1 exceeds total_hbm_limit_cap_gb=26.5"; exit 1; fi
    python3 - "$@" << 'PY'
import json, os, sys, time
a = sys.argv[1:]
opt = {a[i]: a[i + 1] for i in range(2, len(a) - 1, 2) if a[i].startswith('--')}
tasks = [json.loads(l) for l in open(opt['--tasks'])]
rows = []
text = 'read</think>\n<answer>\n\\boxed{1}\n</answer><eos>'
for t in tasks:
    if t['kind'] == 'dev':
        t0 = time.time()
        while not os.path.exists(opt['--dev-ready']):
            if os.path.exists(opt['--dev-failed']) or time.time() - t0 > 60:
                print('SERVE_FAIL dev_images_missing'); sys.exit(7)
            time.sleep(0.2)
    row = dict(t, question='q', text=text, finish_reason='stop', stop_reason=None, completion_tokens=7, prompt_tokens=300,
               ended_with_eos=True)
    if t['kind'] == 'chartqa':
        row.update(type='human_test', answer='1')
    rows.append(row)
os.makedirs(opt['--out'], exist_ok=True)
open(opt['--out'] + '/generations.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
json.dump(dict(generate_seconds=12.5), open(opt['--out'] + '/meta.json', 'w'))
print(f"SERVE chartqa={sum(t['kind'] == 'chartqa' for t in tasks)} dev={sum(t['kind'] == 'dev' for t in tasks)} tokens={7 * len(rows)}")
PY
    exit $?;;
esac
'''


def glob_gcloud(t0):
  """test_stage0's stand-in gcloud, whose cp also takes an object pattern such as .../weights/*.safetensors."""
  old = 'case $s in gs://*/\\*) found=("$(loc "${s%/\\*}")"/*);;'
  assert old in t0.FAKE_GCLOUD
  return t0.FAKE_GCLOUD.replace(old, 'case $s in gs://*\\**) found=($(loc "$s"));;')


@unittest.skipIf(pq is None, 'needs pyarrow')
class CserveCase(unittest.TestCase):
  RUN = 'ce-cs-test-u00482'

  def setUp(self):
    import test_stage0 as t0  # pylint: disable=import-outside-toplevel
    self.t0 = t0
    self.tmp = Path(tempfile.mkdtemp(prefix='cserve-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    from PIL import Image  # pylint: disable=import-outside-toplevel
    imgs = []
    for color in ('red', 'blue', 'green', 'white'):
      buf = io.BytesIO()
      Image.new('RGB', (8, 6), color).save(buf, format='PNG')
      imgs.append(buf.getvalue())
    types = ['human_test', 'augmented_test', 'human_test', None, 'augmented_test', 'human_test']
    self.chartqa = self.tmp / 'chartqa.parquet'
    pq.write_table(pa.table({'type': types, 'question': [f'q{i}' for i in range(6)], 'answer': ['1'] * 6,
                             'image': [{'bytes': imgs[i % 4], 'path': None} for i in range(6)]}), self.chartqa)
    dev = self.tmp / 'dev-rows.parquet'
    pq.write_table(pa.table({'id': [f'dev-{i}' for i in range(5)]}), dev)
    self.mt_sha = t0.fake_bundle(self.tmp / 'bundle')
    ev = dict(label='cs-test-u00482', train_run='cs-test', train_group='chart-sft', train_key='0123456789ab', update=482, step=482,
              ckpt=f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/cs-test/psft/0123456789ab/train/checkpoints/482', lr=1e-5)
    path = self.tmp / 'e.json'
    path.write_text(json.dumps({'extends': str(HERE / 'profiles' / 'eval.json'), 'run': self.RUN, 'eval': ev,
                                'stage': {'rows/dev-rows.parquet': str(dev)}}))
    prof = d.check_profile(d.load_profile(path))
    # the visual protocol, naming exactly what is staged (the real eval/visual_protocol.json is rebuilt separately)
    import test_profile as tp  # pylint: disable=import-outside-toplevel
    cs = subprocess.run(['bash', '-c', f'S0_ROOT=/nonexistent S0_BUCKET=rebecca_central1 S0_RUN=x . "{d.HERE}/host/common.sh"; '
                         'printf "%s\\n" "$S0_CHARTQA_REPO" "$S0_CHARTQA_REV" "$S0_CHARTQA_FILE" "${S0_SPLIT_ENV[@]}"'],
                        capture_output=True, text=True, check=True).stdout.split('\n')
    common = dict(chartqa=dict(repo=cs[0], revision=cs[1], path=cs[2], sha256=hashlib.sha256(self.chartqa.read_bytes()).hexdigest()),
                  split_env=dict(w.split('=', 1) for w in cs[3:] if w))
    self.protocol = self.tmp / 'visual_protocol.json'
    self.protocol.write_text(json.dumps(tp.visual_protocol_for(d.stage_files(None, self.tmp / 'bundle', prof), prof['serve'], common)))
    with mock.patch.object(d, 'VISUAL_PROTOCOL', self.protocol):
      files = d.stage_files(None, self.tmp / 'bundle', prof)
    text, h, _ = d.manifest(files)
    self.home = self.tmp / 'home'
    self.staged = t0.unpack(d.build_stage(self.tmp / 'out', files, text, h), self.home / 'vero-s0' / 'files' / h)
    bin_dir = t0.write_scripts(self.tmp / 'bin', {
        'curl': 'echo "projects/1/zones/us-central1-b"', 'hostname': 'echo "${FAKE_HOST:-t1v-n-fake0002-w-0}"',
        'ls': 'if [ "$*" = /dev/vfio ]; then printf "%s\\n" 0 1 2 3; else exec /bin/ls "$@"; fi', 'gcloud': glob_gcloud(t0)})
    t0.write_scripts(self.tmp / 'py', {'python': CSERVE_PY + t0.FAKE_PYTHON})
    t0.write_scripts(self.home / '.local' / 'bin', {'uv': 'exit 0'})
    self.bucket = self.tmp / 'buckets' / 'rebecca_central1'
    self.pexport, self.cserve = '1111aaaa2222', '3333bbbb4444'
    prefix = f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft-eval/{self.RUN}'
    exp = self.bucket / d.EXP_NAME / 'chart-sft-eval' / self.RUN / 'pexport' / self.pexport
    for rel in ('a-x/trained/weights/model-00001.safetensors', 'a-x/trained/weights/model.safetensors.index.json',
                'a-x/trained/snapshot-files/config.json', 'a-x/trained/snapshot-files/tokenizer.json'):
      (exp / rel).parent.mkdir(parents=True, exist_ok=True)
      (exp / rel).write_text('x')
    (exp / 'EXPORT.json').write_text(json.dumps(dict(
        dir=f'{prefix}/pexport/{self.pexport}/a-x', checkpoint=ev['ckpt'], checkpoint_metadata_sha256='cd' * 32, tokens=[],
        models=dict(trained=dict(weights=f'{prefix}/pexport/{self.pexport}/a-x/trained/weights',
                                 files=f'{prefix}/pexport/{self.pexport}/a-x/trained/snapshot-files')))))
    self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(self.home), S0_RT_BASE=str(self.tmp / 'runtime'),
                    FAKE_PYTHON_SRC=str(self.tmp / 'py' / 'python'), FAKE_BUCKETS=str(self.tmp / 'buckets'), FAKE_CHARTQA_SRC=str(self.chartqa),
                    FAKE_PY_LOG=str(self.tmp / 'python.log'), S0_RUN=self.RUN, S0_BUCKET='rebecca_central1', S0_ACC='v6e-64',
                    S0_HOSTS='2', S0_CHIPS='8', S0_MT_SHA=self.mt_sha, S0_BASE_TAG='mt09e0f343078e', S0_RUN_GROUP='chart-sft-eval',
                    S0_CHARTQA_SHA=hashlib.sha256(self.chartqa.read_bytes()).hexdigest(), S0_SERVE_MODEL_GB='1', S0_CSERVE_POLL_S='1',
                    S0_STEP_KEY=self.cserve, S0_KEYS=f'pexport:{self.pexport}/cserve:{self.cserve}', S0_EVAL_LABEL=ev['label'],
                    S0_EVAL_TRAIN_RUN='cs-test', S0_EVAL_UPDATE='482', S0_EVAL_STEP='482', S0_EVAL_LR='1e-05')
    p = subprocess.run(['bash', str(self.staged / 's0_host.sh'), 'setup'], capture_output=True, text=True, timeout=120, check=False,
                       env=dict(self.env, S0_ROOT=str(self.home / 'vero-s0')))
    self.assertIn('S0_DONE step=setup', p.stdout, p.stdout + p.stderr)

  def launch(self, attempt, **extra):
    procs = []
    for w in (1, 0):
      env = dict(self.env, FAKE_HOST=f't1v-n-fake0002-w-{w}', S0_ROOT=str(self.home / f'vero-s0-w{w}' if w else self.home / 'vero-s0'),
                 S0_ATTEMPT=attempt, **extra)
      if w:   # worker 1 has the runtime too (its own root, the same venv)
        env['S0_RT_BASE'] = self.env['S0_RT_BASE']
      procs.append(subprocess.Popen(['bash', str(self.staged / 's0_host.sh'), 'cserve'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, env=env))
    outs = [p.communicate(timeout=180) for p in procs]
    return [d.parse_result(o[0].strip().splitlines()[-1]) for o in outs], outs

  def test_two_engines_one_eval(self):
    (w1, w0), outs = self.launch('att0000001')
    self.assertEqual((w1['status'], w1['role'], w1['chartqa'], w1['dev']), ('DONE', 'engine', '2', '2'), outs[0])
    self.assertEqual(w0['status'], 'DONE', outs[1])
    self.assertEqual((w0['dev'], w0['chartqa'], w0['label'], w0['update'], w0['lr'], w0['engines'], w0['key']),
                     ('4/5', '4/5', 'cs-test-u00482', '482', '1e-05', '2', self.cserve))
    self.assertEqual(w0['ckpt_meta_sha'], 'cd' * 32)
    root = self.bucket / d.EXP_NAME / 'chart-sft-eval' / self.RUN / 'cserve' / self.cserve
    self.assertEqual(sorted(p.name for p in (root / 'gen' / 'att0000001').iterdir()),
                     ['meta-w0.json', 'meta-w1.json', 'w0.jsonl', 'w1.jsonl'])
    rec = json.loads((root / 'EVAL.json').read_text())
    self.assertIn('dev=4/5', rec['tokens'])
    # the visual protocol the eval ran under: the staged eval/visual_protocol.json's sha256, computed on the worker
    protocol = hashlib.sha256(self.protocol.read_bytes()).hexdigest()
    self.assertEqual((w0['visual_protocol'], rec['visual_protocol_sha256']), (protocol[:12], protocol))
    self.assertIn(f'visual_protocol={protocol[:12]}', rec['tokens'])
    devs = list((self.bucket / d.EXP_NAME / 'chart-sft' / 'dev-images').glob('*/DEV.json'))
    self.assertEqual(len(devs), 1)                                           # built once, by worker 0
    log = (self.tmp / 'python.log').read_text()
    self.assertEqual(log.count('/chart/dev_images.py '), 1)
    self.assertEqual(log.count('/chart/dev_score.py '), 1)                   # worker 0 scores, in a process of its own
    # a later launch finds EVAL.json and does nothing
    (w1, w0), _ = self.launch('att0000002')
    self.assertEqual((w0['status'], w0['result'], w0['dev'], w1['result']), ('DONE', 'stored', '4/5', 'stored'))
    self.assertEqual((self.tmp / 'python.log').read_text().count('/chart/ceval_run.py '), 2)

  def test_a_stale_protocol_fails_before_any_engine(self):
    # Codex c20261206-203202: a protocol that does not name what is staged (here its serve setting) is never published
    staged = self.staged / d.PROTOCOL_NAME
    proto = json.loads(staged.read_text())
    proto['checkpoint_eval']['serve']['max_num_seqs'] = 8
    staged.write_text(json.dumps(proto))
    man = self.staged / 'MANIFEST.sha256'
    man.write_text(''.join(f'{hashlib.sha256(staged.read_bytes()).hexdigest()}  {d.PROTOCOL_NAME}\n' if l.endswith(f'  {d.PROTOCOL_NAME}')
                           else l + '\n' for l in man.read_text().split('\n') if l))
    (w1, w0), outs = self.launch('att0000009')
    self.assertEqual((w0['reason'], w1['reason']), ('protocol_stale', 'protocol_stale'), outs)
    self.assertNotIn('infra', w0)
    self.assertIn('serve', w0['detail'])
    log = self.tmp / 'python.log'
    self.assertFalse(log.exists() and '/chart/ceval_run.py ' in log.read_text())   # no engine started

  def test_an_engine_that_does_not_fit_fails_the_step(self):
    (w1, w0), outs = self.launch('att0000003', FAKE_ENGINE_OOM='1')
    self.assertEqual((w1['status'], w1['reason']), ('FAIL', 'engine_oom'), outs[0])
    self.assertNotIn('infra', w1)


if __name__ == '__main__':
  unittest.main()
