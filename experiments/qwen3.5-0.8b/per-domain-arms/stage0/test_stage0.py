"""CPU tests of the Qwen3.5-0.8B stage-0 code (no TPU, no network, no vLLM).

  cd experiments/qwen3.5-0.8b/per-domain-arms/stage0 && uv run --no-project --with 'math-verify[antlr4_9_3]==0.9.0' \
    --with sympy --with pyarrow --with jinja2 --with pillow --with 'tokenizers>=0.22,<1' --with rapidfuzz --with fuzzysearch \
    --with tqdm --with beautifulsoup4 --with playwright --with pyyaml --with huggingface_hub --with 'jax[cpu]' python -B -m unittest -v test_stage0
"""
import csv
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import images  # noqa: E402
import gate  # noqa: E402
import gen  # noqa: E402
import items as items_mod  # noqa: E402
import loops  # noqa: E402
import ocrtests  # noqa: E402
import prompts  # noqa: E402
import score  # noqa: E402
import splits  # noqa: E402

PROTOCOL = common.load_protocol()


class SplitTest(unittest.TestCase):
  def test_exact_sizes_disjoint_groups(self):
    items = [dict(id=f'i{k}', g=f'g{k // 3}') for k in range(3000)]
    s = common.split_groups('d', items, lambda it: it['g'], 500, 2000, 200)
    self.assertEqual((len(s['dev']), len(s['train']), len(s['subset'])), (500, 2000, 200))
    self.assertFalse(set(s['dev']) & set(s['train']))
    self.assertEqual(s['subset'], s['dev'][:200])
    g = {it['id']: it['g'] for it in items}
    self.assertFalse({g[i] for i in s['dev']} & {g[i] for i in s['train']})
    self.assertEqual(s, common.split_groups('d', list(reversed(items)), lambda it: it['g'], 500, 2000, 200))

  def test_too_small_and_duplicates(self):
    with self.assertRaises(ValueError):
      common.split_groups('d', [dict(id='a')], lambda it: it['id'], 5, 0, 1)
    with self.assertRaises(ValueError):
      common.split_groups('d', [dict(id='a'), dict(id='a')], lambda it: it['id'], 1, 0, 1)

  def test_olmocr_bench_subset_stratified(self):
    with tempfile.TemporaryDirectory() as d:
      files = []
      for name, n in (('a.jsonl', 700), ('b.jsonl', 300), ('c.jsonl', 403)):
        p = Path(d) / name
        common.write_jsonl(p, [dict(pdf=f'{name}-{k}.pdf', page=1, id=f'{name}{k}', type='present', text='x')
                               for k in range(n)])
        files.append(str(p))
      pick = splits.olmocr_bench_subset(files, 500)
      self.assertEqual(len(pick), 500)
      self.assertEqual(len({p for _, p in pick}), 500)
      by = {}
      for f, _ in pick:
        by[f] = by.get(f, 0) + 1
      self.assertEqual(by, {'a.jsonl': 249, 'b.jsonl': 107, 'c.jsonl': 144})

  def test_balanced_and_manifest(self):
    papers = [dict(id=f'p{k}', label='Accept' if k % 3 == 0 else 'Reject') for k in range(300)]
    b = splits.balanced('ps', papers, 100)
    lab = {p['id']: p['label'] for p in papers}
    self.assertEqual(sum(lab[i] == 'Accept' for i in b), 50)
    self.assertEqual(len(set(b)), 100)
    with self.assertRaises(ValueError):
      splits.balanced('ps', papers, 250)
    m = {'keys': {'k': {'release_name': 'iclr-x', 'release_split': 'test', 'columns': {}}}}
    self.assertEqual(splits._manifest_entry(m, 'k'), ['iclr-x', 'test'])
    for bad in ({'k': {'ref': ['n', 'test']}}, {'keys': {'k': {'release_name': 'x'}}}, {'keys': {}}):
      with self.assertRaises(ValueError):
        splits._manifest_entry(bad, 'k')


class LoopTest(unittest.TestCase):
  def test_detects_end_loops(self):
    rng = random.Random(0)
    head = [rng.randrange(1000) for _ in range(500)]
    span = [rng.randrange(1000) for _ in range(80)]
    self.assertEqual(loops.end_loop(head + span * 3), 80)
    self.assertEqual(loops.end_loop(head + [7] * 150), 50)
    self.assertIsNone(loops.end_loop(head + span * 2))
    self.assertIsNone(loops.end_loop(head + span * 3 + [1, 2, 3]))
    self.assertIsNone(loops.end_loop([rng.randrange(50000) for _ in range(8000)]))
    short = [rng.randrange(1000) for _ in range(20)]
    self.assertIsNone(loops.end_loop(head + short * 7))   # 140 tokens of a 20-token span: under 3 x 50
    self.assertIsNone(loops.end_loop(head + short * 8))   # 160 tokens: period 20 has no 50..53-token period
    self.assertEqual(loops.end_loop(head + short * 9), 60)  # 180 tokens: a 60-token span repeated 3 times


class PromptTest(unittest.TestCase):
  def test_render_text_both_modes(self):
    it = dict(content=prompts.math_content('1+1?'))
    self.assertEqual(prompts.render(it, True), '<|im_start|>user\n1+1?\n\nPlease reason step by step, and put your '
                     'final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n')
    self.assertTrue(prompts.render(it, False).endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'))

  def test_render_image_and_system(self):
    it = dict(system=prompts.PS_SYSTEM, content=prompts.image_question_content({'kind': 'x'}, 'Q?'))
    r = prompts.render(it, True)
    self.assertTrue(r.startswith('<|im_start|>system\nYou are an expert academic reviewer'))
    self.assertIn('<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Q?\nPlease reason', r)
    self.assertEqual(prompts.image_refs(it), [{'kind': 'x'}])

  def test_ps_vision_content(self):
    parts = prompts.ps_vision_content('Title\nAbstract\n<image><image>', [{'p': 0}, {'p': 1}])
    self.assertEqual([p['type'] for p in parts], ['text', 'image', 'image'])
    self.assertEqual(parts[0]['text'], prompts.PS_ICLR_PROMPT + 'Title\nAbstract\n')   # no separator (release rule)
    with self.assertRaises(ValueError):
      prompts.ps_vision_content('T <image>', [])

  def test_template_is_the_pinned_one(self):
    self.assertEqual(common.sha256_file(prompts.TEMPLATE_PATH), PROTOCOL['model']['files_sha256']['chat_template.jinja'])


def sample(text, finish='stop'):
  return dict(text=text, finish_reason=finish)


class ScoreTest(unittest.TestCase):
  def test_answer_part(self):
    self.assertEqual(score.answer_part('think more\n</think>\n\nThe answer is \\boxed{4}', True),
                     'The answer is \\boxed{4}')
    self.assertIsNone(score.answer_part('still thinking', True))
    self.assertEqual(score.answer_part('plain \\boxed{4}', False), 'plain \\boxed{4}')
    self.assertEqual(score.boxed_contents('\\boxed{\\frac{1}{2}} and \\boxed{x'), ['\\frac{1}{2}'])
    self.assertEqual(score.option_letter('\\text{(C)}', 4), 'C')
    self.assertIsNone(score.option_letter('E', 4))

  def test_math(self):
    it = dict(grade=dict(kind='math', answer='\\frac{1}{2}'))
    self.assertEqual(score.score_sample(it, sample('r</think>so \\boxed{0.5}'), True)['score'], 1.0)
    self.assertEqual(score.score_sample(it, sample('r</think>so \\boxed{3}'), True)['score'], 0.0)
    r = score.score_sample(it, sample('r</think>so \\boxed{0.5}', 'length'), True)
    self.assertEqual((r['score'], r['extracted']), (0.0, False))
    self.assertFalse(score.score_sample(it, sample('no close'), True)['extracted'])

  def test_letter_accept_reject(self):
    it = dict(grade=dict(kind='letter', answer='B', options=4))
    self.assertEqual(score.score_sample(it, sample('\\boxed{B}'), False)['score'], 1.0)
    it = dict(grade=dict(kind='accept_reject', label='Reject'))
    r = score.score_sample(it, sample('Outcome: \\boxed{reject}'), False)
    self.assertEqual((r['score'], r['pred']), (1.0, 'Reject'))
    self.assertFalse(score.score_sample(it, sample('Outcome: maybe'), False)['extracted'])

  def test_scp(self):
    it = dict(grade=dict(kind='scp', gold='84\\%', key='k', shard='s', row=1))
    self.assertEqual(score.score_sample(it, sample('x</think>\\boxed{84.1\\%}'), True)['score'], 1.0)
    self.assertEqual(score.score_sample(it, sample('x</think>\\boxed{12\\%}'), True)['score'], 0.0)

  def test_vero_and_chartqa(self):
    it = dict(grade=dict(kind='vero', ground_truth='analysis type', reward_type='string_match', tolerance=None))
    self.assertEqual(score.score_sample(it, sample('x</think>\\boxed{Analysis Type}'), True)['score'], 1.0)
    it = dict(grade=dict(kind='chartqa', answer='42', type='human_test'))
    self.assertEqual(score.score_sample(it, sample('x</think>\\boxed{43}'), True)['score'], 1.0)   # within 5%
    self.assertEqual(score.score_sample(it, sample('x</think>\\boxed{50}'), True)['score'], 0.0)


class OcrTest(unittest.TestCase):
  def test_tests_and_bench_score(self):
    with tempfile.TemporaryDirectory() as d:
      root = Path(d) / 'bench' / 'bench_data'
      common.write_jsonl(root / 'multi.jsonl', [
          dict(pdf='a.pdf', page=1, id='t1', type='present', text='Hello world'),
          dict(pdf='a.pdf', page=1, id='t2', type='absent', text='Footer 3'),
          dict(pdf='a.pdf', page=1, id='t3', type='order', before='Hello world', after='Goodbye')])
      it = dict(item_id='ocr/dev/a.pdf#1', grade=dict(kind='olmocr', page_id='a.pdf#1', tests_root='bench/bench_data',
                                                       tests_file='multi.jsonl'))
      tests = ocrtests.load(d, [it])
      key = score.ocr_key(it['grade'])
      self.assertEqual([g for g, _ in tests[key]], ['multi.jsonl'] * 3 + ['baseline'])
      good = '---\nprimary_language: en\nis_rotation_valid: true\nrotation_correction: 0\nis_table: false\n' \
             'is_diagram: false\n---\nHello world, and then some more text.\n\nGoodbye'
      r = score.score_sample(it, sample(good), False, tests)
      self.assertEqual(r['score'], 1.0)
      self.assertTrue(r['detail']['front_matter'])
      r2 = score.score_sample(it, sample('Goodbye. Hello world. Footer 3'), False, tests)
      by_id = {x.id: ok for (_, x), ok in zip(tests[key], r2['detail']['results'])}
      self.assertEqual(by_id, {'t1': True, 't2': False, 't3': False, 'a.pdf_baseline': True})
      headline, groups = ocrtests.bench_score({key: [r['detail']['results']] * 3 + [r2['detail']['results']]},
                                              {key: [g for g, _ in tests[key]]})
      self.assertEqual(groups, {'multi.jsonl': 1.0, 'baseline': 1.0})
      self.assertEqual(headline, 1.0)


class GateTest(unittest.TestCase):
  def _rows(self, item_ids, scores, finish='stop', loop=None, extracted=True, preds=None):
    rows = []
    for k, i in enumerate(item_ids):
      for s in range(4):
        rows.append(dict(item_id=i, score=scores[k], finish_reason=finish, loop_period=loop, extracted=extracted,
                         completion_tokens=100, pred=(preds or {}).get(i), detail=None))
    return rows

  def test_summary_gate_fallback(self):
    ids = [f'math/subset/{k}' for k in range(10)]
    by = {i: dict(grade=dict(kind='math')) for i in ids}
    good = gate.summarize(self._rows(ids, [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]), by)
    self.assertAlmostEqual(good['accuracy'], 0.2)
    looping = gate.summarize(self._rows(ids, [1] * 10, loop=60), by)
    summary = {'math|subset|thinking': looping, 'math|subset|nonthinking': good}
    th = json.loads(json.dumps(PROTOCOL)); th['gate'].update(decided_by_mode='thinking', fallback_mode=None)
    d = gate.decide(summary, th)   # a thinking run (user 2026-12-18): no fallback
    self.assertEqual((d['math']['passed'], d['math']['mode']), (False, None))
    nt = json.loads(json.dumps(th)); nt['gate']['decided_by_mode'] = 'nonthinking'   # the non-thinking run decides alone
    d = gate.decide(summary, nt)
    self.assertEqual((d['math']['passed'], d['math']['mode']), (True, 'nonthinking'))
    with_fb = json.loads(json.dumps(th)); with_fb['gate']['fallback_mode'] = 'nonthinking'
    d = gate.decide(summary, with_fb)
    self.assertEqual((d['math']['passed'], d['math']['mode']), (True, 'nonthinking'))
    self.assertFalse(d['math']['detail']['thinking']['checks']['loops'])
    low = gate.summarize(self._rows(ids, [0] * 9 + [0.5]), by)
    d = gate.decide({'math|subset|thinking': low, 'math|subset|nonthinking': low}, PROTOCOL)
    self.assertFalse(d['math']['passed'])

  def test_paperscorer_bar_and_auc(self):
    ids = [f'p{k}' for k in range(10)]
    by = {i: dict(grade=dict(kind='accept_reject', label='Accept' if k < 5 else 'Reject')) for k, i in enumerate(ids)}
    preds = {i: ('Accept' if k < 5 else 'Reject') for k, i in enumerate(ids)}
    s = gate.summarize(self._rows(ids, [1] * 6 + [0] * 4, preds=preds), by)
    self.assertEqual(s['auc'], 1.0)
    self.assertEqual(gate.gate_one(dict(s, accuracy=0.58), PROTOCOL, 'paperscorer_text')['checks']['accuracy'], False)
    self.assertAlmostEqual(gate.gate_one(s, PROTOCOL, 'paperscorer_text')['bar'], 0.6)
    self.assertEqual(gate.auc([0.5, 0.5], [True, False]), 0.5)


class FakeOut(SimpleNamespace):
  pass


class FakeEngine:
  def __init__(self):
    self.calls = []

  def generate(self, reqs, params, use_tqdm=False):
    self.calls.append((reqs, params))
    outs = []
    for r, p in zip(reqs, params):
      outs.append(FakeOut(prompt_token_ids=[1, 2, 3], outputs=[
          FakeOut(text=f'x</think>\\boxed{{{k}}}', finish_reason='stop', token_ids=list(range(10))) for k in range(p.n)]))
    return outs


class GenTest(unittest.TestCase):
  def test_run_resume_too_long_and_diagnostic(self):
    its = [dict(item_id='math/subset/a', domain='math', set='subset', content=prompts.math_content('q'), max_new_tokens=8,
                max_prompt_tokens=400, grade=dict(kind='math', answer='1')),
           dict(item_id='math/bench/b', domain='math', set='bench', content=prompts.math_content('q'), max_new_tokens=8,
                max_prompt_tokens=400, grade=dict(kind='math', answer='1')),
           dict(item_id='math/bench/c', domain='math', set='bench', content=prompts.math_content('q' * 500), max_new_tokens=8,
                max_prompt_tokens=400, grade=dict(kind='math', answer='1'))]
    eng = FakeEngine()
    sp = lambda mode, n, mx, eos: SimpleNamespace(n=n, max_tokens=mx, presence_penalty=mode['presence_penalty'])  # noqa
    plen = lambda text, ims: len(text)  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
      gen.run(its, ['thinking'], PROTOCOL, eng, lambda r: None, d, '0of1', plen, sp)
      rows = common.read_jsonl(Path(d) / 'gen-thinking-0of1.jsonl')
      self.assertEqual(len(rows), 12)
      self.assertEqual(sum(r['finish_reason'] == 'prompt_too_long' for r in rows), 4)
      n_calls = len(eng.calls)
      gen.run(its, ['thinking'], PROTOCOL, eng, lambda r: None, d, '0of1', plen, sp)
      self.assertEqual(len(eng.calls), n_calls)   # resumed: nothing left to do
      self.assertEqual(len(common.read_jsonl(Path(d) / 'gen-thinking-0of1.jsonl')), 12)


class ItemsTest(unittest.TestCase):
  def test_gpqa_items(self):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=['Record ID', 'Question', 'Correct Answer', 'Incorrect Answer 1',
                                        'Incorrect Answer 2', 'Incorrect Answer 3'])
    w.writeheader()
    for k in range(198):
      w.writerow({'Record ID': f'rec{k}', 'Question': f'Q{k}?', 'Correct Answer': 'right',
                  'Incorrect Answer 1': 'w1', 'Incorrect Answer 2': 'w2', 'Incorrect Answer 3': 'w 3\nx'})
    out = items_mod.gpqa_items(PROTOCOL, buf.getvalue().encode())
    self.assertEqual(len(out), 198)
    for it in out:
      text = it['content'][0]['text']
      self.assertIn(f"({it['grade']['answer']}) right", text)
      self.assertIn('w 3 x', text)
      self.assertTrue(text.endswith(prompts.MC_SUFFIX))
    self.assertEqual(out, items_mod.gpqa_items(PROTOCOL, buf.getvalue().encode()))

  def test_page_tokens(self):
    self.assertEqual(items_mod.page_tokens(320, 320, 1 << 20), 99)      # 10 x 10 blocks, minus the placeholder
    self.assertEqual(items_mod.page_tokens(128, 128, 1 << 20), 63)      # min_pixels 65536 -> 256 x 256
    self.assertLessEqual(items_mod.page_tokens(2000, 3000, 1 << 20), 1024)
    import images  # pylint: disable=import-outside-toplevel
    self.assertEqual(images.smart_resize(1000, 700), (992, 704))


class VendoredTest(unittest.TestCase):
  def test_third_party_hashes(self):
    for src in sorted((HERE / 'third_party').glob('*/SOURCE.json')):
      rec = json.loads(src.read_text())
      for name, sha in rec['files'].items():
        self.assertEqual(common.sha256_file(src.parent / name), sha, f'{src.parent.name}/{name}')


class GateMainTest(unittest.TestCase):
  def _setup(self, d):
    its = [dict(item_id=f'math/{st}/{k}', domain='math', set=st, id=str(k), content=prompts.math_content(f'q{k}'),
                grade=dict(kind='math', answer='2'), **items_mod._limits(PROTOCOL, 'math'))
           for st, cnt in (('subset', 200), ('bench', 500), ('dev', 30)) for k in range(cnt)]
    for st in ('subset', 'bench', 'dev'):
      common.write_jsonl(d / 'items' / f'math.{st}.jsonl', [it for it in its if it['set'] == st])
    gens = []
    for mode_name in ('thinking', 'nonthinking'):
      mode = PROTOCOL['modes'][mode_name]
      for it in its:
        if it['set'] == 'dev':
          continue   # stage 0 never generates dev items; the gate must not ask for them
        sig = gen.item_signature(it, mode_name, PROTOCOL, None)
        for s_ in range(4):
          text = ('r</think>' if mode['enable_thinking'] else '') + ('\\boxed{2}' if s_ < 3 else 'no')
          gens.append(dict(item_id=it['item_id'], mode=mode_name, sample=s_, text=text, finish_reason='stop',
                           completion_tokens=10, prompt_tokens=5, loop_period=None, sig=sig))
    return gens

  def _gate(self, d, *extra):
    from contextlib import redirect_stdout  # pylint: disable=import-outside-toplevel
    buf = io.StringIO()
    with redirect_stdout(buf):
      gate.main(['--items', str(d / 'items' / '*.jsonl'), '--gens', str(d / 'gen' / 'gen-*.jsonl'),
                 '--data', str(d), '--out', str(d / 'out'), '--modes', 'thinking,nonthinking', *extra])
    return json.loads(buf.getvalue().split('FINAL ', 1)[1])

  def test_end_to_end(self):
    with tempfile.TemporaryDirectory() as d:
      d = Path(d)
      gens = self._setup(d)
      common.write_jsonl(d / 'gen' / 'gen-all.jsonl', gens)
      self.assertEqual(self._gate(d, '--domains', 'math'), {'math': {'mode': None, 'passed': False}})  # 75% < 80%
      summary = json.loads((d / 'out' / 'summary.json').read_text())['summary']
      self.assertAlmostEqual(summary['math|subset|thinking']['accuracy'], 0.75)
      self.assertAlmostEqual(summary['math|subset|thinking']['extractable_rate'], 0.75)
      with self.assertRaises(ValueError):                       # the protocol's other domains are missing
        self._gate(d)
      for bad in (gens[:-1], [g for g in gens if g['mode'] == 'nonthinking'],
                  [dict(g, sig='other') if k == 0 else g for k, g in enumerate(gens)],
                  gens + [dict(gens[0], item_id='math/dev/0')]):
        common.write_jsonl(d / 'gen' / 'gen-all.jsonl', bad)
        with self.assertRaises(ValueError):
          self._gate(d, '--domains', 'math')


class ReviewFixesTest(unittest.TestCase):
  def test_boxes_and_extraction(self):
    self.assertIsNone(score.last_boxed('\\boxed{4} correction \\boxed{7'))
    self.assertEqual(score.last_boxed('\\boxed{4} then \\boxed{7}'), '7')
    it = dict(grade=dict(kind='math', answer='4'))
    self.assertFalse(score.score_sample(it, sample('x</think>\\boxed{}'), True)['extracted'])
    it = dict(grade=dict(kind='chartqa', answer='42', type='human_test'))
    r = score.score_sample(it, sample('x</think>The answer is 42'), True)
    self.assertEqual((r['score'] > 0, r['extracted']), (r['score'] > 0, r['score'] > 0 or r['pred'] is not None))

  def test_front_matter_yaml(self):
    self.assertEqual(score.front_matter_text('---\na: 1\n---\nBody'), (True, 'Body'))
    self.assertEqual(score.front_matter_text('---\na: [1\n---\nBody '), (False, '---\na: [1\n---\nBody'))

  def test_ocr_roots_and_errors(self):
    with tempfile.TemporaryDirectory() as d:
      for root, text in (('synth', 'Alpha'), ('bench', 'Beta')):
        common.write_jsonl(Path(d) / root / 't.jsonl', [dict(pdf='a.pdf', page=1, id=f'{root}1', type='present',
                                                             text=text)])
      its = [dict(item_id=f'ocr/x/{root}', grade=dict(kind='olmocr', page_id='a.pdf#1', tests_root=root,
                                                      tests_file='t.jsonl')) for root in ('synth', 'bench')]
      tests = ocrtests.load(d, its)
      self.assertEqual([x.id for _, x in tests[score.ocr_key(its[0]['grade'])]], ['synth1', 'a.pdf_baseline'])
      self.assertEqual([x.id for _, x in tests[score.ocr_key(its[1]['grade'])]], ['bench1', 'a.pdf_baseline'])

      class Boom:
        id, type = 'x', 'math'

        def run(self, _):
          raise OSError('no chromium')
      with self.assertRaises(RuntimeError):
        score.score_sample(its[0], sample('Alpha'), False, {score.ocr_key(its[0]['grade']): [('t.jsonl', Boom())]})

  def test_loop_with_eos_and_prompt_rate(self):
    rng = random.Random(1)
    span = [rng.randrange(1000) for _ in range(50)]
    ids = [rng.randrange(1000) for _ in range(100)] + span * 3 + [PROTOCOL['model']['eos_id']]
    self.assertIsNone(loops.end_loop(ids))
    self.assertEqual(loops.end_loop(ids[:-1]), 50)
    rows = [dict(item_id='i', score=0, finish_reason='prompt_too_long', loop_period=None, extracted=False,
                 completion_tokens=0, pred=None, detail=None)] * 4
    s_ = gate.summarize(rows, {'i': dict(grade=dict(kind='math'))})
    self.assertEqual((s_['cap_rate'], s_['prompt_too_long_rate']), (0.0, 1.0))
    self.assertFalse(gate.gate_one(dict(s_, accuracy=1.0, extractable_rate=1.0), PROTOCOL, 'math')['passed'])

  def test_resume_drops_partial_torn_and_stale(self):
    its = [dict(item_id=f'math/subset/{k}', domain='math', set='subset', content=prompts.math_content(f'q{k}'), max_new_tokens=8,
                max_prompt_tokens=400, grade=dict(kind='math', answer='1')) for k in range(3)]
    sp = lambda mode, n, mx, eos: SimpleNamespace(n=n, max_tokens=mx, presence_penalty=mode['presence_penalty'])  # noqa
    with tempfile.TemporaryDirectory() as d:
      eng = FakeEngine()
      gen.run(its, ['thinking'], PROTOCOL, eng, lambda r: None, d, '0of1', lambda t, i: 1, sp)
      path = Path(d) / 'gen-thinking-0of1.jsonl'
      lines = path.read_text().splitlines()
      rows = [json.loads(l) for l in lines]
      keep = [l for l, r in zip(lines, rows) if not (r['item_id'] == 'math/subset/1' and r['sample'] > 0)]
      stale = [json.dumps(dict(r, sig='old')) if r['item_id'] == 'math/subset/2' else l for l, r in
               zip(keep, [json.loads(x) for x in keep])]
      path.write_text('\n'.join(stale) + '\n{"item_id": "math/subs')
      eng2 = FakeEngine()
      gen.run(its, ['thinking'], PROTOCOL, eng2, lambda r: None, d, '0of1', lambda t, i: 1, sp)
      regenerated = sorted(r['prompt'][-80:] for r in eng2.calls[0][0])
      self.assertEqual(len(eng2.calls[0][0]), 2)   # item 1 (partial) and item 2 (stale signature)
      final = common.read_jsonl(path)
      self.assertEqual(len(final), 12)
      self.assertEqual(len({(r['item_id'], r['sample']) for r in final}), 12)
      self.assertTrue(regenerated)


class ResumeTest(unittest.TestCase):
  def test_other_items_kept_and_torn_utf8(self):
    with tempfile.TemporaryDirectory() as d:
      p = Path(d) / 'g.jsonl'
      rows = [dict(item_id='a', sample=k, sig='s1', text='é') for k in range(4)] + \
             [dict(item_id='b', sample=k, sig='s2', text='x') for k in range(2)]
      raw = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode() + \
          '{"item_id": "a", "text": "é'.encode()[:-1]
      p.write_bytes(raw)
      done = gen.resume(p, {'b': 's2'}, 4)              # this pass runs only b (partial): a is another pass's item
      self.assertEqual(done, set())
      kept = common.read_jsonl(p)
      self.assertEqual(sorted({r['item_id'] for r in kept}), ['a'])
      self.assertEqual(len(kept), 4)
      self.assertEqual(gen.resume(p, {'a': 's1'}, 4), {'a'})
      self.assertEqual(gen.resume(p, {'a': 'changed'}, 4), set())
      self.assertEqual(common.read_jsonl(p), [])


class InventoryTest(unittest.TestCase):
  def test_expected_inventory(self):
    inv = gate.expected_inventory(PROTOCOL, list(PROTOCOL['domains']))
    self.assertEqual(inv[('paperscorer_vision', 'bench')], 500)
    self.assertEqual(inv[('science', 'bench')], 198)
    self.assertEqual(inv[('ocr', 'subset')], 200)
    self.assertEqual(len(inv), 12)


class Round3Test(unittest.TestCase):
  def test_spaced_box_percent_and_final_only(self):
    self.assertEqual(score.last_boxed('a \\boxed {12} b'), '12')
    self.assertIsNone(score.last_boxed('\\boxed{}'))
    it = dict(grade=dict(kind='math', answer='37.5\\%'))
    r = score.score_sample(it, sample('x</think>\\boxed{37.5\\%}'), True)
    self.assertEqual((r['score'], r['extracted']), (1.0, True))
    it = dict(grade=dict(kind='chartqa', answer='42', type='human_test'))
    r = score.score_sample(it, sample('x</think><answer>\\boxed{42}</answer> correction: \\boxed{99}'), True)
    self.assertEqual((r['score'], r['pred']), (0.0, '99'))
    it = dict(grade=dict(kind='scp', gold='84\\%', key='k', shard='s', row=1))
    self.assertEqual(score.score_sample(it, sample('x</think>\\boxed {84\\%}'), True)['score'], 1.0)

  def test_ocr_unclosed_thinking_scores_nothing(self):
    class Absent:
      id, type = 'a', 'absent'

      def run(self, _):
        return True, ''
    it = dict(grade=dict(kind='olmocr', page_id='p#1', tests_root='r', tests_file='f'))
    r = score.score_sample(it, sample('still thinking', 'length'), True, {score.ocr_key(it['grade']): [('f', Absent())]})
    self.assertEqual((r['score'], r['detail']['results']), (0.0, [False]))


class Round4Test(unittest.TestCase):
  def test_empty_ocr_body_and_engine_prompt_count(self):
    class Absent:
      id, type = 'a', 'absent'

      def run(self, _):
        return True, ''
    it = dict(grade=dict(kind='olmocr', page_id='p#1', tests_root='r', tests_file='f'))
    t = {score.ocr_key(it['grade']): [('f', Absent())]}
    for text in ('reason</think>', 'reason</think>---\na: 1\n---\n'):
      self.assertEqual(score.score_sample(it, sample(text), True, t)['score'], 0.0)

  def test_model_marker(self):
    import fetch  # pylint: disable=import-outside-toplevel
    with tempfile.TemporaryDirectory() as d:
      d = Path(d)
      files = {}
      for n in PROTOCOL['model']['files_sha256']:
        (d / n).write_text('x')
      files = {n: common.sha256_file(d / n) for n in PROTOCOL['model']['files_sha256']}
      common.write_json(d / fetch.MODEL_MARKER, dict(repo=PROTOCOL['model']['repo'],
                                                     revision=PROTOCOL['model']['revision'], files=files))
      with self.assertRaises(SystemExit):   # the fake files are not the protocol pins
        fetch.verify_model(d, PROTOCOL)
      p = dict(PROTOCOL, model=dict(PROTOCOL['model'], files_sha256=files))
      fetch.verify_model(d, p)
      (d / 'generation_config.json').write_text('{}')
      with self.assertRaises(SystemExit):   # an extra file
        fetch.verify_model(d, p)


class Round5Test(unittest.TestCase):
  def test_front_matter_edge_cases(self):
    self.assertEqual(score.front_matter_text('---\n---\n'), (True, ''))
    self.assertEqual(score.front_matter_text('---\r\na: 1\r\n---\r\nBody'), (True, 'Body'))
    self.assertEqual(score.front_matter_text('---\n---text'), (False, '---\n---text'))
    self.assertEqual(score.front_matter_text('---\na: 1\n---'), (True, ''))
    self.assertEqual(score.front_matter_text('---\n---\nBody\n---\nMore'), (True, 'Body\n---\nMore'))
    self.assertEqual(score.front_matter_text('---\nd: 2026-02-30\n---\nBody')[0], False)

  def test_resolver_revision(self):
    import images  # pylint: disable=import-outside-toplevel
    r = images.Resolver('/nonexistent', PROTOCOL)
    self.assertEqual(r.ps_revision, '6b09d6e7d13318fbeb28a720f66faef8fe40253a')


class DriverTest(unittest.TestCase):
  def test_worker_lines_and_run_id(self):
    import driver  # pylint: disable=import-outside-toplevel
    out = '@@W host-a ACK t 0\n@@W host-b ACK t 1\n@@W host-b junk\nnoise'
    self.assertEqual(driver.worker_lines(out, 2, 'ACK '), {'host-a': 'ACK t 0', 'host-b': 'ACK t 1'})
    self.assertEqual(driver.worker_lines('x\nIDLE h', 1, 'IDLE '), {'w0': 'IDLE h'})
    self.assertEqual(driver.worker_lines('IDLE h\nBUSY', 1, 'IDLE '), {})
    with tempfile.TemporaryDirectory() as d:
      r1, t1 = driver.build_stage(d)
      r2, _ = driver.build_stage(d)
      self.assertEqual(r1, r2)
      import tarfile  # pylint: disable=import-outside-toplevel
      names = tarfile.open(t1).getnames()
      self.assertIn('per-domain-arms/stage0/run_stage0.sh', names)
      self.assertFalse(any('__pycache__' in n for n in names))


class CardSamplingTest(unittest.TestCase):
  def test_card_settings(self):
    ms = lambda m, d: common.mode_sampling(PROTOCOL, m, d)  # noqa: E731
    want = {('thinking', 'math'): (1.0, 0.95), ('thinking', 'charts'): (0.6, 0.95),
            ('nonthinking', 'science'): (1.0, 1.0), ('nonthinking', 'ocr'): (0.7, 0.8)}
    for (m, d), (t, p) in want.items():
      self.assertEqual((ms(m, d)['temperature'], ms(m, d)['top_p']), (t, p))
    self.assertEqual(set(PROTOCOL['modes']), {'thinking', 'nonthinking'})
    pres = {('thinking', 'math'): 1.5, ('thinking', 'charts'): 0.0, ('nonthinking', 'science'): 2.0,
            ('nonthinking', 'ocr'): 1.5}   # the card's, applied on TPU by tpu_presence.py
    for (m, d), p in pres.items():
      self.assertEqual(ms(m, d)['presence_penalty'], p)
    for m in PROTOCOL['modes']:
      for d in PROTOCOL['domains']:
        s_ = ms(m, d)
        self.assertEqual((s_['top_k'], s_['min_p'], s_['repetition_penalty']), (20, 0.0, 1.0))
    self.assertEqual((PROTOCOL['engine']['async_scheduling'], PROTOCOL['engine']['presence_patch']), (False, True))
    self.assertTrue(common.mode_applies(PROTOCOL, 'thinking', dict(domain='ocr', set='bench')))

  def test_engine_holds_every_item_cap(self):
    e = PROTOCOL['engine']
    for d in PROTOCOL['domains']:
      lim = items_mod._limits(PROTOCOL, d)
      self.assertLessEqual(lim['max_prompt_tokens'] + lim['max_new_tokens'], e['max_model_len'], d)

  def test_vl_item_gets_vl_sampling_in_gen(self):
    its = [dict(item_id='charts/subset/x', domain='charts', set='subset', content=prompts.math_content('q'),
                max_new_tokens=8, max_prompt_tokens=400, grade=dict(kind='chartqa', answer='1', type='human_test'))]
    eng = FakeEngine()
    sp = lambda s_, n, mx, eos: SimpleNamespace(n=n, max_tokens=mx, temperature=s_['temperature'])  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
      gen.run(its, ['thinking', 'nonthinking'], PROTOCOL, eng, lambda r: None, d, '0of1', lambda t, i: 1, sp)
      self.assertEqual([c[1][0].temperature for c in eng.calls], [0.6, 0.7])


class TpuPresenceTest(unittest.TestCase):
  """stage0/tpu_presence.py on CPU JAX: vLLM's presence rule, the batch bookkeeping, and the runner wrapper."""

  def setUp(self):
    try:
      import jax  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
      self.skipTest('jax not installed')
    import tpu_presence  # pylint: disable=import-outside-toplevel
    self.tp = tpu_presence

  def test_penalize_matches_vllm_rule(self):
    import numpy as np  # pylint: disable=import-outside-toplevel
    rng = np.random.default_rng(0)
    b, v = 4, 50
    logits = rng.normal(size=(b, v)).astype(np.float32)
    outs = [[3, 3, 7], [], [49, 0], [5]]
    pen = np.array([1.5, 2.0, 0.5, 0.0], dtype=np.float32)
    ids = np.full((b, 8), v, dtype=np.int32)
    for i, o in enumerate(outs):
      ids[i, :len(o)] = o
    got = np.asarray(self.tp.penalize(logits, ids, pen))
    want = logits.copy()   # vllm/v1/sample/ops/penalties.py: logits -= presence * (output_bin_counts > 0)
    for i, o in enumerate(outs):
      for t in set(o):
        want[i, t] -= pen[i]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)

  def test_bucket(self):
    self.assertEqual([self.tp.bucket(n) for n in (0, 1, 64, 65, 1000, 4096)], [64, 64, 64, 128, 1024, 4096])

  def _runner(self, pens, outs, async_sched=False, extra=None):
    import numpy as np  # pylint: disable=import-outside-toplevel
    n, maxlen = len(pens), 64
    ib = SimpleNamespace(num_reqs=n, req_ids=[f'r{i}' for i in range(n)] + [None],
                         token_ids_cpu=np.zeros((n + 1, maxlen), dtype=np.int32),
                         num_prompt_tokens=np.zeros(n + 1, dtype=np.int32),
                         num_tokens_no_spec=np.zeros(n + 1, dtype=np.int32))
    reqs = {}
    for i, (p, o) in enumerate(zip(pens, outs)):
      prompt = [11, 12, 13]
      ib.token_ids_cpu[i, :3] = prompt
      ib.token_ids_cpu[i, 3:3 + len(o)] = o
      ib.num_prompt_tokens[i] = 3
      ib.num_tokens_no_spec[i] = 3 + len(o)
      reqs[f'r{i}'] = SimpleNamespace(sampling_params=SimpleNamespace(presence_penalty=p, frequency_penalty=0.0,
                                                                      repetition_penalty=1.0, min_p=0.0, **(extra or {})))
    return SimpleNamespace(input_batch=ib, requests=reqs, scheduler_config=SimpleNamespace(async_scheduling=async_sched))

  def test_rows_and_ids(self):
    r = self._runner([0.0, 1.5], [[5, 6], [7, 7, 9]])
    pen, rows = self.tp.row_penalties(r, 4)
    self.assertEqual((list(pen), rows), ([0.0, 1.5, 0.0, 0.0], [1]))
    ids = self.tp.output_ids(r, 4, rows, 100)
    self.assertEqual(ids.shape, (4, 64))
    self.assertEqual(list(ids[1, :4]), [7, 7, 9, 100])   # generated tokens only, never the prompt (11, 12, 13)
    self.assertTrue((ids[0] == 100).all())
    self.assertEqual(self.tp.row_penalties(self._runner([0.0], [[1]]), 2), (None, []))
    with self.assertRaises(RuntimeError):
      self.tp.row_penalties(self._runner([1.0], [[1]], extra=dict()), 2) if False else self.tp.row_penalties(
          SimpleNamespace(input_batch=self._runner([1.0], [[1]]).input_batch,
                          requests={'r0': SimpleNamespace(sampling_params=SimpleNamespace(
                              presence_penalty=1.0, frequency_penalty=0.0, repetition_penalty=1.1, min_p=0.0))}), 2)

  def test_install_wraps_the_runner(self):
    import types  # pylint: disable=import-outside-toplevel
    import numpy as np  # pylint: disable=import-outside-toplevel

    class TPUModelRunner:   # the real signature of tpu-inference 0.35.0's _sample_from_logits (positional call)
      def _sample_from_logits(self, scheduler_output, attn_metadata, tpu_sampling_metadata, input_ids, hidden_states,
                              logits, aux_hidden_states, spec_decode_metadata, kv_connector_output,
                              logits_indices_selector=None, padded_num_reqs=None, expert_indices=None,
                              full_hidden_states=None, full_logits=None, req_ids_dp=None,
                              padded_num_scheduled_tokens_per_dp_rank=0):
        return logits
    mods = {'tpu_inference': types.ModuleType('tpu_inference'),
            'tpu_inference.runner': types.ModuleType('tpu_inference.runner'),
            'tpu_inference.runner.tpu_runner': types.ModuleType('tpu_inference.runner.tpu_runner')}
    mods['tpu_inference.runner.tpu_runner'].TPUModelRunner = TPUModelRunner
    mods['tpu_inference.runner'].tpu_runner = mods['tpu_inference.runner.tpu_runner']
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    self.tp._STATE.clear()
    try:
      self.tp.install()
      self.tp.install()   # idempotent
      fake = self._runner([2.0, 0.0], [[4, 4], [4]])
      runner = TPUModelRunner()
      runner.__dict__.update(input_batch=fake.input_batch, requests=fake.requests,
                             scheduler_config=fake.scheduler_config)
      logits = np.zeros((4, 10), dtype=np.float32)
      out = np.asarray(TPUModelRunner._sample_from_logits(runner, None, None, None, None, None, logits, None, None,
                                                          None, None, 4))
      self.assertEqual((out[0, 4], out[1, 4], out[0, 3]), (-2.0, 0.0, 0.0))
      self.assertEqual(self.tp.applied_steps(), 1)
      runner.scheduler_config = SimpleNamespace(async_scheduling=True)
      with self.assertRaises(RuntimeError):
        TPUModelRunner._sample_from_logits(runner, None, None, None, None, None, logits, None, None, None)
      runner.scheduler_config = SimpleNamespace(async_scheduling=False)
      with self.assertRaises(RuntimeError):   # speculative decoding
        TPUModelRunner._sample_from_logits(runner, None, None, None, None, None, logits, None, object(), None)
    finally:
      for k, v in saved.items():
        if v is None:
          sys.modules.pop(k, None)
        else:
          sys.modules[k] = v
      self.tp._STATE.clear()


class GridTest(unittest.TestCase):
  """protocol image.grid: images fitted to a few fixed grids (user 2026-12-18), exact token counts."""

  def test_grids_are_few_and_fixed_points(self):
    g = PROTOCOL['image']['grid']
    seen = set()
    for w in range(64, 3000, 37):
      for h in range(64, 3000, 41):
        cw, ch = images.capped_size(w, h, PROTOCOL['image']['max_pixels'])
        gw, gh = images.grid_size(cw, ch, g)
        self.assertEqual(images.smart_resize(gh, gw), (gh, gw))
        self.assertGreaterEqual(gw * gh, min(cw * ch, max(g['tiers_px'])) * 0.999 if cw * ch <= max(g['tiers_px']) else 0)
        seen.add((gw, gh))
    self.assertLessEqual(len(seen), len(g['tiers_px']) * len(g['aspects']))

  def test_to_grid_fits_and_centres(self):
    from PIL import Image  # pylint: disable=import-outside-toplevel
    g = PROTOCOL['image']['grid']
    im = Image.new('RGB', (800, 600), (0, 0, 0))
    out = images.to_grid(im, g)
    self.assertEqual(out.size, images.grid_size(800, 600, g))
    self.assertEqual(out.getpixel((out.size[0] // 2, out.size[1] // 2)), (0, 0, 0))
    tall = images.to_grid(Image.new('RGB', (100, 900), (0, 0, 0)), g)   # aspect 1:9 -> 1:3 grid, white sides
    self.assertEqual(tall.getpixel((0, tall.size[1] // 2)), (255, 255, 255))
    self.assertEqual(images.to_grid(im, None), im)

  def test_page_tokens_use_the_grid(self):
    import items  # pylint: disable=import-outside-toplevel
    g, mp = PROTOCOL['image']['grid'], PROTOCOL['image']['max_pixels']
    gw, gh = images.grid_size(*images.capped_size(850, 1100, mp), g)
    self.assertEqual(items.page_tokens(850, 1100, mp, PROTOCOL['image']['processor'], g), (gw // 32) * (gh // 32) - 1)


TOKENIZER = __import__('os').environ.get('QWEN35_TOKENIZER')   # path to the pinned snapshot's tokenizer.json


@unittest.skipUnless(TOKENIZER, 'set QWEN35_TOKENIZER to the snapshot tokenizer.json to run')
class FitTextTest(unittest.TestCase):
  def test_fit_text(self):
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
    tok = Tokenizer.from_file(TOKENIZER)
    paper = ' '.join(f'word{k}' for k in range(20000))
    content, cut = items_mod.fit_text(tok, paper, 4096)
    self.assertEqual(cut, 1)
    n = items_mod._render_len(tok, dict(system=prompts.PS_SYSTEM, content=content))
    self.assertLessEqual(n, 4096)
    self.assertGreater(n, 4096 - 200)
    self.assertEqual(items_mod.fit_text(tok, 'short paper', 4096), (prompts.ps_text_content('short paper'), 0))
    with self.assertRaises(ValueError):
      items_mod.fit_text(tok, paper, 20)

  def test_fit_pages_exact(self):
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
    tok = Tokenizer.from_file(TOKENIZER)
    v = dict(content='Title\nAbstract ' + 'words ' * 300 + '<image>' + ' between ' * 50 + '<image>' * 27,
             sizes=[[1275, 1650]] * 28)
    kept, dropped = items_mod.fit_pages(tok, v, 24576, 1 << 20)
    k = len(kept)
    self.assertEqual(k + dropped, 28)
    def total(k):
      pieces = v['content'].split('<image>')
      item = dict(system=prompts.PS_SYSTEM, content=prompts.ps_vision_content('<image>'.join(pieces[:k + 1]),
                                                                              [dict(kind='x')] * k))
      return items_mod._render_len(tok, item) + k * items_mod.page_tokens(1275, 1650, 1 << 20)
    self.assertLessEqual(total(k), 24576)
    self.assertGreater(total(k + 1), 24576)


if __name__ == '__main__':
  unittest.main()
