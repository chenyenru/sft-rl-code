"""Tests of the visual eval's host pieces: the Vero scorers on hand-made cases (the official functions, through
vtasks.score), box extraction, the prompt in the shared format byte for byte, the loaders on small parquet files shaped
like each benchmark, the shard merge, the summary line, the chart wrapper, and vrun.py -> vscore.py end to end on two
stand-in engines (fake vLLM, JAX and tpu-inference modules). No TPU, no network, no bucket.

    uv run --offline --no-project --with 'math-verify[antlr4_9_3]==0.9.0' --with pyarrow --with jinja2 --with pillow \\
      --with pyyaml python -B -m unittest -v test_visual        (from this folder)
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
REPO = EXP.parents[2]
for p in (str(HERE), str(EXP / 'eval'), str(EXP / 'stage0-dev' / 'host'), str(REPO / 'data' / 'prompts'), str(EXP / 'chart-sft')):
  if p not in sys.path:
    sys.path.insert(0, p)
import vcommon  # noqa: E402  pylint: disable=wrong-import-position
import vscore  # noqa: E402  pylint: disable=wrong-import-position

try:
  import math_verify  # noqa: F401  pylint: disable=unused-import
  import pyarrow as pa
  import pyarrow.parquet as pq
  import yaml  # noqa: F401  pylint: disable=unused-import
  from PIL import Image
  HAVE_DEPS = True
except ImportError:
  HAVE_DEPS = False
needs_deps = unittest.skipUnless(HAVE_DEPS, 'needs math-verify, pyarrow, pyyaml and Pillow (see the module docstring)')

PROTOCOL = json.loads((EXP / 'eval' / 'visual_protocol.json').read_text())
EOS = '<eos>'


def gen(answer, eos=True, think='Looking at the image.'):
  """A completion in the shared format with one boxed answer."""
  return f'{think}</think>\n<answer>\nSo the answer is \\boxed{{{answer}}}.\n</answer>' + (EOS if eos else '')


def png(color, size=(40, 30), mode='RGB', fmt='PNG'):
  buf = io.BytesIO()
  Image.new(mode, size, color).save(buf, format=fmt)
  return buf.getvalue()


IMG = pa.struct([('bytes', pa.binary()), ('path', pa.string())]) if HAVE_DEPS else None


def img_cell(raw):
  return None if raw is None else {'bytes': raw, 'path': None}


# ---- small parquet files shaped like each benchmark (the columns the Vero functions read) --------------------------------

def fixture_tables():
  """{benchmark: [(file path in the repo, pyarrow table)]}."""
  t = {}
  t['chartqa_pro'] = [('data/test-00000-of-00001.parquet', pa.table({
      'Question': [['what is the value in 2020?'], ['which is larger? A. x B. y'], ['the value rose in 2020'],
                   ['what was the first value?', 'and the second?']],
      'Answer': [['12'], ['B'], ['true'], ['3', '[4, 5]']],
      'Question Type': ['Factoid', 'Multi Choice', 'Fact Checking', 'Conversational'],
      'image': [png((10, 20, 30)), png((40, 50, 60)), png((70, 80, 90)), png((1, 2, 3))],
      'Year': [['NO'], ['NO'], ['NO'], ['NO', 'NO']], 'Paragraph': ['', '', '', '']}))]
  t['infovqa_val'] = [(f'InfographicVQA/validation-0000{i}-of-00002.parquet', pa.table({
      'questionId': [str(100 + 2 * i), str(101 + 2 * i)], 'question': [f'q{2 * i}?', f'q{2 * i + 1}?'],
      'answers': [['pinterest'], ['1,000', '1000']], 'image': pa.array([img_cell(png((i, 9, 9))), img_cell(png((i, 8, 8)))], IMG)}))
      for i in range(2)]
  t['evochart'] = [('data/train-00000-of-00001.parquet', pa.table({
      'image': pa.array([img_cell(png((5, 5, c))) for c in range(3)], IMG), 'question': ['What is the value of December?', 'Max?', 'Name?'],
      'answer': ['32', '25.5', 'Asia'], 'attribute': ['Direct Retrieval'] * 3, 'is_clear': [False, True, True],
      'chart_type': ['linechart', 'barchart', 'piechart']}))]
  cv = lambda s, n: pa.table({  # noqa: E731
      'idx': list(range(n)), 'type': [s] * n, 'task': ['Count'] * n,
      'image': pa.array([img_cell(png((len(s), k, 3), size=(64, 48))) for k in range(n)], IMG),
      'question': [f'How many things {k}?' for k in range(n)], 'choices': [['3', '2', '1', '0']] * n,
      'answer': ['(C)'] * n, 'prompt': [f'How many things {k}? Select from the following choices.\n(A) 3\n(B) 2\n(C) 1\n(D) 0' for k in range(n)],
      'source': ['ADE20K' if s == '2D' else 'Omni3D'] * n})
  t['cv_bench'] = [('test_2d.parquet', cv('2D', 3)), ('test_3d.parquet', cv('3D', 2))]
  t['embspatial'] = [('data/test-00000-of-00001.parquet', pa.table({
      'question_id': ['mp3d_0', 'mp3d_1'], 'question': ['Which one is closest to you?', 'Which object is left?'],
      'relation': ['close', 'left'], 'image': pa.array([img_cell(png((3, 3, 3), fmt='JPEG')), img_cell(png((9, 3, 3)))], IMG),
      'answer_options': [['table', 'towel', 'door', 'basket'], ['a', 'b', 'c', 'd']], 'answer': [3, 0],
      'image_base64': ['xx', 'yy']}))]
  t['game_qa_lite'] = [('data/train-00000-of-00001.parquet', pa.table({
      'image': pa.array([img_cell(png((7, 7, 7))), img_cell(png((8, 7, 7)))], IMG),
      'question': ['Rules: ... How many steps? Options: 1. 4 2. 5 3. 6', 'Which color is the cell?'], 'answer': ['3', 'red'],
      'game_name': ['2d_turing_machine', 'board'], 'state': ['states/00347.json', 'states/00001.json']}))]
  blink = lambda sub, n, k: pa.table({  # noqa: E731
      'idx': [f'val_{sub}_{j}' for j in range(n)], 'question': ['q'] * n, 'sub_task': [sub] * n,
      **{f'image_{m}': pa.array([img_cell(png((m, j, 1))) if m <= k else None for j in range(n)], IMG) for m in range(1, 5)},
      'choices': [['the second image', 'the third image']] * n, 'answer': ['(B)'] * n,
      'prompt': [f'Which image fits? {j}\nSelect from the following choices.\n(A) the second image\n(B) the third image' for j in range(n)],
      'explanation': [''] * n})
  t['blink'] = [('Counting/val-00000-of-00001.parquet', blink('Counting', 2, 1)), ('Jigsaw/val-00000-of-00001.parquet', blink('Jigsaw', 3, 3))]
  t['erqa'] = [('data/test-00000-of-00001.parquet', pa.table({
      'question_id': ['ERQA_1', 'ERQA_2'],
      'question': ['If the gripper moves, what happens? Choices: A. falls. B. stays. C. rises. D. spins. Please answer directly with only the letter of the correct option and nothing else.',
                   'Which way? A. left B. right'],
      'question_type': ['Trajectory Reasoning', 'Action Reasoning'], 'answer': ['A', 'B'],
      'images': pa.array([[img_cell(png((1, 1, 1)))], [img_cell(png((2, 2, 2))), img_cell(png((3, 3, 3)))]], pa.list_(IMG))}))]
  return t


def refresh_digest(proto):
  """A fixture protocol's cserve digest recomputed with chart-sft's own ceval_tasks.cserve_digest (its protocol check
  compares the two), after a fixture changed an input of it (the ChartQA pin)."""
  import ceval_tasks  # pylint: disable=import-outside-toplevel,import-error
  ce = proto['checkpoint_eval']
  ce['cserve_inputs_sha256'] = ceval_tasks.cserve_digest({n: f['sha256'] for n, f in {**proto['files'], **proto['runtime_files']}.items()},
                                                         ce['serve'], ce['common_sh'])
  return proto


def fixture_protocol(data_dir, base=PROTOCOL):
  """The protocol with each benchmark's files replaced by the fixture files (written under data_dir) and its counts."""
  proto = json.loads(json.dumps(base))
  for name, files in fixture_tables().items():
    b = proto['benchmarks'][name]
    b['files'], n = [], 0
    for path, table in files:
      p = Path(data_dir) / f"{b['repo']}@{b['revision']}" / path
      p.parent.mkdir(parents=True, exist_ok=True)
      pq.write_table(table, p)
      b['files'].append(dict(path=path, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
      n += table.num_rows
    b['items'] = n
  return proto


# ---- box extraction and the prompt ---------------------------------------------------------------------------------------

class BoxesAndPrompt(unittest.TestCase):
  def test_shared_format_boxes(self):
    import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
    self.assertEqual(fmt.boxed_contents(r'a \boxed{\frac{1}{2}} b \boxed{x^{2}}'), [r'\frac{1}{2}', 'x^{2}'])
    self.assertEqual(fmt.extract_answer(gen(r'\frac{1}{2}')), r'\frac{1}{2}')                      # nested braces
    self.assertEqual(fmt.extract_answer(r'r \boxed{1}</think><answer>\boxed{2} and \boxed{3}</answer><eos>'), '3')  # last box
    self.assertFalse(fmt.parse(r'r</think><answer>\boxed{2} and \boxed{3}</answer><eos>').valid)     # several boxes: invalid
    self.assertIsNone(fmt.extract_answer('no box at all</think><answer>12</answer><eos>'))          # no box
    self.assertIsNone(fmt.extract_answer(r'r</think><answer>\boxed{12</answer>'))                   # unclosed box
    self.assertEqual(fmt.extract_answer(r'only \boxed{7} in reasoning, cut at the limit'), '7')     # no </think>: whole text

  @needs_deps
  def test_vero_box_extraction(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    vtasks.vero_module('evochart')
    from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer  # pylint: disable=import-outside-toplevel,import-error
    self.assertEqual(extract_final_answer(gen(r'\frac{1}{2}', eos=False)), r'\frac{1}{2}')
    self.assertEqual(extract_final_answer(r'x</think><answer>\boxed{2} or \boxed{\text{3}}</answer>'), '3')   # last, \text unwrapped
    self.assertEqual(extract_final_answer('x</think><answer>It is 12.</answer>'), 'It is 12.')               # no box: the answer text
    self.assertEqual(extract_final_answer(r'cut \boxed{5'), r'cut \boxed{5')                                # unclosed: left as is

  def test_prompt_is_the_shared_format_byte_for_byte(self):
    import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
    import vrun  # pylint: disable=import-outside-toplevel
    q = 'How many organs are in the image? Select from the following choices.\n(A) 3\n(B) 2\n(C) 1\n(D) 0'
    system = (REPO / 'data' / 'prompts' / 'shared_system_prompt.txt').read_text()
    want = '<bos>' + system.strip() + '\n\nUser: <|image|>' + q + '\n\nAssistant: <think>\n'
    self.assertEqual(fmt.render(vrun.prompt_parts(1, q)), want)
    self.assertEqual(vrun.prompt_parts(1, q), [{'type': 'image'}, {'type': 'text', 'text': q}])   # ceval_run.py's parts
    self.assertEqual(fmt.render(vrun.prompt_parts(3, '  Which image?  ')),
                     '<bos>' + system.strip() + '\n\nUser: <|image|><|image|><|image|>Which image?\n\nAssistant: <think>\n')
    self.assertTrue(want.startswith('<bos>You are a helpful, conversational assistant'))
    self.assertEqual(hashlib.sha256(system.encode()).hexdigest(), PROTOCOL['files']['prompts/shared_system_prompt.txt']['sha256'])


# ---- the Vero scorers ------------------------------------------------------------------------------------------------------

@needs_deps
class Scorers(unittest.TestCase):
  """Each case goes through vtasks.score and is compared with the official process_results called directly on the
  text without its <eos>, and with the value the official rule gives by hand."""

  def item(self, bench, doc, index=0, group=None):
    return dict(bench=bench, index=index, doc=doc, group=group)

  def check(self, bench, doc, text, want, guessed=False):
    import vtasks  # pylint: disable=import-outside-toplevel
    it = self.item(bench, doc)
    got = vtasks.score(PROTOCOL, it, text)
    self.assertAlmostEqual(got['score'], want, places=6, msg=f'{bench} {text!r}')
    self.assertEqual(got['guessed'], guessed, f'{bench} {text!r}')
    t = vtasks.TASKS[bench]
    mod = vtasks.vero_module(t['module'])
    if isinstance(getattr(mod, 'random', None), vtasks.SeededChoice):
      mod.random.reset(f'{bench}:0')
    raw = getattr(mod, t['process_results'])(dict(doc), [text[:-len(EOS)] if text.endswith(EOS) else text])[t['metric']]
    self.assertAlmostEqual(float(raw['is_correct']) if isinstance(raw, dict) else float(raw), want, places=6)
    return got

  def test_chartqa_pro(self):
    d = lambda q, a, kind, year=('NO',): {'Question': list(q), 'Answer': list(a), 'Question Type': kind, 'Year': list(year)}  # noqa: E731
    self.check('chartqa_pro', d(['v?'], ['12'], 'Factoid'), gen('12.5'), 1.0)          # within 5 %
    self.check('chartqa_pro', d(['v?'], ['12'], 'Factoid'), gen('13'), 0.0)            # 8 % off
    self.check('chartqa_pro', d(['v?'], ['12%'], 'Factoid'), gen('12'), 1.0)           # percent variants
    self.check('chartqa_pro', d(['v?'], ['B'], 'Multi Choice'), gen('b'), 1.0)         # exact, case-insensitive
    self.check('chartqa_pro', d(['v?'], ['true'], 'Fact Checking'), gen('True'), 1.0)
    self.check('chartqa_pro', d(['v?'], ['2019'], 'Factoid', ['YES']), gen('2020'), 0.0)   # year: exact only
    self.check('chartqa_pro', d(['v?'], ["['a', 'b']"], 'Factoid', ['NO', 'NO']), gen("['a', 'c']"), 0.5)   # list: slot mean
    self.check('chartqa_pro', d(['v?'], ['United Airlines'], 'Factoid'), gen('united airline'), 1 - 1 / 15)  # ANLS >= 0.5
    self.check('chartqa_pro', d(['q1', 'q2'], ['3', '[4, 5]'], 'Conversational', ['NO', 'NO']), gen('[4, 5]'), 1.0)  # the last turn

  def test_infovqa_anls(self):
    d = {'questionId': '1', 'answers': ['pinterest']}
    self.check('infovqa_val', d, gen('Pinterest'), 1.0)
    self.check('infovqa_val', d, gen('pinterst'), 1 - 1 / 9)                            # one edit in 9
    self.check('infovqa_val', d, gen('facebook'), 0.0)                                  # below 0.5
    self.check('infovqa_val', {'questionId': '2', 'answers': ['1000']}, gen('1,000'), 1.0)      # format-only override
    self.check('infovqa_val', {'questionId': '3', 'answers': ['25%']}, gen('25'), 1.0)          # trailing % stripped
    got = self.check('infovqa_val', d, 'pinterest', 1.0)                                # no box, no format: the raw text
    self.assertEqual(got['pred'], 'pinterest')

  def test_evochart(self):
    self.check('evochart', {'answer': '32', 'is_clear': False}, gen('33'), 1.0)        # relaxed 5 %
    self.check('evochart', {'answer': '32', 'is_clear': True}, gen('33'), 0.0)         # clear: exact
    self.check('evochart', {'answer': '25.5', 'is_clear': True}, gen('25.50'), 1.0)    # the same number
    self.check('evochart', {'answer': 'Asia', 'is_clear': True}, gen('asia'), 1.0)

  def test_multiple_choice_letters(self):
    cv = {'answer': '(C)', 'choices': ['3', '2', '1', '0'], 'idx': 0, 'type': '2D', 'task': 'Count', 'source': 'ADE20K'}
    self.check('cv_bench', cv, gen('C'), 1.0)
    self.check('cv_bench', cv, gen('(C) 1'), 1.0)
    self.check('cv_bench', cv, gen('B'), 0.0)
    # lmms-eval's docstring examples; 'A) answer2' finds no option, so the official parser draws one at random
    import vtasks  # pylint: disable=import-outside-toplevel
    mod = vtasks.vero_module('cv_bench')
    for text, letter in (('A answer1', 'A'), ('(B) answer', 'B'), ('C', 'C'), ('(C)', 'C'), ('A.', 'A')):
      self.assertEqual(mod._extract_answer_letter(text, ['A', 'B', 'C', 'D']), letter, text)  # pylint: disable=protected-access
    got = vtasks.score(PROTOCOL, self.item('cv_bench', cv), gen('A) answer2'))
    self.assertTrue(got['guessed'])
    again = vtasks.score(PROTOCOL, self.item('cv_bench', cv), gen('A) answer2'))
    self.assertEqual(got, again, 'the random draw is seeded by the item')
    emb = {'answer': 3, 'answer_options': ['table', 'towel', 'door', 'basket'], 'question_id': 'mp3d_0', 'relation': 'close'}
    self.check('embspatial', emb, gen('D'), 1.0)
    self.check('embspatial', emb, gen('A'), 0.0)
    blink = {'answer': '(B)', 'choices': ['the second image', 'the third image'], 'idx': 'val_Jigsaw_1', 'sub_task': 'Jigsaw'}
    self.check('blink', blink, gen('B'), 1.0)
    self.check('blink', blink, gen('A'), 0.0)
    erqa = {'answer': 'A', 'question': 'What happens? Choices: A. falls. B. stays. C. rises. D. spins.', 'question_id': 'E1',
            'question_type': 'Trajectory Reasoning'}
    self.check('erqa', erqa, gen('A'), 1.0)
    self.check('erqa', erqa, gen('C'), 0.0)

  def test_game_qa(self):
    d = {'answer': '3', 'game_name': 'g', 'state': 's'}
    self.check('game_qa_lite', d, gen('3'), 1.0)
    self.check('game_qa_lite', d, gen('5'), 0.0)
    self.check('game_qa_lite', {'answer': 'red', 'game_name': 'g', 'state': 's'}, gen('red'), 1.0)
    self.check('game_qa_lite', {'answer': 'red', 'game_name': 'g', 'state': 's'}, gen('blue'), 0.0)

  def test_eos_is_taken_off_before_scoring(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    d = {'questionId': '1', 'answers': ['pinterest']}
    with_eos = vtasks.score(PROTOCOL, self.item('infovqa_val', d), 'pinterest' + EOS)
    self.assertEqual(with_eos['score'], 1.0)


# ---- loaders ---------------------------------------------------------------------------------------------------------------

@needs_deps
class Loaders(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
    cls.proto = fixture_protocol(cls.tmp.name)

  @classmethod
  def tearDownClass(cls):
    cls.tmp.cleanup()

  def test_items_questions_and_images(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    import ceval_run  # pylint: disable=import-outside-toplevel,import-error
    for name, files in fixture_tables().items():
      items = vtasks.load(self.proto, self.tmp.name, name)
      self.assertEqual([it['index'] for it in items], list(range(sum(t.num_rows for _, t in files))), name)
      mod = vtasks.vero_module(vtasks.TASKS[name]['module'])
      rows = [r for _, t in files for r in t.to_pylist()]
      for it, row in zip(items, rows):
        doc = {k: v for k, v in row.items() if k not in self.proto['benchmarks'][name]['image_columns']}
        self.assertEqual(it['question'], getattr(mod, vtasks.TASKS[name]['doc_to_text'])(doc, {'pre_prompt': '', 'post_prompt': ''}))
        ims = vtasks.visuals(self.proto, it)
        self.assertEqual(len(ims), it['n_images'])
        self.assertTrue(all(im.size == (960, 672) and im.mode == 'RGB' for im in ims))
        if it['n_images'] == 1:   # the same pixels the chart eval's resize gives
          self.assertEqual(ims[0].tobytes(), ceval_run.resized(it['raw_images'][0]).tobytes(), name)
    blink = vtasks.load(self.proto, self.tmp.name, 'blink')
    self.assertEqual([it['n_images'] for it in blink], [1, 1, 3, 3, 3])
    self.assertEqual([it['group'] for it in blink], ['Counting'] * 2 + ['Jigsaw'] * 3)
    erqa = vtasks.load(self.proto, self.tmp.name, 'erqa')
    self.assertEqual([it['n_images'] for it in erqa], [1, 2])
    self.assertNotIn('Please answer directly', erqa[0]['question'])
    self.assertIn('Choices:\nA. falls.', erqa[0]['question'])
    cv = vtasks.load(self.proto, self.tmp.name, 'cv_bench')
    self.assertEqual([it['native_id'] for it in cv], [0, 1, 2, 0, 1])   # idx repeats across files: the index is the id
    self.assertEqual(cv[0]['question'], 'How many things 0? Select from the following choices.\n(A) 3\n(B) 2\n(C) 1\n(D) 0')
    emb = vtasks.load(self.proto, self.tmp.name, 'embspatial')
    self.assertEqual(emb[0]['question'], 'Which one is closest to you?\nOptions:\nA. table\nB. towel\nC. door\nD. basket')
    self.assertNotIn('image_base64', emb[0]['question'])

  def test_wrong_file_or_count_is_refused(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    bad = json.loads(json.dumps(self.proto))
    bad['benchmarks']['evochart']['items'] += 1
    with self.assertRaisesRegex(ValueError, 'rows, the protocol says'):
      vtasks.load(bad, self.tmp.name, 'evochart')
    bad['benchmarks']['evochart']['files'][0]['sha256'] = '0' * 64
    with self.assertRaisesRegex(ValueError, 'not the pinned file'):
      vtasks.load(bad, self.tmp.name, 'evochart')
    bad = json.loads(json.dumps(self.proto))
    bad['benchmarks']['blink']['max_images'] = 2
    with self.assertRaisesRegex(ValueError, 'max_images'):
      vtasks.load(bad, self.tmp.name, 'blink')

  def test_fetch_checks_sha256(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    self.assertEqual({h for _, _, h in vtasks.fetch(self.proto, self.tmp.name, ['evochart'])}, {'ok'})
    with tempfile.TemporaryDirectory() as d:
      def download(repo, filename, revision, local_dir):
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'not the file')
        self.assertEqual(Path(local_dir), Path(d) / f'{repo}@{revision}')
      with self.assertRaisesRegex(ValueError, 'not the pinned file'):
        vtasks.fetch(self.proto, d, ['evochart'], download=download)

  def test_manifest_lines(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    with tempfile.TemporaryDirectory() as d:
      pfile = Path(d) / 'p.json'
      proto = json.loads(json.dumps(self.proto))
      b = proto['benchmarks']['chartqa']   # a stand-in ChartQA test file: 3 test rows and one of another type
      p = Path(self.tmp.name) / f"{b['repo']}@{b['revision']}" / b['files'][0]['path']
      p.parent.mkdir(parents=True, exist_ok=True)
      raws = [png((c, 1, 1)) for c in range(4)]
      pq.write_table(pa.table({'type': ['human_test', 'augmented_test', 'x', 'human_test'], 'question': ['A?', 'B?', 'C?', 'D?'],
                               'answer': ['1'] * 4, 'image': pa.array([img_cell(r) for r in raws], IMG)}), p)
      b['files'][0]['sha256'], b['items'] = hashlib.sha256(p.read_bytes()).hexdigest(), 3
      pfile.write_text(json.dumps(proto))
      with contextlib.redirect_stdout(io.StringIO()) as out:
        vtasks.main(['manifest', '--protocol', str(pfile), '--data-dir', self.tmp.name, '--out', str(Path(d) / 'm.jsonl'),
                     '--benchmarks', 'chartqa,evochart,erqa', '--builder', str(EXP / 'data' / 'build_sft_parquet.py')])
      lines = [json.loads(l) for l in (Path(d) / 'm.jsonl').read_text().splitlines()]
      self.assertEqual(len(lines), 3 + 5)
      self.assertIn('MANIFEST items=8', out.getvalue())
      self.assertEqual([l['index'] for l in lines[:3]], [0, 1, 3])
      self.assertEqual(lines[2]['image_sha256'], [hashlib.sha256(raws[3]).hexdigest()])
      self.assertEqual(lines[3]['question_norm'], 'what is the value of december')
      self.assertEqual(len(lines[7]['image_sha256']), 2)


# ---- merge and summary -------------------------------------------------------------------------------------------------------

class MergeAndSummary(unittest.TestCase):
  def setUp(self):
    self.items = {'a': [dict(index=i, question=f'q{i}', image_sha256=[f'a{i}']) for i in range(5)],
                  'b': [dict(index=i, question=f'p{i}', image_sha256=[f'b{i}']) for i in range(3)]}

  def runs(self, rows_by_shard, n=2, benches=('a', 'b'), limit=0):
    return [(dict(shard=f'{k}/{n}', benchmarks=list(benches), limit=limit, pick='first'), {}, rows, f'run{k}')
            for k, rows in rows_by_shard.items()]

  def row(self, b, i, q=None, n=2):
    return dict(bench=b, index=i, question=q if q is not None else self.items[b][i]['question'], text='x', text_plain='x',
                completion_tokens=3, finish_reason='stop', image_sha256=self.items[b][i]['image_sha256'], shard=f'{i % n}/{n}')

  def full(self):
    return {k: [self.row(b, i) for b in ('a', 'b') for i in range(len(self.items[b])) if i % 2 == k] for k in (0, 1)}

  def test_complete_merge(self):
    merged = vscore.merge(self.runs(self.full()), self.items)
    self.assertEqual([it['index'] for it, _ in merged['a']], list(range(5)))
    self.assertEqual(len(merged['b']), 3)

  def test_missing_duplicate_misplaced_unknown_and_drift(self):
    rows = self.full()
    rows[0] = [r for r in rows[0] if not (r['bench'] == 'a' and r['index'] == 2)]          # missing a 2
    with self.assertRaisesRegex(ValueError, r'a: 1 items without a generation, e.g. \[2\]'):
      vscore.merge(self.runs(rows), self.items)
    rows = self.full()
    rows[1].append(self.row('a', 1))                                                         # duplicate
    with self.assertRaisesRegex(ValueError, 'a 1 twice'):
      vscore.merge(self.runs(rows), self.items)
    rows = self.full()
    rows[1].append(self.row('a', 4))                                                         # 4 belongs to shard 0
    with self.assertRaisesRegex(ValueError, 'not in shard 1/2'):
      vscore.merge(self.runs(rows), self.items)
    rows = self.full()
    rows[0].append(self.row('a', 4)), rows[0].append(dict(self.row('a', 0), index=9))        # unknown index
    with self.assertRaisesRegex(ValueError, 'unknown item a 9'):
      vscore.merge(self.runs(rows), self.items)
    rows = self.full()
    rows[0][0] = self.row('a', 0, q='another question')                                      # loader drift
    with self.assertRaisesRegex(ValueError, 'another question than the loader gives'):
      vscore.merge(self.runs(rows), self.items)

  def test_shards_must_cover_once(self):
    rows = self.full()
    with self.assertRaisesRegex(ValueError, 'do not cover 0..N-1 once'):
      vscore.merge(self.runs({0: rows[0]}), self.items)
    with self.assertRaisesRegex(ValueError, 'do not cover'):
      vscore.merge(self.runs({0: rows[0], 1: rows[1]}) + self.runs({0: rows[0]}), self.items)
    with self.assertRaisesRegex(ValueError, 'smoke run'):
      vscore.merge(self.runs(self.full(), limit=2), self.items)
    # a smoke run (--limit 2) on shards 0/2 and 1/2: exactly the first 2 items of each shard of each benchmark
    smoke = {k: [self.row(b, i) for b in ('a', 'b') for i in [j for j in range(len(self.items[b])) if j % 2 == k][:2]] for k in (0, 1)}
    merged = vscore.merge(self.runs(smoke, limit=2), self.items, allow_limit=True)
    self.assertEqual([it['index'] for it, _ in merged['a']], [0, 1, 2, 3])
    with self.assertRaisesRegex(ValueError, 'do not cover'):          # the second shard absent: refused even for a smoke run
      vscore.merge(self.runs({0: smoke[0]}, limit=2), self.items, allow_limit=True)
    short = {0: smoke[0][1:], 1: smoke[1]}
    with self.assertRaisesRegex(ValueError, r'a: 1 items without a generation, e.g. \[0\]'):
      vscore.merge(self.runs(short, limit=2), self.items, allow_limit=True)
    extra = {0: smoke[0] + [self.row('a', 4)], 1: smoke[1]}
    with self.assertRaisesRegex(ValueError, 'not among the items its run should ask'):
      vscore.merge(self.runs(extra, limit=2), self.items, allow_limit=True)
    rows = self.full()
    rows[0][0] = dict(rows[0][0], text_plain=None)
    with self.assertRaisesRegex(ValueError, 'without text, text_plain'):
      vscore.merge(self.runs(rows), self.items)

  def test_rows_must_carry_the_items_images_and_one_smoke_setting(self):
    rows = self.full()
    rows[0][0] = dict(rows[0][0], image_sha256=['foreign'])
    with self.assertRaisesRegex(ValueError, 'other images, another shard'):
      vscore.merge(self.runs(rows), self.items)
    rows = self.full()
    rows[1][0] = dict(rows[1][0], shard='0/3')
    with self.assertRaisesRegex(ValueError, 'other images, another shard'):
      vscore.merge(self.runs(rows), self.items)
    full = self.full()
    mixed = [(dict(shard='0/2', benchmarks=['a', 'b'], limit=0, pick='first'), {}, full[0], 'run0'),
             (dict(shard='1/2', benchmarks=['a', 'b'], limit=1, pick='first'), {}, [r for r in full[1] if r['index'] in (1,)], 'run1')]
    with self.assertRaisesRegex(ValueError, 'different --limit / --pick'):
      vscore.merge(mixed, self.items, allow_limit=True)

  def test_summary_line(self):
    rows = [dict(score=s, completion_tokens=t, truncated=tr, format_valid=v, no_box=nb, guessed=False, capped=False, group=g)
            for s, t, tr, v, nb, g in [(1.0, 100, False, True, False, 'x'), (0.0, 16384, True, False, True, 'x'),
                                       (1.0, 300, False, True, False, 'y'), (0.5, 200, False, False, False, 'y')]]
    s = vscore.summarize(rows, 'chartqa_pro', 'relaxed_overall')
    self.assertEqual(s['line'], 'VSCORE bench=chartqa_pro metric=relaxed_overall correct=2.50/4 acc=62.50 se=20.73 '
                                'trunc=1/4 tokens_mean=4246 no_box=1/4 valid=2/4 guessed=0 capped=0')
    m = vscore.summarize(rows, 'blink', 'macro_accuracy', macro_by='group')
    self.assertAlmostEqual(m['acc'], (0.5 + 0.75) / 2)
    self.assertAlmostEqual(m['se'], ((0.5 / 2 ** 0.5) ** 2 + (0.25 / 2 ** 0.5) ** 2) ** 0.5 / 2)   # group SD / sqrt(n_g)
    self.assertIn('micro_acc=62.50 groups=2', m['line'])
    binary = vscore.summarize([dict(score=1.0, completion_tokens=1), dict(score=0.0, completion_tokens=1)], 'e', 'accuracy')
    self.assertIn('correct=1/2 acc=50.00 se=35.36', binary['line'])   # sqrt(.25 / 2)
    self.assertRegex(binary['line'], r'^VSCORE bench=\S+ metric=\S+ correct=\S+/\d+ acc=\S+ se=\S+ trunc=\d+/\d+ tokens_mean=\d+ '
                                     r'no_box=\d+/\d+ valid=\d+/\d+ guessed=\d+ capped=\d+$')


# ---- helpers of vcommon, vrun and vchart -----------------------------------------------------------------------------------------

class Helpers(unittest.TestCase):
  def test_chip_env_and_apply(self):
    g1 = vcommon.chip_env(PROTOCOL, '1')
    self.assertEqual(g1['TPU_VISIBLE_CHIPS'], '4,5,6,7')
    env = {'TPU_VISIBLE_CHIPS': '0,1,2,3'}
    with self.assertRaisesRegex(ValueError, 'already set differently'):
      vcommon.apply_env(g1, env)
    env = {}
    vcommon.apply_env(g1, env)
    self.assertEqual(env['TPU_PROCESS_ADDRESSES'], '127.0.0.1:8477')
    with self.assertRaises(ValueError):
      vcommon.chip_env(PROTOCOL, 2)

  def test_runtime_fingerprint(self):
    eng = PROTOCOL['engine']
    with tempfile.TemporaryDirectory() as d:
      site = Path(d)
      for rel, marker in eng['patch_markers'].items():
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(f'# patched\n{marker}\n')

      class Dist:
        def __init__(self, version, direct=None):
          self.version, self.direct = version, direct

        def read_text(self, name):
          return json.dumps(self.direct) if name == 'direct_url.json' and self.direct is not None else None

        def locate_file(self, rel):
          return site / rel
      dists = {'tpu-inference': Dist('0.0.0.post2'), 'math-verify': Dist('0.9.0'),
               'vllm': Dist('0.11.1.dev1+g0ba2aa35', {'url': 'https://github.com/vllm-project/vllm', 'vcs_info': {'vcs': 'git', 'commit_id': eng['vllm_commit']}})}

      class NotFound(Exception):
        pass
      md = types.SimpleNamespace(PackageNotFoundError=NotFound,
                                 distribution=lambda n: dists[n] if n in dists else (_ for _ in ()).throw(NotFound(n)))
      self.assertEqual(vcommon.runtime_problems(PROTOCOL, 'engine', md), [])
      self.assertEqual(vcommon.runtime_problems(PROTOCOL, 'scoring', md), [])
      dists['vllm'].direct['vcs_info']['commit_id'] = 'f' * 40
      (site / next(iter(eng['patch_markers']))).write_text('# unpatched\n')
      dists['math-verify'].version = '0.8.0'
      got = vcommon.runtime_problems(PROTOCOL, 'engine', md)
      self.assertEqual(len(got), 2, got)
      self.assertIn('vllm installed from commit ffff', got[0])
      self.assertIn('lacks the patch marker', got[1])
      self.assertIn('math-verify 0.8.0', vcommon.runtime_problems(PROTOCOL, 'scoring', md)[0])
      del dists['vllm']
      self.assertIn('vllm installed from commit None', vcommon.runtime_problems(PROTOCOL, 'engine', md)[0])

  def test_model_is_the_whole_pinned_snapshot(self):
    with tempfile.TemporaryDirectory() as d:
      root, model = Path(d) / 'root', Path(d) / 'model'
      root.mkdir()
      model.mkdir()
      files = {'config.json': b'{}', 'tokenizer.json': b'tok', 'model-00001-of-00002.safetensors': b'w1' * 100,
               'model-00002-of-00002.safetensors': b'w2' * 100}
      for n, b in files.items():
        (model / n).write_bytes(b)
      pin = dict(repo='google/gemma-4-26B-A4B', revision=PROTOCOL['model']['base']['revision'],
                 files={n: hashlib.sha256(b).hexdigest() for n, b in files.items()})
      (root / 'snapshot.json').write_text(json.dumps(pin))
      proto = json.loads(json.dumps(PROTOCOL))
      proto['files']['snapshot.json']['sha256'] = vcommon.file_sha256(root / 'snapshot.json')
      calls = []
      hasher = lambda p: calls.append(p.name) or vcommon.file_sha256(p)  # noqa: E731
      self.assertEqual(vcommon.model_problems(proto, root, model, hasher), [])
      self.assertEqual(len(calls), 4)
      self.assertTrue((model / vcommon.MODEL_MARK).is_file())
      calls.clear()
      self.assertEqual(vcommon.model_problems(proto, root, model, hasher), [])       # the marker: nothing hashed again
      self.assertEqual(calls, [])
      (model / 'model-00002-of-00002.safetensors').write_bytes(b'trained' * 30)      # an export's weights, same names
      self.assertEqual(vcommon.model_problems(proto, root, model, hasher), ['model-00002-of-00002.safetensors: not the pinned file (sha256)'])
      (model / 'model-00002-of-00002.safetensors').write_bytes(files['model-00002-of-00002.safetensors'])
      (model / 'consolidated.safetensors').write_bytes(b'export')                   # vLLM's loader would prefer it
      self.assertEqual(vcommon.model_problems(proto, root, model, hasher), ['consolidated.safetensors: a weight file the pin does not name'])
      (model / 'consolidated.safetensors').unlink()
      self.assertEqual(vcommon.model_problems(proto, root, model, hasher), [])
      (model / 'model-00002-of-00002.safetensors').unlink()
      self.assertIn('missing', vcommon.model_problems(proto, root, model)[0])
      proto['files']['snapshot.json']['sha256'] = '0' * 64
      self.assertEqual(vcommon.model_problems(proto, root, model), ["snapshot.json is not the protocol's pin"])

  def test_jsonl_lines_survive_unicode_line_breaks(self):
    with tempfile.TemporaryDirectory() as d:
      p = Path(d) / 'g.jsonl'
      recs = [dict(text='a b\x85c d'), dict(text='Größe')]
      p.write_text(''.join(vcommon.json_line(r) for r in recs))
      self.assertTrue(p.read_bytes().isascii())
      self.assertEqual(vcommon.read_jsonl(p), recs)
      self.assertEqual(len(p.read_text().splitlines()), 2)   # even a splitlines reader (ceval_tasks.py) gets 2 lines

  def test_shards(self):
    self.assertEqual(vcommon.parse_shard('1/2'), (1, 2))
    for bad in ('2/2', '-1/2', 'x'):
      with self.assertRaises(ValueError):
        vcommon.parse_shard(bad)
    self.assertEqual([vcommon.shard_of(i, 3) for i in range(5)], [0, 1, 2, 0, 1])

  def test_engine_kwargs_multi_image(self):
    one, four = vcommon.engine_kwargs(PROTOCOL, [0, 1, 2, 3]), vcommon.engine_kwargs(PROTOCOL, [0, 1, 2, 3], max_images=4)
    self.assertEqual(one['limit_mm_per_prompt'], {'image': 1, 'video': 0})
    self.assertEqual(four['limit_mm_per_prompt'], {'image': 4, 'video': 0})
    self.assertEqual({k: v for k, v in one.items() if k != 'limit_mm_per_prompt'}, {k: v for k, v in four.items() if k != 'limit_mm_per_prompt'})

  def test_protocol_check_fails_closed(self):
    import vchart  # pylint: disable=import-outside-toplevel
    psha = 'f' * 64
    with tempfile.TemporaryDirectory() as d:
      for answer, ok in (((0, f'PROTOCOL_OK sha256={psha}\n', ''), True), ((1, '', ''), False), ((0, '', ''), False),
                         ((0, f'noise\nPROTOCOL_OK sha256={psha}\n', ''), False), ((0, f'PROTOCOL_OK sha256={"e" * 64}\n', ''), False),
                         ((0, f'PROTOCOL_OK sha256={psha}  \n', ''), False),
                         ((1, 'PROTOCOL_STALE problems=1 first: chart/x.py is staged but not in the protocol\n', ''), False)):
        with mock.patch.object(vchart, 'run', lambda *a, **k: answer):
          why = vchart.protocol_check(PROTOCOL, psha, d, sys.executable, Path(d) / 'w')
        self.assertEqual(why == '', ok, (answer, why))
        if not ok:
          self.assertTrue(why)

  def test_read_done(self):
    import vrun  # pylint: disable=import-outside-toplevel
    rec = lambda i, q='q': (json.dumps(dict(bench='a', index=i, question=q), ensure_ascii=False) + '\n').encode()  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
      p = Path(d) / 'g.jsonl'
      p.write_bytes(rec(0) + rec(2) + b'{"bench": "a", "ind')
      self.assertEqual(sorted(vrun.read_done(p, 0, 2)), [('a', 0), ('a', 2)])           # the torn last record is dropped
      p.write_bytes(rec(0) + rec(2, 'Größe')[:-5])                                         # cut inside the 2-byte 'ß'
      self.assertEqual(sorted(vrun.read_done(p, 0, 2, rewrite=True)), [('a', 0)])
      self.assertEqual(p.read_bytes(), rec(0))                                             # rewritten without the torn tail
      p.write_bytes(rec(0) + rec(4)[:-1])                                                  # a whole record, newline missing
      self.assertEqual(sorted(vrun.read_done(p, 0, 2)), [('a', 0)])                         # still torn: asked again
      p.write_bytes(rec(1))
      with self.assertRaisesRegex(ValueError, 'not in shard'):
        vrun.read_done(p, 0, 2)
      p.write_bytes(b'{oops\n' + rec(0) + rec(2))
      with self.assertRaisesRegex(ValueError, 'line 1 is not a generation record'):
        vrun.read_done(p, 0, 2)
      p.write_bytes(rec(0) + b'{oops\n' + rec(2)[:-1])                                     # a bad terminated line before a torn one
      with self.assertRaisesRegex(ValueError, 'line 2 is not a generation record'):
        vrun.read_done(p, 0, 2)
      p.write_bytes(rec(0) + rec(0))
      with self.assertRaisesRegex(ValueError, 'twice'):
        vrun.read_done(p, 0, 2)

  def test_benchmark_named_twice_is_refused(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    with self.assertRaisesRegex(ValueError, 'named twice'):
      vtasks.benchmark_names(PROTOCOL, 'evochart,evochart')

  def test_limited_picks(self):
    import vtasks  # pylint: disable=import-outside-toplevel
    items = [dict(index=i, n_images=n) for i, n in enumerate([1, 1, 3, 1, 16, 2, 1])]
    self.assertEqual([it['index'] for it in vtasks.limited(items, 3)], [0, 1, 2])
    self.assertEqual([it['index'] for it in vtasks.limited(items, 3, 'multi')], [2, 4, 5])   # the 16-image item, then multi
    self.assertEqual([it['index'] for it in vtasks.limited(items, 5, 'multi')], [0, 1, 2, 4, 5])
    self.assertEqual(len(vtasks.limited(items, 0, 'multi')), 7)

  def test_evidence_pairs(self):
    import vrun  # pylint: disable=import-outside-toplevel
    items = [dict(n_images=n) for n in (1, 1, 2, 1, 2)]
    pairs = vrun.evidence_pairs(items, ['a', 'a', 'b', 'c', 'd'], 3)
    self.assertEqual(pairs, [(0, 3), (1, 3), (2, 4)])
    self.assertEqual(vrun.evidence_pairs([dict(n_images=1)] * 2, ['a', 'a'], 3), [])

  @needs_deps
  def test_vchart_smoke_tasks_are_stage0s_64(self):
    import vchart  # pylint: disable=import-outside-toplevel
    import serve_score  # pylint: disable=import-outside-toplevel,import-error
    import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
    with tempfile.TemporaryDirectory() as d:
      d = Path(d)
      types_ = ['human_test', 'augmented_test'] * 60 + ['other']
      proto = json.loads((EXP / 'eval' / 'visual_protocol.json').read_text())
      b = proto['benchmarks']['chartqa']
      p = d / 'data' / f"{b['repo']}@{b['revision']}" / b['files'][0]['path']
      p.parent.mkdir(parents=True)
      pq.write_table(pa.table({'type': types_, 'question': ['q'] * len(types_), 'answer': ['1'] * len(types_)}), p)
      b['files'][0]['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
      text = json.dumps(proto)
      bvp.stage(text, d / 'root')
      with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = vchart.main(['tasks', '--protocol', str(d / 'root/protocol/visual_protocol.json'), '--root', str(d / 'root'),
                          '--data-dir', str(d / 'data'), '--out', str(d / 't.jsonl'), '--smoke'])
      self.assertEqual(rc, 0, out.getvalue())
      got = [json.loads(l)['index'] for l in (d / 't.jsonl').read_text().splitlines()]
      self.assertEqual(got, serve_score.select(types_, 32))
      self.assertEqual(len(got), 64)
      (d / 'root' / 'chart' / 'ceval_run.py').write_text('edited\n')
      with contextlib.redirect_stdout(io.StringIO()) as out:
        self.assertEqual(vchart.main(['tasks', '--protocol', str(d / 'root/protocol/visual_protocol.json'), '--root', str(d / 'root'),
                                      '--data-dir', str(d / 'data'), '--out', str(d / 't2.jsonl'), '--smoke']), 8)
      self.assertIn('CHART_FAIL protocol', out.getvalue())


# ---- vrun.py -> vscore.py end to end on stand-in engines ---------------------------------------------------------------------

SPECIAL = {'<bos>': 2, '<eos>': 1, '<|image|>': 258880}


class FakeTokenizer:
  """Characters as ids (1000 + code point); <bos>, <eos>, <|image|> as Gemma's ids."""
  inv = {v: k for k, v in SPECIAL.items()}
  pat = re.compile('|'.join(re.escape(s) for s in SPECIAL))

  @classmethod
  def from_file(cls, _path):
    return cls()

  def encode(self, text, add_special_tokens=False):  # pylint: disable=unused-argument
    ids, pos = [], 0
    for m in self.pat.finditer(text):
      ids += [1000 + ord(c) for c in text[pos:m.start()]] + [SPECIAL[m.group()]]
      pos = m.end()
    ids += [1000 + ord(c) for c in text[pos:]]
    return types.SimpleNamespace(ids=ids)

  def decode(self, ids, skip_special_tokens=False):
    return ''.join('' if (skip_special_tokens and i in self.inv) else self.inv.get(i, chr(i - 1000) if i >= 1000 else '?') for i in ids)


class NativeModel:
  pass


NativeModel.__module__, NativeModel.__name__ = 'tpu_inference.models.jax.gemma4_mm', 'Gemma4ForConditionalGeneration'


class FakeSamplingParams:
  def __init__(self, **kw):
    self.kw = kw
    self.logprobs = kw.get('logprobs')
    self.max_tokens = kw.get('max_tokens')


class FakeLLM:
  instances = []

  def __init__(self, model, **kw):
    self.model, self.kw, self.asked = model, kw, []
    runner = types.SimpleNamespace(model=NativeModel(), is_multimodal_model=True)
    self.llm_engine = types.SimpleNamespace(model_executor=types.SimpleNamespace(driver_worker=types.SimpleNamespace(model_runner=runner)))
    FakeLLM.instances.append(self)

  def generate(self, reqs, sampling_params=None, use_tqdm=False):  # pylint: disable=unused-argument
    import serve_score  # pylint: disable=import-outside-toplevel,import-error
    tok, outs = FakeTokenizer(), []
    for i, r in enumerate(reqs):
      sp = sampling_params[i] if isinstance(sampling_params, list) else sampling_params
      ims = r['multi_modal_data']['image']
      ims = ims if isinstance(ims, list) else [ims]
      assert all(im.size == (960, 672) for im in ims)
      h = hashlib.sha256(b''.join(im.tobytes() for im in ims)).digest()
      if sp.logprobs:   # the image-evidence decode: log-probabilities that depend on the image
        toks = [5, 6, 7, 8]
        lp = [{t: types.SimpleNamespace(logprob=-0.1 - h[j] / 100), 99: types.SimpleNamespace(logprob=-2.0 - h[j] / 50)}
              for j, t in enumerate(toks)]
        out = types.SimpleNamespace(token_ids=toks, logprobs=lp, finish_reason='length', stop_reason=None)
      else:
        self.asked.append(r['prompt_token_ids'])
        answer = 'C' if len(ims) == 1 else 'B'
        text = gen(answer) if h[0] % 3 else 'thinking forever'
        toks = tok.encode(text).ids
        out = types.SimpleNamespace(token_ids=toks, logprobs=None, finish_reason='stop' if toks[-1] == 1 else 'length', stop_reason=None)
      outs.append(types.SimpleNamespace(prompt_token_ids=serve_score.expand(r['prompt_token_ids']), outputs=[out]))
    return outs


def real_compat():
  """stage0-dev/host/serve_gemma4_compat.py itself (pure Python at import; transformers only inside its functions)."""
  import importlib.util  # pylint: disable=import-outside-toplevel
  spec = importlib.util.spec_from_file_location('serve_gemma4_compat_real', EXP / 'stage0-dev' / 'host' / 'serve_gemma4_compat.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


FIXTURE_MODEL_CONFIG = {'architectures': ['Gemma4ForConditionalGeneration'], 'text_config': {'model_type': 'gemma4_text'}}


def fake_compat():
  """serve_gemma4_compat for the stand-in engine: the real model view (model_view), and the record prepare() would
  give, without transformers (its config fix and probe are tested in eval/test_serve_gemma4_compat.py)."""
  real = real_compat()
  mod = types.ModuleType('serve_gemma4_compat')

  def prepare(model_dir, where, pin_path):
    assert Path(pin_path).name == 'snapshot.json' and Path(pin_path).is_file(), pin_path
    view, cfg = real.model_view(model_dir, where)
    return view, dict(view=str(view), view_config_sha256=real.sha256_bytes(cfg), text=dict(real.GEMMA4_26B_TEXT),
                      k_proj_rows={'0': 2048, '5': 1024}, rule=real.RULE)
  mod.prepare = prepare
  mod.engine_check = lambda llm: dict(real.GEMMA4_26B_TEXT)
  return mod


def fake_modules():
  vllm = types.ModuleType('vllm')
  vllm.LLM, vllm.SamplingParams = FakeLLM, FakeSamplingParams
  jax = types.ModuleType('jax')
  jax.local_devices = lambda: [types.SimpleNamespace(id=i) for i in range(4)]
  ml = types.ModuleType('tpu_inference.models.common.model_loader')
  ml._get_model_architecture = lambda cfg: NativeModel  # pylint: disable=protected-access
  tok = types.ModuleType('tokenizers')
  tok.Tokenizer = FakeTokenizer
  mods = {'vllm': vllm, 'jax': jax, 'tokenizers': tok, 'tpu_inference': types.ModuleType('tpu_inference'),
          'tpu_inference.models': types.ModuleType('tpu_inference.models'),
          'tpu_inference.models.common': types.ModuleType('tpu_inference.models.common'),
          'tpu_inference.models.common.model_loader': ml, 'serve_gemma4_compat': fake_compat()}
  mods['tpu_inference.models.common'].model_loader = ml
  return mods


@needs_deps
class EndToEnd(unittest.TestCase):
  def setUp(self):
    import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
    self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
    d = Path(self.tmp.name)
    self.data, self.root, self.model = d / 'data', d / 'root', d / 'model'
    proto = fixture_protocol(self.data, bvp.build())
    bvp.stage(bvp.render(proto), self.root)
    self.pfile = self.root / 'protocol' / 'visual_protocol.json'
    self.model.mkdir()
    (self.model / 'config.json').write_text(json.dumps(FIXTURE_MODEL_CONFIG))
    (self.model / 'tokenizer.json').write_text('{}')
    FakeLLM.instances.clear()

  def tearDown(self):
    self.tmp.cleanup()

  def vrun(self, *args):
    import vrun  # pylint: disable=import-outside-toplevel
    with mock.patch.dict(sys.modules, fake_modules()), mock.patch.dict(os.environ, {}, clear=False), \
         mock.patch.object(vcommon, 'model_problems', lambda *_: []), mock.patch.object(vcommon, 'runtime_problems', lambda *_: []), \
         contextlib.redirect_stdout(io.StringIO()) as out:
      for k in [k for k in os.environ if k.startswith(('TPU_', 'CLOUD_TPU', 'VLLM_', 'ALLOW_MULTIPLE'))]:
        del os.environ[k]
      rc = vrun.main(['--protocol', str(self.pfile), '--root', str(self.root), '--data-dir', str(self.data), '--model-dir', str(self.model),
                      *args])
    return rc, out.getvalue()

  def vscore_(self, runs, out):
    with mock.patch.object(vcommon, 'runtime_problems', lambda *_: []), contextlib.redirect_stdout(io.StringIO()) as o:
      rc = vscore.main(['score', '--protocol', str(self.pfile), '--root', str(self.root), '--data-dir', str(self.data),
                        '--runs', ','.join(str(r) for r in runs), '--out', str(out)])
    return rc, o.getvalue()

  def test_two_engines_resume_and_score(self):
    d = Path(self.tmp.name)
    for k in (0, 1):
      rc, out = self.vrun('--benchmarks', 'evochart,cv_bench', '--shard', f'{k}/2', '--chip-group', str(k), '--out', str(d / f's{k}'),
                          '--chunk', '2')
      self.assertEqual(rc, 0, out)
      self.assertRegex(out, rf'VRUN shard={k}/2 chip_group={k} benchmarks=evochart,cv_bench items=\d+ new=\d+ .* soft_tokens=280 loaded=Gemma4ForConditionalGeneration')
    llm = FakeLLM.instances[0]
    self.assertEqual(llm.kw, vcommon.engine_kwargs(json.loads(self.pfile.read_text()), [0, 1, 2, 3]))
    self.assertEqual(llm.model, str(d / 's0' / 'model-view'))                # the engine loads the model view, not the dir
    view = d / 's0' / 'model-view'
    self.assertEqual(json.loads((view / 'config.json').read_text())['text_config']['allow_global_per_layer_attribute_access'], True)
    self.assertEqual(os.readlink(view / 'tokenizer.json'), str(self.model.resolve() / 'tokenizer.json'))
    meta = json.loads((d / 's1' / 'meta.json').read_text())
    self.assertEqual(meta['model_view']['text']['global_head_dim'], 512)
    self.assertEqual(meta['env']['TPU_VISIBLE_CHIPS'], '4,5,6,7')
    self.assertTrue(all(e['consumed'] for e in meta['image_evidence']))
    self.assertEqual(meta['soft_tokens_per_image'], [280])
    # a preemption: shard 0 lost its last line (torn) and its meta; the rerun asks only that item
    g = d / 's0' / 'generations.jsonl'
    lines = g.read_text().splitlines()
    g.write_text('\n'.join(lines[:-1]) + '\n' + lines[-1][:20])
    (d / 's0' / 'meta.json').unlink()
    rc, out = self.vrun('--benchmarks', 'evochart,cv_bench', '--shard', '0/2', '--chip-group', '0', '--out', str(d / 's0'))
    self.assertEqual(rc, 0, out)
    self.assertIn('new=1 ', out)
    self.assertEqual(len(FakeLLM.instances[-1].asked), 1)
    # another run in the same dir is refused
    rc, out = self.vrun('--benchmarks', 'evochart', '--shard', '0/2', '--chip-group', '0', '--out', str(d / 's0'))
    self.assertEqual(rc, 8)
    self.assertIn('holds another run', out)
    rc, out = self.vscore_([d / 's0', d / 's1'], d / 'scored')
    self.assertEqual(rc, 0, out)
    lines = out.strip().splitlines()
    self.assertEqual([l.split()[1] for l in lines], ['bench=cv_bench', 'bench=evochart'])
    scores = [json.loads(l) for l in (d / 'scored' / 'scores.jsonl').read_text().splitlines()]
    self.assertEqual(len(scores), 3 + 5)
    cv = [s for s in scores if s['bench'] == 'cv_bench']
    self.assertTrue(any(s['format_valid'] for s in cv) and any(not s['format_valid'] for s in cv))
    for s in cv:   # the fake answers \boxed{C} (right) in format, or never ends ("thinking forever": no box, a guess)
      if s['format_valid']:
        self.assertEqual((s['score'], s['no_box'], s['truncated'], s['guessed']), (1.0, False, False, False))
      else:
        self.assertEqual((s['no_box'], s['truncated'], s['guessed']), (True, True, True))
    summary = json.loads((d / 'scored' / 'summary.json').read_text())
    self.assertEqual(summary['benchmarks']['cv_bench']['n'], 5)
    # a missing shard is caught
    rc, out = self.vscore_([d / 's0'], d / 'scored2')
    self.assertEqual(rc, 1)
    self.assertIn('MERGE_FAIL', out)
    # generations edited after the run finished: not the file its meta.json recorded
    g1 = d / 's1' / 'generations.jsonl'
    keep = g1.read_bytes()
    g1.write_bytes(keep + vcommon.json_line(json.loads(keep.split(b'\n')[0])).encode())
    rc, out = self.vscore_([d / 's0', d / 's1'], d / 'scored3')
    self.assertIn('not the file its meta.json recorded', out)
    g1.write_bytes(keep)
    # resuming over rows of other items (another image) is refused; so is a log without its run.json
    s0 = d / 's0' / 'generations.jsonl'
    rows0 = vcommon.read_jsonl(s0)
    (d / 's0' / 'meta.json').unlink()
    s0.write_text(''.join(vcommon.json_line(dict(r, image_sha256=['x'] * len(r['image_sha256'])) if i == 0 else r) for i, r in enumerate(rows0)))
    rc, out = self.vrun('--benchmarks', 'evochart,cv_bench', '--shard', '0/2', '--chip-group', '0', '--out', str(d / 's0'))
    self.assertEqual(rc, 9)
    self.assertIn("are not this run's items", out)
    s0.write_text(''.join(vcommon.json_line(dict(r, run_id='another') if i == 0 else r) for i, r in enumerate(rows0)))
    rc, out = self.vrun('--benchmarks', 'evochart,cv_bench', '--shard', '0/2', '--chip-group', '0', '--out', str(d / 's0'))
    self.assertEqual(rc, 9)                                                  # rows copied in from another run
    s0.write_text(''.join(vcommon.json_line(r) for r in rows0))
    rc, out = self.vrun('--benchmarks', 'evochart,cv_bench', '--shard', '0/2', '--chip-group', '0', '--out', str(d / 's0'))
    self.assertEqual(rc, 0, out)
    meta1 = json.loads((d / 's1' / 'meta.json').read_text())
    (d / 's1' / 'meta.json').write_text(json.dumps(dict(meta1, model_verified=False)))
    rc, out = self.vscore_([d / 's0', d / 's1'], d / 'scored4')
    self.assertIn('did not serve the verified base snapshot', out)
    (d / 's1' / 'meta.json').write_text(json.dumps(meta1))
    orphan = d / 'orphan'
    orphan.mkdir()
    (orphan / 'generations.jsonl').write_text(vcommon.json_line(rows0[0]))
    rc, out = self.vrun('--benchmarks', 'evochart,cv_bench', '--shard', '0/2', '--chip-group', '0', '--out', str(orphan))
    self.assertEqual(rc, 8)
    self.assertIn('without its run.json', out)

  def test_multi_image_needs_its_flag_and_runs_alone(self):
    d = Path(self.tmp.name)
    rc, out = self.vrun('--benchmarks', 'blink', '--shard', '0/1', '--chip-group', '0', '--out', str(d / 'b'))
    self.assertEqual(rc, 8)
    self.assertIn('--multi-image', out)
    rc, out = self.vrun('--benchmarks', 'blink,evochart', '--shard', '0/1', '--chip-group', '0', '--out', str(d / 'b'), '--multi-image')
    self.assertEqual(rc, 8)
    rc, out = self.vrun('--benchmarks', 'blink', '--shard', '0/1', '--chip-group', '0', '--out', str(d / 'b2'), '--multi-image')
    self.assertEqual(rc, 0, out)
    self.assertEqual(FakeLLM.instances[-1].kw['limit_mm_per_prompt'], {'image': 4, 'video': 0})
    rows = sorted((json.loads(l) for l in (d / 'b2' / 'generations.jsonl').read_text().splitlines()), key=lambda r: r['index'])
    self.assertEqual([r['n_images'] for r in rows], [1, 1, 3, 3, 3])
    # each image is begin + 280 soft tokens + end in the engine's prompt (the questions have the same length)
    self.assertEqual(rows[2]['prompt_tokens'] - rows[0]['prompt_tokens'], 2 * 282)
    ev = json.loads((d / 'b2' / 'image-evidence.json').read_text())
    self.assertTrue(ev['all_images'] and all(e['consumed'] for e in ev['all_images']))
    self.assertTrue(ev['last_image'] and all(e['swapped'] == 'last image only' and e['n_images'] == 3 for e in ev['last_image']))
    self.assertTrue(all(r['text_plain'] == r['text'].replace(EOS, '') for r in rows))
    # a smoke run picking the multi-image items first
    rc, out = self.vrun('--benchmarks', 'blink', '--shard', '0/1', '--chip-group', '1', '--out', str(d / 'b3'), '--multi-image',
                        '--limit', '2', '--pick', 'multi')
    self.assertEqual(rc, 0, out)
    self.assertEqual(sorted(json.loads(l)['index'] for l in (d / 'b3' / 'generations.jsonl').read_text().splitlines()), [2, 3])
    rc, out = self.vscore_([d / 'b2'], d / 'bs')
    self.assertEqual(rc, 0, out)
    self.assertIn('bench=blink metric=macro_accuracy', out)
    self.assertIn('groups=2', out)

  def test_vchart_smoke_score_checks_its_records(self):
    """vchart.py score --smoke on stand-in generations of the 64 questions: the engine record, the task list, the rows
    against the pinned parquet; then score-chartqa (chart-sft's scorer, in a subprocess) and the VSCORE line."""
    import vchart  # pylint: disable=import-outside-toplevel
    import serve_score  # pylint: disable=import-outside-toplevel,import-error
    import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
    d = Path(self.tmp.name)
    proto = json.loads(self.pfile.read_text())
    b = proto['benchmarks']['chartqa']
    p = self.data / f"{b['repo']}@{b['revision']}" / b['files'][0]['path']
    p.parent.mkdir(parents=True, exist_ok=True)
    types_ = ['human_test', 'augmented_test'] * 40
    pq.write_table(pa.table({'type': types_, 'question': [f'q{i}?' for i in range(80)], 'answer': [str(i) for i in range(80)]}), p)
    b['files'][0]['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    proto['checkpoint_eval']['common_sh']['chartqa']['sha256'] = b['files'][0]['sha256']   # the protocol check compares the two
    refresh_digest(proto)
    root = d / 'root2'
    bvp.stage(json.dumps(proto), root, runtime=True)
    pfile = root / 'protocol' / 'visual_protocol.json'
    psha = vcommon.file_sha256(pfile)
    picked = serve_score.select(types_, 32)
    gdir = d / 'gen'
    gdir.mkdir()

    def write(rows, record_overrides=None):
      (gdir / 'w0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
      (gdir / 'meta-w0.json').write_text(json.dumps(dict(generate_seconds=12.0)))
      tasks = ''.join(json.dumps(dict(kind='chartqa', index=i)) + '\n' for i in picked)
      rec = dict(protocol_sha256=psha, model_dir='/m', model_pin_sha256=proto['files']['snapshot.json']['sha256'], model_verified=True,
                 tasks_sha256=hashlib.sha256(tasks.encode()).hexdigest(), generations_sha256=vcommon.file_sha256(gdir / 'w0.jsonl'),
                 meta_sha256=vcommon.file_sha256(gdir / 'meta-w0.json'), dev_images_sha256=None)
      rec.update(record_overrides or {})
      (gdir / 'vchart-w0.json').write_text(json.dumps(rec))

    def score(out):
      with mock.patch.object(vcommon, 'runtime_problems', lambda *_: []), contextlib.redirect_stdout(io.StringIO()) as o:
        rc = vchart.main(['score', '--protocol', str(pfile), '--root', str(root), '--data-dir', str(self.data), '--gen', str(gdir),
                          '--out', str(d / out), '--smoke'])
      return rc, o.getvalue()
    rows = [dict(kind='chartqa', index=i, type=types_[i], question=f'q{i}?', answer=str(i),
                 text=gen_text, finish_reason='stop', stop_reason=None, completion_tokens=9, prompt_tokens=1200, ended_with_eos=True)
            for k, i in enumerate(picked) for gen_text in [gen(str(i)) if k % 4 else gen('999')]]
    write(rows)
    rc, out = score('s1')
    self.assertEqual(rc, 0, out)
    self.assertIn('VSCORE bench=chartqa metric=relaxed_overall correct=48/64', out)
    self.assertIn('valid=64/64', out)
    write(rows[1:])                                                     # a question missing (its record agrees)
    rc, out = score('s2')
    self.assertEqual(rc, 1)
    self.assertIn('CHART_FAIL chartqa_rows', out)
    write([dict(rows[0], answer='7')] + rows[1:])                       # a gold answer that is not the parquet's
    rc, out = score('s3')
    self.assertIn('differs from the pinned parquet', out)
    write(rows, dict(protocol_sha256='0' * 64))                         # generations made under another protocol
    rc, out = score('s4')
    self.assertIn('engine 0: protocol differs', out)
    write(rows, dict(tasks_sha256='0' * 64))                            # another task list
    rc, out = score('s5')
    self.assertIn('engine 0: task list differs', out)
    write(rows)
    (gdir / 'w0.jsonl').write_text((gdir / 'w0.jsonl').read_text() + '\n\n')   # generations changed after the record
    rc, out = score('s6')
    self.assertIn('generations sha256 differs', out)
    (root / 'chart' / 'extra.py').write_text('# not in the protocol\n')   # chart-sft's protocol-check refuses the staged tree
    write(rows)
    rc, out = score('s7')
    self.assertEqual(rc, 8)
    self.assertIn('CHART_FAIL protocol_stale', out)
    self.assertIn('chart/extra.py is staged but not in the protocol', out)

  def test_vchart_full_score_collect_and_dev_questions(self):
    """The full chart path on one stand-in engine: collect (and its retry after a partial copy), the record checks,
    ceval_tasks.py merge, score-chartqa and dev_score.py on the real 1,000 dev rows, and the dev question check."""
    import importlib.util  # pylint: disable=import-outside-toplevel
    import vchart  # pylint: disable=import-outside-toplevel
    import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
    d = Path(self.tmp.name)
    proto = json.loads(self.pfile.read_text())
    b = proto['benchmarks']['chartqa']
    cq = self.data / f"{b['repo']}@{b['revision']}" / b['files'][0]['path']
    cq.parent.mkdir(parents=True, exist_ok=True)
    types_ = ['human_test', 'augmented_test'] * 10
    pq.write_table(pa.table({'type': types_, 'question': [f'q{i}?' for i in range(20)], 'answer': [str(i) for i in range(20)]}), cq)
    b['files'][0]['sha256'] = hashlib.sha256(cq.read_bytes()).hexdigest()
    proto['checkpoint_eval']['common_sh']['chartqa']['sha256'] = b['files'][0]['sha256']
    refresh_digest(proto)
    root = d / 'root3'
    bvp.stage(json.dumps(proto), root, runtime=True)
    pfile = root / 'protocol' / 'visual_protocol.json'
    psha = vcommon.file_sha256(pfile)

    def load(path, name):
      spec = importlib.util.spec_from_file_location(name, path)
      mod = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(mod)
      return mod
    di, builder = load(root / 'chart/dev_images.py', 'di_t'), load(root / 'build_sft_parquet.py', 'bsp_t')
    dev = pq.read_table(root / 'rows/dev-rows.parquet', columns=['id', 'prompt_text']).to_pylist()
    common = dict(finish_reason='stop', stop_reason=None, completion_tokens=7, prompt_tokens=1000, ended_with_eos=True)

    def engine_out(name, wrong_dev=False):
      e = d / name
      e.mkdir()
      rows = [dict(kind='chartqa', index=i, type=types_[i], question=f'q{i}?', answer=str(i),
                   text=gen(str(i), think='Look\u2028here\x85now.' if i == 2 else 'Looking at the image.'), **common) for i in range(20)]
      rows += [dict(kind='dev', id=r['id'], question=di.question(r, builder) + (' changed' if wrong_dev and k == 3 else ''), text=gen('0'), **common)
               for k, r in enumerate(dev)]
      (e / 'generations.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))   # as ceval_run.py writes
      vcommon.ascii_jsonl(e / 'generations.jsonl')                                                           # as vchart.py engine then does
      (e / 'meta.json').write_text(json.dumps(dict(generate_seconds=30.0, dev=len(dev))))
      vchart.write_tasks(proto, root, sys.executable, cq, 1, 0, False, e / 'tasks.jsonl')
      (e / 'vchart.json').write_text(json.dumps(dict(
          protocol_sha256=psha, model_dir='/m', model_pin_sha256=proto['files']['snapshot.json']['sha256'], model_verified=True,
          tasks_sha256=vcommon.file_sha256(e / 'tasks.jsonl'), generations_sha256=vcommon.file_sha256(e / 'generations.jsonl'),
          meta_sha256=vcommon.file_sha256(e / 'meta.json'), dev_images_sha256='d' * 64)))
      return e

    def call(*args):
      with mock.patch.object(vcommon, 'runtime_problems', lambda *_: []), contextlib.redirect_stdout(io.StringIO()) as o:
        rc = vchart.main([args[0], '--protocol', str(pfile), '--root', str(root), *args[1:]])
      return rc, o.getvalue()
    e0 = engine_out('e0')
    rc, out = call('collect', '--out', str(e0), '--gen', str(d / 'g'), '--engine', '0')
    self.assertEqual(rc, 0, out)
    (d / 'g' / 'vchart-w0.json').unlink()                                  # a collect cut short: the retry completes it
    rc, out = call('collect', '--out', str(e0), '--gen', str(d / 'g'), '--engine', '0')
    self.assertEqual(rc, 0, out)
    rc, out = call('score', '--data-dir', str(self.data), '--engines', '1', '--gen', str(d / 'g'), '--out', str(d / 'sc'))
    self.assertEqual(rc, 0, out)
    self.assertRegex(out, r'CHART dev=\d+/1000 .* chartqa=20/20 ')
    self.assertIn('VSCORE bench=chartqa metric=relaxed_overall correct=20/20', out)
    self.assertIn('VSCORE bench=chart_dev metric=vero_reward_correct', out)
    e1 = engine_out('e1', wrong_dev=True)                                  # dev images built from other rows
    before = {f.name: f.read_bytes() for f in (d / 'g').iterdir()}
    rc, out = call('collect', '--out', str(e1), '--gen', str(d / 'g'), '--engine', '0')
    self.assertEqual(rc, 1)
    self.assertIn('with other content', out)
    self.assertEqual({f.name: f.read_bytes() for f in (d / 'g').iterdir()}, before)   # nothing of e1 published
    rc, out = call('collect', '--out', str(e1), '--gen', str(d / 'g1'), '--engine', '0')
    self.assertEqual(rc, 0, out)
    rc, out = call('score', '--data-dir', str(self.data), '--engines', '1', '--gen', str(d / 'g1'), '--out', str(d / 'sc1'))
    self.assertEqual(rc, 1)
    self.assertIn('was asked another question than its dev row gives', out)

  def test_staged_file_drift_stops_the_engine(self):
    (self.root / 'visual' / 'vero_eval' / 'lmms_eval' / 'tasks' / 'evochart' / 'utils.py').write_text('# edited\n')
    rc, out = self.vrun('--benchmarks', 'evochart', '--shard', '0/1', '--chip-group', '0', '--out', str(Path(self.tmp.name) / 'x'))
    self.assertEqual(rc, 8)
    self.assertIn('VRUN_FAIL protocol', out)
    self.assertEqual(FakeLLM.instances, [])


if __name__ == '__main__':
  unittest.main()
