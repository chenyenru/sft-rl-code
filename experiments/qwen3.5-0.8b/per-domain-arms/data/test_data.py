"""CPU tests of the per-domain data code (schema, graders, SQL execution, builder helpers).

  cd experiments/qwen3.5-0.8b/per-domain-arms/data && uv run --no-project --with 'tokenizers>=0.22,<1' --with jinja2 \\
      --with pyarrow --with pillow --with pytest --with 'math-verify[antlr4_9_3]==0.9.0' --with pyyaml \\
      python -I -m pytest -q test_data.py
QWEN35_TOKENIZER=<tokenizer.json of Qwen/Qwen3.5-0.8B @ 2fc06364> enables the tokenizer tests.
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schema  # noqa: E402
import graders  # noqa: E402
import sql_exec  # noqa: E402
import build_sql  # noqa: E402
import build_charts  # noqa: E402
import prompts  # noqa: E402

TOK = os.environ.get('QWEN35_TOKENIZER')


# ---- schema -------------------------------------------------------------------------------------------------------

def test_targets_match_template():
  """The SFT completions are what the chat template renders for an assistant turn after the generation prompt."""
  item = schema.stage0_item(prompts.math_content('1+1?'))
  msgs = prompts.messages(item)
  for trace in ('step one\nstep two', ''):
    full = prompts._template().render(  # pylint: disable=protected-access
        messages=msgs + [dict(role='assistant', content='\\boxed{2}', reasoning_content=trace)],
        add_generation_prompt=False, enable_thinking=True)
    think, nothink = schema.targets(trace, '\\boxed{2}')
    gen_think = prompts.render(item, True)
    assert full == gen_think + think + '\n'
    assert gen_think.endswith('<|im_start|>assistant\n<think>\n')
    assert prompts.render(item, False).endswith('<think>\n\n</think>\n\n')
    assert nothink == '\\boxed{2}<|im_end|>'


def test_nothink_trace_variant_matches_template():
  """The non-thinking "trace" variant: prompt_nothink + target + "\\n" is the template's rendering of the turn whose
  content is trace + blank line + final (and the "final" variant likewise)."""
  item = schema.stage0_item(prompts.math_content('1+1?'))
  msgs = prompts.messages(item)
  trace, final = 'Let me add.\n\n1 + 1 = 2.', 'So the answer is \\boxed{2}.'
  for content, target in ((trace + '\n\n' + final, schema.target_nothink_trace(trace, final)),
                          (final, schema.targets(trace, final)[1]),
                          (final, schema.target_nothink_trace('', final))):
    full = prompts._template().render(  # pylint: disable=protected-access
        messages=msgs + [dict(role='assistant', content=content)], add_generation_prompt=False, enable_thinking=False)
    assert full == prompts.render(item, False) + target + '\n'
    assert prompts.render(item, False).endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
  assert schema.target_nothink_trace(trace, final) == trace + '\n\n' + final + '<|im_end|>'
  with pytest.raises(ValueError):
    schema.target_nothink_trace('a </think> b', final)


def test_split_r1_and_native():
  t, f = schema.split_r1('Let me think.\n</think>\n<answer>\nSo \\boxed{3}\n</answer>')
  assert (t, f) == ('Let me think.', 'So \\boxed{3}')
  with pytest.raises(ValueError):
    schema.split_r1('no close tag <answer>x</answer>')
  with pytest.raises(ValueError):
    schema.split_r1('a</think>b</think><answer>x</answer>')
  t, f = schema.split_native('<think>\nhmm\n</think>\n\nIt is \\boxed{1}')
  assert (t, f) == ('hmm', 'It is \\boxed{1}')


def _rows(groups):
  return [dict(id=f'r{k}', group=g, order=k) for k, g in enumerate(groups)]


def test_halves_alternate_by_group_and_nest():
  rows = schema.assign_halves(_rows(['a', 'a', 'b', 'c', 'c', 'c', 'd', 'e', 'f', 'g']))
  assert [r['half'] for r in rows] == [0, 0, 1, 0, 0, 0, 1, 0, 1, 0]
  for n in (4, 6, 10):
    p = schema.size_parts(rows, n)
    assert len(p['full']) == n
    assert not {r['group'] for r in p['a3_sft']} & {r['group'] for r in p['a3_rl']}
    assert len(p['a3_sft']) + len(p['a3_rl']) == n
  small, big = schema.size_parts(rows, 4), schema.size_parts(rows, 10)
  for part in ('a3_sft', 'a3_rl'):
    assert [r['order'] for r in big[part]] == list(range(len(big[part])))
    assert [r['id'] for r in big[part][:len(small[part])]] == [r['id'] for r in small[part]]   # prefix
  assert [r['id'] for r in big['a3_sft']] == ['r0', 'r1', 'r3', 'r4', 'r5', 'r7', 'r9']
  with pytest.raises(ValueError):
    schema.size_parts(rows, 11)


def test_write_parquet_schema(tmp_path):
  r = {c: '' for c in schema.COLUMNS}
  r.update({c: 0 for c in schema.INT_COLUMNS})
  r.update(images=[schema.BUCKET + '/x/y.png'])
  schema.write_parquet(tmp_path / 'a.parquet', [r])
  import pyarrow.parquet as pq
  t = pq.read_table(tmp_path / 'a.parquet')
  assert t.column_names == list(schema.COLUMNS) and t.num_rows == 1
  bad = dict(r)
  bad.pop('meta')
  with pytest.raises(ValueError):
    schema.write_parquet(tmp_path / 'b.parquet', [bad])


@pytest.mark.skipif(not TOK, reason='QWEN35_TOKENIZER not set')
def test_row_counts_tokens():
  tok = schema.Tok(TOK)
  item = schema.stage0_item(prompts.image_question_content('gs://b/i.png', 'What?'))
  r = schema.row(item, id='x', domain='charts', split='train', order=0, group='g', half=0, answer='1',
                 grade=dict(kind='vero'), trace='t', final='\\boxed{1}', source='s', tok=tok, image_tokens=100)
  base = max(tok.n(r['prompt_think']), tok.n(r['prompt_nothink']))
  assert r['prompt_tokens'] == base + 100 - 1
  assert json.loads(r['prompt'])[0]['content'][0] == dict(type='image', image='gs://b/i.png')
  assert r['images'] == ['gs://b/i.png']
  assert r['sft_target_think'].endswith('<|im_end|>') and tok.tok.token_to_id('<|im_end|>') == 248046
  assert tok.tok.encode('a<|im_end|>', add_special_tokens=False).ids[-1] == 248046


def test_image_tokens_grid():
  # a 768x512 chart: area tier 589,824 (>= 393,216), aspect 3:2 -> 960x640 grid -> 30*20 = 600 tokens
  assert schema.image_tokens(768, 512) == 600


# ---- graders ------------------------------------------------------------------------------------------------------

def test_math_grader():
  g = dict(kind='math', answer='\\frac{1}{2}')
  out = graders.grade(g, 'reasoning\n</think>\n\nSo \\boxed{0.5}', True)
  assert out['correct'] == 1.0 and out['format_ok'] and out['reward'] == pytest.approx(1.0)
  out = graders.grade(g, 'So \\boxed{3}', False)
  assert out['correct'] == 0.0 and out['format_ok'] and out['reward'] == pytest.approx(0.2)
  out = graders.grade(g, 'never closed \\boxed{0.5}', True)   # thinking mode without </think>: no answer
  assert out['reward'] == 0.0
  out = graders.grade(g, 'So \\boxed{0.5}', False, finish_reason='length')
  assert out['reward'] == 0.0
  out = graders.grade(json.dumps(g), 'So 0.5', False)
  assert out['reward'] == 0.0 and not out['format_ok']


def test_accept_reject_and_vero():
  out = graders.grade(dict(kind='accept_reject', label='Reject'), '\\boxed{reject}', False)
  assert out['correct'] == 1.0 and out['reward'] == pytest.approx(1.0)
  out = graders.grade(dict(kind='accept_reject', label='Reject'), '\\boxed{Accept}', False)
  assert out['correct'] == 0.0 and out['reward'] == pytest.approx(0.2)
  g = dict(kind='vero', ground_truth='1.12', reward_type='numeric', tolerance='0.05')
  assert graders.grade(g, 'x \\boxed{1.1}', False)['correct'] == 1.0
  assert graders.grade(g, 'x \\boxed{2}', False)['correct'] == 0.0


def _db(path):
  con = sqlite3.connect(path)
  con.executescript('CREATE TABLE t (id INTEGER, name TEXT, v REAL);'
                    "INSERT INTO t VALUES (1,'a',1.0),(2,'b',2.5),(3,'b',2.5);")
  con.commit()
  con.close()


def test_sql_grader(tmp_path):
  _db(tmp_path / 'S1.db')
  g = dict(kind='sql', answer='SELECT name FROM t WHERE v > 2', db='S1')
  ok = graders.grade(g, 'Here:\n```sql\nSELECT name FROM t WHERE v >= 2.5\n```', False, sql_db_root=tmp_path)
  assert ok['correct'] == 1.0 and ok['format_ok'] and ok['reward'] == pytest.approx(1.0)
  # multiset: a duplicate row lost is a mismatch
  bad = graders.grade(g, '```sql\nSELECT DISTINCT name FROM t WHERE v > 2\n```', False, sql_db_root=tmp_path)
  assert bad['correct'] == 0.0 and bad['format_ok'] and bad['reward'] == pytest.approx(0.2)
  err = graders.grade(g, '```sql\nSELEC name FROM t\n```', False, sql_db_root=tmp_path)
  assert err['reward'] == 0.0 and not err['format_ok']
  none = graders.grade(g, 'SELECT name FROM t', False, sql_db_root=tmp_path)
  assert none['reward'] == 0.0
  # order matters only when the gold orders
  g2 = dict(kind='sql', answer='SELECT id FROM t ORDER BY id DESC', db='S1')
  assert graders.grade(g2, '```sql\nSELECT id FROM t ORDER BY id\n```', False, sql_db_root=tmp_path)['correct'] == 0
  assert graders.grade(g2, '```sql\nSELECT id FROM t ORDER BY -id\n```', False, sql_db_root=tmp_path)['correct'] == 1
  g3 = dict(kind='sql', answer='SELECT id FROM t', db='S1')
  assert graders.grade(g3, '```sql\nSELECT id FROM t ORDER BY id DESC\n```', False, sql_db_root=tmp_path)['correct'] == 1
  # int vs float values compare equal; the last block counts
  g4 = dict(kind='sql', answer='SELECT 1', db='S1')
  assert graders.grade(g4, '```sql\nSELECT 2\n```\n```SQL\nSELECT 1.0\n```', False, sql_db_root=tmp_path)['correct'] == 1


def test_sql_readonly_and_timeout(tmp_path):
  _db(tmp_path / 'S1.db')
  rows, err = sql_exec.run(tmp_path / 'S1.db', 'DELETE FROM t')
  assert rows is None and err.startswith('error')
  rows, err = sql_exec.run(tmp_path / 'S1.db', 'SELECT 1; SELECT 2')
  assert rows is None
  slow = ('WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c')
  rows, err = sql_exec.run(tmp_path / 'S1.db', slow, timeout_s=0.5)
  assert err == 'timeout'
  assert sql_exec.run(tmp_path / 'S1.db', 'SELECT count(*) FROM t')[0] == [(3,)]
  assert sql_exec.has_order_by("SELECT a FROM t ORDER  BY a") and not sql_exec.has_order_by("SELECT 'order by' FROM t")
  with pytest.raises(FileNotFoundError):
    sql_exec.run(tmp_path / 'missing.db', 'SELECT 1')


# ---- builder helpers ------------------------------------------------------------------------------------------------

def test_tables_ddl_and_phrasing():
  ddl = build_sql.tables_ddl('CREATE TABLE a ( id int, x Varchar );\nCREATE TABLE IF NOT EXISTS "B" (y int)\n'
                             'CREATE TABLE `c`(z int);')
  assert set(ddl) == {'a', 'b', 'c'} and ddl['b'].endswith(';') and ddl['a'].startswith('CREATE TABLE a')
  assert build_sql.pick_question(dict(verbose='...', structured='Give ids.', casual='ids?')) == ('structured', 'Give ids.')
  assert build_sql.pick_question(dict(verbose=None)) is None
  assert build_sql.final_of(' SELECT 1 ') == '```sql\nSELECT 1\n```'
  assert sql_exec.extract_sql(build_sql.final_of('SELECT 1')) == 'SELECT 1'


def test_chart_helpers():
  assert build_charts.norm_q('What is the VALUE of A?\nPlease reason step by step, and put your final answer within '
                             '\\boxed{}.') == 'what is the value of a'
  from PIL import Image
  import io
  im = Image.new('RGB', (64, 48), (255, 255, 255))
  for x in range(32):
    for y in range(48):
      im.putpixel((x, y), (x * 8, 0, 0))
  b1, b2 = io.BytesIO(), io.BytesIO()
  im.save(b1, 'PNG')
  im.resize((128, 96)).save(b2, 'JPEG', quality=95)
  d1, d2 = build_charts.dhash(b1.getvalue()), build_charts.dhash(b2.getvalue())
  assert bin(d1 ^ d2).count('1') <= build_charts.DH_MAX_DIST and build_charts.near(d1, [d2])
  assert not build_charts.near(build_charts.dhash(_png((255, 255, 255))), [build_charts.dhash(_png((250, 250, 250)))])
  assert build_charts.img_info(b2.getvalue()) == ('jpg', 128, 96)


@pytest.mark.skipif(not TOK, reason='QWEN35_TOKENIZER not set')
def test_build_sql_end_to_end(tmp_path, monkeypatch):
  """build_sql.main on a synthetic SQaLe layout: one question per schema, dev first, halves, filters, test subset."""
  pytest.importorskip('sqale')
  import pyarrow as pa
  import pyarrow.parquet as pq
  hf = tmp_path / 'hf'
  qd, sd = hf / 'SQaLe-2-text-to-SQL-Queries/data', hf / 'SQaLe-2-text-to-SQL-Schemas/data'
  qd.mkdir(parents=True)
  sd.mkdir(parents=True)

  def schemas(prefix, n):
    out = []
    for k in range(n):
      rows = [dict(id=i, name=f'n{i}', score=float(i % 3)) for i in range(5)]
      out.append(dict(schema_id=f'{prefix}{k:03d}', full_schema='CREATE TABLE items ( id int8 NOT NULL, name Varchar, '
                      'score float8 );\nCREATE TABLE other ( x int );', schema_content=json.dumps(dict(items=rows)),
                      number_of_tables=2))
    return out

  def questions(sch, per):
    out = []
    for s in sch:
      for j in range(per):
        sql = ['SELECT name FROM items WHERE score > 0', 'SELECT id FROM items ORDER BY id DESC',
               'SELECT name FROM items WHERE score > 99', 'SELECT nope FROM items'][j % 4]
        out.append(dict(question_id=f"{s['schema_id']}_q{j}", schema_id=s['schema_id'], sql=sql, difficulty='simple',
                        questions=dict(verbose=None if j == 1 else f'Question {j}?', structured='Structured?',
                                       evidence_supported=None, requirements_list=None, short_ambiguous=None,
                                       short_high_level=None, casual=None, spelling_grammar_mistakes=None),
                        relevant_tables=json.dumps(['items']), number_of_relevant_tables=1,
                        execution_result=json.dumps([])))
    return out

  tr_s, te_s = schemas('schema_', 40), schemas('schema_t', 5)
  pq.write_table(pa.Table.from_pylist(tr_s), sd / 'train-00000-of-00001.parquet')
  pq.write_table(pa.Table.from_pylist(te_s), sd / 'test-00000-of-00001.parquet')
  pq.write_table(pa.Table.from_pylist(questions(tr_s, 4)), qd / 'train-00000-of-00001.parquet')
  pq.write_table(pa.Table.from_pylist(questions(te_s, 4)), qd / 'test-00000-of-00001.parquet')
  monkeypatch.setattr(build_sql, 'N_DEV', 6)
  monkeypatch.setattr(build_sql, 'N_TEST', 8)
  monkeypatch.setattr(build_sql, 'SIZES', (10, 20))
  build_sql.main(['build', '--hf', str(hf), '--dbs', str(tmp_path / 'dbs'), '--tokenizer', TOK, '--out',
                  str(tmp_path / 'out'), '--workers', '2', '--train-schemas', '40'])
  out = tmp_path / 'out/sql'
  m = json.loads((out / 'manifest.json').read_text())
  dev = pq.read_table(out / 'dev.parquet').to_pylist()
  full = pq.read_table(out / 'train/n20/full.parquet').to_pylist()
  test = pq.read_table(out / 'test/sqale_test.parquet').to_pylist()
  assert len(dev) == 6 and len(full) == 20 and len(test) == 8
  assert not {r['group'] for r in dev} & {r['group'] for r in full}
  assert len({r['group'] for r in full}) == 20          # one question per schema
  assert [r['half'] for r in full] == [k % 2 for k in range(20)]
  assert all(r['id'].endswith(('_q0', '_q1')) for r in full + dev)   # q2 (empty) and q3 (error) never win
  r = full[0]
  assert r['sft_target_nothink'] == f"```sql\n{r['answer']}\n```<|im_end|>"
  assert 'CREATE TABLE items' in r['prompt_nothink'] and 'CREATE TABLE other' not in r['prompt_nothink']
  meta = json.loads(r['meta'])
  assert meta['style'] == ('structured' if r['id'].endswith('_q1') else 'verbose')
  g = json.loads(r['grade'])
  ok = graders.grade(g, r['sft_target_nothink'][:-len('<|im_end|>')], False, sql_db_root=tmp_path / 'dbs')
  assert ok['reward'] == pytest.approx(1.0)
  assert m['sizes']['10']['groups_in_both_halves'] == 0 and m['dev'] == 6


def _png(color, size=(64, 48), seed=None):
  """A PNG: flat colour, or seeded noise when seed is given (distinct images with distinct hashes)."""
  from PIL import Image
  import io
  import random
  b = io.BytesIO()
  im = Image.new('RGB', size, color)
  if seed is not None:
    rnd = random.Random(seed)
    im.putdata([tuple(rnd.randrange(256) for _ in range(3)) for _ in range(size[0] * size[1])])
  im.save(b, 'PNG')
  return b.getvalue()


@pytest.mark.skipif(not TOK, reason='QWEN35_TOKENIZER not set')
def test_build_charts_end_to_end(tmp_path, monkeypatch):
  """build_charts.main with the Hugging Face fetches stubbed: dev from split_groups, decontamination, filters."""
  import hashlib
  import pyarrow as pa
  import pyarrow.parquet as pq
  merged = tmp_path / 'merged'
  merged.mkdir()
  imgs = {}
  rows = []
  for k in range(60):
    raw = _png((0, 0, 0), seed=k)
    sha = hashlib.sha256(raw).hexdigest()
    imgs[sha] = raw
    q = 'What is the title?' if k == 7 else f'What is value {k}?'   # k == 7: a ChartQA test question
    tgt = f'<think>\nlook {k}\n</think>\n\nIt is \\boxed{{{k}}}' if k != 9 else 'no think tags \\boxed{9}'
    rows.append(dict(id=f'row{k}', data_source='evochart' if k % 2 else 'reachqa', reward_type='numeric',
                     ground_truth=str(k), tolerance='0.05', prompt_text=q + '\n' + prompts.BOXED_SUFFIX,
                     vero_file='f.parquet', vero_row=k, image_original_sha256=sha, image_sha256=sha, target=tgt,
                     image_original_width=64, image_original_height=48))
  rows.append(dict(rows[0], id='other', data_source='infographic_vqa'))   # not a chart source
  pq.write_table(pa.Table.from_pylist(rows), merged / 'chart_ocr-00000.parquet')
  test_raw = imgs[rows[11]['image_original_sha256']]   # row 11's image is a ChartQA test image

  def fake_fetch(rs, out_dir, threads):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for r in rs:
      (Path(out_dir) / f"{r['image_original_sha256']}.png").write_bytes(imgs[r['image_original_sha256']])
    return {p.stem: p.name for p in Path(out_dir).iterdir()}

  def fake_chartqa(work):
    d = Path(work) / 'images/chartqa_test'
    d.mkdir(parents=True, exist_ok=True)
    (d / '00000.png').write_bytes(test_raw)
    t = dict(row=0, question='What is the title?', answer='A', type='human_test', name='00000.png', w=64, h=48,
             sha=hashlib.sha256(test_raw).hexdigest(), dhash=build_charts.dhash(test_raw))
    return [t], dict(repo='x')

  monkeypatch.setattr(build_charts, 'fetch_vero', fake_fetch)
  monkeypatch.setattr(build_charts, 'chartqa_test', fake_chartqa)
  monkeypatch.setattr(build_charts, 'STAGE0_SPLIT', tmp_path / 'none.json')
  monkeypatch.setattr(schema, 'DEV', 10)
  monkeypatch.setattr(schema, 'SIZES', (10, 20))
  build_charts.main(['--merged', str(merged), '--work', str(tmp_path / 'work'), '--tokenizer', TOK, '--out',
                     str(tmp_path / 'out'), '--chunk', '7'])
  out = tmp_path / 'out/charts'
  m = json.loads((out / 'manifest.json').read_text())
  full = pq.read_table(out / 'train/n20/full.parquet').to_pylist()
  dev = pq.read_table(out / 'dev.parquet').to_pylist()
  ids = {r['id'] for r in full}
  assert len(full) == 20 and len(dev) == 10 and not ids & {r['id'] for r in dev}
  assert 'other' not in ids | {r['id'] for r in dev}
  for bad in ('row7', 'row9', 'row11'):
    assert bad not in ids
  r = full[0]
  assert r['images'][0].startswith('gs://rebecca_east5/qwen35-08b-per-domain/data/charts/images/vero/')
  assert r['image_tokens'] == schema.image_tokens(64, 48) and r['prompt_think'].count('<|image_pad|>') == 1
  assert r['sft_target_think'].startswith('look ') and r['sft_target_nothink'].startswith('It is \\boxed{')
  assert sum(m['drops'].values()) == m['examined'] - 20


@pytest.mark.skipif(not TOK, reason='QWEN35_TOKENIZER not set')
def test_build_paperscorer_end_to_end(tmp_path, monkeypatch):
  """build_paperscorer.main with the Hugging Face reads stubbed: balanced nested train, halves within label, dev =
  stage 0's balanced dev, page cap, paired Text test."""
  import pyarrow as pa
  import pyarrow.parquet as pq
  import build_paperscorer as bp
  import splits as s0splits
  protocol = json.loads((HERE.parent / 'stage0/protocol.json').read_text())
  keys = protocol['external']['paperscorer_keys']
  work = tmp_path / 'work'
  td = work / 'paperscorer-text'
  (td / 'iclr').mkdir(parents=True)
  (td / 'manifest.json').write_text(json.dumps(dict(keys={k: dict(release_name='rel', release_split=s)
                                                             for s, k in keys.items()})))
  rows, meta = [], {}
  for split, n in (('train', 40), ('validation', 12), ('test', 9)):
    for k in range(n):
      pid = f'{split}{k:03d}'
      lab = 'Accept' if k % 3 == 0 else 'Reject'
      rows.append(dict(paper_id=pid, label=lab, references=[['rel', split]], content=f'Paper {pid} body. ' * 50))
      pages = 40 if k == 0 else 3        # paper 0 of each split has too many pages for the cap
      meta[pid] = dict(content='Title\nAbstract' + '<image>' * pages, sizes=[[1700, 2200]] * pages,
                       sha256=['x'] * pages)
  rows.append(dict(paper_id='novision', label='Accept', references=[['rel', 'train']], content='x'))
  pq.write_table(pa.Table.from_pylist(rows), td / 'iclr' / 'part-0.parquet')
  monkeypatch.setattr(bp, 'vision_ids', lambda w, n: {'f0': [[r['paper_id'] for r in rows if r['paper_id'] != 'novision']]})
  monkeypatch.setattr(bp, 'fetch_pages', lambda w, ids, wanted, n: (work / 'pages', {i: meta[i] for i in wanted}))
  monkeypatch.setattr(bp, 'TRAIN_PER_LABEL', 6)
  monkeypatch.setattr(bp, 'SIZES', (4, 8, 12))
  monkeypatch.setattr(bp, 'N_DEV', 6)
  monkeypatch.setattr(bp, 'STAGE0_TEST', 4)
  bp.main(['--work', str(work), '--tokenizer', TOK, '--out', str(tmp_path / 'out')])
  out = tmp_path / 'out/paperscorer_vision'
  m = json.loads((out / 'manifest.json').read_text())
  full = pq.read_table(out / 'train/n12/full.parquet').to_pylist()
  n4 = pq.read_table(out / 'train/n4/full.parquet').to_pylist()
  dev = pq.read_table(out / 'dev.parquet').to_pylist()
  tv = pq.read_table(out / 'test/iclr_balanced_test.parquet').to_pylist()
  tt = pq.read_table(out / 'test/iclr_balanced_test_text.parquet').to_pylist()
  labs = [r['answer'] for r in full]
  assert labs == ['Accept', 'Reject'] * 6 and [r['answer'] for r in n4] == ['Accept', 'Reject'] * 2
  assert [r['half'] for r in full] == [0, 0, 1, 1] * 3
  assert 'novision' not in {r['id'] for r in full}
  rel = {s: [dict(id=r['paper_id'], label=r['label']) for r in rows if r['references'][0][1] == s and r['paper_id'] != 'novision']
         for s in ('validation',)}
  assert [r['id'] for r in dev] == s0splits.balanced('paperscorer', rel['validation'], 6)
  assert [r['id'] for r in tv] == [r['id'] for r in tt] and len(tv) == 9
  big = next(r for r in tv if r['id'] == 'test000')
  assert json.loads(big['meta'])['pages_kept'] < 40 and big['prompt_tokens'] <= 24576
  assert big['prompt_think'].count('<|image_pad|>') == json.loads(big['meta'])['pages_kept'] == len(big['images'])
  assert full[0]['sft_target_think'] == '\n</think>\n\n\\boxed{Accept}<|im_end|>'
  assert tt[0]['domain'] == 'paperscorer_text' and tt[0]['images'] == []
  assert m['truncation']['test_papers_with_pages_dropped'] >= 1


def test_sql_exec_hardening(tmp_path):
  _db(tmp_path / 'S1.db')
  db = tmp_path / 'S1.db'
  for bad in (f"ATTACH DATABASE '{tmp_path}/x.db' AS x", 'PRAGMA journal_mode = WAL', 'CREATE TABLE z (a)',
              "SELECT load_extension('x')"):
    rows, err = sql_exec.run(db, bad)
    assert rows is None and err, bad
  assert not (tmp_path / 'x.db').exists()
  assert not sql_exec.has_order_by('SELECT * FROM (SELECT id FROM t ORDER BY id) s')
  assert not sql_exec.has_order_by('SELECT id, rank() OVER (ORDER BY v) FROM t')
  assert not sql_exec.has_order_by('SELECT id FROM t -- ORDER BY id')
  assert sql_exec.has_order_by('SELECT id FROM t /* c */ ORDER /* c */ BY id')
  assert sql_exec.normalize(b'ab') != sql_exec.normalize('6162')
  assert sql_exec.normalize(1.0000000000001) == sql_exec.normalize(1) and sql_exec.normalize(1.234561) != sql_exec.normalize(1.234562)
  rows, err = sql_exec.run(db, 'WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c LIMIT 5) SELECT x FROM c')
  assert err is None and rows == [(1,), (2,), (3,), (4,), (5,)]
  # a failed gold is not cached
  with pytest.raises(RuntimeError):
    sql_exec.compare(db, 'SELECT missing FROM t', 'SELECT 1')


def test_order_by_literal_with_comment_marker():
  assert sql_exec.has_order_by("SELECT '--' AS marker, 1 AS id ORDER BY id")
  assert sql_exec.has_order_by("SELECT '/*' AS a FROM t ORDER BY a")
  assert not sql_exec.has_order_by("SELECT 1 /* 'x' ORDER BY 1 */")


@pytest.mark.skipif(not TOK, reason='QWEN35_TOKENIZER not set')
def test_add_trace_variant_upgrades_v1(tmp_path):
  """A v1 folder (written without the new columns) gains them; rows, order and other columns unchanged."""
  import pyarrow.parquet as pq
  import add_trace_variant
  tok = schema.Tok(TOK)
  d = tmp_path / 'math'
  rows = []
  for k in range(6):
    r = schema.row(schema.stage0_item(prompts.math_content(f'q{k}')), id=f'p{k}', domain='math', split='train',
                   order=k, group=f'g{k}', half=k % 2, answer='1', grade=dict(kind='math', answer='1'),
                   trace=f'think {k}' if k else '', final='\\boxed{1}', source='s', tok=tok)
    rows.append(r)
  v1 = [c for c in schema.COLUMNS if c not in ('sft_target_nothink_trace', 'target_tokens_nothink_trace')]
  import pyarrow as pa
  files = {}
  for rel, rs in (('train/n6/full.parquet', rows), ('dev.parquet', rows[:2])):
    (d / rel).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([{c: r[c] for c in v1} for r in rs]), d / rel)
    files[rel] = dict(sha256=add_trace_variant.common.sha256_file(d / rel), rows=len(rs))
  (d / 'manifest.json').write_text(json.dumps(dict(domain='math', schema='qwen35-08b-per-domain-data-v1', files=files)))
  add_trace_variant.main([str(d), TOK])
  out = pq.read_table(d / 'train/n6/full.parquet').to_pylist()
  assert [r['id'] for r in out] == [r['id'] for r in rows]
  assert out[0]['sft_target_nothink_trace'] == out[0]['sft_target_nothink']           # no trace
  assert out[1]['sft_target_nothink_trace'] == 'think 1\n\n\\boxed{1}<|im_end|>'
  assert all(o[c] == r[c] for o, r in zip(out, rows) for c in v1)
  m = json.loads((d / 'manifest.json').read_text())
  assert m['schema'] == schema.SCHEMA and 'nonthinking_trace' in m['variants']
  assert m['files']['train/n6/full.parquet']['sha256'] == add_trace_variant.common.sha256_file(d / 'train/n6/full.parquet')
