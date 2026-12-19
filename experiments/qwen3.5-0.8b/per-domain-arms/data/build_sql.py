#!/usr/bin/env python3
"""Text-to-SQL data (SQaLe) for the Qwen3.5-0.8B per-domain arms, in the common schema (schema.py). Runs on a us-east5
TPU VM (downloads from Hugging Face there, never on the controller).

  build_sql.py --hf HF_DIR --dbs DBS_DIR --tokenizer TOKENIZER_JSON --out OUT [--workers 64]

Inputs (pinned): trl-lab/SQaLe-2-text-to-SQL-Queries @ QUERIES_REV (data/{train,test}-00000-of-00001.parquet) and
trl-lab/SQaLe-2-text-to-SQL-Schemas @ SCHEMAS_REV (data/train-000NN-of-00016.parquet, data/test-00000-of-00001.parquet),
fetched by `fetch` into HF_DIR. SQLite DBs are built with the `sqale` library (SQaLe >= 0.2.1, build_database) into
DBS_DIR/<schema_id>.db.

Rules (TRACK-D.md):
  - one phrasing per question: the first usable style in STYLES_PREF (verbose first); placeholder phrasings
    (sqale.is_usable_question) are skipped;
  - train/dev: ONE question per train schema (most schemas, most diversity; the split group is the schema).
    Schemas in order_key('sql', schema_id) order; per schema its questions in order_key('sql', 'q:' + question_id)
    order, the first that passes the filters is the schema's item. The first 500 schemas with an item are dev, the rest
    train (so dev and train share no schema, and dev is taken first as common.split_groups does);
  - test: the first 1,000 SQaLe test questions in order_key('sql:test', question_id) order that pass the filters;
  - prompt schema: the CREATE TABLE statements of the question's relevant_tables as SQLite stored them in the built DB
    (sqlite_master.sql; tables whose DDL SQLite refused are absent);
  - filters: the DB builds; every relevant table exists in it; the prompt (schema DDL of the
    question's relevant_tables + question) fits 4,096 tokens; the gold query executes within 10 s with 1..100,000
    rows (an empty gold result would reward any query that returns nothing).
  - SFT target answer-only: "```sql\\n<gold>\\n```".
"""
import argparse
import collections
import json
import multiprocessing as mp
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schema  # noqa: E402
import common  # noqa: E402
import sql_exec  # noqa: E402

QUERIES = dict(repo='trl-lab/SQaLe-2-text-to-SQL-Queries', revision='c6759aea27269716715ddd9aa2c31427b003f236')
SCHEMAS = dict(repo='trl-lab/SQaLe-2-text-to-SQL-Schemas', revision='cd774b9f7ff72670a9da2a79b69ba3c0a8876331')
STYLES_PREF = ('verbose', 'evidence_supported', 'structured', 'casual', 'requirements_list', 'short_high_level',
               'spelling_grammar_mistakes', 'short_ambiguous')
N_DEV, N_TEST, SIZES = 500, 1000, schema.SIZES
SYSTEM = None
PROMPT = ('Given the following SQLite database schema:\n\n```sql\n{ddl}\n```\n\n'
          'Write one SQLite query that answers the question below. Put the final query in a ```sql code block.\n\n'
          'Question: {question}')
_CREATE = re.compile(r'CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([`"\[]?)([^\s`"\]\(]+)\1?\]?\s*\(', re.I)


def fetch(hf_dir):
  import huggingface_hub as hub  # pylint: disable=import-outside-toplevel
  for spec, pats in ((QUERIES, ['data/*.parquet']), (SCHEMAS, ['data/*.parquet'])):
    hub.snapshot_download(spec['repo'], revision=spec['revision'], repo_type='dataset', token=False,
                          local_dir=Path(hf_dir) / spec['repo'].split('/')[1], allow_patterns=pats)


def tables_ddl(full_schema):
  """{table name (lower): its CREATE TABLE statement} from a full_schema DDL string."""
  out = {}
  ms = list(_CREATE.finditer(full_schema))
  for k, m in enumerate(ms):
    end = ms[k + 1].start() if k + 1 < len(ms) else len(full_schema)
    stmt = full_schema[m.start():end].strip()
    out.setdefault(m.group(2).lower(), stmt if stmt.endswith(';') else stmt + ';')
  return out


def pick_question(qs):
  """(style, text) of the first usable phrasing in STYLES_PREF order, or None."""
  try:
    from sqale import is_usable_question  # pylint: disable=import-outside-toplevel
  except ImportError:   # CPU tests without the library
    def is_usable_question(t):
      t = (t or '').strip()
      return bool(t) and t not in ('...', '<string>', 'simple', 'moderate', 'hard')
  for style in STYLES_PREF:
    t = (qs or {}).get(style)
    if t and is_usable_question(t):
      return style, t.strip()
  return None


def relevant(q):
  r = q['relevant_tables']
  return json.loads(r) if isinstance(r, str) else list(r)


def prompt_content(ddl, question):
  return [dict(type='text', text=PROMPT.format(ddl=ddl, question=question))]


def final_of(sql):
  return f'```sql\n{sql.strip()}\n```'


# ---- DB build (worker processes) -----------------------------------------------------------------------------------

def _build_one(args):
  schema_row, path = args
  path = Path(path)
  if path.exists():
    return schema_row['schema_id'], None
  try:
    from sqale import build_database  # pylint: disable=import-outside-toplevel
    tmp = path.with_suffix('.db.tmp')
    tmp.unlink(missing_ok=True)
    con = build_database(schema_row, str(tmp))
    if con is not None:
      con.close()
    tmp.replace(path)
    return schema_row['schema_id'], None
  except Exception as e:  # pylint: disable=broad-except
    return schema_row['schema_id'], f'{type(e).__name__}: {e}'[:300]


def db_ddl(db_path):
  """{table name (lower): its CREATE TABLE statement as SQLite stored it} of a built DB (tables whose DDL SQLite
  refused are absent, so a question needing one is dropped)."""
  con = sqlite3.connect(f'file:{db_path}?mode=ro&immutable=1', uri=True)
  try:
    rows = con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL").fetchall()
  finally:
    con.close()
  return {n.lower(): (q.strip() if q.strip().endswith(';') else q.strip() + ';') for n, q in rows}


def build_dbs(schema_files, ids, dbs, pool):
  """Builds DBS/<schema_id>.db for every id in ids, streaming the schema parquet row group by row group. Returns
  (found ids, build errors, ids missing from the dataset)."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  ids, errors, ddl = set(ids), {}, {}
  Path(dbs).mkdir(parents=True, exist_ok=True)
  if True:  # pylint: disable=using-constant-test
    for f in schema_files:
      pf = pq.ParquetFile(f)
      for g in range(pf.num_row_groups):
        sid = pf.read_row_group(g, columns=['schema_id']).column('schema_id').to_pylist()
        hit = [k for k, s in enumerate(sid) if s in ids]
        if not hit:
          continue
        t = pf.read_row_group(g)
        jobs = []
        for k in hit:
          r = t.slice(k, 1).to_pylist()[0]
          ddl[r['schema_id']] = True
          jobs.append((r, str(Path(dbs) / f"{r['schema_id']}.db")))
        for s, err in pool.imap_unordered(_build_one, jobs, chunksize=1):
          if err:
            errors[s] = err
  missing = ids - set(ddl)
  return ddl, errors, missing


# ---- items ---------------------------------------------------------------------------------------------------------

def _check(args):
  """(question_id, None | drop reason, n_rows, ref_match) for one candidate in a worker."""
  q, db, ddl_ok = args
  if not ddl_ok:
    return q['question_id'], 'relevant table without CREATE TABLE', 0, None
  rows, err = sql_exec.run(db, q['sql'], 10.0)
  if err:
    return q['question_id'], f"gold {'timeout' if err == 'timeout' else 'error'}", 0, None
  if not rows:
    return q['question_id'], 'gold result empty', 0, None
  ref = None
  try:
    er = q.get('execution_result')
    er = json.loads(er) if isinstance(er, str) else er
    if er is not None and len(rows) <= 50:
      ref = collections.Counter(tuple(sql_exec.normalize(v) for v in r) for r in er) == collections.Counter(rows)
  except (ValueError, TypeError):
    ref = None
  return q['question_id'], None, len(rows), ref


def candidate(q, ddl, tok):
  """(content, style, prompt tokens) or a drop reason string."""
  p = pick_question(q['questions'])
  if p is None:
    return 'no usable phrasing'
  tabs = relevant(q)
  stmts = [ddl.get(t.lower()) for t in tabs]
  if any(s is None for s in stmts):
    return 'relevant table not created in the SQLite DB'
  content = prompt_content('\n\n'.join(stmts), p[1])
  item = schema.stage0_item(content, SYSTEM)
  import prompts  # pylint: disable=import-outside-toplevel
  n = max(tok.n(prompts.render(item, True)), tok.n(prompts.render(item, False)))
  if n > schema.PROMPT_CAP:
    return f'prompt over {schema.PROMPT_CAP} tokens'
  if tok.n(schema.targets('', final_of(q['sql']))[0]) > schema.RESPONSE_CAP:
    return f'target over {schema.RESPONSE_CAP} tokens'
  return content, p[0], n


def mk_row(q, content, style, split, order, tok, n_samples, bench='', n_rows=None, ref=None):
  return schema.row(schema.stage0_item(content, SYSTEM), id=q['question_id'], domain='sql', split=split,
                    bench=bench, order=order, group=q['schema_id'], half=-1, answer=q['sql'],
                    grade=dict(kind='sql', answer=q['sql'], db=q['schema_id']), trace='', final=final_of(q['sql']),
                    source='sqale', tok=tok, n_samples=n_samples,
                    meta=dict(style=style, difficulty=q.get('difficulty'), relevant_tables=relevant(q),
                              gold_rows=n_rows, gold_matches_execution_result=ref))


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('cmd', choices=['fetch', 'build'])
  ap.add_argument('--hf', required=True)
  ap.add_argument('--dbs')
  ap.add_argument('--tokenizer')
  ap.add_argument('--out')
  ap.add_argument('--workers', type=int, default=32)
  ap.add_argument('--train-schemas', type=int, default=6000, help='train schemas (in order) to build DBs for')
  a = ap.parse_args(argv)
  N_TRAIN = max(SIZES)  # pylint: disable=invalid-name
  if a.cmd == 'fetch':
    fetch(a.hf)
    print('SQL fetch ok')
    return
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  tok = schema.Tok(a.tokenizer)
  qdir, sdir = Path(a.hf) / 'SQaLe-2-text-to-SQL-Queries/data', Path(a.hf) / 'SQaLe-2-text-to-SQL-Schemas/data'
  cols = ['question_id', 'schema_id', 'sql', 'difficulty', 'questions', 'relevant_tables', 'execution_result']
  qfiles = dict(train=qdir / 'train-00000-of-00001.parquet', test=qdir / 'test-00000-of-00001.parquet')
  qs = {s: pq.read_table(f, columns=cols).to_pylist() for s, f in qfiles.items()}
  counts_in = {s: len(v) for s, v in qs.items()}
  by_schema = collections.defaultdict(list)
  for q in qs['train']:
    by_schema[q['schema_id']].append(q)
  for v in by_schema.values():
    v.sort(key=lambda q: (common.order_key('sql', 'q:' + q['question_id']), q['question_id']))
  schema_order = sorted(by_schema, key=lambda s: (common.order_key('sql', s), s))
  test_order = sorted(qs['test'], key=lambda q: (common.order_key('sql:test', q['question_id']), q['question_id']))
  test_schemas = sorted({q['schema_id'] for q in qs['test']})
  if set(test_schemas) & set(by_schema):
    raise SystemExit('sql: train and test share schemas')
  sfiles = sorted(sdir.glob('*.parquet'))
  want = set(schema_order[:a.train_schemas]) | set(test_schemas)
  # one spawn pool for the run (the tokenizer's threads make fork unsafe); workers run sqlite only
  pool = mp.get_context('spawn').Pool(a.workers)
  found, db_err, missing = build_dbs(sfiles, want, a.dbs, pool)
  ddl_cache = {}

  def ddl_of(sid):
    if sid not in ddl_cache:
      ddl_cache[sid] = db_ddl(Path(a.dbs) / f'{sid}.db')
    return ddl_cache[sid]
  if missing:
    raise SystemExit(f'sql: {len(missing)} schemas not in the schemas dataset, e.g. {sorted(missing)[:3]}')
  print(f'SQL dbs built {len(want) - len(db_err)} errors {len(db_err)}', flush=True)

  drops = collections.Counter()
  examined_q = 0

  def checked(cands):
    """[(q, content, style, n, n_rows, ref) or None] for the candidates, the gold run in worker processes."""
    nonlocal examined_q
    pre, jobs = [], []
    for q in cands:
      examined_q += 1
      if q['schema_id'] in db_err:
        drops['database build failed'] += 1
        pre.append(None)
        continue
      c = candidate(q, ddl_of(q['schema_id']), tok)
      if isinstance(c, str):
        drops[c] += 1
        pre.append(None)
        continue
      pre.append(c)
      jobs.append((q, str(Path(a.dbs) / f"{q['schema_id']}.db"), True))
    res = {r[0]: r for r in pool.map(_check, jobs, chunksize=4)}
    out = []
    for q, c in zip(cands, pre):
      if c is None:
        out.append(None)
        continue
      _, why, n_rows, ref = res[q['question_id']]
      if why:
        drops[why] += 1
        out.append(None)
        continue
      out.append((q, c[0], c[1], c[2], n_rows, ref))
    return out

  # train / dev: one question per schema; candidates are tried per schema in order until one passes
  dev, train, schemas_examined, schemas_without = [], [], 0, 0
  pending = [list(by_schema[s]) for s in schema_order[:a.train_schemas]]
  idx = 0
  while idx < len(pending) and len(dev) + len(train) < N_DEV + N_TRAIN:
    block = pending[idx: idx + 256]
    chosen = [None] * len(block)
    left = list(range(len(block)))
    while left:
      firsts = [block[k].pop(0) for k in left]
      res = checked(firsts)
      nxt = []
      for k, r in zip(left, res):
        if r is not None:
          chosen[k] = r
        elif block[k]:
          nxt.append(k)
      left = nxt
    for r in chosen:
      schemas_examined += 1
      if len(dev) + len(train) >= N_DEV + N_TRAIN:
        break
      if r is None:
        schemas_without += 1
        continue
      q, content, style, n, n_rows, ref = r
      if len(dev) < N_DEV:
        dev.append(mk_row(q, content, style, 'dev', len(dev), tok, 4, n_rows=n_rows, ref=ref))
      else:
        train.append(mk_row(q, content, style, 'train', len(train), tok, 0, n_rows=n_rows, ref=ref))
    idx += 256
  if len(dev) < N_DEV or len(train) < N_TRAIN:
    raise SystemExit(f'sql: dev {len(dev)} train {len(train)} after {a.train_schemas} schemas; raise --train-schemas')
  train_drops = dict(drops)
  train_examined = examined_q
  schema.assign_halves(train)

  drops.clear()
  test, k = [], 0
  while len(test) < N_TEST and k < len(test_order):
    block = test_order[k:k + 512]
    for r in checked(block):
      if r is not None and len(test) < N_TEST:
        q, content, style, n, n_rows, ref = r
        test.append(mk_row(q, content, style, 'test', len(test), tok, 1, bench='sqale_test', n_rows=n_rows, ref=ref))
    k += 512
  test_drops = dict(drops)
  pool.close()
  pool.join()
  if len(test) < N_TEST:
    raise SystemExit(f'sql: only {len(test)} test questions pass')

  used = sorted({r['group'] for r in dev + train + test})
  dbs = {s: common.sha256_file(Path(a.dbs) / f'{s}.db') for s in used}
  ref_stats = collections.Counter(str(json.loads(r['meta'])['gold_matches_execution_result']) for r in dev + train + test)
  manifest = dict(
      sources=dict(queries=dict(QUERIES, files={k: common.sha256_file(v) for k, v in qfiles.items()}),
                   schemas=dict(SCHEMAS, files={f.name: common.sha256_file(f) for f in sfiles}),
                   tokenizer=dict(sha256=tok.sha256)),
      questions_in=counts_in, train_schemas=len(schema_order), test_schemas=len(test_schemas),
      db_build_errors=len(db_err), db_build_error_examples=dict(list(db_err.items())[:5]),
      train_dev=dict(schemas_examined=schemas_examined, schemas_without_item=schemas_without,
                     questions_examined=train_examined, drops=train_drops),
      test=dict(questions_examined=examined_q - train_examined, drops=test_drops, kept=len(test)),
      questions_examined_total=examined_q,
      gold_matches_execution_result=dict(ref_stats),
      dbs=dict(count=len(used), bucket=schema.gcs('sql', 'dbs'), sha256=dbs),
      styles=dict(collections.Counter(json.loads(r['meta'])['style'] for r in dev + train + test)),
      lengths=dict(prompt=schema.lengths(train, 'prompt_tokens'),
                   target_think=schema.lengths(train, 'target_tokens_think')),
      split_rule='one question per train schema; schemas in order_key("sql", schema_id) order; per schema the first '
                 'passing question in order_key("sql", "q:"+question_id) order; first 500 schemas -> dev, rest -> '
                 'train; test = first 1,000 passing SQaLe test questions in order_key("sql:test", question_id) order',
      phrasing=f'first usable of {list(STYLES_PREF)}', prompt=PROMPT, reward='0.8 x execution match + 0.2 x executes',
      halves='one question per schema, so halves alternate by row (= by schema): 0 = A3 SFT, 1 = A3 RL')
  m = schema.write_domain(a.out, 'sql', train, dev, {'sqale_test': test}, manifest, sizes=SIZES)
  print('SQL ' + json.dumps(dict(dev=len(dev), train=len(train), test=len(test), train_drops=train_drops,
                                 test_drops=test_drops, dbs=len(used), db_errors=len(db_err),
                                 ref=dict(ref_stats), sizes=m['sizes']), sort_keys=True))


if __name__ == '__main__':
  main()
