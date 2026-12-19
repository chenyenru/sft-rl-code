"""SQLite execution and result comparison for the Text-to-SQL domain (SQaLe), used by graders.py and build_sql.py.

  extract_sql(answer_part)      the last ```sql ... ``` block (case-insensitive tag), stripped; None if there is none
  run(db_path, sql, timeout_s)  (rows | None, error | None): one statement on a read-only, immutable connection with an
                                authorizer that allows reads only (SELECT, READ, FUNCTION, RECURSIVE: no ATTACH, PRAGMA,
                                writes or schema changes), stopped after timeout_s (progress handler every 1,000 VM
                                steps), after MAX_ROWS rows or MAX_BYTES of result text/blobs, and with SQLite's heap
                                capped at HEAP_LIMIT (PRAGMA hard_heap_limit, process-wide)
  compare(db, gold, pred)       dict(match, executes, detail): rows compared as a multiset (collections.Counter of
                                tuples), or as a list when the gold query orders its result (a top-level ORDER BY, outside
                                parentheses, comments and literals); values after normalize() (floats to 12 significant
                                digits, so 1 == 1.0; blobs kept apart from text)
Successful gold results are cached per (db path, size, mtime, sql) in the process (at most GOLD_CACHE_MAX entries);
failures are never cached. Not a sandbox: the grader runs the model's SQL in-process, bounded as above.
"""
import collections
import os
import re
import sqlite3
import time
from pathlib import Path

TIMEOUT_S = 5.0
MAX_ROWS = 100_000
MAX_BYTES = 64 << 20
HEAP_LIMIT = 2 << 30
GOLD_CACHE_MAX = 4096
_SQL_BLOCK = re.compile(r'```[ \t]*sql[ \t]*\n(.*?)```', re.S | re.I)
_GOLD_CACHE = collections.OrderedDict()
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
            getattr(sqlite3, 'SQLITE_RECURSIVE', 33)}


def default_root():
  return os.environ.get('SQALE_DB_ROOT', 'dbs')


def extract_sql(text):
  blocks = _SQL_BLOCK.findall(text or '')
  if not blocks:
    return None
  s = blocks[-1].strip()
  return s or None


_TOKENS = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?(?:\*/|$)", re.S)


def _strip(sql):
  """sql with comments removed and string / identifier literals emptied, scanned left to right in one pass (so a
  comment marker inside a literal, or a quote inside a comment, is read as SQLite reads it)."""
  return _TOKENS.sub(lambda m: ' ' if m.group(0).startswith(('--', '/*')) else "''", sql)


def has_order_by(sql):
  """A top-level ORDER BY (paren depth 0, so not one inside a subquery or a window's OVER (...))."""
  s = _strip(sql)
  depth, top = 0, []
  for ch in s:
    if ch == '(':
      depth += 1
      top.append(' ')
    elif ch == ')':
      depth = max(0, depth - 1)
      top.append(' ')
    else:
      top.append(ch if depth == 0 else ' ')
  return re.search(r'\border\s+by\b', ''.join(top), re.I) is not None


def normalize(v):
  if isinstance(v, float):
    if v != v:   # NaN
      return ('nan',)
    return float(f'{v:.12g}')
  if isinstance(v, (bytes, memoryview)):
    return ('blob', bytes(v).hex())
  return v


def _authorizer(action, *_):
  return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def run(db_path, sql, timeout_s=TIMEOUT_S):
  db_path = Path(db_path)
  if not db_path.exists():
    raise FileNotFoundError(f'no database {db_path}')   # an infrastructure error, not a model failure
  con = sqlite3.connect(f'file:{db_path}?mode=ro&immutable=1', uri=True, timeout=1.0, check_same_thread=False)
  try:
    con.execute(f'PRAGMA hard_heap_limit = {HEAP_LIMIT}')
    con.set_authorizer(_authorizer)
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1_000)
    cur = con.execute(sql)
    out, size = [], 0
    while True:
      batch = cur.fetchmany(1000)
      if not batch:
        break
      for r in batch:
        size += sum(len(v) if isinstance(v, (str, bytes)) else 8 for v in r)
        out.append(tuple(normalize(v) for v in r))
      if len(out) > MAX_ROWS:
        return None, f'more than {MAX_ROWS} rows'
      if size > MAX_BYTES:
        return None, f'result over {MAX_BYTES >> 20} MiB'
    return out, None
  except sqlite3.OperationalError as e:
    return None, 'timeout' if 'interrupted' in str(e) else f'error: {e}'
  except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError, MemoryError) as e:
    return None, f'error: {type(e).__name__}: {e}'
  finally:
    con.close()


def gold_rows(db_path, gold, timeout_s=TIMEOUT_S):
  st = Path(db_path).stat()
  key = (str(db_path), st.st_size, st.st_mtime_ns, gold)
  if key in _GOLD_CACHE:
    _GOLD_CACHE.move_to_end(key)
    return _GOLD_CACHE[key], None
  rows, err = run(db_path, gold, max(timeout_s, TIMEOUT_S) * 2)
  if err is None:
    _GOLD_CACHE[key] = rows
    while len(_GOLD_CACHE) > GOLD_CACHE_MAX:
      _GOLD_CACHE.popitem(last=False)
  return rows, err


def same(gold_sql, g_rows, p_rows):
  if has_order_by(gold_sql):
    return g_rows == p_rows
  return collections.Counter(g_rows) == collections.Counter(p_rows)


def compare(db_path, gold, pred, timeout_s=TIMEOUT_S):
  g_rows, g_err = gold_rows(db_path, gold, timeout_s)
  if g_err:
    raise RuntimeError(f'gold query fails on {db_path}: {g_err}')   # the build drops such questions
  p_rows, p_err = run(db_path, pred, timeout_s)
  if p_err:
    return dict(match=False, executes=False, detail=p_err)
  ok = same(gold, g_rows, p_rows)
  return dict(match=ok, executes=True, detail='match' if ok else f'mismatch ({len(p_rows)} vs {len(g_rows)} rows)')
