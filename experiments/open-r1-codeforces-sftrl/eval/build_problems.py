"""Build the held-out Codeforces eval inputs (eval/protocol.json) from the low-data split; stdlib only, deterministic.

Inputs (written by split.py and pack_fixtures.py on the controller, under /tmp/open-r1-codeforces-lowdata):
  holdout/problems.jsonl      the 100 held-out problems (problem_id, question, rating, checked_official_cases, ...)
  official-fixtures.sqlite    fixtures(id, split, cases, data = zlib JSON [[stdin, stdout], ...]) for the rl and holdout splits
  sft/problems.jsonl, rl/problems.jsonl, the SFT train.jsonl   checked for overlap with the holdout
Outputs:
  eval/problems.jsonl         one row per problem in holdout order: idx, problem_id, source, problem (= question, the SFT
                              user turn), answer (= problem_id, the fixtures key, as the RL split's answer column), n, rating,
                              official_cases. Committed; hosts read it from the clone.
  holdout-fixtures.sqlite     the same schema with only the 100 holdout rows, blobs copied byte for byte, inserted in idx
                              order in one transaction. Not committed: the launcher copies it to the TPU host (into GCP).
Prints one JSON line with both sha256s, the fixtures content digest and the counts (protocol.json "benchmarks_sha256",
"fixtures").
"""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

HERE = Path(__file__).resolve().parent
SPLIT = Path('/tmp/open-r1-codeforces-lowdata')
RUN = HERE.parents[1] / 'gemma4-e4b/openr1-sftrl/runs'
SOURCE = 'codeforces-holdout'
SAMPLES = 4
SCHEMA = 'CREATE TABLE fixtures(id TEXT PRIMARY KEY, split TEXT NOT NULL, cases INTEGER NOT NULL, data BLOB NOT NULL)'


def require(ok, why):
  """A check that also holds under python -O."""
  if not ok:
    raise SystemExit(f'build_problems: {why}')


def read_jsonl(path):
  with open(path, encoding='utf-8') as f:
    return [json.loads(line) for line in f if line.strip()]


def sha256_file(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_digest(rows):
  """sha256 over (id, split, cases, sha256(data)) in order: the fixtures' identity, independent of the SQLite file layout."""
  h = hashlib.sha256()
  for pid, split, cases, data in rows:
    h.update(json.dumps([pid, split, cases, hashlib.sha256(data).hexdigest()]).encode() + b'\n')
  return h.hexdigest()


def check_disjoint(holdout, splits, sft_train):
  """The holdout shares no problem_id or normalized prompt hash with the SFT and RL splits, and no SFT row's user turn
  is a holdout question. Every check is required: a missing or empty input fails."""
  ids = {r['problem_id'] for r in holdout}
  hashes = {r['normalized_prompt_sha256'] for r in holdout}
  for name, rows in splits.items():
    require(rows, f'no {name} problems to check against')
    require(not ids & {r['problem_id'] for r in rows}, f'holdout problem ids overlap {name}')
    require(not hashes & {r['normalized_prompt_sha256'] for r in rows}, f'holdout prompts overlap {name}')
  questions = {r['question'] for r in holdout}
  rows = 0
  with open(sft_train, encoding='utf-8') as f:
    for line in f:
      turns = [m['content'] for m in json.loads(line)['messages'] if m['role'] == 'user']
      require(len(turns) == 1 and turns[0] not in questions, 'an SFT row asks a holdout question')
      rows += 1
  require(rows, f'{sft_train} has no rows')
  return rows


def build(holdout_path, fixtures_path, problems_out, fixtures_out, sft_problems, rl_problems, sft_train, sft_recipe):
  want = json.loads(Path(sft_recipe).read_text())['train_jsonl_sha256']
  require(sha256_file(sft_train) == want, f'{sft_train} is not the SFT data of {sft_recipe} (train_jsonl_sha256)')
  holdout = read_jsonl(holdout_path)
  ids = [r['problem_id'] for r in holdout]
  require(len(ids) == len(set(ids)) == 100, f'expected 100 distinct holdout problems, got {len(ids)}')
  require(all(r['official_suite_complete'] for r in holdout), 'every holdout problem must have its complete official suite')
  sft_rows = check_disjoint(holdout, dict(sft=read_jsonl(sft_problems), rl=read_jsonl(rl_problems)), sft_train)

  src = sqlite3.connect(Path(fixtures_path).resolve().as_uri() + '?mode=ro', uri=True)
  try:
    found = {pid: (split, cases, data) for pid, split, cases, data in
             src.execute("SELECT id, split, cases, data FROM fixtures WHERE split = 'holdout'")}
  finally:
    src.close()
  require(set(found) == set(ids), f'holdout fixtures do not match the problems: {sorted(set(found) ^ set(ids))[:5]}')
  rows = []
  for r in holdout:
    split, cases, data = found[r['problem_id']]
    require(cases == r['checked_official_cases'] == len(json.loads(zlib.decompress(data))) and cases > 0, f'case count of {r["problem_id"]}')
    rows.append((r['problem_id'], split, cases, bytes(data)))

  problems_out, fixtures_out = Path(problems_out), Path(fixtures_out)
  lines = [json.dumps(dict(idx=i, problem_id=r['problem_id'], source=SOURCE, problem=r['question'], answer=r['problem_id'],
                           n=SAMPLES, rating=r['rating'], official_cases=r['checked_official_cases']), ensure_ascii=False)
           for i, r in enumerate(holdout)]
  problems_out.parent.mkdir(parents=True, exist_ok=True)
  tmp = problems_out.with_name(f'.{problems_out.name}.tmp')
  tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
  tmp.replace(problems_out)

  fixtures_out.parent.mkdir(parents=True, exist_ok=True)
  tmp = fixtures_out.with_name(f'.{fixtures_out.name}.tmp')
  tmp.unlink(missing_ok=True)
  db = sqlite3.connect(tmp)
  try:
    db.execute('PRAGMA page_size = 4096')
    db.execute(SCHEMA)
    with db:   # one transaction: the same inputs give the same file bytes (same SQLite library)
      db.executemany('INSERT INTO fixtures VALUES (?, ?, ?, ?)', rows)
    require(db.execute('PRAGMA quick_check').fetchone() == ('ok',), 'quick_check of the new fixtures DB failed')
  finally:
    db.close()
  tmp.replace(fixtures_out)
  return dict(problems=len(rows), samples_per_problem=SAMPLES, official_cases=sum(r[2] for r in rows),
              benchmarks_sha256=sha256_file(problems_out), fixtures_sha256=sha256_file(fixtures_out),
              fixtures_content_sha256=content_digest(rows), fixtures_bytes=fixtures_out.stat().st_size,
              checked_sft_rows=sft_rows, holdout_sha256=sha256_file(holdout_path))


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--holdout', default=SPLIT / 'holdout/problems.jsonl', type=Path)
  ap.add_argument('--fixtures', default=SPLIT / 'official-fixtures.sqlite', type=Path)
  ap.add_argument('--sft-problems', default=SPLIT / 'sft/problems.jsonl', type=Path)
  ap.add_argument('--rl-problems', default=SPLIT / 'rl/problems.jsonl', type=Path)
  ap.add_argument('--sft-train', default=RUN / 'gemma4-e4b-openr1-codeforces-lowdata-sft/train.jsonl', type=Path)
  ap.add_argument('--sft-recipe', default=RUN / 'gemma4-e4b-openr1-codeforces-lowdata-sft/recipe.json', type=Path)
  ap.add_argument('--problems-out', default=HERE / 'problems.jsonl', type=Path)
  ap.add_argument('--fixtures-out', default=RUN / 'gemma4-e4b-openr1-codeforces-eval/holdout-fixtures.sqlite', type=Path)
  a = ap.parse_args()
  print(json.dumps(build(a.holdout, a.fixtures, a.problems_out, a.fixtures_out, a.sft_problems, a.rl_problems, a.sft_train,
                         a.sft_recipe)))


if __name__ == '__main__':
  main()
