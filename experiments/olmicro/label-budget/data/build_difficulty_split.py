"""Data for the difficulty split (DESIGN-DIFFICULTY-SPLIT.md, option B: user 2026-12-14 "B: 2 arms, 200 steps").

Two arms at r = 0.5 of B = 20,000, SFT and RL on disjoint halves (K = the r = 0.5 SFT recipe's training_rows, 10,000,
read from --r0-recipe so R0's boundary stays the one its existing checkpoint was trained on; Codex c20261214-003141):
  R1 routed:  SFT on the K hardest B problems for the base model, RL on the other B - K.
  R0 random:  SFT on pool rows 0..K-1 (the existing r = 0.5 SFT set and checkpoint, not rebuilt here), RL on rows K..B-1.
Hardness comes from the base-difficulty table (eval/difficulty_merge.py per_problem.parquet: one row per B problem with
pool_row, problem_id, source, n_samples, n_correct, pass_rate, trace_tokens). Hardest first means n_correct ascending
(the exact count; every problem has --samples samples), then trace_tokens descending (a longer teacher trace stands for a harder problem; it correlates with source), then
sha256(problem_id) ascending (fixed, recomputable). The cut takes the first K of that order.

Inputs are checked before anything is written:
- the pool files against manifest.json (sft-b{B}-r1.jsonl, rl-b{B}.parquet, pool.parquet);
- the pool's first B rows, in order, against the RL file's problem_ids. SFT line i is pool row i: the SFT file carries
  no id, so its sha256 against the manifest stands for the order;
- the difficulty table covering exactly the B problems once each, with pool_row and source equal to the pool's,
  n_samples = --samples (4) for every problem, integral n_correct in 0..n_samples, a non-null pass_rate equal to
  n_correct / n_samples, and trace_tokens equal to the pool's tokens - prompt_tokens.
Disjointness by question, not only by row: the pool drops repeats on normalized question AND answer, so a few questions
recur with differently written answers (4 pairs in B=20K, e.g. rows 841 and 14,263). For each arm, an RL row whose
normalized question (build_set.tokens_ops, as build_pool.py) equals one of that arm's SFT questions is dropped from RL
and listed in summary.json.

Writes to OUT_DIR (refuses to overwrite any file):
- sft-diffsplit-r1-hard{K}-ep{E}.jsonl: R1's SFT rows (pool order), laid out exactly as build_reshuffled_sft.py lays out
  an r-sweep file (a new sha256 permutation per epoch, seeds seed..seed+E-1, 128 * (K // 128) trained rows per epoch,
  then the last epoch's dropped rows), so run_sft.py takes it with the r-sweep recipe ("epochs_in_file": true).
- rl-diffsplit-r1-easy.parquet: R1's RL rows (rl-b{B}.parquet rows, pool order, same columns), near-duplicates dropped.
- rl-diffsplit-r0-rows{K}-{B-1}.parquet: R0's RL rows, near-duplicates dropped.
- summary.json: inputs and their sha256s, the cut (pass rate and trace length at the boundary, ties across it), and per
  side: rows, pass-rate histogram, source mix, trace-length median and p90, plus every output's sha256.

  uv run --no-project --with pyarrow --with pandas python -I build_difficulty_split.py POOL_DIR PER_PROBLEM_PARQUET OUT_DIR \
      [--budget 20000] [--samples 4] [--epochs 3] [--seed 42] [--r0-recipe ../sft/recipe-olmicro27b-sft-b20k-r050.json]
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'experiments/gemma4-e4b/openr1-sftrl/bigsft'))
from build_reshuffled_sft import BATCH, epoch_order, sha256  # noqa: E402  pylint: disable=wrong-import-position


def hardness_key(row):
  """Sort key, hardest first: correct count ascending, teacher trace length descending, sha256(problem_id) ascending."""
  return (int(row['n_correct']), -int(row['trace_tokens']), hashlib.sha256(row['problem_id'].encode()).hexdigest())


def question_key(text):
  import build_set  # pylint: disable=import-outside-toplevel
  return ' '.join(build_set.tokens_ops(text))


def reshuffled_blocks(rows, epochs, seed):
  """The r-sweep layout of build_reshuffled_sft.py for these rows: [(epoch block)...] then the last epoch's dropped rows."""
  k = len(rows)
  n = BATCH * (k // BATCH)
  if n == 0:
    raise SystemExit(f'fewer than {BATCH} SFT rows')
  orders = [epoch_order(rows, seed + e) for e in range(epochs)]
  for o in orders:
    if sorted(o) != list(range(k)):
      raise RuntimeError('an epoch order is not a permutation')
  if epochs > 1 and any(orders[e] == orders[f] for e in range(epochs) for f in range(e)):
    raise RuntimeError('two epochs share one order')
  return orders, n, [o[:n] for o in orders] + [orders[-1][n:]]


def side_stats(d):
  tl = sorted(d['trace_tokens'])
  q = lambda p: int(tl[int(p * (len(tl) - 1))])   # noqa: E731
  return dict(rows=len(d), pass_rate_hist={str(k): int(v) for k, v in sorted(collections.Counter(d['n_correct']).items())},
              mean_pass_rate=round(float(d['pass_rate'].mean()), 4),
              source_mix={k: int(v) for k, v in sorted(collections.Counter(d['source']).items())},
              trace_tokens_median=q(0.5), trace_tokens_p90=q(0.9))


def main():
  import pandas as pd  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  ap = argparse.ArgumentParser()
  ap.add_argument('pool')
  ap.add_argument('difficulty')
  ap.add_argument('out')
  ap.add_argument('--budget', type=int, default=20000)
  ap.add_argument('--samples', type=int, default=4)
  ap.add_argument('--epochs', type=int, default=3)
  ap.add_argument('--r0-recipe', default=str(HERE.parent / 'sft' / 'recipe-olmicro27b-sft-b20k-r050.json'))
  ap.add_argument('--seed', type=int, default=42)
  a = ap.parse_args()
  B = a.budget
  recipe = json.loads(Path(a.r0_recipe).read_text())
  K = int(recipe['training_rows'])   # R0's SFT rows: its checkpoint's own data
  # only the r = 0.5 recipe of this budget is R0's (Codex c20261214-003622: another share's recipe moves the boundary)
  if 2 * K != B or not Path(str(recipe.get('train_jsonl_name', ''))).name.startswith(f'sft-b{B}-r050-'):
    raise SystemExit(f"{a.r0_recipe} is not the r = 0.5 SFT recipe of B={B} (training_rows {K}, "
                     f"train_jsonl_name {recipe.get('train_jsonl_name')!r})")
  if not 0 < K < B or a.epochs < 1 or a.samples < 1:
    raise SystemExit(f'need 0 < training_rows ({K}) < --budget ({B}), --epochs >= 1 and --samples >= 1')
  pool_dir, out = Path(a.pool), Path(a.out)
  manifest = json.loads((pool_dir / 'manifest.json').read_text())
  sft_name, rl_name = f'sft-b{B}-r1.jsonl', f'rl-b{B}.parquet'
  for name in ('pool.parquet', sft_name, rl_name):
    if sha256(pool_dir / name) != manifest['files'][name]:
      raise RuntimeError(f'{name} differs from the pool manifest')

  pool = pq.read_table(pool_dir / 'pool.parquet', columns=['problem_id', 'source', 'problem', 'tokens', 'prompt_tokens']) \
      .to_pandas().iloc[:B].reset_index(drop=True)
  rl = pq.read_table(pool_dir / rl_name)
  if rl.num_rows != B or rl.column('problem_id').to_pylist() != list(pool['problem_id']):
    raise RuntimeError(f'{rl_name} is not the first {B} pool rows in order')
  data = (pool_dir / sft_name).read_bytes()
  if not data.endswith(b'\n'):
    raise RuntimeError(f'{sft_name} does not end in a newline')
  lines = data[:-1].split(b'\n')
  if len(lines) != B or len(set(lines)) != B:
    raise RuntimeError(f'{sft_name}: {len(lines)} lines ({len(set(lines))} distinct), expected {B}')

  d = pd.read_parquet(a.difficulty)
  need = {'problem_id', 'pool_row', 'source', 'n_samples', 'n_correct', 'pass_rate', 'trace_tokens'}
  if not need <= set(d.columns):
    raise RuntimeError(f'difficulty table lacks {sorted(need - set(d.columns))}')
  if len(d) != B or d['problem_id'].duplicated().any() or set(d['problem_id']) != set(pool['problem_id']):
    raise RuntimeError(f'difficulty table has {len(d)} rows / {d.problem_id.nunique()} problems; want the {B} B problems once')
  d = d.set_index('problem_id').loc[list(pool['problem_id'])].reset_index()   # pool order
  if list(d['pool_row']) != list(range(B)) or list(d['source']) != list(pool['source']):
    raise RuntimeError('difficulty pool_row or source differs from the pool')
  if d[['n_samples', 'n_correct', 'pass_rate', 'trace_tokens']].isna().any().any():
    raise RuntimeError('null n_samples, n_correct, pass_rate or trace_tokens')
  if not (d['n_samples'] == a.samples).all():
    raise RuntimeError(f"samples per problem are {sorted(d['n_samples'].unique())}, want {a.samples} everywhere")
  if not (d['n_correct'] == d['n_correct'].round()).all() or not d['n_correct'].between(0, a.samples).all():
    raise RuntimeError('n_correct is not an integer in 0..n_samples everywhere')
  if ((d['n_correct'] / a.samples - d['pass_rate']).abs() > 1e-9).any():
    raise RuntimeError('pass_rate differs from n_correct / n_samples')
  if list(d['trace_tokens'].astype('int64')) != list(pool['tokens'] - pool['prompt_tokens']) or \
      not (d['trace_tokens'] == d['trace_tokens'].round()).all():
    raise RuntimeError("trace_tokens differ from the pool's tokens - prompt_tokens")

  recs = d.to_dict('records')
  order = sorted(range(B), key=lambda i: hardness_key(recs[i]))
  hard = sorted(order[:K])          # R1 SFT, pool order
  easy = sorted(order[K:])          # R1 RL, pool order
  if set(hard) & set(easy) or len(hard) + len(easy) != B:
    raise RuntimeError('the R1 halves overlap or miss rows')
  qkey = [question_key(t) for t in pool['problem']]
  def no_repeat(rl_rows, sft_rows):   # RL rows whose question is one of the arm's SFT questions are dropped
    seen = {qkey[i] for i in sft_rows}
    keep = [i for i in rl_rows if qkey[i] not in seen]
    return keep, [recs[i]['problem_id'] for i in rl_rows if qkey[i] in seen]
  easy, r1_dropped = no_repeat(easy, hard)
  r0_rl, r0_dropped = no_repeat(list(range(K, B)), list(range(K)))
  edge, nxt = recs[order[K - 1]], recs[order[K]]
  ties = sum(1 for r in recs if r['pass_rate'] == edge['pass_rate'])

  out.mkdir(parents=True, exist_ok=True)
  sft_rows = [lines[i] for i in hard]
  orders, n, blocks = reshuffled_blocks(sft_rows, a.epochs, a.seed)
  names = dict(sft=f'sft-diffsplit-r1-hard{K}-ep{a.epochs}.jsonl', r1_rl='rl-diffsplit-r1-easy.parquet',
               r0_rl=f'rl-diffsplit-r0-rows{K}-{B - 1}.parquet')
  for name in list(names.values()) + ['summary.json']:
    if (out / name).exists():
      raise SystemExit(f'{out / name} exists; refusing to overwrite')
  with open(out / names['sft'], 'xb') as f:
    for block in blocks:
      if block:
        f.write(b'\n'.join(sft_rows[i] for i in block) + b'\n')
  check = (out / names['sft']).read_bytes()[:-1].split(b'\n')   # read back
  trained = [check[e * n:(e + 1) * n] for e in range(a.epochs)]
  if len(check) != a.epochs * n + K - n or any(t != [sft_rows[i] for i in o[:n]] for t, o in zip(trained, orders)) \
      or sorted(trained[-1] + check[a.epochs * n:]) != sorted(sft_rows):
    raise RuntimeError(f"{names['sft']}: written blocks differ from the epoch orders")
  for key, idx in (('r1_rl', easy), ('r0_rl', r0_rl)):
    with open(out / names[key], 'xb') as f:   # never overwrite
      pq.write_table(rl.take(idx), f)
    back = pq.read_table(out / names[key]).column('problem_id').to_pylist()
    if back != [recs[i]['problem_id'] for i in idx]:
      raise RuntimeError(f'{names[key]}: rows differ from the split')

  summary = dict(
      design='experiments/olmicro/label-budget/DESIGN-DIFFICULTY-SPLIT.md (option B)', budget=B, sft_rows=K,
      pool=str(pool_dir), pool_sha256={k: manifest['files'][k] for k in ('pool.parquet', sft_name, rl_name)},
      difficulty=str(a.difficulty), difficulty_sha256=sha256(a.difficulty), samples_per_problem=int(d['n_samples'].iloc[0]),
      r0_recipe=str(a.r0_recipe), r0_recipe_training_rows=K,
      hardness='n_correct ascending, trace_tokens descending, sha256(problem_id) ascending; R1 SFT = the first K',
      rl_dropped_as_sft_question_repeats=dict(r1=r1_dropped, r0=r0_dropped),
      cut=dict(last_hard=dict(pass_rate=edge['pass_rate'], trace_tokens=int(edge['trace_tokens'])),
               first_easy=dict(pass_rate=nxt['pass_rate'], trace_tokens=int(nxt['trace_tokens'])),
               problems_at_cut_pass_rate=ties, split_by_trace_length=edge['pass_rate'] == nxt['pass_rate']),
      sft=dict(file=names['sft'], epochs=a.epochs, seeds=[a.seed + e for e in range(a.epochs)], rows_per_epoch=n,
               updates_per_epoch=n // BATCH, updates=a.epochs * n // BATCH, untrained_tail_rows=K - n),
      sides={'r1_sft_hard': side_stats(d.iloc[hard]), 'r1_rl_easy': side_stats(d.iloc[easy]),
             'r0_sft_rows': side_stats(d.iloc[:K]), 'r0_rl_rows': side_stats(d.iloc[r0_rl])},
      r0_sft='the existing r = 0.5 SFT set (first sft_rows pool rows) and its checkpoint; not rebuilt here',
      files={v: sha256(out / v) for v in names.values()})
  with open(out / 'summary.json', 'x') as f:
    f.write(json.dumps(summary, indent=1) + '\n')
  print(json.dumps({k: summary[k] for k in ('cut', 'sft', 'files')}), flush=True)


if __name__ == '__main__':
  main()
