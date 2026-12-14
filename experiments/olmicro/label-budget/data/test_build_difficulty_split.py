"""build_difficulty_split.py on a synthetic 512-row pool and difficulty table (no real data, no TPU).
  uv run --no-project --with pytest --with pyarrow --with pandas python -I -m pytest -q test_build_difficulty_split.py
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_difficulty_split as bds  # noqa: E402  pylint: disable=wrong-import-position
from build_reshuffled_sft import epoch_order  # noqa: E402  pylint: disable=wrong-import-position

B, K = 512, 256


def sha(p):
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def world(tmp_path):
  pool = tmp_path / 'pool'
  pool.mkdir()
  ids = [f'p{i:04d}' for i in range(B + 40)]   # the pool is longer than B
  src = ['cn_k12' if i % 3 else 'olympiads' for i in range(len(ids))]
  qs = [f'question number {i}' for i in range(len(ids))]
  qs[400] = 'Question  number 7'    # row 400 (R0 RL side) repeats row 7's question (R0 SFT side), another answer
  prompt = [100 + i % 7 for i in range(len(ids))]
  trace = [1000 + (i * 37) % 900 for i in range(len(ids))]
  pq.write_table(pa.table({'problem_id': ids, 'source': src, 'problem': qs, 'tokens': [a + b for a, b in zip(prompt, trace)],
                           'prompt_tokens': prompt}), pool / 'pool.parquet')
  pq.write_table(pa.table({'problem': qs[:B], 'answer': ['1'] * B, 'problem_id': ids[:B],
                           'uuid': ids[:B], 'source': src[:B]}), pool / f'rl-b{B}.parquet')
  (pool / f'sft-b{B}-r1.jsonl').write_text(''.join(json.dumps({'messages': [{'role': 'user', 'content': f'q{i}'}]}) + '\n'
                                                   for i in range(B)))
  (pool / 'manifest.json').write_text(json.dumps({'files': {n: sha(pool / n) for n in
                                                            ('pool.parquet', f'rl-b{B}.parquet', f'sft-b{B}-r1.jsonl')}}))
  # pass rate: 0/4 for most (60%), so the cut falls inside the 0/4 tie and trace length decides
  n_correct = [0 if i % 5 < 3 else (i % 5) for i in range(B)]
  d = pd.DataFrame({'problem_id': ids[:B], 'pool_row': range(B), 'source': src[:B], 'n_samples': 4, 'n_correct': n_correct,
                    'pass_rate': [c / 4 for c in n_correct], 'trace_tokens': trace[:B]})
  diff = tmp_path / 'per_problem.parquet'
  d.to_parquet(diff)
  (tmp_path / 'recipe.json').write_text(json.dumps({'training_rows': K, 'train_jsonl_name': f'x/sft-b{B}-r050-ep3.jsonl'}))
  return pool, diff, tmp_path / 'out', d


def run(pool, diff, out, *extra):
  return subprocess.run([sys.executable, '-I', str(HERE / 'build_difficulty_split.py'), str(pool), str(diff), str(out),
                         '--budget', str(B), '--r0-recipe', str(Path(pool).parent / 'recipe.json'), *extra],
                        capture_output=True, text=True, check=False)


def test_the_split_routes_the_hardest_to_sft_and_breaks_ties_by_trace_length(world):
  pool, diff, out, d = world
  r = run(pool, diff, out)
  assert r.returncode == 0, r.stderr
  s = json.loads((out / 'summary.json').read_text())
  recs = d.to_dict('records')
  want = sorted(range(B), key=lambda i: (recs[i]['pass_rate'], -recs[i]['trace_tokens'],
                                         hashlib.sha256(recs[i]['problem_id'].encode()).hexdigest()))
  hard, easy = sorted(want[:K]), sorted(want[K:])
  assert max(d.pass_rate[hard]) <= min(d.pass_rate[easy])   # no easier problem on the SFT side
  assert s['cut']['split_by_trace_length'] is True          # the cut fell inside the 0/4 tie
  zero = [i for i in range(B) if recs[i]['n_correct'] == 0]
  hard_zero = [i for i in hard if recs[i]['n_correct'] == 0]
  rest_zero = [i for i in zero if i not in hard]
  assert min(d.trace_tokens[hard_zero]) >= max(d.trace_tokens[rest_zero])   # longer traces go to SFT first
  rl1 = pq.read_table(out / 'rl-diffsplit-r1-easy.parquet').column('problem_id').to_pylist()
  hard_q = {bds.question_key(f'question number {i}' if i != 400 else 'Question  number 7') for i in hard}
  assert set(rl1) <= {recs[i]['problem_id'] for i in easy} and not hard_q & {bds.question_key(
      'Question  number 7' if r == 'p0400' else f"question number {int(r[1:])}") for r in rl1}
  rl0 = pq.read_table(out / f'rl-diffsplit-r0-rows{K}-{B - 1}.parquet').column('problem_id').to_pylist()
  assert rl0 == [f'p{i:04d}' for i in range(K, B) if i != 400]          # row 400 repeats SFT row 7's question
  assert s['rl_dropped_as_sft_question_repeats']['r0'] == ['p0400']
  assert s['sides']['r1_sft_hard']['rows'] == K and s['r0_recipe_training_rows'] == K
  assert s['files'] == {n: sha(out / n) for n in s['files']}


def test_the_sft_file_has_the_r_sweep_layout(world):
  pool, diff, out, d = world
  assert run(pool, diff, out, '--epochs', '3', '--seed', '42').returncode == 0
  s = json.loads((out / 'summary.json').read_text())
  lines = (pool / f'sft-b{B}-r1.jsonl').read_bytes()[:-1].split(b'\n')
  recs = d.to_dict('records')
  hard = sorted(sorted(range(B), key=lambda i: bds.hardness_key(recs[i]))[:K])
  rows = [lines[i] for i in hard]
  n = 128 * (K // 128)
  got = (out / s['sft']['file']).read_bytes()[:-1].split(b'\n')
  for e in range(3):
    assert got[e * n:(e + 1) * n] == [rows[i] for i in epoch_order(rows, 42 + e)[:n]]
  assert len(got) == 3 * n + K - n and s['sft']['updates'] == 3 * (K // 128)


def test_it_never_overwrites(world):
  pool, diff, out, _ = world
  assert run(pool, diff, out).returncode == 0
  r = run(pool, diff, out)
  assert r.returncode != 0 and 'refusing to overwrite' in (r.stderr + r.stdout)


@pytest.mark.parametrize('bad', ['missing_problem', 'pool_row', 'n_samples', 'pass_rate', 'source', 'null_pass_rate',
                                 'all_eight', 'fractional', 'trace_tokens'])
def test_an_inconsistent_difficulty_table_is_refused_before_writing(world, bad):
  pool, diff, out, d = world
  d = d.copy()
  if bad == 'missing_problem':
    d = d.iloc[1:]
  elif bad == 'pool_row':
    d.loc[3, 'pool_row'] = 7
  elif bad == 'n_samples':
    d.loc[3, 'n_samples'] = 8
  elif bad == 'pass_rate':
    d.loc[3, 'pass_rate'] = 0.75 if d.loc[3, 'n_correct'] != 3 else 0.0
  elif bad == 'source':
    d.loc[3, 'source'] = 'aops_forum' if d.loc[3, 'source'] != 'aops_forum' else 'cn_k12'
  elif bad == 'null_pass_rate':
    d['pass_rate'] = d['pass_rate'].astype('float64')
    d.loc[3, 'pass_rate'] = float('nan')
  elif bad == 'all_eight':
    d['n_samples'] = 8
    d['pass_rate'] = d['n_correct'] / 8
  elif bad == 'fractional':
    d['n_correct'] = d['n_correct'].astype('float64')
    d.loc[3, 'n_correct'] = 1.5
    d.loc[3, 'pass_rate'] = 1.5 / 4
  else:
    d.loc[3, 'trace_tokens'] = d.loc[3, 'trace_tokens'] + 1
  d.to_parquet(diff)
  r = run(pool, diff, out)
  assert r.returncode != 0 and not (out / 'summary.json').exists()


def test_a_pool_file_that_differs_from_its_manifest_is_refused(world):
  pool, diff, out, _ = world
  with open(pool / f'sft-b{B}-r1.jsonl', 'a') as f:
    f.write('{"messages": []}\n')
  r = run(pool, diff, out)
  assert r.returncode != 0 and 'manifest' in r.stderr and not out.exists()


@pytest.mark.parametrize('recipe', [{'training_rows': K // 2, 'train_jsonl_name': f'x/sft-b{B}-r025-ep3.jsonl'},
                                    {'training_rows': K, 'train_jsonl_name': f'x/sft-b{B}-r100-ep3.jsonl'}])
def test_only_the_r050_recipe_of_this_budget_sets_r0s_boundary(world, recipe):
  pool, diff, out, _ = world
  (Path(pool).parent / 'recipe.json').write_text(json.dumps(recipe))
  r = run(pool, diff, out)
  assert r.returncode != 0 and 'r = 0.5 SFT recipe' in r.stderr and not out.exists()
