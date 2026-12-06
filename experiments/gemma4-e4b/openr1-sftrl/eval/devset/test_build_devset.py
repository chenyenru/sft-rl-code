"""Tests for the hard-math dev set builder (python3 -I -m pytest -q eval/devset/test_build_devset.py).

Unit tests cover answer extraction, normalization, quotas and the matcher; the integration tests check the written files
(structure, pinned protocol sections) and that a rebuild from the pinned inputs is byte-identical (about 25 s).
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_devset as b  # noqa: E402
from overlap import Matcher, flagged, norm_answer, tokens  # noqa: E402


def test_last_boxed():
  assert b.last_boxed(r'so $\boxed{\frac{1}{2}}$.') == r'\frac{1}{2}'
  assert b.last_boxed(r'\boxed{1} then \boxed{\{a, b\}}') == r'\{a, b\}'
  assert b.last_boxed(r'answer \fbox{42}') == '42'
  assert b.last_boxed(r'\boxed {x^{2}+1}') == 'x^{2}+1'
  assert b.last_boxed('no box here') is None
  assert b.last_boxed(r'\boxed{unclosed') is None
  assert b.last_boxed(r'\boxed{\{1, 2\} \cup \}x}') == r'\{1, 2\} \cup \}x'   # escaped braces never close a box
  assert b.boxed_all(r'so $d=\boxed{-3}$. (Note: \boxed{3} is wrong.)') == ['-3', '3']


def test_figure_filter():
  assert b.FIGURE.search('The two squares shown share the same center.')
  assert b.FIGURE.search('See 4.png for the layout.')
  assert not b.FIGURE.search('Find the number of positive integers below 1000 that are shown to be prime numbers'[:44])


@pytest.mark.parametrize('x,y,equal', [
    (r'\frac\pi2', r'\frac{\pi}{2}', True), (r'\frac12', r'\tfrac{1}{2}', True), (r'\dfrac{\sqrt{2}}{3}', r'\frac{\sqrt{2}}{3}', True),
    (r'\frac{1}{23}', r'\frac{12}{3}', False), (r'14,\!400', '14,400', True), (r'\left( 3, \frac{\pi}{2} \right)', r'(3,\frac{\pi}{2})', True),
    ('898', '0898', False)])
def test_norm_answer(x, y, equal):
  assert (norm_answer(x) == norm_answer(y)) is equal


def test_tokens_keep_commands_with_shared_prefixes():
  assert tokens(r'$a \leftarrow b$') == ['a', 'leftarrow', 'b']
  assert tokens(r'\frac12 + \frac{1}{2}') == ['1', '2', '1', '2']


def test_quotas():
  q = b.quotas({'x': 50, 'y': 30, 'z': 20}, 10)
  assert q == {'x': 5, 'y': 3, 'z': 2}
  q = b.quotas({'a': 1, 'b': 1, 'c': 1}, 2)
  assert sum(q.values()) == 2 and q == {'a': 1, 'b': 1, 'c': 0}   # ties: larger stratum, then key
  with pytest.raises(SystemExit):
    b.quotas({'a': 3}, 4)


def test_matcher_flags_rewordings_and_skips_unrelated():
  queries = ['Find the number of ordered pairs $(m,n)$ of positive integers such that $20m + 12n = 2012$.',
             'Compute $\\sqrt{242}$.']
  m = Matcher(queries, ['34', '11\\sqrt{2}'])
  copy = 'Example 3  Find the number of ordered pairs (m, n) of positive integers with 20m+12n=2012.'
  hits = {i: (e, c8, c4, am) for i, e, c8, c4, am in m.scan(copy, '34')}
  assert 0 in hits and flagged(*hits[0])
  unrelated = 'A bag holds 3 red and 5 blue marbles. What is the probability of drawing two red marbles?'
  assert not any(flagged(e, c8, c4, am) for i, e, c8, c4, am in m.scan(unrelated, '3/28'))
  short = m.scan('Problem 2. Simplify and compute $\\sqrt{242}$ exactly.', '0')
  assert any(i == 1 and c8 == 1.0 for i, e, c8, c4, am in short)   # a short query inside a longer text is a copy


def test_flagged_thresholds():
  assert flagged(True, 0, 0, False)
  assert flagged(False, 0.5, 0, False) and not flagged(False, 0.49, 0.49, False)
  assert flagged(False, 0, 0.2, True) and not flagged(False, 0, 0.19, True)


def test_written_files_structure():
  rows = [json.loads(l) for l in (HERE / 'benchmarks.jsonl').read_text().splitlines()]
  p = json.loads((HERE / 'protocol.json').read_text())
  na, nb = b.TARGET['A'], b.TARGET['B']
  assert p['benchmarks']['math500']['problems'] == na and p['benchmarks']['aime26']['problems'] == nb
  assert len(rows) == na + nb and [r['idx'] for r in rows] == list(range(na + nb))
  assert all(set(r) == {'idx', 'problem_id', 'source', 'problem', 'answer', 'n'} and r['n'] == b.N for r in rows)
  assert [r['source'] for r in rows] == ['math500'] * na + ['aime26'] * nb
  assert all(r['problem_id'].startswith('math500-dva-') for r in rows[:na])
  assert all(r['problem_id'].startswith('aime26-dvb-') for r in rows[na:])
  assert len({r['problem_id'] for r in rows}) == na + nb and len({r['problem'] for r in rows}) == na + nb
  assert all(0 <= int(r['answer']) <= 999 for r in rows[na:])
  assert not any(b.FIGURE.search(r['problem']) and '[asy]' not in r['problem'] for r in rows)
  for bad in ('math500-dva-39193a654053', 'math500-dva-77592e03f2a6',   # review findings: RL rewording, wrong last box,
              'math500-dva-5ad60f98ed73', 'math500-dva-80257733d77d', 'math500-dva-8619a9f48a7a',   # same-answer rewordings
              'math500-dva-87a2f3968144', 'math500-dva-df5ecf8140ba', 'aime26-dvb-e8d7e823e042',
              *b.MANUAL_DROP):                                          # and the unreliable golds
    assert bad not in {r['problem_id'] for r in rows}
  assert p['benchmarks_sha256'] == hashlib.sha256((HERE / 'benchmarks.jsonl').read_bytes()).hexdigest()
  assert p['schema'] == b.SCHEMA and p['chunks'] == b.CHUNKS and p['benchmark_order'] == ['math500', 'aime26']
  pinned = json.loads(subprocess.run(['git', '-C', str(b.REPO), 'show', f'{b.PIN}:experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json'],
                                     capture_output=True, check=True).stdout)
  for key in ('prompt', 'sampling', 'scoring', 'engine', 'runtime', 'conversion'):
    assert p[key] == pinned[key], key
  assert set(p) == set(pinned)
  sel = json.loads((HERE / 'selection.json').read_text())
  assert sel['benchmarks_sha256'] == p['benchmarks_sha256'] and sel['stats']['control']['missed'] == []
  assert [c['problem_id'] for c in sel['chosen']] == [r['problem_id'] for r in rows]
  # the test benchmarks never appear verbatim in the dev set
  tests = {' '.join(json.loads(l)['problem'].split()) for l in (b.REPO / b.LOCAL['tests'][0]).read_text().splitlines() if l.strip()}
  assert not tests & {' '.join(r['problem'].split()) for r in rows}


def test_rebuild_is_identical():
  r = subprocess.run([sys.executable, '-I', str(HERE / 'build_devset.py'), '--check'], capture_output=True, text=True, timeout=600)
  assert r.returncode == 0 and r.stdout.strip().endswith('identical'), r.stdout[-500:] + r.stderr[-500:]
