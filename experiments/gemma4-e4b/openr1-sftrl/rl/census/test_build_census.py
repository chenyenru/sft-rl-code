"""Tests for the census problem sample builder (python3 -I -m pytest -q rl/census/test_build_census.py).

Unit tests cover strata, the uuid join, the integer filter and the decontamination directions; the file tests check the written
files; the rebuild test runs build_census.py --check in the uv environment that has a Gemma 4 capable tokenizers (about 25 s).
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_census as b  # noqa: E402


def test_integer_answers():
  assert b.is_integer(' 42 ') and b.is_integer('-7') and b.is_integer('007')
  assert not b.is_integer('4.0') and not b.is_integer('1/2') and not b.is_integer('+3') and not b.is_integer(None)
  assert not b.is_integer('12, 13') and not b.is_integer('')


def test_boundaries_and_strata():
  values = list(range(1, 101))
  assert b.boundaries(values) == [25, 50, 75]
  assert [b.stratum_of(v, [25, 50, 75]) for v in (1, 25, 26, 50, 51, 75, 76, 100)] == [1, 1, 2, 2, 3, 3, 4, 4]
  assert Counter(b.stratum_of(v, b.boundaries(values)) for v in values) == {1: 25, 2: 25, 3: 25, 4: 25}
  assert b.boundaries([5, 1, 3]) == [1, 3, 5]


def test_r1_medians_drop_duplicate_uuids_and_other_splits():
  rows = [dict(uuid='a', split='default', correct_chars=[10, 30, 20]), dict(uuid='b', split='default', correct_chars=[1, 2]),
          dict(uuid='b', split='default', correct_chars=[3]), dict(uuid='c', split='extended', correct_chars=[5]),
          dict(uuid='d', split='default', correct_chars=[])]
  medians, stats = b.r1_medians(rows)
  assert medians == {'a': 20} and stats == dict(default_rows=4, duplicate_uuids=1)
  assert b.median([1, 2, 3, 4]) == 2.5


def test_devset_soft_constants_are_read_from_the_dev_set_builder():
  assert b.devset_constants() == (0.25, 0.10)


def test_contamination_directions():
  pool = [dict(problem='Find the number of ordered pairs of positive integers (a, b) with a + b = 1000 and no zero digit.',
               answer='738'),
          dict(problem='Let x be real. Solve for x: 2x + 3 = 11. Then compute the sum of the digits of 1000 x plus seven more.',
               answer='12'),
          dict(problem='A completely unrelated question about the colouring of a hexagonal board with three colours.', answer='5')]
  refs = [('tests:aime26', 'r1', 'Find the number of ordered pairs (a,b) of positive integers such that a+b=1000 and neither a nor '
           'b has a zero digit.', '738'),
          ('tests:math500', 'r2', 'Solve for x: 2x + 3 = 11.', '4')]
  hits = b.contamination(pool, refs, 0.25, 0.10)
  assert set(hits) == {0, 1}
  assert {h['direction'] for h in hits[0]} >= {'pool-in-ref'}
  # the short MATH-500 problem sits verbatim inside pool problem 1: caught in the reverse direction by the hard rule
  assert any(h['direction'] == 'ref-in-pool' and h['hard'] and h['ref_id'] == 'r2' for h in hits[1])


def test_reverse_direction_ignores_soft_matches():
  pool = [dict(problem='Each number from the set {1, 2, 3, 4, 5, 6, 7} is written in a circle so that sums agree. What is the '
                       'value of E?', answer='4')]
  refs = [('tests:math500', 'r', 'What is the value of $x$ if $2^8 = 4^x$?', '9')]   # cov4 0.25 the other way, no hard rule
  assert b.contamination(pool, refs, 0.25, 0.10) == {}


def test_sample_key_is_the_seeded_sha():
  assert b.sample_key('0123456789abcdef') == hashlib.sha256(b'census:0:0123456789abcdef').hexdigest()


# ------------------------------------------------------------------------------------------------ written files
@pytest.fixture(scope='module')
def written():
  rows = [json.loads(line) for line in (HERE / 'benchmarks.jsonl').read_text().splitlines()]
  return rows, json.loads((HERE / 'selection.json').read_text()), json.loads((HERE / 'decontam.json').read_text())


def test_written_files(written):
  rows, sel, decontam = written
  assert len(rows) == 512 and [r['idx'] for r in rows] == list(range(512))
  assert all(set(r) == {'idx', 'problem_id', 'source', 'problem', 'answer', 'n'} for r in rows)
  assert all(r['n'] == 8 and r['source'] == 'openr1-rl' and re.fullmatch(r'-?\d+', r['answer']) for r in rows)
  assert all(r['problem_id'] == hashlib.sha256(r['problem'].encode()).hexdigest()[:16] for r in rows)
  assert all(r['problem'] == r['problem'].strip() for r in rows)
  assert len({r['problem_id'] for r in rows}) == 512
  assert sel['benchmarks_sha256'] == hashlib.sha256((HERE / 'benchmarks.jsonl').read_bytes()).hexdigest()
  assert [c['problem_id'] for c in sel['chosen']] == [r['problem_id'] for r in rows]
  assert Counter(c['stratum'] for c in sel['chosen']) == {1: 128, 2: 128, 3: 128, 4: 128}
  keys = [b.sample_key(r['problem_id']) for r in rows]
  assert keys == sorted(keys)
  bounds = sel['boundaries_r1_median_chars']
  assert all(b.stratum_of(c['r1_median_chars'], bounds) == c['stratum'] for c in sel['chosen'])
  assert all(c['sft_prompt_tokens'] <= b.PROMPT_LIMIT and c['it_user_tokens'] <= b.PROMPT_LIMIT for c in sel['chosen'])
  assert not {r['problem_id'] for r in rows} & set(decontam['dropped'])
  rl = set((b.REPO / b.INPUTS['rl_ids'][0]).read_text().split())
  assert {r['problem_id'] for r in rows} <= rl
  assert sel['stats']['integer'] == 15127 and sel['stats']['rl_pool'] == 25909
  assert sel['stats']['decontam']['dropped'] == len(decontam['dropped'])


def test_no_chosen_problem_shares_text_with_a_benchmark(written):
  rows = written[0]
  refs = b.references()
  ref_text = {' '.join(p.split()) for _, _, p, _ in refs}
  assert not any(' '.join(r['problem'].split()) in ref_text for r in rows)


UV = ['uv', 'run', '--offline', '--no-project', '--with', 'tokenizers==0.23.3', '--with', 'jinja2', '--with', 'pyarrow', 'python']


@pytest.mark.skipif(shutil.which('uv') is None, reason='uv is not installed')
def test_rebuild_is_byte_identical():
  proc = subprocess.run(UV + [str(HERE / 'build_census.py'), '--check'], capture_output=True, text=True, timeout=600,
                        cwd=str(b.EXP_DIR))
  assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1] == 'identical', proc.stdout + proc.stderr
