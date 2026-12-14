"""eval_metrics.py on hand-made records (no TPU, no bucket, no Math-Verify: a stub grader compares stripped text).
  cd experiments/olmicro/label-budget/eval && uv run --no-project --with pytest python -I -m pytest -q test_eval_metrics.py
"""
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3] / 'data' / 'prompts'))
import eval_metrics as em  # noqa: E402  pylint: disable=wrong-import-position
import shared_format as fmt  # noqa: E402  pylint: disable=wrong-import-position

EOS = em.EOS_TEXT


def rec(rid, b, pid, text, correct, finished=True, fv=None, new_tokens=None):
  return dict(id=rid, benchmark=b, problem_id=pid, sample=int(rid.split('#')[1]), text=text, correct=correct,
              finished=finished, format_valid=finished if fv is None else fv,
              new_tokens=len(text) if new_tokens is None else new_tokens)


def stub(tasks):
  return [c.strip() == g.strip() for c, g in tasks]


def test_bleu_and_distinct_basics():
  a = 'the cat sat on the mat today and then left'.split()
  assert em.bleu(a, [a]) == pytest.approx(1.0)
  assert em.bleu(a, ['completely different words here now please ok'.split()]) == 0.0
  assert em.distinct('a b c d a b c d'.split()) == pytest.approx(4 / 5)
  assert em.self_bleu(['x y z w']) is None
  assert em.self_bleu(['x y z w v', 'x y z w v']) == pytest.approx(1.0)


def test_loops_detects_a_repeated_tail():
  assert em.loops(' '.join(['wait let me recompute this'] * 100))
  assert not em.loops(' '.join(f'w{i}' for i in range(500)))
  assert not em.loops('short ' * 50)   # fewer than LOOP_MIN_WORDS words


def test_candidates_switch_rescued_lost_positions():
  t1 = 'think \\boxed{3} no wait \\boxed{4}</think><answer>\\boxed{4}</answer>' + EOS   # rescued, switch
  t2 = 'so \\boxed{4} hmm maybe \\boxed{5}</think><answer>\\boxed{5}</answer>' + EOS    # lost, switch
  t3 = 'easy \\boxed{4}</think><answer>\\boxed{4}</answer>' + EOS                       # right first time
  t4 = 'no answer at all, ran out' * 3                                                  # truncated, no candidate
  recs = [rec('p1#0', 'm', 'p1', t1, True), rec('p1#1', 'm', 'p1', t2, False), rec('p1#2', 'm', 'p1', t3, True),
          rec('p1#3', 'm', 'p1', t4, False, finished=False)]
  m = em.compute(recs, {'p1': '4'}, fmt, stub)['m']
  assert m['samples'] == 4 and m['correct'] == 2
  assert m['rescued'] == pytest.approx(25.0) and m['lost'] == pytest.approx(25.0)
  assert m['switch'] == pytest.approx(100.0 * 2 / 3) and m['switch_samples'] == 3   # t3 has 2 boxes, same answer
  assert m['answered'] == pytest.approx(75.0) and m['truncated'] == pytest.approx(25.0)
  assert m['tokens_right'] == pytest.approx((len(t1) + len(t3)) / 2)
  assert m['tokens_wrong'] == pytest.approx((len(t2) + len(t4)) / 2)
  assert m['tokens_per_correct'] == pytest.approx(sum(len(t) for t in (t1, t2, t3, t4)) / 2)
  # new_tokens == len(text) here, so token positions are char positions
  assert m['first_answer_at'] == pytest.approx((t1.index('\\boxed') + t2.index('\\boxed') + t3.index('\\boxed')) / 3)
  end_right_t1 = t1.index('\\boxed{4}') + len('\\boxed{4}')
  end_right_t3 = t3.index('\\boxed{4}') + len('\\boxed{4}')
  assert m['after_first_right'] == pytest.approx(((len(t1) - end_right_t1) + (len(t3) - end_right_t3)) / 2)
  assert 0 <= m['self_bleu'] <= 1 and 0 < m['distinct4'] <= 1


def test_single_sample_benchmark_has_no_self_bleu_and_short_rounds():
  recs = [rec('q1#0', 'g', 'q1', 'a \\boxed{1}' + EOS, True), rec('q2#0', 'g', 'q2', 'b \\boxed{2}' + EOS, False)]
  m = em.compute(recs, {'q1': '1', 'q2': '3'}, fmt, stub)
  assert m['g']['self_bleu'] is None and m['g']['switch'] is None
  s = em.short(m)
  assert s['g']['self_bleu'] is None and isinstance(s['g']['tokens_right'], int)


def test_nested_braces_and_unclosed_box():
  t = 'x \\boxed{\\frac{1}{2}} y \\boxed{oops'
  assert [c[2] for c in em.candidates(t, fmt)] == ['\\frac{1}{2}']
  assert em.norm_answer('\\left( 1, 2 \\right).') == '(1,2)'
  assert em.norm_answer('\\dfrac{1}{2}') == em.norm_answer('\\frac{1}{2}')


def test_missing_gold_answer_fails(tmp_path):
  import gzip, json  # pylint: disable=import-outside-toplevel
  p = tmp_path / 'r.jsonl.gz'
  with gzip.open(p, 'wt') as f:
    f.write(json.dumps(rec('z#0', 'm', 'z', 't', False)) + '\n')
  d = tmp_path / 'data'
  d.mkdir()
  (d / 'answers.json').write_text('{}')
  (d / 'shared_format.py').write_text((HERE.parents[3] / 'data' / 'prompts' / 'shared_format.py').read_text())
  with pytest.raises(RuntimeError):
    em.load(p, d)
