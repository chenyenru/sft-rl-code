"""Local checks for the full-science (open + multiple-choice) RL-Zero reward and recipe (no TPU, no MaxText):
  uv run --no-project --with pytest --with pyyaml --with jinja2 --with pyarrow --with 'math-verify[antlr4_9_3]==0.9.0' \\
    python -I -m pytest -q test_science_full_reward.py
The whole-pool check (every SFT row's own completion against its gold) runs when the pool and its SFT file exist.
"""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
POOL_DIR = REPO / 'experiments/scp116k-science/runs/sft-full-olmicro-v5'
EOS = '<|endoftext|>'


def load(name):
  spec = importlib.util.spec_from_file_location(f'_user_module_{name}', HERE / f'{name}.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


sys.path.insert(0, str(HERE))
import science_full_grade as sfg  # noqa: E402  pylint: disable=wrong-import-position
import science_recipe  # noqa: E402  pylint: disable=wrong-import-position


def done(answer_text, reasoning='Work it out.'):
  return f'{reasoning}</think>\n<answer>\n{answer_text}\n</answer>{EOS}'


def grade(completion, gold):
  return sfg.grade_science_full(completion, [gold], EOS)


def test_rules_are_the_pinned_full_copy():
  assert sfg.RULES == HERE / 'verify_rules_full.py'
  assert hashlib.sha256(sfg.RULES.read_bytes()).hexdigest() == sfg.RULES_SHA256
  assert sfg.RULES_SHA256.startswith('ad5e338e1a9e7ab4')
  assert sfg.verify_rules.__file__ == str(sfg.RULES) and hasattr(sfg.verify_rules, 'option_letter')


def test_recipe_differs_from_the_science_recipe_in_the_reward_only():
  import yaml  # pylint: disable=import-outside-toplevel
  math = (HERE / 'recipe.yml').read_text()
  fill = lambda t: yaml.safe_load(t.replace('${NUM_BATCHES}', '148').replace('${MAX_TARGET}', '18432'))
  sci, full = fill(science_recipe.derive(math)), fill(science_recipe.derive(math, 'science-full'))
  assert full.pop('reward_functions_path').endswith('/reward_science_full.py')
  assert full.pop('reward_functions') == 'shared_format_science_full'
  sci.pop('reward_functions_path'), sci.pop('reward_functions')
  assert full == sci and full['num_epoch'] == 2 and full['max_prefill_predict_length'] == 2048
  assert science_recipe.derive(math) == science_recipe.derive(math, 'science')   # the open-only arm is unchanged
  assert science_recipe.recipe_swaps('science') == science_recipe.RECIPE_SWAPS


@pytest.mark.parametrize('box,correct', [
    ('C', True), ('c', True), ('(C)', True), ('(c)', True), ('[C]', True), ('\\text{C}', True), ('\\text{(c)}', True),
    ('Option C', True), ('Answer: C', True), ('C.', True),
    ('B', False), ('(d)', False), ('Option B', False), ('C or B', False),
])
def test_letter_key(box, correct):
  for gold in ('C', '\\text{C}', '(c)'):
    g = grade(done(f'\\boxed{{{box}}}'), gold)
    assert (g['correct'], g['valid']) == (correct, True), (box, gold, g)


def test_letter_key_box_rules():
  assert grade(done('\\boxed{C}')[:-len(EOS)], 'C')['reward'] == pytest.approx(0.8)   # truncated: correct, format-invalid
  assert grade(done('\\boxed{B} then \\boxed{C}'), 'C')['correct'] is False           # boxes naming different options
  assert grade(done('\\boxed{C} and \\boxed{c}'), 'C')['correct'] is False            # judge_inner: compact differs
  assert grade(done('C'), 'C')['reward'] == 0.0                                        # no box
  assert grade(done('\\boxed{}'), 'C')['correct'] is False
  assert grade(f'W</think>\\boxed<answer>{{C}}{EOS}', 'C')['correct'] is False        # a tag cannot create a box


def test_symbol_and_open_keys_take_the_open_rules():
  assert sfg.verify_rules.option_letter('\\mathbf{A}') is None
  assert grade(done('\\boxed{\\mathbf{A}}'), '\\mathbf{A}')['correct'] is True
  assert grade(done('\\boxed{84.1\\%}'), '84\\%')['correct'] is True
  assert grade(done('\\boxed{2.5 s}'), '2.5 m')['correct'] is False
  assert grade(done('\\boxed{(a) 2.0 m; (b) 4.0 s}'), '(a) 2.0 m; (b) 4.0 s')['correct'] is True


def test_reward_through_process_data_and_the_process_pool():
  pdm = load('process_data')
  row = {'problem': 'Which? (a) 6 ml (b) 60 ml (c) 0.6 ml', 'answer': '\\text{C}', 'format': 'multiple_choice',
         'answer_letter': 'C', 'problem_id': 'x', 'uuid': 'u', 'source': 's', 'tokens': 1, 'prompt_tokens': 1}
  x = pdm.process_data('d', None, None, None, row)
  reward = load('reward_science_full')
  try:
    got = reward.shared_format_science_full(prompts=[x['prompts']] * 4, answer=[x['answer']] * 4,
                                            completions=[done('\\boxed{c}'), done('\\boxed{B}'), done('\\boxed{C}')[:-len(EOS)], 'x'])
    assert got == pytest.approx([1.0, 0.2, 0.8, 0.0])
  finally:
    reward._reset_pool()  # pylint: disable=protected-access


@pytest.mark.skipif(not (POOL_DIR / 'pool.parquet').is_file(), reason='full-science pool not built here')
def test_pool_letters_and_its_sft_targets_score_correct():
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  pool = pq.read_table(POOL_DIR / 'pool.parquet').to_pylist()
  assert len(pool) == 4736 and len(pool) % 32 == 0
  assert max(r['prompt_tokens'] for r in pool) <= science_recipe.PREFILL
  for r in pool:   # the pool's letter column is the rules' own reading of the gold
    assert (sfg.verify_rules.option_letter(r['answer']) or '') == (r['answer_letter'] or ''), r['uuid']
  targets = {}
  for line in (POOL_DIR / 'train.jsonl').read_text().splitlines():
    m = json.loads(line)['messages']
    assert m[0]['content'] == sfg.shared_format.SYSTEM
    targets[m[1]['content']] = m[2]['content']
  assert [r['problem'] for r in pool] == list(targets)
  reward = load('reward_science_full')
  try:
    rewards = reward.shared_format_science_full(prompts=[''] * len(pool), completions=[targets[r['problem']] + EOS for r in pool],
                                                answer=[json.dumps([r['answer']]) for r in pool])
    grades = list(reward.LAST_GRADES)
  finally:
    reward._reset_pool()  # pylint: disable=protected-access
  n = len(pool)
  correct = sum(g['correct'] is True for g in grades)
  by_kind = collections.Counter((bool(r['answer_letter']), g['correct'] is True) for r, g in zip(pool, grades))
  misses = [(r['uuid'][:12], r['answer'][:50], g.get('predicted'), g.get('status') or g['reason'])
            for r, g in zip(pool, grades) if g['correct'] is not True]
  print(f'\nSCIENCE_FULL_SELF_CHECK correct {correct}/{n} valid {sum(g["valid"] is True for g in grades)}/{n} '
        f'mean reward {sum(rewards) / n:.4f} (letter key, correct): {dict(by_kind)} '
        f'methods {dict(collections.Counter(g.get("method") for g in grades).most_common())}')
  for x in misses[:20]:
    print('MISS', x)
  assert all(g['valid'] is True for g in grades)
  assert correct >= 0.99 * n, misses[:20]
  assert by_kind[(True, False)] == 0   # every letter-key target scores correct
