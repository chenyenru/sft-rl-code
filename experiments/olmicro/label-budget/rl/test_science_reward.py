"""Local checks for the science RL-Zero reward and recipe (no TPU, no MaxText):
  uv run --no-project --with pytest --with jinja2 --with pyarrow --with 'math-verify[antlr4_9_3]==0.9.0' \\
    python -I -m pytest -q test_science_reward.py
The whole-pool check (every SFT row's own completion against its gold) runs when the git-ignored pool exists.
"""
import collections
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
POOL_DIR = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro-science-rl-v2'
SFT = POOL_DIR.parent / 'olmicro-science-v1/sft-scp116k-r1.jsonl'
EOS = '<|endoftext|>'


def load(name):
  # MaxText loads reward and processor files by path under a synthetic module name; do the same.
  spec = importlib.util.spec_from_file_location(f'_user_module_{name}', HERE / f'{name}.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


sys.path.insert(0, str(HERE))
import science_grade  # noqa: E402  pylint: disable=wrong-import-position
import science_recipe  # noqa: E402  pylint: disable=wrong-import-position


def done(answer_text, reasoning='Work it out.'):
  return f'{reasoning}</think>\n<answer>\n{answer_text}\n</answer>{EOS}'


def grade(completion, gold):
  return science_grade.grade_science(completion, [gold], EOS)


def test_recipe_differs_from_the_math_recipe_in_reward_prompt_cap_and_epochs_only():
  import difflib  # pylint: disable=import-outside-toplevel
  import yaml  # pylint: disable=import-outside-toplevel
  math = (HERE / 'recipe.yml').read_text()
  sci = science_recipe.derive(math)
  changed = [l for l in difflib.ndiff(math.split('\n'), sci.split('\n')) if l[:2] in ('- ', '+ ')]
  removed = sorted(l[2:] for l in changed if l[0] == '-')
  added = sorted(l[2:] for l in changed if l[0] == '+')
  assert removed == sorted(old for old, _ in science_recipe.RECIPE_SWAPS[:3]), changed   # the num_batches line is kept
  assert len(added) == 4 and any(l.startswith('num_epoch: 2 ') for l in added), changed
  fill = lambda t: yaml.safe_load(t.replace('${NUM_BATCHES}', '124').replace('${MAX_TARGET}', '18432'))
  m, c = fill(math), fill(sci)
  assert c.pop('num_epoch') == science_recipe.EPOCHS == 2 and 'num_epoch' not in m
  assert (c.pop('max_prefill_predict_length'), m.pop('max_prefill_predict_length')) == (2048, 1024)
  assert c.pop('reward_functions') == 'shared_format_science' and m.pop('reward_functions') == 'shared_format_math'
  assert c.pop('reward_functions_path').endswith('/reward_science.py') and m.pop('reward_functions_path').endswith('/reward.py')
  assert c == m   # everything else as the math recipe (learning_rate_schedule_steps, checkpoint_period, LR, ...)
  with pytest.raises(ValueError):
    science_recipe.derive(sci)   # num_epoch is set now: deriving again must fail, not pass through
  with pytest.raises(ValueError):
    science_recipe.derive(math.replace('num_test_batches: 0', 'num_test_batches: 0\nnum_epoch: 3'))


def test_entry_differs_from_the_math_entry_in_the_prompt_cap_only():
  math = (HERE / 'entry.py').read_text()
  sci = science_recipe.derive_entry(math)
  diff = [(a, b) for a, b in zip(math.split('\n'), sci.split('\n')) if a != b]
  assert len(diff) == 1 and math.count('\n') == sci.count('\n')
  assert diff[0][1] == diff[0][0].replace('max_prefill_predict_length=1024,', 'max_prefill_predict_length=2048, num_epoch=2,')
  with pytest.raises(ValueError):
    science_recipe.derive_entry(sci)


def test_staging_cli_writes_both(tmp_path):
  import subprocess  # pylint: disable=import-outside-toplevel
  subprocess.run([sys.executable, str(HERE / 'science_recipe.py'), str(HERE), str(tmp_path)], check=True)
  assert (tmp_path / 'recipe.yml').read_text() == science_recipe.derive((HERE / 'recipe.yml').read_text())
  assert (tmp_path / 'entry.py').read_text() == science_recipe.derive_entry((HERE / 'entry.py').read_text())


def test_rules_are_pinned():
  import hashlib  # pylint: disable=import-outside-toplevel
  assert science_grade.RULES == HERE / 'verify_rules_v6.py'
  assert hashlib.sha256(science_grade.RULES.read_bytes()).hexdigest() == science_grade.RULES_SHA256
  assert science_grade.verify_rules.__file__ == str(science_grade.RULES)


def test_answer_region_is_what_the_rules_judged_in_the_sft_targets():
  r1 = '(a) The speed is \\boxed{2 m/s}; (b) \\boxed{3 s}.'
  target = f'Reason.</think>\n<answer>\n{r1}\n</answer>'
  pad = '\n' + science_grade.UNTAG.strip('\n') + '\n'
  assert science_grade.answer_region(target + EOS, EOS) == f'\n{pad}\n{r1}\n{pad}'
  assert science_grade.answer_region(target, EOS) == f'\n{pad}\n{r1}\n{pad}'                 # truncated after </answer>
  assert science_grade.answer_region(f'R</think>\n<answer>\n{r1}', EOS) == f'\n{pad}\n{r1}'   # truncated inside the answer
  assert science_grade.tagless_region(target + EOS, EOS).strip() == r1
  assert science_grade.answer_region('R</think> \\boxed{1}' + EOS, EOS) == ' \\boxed{1}'


@pytest.mark.parametrize('answer_part', [
    '<answer>(a) \\boxed{2 J}; (b) </answer><answer>(c) \\boxed{3 m}</answer>',     # repeated tags hide (c)
    '<answer>(a) \\boxed{2 J}; (b) <answer>(c) \\boxed{3 m}</answer></answer>',     # nested tags hide (c)
    'Final: <answer>(a) \\boxed{2 J}; (c) \\boxed{3 m}</answer>',                   # preamble before the tag
    '(a) \\boxed{2 J}; (c)<answer>(b) \\boxed{3 m}',                                # a tag bringing (b) into view
])
def test_tags_never_hide_a_wrong_label(answer_part):
  g = grade(f'Work.</think>\n{answer_part}{EOS}', '(a) 2 J; (b) 3 m')
  assert (g['correct'], g['valid'], g['reward']) == (False, False, 0.0), g


def test_a_tag_cannot_create_or_split_a_box():
  for answer_part in ('\\boxed<answer>{3 m</answer>s}', '<answer>\\boxed{3 m</answer>s}'):
    g = grade(f'W</think>{answer_part}{EOS}', '3 m s')
    assert g['correct'] is False, (answer_part, g)


def test_tags_inside_a_box_stay_as_written():
  region = science_grade.answer_region(f'W</think><answer>\\boxed{{3 m<answer>s}}</answer>{EOS}', EOS)
  assert region == '\n#\n\\boxed{3 m<answer>s}\n#\n'
  g = grade(f'W</think><answer>\\boxed{{3 m<answer>s}}</answer>{EOS}', '3 m s')
  assert (g['correct'], g['valid']) == (False, False), g



@pytest.mark.parametrize('completion,gold,correct,valid', [
    (done('So \\boxed{84.1\\%}.'), '84\\%', True, True),                       # numeric within 1%
    (done('\\boxed{3.0 \\times 10^{8} m/s}'), '3.00 \\times 10^8 m/s', True, True),
    (done('\\boxed{2.5 m}'), '2.5', True, True),                                 # unit on one side only (as the SFT rules)
    (done('\\boxed{90.0\\%}'), '84\\%', False, True),                           # wrong value, format fine
    (done('\\boxed{2.5 s}'), '2.5 m', False, True),                              # wrong unit
    (done('\\boxed{13}'), '12', False, True),                                    # small bare integer: exact only
    (done('\\boxed{\\frac{1}{2}mv^2}'), '\\frac{mv^2}{2}', True, True),          # Math-Verify
    (done('\\boxed{84\\%}')[:-len(EOS)], '84\\%', True, False),                 # truncated: correct, format-invalid
    (done('84\\% with no box'), '84\\%', False, False),                         # no box
    (done('\\boxed{84\\%} and \\boxed{12}'), '84\\%', False, False),           # two boxes: invalid; last box judged
    ('no think tag \\boxed{84\\%}' + EOS, '84\\%', True, False),                # no </think>: whole text searched
    ('\\boxed{84\\%}</think>\n<answer>\nnone\n</answer>' + EOS, '84\\%', False, False),   # box only before </think>
    (done('\\boxed{84\\%} then \\boxed{9'), '84\\%', False, False),            # unclosed box after the last one
    (done('\\boxed{(a) 2.0 m; (b) 4.0 s}'), '(a) 2.0 m; (b) 4.0 s', True, True),   # multi-part, labels agree
    (done('\\boxed{(a) 4.0 s; (b) 2.0 m}'), '(a) 2.0 m; (b) 4.0 s', False, True),  # multi-part, swapped
    # a label right after <answer> before a box holding all parts: rejected as verify_rules rejects it in R1's response
    (done('(b) \\boxed{(a) 2 J; (b) 3 m}'), '(a) 2 J; (b) 3 m', False, True),
    (done('(b) \\boxed{(a) 2 J; (b) 3 m}')[:-len(EOS)], '(a) 2 J; (b) 3 m', False, False),
])
def test_grade_cases(completion, gold, correct, valid):
  g = grade(completion, gold)
  assert (g['correct'], g['valid']) == (correct, valid), g
  assert g['reward'] == pytest.approx(0.8 * correct + 0.2 * valid)


def test_reward_through_the_process_pool():
  reward = load('reward_science')
  good = done('\\boxed{5.0 J}')
  completions = [good, good[:-len(EOS)], good.replace('5.0 J', '6.0 J'), 'no think' + EOS]
  answers = [json.dumps(['5 J'])] * 4
  try:
    got = reward.shared_format_science(prompts=[''] * 4, completions=completions, answer=answers)
    assert got == pytest.approx([1.0, 0.8, 0.2, 0.0])
    assert [(g['correct'], g['valid']) for g in reward.LAST_GRADES] == [(True, True), (True, False), (False, True),
                                                                        (False, False)]
  finally:
    reward._reset_pool()  # pylint: disable=protected-access


def test_math_reward_still_scores_as_before():
  reward = load('reward')
  good = done('The sum is \\boxed{5}.')
  completions = [good, good[:-len(EOS)], good.replace('{5}', '{6}'), 'no think' + EOS]
  try:
    got = reward.shared_format_math(prompts=[''] * 4, completions=completions, answer=[json.dumps(['5'])] * 4)
    assert got == pytest.approx([1.0, 0.8, 0.2, 0.0])
  finally:
    reward._reset_pool()  # pylint: disable=protected-access


def test_process_data_sends_the_gold_as_one_element_json_list():
  pd = load('process_data')
  out = pd.process_data('x', None, None, None, {'problem': 'Q?', 'answer': '3.2 \\times 10^{-3} m'})
  assert json.loads(out['answer']) == ['3.2 \\times 10^{-3} m']
  assert out['prompts'] == pd.shared_format.render('Q?', tokens=pd.shared_format.OLMICRO)


@pytest.mark.skipif(not (POOL_DIR / 'pool.parquet').is_file(), reason='science RL pool not built here')
def test_pool_matches_its_sft_rows_and_their_own_completions_score_correct():
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  pool = pq.read_table(POOL_DIR / 'pool.parquet').to_pylist()
  math_schema = pq.read_schema(POOL_DIR.parent / 'olmicro-pool-v1/pool.parquet')
  assert pq.read_schema(POOL_DIR / 'pool.parquet').remove_metadata().equals(math_schema.remove_metadata())
  assert max(r['prompt_tokens'] for r in pool) <= science_recipe.PREFILL
  targets = {}
  for line in SFT.read_text().splitlines():
    m = json.loads(line)['messages']
    targets[m[1]['content']] = m[2]['content']
  # every science SFT question, in the SFT file's order (user 2026-12-06: same questions for SFT and RL-Zero)
  assert len(pool) == 3968 and [r['problem'] for r in pool] == list(targets)
  reward = load('reward_science')
  try:
    completions = [targets[r['problem']] + EOS for r in pool]   # the SFT target as a finished rollout
    rewards = reward.shared_format_science(prompts=[''] * len(pool), completions=completions,
                                           answer=[json.dumps([r['answer']]) for r in pool])
    grades = list(reward.LAST_GRADES)
  finally:
    reward._reset_pool()  # pylint: disable=protected-access
  n = len(pool)
  correct = sum(g['correct'] is True for g in grades)
  valid = sum(g['valid'] is True for g in grades)
  misses = [(r['uuid'][:12], r['answer'][:60], g.get('predicted'), g.get('status') or g['reason'])
            for r, g in zip(pool, grades) if g['correct'] is not True]
  print(f'\nSCIENCE_SELF_CHECK correct {correct}/{n} valid {valid}/{n} mean reward {sum(rewards) / n:.4f} '
        f'methods {dict(collections.Counter(g.get("method") for g in grades).most_common())}')
  for x in misses[:20]:
    print('MISS', x)
  assert valid == n
  assert correct >= 0.99 * n, misses[:20]


# ---------- multiple choice (the "full science" pool; open golds never take this path) ----------
MC = science_grade.mc_payload('B', {'A': '1.5 m/s', 'B': '3.0 m/s', 'C': 'It decreases', 'D': 'Arabidopsis thaliana'})


@pytest.mark.parametrize('box,correct', [
    ('B', True), ('(B)', True), ('b', True), ('B.', True), ('\\text{B}', True), ('\\mathrm{(B)}', True),
    ('Option B', True), ('The correct answer is B', True),
    ('A', False), ('(C)', False), ('A, B', False), ('B or C', False), ('AB', False),
    ('3.0 m/s', True), ('3.02 m/s', True),             # the key's option text (numeric rule: within 1%)
    ('1.5 m/s', False), ('It decreases', False),
    ('B) 3.0 m/s', True), ('B: 3.0 m/s', True),        # letter and text agree
    ('B) 1.5 m/s', False), ('A) 3.0 m/s', False),      # letter and text disagree
    ('3 m/s or 1.5 m/s', False),
])
def test_mc_cases(box, correct):
  g = grade(done(f'\\boxed{{{box}}}'), MC)
  assert (g['correct'], g['valid']) == (correct, True), (box, g)


def test_mc_option_text_that_looks_like_a_letter_answer():
  key = science_grade.mc_payload('D', {'A': 'E. coli', 'D': 'A. thaliana', 'C': 'Yeast'})
  assert grade(done('\\boxed{A. thaliana}'), key)['correct'] is True
  assert grade(done('\\boxed{E. coli}'), key)['correct'] is False
  assert grade(done('\\boxed{A}'), key)['correct'] is False


def test_mc_format_and_box_rules_as_open():
  assert grade(done('\\boxed{B}')[:-len(EOS)], MC)['reward'] == pytest.approx(0.8)   # truncated: correct, format-invalid
  assert grade(done('B'), MC)['reward'] == 0.0                                       # no box
  assert grade(done('\\boxed{B} then \\boxed{C'), MC)['correct'] is False           # unclosed box after the last
  assert grade(done('\\boxed{A} \\boxed{B}'), MC)['correct'] is True                 # last box, format-invalid
  assert grade(done('\\boxed{A} \\boxed{B}'), MC)['valid'] is False
  assert grade(f'W</think>\\boxed<answer>{{B}}{EOS}', MC)['correct'] is False       # a tag cannot create a box


def test_open_golds_never_take_the_mc_path():
  for gold in ('3.16', '{1, 2}', '{"x": 1}', '[1, 2]', '84\\%'):
    assert science_grade.mc_key(gold) is None
  assert grade(done('\\boxed{3.16}'), '3.16')['method'] == 'exact'


def test_malformed_mc_keys_are_refused():
  for letter, options in (('E', {'A': 'x', 'B': 'y'}), ('A', {'A': 'x'}), ('A', {'A': 'x', 'b': 'y'}), ('A', {'A': ' ', 'B': 'y'})):
    with pytest.raises(ValueError):
      science_grade.mc_payload(letter, options)
  with pytest.raises(ValueError):
    science_grade.mc_key('{"kind": "mc", "letter": "Z", "options": {"A": "x", "B": "y"}}')


def test_mc_through_process_data_and_the_process_pool():
  pdm = load('process_data')
  x = pdm.process_data('d', None, None, None, {'problem': 'Which speed? (A) 1.5 m/s (B) 3.0 m/s', 'answer': MC})
  reward = load('reward_science')
  try:
    got = reward.shared_format_science(prompts=[x['prompts']] * 3,
                                       completions=[done('\\boxed{B}'), done('\\boxed{A}'), done('\\boxed{3.0 m/s}')],
                                       answer=[x['answer']] * 3)
    assert got == pytest.approx([1.0, 0.2, 1.0])
  finally:
    reward._reset_pool()  # pylint: disable=protected-access


@pytest.mark.parametrize('box', ['answerB', '(B', 'B))', 'Bb', 'The correct answer is not B', 'B and C'])
def test_mc_malformed_letters_are_wrong(box):
  assert grade(done(f'\\boxed{{{box}}}'), MC)['correct'] is False


def test_mc_no_tolerant_match_wins_over_an_exact_distractor():
  key = science_grade.mc_payload('B', {'A': '100.8 m', 'B': '100.0 m', 'C': '50 m'})
  assert grade(done('\\boxed{B) 100.8 m}'), key)['correct'] is False       # A's exact value, 1% of B's
  assert grade(done('\\boxed{100.8 m}'), key)['correct'] is False
  assert grade(done('\\boxed{100.0 m}'), key)['correct'] is True
  assert grade(done('\\boxed{100.3 m}'), key)['correct'] is False          # within 1% of both A and B
  key = science_grade.mc_payload('B', {'A': 'B. subtilis', 'B': 'subtilis', 'C': 'E. coli'})
  assert grade(done('\\boxed{B. subtilis}'), key)['correct'] is False      # A's exact text, though it starts with "B."
  assert grade(done('\\boxed{subtilis}'), key)['correct'] is True


def test_mc_any_empty_box_is_wrong():
  assert grade(done('\\boxed{}\\boxed{B}'), MC)['correct'] is False


def test_mc_malformed_payloads_raise():
  for gold in ('{"kind": "mc", "letter": "B", "options": {"A": "x", "B": "y", "B": "z"}}',   # duplicate option
               '{"kind": "mc", "letter": ["B"], "options": {"A": "x", "B": "y"}}',            # letter not a string
               '{"kind": "mc", "letter": "B", "options": {"A": "x", "B": "y"',                # truncated
               '{"kind": "mc", "letter": "B", "options": {"A": "x", "B": "x"}}'):            # indistinct options
    with pytest.raises(ValueError):
      science_grade.mc_key(gold)


def test_mc_review_c20261206_010854_cases():
  frac = science_grade.mc_payload('B', {'A': '\\frac{1}{3}', 'B': '\\frac{1}{2}', 'C': '1'})
  assert grade(done('\\boxed{\\frac{1}{2} +}'), frac)['correct'] is False             # a fragment Math-Verify reads as 1/2
  assert grade(done('\\boxed{B) \\frac{1}{2}\\frac{1}{}}'), frac)['correct'] is False
  assert grade(done('\\boxed{\\frac{1}{2}}'), frac)['correct'] is True                # exact text still counts
  bs = science_grade.mc_payload('B', {'A': 'B. subtilis', 'B': 'subtilis', 'C': 'E. coli'})
  assert grade(done('\\boxed{b. subtilis}'), bs)['correct'] is False
  assert grade(done('\\boxed{\\text{}}\\boxed{B}'), MC)['correct'] is False           # renders empty
  with pytest.raises(ValueError):
    science_grade.mc_payload('A', {'A': '.', 'B': 'x'})                                # an option that compacts to nothing
  assert science_grade.mc_key('{"schema": {"kind": "mc"}}') is None                    # nested marker: an open gold


def test_mc_review_c20261206_011549_cases():
  units = science_grade.mc_payload('B', {'A': '20 mW', 'B': '10 mW', 'C': '10 MW'})   # case-distinct options are allowed
  assert grade(done('\\boxed{10 MW}'), units)['correct'] is False
  assert grade(done('\\boxed{10 mW}'), units)['correct'] is True
  half = science_grade.mc_payload('B', {'A': '\\frac{1}{2}', 'B': '0.504', 'C': '2'})
  assert grade(done('\\boxed{0.5}'), half)['correct'] is False                         # Math-Verify equals A
  assert science_grade.mc_key('{"kind": "open", "details": {"kind": "mc"}}') is None   # nested marker: an open gold
  with pytest.raises(ValueError):   # but a gold that mentions kind "mc" must be clean JSON (no repeated keys anywhere)
    science_grade.mc_key('{"kind": "open", "details": {"kind": "mc", "x": 1, "x": 2}}')


def test_mc_review_c20261206_012_cases():
  bs = science_grade.mc_payload('B', {'A': 'B. subtilis', 'B': 'subtilis', 'C': 'E. coli'})
  assert grade(done('\\boxed{The answer is b. subtilis}'), bs)['correct'] is False
  assert grade(done('\\boxed{The answer is B. subtilis}'), bs)['correct'] is False
  assert grade(done('\\boxed{The answer is subtilis}'), bs)['correct'] is False      # whole-box text must be an option's
  assert grade(done('\\boxed{Option B}'), bs)['correct'] is True
  with pytest.raises(ValueError):
    science_grade.mc_key('{"kind": "mc", "letter": "B", "options": {"A": "x", "B": "y"}, "kind": "open"}')
