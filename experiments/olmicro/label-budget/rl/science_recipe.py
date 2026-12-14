#!/usr/bin/env python3
"""The science RL-Zero recipe and entry, derived from recipe.yml and entry.py at staging time (user 2026-12-06 "Mirror
the science SFT": everything as the OLMicro 2.7B RL-Zero recipe except the reward; and "olmicro and e4b should be using
the same number, as well as olmicro science sft and rl-zero": all 3,968 science SFT questions, so the prompt cap is
2,048 instead of 1,024, the longest science prompt being 1,897 OLMicro tokens). The response cap is unchanged (16,384),
so the science run's --max-target is 2,048 + 16,384 = 18,432. And "run two epochs" (user 2026-12-06 ~09:40Z): num_epoch
EPOCHS = 2, so train_rl repeats the 124 batches of 32 (all 3,968 questions) twice, 248 updates with --num-batches 124
(train_steps = num_batches x num_epoch; the LR is constant: warmup_constant with no warmup).

Exactly these lines change, each found exactly once:
  recipe.yml  reward file (reward.py -> reward_science.py), reward function (shared_format_math -> shared_format_science),
              max_prefill_predict_length 1024 -> PREFILL, and num_epoch: EPOCHS added after num_batches (recipe.yml sets
              none, so it is post_train/rl.yml's 1)
  entry.py    the resolved-config check's max_prefill_predict_length=1024 -> PREFILL, num_epoch=EPOCHS added
recipe.yml and entry.py themselves are never edited, so the math runs keep staging them byte for byte.

Task science-full (user 2026-12-06 "also do full science sft and rl-zero (which uses both free-response and multiple
choice)"): the same derivation (prompt cap, epochs, entry) with the full-science reward, reward_science_full.py /
shared_format_science_full. Task science (the default) derives exactly what it did before.

  science_recipe.py RL_DIR OUT_DIR [TASK]    writes OUT_DIR/recipe.yml and OUT_DIR/entry.py (remote.sh rl ... TASK stages
                                             them); TASK science (default) or science-full
"""
from pathlib import Path
import sys

PREFILL = 2048
EPOCHS = 2
MAX_TARGET = PREFILL + 16384   # the response cap stays 16,384: --max-target 18,432 (rl_driver.py --task science, science-full)
REWARDS = {'science': ('reward_science.py', 'shared_format_science'),
           'science-full': ('reward_science_full.py', 'shared_format_science_full')}
RECIPE_SWAPS = (('reward_functions_path: "${RLDIR}/reward.py"', 'reward_functions_path: "${RLDIR}/reward_science.py"'),
                ('reward_functions: "shared_format_math"', 'reward_functions: "shared_format_science"'),
                ('max_prefill_predict_length: 1024', f'max_prefill_predict_length: {PREFILL}'),
                ('num_batches: ${NUM_BATCHES}    # 400 for the run, 2 for a smoke test',
                 'num_batches: ${NUM_BATCHES}    # 400 for the run, 2 for a smoke test\n'
                 f'num_epoch: {EPOCHS}                   # science: two passes over the pool (user 2026-12-06 "run two epochs")'))
ENTRY_SWAPS = (('max_prefill_predict_length=1024,', f'max_prefill_predict_length={PREFILL}, num_epoch={EPOCHS},'),)


def _swap_lines(text, swaps):
  """Whole-line swaps (recipe.yml)."""
  lines = text.split('\n')
  for old, new in swaps:
    at = [i for i, line in enumerate(lines) if line == old]
    if len(at) != 1:
      raise ValueError(f'line {old!r} found {len(at)} times, expected once')
    lines[at[0]] = new
  return '\n'.join(lines)


def _swap_text(text, swaps):
  """Substring swaps (entry.py), each substring present exactly once."""
  for old, new in swaps:
    if text.count(old) != 1:
      raise ValueError(f'{old!r} found {text.count(old)} times, expected once')
    text = text.replace(old, new)
  return text


def recipe_swaps(task='science'):
  """RECIPE_SWAPS with the task's reward file and function (science: RECIPE_SWAPS itself)."""
  path, function = REWARDS[task]
  return ((RECIPE_SWAPS[0][0], f'reward_functions_path: "${{RLDIR}}/{path}"'),
          (RECIPE_SWAPS[1][0], f'reward_functions: "{function}"')) + RECIPE_SWAPS[2:]


def derive(text, task='science'):
  if any(line.split('#')[0].strip().startswith('num_epoch:') for line in text.split('\n')):
    raise ValueError('recipe.yml sets num_epoch itself; the science derivation would set it twice')
  return _swap_lines(text, recipe_swaps(task))


def derive_entry(text):
  return _swap_text(text, ENTRY_SWAPS)


def main():
  if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] not in REWARDS):
    raise SystemExit(__doc__)
  rl, out = Path(sys.argv[1]), Path(sys.argv[2])
  task = sys.argv[3] if len(sys.argv) == 4 else 'science'
  recipe, entry = derive((rl / 'recipe.yml').read_text(), task), derive_entry((rl / 'entry.py').read_text())
  (out / 'recipe.yml').write_text(recipe)
  (out / 'entry.py').write_text(entry)


if __name__ == '__main__':
  main()
