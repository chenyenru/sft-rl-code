"""Grading for RL on Vero prompts: reward = 0.8 * correct + 0.2 * format valid, scored independently.

  format valid  shared_format.parse: <think>...</think><answer>... one \\boxed{} ...</answer><eos>, nothing else.
  correct       the answer is the \\boxed{} inside <answer> when the format is valid, otherwise the last \\boxed{}
                after the last </think> (shared_format.extract_answer, the rule every domain uses). That answer
                goes to Vero's own grader for the row's reward type (acc_reward of vero_reward, vendored from
                zlab-princeton/vero @ 025ca3c, unchanged) with the row's tolerance. `correct` is true only for
                Vero's full score of 1.0: number-list and web-action answers can score partial credit in Vero,
                which counts as wrong here, as it did when the teacher traces were selected. The fractional
                score is kept in the grade as `accuracy`.

This module is imported by name in spawned grading workers (reward.py is loaded by MaxText under a synthetic module
name that they cannot import), so it must be on sys.path together with shared_format and the vero_reward package.
"""
import json

import shared_format

REWARD_TYPES = ('numeric', 'string_match', 'multiple_choice', 'number_list', 'web_action')   # the pool's types


def init_worker():
  """Initializer for a spawned grading process: CPU only, the graders imported up front."""
  import os  # pylint: disable=import-outside-toplevel
  os.environ.update(JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  from vero_reward import math_verify_reward_type_boxed  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import


def grade(completion, answer, eos=shared_format.EOS):
  """One completion against one `answer` (the JSON object process_data.py writes). Returns a dict.

  Math-Verify's time limits are signal-based: call this in a process's main thread (a pool worker).
  """
  from vero_reward import math_verify_reward_type_boxed as vero  # pylint: disable=import-outside-toplevel
  spec = json.loads(answer) if isinstance(answer, str) else dict(answer)
  reward_type = spec['reward_type']
  if reward_type not in REWARD_TYPES:
    raise ValueError(f'reward type {reward_type!r} is not one of {REWARD_TYPES}')
  parsed = shared_format.parse(completion, 'boxed', eos)
  predicted = shared_format.extract_answer(completion, eos)
  accuracy = 0.0
  if predicted is not None and predicted.strip():
    extra_info = {'reward_type': reward_type, 'tolerance': spec.get('tolerance')}
    # acc_reward takes the last \boxed{} of the text it is given; hand it exactly the answer chosen above.
    accuracy = float(vero.acc_reward('\\boxed{' + predicted + '}', str(spec['ground_truth']), extra_info=extra_info))
  correct = accuracy >= 1.0
  reward = shared_format.CORRECT_WEIGHT * correct + shared_format.FORMAT_WEIGHT * parsed.valid
  return dict(reward=reward, correct=bool(correct), valid=parsed.valid, reason=parsed.reason, predicted=predicted,
              accuracy=accuracy, reward_type=reward_type)
