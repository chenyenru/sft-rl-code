"""DeepScaleR correctness reward for MaxText (reward_functions_path).

`deepscaler_correct` returns +1 for a correct completion and -1 otherwise
(DAPO's rule reward), graded by deepscaler_grading. DAPOLearner takes process
0's rewards on every host, so a grading timeout that differs between hosts
cannot make hosts select different groups. Overlong shaping is added by the
learner from token counts, not here.
"""
import json

import deepscaler_grading

CORRECT = 1.0
INCORRECT = -1.0


def deepscaler_correct(prompts, completions, answer, **kwargs):
  """+1 if the completion's final \\boxed{} answer is correct, else -1."""
  del prompts, kwargs
  truths = [json.loads(a) if isinstance(a, str) else list(a) for a in answer]
  grades = deepscaler_grading.grade_all(list(completions), truths)
  deepscaler_grading.LAST_GRADES[:] = grades
  return [CORRECT if g["correct"] else INCORRECT for g in grades]
