"""GSM8K rewards exactly as the Gemma 4 base-start GRPO run computed them.

The reward stack is MaxText cc79eb8 `train_rl.build_reward_fns` default:
match_format_exactly + match_format_approximately + check_numbers, summed per completion
(tunix `SequenceRewardManager`, np.nansum). `maxtext_cc79eb8/` holds byte-identical copies of
that commit's `utils_rl.py` and `math_verify_pool.py` (sha256 pinned in protocol.json); the
fork's copies differ, so they are not used. The answer list is MaxText `process_data` for
openai/gsm8k: the text after '####', duplicated, JSON-encoded.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

VENDORED = Path(__file__).resolve().parent / 'maxtext_cc79eb8'
SHA256 = {'utils_rl.py': '59ccd4878ec56e4ab18107ff7e81e49b83773a0325f7b68ae34d4fc542ffd15f',
          'math_verify_pool.py': '6821254743cdb710cb0fa86393eb8f28ae4b48ffa0981af3eeba31bc9ad9cf98'}
REWARD_CONFIG = dict(reasoning_start_token='<reasoning>', reasoning_end_token='</reasoning>',
                     solution_start_token='<answer>', solution_end_token='</answer>',
                     reward_exact_answer=1.0, reward_white_space_format_match=1.0, reward_exact_format_match=0.1,
                     reward_partial_format_match=0.0, penalty_incorrect_format=0.0, penalty_incorrect_answer=0.0,
                     reasoning_start_token_in_prompt=False, debug=False)
REWARD_FNS = ('match_format_exactly', 'match_format_approximately', 'check_numbers')


def _load():
  for name, digest in SHA256.items():
    actual = hashlib.sha256((VENDORED / name).read_bytes()).hexdigest()
    assert actual == digest, (name, actual)
  # Spawned math_verify workers unpickle `math_verify_pool.verify_math_worker` by this top-level
  # name; multiprocessing passes sys.path to them, so the vendored directory must be on it.
  if str(VENDORED) not in sys.path:
    sys.path.insert(0, str(VENDORED))
  # The vendored pool annotates with multiprocessing.pool.Pool, which needs the submodule loaded first.
  import multiprocessing.pool  # pylint: disable=import-outside-toplevel,unused-import
  import math_verify_pool  # pylint: disable=import-outside-toplevel
  sys.modules['maxtext.trainers.post_train.rl.math_verify_pool'] = math_verify_pool
  spec = importlib.util.spec_from_file_location('utils_rl_cc79eb8', VENDORED / 'utils_rl.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


utils_rl = _load()
CONFIG = SimpleNamespace(**REWARD_CONFIG)


def answers(raw_answer):
  """MaxText process_data(openai/gsm8k): '####' answer, process_answer -> [a, a], JSON-encoded."""
  return json.dumps([utils_rl.extract_hash_answer(raw_answer)] * 2)


def score(question, raw_answer, prompts, completions):
  """Per-completion total reward plus each component, as tunix sums them."""
  n = len(completions)
  kwargs = dict(question=[question] * n, answer=[answers(raw_answer)] * n)
  parts = {name: [float(x) for x in getattr(utils_rl, name)(prompts=prompts, completions=completions,
                                                             tmvp_config=CONFIG, **kwargs)]
           for name in REWARD_FNS}
  totals = [float(sum(parts[name][i] for name in REWARD_FNS)) for i in range(n)]
  return [dict(reward=totals[i], **{name: parts[name][i] for name in REWARD_FNS},
               correct=parts['check_numbers'][i] > 0) for i in range(n)]
