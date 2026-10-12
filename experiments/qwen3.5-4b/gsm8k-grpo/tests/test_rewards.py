"""rewards.py: byte-identical MaxText cc79eb8 reward code, summed as tunix does (CPU, needs math-verify 0.9.0).

The vendored utils_rl imports tunix's agentic chat parser, MaxText logging, optax and etils only for code
paths the GSM8K rewards never reach; they are stubbed when absent.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

WORKER = Path(__file__).resolve().parents[1] / 'worker'
pytest.importorskip('math_verify')
STUBS = {'tunix': ('tunix', 'tunix.rl', 'tunix.rl.agentic', 'tunix.rl.agentic.parser', 'tunix.rl.agentic.parser.chat_template_parser'),
         'maxtext': ('maxtext', 'maxtext.utils'), 'optax': ('optax',), 'etils': ('etils',)}
for top, names in STUBS.items():
  if importlib.util.find_spec(top) is None:
    for name in names:
      sys.modules.setdefault(name, mock.MagicMock())
sys.path.insert(0, str(WORKER))
import rewards  # noqa: E402

PROTOCOL = json.loads((WORKER / 'protocol.json').read_text())
GOOD = '<reasoning>2 + 3 = 5 apples, times 2 is 10.</reasoning><answer>10</answer>'


def test_vendored_files_are_the_pinned_cc79eb8_copies():
  pinned = Path('/home/rebecca/maxtext-pinned-cc79eb8/src/maxtext/trainers/post_train/rl')
  for name, digest in rewards.SHA256.items():
    assert hashlib.sha256((WORKER / 'maxtext_cc79eb8' / name).read_bytes()).hexdigest() == digest
    if pinned.exists():
      assert (pinned / name).read_bytes() == (WORKER / 'maxtext_cc79eb8' / name).read_bytes()


def test_reward_config_is_the_protocol_config():
  assert rewards.REWARD_CONFIG == PROTOCOL['reward']['config']


@pytest.mark.parametrize('completion,total,correct', [
    (GOOD, 1.1, True),                                                       # exact format + exact answer
    ('<reasoning>so</reasoning> <answer> 10 </answer>', 1.1, True),          # whitespace match still 1.0
    ('The answer is <answer>10</answer>', 1.0, True),                        # correct, no reasoning block
    ('<reasoning>so</reasoning><answer>$10.00</answer>', 1.1, True),         # math_verify path
    ('<reasoning>so</reasoning><answer>11</answer>', 0.1, False),            # format only
    ('ten', 0.0, False),                                                     # no tags: fallback, incorrect
])
def test_gsm8k_reward_cases(completion, total, correct):
  [out] = rewards.score('Q?', 'Some work.\n#### 10', ['prompt'], [completion])
  assert out['reward'] == pytest.approx(total) and out['correct'] is correct
  assert out['reward'] == pytest.approx(out['match_format_exactly'] + out['match_format_approximately'] + out['check_numbers'])


def test_answers_are_maxtext_process_data():
  assert json.loads(rewards.answers('a\nb\n#### 1,234')) == ['1,234', '1,234']
