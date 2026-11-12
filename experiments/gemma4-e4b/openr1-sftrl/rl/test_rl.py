"""RL entry points: the prompt matches the SFT prompt, and the reward scores rollouts as SHARED_FORMAT.md says. Run here:
  uv run --no-project --with pytest --with jinja2 --with 'math-verify[antlr4_13_2]' python -I -m pytest -q test_rl.py
"""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def load(name):
  # MaxText loads these files by path under a synthetic module name; do the same.
  spec = importlib.util.spec_from_file_location(f"maxtext_custom_{name}", HERE / f"{name}.py")
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


process_data = load("process_data")
fmt = process_data.shared_format


def test_process_data_prompt_is_the_sft_prompt():
  x = {"problem": "What is 2+3?", "answer": " 5 ", "uuid": "u"}
  out = process_data.process_data("openr1", None, None, None, x)
  assert out["prompts"] == fmt.render("What is 2+3?")
  assert out["prompts"].endswith("Assistant: <think>\n")
  assert json.loads(out["answer"]) == [" 5 "] and out["question"] == "What is 2+3?"
  # The SFT data's prompt is this prompt with the target appended.
  assert fmt.render("What is 2+3?", "T").startswith(out["prompts"])


def test_reward_through_the_process_pool():
  pytest.importorskip("math_verify")
  reward = load("reward")
  good = "2+3=5.</think>\n<answer>\nThe sum is \\boxed{5}.\n</answer><eos>"
  completions = [good, good[:-len("<eos>")], good.replace("{5}", "{6}"), "no think<eos>"]
  answers = [json.dumps(["5"])] * 4
  # correct + format, correct but truncated (no <eos>), wrong + format, neither
  assert reward.shared_format_math(prompts=[""] * 4, completions=completions, answer=answers) == pytest.approx([1.0, 0.8, 0.2, 0.0])
  assert [(g["correct"], g["valid"]) for g in reward.LAST_GRADES] == [(True, True), (True, False), (False, True), (False, False)]
  reward._reset_pool()


def test_data_template_system_prompt_is_the_shared_one():
  # MaxText str.format()s SYSTEM_PROMPT (braces escaped in the file); the result must be shared_system_prompt.txt.
  t = json.loads((HERE / "data_template.json").read_text())
  tokens = dict(reasoning_start_token="", reasoning_end_token="", solution_start_token="", solution_end_token="")
  assert t["SYSTEM_PROMPT"].format(**tokens) == fmt.SYSTEM
  assert t["TEMPLATE"].format(system_prompt="", question="Q") == "Q"
