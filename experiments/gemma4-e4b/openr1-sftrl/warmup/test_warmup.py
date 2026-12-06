"""Unit tests for the warmup stage-1 helpers (no network, no TPU): python3 -m pytest -q warmup/test_warmup.py
The token-check tests use the pinned Gemma tokenizer from the local Hugging Face cache and are skipped without it."""
import collections
import gzip
import json
import sys
import time
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval" / "devset"))
sys.path.insert(0, str(REPO / "data" / "prompts"))
import domain  # noqa: E402
import pilot  # noqa: E402
import shared_format as fmt  # noqa: E402
import survey_sources as sv  # noqa: E402

GEMMA_JSON = (Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/"
              "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd/tokenizer.json")


@pytest.fixture(scope="module")
def gemma():
  tokenizers = pytest.importorskip("tokenizers")
  if not GEMMA_JSON.exists():
    pytest.skip("pinned Gemma tokenizer not cached")
  try:
    return tokenizers.Tokenizer.from_file(str(GEMMA_JSON))
  except Exception as e:  # pylint: disable=broad-except
    pytest.skip(f"tokenizers {tokenizers.__version__} can't load the Gemma 4 tokenizer: {str(e)[:80]}")


def test_classify_prompt_drops_math_code_science_and_keeps_general():
  general = ["Write a short poem about autumn leaves.", "Summarize the main events of the French Revolution in 1789.",
             "Draft an email to my landlord about the broken heater; it cost $50 and $20 to fix.",
             "Plan a 3-day trip to Kyoto in 2024 for a family of 4.", "The meeting is on 11/30/2026 at 10:30.",
             "Rewrite this sentence to sound more formal: 'gonna be late, sorry'",
             "Recommend three films like The Matrix.", "Write an essay on income inequality."]
  for t in general:
    assert domain.classify_prompt(t) == "other", t
  for t in ("Solve for x: 2x + 3 = 11", "What is the integral of x^2?", "How many apples are left if I have 12 and eat 5?",
            "Add 2 and 3", "Convert 25 Celsius to Fahrenheit", "What is 15% of 80?"):
    assert domain.classify_prompt(t) == "math", t
  for t in ("Write a Python function that reverses a string.", "How do I center a div in CSS?",
            "Write a function to reverse a string"):
    assert domain.classify_prompt(t) == "code", t
  assert domain.classify_prompt("A car accelerates from rest to 20 m/s in 5 s. Calculate its acceleration.") in (
      "math", "science")
  assert domain.classify_prompt("A 2 kg block sits on a frictionless plane; find the force needed.") in ("math", "science")
  assert domain.classify_prompt("Why is the sky blue? Explain the physics of light and the role of molecules.") == \
      "stem_content"


def test_classify_prompt_is_fast_on_long_word_runs():
  t0 = time.time()
  domain.classify_prompt("a" * 200000)
  domain.response_reason("b" * 200000)
  assert time.time() - t0 < 2
  for text in ("write " + " " * 20000 + "hedge", "make me a" + " " * 20000 + "x", "1 " * 20000,
               "function" + " " * 20000, "\n" * 20000 + "as x", " " * 20000 + "1", "(" * 20000 + "1"):
    t0 = time.time()
    domain.classify_prompt(text)
    domain.response_reason(text)
    assert time.time() - t0 < 1, text[:12]


def test_arithmetic_without_equals_is_caught():
  for q in ("What is 7 - 4?", "What is 27 / 3?", "Subtracting nine from twelve gives three.", "What's 6 x 7",
            "17 - 8?", "What is 8−3?", "(3 + 4) * 2 =", "add 2 and 3", "six times seven"):
    assert domain.classify_prompt(q) == "math", q
  fall = "A ball is dropped from a tower and falls for 3 seconds. How far does it fall?"
  assert domain.classify_prompt(fall) == "science"
  for ok in ("Add 2 cups of flour and 3 eggs, then bake.", "I run 3 times a week for 2 hours. Any tips?",
             "Write a class announcement for the picnic.", "Write a script for a school play about friendship.",
             "How long does the train from Tokyo to Kyoto take? About 2 hours?"):
    assert domain.classify_prompt(ok) == "other", ok
  wrap = lambda s, box="Paris": f"Thinking.</think>\n<answer>\n{s}\n\\boxed{{{box}}}\n</answer>"
  assert domain.response_reason(wrap("Subtracting nine from twelve gives three.")) == "calculation"
  assert domain.response_reason(wrap("Fine.", box="1+2")) == "calculation"
  assert domain.response_reason(wrap("Fine.", box="7 - 4")) == "calculation"
  for ok in ("Write a poem about two cats and one dog.", "Plan a 3-day trip for a family of 4."):
    assert domain.classify_prompt(ok) == "other", ok
  assert domain.response_reason(wrap("Two friends met three times this year.")) is None
  assert domain.response_reason(wrap("Use print(42) here.")) == "code"
  assert domain.response_reason(wrap("Compute 63 / 9 to get 7 portions.")) == "calculation"
  assert domain.response_reason(wrap(" " * 30010 + "Calculate 2 + 2 = 4.")) == "calculation"   # padding can't hide it
  assert domain.classify_prompt(" " * 30010 + "What is 7 - 4?") == "math"


def test_response_reason_and_box_rules():
  ok = "I thought about the question.</think>\n<answer>\nThe capital of France is Paris.\n\\boxed{Paris}\n</answer>"
  assert domain.response_reason(ok) is None
  assert domain.response_reason(ok.replace("\\boxed{Paris}", "\\(\\boxed{Paris}\\)")) is None
  assert domain.response_reason(ok.replace("\\boxed{Paris}", "$\\boxed{Paris}$")) is None
  assert domain.response_reason("x</think>\n<answer>\nWe get $\\frac{1}{2}$ so \\boxed{1/2}\n</answer>") == "latex"
  assert domain.response_reason("a</think><answer>```py\nprint(1)\n```\\boxed{1}</answer>") == "code_block"
  assert domain.response_reason("Total: 15 = 5 + 10.</think><answer>\\boxed{15}</answer>") == "calculation"
  assert domain.response_reason("Easy.</think><answer>\\boxed{2+3=5}</answer>") == "calculation"
  assert domain.response_reason("Easy.</think><answer>\\boxed{\\frac{1}{2}}</answer>") == "latex"
  assert domain.response_reason("As ChatGPT, I think.</think><answer>\\boxed{yes}</answer>") == "identity"
  assert domain.response_reason("I was trained by OpenAI.</think><answer>\\boxed{yes}</answer>") == "identity"
  assert domain.response_reason("OpenAI is a company in San Francisco.</think><answer>\\boxed{SF}</answer>") is None
  assert domain.response_reason("Painters such as Claude Monet.</think><answer>\\boxed{Monet}</answer>") is None
  assert domain.response_reason("Costs $5 and $10 in total.</think><answer>\\boxed{two prices}</answer>") is None
  assert domain.box_ends_answer("\nThe answer is \\boxed{Paris}.\n")
  assert domain.box_ends_answer("$\\boxed{x}$") and domain.box_ends_answer("\\(\\boxed{x}\\)")
  assert not domain.box_ends_answer("\\boxed{Paris} because it is the capital.")
  assert not domain.box_ends_answer("no box") and not domain.box_ends_answer("\\boxed{open")
  assert domain.box_ends_answer("$$\\boxed{x}$$") and domain.box_ends_answer("\\[\\boxed{x}\\]")
  for bad in ("The capital. \\boxed{Paris}$$", "\\boxed{x}$", "$$\\boxed{x}$", "\\(\\boxed{x}\\]"):
    assert not domain.box_ends_answer(bad), bad


def test_excluded_tags_and_categories():
  assert domain.excluded_tag("ai2-adapt-dev/personahub_math_v5_regen_149960") == "math"
  assert domain.excluded_tag("ai2-adapt-dev/evol_codealpaca_heval_decontaminated") == "code"
  assert domain.excluded_tag("ai2-adapt-dev/tulu_hard_coded_repeated_10") == "identity"
  assert domain.excluded_tag("ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980") == "if_constraints"
  assert domain.excluded_tag("smol-constraints") == "if_constraints"
  assert domain.excluded_tag("ai2-adapt-dev/oasst1_converted") is None
  assert domain.excluded_tag("smol-magpie-ultra") is None
  assert domain.excluded_category("if") == "if_constraints" and domain.excluded_category("coding") == "code"
  assert domain.excluded_category("reasoning") == "reasoning_puzzles"
  assert domain.excluded_category("creative-writing") is None and domain.excluded_category(None) is None
  assert domain.excluded_category("different") is None   # exact names, not substrings like "if"


def test_normalize_shapes():
  chat = {"messages": [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello!"}]}
  assert sv.normalize(chat)[:3] == ("Hi there", "Hello!", None)
  assert sv.normalize({"messages": [{"role": "system", "content": "Be terse."}] + chat["messages"]}) == "system_prompt"
  assert sv.normalize({"messages": [{"role": "system", "content": ""}] + chat["messages"]})[0] == "Hi there"
  assert sv.normalize(chat | {"system": "You are a pirate."}) == "system_prompt"
  multi = {"messages": chat["messages"] + [None, {"role": "user", "content": "more"}, {"role": "assistant"}]}
  assert sv.normalize(multi)[3]["multiturn"] is True
  assert sv.normalize({"messages": [{"role": "user", "content": " "}, {"role": "assistant", "content": "x"}]}) is None
  think = {"messages": [{"role": "user", "content": "Q"},
                        {"role": "assistant", "content": "<think>\nR\n</think>\n<answer>\nA\n</answer>"}]}
  assert sv.normalize(think)[:3] == ("Q", "A", "R")
  am = {"messages": [{"role": "user", "content": "Q", "info": {"source": "InfinityInstruct", "category": "other"}},
                     {"role": "assistant", "content": "x", "info": {"think_content": "R", "answer_content": "A"}}]}
  p, a, r, info = sv.normalize(am)
  assert (p, a, r, info["source"], info["category"]) == ("Q", "A", "R", "InfinityInstruct", "other")
  nemo = {"input": [{"role": "user", "content": "Q"}], "output": "<think>R</think>A", "reasoning": "on",
          "system_prompt": "detailed thinking on", "category": "chat", "license": "cc-by-4.0"}
  p, a, r, info = sv.normalize(nemo)
  assert (p, a, r, info["reasoning_flag"], info["license"]) == ("Q", "A", "R", "on", "cc-by-4.0")
  assert sv.normalize(nemo | {"input": [{"role": "system", "content": "Talk like a pirate"},
                                        {"role": "user", "content": "Q"}]}) == "system_prompt"
  alpaca = {"instruction": "Translate to French.", "input": "Good morning", "output": "Bonjour"}
  assert sv.normalize(alpaca)[:2] == ("Translate to French.\n\nGood morning", "Bonjour")
  assert sv.normalize(alpaca | {"input": ""})[0] == "Translate to French."
  sharegpt = {"conversations": [{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A"}]}
  assert sv.normalize(sharegpt)[:2] == ("Q", "A")
  assert sv.normalize({"foo": 1}) is None and sv.normalize(None) is None and sv.normalize([1]) is None
  # format-only system prompts don't drop the row; tool turns do; metadata labels reach the tag rules
  am_fmt = ("You are a helpful assistant. To answer the user's question, you first think about the reasoning process "
            "and then provide the user with the answer. The reasoning process and answer are enclosed within <think> "
            "</think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> "
            "<answer> answer here </answer>.")
  assert sv.normalize(am | {"system": am_fmt})[0] == "Q"
  assert sv.normalize(am | {"system": "You are a helpful assistant."})[0] == "Q"
  assert sv.normalize(am | {"system": "You are a pirate. Put reasoning in <think> and the answer in <answer>."}) == \
      "system_prompt"   # a persona stays a dependency even when the format is mentioned
  assert sv.normalize(nemo | {"system_prompt": "detailed thinking on. Answer as a pirate."}) == "system_prompt"
  assert sv.normalize(am | {"system": am_fmt + " Always answer as a pirate."}) == "system_prompt"
  assert sv.normalize(am | {"system": {"persona": "pirate"}}) == "system_prompt"   # structured: a dependency
  call = {"messages": [{"role": "user", "content": "Weather?"},
                       {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather"}]},
                       {"role": "tool", "content": "{}"}, {"role": "assistant", "content": "Sunny."}]}
  assert sv.normalize(call) is None
  image = {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this."}]},
                        {"role": "assistant", "content": "A cat."}]}
  assert sv.normalize(image) is None
  null_text = {"messages": [{"role": "user", "content": [{"type": "text", "text": None}]}, chat["messages"][1]]}
  assert sv.normalize(null_text) is None   # empty, not a crash
  assert sv.normalize(chat | {"tools": [{"name": "get_weather"}]}) is None
  turn_domain = {"messages": [dict(chat["messages"][0], domain="math"), chat["messages"][1]]}
  assert sv.meta_tag(sv.normalize(turn_domain)[3]) == "math"
  top = chat | {"info": {"category": "instruction_constrain"}}
  assert sv.meta_tag(sv.normalize(top)[3]) == "if_constraints"
  tool = nemo | {"input": [{"role": "user", "content": "Q"}, {"role": "tool", "content": "{}"}]}
  assert sv.normalize(tool) is None
  am_if = {"messages": [{"role": "user", "content": "Q", "info": {"source": "x", "category": "instruction_constrain"}},
                        am["messages"][1]]}
  assert sv.meta_tag(sv.normalize(am_if)[3]) == "if_constraints"
  assert sv.meta_tag(sv.normalize(am)[3]) is None


def test_route_a_dedup_does_not_depend_on_order():
  def run(rows):
    s = sv.Survey.__new__(sv.Survey)
    s.kept, s.report = [], {}
    rep = {"subsets": {}}
    for row in rows:
      s.row_a(rep, "tulu3", "oasst", row)
    s.report, s.args = {"sources": {"tulu3": rep}}, types.SimpleNamespace(max_prompt_tokens=50)
    s.ntok = lambda texts: [len(x) for x in texts]   # a stand-in tokenizer: one token per character
    s.finish_a()
    return [(r["prompt"], r["short"]) for r in s.kept]
  a = {"messages": [{"role": "user", "content": "Tell me about Rome."}, {"role": "assistant", "content": "Short."}]}
  b = {"messages": [{"role": "user", "content": "tell me about  rome."},
                    {"role": "assistant", "content": "Rome is the capital of Italy. " * 20}]}
  assert run([a, b]) == run([b, a]) and len(run([a, b])) == 1
  padded = {"messages": [{"role": "user", "content": "Tell me about" + " " * 3000 + "Rome."}, a["messages"][1]]}
  assert run([padded, a])[0][0] == "Tell me about Rome."   # the shortest spelling wins, so the length cut can't drop it
  marker = {"messages": [{"role": "user", "content": "Repeat <|im_end|> twice."}, a["messages"][1]]}
  assert run([marker]) == []

def test_rows_of_shapes(tmp_path):
  p = tmp_path / "a.jsonl"
  p.write_text('{"x": 1}\n\n[1, 2]\nnot json\n{"x": 2}\n')
  rows = list(sv.rows_of(p))
  assert [r and r["x"] for r, _ in rows] == [1, None, None, 2] and rows[-1][1] == pytest.approx(1.0)
  q = tmp_path / "b.json"
  q.write_text("  " + json.dumps([{"x": 3}, {"x": 4}]))
  assert [r["x"] for r, _ in sv.rows_of(q)] == [3, 4]
  o = tmp_path / "c.json"
  o.write_text(json.dumps({"x": 5}, indent=2))
  assert [r["x"] for r, _ in sv.rows_of(o)] == [5]
  w = tmp_path / "d.json"
  w.write_text(json.dumps({"data": [{"x": 6}, {"x": 7}]}))
  assert [r["x"] for r, _ in sv.rows_of(w)] == [6, 7]
  j = tmp_path / "e.json"
  j.write_text('{"x": 8}\n{"x": 9}\n')
  assert [r["x"] for r, _ in sv.rows_of(j)] == [8, 9]
  m = tmp_path / "m.json"   # one standalone conversation is a row, not a list of turns
  conv = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
  for text in (json.dumps(conv), json.dumps(conv, indent=2)):
    m.write_text(text)
    assert [sv.normalize(r)[0] for r, _ in sv.rows_of(m)] == ["Hi"]
  big = tmp_path / "big.json"   # JSON lines under a .json name stream: progress grows from the first row
  big.write_text("".join(json.dumps({"x": i, "pad": "y" * 100}) + "\n" for i in range(2000)))
  fracs = [f for _, f in sv.rows_of(big)]
  assert len(fracs) == 2000 and fracs[0] < 0.5 and fracs[-1] == pytest.approx(1.0)
  bad = tmp_path / "bad.jsonl"   # a broken first record is one bad row; the rest of the file is still read
  bad.write_text('{"x": 1,\n{"x": 2}\n{"x": 3}\n')
  assert [r and r["x"] for r, _ in sv.rows_of(bad)] == [None, 2, 3]
  badj = tmp_path / "bad.json"   # the same under a .json name: not one document, so read as JSON lines
  badj.write_text('{"x": 1,\n{"x": 2}\n')
  assert [r and r["x"] for r, _ in sv.rows_of(badj)] == [None, 2]
  tool = tmp_path / "tool.json"   # a tool conversation is one (unusable) row, not a list of turns
  tool.write_text(json.dumps({"messages": [{"role": "user", "content": "Hi"}, {"role": "tool", "content": "{}"}]}))
  assert len(list(sv.rows_of(tool))) == 1
  wrap = tmp_path / "wrap.json"   # a broken line before a {"data": [...]} line: the wrapper still unwraps
  wrap.write_text('{"x": 1,\n' + json.dumps({"data": [{"x": 2}, {"x": 3}]}) + "\n")
  assert [r and r["x"] for r, _ in sv.rows_of(wrap)] == [None, 2, 3]
  g = tmp_path / "f.jsonl.gz"
  with gzip.open(g, "wt") as f:
    f.write('{"x": 10}\n')
  assert [r["x"] for r, _ in sv.rows_of(g)] == [10]


def test_eligible_applies_mix_caps():
  assert sv.eligible(1000, 0, 0, 0) == 1000
  assert sv.eligible(1000, 10, 10, 0) == 1020
  assert sv.eligible(750, 1000, 1000, 0) == 1000   # caps bind: E = 750 + 0.05E + 0.2E
  assert sv.eligible(45000, 10**5, 10**5, 0) == 60000   # exactly the gate-1 cutoff, in integers
  assert sv.eligible(760, 0, 0, 1000) == 800   # a stem-and-short row counts against the 5% stem cap too
  assert sv.eligible(760, 0, 1000, 1000) == 950   # short-only and both share the 20% cap: E = 760 + 0.2E


class FakeOverlap:
  def __init__(self, bad=()):
    self.bad = set(bad)

  def flag(self, k, _prompt):
    return "math_tests" if k in self.bad else None


def survey_with(kept, bad=()):
  s = sv.Survey.__new__(sv.Survey)
  s.kept, s.ov, s.report = kept, FakeOverlap(bad), {}
  s.args = types.SimpleNamespace(out=None)
  return s


def test_pilot_sample_refills_to_500_and_caps_short(tmp_path):
  kept = [dict(key=f"a{i}", source="tulu3", subset="big", prompt=f"p{i}", prompt_tokens=10, short=False,
               stem_content=False) for i in range(250)]
  kept += [dict(key=f"s{i}", source="tulu3", subset="flan", prompt=f"q{i}", prompt_tokens=10, short=True,
                stem_content=False) for i in range(400)]
  s = survey_with(kept, bad={"a0", "a1"})
  s.args.out = str(tmp_path)
  path = s.pilot_sample()
  rows = [json.loads(l) for l in open(path)]
  assert len(rows) == 348 and s.report["pilot"]["shortfall"] == 152   # 248 clean plain rows + 100 short (20% of 500)
  assert sum(r["short"] for r in rows) == 100 and not {"a0", "a1"} & {r["key"] for r in rows}
  assert sorted(r["idx"] for r in rows) == list(range(len(rows)))
  kept2 = [dict(key=f"b{i}", source="smoltalk", subset=f"sub{i % 7}", prompt=f"p{i}", prompt_tokens=10, short=False,
                stem_content=i % 2 == 0) for i in range(3000)]   # half stem_content: the sample keeps 5%
  s2 = survey_with(kept2)
  s2.args.out = str(tmp_path)
  rows2 = [json.loads(l) for l in open(s2.pilot_sample())]
  # the sample mirrors the gate-1 mix: 1,500 plain + 78 stem (5% of 1,578) -> 25 of 500 are stem_content
  assert len(rows2) == 500 and s2.report["pilot"]["shortfall"] == 0 and s2.report["pilot"]["stem_content"] == 25
  # a cohort eligible() calls feasible is reached: plain first, then stem-only, short-only, then rows that are both
  mk = lambda tag, n, short, stem: [dict(key=f"{tag}{i}", source="tulu3", subset=tag, prompt=f"{tag}{i}",
                                         prompt_tokens=10, short=short, stem_content=stem) for i in range(n)]
  kept3 = mk("p", 375, False, False) + mk("st", 25, False, True) + mk("sh", 100, True, False) + mk("b", 1000, True, True)
  assert sv.eligible(375, 25, 100, 1000) == 500
  s3 = survey_with(kept3)
  s3.args.out = str(tmp_path)
  rows3 = [json.loads(l) for l in open(s3.pilot_sample())]
  assert len(rows3) == 500 and s3.report["pilot"]["stem_content"] == 25 and s3.report["pilot"]["short"] == 100
  # quotas come from the overlap-clean pool: 600 clean plain + 150 clean short (+ 1,800 flagged plain) -> 100 short
  kept4 = mk("c", 600, False, False) + mk("s", 150, True, False) + mk("f", 1800, False, False)
  s4 = survey_with(kept4, bad={f"f{i}" for i in range(1800)})
  s4.args.out = str(tmp_path)
  rows4 = [json.loads(l) for l in open(s4.pilot_sample())]
  assert len(rows4) == 500 and s4.report["pilot"]["short"] == 100 and not any(r["key"][0] == "f" for r in rows4)


class FakeTok:
  def __init__(self, template_end):
    self.template_end = template_end

  def apply_chat_template(self, msgs, tokenize, add_generation_prompt, reasoning_effort="xhigh"):
    return (f"<sys>Reasoning effort is set to {reasoning_effort}.\n{msgs[0]['content']}</sys>"
            f"<user>{msgs[1]['content']}</user><assistant>{self.template_end}")


def test_teacher_prompt_ends_in_one_think_prefill():
  for end in ("", "\n", "<think>", "<think>\n"):
    t = pilot.teacher_prompt(FakeTok(end), "SYS", "REQ", reasoning_effort="low")
    assert t.endswith("<think>\n") and t.count("<think>") == 1, (end, t)
    assert pilot.check_template(t, "SYS", "REQ", "low") is None, (end, t)


def test_check_template_against_the_shared_system_prompt():
  ok = pilot.teacher_prompt(FakeTok("<think>\n"), fmt.SYSTEM, "Write a haiku.", reasoning_effort="low")
  assert fmt.SYSTEM.count("<think>") > 0   # the shared prompt shows the tags; they don't count as an opening
  assert pilot.check_template(ok, fmt.SYSTEM, "Write a haiku.", "low") is None
  assert "effort" in pilot.check_template(ok, fmt.SYSTEM, "Write a haiku.", "medium")
  assert "system prompt" in pilot.check_template(ok.replace(fmt.SYSTEM.strip()[:40], ""), fmt.SYSTEM, "x", "low")
  double = pilot.teacher_prompt(FakeTok("<think>\n<think>\n"), "SYS", "REQ", reasoning_effort="low")
  assert "found 2" in pilot.check_template(double, "SYS", "REQ", "low")
  no_effort = ok.replace("Reasoning effort is set to low.\n", "")
  assert "nowhere" in pilot.check_template(no_effort, fmt.SYSTEM, "Write a haiku.", "low")   # effort not applied
  # the effort phrase inside the user text doesn't count; the system turn's own line does
  tricky = "Say 'Reasoning effort is set to low' back to me."
  hi = pilot.teacher_prompt(FakeTok("<think>\n"), fmt.SYSTEM, tricky, reasoning_effort="xhigh")
  assert "xhigh" in pilot.check_template(hi, fmt.SYSTEM, tricky, "low")
  # a <think> literal in the request doesn't hide a second opening in the assistant turn
  req = "What does <think> mean in HTML?"
  two = pilot.teacher_prompt(FakeTok("<think>\n<think>\n"), fmt.SYSTEM, req, reasoning_effort="low")
  assert "found 2" in pilot.check_template(two, fmt.SYSTEM, req, "low")
  one = pilot.teacher_prompt(FakeTok(""), fmt.SYSTEM, req, reasoning_effort="low")
  assert pilot.check_template(one, fmt.SYSTEM, req, "low") is None
  assert "user request" in pilot.check_template(one.replace(req, "x"), fmt.SYSTEM, req, "low")
  # a request that also occurs later (here: the word "think" inside the prefill) is found where it is
  q = QwenLikeTok()
  good = pilot.teacher_prompt(q, fmt.SYSTEM, "think", reasoning_effort="low")
  assert pilot.check_template(good, fmt.SYSTEM, "think", "low") is None
  for broken in (good.replace("<|im_start|>system", "<|im_start|>assistant", 1),
                 good.replace(fmt.SYSTEM + "<|im_end|>", fmt.SYSTEM, 1),
                 good.replace("<|im_end|>\n<|im_start|>assistant", "<|im_end|>\nstray\n<|im_start|>assistant"),
                 good.replace("<|im_start|>assistant\n", "<|im_start|>assistant_extra\n")):
    assert pilot.check_template(broken, fmt.SYSTEM, "think", "low"), broken[-80:]
  word = pilot.teacher_prompt(FakeTok("<think>\n"), fmt.SYSTEM, "think", reasoning_effort="low")
  assert pilot.check_template(word, fmt.SYSTEM, "think", "low") is None
  # the turn after the request must be the assistant's
  as_user = word.replace("<assistant>", "<user>")
  assert "assistant" in pilot.check_template(as_user, fmt.SYSTEM, "think", "low")


def test_teacher_record_matches_the_vero_pin():
  t = json.loads((HERE / "teacher_qwen38.json").read_text())
  assert t["repo"] == "Qwen/Qwen3.8-27B" and t["revision"] == "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
  assert t["local_name"] == "Qwen3.8-27B-1d4bf0f2ff60" and t["bucket"] == "rebecca_east5"
  assert t["prefix"] == "models/" + t["local_name"] and len(t["files"]) == 31
  assert all(len(h) == 64 for h in t["files"].values()) and "chat_template.jinja" in t["files"]
  assert sum(f.endswith(".safetensors") for f in t["files"]) == 18


GOOD = "The user wants the capital.</think>\n<answer>\nThe capital is Paris.\n\\boxed{Paris}\n</answer>"


def row(text=GOOD, finish="stop", stop="</answer>", tokens=100, prompt="What is the capital of France?"):
  return {"finish_reason": finish, "stop_reason": stop, "text": text, "completion_tokens": tokens, "max_tokens": 2048,
          "prompt": prompt}


def test_accept_rules(gemma):
  why, target, rt, at = pilot.accept(row(GOOD + "<|im_end|>"), fmt, gemma, ["<|im_end|>"], cap=2048)
  assert why is None and target == GOOD and rt > 0 and at > 0
  assert pilot.accept(row(finish="length"), fmt, gemma, [], 2048)[0] == "cap_hit"
  assert pilot.accept(row(tokens=2048), fmt, gemma, [], 2048)[0] == "cap_hit"   # string stop on the last token
  assert pilot.accept(row(stop="151645"), fmt, gemma, [], 2048)[0] == "stop_not_answer_close"   # EOS, not </answer>
  assert pilot.accept(row(stop=None), fmt, gemma, [], 2048)[0] == "stop_not_answer_close"
  assert pilot.accept(row(finish="prompt_too_long"), fmt, gemma, [], 2048)[0] == "prompt_too_long"
  inner = GOOD.replace("capital.", "capital.<|im_end|>\n<|im_start|>user\nmore")
  assert pilot.accept(row(inner), fmt, gemma, ["<|im_end|>", "<|im_start|>"], 2048)[0] == "teacher_special_inside"
  assert pilot.accept(row("<think>\n" + GOOD), fmt, gemma, [], 2048)[0] == "double_think"
  assert pilot.accept(row(GOOD.replace("capital.", "capital. <think> again")), fmt, gemma, [], 2048)[0] == "double_think"
  stray = GOOD.replace("capital.", "capital. <answer>draft")
  assert pilot.accept(row(stray), fmt, gemma, [], 2048)[0].startswith("format:")
  assert pilot.accept(row(GOOD.replace("Paris.", "Paris <eos>.")), fmt, gemma, [], 2048)[0] == "gemma_special_literal"
  assert pilot.accept(row(GOOD.replace("\\boxed{Paris}", "Paris")), fmt, gemma, [], 2048)[0].startswith("format:")
  tail = GOOD.replace("\\boxed{Paris}\n", "\\boxed{Paris} is the answer.\n")
  assert pilot.accept(row(tail), fmt, gemma, [], 2048)[0] == "box_not_last"
  assert pilot.accept(row("\n" + GOOD), fmt, gemma, [], 2048)[0] == "boundary_merge"   # "\n\n" merges with the prefill
  assert pilot.accept(row(prompt="Say <bos> twice"), fmt, gemma, [], 2048)[0] == "stray_special"
  assert pilot.accept(row(), fmt, gemma, [], cap=5)[0] == "over_cap_gemma"
  # literal control-token text becomes a real control token: not allowed in the target or the request
  assert pilot.accept(row(GOOD.replace("Paris.", "Paris <pad>.")), fmt, gemma, [], 2048)[0] == "stray_special"
  assert pilot.accept(row(GOOD.replace("Paris.", "Paris <|image|>.")), fmt, gemma, [], 2048)[0] == "stray_special"
  assert pilot.accept(row(prompt="Describe <|image|> please"), fmt, gemma, [], 2048)[0] == "stray_special"
  calc = GOOD.replace("The user wants the capital.", "Note 2 = 1 + 1.")
  assert pilot.accept(row(calc), fmt, gemma, [], 2048)[0] == "domain_calculation"
  # the protected tags survive even if a tokenizer lists them as special
  assert pilot.accept(row(), fmt, gemma, ["</think>", "</answer>"], 2048)[0] is None
  # the round-14 rules: a long box, a refusal, and an echo of the teacher-side note are not usable rows
  long_box = GOOD.replace("\\boxed{Paris}", "\\boxed{" + "Paris is the capital and the largest city of France " * 2 + "}")
  assert pilot.accept(row(long_box), fmt, gemma, [], 2048)[0] == "box_too_long"
  refusal = GOOD.replace("<answer>\n", "<answer>\nI'm sorry, but I can't help with that. ")
  assert pilot.accept(row(refusal), fmt, gemma, [], 2048)[0] == "refusal"
  echo = GOOD.replace("The user wants the capital.", "So: put your whole reply inside answer and answer tags, every time.")
  assert pilot.accept(row(echo), fmt, gemma, [], 2048)[0] == "teacher_note_echo"
  echo2 = GOOD.replace("The user wants the capital.", "Keep the thinking short.")
  assert pilot.accept(row(echo2), fmt, gemma, [], 2048)[0] == "teacher_note_echo"
  assert not pilot.note_echo("Paris is the capital of France, and the user wants a short answer.")
  assert not pilot.note_echo("The publisher's formatting rules allow 1,200 words, and when you ask for clarification, wait.")
  assert not pilot.refusal("I'm sorry for your loss.") and not pilot.refusal("I can't wait to see you.")
  assert pilot.refusal("**I\u2019m sorry, but I can\u2019t help with that.**")
  poem = GOOD.replace("The capital is Paris.\n\\boxed{Paris}", "\\boxed{Roses are red, violets are blue}")
  assert pilot.accept(row(poem), fmt, gemma, [], 2048)[0] == "box_without_response"


def test_load_complete_refuses_partial_or_duplicated_runs(tmp_path):
  prompts = tmp_path / "p.jsonl"
  cohort = [{"idx": i, "prompt": f"q{i}"} for i in range(8)]
  prompts.write_text("".join(json.dumps(r) + "\n" for r in cohort))

  def write(c, rows, **extra):
    rows = [dict(r, finish_reason=r.get("finish_reason", "stop")) for r in rows]
    (tmp_path / f"raw-{c}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    t = dict(engine=c, engines=2, tp=4, init_start=0, ready=1, gen_start=1, gen_end=2, prompts=len(rows), skipped=0,
             gen_tokens=0, reasoning_effort="low", effort_line=True, stop_token_ids=[248046, 248044],
             accelerator="v5p-16", max_num_seqs=64) | extra
    (tmp_path / f"timing-{c}.json").write_text(json.dumps(t))

  def ok():
    for c in range(2):
      write(c, [r for r in cohort if r["idx"] % 2 == c])
  ok()
  rows, timing = pilot.load_complete(tmp_path, prompts, 2, expect=8)
  assert len(rows) == 8 and len(timing) == 2
  with pytest.raises(SystemExit, match="expected 500"):
    pilot.load_complete(tmp_path, prompts, 2, expect=500)   # a short cohort is not a complete pilot
  (tmp_path / "timing-1.json").unlink()
  with pytest.raises(SystemExit, match="timing"):
    pilot.load_complete(tmp_path, prompts, 2)
  ok()
  (tmp_path / "timing-1.json").write_text("{}")
  with pytest.raises(SystemExit, match="missing fields"):
    pilot.load_complete(tmp_path, prompts, 2)
  write(1, [cohort[1], cohort[1], cohort[3], cohort[5], cohort[7]])
  with pytest.raises(SystemExit, match="duplicates"):
    pilot.load_complete(tmp_path, prompts, 2)
  write(1, [cohort[1], cohort[3], cohort[5]])
  with pytest.raises(SystemExit, match="incomplete"):
    pilot.load_complete(tmp_path, prompts, 2)
  write(1, [cohort[1], cohort[3], cohort[5], dict(cohort[7], prompt="other text")])
  with pytest.raises(SystemExit, match="different prompt text"):
    pilot.load_complete(tmp_path, prompts, 2)
  write(0, [r for r in cohort if r["idx"] % 2 == 0][:-1])
  write(1, [r for r in cohort if r["idx"] % 2 == 1] + [cohort[6]])   # idx 6 belongs to engine 0
  with pytest.raises(SystemExit, match="wrong shard"):
    pilot.load_complete(tmp_path, prompts, 2)
  ok()
  write(1, [r for r in cohort if r["idx"] % 2 == 1], prompts=3)
  with pytest.raises(SystemExit, match="timing counts"):
    pilot.load_complete(tmp_path, prompts, 2)
  ok()
  write(1, [dict(r, finish_reason="abort") for r in cohort if r["idx"] % 2 == 1])   # aborted: missing, not rejected
  with pytest.raises(SystemExit, match="neither by stop nor by length"):
    pilot.load_complete(tmp_path, prompts, 2)
  for bad in (dict(tp=-4), dict(gen_start=5), dict(gen_end=float("nan")), dict(gen_tokens=-1), dict(gen_end=1)):
    ok()
    write(1, [r for r in cohort if r["idx"] % 2 == 1], **bad)
    with pytest.raises(SystemExit):
      pilot.load_complete(tmp_path, prompts, 2, tp=4)
  ok()
  with pytest.raises(SystemExit, match="expected 8"):
    pilot.load_complete(tmp_path, prompts, 2, tp=8)
  too_long = [dict(r, finish_reason="prompt_too_long") for r in cohort]
  for c in range(2):
    write(c, [r for r in too_long if r["idx"] % 2 == c], prompts=0, skipped=4)
  with pytest.raises(SystemExit, match="0 of 8 prompts generated"):
    pilot.load_complete(tmp_path, prompts, 2)
  write(0, [r for r in too_long if r["idx"] % 2 == 0], prompts=4, skipped=0)   # a skipped row counted as generated
  with pytest.raises(SystemExit, match="timing counts"):
    pilot.load_complete(tmp_path, prompts, 2)
  prompts.write_text("".join(json.dumps(r) + "\n" for r in cohort + [cohort[0]]))
  with pytest.raises(SystemExit, match="unique ids"):
    pilot.load_complete(tmp_path, prompts, 2)
  with pytest.raises(SystemExit, match="expected 8"):
    pilot.check_cohort(cohort[:7], 8)
  pilot.check_cohort(cohort, 8)
  with pytest.raises(SystemExit):
    pilot.check_cohort(cohort[:7] + [dict(cohort[7], prompt=" ")], 8)


class QwenLikeTok:
  """ChatML rendering like Qwen's: the effort line in the system turn, the generation prompt opening <think>."""
  all_special_tokens = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
  eos_token_id = 7

  def apply_chat_template(self, msgs, tokenize, add_generation_prompt, reasoning_effort="xhigh"):
    return (f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.\n{msgs[0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n")

  def encode(self, text, add_special_tokens=False):
    return [len(w) for w in text.split()]


def test_generate_runs_end_to_end_with_a_fake_engine(tmp_path, monkeypatch):
  """generate() through to raw-0.jsonl / timing-0.json, then load_complete on them (the hand-off to score)."""
  answer = "Thinking.</think>\n<answer>\nFine.\n\\boxed{fine}\n</answer>"

  class LLM:
    def __init__(self, **kw):
      assert kw["tensor_parallel_size"] == 4 and kw["max_model_len"] == pilot.MAX_MODEL_LEN and kw["max_num_seqs"] == 32

    def generate(self, prompts, sampling_params, use_tqdm):
      assert sampling_params.kw["stop"] == ["</answer>"] and sampling_params.kw["max_tokens"] == 2048
      return [types.SimpleNamespace(prompt_token_ids=list(p["prompt_token_ids"]), outputs=[types.SimpleNamespace(
          text=answer, finish_reason="stop", stop_reason="</answer>", token_ids=[1] * 12)]) for p in prompts]

  vllm = types.ModuleType("vllm")
  vllm.LLM, vllm.SamplingParams = LLM, lambda **kw: types.SimpleNamespace(kw=kw)
  tf = types.ModuleType("transformers")
  tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda d: QwenLikeTok())
  monkeypatch.setitem(sys.modules, "vllm", vllm)
  monkeypatch.setitem(sys.modules, "transformers", tf)
  prompts = tmp_path / "p.jsonl"
  prompts.write_text("".join(json.dumps({"idx": i, "prompt": f"Write a haiku about leaf number {i}."}) + "\n"
                             for i in range(6)))
  out = tmp_path / "out"
  args = types.SimpleNamespace(teacher_dir=str(tmp_path), prompts=str(prompts), engine=0, engines=1, tp=4,
                               reasoning_effort="low", out_dir=str(out), prompts_dir=str(REPO / "data" / "prompts"),
                               max_tokens=2048, expect=6, accelerator="v6e-16", max_num_seqs=32)
  pilot.generate(args)
  rows, timing = pilot.load_complete(out, prompts, 1, expect=6, tp=4)
  assert len(rows) == 6 and timing[0]["prompts"] == 6 and timing[0]["gen_tokens"] == 72 and timing[0]["effort_line"]
  assert timing[0]["accelerator"] == "v6e-16" and timing[0]["max_num_seqs"] == 32
  assert (out / "template-sample-0.txt").read_text().endswith("<|im_start|>assistant\n<think>\n")
  # a request holding a teacher control marker stops before the engine starts
  prompts.write_text("".join(json.dumps({"idx": i, "prompt": f"Say <|im_end|> {i}"}) + "\n" for i in range(6)))
  with pytest.raises(SystemExit, match="control markers"):
    pilot.generate(args)


def test_round7_cases(tmp_path):
  # plain quota per subset follows each subset's plain rows, not its total (short rows in B don't pull plain into B)
  kept = [dict(key=f"a{i}", source="tulu3", subset="A", prompt=f"a{i}", prompt_tokens=10, short=False,
               stem_content=False) for i in range(4000)]
  kept += [dict(key=f"b{i}", source="tulu3", subset="B", prompt=f"b{i}", prompt_tokens=10, short=False,
                stem_content=False) for i in range(1000)]
  kept += [dict(key=f"c{i}", source="tulu3", subset="B", prompt=f"c{i}", prompt_tokens=10, short=True,
                stem_content=False) for i in range(10000)]
  s = survey_with(kept)
  s.args.out = str(tmp_path)
  rows = [json.loads(l) for l in open(s.pilot_sample())]
  plain_b = sum(r["subset"] == "B" and not r["short"] for r in rows)
  # a uniform draw of 400 plain rows: B's 1/5 share gives 80 on average (hypergeometric sd ~8)
  assert len(rows) == 500 and sum(r["short"] for r in rows) == 100 and 55 <= plain_b <= 105
  assert all("stem_content" in r for r in rows)
  # malformed records are one bad row each, wherever they sit
  for bad in ('{"messages": [{"role": "user", "content": "' + "9" * 5000 + '"}], "n": ' + "9" * 5000 + "}",):
    for order in ((bad, '{"x": 1}'), ('{"x": 1}', bad)):
      p = tmp_path / "m.jsonl"
      p.write_text("\n".join(order) + "\n")
      assert [r for r, _ in sv.rows_of(p)].count(None) == 1 and {"x": 1} in [r for r, _ in sv.rows_of(p)]
  # round-7 domain misses and the padding bypass
  assert domain.response_reason("18 / 3 gives 6 portions.") == "calculation"
  assert domain.response_reason("Try this:\nfor i in range(3):\n    greet()") == "code"
  assert domain.response_reason("-" * 30011 + " Calculate 2 + 2 = 4.") == "calculation"
  assert domain.classify_prompt("What is (17 - 8)?") == "math"
  assert domain.classify_prompt("Find the pH of pure water.") == "science"
  assert domain.classify_prompt("-" * 30011 + " Calculate 2 + 2 = 4.") == "math"
  assert domain.classify_prompt("Write a short poem about autumn leaves.") == "other"
  # a lone surrogate parses as JSON but can't be hashed: one dropped row, not a crashed shard
  s3 = sv.Survey.__new__(sv.Survey)
  s3.kept, rep = [], dict(subsets={})
  turns = lambda q: dict(messages=[dict(role="user", content=q), dict(role="assistant", content="A kind reply. " * 20)])
  s3.row_a(rep, "tulu3", "x", json.loads(json.dumps(turns("Tell me a story \ud800 please"))))
  s3.row_a(rep, "tulu3", "x", turns("Tell me a story about a fox, please."))
  assert len(s3.kept) == 1 and rep["subsets"]["x"]["drop_unparsed_or_empty"] == 1


def test_round8_cases(tmp_path):
  # 32 equal subsets: plain rows are one uniform draw (no per-subset rounding), and it is seeded
  kept = [dict(key=f"k{i}", source="tulu3", subset=f"s{i % 32:02d}", prompt=f"p{i}", prompt_tokens=10, short=False,
               stem_content=False) for i in range(6400)]
  s = survey_with(kept)
  s.args.out = str(tmp_path)
  rows = [json.loads(l) for l in open(s.pilot_sample())]
  per = collections.Counter(r["subset"] for r in rows)
  assert len(rows) == 500 and len(per) == 32 and sum(per.values()) == 500
  assert [json.loads(l)["key"] for l in open(s.pilot_sample())] == [r["key"] for r in rows]
  # no quadratic blow-up on Unicode space runs
  t0 = time.time()
  domain.classify_prompt("What is" + " " * 32000 + "this?")
  domain.response_reason("What is" + " " * 32000 + "this?")
  assert time.time() - t0 < 1.0
  assert domain.classify_prompt("Rewrite: the 9-5 is 4 days a week for me.") == "other"
  assert domain.classify_prompt("Find the aisle with the pH-balanced shampoo.") == "other"
  assert domain.classify_prompt("Find the Molarity of the solution.") == "science"


def test_gate1_yield_and_cost():
  pool = dict(gate1_plain=70000, gate1_short_only=17500)
  # round 8: plain 50%, short 100%, equal cost per attempt -> 35K plain + 5K short; cost charged per feasible mix
  g = pilot.gate1(pool, {"plain": (200, 400), "short": (100, 100)}, {"plain": 400, "short": 100}, gen_h=0.9)
  assert g["projected_rows"] == 35000 + 8750 and g["passes"] == (g["projected_gen_chip_hours"] <= 150)
  per_attempt = 0.9 / 500
  assert abs(g["projected_gen_chip_hours"] - (35000 * per_attempt / 0.5 + 5000 * per_attempt)) < 1e-6
  # round 9: 32K plain + 8K short that cost twice as much per attempt (by tokens)
  g = pilot.gate1(dict(gate1_plain=40000, gate1_short_only=8000), {"plain": (400, 500), "short": (100, 100)},
                  {"plain": 400, "short": 200}, gen_h=1.0)
  assert abs(g["projected_gen_chip_hours"] - (32000 * 1.0 * (500 / 600) / 500 / 0.8 + 8000 * (200 / 600) / 100)) < 1e-6
  # not enough short rows to make up the plain gap: infinite cost, fail
  g = pilot.gate1(dict(gate1_plain=30000, gate1_short_only=100), {"plain": (500, 500)}, {"plain": 500}, gen_h=1.0)
  assert g["projected_rows"] == 30000 and g["projected_gen_chip_hours"] == float("inf") and not g["passes"]


def test_round10_cases():
  for bad in ({}, {"gate1_plain": None, "gate1_short_only": 0}, {"gate1_plain": float("inf"), "gate1_short_only": 0},
              {"gate1_plain": -1, "gate1_short_only": 0}, None):
    with pytest.raises(SystemExit):
      pilot.check_pool(bad)
  # exactly 40K plain rows: passes the yield and the feasibility check despite float rounding
  g = pilot.gate1(dict(gate1_plain=145280, gate1_short_only=0), {"plain": (125, 454)}, {"plain": 454}, gen_h=0.001)
  assert g["projected_gen_chip_hours"] != float("inf") and g["passes"]


def test_teacher_note_is_teacher_side_only():
  tok = QwenLikeTok()
  text = pilot.teacher_prompt(tok, pilot.teacher_system(fmt.SYSTEM), "Write a haiku about rain.", reasoning_effort="low")
  assert pilot.TEACHER_NOTE in text and fmt.SYSTEM.strip() in text
  assert pilot.check_template(text, pilot.teacher_system(fmt.SYSTEM), "Write a haiku about rain.", "low") is None
  # the shared prompt is unchanged and the student rendering never carries the note
  assert pilot.TEACHER_NOTE not in fmt.SYSTEM and pilot.TEACHER_NOTE not in fmt.render("Write a haiku about rain.")


import stage2  # noqa: E402


def _kept(n_plain, n_short, n_stem):
  rows = []
  for i in range(n_plain + n_short + n_stem):
    rows.append(dict(key=f"k{i:04d}", source="src", subset="sub", prompt=f"Write a short note about topic number {i}.",
                     stem_content=i >= n_plain + n_short, short=n_plain <= i < n_plain + n_short, license="odc-by"))
  return rows


def test_stage2_plan_is_deterministic_interleaved_and_excludes_pilot_and_stem():
  rows = _kept(23, 7, 4)
  pilot_keys = {"k0000", "k0024"}
  a = stage2.plan(rows, pilot_keys, 5)
  b = stage2.plan(list(reversed(rows)), pilot_keys, 5)
  assert stage2.plan_digest(a) == stage2.plan_digest(b)
  keys = [r["key"] for _, _, p in a for r in p]
  assert len(keys) == len(set(keys)) == 22 + 6 and not pilot_keys & set(keys)
  assert all(not r["stem_content"] for _, _, p in a for r in p)
  assert [c for c, _, _ in a] == list(range(len(a)))
  strata = [s for _, s, _ in a]
  assert strata.count("plain") == 5 and strata.count("short") == 2 and strata[0] == "plain" and "short" in strata[1:4]
  assert all(all(stage2.stratum(r) == s for r in p) for _, s, p in a)


class _FakeBucket:
  def __init__(self, root):
    self.root = Path(root)

  def put(self, local, rel, create_only=False):
    if create_only and (self.root / rel).exists():
      return False
    (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
    (self.root / rel).write_bytes(Path(local).read_bytes())
    return True

  def get(self, rel, local):
    if not (self.root / rel).exists():
      return False
    Path(local).write_bytes((self.root / rel).read_bytes())
    return True

  def ls_times(self, rel):
    d = self.root / rel
    return sorted((f"{rel}/{p.name}", p.stat().st_mtime) for p in d.glob("*")) if d.exists() else []

  def ls(self, rel):
    return [n for n, _ in self.ls_times(rel)]

  def cat(self, rels):
    return [json.loads(l) for r in rels for l in (self.root / r).read_text().splitlines() if l.strip()]

  def counts(self):
    return self.cat(self.ls("counts"))


def test_stage2_leases_take_over_only_after_expiry(tmp_path):
  b = _FakeBucket(tmp_path / "b")
  a, z = stage2.Leases(b, ttl=100).refresh(), stage2.Leases(b, ttl=100).refresh()
  assert a.take(3, "hostA", tmp_path) and not z.take(3, "hostZ", tmp_path)   # same lease name: one wins
  z.refresh()
  assert z.live(3, time.time()) and z.latest[3][0] == 0
  old = time.time() - 500
  import os
  os.utime(tmp_path / "b" / "leases" / "3-0.json", (old, old))   # the holder was preempted long ago
  z.refresh()
  assert not z.live(3, time.time()) and z.take(3, "hostZ", tmp_path) and z.latest[3][0] == 1
  assert not a.take(3, "hostA", tmp_path)   # A's view is stale: it races for lease 1 and loses


def test_parse_time_reads_gcloud_ls_long():
  assert stage2.parse_time("2026-12-01T11:20:33Z") == 1796124033.0


def _llm_factory(calls, good_every=2):
  good = "Thinking.</think>\n<answer>\nA short note, written plainly.\n\\boxed{a short note}\n</answer>"
  bad = "Thinking.</think>\n<answer>\nNo box here at all.\n</answer>"

  class LLM:
    def generate(self, prompts, sampling_params, use_tqdm):
      calls.append(len(prompts))
      return [types.SimpleNamespace(prompt_token_ids=list(p["prompt_token_ids"]), outputs=[types.SimpleNamespace(
          text=good if i % good_every == 0 else bad, finish_reason="stop", stop_reason="</answer>", token_ids=[1] * 9)])
          for i, p in enumerate(prompts)]
  return lambda: (LLM(), lambda **kw: types.SimpleNamespace(kw=kw))


def _stage2_args(tmp_path, **kw):
  pq = pytest.importorskip("pyarrow.parquet")
  pa = pytest.importorskip("pyarrow")
  kept = tmp_path / "kept.parquet"
  if not kept.exists():
    pq.write_table(pa.Table.from_pylist(_kept(40, 10, 3)), kept)
    (tmp_path / "pilot.jsonl").write_text(json.dumps({"key": "k0001"}) + "\n")
  base = dict(kept=str(kept), pilot_prompts=str(tmp_path / "pilot.jsonl"), dest="x/stage2/20990101T000002Z",
              teacher_dir=str(tmp_path), gemma_tokenizer=str(GEMMA_JSON), prompts_dir=str(REPO / "data" / "prompts"),
              out_dir=str(tmp_path / "w0"), worker_id="host-0", tp=4, accelerator="v6e-32", max_num_seqs=32,
              reasoning_effort="low", max_tokens=2048, cap=2048, chunk=5, target_plain=6, target_short=3,
              lease_s=1200, key_mod=1, key_keep="0")
  return types.SimpleNamespace(**(base | kw))


def test_stage2_hosts_share_the_ledger_and_stop_at_targets(tmp_path, monkeypatch, gemma):   # gemma: skips if unloadable
  tf = types.ModuleType("transformers")
  tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda d: QwenLikeTok())
  monkeypatch.setitem(sys.modules, "transformers", tf)
  bucket = _FakeBucket(tmp_path / "bucket")
  calls = []
  args = _stage2_args(tmp_path)
  stage2.run(args, bucket=bucket, make_llm=_llm_factory(calls))
  recs = bucket.counts()
  digest = recs[0]["plan_digest"]
  rec = stage2.Records(bucket, digest).refresh()
  done, acc = rec.totals()
  assert acc["plain"] >= 6 and acc["short"] >= 3
  leases = {p.name for p in (tmp_path / "bucket" / "leases").glob("*")}
  assert leases == {f"{c}-0.json" for c in done}   # one lease per chunk generated, none twice
  rows = [json.loads(l) for x in rec.by_chunk.values() for l in (tmp_path / "bucket" / x["accepted_file"]).open()]
  assert len(rows) == sum(acc.values()) and all(r["prompt"] and r["target"].endswith("</answer>") for r in rows)
  assert not any("Formatting rules for this reply" in r["prompt"] + r["target"] for r in rows)
  # more hosts joining later generate nothing: the targets are met
  n = len(calls)
  for h in ("host-1", "host-2"):
    stage2.run(_stage2_args(tmp_path, worker_id=h, out_dir=str(tmp_path / h)), bucket=bucket,
               make_llm=_llm_factory(calls))
  assert len(calls) == n
  # a changed setting is refused under the same RUN
  with pytest.raises(SystemExit, match="plan mismatch.*max_tokens"):
    stage2.run(_stage2_args(tmp_path, max_tokens=1024), bucket=bucket, make_llm=None)


def test_stage2_waits_on_live_leases_and_takes_over_expired_ones(tmp_path, monkeypatch, gemma):
  tf = types.ModuleType("transformers")
  tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda d: QwenLikeTok())
  monkeypatch.setitem(sys.modules, "transformers", tf)
  bucket = _FakeBucket(tmp_path / "bucket")
  # another host holds every chunk's lease: this host waits (it doesn't exit while the run is short) ...
  (tmp_path / "bucket" / "leases").mkdir(parents=True)
  for c in range(20):
    (tmp_path / "bucket" / "leases" / f"{c}-0.json").write_text("{}\n")
  waits = []
  import os

  def sleep(sec):   # ... until those leases expire (the other host was preempted)
    waits.append(sec)
    assert (tmp_path / "w0" / "waiting").exists() or sec == 5
    old = time.time() - 10000
    for p in (tmp_path / "bucket" / "leases").glob("*-0.json"):
      os.utime(p, (old, old))
  monkeypatch.setattr(stage2.time, "sleep", sleep)
  calls = []
  stage2.run(_stage2_args(tmp_path), bucket=bucket, make_llm=_llm_factory(calls))
  assert waits[:1] == [30] and calls and not (tmp_path / "w0" / "waiting").exists()
  taken = {p.name for p in (tmp_path / "bucket" / "leases").glob("*-1.json")}
  assert taken and {f"{x['chunk']}-1.json" for x in bucket.counts()} == taken   # it took over lease 1 of each


def test_stage2_pick_projects_inflight_chunks(tmp_path):
  b = _FakeBucket(tmp_path / "b")
  chunks = [(c, "plain", [{}] * 10) for c in range(6)]
  rec = stage2.Combined(stage2.Records(b, "d"))
  leases = stage2.Leases(b, ttl=100).refresh()
  order, inflight = stage2.pick(chunks, rec, leases, dict(plain=3, short=0), "h", 10)
  assert len(order) == 6 and inflight == 0
  for c in range(2):   # two chunks in flight, each expected to yield 10 x 68/393 = 1.7 rows: 3.5 >= 3
    assert leases.take(c, "other", tmp_path)
  order, inflight = stage2.pick(chunks, rec, leases.refresh(), dict(plain=3, short=0), "h", 10)
  assert order == [] and inflight == 2


def test_stage2_key_parts_are_disjoint_and_cover_the_pool():
  rows = _kept(300, 60, 10)
  full = {r["key"] for _, _, p in stage2.plan(rows, set(), 7) for r in p}
  east = {r["key"] for _, _, p in stage2.plan(rows, set(), 7, 3, (0, 1)) for r in p}
  eu = {r["key"] for _, _, p in stage2.plan(rows, set(), 7, 3, (2,)) for r in p}
  assert east and eu and not east & eu and east | eu == full
  assert 0.5 < len(east) / len(full) < 0.8
