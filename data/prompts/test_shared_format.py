"""Tests for shared_format.py. Run from data/prompts:
  uv run --no-project --with pytest --with jinja2 --with tokenizers --with huggingface_hub \
      --with 'math-verify[antlr4_9_3]' python -I -m pytest -q test_shared_format.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_format as fmt  # noqa: E402

QS = ["What is 2+3?", "  Find all $x$ with $x^2=4$.\n", [{"type": "image"}, {"type": "text", "text": "What does the chart show?"}]]
GOOD = "Let me add. 2+3=5.</think>\n<answer>\nAdding gives 5.\n\n\\boxed{5}\n</answer><eos>"


@pytest.mark.parametrize("q", QS)
def test_prompt_shape(q):
    p = fmt.render(q)
    assert p.startswith("<bos>" + fmt.SYSTEM.strip() + "\n\nUser: ")
    assert p.endswith("\n\nAssistant: <think>\n")


def test_sft_sequence_is_prompt_plus_target_plus_eos():
    t = "r</think>\n<answer>\n\\boxed{5}\n</answer>"
    assert fmt.render("q", t) == fmt.render("q") + t + "<eos>"


def test_image_parts_render_before_text():
    assert fmt.render(QS[2]).endswith("User: <|image|>What does the chart show?\n\nAssistant: <think>\n")


def test_rejects_other_shapes():
    for m in ([{"role": "user", "content": "q"}],
              [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "user", "content": "q"}]):
        with pytest.raises(ValueError):
            fmt._TEMPLATE.render(messages=m, bos_token="<bos>", eos_token="<eos>")


def test_system_prompt_has_no_literal_special_tokens():
    for s in ("<bos>", "<eos>", "<pad>", "<|turn>", "<turn|>", "<|image|>"):
        assert s not in fmt.SYSTEM, f"{s!r} in the system prompt tokenizes to a special token mid-sequence"


def test_prompt_ids_with_the_gemma_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    tok = tokenizers.Tokenizer.from_file(hub.hf_hub_download(
        "google/gemma-4-E4B", "tokenizer.json", revision="11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"))
    ids = fmt.prompt_ids("What is 2+3?", tok)
    assert ids[0] == fmt.BOS_ID and ids.count(fmt.BOS_ID) == 1 and fmt.EOS_ID not in ids
    assert tok.encode("<eos>", add_special_tokens=False).ids == [fmt.EOS_ID]  # why a literal "<eos>" is forbidden


def test_parse_valid():
    p = fmt.parse(GOOD)
    assert p.valid and p.result == "5" and p.answer.strip().startswith("Adding")
    assert fmt.parse(GOOD.replace("</answer><eos>", "</answer>\n<eos>")).valid
    assert fmt.parse("r</think><answer>\\boxed{\\frac{1}{2}}</answer><eos>").result == "\\frac{1}{2}"


@pytest.mark.parametrize("bad,why", [
    (GOOD[:-len("<eos>")], "no <eos>"),                                     # truncated / no eos
    (GOOD + "more", "no <eos>"),                                            # text after eos
    (GOOD.replace("</think>", ""), "0 </think>"),
    (GOOD.replace("</think>", "</think></think>"), "2 </think>"),
    ("  </think>\n<answer>\\boxed{5}</answer><eos>", "empty reasoning"),
    ("r</think>\nso \\boxed{5}<eos>", "not <answer>"),
    ("r</think>\n<answer>\\boxed{5}</answer> extra<eos>", "not <answer>"),
    ("r</think>\n<answer>a</answer><answer>\\boxed{5}</answer><eos>", "nested"),
    ("r</think>\n<answer>5</answer><eos>", "0 boxes"),
    ("r</think>\n<answer>\\boxed{4} or \\boxed{5}</answer><eos>", "several boxes"),
    ("r</think>\n<answer>the answer is \\(\\boxed{150\\)\n</answer><eos>", "unclosed"),   # seen in OpenR1 traces
    ("r</think>\n<answer>\\boxed{ }</answer><eos>", "empty"),
])
def test_parse_invalid(bad, why):
    p = fmt.parse(bad)
    assert not p.valid and why in p.reason, p.reason


def test_parse_python():
    good = "r</think>\n<answer>\nHere it is.\n```python\nprint(1)\n```\n</answer><eos>"
    assert fmt.parse(good, "python").result == "print(1)\n"
    assert not fmt.parse(good.replace("```python\nprint(1)\n```", "print(1)"), "python").valid
    assert not fmt.parse(good.replace("</answer>", "```python\nx\n```</answer>"), "python").valid


def test_grade_math():
    pytest.importorskip("math_verify")
    r = lambda c, a: fmt.grade_math(c, a)["reward"]
    assert r(GOOD, ["5"]) == pytest.approx(1.0)                                  # correct, valid format
    assert r(GOOD, ["6"]) == pytest.approx(0.2)                                  # wrong, valid format
    assert r(GOOD, ["6", "5"]) == pytest.approx(1.0)                             # any gold answer
    assert r(GOOD[:-len("<eos>")], ["5"]) == pytest.approx(0.8)                  # correct, truncated: no format credit
    assert r("2+3=5 so \\boxed{5}", ["5"]) == pytest.approx(0.8)              # no </think>: last box of the whole text
    assert r("guess \\boxed{4}</think> then \\boxed{5}<eos>", ["4"]) == 0    # only boxes after the last </think> count
    assert r("no answer at all", ["5"]) == 0
    half = "r</think>\n<answer>\n\\boxed{\\frac{1}{2}}\n</answer><eos>"
    assert r(half, ["0.5"]) == pytest.approx(1.0)
    assert r(half, ["\\dfrac12"]) == pytest.approx(1.0)
    assert r(half, ["\\boxed{\\frac{1}{2}}"]) == pytest.approx(1.0)          # gold given already boxed


def test_system_prompt_is_the_locked_version():
    # SHARED_FORMAT.md records this sha256; change both together, deliberately.
    import hashlib
    assert hashlib.sha256(fmt.SYSTEM_PROMPT_PATH.read_bytes()).hexdigest() == \
        "247b49765e6f494effedba8f17655c392ace7398ec09b4c60297e81f41caf035"


def test_olmicro_tokens_render_without_bos():
    p = fmt.render("What is 2+3?", tokens=fmt.OLMICRO)
    assert p.startswith(fmt.SYSTEM.strip() + "\n\nUser: ") and "<bos>" not in p
    t = "r</think>\n<answer>\n\\boxed{5}\n</answer>"
    assert fmt.render("q", t, tokens=fmt.OLMICRO) == fmt.render("q", tokens=fmt.OLMICRO) + t + "<|endoftext|>"


def test_parse_and_grade_with_another_eos():
    good = GOOD[:-len("<eos>")] + "<|endoftext|>"
    assert fmt.parse(good, eos="<|endoftext|>").valid
    assert not fmt.parse(good).valid               # the default is still Gemma's <eos>
    assert not fmt.parse(GOOD, eos="<|endoftext|>").valid
    assert fmt.extract_answer(good, eos="<|endoftext|>") == "5"


class _FakeTok:
    def __init__(self, ids):
        self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self.ids


def test_prompt_ids_without_bos():
    assert fmt.prompt_ids("q", _FakeTok([5, 6, 7]), tokens=fmt.OLMICRO) == [5, 6, 7]
    with pytest.raises(ValueError):
        fmt.prompt_ids("q", _FakeTok([5, 100257]), tokens=fmt.OLMICRO)
    with pytest.raises(ValueError):
        fmt.prompt_ids("q", _FakeTok([5, 6]))       # Gemma default still requires the leading <bos>
