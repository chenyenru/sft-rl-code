"""The shared prompt and response format (SHARED_FORMAT.md) in one place, for SFT data, RL, the step-0 check and eval.

    render(question)          the prompt: <bos>{system}\\n\\nUser: {question}\\n\\nAssistant: <think>\\n
    tokens=SpecialTokens      the model's BOS/EOS (default GEMMA4; OLMICRO has no BOS and ends with <|endoftext|>):
                              render/prompt_ids take tokens=, parse/extract_answer/grade_math take eos=tokens.eos
    render(question, target)  the SFT sequence: prompt + target + <eos>
    prompt_ids(question, tok) prompt token ids, with exactly one <bos> and no <eos>
    parse(completion)         the format check on a generated completion (the text after the <think>\\n prefill)
    grade_math(completion, answers)  reward 0.8 * correct (Math-Verify) + 0.2 * format valid, scored independently

`completion` is the decoded response with special tokens kept, so a response that stopped on <eos> ends with the
text "<eos>" and a truncated one does not (tunix's vLLM sampler decodes this way).
"""
import re
from dataclasses import dataclass
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = Path(__file__).resolve().parent
SYSTEM_PROMPT_PATH = HERE / "shared_system_prompt.txt"
CHAT_TEMPLATE_PATH = HERE / "chat_template.jinja"
SYSTEM = SYSTEM_PROMPT_PATH.read_text()
CHAT_TEMPLATE = CHAT_TEMPLATE_PATH.read_text()
BOS, EOS = "<bos>", "<eos>"
BOS_ID, EOS_ID = 2, 1          # Gemma 4


@dataclass(frozen=True)
class SpecialTokens:
    """A model family's sequence tokens. bos=None: the model has no BOS, and the prompt starts with the system text."""
    bos: str | None
    eos: str
    bos_id: int | None
    eos_id: int


GEMMA4 = SpecialTokens(BOS, EOS, BOS_ID, EOS_ID)
# allenai/olmicro-*-base: no BOS (config bos_token_id null), eos <|endoftext|> 100257 (the 275M parity M1 tokenizer
# check: experiments/olmicro/tpu-parity/RESULTS.md; same tokenizer config on olmicro-2.7b-base)
OLMICRO = SpecialTokens(None, "<|endoftext|>", None, 100257)
THINK_END, ANSWER_OPEN, ANSWER_CLOSE = "</think>", "<answer>", "</answer>"
BOXED = re.compile(r"\\boxed\s*\{")
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _raise(msg):
    raise ValueError(msg)


# The environment HF apply_chat_template uses: sandboxed, trim_blocks, lstrip_blocks, raise_exception.
_ENV = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
_ENV.globals["raise_exception"] = _raise
_TEMPLATE = _ENV.from_string(CHAT_TEMPLATE)


def messages(question, target=None, system=SYSTEM):
    """Chat messages for one example; `question` is a string or a list of {"type": "image"|"text"} parts."""
    m = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return m + [{"role": "assistant", "content": target}] if target is not None else m


def render(question, target=None, system=SYSTEM, tokens=GEMMA4):
    return _TEMPLATE.render(messages=messages(question, target, system), bos_token=tokens.bos or "",
                            eos_token=tokens.eos, add_generation_prompt=target is None)


def prompt_ids(question, tokenizer, system=SYSTEM, tokens=GEMMA4):
    """Token ids of the prompt (a `tokenizers.Tokenizer` or a transformers tokenizer), checked for one leading BOS
    (none when tokens.bos is None) and no EOS."""
    enc = tokenizer.encode(render(question, system=system, tokens=tokens), add_special_tokens=False)
    ids = list(getattr(enc, "ids", enc))
    if tokens.bos_id is None:
        ok = tokens.eos_id not in ids
    else:
        ok = ids[:1] == [tokens.bos_id] and ids.count(tokens.bos_id) == 1 and tokens.eos_id not in ids
    if not ok:
        raise ValueError(f"prompt must have {'no BOS' if tokens.bos_id is None else 'one leading BOS'} "
                         f"and no EOS: {ids[:8]}...")
    return ids


@dataclass(frozen=True)
class Parsed:
    valid: bool
    reason: str               # "ok", or why the format is invalid
    answer: str | None = None  # inside <answer>...</answer>
    result: str | None = None  # the \boxed{} content, or the python block's code


def boxed_contents(text) -> list[str]:
    """Get contents of every \\boxed{...} in `text`; an unclosed \\boxed{ is skipped (parse() then rejects it)."""
    out = []
    for m in BOXED.finditer(text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            out.append(text[m.end():i - 1])
    return out


def parse(completion, kind="boxed", eos=EOS):
    """SHARED_FORMAT.md's validity rule. kind="boxed" (math, science, visual) or "python" (code).

    Valid format <think>...</think><answer>one \\boxed{} or ```python```block</answer>whitespace<eos>
    `eos` is the model's end-of-sequence text as decoded with special tokens kept (SpecialTokens.eos).
    """
    if not completion.endswith(eos):
        return Parsed(False, "no <eos> at the end (truncated or stopped elsewhere)")
    body = completion[:-len(eos)]
    if body.count(THINK_END) != 1:
        return Parsed(False, f"{body.count(THINK_END)} </think>")
    reasoning, after = body.split(THINK_END)
    if not reasoning.strip():
        return Parsed(False, "empty reasoning")
    after = after.strip()
    if not (after.startswith(ANSWER_OPEN) and after.endswith(ANSWER_CLOSE)):
        return Parsed(False, "not <answer>...</answer> right after </think> and before <eos>")
    answer = after[len(ANSWER_OPEN):-len(ANSWER_CLOSE)]
    if ANSWER_OPEN in answer or ANSWER_CLOSE in answer:
        return Parsed(False, "nested or repeated <answer> tags")
    if kind == "python":
        blocks = PYTHON_BLOCK.findall(answer)
        if len(blocks) != 1 or answer.count("```python") != 1:
            return Parsed(False, f"{answer.count('```python')} python blocks", answer)
        return Parsed(True, "ok", answer, blocks[0])
    if kind != "boxed":
        raise ValueError(kind)
    n = len(BOXED.findall(answer))
    boxes = boxed_contents(answer)
    if len(boxes) != n:
        return Parsed(False, "unclosed \\boxed{ in the answer", answer)
    if n != 1:
        return Parsed(False, ("0 boxes" if n == 0 else "several boxes") + " in the answer", answer)
    if not boxes[0].strip():
        return Parsed(False, "empty \\boxed{}", answer)
    return Parsed(True, "ok", answer, boxes[0])


def init_grading_worker():
    """Initializer for a spawned grading process: CPU only, Math-Verify imported up front."""
    import os  # pylint: disable=import-outside-toplevel
    os.environ.update(JAX_PLATFORMS="cpu", TPU_VISIBLE_DEVICES="")
    import math_verify  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import


def _as_boxed(s):
    s = str(s).strip()
    return s if "\\boxed" in s else "\\boxed{" + s + "}"


CORRECT_WEIGHT, FORMAT_WEIGHT = 0.8, 0.2   # reward = 0.8 * correct + 0.2 * format valid, scored independently


def extract_answer(completion, eos=EOS):
    """The answer to grade, whatever the format: the \\boxed{} inside <answer> when the format is valid, otherwise
    the last \\boxed{} after the last </think> (the whole completion if there is none), as the DeepScaleR grader."""
    p = parse(completion, "boxed", eos)
    if p.valid:
        return p.result
    text = completion[:-len(eos)] if completion.endswith(eos) else completion
    region = text.rsplit(THINK_END, 1)[1] if THINK_END in text else text
    boxes = boxed_contents(region)
    return boxes[-1] if boxes else None


def grade_math(completion, answers, eos=EOS):
    """reward = CORRECT_WEIGHT * correct + FORMAT_WEIGHT * format_valid. Returns a dict.

    correct: Math-Verify matches extract_answer(completion) to any gold answer (format not required).
    format_valid: parse(completion) is valid (format only, right or wrong answer).
    Math-Verify applies its own parsing and verification time limits (signal-based: call it in a process's main
    thread, e.g. a process pool worker). Both sides are parsed as \\boxed{...}, so extraction is the same for both.
    """
    from math_verify import parse as mv_parse, verify  # pylint: disable=import-outside-toplevel

    p = parse(completion, "boxed", eos)
    pred = extract_answer(completion, eos)
    correct = False
    if pred is not None and pred.strip():
        parsed = mv_parse(_as_boxed(pred))
        correct = bool(parsed) and any(verify(mv_parse(_as_boxed(a)), parsed) for a in answers)
    reward = CORRECT_WEIGHT * correct + FORMAT_WEIGHT * p.valid
    return dict(reward=reward, correct=bool(correct), valid=p.valid, reason=p.reason, predicted=pred)
