"""Vero's accuracy grader for the reward types of the chart split (numeric, string_match, multiple_choice), copied from
the vendored vero_reward package so the dev scorer needs neither the package's other imports (langdetect, nltk, numpy,
Pillow, scipy) nor its folder.

Source: zlab-princeton/vero @ 025ca3c800fc95224c86323c1f7fd33dceed3090, vero-rl/vero_reward, as vendored byte-for-byte
by the trace run in ~/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/code/vero_reward (manifest.json
there) and staged by rl/remote_rl.sh for the RL reward:
  text_normalization.py              sha256 6cf6502296ea8182271e321fd2398715320be84469af18f42bf3e3a6769ad4e4
  math_verify_reward_type_boxed.py   sha256 27f8842b30c1a10f05603fae6b7678f9704d12b89bbef8db5caa1f6b29d00920

Every definition below is that source's text, unchanged and in the source's order, except:
  - acc_reward: the grounding/clicking branch is removed, the handler table keeps only the reward types whose handlers
    are copied here, and a reward type outside that table raises ValueError instead of falling back to
    _default_acc_reward (marked "EDIT" in the function);
  - the definitions of other reward types (number_list, web_action, grounding, clicking, instruction following, the
    default grader) and format_reward / compute_score are not copied.
test_dev_score.py checks each copied definition against the source text, and acc_reward's results against the
package's, when the vendored package is on the machine.

Needs math-verify (0.9.0, as rl/remote_rl.sh installs it) and sympy. math_verify's time limits are signal-based: call
from a process's main thread. _log_timeout prints to stdout.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

import sympy
from math_verify import parse, verify
from math_verify.errors import TimeoutException
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, StringExtractionConfig

CHART_REWARD_TYPES = ("numeric", "string_match", "multiple_choice")
SOURCE_COMMIT = "025ca3c800fc95224c86323c1f7fd33dceed3090"
SOURCE_SHA256 = {
    "text_normalization.py": "6cf6502296ea8182271e321fd2398715320be84469af18f42bf3e3a6769ad4e4",
    "math_verify_reward_type_boxed.py": "27f8842b30c1a10f05603fae6b7678f9704d12b89bbef8db5caa1f6b29d00920",
}
# Definitions copied unchanged, by source file (acc_reward, edited, is checked by behaviour instead).
COPIED = {
    "text_normalization.py": ("_NON_ALNUM_PATTERN", "_WHITESPACE_PATTERN", "_THOUSANDS_SEP_PATTERN",
                              "_TRAILING_DECIMAL_PATTERN", "_ARTICLES", "_PUNCT_TRANSLATION", "_normalize_unicode",
                              "_normalize_numbers", "_strip_articles", "normalize_text_for_match"),
    "math_verify_reward_type_boxed.py": ("_PARSE_TIMEOUT", "_VERIFY_TIMEOUT", "_ANSWER_PATTERN", "_BOXED_REWARD_TYPES",
                                         "_NUMERIC_EXTRACTION_TARGETS", "_safe_truncate", "_log_timeout", "_extract_answer",
                                         "_extract_boxed_contents", "_extract_last_boxed_bracket_content",
                                         "_strip_tex_text_wrapper", "_extract_tolerance", "_extract_reward_type",
                                         "_string_match_reward", "_multiple_choice_reward", "_normalize_text_for_match",
                                         "_coerce_float", "_numeric_candidates", "grade_numeric", "_numeric_reward"),
}


# ---- from vero_reward/text_normalization.py ----

_NON_ALNUM_PATTERN = re.compile(r"[\W_]+")

_WHITESPACE_PATTERN = re.compile(r"\s+")

_THOUSANDS_SEP_PATTERN = re.compile(r"(?<=\d),(?=\d{3}\b)")

_TRAILING_DECIMAL_PATTERN = re.compile(r"\b(\d+)\.0+\b(?!\.)")

_ARTICLES = {"a", "an", "the"}

_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def _normalize_unicode(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = unicodedata.normalize("NFD", normalized)
    return "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Mn"
    )


def _normalize_numbers(text: str) -> str:
    text = _THOUSANDS_SEP_PATTERN.sub("", text)
    return _TRAILING_DECIMAL_PATTERN.sub(r"\1", text)


def _strip_articles(text: str) -> str:
    tokens = text.split()
    if not tokens:
        return text
    kept = [token for token in tokens if token not in _ARTICLES]
    if not kept:
        return text
    # Avoid stripping when it would drop meaningful single-letter tokens.
    if not any(len(token) > 1 for token in kept):
        return text
    return " ".join(kept)


def normalize_text_for_match(text: Any) -> str:
    normalized = str(text)
    normalized = _normalize_unicode(normalized)
    normalized = normalized.translate(_PUNCT_TRANSLATION)
    normalized = _normalize_numbers(normalized)
    normalized = normalized.lower()
    normalized = _NON_ALNUM_PATTERN.sub(" ", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return _strip_articles(normalized)


# ---- from vero_reward/math_verify_reward_type_boxed.py ----

_PARSE_TIMEOUT = 3

_VERIFY_TIMEOUT = 3

_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

_BOXED_REWARD_TYPES = {
    "string_match",
    "multiple_choice",
    "number_list",
    "web_action",
    "numeric",
    "list_string_match",
    "counting",
    "search",
}

_NUMERIC_EXTRACTION_TARGETS = [
    LatexExtractionConfig(boxed_match_priority=0),
    ExprExtractionConfig(),
]


def _safe_truncate(text: Any, limit: int = 200) -> str:
    try:
        rendered = str(text)
    except Exception:
        rendered = "<unprintable>"
    if len(rendered) > limit:
        return rendered[: limit - 3] + "..."
    return rendered


def _log_timeout(context: str, truth: Any, pred: Any) -> None:
    truth_preview = _safe_truncate(truth)
    pred_preview = _safe_truncate(pred)
    print(f"[math_verify timeout] {context} | truth={truth_preview!r} | pred={pred_preview!r}")


def _extract_answer(predict_str: str) -> str:
    answer_match = _ANSWER_PATTERN.search(predict_str)
    candidate = answer_match.group(1).strip() if answer_match else predict_str.strip()
    return candidate


def _extract_boxed_contents(text: str) -> list[str]:
    if not text:
        return []

    contents: list[str] = []
    idx = 0
    while True:
        start = text.find(r"\boxed", idx)
        if start == -1:
            break
        cursor = start + len(r"\boxed")
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
            idx = cursor
            continue
        cursor += 1
        depth = 1
        content_start = cursor
        while cursor < len(text) and depth > 0:
            ch = text[cursor]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            content = text[content_start : cursor - 1].strip()
            content = _strip_tex_text_wrapper(content)
            contents.append(content)
            idx = cursor
        else:
            break
    return contents


def _extract_last_boxed_bracket_content(text: str) -> str | None:
    """Return payload from the last malformed '\\boxed[...]' block, if present."""
    if not text:
        return None

    idx = 0
    last_content: str | None = None
    while True:
        start = text.find(r"\boxed", idx)
        if start == -1:
            break
        cursor = start + len(r"\boxed")
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text):
            break
        if text[cursor] != "[":
            idx = cursor + 1
            continue
        cursor += 1
        depth = 1
        content_start = cursor
        while cursor < len(text) and depth > 0:
            ch = text[cursor]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            cursor += 1
        if depth == 0:
            last_content = text[content_start : cursor - 1].strip()
            idx = cursor
        else:
            break
    return last_content


def _strip_tex_text_wrapper(text: str) -> str:
    if not text:
        return text
    stripped = text.lstrip()
    if not stripped.startswith(r"\text"):
        return text
    idx = len(r"\text")
    while idx < len(stripped) and stripped[idx].isspace():
        idx += 1
    if idx >= len(stripped) or stripped[idx] != "{":
        return text
    idx += 1
    depth = 1
    content_start = idx
    while idx < len(stripped) and depth > 0:
        ch = stripped[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return text
    content = stripped[content_start : idx - 1].strip()
    trailing = stripped[idx:].strip()
    if trailing:
        return text
    return content


def _extract_tolerance(extra_info: Any) -> float | None:
    if not isinstance(extra_info, dict):
        return None
    tolerance = extra_info.get("tolerance")
    if tolerance is None:
        return None
    try:
        tolerance_value = float(tolerance)
    except (TypeError, ValueError):
        return None
    if tolerance_value < 0:
        return None
    return tolerance_value


def _extract_reward_type(extra_info: Any) -> str | None:
    if not isinstance(extra_info, dict):
        return None
    reward_type = extra_info.get("reward_type")
    if not isinstance(reward_type, str):
        return None
    reward_type = reward_type.strip().lower()
    allowed = {
        "string_match",
        "multiple_choice",
        "number_list",
        "web_action",
        "numeric",
        "list_string_match",
        "counting",
        "search",
        "grounding",
        "clicking",
        "instruction_following_llm_judge",
        "instruction_following",
        "llm_judge",
    }
    if reward_type in allowed:
        return reward_type
    return None


def _string_match_reward(stripped_predicted: str, truth: str, **_: Any) -> float:
    normalized_pred = _normalize_text_for_match(stripped_predicted)
    normalized_truth = _normalize_text_for_match(truth)
    if not normalized_pred or not normalized_truth:
        return 0.0
    return 1.0 if normalized_pred == normalized_truth else 0.0


def _multiple_choice_reward(stripped_predicted: str, truth: str, **_: Any) -> float:
    try:
        parsed = parse(
            truth,
            extraction_config=[
                StringExtractionConfig(
                    strings=(
                        "A",
                        "B",
                        "C",
                        "D",
                        "E",
                        "F",
                        "G",
                        "H",
                        "I",
                        "J",
                        "K",
                        "L",
                        "M",
                        "N",
                        "O",
                        "P",
                        "Q",
                        "R",
                        "S",
                        "T",
                        "U",
                        "V",
                        "W",
                        "X",
                        "Y",
                        "Z",
                    )
                )
            ],
            parsing_timeout=_PARSE_TIMEOUT,
        )
    except TimeoutException:
        _log_timeout("multiple_choice", truth, stripped_predicted)
        parsed = None
    except Exception:
        parsed = None

    if parsed is None:
        parsed_values = []
    elif isinstance(parsed, (list, tuple, set)):
        parsed_values = list(parsed)
    else:
        parsed_values = [parsed]

    normalized_truth = str(parsed_values[0]) if parsed_values else truth
    return _string_match_reward(stripped_predicted, normalized_truth, **_)


def _normalize_text_for_match(text: Any) -> str:
    return normalize_text_for_match(text)


def _coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        pass
    try:
        expr = sympy.sympify(value)
        if expr.is_real or expr.is_number:
            evaluated = expr.evalf()
            return float(evaluated)
    except Exception:
        pass
    return None


def _numeric_candidates(text: str) -> list[float]:
    candidates: list[float] = []

    direct = _coerce_float(text)
    if direct is not None:
        candidates.append(direct)

    try:
        parsed = parse(text, _NUMERIC_EXTRACTION_TARGETS, parsing_timeout=_PARSE_TIMEOUT)
    except TimeoutException:
        _log_timeout("numeric_parse", text, text)
        parsed = None
    except Exception:
        parsed = None

    parsed_values: list[Any]
    if parsed is None:
        parsed_values = []
    elif isinstance(parsed, (list, tuple, set)):
        parsed_values = list(parsed)
    else:
        parsed_values = [parsed]

    for value in parsed_values:
        coerced = _coerce_float(value)
        if coerced is not None:
            candidates.append(coerced)

    unique_candidates: list[float] = []
    for val in candidates:
        if not any(abs(val - existing) <= 1e-12 for existing in unique_candidates):
            unique_candidates.append(val)
    return unique_candidates


def grade_numeric(gold: str, pred: str, precision: int = 6, tolerance: float | None = None) -> int:
    """
    Returns:
        1 if pred matches gold numerically,
        0 if it does not,
       -1 if parsing/comparison failed.
    """

    if tolerance is not None:
        try:
            tol = float(tolerance)
        except (TypeError, ValueError):
            return -1
        if tol < 0:
            return -1

        gold_candidates = _numeric_candidates(gold)
        pred_candidates = _numeric_candidates(pred)
        if not gold_candidates or not pred_candidates:
            return -1

        for gold_value in gold_candidates:
            for pred_value in pred_candidates:
                diff = abs(gold_value - pred_value)
                if abs(gold_value) <= 1e-12:
                    if diff <= tol:
                        return 1
                elif diff <= tol * abs(gold_value):
                    return 1
        return 0

    try:
        gold_parsed = parse(
            gold, _NUMERIC_EXTRACTION_TARGETS, parsing_timeout=_PARSE_TIMEOUT
        )
        pred_parsed = parse(
            pred, _NUMERIC_EXTRACTION_TARGETS, parsing_timeout=_PARSE_TIMEOUT
        )
    except TimeoutException:
        _log_timeout("numeric_parse_verify", gold, pred)
        return -1
    except Exception:
        return -1

    if gold_parsed is None or pred_parsed is None:
        return -1

    try:
        verified = verify(
            gold_parsed,
            pred_parsed,
            float_rounding=precision,
            strict=True,
            allow_set_relation_comp=False,
            timeout_seconds=_VERIFY_TIMEOUT,
        )
    except TimeoutException:
        _log_timeout("numeric_verify", gold, pred)
        return -1
    except Exception:
        return -1

    return 1 if verified else 0


def _numeric_reward(stripped_predicted: str, truth: str, *, extra_info: Any | None = None, **_: Any) -> float:
    tolerance = _extract_tolerance(extra_info)
    result = grade_numeric(truth, stripped_predicted, precision=6, tolerance=tolerance)
    return 1.0 if result == 1 else 0.0


def acc_reward(predict_str: str, ground_truth: str, use_boxed: bool = False, extra_info=None) -> float:  # noqa: ARG001
    raw_predicted = _extract_answer(predict_str)
    stripped_predicted = raw_predicted.strip()
    reward_type = _extract_reward_type(extra_info)
    if not reward_type:
        print(f"[acc_reward] Missing or invalid reward_type in extra_info: {extra_info!r}")
    if reward_type in _BOXED_REWARD_TYPES:
        boxed_values = _extract_boxed_contents(stripped_predicted)
        if boxed_values and boxed_values[-1]:
            stripped_predicted = boxed_values[-1].strip()
        elif r"\boxed" in stripped_predicted:
            malformed_bracket = _extract_last_boxed_bracket_content(stripped_predicted)
            if malformed_bracket:
                stripped_predicted = malformed_bracket
    # EDIT (chart copy): the source's `elif reward_type in {"grounding", "clicking"}:` branch is removed.
    if not stripped_predicted:
        return 0.0

    truth = ground_truth.strip()
    reward_handlers = {   # EDIT (chart copy): only the entries whose handlers are copied here
        "string_match": _string_match_reward,
        "multiple_choice": _multiple_choice_reward,
        "numeric": _numeric_reward,
        "counting": _string_match_reward,
        "search": _string_match_reward,
    }
    handler = reward_handlers.get(reward_type)
    if not handler:   # EDIT (chart copy): the source falls back to _default_acc_reward here
        raise ValueError(f"reward type {reward_type!r} is not graded by this copy (it has {sorted(reward_handlers)})")

    try:
        return handler(stripped_predicted, truth, extra_info=extra_info)
    except Exception:
        return 0.0
