"""Rules-only check of SCP-116K DeepSeek-R1 answers against source answer keys (no model judge).

Answer keys: shizhediao/SCP-116K-cleaned `reward_model.ground_truth` (short answers taken from the source
solutions). Traces: EricLu/SCP-116K `r1_response` / `r1_reasoning_content`. Questions are joined on normalized text
(case kept); a question whose cleaned rows disagree on the key is dropped.

Per raw trace the R1 answer is the last top-level \\boxed{} of `r1_response` (an unclosed box after it rejects the
trace). Methods, tried in order, per answer part; false accepts are the risk being minimized:
  exact         equality after removing LaTeX wrappers and spacing (case kept; an `x =` prefix is dropped only when one
                side has it)
  numeric       when both sides parse as number + unit, ONLY this rule applies: units equal (case kept), or one side has
                none (tagged _one_side_unit); value within 1% relative (integers below 1000 without units must be
                equal), or equal after rounding to the key's significant figures (>= 2, within 5%)
  math_verify   Math-Verify 0.9.0, both sides boxed, as the RL reward; skipped when either side is prose, has a unit,
                or the prediction is an equation that the key is not; also skipped for reaction arrows and limits,
                and when Math-Verify reads only a leading number out of a longer text
Multi-part keys (top-level ; , \\\\ and labelled (a)(b)) are accepted only when R1 gives the same number of parts (its
top-level boxes, or split from its last box), labels agree when R1 gives them, distinct key parts stay distinct, and
every part matches in order.

Run with a Python that has Math-Verify 0.9.0 and pyarrow, e.g.
  experiments/openmathinstruct-answer-test/.venv/bin/python -I verify_rules.py CACHE OUT
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, getcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq

CLEAN_GLOB = "datasets--shizhediao--SCP-116K-cleaned/snapshots/*/data.parquet"
RAW_GLOB = "datasets--EricLu--SCP-116K/snapshots/*/default/partial-train/*.parquet"
PROMPT_SUFFIX = "Let's think step by step and output the final answer within \\boxed{}."
FOCUS = re.compile(r"physics|chemistry|biology|genetics|botany|zoology|microbiology|electromagnetism|"
                   r"thermodynamics|optics|astronomy|mechanics", re.I)
REL_TOL = 0.01
SIGFIG_MAX_REL = 0.05

# ---------- question-format screen (copied from the 2026-11-28 SCP open-question audit) ----------
explicit_choice = re.compile(
    r"\b(?:which|what|one|any|all|none|some|both)\s+(?:one\s+|ones\s+)?of\s+"
    r"(?:the following|these (?:choices|options|statements|answers)|the given (?:choices|options))\b"
    r"|\b(?:multiple[- ]choice|select\s+(?:all that apply|one (?:answer|option)|the (?:correct|best|most appropriate)\s+(?:answer|option)|one of the following)"
    r"|choose\s+(?:all that apply|(?:one|two|three) of (?:the following|these)|the (?:correct|best)\s+(?:choice|option|alternative|answer))"
    r"|(?:correct|best|incorrect|wrong)\s+(?:choice|option|alternative)|answer\s+choices|none of the above|all of the above"
    r"|both\s*\(?[a-d]\)?\s+(?:and|&)\s*\(?[a-d]\)?|one answer only)\b"
    r"|\\begin\{(?:choices|oneparchoices|checkboxes)\}|\\(?:choice|CorrectChoice)\b",
    re.I,
)
binary = re.compile(
    r"\b(?:true\s*(?:or|/|and)\s*false|false\s*(?:or|/)\s*true|yes\s*(?:or|/)\s*no"
    r"|no\s*(?:or|/)\s*yes|(?:true|false)\s*\(\s*(?:T|F)\s*\))\b",
    re.I,
)
option_mark = re.compile(r"(?<![\w\\])(?:\(([A-Ha-h1-8])\)|\[([A-Ha-h1-8])\]|([A-Ha-h1-8])[.):：])(?=\s|\$|\\)")
figure = re.compile(
    r"<image>|!\[|\b(?:shown|given|illustrated|indicated|depicted|represented|pictured|drawn|described)\s+"
    r"(?:schematically\s+)?(?:in|by|on)\s+(?:the\s+|this\s+|accompanying\s+|above\s+|below\s+)?"
    r"(?:fig(?:ure)?s?\.?|diagram|image|illustration|picture|graph|table)\b"
    r"|\b(?:from|in|using|see|refer to|according to|look at|consider)\s+"
    r"(?:the\s+|this\s+|accompanying\s+|above\s+|below\s+)?"
    r"(?:fig(?:ure)?s?\.?|diagram|image|illustration|picture|graph|table)\s*(?:\d|[A-Z]\b|above|below|shown|provided|accompanying)"
    r"|\b(?:figure|diagram|photo|image|graph|table)\s+(?:shown|provided|above|below|on the (?:left|right)|accompanying)\b"
    r"|\b(?:see|refer to|shown in)\s+(?:the\s+)?(?:fig(?:ure)?\.?|diagram|image|illustration|picture)\b",
    re.I,
)
dependency = re.compile(
    r"\b(?:from|using|refer to|see|in|based on|of|for|repeat|rework)\s+(?:the\s+)?"
    r"(?:same\s+|previous\s+|preceding\s+|above\s+)?(?:problem|question|example|exercise|equation)s?\s+"
    r"(?:\d+(?:[.-]\d+)*|above|below|from part)\b",
    re.I,
)
literal_lb = re.compile(r"\\n(?![a-z])")
sentence_question = re.compile(r"(?:^|(?<=[.!?])\s+)([^?]+)\?")
closed_start = re.compile(
    r"^\s*(?:(?:\(?[a-z\d]+\)?[.)])\s*)?(?:is|are|was|were|does|do|did|can|could|would|will|has|have|should|may|must)\b",
    re.I,
)
open_instruction = re.compile(
    r"\b(?:explain|justify|derive|prove|show|calculate|compute|determine|find|why|how"
    r"|under what conditions|describe|give an example)\b",
    re.I,
)


def question_format(question, gold):
    """'open', or why the question is closed-form / not self-contained (heuristic, conservative)."""
    answer = compact(gold).strip("[](){}").lower()
    question = literal_lb.sub("\n", question)
    if answer in {"yes", "no", "true", "false", "t/f", "y/n", "t", "f"} or binary.search(question) or re.match(
            r"(?i)^\s*(?:\$|\\text\{)?(?:yes|no|true|false)\b\s*[,;:.]", gold):
        return "binary_choice"
    if any(closed_start.match(m[1]) and not open_instruction.search(question[m.start(1):])
           for m in sentence_question.finditer(question)):
        return "closed_question_style"
    if explicit_choice.search(question) or re.fullmatch(r"(?:option|choice)?[a-h]", answer):
        return "multiple_choice"
    letters = {next(g for g in m.groups() if g).lower() for m in option_mark.finditer(question)}
    if {"a", "b", "c"} <= letters or {"b", "c", "d"} <= letters or len(letters & set("abcdefgh")) >= 4:
        return "multiple_choice_or_subparts"
    if figure.search(question) or re.search(r"\b(?:fig(?:ure)?s?\.?|diagram)\s*\.?\s*\d", question, re.I):
        return "missing_visual_reference"
    if dependency.search(question) or re.search(
            r"\b(?:previous|preceding|prior)\s+(?:problem|example|exercise|question)s?\b", question, re.I):
        return "external_problem_reference"
    return "open"



# ---------- text helpers ----------
getcontext().prec = 60
SUFFIXES = (PROMPT_SUFFIX, PROMPT_SUFFIX.replace("\\b", "\x08"))


def strip_suffix(question):
    question = question.rstrip()
    for suffix in SUFFIXES:
        if question.endswith(suffix):
            return question[:-len(suffix)].rstrip()
    return question


def normalize_question(text):
    """NFC, literal \\n and whitespace collapsed, trailing ?.: dropped; case kept (2 mW and 2 MW differ)."""
    return " ".join(unicodedata.normalize("NFC", literal_lb.sub(" ", text)).split()).rstrip(" ?.:")


def question_key(text):
    return sha256(normalize_question(text).encode()).hexdigest()


def boxed(text):
    """Top-level \\boxed{} (content, start) pairs, and whether an unclosed \\boxed{ follows the last closed one."""
    out, pos = [], 0
    for match in re.finditer(r"\\boxed\s*\{", text):
        if match.start() < pos:
            continue  # nested inside the previous box
        depth, i = 1, match.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth:
            return out, True
        out.append((text[match.end():i - 1], match.start()))
        pos = i
    return out, False


WRAP = re.compile(r"\\(?:text|mathrm|mathbf|mathit|textbf|textrm|operatorname|boxed|displaystyle)\s*\{([^{}]*)\}")
THOUSANDS = re.compile(r"^([-+−]?)(\d{1,3}(?:,\d{3})+)(?![\d,])")
PLACEHOLDER = re.compile(r"(?i)^(?:[-—?]+|n/?a|unknown|not available|none|no (?:answer|solution)(?: (?:was )?found)?|"
                         r"not (?:provided|applicable)|answer|)$")


def unwrap(text):
    previous = None
    while previous != text:
        previous, text = text, WRAP.sub(r"\1", text)
    return text


def drop_thousands(text):
    """'16,700 J' -> '16700 J', only when that comma group is the whole leading number and the text has no other
    commas or brackets (so coordinates and lists keep their commas)."""
    match = THOUSANDS.match(text)
    if match and text.count(",") == match[2].count(",") and not re.search(r"[\[\]()⟨⟩]", text):
        return text[:match.start(2)] + match[2].replace(",", "") + text[match.end(2):]
    return text


def clean(text):
    """Strip math delimiters, wrappers and spacing macros; case and Unicode superscripts are kept."""
    text = unicodedata.normalize("NFC", text).strip()
    for left, right in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
        if text.startswith(left) and text.endswith(right) and len(text) > len(left) + len(right):
            text = text[len(left):-len(right)].strip()
    text = unwrap(text)
    text = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", text)
    text = text.replace("\\langle", "⟨").replace("\\rangle", "⟩").replace("µ", "μ")
    text = re.sub(r"\\[dt]frac(?![A-Za-z])", r"\\frac", text)
    text = re.sub(r"(?<!\\)\\(?:,|;|:|!|quad\b|qquad\b| )|~", " ", text)
    text = text.replace("{,}", ",")
    text = re.sub(r"\.$", "", " ".join(text.split())).strip()
    return drop_thousands(text)


def compact(text):
    """clean() without whitespace, except between two digits or two letters ('1 2' != '12', '2 m s' != '2 ms')."""
    text = re.sub(r"(?<=\d)\s+(?=\d)|(?<=[A-Za-z])\s+(?=[A-Za-z])", "\u2423", clean(text))
    return re.sub(r"\s+", "", text)


LHS = re.compile(r"^([A-Za-z\\][\w\\{}^_',]{0,24}?)\s*(?:=|\\approx|≈)\s*(\S.*)$")
APPROX = re.compile(r"^(?:\\approx|≈|\\sim|approximately)\s*", re.I)


def split_lhs(text):
    text = APPROX.sub("", clean(text))
    match = LHS.match(text)
    return (match[1], match[2].strip()) if match else (None, text)


def align_lhs(gold, pred):
    """Drop a short 'x =' prefix. When both sides have one, the left sides must agree; returns None otherwise."""
    g_lhs, g_rhs = split_lhs(gold)
    p_lhs, p_rhs = split_lhs(pred)
    if g_lhs is not None and p_lhs is not None and compact(g_lhs) != compact(p_lhs):
        return None
    return g_rhs, p_rhs


# ---------- multi-part splitting ----------
LABEL = re.compile(r"(?i)(?:^|(?<=[\s;,]))\(([a-h]|i{1,3}|iv|vi{0,3}|ix)\)\s*")
ENVIRONMENT = re.compile(r"\\begin\{(?:aligned|align\*?|array|cases|gathered|split)\}(?:\{[^{}]*\})?"
                         r"|\\end\{(?:aligned|align\*?|array|cases|gathered|split)\}")


def split_parts(text):
    """Returns (parts, labels). With (a)/(b) labels, each label starts one part and nothing may precede the first;
    otherwise split at top-level ; , \\\\ (and 'and' when the text has digits). parts == [text] for one part."""
    text = ENVIRONMENT.sub(" ; ", clean(text)).replace("&", "")
    pieces = LABEL.split(text)
    if len(pieces) > 1:
        head, labels, segments = pieces[0], pieces[1::2], pieces[2::2]
        segments = [re.sub(r"\.$", "", seg.strip(" ;,")).strip() for seg in segments]
        if head.strip(" ;,") or not all(segments):
            return [text, text], ["?"]  # malformed labelling: never matches a key's parts
        return segments, [label.lower() for label in labels]
    labels = []
    split_and = bool(re.search(r"\d", text))
    parts, depth, start, i = [], 0, 0, 0
    while i < len(text):
        ch = text[i]
        if ch in "{([⟨":
            depth += 1
        elif ch in "})]⟩":
            depth -= 1
        elif depth == 0:
            sep = 0
            if ch == ";" or (ch == "," and not (re.search(r"(?<![\d.])\d{1,3}$", text[:i])
                                                and re.match(r",\d{3}(?!\d)", text[i:]))):
                sep = 1  # a comma between a digit and exactly three digits is a thousands separator
            elif text.startswith("\\\\", i):
                sep = 2
            elif split_and and (m := re.match(r"\s+and\s+", text[i:])):
                sep = len(m[0])
            if sep:
                parts.append(text[start:i])
                start = i = i + sep
                continue
        i += 1
    parts.append(text[start:])
    parts = [re.sub(r"\.$", "", p.strip(" ;,")).strip() for p in parts]
    parts = [p for p in parts if p]
    return (parts or [text]), labels


# ---------- numeric comparison ----------
NUMBER = re.compile(
    r"^([-+−]?)(\d+(?:\.\d*)?|\.\d+)\s*"
    r"(?:(?:\\times|×|\\cdot|\*)\s*10\s*\^\s*(?:\{\s*([-+−]?\d+)\s*\}|([-+−]?\d+))|[eE]([-+−]?\d+)(?![\w.]))?"
    r"(.*)$")
PREFIX = r"(?:da|[YZEPTGMkhdcmnpfazyμ])?"
BASE = (r"(?:m|s|g|A|K|mol|cd|Hz|N|Pa|J|W|C|V|F|Ω|S|Wb|T|H|lm|lx|Bq|Gy|Sv|L|l|eV|bar|atm|cal|Torr|torr|Da|M|rad|sr"
        r"|t|h|min|yr|ly|pc|AU|au|b|Å|ppm|ppb|mmHg|psi|rpm|erg|dyn|amu|u|D|G|Ci|R|mi|ft|in|lb|gal|dB|kWh|Wh)")
UNIT_TOKEN = re.compile(PREFIX + BASE)
UNIT_WORDS = {
    "mole", "moles", "liter", "liters", "litre", "litres", "meter", "meters", "metre", "metres", "gram", "grams",
    "joule", "joules", "watt", "watts", "volt", "volts", "newton", "newtons", "kelvin", "pascal", "pascals", "tesla",
    "henry", "farad", "coulomb", "coulombs", "second", "seconds", "minute", "minutes", "hour", "hours", "hr", "hrs",
    "day", "days", "year", "years", "sec", "ohm", "ohms", "gauss", "sievert", "gray", "becquerel", "curie", "rem",
    "barn", "barns", "fermi", "calorie", "calories", "electronvolt", "electronvolts", "atmosphere", "atmospheres",
    "kilogram", "kilograms", "kilometer", "kilometers", "centimeter", "centimeters", "millimeter", "millimeters",
    "nanometer", "nanometers", "micrometer", "micrometers", "angstrom", "angstroms", "lux", "dyne", "dynes", "ergs",
    "mph", "cycles", "rev", "revolutions", "radian", "radians", "steradian", "photons", "atoms", "molecules",
}
SINGLE_UNITS = set("msgKNJWVACFHTLlMuhdΩ°%Å")
_ATOM = r"(?:[A-Za-zμΩÅ]+|°[CF]?|%)(?:\^\(?-?\d+\)?|_\d+)?"
UNIT_SHAPE = re.compile(rf"\(?{_ATOM}(?:[/·*]\(?{_ATOM}\)?)*\)?(?:\^\(?-?\d+\)?)?")


def parse_unit(raw):
    """Normalized unit (case kept), '' for none, or None when the suffix is not a plain unit."""
    unit = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|\\circ|\\degree|°|\bdegrees?\b|\bdeg\b", "°", raw)
    unit = re.sub(r"\\%|\bpercent\b", "%", unit)
    for macro, symbol in (("\\mu", "μ"), ("µ", "μ"), ("\\Omega", "Ω"), ("\\cdot", "·"), ("\\AA", "Å"),
                          ("\\text", ""), ("\\mathrm", ""), ("−", "-")):
        unit = unit.replace(macro, symbol)
    if unit.count("{") != unit.count("}") or unit.count("(") != unit.count(")"):
        return None
    unit = re.sub(r"(?<=[A-Za-zμΩÅ}\d])\s+(?=[A-Za-zμΩÅ\\{])", "·", unit.strip())  # 'm s' -> 'm·s', not 'ms'
    unit = re.sub(r"[\s{}$]", "", unit)
    if not unit:
        return ""
    if not UNIT_SHAPE.fullmatch(unit):
        return None  # operators, trailing punctuation or stray characters
    if "\\" in unit or not re.match(r"[A-Za-z°%μΩÅ/]", unit):
        return None  # LaTeX left over, or the suffix starts with ^, =, + or a digit: an expression
    if re.search(r"\d", re.sub(r"\^\(?-?\d+\)?|_\d+", "", unit)):
        return None  # a second number
    for token in re.findall(r"[A-Za-zμΩÅ]+", unit):
        if len(token) == 1:
            if token not in SINGLE_UNITS:
                return None
        elif not UNIT_TOKEN.fullmatch(token) and token.casefold() not in UNIT_WORDS:
            return None  # a word, not a unit
    return unit


class Quantity:
    __slots__ = ("value", "unit", "sig", "integer")

    def __init__(self, value, unit, sig, integer):
        self.value, self.unit, self.sig, self.integer = value, unit, sig, integer


def number_and_unit(text):
    text = clean(text)
    if text.count("{") != text.count("}"):
        return None
    text = re.sub(r"^([-+−]?)10\s*\^", r"\g<1>1\\times10^", text)  # bare power of ten
    match = NUMBER.match(text)
    if not match:
        return None
    exponent = match[3] or match[4] or match[5] or "0"
    try:
        exponent = int(exponent.replace("−", "-"))
        if abs(exponent) > 400:
            return None
        value = Decimal(match[2]).scaleb(exponent) * (-1 if match[1] in ("-", "−") else 1)
    except (InvalidOperation, ValueError):
        return None
    unit = parse_unit(match[6])
    if unit is None:
        return None
    digits = match[2]
    if "." in digits:
        sig = len(digits.replace(".", "").lstrip("0")) or 1
    else:
        sig = len(digits.strip("0")) or 1  # trailing zeros of an integer are not significant
    integer = "." not in digits and not (match[3] or match[4] or match[5])
    return Quantity(value, unit, sig, integer)


def round_sig(value, sig):
    if value == 0:
        return value
    try:
        return value.quantize(Decimal(1).scaleb(value.adjusted() - sig + 1), rounding=ROUND_HALF_UP)
    except InvalidOperation:
        return None


def numeric_match(g, p):
    """g, p: Quantity. Returns a method name, or False (both are quantities, and they disagree)."""
    if g.unit and p.unit and g.unit != p.unit:
        return False
    tag = "" if bool(g.unit) == bool(p.unit) else "_one_side_unit"
    if g.value == p.value:
        return "numeric_exact" + tag
    if g.integer and not g.unit and abs(g.value) < 1000:
        return False  # small bare integer keys are counts: exact value only
    if g.value == 0:
        return False
    rel = abs((p.value - g.value) / g.value)
    if rel <= Decimal(str(REL_TOL)):
        return "numeric_1pct" + tag
    if g.sig >= 2 and rel <= Decimal(str(SIGFIG_MAX_REL)) and round_sig(p.value, g.sig) is not None and round_sig(p.value, g.sig) == round_sig(g.value, g.sig):
        return "numeric_sigfig" + tag
    return False


# ---------- comparison ----------
def is_prose(text):
    body = re.sub(r"\\[A-Za-z]+", " ", clean(text))
    words = [w for w in re.findall(r"[A-Za-z]{3,}", body) if w.casefold() not in UNIT_WORDS]
    return len(words) >= 2


NEGATION = re.compile(r"(?i)\b(?:not|no|none|neither|nor|never|cannot|false|incorrect|wrong)\b")


def has_unit_suffix(text):
    """A unit after a closing brace or digit, e.g. '\\frac{1}{2} m'."""
    match = re.search(r"[\d}]\s*([A-Za-zμΩÅ°%][A-Za-zμΩÅ°%/·^\-\d\s()]*)$", clean(text))
    return bool(match) and bool(parse_unit(match[1]))


ARROW = re.compile(r"\\(?:long|x)?(?:right|left|leftright|Right|Left|Leftright)arrow|\\rightleftharpoons|\\to\b|"
                   r"\\lim\b|\\implies\b|\\iff\b|\\approx\b|\\simeq\b|\\sim\b|\\propto\b|-+>|<-+|[→⇌↔⟶⇒≈∝]")


def partial_number(parsed, text):
    """Math-Verify read only a leading number out of text that has more: '3 Fe(OH)_2 + ...' -> 3."""
    import sympy  # pylint: disable=import-outside-toplevel
    if not parsed or not isinstance(parsed[0], sympy.Number):
        return False
    rest = re.sub(r"\\[A-Za-z]+", " ", clean(text))
    return number_and_unit(text) is None and bool(re.search(r"[A-Za-z]", rest))


def mv_match(gold, pred):
    from math_verify import parse, verify  # pylint: disable=import-outside-toplevel
    if ARROW.search(gold) or ARROW.search(pred):
        return False  # reactions, limits, implications, approximations: Math-Verify compares a fragment
    try:
        g, p = parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")
        if partial_number(g, gold) or partial_number(p, pred):
            return False
        return bool(g) and bool(p) and verify(g, p)
    except Exception:  # pylint: disable=broad-except
        return False


def balanced(text):
    return all(text.count(a) == text.count(b) for a, b in ("{}", "()", "[]"))


OPTION_LETTER = re.compile(r"(?:(?:option|choice|answer)(?:\s*:\s*|\s+))?(?:\(\s*([A-J])\s*\)|\[\s*([A-J])\s*\]|([A-J]))\s*\.?",
                           re.I)


def option_letter(text):
    """'D', 'd', '(D)', '[d].', '\\text{(D)}', 'Option D', 'Answer: D' -> 'D'; None for anything that is not a bare option
    letter. Only plain text and \\text/\\textbf wrappers count: '\\mathbf{A}' or '\\mathrm{E}' is a symbol, not an option."""
    text = unicodedata.normalize("NFC", text).strip()
    if len(text) > 2 and text.startswith("$") and text.endswith("$"):   # a matched $...$ pair only
        text = text.strip("$").strip()
    wrapped = re.fullmatch(r"\\text(?:bf)?\s*\{([^{}]*)\}", text)        # only a wrapper around the whole answer
    if wrapped:
        text = wrapped[1].strip()
    match = OPTION_LETTER.fullmatch(text)
    return next(g for g in match.groups() if g).upper() if match else None


def part_match(gold, pred):
    gold_letter = option_letter(gold)
    if gold_letter:
        # a key that is a bare option letter: a bare letter answer is graded by letter only (option labels are case-
        # insensitive, (a) = (A)); any other answer form (e.g. 'x = E' for a free-response symbol key) takes the usual rules
        pred_letter = option_letter(pred)
        if pred_letter:
            return "letter" if pred_letter == gold_letter else None
    if compact(gold) == compact(pred):
        return "exact"
    if not (balanced(clean(gold)) and balanced(clean(pred))):
        return None  # malformed: exact only
    aligned = align_lhs(gold, pred)
    if aligned is None:
        return None
    gold, pred = aligned
    if compact(gold) == compact(pred):
        return "exact"
    if compact(gold).replace("\u2423", "").strip("()").casefold() == compact(pred).replace("\u2423", "").strip("()").casefold():
        return None  # differ only in case or outer parentheses (CO vs (Co)): Math-Verify would ignore it
    g, p = number_and_unit(gold), number_and_unit(pred)
    if g and p:
        return numeric_match(g, p) or None
    if (g and g.unit) or (p and p.unit) or has_unit_suffix(gold) or has_unit_suffix(pred):
        return None  # Math-Verify drops units
    if is_prose(gold) or is_prose(pred) or NEGATION.search(clean(pred)):
        return None
    if g and abs(g.value) < Decimal("1e-4"):
        return None  # Math-Verify rounds to 6 decimals
    if "=" in pred and "=" not in gold:
        return None  # Math-Verify would compare the equation's right side only
    return "math_verify" if mv_match(gold, pred) else None


def gold_kind(gold, parts):
    if PLACEHOLDER.fullmatch(clean(gold).strip(" .")):
        return "placeholder"
    if len(parts) > 1:
        return "multi_part"
    if number_and_unit(gold):
        return "numeric"
    if is_prose(gold) and len(re.findall(r"[A-Za-z]{3,}", gold)) >= 4 and not re.search(r"[=^_]", gold):
        return "text"
    return "expression_or_short"


def judge(task):
    out = dict(key=task["key"], shard=task["shard"], row=task["row"], method=None, pred=None)
    try:
        return judge_inner(task, out)
    except Exception as error:  # pylint: disable=broad-except
        out.update(kind="error", n_boxes=0, status="error", error=repr(error)[:200])
        return out


def judge_inner(task, out):
    gold = task["gold"]
    # a bare option letter such as '(b)' is one answer, not a labelled multi-part key
    gold_parts, gold_labels = ([gold], []) if option_letter(gold) else split_parts(gold)
    kind = gold_kind(gold, gold_parts)
    response = task["r1_response"]
    found, unclosed = boxed(response)
    boxes = [content for content, _ in found]
    out.update(kind=kind, n_boxes=len(boxes), pred=boxes[-1] if boxes else None)
    if kind == "placeholder":
        out["status"] = "placeholder_key"
    elif unclosed:
        out["status"] = "unclosed_box"
    elif not boxes:
        out["status"] = "no_box"
    elif not all(b.strip() for b in boxes):
        out["status"] = "empty_box"
    elif kind != "multi_part" and option_letter(gold) and len({compact(b) for b in boxes}) > 1:
        out["status"] = "mismatch"   # boxes naming different options (or an option and something else): no single answer
    elif kind != "multi_part":
        method = part_match(gold, boxes[-1])
        out.update(method=method, status="match" if method else "mismatch")
    else:
        k = len(gold_parts)
        candidates = []
        outside, previous_end = [], 0
        for content, start in found:
            window = response[max(previous_end, start - 200):start]
            labels_here = [m[1].lower() for m in LABEL.finditer(window)]
            outside.append(labels_here[-1] if labels_here else None)
            previous_end = start + len(content)
        if len(boxes) == k:
            candidates.append((boxes, [x for x in outside if x]))
        last_parts, last_labels = split_parts(boxes[-1])
        if len(last_parts) == k and outside[-1] is None:  # a labelled single box cannot hold all parts
            candidates.append((last_parts, last_labels))
        out["status"] = "mismatch" if candidates else "multi_part_count_differs"
        for preds, labels in candidates:
            if labels and labels != gold_labels:
                continue
            if any(part_match(preds[i], preds[j]) and compact(gold_parts[i]) != compact(gold_parts[j])
                   for i in range(k) for j in range(i + 1, k)):
                continue  # R1 repeats an answer where the key has two different ones
            methods = [part_match(g, p) for g, p in zip(gold_parts, preds)]
            if all(methods):
                out.update(method="multi:" + "+".join(sorted(set(methods))), status="match", pred=" ; ".join(preds))
                break
    return out


def init_worker():
    getcontext().prec = 60
    os.environ.update(JAX_PLATFORMS="cpu")
    os.nice(10)
    import math_verify  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import


# ---------- driver ----------
def load_keys(path):
    keys, questions = defaultdict(set), {}
    rows = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["prompt", "reward_model"]):
        for row in batch.to_pylist():
            rows += 1
            prompt = row["prompt"] or [{}]
            if not isinstance(prompt[0].get("content"), str):
                continue
            question = strip_suffix(prompt[0]["content"])
            ident = question_key(question)
            questions.setdefault(ident, question)
            gold = (row["reward_model"] or {}).get("ground_truth")
            keys[ident].add(gold.strip() if isinstance(gold, str) else "")
    return keys, questions, rows


def scan_raw(paths, keys, cache):
    tasks, joined, incomplete, raw_rows = [], set(), set(), 0
    columns = ["problem", "domain", "r1_response", "r1_reasoning_content"]
    for path in paths:
        index = -1  # physical row within this parquet file
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
            for row in batch.to_pylist():
                index += 1
                raw_rows += 1
                if not row["problem"]:
                    continue
                ident = question_key(row["problem"])
                if ident not in keys:
                    continue
                joined.add(ident)
                if not all(isinstance(row[c], str) and row[c].strip() for c in ("r1_response", "r1_reasoning_content")):
                    incomplete.add(ident)
                    continue
                if len(keys[ident]) != 1:
                    continue
                tasks.append(dict(key=ident, domain=row["domain"] or "", gold=next(iter(keys[ident])),
                                  r1_response=row["r1_response"], shard=str(path.relative_to(cache)), row=index))
    return tasks, joined, incomplete, raw_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cache", type=Path, help="HF cache dir holding both datasets")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="judge only the first N traces (sanity runs)")
    args = parser.parse_args()

    clean_paths = list(args.cache.glob(CLEAN_GLOB))
    raw_paths = sorted(args.cache.glob(RAW_GLOB))
    assert len(clean_paths) == 1, clean_paths
    assert len(raw_paths) == 10 and len({p.parent for p in raw_paths}) == 1, raw_paths
    keys, questions, clean_rows = load_keys(clean_paths[0])
    tasks, joined, incomplete, raw_rows = scan_raw(raw_paths, keys, args.cache)
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"clean rows {clean_rows}, distinct questions {len(keys)}, raw rows {raw_rows}, traces to judge {len(tasks)}",
          flush=True)

    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        results = list(pool.map(judge, tasks, chunksize=64))

    by_question = defaultdict(list)
    for task, result in zip(tasks, results, strict=True):
        result["domain"] = task["domain"]
        by_question[task["key"]].append(result)

    rank = {"match": 0, "mismatch": 1, "multi_part_count_differs": 2, "empty_box": 3, "unclosed_box": 3, "no_box": 4,
            "placeholder_key": 5, "error": 6}

    def method_rank(method):
        if not method:
            return 9
        return 2 * ("one_side_unit" in method) + ("sigfig" in method)
    best = {}
    for ident, items in by_question.items():
        items.sort(key=lambda r: (r["shard"], r["row"]))
        first_matches = items[0]["status"] == "match"
        top = min(items, key=lambda r: (rank[r["status"]], method_rank(r["method"])))
        top.update(traces_checked=len(items), traces_matching=sum(r["status"] == "match" for r in items),
                   first_trace_matches=first_matches,
                   format=question_format(questions[ident], next(iter(keys[ident]))),
                   in_focus=bool(FOCUS.search(top["domain"])) and "engineering" not in top["domain"].lower())
        best[ident] = top

    def tally(rows, field):
        return dict(Counter(r[field] if r[field] is not None else "none" for r in rows).most_common())

    def strict(row):
        return row["method"] and "one_side_unit" not in row["method"] and "sigfig" not in row["method"]

    rows = list(best.values())
    acc = [r for r in rows if r["status"] == "match"]
    focus_open = [r for r in acc if r["in_focus"] and r["format"] == "open"]
    summary = dict(
        sources=dict(keys=str(clean_paths[0].relative_to(args.cache)), traces=str(raw_paths[0].parent.relative_to(args.cache))),
        method_note=("rules only, no judge: exact; numeric (units must agree when both sides give one, else tagged "
                     "_one_side_unit; 1% or key sig figs within 5%; bare integer keys below 1000 exact); Math-Verify 0.9.0 "
                     "when neither side is prose, negated or has a unit"),
        limit=args.limit or None,
        clean_rows=clean_rows,
        distinct_questions=len(keys),
        distinct_questions_blank_key=sum(keys[k] == {""} for k in keys),
        distinct_questions_conflicting_keys=sum(len(v) > 1 for v in keys.values()),
        joined_to_raw=len(joined),
        joined_with_any_incomplete_trace=len(incomplete),
        questions_judged=len(rows),
        traces_judged=len(tasks),
        status=tally(rows, "status"),
        trace_status=dict(Counter(r["status"] for r in results).most_common()),
        key_kind_all=tally(rows, "kind"),
        accepted=len(acc),
        accepted_by_method=tally(acc, "method"),
        accepted_by_key_kind=tally(acc, "kind"),
        accepted_by_format=tally(acc, "format"),
        accepted_single_part=sum(r["kind"] != "multi_part" for r in acc),
        accepted_first_trace_failed=sum(not r["first_trace_matches"] for r in acc),
        accepted_natural_science=sum(r["in_focus"] for r in acc),
        accepted_natural_science_open=len(focus_open),
        accepted_natural_science_open_single_part=sum(r["kind"] != "multi_part" for r in focus_open),
        accepted_natural_science_open_strict=sum(bool(strict(r)) for r in focus_open),
        accepted_natural_science_open_by_method=tally(focus_open, "method"),
        accepted_by_domain=tally(acc, "domain"),
        notes=["'open' is a heuristic question screen (no choices, yes/no, figure or cross-problem reference found); "
               "it misses some figure references and flags some (a)/(b) subpart questions",
               "'natural science' is a domain-name regex (physics, chemistry, biology, ...; engineering and math out)",
               "'strict' leaves out one-side-unit and significant-figure matches",
               "when several raw traces share a question, a matching one is kept (best of n); "
               "accepted_first_trace_failed counts how often that mattered"],
        unverified=["key provenance in SCP-116K-cleaned (how ground_truth was extracted)",
                    "benchmark overlap (GPQA, MMLU-Pro, SuperGPQA, SciBench)", "near-duplicate questions",
                    "tokenized length", "whether R1's reasoning is sound when its final answer matches"],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "all-questions.jsonl").open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda r: r["key"]):
            handle.write(json.dumps(dict(row, question=questions[row["key"]], gold=next(iter(keys[row["key"]]))),
                                    ensure_ascii=False) + "\n")
    with (args.out / "accepted.jsonl").open("w", encoding="utf-8") as handle:
        for row in sorted(acc, key=lambda r: r["key"]):
            handle.write(json.dumps(dict(row, question=questions[row["key"]], gold=next(iter(keys[row["key"]]))),
                                    ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "accepted_by_domain"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
