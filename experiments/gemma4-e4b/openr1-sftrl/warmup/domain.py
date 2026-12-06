"""Domain heuristics for the math-free warmup (DESIGN-WARMUP.md, "Keeping it free of math, code and science").

Stage 1 uses these to count what each source would keep. They are deliberately broad: a false positive only shrinks the
pool. Stage 2 adds an independent model classifier and the hand audit, so nothing here is the final word. Pure Python,
no dependencies. Whole texts are matched (every pattern runs in linear time; a character cut let padding hide content).

  excluded_tag(name)        source/subset name (substring rules) -> reason, or None
  excluded_category(cat)    a row's own category label (exact names, then the substring rules) -> reason, or None
  classify_prompt(text)     'code' | 'math' | 'science' | 'stem_content' | 'other'
  response_reason(text)     why a target can't be used (STEM problem solving, code, identity claim), or None
  box_ends_answer(answer)   True if the answer's last \\boxed{...} is followed only by whitespace, '.' and the closer of a
                            math delimiter opened right before it
"""
import re

# Substrings of a source/subset name (lowercased) that drop the whole subset. First match wins.
EXCLUDE_TAGS = (
    ("hard_coded", "identity"), ("math", "math"), ("gsm", "math"), ("numina", "math"), ("algebra", "math"),
    ("arithmetic", "math"), ("theorem", "math"), ("code", "code"), ("coding", "code"), ("coder", "code"),
    ("starcoder", "code"), ("oss-instruct", "code"), ("oss_instruct", "code"), ("program", "code"), ("sql", "code"),
    ("sciriff", "science"), ("scien", "science"), ("natural_reasoning", "science"), ("apigen", "tool"),
    ("function", "tool"), ("tool", "tool"), ("table_gpt", "tables"), ("data-analysis", "data_analysis"),
    ("data analysis", "data_analysis"), ("ifdata", "if_constraints"), ("ifeval", "if_constraints"),
    ("constrain", "if_constraints"), ("wildjailbreak", "safety"), ("wildguard", "safety"), ("coconot", "safety"),
    ("safety", "safety"), ("aya", "multilingual"), ("multilingual", "multilingual"), ("longalign", "long_context"),
    ("systemchats", "system_prompts"),
)
# Whole category labels (Smol-Magpie `category`, AM `info.category`, Nemotron `category`). "reasoning" in Magpie is
# logic puzzles, dropped with math.
EXCLUDE_CATEGORIES = {
    "math": "math", "mathematics": "math", "code": "code", "coding": "code", "science": "science", "stem": "science",
    "if": "if_constraints", "instruction following": "if_constraints", "instruction-following": "if_constraints",
    "reasoning": "reasoning_puzzles", "data-analysis": "data_analysis", "data analysis": "data_analysis",
    "safety": "safety", "tool": "tool", "tool_calling": "tool", "function_calling": "tool",
}

LATEX = re.compile(r"\$[^$\n]{0,200}[\\^_{}][^$\n]{0,200}\$|\\\(|\\\[|\\(frac|dfrac|sqrt|sum|int|cdot|times|leq|geq|"
                   r"neq|pi|theta|alpha|infty|lim|log|sin|cos|tan|binom|mathbb|vec|overline|angle|triangle)(?![a-zA-Z])")
# digit OP digit, with '-' and '/' left out (dates, ranges, phone numbers); variable equations. A $...$ span counts as
# LaTeX only if it holds a backslash, ^, _ or a brace, so prices ("$5 and $10") don't.
EQUATION = re.compile(r"\d\s*[+*×÷^=]\s*\(?-?\d|\b[a-z]\s*[+*/^]\s*\d|\b\d+\s*[a-z]\s*[+=]\s*\d|\b[xyzn]\s*=\s*-?\d|"
                      r"\b[xy]\^?\d?\s*[+\-]\s*\d*[xy]\b")
MATH_STRONG = re.compile(r"\b(solve (for|the equation)|integral|derivative|polynomial|probability|theorem|prove|"
                         r"lemma|quadratic|trigonometr\w*|logarithm\w*|factorial|exponents?|matrices|eigen\w*|"
                         r"calculus|geometry|algebra(ic)?|combinatori\w*|arithmetic|divisible|prime factor\w*|"
                         r"greatest common|least common|remainder when)\b", re.I)
MATH_WEAK = re.compile(r"\b(calculate|compute|evaluate|simplify|how many|how much|sum of|product of|average|median|"
                       r"percent(age)?|ratio|fraction|perimeter|area|volume|digits?|integer|equation|formula|"
                       r"total|per cent|interest rate|discount|multipl\w*|divid\w*|subtract\w*)\b|\d\s*%", re.I)
# ("add" and "times" left out: with two numbers they are recipes and schedules, "Add 2 cups of flour and 3 eggs",
# "3 times a week for 2 hours"; arithmetic with them is caught by SPELLED_OP)
# One number is enough with these (unit conversions, explicit operations).
MATH_ONE = re.compile(r"\b(subtract\w*|multiply|divide|plus|minus|squared|cubed|convert|conversion|celsius|"
                      r"fahrenheit|kelvin)\b", re.I)
CODE = re.compile(r"```|\bdef \w+\(|#include|\bpublic (static|class|void)\b|console\.log|System\.out|"
                  r"\bimport (numpy|pandas|torch|os|sys|re|json|math)\b|\bSELECT\b[\s\S]{0,200}?\bFROM\b|"
                  r"</?(div|span|html|body|script|table)\b|\bfunction\b(?:\s+\w{1,40})?\s*\(|\b(var|let|const) \w+\s*=|std::|"
                  r"\bprintf\(|\bprint\s*\(|\bfor\s+\w+\s+in\s+(range|enumerate|zip)\s*\(|\b\w{1,40}\(\)\s*[{;]|\bfor\s*\(\w+|\bwhile\s*\(")
CODE_LANG = re.compile(r"\b(python|javascript|typescript|java|golang|ruby|php|kotlin|scala|"
                       r"haskell|matlab|perl|sql|html|css|bash|powershell|regex|regular expression|leetcode|"
                       r"numpy|pandas|pytorch|tensorflow|django|flask|node\.js|json|xml|yaml|api)\b|"
                       r"(?<!\w)(c\+\+|c#)(?!\w)", re.I)   # ("\b" can't follow "+" or "#")
# every optional piece starts with a word character, so the whitespace runs between them can't be split two ways
# (the earlier "\s+(...)?\s*" form backtracked quadratically on long runs of spaces)
CODE_TASK = re.compile(r"\b(write|implement|create|code|build|generate|make)\s+(?:me\s+)?(?:(?:a|an|the)\s+)?"
                       r"(?:\w+\s+){0,2}(function|method|algorithm|regex|query|website|web ?page|app)\b", re.I)
# ("script", "class" and "program" left out: "a script for a school play", "a class announcement", "a wedding
# ceremony program"; code requests are caught by CODE_LANG or by two CODE_WORDS. "rust" left out of CODE_LANG for
# the same reason: "remove rust from my bike")
CODE_WORDS = re.compile(r"\b(code|coding|program(ming)?|function|algorithm|debug\w*|compil\w*|script|class|method|"
                        r"variable|array|loop|recursion|syntax|runtime|database|query|software|repository)\b", re.I)
SCIENCE = re.compile(r"\b(physics|chemistry|chemical|biolog\w*|molecul\w*|atom(ic|s)?|electrons?|protons?|neutrons?|"
                     r"ions?|compounds?|reactions?|enzymes?|proteins?|dna|rna|genes?|genetic\w*|cells?|organisms?|"
                     r"photosynthesis|velocity|acceleration|momentum|force|energy|joules?|newtons?|watts?|voltage|"
                     r"current|resistance|circuits?|magnetic|quantum|thermodynamic\w*|entropy|wavelength|frequency|pendulum|"
                     r"oscillat\w*|"
                     r"gravity|mass|density|pressure|temperature|molar|moles?|isotopes?|nucle(us|ar)|virus(es)?|"
                     r"bacteri\w*|evolution|ecosystem|astronom\w*|planets?|orbit\w*|geolog\w*|minerals?|"
                     r"medicine|medical|clinical|disease|anatomy|physiolog\w*|economics?|statistic\w*)\b", re.I)
UNITS = re.compile(r"\b\d+(\.\d+)?\s*(m|s|kg|g|mg|mol|j|kj|n|w|kw|v|a|ma|k|hz|khz|mhz|nm|cm|mm|km|l|ml|m/s|"
                   r"m/s\^?2|°c|°f|pa|kpa|atm|ev|cal|kcal)\b", re.I)
SOLVE_ASK = re.compile(r"\b(calculate|determine|find the|what is the value|how (fast|far|long|much|many)|"
                       r"which of the following|options?:|answer choices)\b|\(\s*[a-d]\s*\)\s|\b[A-D][\.\)]\s+\S",
                       re.I)
NAMES = (r"(t[uü]lu|smollm|allen institute|ai2|hugging ?face|openai|chatgpt|gpt-?[34]\w*|claude|anthropic|llama|"
         r"meta ai|qwen|qwq|deepseek|alibaba|gemini|gemma|google deepmind|nvidia|nemotron)")
# A claim about who the assistant is or who made it, not any mention of a company or model.
IDENTITY = re.compile(r"\b(i am|i'm|my name is|as an? (ai|language model|assistant|chatbot))\b[^.\n]{0,60}\b" + NAMES +
                      r"\b|(^|[.!?\n])[ \t]*as\s+" + NAMES + r"\b|\b(created|developed|trained|built|made) by\b[^.\n]{0,30}\b"
                      + NAMES + r"\b", re.I)
BOX = re.compile(r"\\boxed\s*\{")
YEAR = re.compile(r"\b(1[5-9]|20)\d\d\b")
# (a number may end a sentence: "eat 5." counts; "5.5" and "1.2.3" are one token each)
NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?!\w|[.,]\d)")
# arithmetic written with '-' or '/' ("7 - 4", "27 / 3") after an ask; EQUATION leaves those operators out
ARITH_ASK = re.compile(r"\b(what is|what's|whats|calculate|calculating|compute|computing|evaluate|work out)\s+(?:\(\s*)?-?\d+(?:\.\d+)?\s*[-−–+*/x×÷]\s*"
                       r"-?\d", re.I)
# a request that is nothing but an arithmetic expression ("17 - 8?", "(3 + 4) * 2 =")
# (fullmatch on the stripped text; every whitespace run sits between two non-space tokens, so matching is linear)
_OPERAND = r"\(?-?\d+(?:[.,]\d+)?\)?"
ARITH_BARE = re.compile(_OPERAND + r"(?:\s*[-−–+*/x×÷^]\s*" + _OPERAND + r")+(?:\s*=)?(?:\s*\?)?")
# an operation and its result in prose ("18 / 3 gives 6", "12 - 5 is 7"), '-' and '/' included
# ("is" only after + * × ÷ x: "the 9-5 is 4 days a week", "4/5 is our anniversary")
RESULT = re.compile(r"\d\s*[-−–+*/×÷x]\s*\d+(?:\.\d+)?\s+(gives|equals|makes|leaves|yields|comes to)\s+\(?-?\d|"
                    r"\d\s*[+*×÷x]\s*\d+(?:\.\d+)?\s+is\s+\(?-?\d", re.I)
# chemistry asks without a second science word ("Find the pH of pure water")
SCIENCE_STRONG = re.compile(r"\bpH\b(?!-)|(?i:\b(molarity|molality|stoichiometr\w*|titrat\w*|half-life|ohm'?s law)\b)")
# motion problems written without science vocabulary ("falls for 3 seconds. How far does it fall?")
# (no "speed", "height" or "travel": trip times and speed limits are general questions)
MOTION = re.compile(r"\b(dropp?ed|falls?|falling|thrown|launch(ed|es)?|projectile|accelerat\w*|decelerat\w*)\b", re.I)
# any digit-operator-digit, '-' and '/' included: inside the final box, where a conclusion holds no arithmetic
ARITH_ANY = re.compile(r"\d\s*[-−–+*/×÷^=x]\s*\(?-?\d")
NUMBER_WORD = (r"(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
               r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
               r"thousand|million|billion|half|twice|double|triple)")
NUMBER_ANY = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?!\w|[.,]\d)|\b" + NUMBER_WORD + r"\b", re.I)
_NUM = r"(?:\d+(?:[.,]\d+)?|" + NUMBER_WORD + r")"
# "times" only between two numbers ("six times seven"), not as a frequency ("three times a week")
SPELLED_OP = re.compile(r"\b(plus|minus|subtract\w*|multipl\w*|divid\w*|equals?|sum of|difference (between|of)|"
                        r"product of|quotient|squared|cubed)\b|\b" + _NUM + r"\s+times\s+" + _NUM + r"\b|"
                        r"\badd(?:ing)?\s+" + _NUM + r"\s+(?:and|to|plus)\s+" + _NUM + r"\b", re.I)


def excluded_tag(name):
  n = (name or "").lower()
  for sub, reason in EXCLUDE_TAGS:
    if sub in n:
      return reason
  return None


def excluded_category(cat):
  c = (cat or "").strip().lower() if isinstance(cat, str) else ""
  if not c:
    return None
  return EXCLUDE_CATEGORIES.get(c) or excluded_tag(c)


def _cut(text):
  """Whitespace runs squashed. No length cut: padding of any kind could push content past it."""
  return re.sub(r"\n{3,}", "\n\n", re.sub(r"[^\S\n]{2,}", " ", text or ""))   # any Unicode space run


def classify_prompt(text):
  """Order: code, math, science, stem_content, other. Broad on purpose (false positives only shrink the pool)."""
  t = _cut(text)
  if (CODE.search(t) or CODE_LANG.search(t) or CODE_TASK.search(t)
      or len({m.group(0).lower() for m in CODE_WORDS.finditer(t)}) >= 2):
    return "code"
  numbers = len(NUMBER.findall(YEAR.sub(" ", t)))   # years don't make a request numeric
  if (LATEX.search(t) or EQUATION.search(t) or ARITH_ASK.search(t) or RESULT.search(t) or ARITH_BARE.fullmatch(t.strip()) or MATH_STRONG.search(t)
      or (MATH_WEAK.search(t) and numbers >= 2) or (MATH_ONE.search(t) and numbers >= 1) or _spelled_arithmetic(t)):
    return "math"
  sci = {m.group(0).lower() for m in SCIENCE.finditer(t)}
  if sci and (UNITS.search(t) or (SOLVE_ASK.search(t) and (numbers >= 1 or len(sci) >= 2))):
    return "science"
  if SCIENCE_STRONG.search(t) and SOLVE_ASK.search(t):
    return "science"
  if MOTION.search(t) and SOLVE_ASK.search(t) and numbers >= 1:
    return "science"
  if len(sci) >= 2:
    return "stem_content"
  return "other"


def _box_span(text):
  """(start, end) of the last \\boxed{...} in text, braces matched; None if there is none or it is unclosed."""
  starts = list(BOX.finditer(text))
  if not starts:
    return None
  m = starts[-1]
  depth, k = 0, m.end() - 1
  while k < len(text):
    depth += {"{": 1, "}": -1}.get(text[k], 0)
    k += 1
    if depth == 0:
      return m.start(), k
  return None


_OPENERS = (("$$", "$$"), ("\\(", "\\)"), ("\\[", "\\]"), ("$", "$"))   # longest first
DATE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")   # an ISO date in a box is a conclusion, not arithmetic


def box_ends_answer(answer):
  """The last box ends the answer: after it only whitespace and a final '.', or, if a math delimiter opens right before
  the box ("$\\boxed{x}$", "\\(\\boxed{x}\\)"), exactly its closer and then that. "\\boxed{x}$$", "\\(\\boxed{x}" and
  "$$\\boxed{x}$. $" don't count."""
  answer = answer or ""
  span = _box_span(answer)
  if span is None:
    return False
  before, tail = answer[:span[0]].rstrip(), answer[span[1]:].strip()
  tail = tail[:-1].rstrip() if tail.endswith(".") else tail
  # an opener counts only as a whole delimiter: not escaped ("\\$"), and "$$" not part of a longer run of "$"
  opener = next((o for o, _ in _OPENERS if before.endswith(o)), "")
  rest = before[:len(before) - len(opener)]
  if opener and (rest.endswith("\\") or (opener[0] == "$" and rest.endswith("$"))):
    return False
  return tail == dict(_OPENERS).get(opener, "")


def _spelled_arithmetic(text):
  """A sentence with an arithmetic operation word and two numbers, digits or words ("Subtracting nine from twelve
  gives three")."""
  for s in re.split(r"(?<=[.!?\n])\s+", text):
    if SPELLED_OP.search(s) and len(NUMBER_ANY.findall(YEAR.sub(" ", s))) >= 2:
      return True
  return False


def _calculation(text):
  """One worked equation (an '=' in or just after a match), two arithmetic expressions, or arithmetic in words."""
  hits = list(EQUATION.finditer(text))
  return (any("=" in text[m.start():m.end() + 12] for m in hits) or len(hits) >= 2 or RESULT.search(text) is not None
          or _spelled_arithmetic(text))


def response_reason(text):
  """Why a target can't go into the warmup, or None. The last box's wrapper is exempt from the LaTeX rule (it is the
  format); its contents are checked like the rest."""
  t = _cut(text)
  if "```" in t:
    return "code_block"
  if CODE.search(t):
    return "code"
  span = _box_span(t)
  if span is None:
    rest, inside = t, ""
  else:   # math delimiters right around the box ($\boxed{x}$, \(\boxed{x}\)) belong to the wrapper
    before = re.sub(r"(\$|\\\(|\\\[)\s*\Z", "", t[:span[0]])
    after = re.sub(r"\A\s*(\$|\\\)|\\\])", "", t[span[1]:])
    rest, inside = before + after, BOX.sub("", t[span[0]:span[1]], count=1)[:-1]
  if LATEX.search(rest) or LATEX.search(inside):
    return "latex"
  if (_calculation(rest) or _calculation(inside) or ARITH_ASK.search(rest)
      or ARITH_ANY.search(DATE.sub("", inside))):
    return "calculation"
  if IDENTITY.search(t):
    return "identity"
  return None
