"""Near-duplicate matching of math problems: word 4/8-gram coverage after a loose normalization, plus answer equality.

Used by build_devset.py to keep training and test problems out of the hard-math dev set. The rule and normalizers come
from the 2026-11-29 benchmark contamination audit (three Codex review rounds; a control of 2,239 reformatted benchmark
copies was caught 2,239/2,239). A query problem is flagged against a reference problem when
  the normalized texts are identical, or
  >= 50% of the query's word 8-grams occur in the reference (copy), or
  >= 50% of its word 4-grams occur in it (heavy shared wording), or
  >= 20% of its 4-grams occur in it and the normalized answers are equal (likely the same problem reworded).
The dev set is conservative: false positives only shrink the pool, so the thresholds sit below the audit's (0.3 for
the answer rule) after its manual review found real rewordings down to about 0.25.
"""
from collections import Counter, defaultdict
import re
import unicodedata

CMDS = r"\\(left|right|displaystyle|text|mathrm|textbf|mathbf|operatorname|dfrac|tfrac|frac|cdot|,|;|!|quad|qquad)"
FRAC = re.compile(r"\\[dt]?frac(?![a-z])")


def tokens(text):
  t = unicodedata.normalize("NFKC", text or "").lower()
  t = re.sub(r"\\([dt]?frac)\s*(\d)\s*(\d)", r"\\\1{\2}{\3}", t)
  t = re.sub(CMDS + r"(?![a-z])", " ", t)
  t = re.sub(r"[^0-9a-z]+", " ", t)
  return t.split()


def grams(toks, n):
  if len(toks) < n:
    return {" ".join(toks)} if toks else set()
  return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def fracs(a):
  """\\frac / \\dfrac / \\tfrac -> (num)/(den); an argument is a brace group (nested), a command (\\pi) or one character."""
  out, k = [], 0
  while True:
    m = FRAC.search(a, k)
    if not m:
      return "".join(out) + a[k:]
    out.append(a[k:m.start()])
    k, args = m.end(), []
    for _ in range(2):
      while k < len(a) and a[k].isspace():
        k += 1
      if k < len(a) and a[k] == "{":
        depth, start = 0, k
        while k < len(a):
          depth += {"{": 1, "}": -1}.get(a[k], 0)
          k += 1
          if depth == 0:
            break
        args.append(fracs(a[start + 1:k - 1]))
      elif k < len(a) and a[k] == "\\":
        c = re.match(r"\\[a-z]+|\\.", a[k:])
        args.append(c.group(0))
        k += len(c.group(0))
      elif k < len(a):
        args.append(a[k])
        k += 1
    out.append("(" + ")/(".join(args) + ")")


def norm_answer(a):
  a = unicodedata.normalize("NFKC", str(a if a is not None else "")).lower()
  a = fracs(a)
  a = re.sub(r"\\[!,;]", "", a)
  a = re.sub(r"\\(left|right|displaystyle|text|mathrm)(?![a-z])", "", a)
  a = re.sub(r"[\s$\\{}]", "", a)
  a = re.sub(r"\.0+$", "", a)
  return a


def flagged(exact, cov8, cov4, answer_match):
  return exact or cov8 >= 0.5 or cov4 >= 0.5 or (cov4 >= 0.2 and answer_match)


class Matcher:
  """Index the query problems once, then scan reference problems one at a time."""

  def __init__(self, problems, answers):
    self.toks = [tokens(p) for p in problems]
    self.norm = [" ".join(t) for t in self.toks]
    self.answers = [norm_answer(a) for a in answers]
    self.grams = {n: [grams(t, n) for t in self.toks] for n in (4, 8)}
    self.index = {n: defaultdict(list) for n in (4, 8)}
    for n in (4, 8):
      for i, g in enumerate(self.grams[n]):
        for x in g:
          self.index[n][x].append(i)
    self.short = [i for i, t in enumerate(self.toks) if 0 < len(t) < 8]   # one gram: matched as a contiguous substring

  def scan(self, problem, answer):
    """(query i, exact, cov8, cov4, answer_match) for every query that shares a 4-gram with this reference."""
    toks = tokens(problem)
    norm = " ".join(toks)
    a = norm_answer(answer)
    hits = {n: Counter() for n in (4, 8)}
    for n in (4, 8):
      for x in grams(toks, n):
        for i in self.index[n].get(x, ()):
          hits[n][i] += 1
    padded = f" {norm} "
    for i in self.short:
      if f" {self.norm[i]} " in padded:
        if len(self.toks[i]) < 4:
          hits[4][i] = len(self.grams[4][i])
        hits[8][i] = len(self.grams[8][i])
    out = []
    for i, h4 in hits[4].items():
      cov4 = h4 / len(self.grams[4][i])
      cov8 = hits[8].get(i, 0) / len(self.grams[8][i])
      out.append((i, norm == self.norm[i], cov8, cov4, bool(a) and a == self.answers[i]))
    return out
