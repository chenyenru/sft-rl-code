"""Source mix of the 26K and 60K E4B math SFT sets, and how many historical AIME problems (1983-2025) each contains.

Usage: HF_HUB_OFFLINE=1 python3 -I data_composition.py   (writes data_composition.json next to this file)

Inputs, all pinned by sha256 through eval/devset/build_devset.py (the hard-math dev set's decontamination inputs):
  26K = ~/e4b-sft-data/train-index.jsonl.gz (one row per training row of ~/e4b-sft-data/train.jsonl, with `source`)
  60K = data/openr1-math-sft-gemma-16384-seed0/selection.parquet (the rows of its sft/train.jsonl, with `source`)
  AIME 1983-2024 = di-zhang-fdu/AIME_1983_2024 (CSV), AIME 2025 = MathArena/aime_2025, from the local HF cache.
Every AIME problem is kept here (no figure or answer filter, unlike the dev set). A problem counts as in a set when
some training problem matches it under eval/devset/overlap.py flagged(): identical normalized text, >= 50% of its word
8-grams or 4-grams in the training problem, or >= 20% of its 4-grams plus an equal normalized answer. That is the
rule the 2026-11-29 benchmark audit validated (2,239/2,239 planted copies caught); it can miss a rewording that
shares little wording and states the answer differently. Weaker matches (4-gram coverage >= 0.25, or an equal answer
and coverage >= 0.10, the dev set's extra blocks) are counted separately as "possible", not as matches.
Hand review, 2026-12-05: every match that rests on the answer rule alone (cov8 and cov4 under 0.5) was read, and so
was every match with no training row of the same answer (Codex c20261205-165914). REJECTED lists the different
problems among them (shared "m/n, relatively prime, find m+n" wording with a coincident answer, or a look-alike with
other numbers); they are not counted. All other matches pair copied wording with an equal answer, or are the identical
text (1995-I-12, whose training answer is written "m + n = -3 + 8 = 5"). MANUAL_MATCH adds
rewordings the rule cannot see (from the dev set's audit, build_devset.MANUAL_DROP). The AIME CSV is incomplete for
some years (e.g. 14 of 30 problems in 2024).
"""
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "eval/devset"))
import build_devset as bd                      # noqa: E402  (pins, fetch(), local())
from overlap import Matcher, flagged           # noqa: E402


# AIME problem -> start of the training problem it was wrongly matched to (hand review, 2026-12-05)
REJECTED = {
    "2010-I-1": "Wendy randomly chooses a positive integer less than or equal to $2020$",
    "2019-II-1": "Many states use a sequence of three letters followed by a sequence of three digits",
    "2016-I-11": "In the diagram below, $ABCD$ is a rectangle with side lengths $AB=3$ and $BC=11$",
    "2014-I-9": "p1. Suppose the number $\\sqrt[3]{2+\\frac{10}{9}\\sqrt3}",
    "1998-I-4": "There is a unique positive real number $x$ such that the three numbers $\\log_8{2x}$",
    "2024-II-4": "Let $x,$ $y,$ and $z$ be positive real numbers satisfying the system of equations:",
    "2013-II-13": "Line $\\ell$ passes through $A$ and into the interior of the equilateral triangle $ABC$.",
    "1995-I-15": "A real number $a$ is chosen randomly and uniformly from the interval $[-20, 18]$.",
    "2006-I-9": "The sequence $a_1,a_2,\\dots,a_{13}$ is a geometric sequence",       # 13 terms, base 2015, other answer
    "2020-II-1": "For any interval $\\mathcal{A}$ in the real number line not containing zero",
}
# AIME problem -> start of a training problem that is the same problem reworded (counted as a match)
MANUAL_MATCH = {
    "1997-I-10": "In a game of 27 cards, each card has three characteristics",   # 26K/60K c3442fad3bde2c80, answer 117
}


def aime_problems():
  """(year, contest, number, problem, answer) for every AIME problem in the two pinned sources."""
  hist = list(csv.DictReader(bd.fetch(*bd.AIME_HIST[:2], *bd.AIME_HIST[2:]).read_text(encoding="utf-8").splitlines()))
  out = [(int(r["Year"]), r["Part"] or "I", int(r["Problem Number"]), r["Question"], r["Answer"]) for r in hist]
  assert {y for y, *_ in out} == set(range(1983, 2025)), sorted({y for y, *_ in out})
  for r in pq.read_table(bd.fetch(*bd.AIME_2025[:2], *bd.AIME_2025[2:])).to_pylist():
    i = r["problem_idx"]
    out.append((2025, "I" if i <= 15 else "II", (i - 1) % 15 + 1, r["problem"], r["answer"]))
  assert sum(y == 2025 for y, *_ in out) == 30
  return [p for p in out if str(p[3]).strip()]


def training_sets():
  rows26 = [json.loads(l) for l in gzip.open(bd.local("sft26k"), "rt")]
  rows60 = pq.read_table(bd.local("sft60k"), columns=["problem", "answer", "source"]).to_pylist()
  assert len(rows26) == 25909 and len(rows60) == 60000, (len(rows26), len(rows60))
  return {"26K": rows26, "60K": rows60}


def main():
  aime = aime_problems()
  sets = training_sets()
  matcher = Matcher([p[3] for p in aime], [p[4] for p in aime])
  ids = [f"{y}-{part}-{num}" for y, part, num, *_ in aime]
  best = {name: {} for name in sets}           # AIME index -> (strict, cov4, training problem excerpt)
  rejected, manual = set(), set()
  for name, rows in sets.items():
    for r in rows:
      for aid, start in MANUAL_MATCH.items():
        if r["problem"].startswith(start):
          i = ids.index(aid)
          assert str(r["answer"]).strip() == str(aime[i][4]).strip(), (aid, r["answer"])
          assert (name, aid) not in manual, (name, aid, "manual prefix matches more than one row")
          manual.add((name, aid))
          best[name][i] = dict(strict=True, manual=True, cov4=None, cov8=None, answer_match=True, _key=(True, 9.0),
                               train_source=r["source"], train_problem=r["problem"][:200])
      for i, exact, cov8, cov4, am in matcher.scan(r["problem"], r["answer"]):
        if r["problem"].startswith(REJECTED.get(ids[i], "\0")):
          assert not exact, ids[i]
          rejected.add((name, ids[i]))
          continue
        strict = flagged(exact, cov8, cov4, am)
        possible = cov4 >= bd.SOFT_COV4 or (am and cov4 >= bd.ANSWER_COV4)
        if not (strict or possible):
          continue
        old = best[name].get(i)
        if old is None or (strict, cov4) > old["_key"]:   # raw coverage, so equal rounded scores do not swap rows
          best[name][i] = dict(strict=strict, cov4=round(cov4, 3), cov8=round(cov8, 3), answer_match=am,
                               _key=(strict, cov4), train_source=r["source"], train_problem=r["problem"][:200])
  assert {a for _, a in rejected} == set(REJECTED), set(REJECTED) - {a for _, a in rejected}   # every entry still fires
  assert len(manual) == len(MANUAL_MATCH) * len(sets), manual
  for b in best.values():
    for m in b.values():
      m.pop("_key")
  years = {}
  for i, (y, part, num, prob, ans) in enumerate(aime):
    d = years.setdefault(y, Counter())
    d["problems"] += 1
    s = {n: best[n].get(i, {}).get("strict", False) for n in sets}
    for n in sets:
      d[f"in_{n}"] += s[n]
      d[f"possible_{n}"] += (i in best[n]) and not s[n]
    d["in_either"] += any(s.values())
  def window(lo, hi):
    keys = ["problems", "in_26K", "in_60K", "in_either", "possible_26K", "possible_60K"]
    return {k: sum(years[y][k] for y in range(lo, hi + 1)) for k in keys}
  # matches closest to the rule's edge, for reading by hand
  edge = sorted(((n, i, m) for n in sets for i, m in best[n].items()
                 if m["strict"] and not m.get("manual") and not m["cov8"] >= 0.5),
                key=lambda t: t[2]["cov4"])[:12]
  out = dict(
    note=__doc__.split("\n\n")[0],
    composition={n: dict(Counter(r["source"] for r in rows).most_common()) for n, rows in sets.items()},
    unique_problems={n: len({r["problem"] for r in rows}) for n, rows in sets.items()},
    aime_by_year={y: dict(years[y]) for y in sorted(years)},
    aime_1983_2025=window(1983, 2025), aime_1985_2025=window(1985, 2025),
    aime_by_contest_source={n: dict(Counter(m["train_source"] for m in best[n].values() if m["strict"])) for n in sets},
    rejected_by_hand=sorted(f"{n} {i}" for n, i in rejected),
    added_by_hand=sorted(f"{n} {i}" for n, i in manual),
    edge_matches=[dict(set=n, aime=ids[i], aime_problem=aime[i][3][:200],
                       aime_answer=str(aime[i][4]), **m) for n, i, m in edge],
  )
  (HERE / "data_composition.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
  print(json.dumps({k: out[k] for k in ("composition", "unique_problems", "aime_1983_2025", "aime_1985_2025",
                                         "aime_by_contest_source")}, indent=1))


if __name__ == "__main__":
  main()
