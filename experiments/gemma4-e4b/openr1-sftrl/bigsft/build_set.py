"""Stage-2 build of the bigger packed SFT set (DESIGN-BIG-PACKED-SFT.md): the 60K set plus new, decontaminated,
near-deduplicated problems with one usable DeepSeek-R1 trace each, in the shared format, shuffled once.

Runs on a us-east5 TPU VM (run_build.sh). Steps:
  1. Collect usable traces per problem (texts kept, up to MAX_TRACES per problem), with survey_sources.py's rules:
       openr1      OpenR1-Math-220k problems outside the 60K set (labels + format rules);
       synthetic1  SYNTHETIC-1 human sources through data/prompts/math/selection_synthetic1.py, with its lenient
                   grading made gold-first (the shared lenient_grade.match calls verify(pred, gold));
       omr         OpenMathReasoning cot, DeepSeek-R1 rows with an extracted answer, format rules, gold-first grading.
  2. Near-duplicate matching (Index below; overlap.py's tokens, n-grams, answer normaliser and flag rule), in this order:
       references  tests (4 benchmarks), dev (2 hard-math panels), the 60K set, the RL split, the held-out problems;
       candidates  in source order openr1, synthetic1, omr; a candidate matched to an earlier accepted one is a dup.
     Coverage is computed both ways (shared grams / the reference's grams, and / the candidate's grams), so a short
     restatement inside a longer problem is caught as well as a long one containing a short one.
  3. Audit control: reformatted copies of every test and dev problem are planted among the candidates (never
     written to the set). Every plant must be flagged, or the build fails.
  4. Fit: render with the shared template and Gemma tokenizer; keep traces with response <= 16,384 and total <= 17,408
     tokens and exactly one <bos>/<eos> (build_balanced_sft.fit_candidates' checks). One trace per problem, chosen
     by a seeded rank among those that fit.
  5. Mix: every fitting new competition-level problem, then non-competition new problems (seeded sample) up to
     --target total rows while the whole set stays >= --min-competition competition-level.
  6. Write train.jsonl (60K rows + new rows, shuffled with --seed), selection.parquet, flags.jsonl, audit samples and
     summary.json.

    python3 build_set.py --refs refs-build.json.gz --base-jsonl 60K/train.jsonl --base-selection 60K/selection.parquet \
        --tokenizer tokenizer.json --prompts-dir prompts --out OUT [--target 250000] [--shards N]
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import pickle
import random
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import survey_sources as sv  # noqa: E402  (key, fetch, drop, load_s1, grade, OPENR1, OMR, SYN1_SOURCES, competition)
overlap = sv.overlap

MAX_TRACES = 3            # usable traces kept per problem and source (texts)


def save_cache(path, obj):
  """Write a resume cache file atomically (tmp + rename), so a preempted write never leaves a partial file."""
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".tmp")
  with gzip.open(tmp, "wb", compresslevel=3) as f:
    pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
  os.replace(tmp, path)


def load_cache(path):
  """A cached step's result, or None (missing or unreadable, e.g. cut off during an upload: deleted, redone)."""
  if not path.exists():
    return None
  try:
    with gzip.open(path, "rb") as f:
      return pickle.load(f)
  except Exception:  # pylint: disable=broad-except
    print(f"cache {path.name} unreadable; redoing it", file=sys.stderr, flush=True)
    path.unlink(missing_ok=True)
    return None
MAX_RESPONSE, MAX_TOTAL = 16384, 17408
COMMON = 2000             # a 4-gram in more indexed problems than this does not propose candidates
TOP = 64                  # proposed matches checked exactly per query (ranked by the share of the item's grams hit)


# ---- near-duplicate index ------------------------------------------------------------------------------------
SYMBOLS = {"√": " \\sqrt ", "π": " \\pi ", "÷": " \\div ", "≤": " \\leq ", "≥": " \\geq ",
           "≠": " \\neq ", "∞": " \\infty ", "°": " ^\\circ ", "−": "-", "∠": " \\angle ", "△": " \\triangle ",
           "∈": " \\in ", "∪": " \\cup ", "∩": " \\cap "}
OPS = {"+": " plus ", "-": " minus ", "=": " eq ", "<": " lt ", ">": " gt ", "/": " over ", "*": " star ", "^": " pow "}


LATEX_ALIASES = [(re.compile(r"\\[dt](binom|frac)(?![a-z])"), r"\\\1"),          # \dbinom, \tfrac -> \binom, \frac
                 (re.compile(r"\\(choose)(?![a-z])"), r" \\binom "),
                 (re.compile(r"\\(le|leqslant)(?![a-z])"), r"\\leq"), (re.compile(r"\\(ge|geqslant)(?![a-z])"), r"\\geq"),
                 (re.compile(r"\\(ne)(?![a-z])"), r"\\neq")]


def canon(text):
  """Unicode math symbols spelled as their LaTeX commands, and LaTeX aliases unified, so "√2" and "\\sqrt2", or
  "\\dbinom" and "\\binom", tokenize alike."""
  t = (text or "").lower()   # overlap.tokens lowercases too; doing it first lets the aliases below match \\TIMES etc.
  for a, b in SYMBOLS.items():
    t = t.replace(a, b)
  for pat, sub in LATEX_ALIASES:
    t = pat.sub(sub, t)
  return t


MULT = re.compile(r"\\(?:times|cdot)(?![a-z])|[×·⋅]")   # not \\cdots


def tokens_loose(text):
  """overlap.tokens on canon(text), multiplication signs dropped like overlap drops \\cdot: operators and punctuation
  carry no weight (high recall, for tests/dev/held-out)."""
  return overlap.tokens(MULT.sub(" ", canon(text)))


def tokens_ops(text):
  """As tokens_loose, but operators become words, so x+12.5 and x-12.5 differ (strict rule)."""
  t = MULT.sub(" times ", canon(text))
  for a, b in OPS.items():
    t = t.replace(a, b)
  return overlap.tokens(t)


def norm_answer(a):
  """overlap.norm_answer, '' when the gold is malformed enough to break it."""
  try:
    return overlap.norm_answer(a)
  except Exception:  # pylint: disable=broad-except
    return ""


class Index:
  """Problems indexed by word 4/8-grams. match() proposes items sharing rare grams, then checks each exactly.
  conservative=True (tests, dev, held-out): overlap.flagged() on coverage taken in both directions, so a short
  problem inside a longer one counts. conservative=False (RL split, 60K set, within-pool dedup): coverage over the
  longer of the two problems and the audit's 0.3 answer threshold, which keeps same-template, different problems."""

  def __init__(self, conservative=True):
    self.conservative = conservative
    self.tokens = tokens_loose if conservative else tokens_ops
    self.top = None if conservative else TOP   # tests/dev/held-out postings are small: check every proposal
    self.items = []                       # (label, norm, grams4, grams8, answers)
    self.post = collections.defaultdict(list)
    self.norms = collections.defaultdict(list)
    self.short = []                       # items under 8 tokens: matched as contiguous substrings (as overlap.Matcher)

  def add(self, label, problem, answers):
    toks = self.tokens(problem)
    norm = " ".join(toks)
    g4, g8 = overlap.grams(toks, 4), overlap.grams(toks, 8)
    i = len(self.items)
    self.items.append((label, norm, g4, g8, {norm_answer(a) for a in answers} - {""}))
    for g in g4:
      self.post[g].append(i)
    if norm:                            # an empty token stream is never an exact match
      self.norms[norm].append(i)
    if 0 < len(toks) < 8:
      self.short.append(i)
    return i

  def match(self, problem, answers):
    """(flags, best_unflagged_cov4): flags = [(label, reason, cov4, cov8)] for every flagged item, best first."""
    toks = self.tokens(problem)
    norm = " ".join(toks)
    flags = [(self.items[i][0], "exact", 1.0, 1.0) for i in self.norms.get(norm, ())] if norm else []
    g4, g8 = overlap.grams(toks, 4), overlap.grams(toks, 8)
    hits = collections.Counter()
    for g in sorted(g4):            # sorted: deterministic under any PYTHONHASHSEED
      p = self.post.get(g)
      if p and len(p) <= COMMON:
        hits.update(p)
    padded = f" {norm} "
    for i in self.short:            # short items have one gram at most: substring test, as overlap.Matcher
      if f" {self.items[i][1]} " in padded:
        hits[i] += len(self.items[i][2])
    if self.conservative and 0 < len(toks) < 8:   # a short query inside a longer item (e.g. "sqrt 242" in it)
      for i, item in enumerate(self.items):
        if padded in f" {item[1]} ":
          flags.append((item[0], "contained", 1.0, 1.0))
    norm_answers = {norm_answer(a) for a in answers} - {""}
    ranked = sorted(hits, key=lambda i: (-hits[i] / max(1, len(self.items[i][2])), -hits[i], i))[:self.top]
    best_cov = 0.0
    seen = {f[0] for f in flags}
    for i in ranked:
      label, inorm, ig4, ig8, ians = self.items[i]
      if label in seen and inorm == norm:
        continue
      if self.conservative and inorm and f" {inorm} " in padded and len(inorm.split()) < 8:
        cov4 = cov8 = 1.0       # a short item contained in the query
      else:
        s4, s8 = len(g4 & ig4), len(g8 & ig8)
        pick = max if self.conservative else min
        cov4 = pick(s4 / len(ig4), s4 / len(g4)) if ig4 and g4 else 0.0
        cov8 = pick(s8 / len(ig8), s8 / len(g8)) if ig8 and g8 else 0.0
      amatch = bool(ians & norm_answers)
      # Conservative: overlap.flagged plus the dev-set design's soft block (same answer, 4-gram coverage >= 0.10),
      # which catches audited restatements such as math500-e2038de0091f in the 60K set (16.7%, same answer).
      flag = ((overlap.flagged(False, cov8, cov4, amatch) or (amatch and cov4 >= 0.10)) if self.conservative
              else cov8 >= 0.5 or cov4 >= 0.5 or (cov4 >= 0.3 and amatch))
      if flag:
        flags.append((label, "cov8" if cov8 >= 0.5 else "cov4" if cov4 >= 0.5 else "cov4+answer" if cov4 >= 0.2 else "soft:cov4>=0.1+answer", cov4, cov8))
      else:
        best_cov = max(best_cov, cov4)
    flags.sort(key=lambda f: -f[2])
    return flags, best_cov


def plants(rows, seed):
  """Reformatted copies of benchmark problems (case, spacing, LaTeX spelling, framing) for the planted control."""
  rng = random.Random(seed)
  out = []
  for r in rows:
    p = r["problem"]
    v = rng.randrange(6)
    if v == 0:
      q = "Problem: " + p.upper() + "\nGive your final answer."
    elif v == 1:
      q = "  ".join(p.split()).replace("\\frac", "\\dfrac")
    elif v == 2:
      q = p.replace("$", "\\(", 1) + " Please explain your reasoning."
    elif v == 3:
      q = "Solve the following.\n\n" + p.replace(",", " ,")
    elif v == 4:
      q = p.replace("\\sqrt", "√").replace("\\pi", "π").replace("\\times", "×").replace("\\leq", "≤")
    else:
      q = (p.replace("\\dbinom", "\\binom").replace("\\dfrac", "\\frac").replace("\\cdot", "×")
           .replace("\\le ", "\\leqslant "))
    out.append(dict(id=r["id"], problem=q, answer=r["answer"]))
  return out


def control(ref, rl, refs, seed):
  """Planted copies must be flagged against their own source item: every test and dev problem (by id), 1,000 RL
  problems and all held-out problems (by kind). Returns (n, missed ids)."""
  rows = [dict(r, want=f"tests:{r['id']}") for r in refs["tests"]] + [dict(r, want=f"dev:{r['id']}") for r in refs["dev"]]
  rng = random.Random(seed)
  rows += [dict(r, id=f"rl{i}", want="rl") for i, r in enumerate(rng.sample(refs["rl_rows"], min(1000, len(refs["rl_rows"]))))]
  rows += [dict(r, id=f"heldout{i}", want="heldout") for i, r in enumerate(refs["heldout_rows"])]
  missed = [r["id"] for p, r in zip(plants(rows, seed), rows)
            if r["want"] not in {f[0] for f in (rl if r["want"] == "rl" else ref).match(p["problem"], [p["answer"]])[0]}]
  return len(rows), missed


def dedup_control(cands, seed, n=1000):
  """The within-pool dedup uses the same Index class: index n candidates, then each one's reformatted copy must be
  flagged against itself. cands: [(label, problem, answer)]. Returns (n, missed labels)."""
  rng = random.Random(seed)
  pick = rng.sample(cands, min(n, len(cands)))
  idx = Index(conservative=False)   # the same rule as the within-pool dedup
  for label, problem, answer in pick:
    idx.add(label, problem, [answer])
  planted = plants([dict(id=l, problem=p, answer=a) for l, p, a in pick], seed + 1)
  missed = [l for (l, _, a), q in zip(pick, planted) if l not in {f[0] for f in idx.match(q["problem"], [a])[0]}]
  return len(pick), missed


# ---- collection ----------------------------------------------------------------------------------------------
def pool(recs, k, rec, answer, target, st):
  """Add one usable trace under problem key k. Only traces of the record's own prompt text, graded against its own
  gold (exact after strip), are pooled; any other gold under the key is kept in answers for decontamination."""
  r = recs.setdefault(k, dict(rec, answer=str(answer or ""), answers=[str(answer or "")], traces=[]))
  a = str(answer or "")
  if a not in r["answers"]:
    r["answers"].append(a)
  if a.strip() != r["answer"].strip() or rec["problem"] != r["problem"]:
    st["gold_or_text_conflict_trace"] += 1
    return
  if len(r["traces"]) < MAX_TRACES and target not in r["traces"]:
    r["traces"].append(target)


def omr_shard_texts(job):
  """One OMR cot shard -> (name, stats, {key: record with up to MAX_TRACES usable trace texts})."""
  import pyarrow.parquet as pq
  name, work, prompts_dir, cache_path = job
  s1 = sv.load_s1(prompts_dir)
  st = collections.Counter()
  recs = {}
  cols = ["problem", "expected_answer", "problem_type", "problem_source", "generation_model", "generated_solution"]
  path = sv.fetch(sv.OMR[0], sv.OMR[1], name, Path(work))
  table = pq.read_table(path, columns=cols)
  sv.drop(path)
  for row in (r for b in table.to_batches(max_chunksize=2048) for r in b.to_pylist()):
    st["rows"] += 1
    if "r1" not in (row["generation_model"] or "").lower() or row["problem_type"] != "has_answer_extracted":
      continue
    k = sv.key(row["problem"])
    have = recs.get(k)
    if have is not None:
      a0 = str(row["expected_answer"] or "")
      if a0 not in have["answers"]:
        have["answers"].append(a0)
      # (every row is graded: n, which picks the gold, counts graded usable traces only)
    sol, _ = s1.normalize_think(row["generated_solution"] or "")
    reason, target = s1.format_ok(sol)
    if reason != "ok":
      st[f"fmt:{reason}"] += 1
      continue
    boxed = s1.fmt.boxed_contents(sol.split("</think>")[-1])
    try:
      good = bool(boxed) and sv.grade(s1, boxed[-1], row["expected_answer"], row["problem"])
    except Exception:  # pylint: disable=broad-except
      good = False
      st["grader_error"] += 1
    if not good:
      st["wrong_answer"] += 1
      continue
    # Keep traces grouped by normalized gold; the cross-shard merge picks the gold.
    r = recs.setdefault(k, dict(src="omr", sub=row["problem_source"] or "", problem=row["problem"], answers=[],
                                by_gold={}))
    a = str(row["expected_answer"] or "")
    if a not in r["answers"]:
      r["answers"].append(a)
    g = r["by_gold"].setdefault((row["problem"], a.strip()), dict(problem=row["problem"], answer=a, traces=[], n=0))
    g["n"] += 1
    if len(g["traces"]) < MAX_TRACES and target not in g["traces"]:
      g["traces"].append(target)
  save_cache(Path(cache_path), (st, recs))
  return name, st, recs


SYN1_WRAPPER = """
import sys
sys.path[:0] = [{prompts!r}, {prompts!r} + "/math", {here!r}]
import survey_sources as sv
s1 = sv.load_s1({prompts!r})   # attaches s1.lenient_grade, which sv.grade uses
# Gold-first lenient grading: correct() calls the module-level match(pred, gold, problem).
s1.match = lambda pred, gold, problem="": sv.grade(s1, pred, gold, problem)
sys.argv = {argv!r}
s1.main()
"""


class Collector:
  def __init__(self, prompts_dir, work, base_keys):
    self.s1 = sv.load_s1(prompts_dir)
    self.prompts_dir = prompts_dir
    self.work = work
    self.cache = work / "cache"   # finished steps; run_build.sh syncs it with the bucket so a preempted build resumes
    self.base_keys = base_keys
    self.recs = {src: {} for src in sv.ORDER}
    self.stats = {src: collections.Counter() for src in sv.ORDER}

  def openr1(self, shards):
    import pyarrow.parquet as pq
    repo, rev, names = sv.OPENR1
    st = self.stats["openr1"]
    cpath = self.cache / "openr1.pkl.gz"
    got = load_cache(cpath)
    if got is not None:
      self.recs["openr1"], self.stats["openr1"] = got
      return
    cols = ["problem", "answer", "question_type", "source", "generations", "is_reasoning_complete",
            "correctness_math_verify"]
    for name in names[:shards] if shards else names:
      path = sv.fetch(repo, rev, name, self.work)
      for row in pq.read_table(path, columns=cols).to_pylist():
        if row["question_type"] != "math-word-problem":
          continue
        k = sv.key(row["problem"])
        if k in self.base_keys:
          st["in_60k"] += 1
          continue
        gens = row["generations"] or []
        comp = row["is_reasoning_complete"] or []
        mv = row["correctness_math_verify"] or []
        for i, g in enumerate(gens):
          if not (i < len(comp) and comp[i] and i < len(mv) and mv[i]):
            continue
          reason, target = self.s1.format_ok(g)
          if reason != "ok":
            continue
          pool(self.recs["openr1"], k, dict(src="openr1", sub=row["source"] or "", problem=row["problem"]),
               row["answer"], target, st)
      sv.drop(path)
    st["problems"] = len(self.recs["openr1"])
    save_cache(cpath, (self.recs["openr1"], st))

  def synthetic1_start(self, shards):
    out = self.work / "synthetic1.parquet"
    out.unlink(missing_ok=True)
    import pyarrow.parquet as pq
    wd = self.cache / "synthetic1_work"   # the selector skips shards whose three files exist (stats.json last)
    wd.mkdir(parents=True, exist_ok=True)
    for stp in wd.glob("shard-*.stats.json"):   # a restored shard must be whole, or it is redone
      base = stp.name[:-len(".stats.json")]
      try:
        json.loads(stp.read_text())
        for suffix in (".parquet", ".problems.parquet"):
          pq.read_metadata(wd / (base + suffix))
      except Exception:  # pylint: disable=broad-except
        print(f"synthetic1 {base} incomplete; redoing it", file=sys.stderr, flush=True)
        for suffix in (".stats.json", ".parquet", ".problems.parquet"):
          (wd / (base + suffix)).unlink(missing_ok=True)
    argv = ["selection_synthetic1.py", str(out), "--work-dir", str(wd),
            "--sources", *sv.SYN1_SOURCES, "--traces-per-problem", str(MAX_TRACES)]
    if shards:
      argv += ["--shards", *map(str, range(shards))]
    code = SYN1_WRAPPER.format(prompts=str(self.prompts_dir), here=str(HERE), argv=argv)
    return subprocess.Popen([sys.executable, "-I", "-u", "-c", code], cwd=str(self.work),
                            stdout=open(self.work / "synthetic1.log", "w"), stderr=subprocess.STDOUT)

  def synthetic1(self, proc):
    import pyarrow.parquet as pq
    if proc.wait() != 0:
      raise RuntimeError(f"SYNTHETIC-1 selector exited {proc.returncode}; see {self.work / 'synthetic1.log'}")
    for row in pq.read_table(self.work / "synthetic1.parquet",
                             columns=["problem", "answer", "source", "target"]).to_pylist():
      pool(self.recs["synthetic1"], sv.key(row["problem"]),
           dict(src="synthetic1", sub=row["source"] or "", problem=row["problem"]), row["answer"], row["target"],
           self.stats["synthetic1"])
    self.stats["synthetic1"]["problems"] = len(self.recs["synthetic1"])

  def omr(self, shards, procs):
    import concurrent.futures as cf
    import multiprocessing as mp
    names = sv.OMR[2][:shards] if shards else sv.OMR[2]
    results = {}
    cdir = self.cache / "omr"
    for n in names:
      got = load_cache(cdir / (n.replace("/", "__") + ".pkl.gz"))
      if got is not None:
        results[n] = got
    print(f"omr: {len(results)}/{len(names)} shards from the resume cache", file=sys.stderr, flush=True)
    todo = [n for n in names if n not in results]
    with cf.ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as ex:   # no max_tasks_per_child
      futs = [ex.submit(omr_shard_texts, (n, str(self.work), self.prompts_dir,
                                          str(cdir / (n.replace("/", "__") + ".pkl.gz")))) for n in todo]
      for fut in cf.as_completed(futs):
        try:
          name, st, recs = fut.result()
        except BaseException:
          for f in futs:
            f.cancel()
          raise
        results[name] = (st, recs)
        print(f"omr {name} ({len(results)}/{len(names)})", file=sys.stderr, flush=True)
    out = self.recs["omr"]
    for name in names:   # shard order: deterministic first-seen metadata
      st, recs = results[name]
      self.stats["omr"].update(st)
      for k, r in recs.items():
        have = out.setdefault(k, dict(src=r["src"], sub=r["sub"], problem=r["problem"], answers=[], by_gold={}))
        have["answers"] += [a for a in r["answers"] if a not in have["answers"]]
        for ng, g in r["by_gold"].items():
          hg = have["by_gold"].setdefault(ng, dict(problem=g["problem"], answer=g["answer"], traces=[], n=0))
          hg["n"] += g["n"]
          hg["traces"] += [t for t in g["traces"] if t not in hg["traces"]]
          del hg["traces"][MAX_TRACES:]
    for k, have in out.items():   # the (prompt, gold) with the most usable traces, first seen on ties
      golds = list(have.pop("by_gold").values())
      best = max(golds, key=lambda g: g["n"])
      have["problem"], have["answer"], have["traces"] = best["problem"], best["answer"], best["traces"]
      self.stats["omr"]["gold_conflict_trace"] += sum(len(g["traces"]) for g in golds if g is not best)
    self.stats["omr"]["problems"] = len(out)


# ---- build ---------------------------------------------------------------------------------------------------
def rank(seed, *parts):
  return hashlib.sha256(":".join(map(str, (seed,) + parts)).encode()).hexdigest()


def fit_round(tok, fmt, items, batch=2048):
  """items: [(idx, problem, target)] -> {idx: (response_tokens, total_tokens)} for targets passing
  build_balanced_sft.fit_candidates' checks. Batched (the Rust tokenizer encodes a batch on all cores)."""
  out = {}
  enc = lambda texts: tok.encode_batch(texts, add_special_tokens=False)
  for o in range(0, len(items), batch):
    part = items[o:o + batch]
    prompts = [fmt.render(p) for _, p, _ in part]
    p_ids = enc(prompts)
    r_ids = enc([t + fmt.EOS for _, _, t in part])
    f_ids = enc([pr + t + fmt.EOS for pr, (_, _, t) in zip(prompts, part)])
    for (i, _, _), p, r, f in zip(part, p_ids, r_ids, f_ids):
      p, r, f = p.ids, r.ids, f.ids
      if (len(r) <= MAX_RESPONSE and len(f) <= MAX_TOTAL and f == p + r and f[0] == fmt.BOS_ID
          and f[-1] == fmt.EOS_ID and f.count(fmt.BOS_ID) == 1 and f.count(fmt.EOS_ID) == 1):
        out[i] = (len(r), len(f))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--refs", required=True)
  ap.add_argument("--base-jsonl", required=True, help="the 60K set's train.jsonl (sha256 checked)")
  ap.add_argument("--base-sha256", default="6aaf53524caec734576e1584d66b927e686fe1d05ee618422354857b21842e25")
  ap.add_argument("--base-selection", required=True, help="the 60K set's selection.parquet (problem, answer, source)")
  ap.add_argument("--tokenizer", required=True)
  ap.add_argument("--prompts-dir", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--target", type=int, default=250_000)
  ap.add_argument("--min-competition", type=float, default=0.5)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--shards", type=int, default=0, help="only the first N shards per source (testing)")
  ap.add_argument("--procs", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 4)))
  args = ap.parse_args()
  out = Path(args.out).resolve()
  work = out / "work"
  work.mkdir(parents=True, exist_ok=True)
  ckey = work / "cache" / "KEY.json"   # run_build.sh keys the bucket copy by code + prompts; this guards --shards
  want_key = dict(shards=args.shards, max_traces=MAX_TRACES)
  if ckey.exists() and json.loads(ckey.read_text()) != want_key:
    import shutil
    shutil.rmtree(work / "cache")
  (work / "cache").mkdir(parents=True, exist_ok=True)
  ckey.write_text(json.dumps(want_key))
  args.prompts_dir = str(Path(args.prompts_dir).resolve())
  t0 = time.time()
  log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", file=sys.stderr, flush=True)

  import pyarrow as pa
  import pyarrow.parquet as pq
  from tokenizers import Tokenizer
  s1 = sv.load_s1(args.prompts_dir)
  fmt = s1.fmt
  tok = Tokenizer.from_file(args.tokenizer)
  with gzip.open(args.refs, "rt") as f:
    refs = json.load(f)
  want = dict(tests=2239, dev=555, rl_rows=25909, heldout_rows=500)   # the pinned reference sets (build_refs.py)
  have = {k: len(refs.get(k) or []) for k in want}
  if have != want:   # the planted control is drawn from refs, so it cannot catch a truncated file
    raise SystemExit(f"refs file is incomplete: {have} != {want}")
  refs_sha = hashlib.sha256(open(args.refs, "rb").read()).hexdigest()

  h = hashlib.sha256()
  with open(args.base_jsonl, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
      h.update(chunk)
  if h.hexdigest() != args.base_sha256:
    raise SystemExit(f"60K train.jsonl sha256 {h.hexdigest()} != {args.base_sha256}")
  base = pq.read_table(args.base_selection, columns=["problem", "answer", "source"]).to_pylist()
  base_lines = open(args.base_jsonl, encoding="utf-8").read().splitlines()
  if len(base_lines) != len(base):
    raise SystemExit(f"60K jsonl has {len(base_lines)} rows, selection {len(base)}")
  for i, line in enumerate(base_lines):   # the selection must describe the jsonl row by row
    if json.loads(line)["messages"][1]["content"] != base[i]["problem"]:
      raise SystemExit(f"60K selection row {i} does not match the jsonl prompt")
  base_keys = {sv.key(r["problem"]) for r in base}
  import math
  if not (math.isfinite(args.min_competition) and 0 <= args.min_competition <= 1):
    raise SystemExit(f"--min-competition must be in [0, 1], got {args.min_competition}")
  if args.target < len(base):
    raise SystemExit(f"--target {args.target} is below the 60K base ({len(base)})")

  # References. The leak index (tests, dev, RL, held-out) also screens the 60K base; s60k only dedups new problems.
  leak = Index(conservative=True)       # tests, dev, held-out
  for name in ("tests", "dev"):
    for r in refs[name]:
      leak.add(f"{name}:{r['id']}", r["problem"], [r["answer"]])
  for r in refs["heldout_rows"]:
    leak.add("heldout", r["problem"], [r["answer"]])
  rl = Index(conservative=False)
  for r in refs["rl_rows"]:
    rl.add("rl", r["problem"], [r["answer"]])
  n_plants, missed = control(leak, rl, refs, args.seed)
  log(f"planted control: {n_plants - len(missed)}/{n_plants} caught")
  if missed:   # fail before any collection or output
    (out / "summary.json").write_text(json.dumps(dict(planted_control=dict(total=n_plants, missed=missed)), indent=1))
    raise SystemExit(f"planted control failed: missed {len(missed)}: {missed[:10]}")
  base_drop = {}
  for i, r in enumerate(base):
    flags = leak.match(r["problem"], [r["answer"]])[0] or rl.match(r["problem"], [r["answer"]])[0]
    if flags:
      base_drop[i] = flags[0]
  log(f"60K base rows dropped as test/dev/RL/held-out matches: {len(base_drop)}")
  s60k = Index(conservative=False)
  for r in base:
    s60k.add("s60k", r["problem"], [r["answer"]])

  # 1. collect
  col = Collector(args.prompts_dir, work, base_keys)
  proc = col.synthetic1_start(args.shards)
  try:
    col.openr1(args.shards)
    log(f"openr1 collected: {len(col.recs['openr1'])}")
    col.omr(args.shards, args.procs)
    log(f"omr collected: {len(col.recs['omr'])}")
    col.synthetic1(proc)
    log(f"synthetic1 collected: {len(col.recs['synthetic1'])}")
  except BaseException:
    if proc.poll() is None:
      proc.kill()
    raise
  counts = {src: collections.Counter() for src in sv.ORDER}

  # 2. fit (tokenize) before matching, so a variant with no fitting trace cannot block a later one.
  cand = [(src, k) for src in sv.ORDER for k, r in col.recs[src].items() if r["traces"]]
  ranked = [sorted(col.recs[src][k]["traces"], key=lambda t, k=k: rank(args.seed, k, t)) for src, k in cand]
  got = {}
  for j in range(MAX_TRACES):
    items = [(i, col.recs[cand[i][0]][cand[i][1]]["problem"], ranked[i][j]) for i in range(len(cand))
             if i not in got and j < len(ranked[i])]
    if not items:
      break
    for i, (rt, tt) in fit_round(tok, fmt, items).items():
      got[i] = (ranked[i][j], rt, tt)
    log(f"fit round {j}: {len(items)} tried, {len(got)} fitted so far")
  for i, (src, k) in enumerate(cand):
    if i not in got:
      counts[src]["no_trace_fits"] += 1

  # 3. match: leaks first, then the 60K set, then problems already accepted from this pool.
  n_dc, missed_dc = dedup_control([(f"{src}:{k}", col.recs[src][k]["problem"], col.recs[src][k]["answer"])
                                   for i, (src, k) in enumerate(cand) if i in got], args.seed)
  log(f"dedup control: {n_dc - len(missed_dc)}/{n_dc} caught")
  if len(missed_dc) > 0.01 * n_dc:   # a miss here keeps a duplicate, not a leak: tolerate up to 1%
    raise SystemExit(f"dedup control failed: missed {len(missed_dc)}/{n_dc}: {missed_dc[:10]}")
  accepted = Index(conservative=False)
  near, fitted = [], []
  with open(out / "flags.jsonl", "w") as flog:
    for i, (src, k) in enumerate(cand):
      if i not in got:
        continue
      r = col.recs[src][k]
      kind, fl = None, None
      for name, idx in (("leak", leak), ("rl", rl), ("s60k", s60k), ("dup", accepted)):
        flags, best = idx.match(r["problem"], r["answers"])
        if flags:
          fl = flags[0]
          kind = fl[0].split(":", 1)[0] if name == "leak" else name
          break
        if name == "leak" and best >= 0.15:
          near.append((best, src, r["problem"][:300]))
      if kind:
        counts[src][kind] += 1
        flog.write(json.dumps(dict(src=src, sub=r["sub"], key=k, kind=kind, match=fl[0], reason=fl[1],
                                   cov4=round(fl[2], 3), cov8=round(fl[3], 3), problem=r["problem"][:400]),
                              ensure_ascii=False) + "\n")
        continue
      accepted.add(f"{src}:{k}", r["problem"], r["answers"])
      t, rt, tt = got[i]
      fitted.append(dict(src=src, sub=r["sub"], key=k, problem=r["problem"], answer=r["answer"], target=t,
                         response_tokens=rt, total_tokens=tt, competition=sv.competition(src, r["sub"])))
      counts[src]["fit"] += 1
  log(f"matching done: {len(fitted)} new problems kept")

  # 4. mix
  kept_base = [i for i in range(len(base)) if i not in base_drop]
  base_comp = sum(sv.competition("openr1", base[i]["source"]) for i in kept_base)
  comp = sorted((x for x in fitted if x["competition"]), key=lambda x: rank(args.seed, "mix", x["key"]))
  noncomp = sorted((x for x in fitted if not x["competition"]), key=lambda x: rank(args.seed, "mix", x["key"]))
  comp = comp[:max(0, args.target - len(kept_base))]
  n_comp = base_comp + len(comp)
  room = args.target - len(kept_base) - len(comp)
  # largest n with (n_comp) / (len(kept_base) + len(comp) + n) >= min_competition
  cap = int(n_comp / args.min_competition) - len(kept_base) - len(comp) if args.min_competition >= 1e-6 else room
  chosen = comp + noncomp[:max(0, min(room, cap))]
  total = len(kept_base) + len(chosen)
  if total == 0:
    raise SystemExit("no rows to write")
  comp_share = (base_comp + sum(x["competition"] for x in chosen)) / total
  if comp_share + 1e-9 < args.min_competition:
    raise SystemExit(f"competition share {comp_share:.4f} < {args.min_competition} (base alone is "
                     f"{base_comp / len(kept_base):.4f}); not enough competition-level problems")
  for x in chosen:
    counts[x["src"]]["selected"] += 1
  log(f"mix: {len(kept_base)} base + {len(chosen)} new = {total}, competition {comp_share:.4f}")

  # 5. write (shuffled once)
  rows = [("base", i) for i in kept_base] + [("new", i) for i in range(len(chosen))]
  random.Random(args.seed).shuffle(rows)
  sel = []
  with open(out / "train.jsonl", "w", encoding="utf-8") as f:
    for kind, i in rows:
      if kind == "base":
        f.write(base_lines[i] + "\n")
        sel.append(dict(origin="s60k", src="openr1", sub=base[i]["source"],
                        problem_sha16=hashlib.sha256(base[i]["problem"].encode()).hexdigest()[:16],
                        competition=sv.competition("openr1", base[i]["source"]), response_tokens=None))
      else:
        x = chosen[i]
        f.write(json.dumps({"messages": fmt.messages(x["problem"], x["target"])}, ensure_ascii=False) + "\n")
        sel.append(dict(origin="new", src=x["src"], sub=x["sub"],
                        problem_sha16=hashlib.sha256(x["problem"].encode()).hexdigest()[:16],
                        competition=x["competition"], response_tokens=x["response_tokens"]))
  del base_lines
  pq.write_table(pa.Table.from_pylist(sel), out / "selection.parquet")
  h = hashlib.sha256()
  with open(out / "train.jsonl", "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
      h.update(chunk)
  near.sort(reverse=True)
  rng = random.Random(args.seed)
  flagged = [json.loads(l) for l in open(out / "flags.jsonl")]
  kinds = sorted({x["kind"] for x in flagged})
  sample = {kd: rng.sample([x for x in flagged if x["kind"] == kd], min(15, sum(x["kind"] == kd for x in flagged)))
            for kd in kinds}
  (out / "audit-samples.json").write_text(json.dumps(dict(
      near_misses=[dict(cov4=round(c, 3), src=sr, problem=pr) for c, sr, pr in near[:40]],
      base_dropped=[dict(row=i, match=f[0], reason=f[1], cov4=round(f[2], 3), problem=base[i]["problem"][:300])
                    for i, f in sorted(base_drop.items())],
      flagged_samples={kd: [dict(match=x["match"], reason=x["reason"], cov4=x["cov4"], problem=x["problem"][:300])
                            for x in v] for kd, v in sample.items()}), indent=1, ensure_ascii=False))
  rt = sorted(x["response_tokens"] for x in chosen)
  summary = dict(
      refs_sha256=refs_sha, seed=args.seed, target=args.target, min_competition=args.min_competition, shards=args.shards or "all",
      base_rows=len(base), base_dropped=len(base_drop), base_kept=len(kept_base), base_competition=base_comp,
      new_rows=len(chosen), total_rows=total, competition_share=round(comp_share, 4),
      train_jsonl_sha256=h.hexdigest(),
      planted_control=dict(total=n_plants, missed=missed), dedup_control=dict(total=n_dc, missed=missed_dc),
      counts={sr: dict(c) for sr, c in counts.items()},
      collect_stats={sr: dict(c) for sr, c in col.stats.items()},
      new_by_sub=dict(collections.Counter(f"{x['src']}/{x['sub']}" for x in chosen).most_common()),
      new_response_tokens=dict(median=rt[len(rt) // 2] if rt else None, p90=rt[int(len(rt) * 0.9)] if rt else None),
      revisions=dict(openr1=sv.OPENR1[1], omr=sv.OMR[1]), seconds=round(time.time() - t0),
      notes=("near-duplicate rules: tests/dev/held-out use overlap.flagged on 4/8-gram coverage taken both ways; RL, 60K "
             "and within-pool dedup use coverage over the longer problem (>=0.5, or >=0.3 with an equal answer); among the TOP items (ranked "
             f"by the share of the item's grams hit) sharing 4-grams used by at most {COMMON} indexed problems, plus "
             "short items matched as substrings; grading gold-first for SYNTHETIC-1 and OMR; traces pooled only "
             "under a consistent gold; 60K base rows matching tests/dev/RL/held-out dropped"))
  (out / "summary.json").write_text(json.dumps(summary, indent=1))
  print("BUILD " + json.dumps(dict(total=total, new=len(chosen), base_dropped=len(base_drop), comp=round(comp_share, 3),
                                   plants=f"{n_plants - len(missed)}/{n_plants}", dedup_plants=f"{n_dc - len(missed_dc)}/{n_dc}",
                                   sha=h.hexdigest()[:12], kept={sr: counts[sr]["selected"] for sr in sv.ORDER},
                                   dropped={sr: {kd: v for kd, v in counts[sr].items() if kd not in ("fit", "selected")}
                                            for sr in sv.ORDER}), separators=(",", ":")))


if __name__ == "__main__":
  main()
