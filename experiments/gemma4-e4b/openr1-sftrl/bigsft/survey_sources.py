"""Stage-1 source survey for the bigger packed SFT (DESIGN-BIG-PACKED-SFT.md): how many NEW, decontaminated problems
with a usable DeepSeek-R1 trace each candidate source adds beyond the 60K set.

Runs on a us-east5 TPU VM (it downloads tens of GB from Hugging Face, which the controller must not). Sources, at
pinned revisions:
  openr1      open-r1/OpenR1-Math-220k all/{default,extended} (the 60K set's source). Usable trace: math word problem,
              complete, Math-Verify correct, and the shared format rules (selection_synthetic1.format_ok).
  synthetic1  PrimeIntellect/SYNTHETIC-1 human-written NuminaMath sources, through the existing selector
              (data/prompts/math/selection_synthetic1.py: multi-part/letter filters, lenient grading, format rules).
  omr         nvidia/OpenMathReasoning cot split. Usable trace: DeepSeek-R1 generation, problem_type
              has_answer_extracted, the shared format rules, and its last boxed answer leniently equal to
              expected_answer (graded until 4 usable traces per problem per shard are found).
For every problem with a usable trace it records whether it is
  test / dev  flagged by eval/devset/overlap.py (the contamination-audit rule) against the 4 test benchmarks / the
              2 hard-math dev panels;
  s60k / rl / heldout  exact normalized-text match (key()) to the 60K set, the RL split, the held-out problems;
  dup         already counted under an earlier source (order openr1, synthetic1, omr);
  new         none of the above.
Rewordings of 60K/RL problems are NOT caught here (exact match only); stage 2 runs the full matcher against them.

Writes OUT_DIR/survey.json (full counts), OUT_DIR/problems-<source>.parquet (one row per usable problem, for
stage 2) and prints one compact summary line.

    python3 survey_sources.py --refs refs.json.gz --prompts-dir data/prompts --out OUT_DIR [--sources ...] [--shards N]
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "eval" / "devset"):
  if (p / "overlap.py").exists():
    sys.path.insert(0, str(p))
    break
import overlap  # noqa: E402

OPENR1 = ("open-r1/OpenR1-Math-220k", "e4e141ec9dea9f8326f4d347be56105859b2bd68",
          [f"all/{s}-{i:05d}-of-00010.parquet" for s in ("default", "extended") for i in range(10)])
OMR = ("nvidia/OpenMathReasoning", "d3d08664755704f422af97d43a7ff0ded4bd95df",
       [f"data/cot-{i:05d}-of-00144.parquet" for i in range(144)])
SYN1_SOURCES = ["cn_k12", "olympiads", "aops_forum", "amc_aime", "math"]
COMPETITION = {"openr1": {"olympiads", "cn_contest", "aops_forum", "amc_aime", "olympiads_ref", "inequalities",
                          "number_theory"},
               "synthetic1": {"olympiads", "aops_forum", "amc_aime"}}
ORDER = ["openr1", "synthetic1", "omr"]
TOKEN_CAP = 16384
MAX_GRADED_OK = 4   # OMR: stop grading a problem's traces after this many usable ones (per shard)


def key(problem):
  """Exact-match key: NFKC, lowercase, whitespace collapsed. Operators and symbols are kept (overlap.tokens drops
  them, which merges e.g. x+1=2 with x-1=2); rewordings are left to stage 2's matcher."""
  t = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", problem or "").lower()).strip()
  return hashlib.sha1(t.encode()).hexdigest()[:16]


def competition(src, sub):
  if src == "omr":   # AoPS forum sources are contest/olympiad problems; others (e.g. college math) are not
    return sub.startswith("aops_") and "college" not in sub
  return sub in COMPETITION[src]


class Checker:
  """First-sight contamination and reservation flags per problem key."""

  def __init__(self, refs):
    self.sets = {n: set(refs[n]) for n in ("s60k", "rl", "heldout")}
    self.match = {n: overlap.Matcher([r["problem"] for r in refs[n]], [r["answer"] for r in refs[n]])
                  for n in ("tests", "dev")}
    self.cache = {}

  def flags(self, k, problem, answers):
    """Flagged if any of the answers seen for this problem trips the matcher (the answer rule depends on it)."""
    if k not in self.cache:
      f = {n: k in s for n, s in self.sets.items()}
      for n, m in self.match.items():
        f["test" if n == "tests" else "dev"] = any(overlap.flagged(*h[1:]) for a in answers or [""]
                                                   for h in m.scan(problem, a))
      self.cache[k] = f
    return self.cache[k]


def fetch(repo, rev, name, work):
  from huggingface_hub import hf_hub_download
  for attempt in range(5):
    try:
      return Path(hf_hub_download(repo, name, repo_type="dataset", revision=rev, cache_dir=str(work / "hf")))
    except Exception as e:  # pylint: disable=broad-except
      if attempt == 4:
        raise
      print(f"retry {name}: {str(e)[:200]}", file=sys.stderr, flush=True)
      time.sleep(30 * (attempt + 1))


def drop(path):
  """Delete a downloaded shard and its cache blob so disk stays near one shard."""
  real = path.resolve()
  for p in (path, real):
    try:
      os.remove(p)
    except OSError:
      pass


def load_s1(prompts_dir):
  for p in (str(Path(prompts_dir)), str(Path(prompts_dir) / "math")):
    if p not in sys.path:
      sys.path.insert(0, p)
  import selection_synthetic1 as s1  # format rules + lenient grading shared with the selectors
  import lenient_grade
  s1.lenient_grade = lenient_grade
  return s1


def grade(s1, pred, gold, problem):
  """Gold-first lenient equivalence. lenient_grade.match() calls math_verify.verify(pred, gold), the reverse of
  Math-Verify's (gold, target) order; _equiv(a, b) verifies parse(a) against parse(b), so pass gold first. Letter
  (multiple-choice) golds keep match()'s letter logic."""
  gold = str(gold or "")
  lg = s1.lenient_grade
  gl = lg._letters(gold)  # pylint: disable=protected-access
  if gl:   # match()'s letter logic, with the option-value fallback made gold-first too
    pl = lg._letters(str(pred)) or lg._leading_letter(str(pred))  # pylint: disable=protected-access
    if pl:
      return pl == gl
    opts = lg._options(problem or "")  # pylint: disable=protected-access
    return len(gl) == 1 and gl in opts and bool(lg._equiv(opts[gl], str(pred)))  # pylint: disable=protected-access
  return bool(lg._equiv(gold, str(pred)))  # pylint: disable=protected-access


def omr_shard(job):
  """One OpenMathReasoning cot shard -> (name, stats, per-problem usable records). Grading stops at 2 usable traces
  per problem within the shard."""
  import pyarrow.parquet as pq
  name, work, prompts_dir = job
  s1 = load_s1(prompts_dir)
  st = collections.Counter()
  recs = {}
  cols = ["problem", "expected_answer", "problem_type", "problem_source", "generation_model", "generated_solution"]
  path = fetch(OMR[0], OMR[1], name, Path(work))
  table = pq.read_table(path, columns=cols)
  drop(path)
  for row in (r for b in table.to_batches(max_chunksize=2048) for r in b.to_pylist()):
    st["rows"] += 1
    st[f"model:{row['generation_model']}"] += 1
    st[f"type:{row['problem_type']}"] += 1
    if "r1" not in (row["generation_model"] or "").lower() or row["problem_type"] != "has_answer_extracted":
      continue
    st["r1_answer_rows"] += 1
    k = key(row["problem"])
    if recs.get(k, {}).get("n_ok", 0) >= MAX_GRADED_OK:
      st["skipped_after_cap"] += 1
      continue
    sol, _ = s1.normalize_think(row["generated_solution"] or "")   # as the SYNTHETIC-1 selector does
    reason, _ = s1.format_ok(sol)
    st[f"fmt:{reason}"] += 1
    if reason != "ok":
      continue
    boxed = s1.fmt.boxed_contents(sol.split("</think>")[-1])
    try:
      good = bool(boxed) and grade(s1, boxed[-1], row["expected_answer"], row["problem"])
    except Exception:  # pylint: disable=broad-except
      good = False
      st["grader_error"] += 1
    st["graded"] += 1
    if not good:
      st["wrong_answer"] += 1
      continue
    r = recs.setdefault(k, dict(sub=row["problem_source"] or "", problem=row["problem"], answers=[], n_ok=0, chars=[]))
    a = str(row["expected_answer"] or "")
    if a not in r["answers"]:
      r["answers"].append(a)
    r["n_ok"] += 1
    r["chars"].append(len(sol))
  return name, st, list(recs.values())


class Survey:
  def __init__(self, refs, prompts_dir, work):
    self.s1 = load_s1(prompts_dir)
    self.prompts_dir = prompts_dir
    self.check = Checker(refs)
    self.work = work
    self.problems = {src: {} for src in ORDER}   # src -> key -> record
    self.stats = {src: collections.Counter() for src in ORDER}

  def add(self, src, sub, problem, answer, n_ok, ok_chars):
    k = key(problem)
    rec = self.problems[src].get(k)
    if rec is None:
      rec = self.problems[src][k] = dict(key=k, sub=sub or "", answers=[], n_ok=0, chars=[], problem=problem)
    a = str(answer or "")
    if a not in rec["answers"] and len(rec["answers"]) < 20:
      rec["answers"].append(a)
    rec["n_ok"] += n_ok
    rec["chars"] = sorted(rec["chars"] + ok_chars)[:4]   # shortest usable traces first

  # ---- sources ----------------------------------------------------------------------------------------------
  def openr1(self, shards):
    import pyarrow.parquet as pq
    repo, rev, names = OPENR1
    st = self.stats["openr1"]
    cols = ["problem", "answer", "question_type", "source", "generations", "is_reasoning_complete",
            "correctness_math_verify"]
    for name in names[:shards] if shards else names:
      path = fetch(repo, rev, name, self.work)
      for row in pq.read_table(path, columns=cols).to_pylist():
        st["rows"] += 1
        if row["question_type"] != "math-word-problem":
          st["not_word_problem"] += 1
          continue
        gens = row["generations"] or []
        comp = row["is_reasoning_complete"] or []
        mv = row["correctness_math_verify"] or []
        labelled = [g for i, g in enumerate(gens) if i < len(comp) and comp[i] and i < len(mv) and mv[i]]
        ok = []
        for g in labelled:
          reason, _ = self.s1.format_ok(g)
          st[f"fmt:{reason}"] += 1
          if reason == "ok":
            ok.append(len(g))
        if labelled and not ok:
          st["correct_but_format_fails"] += 1
        if ok:
          self.add("openr1", row["source"], row["problem"], row["answer"], len(ok), ok)
      drop(path)
      print(f"openr1 {name} done, {len(self.problems['openr1'])} usable problems", file=sys.stderr, flush=True)

  def synthetic1_start(self, shards):
    """Start the SYNTHETIC-1 selector (single process, ~1.5 h of streaming) in the background; None if already done."""
    out = self.work / "synthetic1.parquet"
    stamp = self.work / "synthetic1.args.json"
    want = dict(sources=SYN1_SOURCES, shards=shards, traces_per_problem=2)
    self.syn1_want = want
    try:
      done = out.exists() and json.loads(stamp.read_text()) == want
    except (OSError, ValueError):
      done = False
    if done:
      return None   # finished earlier with the same arguments
    # Anything else starts clean: the selector's per-shard cache is keyed by shard number only, not by sources.
    import shutil
    out.unlink(missing_ok=True)
    stamp.unlink(missing_ok=True)
    shutil.rmtree(self.work / "synthetic1_work", ignore_errors=True)
    cmd = [sys.executable, "-I", "-u", str(Path(self.prompts_dir) / "math" / "selection_synthetic1.py"), str(out),
           "--work-dir", str(self.work / "synthetic1_work"), "--sources", *SYN1_SOURCES, "--traces-per-problem", "2"]
    if shards:
      cmd += ["--shards", *map(str, range(shards))]
    return subprocess.Popen(cmd, cwd=str(self.work), stdout=open(self.work / "synthetic1.log", "w"),
                            stderr=subprocess.STDOUT)

  def synthetic1(self, proc):
    import pyarrow.parquet as pq
    out = self.work / "synthetic1.parquet"
    if proc is not None:
      if proc.wait() != 0:
        raise RuntimeError(f"SYNTHETIC-1 selector exited {proc.returncode}; see {self.work / 'synthetic1.log'}")
      (self.work / "synthetic1.args.json").write_text(json.dumps(self.syn1_want))
    st = self.stats["synthetic1"]
    for row in pq.read_table(out, columns=["problem", "answer", "source", "target"]).to_pylist():
      st["traces"] += 1
      self.add("synthetic1", row["source"], row["problem"], row["answer"], 1, [len(row["target"])])
    manifest = out.with_name(out.name + ".manifest.json")
    if manifest.exists():
      st.update({f"selector:{k}": v for k, v in _flat(json.loads(manifest.read_text())).items()
                 if isinstance(v, int)})

  def omr(self, shards, procs):
    """Shards run in parallel worker processes (grading dominates: ~10 min per shard on one core)."""
    import concurrent.futures as cf
    import multiprocessing as mp
    names = OMR[2][:shards] if shards else OMR[2]
    st = self.stats["omr"]
    results = {}
    # ProcessPoolExecutor raises BrokenProcessPool if a worker dies (e.g. OOM), where multiprocessing.Pool would hang.
    # No max_tasks_per_child: worker replacement can deadlock on CPython 3.12 (cpython#115634).
    with cf.ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as ex:
      futs = [ex.submit(omr_shard, (name, str(self.work), self.prompts_dir)) for name in names]
      for fut in cf.as_completed(futs):
        try:
          name, stats, recs = fut.result()
        except BaseException:
          for f in futs:   # don't wait for the queued shards before failing
            f.cancel()
          raise
        results[name] = (stats, recs)
        print(f"omr {name} done ({len(results)}/{len(names)})", file=sys.stderr, flush=True)
    for name in names:   # merge in shard order so first-seen metadata (sub) is deterministic
      stats, recs = results[name]
      st.update(stats)
      for r in recs:
        for a in r["answers"]:
          self.add("omr", r["sub"], r["problem"], a, 0, [])
        self.add("omr", r["sub"], r["problem"], r["answers"][0], r["n_ok"], r["chars"])

  # ---- report -----------------------------------------------------------------------------------------------
  def report(self, out_dir, chars_cap):
    import pyarrow as pa
    import pyarrow.parquet as pq
    seen = set()
    summary = {}
    answers = collections.defaultdict(list)   # key -> answers from every source, so flags don't depend on order
    shortest = {}                             # key -> shortest usable trace in any source
    for src in ORDER:
      for k, r in self.problems[src].items():
        answers[k] += [a for a in r["answers"] if a not in answers[k]]
        shortest[k] = min(shortest.get(k, r["chars"][0]), r["chars"][0])
    for src in ORDER:
      probs = self.problems[src]
      if not probs and not self.stats[src]:
        continue
      cnt = collections.Counter()
      by_sub = collections.defaultdict(collections.Counter)
      new_chars = []
      rows = []
      for k, r in probs.items():
        f = self.check.flags(k, r["problem"], answers[k])
        status = ("test" if f["test"] else "dev" if f["dev"] else "rl" if f["rl"] else "heldout" if f["heldout"]
                  else "s60k" if f["s60k"] else "dup" if k in seen else "new")
        comp = competition(src, r["sub"])
        cnt["usable"] += 1
        cnt[status] += 1
        cnt["usable_2plus"] += r["n_ok"] >= 2
        by_sub[r["sub"]][status] += 1
        if status == "new":
          c0 = shortest[k]   # shortest usable trace of this problem in any source
          new_chars.append(c0)
          cnt["new_competition"] += comp
          cnt["new_within_cap_est"] += c0 <= chars_cap
          cnt["new_competition_within_cap_est"] += comp and c0 <= chars_cap
        if status == "s60k":
          cnt["s60k_2plus"] += r["n_ok"] >= 2
          cnt["s60k_competition_2plus"] += comp and r["n_ok"] >= 2
        rows.append(dict(key=k, sub=r["sub"], competition=comp, status=status, n_ok=r["n_ok"],
                         chars0=r["chars"][0], **{f"flag_{n}": v for n, v in f.items()}))
      seen.update(probs)
      if rows:
        pq.write_table(pa.Table.from_pylist(rows), out_dir / f"problems-{src}.parquet")
      q = statistics.quantiles(new_chars, n=10) if len(new_chars) >= 10 else []
      summary[src] = dict(counts=dict(cnt), new_chars_median=statistics.median(new_chars) if new_chars else None,
                          new_chars_p90=q[-1] if q else None,
                          by_sub={s: dict(c) for s, c in sorted(by_sub.items(), key=lambda x: -sum(x[1].values()))},
                          stats=dict(self.stats[src]))
    return summary


def _flat(d, prefix=""):
  out = {}
  for k, v in d.items():
    if isinstance(v, dict):
      out.update(_flat(v, f"{prefix}{k}."))
    else:
      out[f"{prefix}{k}"] = v
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--refs", required=True)
  ap.add_argument("--prompts-dir", required=True, help="the repo's data/prompts (shared_format, math selectors)")
  ap.add_argument("--out", required=True)
  ap.add_argument("--work", default=None, help="downloads and intermediates (default OUT/work)")
  ap.add_argument("--sources", nargs="+", default=ORDER, choices=ORDER)
  ap.add_argument("--shards", type=int, default=0, help="only the first N shards per source (testing)")
  ap.add_argument("--procs", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 4)),
                  help="parallel OpenMathReasoning shard workers")
  args = ap.parse_args()
  out = Path(args.out)
  out = out.resolve()
  work = (Path(args.work) if args.work else out / "work").resolve()   # the SYNTHETIC-1 selector runs with cwd=work
  work.mkdir(parents=True, exist_ok=True)
  out.mkdir(parents=True, exist_ok=True)
  with gzip.open(args.refs, "rt") as f:
    refs = json.load(f)
  args.prompts_dir = str(Path(args.prompts_dir).resolve())   # the SYNTHETIC-1 selector runs with cwd=work
  sv = Survey(refs, args.prompts_dir, work)
  t0 = time.time()
  # Dedupe priority is fixed by ORDER in report(), so the sources can be collected in any order.
  proc = sv.synthetic1_start(args.shards) if "synthetic1" in args.sources else None
  try:
    if "openr1" in args.sources:
      sv.openr1(args.shards)
      print(f"openr1 finished at {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    if "omr" in args.sources:
      sv.omr(args.shards, args.procs)
      print(f"omr finished at {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    if "synthetic1" in args.sources:
      sv.synthetic1(proc)
      print(f"synthetic1 finished at {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
  except BaseException:
    if proc is not None and proc.poll() is None:   # don't leave the selector writing into work/ for a retry
      proc.kill()
    elif proc is not None and proc.returncode == 0:   # keep a finished selection for the retry
      (sv.work / "synthetic1.args.json").write_text(json.dumps(sv.syn1_want))
    raise
  chars_cap = refs["chars_per_token"] * TOKEN_CAP
  summary = sv.report(out, chars_cap)
  notes = ("within_cap_est uses the shortest retained usable trace in any source (OMR: up to 4 graded per problem per shard; "
           "SYNTHETIC-1: the selector's 2 sampled traces, measured as the formatted target) against chars_cap_est; "
           "OMR competition = AoPS forum sources except college math, a forum-based estimate; s60k/rl/heldout are "
           "exact-text matches only")
  full = dict(notes=notes, sources=args.sources, shards=args.shards or "all", seconds=round(time.time() - t0),
              chars_per_token=refs["chars_per_token"], chars_cap_est=round(chars_cap),
              revisions=dict(openr1=OPENR1[1], omr=OMR[1]), summary=summary)
  (out / "survey.json").write_text(json.dumps(full, indent=1))
  line = {src: {k: s["counts"].get(k, 0) for k in ("usable", "new", "new_competition", "new_competition_within_cap_est",
                                                   "test", "dev", "s60k", "rl", "dup", "s60k_competition_2plus")}
          | {"med": s["new_chars_median"]} for src, s in summary.items()}
  print("SURVEY " + json.dumps(line, separators=(",", ":")))


if __name__ == "__main__":
  main()
