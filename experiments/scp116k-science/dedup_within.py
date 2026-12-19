"""Near-duplicate questions inside the SCP-116K accepted set (after the benchmark-overlap drop).

Exact duplicates are already merged upstream (verify_rules.py joins on normalized question text). This finds pairs
that differ in wording, with the repo's audited matcher (experiments/gemma4-e4b/openr1-sftrl/eval/devset/overlap.py):
every accepted question is indexed, then each one is scanned against the index. Coverage is directional, so a pair
is scored with the larger coverage of the two directions.

Pair classes (both questions need >= MIN_TOKENS tokens unless the normalized texts are identical):
  duplicate  identical normalized text, or 8-gram coverage >= 0.5, and the two answer keys are equivalent
  reworded   4-gram coverage >= 0.3, both questions >= 15 tokens, equivalent keys, neither key trivial (< 3 characters
             or yes/no/true/false)
  variant    8-gram coverage >= 0.5 or 4-gram coverage >= 0.5 otherwise: usually the same template with other
             numbers or another sub-question of the same setup (a trivial shared key also lands here); kept
Answer keys are compared with verify_rules.part_match in either direction, excluding one-side-unit matches. Questions
are visited best first (natural-science open, strictest match method, longer question, key) and one is dropped only
when it is directly a duplicate or rewording of a question already kept: no transitive chains. A Math-Verify timeout
counts as different keys (no merge). Variants are reported, not dropped. dropped-keys.json maps dropped -> kept.

  experiments/openmathinstruct-answer-test/.venv/bin/python -I dedup_within.py runs/rules-v4 runs/overlap-v5 runs/dedup-v1
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gemma4-e4b/openr1-sftrl/eval/devset"))
sys.path.insert(0, str(HERE))
import overlap  # noqa: E402  pylint: disable=wrong-import-position
import verify_rules  # noqa: E402  pylint: disable=wrong-import-position

MIN_TOKENS = 10
MATCHER = None
ROWS = []


def scan(indices):
    """Candidate pairs (i < j) with the larger coverage of the two directions seen so far."""
    out = {}
    for j in indices:
        for i, exact, cov8, cov4, _ in MATCHER.scan(ROWS[j]["question"], ""):
            if i == j or not (exact or cov8 >= 0.5 or cov4 >= 0.2):
                continue
            pair = (min(i, j), max(i, j))
            old = out.get(pair, (False, 0.0, 0.0))
            out[pair] = (old[0] or exact, max(old[1], cov8), max(old[2], cov4))
    return out


def equivalent(a, b):
    """Answer keys equivalent for dedup: a match in either direction, but not one that needs a unit on one side
    only ('12' vs '12 m')."""
    for x, y in ((a, b), (b, a)):
        method = verify_rules.part_match(x, y)
        if method and "one_side_unit" not in method:
            return True
    return False


def init_worker():
    verify_rules.init_worker()


def same_answers(chunk):
    """chunk: list of (i, j). Runs in worker main threads (Math-Verify's timeouts are signal-based)."""
    return [equivalent(ROWS[i]["gold"], ROWS[j]["gold"]) for i, j in chunk]


def trivial(answer):
    """Keys too generic to identify a problem: under 3 characters, yes/no/true/false, or one letter option."""
    text = verify_rules.compact(answer)
    return len(text) < 3 or text.casefold() in {"yes", "no", "true", "false", "none"}


def method_rank(method):
    return 2 * ("one_side_unit" in method) + ("sigfig" in method) + 4 * method.startswith("multi")


def main():
    global MATCHER  # pylint: disable=global-statement
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rules_dir", type=Path)
    parser.add_argument("overlap_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    flagged = json.loads((args.overlap_dir / "flagged-keys.json").read_text())
    dropped = set(flagged["copy"]) | set(flagged["likely"])
    ROWS.extend(r for r in map(json.loads, (args.rules_dir / "accepted.jsonl").open(encoding="utf-8"))
                if r["key"] not in dropped)
    MATCHER = overlap.Matcher([r["question"] for r in ROWS], [r["gold"] for r in ROWS])
    print(f"accepted questions after the overlap drop: {len(ROWS)}", flush=True)

    order = list(range(len(ROWS)))
    chunks = [order[k:k + 200] for k in range(0, len(order), 200)]
    candidates = {}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for found in pool.map(scan, chunks):
            for pair, (exact, cov8, cov4) in found.items():
                old = candidates.get(pair, (False, 0.0, 0.0))
                candidates[pair] = (old[0] or exact, max(old[1], cov8), max(old[2], cov4))

    todo = [(pair, c) for pair, c in candidates.items()
            if c[0] or min(len(MATCHER.toks[pair[0]]), len(MATCHER.toks[pair[1]])) >= MIN_TOKENS]
    print(f"candidate pairs {len(candidates)}, comparing answer keys for {len(todo)}", flush=True)
    work = [pair for pair, _ in todo]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=init_worker) as pool:
        answers = [a for chunk in pool.map(same_answers, [work[k:k + 500] for k in range(0, len(work), 500)])
                   for a in chunk]
    pairs = []
    for ((i, j), (exact, cov8, cov4)), same_answer in zip(todo, answers, strict=True):
        if (exact or cov8 >= 0.5) and same_answer:
            kind = "duplicate"
        elif (cov4 >= 0.3 and same_answer and not trivial(ROWS[i]["gold"]) and not trivial(ROWS[j]["gold"])
              and min(len(MATCHER.toks[i]), len(MATCHER.toks[j])) >= 15):
            kind = "reworded"
        elif cov8 >= 0.5 or cov4 >= 0.5:
            kind = "variant"
        else:
            continue
        pairs.append(dict(a=ROWS[i]["key"], b=ROWS[j]["key"], kind=kind, exact=exact, cov8=round(cov8, 3),
                          cov4=round(cov4, 3), same_answer=same_answer, i=i, j=j))

    neighbours = defaultdict(set)
    for p in pairs:
        if p["kind"] in ("duplicate", "reworded"):
            neighbours[p["i"]].add(p["j"])
            neighbours[p["j"]].add(p["i"])

    def keep_rank(x):
        r = ROWS[x]
        nat_open = r["in_focus"] and r["format"] == "open"
        return (not nat_open, method_rank(r["method"]), -len(r["question"]), r["key"])

    # Greedy, no transitivity: a question is dropped only when it is directly a duplicate/rewording of a question
    # already kept (best first), so a generic question cannot bridge two different ones.
    kept_idx, drop, dropped_for = set(), set(), {}
    for x in sorted(range(len(ROWS)), key=keep_rank):
        twins = neighbours[x] & kept_idx
        if twins:
            drop.add(ROWS[x]["key"])
            dropped_for[ROWS[x]["key"]] = ROWS[min(twins, key=keep_rank)]["key"]
        else:
            kept_idx.add(x)
    dropped_idx = set(range(len(ROWS))) - kept_idx
    multi = [x for x in kept_idx if neighbours[x] & dropped_idx]

    def nat_open(r):
        return r["in_focus"] and r["format"] == "open"

    by_key = {r["key"]: r for r in ROWS}
    kept = [r for r in ROWS if r["key"] not in drop]
    kept_nat = [r for r in kept if nat_open(r)]
    variant_pairs_kept = [p for p in pairs if p["kind"] == "variant" and p["a"] not in drop and p["b"] not in drop]
    summary = dict(
        rule=("audited matcher, larger coverage of the two directions; duplicate: exact or cov8>=0.5 with equivalent "
              "keys; reworded: cov4>=0.2 with equivalent non-trivial keys; variant: cov8>=0.5 or cov4>=0.5 with "
              f"different keys (kept); both questions >= {MIN_TOKENS} tokens unless identical"),
        accepted_after_overlap_drop=len(ROWS),
        candidate_pairs=len(candidates),
        answer_comparisons=len(todo),
        pairs=dict(Counter(p["kind"] for p in pairs)),
        keepers_with_dropped_twins=len(multi),
        dropped_as_near_duplicates=len(drop),
        dropped_natural_science_open=sum(nat_open(r) for r in ROWS if r["key"] in drop),
        kept=len(kept),
        kept_natural_science_open=len(kept_nat),
        kept_natural_science_open_single_part=sum(r["kind"] != "multi_part" for r in kept_nat),
        kept_natural_science_open_strict=sum("one_side_unit" not in r["method"] and "sigfig" not in r["method"]
                                             for r in kept_nat),
        variant_pairs_both_kept=len(variant_pairs_kept),
        natural_science_open_in_kept_variant_pairs=len({k for p in variant_pairs_kept for k in (p["a"], p["b"])
                                                        if nat_open(by_key[k])}),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for p in sorted(pairs, key=lambda p: (p["kind"], -p["cov8"], -p["cov4"])):
            record = {k: v for k, v in p.items() if k not in ("i", "j")}
            record.update(question_a=by_key[p["a"]]["question"], gold_a=by_key[p["a"]]["gold"],
                          question_b=by_key[p["b"]]["question"], gold_b=by_key[p["b"]]["gold"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (args.out / "dropped-keys.json").write_text(json.dumps(dict(sorted(dropped_for.items())), indent=1) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
