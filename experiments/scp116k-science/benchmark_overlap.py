"""Overlap of SCP-116K questions (rules-pass output) with science benchmarks, using the repo's audited matcher.

Rule (experiments/gemma4-e4b/openr1-sftrl/eval/devset/overlap.py, from the 2026-11-29 contamination audit): a
benchmark question is flagged against an SCP question when the normalized texts are identical, >= 50% of the
benchmark question's word 8-grams or 4-grams occur in the SCP question, or >= 20% of its 4-grams do and the answers
are equal. Coverage is measured over the benchmark question, so a benchmark item copied into a longer SCP question is
caught. "Soft" adds any shared-4-gram pair with cov4 >= 0.25, or cov4 >= 0.1 with equal answers (the dev set's
manual-review band).

That rule was tuned on math problems. Science benchmark stems are often short and generic ("Which of the following is
true?"), and those pass the 4-gram rule against unrelated questions, so pairs are also put in tiers:
  copy     identical, or >= 50% of the benchmark question's 8-grams found (>= MIN_TOKENS tokens in it), or
           >= 50% of the SCP question's 8-grams found in the benchmark question (a shortened copy; >= MIN_TOKENS
           tokens in the SCP question)
  likely   flagged by the audited rule, or cov4 >= 0.5, with >= MIN_TOKENS tokens in the benchmark question
  short    flagged by the audited rule but the benchmark question has < MIN_TOKENS tokens (generic stems)
  soft     the soft band only

Benchmarks are read from the local HF cache at pinned revisions; answers are the correct option's text.

  experiments/openmathinstruct-answer-test/.venv/bin/python -I benchmark_overlap.py runs/rules-v4 runs/overlap-v1
"""
import argparse
from collections import Counter
import csv
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemma4-e4b/openr1-sftrl/eval/devset"))
import overlap  # noqa: E402  pylint: disable=wrong-import-position

HUB = Path.home() / ".cache/huggingface/hub"
BENCHMARKS = {
    "mmlu-pro": ("datasets--TIGER-Lab--MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
    "supergpqa": ("datasets--m-a-p--SuperGPQA", "4430d4458112c7d4497fdcf94d7cc223313d6acf"),
    "gpqa": ("datasets--Idavidrein--gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6"),
}
MIN_TOKENS = 10
MATCHERS = {}
ITEM_INDEX = {}
ITEMS = {}


def load_benchmark(name):
    folder, revision = BENCHMARKS[name]
    root = HUB / folder / "snapshots" / revision
    items = []
    if name == "mmlu-pro":
        for split in ("test", "validation"):
            for row in pq.read_table(root / f"data/{split}-00000-of-00001.parquet").to_pylist():
                answer = row["options"][row["answer_index"]] if row["answer_index"] is not None else ""
                items.append(dict(id=f"mmlu-pro-{split}-{row['question_id']}", question=row["question"],
                                  answer=answer, subject=row["category"], source=row["src"]))
    elif name == "gpqa":
        # extended (546) contains main (448) and diamond (198); the pre-revision wording is checked too when it differs
        with (root / "gpqa_diamond.csv").open(encoding="utf-8", newline="") as handle:
            diamond = {row["Record ID"] for row in csv.DictReader(handle)}
        with (root / "gpqa_extended.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                base = dict(subject=row["Subdomain"], diamond=row["Record ID"] in diamond)
                items.append(dict(base, id=f"gpqa-{row['Record ID']}", question=row["Question"],
                                  answer=row["Correct Answer"]))
                pre = (row.get("Pre-Revision Question") or "").strip()
                pre_answer = (row.get("Pre-Revision Correct Answer") or "").strip()
                if (pre and pre != row["Question"].strip()) or (pre_answer and pre_answer != row["Correct Answer"].strip()):
                    items.append(dict(base, id=f"gpqa-{row['Record ID']}-pre", question=pre or row["Question"],
                                      answer=pre_answer or row["Correct Answer"]))
        extended = {x["id"].removeprefix("gpqa-") for x in items if not x["id"].endswith("-pre")}
        assert len(diamond) == 198 and diamond <= extended, (len(diamond), len(diamond - extended))
    else:
        with (root / "SuperGPQA-all.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                items.append(dict(id=f"supergpqa-{row['uuid']}", question=row["question"], answer=row["answer"],
                                  subject=f"{row['discipline']}/{row['field']}"))
    assert items, name
    return items, revision


def scan(chunk):
    """chunk: list of (scp key, question, gold). Returns pair records with any shared 4-gram above the soft band."""
    out = []
    for key, question, gold in chunk:
        scp_tokens = overlap.tokens(question)
        scp8 = overlap.grams(scp_tokens, 8)
        for name, matcher in MATCHERS.items():
            for i, exact, cov8, cov4, answer_match in matcher.scan(question, gold):
                # reverse coverage: a shortened SCP copy of a longer benchmark question
                rev8 = len(scp8 & matcher.grams[8][i]) / len(scp8) if cov8 > 0 and scp8 else 0.0
                reverse_copy = len(scp_tokens) >= MIN_TOKENS and rev8 >= 0.5
                strict = overlap.flagged(exact, cov8, cov4, answer_match) or reverse_copy
                soft = cov4 >= 0.25 or (answer_match and cov4 >= 0.1)
                if not (strict or soft):
                    continue
                n_tokens = len(matcher.toks[i])
                long_enough = n_tokens >= MIN_TOKENS
                if exact or (long_enough and cov8 >= 0.5) or reverse_copy:
                    tier = "copy"
                elif long_enough and strict or (long_enough and cov4 >= 0.5):
                    tier = "likely"
                elif strict:
                    tier = "short"
                else:
                    tier = "soft"
                out.append(dict(scp_key=key, benchmark=name, benchmark_id=ITEMS[name][i]["id"], tier=tier,
                                benchmark_tokens=n_tokens, exact=exact, cov8=round(cov8, 3), cov4=round(cov4, 3),
                                rev8=round(rev8, 3),
                                answer_match=answer_match, strict=strict))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rules_dir", type=Path, help="verify_rules.py output (all-questions.jsonl)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    revisions = {}
    for name in BENCHMARKS:
        ITEMS[name], revisions[name] = load_benchmark(name)
        MATCHERS[name] = overlap.Matcher([x["question"] for x in ITEMS[name]], [x["answer"] for x in ITEMS[name]])
    rows = [json.loads(line) for line in (args.rules_dir / "all-questions.jsonl").open(encoding="utf-8")]
    work = [(r["key"], r["question"], r["gold"]) for r in rows]
    chunks = [work[i:i + 200] for i in range(0, len(work), 200)]
    print(f"benchmarks {[(n, len(ITEMS[n])) for n in ITEMS]}, SCP questions {len(work)}", flush=True)
    # fork, explicitly: workers inherit the matchers built above (spawn would start them empty)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pairs = [p for found in pool.map(scan, chunks) for p in found]

    by_key = {r["key"]: r for r in rows}
    ITEM_INDEX.update({x["id"]: x for n in ITEMS for x in ITEMS[n]})
    order = ("copy", "likely", "short", "soft")
    worst = {}
    for p in pairs:  # each SCP question's strongest tier
        if p["scp_key"] not in worst or order.index(p["tier"]) < order.index(worst[p["scp_key"]]):
            worst[p["scp_key"]] = p["tier"]
    strict_keys = {p["scp_key"] for p in pairs if p["strict"]}
    soft_keys = {p["scp_key"] for p in pairs} - strict_keys

    def subset(pred):
        keys = {k for k, r in by_key.items() if pred(r)}
        tiers = Counter(worst[k] for k in keys if k in worst)
        return dict(questions=len(keys), audited_rule_flagged=len(keys & strict_keys),
                    by_strongest_tier={t: tiers.get(t, 0) for t in order},
                    copy_or_likely_questions_by_benchmark=dict(Counter(
                        b for b, k in {(p["benchmark"], p["scp_key"]) for p in pairs
                                       if p["scp_key"] in keys and p["tier"] in ("copy", "likely")})))

    nat_open = lambda r: r["status"] == "match" and r["in_focus"] and r["format"] == "open"  # noqa: E731
    summary = dict(
        rule="eval/devset/overlap.py flagged() (exact, cov8>=0.5, cov4>=0.5, cov4>=0.2 with equal answers) plus "
             "reverse 8-gram coverage >= 0.5; soft: cov4>=0.25, or cov4>=0.1 with equal answers; tiers in the docstring",
        answer_equality_note="literal after overlap.norm_answer: '2 joules' and '2 J' differ, so a few rewordings can be missed",
        benchmarks={n: dict(revision=revisions[n], questions=len(ITEMS[n])) for n in ITEMS},
        all_judged=subset(lambda r: True),
        accepted=subset(lambda r: r["status"] == "match"),
        accepted_natural_science_open=subset(nat_open),
        accepted_natural_science_open_single_part=subset(lambda r: nat_open(r) and r["kind"] != "multi_part"),
        benchmark_items_copy_or_likely={n: len({p["benchmark_id"] for p in pairs
                                                if p["tier"] in ("copy", "likely") and p["benchmark"] == n}) for n in ITEMS},
        gpqa_diamond_items_copy_or_likely=len({p["benchmark_id"].removesuffix("-pre") for p in pairs
                                               if p["benchmark"] == "gpqa" and p["tier"] in ("copy", "likely")
                                               and ITEM_INDEX[p["benchmark_id"]]["diamond"]}),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    items = {x["id"]: x for n in ITEMS for x in ITEMS[n]}
    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for p in sorted(pairs, key=lambda p: (order.index(p["tier"]), -p["cov8"], -p["cov4"])):
            handle.write(json.dumps(dict(p, scp_question=by_key[p["scp_key"]]["question"], scp_gold=by_key[p["scp_key"]]["gold"],
                                         benchmark_question=items[p["benchmark_id"]]["question"],
                                         benchmark_answer=items[p["benchmark_id"]]["answer"]), ensure_ascii=False) + "\n")
    (args.out / "flagged-keys.json").write_text(json.dumps({t: sorted(k for k, v in worst.items() if v == t)
                                                            for t in order}, indent=1) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
