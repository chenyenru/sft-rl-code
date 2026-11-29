"""Prepare disjoint SFT, RL and shared evaluation splits from the verified Codeforces pool."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq

from prepare import Shard, digest

SEED = 42
HOLDOUT = 100
SFT_ROWS = 12000


def read_jsonl(path):
    with path.open() as handle:
        return list(map(json.loads, handle))


def load_aligned(pool_root):
    pool = read_jsonl(pool_root / "pool.jsonl")
    train = read_jsonl(pool_root / "train.jsonl")
    seen_ids, seen_questions = set(), set()
    pending = defaultdict(lambda: defaultdict(list))
    for item, trace in zip_longest(pool, train):
        if item is None or trace is None or trace["messages"][1]["content"] != item["question"]:
            raise ValueError("SFT and grading index rows are not aligned")
        key, question = item["problem_id"], item["normalized_prompt_sha256"]
        if key in seen_ids or question in seen_questions:
            raise ValueError(f"Duplicate problem or prompt: {key}")
        seen_ids.add(key)
        seen_questions.add(question)
        item["messages"] = trace["messages"]
        source = item["source"]
        shard = Shard(source["shard"], source["repo"], source["revision"])
        pending[shard][source["row_group"]].append((source["row"], None, {"item": item}))

    def annotate(job):
        shard, groups = job
        return list(shard.selected_parquet_groups(groups, ("id", "aliases", "rating")))

    with ThreadPoolExecutor(max_workers=5) as workers:
        aliases = {}
        for results in workers.map(annotate, pending.items()):
            for _, row, _, _ in results:
                item = row["item"]
                key = item["problem_id"]
                if key != row["id"]:
                    raise ValueError(f"Unexpected problem at recorded location: {key}")
                item["rating"] = row["rating"]
                for alias in {key, *(row["aliases"] or [])}:
                    if alias in aliases and aliases[alias] != key:
                        raise ValueError(f"Alias {alias} belongs to multiple pool problems")
                    aliases[alias] = key
    return pool


def rating_band(item):
    rating = item["rating"]
    return (rating // 400) * 400 if rating else None


def strata(pool):
    groups = defaultdict(list)
    for item in pool:
        groups[item["official_suite_complete"], rating_band(item)].append(item)
    return groups


def keyed(item, purpose):
    return digest(f"{purpose}:{SEED}:{item['problem_id']}")


def allocate(pool):
    complete = {band: rows for (flag, band), rows in strata(pool).items() if flag}
    available = sum(map(len, complete.values()))
    if available < HOLDOUT:
        raise ValueError("Too few complete official suites for the holdout")
    quotas = {band: divmod(HOLDOUT * len(rows), available) for band, rows in complete.items()}
    extra = HOLDOUT - sum(number for number, _ in quotas.values())
    priority = sorted(quotas, key=lambda band: (-quotas[band][1], str(band)))
    held = []
    for band, samples in complete.items():
        count = quotas[band][0] + (band in priority[:extra])
        held.extend(sorted(samples, key=lambda row: keyed(row, "holdout"))[:count])
    reserved = {row["problem_id"] for row in held}

    # Alternate the arm receiving the extra problem from odd strata.
    arms = [[], []]
    groups = strata(row for row in pool if row["problem_id"] not in reserved)
    for _, items in sorted(groups.items(), key=lambda pair: str(pair[0])):
        ordered = sorted(items, key=lambda row: keyed(row, "training"))
        first = 0 if len(arms[0]) <= len(arms[1]) else 1
        arms[first].extend(ordered[::2])
        arms[1 - first].extend(ordered[1::2])
    return {"sft": arms[0], "rl": arms[1], "holdout": held}


def save(output, splits):
    manifest = {}
    all_ids = set()
    all_questions = set()
    for name, records in splits.items():
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        records.sort(key=lambda row: keyed(row, f"{name}-order"))
        path = folder / "problems.jsonl"
        with path.open("w") as handle:
            for row in records:
                key, qhash = row["problem_id"], row["normalized_prompt_sha256"]
                if key in all_ids or qhash in all_questions:
                    raise ValueError("Problem overlaps across splits")
                all_ids.add(key)
                all_questions.add(qhash)
                handle.write(json.dumps({k: v for k, v in row.items() if k != "messages"},
                                        ensure_ascii=False) + "\n")
        manifest[name] = dict(distinct_problems=len(records),
                              complete_official_suites=sum(bool(r["official_suite_complete"]) for r in records),
                              rating_bands=dict(Counter(str(rating_band(r)) for r in records)))
        if name == "sft":
            repeats, extra = divmod(SFT_ROWS, len(records))
            order = list(range(len(records))) * repeats + list(range(extra))
            random.Random(SEED).shuffle(order)
            sha = hashlib.sha256()
            with (folder / "train.jsonl").open("wb") as train, (folder / "row-problem-ids.txt").open("w") as ids:
                for index in order:
                    row = records[index]
                    data = (json.dumps(dict(messages=row["messages"]), ensure_ascii=False) + "\n").encode()
                    train.write(data)
                    sha.update(data)
                    ids.write(row["problem_id"] + "\n")
            manifest[name].update(training_rows=len(order), train_sha256=sha.hexdigest(),
                                  copies_per_problem=Counter(Counter(order).values()))
        elif name == "rl":
            rows = [dict(problem=row["question"], answer=row["problem_id"]) for row in records]
            pq.write_table(pa.Table.from_pylist(rows), folder / "train.parquet")
    manifest["seed"] = SEED
    manifest["verified_source_pool"] = len(all_ids)
    (output / "summary.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    splits = allocate(load_aligned(args.pool))
    assert len(splits["sft"]) == len(splits["rl"]) == 1008 and len(splits["holdout"]) == HOLDOUT
    save(args.output, splits)


if __name__ == "__main__":
    main()
