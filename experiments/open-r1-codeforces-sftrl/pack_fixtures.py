"""Materialize pinned official tests for RL and the shared holdout."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import zlib

from prepare import Shard, official_cases


def pack(root):
    pending = defaultdict(lambda: defaultdict(list))
    expected = Counter()
    for split in ("rl", "holdout"):
        with (root / split / "problems.jsonl").open() as handle:
            for item in map(json.loads, handle):
                source = item["source"]
                shard = Shard(source["shard"], source["repo"], source["revision"])
                pending[shard][source["row_group"]].append((source["row"], None, {"item": item, "split": split}))
                expected[split] += 1
    temporary = root / "official-fixtures.staging.sqlite"
    if temporary.exists():
        raise FileExistsError(temporary)
    counts, total_cases = Counter(), Counter()
    with sqlite3.connect(temporary) as db:
        db.execute("CREATE TABLE fixtures(id TEXT PRIMARY KEY, split TEXT NOT NULL, cases INTEGER NOT NULL, data BLOB NOT NULL)")
        for shard, groups in sorted(pending.items(), key=lambda pair: pair[0].path):
            for _, row, _, _ in shard.selected_parquet_groups(groups, ("id", "examples", "official_tests")):
                item = row["item"]
                fixtures = official_cases(row)
                if row["id"] != item["problem_id"] or len(fixtures) != item["checked_official_cases"]:
                    raise ValueError(f"Official fixture mismatch for {item['problem_id']}")
                split = row["split"]
                blob = zlib.compress(json.dumps(fixtures, ensure_ascii=False).encode(), level=3)
                db.execute("INSERT INTO fixtures VALUES (?, ?, ?, ?)", (row["id"], split, len(fixtures), blob))
                counts[split] += 1
                total_cases[split] += len(fixtures)
            print(shard.path, dict(counts), flush=True)
        if counts != expected or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Fixture database validation failed")
    temporary.replace(root / "official-fixtures.sqlite")
    report = dict(problems=counts, official_cases=total_cases)
    (root / "fixture-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_dir", type=Path)
    pack(parser.parse_args().split_dir)
