"""Pick rows of the merged Qwen3.8-27B Vero trace set for one SFT data build (runs on the controller, local files only).

    python3 -I select_rows.py MERGED_DIR OUT.parquet --take FILE=N [--take FILE=N ...] [--min-tokens FILE=T]

MERGED_DIR is ~/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged (chart_ocr/*.parquet,
spatial_action/*.parquet). Each --take names a Vero-600k parquet file (the row's `vero_file`) and how many of its rows to
take; rows are ordered by sha256(id), so the choice does not depend on file order. --min-tokens FILE=T first takes that
file's rows with at least T teacher completion tokens (longest sequences for a memory test), then fills up with the rest.

The output keeps only the columns the builder needs. It holds no images: `build_sft_parquet.py` fetches them on a TPU VM.
Prints one JSON line with the counts and the output's sha256.
"""
import argparse
import collections
import glob
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ["id", "domain", "config", "data_source", "reward_type", "ground_truth", "prompt_text", "target",
           "vero_repo", "vero_revision", "vero_file", "vero_row", "image_original_sha256", "completion_tokens"]


def order_key(row):
    return hashlib.sha256(row["id"].encode()).hexdigest()


def parse_pairs(items, what):
    out = {}
    for item in items or []:
        name, sep, value = item.rpartition("=")
        if not sep or not name or not value.isdigit():
            raise SystemExit(f"{what} wants FILE=N, got {item!r}")
        if name in out:
            raise SystemExit(f"{what} names {name} twice")
        out[name] = int(value)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("merged", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--take", action="append", required=True)
    ap.add_argument("--min-tokens", action="append")
    a = ap.parse_args()
    take, min_tokens = parse_pairs(a.take, "--take"), parse_pairs(a.min_tokens, "--min-tokens")
    if set(min_tokens) - set(take):
        raise SystemExit(f"--min-tokens names files without a --take: {sorted(set(min_tokens) - set(take))}")

    by_file = collections.defaultdict(list)
    files = sorted(glob.glob(str(a.merged / "*" / "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet under {a.merged}")
    for path in files:
        for row in pq.read_table(path, columns=COLUMNS).to_pylist():
            if row["vero_file"] in take:
                by_file[row["vero_file"]].append(row)

    picked, counts = [], {}
    for name, n in take.items():
        rows = sorted(by_file.get(name, []), key=order_key)
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{name}: duplicate ids in the merged set")
        floor = min_tokens.get(name)
        long_rows = [r for r in rows if floor is not None and r["completion_tokens"] >= floor]
        rest = [r for r in rows if floor is None or r["completion_tokens"] < floor]
        chosen = (long_rows + rest)[:n]
        if len(chosen) < n:
            raise SystemExit(f"{name}: wanted {n} rows, the merged set has {len(rows)}")
        counts[name] = {"taken": len(chosen), "available": len(rows),
                        "at_least_min_tokens": sum(1 for r in chosen if floor is not None and r["completion_tokens"] >= floor),
                        "max_completion_tokens": max(r["completion_tokens"] for r in chosen)}
        picked += chosen

    a.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(picked, schema=pq.read_schema(files[0]).empty_table().select(COLUMNS).schema), a.out)
    print(json.dumps({"rows": len(picked), "files": counts, "out": str(a.out),
                      "sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(), "bytes": a.out.stat().st_size},
                     sort_keys=True))


if __name__ == "__main__":
    main()
