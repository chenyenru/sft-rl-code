"""Split the chart rows of the merged Qwen3.8-27B Vero trace set into the stage-2a SFT train rows and a 1,000-row dev set
(runs on the controller, local files only).

    python3 -I select_chart_sft.py MERGED_DIR OUT_DIR [--dev-rows 1000]

MERGED_DIR is ~/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged; only chart_ocr/*.parquet is
read. OUT_DIR gets train-rows.parquet and dev-rows.parquet; the script refuses to run if either already exists.

- Dev: --dev-rows rows stratified by data_source in proportion to each source's size. Each source's quota is
  dev_rows * n_source / n_total rounded down, and the rows left over go one each to the sources with the largest
  remainders (ties: source name). Within a source, rows are ordered by sha256(id) and the first `quota` are taken.
- Train: every other chart row.
- Both files keep the columns select_rows.py keeps plus `tolerance` (reward_type, ground_truth and tolerance are what
  the dev scorer needs; the builder ignores them), and are written in sha256(id) order, so neither the file layout nor
  the row order of the merged set changes the output. No images: build_sft_parquet.py fetches them on a TPU VM.

Prints one JSON line: rows per source in each split, the input files' sha256 and both outputs' sha256. The output
bytes (and so their sha256) also depend on the pyarrow version, which parquet records as created_by; the rows do not.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# select_rows.COLUMNS (not imported: `python3 -I` leaves this folder off sys.path) plus tolerance, after ground_truth.
COLUMNS = ["id", "domain", "config", "data_source", "reward_type", "ground_truth", "tolerance", "prompt_text", "target",
           "vero_repo", "vero_revision", "vero_file", "vero_row", "image_original_sha256", "completion_tokens"]
DOMAIN = "chart_ocr"


def order_key(row_id):
    return hashlib.sha256(row_id.encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quotas(sizes, total):
    """{source: dev rows} for `total` dev rows over sources of `sizes` ({source: rows}), by largest remainder."""
    n = sum(sizes.values())
    if not 0 < total <= n:
        raise SystemExit(f"--dev-rows {total} is not in 1..{n}")
    out = {s: total * k // n for s, k in sizes.items()}
    left = total - sum(out.values())
    for s in sorted(sizes, key=lambda s: (-(total * sizes[s] % n), s))[:left]:
        out[s] += 1
    return out


def split(rows, dev_rows):
    """(train, dev, dev quotas): rows as dicts, both lists in sha256(id) order."""
    by_source = collections.defaultdict(list)
    for r in rows:
        by_source[r["data_source"]].append(r)
    want = quotas({s: len(v) for s, v in by_source.items()}, dev_rows)
    dev_ids = set()
    for s, v in by_source.items():
        v.sort(key=lambda r: order_key(r["id"]))
        dev_ids.update(r["id"] for r in v[:want[s]])
    ordered = sorted(rows, key=lambda r: order_key(r["id"]))
    dev = [r for r in ordered if r["id"] in dev_ids]
    train = [r for r in ordered if r["id"] not in dev_ids]
    return train, dev, want


def write_all_new(tables):
    """Write {path: table}; no path may exist. Each table goes to a temporary file first, then all are hard-linked into
    place (a link fails if its path exists). If one cannot be placed, the ones already placed are removed again, so a
    failed run leaves no output behind and can be retried."""
    tmps, placed = {}, []
    try:
        for path, table in tables.items():
            tmps[path] = path.with_name(f".{path.name}.tmp-{os.getpid()}")
            pq.write_table(table, tmps[path])
        for path, tmp in tmps.items():
            try:
                os.link(tmp, path)
            except FileExistsError:
                raise SystemExit(f"{path} already exists: refusing to overwrite") from None
            placed.append(path)
        placed = []                                       # every output is in place: keep them
    finally:
        for path in placed:
            path.unlink(missing_ok=True)
        for tmp in tmps.values():
            tmp.unlink(missing_ok=True)


def plain(schema):
    """The schema's field names, types and nullability only: no schema or field metadata."""
    return pa.schema([pa.field(f.name, f.type, f.nullable) for f in schema])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("merged", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--dev-rows", type=int, default=1000)
    a = ap.parse_args()

    train_path, dev_path = a.out / "train-rows.parquet", a.out / "dev-rows.parquet"
    existing = [str(p) for p in (train_path, dev_path) if os.path.lexists(p)]   # a dangling link counts too
    if existing:
        raise SystemExit(f"refusing to overwrite {existing}")
    files = sorted(glob.glob(str(a.merged / DOMAIN / "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet under {a.merged / DOMAIN}")
    # the outputs carry no schema or field metadata, so the inputs' (none today) cannot make two runs differ
    schema = plain(pq.read_schema(files[0]).empty_table().select(COLUMNS).schema)
    rows = []
    for path in files:
        t = pq.read_table(path, columns=COLUMNS)
        if not plain(t.schema).equals(schema):
            raise SystemExit(f"{path}: schema differs from {files[0]}")
        rows += t.to_pylist()
    bad = [r["id"] for r in rows if not (isinstance(r["id"], str) and r["id"]
                                         and isinstance(r["data_source"], str) and r["data_source"])]
    if bad:
        raise SystemExit(f"{len(bad)} rows without an id or a data_source (e.g. {bad[:3]})")
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate ids in the chart split")
    if {r["domain"] for r in rows} != {DOMAIN}:
        raise SystemExit(f"domains {sorted({r['domain'] for r in rows})}, expected only {DOMAIN}")

    train, dev, want = split(rows, a.dev_rows)
    count = lambda rs: dict(sorted(collections.Counter(r["data_source"] for r in rs).items()))  # noqa: E731
    if (len(dev) != a.dev_rows or len(train) + len(dev) != len(rows) or {r["id"] for r in train} & {r["id"] for r in dev}
            or count(dev) != {s: q for s, q in want.items() if q}):
        raise SystemExit("internal error: the split does not partition the rows by the quotas")

    a.out.mkdir(parents=True, exist_ok=True)
    write_all_new({dev_path: pa.Table.from_pylist(dev, schema=schema),
                   train_path: pa.Table.from_pylist(train, schema=schema)})
    print(json.dumps({
        "rows": len(rows), "source_rows": count(rows), "dev_rows": a.dev_rows,
        "inputs": {os.path.relpath(p, a.merged): file_sha256(p) for p in files},
        "dev": {"path": str(dev_path), "rows": len(dev), "by_source": count(dev), "sha256": file_sha256(dev_path)},
        "train": {"path": str(train_path), "rows": len(train), "by_source": count(train), "sha256": file_sha256(train_path)}},
        sort_keys=True))


if __name__ == "__main__":
    main()
