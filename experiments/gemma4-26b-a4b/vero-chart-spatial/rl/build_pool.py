"""Build the RL pool parquet from the SFT parquet: the same prompts and images, with what the reward needs.

    python3 build_pool.py SFT_DIR MERGED_DIR PROMPTS_DIR OUT_DIR [--shard-rows 2000]

SFT_DIR      output of ../data/build_sft_parquet.py (train-*.parquet: id, domain, data_source, prompt, response, image).
MERGED_DIR   the merged teacher-trace export (chart_ocr/*.parquet, spatial_action/*.parquet), for each row's
             ground_truth, reward_type, tolerance and prompt_text.
PROMPTS_DIR  data/prompts of this repo (shared_format.py).
OUT_DIR      gets rl-NNNNN.parquet (id, domain, data_source, question, image, ground_truth, reward_type, tolerance)
             and report.json.

RL uses the prompts SFT trains on (DESIGN.md, "Pool for both arms"), so the pool is exactly the SFT parquet's rows:
nothing is selected or dropped here. For every row the prompt that rl/process_data.py will render is checked to be the
SFT parquet's prompt byte for byte, and the image bytes are copied unchanged. Runs where the SFT parquet is (a TPU VM
in its region); it reads and writes local files only. Prints one JSON line.
"""
import argparse
import collections
import glob
import hashlib
import json
import sys
from pathlib import Path

VERO_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
REWARD_TYPES = ("numeric", "string_match", "multiple_choice", "number_list", "web_action")
META = ["id", "domain", "data_source", "reward_type", "ground_truth", "tolerance", "prompt_text",
        "image_original_sha256"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sft", type=Path)
    ap.add_argument("merged", type=Path)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shard-rows", type=int, default=2000)
    a = ap.parse_args()

    import datasets
    import pyarrow.parquet as pq
    sys.path.insert(0, str(a.prompts.resolve()))
    import shared_format as sf

    sft_files = sorted(glob.glob(str(a.sft / "train-*.parquet")))
    merged_files = sorted(glob.glob(str(a.merged / "*" / "*.parquet")))
    if not sft_files or not merged_files:
        raise SystemExit(f"no train-*.parquet under {a.sft} or no parquet under {a.merged}")
    wanted = set()
    for path in sft_files:
        wanted.update(pq.read_table(path, columns=["id"]).column("id").to_pylist())
    meta = {}
    for path in merged_files:
        for row in pq.read_table(path, columns=META).to_pylist():
            if row["id"] in wanted:
                if row["id"] in meta:
                    raise SystemExit(f"id {row['id']} appears twice in the merged set")
                meta[row["id"]] = row
    missing = wanted - set(meta)
    if missing:
        raise SystemExit(f"{len(missing)} SFT rows are not in the merged set, e.g. {sorted(missing)[:3]}")

    a.out.mkdir(parents=True, exist_ok=True)
    features = datasets.Features({"id": datasets.Value("string"), "domain": datasets.Value("string"),
                                  "data_source": datasets.Value("string"), "question": datasets.Value("string"),
                                  "image": datasets.Image(), "ground_truth": datasets.Value("string"),
                                  "reward_type": datasets.Value("string"), "tolerance": datasets.Value("string")})
    shards, buf, seen = [], [], set()
    by_type, by_source, by_domain = collections.Counter(), collections.Counter(), collections.Counter()

    def flush():
        if not buf:
            return
        path = a.out / f"rl-{len(shards):05d}.parquet"
        datasets.Dataset.from_list(buf, features=features).to_parquet(str(path))
        shards.append({"path": path.name, "rows": len(buf), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        buf.clear()

    for path in sft_files:
        # decode=False: the image bytes go through untouched (the SFT builder checked them against the Vero sha256)
        table = datasets.Dataset.from_parquet(path).cast_column("image", datasets.Image(decode=False))
        for row in table:
            if row["id"] in seen:
                raise SystemExit(f"duplicate id {row['id']} in the SFT parquet")
            seen.add(row["id"])
            m = meta[row["id"]]
            if not m["prompt_text"].endswith(VERO_SUFFIX):
                raise SystemExit(f"{row['id']}: prompt without the Vero suffix")
            question = m["prompt_text"][:-len(VERO_SUFFIX)].strip()
            rendered = sf.render([{"type": "image"}, {"type": "text", "text": question}])
            if rendered != row["prompt"]:
                raise SystemExit(f"{row['id']}: the RL prompt differs from the SFT parquet's prompt")
            if m["reward_type"] not in REWARD_TYPES:
                raise SystemExit(f"{row['id']}: reward type {m['reward_type']!r} has no grader in rl/vero_grading.py")
            if not row["image"].get("bytes"):
                raise SystemExit(f"{row['id']}: the SFT parquet row has no image bytes")
            # The label belongs to this image: the export records the image its ground truth was graded on.
            if hashlib.sha256(row["image"]["bytes"]).hexdigest() != m["image_original_sha256"]:
                raise SystemExit(f"{row['id']}: the SFT parquet's image is not the merged export's image")
            if row["domain"] != m["domain"]:
                raise SystemExit(f"{row['id']}: domain {row['domain']!r} in the SFT parquet, {m['domain']!r} in the export")
            buf.append({"id": row["id"], "domain": m["domain"], "data_source": m["data_source"], "question": question,
                        "image": {"bytes": row["image"]["bytes"], "path": None}, "ground_truth": str(m["ground_truth"]),
                        "reward_type": m["reward_type"], "tolerance": None if m["tolerance"] is None else str(m["tolerance"])})
            by_type[m["reward_type"]] += 1
            by_source[m["data_source"]] += 1
            by_domain[m["domain"]] += 1
            if len(buf) >= a.shard_rows:
                flush()
    flush()

    report = {"rows": sum(s["rows"] for s in shards), "sft_rows": len(wanted), "by_reward_type": dict(by_type),
              "by_source": dict(by_source), "by_domain": dict(by_domain),
              "system_prompt_sha256": hashlib.sha256(sf.SYSTEM.encode()).hexdigest(),
              "sft_shards": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sft_files},
              "shards": shards}
    if report["rows"] != len(wanted):
        raise SystemExit(f"wrote {report['rows']} rows for {len(wanted)} SFT rows")
    (a.out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("shards", "sft_shards")} | {"shards": len(shards)},
                     sort_keys=True))


if __name__ == "__main__":
    main()
