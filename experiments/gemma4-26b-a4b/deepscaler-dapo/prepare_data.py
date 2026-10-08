"""Build the DAPO training parquet from the pinned DeepScaleR-Preview release.

Downloads deepscaler.json at a fixed revision (public, no credential), drops the
rows with an empty answer, and writes index/problem/answer to a parquet file.
Both the download and the output are checked against the hashes in config.yaml.
The output hash was recorded with pyarrow 25.0.1; another pyarrow version may
write different bytes for the same rows.

    python prepare_data.py --out data/
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

REPO = "agentica-org/DeepScaleR-Preview-Dataset"
REVISION = "b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29"
RAW_SHA256 = "4e9e7b18248d982b4498a54a6bdb37b1bb653cf5f77bc309fa67a6c2533c8ba4"
PARQUET_SHA256 = "780fc576df22b6ea0e02189ab2e83b8e8c067de65ab3114610a88059acd4b159"


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)

  raw = args.out / "deepscaler.json"
  if not raw.exists():
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/deepscaler.json"
    urllib.request.urlretrieve(url, raw)
  if sha256(raw) != RAW_SHA256:
    raise ValueError(f"{raw} does not match the pinned revision")

  rows = [
      dict(index=i, problem=x["problem"], answer=x["answer"])
      for i, x in enumerate(json.loads(raw.read_text()))
      if x["answer"].strip()
  ]
  table = pa.table({k: [r[k] for r in rows] for k in ("index", "problem", "answer")})
  out = args.out / "deepscaler-train.parquet"
  pq.write_table(table, out)
  digest = sha256(out)
  if digest != PARQUET_SHA256:
    raise ValueError(f"{out} sha256 {digest} differs from the recorded {PARQUET_SHA256}")
  print(f"{len(rows)} rows -> {out} ({digest})")


if __name__ == "__main__":
  main()
