"""Build refs.json.gz, the small reference file the stage-1 source survey (survey_sources.py) checks candidates against.

Runs on the controller from local files only (no network). Holds:
  tests    AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500 problems + answers (eval/benchmarks.jsonl)
  dev      the hard-math dev panels, MATH-L5-dev + AIME-hist-dev (eval/devset/benchmarks.jsonl)
  s60k     problem keys of the 60K SFT set (data/openr1-math-sft-gemma-16384-seed0/selection.parquet)
  s26k     problem keys of the 26K SFT set (~/e4b-sft-data/train-index.jsonl.gz, 25,909 rows, SHA-256 checked; the
           index controller/itsft.py and lencap.py use)
  rl       problem keys of the 26K RL split; heldout: the 500 held-out problems (rl_rows / heldout_rows: texts and
           answers, for build_set.py). Both are OpenR1 default problems listed
           by sha256(problem)[:16] (data/openr1-math-sft-60k-exclusions/), mapped to texts via
           data/openr1-default-problems/default-problems.parquet
  chars_per_token  the 60K set's response chars per Gemma token, to turn the 16,384-token cap into a chars estimate
A problem key is survey_sources.key(): sha1 of the NFKC-normalized, lowercased, whitespace-collapsed text (exact
matches only; rewordings are stage 2's job).

    python3 experiments/gemma4-e4b/openr1-sftrl/bigsft/build_refs.py OUT.json.gz
"""
import argparse
import os
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
from survey_sources import key  # noqa: E402


INDEX_26K = Path(os.environ.get("E4B_26K_INDEX", Path.home() / "e4b-sft-data" / "train-index.jsonl.gz"))
INDEX_26K_SHA = "b5f698b6fa831427dd51c33c399a2e12805e510b45650121945938b8a3aba1ee"
ROWS_26K = 25909


def keys_26k(path=INDEX_26K):
  data = Path(path).read_bytes()
  assert hashlib.sha256(data).hexdigest() == INDEX_26K_SHA, f"{path} is not the pinned 26K index"
  rows = [json.loads(l) for l in gzip.decompress(data).decode().splitlines() if l.strip()]
  assert len(rows) == ROWS_26K and all(r.get("problem") for r in rows), f"26K index: {len(rows)} rows"
  return sorted({key(r["problem"]) for r in rows})


def bench(path):
  rows = [json.loads(l) for l in open(path)]
  return [dict(id=r["problem_id"], source=r["source"], problem=r["problem"], answer=str(r["answer"])) for r in rows]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  args = ap.parse_args()
  sel = pq.read_table(REPO / "data/openr1-math-sft-gemma-16384-seed0/selection.parquet",
                      columns=["problem", "target", "response_tokens"]).to_pylist()
  default = pq.read_table(REPO / "data/openr1-default-problems/default-problems.parquet",
                          columns=["problem", "problem_id", "answer"]).to_pylist()
  by_id = {r["problem_id"]: r["problem"] for r in default}
  ans_id = {r["problem_id"]: str(r["answer"] or "") for r in default}
  for r in default[:1000]:
    assert hashlib.sha256(r["problem"].encode()).hexdigest()[:16] == r["problem_id"], "problem_id is not sha256[:16]"
  excl = REPO / "data/openr1-math-sft-60k-exclusions"
  ids = {name: (excl / f"{name}-problems.txt").read_text().split() for name in ("rl", "heldout")}
  missing = {n: sum(i not in by_id for i in v) for n, v in ids.items()}
  assert not any(missing.values()), f"exclusion ids without a default-split text: {missing}"
  chars = sum(len(r["target"]) for r in sel)
  toks = sum(r["response_tokens"] for r in sel)
  refs = dict(
      tests=bench(EXP / "eval/benchmarks.jsonl"),
      dev=bench(EXP / "eval/devset/benchmarks.jsonl"),
      s60k=sorted({key(r["problem"]) for r in sel}),
      s26k=keys_26k(),
      rl=sorted({key(by_id[i]) for i in ids["rl"]}),
      heldout=sorted({key(by_id[i]) for i in ids["heldout"]}),
      chars_per_token=chars / toks,
      # texts + answers, for the stage-2 build's near-duplicate matcher (build_set.py)
      rl_rows=[dict(problem=by_id[i], answer=ans_id[i]) for i in ids["rl"]],
      heldout_rows=[dict(problem=by_id[i], answer=ans_id[i]) for i in ids["heldout"]],
  )
  with gzip.open(args.out, "wt") as f:
    json.dump(refs, f)
  print(json.dumps({k: (len(v) if isinstance(v, list) else round(v, 3)) for k, v in refs.items()}))


if __name__ == "__main__":
  main()
