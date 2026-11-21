"""eval/benchmarks.jsonl matches eval/protocol.json (AIME 2026, MATH-500, GSM8K-Platinum). Run: python -I -m pytest -q tests"""
import collections, hashlib, json
from pathlib import Path

EVAL = Path(__file__).resolve().parents[2] / "eval"
P = json.loads((EVAL / "protocol.json").read_text())
RAW = (EVAL / "benchmarks.jsonl").read_bytes()
ROWS = [json.loads(line) for line in RAW.decode().splitlines()]


def test_file_is_the_one_the_protocol_pins():
  assert hashlib.sha256(RAW).hexdigest() == P["benchmarks_sha256"]


def test_counts_samples_and_ids():
  by = collections.Counter(r["source"] for r in ROWS)
  assert list(by) == P["benchmark_order"]
  for name, b in P["benchmarks"].items():
    assert by[name] == b["problems"]
    assert {r["n"] for r in ROWS if r["source"] == name} == {b["n"]}
  assert [r["idx"] for r in ROWS] == list(range(len(ROWS)))
  assert len({r["problem_id"] for r in ROWS}) == len(ROWS)
  assert all(r["problem"].strip() and r["answer"].strip() for r in ROWS)
  assert "n" not in P["sampling"]   # per benchmark now


def test_every_chunk_holds_every_benchmark():
  for c in range(P["chunks"]):
    assert {r["source"] for r in ROWS if r["idx"] % P["chunks"] == c} == set(P["benchmark_order"])
