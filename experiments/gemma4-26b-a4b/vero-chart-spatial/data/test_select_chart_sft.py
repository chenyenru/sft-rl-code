"""Tests of select_chart_sft.py (the stage-2a dev / train split of the chart rows). Local files only.

    uv run --offline --no-project --with pyarrow python -m unittest test_select_chart_sft -v      (from this folder)

The check against the real split skips when the merged trace set or runs/chart-sft/ is not on this machine.
"""
import collections
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import select_chart_sft  # noqa: E402  pylint: disable=wrong-import-position
import select_rows  # noqa: E402  pylint: disable=wrong-import-position

SCRIPT = HERE / "select_chart_sft.py"
MERGED = Path(os.environ.get(
    "VERO_TRACES_MERGED", Path.home() / "jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged"))
REAL_OUT = HERE.parent / "runs/chart-sft"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row_id):
    return hashlib.sha256(row_id.encode()).hexdigest()


def fake_rows(sizes):
    rows = []
    for source, n in sizes.items():
        for i in range(n):
            rows.append({"id": f"{source}-{i}", "domain": "chart_ocr", "config": f"chart_ocr-{source}", "data_source": source,
                         "reward_type": "numeric", "ground_truth": str(i), "tolerance": "0.05" if i % 3 == 0 else None,
                         "prompt_text": f"q{i}", "target": f"<think>\nt</think>\\boxed{{{i}}}", "vero_repo": "r",
                         "vero_revision": "v", "vero_file": f"chart_ocr-{source}/train-0.parquet", "vero_row": i,
                         "image_original_sha256": key(f"img-{source}-{i}"), "completion_tokens": i,
                         "extra_column": "dropped by the selection"})
    return rows


SCHEMA = pa.schema([(c, pa.int64() if c == "vero_row" else pa.int32() if c == "completion_tokens" else pa.string())
                    for c in list(fake_rows({"a": 1})[0])])


def write_merged(root, rows, n_files):
    d = Path(root) / "chart_ocr"
    d.mkdir(parents=True)
    for k in range(n_files):
        pq.write_table(pa.Table.from_pylist(rows[k::n_files], schema=SCHEMA), d / f"chart_ocr-{k:05d}.parquet")
    (Path(root) / "spatial_action").mkdir()                     # never read
    return Path(root)


def run(merged, out, *flags):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), str(merged), str(out), *map(str, flags)],
                          capture_output=True, text=True, check=False)


class QuotaTest(unittest.TestCase):
    def test_largest_remainder(self):
        self.assertEqual(select_chart_sft.quotas({"a": 50, "b": 30, "c": 20}, 10), {"a": 5, "b": 3, "c": 2})
        # 4 * (7, 5, 3) / 15 = 1.87, 1.33, 0.80: floors 1, 1, 0; the two left over go to a (.87) and c (.80)
        self.assertEqual(select_chart_sft.quotas({"a": 7, "b": 5, "c": 3}, 4), {"a": 2, "b": 1, "c": 1})
        # equal remainders: the source name decides
        self.assertEqual(select_chart_sft.quotas({"b": 1, "a": 1, "c": 1}, 2), {"a": 1, "b": 1, "c": 0})
        with self.assertRaises(SystemExit):
            select_chart_sft.quotas({"a": 3}, 4)

    def test_real_source_sizes(self):
        sizes = {"chartqa_difficulty": 9771, "CoSyn_400k_table": 9389, "evochart": 8671, "CoSyn_400k_chart": 7290,
                 "arxivqa_formatted": 7202, "infographic_vqa": 7176, "CoSyn_400k_diagram": 5298, "ecd_vqa": 5043,
                 "reachqa": 2908}
        self.assertEqual(select_chart_sft.quotas(sizes, 1000), {
            "chartqa_difficulty": 156, "CoSyn_400k_table": 150, "evochart": 138, "CoSyn_400k_chart": 116,
            "arxivqa_formatted": 115, "infographic_vqa": 114, "CoSyn_400k_diagram": 85, "ecd_vqa": 80, "reachqa": 46})


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = fake_rows({"a": 70, "b": 50, "c": 30})

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_and_outputs(self):
        merged = write_merged(self.root / "m1", self.rows, 3)
        out = self.root / "out1"
        proc = run(merged, out, "--dev-rows", 40)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        line = json.loads(proc.stdout)
        dev = pq.read_table(out / "dev-rows.parquet")
        train = pq.read_table(out / "train-rows.parquet")
        want_columns = select_rows.COLUMNS[:6] + ["tolerance"] + select_rows.COLUMNS[6:]
        self.assertEqual(dev.column_names, want_columns)
        self.assertEqual(train.column_names, want_columns)
        dev, train = dev.to_pylist(), train.to_pylist()
        quotas = select_chart_sft.quotas({"a": 70, "b": 50, "c": 30}, 40)
        self.assertEqual(dict(collections.Counter(r["data_source"] for r in dev)), quotas)
        for source, k in quotas.items():                         # dev = the first k of each source by sha256(id)
            first = sorted((r["id"] for r in self.rows if r["data_source"] == source), key=key)[:k]
            self.assertEqual(sorted(r["id"] for r in dev if r["data_source"] == source), sorted(first))
        self.assertEqual(len(dev) + len(train), len(self.rows))
        self.assertFalse({r["id"] for r in dev} & {r["id"] for r in train})
        self.assertEqual([r["id"] for r in train], sorted((r["id"] for r in train), key=key))
        self.assertEqual({r["tolerance"] for r in dev + train}, {"0.05", None})
        self.assertEqual(line["dev"]["sha256"], sha(out / "dev-rows.parquet"))
        self.assertEqual(line["train"]["sha256"], sha(out / "train-rows.parquet"))
        self.assertEqual((line["rows"], line["dev"]["rows"], line["train"]["rows"]), (150, 40, 110))
        self.assertEqual(line["dev"]["by_source"], quotas)

        # the same rows in another file layout give byte-identical outputs
        merged2 = write_merged(self.root / "m2", list(reversed(self.rows)), 5)
        out2 = self.root / "out2"
        self.assertEqual(run(merged2, out2, "--dev-rows", 40).returncode, 0)
        for name in ("dev-rows.parquet", "train-rows.parquet"):
            self.assertEqual(sha(out / name), sha(out2 / name), name)

        # refuses to overwrite, and leaves the outputs as they were
        before = {n: sha(out / n) for n in ("dev-rows.parquet", "train-rows.parquet")}
        proc = run(merged, out, "--dev-rows", 40)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing to overwrite", proc.stderr)
        self.assertEqual(before, {n: sha(out / n) for n in before})
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["dev-rows.parquet", "train-rows.parquet"])

    def test_refusals(self):
        dup = write_merged(self.root / "dup", self.rows + self.rows[:1], 2)
        self.assertIn("duplicate ids", run(dup, self.root / "o1").stderr)
        self.assertIn("is not in 1..150", run(write_merged(self.root / "m", self.rows, 1), self.root / "o2",
                                             "--dev-rows", 151).stderr)
        self.assertIn("no parquet", run(self.root / "nothing", self.root / "o3").stderr)
        no_source = [dict(r) for r in self.rows]
        no_source[5]["data_source"] = None
        self.assertIn("without an id or a data_source", run(write_merged(self.root / "ns", no_source, 2),
                                                            self.root / "o4").stderr)
        # a dangling link where an output goes is refused before anything is written
        out = self.root / "o5"
        out.mkdir()
        (out / "train-rows.parquet").symlink_to(self.root / "does-not-exist")
        proc = run(write_merged(self.root / "m5", self.rows, 1), out)
        self.assertIn("refusing to overwrite", proc.stderr)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["train-rows.parquet"])

    def test_failed_placement_leaves_nothing(self):
        out = self.root / "o"
        out.mkdir()
        (out / "b.parquet").write_bytes(b"already here")
        table = pa.table({"x": [1, 2]})
        with self.assertRaises(SystemExit):
            select_chart_sft.write_all_new({out / "a.parquet": table, out / "b.parquet": table})
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["b.parquet"])     # a removed again, no temporaries
        self.assertEqual((out / "b.parquet").read_bytes(), b"already here")

    def test_field_metadata_does_not_change_the_output(self):
        merged = write_merged(self.root / "m1", self.rows, 2)
        f = merged / "chart_ocr" / "chart_ocr-00000.parquet"
        t = pq.read_table(f)
        pq.write_table(t.cast(pa.schema([fld.with_metadata({"note": "x"}) for fld in t.schema],
                                        metadata={"origin": "y"})), f)
        plain = write_merged(self.root / "m2", self.rows, 2)
        for m, out in ((merged, self.root / "o1"), (plain, self.root / "o2")):
            self.assertEqual(run(m, out, "--dev-rows", 10).returncode, 0)
        for name in ("dev-rows.parquet", "train-rows.parquet"):
            self.assertEqual(sha(self.root / "o1" / name), sha(self.root / "o2" / name), name)


@unittest.skipUnless((MERGED / "chart_ocr").is_dir() and (REAL_OUT / "dev-rows.parquet").is_file()
                     and (REAL_OUT / "train-rows.parquet").is_file(),
                     "needs the merged trace set and the real split in runs/chart-sft/")
class RealSplitTest(unittest.TestCase):
    def test_reproduces_the_real_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = run(MERGED, Path(tmp) / "out")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            line = json.loads(proc.stdout)
            for name in ("dev-rows.parquet", "train-rows.parquet"):     # the rows (bytes depend on the pyarrow version)
                self.assertTrue(pq.read_table(Path(tmp) / "out" / name).equals(pq.read_table(REAL_OUT / name)), name)
        self.assertEqual((line["rows"], line["dev"]["rows"], line["train"]["rows"]), (62748, 1000, 61748))
        self.assertEqual(line["dev"]["by_source"], select_chart_sft.quotas(line["source_rows"], 1000))


if __name__ == "__main__":
    unittest.main()
