"""Tests of build_sft_parquet.py: the --num-shards and --exclude-test flags, the unchanged default path, and the chart
caps (1,280 prompt + 4,096 response tokens) on real chart rows. No network: the Vero image fetch is served from local
parquet files through a stand-in for huggingface_hub.HfFileSystem.

    uv run --offline --no-project --with 'tokenizers>=0.22' --with pyarrow --with jinja2 --with datasets --with pillow \\
      python -m unittest test_build_sft_parquet -v          (from this folder)

Tests that need what is not installed or not on this machine skip: datasets + Pillow (image builds), the Gemma 4 26B
tokenizer, the merged trace set, and the stage-0 builder copy (the byte-identity check).
"""
import collections
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True                           # no __pycache__ beside the builder copies this loads
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EXP = HERE.parent
REPO = HERE.parents[3]
PROMPTS = REPO / "data" / "prompts"
BUILDER = HERE / "build_sft_parquet.py"
GEMMA_TOKENIZER = Path(os.environ.get(
    "GEMMA4_26B_TOKENIZER", Path.home() / "jobman-controller/experiments/gemma4-26b-gsm8k-20260911/model-assets/tokenizer.json"))
MERGED = Path(os.environ.get(
    "VERO_TRACES_MERGED", Path.home() / "jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged"))
# The builder as stage 0 stages it (before --num-shards / --exclude-test existed): kept beside the chart-sft run, and
# inside each stage-0 run's staged tar.
STAGE0_BUILDER_SHA256 = "fd3bdc8a40c1e098d2e9f0ff937298a2db0b7cd267e2abd76efc94d76ecac676"
VERO_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
REPO_ID, REVISION = "zlab-princeton/Vero-600k", "a7ee5f0e"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
    HAVE_BASE = True
except ImportError:
    HAVE_BASE = False
try:
    import datasets  # noqa: F401  pylint: disable=unused-import
    import huggingface_hub  # noqa: F401  pylint: disable=unused-import
    import PIL  # noqa: F401  pylint: disable=unused-import
    HAVE_IMAGES = True
except ImportError:
    HAVE_IMAGES = False

_counter = itertools.count()


def load_builder(path=BUILDER):
    spec = importlib.util.spec_from_file_location(f"bsp_{next(_counter)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage0_builder(tmp):
    """Path of the stage-0 builder (sha256 STAGE0_BUILDER_SHA256), or None when no copy is on this machine."""
    copy = EXP / "runs/chart-sft/build_sft_parquet.stage0-original.py"
    if copy.is_file() and hashlib.sha256(copy.read_bytes()).hexdigest() == STAGE0_BUILDER_SHA256:
        return copy
    for tar in sorted((EXP / "runs/stage0").glob("*/stage/s0-files-*.tar")):
        with tarfile.open(tar) as t:
            try:
                data = t.extractfile("build_sft_parquet.py").read()
            except KeyError:
                continue
        if hashlib.sha256(data).hexdigest() == STAGE0_BUILDER_SHA256:
            out = Path(tmp) / "stage0_build_sft_parquet.py"
            out.write_bytes(data)
            return out
    return None


def fake_tokenizer(path):
    """A word-level tokenizer with Gemma 4's special ids: one token per whitespace-separated word."""
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<|image|>": 258880}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in ("<eos>", "<bos>", "<|image|>")])
    tok.save(str(path))
    return path


def png(i):
    """A valid 3x2 RGB PNG whose colour (and so bytes) depends on i; written by hand, so Pillow is not needed."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    w, h = 3, 2
    scan = b"".join(b"\x00" + bytes([i % 256, (i // 256) % 256, 7]) * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(scan)) + chunk(b"IEND", b""))


def target(answer, words=5, extra=""):
    return f"<think>\n{' '.join(['step'] * words)}\n</think>\n\nSo the answer is \\boxed{{{answer}}}{extra}"


class Fixture:
    """Rows over two Vero files, with the image of each row in a local stand-in for that Vero shard."""

    def __init__(self, root, n=40, bad=(), long_response=(), long_question=()):
        self.root = Path(root)
        self.rows, self.images = [], {}
        files = ["chart_ocr-alpha/train-00000-of-00001.parquet", "chart_ocr-beta/train-00000-of-00001.parquet"]
        per_file = {f: 0 for f in files}
        for i in range(n):
            f = files[i % 2]
            raw = png(i)
            question = f"What is the value of bar {i} in the chart?"
            if i in long_question:
                question += " " + " ".join(["more"] * 60)
            tgt = target(i, words=200 if i in long_response else 5)
            if i in bad:
                tgt = target(i, extra=" or \\boxed{0}")          # two boxes after </think>: invalid format
            row = {"id": f"row-{i:03d}", "domain": "chart_ocr", "config": "chart_ocr-" + f.split("/")[0][10:],
                   "data_source": "alpha" if i % 2 == 0 else "beta", "reward_type": "numeric", "ground_truth": str(i),
                   "tolerance": None, "prompt_text": question + VERO_SUFFIX, "target": tgt, "vero_repo": REPO_ID,
                   "vero_revision": REVISION, "vero_file": f, "vero_row": per_file[f],
                   "image_original_sha256": hashlib.sha256(raw).hexdigest(), "completion_tokens": 10}
            per_file[f] += 1
            self.rows.append(row)
            self.images[row["id"]] = raw
        self.rows_path = self.root / "rows.parquet"
        order = sorted(self.rows, key=lambda r: r["id"], reverse=True)   # neither file order nor sha256 order
        pq.write_table(pa.Table.from_pylist(order), self.rows_path)
        for f in files:
            recs = [{"id": r["id"], "image": {"bytes": self.images[r["id"]], "path": None}}
                    for r in sorted(self.rows, key=lambda r: r["vero_row"]) if r["vero_file"] == f]
            path = self.root / "vero" / f
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(recs), path, row_group_size=3)   # several row groups per file

    def sorted_rows(self):
        return sorted(self.rows, key=lambda r: (r["vero_file"], r["vero_row"]))


class FakeHfFileSystem:
    """HfFileSystem(token=False).open("datasets/{repo}@{rev}/{file}") served from ROOT/vero/{file}."""
    root = None

    def __init__(self, token=None):
        assert token is False, "the builder must never send a token"

    def open(self, path, block_size=None):  # pylint: disable=unused-argument
        prefix = f"datasets/{REPO_ID}@{REVISION}/"
        assert path.startswith(prefix), path
        return open(self.root / "vero" / path[len(prefix):], "rb")


def run(builder, argv, vero_root=None, fetched=None):
    """(exit code, stdout) of builder.main() in this process; images come from vero_root (None: --text-only). The ids
    whose image is fetched are appended to `fetched`, in fetch order, when it is a list."""
    module = load_builder(builder)
    if fetched is not None:
        original = module.vero_image

        def spy(row, fs, cache):
            fetched.append(row["id"])
            return original(row, fs, cache)
        module.vero_image = spy
    out = io.StringIO()
    patch = contextlib.nullcontext()
    if vero_root is not None:
        FakeHfFileSystem.root = Path(vero_root)
        patch = mock.patch("huggingface_hub.HfFileSystem", FakeHfFileSystem)
    with mock.patch.object(sys, "argv", ["build_sft_parquet.py", *map(str, argv)]), contextlib.redirect_stdout(out), patch:
        try:
            module.main()
            code = 0
        except SystemExit as e:
            code = e.code
    return code, out.getvalue()


def shard_ids(out_dir, report):
    return [pq.read_table(out_dir / s["path"], columns=["id"]).column("id").to_pylist() for s in report["shards"]]


@unittest.skipUnless(HAVE_BASE, "needs pyarrow, tokenizers and jinja2")
class NormalizeQuestionTest(unittest.TestCase):
    def test_suffix_case_punctuation_and_whitespace(self):
        bsp = load_builder()
        want = "what is the value of 2019 in the uk"
        for q in ["What is the value of 2019 in the U.K.?" + VERO_SUFFIX, "  what is the VALUE of 2019,\n in the UK ?",
                  "What is the value of 2019 in the U.K.? Please reason step by step, and put your final answer "
                  "within \\boxed{}.", "What is the value of “2019” in the UK…"]:
            self.assertEqual(bsp.normalize_question(q), want, q)
        self.assertNotEqual(bsp.normalize_question("What is the value of 2018 in the UK?"), want)
        self.assertEqual(bsp.normalize_question("?!"), "")
        # the suffix is removed as whole words only
        self.assertEqual(bsp.normalize_question("Displease reason step by step, and put your final answer within \\boxed{}."),
                         "displease reason step by step and put your final answer within boxed")
        self.assertEqual(bsp.normalize_question("Please reason step by step, and put your final answer within \\boxed{}."), "")


@unittest.skipUnless(HAVE_BASE, "needs pyarrow, tokenizers and jinja2")
class TextOnlyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tok = fake_tokenizer(self.root / "tok.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_caps_drop_and_count(self):
        fx = Fixture(self.root, n=12, bad={3}, long_response={5}, long_question={7})
        bsp, tok = load_builder(), Tokenizer.from_file(str(self.tok))
        sys.path.insert(0, str(PROMPTS))
        import shared_format as sf  # pylint: disable=import-outside-toplevel
        ids = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731
        ok = [bsp.text_example(r, sf, ids, 10**6, 10**6)[1] for r in fx.rows if r["id"] != "row-003"]
        p_cap = max(e["n_prompt"] for e in ok) - 1            # only the long question is over this
        r_cap = max(e["n_response"] for e in ok) - 1          # only the long response is over this
        self.assertEqual(sum(e["n_prompt"] > p_cap or e["n_response"] > r_cap for e in ok), 2)
        out = self.root / "out"
        code, line = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, out, "--text-only",
                                   "--max-prompt-tokens", p_cap, "--max-response-tokens", r_cap])
        self.assertEqual(code, 0, line)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["rows_out"], 9)
        self.assertEqual(report["dropped"], {"target: several boxes in the answer": 1, "prompt over the token cap": 1,
                                             "response over the token cap": 1})
        self.assertLessEqual(report["max_prompt_tokens"], p_cap)
        self.assertLessEqual(report["max_response_tokens"], r_cap)
        self.assertEqual(report["shards"], [])
        self.assertNotIn("num_shards", report)
        self.assertNotIn("exclude_test", report)
        self.assertEqual(json.loads(line), {k: v for k, v in report.items() if k != "shards"} | {"shards": 0})

    def test_num_shards_text_only(self):
        fx = Fixture(self.root, n=40, bad={1, 2, 3})
        out = self.root / "out"
        code, line = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, out, "--text-only", "--num-shards", 16])
        self.assertEqual(code, 0, line)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual((report["rows_out"], report["num_shards"], report["rows_per_shard"]), (32, 16, 2))
        self.assertEqual(report["dropped"], {"target: several boxes in the answer": 3, "trimmed for equal shards": 5})
        self.assertEqual(sum(report["kept_by_source"].values()), 32)

    def test_num_shards_refusals(self):
        fx = Fixture(self.root, n=20)
        cases = [(["--num-shards", 8], "multiple of 16"), (["--num-shards", 0], "multiple of 16"),
                 (["--num-shards", 16, "--shard-rows", 5], "exclude each other")]
        for i, (flags, msg) in enumerate(cases):
            code, _ = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, self.root / f"out{i}", "--text-only", *flags])
            self.assertIsInstance(code, str, flags)
            self.assertIn(msg, code)
            self.assertFalse((self.root / f"out{i}").exists(), flags)         # refused before taking the directory

    def test_fewer_survivors_than_shards(self):
        fx = Fixture(self.root, n=20, bad={0})
        out = self.root / "out"
        code, line = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, out, "--text-only", "--num-shards", 32])
        self.assertEqual(code, 2)                                             # like a --min-rows shortfall
        report = json.loads((out / "report.json").read_text())
        self.assertEqual((report["rows_out"], report["rows_per_shard"], report["shards"]), (0, 0, []))
        self.assertEqual(report["dropped"], {"target: several boxes in the answer": 1, "trimmed for equal shards": 19})
        self.assertEqual(json.loads(line)["rows_out"], 0)

    def test_exclude_test_text_only(self):
        fx = Fixture(self.root, n=10)
        test = self.root / "test.parquet"
        pq.write_table(pa.Table.from_pylist([
            {"question": "unrelated question", "answer": "1", "type": "human_test",
             "image": {"bytes": fx.images["row-002"], "path": None}},
            {"question": "WHAT is the value of bar 4, in the chart", "answer": "4", "type": "augmented_test",
             "image": {"bytes": png(999), "path": None}}]), test)
        out = self.root / "out"
        code, line = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, out, "--text-only", "--exclude-test", test])
        self.assertEqual(code, 0, line)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["rows_out"], 8)
        self.assertEqual(report["dropped"], {"matches the test set": 2})
        ex = report["exclude_test"]
        self.assertEqual((ex["matched_image"], ex["matched_question"], ex["matched_both"], ex["rows_dropped"]), (1, 1, 0, 2))
        self.assertEqual((ex["rows"], ex["unique_images"], ex["unique_questions"]), (2, 2, 2))

    def test_exclude_test_needs_image_bytes(self):
        fx = Fixture(self.root, n=4)
        test = self.root / "test.parquet"
        pq.write_table(pa.Table.from_pylist([{"question": "q", "image": {"bytes": None, "path": "x.png"}}]), test)
        code, _ = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, self.root / "out", "--text-only", "--exclude-test", test])
        self.assertIn("no image bytes", str(code))


@unittest.skipUnless(HAVE_BASE and HAVE_IMAGES, "needs pyarrow, tokenizers, jinja2, datasets and Pillow")
class ImageBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tok = fake_tokenizer(self.root / "tok.json")
        os.environ["HF_DATASETS_CACHE"] = str(self.root / "hf-datasets-cache")
        datasets.disable_progress_bars()

    def tearDown(self):
        self.tmp.cleanup()

    def test_num_shards_equal_and_in_order(self):
        fx = Fixture(self.root, n=40, bad={4, 9, 30})
        out, fetched = self.root / "out", []
        code, line = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, out, "--num-shards", 16], vero_root=self.root,
                         fetched=fetched)
        self.assertEqual(code, 0, line)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual((report["rows_out"], report["num_shards"], report["rows_per_shard"]), (32, 16, 2))
        self.assertEqual(report["dropped"]["trimmed for equal shards"], 5)
        self.assertEqual([s["path"] for s in report["shards"]], [f"train-{i:05d}.parquet" for i in range(16)])
        self.assertEqual({s["rows"] for s in report["shards"]}, {2})
        # shards: the survivors ranked by sha256(id), the last 5 trimmed, shard s = ranks 2s and 2s+1 in that order
        survivors = [r["id"] for r in fx.rows if r["id"] not in ("row-004", "row-009", "row-030")]
        ranked = sorted(survivors, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        self.assertEqual(shard_ids(out, report), [ranked[2 * s:2 * s + 2] for s in range(16)])
        # images fetched once each, file by file in row order
        order = {r["id"]: (r["vero_file"], r["vero_row"]) for r in fx.rows}
        self.assertEqual(fetched, sorted(ranked[:32], key=order.get))
        self.assertEqual([sum(d.values()) for d in report["shard_sources"]], [2] * 16)
        self.assertNotIn("shard_sources", json.loads(line))                    # report.json only
        by_id = {r["id"]: r["data_source"] for r in fx.rows}
        self.assertEqual(report["shard_sources"],
                         [dict(sorted(collections.Counter(by_id[i] for i in ranked[2 * s:2 * s + 2]).items()))
                          for s in range(16)])
        t = pq.read_table(out / "train-00003.parquet").to_pylist()
        self.assertEqual(t[0]["image"]["bytes"], fx.images[t[0]["id"]])
        self.assertTrue(t[0]["response"].endswith("</answer><eos>"))
        self.assertEqual(sorted(p.name for p in out.glob("train-*.parquet")), [s["path"] for s in report["shards"]])

    def test_fewer_survivors_than_shards_fetches_no_image(self):
        fx = Fixture(self.root, n=20, bad={0})
        out = self.root / "out"
        with mock.patch.object(FakeHfFileSystem, "open", side_effect=AssertionError("no image may be fetched")):
            code, line = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, out, "--num-shards", 32], vero_root=self.root)
        self.assertEqual(code, 2, line)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual((report["rows_out"], report["shards"], report["dropped"]["trimmed for equal shards"]), (0, [], 19))
        self.assertEqual(sorted(p.name for p in out.iterdir()), [".build.lock", "report.json"])

    def test_exclude_test_drops_matching_rows(self):
        fx = Fixture(self.root, n=10)
        test = self.root / "test.parquet"
        pq.write_table(pa.Table.from_pylist([
            {"question": "Totally different?", "answer": "a", "type": "human_test",
             "image": {"bytes": fx.images["row-001"], "path": None}},                         # image match
            {"question": "what is the VALUE of bar 6 in the chart", "answer": "b", "type": "human_test",
             "image": {"bytes": png(500), "path": None}},                                     # question match
            {"question": "What is the value of bar 8 in the chart?", "answer": "c", "type": "augmented_test",
             "image": {"bytes": fx.images["row-008"], "path": None}}]), test)                 # both
        out = self.root / "out"
        code, line = run(BUILDER, [fx.rows_path, PROMPTS, self.tok, out, "--exclude-test", test], vero_root=self.root)
        self.assertEqual(code, 0, line)
        report = json.loads((out / "report.json").read_text())
        ex = report["exclude_test"]
        self.assertEqual((ex["matched_image"], ex["matched_question"], ex["matched_both"], ex["rows_dropped"]), (2, 2, 1, 3))
        self.assertEqual(report["dropped"], {"matches the test set": 3})
        ids = {i for s in shard_ids(out, report) for i in s}
        self.assertEqual(len(ids), 7)
        self.assertFalse(ids & {"row-001", "row-006", "row-008"})
        self.assertEqual(ex["sha256"], hashlib.sha256(test.read_bytes()).hexdigest())

    def test_default_path_is_byte_identical_to_stage0_builder(self):
        old = stage0_builder(self.root)
        if old is None:
            self.skipTest("no copy of the stage-0 builder on this machine")
        fx = Fixture(self.root, n=23, bad={2}, long_response={11})
        cases = [(["--shard-rows", 4], True), ([], True), (["--max-response-tokens", 100], True),
                 (["--max-prompt-tokens", 3072, "--max-response-tokens", 16384, "--min-rows", 640], True),
                 (["--text-only", "--max-prompt-tokens", 3072, "--max-response-tokens", 16384], False)]
        for case, (flags, images) in enumerate(cases):
            results = []
            for name, builder in (("old", old), ("new", BUILDER)):
                out = self.root / f"{name}-{case}"
                code, line = run(builder, [fx.rows_path, PROMPTS, self.tok, out, *flags],
                                 vero_root=self.root if images else None)
                files = {p.name: p.read_bytes() for p in sorted(out.iterdir())}
                results.append((code, line, files))
            self.assertEqual(results[0], results[1], flags)
            self.assertIn("report.json", results[0][2])
            self.assertEqual("train-00000.parquet" in results[0][2], images, flags)

    def test_gate_call_that_succeeds_is_byte_identical(self):
        """The stage-0 gate's exact flags on enough rows to pass --min-rows 640 (exit 0, one shard)."""
        old = stage0_builder(self.root)
        if old is None:
            self.skipTest("no copy of the stage-0 builder on this machine")
        fx = Fixture(self.root, n=660, bad={7, 300})
        flags = ["--max-prompt-tokens", 3072, "--max-response-tokens", 16384, "--min-rows", 640]
        results = []
        for name, builder in (("old", old), ("new", BUILDER)):
            out = self.root / name
            code, line = run(builder, [fx.rows_path, PROMPTS, self.tok, out, *flags], vero_root=self.root)
            results.append((code, line, {p.name: p.read_bytes() for p in sorted(out.iterdir())}))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0][0], 0)
        self.assertEqual(json.loads(results[0][1])["rows_out"], 658)
        self.assertEqual(sorted(results[0][2]), [".build.lock", "report.json", "train-00000.parquet"])


@unittest.skipUnless(HAVE_BASE and GEMMA_TOKENIZER.is_file() and (MERGED / "chart_ocr").is_dir(),
                     "needs the Gemma 4 26B tokenizer (tokenizers >= 0.22) and the merged trace set")
class RealChartRowsTest(unittest.TestCase):
    """--text-only on a sample of real chart rows at the stage-2a caps, through the command line, and every kept row's
    token counts recomputed here."""
    P_CAP, R_CAP = 1280, 4096

    def test_chart_caps(self):
        import select_chart_sft  # pylint: disable=import-outside-toplevel
        rows = []
        for path in sorted((MERGED / "chart_ocr").glob("*.parquet")):
            rows += pq.read_table(path, columns=select_chart_sft.COLUMNS).to_pylist()
        key = lambda r: hashlib.sha256(r["id"].encode()).hexdigest()  # noqa: E731
        sample = {}
        for source in sorted({r["data_source"] for r in rows}):
            for r in sorted((r for r in rows if r["data_source"] == source), key=key)[:20]:
                sample[r["id"]] = r
        for r in sorted(rows, key=lambda r: len(r["prompt_text"]))[-5:] + sorted(rows, key=lambda r: r["completion_tokens"])[-5:]:
            sample[r["id"]] = r                                   # the longest prompts and responses too
        with tempfile.TemporaryDirectory() as tmp:
            rows_path, out = Path(tmp) / "rows.parquet", Path(tmp) / "out"
            pq.write_table(pa.Table.from_pylist(list(sample.values())), rows_path)
            proc = subprocess.run([sys.executable, "-I", str(BUILDER), str(rows_path), str(PROMPTS), str(GEMMA_TOKENIZER),
                                   str(out), "--text-only", "--max-prompt-tokens", str(self.P_CAP),
                                   "--max-response-tokens", str(self.R_CAP)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            report = json.loads((out / "report.json").read_text())
        self.assertEqual(json.loads(proc.stdout.strip().splitlines()[-1])["rows_out"], report["rows_out"])

        bsp, tok = load_builder(), Tokenizer.from_file(str(GEMMA_TOKENIZER))
        sys.path.insert(0, str(PROMPTS))
        import shared_format as sf  # pylint: disable=import-outside-toplevel
        ids = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731
        kept, reasons = [], {}
        for r in sample.values():
            reason, ex = bsp.text_example(r, sf, ids, self.P_CAP, self.R_CAP)
            if ex is None:
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            # recount from the rendered text: one <bos>, one <|image|> (281 more tokens in MaxText), the response
            # ends with the one <eos>
            p, q = tok.encode(ex["prompt"], add_special_tokens=False).ids, tok.encode(ex["response"], add_special_tokens=False).ids
            self.assertEqual(ex["n_prompt"], len(p) + 281)
            self.assertEqual(ex["n_response"], len(q))
            self.assertEqual((p[0], p.count(2), p.count(258880), q[-1], q.count(1)), (2, 1, 1, 1, 1))
            self.assertLessEqual(ex["n_prompt"], self.P_CAP, r["id"])
            self.assertLessEqual(ex["n_response"], self.R_CAP, r["id"])
            self.assertTrue(ex["prompt"].endswith("Assistant: <think>\n") and ex["response"].endswith("</answer><eos>"))
            kept.append(ex)
        self.assertEqual(report["rows_in"], len(sample))
        self.assertEqual(report["rows_out"], len(kept))
        self.assertEqual(report["dropped"], reasons)
        self.assertEqual(report["max_prompt_tokens"], max(e["n_prompt"] for e in kept))
        self.assertEqual(report["max_response_tokens"], max(e["n_response"] for e in kept))
        self.assertEqual(report["max_total_tokens"], max(e["n_prompt"] + e["n_response"] for e in kept))
        self.assertGreaterEqual(len(kept), len(sample) - 2)       # about 0.1% fail the format check; none the caps
        self.assertFalse({k for k in reasons if "token cap" in k})


if __name__ == "__main__":
    unittest.main()
