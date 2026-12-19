"""Tests of dev_score.py and vero_chart_reward.py (the chart copy of Vero's grader). No network.

    uv run --offline --no-project --with 'math-verify[antlr4_9_3]==0.9.0' --with pyarrow --with jinja2 \\
      --with langdetect --with nltk --with numpy --with pillow python -m unittest test_dev_score -v      (from this folder)

langdetect, nltk, numpy and Pillow are only for the comparison with the vendored vero_reward package itself (skipped
without them, or without the package's folder). The teacher-trace check needs runs/chart-sft/dev-rows.parquet.
"""
import ast
import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True                           # no __pycache__ beside the vendored package or this folder
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = HERE.parents[3]
PROMPTS = REPO / "data" / "prompts"
VERO_CODE = Path(os.environ.get("VERO_REWARD_DIR",
                                Path.home() / "jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/code"))
DEV_ROWS = EXP / "runs/chart-sft/dev-rows.parquet"
for p in (str(HERE), str(PROMPTS), str(EXP / "data")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import dev_score
    import shared_format as sf
    import vero_chart_reward as vero
    HAVE = True
except ImportError as e:   # math-verify, sympy, jinja2 or pyarrow missing
    HAVE, WHY = False, str(e)


def top_level(path):
    """{name: source text} of the top-level functions and single-name assignments of a Python file."""
    src = Path(path).read_text()
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.get_source_segment(src, node)
    return out


def completion(answer_text, think="I read the bars from the chart.", eos=True):
    return f"{think}</think>\n<answer>\n{answer_text}\n</answer>" + ("<eos>" if eos else "")


def boxed(ans):
    return f"The answer is \\boxed{{{ans}}}"


class CopyMatchesSourceTest(unittest.TestCase):
    """Every definition vero_chart_reward.py says it copied unchanged is the source's text."""

    def test_definitions_are_verbatim(self):
        source_dir = VERO_CODE / "vero_reward"
        if not source_dir.is_dir():
            self.skipTest(f"no vendored vero_reward at {source_dir}")
        copy = top_level(HERE / "vero_chart_reward.py")
        tree = ast.parse((HERE / "vero_chart_reward.py").read_text())
        consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                  and n.targets[0].id in ("COPIED", "SOURCE_SHA256")}
        for fname, names in consts["COPIED"].items():
            path = source_dir / fname
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), consts["SOURCE_SHA256"][fname], fname)
            source = top_level(path)
            for name in names:
                self.assertEqual(copy[name], source[name], f"{fname}: {name}")
        manifest = json.loads((VERO_CODE / "manifest.json").read_text())["vero_reward"]
        self.assertTrue(manifest["commit"].startswith("025ca3c"))
        for fname, sha in consts["SOURCE_SHA256"].items():
            self.assertEqual(manifest["files"][f"vero_reward/{fname}"], sha)


@unittest.skipUnless(HAVE, "needs math-verify, sympy, jinja2 and pyarrow")
class GradeTest(unittest.TestCase):
    def g(self, text, gt, rt, tol=None):
        return dev_score.grade(text, gt, rt, tol, sf, vero)

    def test_numeric_with_tolerance(self):
        self.assertTrue(self.g(completion(boxed("1.1")), "1.12", "numeric", "0.05")["correct"])     # 1.8% off
        self.assertTrue(self.g(completion(boxed("1.17")), "1.12", "numeric", "0.05")["correct"])    # 4.5% off
        self.assertFalse(self.g(completion(boxed("1.18")), "1.12", "numeric", "0.05")["correct"])   # 5.4% off
        self.assertFalse(self.g(completion(boxed("1.1")), "1.12", "numeric", None)["correct"])      # no tolerance

    def test_numeric_exact(self):
        for ans in ("42", "42.0", "\\frac{84}{2}"):
            self.assertTrue(self.g(completion(boxed(ans)), "42", "numeric")["correct"], ans)
        for ans in ("41", "42.001", "forty-two"):
            self.assertFalse(self.g(completion(boxed(ans)), "42", "numeric")["correct"], ans)

    def test_string_match(self):
        for ans in ("\\text{Analysis Type}", "analysis type", "The Analysis Type"):
            g = self.g(completion(boxed(ans)), "analysis type", "string_match")
            self.assertEqual((g["correct"], g["valid"]), (True, True), ans)
        self.assertFalse(self.g(completion(boxed("Analysis")), "analysis type", "string_match")["correct"])

    def test_multiple_choice(self):
        for ans in ("C", "c", "(C)"):
            self.assertTrue(self.g(completion(boxed(ans)), "C", "multiple_choice")["correct"], ans)
        for ans in ("B", "C. 42"):
            self.assertFalse(self.g(completion(boxed(ans)), "C", "multiple_choice")["correct"], ans)

    def test_format_cases(self):
        # truncated after </think>: the answer still counts, the format does not
        g = self.g(completion(boxed("42"), eos=False), "42", "numeric")
        self.assertEqual((g["correct"], g["valid"]), (True, False))
        # truncated inside the reasoning: no </think>, so the last box anywhere is graded
        g = self.g("Let me guess \\boxed{42} first, then check", "42", "numeric")
        self.assertEqual((g["correct"], g["valid"], g["predicted"]), (True, False, "42"))
        g = self.g("Reading the chart and still reading", "42", "numeric")
        self.assertEqual((g["correct"], g["valid"], g["predicted"]), (False, False, None))
        # two boxes in the answer: invalid format, the last box is graded
        g = self.g(completion("first \\boxed{41} then \\boxed{42}"), "42", "numeric")
        self.assertEqual((g["correct"], g["valid"], g["reason"]), (True, False, "several boxes in the answer"))
        # no <answer> tags: invalid; the last box after </think> is graded
        g = self.g("Reading.</think>\nSo \\boxed{42}<eos>", "42", "numeric")
        self.assertEqual((g["correct"], g["valid"]), (True, False))
        # a box in the reasoning only, an empty box in the answer: nothing to grade
        g = self.g(completion("\\boxed{}", think="maybe \\boxed{42}"), "42", "numeric")
        self.assertEqual((g["correct"], g["valid"], g["reason"]), (False, False, "empty \\boxed{}"))
        # in format and wrong
        g = self.g(completion(boxed("41")), "42", "numeric")
        self.assertEqual((g["correct"], g["valid"], g["reason"]), (False, True, "ok"))

    def test_partial_credit_is_wrong(self):
        with mock.patch.object(vero, "acc_reward", return_value=0.5):
            g = self.g(completion(boxed("1 2 3")), "1 3 2", "numeric")
        self.assertEqual((g["correct"], g["accuracy"]), (False, 0.5))

    def test_other_reward_types_are_refused(self):
        for rt in ("number_list", "web_action", "grounding", None):
            with self.assertRaises(ValueError):
                self.g(completion(boxed("1")), "1", rt)


@unittest.skipUnless(HAVE, "needs math-verify, sympy, jinja2 and pyarrow")
class MainTest(unittest.TestCase):
    ROWS = [  # (id, source, reward type, ground truth, tolerance, completion, finish_reason, tokens, ended_with_eos)
        ("n-tol", "evochart", "numeric", "1.12", "0.05", completion(boxed("1.1")), "stop", 100, True),
        ("n-exact", "evochart", "numeric", "42", None, completion(boxed("41")), "stop", 200, True),
        ("s-ok", "ecd_vqa", "string_match", "analysis type", None, completion(boxed("\\text{Analysis Type}")), "stop", 300, True),
        ("mc-ok", "arxivqa_formatted", "multiple_choice", "C", None, completion(boxed("(C)")), "stop", 400, None),
        ("trunc", "arxivqa_formatted", "multiple_choice", "B", None, "I think \\boxed{B} but let me", "length", 4096, False),
        ("no-eos", "ecd_vqa", "string_match", "dashed", None, completion(boxed("dashed"), eos=False), "stop", 50, False),
        ("eos-text-only", "ecd_vqa", "numeric", "7", None, completion(boxed("7")), "stop", 60, False),
        ("bad-format", "evochart", "numeric", "3", None, "Reading.</think>\nSo \\boxed{3}<eos>", "stop", 70, True),
    ]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dev = self.root / "dev-rows.parquet"
        pq.write_table(pa.Table.from_pylist([
            {"id": r[0], "data_source": r[1], "reward_type": r[2], "ground_truth": r[3], "tolerance": r[4],
             "prompt_text": "q", "target": "t"} for r in self.ROWS]), self.dev)

    def tearDown(self):
        self.tmp.cleanup()

    def write_completions(self, rows, name="completions.jsonl"):
        path = self.root / name
        lines = []
        for r in rows:
            c = {"id": r[0], "text": r[5], "finish_reason": r[6], "completion_tokens": r[7]}
            if r[8] is not None:
                c["ended_with_eos"] = r[8]
            lines.append(json.dumps(c))
        path.write_text("\n".join(lines) + "\n")
        return path

    def run_main(self, completions, scored_name="scored.jsonl", extra=()):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = dev_score.main([str(self.dev), str(completions), str(self.root / scored_name), "--prompts", str(PROMPTS),
                                   *extra])
        return code, out.getvalue()

    def test_end_to_end(self):
        comp = self.write_completions(list(reversed(self.ROWS)))          # any order
        code, out = self.run_main(comp, extra=["--summary", str(self.root / "summary.json")])
        self.assertEqual(code, 0)
        s = json.loads(out)
        self.assertEqual(out.count("\n"), 1)
        self.assertEqual(json.loads((self.root / "summary.json").read_text()), s)
        # correct: n-tol, s-ok, mc-ok, trunc (B before the cut), no-eos, eos-text-only, bad-format = 7
        # valid: n-tol, n-exact, s-ok, mc-ok (no ended_with_eos recorded: text rule) = 4
        self.assertEqual((s["rows"], s["correct"], s["format_valid"], s["correct_and_valid"], s["truncated"]), (8, 7, 4, 3, 1))
        self.assertAlmostEqual(s["mean_completion_tokens"], sum(r[7] for r in self.ROWS) / 8)
        self.assertAlmostEqual(s["accuracy"], 7 / 8)
        self.assertAlmostEqual(s["accuracy_se"], ((7 / 8) * (1 / 8) / 8) ** 0.5)
        self.assertAlmostEqual(s["mean_reward"], (0.8 * 7 + 0.2 * 4) / 8)
        self.assertEqual(s["partial_credit"], 0)
        self.assertEqual((s["eos_token_recorded"], s["eos_token_text_disagree"]), (7, 1))   # eos-text-only
        self.assertEqual({k: (v["rows"], v["correct"], v["format_valid"]) for k, v in s["by_source"].items()},
                         {"evochart": (3, 2, 2), "ecd_vqa": (3, 3, 1), "arxivqa_formatted": (2, 2, 1)})
        self.assertEqual({k: (v["rows"], v["correct"]) for k, v in s["by_reward_type"].items()},
                         {"numeric": (4, 3), "string_match": (2, 2), "multiple_choice": (2, 2)})
        self.assertEqual(s["dev_rows_sha256"], hashlib.sha256(self.dev.read_bytes()).hexdigest())
        self.assertEqual(s["grader"]["vero_commit"], vero.SOURCE_COMMIT)

        rows = [json.loads(line) for line in (self.root / "scored.jsonl").read_text().splitlines()]
        self.assertEqual([r["id"] for r in rows], [r[0] for r in self.ROWS])             # dev order
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(by_id["eos-text-only"]["format_reason"], "last token is not <eos>")
        self.assertEqual((by_id["trunc"]["truncated"], by_id["trunc"]["correct"], by_id["trunc"]["format_valid"]),
                         (True, True, False))
        self.assertEqual(by_id["no-eos"]["format_reason"], "no <eos> at the end (truncated or stopped elsewhere)")
        self.assertEqual(by_id["n-tol"]["predicted"], "1.1")
        self.assertEqual(by_id["bad-format"]["format_valid"], False)

        # never overwrites
        with self.assertRaises(SystemExit):
            self.run_main(comp)

    def test_refusals(self):
        cases = {
            "missing": (self.ROWS[:-1], "1 missing"),
            "extra": (self.ROWS + [("zzz",) + self.ROWS[0][1:]], "1 not in the dev set"),
            "twice": (self.ROWS + self.ROWS[:1], "appears twice"),
        }
        for i, (name, (rows, msg)) in enumerate(cases.items()):
            with self.assertRaises(SystemExit) as e:
                self.run_main(self.write_completions(rows, f"{name}.jsonl"), f"s{i}.jsonl")
            self.assertIn(msg, str(e.exception), name)
        bad = self.root / "bad.jsonl"
        for i, line in enumerate(['{"id": "n-tol", "text": "x", "completion_tokens": 3}',            # no finish_reason
                                  '{"id": "n-tol", "text": 5, "finish_reason": "stop", "completion_tokens": 3}',
                                  '{"id": "n-tol", "text": "x", "finish_reason": "stop", "completion_tokens": true}',
                                  '{"id": "n-tol", "text": "x", "finish_reason": "stop", "completion_tokens": 3, '
                                  '"ended_with_eos": "yes"}', 'not json']):
            bad.write_text(line + "\n")
            with self.assertRaises(SystemExit):
                self.run_main(bad, f"b{i}.jsonl")
        pq.write_table(pa.Table.from_pylist([{"id": "w", "data_source": "x", "reward_type": "web_action",
                                              "ground_truth": "{}", "tolerance": None}]), self.dev)
        with self.assertRaises(SystemExit) as e:
            self.run_main(self.write_completions([("w", "x", "web_action", "{}", None, "t", "stop", 1, None)], "w.jsonl"),
                          "w-scored.jsonl")
        self.assertIn("web_action", str(e.exception))

    def test_bad_dev_rows_are_refused(self):
        for i, (gt, tol, msg) in enumerate([(None, None, "ground_truth"), ("  ", None, "ground_truth"),
                                            ("42", "inf", "tolerance"), ("42", "-0.1", "tolerance"),
                                            ("42", "abc", "tolerance"), ("42", "nan", "tolerance"),
                                            ("42", True, "tolerance")]):
            pq.write_table(pa.Table.from_pylist([{"id": "r", "data_source": "x", "reward_type": "numeric",
                                                  "ground_truth": gt, "tolerance": tol}]), self.dev)
            comp = self.write_completions([("r", "x", "numeric", gt, tol, completion(boxed("21")), "stop", 1, True)],
                                          f"r{i}.jsonl")
            with self.assertRaises(SystemExit) as e:
                self.run_main(comp, f"r{i}-scored.jsonl")
            self.assertIn(msg, str(e.exception), (gt, tol))

    def test_length_with_eos_text(self):
        """finish_reason "length" with a text that ends in <eos>: counted truncated, and the token rule decides the
        format credit."""
        pq.write_table(pa.Table.from_pylist([
            {"id": f"r{i}", "data_source": "x", "reward_type": "numeric", "ground_truth": "42", "tolerance": None}
            for i in range(3)]), self.dev)
        comp = self.write_completions([("r0", "x", "numeric", "42", None, completion(boxed("42")), "length", 9, True),
                                       ("r1", "x", "numeric", "42", None, completion(boxed("42")), "length", 9, None),
                                       ("r2", "x", "numeric", "42", None, completion(boxed("42")), "length", 9, False)])
        code, out = self.run_main(comp)
        s = json.loads(out)
        self.assertEqual((code, s["truncated"], s["correct"], s["format_valid"]), (0, 3, 3, 2))


@unittest.skipUnless(HAVE, "needs math-verify, sympy, jinja2 and pyarrow")
class MatchesVendoredPackageTest(unittest.TestCase):
    """acc_reward of the chart copy against the vendored package's, on hand-made answers and on the dev rows' teacher
    answers."""

    def setUp(self):
        if not (VERO_CODE / "vero_reward").is_dir():
            self.skipTest(f"no vendored vero_reward at {VERO_CODE}")
        sys.dont_write_bytecode = True                   # never write __pycache__ into the trace run's folder
        sys.path.insert(0, str(VERO_CODE))
        try:
            self.pkg = importlib.import_module("vero_reward.math_verify_reward_type_boxed")
        except ImportError as e:
            self.skipTest(f"vero_reward's imports are not installed: {e}")
        finally:
            sys.path.remove(str(VERO_CODE))

    def test_same_scores(self):
        cases = [("\\boxed{1.1}", "1.12", "numeric", "0.05"), ("\\boxed{1.18}", "1.12", "numeric", "0.05"),
                 ("\\boxed{42.0}", "42", "numeric", None), ("\\boxed{\\frac{84}{2}}", "42", "numeric", None),
                 ("\\boxed{41}", "42", "numeric", None), ("\\boxed{1,234}", "1234", "numeric", None),
                 ("\\boxed{\\text{Analysis Type}}", "analysis type", "string_match", None),
                 ("\\boxed{Analysis}", "analysis type", "string_match", None), ("\\boxed{(C)}", "C", "multiple_choice", None),
                 ("\\boxed{B}", "C", "multiple_choice", None), ("\\boxed[C]", "C", "multiple_choice", None),
                 ("no box at all", "C", "multiple_choice", None), ("\\boxed{}", "4", "numeric", None)]
        if DEV_ROWS.is_file():
            for r in pq.read_table(DEV_ROWS).to_pylist():
                cases.append(("\\boxed{" + (sf.boxed_contents(r["target"].split("</think>")[-1]) or [""])[-1] + "}",
                              r["ground_truth"], r["reward_type"], r["tolerance"]))
        with contextlib.redirect_stdout(io.StringIO()):
            for text, gt, rt, tol in cases:
                info = {"reward_type": rt, "tolerance": tol}
                self.assertEqual(vero.acc_reward(text, gt, extra_info=info), self.pkg.acc_reward(text, gt, extra_info=info),
                                 (text, gt, rt, tol))
        self.assertGreaterEqual(len(cases), 13 + (1000 if DEV_ROWS.is_file() else 0))


@unittest.skipUnless(HAVE and DEV_ROWS.is_file(), "needs math-verify, jinja2, pyarrow and runs/chart-sft/dev-rows.parquet")
class TeacherTracesTest(unittest.TestCase):
    """The dev rows' own teacher traces, rewritten into the shared format as the SFT data builder does, are scored
    correct: each was kept because Vero gave it 1.0."""

    def test_teacher_targets_score_correct(self):
        import build_sft_parquet  # pylint: disable=import-outside-toplevel
        dev = pq.read_table(DEV_ROWS).to_pylist()
        comps, skipped = [], 0
        for r in dev:
            reason, target = build_sft_parquet.rewrite_target(r["target"], sf)
            if target is None:
                skipped += 1
                comps.append({"id": r["id"], "text": r["target"], "finish_reason": "stop", "completion_tokens": 1})
                continue
            comps.append({"id": r["id"], "text": target + sf.EOS, "finish_reason": "stop", "completion_tokens": 1,
                          "ended_with_eos": True})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.jsonl"
            path.write_text("".join(json.dumps(c) + "\n" for c in comps))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                dev_score.main([str(DEV_ROWS), str(path), str(Path(tmp) / "s.jsonl"), "--prompts", str(PROMPTS)])
            s = json.loads(out.getvalue())
            rows = [json.loads(line) for line in (Path(tmp) / "s.jsonl").read_text().splitlines()]
        self.assertEqual(s["rows"], 1000)
        self.assertEqual(s["format_valid"], 1000 - skipped)
        self.assertLessEqual(skipped, 5)                              # about 0.1% have several boxes after </think>
        wrong = [(r["id"], r["predicted"], r["ground_truth"]) for r in rows if r["format_valid"] and not r["correct"]]
        self.assertEqual(wrong, [])
        self.assertEqual(s["correct_and_valid"], 1000 - skipped)


if __name__ == "__main__":
    unittest.main()
