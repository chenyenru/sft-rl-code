"""Score model completions on the chart dev set of stage 2a (pure Python, no network).

    python3 -I dev_score.py DEV_ROWS.parquet COMPLETIONS.jsonl SCORED.jsonl [--prompts DIR] [--summary SUMMARY.json]

DEV_ROWS.parquet   data/select_chart_sft.py's dev-rows.parquet (id, data_source, reward_type, ground_truth, tolerance).
COMPLETIONS.jsonl  exactly one line per dev row, as stage 0's host/serve_run.py writes a generation:
                     id                 the dev row's id
                     text               the generated text after the prompt's "<think>\\n", decoded with special tokens
                                        kept: a completion that stopped on <eos> ends with the text "<eos>"
                     finish_reason      the engine's ("stop", "length", ...; null allowed); "length" = truncated
                     completion_tokens  number of generated tokens
                     ended_with_eos     optional: the last generated TOKEN is <eos> (serve_run.py records it). When it
                                        is false the row is not format-valid, even if its text ends with "<eos>".
SCORED.jsonl       one line per dev row with its scores (the file must not exist).
--prompts DIR      data/prompts of this repo (shared_format.py); default: the one in this checkout.
--summary PATH     also write the printed summary there (must not exist).

Each row is scored as the Vero RL reward scores it (rl/vero_grading.grade, copied below), the two parts separately:
  format_valid  shared_format.parse(text, "boxed"): <think>...</think><answer>... exactly one \\boxed{} ...</answer>,
                then <eos> with nothing but whitespace before it.
  correct       the answer is the \\boxed{} inside <answer> when the format is valid, otherwise the last \\boxed{}
                after the last </think>, or in the whole text if there is no </think> (shared_format.extract_answer).
                It goes to Vero's grader for the row's reward type (vero_chart_reward.acc_reward: numeric with the
                row's tolerance, string_match, multiple_choice) against ground_truth. Only Vero's full score of 1.0
                counts as correct: partial credit is wrong, the rule the teacher traces were selected by.
  truncated     finish_reason "length". Counted on its own: a completion cut at the limit has no <eos> and so fails
                the format check, but a truncated one can still be correct. A text that does end in "<eos>" keeps its
                format credit whatever finish_reason says (the token rule above decides, as in stage 0's scorer).
Dev rows must have a non-empty ground_truth and a tolerance that is null or a finite number >= 0.
Prints one JSON line: totals (correct, format_valid, correct_and_valid, truncated, mean completion tokens, accuracy
with its binomial standard error, the mean RL reward 0.8 * correct + 0.2 * format_valid) and the same per data_source
and per reward type. Vero's own timeout messages go to stderr.
"""
import argparse
import collections
import contextlib
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPTS = HERE.parents[3] / "data" / "prompts"
REQUIRED = {"id": str, "text": str, "completion_tokens": int}
CORRECT_WEIGHT, FORMAT_WEIGHT = 0.8, 0.2       # shared_format.CORRECT_WEIGHT / FORMAT_WEIGHT


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_modules(prompts):
    """(shared_format, vero_chart_reward), imported from PROMPTS_DIR and this folder."""
    for p in (str(HERE), str(Path(prompts).resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)
    import shared_format  # pylint: disable=import-outside-toplevel,import-error
    import vero_chart_reward  # pylint: disable=import-outside-toplevel,import-error
    return shared_format, vero_chart_reward


def grade(completion, ground_truth, reward_type, tolerance, sf, vero):
    """Copied from rl/vero_grading.grade (this experiment's RL reward), with the answer spec passed as arguments and
    the chart copy of Vero's acc_reward. Returns a dict."""
    if reward_type not in vero.CHART_REWARD_TYPES:
        raise ValueError(f"reward type {reward_type!r} is not one of {vero.CHART_REWARD_TYPES}")
    parsed = sf.parse(completion, "boxed", sf.EOS)
    predicted = sf.extract_answer(completion, sf.EOS)
    accuracy = 0.0
    if predicted is not None and predicted.strip():
        extra_info = {"reward_type": reward_type, "tolerance": tolerance}
        # acc_reward takes the last \boxed{} of the text it is given; hand it exactly the answer chosen above.
        accuracy = float(vero.acc_reward("\\boxed{" + predicted + "}", str(ground_truth), extra_info=extra_info))
    return dict(correct=accuracy >= 1.0, valid=parsed.valid, reason=parsed.reason, predicted=predicted, accuracy=accuracy)


def check_dev_row(r):
    """Raise SystemExit unless the dev row's gold answer and tolerance are usable: a null ground_truth would be graded
    as the text "None", and a tolerance of "inf" would accept any number."""
    if not isinstance(r["id"], str) or not isinstance(r["data_source"], str) or not r["data_source"]:
        raise SystemExit(f"dev row {r['id']!r}: id or data_source missing")
    if not isinstance(r["ground_truth"], str) or not r["ground_truth"].strip():
        raise SystemExit(f"dev row {r['id']}: empty or missing ground_truth")
    tol = r["tolerance"]
    if tol is not None:
        value = float("nan")
        if isinstance(tol, (str, int, float)) and not isinstance(tol, bool):
            try:
                value = float(tol)
            except ValueError:
                pass
        if not (math.isfinite(value) and value >= 0):
            raise SystemExit(f"dev row {r['id']}: tolerance {tol!r} is not a finite number >= 0")


def check_completion(c, line_no):
    if not isinstance(c, dict):
        raise SystemExit(f"completions line {line_no}: not a JSON object")
    for key, kind in REQUIRED.items():
        if not isinstance(c.get(key), kind) or isinstance(c.get(key), bool):
            raise SystemExit(f"completions line {line_no}: {key!r} missing or not {kind.__name__}")
    if c["completion_tokens"] < 0:
        raise SystemExit(f"completions line {line_no}: negative completion_tokens")
    if "finish_reason" not in c or not (c["finish_reason"] is None or isinstance(c["finish_reason"], str)):
        raise SystemExit(f"completions line {line_no}: 'finish_reason' missing or not a string / null")
    if "ended_with_eos" in c and not isinstance(c["ended_with_eos"], bool):
        raise SystemExit(f"completions line {line_no}: 'ended_with_eos' is not true / false")


def score_rows(dev, completions, sf, vero):
    """Per-row results in dev order. dev: dicts with id, data_source, reward_type, ground_truth, tolerance;
    completions: {id: completion dict}."""
    out = []
    for row in dev:
        c = completions[row["id"]]
        g = grade(c["text"], row["ground_truth"], row["reward_type"], row["tolerance"], sf, vero)
        eos_token = c.get("ended_with_eos")
        valid = g["valid"] and eos_token is not False
        reason = g["reason"] if eos_token is not False or not g["valid"] else "last token is not <eos>"
        out.append(dict(id=row["id"], data_source=row["data_source"], reward_type=row["reward_type"],
                        ground_truth=row["ground_truth"], tolerance=row["tolerance"], predicted=g["predicted"],
                        accuracy=g["accuracy"], correct=g["correct"], format_valid=valid, format_reason=reason,
                        correct_and_valid=g["correct"] and valid, truncated=c["finish_reason"] == "length",
                        finish_reason=c["finish_reason"], completion_tokens=c["completion_tokens"],
                        ended_with_eos=eos_token, text_ends_eos=c["text"].endswith(sf.EOS)))
    return out


def counts(rows):
    n = len(rows)
    total = lambda k: sum(1 for r in rows if r[k])  # noqa: E731
    correct = total("correct")
    acc = correct / n if n else None
    return dict(rows=n, correct=correct, format_valid=total("format_valid"), correct_and_valid=total("correct_and_valid"),
                truncated=total("truncated"), partial_credit=sum(1 for r in rows if 0.0 < r["accuracy"] < 1.0),
                mean_completion_tokens=sum(r["completion_tokens"] for r in rows) / n if n else None,
                accuracy=acc, accuracy_se=math.sqrt(acc * (1 - acc) / n) if n else None,
                mean_reward=(CORRECT_WEIGHT * correct + FORMAT_WEIGHT * total("format_valid")) / n if n else None)


def summarize(scored):
    """Totals, the same per data_source and per reward type, and how many rows recorded ended_with_eos and how many
    of those disagree with the text (a text decoded without special tokens, or "<eos>" spelled out in plain text)."""
    by = lambda key: {k: counts([r for r in scored if r[key] == k]) for k in sorted({r[key] for r in scored})}  # noqa: E731
    recorded = [r for r in scored if r["ended_with_eos"] is not None]
    return counts(scored) | {"by_source": by("data_source"), "by_reward_type": by("reward_type"),
                             "eos_token_recorded": len(recorded),
                             "eos_token_text_disagree": sum(1 for r in recorded if r["ended_with_eos"] != r["text_ends_eos"])}


def write_new(path, text):
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dev_rows", type=Path)
    ap.add_argument("completions", type=Path)
    ap.add_argument("scored", type=Path)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--summary", type=Path, default=None)
    a = ap.parse_args(argv)
    for p in (a.scored, a.summary):
        if p is not None and p.exists():
            raise SystemExit(f"{p} already exists: refusing to overwrite")

    import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
    sf, vero = load_modules(a.prompts)
    dev = pq.read_table(a.dev_rows, columns=["id", "data_source", "reward_type", "ground_truth", "tolerance"]).to_pylist()
    for r in dev:
        check_dev_row(r)
    ids = [r["id"] for r in dev]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate ids in the dev rows")
    bad = sorted({str(r["reward_type"]) for r in dev} - set(vero.CHART_REWARD_TYPES))
    if bad:
        raise SystemExit(f"dev rows with reward types this scorer does not grade: {bad}")
    completions = {}
    with open(a.completions, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"completions line {line_no}: not JSON ({e})") from None
            check_completion(c, line_no)
            if c["id"] in completions:
                raise SystemExit(f"completions line {line_no}: id {c['id']!r} appears twice")
            completions[c["id"]] = c
    missing, extra = sorted(set(ids) - set(completions)), sorted(set(completions) - set(ids))
    if missing or extra:
        raise SystemExit(f"completions do not match the dev rows: {len(missing)} missing (e.g. {missing[:3]}), "
                         f"{len(extra)} not in the dev set (e.g. {extra[:3]})")

    with contextlib.redirect_stdout(sys.stderr):          # Vero's grader prints its timeouts
        scored = score_rows(dev, completions, sf, vero)
    summary = summarize(scored) | {
        "dev_rows_sha256": file_sha256(a.dev_rows), "completions_sha256": file_sha256(a.completions),
        "grader": {"vero_commit": vero.SOURCE_COMMIT, "vero_chart_reward_sha256": file_sha256(Path(vero.__file__)),
                   "dev_score_sha256": file_sha256(Path(__file__)),
                   "shared_format_sha256": file_sha256(Path(sf.__file__))}}
    write_new(a.scored, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in scored))
    line = json.dumps(summary, sort_keys=True)
    if a.summary is not None:
        write_new(a.summary, line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
