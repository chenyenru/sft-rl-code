"""Build an SFT-only selection from both pinned OpenR1-Math splits.

The cutoff is 16,384 Gemma tokens for the per-problem median correct-trace
length by default. Format and Gemma budgets are applied to each candidate
trace. The final sample preserves the eligible pool's source proportions.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys
import tempfile
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
PROMPTS = HERE.parents[2] / "data" / "prompts"
sys.path.insert(0, str(PROMPTS / "math"))
from selection import DataSelector, LIGHT_COLUMNS, fmt

DATASET = "open-r1/OpenR1-Math-220k"
REVISION = "e4e141ec9dea9f8326f4d347be56105859b2bd68"
MODEL = "google/gemma-4-E4B"
MODEL_REVISION = "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"
SHARDS = [f"{split}-{index:05d}-of-00010.parquet"
          for split in ("default", "extended") for index in range(10)]
DEFAULT_CUTOFF = 24_254
DEFAULT_GEMMA_CUTOFF = 16_384
MAX_RESPONSE = 16_384
MAX_TOTAL = 17_408
CLOSING_MATH = re.compile(r'(?:\s|\$|\\[)\]])*\Z')


def box_bounds(answer, content):
    match = fmt.BOXED.search(answer)
    return match.start(), match.end() + len(content) + 1


def ends_with_box(parsed):
    if not parsed.valid:
        return False
    _, end = box_bounds(parsed.answer, parsed.result)
    return CLOSING_MATH.fullmatch(parsed.answer[end:]) is not None


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(text):
    # Retain math symbols, capitalization and punctuation.
    return " ".join(unicodedata.normalize("NFC", text).split())


@dataclass
class Problem:
    source: str
    lengths: list[int] = field(default_factory=list)
    token_lengths: list[int] = field(default_factory=list)
    answers: set[str] = field(default_factory=set)
    formatted: bool = False
    fits: bool = False
    reserved: bool = False


def exclusions(files):
    texts, ids = set(), set()
    for path in files:
        if path.suffix == ".txt":
            ids.update(line.strip() for line in path.read_text().splitlines() if line.strip())
            continue
        if path.suffix == ".parquet":
            rows = pq.read_table(path, columns=["problem"]).to_pylist()
        else:
            rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
        for row in rows:
            texts.add(normalize(row["problem"]))
    return texts, ids


def fit_candidates(tokenizer, candidates):
    prompts = [fmt.render(row["problem"]) for _, _, row in candidates]
    responses = [row["target"] + fmt.EOS for _, _, row in candidates]
    encode = lambda texts: tokenizer.encode_batch(texts, add_special_tokens=False)
    prompt_ids = encode(prompts)
    response_ids = encode(responses)
    full_ids = encode([prompt + response for prompt, response in zip(prompts, responses)])
    for (key, rank, row), p, r, f in zip(candidates, prompt_ids, response_ids, full_ids):
        if (len(r.ids) <= MAX_RESPONSE and len(f.ids) <= MAX_TOTAL
                and f.ids == p.ids + r.ids and f.ids[0] == fmt.BOS_ID
                and f.ids[-1] == fmt.EOS_ID and f.ids.count(fmt.BOS_ID) == 1
                and f.ids.count(fmt.EOS_ID) == 1):
            yield key, rank, row | {"response_tokens": len(r.ids), "total_tokens": len(f.ids)}


def scan_batch(rows, problems, tokenizer, selector, reserved, seed, use_tokens=False, aime=None,
               strict_final_box=False):
    texts, ids = reserved
    candidates = []
    token_inputs = []
    for row in rows:
        is_word_problem = row["question_type"] == "math-word-problem" and bool(row["problem"])
        # Match the historical AIME anchor's row grouping and percentile rule.
        is_aime = (aime is not None and row["source"] == "amc_aime"
                   and row["question_type"] != "MCQ"
                   and re.fullmatch(r"\s*[0-9]{1,3}\s*", str(row["answer"] or "")))
        if not (is_word_problem or is_aime):
            continue
        correct = [(i, generation) for i, generation in enumerate(row["generations"] or [])
                   if generation and selector._labelOk(row, i)]
        if is_aime and correct:
            char_median = median(len(generation) for _, generation in correct)
            aime_tokens = []
            aime.append((char_median, aime_tokens))
        else:
            aime_tokens = None
        text = row["problem"]
        problem = None
        if is_word_problem:
            key = normalize(text)
            problem = problems.setdefault(key, Problem(row["source"]))
            problem.reserved |= key in texts or sha(text)[:16] in ids
        for index, generation in correct:
            if use_tokens:
                token_inputs.append((generation, problem, aime_tokens))
            if problem is None:
                continue
            problem.lengths.append(len(generation))
            problem.answers.add(normalize(str(row["answer"] or "")))
            if problem.reserved:
                continue
            _, target = selector._formatOk(generation)
            if target is None:
                continue
            if strict_final_box and not ends_with_box(fmt.parse(target + fmt.EOS)):
                continue
            problem.formatted = True
            record = {name: row[name] for name in ("uuid", "problem", "answer", "source")}
            record.update(trace_index=index, target=target)
            rank = sha(f"trace:{seed}:{key}:{target}:{row['uuid']}:{index}")
            candidates.append((key, rank, record))
    if token_inputs:
        encoded = tokenizer.encode_batch_fast(
            [generation for generation, _, _ in token_inputs], add_special_tokens=False)
        for (_, problem, aime_tokens), encoding in zip(token_inputs, encoded):
            length = len(encoding)
            if problem is not None:
                problem.token_lengths.append(length)
            if aime_tokens is not None:
                aime_tokens.append(length)
    for key, rank, record in fit_candidates(tokenizer, candidates):
        problems[key].fits = True
        yield key, rank, json.dumps(record, ensure_ascii=False)


def candidate_pool(problems, cutoff, use_tokens=False, cutoff_stage="within_aime_p75"):
    stages = defaultdict(Counter)
    eligible = defaultdict(list)
    for key, p in problems.items():
        stages["unique_word_problems"][p.source] += 1
        if not p.lengths:
            continue
        stages["correct_complete"][p.source] += 1
        if median(p.token_lengths if use_tokens else p.lengths) > cutoff:
            continue
        stages[cutoff_stage][p.source] += 1
        if p.reserved:
            continue
        stages["after_eval_and_reserved_exclusions"][p.source] += 1
        if len(p.answers) != 1 or not next(iter(p.answers)):
            continue
        stages["nonempty_consistent_gold"][p.source] += 1
        if p.formatted:
            stages["shared_format"][p.source] += 1
        if p.fits:
            stages["eligible"][p.source] += 1
            eligible[p.source].append(key)
    return stages, eligible


def sample(eligible, count, seed):
    total = sum(map(len, eligible.values()))
    allocations = {src: divmod(count * len(keys), total) for src, keys in eligible.items()}
    quota = {src: whole for src, (whole, _) in allocations.items()}
    for src in sorted(allocations, key=lambda s: (-allocations[s][1], s))[:count - sum(quota.values())]:
        quota[src] += 1
    chosen = [
        key for src, keys in eligible.items()
        for key in sorted(keys, key=lambda q: sha(f"sample:{seed}:{q}"))[:quota[src]]
    ]
    return sorted(chosen, key=lambda q: sha(f"order:{seed}:{q}")), quota


def write_dataset(out, database, selected, problems, use_tokens=False):
    schema = pa.schema([
        ("uuid", pa.string()), ("problem", pa.string()), ("answer", pa.string()),
        ("source", pa.string()), ("trace_index", pa.int64()), ("target", pa.string()),
        ("response_tokens", pa.int64()), ("total_tokens", pa.int64()),
        ("median_correct_trace_chars", pa.float64()),
    ])
    if use_tokens:
        schema = schema.append(pa.field("median_correct_trace_gemma_tokens", pa.float64()))
    sft = out / "sft"
    sft.mkdir()
    with (sft / "train.jsonl").open("w") as train, (sft / "problems.txt").open("w") as ids, \
            pq.ParquetWriter(out / "selection.parquet", schema) as writer:
        for offset in range(0, len(selected), 512):
            records = []
            for key in selected[offset:offset + 512]:
                result = database.execute("SELECT record FROM traces WHERE problem = ?", (key,)).fetchone()
                record = json.loads(result[0])
                record["source"] = problems[key].source
                record["median_correct_trace_chars"] = median(problems[key].lengths)
                if use_tokens:
                    record["median_correct_trace_gemma_tokens"] = median(problems[key].token_lengths)
                records.append(record)
                train.write(json.dumps({"messages": fmt.messages(record["problem"], record["target"])},
                                       ensure_ascii=False) + "\n")
                ids.write(sha(record["problem"])[:16] + "\n")
            writer.write_table(pa.Table.from_pylist(records, schema=schema))


def breakdown(counts):
    total = sum(counts.values())
    return {"total": total, "by_source": {
        src: {"problems": count, "percent": round(100 * count / total, 4)}
        for src, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])) if count
    }}


def build(args, out):
    benchmark_files = [HERE / "eval" / "benchmarks.jsonl", *args.exclude_problems]
    reserved = exclusions(benchmark_files)
    tokenizer_path = args.tokenizer or Path(hf_hub_download(MODEL, "tokenizer.json", revision=MODEL_REVISION))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # Use the existing format and correctness checks without resolving its default-only inputs.
    selector = DataSelector.__new__(DataSelector)
    fs = HfFileSystem() if not args.shards else None
    problems = {}
    use_tokens = args.cutoff_chars is None
    aime = [] if args.aime_p75 else None
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        database = sqlite3.connect(Path(scratch) / "traces.sqlite")
        try:
            database.execute("CREATE TABLE traces (problem TEXT PRIMARY KEY, rank TEXT, record TEXT)")
            for name in SHARDS:
                if args.shards:
                    path = args.shards / name
                    if not path.exists():
                        path = args.shards / "all" / name
                    stream = path.open("rb")
                else:
                    stream = fs.open(f"datasets/{DATASET}@{REVISION}/all/{name}", "rb")
                with stream, database:
                    for batch in pq.ParquetFile(stream).iter_batches(
                            batch_size=64, columns=[*LIGHT_COLUMNS, "generations"], use_threads=False):
                        database.executemany(
                            "INSERT INTO traces VALUES (?, ?, ?) ON CONFLICT(problem) DO UPDATE "
                            "SET rank = excluded.rank, record = excluded.record WHERE excluded.rank < traces.rank",
                            scan_batch(batch.to_pylist(), problems, tokenizer, selector, reserved, args.seed,
                                       use_tokens=use_tokens, aime=aime, strict_final_box=args.strict_final_box),
                        )
                print(f"Scanned {name}: {len(problems):,} unique word problems so far", flush=True)

            calibration = None
            cutoff = args.cutoff_gemma_tokens if use_tokens else args.cutoff_chars
            if args.aime_p75:
                if not aime:
                    raise ValueError("No correct, complete AIME anchor traces found")
                index = 3 * len(aime) // 4
                anchor_chars = sorted(chars for chars, _ in aime)
                anchor_tokens = sorted(median(tokens) for _, tokens in aime)
                if anchor_chars[index] != DEFAULT_CUTOFF:
                    raise ValueError(f"AIME character p75 did not reproduce: {anchor_chars[index]}")
                cutoff = anchor_tokens[index]
                calibration = {
                    "rows": len(aime), "correct_complete_traces": sum(len(tokens) for _, tokens in aime),
                    "p75_chars": anchor_chars[index], "p75_gemma_tokens": cutoff,
                    "tokenization": "Raw generation text with add_special_tokens=False",
                }
                print(f"AIME p75: {cutoff:g} Gemma tokens ({len(aime):,} anchor rows)", flush=True)
            cutoff_stage = "within_gemma_token_cutoff" if use_tokens and not args.aime_p75 else "within_aime_p75"
            stages, eligible = candidate_pool(problems, cutoff, use_tokens, cutoff_stage)
            eligible_total = sum(map(len, eligible.values()))
            requested = eligible_total if args.all_eligible else args.size
            summary = {
                "dataset": DATASET, "revision": REVISION, "shards": SHARDS,
                "model": MODEL, "model_revision": MODEL_REVISION, "tokenizer_sha256": file_sha(tokenizer_path),
                "requested": requested, "seed": args.seed,
                "max_response_tokens": MAX_RESPONSE, "max_total_tokens": MAX_TOTAL,
                "exclusions": {str(p): file_sha(p) for p in benchmark_files},
                "stages": {stage: breakdown(counts) for stage, counts in stages.items()},
            }
            if args.strict_final_box:
                summary["strict_final_box"] = True
            if use_tokens:
                summary["cutoff_gemma_tokens"] = cutoff
                summary["difficulty_tokenization"] = "Raw generation text with add_special_tokens=False"
                if calibration is not None:
                    summary["aime_calibration"] = calibration
            else:
                summary["cutoff_chars"] = cutoff
            sufficient = 0 < requested <= eligible_total
            if sufficient:
                selected, quota = sample(eligible, requested, args.seed)
                write_dataset(out, database, selected, problems, use_tokens)
                summary["selected"] = breakdown(quota)
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            return summary, sufficient
        finally:
            database.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New destination directory")
    parser.add_argument("--shards", type=Path, help="Directory containing both splits' original Parquet files")
    parser.add_argument("--tokenizer", type=Path, help="Local Gemma E4B tokenizer.json")
    parser.add_argument("--exclude-problems", type=Path, action="append", default=[],
                        help="Additional reserved problems as JSONL/Parquet, or one existing problem ID per line")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--size", type=int, default=60_000)
    size.add_argument("--all-eligible", action="store_true", help="Write one trace for every eligible problem")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strict-final-box", action="store_true",
                        help="Require the box to end the answer, allowing closing math delimiters")
    cutoff = parser.add_mutually_exclusive_group()
    cutoff.add_argument("--cutoff-chars", type=int, help="Use a character cutoff for historical builds")
    cutoff.add_argument("--cutoff-gemma-tokens", type=int, default=DEFAULT_GEMMA_CUTOFF,
                        help="Maximum median raw trace length in Gemma tokens (default: %(default)s)")
    cutoff.add_argument("--gemma-token-cutoff", dest="aime_p75", action="store_true",
                        help="Use the historical AIME p75 in Gemma tokens")
    args = parser.parse_args()
    difficulty_cutoff = args.cutoff_gemma_tokens if args.cutoff_chars is None else args.cutoff_chars
    if args.size <= 0 or difficulty_cutoff <= 0 or args.out.exists():
        parser.error("Provide a new output directory and positive size and cutoff.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "dataset"
        out.mkdir()
        summary, sufficient = build(args, out)
        out.rename(args.out)
    print(json.dumps(summary, indent=2))
    if not sufficient:
        sys.exit("Fewer eligible problems than requested. Wrote the filter counts only.")


if __name__ == "__main__":
    main()
