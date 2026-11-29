"""Join released Open-R1 Python traces and official Codeforces tests, then verify on CPU."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
import subprocess
import sys

from huggingface_hub import HfApi
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data/prompts"))
sys.path.insert(0, str(REPO_ROOT / "experiments/openthoughts3-test-coverage"))
import shared_format as fmt
from count_code_tests import INTERACTIVE, Shard, codeforces_text, digest, normalized
from verify_code_targets import FENCE, ISOLATION, cases, judge

PROBLEMS = ("open-r1/codeforces", "fbe3f6e903ee854eec2e69e9d96d0306cde59baf")
TRACES = ("open-r1/codeforces-cots", "39ac85c150806230473c70ad72c31f6232fe3f41")
SPLITS = ("solutions_w_editorials_py_decontaminated", "solutions_py_decontaminated")
MIN_OFFICIAL_CASES = 5
MAX_VARIANTS = 3


def shards(source, prefixes):
    repo, revision = source
    info = HfApi().dataset_info(repo, revision=revision)
    files = sorted(item.rfilename for item in info.siblings
                   if item.rfilename.startswith(prefixes) and item.rfilename.endswith(".parquet"))
    if not files:
        raise ValueError(f"No shards matched {prefixes} in {repo}@{revision}")
    return [Shard(path, repo, revision) for path in files]


def list_problems(files):
    eligible, stats = {}, Counter()
    fields = ("id", "input_mode", "interaction_format", "generated_checker", "executable",
              "official_tests_complete")
    for shard in files:
        for group, rows in enumerate(shard.groups(fields, fields)):
            for index, row in enumerate(rows):
                stats["train_rows"] += 1
                if row["input_mode"] != "stdio" or row["interaction_format"]:
                    stats["nonstandard_or_interactive"] += 1
                elif row["generated_checker"]:
                    stats["special_checker"] += 1
                elif not row["executable"]:
                    stats["upstream_executable_flag_false"] += 1
                else:
                    key = row["id"]
                    if key in eligible:
                        raise ValueError(f"Duplicate upstream ID: {key}")
                    eligible[key] = (shard.path, group, index, row["official_tests_complete"])
    return eligible, stats


def format_trace(text):
    if not isinstance(text, str) or text.count("</think>") != 1:
        return None
    reasoning, final = text.split("</think>")
    if not reasoning.lstrip().startswith("<think>"):
        return None
    reasoning = reasoning.lstrip().removeprefix("<think>").strip()
    snippets = FENCE.findall(final)
    if len(snippets) != 1:
        return None
    code = snippets[0].strip()
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    target = f"{reasoning}</think>\n<answer>\n```python\n{code}\n```\n</answer>"
    return (target, code) if fmt.parse(target + fmt.EOS, kind="python").valid else None


def candidates(shard, eligible):
    fields = ("id", "generation", "finish_reason", "problem_type")
    found, stats = defaultdict(list), Counter()
    for group, rows in enumerate(shard.groups(fields, fields)):
        for index, row in enumerate(rows):
            stats["trace_rows"] += 1
            key = row["id"]
            if key not in eligible or row["problem_type"] != "diff":
                continue
            stats["trace_rows_joined"] += 1
            if row["finish_reason"] != "stop" or not (parsed := format_trace(row["generation"])):
                stats["trace_format_or_completion_rejected"] += 1
                continue
            target, code = parsed
            found[key].append(dict(target=target, code=code, shard=shard.path,
                                   row_group=group, row=index))
    print(f"Read {shard.path}: {len(found):,} candidate problem IDs", flush=True)
    return found, stats


def collect(output):
    problem_files = shards(PROBLEMS, ("data/train-",))
    trace_files = shards(TRACES, tuple(f"{config}/" for config in SPLITS))
    eligible, problem_stats = list_problems(problem_files)
    print(f"Eligible standard-I/O IDs before test count: {len(eligible):,}", flush=True)

    joined, trace_stats = defaultdict(list), Counter()
    with ThreadPoolExecutor(max_workers=4) as workers:
        for candidate_map, stats in workers.map(lambda shard: candidates(shard, eligible), trace_files):
            trace_stats.update(stats)
            for key, items in candidate_map.items():
                joined[key].extend(items)
    order = {config: position for position, config in enumerate(SPLITS)}
    with gzip.open(output / "candidates.jsonl.gz", "wt", encoding="utf-8") as handle:
        for key, values in sorted(joined.items()):
            values.sort(key=lambda r: (len(r["target"]), order[r["shard"].split("/", 1)[0]],
                                       digest(r["target"])))
            unique = {}
            for row in values:
                unique.setdefault(digest(row["code"]), row)
            variants = list(unique.values())[:MAX_VARIANTS]
            handle.write(json.dumps(dict(id=key, problem=eligible[key], variants=variants),
                                    ensure_ascii=False) + "\n")
    report = dict(problems=dict(repo=PROBLEMS[0], revision=PROBLEMS[1], shards=[x.path for x in problem_files]),
                  traces=dict(repo=TRACES[0], revision=TRACES[1], shards=[x.path for x in trace_files]),
                  problem_stats=problem_stats, trace_stats=trace_stats,
                  eligible_ids=len(eligible), joined_ids_with_complete_trace=len(joined),
                  max_distinct_programs_per_problem=MAX_VARIANTS)
    (output / "join-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def official_cases(row):
    examples = {tuple(stdin.split()) for stdin, _ in cases(row.get("examples"))}
    unique = {}
    conflicts = set()
    for stdin, stdout in cases(row.get("official_tests")):
        key = tuple(stdin.split())
        if key in examples:
            continue
        if key in unique and unique[key][1].split() != stdout.split():
            conflicts.add(key)
        unique.setdefault(key, (stdin, stdout))
    if conflicts:
        return ()
    return tuple(unique.values())


def verify_problem(entry, row, tokenize):
    key = entry["id"]
    result = dict(id=key, problem_location=entry["problem"])
    question = codeforces_text(row)
    if not question or INTERACTIVE.search(question):
        return dict(result, status="interactive_or_missing_statement"), None
    fixtures = official_cases(row)
    result["official_cases"] = len(fixtures)
    if len(fixtures) < MIN_OFFICIAL_CASES:
        return dict(result, status="too_few_usable_official_cases"), None
    outcomes = []
    for trace in entry["variants"]:
        target = trace["target"]
        try:
            prompt = fmt.prompt_ids(question, tokenize)
            full = tokenize.encode(fmt.render(question, target), add_special_tokens=False).ids
        except ValueError:
            outcomes.append("token_boundary_invalid")
            continue
        if full[:len(prompt)] != prompt or full[-1:] != [fmt.EOS_ID] or full.count(fmt.EOS_ID) != 1:
            outcomes.append("token_boundary_invalid")
            continue
        if len(full) > 17408 or len(full) - len(prompt) > 16384:
            outcomes.append("over_token_limit")
            continue
        status, checked = judge(trace["code"], fixtures)
        outcomes.append(status)
        if status == "passed":
            return (dict(result, status=status, checked_cases=checked, trace_location={
                k: trace[k] for k in ("shard", "row_group", "row")}, outcomes=outcomes),
                dict(messages=fmt.messages(question, target)))
    return dict(result, status="no_passing_trace", outcomes=outcomes), None


def verify(output, tokenizer_path, workers):
    subprocess.run([*ISOLATION, "/usr/bin/true"], check=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    with gzip.open(output / "candidates.jsonl.gz", "rt", encoding="utf-8") as file:
        entries = list(map(json.loads, file))
    grouped = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        path, group, index, _ = entry["problem"]
        grouped[path][group].append((index, None, {"entry": entry}))
    fields = ("description", "input_format", "output_format", "examples", "note", "official_tests")
    counts = Counter()
    statuses_path, dataset_path = output / "audit.jsonl", output / "train.jsonl"
    with statuses_path.open("w") as audit, dataset_path.open("w") as train, ThreadPoolExecutor(max_workers=workers) as pool:
        for path, groups in sorted(grouped.items()):
            shard = Shard(path, *PROBLEMS)
            print(f"Verifying {path}: {sum(map(len, groups.values())):,} problem IDs", flush=True)
            for group, locations in sorted(groups.items()):
                loaded = [
                    (row.pop("entry"), row)
                    for _, row, _, _ in shard.selected_parquet_groups({group: locations}, fields)
                ]
                for status, data in pool.map(lambda pair: verify_problem(*pair, tokenizer), loaded):
                    counts[status["status"]] += 1
                    audit.write(json.dumps(status) + "\n")
                    if data is not None:
                        train.write(json.dumps(data, ensure_ascii=False) + "\n")
                audit.flush()
                train.flush()
            print(dict(counts), flush=True)
    assert sum(counts.values()) == len(entries)
    report = dict(joined_candidates=len(entries), statuses=counts, distinct_training_problems=counts["passed"],
                  minimum_distinct_nonexample_official_cases=MIN_OFFICIAL_CASES)
    (output / "verification-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def index_pool(output):
    verification = json.loads((output / "verification-summary.json").read_text())
    seen_ids, seen_questions = set(), set()
    complete_suites = 0
    sha = hashlib.sha256()
    pool_path = output / "pool.jsonl"
    with (output / "audit.jsonl").open() as audit, (output / "train.jsonl").open("rb") as train, \
            pool_path.with_suffix(".staging").open("w") as pool:
        passes = (record for record in map(json.loads, audit) if record["status"] == "passed")
        for line, record in zip_longest(train, passes):
            if line is None or record is None:
                raise ValueError("Audit and SFT row counts differ")
            sha.update(line)
            messages = json.loads(line)["messages"]
            question = messages[1]["content"]
            question_hash = digest(normalized(question))
            if record["id"] in seen_ids:
                raise ValueError(f"Duplicate problem ID {record['id']}")
            seen_ids.add(record["id"])
            seen_questions.add(question_hash)
            if not fmt.parse(messages[2]["content"] + fmt.EOS, kind="python").valid:
                raise ValueError(f"Invalid SFT target for {record['id']}")
            shard, group, index, complete = record["problem_location"]
            complete_suites += int(bool(complete))
            pool.write(json.dumps(dict(problem_id=record["id"], question=question,
                normalized_prompt_sha256=question_hash, checked_official_cases=record["checked_cases"],
                official_suite_complete=complete, source=dict(repo=PROBLEMS[0], revision=PROBLEMS[1],
                    shard=shard, row_group=group, row=index), trace_source=dict(repo=TRACES[0],
                    revision=TRACES[1], **record["trace_location"])), ensure_ascii=False) + "\n")
    if len(seen_ids) != verification["distinct_training_problems"]:
        raise ValueError("Training rows differ from the verification summary")
    pool_path.with_suffix(".staging").replace(pool_path)
    report = dict(verification, sft_sha256=sha.hexdigest(), distinct_normalized_prompts=len(seen_questions),
                  passes_with_complete_official_suite=complete_suites,
                  passes_with_partial_official_suite=len(seen_ids) - complete_suites)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only and not args.tokenizer:
        parser.error("--verify-only requires --tokenizer")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.index_only:
        index_pool(args.output)
        return
    if not args.verify_only:
        collect(args.output)
    if args.tokenizer:
        verify(args.output, args.tokenizer, args.workers)
        index_pool(args.output)


if __name__ == "__main__":
    main()
