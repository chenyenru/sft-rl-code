"""Verify candidate Python programs against released standard I/O fixtures."""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from count_code_tests import Shard

FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
SUITES = ("official_tests", "private_tests", "generated_tests", "public_tests", "input_output")
ISOLATION = [
    "bwrap", "--unshare-all", "--die-with-parent", "--clearenv", "--setenv", "LANG", "C.UTF-8",
    "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
    "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--remount-ro", "/tmp",
    "--chdir", "/tmp",
]


def programs(record):
    if not record:
        return []
    texts = [record.get("final_reasoning_trace") or ""]
    texts.extend(turn.get("value", turn.get("content", "")) for turn in record.get("conversations") or []
                 if turn.get("from", turn.get("role")) in {"gpt", "assistant"})
    result = []
    for text in texts:
        final = text.rsplit("</think>", 1)[-1]
        blocks = FENCE.findall(final)
        if not blocks:
            continue
        snippet = blocks[-1].strip()
        try:
            ast.parse(snippet)
        except (SyntaxError, ValueError):
            continue
        if snippet and snippet not in result:
            result.append(snippet)
    return result


def cases(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return
    if isinstance(value, dict):
        if value.get("fn_name"):
            return
        inputs = value.get("inputs", value.get("input"))
        outputs = value.get("outputs", value.get("output"))
        if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
            return
        values = zip(inputs, outputs)
    elif isinstance(value, list):
        values = ((row.get("input"), row.get("output")) for row in value if isinstance(row, dict))
    else:
        return
    for stdin, stdout in values:
        if isinstance(stdin, str) and isinstance(stdout, str):
            yield stdin, stdout


def judge(program, fixtures):
    with tempfile.TemporaryDirectory(prefix="ot3-judge-", dir="/tmp") as temp:
        candidate = Path(temp) / "candidate.py"
        candidate.write_text(program + "\n")
        command = [*ISOLATION, "--ro-bind", str(candidate), "/candidate.py", "/usr/bin/prlimit",
                   "--as=805306368", "--cpu=3", "--fsize=16777216", "--nofile=64", "--nproc=256",
                   "/usr/bin/python3", "-I", "/candidate.py"]
        for checked, (stdin, expected) in enumerate(fixtures, 1):
            with tempfile.TemporaryFile(dir=temp) as output:
                try:
                    run = subprocess.run(command, input=stdin.encode(), stdout=output,
                                         stderr=subprocess.DEVNULL, timeout=4, check=False)
                except subprocess.TimeoutExpired:
                    return "timeout", checked
                if run.returncode:
                    return "execution_error", checked
                output.seek(0)
                actual = output.read()
            if actual.split() != expected.encode().split():
                return "wrong_output", checked
    return "passed", len(fixtures)


def load_shard(item):
    shard, locations = item
    groups = {group: [(index, None, {}) for index in sorted(indexes)]
              for group, indexes in sorted(locations.items())}
    result = {}
    if shard.path.endswith(".parquet"):
        rows = shard.selected_parquet_groups(groups, SUITES)
    else:
        rows = ((None, batch[index], group, index)
                for group, batch in enumerate(shard.groups(("input_output",), ("input_output",)))
                for index in locations.get(group, ()))
    for _, row, group, index in rows:
        result[group, index] = tuple(dict.fromkeys(pair for key in SUITES for pair in cases(row.get(key))))
    return shard, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    subprocess.run([*ISOLATION, "/usr/bin/true"], check=True)
    prompts = {r["prompt_sha256"]: r for r in map(json.loads, args.prompts.open())
               if r["grading_status"] == "test_suite"}
    program_map = {}
    with args.candidates.open() as handle:
        for row in map(json.loads, handle):
            key = row["prompt_sha256"]
            if key in prompts:
                program_map[key] = programs(row)
    inputs = json.loads(args.inputs.read_text())["inputs"]
    shards = {(dataset, item["path"]): Shard(**item)
              for dataset, items in inputs.items() for item in items}
    requests = defaultdict(lambda: defaultdict(set))
    selected = {}
    counts = Counter()
    results_path = args.output / "code.jsonl"
    completed = set()
    if args.resume:
        with results_path.open() as handle:
            for result in map(json.loads, handle):
                completed.add(result["prompt_sha256"])
                counts[result["status"]] += 1
        if len(completed) != sum(counts.values()) or completed - prompts.keys():
            raise ValueError("Existing results do not match the input prompts")
    with results_path.open("a" if args.resume else "w") as output, ThreadPoolExecutor(max_workers=8) as pool:
        def emit(key, status, **extra):
            counts[status] += 1
            output.write(json.dumps(dict(prompt_sha256=key,status=status,**extra)) + "\n")
            output.flush()

        for key, row in prompts.items():
            if key in completed:
                continue
            if not program_map.get(key):
                emit(key, "no_parseable_candidate")
                continue
            sources = [hit for hit in row["grading_evidence"]["sources"] if hit["harness"] == "stdio"]
            sources.sort(key=lambda hit: (-sum(hit["test_counts"].values()), hit["dataset"], hit["file"]))
            if not sources:
                emit(key, "unsupported_suite_layout")
                continue
            hit = sources[0]
            shard = shards[hit["dataset"], hit["file"]]
            requests[shard][hit["group"]].add(hit["row"])
            selected.setdefault(shard, []).append((key, hit))

        def verify_shard(shard, locations):
            print(f"Checking {shard.repo}/{shard.path} ({len(selected[shard])} prompts)", flush=True)
            try:
                _, suites = load_shard((shard, locations))
            except (OSError, ValueError) as error:
                return [(key, "suite_fetch_error", {"source": hit, "error": str(error)})
                        for key, hit in selected[shard]]

            def verify(item):
                key, hit = item
                fixtures = suites[hit["group"], hit["row"]]
                if len(fixtures) < 2:
                    return key, "insufficient_usable_cases", {"source":hit,"available_cases":len(fixtures)}
                for program in program_map[key]:
                    status, checked = judge(program, fixtures)
                    if status == "passed":
                        return key, status, {"source":hit,"checked_cases":checked,"program":program}
                return key, status, {"source":hit,"checked_cases":checked,"available_cases":len(fixtures)}
            return list(pool.map(verify, selected[shard]))

        with ThreadPoolExecutor(max_workers=4) as readers:
            jobs = [readers.submit(verify_shard, shard, locations)
                    for shard, locations in requests.items()]
            for job in as_completed(jobs):
                for key, status, detail in job.result():
                    emit(key, status, **detail)
    assert sum(counts.values()) == len(prompts)
    report = json.dumps(dict(prompt_counts=counts,total=len(prompts)), indent=2, sort_keys=True)
    (args.output / "code-summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
