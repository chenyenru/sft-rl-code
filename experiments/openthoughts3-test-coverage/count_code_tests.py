"""Count OpenThoughts3 coding problems matched to released input/output tests.

Run with Python 3.10+ and pyarrow and huggingface_hub[hf_xet] installed.
Match reports contain record locations and test counts, with no execution of dataset code.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatch
from glob import glob
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq


# The prompt corpus is pinned to the published 5,714-code-prompt release.
DATASETS = {
    "prompts": ("ChuGyouk/OpenThoughts3-processed", "77e9b16", ("*.parquet",)),
    "codegolf": ("mlfoundations-dev/load_in_code_code_golf", "main", ("*.parquet",)),
    "taco": ("BAAI/TACO", "main", ("train/*.arrow", "test/*.arrow")),
    "apps": ("codeparrot/apps", "main", ("train.jsonl", "test.jsonl")),
    "contests": ("deepmind/code_contests", "main", ("data/*.parquet",)),
    "codeforces": ("open-r1/codeforces", "main", ("data/*.parquet",)),
}
IDENTITY = ("url", "problem_id", "id", "name", "cf_contest_id", "cf_index",
            "contest_id", "index", "aliases")
TEST_FIELDS = ("input_output", "public_tests", "private_tests", "generated_tests",
               "official_tests", "examples", "interaction_format", "input_mode",
               "input_file", "output_file", "generated_checker")
INTERACTIVE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?interaction\s*:?\s*$|"
    r"\b(?:this is an interactive problem|interact with (?:the|a) (?:judge|testing system))\b"
)


@dataclass(frozen=True)
class Shard:
    path: str
    repo: str | None = None
    revision: str | None = None

    @contextmanager
    def open(self, binary=True):
        mode = "rb" if binary else "r"
        if self.repo is None:
            with open(self.path, mode) as handle:
                yield handle
        elif self.path.endswith(".parquet"):
            from huggingface_hub import HfFileSystem

            location = f"datasets/{self.repo}@{self.revision}/{self.path}"
            with HfFileSystem().open(location, mode, block_size=4 << 20) as handle:
                yield handle
        else:
            from huggingface_hub import hf_hub_download

            file = hf_hub_download(self.repo, self.path, repo_type="dataset", revision=self.revision)
            with open(file, mode) as handle:
                yield handle

    def groups(self, columns, required=()):
        """Yield row groups/batches without reading teacher responses or solution columns."""
        if self.path.endswith(".parquet"):
            with self.open() as handle:
                file = pq.ParquetFile(handle)
                names = file.schema_arrow.names
                check_columns(self.path, names, required)
                selected = [key for key in columns if key in names]
                for group in range(file.num_row_groups):
                    yield file.read_row_group(group, columns=selected, use_threads=False).to_pylist()
        elif self.path.endswith(".arrow"):
            with self.open() as handle:
                reader = pa.ipc.open_stream(handle)
                check_columns(self.path, reader.schema.names, required)
                selected = [key for key in columns if key in reader.schema.names]
                for batch in reader:
                    yield batch.select(selected).to_pylist()
        else:
            with self.open(binary=False) as handle:
                for line in handle:
                    row = json.loads(line)
                    check_columns(self.path, row, required)
                    yield [{key: row[key] for key in columns if key in row}]

    def selected_parquet_groups(self, groups, columns):
        with self.open() as handle:
            file = pq.ParquetFile(handle)
            selected = [key for key in columns if key in file.schema_arrow.names]
            for group, matches in groups.items():
                rows = file.read_row_group(group, columns=selected, use_threads=False)
                for index, keys, prompt_row in matches:
                    yield keys, prompt_row | rows.slice(index, 1).to_pylist()[0], group, index


def check_columns(path, names, required):
    if missing := set(required).difference(names):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


def resolve_shards(overrides, revisions):
    if DATASETS.keys() - overrides.keys():
        from huggingface_hub import HfApi
        api = HfApi()
    shards = {}
    for key, (repo, default_ref, patterns) in DATASETS.items():
        if key in overrides:
            files = sorted({file for pattern in overrides[key] for file in glob(pattern)})
            shards[key] = [Shard(file) for file in files]
        else:
            info = api.dataset_info(repo, revision=revisions.get(key, default_ref))
            files = [
                file.rfilename for file in info.siblings
                if any(fnmatch(file.rfilename, pattern) for pattern in patterns)
            ]
            if key == "prompts":
                files = [file for file in files if "questions" in file] or files
            shards[key] = [Shard(file, repo, info.sha) for file in sorted(files)]
        if not shards[key]:
            raise ValueError(f"No files found for {key}. Supply files with --local {key}=GLOB.")
        print(f"{key}: {len(shards[key])} files", file=sys.stderr)
    return shards


def normalized(text):
    # Keep case and punctuation. Exact text always wins over whitespace matches.
    return " ".join(unicodedata.normalize("NFC", text).split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def codeforces_text(row):
    # Same statement assembly as NVIDIA's OpenCodeReasoning reconstruction.
    text = row["description"]
    if not text:
        return ""
    for field, heading in (("input_format", "Input"), ("output_format", "Output")):
        if row.get(field):
            text += f"\n\n{heading}\n\n{row[field]}"
    if row.get("examples"):
        text += "\n\nExamples"
        for example in row["examples"]:
            for field in ("input", "output"):
                if example.get(field) is not None:
                    text += f"\n\n{field.title()}\n\n{example[field]}"
    if row.get("note"):
        text += f"\n\nNote\n\n{row['note']}"
    return text


STATEMENTS = {
    "codegolf": ("instruction_seed",),
    "taco": ("question",),
    "apps": ("question",),
    "contests": ("description",),
    "codeforces": ("description", "input_format", "output_format", "examples", "note"),
}


def problem_identity(dataset, row, shard, group, index):
    """Use common problem IDs/URLs where available across overlapping releases."""
    if row.get("contest_id") and row.get("index") and str(row["contest_id"]).isdigit():
        cf_id = f"{row['contest_id']}{row['index']}"
        return "codeforces:" + cf_id.upper()
    if str(row.get("cf_contest_id", "")).isdigit() and int(row["cf_contest_id"]) > 0 and row.get("cf_index"):
        return f"codeforces:{row['cf_contest_id']}{str(row['cf_index']).upper()}"
    url = row.get("url")
    if url:
        link = urlsplit(url)
        host = link.netloc.lower().removeprefix("www.")
        path = link.path.rstrip("/")
        if host == "codeforces.com":
            match = re.fullmatch(r"/(?:problemset/problem/([0-9]+)/|contest/([0-9]+)/problem/)([A-Za-z][0-9]*)", path)
            if match:
                return f"codeforces:{match[1] or match[2]}{match[3].upper()}"
        # Shared platform URL identifies the same problem in APPS and TACO.
        if host and path:
            return f"url:{host}{path}"
    for field in ("problem_id", "id"):
        if row.get(field) is not None and row[field] != "":
            return f"{dataset}:{row[field]}"
    return f"{dataset}:{shard.path}:{group}:{index}"


def pairs(value, function=False):
    """Count structurally usable pairs, preserving empty stdin/stdout strings."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return 0
    if isinstance(value, dict):
        inputs = value.get("inputs", value.get("input"))
        outputs = value.get("outputs", value.get("output"))
        if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
            return 0
        cases = zip(inputs, outputs)
    elif isinstance(value, list):
        cases = ((case.get("input"), case.get("output")) for case in value if isinstance(case, dict))
    else:
        return 0
    if function:
        # Null is a valid expected return value; positional or keyword arguments are structured.
        return sum(isinstance(args, (list, tuple, dict)) for args, _ in cases)
    return sum(isinstance(x, str) and isinstance(y, str) for x, y in cases)


def test_evidence(dataset, row):
    function = False
    if dataset in {"apps", "taco"}:
        raw = row.get("input_output")
        try:
            spec = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            spec = None
        function = isinstance(spec, dict) and isinstance(spec.get("fn_name"), str) and bool(spec["fn_name"].strip())
        suites = {"input_output": pairs(spec, function=function)}
    elif dataset == "contests":
        suites = {key: pairs(row.get(key)) for key in ("public_tests", "private_tests", "generated_tests")}
    elif dataset == "codeforces":
        suites = {"official_tests": pairs(row.get("official_tests")), "statement_examples": pairs(row.get("examples"))}
    else:
        return {}, None

    text = row.get("description") or row.get("question") or ""
    if (row.get("interaction_format") or "").strip() or INTERACTIVE.search(text):
        harness = "interactive_requires_judge"
    elif function:
        harness = "function_call"
    elif row.get("input_mode") == "file" or row.get("input_file") not in (None, "", "stdin") or row.get("output_file") not in (None, "", "stdout"):
        harness = "file_io"
    elif row.get("generated_checker"):
        harness = "custom_checker"
    else:
        harness = "stdio"
    return {key: count for key, count in suites.items() if count}, harness


def load_prompts(shards, expected):
    prompts = {}
    for shard in shards:
        for rows in shard.groups(("domain", "source", "conversations"), ("domain", "source", "conversations")):
            for row in rows:
                if row["domain"] == "code":
                    text = next(turn["value"] for turn in row["conversations"] if turn["from"] == "human")
                    if not text.strip():
                        raise ValueError("Empty coding prompt")
                    prompts.setdefault(text, row["source"])
    if len(prompts) != expected:
        raise ValueError(f"Expected {expected:,} distinct coding prompts, got {len(prompts):,}")
    return prompts


def upstream_matches(dataset, shard, targets):
    fields = STATEMENTS[dataset]
    columns = (*fields, *IDENTITY)
    parquet = shard.path.endswith(".parquet")
    required = (fields[0],)
    if dataset in {"taco", "apps"}:
        required += ("input_output",)
    if dataset == "contests":
        required += ("public_tests", "private_tests", "generated_tests")
    if dataset == "codeforces":
        required += ("official_tests", "interaction_format")

    pending = defaultdict(list)
    scope = "codegolf" if dataset == "codegolf" else "contest"
    for group, rows in enumerate(shard.groups(columns if parquet else (*columns, *TEST_FIELDS), required)):
        for index, row in enumerate(rows):
            text = codeforces_text(row) if dataset == "codeforces" else row[fields[0]]
            if not text:
                continue
            texts = [text]
            if dataset == "codeforces":
                texts.append(row["description"])
            for version in tuple(texts):
                # Some NVIDIA input rows have a fixed description header.
                if version.startswith("Problem description.\n"):
                    texts.append(version.removeprefix("Problem description.\n"))
            keys = {normalized(version) for version in texts} & targets[scope]
            if keys:
                candidate = (keys, row, group, index, texts)
                if parquet:
                    pending[group].append((index, keys, row | {"_rendered": texts}))
                else:
                    yield candidate
    if pending:
        for keys, row, group, index in shard.selected_parquet_groups(pending, TEST_FIELDS):
            yield keys, row, group, index, row.pop("_rendered")


def analyze(prompts, shards, generated_files=None, skip_generated=False):
    lookup = {"contest": defaultdict(list), "codegolf": defaultdict(list)}
    for text, source in prompts.items():
        scope = "codegolf" if source == "stackexchange_codegolf" else "contest"
        lookup[scope][normalized(text)].append(text)
    targets = {scope: set(keys) for scope, keys in lookup.items()}
    candidates = defaultdict(list)
    aliases = {}
    need_generated = defaultdict(set)
    for dataset in STATEMENTS:
        for shard in shards[dataset]:
            for keys, row, group, index, texts in upstream_matches(dataset, shard, targets):
                problem = problem_identity(dataset, row, shard, group, index)
                if dataset == "codeforces":
                    for alias in row.get("aliases") or ():
                        aliases["codeforces:" + str(alias).replace("/", "").replace("_", "").upper()] = problem
                suites, harness = test_evidence(dataset, row)
                if harness == "interactive_requires_judge":
                    coverage = "interactive_requires_judge"
                elif set(suites) - {"statement_examples"}:
                    coverage = "test_suite"
                elif suites:
                    coverage = "examples_only"
                else:
                    coverage = "no_structured_tests"
                generated_id = None
                if (dataset == "codeforces" and coverage in {"examples_only", "no_structured_tests"}
                        and row.get("generated_tests") and row.get("id") and row.get("contest_id")):
                    generated_id = row["id"]
                    need_generated[(shard.repo, shard.revision, row["contest_id"])].add(generated_id)
                scope = "codegolf" if dataset == "codegolf" else "contest"
                for key in keys:
                    for text in lookup[scope][key]:
                        candidates[text].append({
                            "problem_id": problem, "dataset": dataset, "file": shard.path,
                            "group": group, "row": index,
                            "match": "exact" if text in texts else "normalized",
                            "coverage": coverage, "test_counts": suites, "harness": harness,
                            "codeforces_generated_id": generated_id,
                        })
    generated, inspected_files = ({}, []) if skip_generated else find_generated(need_generated, generated_files)
    for hits in candidates.values():
        for hit in hits:
            if evidence := generated.get(hit["codeforces_generated_id"]):
                hit["test_counts"] = hit["test_counts"] | {"generated_tests": evidence["count"]}
                hit["generated_test_file"] = evidence["file"]
                hit["coverage"] = "test_suite"
    summary, records = build_report(prompts, candidates, aliases)
    summary["generated_tests_skipped"] = skip_generated
    summary["generated_test_files"] = inspected_files
    summary["codeforces_generated_metadata_without_confirmed_cases"] = sorted(
        {item for ids in need_generated.values() for item in ids} - generated.keys()
    )
    return summary, records


def find_generated(requested, local):
    # Scan only requested contests, projecting IDs before touching the large test data.
    source_files = defaultdict(set)
    for (repo, revision, contest), ids in requested.items():
        if local:
            for file in local:
                source_files[Shard(file)].update(ids)
        elif repo:
            source_files[Shard(f"generated_tests/test_cases_{contest}.parquet", repo, revision)].update(ids)
    evidence = {}
    inspected_files = []
    for shard, ids in source_files.items():
        print(f"Checking generated tests in {shard.path}", file=sys.stderr)
        pending = defaultdict(list)
        for group, rows in enumerate(shard.groups(("problem_id",), ("problem_id", "input", "output"))):
            pending[group].extend(
                (index, None, row) for index, row in enumerate(rows) if row["problem_id"] in ids
            )
        pending = {group: matches for group, matches in pending.items() if matches}
        inspected_files.append(vars(shard))
        if pending:
            for _, row, _, _ in shard.selected_parquet_groups(pending, ("input", "output")):
                if pairs([row]):
                    item = evidence.setdefault(row["problem_id"], {"count": 0, "file": shard.path})
                    item["count"] += 1
    return evidence, inspected_files


def build_report(prompts, candidates, aliases):
    priorities = ("test_suite", "examples_only", "interactive_requires_judge", "no_structured_tests")
    by_source = defaultdict(Counter)
    problems = defaultdict(set)
    records = []
    for prompt, source in prompts.items():
        hits = candidates[prompt]
        for hit in hits:
            hit["problem_id"] = aliases.get(hit["problem_id"], hit["problem_id"])
        exact_ids = {hit["problem_id"] for hit in hits if hit["match"] == "exact"}
        ids = exact_ids or {hit["problem_id"] for hit in hits}
        if len(ids) == 1:
            problem = next(iter(ids))
            matched = {hit["coverage"] for hit in hits if hit["problem_id"] == problem}
            problems[problem].update(matched)
            status = next(label for label in priorities if label in matched)
        else:
            problem = None
            status = "ambiguous" if ids else "unmatched"
        by_source[source][status] += 1
        records.append({"prompt_sha256": digest(prompt), "source": source, "status": status,
                        "problem_id": problem, "candidates": hits})
    counts = Counter(next(label for label in priorities if label in labels) for labels in problems.values())
    summary = {
        "unique_coding_prompts": len(prompts),
        "prompt_statuses_by_source": {source: dict(counts) for source, counts in by_source.items()},
        "matched_unique_upstream_ids_by_coverage": {label: counts[label] for label in priorities},
        "unique_upstream_ids_with_executable_tests": counts["test_suite"],
        "unique_upstream_ids_with_any_test_including_examples": counts["test_suite"] + counts["examples_only"],
    }
    return summary, records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for summary.json and matches.jsonl")
    parser.add_argument("--local", action="append", default=[], metavar="KEY=GLOB",
                        help="Use local files for a source. Repeat for multiple patterns.")
    parser.add_argument("--revision", action="append", default=[], metavar="KEY=REF",
                        help="Override a Hub revision. Resolved commits are recorded in summary.json.")
    parser.add_argument("--expected-prompts", type=int, default=5714)
    parser.add_argument("--generated-tests", help="Local glob for Codeforces generated-test Parquet files")
    parser.add_argument("--skip-generated-tests", action="store_true",
                        help="Skip reading external Codeforces test shards and report unresolved IDs")
    args = parser.parse_args()
    local = defaultdict(list)
    revisions = {}
    for action, values in ((local, args.local), (revisions, args.revision)):
        for value in values:
            key, sep, item = value.partition("=")
            if not sep or key not in DATASETS or not item:
                parser.error(f"Invalid dataset option {value!r}. Keys: {', '.join(DATASETS)}.")
            if action is local:
                local[key].append(item)
            else:
                revisions[key] = item
    return args, local, revisions


def main():
    args, local, revisions = parse_args()
    shards = resolve_shards(local, revisions)
    prompts = load_prompts(shards["prompts"], args.expected_prompts)
    generated_files = sorted(glob(args.generated_tests)) if args.generated_tests else None
    if args.generated_tests and not generated_files:
        raise ValueError(f"No files matched {args.generated_tests!r}")
    summary, records = analyze(prompts, shards, generated_files, args.skip_generated_tests)
    summary["inputs"] = {key: [vars(shard) for shard in files] for key, files in shards.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "matches.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    (args.output / "summary.json").write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
