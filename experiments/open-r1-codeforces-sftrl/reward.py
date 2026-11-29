"""MaxText coding reward backed by pinned offline Codeforces cases."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3
import sys
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data/prompts"))
sys.path.insert(0, str(ROOT / "experiments/openthoughts3-test-coverage"))
import shared_format as fmt
from verify_code_targets import FENCE, judge


@lru_cache(maxsize=8)
def fixtures(database, problem_id):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        row = conn.execute("SELECT data FROM fixtures WHERE id=?", (problem_id,)).fetchone()
    if row is None:
        raise KeyError(f"Official fixtures missing for {problem_id}")
    return json.loads(zlib.decompress(row[0]))


def grade(completion, problem_id, database):
    parsed = fmt.parse(completion, kind="python")
    if parsed.valid:
        program = parsed.result
    else:
        tail = completion.rsplit("</think>", 1)[-1]
        blocks = FENCE.findall(tail)
        program = blocks[-1] if blocks else ""
    if not program.strip():
        return 0.2 * parsed.valid
    status, _ = judge(program, fixtures(database, problem_id))
    return 0.8 * (status == "passed") + 0.2 * parsed.valid


def shared_format_code(prompts, completions, answer, **kwargs):
    del prompts, kwargs
    database = os.environ["CODEFORCES_FIXTURES_DB"]
    ids = []
    for gold in answer:
        values = json.loads(gold) if isinstance(gold, str) else list(gold)
        if len(values) != 1:
            raise ValueError("Expected one Codeforces problem ID per completion")
        ids.append(values[0])
    if len(ids) != len(completions):
        raise ValueError("Completions and Codeforces problem IDs have different lengths")
    workers = int(os.environ.get("CODEFORCES_JUDGE_WORKERS", "8"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda item: grade(*item, database), zip(completions, ids)))
