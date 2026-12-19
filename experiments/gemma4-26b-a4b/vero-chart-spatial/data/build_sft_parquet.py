"""Build the image SFT parquet for MaxText's multimodal SFT pipeline (runs on a TPU VM; needs Hugging Face read access).

    python3 build_sft_parquet.py ROWS.parquet PROMPTS_DIR TOKENIZER.json OUT_DIR
        [--max-prompt-tokens 2048] [--max-response-tokens 16384] [--shard-rows 2000 | --num-shards N] [--min-rows N]
        [--exclude-test TEST.parquet] [--text-only]

ROWS.parquet    rows picked by select_rows.py or select_chart_sft.py (no images).
PROMPTS_DIR     data/prompts of this repo (shared_format.py, the shared system prompt and chat template).
TOKENIZER.json  the Gemma 4 tokenizer file of the base snapshot (google/gemma-4-26B-A4B); needs tokenizers >= 0.22.
OUT_DIR         must not hold an earlier build. Gets train-NNNNN.parquet with columns id, domain, data_source, prompt,
                response, image, and report.json.
--min-rows N    exit 2 if fewer than N rows survive (the gate needs 640 = 20 updates of 32).
--text-only     do everything except fetching images and writing parquet: the format and token-cap check, runnable on
                the controller (no network). Writes only report.json.
--num-shards N  N shards of equal size instead of --shard-rows; N a multiple of 16, so 4, 8 or 16 data-loading hosts
                all get whole, equal shards. A first text-only pass finds the surviving rows; they are ranked by
                sha256(id) and cut to a multiple of N (the last in that order are dropped and counted in report.json
                under dropped["trimmed for equal shards"]), and shard s gets the next N-th of the ranking, written in
                rank order: every shard is a uniform mix of sources (report.json: shard_sources). Images are still
                fetched in (vero_file, vero_row) order, and a shard is written once all its rows are fetched, so up to
                all kept images are held in memory. Fewer survivors than N: no shard, report.json and the summary
                line, exit 2 (as for --min-rows).
--exclude-test TEST.parquet
                drop rows that match a test set (e.g. ChartQA test: columns question, image{bytes}, ...): the row's
                image_original_sha256 equals the sha256 of a test image's bytes, or its question equals a test question
                after normalize_question (Vero suffix removed, NFKC, lowercase, punctuation removed, whitespace
                collapsed). A question that normalizes to nothing never matches. Counted in report.json:
                dropped["matches the test set"] and exclude_test (matches by image, by question, by both). Checked
                before the format and token caps.
Without --num-shards and --exclude-test the output (shards, report.json, the printed line) is what it was before these
two flags existed.

Each row becomes one training example in the shared format (data/prompts/SHARED_FORMAT.md):

    prompt    <bos>{system}\\n\\nUser: <|image|>{question}\\n\\nAssistant: <think>\\n     (masked from the loss)
    response  {reasoning}</think>\\n<answer>\\n{text after </think>}\\n</answer><eos>

- The question is `prompt_text` without Vero's suffix (the shared format has no per-domain suffix).
- The target is rewritten as data/prompts/math/selection.py does for R1 traces, and must pass shared_format.parse.
- The image is the ORIGINAL Vero image (bytes checked against image_original_sha256). MaxText resizes it once, to
  672x960; the teacher's bucketed copy is not used, so the image is not resampled twice.
- Token counts use the model's tokenizer. The one <|image|> token becomes 282 tokens in MaxText (begin, 280 soft tokens,
  end), so the prompt length counted here is ids + 281.
- A row is dropped, with the reason counted in report.json, if its format is invalid or it exceeds a token cap. Rows are
  not backfilled: pass --min-rows so a build that lost too many fails.
- Shards: MaxText gives each host whole shards when there are at least as many shards as hosts, so a short last shard,
  or a shard count that is not a multiple of the host count (6 shards on 4 hosts go 2/2/1/1), starves some hosts.
  Keep a small set in ONE shard (the default --shard-rows does that for the gate). A large build needs equal shards
  whose count is a multiple of the number of hosts that load data (--num-shards).

Prints one JSON line (the report without per-shard detail).
"""
import argparse
import collections
import hashlib
import io
import json
import os
import string
import sys
import unicodedata
from pathlib import Path

VERO_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
IMAGE_TOKEN = "<|image|>"
IMAGE_TOKEN_ID = 258880            # maxtext processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER
IMAGE_EXTRA_TOKENS = 281           # 1 placeholder -> begin + 280 soft tokens + end
THINK_OPEN = "<think>\n"
SHARD_HOSTS = 16                   # --num-shards must be a multiple of this (whole equal shards on 4, 8 or 16 hosts)
TEST_MATCH = "matches the test set"
TRIMMED = "trimmed for equal shards"


def _strip_punctuation_and_space(text):
    text = "".join(ch for ch in text if ch not in string.punctuation and not unicodedata.category(ch).startswith("P"))
    return " ".join(text.split())


_NORMALIZED_SUFFIX = _strip_punctuation_and_space(unicodedata.normalize("NFKC", VERO_SUFFIX).lower())


def normalize_question(text):
    """The question as the test-set match compares it: Vero's suffix removed, NFKC, lowercase, ASCII and Unicode
    punctuation removed (string.punctuation, so also ASCII symbols such as + and $), whitespace collapsed. The suffix
    is also recognised after normalization (e.g. without its leading newline), as whole words only."""
    if text.endswith(VERO_SUFFIX):
        text = text[:-len(VERO_SUFFIX)]
    text = _strip_punctuation_and_space(unicodedata.normalize("NFKC", text).lower())
    if text == _NORMALIZED_SUFFIX or text.endswith(" " + _NORMALIZED_SUFFIX):
        text = text[:-len(_NORMALIZED_SUFFIX)].strip()
    return text


def heldout_keys(path):
    """{"images": sha256 set, "questions": normalized question set, "info": ...} of a test parquet with columns
    `question` and `image` (an HF Image struct with `bytes`, or raw bytes). Every test row needs image bytes."""
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    missing = {"question", "image"} - set(table.column_names)
    if missing:
        raise SystemExit(f"{path}: no column(s) {sorted(missing)} (has {table.column_names})")
    images, questions = set(), set()
    for i, (q, im) in enumerate(zip(table.column("question").to_pylist(), table.column("image").to_pylist())):
        raw = im.get("bytes") if isinstance(im, dict) else im
        if not isinstance(raw, (bytes, bytearray)) or not raw:
            raise SystemExit(f"{path}: row {i} has no image bytes")
        if not isinstance(q, str):
            raise SystemExit(f"{path}: row {i} has no question")
        images.add(hashlib.sha256(raw).hexdigest())
        if normalize_question(q):
            questions.add(normalize_question(q))
    info = {"path": str(path), "sha256": file_sha256(path), "rows": table.num_rows, "unique_images": len(images),
            "unique_questions": len(questions)}
    return {"images": images, "questions": questions, "info": info}


def heldout_hits(row, keys):
    """("image", "question"): the kinds of test-set match of one row (empty: no match)."""
    hits = ()
    if row["image_original_sha256"] in keys["images"]:
        hits += ("image",)
    q = normalize_question(row["prompt_text"])
    if q and q in keys["questions"]:
        hits += ("question",)
    return hits


def rewrite_target(generation, sf):
    """(reason, target): the teacher trace in the shared format, or why it is dropped."""
    if not generation.startswith(THINK_OPEN):
        return "does not start with <think>\\n", None
    n = generation.count(sf.THINK_END)
    if n != 1:
        return ("no </think>" if n == 0 else "several </think>"), None
    reasoning, after = generation[len(THINK_OPEN):].split(sf.THINK_END)
    target = f"{reasoning}{sf.THINK_END}\n{sf.ANSWER_OPEN}\n{after.strip()}\n{sf.ANSWER_CLOSE}"
    parsed = sf.parse(target + sf.EOS, kind="boxed")
    if not parsed.valid:
        return parsed.reason, None
    return "ok", target


def text_example(row, sf, ids, max_prompt_tokens, max_response_tokens):
    """(reason, example): the rendered prompt and response with their token counts, or why the row is dropped."""
    if not row["prompt_text"].endswith(VERO_SUFFIX):
        return "prompt without the Vero suffix", None
    question = row["prompt_text"][:-len(VERO_SUFFIX)].strip()
    if not question or IMAGE_TOKEN in question or sf.BOS in question or sf.EOS in question:
        return "empty question or a special token in the question", None
    reason, target = rewrite_target(row["target"], sf)
    if target is None:
        return f"target: {reason}", None
    if IMAGE_TOKEN in target or sf.BOS in target or sf.EOS in target:
        return "a special token in the target", None
    parts = [{"type": "image"}, {"type": "text", "text": question}]
    prompt, response = sf.render(parts), target + sf.EOS
    if sf.render(parts, target) != prompt + response:
        raise SystemExit(f"{row['id']}: prompt + response is not the template's rendering of the full example")
    p_ids, r_ids = ids(prompt), ids(response)
    if (p_ids[:1] != [sf.BOS_ID] or p_ids.count(sf.BOS_ID) != 1 or p_ids.count(IMAGE_TOKEN_ID) != 1
            or sf.EOS_ID in p_ids or r_ids[-1:] != [sf.EOS_ID] or r_ids.count(sf.EOS_ID) != 1
            or sf.BOS_ID in r_ids or IMAGE_TOKEN_ID in r_ids):
        return "unexpected special tokens after tokenizing", None
    n_prompt, n_response = len(p_ids) + IMAGE_EXTRA_TOKENS, len(r_ids)
    if n_prompt > max_prompt_tokens:
        return "prompt over the token cap", None
    if n_response > max_response_tokens:
        return "response over the token cap", None
    return "ok", {"prompt": prompt, "response": response, "n_prompt": n_prompt, "n_response": n_response}


def vero_image(row, fs, cache):
    """Original image bytes of one row from Vero-600k at the pinned revision (reads only the row group it is in).
    Same access as the trace run's export_sft.vero_image. `cache` holds ONE file and one decoded row group: callers
    visit rows in (file, row) order."""
    import pyarrow.parquet as pq
    key = (row["vero_repo"], row["vero_revision"], row["vero_file"])
    if cache.get("key") != key:
        cache.clear()
        f = pq.ParquetFile(fs.open(f"datasets/{key[0]}@{key[1]}/{key[2]}", block_size=1 << 20))
        starts = [0]
        for i in range(f.num_row_groups):
            starts.append(starts[-1] + f.metadata.row_group(i).num_rows)
        cache.update(key=key, file=f, starts=starts, group=None, table=None)
    f, starts = cache["file"], cache["starts"]
    if not 0 <= row["vero_row"] < starts[-1]:
        raise ValueError(f"{row['vero_file']}: row {row['vero_row']} outside 0..{starts[-1] - 1}")
    g = max(i for i in range(f.num_row_groups) if starts[i] <= row["vero_row"])
    if cache["group"] != g:
        cache["table"] = None                            # free the previous row group before reading the next
        cache.update(group=g, table=f.read_row_group(g, columns=["id", "image"]))
    rec = cache["table"].slice(row["vero_row"] - starts[g], 1).to_pylist()[0]
    if rec["id"] != row["id"]:
        raise ValueError(f"{row['vero_file']} row {row['vero_row']}: id {rec['id']} != {row['id']}")
    return rec["image"]["bytes"]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=Path)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument("--max-response-tokens", type=int, default=16384)
    ap.add_argument("--shard-rows", type=int, default=None, help="rows per shard (default 2000)")
    ap.add_argument("--num-shards", type=int, default=None)
    ap.add_argument("--exclude-test", type=Path, default=None)
    ap.add_argument("--min-rows", type=int, default=0)
    ap.add_argument("--text-only", action="store_true")
    a = ap.parse_args()
    if a.num_shards is not None:
        if a.shard_rows is not None:
            raise SystemExit("--num-shards and --shard-rows exclude each other")
        if a.num_shards <= 0 or a.num_shards % SHARD_HOSTS:
            raise SystemExit(f"--num-shards {a.num_shards} is not a positive multiple of {SHARD_HOSTS}")
    shard_rows = 2000 if a.shard_rows is None else a.shard_rows
    if a.exclude_test is not None and not a.exclude_test.is_file():
        raise SystemExit(f"--exclude-test {a.exclude_test} is not a file")

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    sys.path.insert(0, str(a.prompts.resolve()))
    import shared_format as sf

    a.out.mkdir(parents=True, exist_ok=True)
    try:                                                  # one builder per directory, ever: the lock is never removed
        os.close(os.open(a.out / ".build.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        raise SystemExit(f"{a.out} is in use or already holds a build (.build.lock): use an empty directory") from None
    stale = sorted(p.name for p in a.out.iterdir() if p.name == "report.json" or p.name.startswith("train-"))
    if stale:
        raise SystemExit(f"{a.out} already holds a build ({stale[:3]}...): use an empty directory")

    tok = Tokenizer.from_file(str(a.tokenizer))
    ids = lambda text: tok.encode(text, add_special_tokens=False).ids
    if ids(IMAGE_TOKEN) != [IMAGE_TOKEN_ID] or ids(sf.BOS) != [sf.BOS_ID] or ids(sf.EOS) != [sf.EOS_ID]:
        raise SystemExit(f"tokenizer check failed: image {ids(IMAGE_TOKEN)}, bos {ids(sf.BOS)}, eos {ids(sf.EOS)}")

    heldout = heldout_keys(a.exclude_test) if a.exclude_test is not None else None
    rows = pq.read_table(a.rows).to_pylist()
    # Fetch images file by file and in row order, so each row group is read once.
    rows.sort(key=lambda r: (r["vero_file"], r["vero_row"]))
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate ids in the rows file")

    def check(row):
        """(reason, example, test-set hits): the row's example, or why it is dropped. A test-set match comes first."""
        hits = heldout_hits(row, heldout) if heldout is not None else ()
        if hits:
            return TEST_MATCH, None, hits
        return (*text_example(row, sf, ids, a.max_prompt_tokens, a.max_response_tokens), hits)

    keep = slot = None                                    # --num-shards: rows to keep, {id: (shard, position)}
    if a.num_shards is not None:
        # The survivors ranked by sha256(id) and cut to a multiple of N (the last in that order are trimmed); shard s
        # holds ranks s*shard_rows .. (s+1)*shard_rows-1, in rank order, so every shard is a uniform mix of sources.
        # Fewer survivors than shards: shard_rows = keep = 0, every survivor is trimmed, and the build ends like a
        # --min-rows shortfall (report.json, the summary line, exit 2).
        ranked = sorted((row["id"] for row in rows if check(row)[1] is not None),
                        key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        shard_rows = len(ranked) // a.num_shards
        keep = shard_rows * a.num_shards
        slot = {i: divmod(k, shard_rows) for k, i in enumerate(ranked[:keep])}

    if not a.text_only:
        import datasets
        from huggingface_hub import HfFileSystem
        from PIL import Image
        features = datasets.Features({"id": datasets.Value("string"), "domain": datasets.Value("string"),
                                      "data_source": datasets.Value("string"), "prompt": datasets.Value("string"),
                                      "response": datasets.Value("string"), "image": datasets.Image()})
        fs, cache = HfFileSystem(token=False), {}          # a public dataset: never send a token
    dropped, kept_by_source, shards, buf = collections.Counter(), collections.Counter(), [], []
    max_prompt = max_response = max_total = kept = 0
    matched = collections.Counter()                       # test-set matches by kind ("image", "question", "both")
    if heldout is not None:
        dropped[TEST_MATCH] += 0                          # listed even when nothing matches
    if keep is not None:
        dropped[TRIMMED] += 0

    def flush():
        if not buf:
            return
        path = a.out / f"train-{len(shards):05d}.parquet"
        datasets.Dataset.from_list(buf, features=features).to_parquet(str(path))
        shards.append({"path": path.name, "rows": len(buf), "sha256": file_sha256(path)})
        buf.clear()

    # --num-shards: images are still fetched in (vero_file, vero_row) order; each shard's rows wait in `pending` until
    # the shard is complete, then it is written in rank order. Shards fill in no particular order, so up to every
    # kept image can be held in memory at once.
    pending, filled, written_shards = {}, collections.Counter(), {}
    shard_sources = collections.defaultdict(collections.Counter)

    for row in rows:
        reason, ex, hits = check(row)
        matched.update(hits + (("both",) if len(hits) == 2 else ()))
        if ex is None:
            dropped[reason] += 1
            continue
        if slot is not None and row["id"] not in slot:
            dropped[TRIMMED] += 1
            continue
        if not a.text_only:
            raw = vero_image(row, fs, cache)
            if hashlib.sha256(raw).hexdigest() != row["image_original_sha256"]:
                raise SystemExit(f"{row['id']}: image sha256 differs from image_original_sha256")
            with Image.open(io.BytesIO(raw)) as im:
                im.convert("RGB").load()                  # the pipeline's own first step; fail here, not in training
            record = {"id": row["id"], "domain": row["domain"], "data_source": row["data_source"],
                      "prompt": ex["prompt"], "response": ex["response"], "image": {"bytes": raw, "path": None}}
            if slot is None:
                buf.append(record)
                if len(buf) >= shard_rows:
                    flush()
            else:
                s, pos = slot[row["id"]]
                if s not in pending:
                    pending[s] = [None] * shard_rows
                pending[s][pos] = record
                filled[s] += 1
                if filled[s] == shard_rows:
                    path = a.out / f"train-{s:05d}.parquet"
                    datasets.Dataset.from_list(pending.pop(s), features=features).to_parquet(str(path))
                    written_shards[s] = {"path": path.name, "rows": shard_rows, "sha256": file_sha256(path)}
        if slot is not None:
            shard_sources[slot[row["id"]][0]][row["data_source"]] += 1
        kept += 1
        kept_by_source[row["data_source"]] += 1
        max_prompt, max_response = max(max_prompt, ex["n_prompt"]), max(max_response, ex["n_response"])
        max_total = max(max_total, ex["n_prompt"] + ex["n_response"])
    if not a.text_only:
        flush()
        if slot is not None:
            if pending:
                raise SystemExit(f"internal error: shards {sorted(pending)} incomplete")
            shards = [written_shards[s] for s in sorted(written_shards)]

    report = {"rows_in": len(rows), "rows_out": kept, "text_only": a.text_only, "dropped": dict(dropped),
              "kept_by_source": dict(kept_by_source), "max_prompt_tokens": max_prompt, "max_response_tokens": max_response,
              "max_total_tokens": max_total, "caps": {"prompt": a.max_prompt_tokens, "response": a.max_response_tokens},
              "rows_sha256": file_sha256(a.rows), "system_prompt_sha256": hashlib.sha256(sf.SYSTEM.encode()).hexdigest(),
              "shards": shards}
    if keep is not None:
        written = len(shards) if keep else a.num_shards   # keep == 0 writes no shard
        if kept != keep or (not a.text_only and (written != a.num_shards or any(s["rows"] != shard_rows for s in shards))):
            raise SystemExit(f"internal error: kept {kept} rows in {len(shards)} shards, planned {a.num_shards} x {shard_rows}")
        report["num_shards"], report["rows_per_shard"] = a.num_shards, shard_rows
        report["shard_sources"] = [dict(sorted(shard_sources[s].items())) for s in range(a.num_shards if keep else 0)]
    if heldout is not None:
        report["exclude_test"] = heldout["info"] | {"matched_image": matched["image"],
                                                    "matched_question": matched["question"],
                                                    "matched_both": matched["both"], "rows_dropped": dropped[TEST_MATCH]}
    (a.out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("shards", "shard_sources")} | {"shards": len(shards)},
                     sort_keys=True))
    if kept < a.min_rows or keep == 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
