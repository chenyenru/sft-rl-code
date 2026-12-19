"""Build the E4B science SFT set from the SCP-116K rules pass, benchmark-overlap drop and near-duplicate drop.

Rows: accepted questions (verify_rules.py) in natural-science domains whose question screen is in --formats, minus
benchmark copy/likely overlaps (benchmark_overlap.py) and near-duplicates (dedup_within.py). For each, the matched
raw R1 trace (shard, row) is rendered in the shared format exactly as the math SFT set
(data/prompts/math/selection.py): target = r1_reasoning_content + "</think>\\n<answer>\\n" + r1_response.strip()
+ "\\n</answer>". A row is kept only when the target passes shared_format.parse (one </think>, non-empty reasoning,
exactly one closed \\boxed{} in the answer), the boxed answer is the one verify_rules matched, the rendered sequence
tokenizes with the prompt as a prefix and a single final <eos>, and it fits 17,408 tokens (16,384 response).

  uv run -q --no-project --python 3.12 --with "tokenizers>=0.22" --with jinja2 --with pyarrow \\
    python -I build_sft.py --rules runs/rules-v5 --overlap runs/overlap-v6 --dedup runs/dedup-v3 \\
    --cache /tmp/science-scp-audit --tokenizer ~/.cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd/tokenizer.json \\
    --out runs/sft-v1

--model olmicro measures tokens with OLMicro's tokens (no BOS, <|endoftext|>) via shared_format.OLMICRO; --max-prompt
drops rows whose prompt is longer (RL's prefill limit); --rl-pool also writes pool.parquet with the same problems in the
same order for RL-Zero (columns of the OLMicro math pool: problem_id, uuid, problem, answer, source, tokens,
prompt_tokens; plus format and answer_letter, the option letter of a multiple-choice key, which verify_rules.part_match
grades by letter only).
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data/prompts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_format as fmt  # noqa: E402  pylint: disable=wrong-import-position
from verify_rules import option_letter, question_key  # noqa: E402  pylint: disable=wrong-import-position
MODELS = {"gemma4": fmt.GEMMA4, "olmicro": fmt.OLMICRO}
OPTION_LABEL = re.compile(r"(?<![\w\\])(?:\(([A-Ja-j])\)|([A-Ja-j])[.)])(?=\s)")
GIVEAWAY = re.compile(r"(?i)\b(?:correct|right|true|final)\s+(?:answer|option|choice|statement)\s+(?:is|are)\b"
                      r"|\b(?:the\s+)?answer\s+is\b|\bsolution\s*[:*]")


def mc_prompt_problem(question, letter):
    """Why a multiple-choice question (letter key) is unusable, or None: its option list must be in the text as a run of
    labels starting at A (at least A, B, C and the key's letter), each followed by some text before the next label."""
    marks = [(next(g for g in m.groups() if g).upper(), m.start(), m.end()) for m in OPTION_LABEL.finditer(question)]
    labels = {label for label, _, _ in marks}
    if not {"A", "B", "C", letter} <= labels:
        return "mc_options_missing"
    if len(marks) != len(labels):
        return "mc_options_ambiguous"   # a label used twice, e.g. two '(c)' options
    bounds = [start for _, start, _ in marks[1:]] + [len(question)]
    for (_, _, end), start in zip(marks, bounds):
        if not question[end:start].strip(" \t\n\\,;.?"):
            return "mc_options_missing"   # an empty option, e.g. '(a)   (b)' or a trailing '(c) '
    return None

MAX_LENGTH, MAX_RESPONSE = 17408, 16384
BATCH = 128   # rows are trimmed to a multiple: MaxText repeats the data before batching, so epoch ends stay exact
SELF_CONTAINED = ("open", "multiple_choice", "multiple_choice_or_subparts", "binary_choice", "closed_question_style")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--dedup", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--formats", default="open", help=f"comma list from {SELF_CONTAINED}")
    parser.add_argument("--seed", type=int, default=42, help="row order shuffle")
    parser.add_argument("--model", choices=sorted(MODELS), default="gemma4", help="whose tokens set the length limits")
    parser.add_argument("--max-prompt", type=int, default=0, help="drop rows whose prompt is longer (0: no limit)")
    parser.add_argument("--rl-pool", action="store_true", help="also write pool.parquet (same problems, same order)")
    args = parser.parse_args()
    tokens = MODELS[args.model]
    formats = set(args.formats.split(","))
    assert formats <= set(SELF_CONTAINED), formats

    flagged = json.loads((args.overlap / "flagged-keys.json").read_text())
    overlap = set(flagged["copy"]) | set(flagged["likely"])
    near_dup = set(json.loads((args.dedup / "dropped-keys.json").read_text()))
    accepted = [json.loads(line) for line in (args.rules / "accepted.jsonl").open(encoding="utf-8")]
    counts = Counter(accepted=len(accepted))
    chosen = []
    for row in accepted:
        if not row["in_focus"]:
            counts["not_natural_science"] += 1
        elif row["format"] not in formats:
            counts[f"format_{row['format']}"] += 1
        elif row["key"] in overlap:
            counts["benchmark_overlap"] += 1
        elif row["key"] in near_dup:
            counts["near_duplicate"] += 1
        elif option_letter(row["gold"]) and (why := mc_prompt_problem(row["question"], option_letter(row["gold"]))):
            counts[why] += 1
        elif GIVEAWAY.search(row["question"]):
            counts["answer_in_question"] += 1   # e.g. a pasted worked solution ending 'the correct answer is 6'
        else:
            chosen.append(row)
    counts["selected"] = len(chosen)

    by_shard = defaultdict(list)
    for row in chosen:
        by_shard[row["shard"]].append(row)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.token_to_id(tokens.eos) != tokens.eos_id:
        raise SystemExit(f"{args.tokenizer} is not the {args.model} tokenizer ({tokens.eos} != id {tokens.eos_id})")
    special = {tid for tid, t in tokenizer.get_added_tokens_decoder().items() if getattr(t, "special", False)}
    kept, lengths = [], []
    for shard, rows in sorted(by_shard.items()):
        table = pq.read_table(args.cache / shard, columns=["problem", "r1_reasoning_content", "r1_response"])
        for row in rows:
            raw = {name: table.column(name)[row["row"]].as_py() for name in table.column_names}
            if not raw["problem"] or question_key(raw["problem"]) != row["key"]:
                counts["drop_trace_not_this_question"] += 1   # stale shard or wrong row offset
                continue
            reasoning, response = raw["r1_reasoning_content"], raw["r1_response"]
            if fmt.THINK_END in reasoning or fmt.THINK_END in response or "<answer>" in response:
                counts["drop_tags_inside_trace"] += 1
                continue
            target = f"{reasoning}{fmt.THINK_END}\n{fmt.ANSWER_OPEN}\n{response.strip()}\n{fmt.ANSWER_CLOSE}"
            parsed = fmt.parse(target + tokens.eos, eos=tokens.eos)
            if not parsed.valid:
                counts["drop_format_" + parsed.reason.split(" (")[0]] += 1
                continue
            if row["kind"] != "multi_part" and parsed.result != row["pred"]:  # multi-part preds are re-joined parts
                counts["drop_box_differs_from_graded"] += 1
                continue
            question = row["question"]
            try:
                prompt = fmt.prompt_ids(question, tokenizer, tokens=tokens)
                full = tokenizer.encode(fmt.render(question, target, tokens=tokens), add_special_tokens=False).ids
            except ValueError:
                counts["drop_token_boundary"] += 1
                continue
            if full[:len(prompt)] != prompt or full[-1:] != [tokens.eos_id] or full.count(tokens.eos_id) != 1:
                counts["drop_token_boundary"] += 1
                continue
            if args.max_prompt and len(prompt) > args.max_prompt:
                counts["drop_prompt_over_limit"] += 1
                continue
            if len(full) > MAX_LENGTH or len(full) - len(prompt) > MAX_RESPONSE:
                counts["drop_over_token_limit"] += 1
                continue
            completion = full[len(prompt):]
            if any(t in special for t in completion[:-1]):
                counts["drop_control_token_in_completion"] += 1   # MaxText masks them, the batch check rejects <bos>
                continue
            if tokenizer.encode(tokenizer.decode(completion, skip_special_tokens=False),
                                add_special_tokens=False).ids != completion:
                counts["drop_completion_retokenizes_differently"] += 1   # MaxText decodes and re-tokenizes it
                continue
            lengths.append(len(full))
            kept.append(dict(row=row, messages=fmt.messages(question, target), tokens=len(full), prompt_tokens=len(prompt)))
    counts["kept"] = len(kept)

    random.Random(args.seed).shuffle(kept)
    if len(kept) < BATCH:
        raise SystemExit(f"only {len(kept)} rows: fewer than one batch")
    counts["trimmed_to_batch_multiple"] = len(kept) % BATCH
    kept = kept[:len(kept) // BATCH * BATCH]
    counts["kept"] = len(kept)
    lengths = sorted(item["tokens"] for item in kept)
    args.out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as train, \
            (args.out / "provenance.jsonl").open("w", encoding="utf-8") as prov:
        for item in kept:
            line = json.dumps({"messages": item["messages"]}, ensure_ascii=False) + "\n"
            sha.update(line.encode("utf-8"))
            train.write(line)
            r = item["row"]
            prov.write(json.dumps(dict(key=r["key"], domain=r["domain"], format=r["format"], kind=r["kind"],
                                       method=r["method"], gold=r["gold"], pred=r["pred"], shard=r["shard"],
                                       row=r["row"], tokens=item["tokens"]), ensure_ascii=False) + "\n")
    pool_sha = None
    if args.rl_pool:
        import pyarrow as pa  # pylint: disable=import-outside-toplevel
        rows = []
        for item in kept:
            r, problem = item["row"], item["messages"][1]["content"]
            rows.append(dict(problem_id=hashlib.sha256(problem.encode("utf-8")).hexdigest()[:16], uuid=r["key"],
                             problem=problem, answer=r["gold"], source=r["domain"], tokens=item["tokens"],
                             prompt_tokens=item["prompt_tokens"], format=r["format"],
                             answer_letter=option_letter(r["gold"]) or ""))
        assert len({x["problem_id"] for x in rows}) == len(rows), "duplicate problem ids"
        pq.write_table(pa.Table.from_pylist(rows), args.out / "pool.parquet")
        pool_sha = hashlib.sha256((args.out / "pool.parquet").read_bytes()).hexdigest()
    summary = dict(
        source="EricLu/SCP-116K raw R1 traces (parquet convert 531028e0), keys shizhediao/SCP-116K-cleaned@ef01542b",
        inputs=dict(rules=str(args.rules), overlap=str(args.overlap), dedup=str(args.dedup)),
        model=args.model, max_prompt=args.max_prompt or None, pool_parquet_sha256=pool_sha,
        by_format=dict(Counter(item["row"]["format"] for item in kept).most_common()),
        multiple_choice_letter_keys=sum(bool(option_letter(item["row"]["gold"])) for item in kept),
        formats=sorted(formats), seed=args.seed, counts=dict(counts),
        train_jsonl_sha256=sha.hexdigest(), rows=len(kept),
        tokens=dict(total=sum(lengths), mean=round(sum(lengths) / max(len(lengths), 1)),
                    median=lengths[len(lengths) // 2] if lengths else 0,
                    p90=lengths[int(0.9 * len(lengths))] if lengths else 0, max=lengths[-1] if lengths else 0),
        by_domain=dict(Counter(item["row"]["domain"] for item in kept).most_common(25)),
        by_method=dict(Counter(item["row"]["method"] for item in kept).most_common()),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_domain"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
