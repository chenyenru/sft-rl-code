# OpenR1-Math-220k (default) · full-data SFT set and grid-first order

Built on 2026-10-22 for the SFT-vs-RL ratio study. The setup is one full-data SFT run rather than separate nested-subset runs: its in-run checkpoints give the learning curve, and they are the SFT starting points of the grid's RL arms. The set is model-agnostic. A trace is used only if it fits the context under both the Qwen3.5-4B-Base and Gemma 4 26B-A4B tokenizers, so both models can train on the same rows in the same order.

- Code: [`build_data.py`](build_data.py).
- Pinned input files: [`raw-files.json`](raw-files.json), which records the LFS sha256 of every parquet file at revision `e4e141ec`.
- Build record: [`manifest-L16384.json`](manifest-L16384.json). It holds the hashes, counts, token lengths and the per-prefix hashes.
- Outputs:
  - `/home/rebecca/openr1-math-sft-20261022/data/build-L16384/` on the us-east5 controller;
  - `gs://rebecca_east5/openr1-math-sft-data/L16384-<train sha256[:16]>/` (create-once, same region).
- Nothing is published to Hugging Face.

## Procedure

1. **Pin.** `open-r1/OpenR1-Math-220k`, config `default` (10 parquet files), revision `e4e141ec9dea9f8326f4d347be56105859b2bd68`. The build refuses to run if any file's sha256 differs.
2. **Trace eligibility.** A generation is eligible when all of these hold:
   - `correctness_math_verify` is true. This is the domain-mix plan's rule; Llama-judge-only problems are not used.
   - `is_reasoning_complete` is true.
   - It has exactly one leading `<think>` and one `</think>`, and a `\boxed` answer after the think block.
   - It fits 16,384 tokens under both tokenizers. The count is prompt plus completion, rendered with each experiment's SFT chat template, as MaxText's SFT path counts it.
3. **Ids.** Some rows have `uuid` = `NaN`. Their id is `row-<file>-<row>`, which is stable because the revision is pinned.
4. **Dedupe** problems on normalized text (NFKC, lower case, alphanumeric words).
5. **Decontaminate** with Olmo 3's SFT rule (Olmo 3 report, Sec. 4.2.1): a problem is removed when at least 50% of an eval item's word 8-grams occur in it, ignoring 8-grams made mostly of 1-character tokens (math symbols), or on an exact normalized match.
   - The eval sets: MATH-500, AIME 2024 (two copies), AIME 2025 (two copies), AIME 2026, the 445-question PostTraining9.8k held-out set and GSM8K test.
   - AIME 2026 postdates the data (Feb 2025), so it checks whether the rule is too loose: more than 3 matches there fails the build.
     - The plain any-shared-8-gram rule removed about 6% in a 1-file dry run, including 69 "matches" to AIME 2026. Those were shared answer boilerplate ("m√n where m and n are positive integers…"), with shares of 0.30–0.38.
     - The full build found one real AIME 2026 match: problem 1 (Patrick, Tanya and Jose on the road) appears verbatim in an `aops_forum` row, so it was online before the contest used it. It is removed. Treat AIME 2026 #1 as possibly seen in pretraining.
   - Matches with a share between 20% and 50% are kept and listed in `decontamination.json` (`audit_kept`).
6. **One trace per problem**, chosen uniformly among the eligible traces with seed 42. Every random choice is sha256(seed, purpose, id), so no choice depends on file order.
7. **Held-out slice.** 500 problems, source-stratified (`heldout-openr1-500.jsonl`). They are never trained on and are not in the grid pool.
8. **Order** (`train.jsonl`, in training order; `order.jsonl` has one record per row: id, source, trace index, tokens, grid tier):
   - First, the grid's **10,000-problem math pool**, source-stratified. Each position takes the source furthest below its quota, so every prefix is within about one row of the source shares.
     - The grid's SFT arms are its first **2,496 / 4,992 / 9,984** rows: whole updates of 32, i.e. updates 78 / 156 / 312.
     - Rows 9,984–9,999 are in the pool but are RL-only in the grid.
     - `grid-pool-10k.jsonl` lists the pool with problem, answer, and arm membership.
   - Then the remaining problems in a seeded shuffle, trimmed to a multiple of 32 so there is no partial last update.
9. **Hashes.** For each prefix (2,496, 4,992, 9,984, 10,000, 19,968, 39,936 and all rows), the manifest records:
   - the sha256 of the jsonl bytes;
   - the sha256 of the sorted id set;
   - its source counts.

## Token lengths

The manifest's `token_lengths` has, per tokenizer:
- every format-valid trace;
- the selected traces, the grid pool and the held-out references;
- completion-only counts;
- per-source distributions;
- the number of problems that would lose every trace at 8,192 / 12,288 / 16,384.

The two tokenizers agree within about 1%.

Rebuild (about 1.5 h on the controller for pass 1, which is then cached; later settings take minutes):

```
tools-venv/bin/python -I build_data.py --raw <dir> --eval-sets <dir> --tokenizers <dir> --out <dir>/build-L16384
```
