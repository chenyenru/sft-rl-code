# Track D: per-domain training data for the Qwen3.5-0.8B arms (interface notes for track T)

Code: `data/` (this folder's sibling). Decisions: `TRAINING-PLAN.md` (domains, 2026-12-18) and `DESIGN.md` ("Data per
domain", "The half split"). All four domains are built and in the bucket (2026-12-19 03:33Z).

## Bucket layout (us-east5, `gs://rebecca_east5/qwen35-08b-per-domain/data/`)

```
<domain>/                      domain = math | sql | charts | paperscorer_vision
  manifest.json                written last: sources + revisions + file sha256s, counts, filter drops, lengths
  summary.line                 the one-line build summary
  train/n<N>/full.parquet      N in 500, 1000, 2000, 4000 (paperscorer_vision: 500, 1000, 2000)
  train/n<N>/a3_sft.parquet    the A3 SFT half of size N (half == 0)
  train/n<N>/a3_rl.parquet     the A3 RL half of size N (half == 1)
  dev.parquet                  500 items (n_samples 4)
  test/<bench>.parquet         public benchmark(s)
sql/dbs/<schema_id>.db         SQLite databases of every SQL row (train, dev, test)
charts/images/vero/<sha256>.<ext>, charts/images/chartqa_test/<row>.<ext>    original image bytes
paperscorer_vision/pages/<paper_id>/<k>.png                                  page images (all pages of each paper)
```

`full` serves both A1 (SFT on all N) and A2 (RL on all N). Sizes nest: `train/n500` rows are the first 500 rows of
`train/n1000`, and so on (`order < N`); each half of a smaller size is contained in the same half of every larger size.

## Row schema (every parquet, `data/schema.py` COLUMNS)

| Column | Type | Meaning |
|---|---|---|
| `id` | str | source id (math problem_id, SQaLe question_id, Vero row id, PaperScorer paper_id, `chartqa-<row>`) |
| `domain` | str | math, sql, charts, paperscorer_vision (paperscorer_text only in the paired test file) |
| `split` | str | train, dev, test |
| `bench` | str | test rows: math500, gsm8k_platinum, aime26, sqale_test, chartqa, iclr_balanced_test, iclr_balanced_test_text |
| `order` | int | position in the split's fixed order |
| `group` | str | the split group (math normalized question, SQL schema_id, chart image sha256, paper_id) |
| `half` | int | train: 0 = A3 SFT half, 1 = A3 RL half; -1 otherwise |
| `prompt` | str (JSON) | chat messages: `[{"role": "system"|"user", "content": [{"type": "text", "text": ...}, {"type": "image", "image": "gs://..."}]}]` |
| `prompt_think` | str | rendered prompt, Qwen3.5 template, `enable_thinking=True` (ends `<|im_start|>assistant\n<think>\n`) |
| `prompt_nothink` | str | same, `enable_thinking=False` (ends `<|im_start|>assistant\n<think>\n\n</think>\n\n`) |
| `images` | list[str] | gs:// paths, in prompt order; one `<|vision_start|><|image_pad|><|vision_end|>` per image in the rendered prompts |
| `answer` | str | gold (math answer, gold SQL, chart ground truth, Accept/Reject) |
| `grade` | str (JSON) | grader input; pass it as is to `graders.grade` |
| `trace` | str | teacher reasoning ('' for answer-only domains) |
| `final` | str | teacher final answer after its reasoning (answer-only: the gold in answer format) |
| `sft_target_think` | str | completion after `prompt_think`: `trace + "\n</think>\n\n" + final + "<|im_end|>"` |
| `sft_target_nothink` | str | non-thinking variant **final**: completion after `prompt_nothink`: `final + "<|im_end|>"` |
| `sft_target_nothink_trace` | str | non-thinking variant **trace** (schema v2): completion after `prompt_nothink`: `trace + "\n\n" + final + "<|im_end|>"`; equal to `sft_target_nothink` for rows without a trace (SQL, PaperScorer) |
| `prompt_tokens` | int | tokens of the longer rendered prompt, each `<|image_pad|>` replaced by its image's tokens |
| `image_tokens` | int | tokens of all images under the stage-0 image rule |
| `target_tokens_think`, `target_tokens_nothink`, `target_tokens_nothink_trace` | int | tokens of the targets (`<|im_end|>` counted) |
| `n_samples` | int | eval samples per item (0 for train) |
| `source` | str | sub-source (math: cn_k12, olympiads, ...; charts: data_source; ...) |
| `meta` | str (JSON) | extras (SQL style/difficulty/relevant tables; chart image size; PS pages kept; stage0_bench) |

Train on `prompt_* + sft_target_*` with the loss on the target only. The targets are byte-exact what the pinned chat
template (`stage0/qwen35_chat_template.jinja`, Qwen/Qwen3.5-0.8B @ 2fc06364) renders for the assistant turn after the
generation prompt (`test_data.test_targets_match_template`). `<|im_end|>` is the EOS special token (id 248046); the
tokenizer maps the literal text to it (checked). Tokenizer: the pinned `tokenizer.json` (sha256 5f9e4d49...), with
`tokenizers>=0.22,<1` (tokenizers 1.0 has a different Python API).

**Non-thinking targets: two variants (user 2026-12-18, "we need to try both").** Same rows, files, sizes and halves;
pick the column:

- `sft_target_nothink` (variant **final**): the teacher's answer after `</think>` only, trace dropped. Math: R1's
  worked solution ending in `\boxed{}`; charts: Qwen3.8-27B's short answer.
- `sft_target_nothink_trace` (variant **trace**): the full teacher reasoning as visible text, a blank line, then the
  final answer. With the template's empty think block (the end of `prompt_nothink`), the whole assistant turn is
  `"<think>\n\n</think>\n\n" + trace + "\n\n" + final + "<|im_end|>"`, exactly what the pinned template renders for a
  non-thinking assistant turn with that content (`test_data.test_nothink_trace_variant_matches_template`, byte for
  byte). No trace contains a think tag (the template would re-split it; checked).

The length filter uses the thinking target, which is 2 tokens longer than the trace variant, so every trace-variant
row is within 8,192 tokens. Mean target tokens on the largest size's `full.parquet` (thinking / non-thinking final /
non-thinking trace): math (n4000) 3,182 / 483 / 3,180 (trace max 8,188); charts (n4000) 903 / 165 / 901 (max 3,925);
SQL (n4000) 76 / 73 / 73; PaperScorer (n2000) 9 / 6 / 6. SQL and PaperScorer are answer-only, so their two
non-thinking variants are identical (the column exists in every domain so the schema is one).
Track T's loader reads `sft_target_{suffix}`, so the trace variant is suffix `nothink_trace`.

**Images.** Stored as original bytes. The loader must apply the stage-0 image rule (`stage0/protocol.json` `image`:
RGB, cap at 1,048,576 px, fit to the fixed grid of 5 area tiers x 9 aspects, centred on white; `stage0/images.py`
`cap_pixels` + `to_grid`) so the image tokens match `image_tokens` and the evals.

## Graders (`data/graders.py`)

```python
import sys; sys.path.insert(0, 'experiments/qwen3.5-0.8b/per-domain-arms/data')
import graders
out = graders.grade(row['grade'], completion, enable_thinking, finish_reason='stop', sql_db_root=DBS_DIR)
# out = dict(reward, correct, format_ok, pred, detail); reward = 0.8 * correct + 0.2 * format_ok
```

| grade kind | domains | correct | format_ok |
|---|---|---|---|
| `math` | math | Math-Verify 0.9.0, last `\boxed{}` vs gold (`stage0/score._math`) | finished, and the answer part's last `\boxed{` is closed and non-empty (text after it allowed, as in stage 0) |
| `vero` | charts train/dev | Vero's chart grader (`stage0/third_party/vero_chart`, reward_type + tolerance) | same |
| `chartqa` | charts test | lmms-eval ChartQA relaxed accuracy (`stage0/score._chartqa`) | same |
| `accept_reject` | paperscorer | last `\boxed{}` is Accept/Reject = label | same |
| `sql` | sql | last ```` ```sql ```` block's rows = gold's rows (multiset; ordered only if the gold has ORDER BY), `data/sql_exec.py` | the block parses and executes in 5 s |

The answer part is the text after the last `</think>`; in thinking mode a completion without `</think>` has no
answer (reward 0). An unfinished sample (`finish_reason != 'stop'`) gets 0. Math-Verify uses signal timeouts: call
`grade` in a process's main thread (a process pool). SQL: DBs opened read-only and immutable with a read-only authorizer (no ATTACH, PRAGMA or writes),
one statement, 5 s per query (progress handler), at most 100,000 rows and 64 MiB of result, SQLite heap capped at
2 GiB; it runs in-process (not a sandbox); gold results are cached per process; `SQALE_DB_ROOT` or
`sql_db_root` points at a local copy of `sql/dbs/`.

Deviation from the task text: math uses stage 0's Math-Verify grading on the Qwen-native answer, not
`shared_format.grade_math`, whose format check is the base-model `<think>/<answer>` format; the Math-Verify call is the
same.

CPU tests: `data/test_data.py` (command in its docstring; 17 tests, including end-to-end builds of SQL, charts and
PaperScorer on synthetic inputs with the Hugging Face reads stubbed).

## Domains

### Math (built on the controller, uploaded from the VM, 2026-12-19 03:27Z)

- Source: `olmicro-pool-v1/pool.parquet` (57,799 problems, sha256 f69ba7ec...) with the DeepSeek-R1 traces of the same
  rows of `data/openr1-math-sft-gemma-16384-seed0/sft/train.jsonl` (sha256 6aaf5352...). Built on the controller from
  these local files (`data/build_math.py`).
- Split: `common.split_groups('math', pool, splits.math_group, dev=500, train=None)`; dev is stage 0's dev (checked
  against `runs/splits/math.json`), train is the remaining 57,299 in order.
- Filters (over the first 4,645 train rows examined to reach 4,000): 630 thinking targets over 8,192 tokens (13.6%),
  15 whose final boxed answer does not Math-Verify against the pool answer; drop rate 13.9%. Over the whole train pool
  12.7% of traces exceed the cap (7,267 / 57,299). The cap keeps shorter traces, so the kept set leans easier.
- Sizes: 500 / 1,000 / 2,000 / 4,000; halves 250/250, 500/500, 1,000/1,000, 1,999/2,001; no group in both halves.
  The file `order` is 0..len-1 in every parquet (in an `a3_*` file it is the position within that half; the half of a
  smaller size is a prefix of the same half of a larger size), as track T's loaders require.
- Lengths (4K set): thinking target mean 3,182, p95 7,061, max 8,190; non-thinking target mean 483, max 1,283; prompt
  mean 95, max 444.
- Prompt: problem + "\n\nPlease reason step by step, and put your final answer within \boxed{}." (stage 0's), no
  system message.
- Test: MATH-500 (500, n=4), GSM8K-Platinum (1,209, n=1), AIME 2026 (30, n=16; n is the E4B protocol's, not stated by
  the user), from `experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl` (pins in that folder's
  `eval/protocol.json`).

### Text-to-SQL (built and in the bucket, 2026-12-19 03:30Z)

- Source: `trl-lab/SQaLe-2-text-to-SQL-Queries` @ c6759aea (169,277 train / 8,100 test questions) and
  `trl-lab/SQaLe-2-text-to-SQL-Schemas` @ cd774b9f (8,836 / 423 schemas); SQLite DBs built on the VM with
  `sqale.build_database` (SQaLe 0.2.1), 0 build errors; 4,858 DBs used (train + dev + test) in `sql/dbs/`.
- Phrasing: the first usable of verbose, evidence_supported, structured, casual, requirements_list,
  short_high_level, spelling_grammar_mistakes, short_ambiguous (placeholders skipped with `sqale.is_usable_question`).
  Used: verbose 5,452, structured 27, evidence_supported 21 (train + dev + test).
- Split: ONE question per train schema (the schema is the split group; most schemas, exact halves). Schemas in
  `order_key('sql', schema_id)` order, per schema its questions in `order_key('sql', 'q:' + question_id)` order, the
  first passing question is the schema's item; the first 500 schemas with an item are dev, the rest train. 4,502 schemas
  examined (1 without a passing question), 4,617 questions tried: 4 gold errors, 6 empty gold results.
- Prompt: the CREATE TABLE statements of the question's `relevant_tables` as SQLite stored them in the built DB
  (`sqlite_master.sql`; SQaLe's own subschema, so this is the schema-given setting, not schema linking over the full
  DB of median 113 tables) + the question; answer in a ```` ```sql ```` block. Prompt tokens mean 486, p95 1,054, max
  2,302: none over 4,096. Target (answer-only, `"```sql\n<gold>\n```"`) mean 76 tokens, max 776 (thinking form).
- Filters: prompt <= 4,096 tokens; gold executes in 10 s with 1..100,000 rows (an empty gold result would reward any
  query that returns nothing). Gold rows vs SQaLe's `execution_result` (first 50 rows, multiset): 5,165 agree, 27
  differ, 308 not comparable (> 50 rows); not a filter.
- Sizes: 500 / 1,000 / 2,000 / 4,000; halves exactly N/2 (one row per schema, so they alternate by row).
- Dev: 500 questions from 500 held-out train schemas (n=4). Test `test/sqale_test.parquet`: the first 1,000 passing
  SQaLe test questions in `order_key('sql:test', question_id)` order (1,024 examined, 3 empty gold results), n=1;
  several questions per test schema.
- Reward: `graders.grade` kind `sql`: 0.8 x execution match + 0.2 x the prediction executes. Hosts need `sql/dbs/`
  locally (`SQALE_DB_ROOT`).

### Charts & OCR (built and in the bucket, 2026-12-19 03:33Z)

- Source: the Qwen3.8-27B traces of Vero-600k (`zlab-princeton/Vero-600k` @ a7ee5f0e) "Chart and OCR", merged export
  `~/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged/chart_ocr` (7 parquets, sha256s in
  the manifest), sources chartqa_difficulty, CoSyn_400k_chart, evochart, arxivqa_formatted, ecd_vqa, reachqa (40,885
  rows). Original image bytes read from Vero-600k on the VM (sha256 checked) into `charts/images/vero/`.
- Split: `common.split_groups('charts', rows, image_original_sha256, dev=500, train=None)`; dev is stage 0's dev
  (checked against `runs/splits/charts.json`).
- Decontamination against ChartQA test (`lmms-lab-encoder/ChartQA` @ 9e63b7df, 2,500 rows): same image bytes, a
  near-identical image (256-bit dHash, Hamming <= 10, near-blank hashes not matched), or the same NFKC-normalized
  question. Over the 4,021 train rows examined: 21 dropped (9 image dHash, 12 question, 0 exact image). Dev (not
  filtered, never trained on) has 6 overlaps (5 dHash, 1 question).
- Other filters (trace not `<think>...</think> final`, no closed box, final fails Vero's grader, prompt > 4,096, thinking
  target > 8,192): none dropped a row. Drop rate 0.5% (21 / 4,021).
- Sizes: 500 / 1,000 / 2,000 / 4,000; halves by image group: 255/245, 503/497, 1,004/996, 1,994/2,006 (an image with
  several questions stays in one half).
- Prompt: image + Vero's question text, which already ends in "Please reason step by step, and put your final answer
  within \boxed{}." (stage 0's chart items).
- Test: ChartQA test, all 2,500 rows (human_test + augmented_test), images in `charts/images/chartqa_test/`, grade
  kind `chartqa` (relaxed accuracy), n=1 (my choice; stage 0 ran 500 of them at n=4).
- Lengths are in `charts/manifest.json` (not pulled to the controller).

### PaperScorer Vision (built and in the bucket, 2026-12-19 03:33Z)

- Source: `skonan/PaperScorer-Vision` @ 6b09d6e7 and `skonan/PaperScorer-Text` @ c39ba04e, config openreview-iclr; the
  three release keys of `stage0/protocol.json` (train = iclr-21k train, validation, test = iclr-balanced-test) through
  the Text repo's `manifest.json`; only papers present in both variants. Only the Vision ICLR shards' row groups that
  hold wanted papers were read; 4,267 papers' pages are in `paperscorer_vision/pages/` (all pages of each).
- Train: per label the papers in `order_key('paperscorer', id)` order (stage 0's balanced order, so the 2,000 are stage
  0's train set); order = 2 x rank (+1 for Reject), so size N is the first N/2 of each label. Sizes 500 / 1,000 / 2,000,
  each exactly balanced; halves = rank parity within each label (250/250, 500/500, 1,000/1,000, each half balanced).
  No paper was dropped.
- Dev: stage 0's dev, `splits.balanced('paperscorer', validation, 500)`, n=4.
- Test: the whole test release, 1,667 papers (`test/iclr_balanced_test.parquet`, Vision) and the same papers as Text
  (`test/iclr_balanced_test_text.parquet`, domain `paperscorer_text`), n=4 (for P(Accept) and AUC);
  `meta.stage0_bench` marks stage 0's 500.
- Prompt: PaperScorer's own (system "You are an expert academic reviewer..." + the ICLR preamble + title, abstract and
  one image per page). Cap 24,576 tokens: no page was dropped in any split (train 19,456 pages over 2,000 papers, dev
  4,977, test 16,661: about 10 pages per paper), and no Text test paper was truncated.
- Target: answer-only `\boxed{Accept}` / `\boxed{Reject}` (thinking form: an empty think block).
- Grade kind `accept_reject`. AUC needs P(Accept) from the n samples (or the decision-token log-odds); the grader returns
  the per-sample decision only.

## Build

- Schema v2 (2026-12-19 05:12Z): `data/run_build.py variant --experiment qwen35-08b-per-domain-train-20261218`
  upgraded every published domain in place on the VM (`data/add_trace_variant.py`: the old targets checked against
  `schema.targets(trace, final)`, the two columns added, rows and old columns unchanged, manifest sha256s, `schema`,
  `variants` and `lengths` updated, manifest uploaded last). Same us-east5-b v6e-8, claimed 05:10Z, released 05:12Z.

- Controller: `data/run_build.py math,sql,charts,ps` claims one READY idle us-east5 single-host slice under Jobman
  experiment `qwen35-08b-per-domain-stage0-20261217`, stages the code and the local inputs (math output, chart traces,
  tokenizer) by scp, runs `data/host_build.sh` there as the systemd unit `q35d-<claim>`, polls one status line per
  domain, then stops the unit fenced and releases. Run of 2026-12-19: us-east5-b v6e-8 `rebecca-spare-us-east5-b-v6e8-r158c4fa`,
  claimed 03:14Z, released 03:33Z (claim LOST/closed). No chip was used.
- Each domain is published with manifest.json last; a domain whose manifest is in the bucket is skipped on a rerun.
  One driver at a time: two VMs publishing the same domain at once are not coordinated.
- Math: `data/build_math.py` on the controller (local inputs only), see its docstring.

## Not verified

- Nothing has been read by the MaxText trainer yet (track T's loader requires `order` 0..N-1 per file; that holds).
- Math: the R1 trace and the pool answer agree by Math-Verify for all kept rows; trace quality beyond that is not
  checked. The 8,192-token cap keeps shorter traces, so the kept set leans easier than the pool.
- SQL: the 27 questions whose gold rows differ from SQaLe's `execution_result` were kept (not inspected); the
  `relevant_tables` prompt gives the model SQaLe's own subschema (an easier setting than full-schema text-to-SQL).
  Ties under ORDER BY ... LIMIT can make an equivalent query score 0.
- Charts: the 9 dHash matches were not inspected by eye (they could include different charts with the same layout);
  question matches may drop generic questions that are not true duplicates. The loader must apply the stage-0 image
  rule.
- PaperScorer: zero pages dropped and zero Text truncation at 24,576 tokens (about 10 pages per paper in the Vision
  release) is what the build measured; the Vision release's own page limit was not checked. Possible pretraining leak
  of ICLR 2025-26 decisions (DESIGN.md) is not addressed.
- Per-domain length statistics for charts and PaperScorer are in their bucket manifests, not on the controller.
- Codex reviewed the code three times (findings fixed; see the journal).
