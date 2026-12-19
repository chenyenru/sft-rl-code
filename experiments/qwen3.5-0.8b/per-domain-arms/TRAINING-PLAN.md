# Qwen3.5-0.8B per-domain arms: finalized domains and the build to launch them (2026-12-18)

The user finalized the domains on 2026-12-18 and said: "start the runs immediately. you are a harness, monitor the runs
and fix them". This file replaces the domain list in `DESIGN.md` (math, science, OCR, PaperScorer Text/Vision, charts).
Everything else in `DESIGN.md` stands unless this file says otherwise: the arms (A1 full SFT, A2 full RLVR, A3 half SFT
then half RLVR on disjoint halves), SFT 3 epochs, RL 2 passes, the RL recipe, frozen eval protocol, us-east5 and
`rebecca_east5`.

## Domains (user's table, 2026-12-18)

| Domain | Training source | SFT target | Test set (public benchmark) |
|---|---|---|---|
| Math | `olmicro-pool-v1` (the 60K OpenR1-Math set, deduplicated and decontaminated) | DeepSeek-R1 traces | MATH-500 (n=4), GSM8K-Platinum (n=1); AIME 2026 reported, expected near zero |
| Text-to-SQL | SQaLe: `trl-lab/SQaLe-2-text-to-SQL-Queries` + `-Schemas` (MIT; 169,277 train / 8,100 test questions over 8,836 / 423 schemas; split by schema; DBs are built into SQLite from the schemas dataset with the `sqale` library) | none in the user's table; SQaLe ships no traces, so **answer-only: the gold SQL** (decided in session, below) | SQaLe test, execution accuracy (decided in session, below) |
| Charts & OCR (reasoning) | Vero-600k "Chart and OCR" sources ChartQA (difficulty), CoSyn chart, EvoChart, ArxivQA, ECD-VQA, ReachQA, decontaminated against the ChartQA test set | Qwen3.8-27B traces (existing) | ChartQA test (2,500, relaxed accuracy) |
| PaperScorer Vision | `iclr-21k` train split: 2,000 papers, 1,000 accept and 1,000 reject; dev 500 papers from its validation split | answer-only ("No distillation") | `iclr-balanced-test`, 2025-26 papers (n≈1,667): accuracy and AUC; Vision vs Text paired by paper |

Dropped as training domains: Science, OCR page parsing, PaperScorer-Text (PS-Text stays only as the paired eval
reference for PS-Vision, per the table).

## Decisions taken in session to start now (reverse any by telling the session)

1. **Text-to-SQL SFT is answer-only** (the gold SQLite query), like PaperScorer, because SQaLe has no traces and the table
   names none. RL reward: 0.8 x execution match (result sets compared as multisets, order-insensitive unless the gold
   has ORDER BY) + 0.2 x the query parses and executes. Dev: 500 questions from held-out train schemas. Test: SQaLe test,
   a fixed 1,000-question hash subset across its 423 schemas (8,100 in full is too costly per checkpoint).
2. **The 2,000 size runs first** in every domain (it is the LR-sweep size and the only size PS-Vision's 2,000-paper set
   allows in full); 500 and 1K (and 4K for math, SQL, charts) follow. PS-Vision's sizes are 500, 1K, 2K.
3. **Mode** follows the user's rule "Thinking, fall back": stage 0's thinking run failed the gate in every graded
   domain, so each domain uses the non-thinking mode unless the non-thinking stage-0 run (s0-65f80af03903) also fails
   it, in which case thinking at the 8,192 cap is kept and flagged. Text-to-SQL has no stage-0 row yet: its step-0 eval
   is the arms' first eval.
   **Non-thinking SFT targets, both variants** (user 2026-12-18: "we need to try both"). For the domains with teacher
   traces (Math, Charts & OCR), non-thinking SFT runs twice: (a) `final`: the teacher's text after `</think>` only (the
   worked solution; ~480 tokens for math), and (b) `trace`: the full reasoning trace shown as the visible answer, then
   the final answer, after the template's empty think block. Same rows in both (the length filter uses the full trace).
   A1 and A3 run once per variant; A3's RL half starts from each variant's SFT checkpoint. A2 is unaffected, and so are
   SQL and PS-Vision (answer-only).
4. **Text domains first.** Math and Text-to-SQL train on the MaxText text decoder as soon as the 0.8B preset passes
   logit parity. Charts & OCR and PS-Vision need the Qwen3.5 vision tower in MaxText (DESIGN.md, Platform item 3) and
   launch when that passes its image parity gate.

## Build tracks (run in parallel)

- **T: text training path.** MaxText `qwen3.5-0.8b` preset in the `maxtext-olmicro` fork (from the `qwen3.5-4b` preset,
  commit `d1e1677e`), HF -> MaxText conversion on a us-east5 TPU VM into `rebecca_east5`, logit parity against HF,
  then SFT and RL smokes on one slice (template: `experiments/qwen3.5-4b/v6e8-fit/`), then the run launchers.
- **D: data.** Per-domain train lists (2,000 first, nested prefixes, A3 halves), dev and test sets, graders, in a
  common schema, built on a us-east5 VM into `rebecca_east5` (nothing through the controller).
- **V: vision path.** The Qwen3.5 ViT (12 layers, patch 16, 2x2 merge, M-RoPE image positions) in MaxText for the trainer
  and the RL sampler, after `experiments/gemma4-26b-a4b/vero-chart-spatial/DESIGN-RL-IMAGES.md`; gate: parity with HF on
  image prompts.

Progress, decisions and launches are journaled in `harness/JOURNAL.md`.
