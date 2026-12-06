# Design: bigger packed SFT of Gemma 4 E4B base (draft, 2026-11-30)

Goal: AIME 2026 avg@16 of at least 20% **decontaminated** (29 problems, `aime26-01` excluded) from
`google/gemma-4-E4B` base, under the headline protocol `062355133fcc @ c2eeacf` (16k tokens, t0.6). User
2026-11-30 picked "bigger packed SFT" as the first lever, ahead of distilling from E4B-it.

Status: design only. Nothing built, nothing launched.

## Why data scale, and what is not yet known

- Decoding is ruled out: the gap check scored the best 26K checkpoint 2.9–3.5% even at 32k tokens and t1.0, while
  E4B-it scored 49–50% under every protocol.
- The 60K set is already all of OpenR1-Math we can use. 65,012 problems were eligible after the token cutoff, the
  RL/held-out reservations and the format filter, and the build took 60,000 of them. More OpenR1 alone means
  more traces of the same problems, not more problems.
- **Open question: does more unique data help at matched updates?** So far it's a tie.

  | Checkpoint | Updates | Examples seen | MATH-500 | AIME26 | AIME26 truncated |
  |---|---|---|---|---|---|
  | 26K const 3e-5, epoch 4 | 808 | 103K (4 × 26K) | 44.4 ± 1.8 | 0.6 ± 0.5 | — |
  | 60K const 3e-5, epoch 2 | 936 | 120K (2 × 60K) | 44.9 ± 1.8 | 1.7 ± 0.8 | 72.5% |
  | 26K const 3e-5, epoch 6 | 1212 | 155K | 43.1 ± 1.8 | 1.5 ± 0.9 | — |
  | 26K const ep6 + 202-update cooldown | 1414 | 181K | 54.6 ± 1.8 | 4.6 ± 2.9 (1.9 clean) | — |

  The 26K run plateaus at epochs 4–6 (44 → 43). The **60K epoch-3 eval** (update 1404, a few hours away) is the
  first point where 60K has seen as many updates as 26K epoch 6. If it clearly beats 43.1 on MATH-500, more unique
  data raises the plateau. If it ties, data scale is not the lever and this design should not go ahead at full
  size. **Gate 0 = that result.**
- Packing makes a big set affordable. The packed 60K trial ran one epoch in 87 minutes on one v5p-32
  (≈23 chip-hours vs ≈136 unpacked) with no loss in quality (MATH-L5-dev +3.5 ± 1.0 over unpacked epoch 1, not
  compute-matched).

## Data

Target: about 250K training rows (≈4× the 60K set), at most one trace per problem unless noted. Keep DeepSeek-R1
as the only teacher, so the style matches what's been trained so far and teacher choice doesn't confound the
comparison. A non-R1 teacher (QwQ, E4B-it) is a separate experiment.

| Source | What it adds | Rough size after filters | Notes |
|---|---|---|---|
| OpenR1-Math-220k (current 60K) | competition problems, R1 | 60K | already built (`data/openr1-math-sft-gemma-16384-seed0`) |
| OpenR1 format-filter rescues | 22.8K problems lost to `shared_format`, 16.9K of them `cn_k12` | ≤ 20K | try `normalize_final_box.py`; keep only if the rescued rows pass the same format checks |
| OpenR1 second trace, hard tail | upweights olympiads/aops/amc_aime problems with long correct traces | ≤ 30K | a second correct R1 trace of the same problem; capped to avoid memorization |
| SYNTHETIC-1 human sources (`olympiads`, `aops_forum`, `amc_aime`, `cn_k12`) | R1 traces on NuminaMath problems | 40–100K new after dedupe vs OpenR1 | selector exists (`data/prompts/math/selection_synthetic1.py --sources`); many problems overlap OpenR1, which also draws from NuminaMath |
| OpenMathReasoning (NVIDIA), R1 subset | AoPS competition problems, many long R1 solutions | to be surveyed | the most AIME-like source; licence, teacher split and AIME overlap need checking in stage 1 |

Excluded by design: synthetic NuminaMath sources (`synthetic_math`, `orca_math`, `synthetic_amc`), which the
SYNTHETIC-1 survey found unreliable, and OpenMathInstruct-2, whose labels failed the label check.

Mix target: competition-level problems (olympiads, aops, AMC/AIME-style) at least 50% of rows, since AIME is the
target and `cn_k12` is MATH-level. Keep the existing 16,384-token response cap, so the new rows don't push
truncation up.

### Decontamination and reservations

- Exclude, using the dev-set audit rule (`eval/devset/overlap.py`: word 4/8-gram coverage plus answer match, the
  planted-copy control, and a hand read of flags and near misses):
  - the four test benchmarks (AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500);
  - both hard-math dev panels (MATH-L5-dev and AIME-hist-dev). SYNTHETIC-1's `math` source is MATH train, and
    `amc_aime` and OpenMathReasoning hold historical AIME problems, so overlaps with the dev panels are expected;
  - the 26K RL split and the 500 held-out problems (`data/openr1-math-sft-60k-exclusions/`), so the RL arm keeps
    its pool;
  - duplicates within the new set and against the 60K set.
- Report the drop count per source and per reason. Expect AIME-history sources to lose a large share, as the dev
  build did: only 161 of 962 historical AIME problems survived its decontamination and figure drops.

### Where it's built

The controller is outside GCP and has 16 GB of free disk, so nothing large is built here.

- Survey and build run on a us-east5 TPU VM (or its CPU host). It downloads from Hugging Face in-region, writes to
  `gs://rebecca_east5`, and returns one summary line.
- Small samples for writing and checking the selectors may be streamed here from HF (a few MB, no GCP egress).
- Training hosts read the JSONL from the same bucket. Nothing is copied across regions, and nothing is published
  to HF.

### Stage 1 survey result (2026-11-30)

`bigsft/survey_sources.py` on us-east5-a v5p-32 rfadc (worker 0), 98 minutes. Outputs:
`gs://rebecca_east5/gemma4-e4b-openr1-sftrl/big-sft/survey/` (`survey.json`, `problems-<source>.parquet`, logs).

A problem counts if it has at least one usable R1 trace: correct, in the shared format, and (for OpenMathReasoning)
graded gold-first against `expected_answer`. Each one gets one status, in this order:
- `test` / `dev`: matched against the test benchmarks or the dev panels by `eval/devset/overlap.py`;
- `rl` / `s60k`: exact-text match to the RL split or the 60K set;
- `dup`: already counted under an earlier source;
- `new`: none of the above.

| Source | Usable problems | In the 60K set | RL split | Test / dev | New | New, competition-level | Median new trace |
|---|---|---|---|---|---|---|---|
| OpenR1-Math-220k | 91,996 | 59,884 | 25,819 | 206 / 6 | 5,586 | 2,783 | 7.6K chars |
| SYNTHETIC-1 (human sources) | 152,779 | 21,974 | 485 | 346 / 69 | 128,064 | 35,497 | 6.0K chars |
| OpenMathReasoning (R1, `cot`) | 99,664 | 228 | 224 | 508 / 252 | 94,220 | 73,509 | 10.0K chars |
| **Total new** | | | | | **227,870** | **111,789 (49%)** | |

- New by subsource:
  - SYNTHETIC-1: `cn_k12` 88,059, `olympiads` 31,572, `math` 4,508, `aops_forum` 3,558, `amc_aime` 367.
  - OpenMathReasoning: AoPS high-school olympiads 35,891, AoPS high-school math 34,831, AoPS college math 18,389,
    AoPS contests (AMC/AIME-style) 2,787, MATH train 2,322.
- About 99% of the new problems fit the 16,384-token cap (chars estimate at 2.78 chars per Gemma token).
- OpenMathReasoning: 1.59M R1 rows with an extracted answer were graded. 255K had the wrong final answer, so its
  traces are not all correct and filtering on that grade matters.
- **Gate 1 passes:** 228K new problems (≥ 150K needed), 49% competition-level (≈ the 50% target).
- A ~250K-row set at ≥ 50% competition is reachable:
  - 60K current, about 28K of it competition;
  - plus all 112K new competition problems;
  - plus about 80K of the new `cn_k12` / MATH-level problems.
  - The 24K competition problems in the 60K set with a second usable trace stay a smaller option.

Not yet checked (stage 2):
- **Rewordings against the 60K set, the RL split and each other.** The survey matched those by exact text only, so
  AoPS problems that restate OpenR1 olympiad problems still count as new. Expect the new count to shrink.
- **The full audit.** That means the planted-copy control and a hand read of the flags.
- **"Competition" for OpenMathReasoning is a forum-based estimate.** It counts the AoPS forums except college math.
- **Grading.** The shared `lenient_grade.match` calls `math_verify.verify(pred, gold)`, the reverse of Math-Verify's
  documented order. The survey graded OpenMathReasoning gold-first, but the existing SYNTHETIC-1 selector still uses
  the shared order.

### Stage 2 build (code ready 2026-11-30, waiting for us-east5 capacity)

`bigsft/build_set.py` + `run_build.sh` (5 Codex rounds plus a follow-up, all findings fixed or answered).

Output: `gs://rebecca_east5/gemma4-e4b-openr1-sftrl/data/big-sft-v1/<sha12>-<time>-<rand>/`, holding `sft/train.jsonl`,
`selection.parquet`, `summary.json`, `flags.jsonl.gz`, `audit-samples.json`, logs, and `COMPLETE` (uploaded last).

**Leak screen.** Index on canonicalized text: Unicode math symbols and LaTeX aliases unified, lowercased.

| References | Rule |
|---|---|
| tests, dev, held-out | Conservative: `overlap.flagged` on coverage taken both ways, plus same answer with ≥ 0.10 4-gram coverage (the dev-set design's soft block). A short query contained in an item also counts |
| RL split, 60K set, within-pool dedup | Strict: coverage over the longer problem, operators kept. Flagged at ≥ 0.5, or ≥ 0.3 with an equal answer |

**Controls.** Every test and dev problem, 1,000 RL and all held-out problems are planted in six reformatted
variants and must be caught. Result: 4,294 of 4,294 under seeds 0–2. A 1,000-copy dedup control must catch ≥ 99%,
and catches 1,000 of 1,000.

**Finding: the 60K set overlaps the reserved problems.**
- **RL split:** 5,424 rows are near-duplicates of RL-split problems, from exact copies to rewordings and same-template
  variants. The 60K build excluded the RL problems by ID only, so these slipped in.
- **Test, dev and held-out:** about 1,590 rows match under the conservative rule. They include all 11 MATH-500
  problems the 2026-11-29 audit found by hand.
- **The build drops all ~7,000**, so the base becomes about 53K rows.
- **For the RL arm:** every 60K checkpoint has trained on near-copies of about 5.4K RL-pool problems. RL results
  starting from those checkpoints should note this, or the RL pool should be screened against the 60K set.

The 1-shard local test kept 8,337 new problems from 1 shard of each source. Most OpenR1 problems outside the 60K set
matched the RL split.

### Stage 2 build result (2026-12-02)

Built on try 13 of the second loop, on a us-east5-a v5p-32, after 20 spot preemptions. From try 2 of the second loop on, each try resumed from a bucket cache of the sources already collected. Output prefix in `rebecca_east5`: `gemma4-e4b-openr1-sftrl/data/big-sft-v1/0a9b94894ed5-20261202T061102Z-5de39d34/`, train.jsonl sha256 prefix `0a9b94894ed5`.

| | Rows |
|---|---|
| 60K base kept (7,017 dropped as test, dev, RL or held-out matches) | 52,983 |
| New: OpenR1 | 2,994 |
| New: SYNTHETIC-1 | 62,824 |
| New: OpenMathReasoning | 68,461 |
| **Total** | **187,262** |

- Competition-level share is exactly 50%. The 50% floor capped the set: every competition-level problem is in, so non-competition rows stopped at a 1:1 ratio, short of the 250K target.
- Planted leak control: 4,294 of 4,294 caught. Dedup control: 999 of 1,000.
- New problems dropped as matches:

  | Match | OpenR1 | SYNTHETIC-1 | OMR |
  |---|---|---|---|
  | RL split | 25,581 | 11,027 | 3,809 |
  | Held-out | 1,101 | 1,443 | 835 |
  | Tests | 321 | 1,914 | 1,561 |
  | Dev | 22 | 221 | 464 |
  | 60K set | 1,192 | 47,448 | 3,176 |
  | Within pool | 23 | 17,325 | 17,481 |

  The OpenR1 RL drop is expected, since the RL split comes from OpenR1.
- Not yet checked: the audit samples (`audit-samples.json` in the prefix) have not been read.

## Training recipe

Start from `sft/recipe-60k-packed.json` and change only the data, the epoch count and the schedule:

- Packed, 32 rows of 17,408 tokens per update, fp32 weights, same Adam settings, seed 42.
- **Schedule: warmup–stable–decay.** Constant 3e-5 after 3% warmup. Save full train state (params + optimizer) at
  each epoch end, and branch a cooldown from each one (cosine 3e-5 → 3e-6 over about 10% of an epoch's updates).
  - Why: the best checkpoint so far is exactly that, constant epoch 6 plus a 202-update cooldown (+11.5 MATH-500 over
    epoch 6). It also lets epoch 1, 2 and 3 each get a decayed checkpoint without fixing the run length ahead of
    time. The cooldown code exists (`controller/cooldown.py`).
  - Constant 3e-5 is the LR the packed trial validated. A higher peak (cosine 6e-5 beat constant 3e-5 at equal
    updates) is a possible follow-up, not part of this run.
- Up to 3 epochs, stopping early at a gate.
- Placement: us-east5 v5p-32 (the packed trial's layout), reading and writing `gs://rebecca_east5`.

## Stages, gates and cost

Cost basis: packed 60K epoch ≈ 23 chip-hours, so about 0.38 chip-hours per 1K rows at the 60K mean length. Harder
sources have longer traces, so budget about 0.5 per 1K rows: about 125 chip-hours per 250K-row epoch.

| Stage | What | Chip-hours | Gate to continue |
|---|---|---|---|
| 0 | 60K epoch-3 headline eval (already queued) | 0 new | 60K ep3 clearly beats 26K const ep6 on MATH-500 (43.1): more unique data raises the plateau |
| 1 | Source survey on a us-east5 VM: per source, problems, correct traces, length, overlap with OpenR1 and the dev/test sets, licence | ~2–5 | at least ~150K new decontaminated rows, at least half competition-level |
| 2 | Build the set, run the audit and a packing count | ~5 | audit passes (planted copies caught, flags read by hand) |
| 3 | Epoch 1 + cooldown branch, hard-math dev + headline eval | ~125 + 13 + ~35 | decayed epoch 1 beats the cooldown checkpoint on MATH-L5-dev (29.7 ± 1.8), paired |
| 4 | Epochs 2–3, cooldown branch each, evals | ~250 + 26 + ~70 | stop after epoch 2 if it doesn't beat decayed epoch 1 |
| **Total** | | **≈ 530** (≈ 180 if it stops at stage 3) | |

The budget has 1,503 of 3,000 chip-hours left. Stage 3 alone fits under the auto item cap (250), if the user
wants it to start without the ready mark.

## Expected outcome, honestly

- MATH-500 and MATH-L5-dev should rise if gate 0 passes. Whether AIME follows is the real uncertainty: AIME-hist-dev
  is still at the floor (1.0% for the best checkpoint) and AIME26 truncation is 72% at 60K epoch 2.
- If decayed epoch 3 gets past ~10% clean on AIME 2026 with truncation falling, the next step is RL from it
  (`rl/RL-ARM-DESIGN.md`). If it stays under ~5%, data scale won't reach 20% alone, and the distill-from-E4B-it test
  (shorter traces) moves up.

## Open questions for the user

1. Is OpenMathReasoning (NVIDIA) OK as a source, subject to its licence check in stage 1?
2. Go ahead with stages 1–2 (survey and build, a few chip-hours) now, before gate 0 reports? They're cheap, and
   they're needed either way to know how much new data exists.
3. Stage 3: mark it ready after gate 0, or allow it auto (under 250 chip-hours) if gates 0–2 pass?
