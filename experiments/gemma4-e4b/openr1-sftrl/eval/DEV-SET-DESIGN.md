# Hard-math dev set for choosing AIME-oriented recipes (design, 2026-11-29)

Status: the data set is built; the runner is being built; validation hasn't run. The user asked for it on 2026-11-29
("Yes, design it") after the question "do we have any preliminary conclusion about how to make aime2026 score higher",
then approved the build ("OK to do the HF downloads, build it").

## Build outcome (2026-11-29)

`eval/devset/build_devset.py` writes `eval/devset/`. A rebuild from the pinned inputs is byte-identical, and
`test_build_devset.py` passes 15 tests.

- **Panel A, 400 problems:**
  - Of 1,324 MATH test L5 problems, 134 are in MATH-500, 14 have text answers, 7 box more than one distinct answer and
    6 refer to a figure that isn't in the text. That leaves 1,163 candidates; 761 survive decontamination and the hand-drop list (`MANUAL_DROP`) and 400 are sampled by subject.
  - Answer extraction (the last `\boxed{}`) matches MATH-500's own answer field on all 500 of its problems.
- **Panel B, 155 problems (reduced from the planned 200):**
  - 962 AIME problems (1983–2025). 22 are dropped because they need a figure that isn't in the text (image filenames,
    or "shown/figure/diagram" without Asymptote code). Only 161 survive decontamination and the hand-drop list: most historical AIME problems
    are already in the 26K set, the 60K set or the RL split.
  - The survivors skew hard toward problems 14–15, with only a handful of problem 1s. Expect accuracy near the floor;
    the validation run decides whether Panel B stays.
- **Decontamination rule:** the audit rule plus two dev-only soft blocks. A candidate is dropped (and two candidates
  are linked as duplicates) when a training, RL, held-out or test match has 4-gram coverage of at least 0.25, or has the
  same answer and coverage of at least 0.10. Reviews found same-problem rewordings that the audit rule missed:
  - at 0.25–0.36 with differently written answers (`sqrt(74)` vs `74`, `3/2` vs `1.5`, 87.5° vs 175/2, an AIME 1997
    variant);
  - at 0.08–0.19 with the same answer (`\log` vs `\ln`, `\root 4\of5` vs `\sqrt[4]{5}`, ounces vs deciliters, a
    paraphrased AIME "magician" problem).

  Every remaining pair in the 0.21–0.245 band, and the top 22 same-answer pairs at 0.04–0.10, were read by hand; none
  is a copy.
- **Known limit:** lexical matching can't rule out a rewording that changes the answer's form and shares under about
  0.10 of the wording. Expect a small residual.
- **Control:** a reformatted copy of every candidate was caught.
- **Exclusions:** 38 unused OpenR1 problems match dev problems. They're in `eval/devset/openr1-exclusions.txt`, and
  future data builds must exclude them.
- **Codex:**
  - Review 1 found the RL rewording at 0.25, a wrong gold answer (the solution derives −3, then a trailing note boxes
    3), seven figure-dependent AIME prompts, and gaps in duplicate linking, cache-ID trust, `--check` and escaped
    braces.
  - Review 2 found six same-answer rewordings at 0.08–0.19, two unreliable golds, and unpinned OpenR1 answers.
  - Review 3, a semantic scan, found nine relabeled or reframed duplicates that word overlap can't see (colorings,
    relabeled digits, a reworded 27-card problem) and three golds that don't hold as written. They're dropped by hand
    with reasons in `MANUAL_DROP`. Each round found fewer, but expect a residual of about 1% semantic overlap.

  All are fixed.

## Why we need it

- **AIME 2026 can't rank recipes yet.** On the clean set (`aime26-01` removed, see `HANDOFF.md`) every SFT checkpoint
  scores 0–1.3% with a standard error of about 0.9 points. The best checkpoint solves 4 of 30 problems at least once in
  16 samples. One problem moves pass@16 by 3.3 points.
- **The current screen selects on test problems.** `math-screen` uses 200 MATH-500 problems, and MATH-500 is a
  headline benchmark. Picking recipes on it and then reporting it overstates the winner.
- **The goal is a selection metric:** frozen, decontaminated, disjoint from every test benchmark, hard enough to show
  hard-problem ability, and not stuck at the floor the way AIME is now.

## Calibration from existing results

Per-problem outcomes come from `runs/.../analysis/per_problem_counts.py`, which reads each label's `summary.json`
in-region and checks it against the published results. Accuracy (%) on MATH-500 by level:

| Checkpoint | L1 | L2 | L3 | L4 | L5 | L5 pass@4 | L5 finished (valid) | AIME 2026 problems solved |
|---|---|---|---|---|---|---|---|---|
| base | 22.1 | 18.6 | 12.1 | 8.2 | 2.4 | 9.0 | 14.0 | 1 / 30 |
| constant 3e-5, epoch 1 | 59.9 | 44.2 | 27.1 | 17.8 | 6.7 | 17.2 | 28.7 | 0 |
| constant 3e-5, epoch 3 | 74.4 | 57.8 | 46.4 | 32.6 | 16.6 | 28.4 | 49.8 | 2 |
| constant 3e-5, epoch 4 | 76.7 | 64.2 | 53.3 | 37.7 | 20.1 | 39.6 | 66.4 | 2 |
| cosine 6e-5, epoch 3 | 84.9 | 67.2 | 59.3 | 46.9 | 25.6 | 44.8 | 59.9 | 4 |
| 60K data, epoch 1 | 64.0 | 50.6 | 32.9 | 22.1 | 12.1 | 22.4 | 33.2 | 1 |

(The L5 subset has 134 problems; the full table for 12 labels comes from `calibrate.py` in the design scratch.)

- **MATH Level 5 is the useful band.** SFT checkpoints score 6–26% there, and recipe effects are large. For example,
  cosine 6e-5 gains +11.4 points from epoch 2 to epoch 3. AIME 2026 sits at the floor.
- **AIME solves rise with L5 accuracy:** 0–1 problems solved at L5 ≈ 6–12%, 4 at 25.6%. That's weak evidence, but it
  points the same way. A competition-hard dev set at L5 difficulty measures the ability AIME needs, at a resolution
  we can see.

## Size: power analysis

Paired differences between two checkpoints on the same problems (n = 4 samples per problem) have a per-problem sd of
22–26 points on L4–L5 problems. Checkpoints correlate at r = 0.63–0.78 across problems.

| Problems (n = 4) | SE of a paired difference |
|---|---|
| 200 | 1.5–1.9 points |
| 400 | 1.1–1.3 points |
| 600 | 0.9–1.1 points |

Most of that sd is sampling noise, so what matters is total samples (problems × n): 1,600 samples gives about ±1.2.
**400 problems × 4 samples** detects a 2.5-point difference at 2 SE. That's smaller than the effects we've seen so far
(+3.5 to +11 points between epochs).

## Recommended composition

**Panel A, primary: MATH-L5-dev, 400 problems × 4 samples.**
- Source: MATH test Level 5 problems that are not in MATH-500. MATH's test split has 1,324 L5 problems and MATH-500
  holds 134 of them, which leaves about 1,190 (to be confirmed on download).
- Selection: a seeded sample stratified by the 7 subjects, after decontamination.
- Grading: Math-Verify on the LaTeX answer, as for MATH-500.
- Rationale: it's the calibrated band, the same answer format and grader as a headline benchmark, competition-style
  (largely AMC 12/AIME-derived), and the pool is large enough after filtering.

**Panel B, secondary (keep or drop after validation): AIME-hist-dev, about 200 problems × 4 samples.**
- Source: historical AIME problems (1983–2025, integer answers 0–999) that are in none of our training or RL sets.
- Rationale: it's the exact AIME format, so we can check that Panel A gains carry over toward AIME.
- Risks: accuracy may sit near the floor (older and earlier-numbered problems are easier, which helps). The base
  model has probably seen these problems in pretraining; that affects every checkpoint equally, so recipe rankings
  are still usable but absolute levels are not.
- Report it next to Panel A; don't select on it alone.

**Considered and not chosen:**
- MathArena 2025 sets (AIME 2025, HMMT, BRUMO, SMT, CMIMC; about 200 problems): freshest and AIME-like, but at the
  floor (HMMT is harder than AIME) and small.
- OpenR1 held-out or unused hard problems: in-distribution with the SFT data, R1-consensus answers are noisy, and they
  aren't AIME-like in source mix.
- Omni-MATH and OlympiadBench: heavy source overlap with OpenR1 (`aops_forum`, `olympiads`, `cn_contest`), so
  decontamination would remove much of them and leave a biased remainder.

## Decontamination

- **Check against:**
  - the 26K SFT set (`~/e4b-sft-data/train-index.jsonl.gz`);
  - the 60K SFT set (`data/openr1-math-sft-gemma-16384-seed0`);
  - the 26K RL split (25,909 problem IDs in `data/openr1-math-sft-60k-exclusions/rl-problems.txt`; their texts come
    from the OpenR1 default split by `sha256(problem)[:16]`);
  - the 500 held-out problems;
  - the four test benchmarks (AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500);
  - duplicates within the dev set.
- **Method:** the same overlap check used for the 2026-11-29 contamination audit: word 4- and 8-gram coverage plus an
  answer match, a planted-copy control that must catch every plant, and a hand read of every flag and near miss.
  Flagged problems are dropped and listed with a reason. On MATH-500 the audit found 2.2% contaminated; L5 is
  AMC/AIME-heavy, so expect about 3–5%.
- **Freeze:** the dev IDs and their SHA-256 go into the protocol. Every future data build excludes them
  (`build_balanced_sft.py --exclude-problems`, plus the lencap/cooldown/RL builders).

## Protocol and runner

- **Protocol `e4b-hardmath-dev-v1`:** the pinned protocol (`062355133fcc` @ `c2eeacf`) with only the benchmark list,
  samples and chunks changed. Prompt, temperature 0.6, top_p 0.95, the 16,384-token cap, engine settings, conversion
  and Math-Verify grading stay as pinned. That way dev numbers line up with the headline eval and the gap check
  separates out the effect of the cap.
- **No host-code change:**
  - The pinned `aggregate.py` knows only the ID prefixes `aime26`, `math500` and `gsm8kp`. So dev rows reuse
    `math500-<hash>` (Panel A) and `aime26-<hash>` (Panel B) inside their own protocol, the way `screen_eval.py` does
    for its subset.
  - The controller relabels them `math_l5_dev` / `aime_hist_dev` in the local result files.
  - Outputs go to their own prefix, the dev protocol's SHA, so they can't mix with real MATH-500 or AIME results.
- **Runner:** a subclass of `controller/eval_60k.py`, like `screen_eval.py`. It stages `protocol.json` and the dev
  `benchmarks.jsonl` (about 300 KB base64, a push into GCP that costs nothing) and checks their SHA-256 on the host.
  It runs on one us-east5-a v5p-16 or v5p-32 and reads labels from experiment manifests (`runs/<EXP>/checkpoints.json`).
- **Use:** the dev set replaces the MATH-500 screen for choosing recipes (cooldown, length cap, packed vs unpacked,
  the RL arm). The headline eval (AIME 2026, MATH-500, GSM8K-P) runs only on finalists.

## Cost (estimates)

- **Panel A:** 1,600 samples at about 11–12K tokens (L5 sits between MATH-500's 8.4K and AIME's 14K mean) is about
  18M tokens. A full headline eval is 27M tokens and about 16.4 chip-hours on a v5p-32, so Panel A is roughly 11
  chip-hours plus 3–5 for setup, conversion and engine start. **About 14–16 chip-hours per checkpoint.**
- **Panel B:** about 7 chip-hours more at n = 4, or about 3.5 at n = 2.
- For comparison, AIME 2026 is about 25% of every headline eval's tokens and currently tells us nothing.

## Validation before adoption (about 45–60 chip-hours)

Run Panel A (and B) on three checkpoints that span the L5 band: constant 3e-5 epoch 1 (6.7%), epoch 4 (20.1%) and
cosine 6e-5 epoch 3 (25.6%). Add the instruction-tuned E4B if the gap-check setup can run it. Adopt the set if:
1. the three checkpoints rank as they do on MATH-500 L5;
2. the best SFT checkpoint scores 15–40% (neither floor nor ceiling);
3. the measured paired SE is at most 1.5 points;
4. the instruction-tuned model scores well above the best SFT checkpoint (headroom);
5. Panel B: keep it only if the best checkpoint is at least about 5% and its ranking agrees with Panel A.

### Validation results (2026-11-30, protocol ead5488e10ee, n = 4)

| Checkpoint | MATH-L5-dev correct/total | acc % ± SE | trunc | AIME-hist-dev correct/total | acc % ± SE | trunc |
|---|---|---|---|---|---|---|
| constant 3e-5, epoch 1 (update 202) | 114/1600 | 7.1 ± 0.9 | 0.68 | 2/620 | 0.3 ± 0.2 | 0.85 |
| constant 3e-5, epoch 4 (update 808) | 321/1600 | 20.1 ± 1.5 | 0.32 | 10/620 | 1.6 ± 0.6 | 0.47 |
| cosine 6e-5, epoch 3 (update 606) | 396/1600 | 24.8 ± 1.6 | 0.35 | 13/620 | 2.1 ± 0.8 | 0.61 |

First manifest label after validation (2026-11-30, same protocol): lencap cap10240 cosine 6e-5, epoch 2 (update 346,
`sft-lencap/lencap-cap10240-lr6e-5-2ep/checkpoints/1384/model_params`): MATH-L5-dev 317/1600, 19.8 ± 1.5, trunc 0.34;
AIME-hist-dev 4/620, 0.6 ± 0.3, trunc 0.58; 13 samples with several boxes. Its random control arm (same update, `sft-lencap/lencap-ctrl10240s0-lr6e-5-2ep/checkpoints/1384/model_params`): MATH-L5-dev 304/1600, 19.0 ± 1.6, trunc 0.45; AIME-hist-dev 2/620, 0.3 ± 0.2, trunc 0.74; 12 samples with several boxes. Cap minus control, paired: L5 +0.8 ± 1.2, AIME-hist +0.3 ± 0.3. Epoch 1 (update 173, `sft-lencap/lencap-cap10240-lr6e-5-2ep/checkpoints/692/model_params`), cap arm: MATH-L5-dev 127/1600, 7.9 ± 1.0, trunc 0.33, format-valid 0.65; AIME-hist-dev 2/620, 0.3 ± 0.2, trunc 0.55; 35 samples with several boxes across both panels (2026-11-30). Control arm, epoch 1 (update 173, `sft-lencap/lencap-ctrl10240s0-lr6e-5-2ep/checkpoints/692/model_params`): MATH-L5-dev 139/1600, 8.7 ± 1.0, trunc 0.44, format-valid 0.55; AIME-hist-dev 5/620, 0.8 ± 0.4, trunc 0.68; 8 samples with several boxes across both panels. Cap minus control at epoch 1, paired over problems: L5 −0.8 ± 0.9, AIME-hist −0.5 ± 0.4. As at epoch 2, no accuracy effect; the cap arm truncates less.

Cooldown checkpoint (2026-11-30, same protocol ead5488e10ee): constant 3e-5 epoch 6 + 202-update cosine cooldown to
3e-6 (update 1414, `sft-full/full-fp32w-const-lr3e-5-cooldown202-f10/checkpoints/2828/model_params`): MATH-L5-dev
475/1600, 29.7 ± 1.8, trunc 0.31, format-valid 0.69; AIME-hist-dev 6/620, 1.0 ± 0.5, trunc 0.68; 11 samples with
several boxes across both panels. Paired over problems on MATH-L5-dev: +4.9 ± 1.2 over cosine 6e-5 epoch 3 and
+9.6 ± 1.2 over constant epoch 4, the same direction as on MATH-500 (54.6 vs 50.7). AIME-hist-dev: −1.1 ± 0.7 and
−0.6 ± 0.6 (Panel B is too close to the floor to rank checkpoints). Constant epoch 6 alone has no dev result.

60K packed trial, epoch 1 (2026-11-30, same protocol ead5488e10ee; update 563,
`sft-packed/packed-fp32w-sft60k-const-lr3e-5-ep1/checkpoints/563/model_params`): MATH-L5-dev 218/1600, 13.6 ± 1.3,
trunc 0.60, format-valid 0.40; AIME-hist-dev 1/620, 0.2 ± 0.2, trunc 0.86; 4 samples with several boxes. Its unpacked
comparison (60K constant 3e-5 epoch 1 from the main run, `sft-full/full-fp32w-sft60k-const-lr3e-5/checkpoints/1872`)
scored MATH-L5-dev 162/1600, 10.1 ± 1.1, trunc 0.64; AIME-hist-dev 2/620, 0.3 ± 0.2, trunc 0.85 (same protocol,
finished 2026-11-30 14:06Z on v5p-16 r091). Paired over problems (packed minus unpacked): MATH-L5-dev +3.5 ± 1.0
(400 problems), AIME-hist-dev −0.2 ± 0.3 (floor). Caveat: the arms are not matched in compute. Packed epoch 1 is 563
updates of 32 packed rows of 17,408 tokens; unpacked epoch 1 is 468 updates of 128 unpacked rows. Both cover the 60K set
once. So this shows that packing did not hurt at one epoch. It does not isolate the cause of the gain (more optimizer
steps or the packing itself).

Instruction-tuned model and IT SFT (2026-11-30, same protocol ead5488e10ee, shared SFT prompt, not the IT chat
template; v5p-32 r15db). `it-base` is `google/gemma-4-E4B-it` @ ee0ef60 converted to MaxText
(`afterpretraining/gemma4-e4b/it-maxtext-ee0ef602/0/items`): MATH-L5-dev 1357/1600, 84.8 ± 1.5, trunc 0.60,
format-valid 0.00 (it never emits `<eos>` under this prompt, so 60–69% of samples run to 16k; accuracy comes from the
boxed answer before the cap); AIME-hist-dev 179/620, 28.9 ± 3.2, trunc 0.69. `itsft-ep1` (IT + 26K SFT, 267 packed
updates, LR 1e-5 cosine, `sft-it/itsft26k-fp32w-cos1e-5-packed/checkpoints/267/model_params`, metadata sha256
0d0fd2e5...): MATH-L5-dev 1260/1600, 78.8 ± 1.7, trunc 0.12, format-valid 0.87, mean 5.9K tokens; AIME-hist-dev
164/620, 26.5 ± 3.0, trunc 0.54, format-valid 0.46; 19 samples with several boxes. Paired over problems (itsft minus
it-base): MATH-L5-dev −6.1 ± 1.4 (400 problems), AIME-hist-dev −2.4 ± 2.0 (155). So the short SFT taught the IT model
to stop (truncation 0.60 → 0.12 on L5) but lowered L5 accuracy; on AIME-hist-dev the drop is within noise. This
checks criterion 4 below: the dev set separates the IT model from every base SFT checkpoint (84.8 vs at most 29.7), and
Panel B is well above the floor for IT-initialized models (26–29%), though not for base SFT checkpoints. Unverified:
it-base under its native chat template on this dev set.

The paired differences over problems on MATH-L5-dev are: epoch 4 minus epoch 1, +12.9 ± 1.2, and cosine epoch 3
minus constant epoch 4, +4.7 ± 1.2. On AIME-hist-dev the same pairs are +1.3 ± 0.7 and +0.5 ± 0.7. Against the adoption
criteria above:

1. The ranking matches MATH-500 L5 (6.7 / 20.1 / 25.6). Met.
2. The best checkpoint scores 24.8%. Met.
3. The paired SE is 1.2. Met.
4. The instruction-tuned model has not been run. Not checked.
5. Panel B's best is 2.1%, below the 5% bar. Panel B fails and should be dropped.

The adoption decision belongs to the user. Truncation counts are taken from the result JSONs; extraction failures in
cosine epoch 3 were 5 samples with several boxes. Each checkpoint is the sweep's `checkpoints/<microbatch>/model_params`
named in its result file.

## Build steps

1. **Data (needs your OK).** Public Hugging Face reads on this controller, about 50–80 MB, no GCP egress:
   - the full MATH test set with answers, at a pinned revision;
   - a historical AIME set (only if Panel B is kept);
   - the `problem` column of OpenR1-Math's default split, to recover the RL-split texts for decontamination.

   An earlier Hugging Face read from this session was blocked by the permission check, so this needs explicit
   approval.
2. **Builder:** `eval/devset/build_devset.py`, which pins sources and SHA-256s, takes a seeded stratified sample, runs
   decontamination, and writes `benchmarks.jsonl` and `protocol.json`. It gets tests and a Codex review.
3. **Runner:** `controller/dev_eval.py` (subclassing `eval_60k`/`screen_eval`) with its service and tests, and a Codex
   review. Then register it in `harness/experiments.json` and add the plan item.
4. **Validation run** (above), then switch recipe screening to the dev set.

## Open decisions

- Panel B: include it now, or add it only if Panel A validates?
- Size: 400 × 4 (recommended, ±1.2) or 800 × 2. That's the same cost and SE, with less dependence on which problems
  were sampled, but it needs the larger pool to survive decontamination.
- Whether to stop the AIME 2026 part of routine evals (25% of eval tokens) until checkpoints leave the floor, and run
  it on finalists only.
