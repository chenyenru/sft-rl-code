# RL arm design: DAPO from an SFT checkpoint (rev 2, 2026-11-30, proposed)

Status: design only. Nothing is built or launched. The user approved designing it on 2026-11-29 ("Design the RL arm").
- **Rev 1** was critiqued by Codex and Antigravity at the user's request ("ask codex and antigravity for critiques").
  The prompt and both answers are in `runs/rl-arm-critique/`. Rev 2 adopts their main points; the critique log at the
  end lists what changed and what didn't.
- `rl/recipe.yml` is the older draft for an RL-Zero arm (RL from base) that was never launched. Most of its settings are
  reused here.

## Why RL, and why now

- AIME 2026 is at the floor for every SFT checkpoint: the best, cosine 6e-5 epoch 3, scores 2.5 ± 1.5, or 1.3 after
  decontamination. E4B-it scores 49.0 ± 8.2 under the same 16k / t0.6 protocol.
- The gap check (`runs/gemma4-e4b-aime-gap-check/results/`) ruled out decoding as the cause. At 32k and t1.0 the SFT
  model truncates only 1.9% of samples and still scores 2.9 ± 1.8. Its mean AIME completion is 17.6k tokens, against
  4.8k for E4B-it. Its pass@16 on AIME 2026 is 0.17 (5 of 30 problems solved at least once).
- RL optimizes correct final answers directly. With a binary reward, the cost of long rollouts also pushes against the
  loops.
- The experiment was planned from the start as SFT vs SFT→RL on disjoint halves of one problem pool (`build_data.py`).
  The RL half (25,909 problems, `data/openr1-math-sft-60k-exclusions/rl-problems.txt`) has not been used for anything.
- **Main risk:** RL mostly sharpens what the policy can already sample (pass@k), and this policy's AIME pass@16 is low.
  Stage 0 measures that on the training pool before any RL code is built.

## Stages

| Stage | What | Chip-hours | Gate |
|---|---|---|---|
| **0. Rollout census** | standalone vLLM (the eval stack, not the RL stack) on RL-pool problems with the start checkpoint | ~30 | enough problems at a useful pass rate (below); picks the cap and the pool |
| 1. Parity + resume smoke | E4B on MaxText/tunix RL, 4k cap, MATH-level problems from the census; 2–20 steps | ~20 | log-prob parity, a forced resume, reward climbs |
| 2. Pilot | 10–20 steps on the census pool at the chosen cap | 40–100 | measured cost per useful group, no reward pathologies |
| 3. Block 1 | to step 100 (the length may be set from stage 2) | 400–1,000 | dev-set read at 50 and 100 |

Each stage after 0 needs the user's ready mark. Stage 3 also needs the measured cost from stage 2.

## Stage 0: rollout census (first, and cheap)

The question: how often does the start checkpoint get a correct, finished answer on RL-pool problems under the training
sampler, and at what length? Rev 1 filtered by DeepSeek-R1's trace length. Both reviewers pointed out that this
measures R1's difficulty, not the E4B policy's.

- **Problems:** 512 integer-answer problems from the RL half (15,127 qualify), stratified by quartile of R1's median
  correct-trace length. Use the same decontamination as the training pool (below).
- **Sampling:** 8 samples each at temperature 1.0, top_p 1.0, 16,384 tokens, the shared SFT prompt. That's 4,096
  samples.
- **Runs on:** the existing eval runner (protocol derived from `062355133fcc`, as the gap check was), on a us-east5
  v5p-16/32. This stack is already preemption-tolerant.
- **Recorded per sample:**
  - correct or not;
  - finished (`<eos>`) or truncated;
  - completion length;
  - whether the answer was correct and finished within 8,192 and 12,288 tokens (read from the completion length, since
    it is the same sample).
- **Outputs:**
  - Pass-rate histogram by R1-length stratum.
  - Fraction of problems with between 1 and 7 correct of 8 ("mixed").
  - Expected mixed groups per generated group at group size 8 and 16.
  - Mean and p95 length.
  - How many correct answers survive at 8k and 12k.
- **Decisions it makes:**
  - **Pool:** the R1-length strata, or a cheap proxy, that give the most mixed groups. For the training pool,
    optionally pass-rate screen more problems in the same way, at ~6 chip-hours per 100 problems.
  - **Cap:** 8k if most correct answers finish within 8k (stage the cap up later, as DeepScaleR did). Otherwise 12k or
    16k.
  - **Group size:** 8 if the mixed fraction is high enough, otherwise 16.
  - **Stop:** if under ~10% of problems are mixed at any cap, RL from this checkpoint is unlikely to pay off. Look at
    the IT→RL arm or a better SFT start instead.
- **Cost:** 4,096 × ~11k tokens ≈ 45M tokens at the measured 1.7M tokens per chip-hour ≈ 27 chip-hours.

The same census, run on E4B-it (another ~10 chip-hours, since its answers are about 3× shorter), sizes the IT→RL
alternative. Run it if the IT-SFT check suggests IT is the better starting point.

## Arms and controls

| Arm | Start | Status |
|---|---|---|
| **R1: SFT→RL** (this design) | the best SFT checkpoint by dev set; default 26K fp32 cosine 6e-5 epoch 3, `gs://rebecca_east5/gemma4-e4b-openr1-sftrl/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params` (MaxText, `scan_layers=false`, loads directly) | proposed |
| Control: frozen SFT | the same checkpoint, no further training | free, already queued on the dev set |
| Control: rejection-sampling SFT (RFT) | SFT on the policy's own correct, finished census and pool samples, at matched chip-hours | proposed. Tests whether online RL beats exposing the model to the extra problems offline. Both reviewers named it as the missing control. |
| R0: RL-Zero from base | base E4B | deferred (base AIME 0.2) |
| R2: IT→RL | E4B-it | deferred until the IT-SFT check and the IT census |

## Recipe (stages 2–3)

This is DAPO on MaxText + tunix, as in the 26B DeepScaleR setup (`experiments/gemma4-26b-a4b/deepscaler-dapo/`). Items
marked "census" are set by stage 0.

| Setting | Value | Why |
|---|---|---|
| Reward | **binary: 1 = finished (`<eos>`), parseable, Math-Verify correct; 0 otherwise.** No format credit, no length penalty. | Rev 1's 0.2 format credit and overlong penalty gave all-wrong groups reward variance. The policy could then learn to finish wrong answers sooner, and dynamic sampling (which keys on equal rewards) would keep those groups. Both reviewers ranked this first. |
| Truncated responses | reward 0 and kept in the loss | Truncation is the failure we want to remove. Overlong filtering (masking them out) is the alternative if the pilot shows length collapse on correct answers. |
| Learner | tunix DAPO: clip 0.2 / 0.28, token-mean loss, β = 0, no reference model | DAPO. Check in the build whether the advantage divides by the group std. If it does and rare successes dominate, try Dr. GRPO's mean-only centering. |
| Dynamic sampling | on, keyed on correctness (0 < correct < G, the same as reward variance under a binary reward); at most 2–3 resample rounds, plus over-provisioned prompts (e.g. draw 24 or 32 prompts for 16 kept) | 10 sequential rounds was too slow for spot slices that live under an hour. The census pool should make resampling rare. |
| Prompts × samples | 16 × 16, or 32 × 8 (census) | 32 × 8 gives more prompt diversity at the same 256 responses if the pass rates support it |
| Updates per step | 2 (mini-batch half the prompts), `return_rollout_logprobs` | the same as the 26B run; 1 update per step is the fallback if clip fractions run high |
| LR | 1e-6 constant after 2.5% warmup; 3e-7 if early updates move the policy too much | DAPO / DeepScaleR |
| Weight decay | 0.1 kept | Decoupled decay at LR 1e-6 shrinks weights by 1e-7 per update, about 2e-5 over 200 updates. That's negligible, so Antigravity's concern doesn't apply at this LR. |
| Precision | fp32 master weights, μ and gradients; bf16 compute | bf16 weights dropped ~1e-6 updates (2026-10-01, 2026-11-18) |
| Prompt | the shared SFT prompt with the `<think>\n` prefill (`rl/process_data.py`, unchanged) | the same format as SFT and the eval |
| Rollout cap | 8k, 12k or 16k (census), staged up later if 8k | AIME needs long answers, but this model's length is mostly loops (E4B-it needs 4.8k). Shorter steps also survive spot preemption. |
| Rollout sampling | t 1.0, top_p 1.0, top_k 0 | on-policy. If the sampler–trainer gap spikes on tail tokens, use top_p 0.99 or truncated importance weights. |
| Checkpoint | every rollout step, keep 2 | spot |

### Training problems

The RL half, decontaminated, then filtered as stage 0 decides.
- **Default:** integer answers only. Exact grading, AIME-like.
- **Rev 1's R1-length filter** (9,078 problems at or above AIME's 25th percentile) is kept only if the census says
  those strata give mixed groups.
- **Decontamination:** the `eval/devset/overlap.py` rule from the 2026-11-29 audit plus the dev set's soft blocks,
  against AIME 2026, MATH-500, GSM8K-Platinum and the hard-math dev set. The dev set already excludes RL-split matches;
  this check runs the other way. Drops are reported.
- **Builder:** `rl/build_rl_pool.py`, with pinned inputs and a `--check` byte-identical rebuild.

## Stage 1: parity and resume (before any long run)

E4B has never run on this RL stack, and its per-layer embeddings and sliding-window attention are new to it. Dev scores
are too coarse to catch a mismatch, so test directly:

- **Token-level parity:** for the same sampled tokens, compare log-probs from the vLLM sampler, the tunix learner and
  the exported checkpoint. Include sequences longer than the sliding window. Check token IDs, positions and loss masks.
  - Gate: before any update, the fraction of ratios outside [0.8, 1.28] is under 1% (the 26B run: 0.7%).
  - Report the p99 |Δlogp| too. A p99 of 0.3 means ratios of 0.74–1.35, which already cross the clip bounds.
- **Forced resume mid-block:** optimizer state, RNG and the prompt cursor continue exactly.
- **Learning sanity:** 20 steps at a 4k cap on easy-to-medium census problems. The reward must climb before the hard
  pool is touched.
- **Checkpoint export:** an RL actor checkpoint converts for `eval/convert.py`, and the step-0 export reproduces the SFT
  checkpoint's log-probs.

## Evaluation and stopping rules

- **Training signals, every step:**
  - reward mean;
  - correct-mixed group fraction and resample rounds;
  - token entropy (mean, and by position);
  - length by outcome (correct, wrong, truncated);
  - clip fraction, grad norm, sampler–trainer gap;
  - the full reward table for 20 random samples at each eval.
  Entropy collapse shows in token entropy long before mixed groups vanish.
- **Selection:** the hard-math dev set (protocol `ead5488e10ee`; MATH-L5 400 + AIME-hist 155, 4 samples).
  - Step 0 is already queued, then steps 50 and 100.
  - Also report truncation, mean length and pass@4.
  - Add a t1.0 decode of the same panel only if t0.6 truncation hides a change.
- **Paired SE:** estimate it per panel from the validation run's per-problem counts. AIME-hist has 155 problems and is
  probably about 2–2.5 points, not the 1.2–1.5 quoted for MATH-L5.
- **Stopping rule:** fixed before training. Set the minimum worthwhile gain and the tolerable MATH-L5 loss, check the
  panels' power for them, and treat wide intervals as inconclusive. Draft rule:
  - Continue past step 100 if the combined dev score is up by at least 2 paired SE, AIME-hist is not down, and
    truncation and length are down.
  - Stop and read samples if both panels are flat and truncation hasn't moved.
- **Headline:** AIME 2026 (clean, 29 problems, with paired uncertainty), MATH-500, GSM8K-Platinum, for the selected
  checkpoint only.

## Cost and placement

**Basis:** the gap check measured standalone vLLM throughput of about 1.7M tokens per chip-hour. Rev 1 put RL at 6–11
chip-hours per step, and both reviewers said that's likely low:
- Resampling at a 20% mixed rate needs about 5 generation rounds, not 1.7.
- Synchronous steps wait for their longest sample.
- Preemption and recompile overheads weren't counted.

Rev 2 therefore doesn't commit to a block cost until stage 2 measures useful groups per chip-hour.

| Stage | Chip-hours |
|---|---|
| 0 census (plus 10 for the IT census) | ~30 (+10) |
| 1 parity and resume | ~20 |
| 2 pilot | 40–100 |
| 3 block 1 (to step 100) | 400–1,000 at an 8k cap; up to 2–3× that at 16k |
| Dev evals at steps 50 and 100, headline | ~60 |

**Placement:** us-east5-a v5p-32 or v5p-64, training in `gs://rebecca_east5`, where the start checkpoint already is.
The training parquet is about 10 MB, copied in from a TPU VM in-region.

## Build order

1. Stage 0 census: a problem sampler with decontamination, a derived protocol and a census runner on the eval stack.
   Results are pass rates by stratum and length.
2. `rl/build_rl_pool.py` from the census results.
3. `rl/reward.py` binary mode (keep the old reward behind a flag for the RL-Zero arm); update `rl/test_rl.py`.
4. `rl/recipe-sftrl.yml`, a launcher and supervisor ported from `deepscaler-dapo/launch.py` and `supervise.py`,
   and the parity tools and checkpoint export adapter.
5. Stage 1, stage 2, then stage 3, each with the user's ready mark.

Each code piece gets a Codex review before it's called done. Nothing is committed until the user asks.

## Open questions for the user

1. Build and run the stage 0 census now (~30 chip-hours, on the eval stack), before building any RL code?
2. Run the IT census alongside it (~10 chip-hours)?
3. Add the rejection-sampling SFT control to the plan now, or after the census?

## Critique log (rev 1 → rev 2)

| Point | Source | Verdict | Change |
|---|---|---|---|
| Format credit and overlong penalty give all-wrong groups variance, so the policy learns to finish wrong answers | both, ranked first | correct: dynamic sampling keys on equal rewards (`rl/recipe.yml` comment) | binary reward, keyed on correctness |
| Filter by the policy's pass rate, not R1's trace length | both | correct | stage 0 census |
| E4B has never run on the RL stack; test parity and resume, not dev scores | both | correct | stage 1 with token-level gates |
| Cost likely 2–4× low (resample rounds, stragglers, preemption) | both | plausible; rev 1's 1.7 rounds assumed a 59% mixed rate | no block commitment until stage 2 measures it |
| Start at 8k and stage up | Antigravity; Codex: decide from data | reasonable, since E4B-it needs ~5k | the census decides the cap |
| AIME-hist paired SE is larger than MATH-L5's | both | likely | estimate per panel; stopping rule fixed before training |
| 10 resample rounds is bad on spot | Antigravity | correct | at most 2–3 rounds plus over-provisioned prompts |
| Missing control: matched-compute rejection-sampling SFT | both | agree | added as a proposed control |
| IT→RL deserves an early look | both | agree | IT census (~10 chip-hours) |
| Weight decay 0.1 erodes weights without KL | Antigravity (stated as belief) | not at LR 1e-6 (about 2e-5 over 200 updates) | kept |
| 32 × 8 with 1 on-policy update instead of 16 × 16 × 2 | Antigravity (belief) | depends on pass rates | census decides; 1 update is the fallback |
| Train t1.0 vs eval t0.6 confound | Antigravity | minor | t1.0 dev decode only if needed |
