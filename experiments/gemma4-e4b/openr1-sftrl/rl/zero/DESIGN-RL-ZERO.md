# Gemma 4 E4B RL-Zero: RL straight from the base (design, 2026-12-04, proposed)

User 2026-12-04: "run rl zero with gemma4 e4b". This is the R0 arm that `rl/RL-ARM-DESIGN.md` deferred. Nothing has been
trained yet. Launcher: this folder. Every stage needs your ready mark.

## Why R0 was deferred, and what that means now

The base can barely follow the shared prompt. Under the eval protocol (16k, t0.6), base E4B scores AIME 2026 0.2%,
MATH-500 10.5% and GSM8K-Platinum 19.0%. Only 16.8% of its answers are format-valid, and 48.9% run to the 16,384-token
limit (`DESIGN-WARMUP.md`). Three consequences for RL from the base:

- **The first signal is mostly format.** With the shared reward (0.8 correct + 0.2 format valid), a group where some
  samples close `</answer><eos>` and some don't has reward variance, so dynamic sampling keeps it. Correctness signal
  comes later. A binary correctness reward would drop most groups early.
- **Early steps are expensive.** About half the rollouts run to the cap, so a step costs roughly a full-cap decode.
- **It may not take off.** If too few groups have any reward variance, dynamic sampling can't fill a batch within 4
  rounds. The pilot gate below checks for this.

The warmup arm (`warmup-sft`) was designed to remove the format-learning confound. RL-Zero from the raw base measures
the RL-only end of the split with that confound included. Results should be reported that way.

## Recipe: match the OLMicro-2.7B RL-Zero (recommended)

`recipe.yml`, from `experiments/olmicro/label-budget/rl/recipe.yml`:

- **Learner:** tunix DAPO learner with drgrpo advantages, which center by the group mean without dividing by the std.
  `entry.py` forces this because `train_rl` doesn't expose it.
- **Loss:** token-mean, no KL (β 0), clip 0.2 / 0.272.
- **Batch:** 32 prompts × 8 rollouts and 1 update per step.
- **Optimizer:** constant LR 1e-6, no warmup, weight decay 0.
- **Sampling:** T 1.0, top-p 1.0. Dynamic sampling allows up to 4 rounds with 16 extra prompts.
- **Prompt and reward:** the shared prompt with the `<think>\n` prefill, and the shared reward (`rl/process_data.py`,
  `rl/reward.py`, both unchanged). There is no overlong shaping.
- **Precision:** fp32 weights, moments and gradients; bf16 compute. The vLLM copy is bf16.

How it differs from the never-launched draft `rl/recipe.yml`:

| Setting | Draft | This recipe |
|---|---|---|
| Prompts × rollouts | 16 × 16 | 32 × 8 |
| Updates per step | 2 | 1 |
| Advantages | std-normalized | drgrpo (mean-centered only) |
| Warmup | 2.5% | none |
| Weight decay | 0.1 | 0 |
| Upper clip | 0.28 | 0.272 |

Matching OLMicro makes the two RL-Zero arms comparable across models. Only the model, the pool and the cap differ.

## Data, cap, placement

- **Pool:** `pool.parquet` (`build_pool.py`), 14,273 problems.
  - Contents: every eligible problem of the E4B RL half under the census rules. That means integer answers, a unique R1
    median, and decontamination against AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500 and the hard-math dev set.
  - Prompts: those longer than 1,024 Gemma tokens are dropped (39 of them); the median prompt is 700 tokens.
  - It is disjoint from every E4B SFT set by construction, so RL-Zero and SFT use the two halves of one split, as the
    experiment was built.
  - Strata: about 3,570 problems in each R1-length quartile.
  - Sha256: `c7db32d3e8de...`.
- **Response cap:** 16,384 (`max_target_length` 17,408). This matches the E4B SFT target budget and the eval cap.
  OLMicro uses 32K; at 32K the step cost roughly doubles while the base is mostly looping.
- **Placement:**
  - us-east5-a v5p-32 (4 workers, 16 chips billed), with v5p-64 as the alternative. Two v5p-32s and a v5p-64 were
    READY and idle at ~05:00Z.
  - Reads the base `gs://rebecca_east5/afterpretraining/gemma4-e4b/base-maxtext-11b8250e/0/items`, the one the SFT runs
    load (unscanned).
  - Writes `gs://rebecca_east5/gemma4-e4b-openr1-sftrl/rl-zero/<run>`, with a checkpoint every step (keep 2).
  - Nothing crosses regions. The tokenizer files are copied from the controller, so nothing comes from Hugging Face.
- **Layout** (`layouts.py`): the Gemma 4 26B GRPO's v5p shape, which trained 233 fp32 steps on v5p-64.
  - Trainer: FSDP over all chips (~7.5 GB of fp32 state per chip on a v5p-32).
  - Rollout: one vLLM scheduler at TP 2 × EP 8 with dp-attention, so each chip holds 1 KV head.
  - Batch: 32 sequences per attention rank, and a train microbatch of 2 prompts (16 completions).
  - Log-probs are computed in 1,024-token chunks (the fork's port of upstream 02df2579), because E4B's 262K vocabulary
    makes one 17K-token fp32 logits tensor 18 GB.

## Launcher

`driver.py` runs the OLMicro RL driver unchanged (`tpu-parity/tools/rl_driver.py`, reviewed by Codex six times). It
handles Jobman claims, the chip-hour cap across attempts with a release reserve, kill confirmation on every worker before
release, and preemption retries that resume the same run from its bucket checkpoint. Only the launch step goes to
`remote_rl.sh` → `rl_host.sh` → `entry.py`. The host runtime is the OLMicro bundle: the MaxText fork, which has the
gemma4-e4b preset and the chunked-logprob port, plus vLLM 0ba2aa35, tpu-inference and tunix with host-replicated batch
placement.

Compile cache (user 2026-12-06 "build the compile cache"): spot slices in us-east5 have lived 31–53 min after RL
start, while a cold attempt needs ~10 min setup + ~35–40 min compile + ~12 min rollouts before its first train step.
JAX's persistent compilation cache now lives in the run's regional bucket
(`rl-zero/jax-cache/v<CACHE_VERSION>-rt<fingerprint>/<layout>`, fingerprint = installed distributions + libtpu binary),
so attempts after the first one that finishes compiling load the compiled programs instead of recompiling. Process 0
writes, every host reads; binary sharing is off and cache errors fall back to compiling. `use_cache=0` in
`rl_host.sh` turns it off. Codex c20261205-181024, -181550, -182103. Not verified on TPU: hit rate and time saved
(trace lines carry `cache_hits=…/… saved=…s cache_init=…`).

## Stages, estimates, gates

The per-step cost is not measured yet. The estimate puts the decode tail at ~16K tokens, the update at 2.6M tokens, and
dynamic-sampling rounds on top. That is roughly 10–15 min per step on a v5p-32, or **2–4 chip-hours per step**. The
Gemma 26B GRPO took 6.9 min per step on a v5p-32 at 4K tokens.

| Stage | What | Est. chip-h (cap) | Gate to the next stage |
|---|---|---|---|
| Smoke | 2 steps on the pool at the full 17,408 cap, one v5p-32 | 48 (one retry; a claim needs ~20 free) | rollouts, ≥1 update, no OOM, config check passes, checkpoint written |
| Pilot | 20 steps, one v5p-32 | 100 | measured chip-h/step; the format-valid rate rising; dynamic sampling fills the batch; sampler–trainer log-prob mismatch small; one forced resume |
| Run | 200 steps (~6,400 problems, 0.45 of the pool) + dev reads at steps 100 and 200 | ~600 (from the pilot's measurement) | — |

The run's estimate goes over the 250 chip-hour auto-item limit, and 400 steps (OLMicro's maximum) would use about all
of the remaining budget (1,708 of 3,000 used). Both need your decision after the pilot.

## Decisions for you (recommendation first)

1. **RL from the raw base now**, with the reasons above, or wait for the warmup model.
2. **Recipe:** match OLMicro RL-Zero (above), or the draft's DAPO settings.
3. **Response cap:** 16K, or 32K to match OLMicro, or 8K for cheaper early steps.
4. **Pool:** the E4B RL half (14,273), or OLMicro's B=20K pool, which draws on the SFT half of the 60K set.
5. **Reward:** 0.8 correct + 0.2 format, as OLMicro uses, or correctness only (`RL-ARM-DESIGN.md` rev 2).
6. **Ready marks:** smoke at 48 chip-hours now; pilot (100) and run (~600) after their gates.

## Not verified

- E4B on this RL stack:
  - per-layer embeddings, KV sharing and sliding-window attention in the MaxText vLLM adapter;
  - weight sync;
  - the TP 2 × EP 8 attention-DP rollout for a dense model.
- Memory at 17,408 tokens.
- The BOS handling: the rendered prompt starts with `<bos>`, and tunix's vLLM sampler dedups the BOS (`dedup_bos_ids`).
  It is checked in code, not on hardware.
- How the eval stack reads RL checkpoints. Their layout may differ from SFT's `model_params` item; this gets checked
  before the dev reads.
