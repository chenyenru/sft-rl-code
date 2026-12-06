# Figures: SFT vs RLVR allocation on Gemma 4 E4B (draft captions)

Source: `make_figs.py` (reads local result files only). Main protocol: `e4b-openr1-math-benchmarks-v1`
(sha256 062355133fcc): SFT prompt, temperature 0.6, top-p 0.95, 16,384 new tokens, Math-Verify grading. Error bars
are ± 1 standard error over problems. Figures 1–3 use the unfiltered test scores (see `analysis/decontam_scores.json`
for the decontaminated ones). Figures 4–5 use problem sets screened for overlap with the training data.

**Figure 1 (`fig1_failure_modes.pdf`). The base model rarely ends a sample in the expected format.**
How each sample ends, for the base model and the 26K constant-LR-3e-5 SFT run after each epoch (202 updates per
epoch; "6+CD" adds a 202-update cosine cooldown). Dark: the sample hit the 16,384-token cap. Light red: it stopped but
without a well-formed ending (`</think>`, one boxed answer inside `<answer>` tags, then `<eos>`). Blue: well-formed. Black dots: accuracy. On MATH-500 the base model
truncates 50.0% of samples and gives a well-formed answer for only 16.2% (and 210 of those 325 are still wrong, so
format is not the only problem). One SFT epoch removes almost all malformed stops. Truncation then falls on MATH-500
and GSM8K-Platinum, but on AIME 2026 it moves between 42.5% and 84.4% and rises from 42.5% to 65.8% after the
cooldown. The bars show how samples end, not whether the reasoning was sound. In an earlier held-out analysis
(`analysis/outcomes.txt`), most truncated samples were repetition loops.

**Figure 2 (`fig2_sft_scaling.pdf`). SFT keeps helping on easy and medium problems but barely moves AIME.**
Accuracy against SFT updates (global batch 128) for three base-model SFT runs. Update 0 is the base model. Star: 26K
constant LR, 6 epochs plus a 202-update cooldown (1,414 updates). Green: E4B-it fine-tuned on the same 26K set
(267 updates of 32 packed rows, a different starting point and batch shape), a dashed line on GSM8K-Platinum
(96.3%) and a text note on the two panels where it is far above the axis. MATH-500 Level 5 is the 134 level-5 problems of MATH-500, scored
from the per-problem counts in `analysis/per_problem_counts.json` (every plotted label; each label's counts reproduce
its published MATH-500 accuracy, SE, format-valid, pass@4 and all-4-correct exactly). On Level 5 the cooldown checkpoint
reaches 28.2 ± 2.9%, 60K epoch 3 reaches 25.6 ± 2.9%, and E4B-it + SFT reaches 78.9 ± 2.9% (off axis).

**Figure 3 (`fig3_math_levels.pdf`). The SFT gain mostly shrinks with difficulty.** MATH-500 accuracy by MATH level.
The best checkpoint shown (cosine 6e-5, 3 epochs) reaches 84.9% on Level 1 but only 25.6% on Level 5. The base model gets
2.4% on Level 5.

**Figure 4 (`fig4_start_point.pdf`). E4B-it starts far above any base-model SFT checkpoint we trained.** Hard-math
dev set (protocol `e4b-hardmath-dev-v1`: 400 MATH Level 5 problems not in MATH-500, and 155 AIME 1983–2025 problems;
n = 4; same prompt and sampling for every model). The best base-model SFT checkpoint on MATH Level 5 dev (1,414 updates)
reaches 29.7%, against 84.8% for E4B-it with no extra training. On AIME dev every base-model checkpoint is at 2.1% or
below, against 28.9% for E4B-it. E4B-it is run with the SFT prompt, not its chat
template, so none of its samples are format-valid (accuracy uses the graded answer anyway), and 59.8% (Level 5) and 69.4%
(AIME) hit the token cap. SFT on 26K traces lowers E4B-it on Level 5 by 6.1 ± 1.4 points (paired). The AIME change
(−2.4 ± 2.0) is within noise.

**Figure 5 (`fig5_rl_census.pdf`). Where RLVR gets a learning signal.** Correct answers out of 8 rollouts per problem
on 512 RL-pool problems (128 per quartile of DeepSeek-R1 trace length, decontaminated), sampled with the RL rollout
settings (temperature 1.0, top-p 1.0, 16,384 tokens). A sample counts as correct only if it is correct and finished (a
truncated sample gets zero reward). Only problems with 1–7 correct (gray band) give GRPO a nonzero advantage. The
base+SFT checkpoint (26K cosine 6e-5, 606 updates) solves none of 8 on 41.8% of problems, and 51.6% are mixed. E4B-it, with its chat template, solves all 8 on 50.0%, and 45.5% are mixed. The two models use different prompts, stop
tokens and answer extraction (the SFT format vs the IT chat template's final response), so this compares start
policies as each would be run in RL, not the models under one protocol.

## Not verified / caveats

- E4B-it on MATH-500 and GSM8K-Platinum under the exact SFT protocol has not been run; Figure 2 uses E4B-it + SFT only.
- The E4B-it AIME 2026 score (49.0%) comes from its native chat template, not the SFT prompt.
- No RLVR run exists yet, so none of these figures measures the SFT-vs-RLVR split directly. They describe the start
  points that split would begin from.
