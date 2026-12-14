# OLMicro-2.7B: split the label budget by difficulty instead of at random (design draft, 2026-12-14)

User 2026-12-14: "does the r split make sense for the research question? im thinking whether it'd make more sense to
do a difficulty split", then "draft the difficulty-split design with a cost estimate". **Draft only: nothing is
approved, built or launched.** Every number marked *measured* comes from this project's logs; everything else is an
estimate.

## Question

Given B = 20,000 verified math problems, does it matter **which** problems go to SFT and which go to RLVR? The r-sweep
asks how many problems to give SFT. This asks which ones: does routing the problems the base model cannot solve to SFT,
and the ones it partly solves to RL, beat a random split of the same size?

## Why the current r-sweep cannot answer it

- The SFT subset is a random prefix of the shuffled pool (`olmicro-pool-v1`, first r x 20,000 rows). SFT and RL
  therefore see the same difficulty and source mix by construction (`analysis/olmicro-rl-plots/sft_trace_length-*`).
- Each r-sweep RL stage trains on **all 20,000** problems, not the remaining (1-r) x B. So r changes only the amount
  of SFT before RL on everything, and the RL data is the same in every arm.
- RL learns only from groups with reward variance. *Measured:* plain RL-Zero B=20K kept only ~54% mixed groups from
  step ~160 on (`rl_effective_groups-20261214T0810Z.png`): nearly half of each rollout went to prompts that were all
  right or all wrong. RL from the B=20K SFT checkpoint sat at ~60% mixed from step 0. A random split hands RL many
  problems it cannot learn from; SFT has no such limit.

## Difficulty measure

The base model's pass rate on each B=20K problem, 4 samples at the RL-Zero settings (T 1.0, top-p 1.0, 16,384 tokens,
shared prompt). Correct = finished and graded correct. This is plan item `olmicro-base-difficulty-b20k`, running in its
own session (launched 07:33Z, estimate ~800 chip-h, no samples yet). Its per-problem table (`per_problem.parquet`) is
the input here; this design starts only after it has finished.

Pass rate in {0, 1/4, 2/4, 3/4, 1}. Expected shape, unverified until the table exists: most problems at 0/4. Base
RL-Zero's train reward over its first logged steps (6-19) was ~0.23, which includes the 0.2 format credit. If more than half are 0/4, "the hardest half"
is a tie, broken by teacher trace length (longer = harder; it correlates with source) and then a fixed hash.

## Arms (all at r = 0.5: 10,000 problems to SFT, the other 10,000 to RL, disjoint)

| Arm | SFT set (10,000) | RL set (10,000) | New runs |
|---|---|---|---|
| **R0 random-disjoint** (control) | first 10,000 pool rows (the existing r=0.5 SFT) | rows 10,000-19,999 | RL only (SFT reused) |
| **R1 routed** | the 10,000 hardest for the base | the 10,000 easiest | SFT + RL |
| **R2 reversed** (control) | the 10,000 easiest | the 10,000 hardest | SFT + RL |

- R0 is needed because the existing r=0.5 RL stage trains on all 20,000. Its SFT checkpoint (r050, epoch 3) is reused
  as is, so R0 costs RL only.
- R2 separates "routing helps" from "SFT on hard problems helps no matter what RL gets".
- The SFT and RL recipes are the r-sweep's: SFT lr 4e-5, 3 epochs, reshuffled each epoch, 17,408 tokens, fp32
  weights; RL = DAPO, drgrpo, 32 x 8, LR 1e-6, 16,384-token responses, overlong filtering, initialized from that
  arm's SFT epoch 3. Only the data differs.

## What is compared

- Headline: the math protocol (AIME 2026 x16, MATH-500 x4, GSM8K-Platinum x1, `bfa94f857fc4`) at SFT epoch 3, and RL
  steps 50, 100, 200 (and 400 if run). Reported with standard errors, paired over problems between arms.
- Mechanism:
  - mixed-group fraction and generation rounds per step (`dapo/train/*`);
  - all-correct / all-wrong groups (logged since commit 4525434f);
  - train reward and completion length;
  - truncation rate.
- Compute per arm, reported next to every result (SFT updates are padded to 17,408 tokens either way, so the hard
  half's longer traces cost the same per update; RL cost follows rollout length and generation rounds).

## Cost estimate

Basis, *measured* on this project (all include spot overhead: setup, lost slices, re-staging):
- SFT 10,000 rows x 3 epochs = 234 updates: ~40 chip-h of compute (18.9 s/update on a v6e-32); the plan's r=0.5 SFT
  item carries 150 chip-h with overhead. **Used: 150 per SFT.**
- RL from an SFT checkpoint: 11.7 chip-h/step (B=20K lr 4e-5: 595 chip-h over 51 steps) and 14.3 chip-h/step (lr 1e-4:
  488 over 34). RL-Zero for comparison: 3.7 chip-h/step (881 over 239). **Used: 12 chip-h/step**, uncertain by about
  +-30%: an easy RL half may need more generation rounds per step, a hard one fewer.
- Evals: ~30-80 chip-h per checkpoint on the math protocol (unverified; the base eval at 32K was ~77 chip-h on v6e-8,
  and SFT/RL checkpoints write shorter). **Used: 50 per eval.**

| Option | Runs | SFT | RL | Evals (4 per arm) | Total |
|---|---|---|---|---|---|
| **A: 3 arms, 200 RL steps** (recommended) | R0, R1, R2 | 2 x 150 = 300 | 3 x 200 x 12 = 7,200 | 12 x 50 = 600 | **~8,100** |
| B: 2 arms, 200 RL steps | R0, R1 | 150 | 2 x 2,400 = 4,800 | 8 x 50 = 400 | ~5,350 |
| C: 3 arms, 100 RL steps | R0, R1, R2 | 300 | 3 x 1,200 = 3,600 | 9 x 50 = 450 | ~4,350 |
| D: 3 arms, 400 RL steps (r-sweep length) | R0, R1, R2 | 300 | 3 x 4,800 = 14,400 | 15 x 50 = 750 | ~15,450 |

Plus the base-difficulty measurement this needs (~800, already running, range 400-1,500).

For scale: every option is above the 3,000 chip-h project budget in CLAUDE.md, so any of them needs your explicit
approval of the spend. Cheapest informative path: **C first** (one 100-step look at all three arms, ~4,350). Extend R1
and R0 to 200 steps only if C shows a gap (+~2,400).

## Risks and open points

1. **Routed RL may run out of signal.** R1's RL half is the easy half *for the base*. After SFT on the hard half, the
   policy may solve most of it 8/8, which means few mixed groups and many generation rounds, so higher cost and weaker
   learning. The difficulty that matters for RL is the SFT checkpoint's, which does not exist before the split. If C
   shows R1's mixed fraction collapsing, a variant routes by the *SFT checkpoint's* pass rate on the RL half (needs one
   more 4-sample pass on 10,000 problems, ~400 chip-h).
2. **Difficulty is confounded with source and trace length.** The hard half will be mostly olympiads / aops /
   cn_contest with ~2x longer traces. R2 and the source mix of each half (reported) are the check; a source-stratified
   variant (route within each source) is possible but halves the contrast.
3. **4 samples are coarse.** 0/4 mixes "never" with "10-20% of the time". This is fine for a half/half split, not for
   finer bins.
4. **Spot capacity.** RL from SFT takes roughly 9-10 min per step while it holds a slice (rollouts of 384 at ~9 min;
   rough), and at current preemption rates it often waits hours for one. Three arms in parallel need three slices; expect days, not hours.
5. **No overlap ablation here.** The arms keep SFT and RL disjoint by design. The r-sweep (RL on all 20,000) stays the
   overlap baseline.

## Decided

- User 2026-12-14, answering "Which option should the difficulty split use?": **"B: 2 arms, 200 steps"**. Arms R0
  (random-disjoint) and R1 (routed) only, with RL to 200 steps each; R2 (reversed) is not run. Estimate ~5,350 chip-h:
  SFT 150, RL 2 x 2,400, evals 8 x 50. That is above the 3,000 chip-h budget; the user chose it with the estimate in
  front of them.
- Not yet decided: the tie-break rule (decision 2 below) and the r-sweep question (decision 3). The defaults stand
  until the user says otherwise: trace length then hash, and the r-sweep RL keeps all 20,000.

## Decisions for you

1. ~~Approve the design at all, and which option: **C (recommended)**, A, B or D.~~ Decided: B (above).
2. Tie-break rule for the hardest half: trace length then hash (recommended), or random among 0/4.
3. Whether to keep the r-sweep RL stages as planned (RL on all 20,000) or also make them disjoint. Recommended: keep
   them; they answer the "how much SFT before RL" question.

## Dependencies and order

1. `olmicro-base-difficulty-b20k` finishes; its per-problem table is checked (all 20,000 problems, 4 samples each).
2. Build the split files with `data/build_difficulty_split.py` (written 2026-12-14; Codex c20261214-003141, -003622,
   -003859; 15 tests; dry-run on the real pool with a placeholder table). It writes the R1 SFT file in the r-sweep's
   reshuffled layout (234 updates over 3 epochs, the same as r050), the R1 and R0 RL parquets, and a summary. Each
   arm's RL side drops rows whose normalized question repeats one of that arm's SFT questions: the pool kept 4 such
   question pairs with differently written answers, all 4 across R0's boundary. R0's boundary comes from the r050
   recipe. No TPU.
   `uv run --no-project --with pyarrow --with pandas python -I data/build_difficulty_split.py <analysis>/olmicro-pool-v1
   <difficulty OUT_DIR>/per_problem.parquet <analysis>/olmicro-diffsplit`
3. R0 RL can start as soon as the split files exist (its SFT checkpoint exists). R1 and R2 SFT run first, then their
   RL. Each stage gets its own plan item with its estimate, run through the same drivers as the r-sweep.
