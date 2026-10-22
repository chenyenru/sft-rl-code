# Gemma 4 26B-A4B base · OpenR1-Math-220k full-data SFT (1 epoch, seq 16384, linear decay)

Requested 2026-10-22: run one full-data SFT on the `default` split of OpenR1-Math-220k (DeepSeek-R1 traces), instead of separate nested-subset runs. Its in-run checkpoints serve two purposes:
- they are the learning curve, by number of examples seen;
- they are the SFT starting points of the domain-mix ratio grid's RL arms.

The grid's nested, source-stratified subsets come first in the data order, so each checkpoint is exactly one grid arm.

User choices, 2026-10-22:

| Choice | User's answer | Notes |
|---|---|---|
| Model | Gemma 4 26B-A4B base first | Qwen3.5-4B can follow on the same data and order |
| Max length | 16,384 | |
| LR schedule | Linear decay, 3% warmup | After asking what OLMo and Open-R1 use. Both decay linearly over the run: Olmo 3 Think SFT uses `LinearWithWarmup` with 3% warmup to 0; OpenR1-Qwen-7B uses linear with 10% warmup |
| Optimizer recipe | The PostTraining9.8k recipe | |
| Epochs | 1 epoch, single-pass grid arms | |
| Grid SFT sizes | 2,496 / 4,992 / 9,984 | Whole updates of 32. The pool stays 10,000; 16 prompts are RL-only |
| Retention | Pinned + epoch ends + latest 2 | |

- Jobman experiment: `gemma4-26b-a4b-openr1-math-sft-20261022`. It was registered **PAUSED** and is set ACTIVE when the user confirms the launch.
- Supervisor: `gemma4-openr1-math-sft-supervisor.service`.
- Run dir: `/home/rebecca/gemma4-openr1-math-sft-20261022`.
- W&B: `yec01764/gemma4-openr1-math-sft`, run `gemma4-26b-a4b-openr1-math-sft-r1`.
- Recipe: [`recipe.json`](recipe.json).
- Data: [`../../openr1-math-sft-data`](../../openr1-math-sft-data) (build code, manifest, README).
- Eval protocol: [`eval/manifest-v1.json`](eval/manifest-v1.json).

| Setting | Value |
|---|---|
| Data | open-r1/OpenR1-Math-220k default @e4e141ec, one Math-Verify-verified R1 trace per problem (seed 42). **62,560 rows**, train.jsonl sha256 54ee5588f57f9070…. 65,106 of 93,733 problems have a verified trace (28,627 are correct by the Llama judge only and are not used). 767 duplicates and 84 contaminated problems removed (Olmo 3 rule; includes AIME 2026 #1, verbatim in an aops_forum row). 500 held out for eval |
| Order | File order, MaxText shuffling off. First the grid's 10,000-problem pool (source-stratified, max deviation 1.014 rows): SFT arms = rows 0–2,495 / 0–4,991 / 0–9,983. Then the rest in a seeded shuffle |
| Gemma 4 lengths | Rendered prompt + completion: mean 5,904, median 4,946, p90 11,513, p99 15,668, max 16,384. 14,941 rows (24%) exceed 8,192 |
| Sequence | 16,384, no packing, completion-only loss. No row is truncated |
| Batch | 32 rows per update = 2 microbatches of 16 (optax.MultiSteps, gradient mean), **1,955 updates** |
| Tokens per update | ~188,912 real, 524,288 padded |
| Optimizer | As PostTraining9.8k: AdamW b1 0.9, b2 0.95, eps 1e-8, wd 0.1; global-norm clip 1.0 inside MultiSteps. Peak LR 1e-5, linear warmup 58 updates (3%), then linear decay to 0 over 1,896 updates (MaxText `wsd`: 0.03 / 0.97 linear, final fraction 0) |
| Precision | bf16 compute, weights and first moment |
| Checkpoints | Every 39 updates (≤ ~12 min recomputation at the estimated 17–19 s/update). **Pinned:** 78 (2,496 rows), 156 (4,992), 312 (9,984), 624 (19,968), 1,248 (39,936) and the final 1,955. Full state, ~115 GiB each, in `gs://rebecca_east5/gemma4-openr1-math-sft/gemma4-26b-a4b-openr1-math-sft-r1/checkpoints/` |
| Retention | Keep pinned, final, latest two committed, latest two verified. Delete others only after a newer one commits, logged in `checkpoint-deletions.jsonl`. About 8 checkpoints / 0.9 TiB at the end (~$0.6/day) |
| Layouts | v5p-64 fsdp16 × tp2 (pdbs 0.5), v5p-32 fsdp16 (pdbs 1), v6e-32 fsdp16 × tp2 (pdbs 0.5; unmeasured at 16,384). us-east5 only |

## What the supervisor checks

- **Lifecycle.** Nothing is claimed unless Jobman says ACTIVE. A pause stops the attempt and closes the claim.
- **Data order, every microbatch.** It takes the logged `total_weights` minus the predicted completion tokens of the microbatch's 16 rows (from `order.jsonl`).
  - The difference must be one constant, the per-device-batch-0.5 filler. The PostTraining9.8k run showed 16 × 8,192 there; here it should be 16 × 16,384.
  - A mismatch stops the run as a blocker. Step numbers are tunix's restored global count, so the check holds across restores.
- **Restore verification.** A checkpoint is marked verified only when an attempt that restored it then measures a later optimizer step.
- **Layout failures.** An attempt that runs out of memory before measuring progress marks its layout failed (`launch-state.json` `layout_failed`). That layout is not used again.
- **Capacity.** Only us-east5 slots that are READY, healthy, unreserved, unclaimed and have idle chips. The PostTraining9.8k RLVR runs A/B/C keep their capacity.

## Compute estimate

The PostTraining9.8k SFT measured ~4.0 s per 16-row microbatch at 8,192 on a v5p-64, i.e. 8 s per update. Gemma 4 mixes sliding-window and global attention, and it is MoE with ~3.8B active. At 16,384 that is about 2.1–2.4× the tokens and attention cost per row.

Estimates:
- **v5p-64:** ~17–19 s per update, so 1,955 updates take **~9–10 h**.
- **v5p-32:** about twice that.
- **v6e-32:** unknown until the first attempt.

The first attempt measures it.

## Evaluation

[`eval/manifest-v1.json`](eval/manifest-v1.json) fixes the protocol before any inference. Its evaluator code is pinned in v2, before the first generation.

- **Checkpoints:** base step 0 and the pinned SFT updates.
- **Datasets:**
  - MATH-500;
  - AIME 2024, 2025 and 2026 (AIME 2026 postdates the data, but #1 was already online and is reported both ways);
  - a 500-problem OpenR1 held-out slice (same sources, never trained on);
  - the 445 PostTraining9.8k held-out questions, for continuity.
- **Decoding:** zero-shot, training template, greedy, 16,384 new tokens.
- **Graders:** Math-Verify strict is primary. answers.py is secondary, and stays primary on the 445 held-out questions.
- **Comparisons:** paired McNemar against base and against the previous learning-curve point.
- **Runner:** the PostTraining9.8k eval runner (MaxText fork db29bf3a), extended to these datasets.

Nothing is published to Hugging Face; nothing is copied across regions.
