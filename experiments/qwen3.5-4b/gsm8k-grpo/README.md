# Qwen3.5-4B-Base · GSM8K GRPO · Gemma 4 base-start recipe mirror (budget-instrumented)

Requested 2026-10-12: run the GSM8K GRPO recipe of the Gemma 4 26B-A4B base-start run
(`gemma4-26b-a4b-gsm8k-grpo-stopturn4096-fp32-20261001`, 233 updates, GSM8K test 1160/1319 with the RL prompt)
on Qwen3.5-4B-Base as an exact mirror, with per-step compute-budget instrumentation, so the two model families
can be compared on chip-hours, FLOPs and tokens (`/home/rebecca/gsm8k-budget-metrics-20261012/BUDGET.md`).
The user gave this run priority over the Qwen3.5 DeepScaleR run on the us-east5-a v5p-64 (same hardware as the Gemma run).

- Jobman experiment: `qwen35-4b-base-gsm8k-grpo-20261012`; supervisor user unit `qwen35-gsm8k-supervisor.service`;
  run dir `/home/rebecca/qwen35-4b-gsm8k-grpo-20261012`; W&B `yec01764/qwen35-gsm8k-grpo`.
- Protocol: [`worker/protocol.json`](worker/protocol.json) (written by [`make_protocol.py`](make_protocol.py)).

## Recipe (identical to the Gemma run unless labeled)

| Setting | Value |
|---|---|
| Data | openai/gsm8k main train @740312ad, **the Gemma run's exact 233 batches** (`worker/data/gsm8k-order.json`; grain 0.2.18 shuffle seed 42, one >256-token prompt filtered; verified against the Gemma runtime prompt hashes of steps 1 and 233) |
| Batch | 32 prompts x 8 completions = 256 sequences per optimizer step, no group filtering |
| Lengths | 256 prompt + 3840 completion = 4096 (all Qwen-rendered prompts <= 242 tokens) |
| Prompt | MaxText `gsm8k_rl_messages.json` system prompt + question as one user turn; `<reasoning>`/`<answer>` tags |
| Sampling | temperature 0.9, top-k 50, top-p 0.95; stop at end of turn |
| Reward | MaxText cc79eb8 `match_format_exactly` (0.1) + `match_format_approximately` (0) + `check_numbers` (1.0), summed; byte-identical vendored code in `worker/maxtext_cc79eb8` |
| Advantage | tunix `grpo`: (r - group mean) / (group std ddof 1 + 1e-6) |
| Loss | as the Gemma run actually optimized (pg_clipfrac 0, no stored old log-probs): ratio exp(logp - sg(logp)) = 1, epsilon 0.2 clip inactive; beta 0.05 x tunix "kl" (logp - ref_logp) against the frozen base model; log-probs at logits / 0.9; sequence-mean-token-mean over 256 sequences |
| Optimizer | MaxText RL `get_optimizer`: inject_hyperparams(clip_by_global_norm(1.0) + AdamW(b1 0.9, b2 0.99, wd 0)); warmup-cosine 0 -> 5e-7 over 6 steps -> 0 at 233 (logged Gemma LRs reproduced); FP32 master weights and moments, BF16 compute |
| Steps | 233 |

Labeled cross-family differences: the model (dense 4.21e9 params vs MoE 3.82e9 active), chat markup
(`<|im_start|>`/`<|im_end|>` vs Gemma turns; identical user content), stop-token ids (248044-248046), and the
execution engine (this pipeline restarts the vLLM rollout and MaxText trainer processes every step; tunix kept
weights resident). Tests: `tests/test_objective_parity.py` checks the advantages, temperature log-probs, loss
value and gradient against tunix c4ec573d's own functions; `tests/test_rewards.py` the vendored reward code.

## Compute budget instrumentation

The coordinator records one budget record per optimizer step (`budget_metrics.py`, shared with the Gemma re-run):
chip-seconds by phase (rollout = generation + rewards; weight_sync = vLLM engine start with the step's weights +
trainer state restore + reference load; scoring = reference log-prob pass; train = forward/backward + optimizer;
checkpoint = host snapshot + bucket save; other = remainder), prompt/completion tokens, and useful/padded FLOPs
(6N train, 2N rollout and reference, N = 4.21e9). Outputs: `BUDGET_METRICS` lines in `coordinator.log`,
`run/budget-metrics.jsonl`, the `budget` block of `coordinator-status.json`, and W&B `budget/*`
(step metric `budget/optimizer_step`, cumulative totals in the run summary).

## Running

As the DeepScaleR port: `launch.py stage | setup | start | status | stop | sync-wandb` from the controller; the
supervisor stages, sets up, starts and recovers automatically from the latest durable checkpoint. Host code under
`/home/rebecca/qwen35-gsm8k-grpo/src/<bundle>`, run state under `/home/rebecca/qwen35-gsm8k-grpo/run`. Durable
full state (52 GB, 194 objects per commit) to `gs://rebecca_east5/qwen35-gsm8k-grpo/<run_id>/step-XXXXX` every
optimizer step (was every 4 until 2026-10-14: measured steps are ~17-18 min, so 4 steps exposed ~70 min against the
15-min lost-progress target; a bucket save adds ~40 s/step), keeping the newest 2 plus the final step. Every step is
also snapshotted to host tmpfs (`run/ram-handoff`), which is a non-durable same-host handoff only. Nothing is ever published to Hugging Face.

Cross-attempt retention ([`retention.py`](retention.py), supervisor, since 2026-10-16): each restart attempt writes to
a new `<run_id>` folder that the in-run pruning never sees. The supervisor records every attempt's restore point
create-once (`<run-dir>/checkpoint-retention/attempts/<run_id>.json`, mirrored to `<run_id>/RESTORE_POINT.json`)
and, once that attempt's coordinator reports a step past it, marks it verified (`verified/`, `START_VERIFIED.json`).
Each new verification then deletes closed attempts' step folders except the latest two verified checkpoints,
everything newer than the latest verified one, the running attempt's start point and pinned steps
(`deletions.jsonl`, supervisor log). Nothing is deleted with fewer than two verified checkpoints, and a supervisor restart
deletes nothing; `retention.py plan` dry-runs and `retention.py apply` runs a pass by hand. Restore points before
2026-10-16 were backfilled from supervisor logs and launch-state backups (`source` names the evidence).
