# Qwen3.5-4B-Base · GSM8K synthetic-CoT SFT (6144) · Gemma 4 cot6144 recipe mirror

Requested 2026-10-12: SFT of Qwen3.5-4B-Base with the recipe of the Gemma 4 26B-A4B synthetic-CoT SFT
(`gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916`; GSM8K test 1063/1319 at update 233), with per-update
compute-budget metrics and the token distribution saved, for the cross-family budget comparison
(`/home/rebecca/gsm8k-budget-metrics-20261012/BUDGET.md`). Placement (user): a us-east5-b **v6e-64**.
The candidates are the spot queue `us-east5-b-v6e64-one-20261012`, then the `us-east5-v6e-64-machine` slot.
If neither is available, it falls back to the paused Qwen3.5 DeepScaleR run's us-east5-b **v6e-32** slots (user, 2026-10-12). This applies only while that run's Jobman lifecycle is PAUSED, and its reservations stay in place. The v6e-32 layout is fsdp8 x tensor4 with the same 16-row microbatches. A checkpoint from one layout resumes on the other. It does not wait for the GRPO run in `../gsm8k-grpo`. The supervisor claims the slice before staging, because the spot queue releases idle capacity after 30 minutes.

- Jobman experiment `qwen35-4b-base-gsm8k-cot6144-sft-20261012`; supervisor `qwen35-gsm8k-sft-supervisor.service`;
  run dir `/home/rebecca/qwen35-4b-gsm8k-cot6144-sft-20261012`; W&B `yec01764/qwen35-gsm8k-cot6144-sft`.
- Recipe: [`recipe.json`](recipe.json). Tests:
  - `tests/test_preflight.py` checks every hyperparameter against the Gemma run's `production.sh`.
  - `tests/test_token_stats.py` checks the token statistics against a full softmax.

| Setting | Value (identical to the Gemma run unless noted) |
|---|---|
| Data | camel-ai/gsm8k_distilled @8bcb2469 (DeepSeek-R1 traces). The Gemma run's exact `train.jsonl`: 7,456 rows, sha256 51cefb46…. Seed-42 full-buffer shuffle, 1 epoch. Qwen-rendered max 5,409 tokens. |
| Batch | 32 sequences per update = 2 microbatches of 16, with the gradient mean (optax.MultiSteps); 233 updates |
| Loss | completion-only, no packing, max length 6144 |
| Optimizer | AdamW b1 0.9, b2 0.95, eps 1e-8, wd 0.1. Global-norm clip 1.0 inside MultiSteps. lr 1e-5 cosine, warmup 5%, final 10%, over 233 updates. |
| Precision | bf16 compute, weights and first moment |
| Checkpoints | Updates 80, 160 and 233 (trainer microbatches 160/320/466), as in the Gemma run. Location: `gs://rebecca_east5/qwen35-gsm8k-cot6144-sft/qwen35-4b-gsm8k-cot6144-sft-r1/checkpoints/` |
| Differs (labeled) | Model and chat markup. Placement: v6e-64 fsdp16 x tensor4 with 16-row microbatches (Gemma: v6e-16 fsdp16; same chip type). |

## Europe-west4 run (separate, `SFT_SITE=europe-west4`)

User 2026-10-12: a separate training run on the europe-west4 v6e-16 slot `europe-west4-v6e16-extra-20260915:0`. The slot was taken from the Gemma GSM8K GRPO base-start run, which is now paused. This run has its own record and supervisor:
- Jobman experiment `qwen35-4b-base-gsm8k-cot6144-sft-euw4-20261012`;
- supervisor `qwen35-gsm8k-sft-euw4-supervisor.service`;
- run dir `/home/rebecca/qwen35-4b-gsm8k-cot6144-sft-euw4-20261012`;
- W&B run `qwen35-4b-gsm8k-cot6144-sft-euw4-r1`.

The training recipe is identical; `recipe.json` `sites` may override placement only (`worker/site_config.py`). Europe-specific settings:
- **Layout:** v6e-16 with fsdp16, 1 row of 6,144 per chip. This is the Gemma run's own v6e-16 layout. Microbatches are the same 16 rows, two per update.
- **Base checkpoint:** `gs://rebecca_europe_west4/afterpretraining/qwen3.5-4b/base-maxtext-1001bb4d/0/items`. It is converted inside europe-west4 on worker 0, under the claim, from the same HF revision with the same converter as the us-east5 checkpoint. Nothing is copied across regions.
- **Outputs:** checkpoints, token distribution and run outputs go under `gs://rebecca_europe_west4/qwen35-gsm8k-cot6144-sft/qwen35-4b-gsm8k-cot6144-sft-euw4-r1/`.

## Metrics

One budget record per optimizer update, from `maxtext_sft_budget.py` / `budget_metrics.py`:
- chip-seconds by phase;
- prompt and completion tokens;
- useful and padded FLOPs, at 6N per token with N = 4.21e9.

They are written to:
- `BUDGET_METRICS` lines in each host's `sft-worker.log`;
- `budget-metrics.jsonl`;
- the `budget` block of `sft-worker-status.json`;
- W&B `budget/*`.

## Token distribution

For every optimizer update, `worker/token_stats.py` saves two things:
- **(A)** Per-sequence prompt, completion and real token counts.
- **(B)** The model's next-token distribution on every completion token it trains on, from the parameters the update starts from:
  - target-token log-probability;
  - entropy;
  - the top-5 token ids with their log-probabilities.

The logits are the loss's own: an NNX forward pass with dropout off, with the output head applied in 16 vocab tiles. JAX process 0 writes:
- `token-distribution/update-XXXXX.npz`, with fields `row, position, target_id, target_logp, entropy, top_ids, top_logp, prompt_tokens, completion_tokens, real_tokens`;
- a `token-counts.jsonl` summary line per update.

Each .npz is uploaded create-once to `gs://rebecca_east5/qwen35-gsm8k-cot6144-sft/qwen35-4b-gsm8k-cot6144-sft-r1/token-distribution/`, about 9.4M tokens in all. The extra forward pass is timed as the budget `scoring` phase. Its FLOPs are recorded under `tokenstats_forward`, outside the SFT training FLOP totals.

## Outputs

On completion the supervisor:
- verifies the final checkpoint;
- collects every host's logs, status, budget records, token counts and resolved config into `<run dir>/outputs/<run_id>/` and `.../qwen35-4b-gsm8k-cot6144-sft-r1/run-outputs/` (same region);
- counts the token-distribution files;
- syncs W&B and closes the Jobman claim.

W&B: workers log offline. Every 10 minutes each host syncs its own changed offline runs straight to W&B; the controller sends its `wandb login` key on the SSH stdin and it is never written to the TPU.

Nothing is published to Hugging Face.
