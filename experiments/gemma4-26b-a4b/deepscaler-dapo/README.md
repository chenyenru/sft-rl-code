# Gemma 4 26B-A4B · DeepScaleR · DAPO

**Status:** recipe agreed 2026-10-09; implementation in progress, not launched.

Requested 2026-10-08: run DeepScaleR on Gemma 4 26B-A4B with DAPO. Choices so far:

- Start from the HF base model.
- Full DAPO, including dynamic sampling.
- 8,192 response tokens with a 2,048-token overlong buffer.
- Any idle us-east5 capacity.

Agreed 2026-10-09: 16 prompts per rollout step, 8 prompts (128 responses) per update, 16 samples per prompt, ±1 reward, 10 resample rounds then pad, 200-step first block, full DeepScaleR suite every 50 steps, a checkpoint every step (keep 2), and final bf16 weights to HF only after approval. See [`config.yaml`](config.yaml).

## Files

| File | Purpose |
|---|---|
| `config.yaml` | The recipe, with each DAPO paper value or deviation noted |
| `prepare_data.py` | Rebuilds the training parquet from the pinned dataset revision and checks its hash |
| `deepscaler_grader.py` | DeepScaleR's grader, vendored verbatim (rllm `0e2e68b9`) |
| `chat_template.jinja` | Gemma `<|turn>` template used by every Gemma 4 eval (sha256 `6dff0dcb…`) |

## How DAPO maps onto tunix and MaxText

| DAPO piece | Where it lives | Notes |
|---|---|---|
| Clip-higher (0.2/0.28) | tunix `grpo_loss_fn` reads `epsilon_high` | MaxText's standard RL path does not pass it yet; fork change pending |
| Token-level loss | `loss_agg_mode: token-mean` | Already supported |
| No KL | `beta: 0.0` | tunix `DAPOConfig` uses `beta=None`, which `GrpoLearner` treats as "KL on" (`None != 0.0`); fork fix pending |
| Overlong reward shaping | Token-based penalty | tunix `dapo_learner.reward_shaping` measures `len(completion)` in characters; fork fix pending |
| Dynamic sampling | New learner logic | tunix `DAPOConfig.dynamic_sampling` is an unimplemented TODO |
| Off-policy mini-batch updates | `mini_batch_size` < batch, old logprobs from the sampler | MaxText hard-codes `mini_batch_size = batch_size` and enables `return_logprobs` only for agentic rollouts; fork change pending |
| Resume | Skip completed rollout batches | tunix skips already-trained data only for non-RL training |

## Baseline

The step-0 DeepScaleR eval of this model uses 6,144 tokens and 16 samples. Average pass@1 over the five benchmarks is 6.48%, with MATH-500 at 15.59%. About 66% of samples hit the token limit. The base model often writes a correct `\boxed{}` and then keeps generating. See `gemma4-base-deepscaler-eval-asia-20261005`.
