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

| DAPO piece | Where it lives |
|---|---|
| Clip-higher (0.2/0.28) | `rl.epsilon_high`, passed to tunix `DAPOConfig` (MaxText `eddfab04`); tunix `GRPOConfig` now declares `epsilon_high` (`2552675`) |
| Token-level loss | `rl.loss_agg_mode: token-mean`; the split train step divides by the mini-batch's total token count |
| No KL | `rl.learner: dapo`: `DAPOConfig.beta = 0.0` (was `None`, which `GrpoLearner` treated as KL on), no reference model built (`56a9f54`, `eddfab04`) |
| Overlong reward shaping | `DAPOLearner` from rollout token counts; `reward_shaping` no longer counts characters (`56a9f54`) |
| Dynamic sampling | `DAPOLearner` + MaxText `make_resample_fn`: replacement prompts keyed by (seed, step, call, round), process 0's rewards on all hosts (`56a9f54`, `eddfab04`) |
| Off-policy mini-batch updates | `rl.mini_batch_size: 8` (2 updates per rollout step), `rl.return_rollout_logprobs: true` |
| Sampler/trainer mismatch | `rl.measure_sampler_mismatch`: actor logprobs on the first rollout call of each step; `sampler_trainer/{logp_diff_p99,frac_ratio_outside_clip}` (`d6fbce5`) |
| Resume | tunix fast-forwards already-trained micro-batches (`_last_iter_step`); replacement draws need no saved state |

## Running

| File | Purpose |
|---|---|
| `recipe.yml` | MaxText RL config for the recipe (paths filled in by the launcher) |
| `deepscaler_data.py`, `deepscaler_reward.py` | Prompt construction and the +/-1 reward; grading matches the step-0 eval on 2,000/2,000 MATH-500 samples |
| `runtime/` | Per-host entry, layouts (v5p-32), the Gemma guard modules from the validated GSM8K GRPO run, host setup |
| `launch.py` | `stage`, `setup`, `start`, `status`, `stop`, `collect` on the us-east5 slice; Jobman claim and heartbeats |

## Baseline

The step-0 DeepScaleR eval of this model uses 6,144 tokens and 16 samples. Average pass@1 over the five benchmarks is 6.48%, with MATH-500 at 15.59%. About 66% of samples hit the token limit. The base model often writes a correct `\boxed{}` and then keeps generating. See `gemma4-base-deepscaler-eval-asia-20261005`.
