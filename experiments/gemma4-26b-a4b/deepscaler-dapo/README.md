# Gemma 4 26B-A4B · DeepScaleR · DAPO

**Status:** verified on v5p-32 on 2026-10-09 (2 rollout steps, 4 optimizer updates). The 200-step run (shard `main`) started 2026-10-09 under `gemma4-deepscaler-dapo-supervisor.service`.

Requested 2026-10-08: run DeepScaleR on Gemma 4 26B-A4B with DAPO. Choices so far:

- Start from the HF base model.
- Full DAPO, including dynamic sampling.
- 8,192 response tokens with a 2,048-token overlong buffer.
- Any idle us-east5 capacity.

Agreed 2026-10-09: 16 prompts per rollout step, 8 prompts (128 responses) per update, 16 samples per prompt, ±1 reward, 10 resample rounds then pad, 200-step first block, full DeepScaleR suite every 50 steps, a checkpoint every step (keep 2), with no Hugging Face publishing (AGENTS.md, 2026-10-09). See [`config.yaml`](config.yaml).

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
| Resume | tunix fast-forwards already-trained micro-batches (`_last_iter_step`); the global (rollout) step comes from checkpoint metadata, or from optimizer steps / updates per step when that metadata is missing; replacement draws need no saved state |

## Running

| File | Purpose |
|---|---|
| `recipe.yml` | MaxText RL config for the recipe (paths filled in by the launcher) |
| `deepscaler_data.py`, `deepscaler_reward.py` | Prompt construction and the +/-1 reward; grading matches the step-0 eval on 2,000/2,000 MATH-500 samples |
| `runtime/` | Per-host entry, layouts (v5p-32), the Gemma guard modules from the validated GSM8K GRPO run, host setup |
| `launch.py` | `stage`, `setup`, `start`, `status`, `stop`, `collect` on the us-east5 slice; Jobman claim and heartbeats |
| `supervise.py` | Automatic recovery for the 200-step run: follows the Jobman slice (including replacements), starts on READY + idle, heartbeats the measured optimizer step, retries failed attempts from the latest checkpoint with the commits pinned at first launch, closes claims, syncs W&B from the controller every 30 min, and marks the experiment COMPLETED after verifying the final checkpoint |
| `test_preflight.py` | Required files and the supervisor's recovery decisions (`python3 -m unittest test_preflight`) |
| `gemma4-deepscaler-dapo-supervisor.service` | systemd user unit for `supervise.py` (status: `runs/main/supervisor-status.json`) |

## Baseline

The step-0 DeepScaleR eval of this model uses 6,144 tokens and 16 samples. Average pass@1 over the five benchmarks is 6.48%, with MATH-500 at 15.59%. About 66% of samples hit the token limit. The base model often writes a correct `\boxed{}` and then keeps generating. See `gemma4-base-deepscaler-eval-asia-20261005`.

## Verification on v5p-32 (2026-10-09)

Run `6e467b5e`: 2 rollout steps, 4 optimizer updates, checkpointing off. All four workers exited 0.
- W&B: https://wandb.ai/yec01764/gemma4-deepscaler-dapo/runs/gemma4-dapo-verify-v5p32-6e467b5e (actor metrics; `dapo/*` and `sampler_trainer/*` are only in TensorBoard so far).
- Artifacts: `~/gemma4-deepscaler-dapo-20261008/runs/verify-v5p32-r5/collected/`.

| Metric | Rollout step 0 | Rollout step 1 |
|---|---|---|
| Groups generated / kept / padded | 64 / 16 / 0 | 80 / 16 / 0 |
| Mixed groups | 32.8% | 22.9% |
| Generation rounds per mini-batch | 2 | 2.5 |
| Reward mean (generated samples) | -0.943 (2.8% correct) | -0.958 |
| Completion length mean / at 8,192 / over 6,144 | 3,591 / 23.9% / 29.1% | 3,547 / 22.9% / 28.8% |
| Sampler vs trainer: mean / p99 / max \|Δlogp\| | 0.028 / 0.204 / 11.6 | 0.027 / 0.197 / 5.8 |
| Tokens whose ratio is outside [0.8, 1.28] before any update | 0.70% | 0.65% |

Per optimizer update (1-4):
- pg_clipfrac: 0.36%, 0.38%, 0.38%, 0.43%.
- Grad norm: 0.21, 0.23, 0.62, 3.72. Update 4 was clipped at 1.0.
- Learning rate (warmup): 1e-7, 2e-7, 3e-7, 3e-7.
- KL: 0.

Memory per chip (95.7 GiB):
- Rollout: 43.2 GiB.
- vLLM offloaded: 21.8 GiB.
- Actor loaded for training: 27.7 GiB.
- The training micro-batch needs 56 GB of scratch.
- Mid-step resume: 36.7 GiB.

Speed: about 56 minutes per rollout step (4 to 5 generation calls of about 10 to 12 minutes, plus about 1 minute per update). At that rate a 200-step block takes about 8 days.

Fixed along the way (attempts 1 to 4):
- The reward pool under MaxText's loader.
- KV pages are 32 tokens, not 128.
- Six sliding-window attention keys were missing (now guarded by `runtime/validated-gsm8k-settings.json`).
- A p99 metric on multi-host arrays.
- A training-step OOM with resident vLLM, fixed by offloading vLLM and resuming it mid-step.
