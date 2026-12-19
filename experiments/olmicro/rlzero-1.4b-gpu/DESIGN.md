# OLMicro-1.4B RL-Zero on GPU (Neuronic), design draft (2026-12-11)

User 2026-12-11, asked what Neuronic can be used for: "like can i do training", then "Small-model RL", then
"OLMicro-1.4B". Each stage below needs its own go-ahead; approving the design approves none of them.

**Status.** User 2026-12-11: "Yes, at 16K", which approves building stage 0 at a 16K response cap. The stage-0 files
are in this folder and the user runs them on Neuronic. Stages 1–3 aren't approved.

Already checked on the controller, on CPU:
- `recipe.overrides()` and `tiny_overrides()` compose against verl 0.10.0's `ppo_trainer` config (all keys exist);
- verl resolves `OlmicroSharedRewardManager`;
- the manager scores a fake verl batch correctly, and grading works inside a Ray worker;
- AI2's HF model runs on transformers 5.18 / torch 2.14 (PyTorch fallback, random tiny config), with padding
  changing log-probs by at most 2e-6.

## Goal

Run the OLMicro-1.4B RL-Zero (`../rlzero-1.4b/DESIGN.md`) on the lab's Neuronic GPU cluster instead of TPU, with the
same problems, prompt, reward and recipe. The TPU version has not got past its first update: on a v6e-8 the update
needs 33 GiB of temporaries per chip against 31 GiB, at both 33K and 17K tokens, and the work moved to v6e-32/64. One
8 × L40 node (368 GB) has room for a 1.4B model at 16K-token rollouts.

## Where it runs

- **Neuronic** (Princeton SEAS Slurm): one node, 8 × L40 46 GB, 104 cores, 512 GB RAM. Nodes connect over 10 GbE, so
  the run stays on one node. Internet works from the cluster (Hugging Face, PyPI, GitHub, W&B).
- **Who submits:** the user, from their laptop. This controller can't reach Neuronic (campus firewall). Claude writes
  the files here; the user copies them over and runs `sbatch`.
- **Storage:** code in `~` (16 GB); the environment, model, checkpoints and logs in `/n/fs/vision-mix/<netid>/`
  (26 TB shared by the lab); pip, HF and Triton caches in `/scratch/<netid>` (per node, purged).
- **Della fallback:** accounts `zhuangl` / `zhuangl-gpu` give A100 80 GB, 4 per node. Della compute nodes are offline,
  so the model and wheels would be fetched on a login node first. It is not planned unless Neuronic's queue is bad.
- **GCP:** none. No bucket reads or writes, and no TPU chip-hours from the harness budget.

## Software

- **Model support exists upstream.** AI2's `allenai/olmicro` ships `plugins/transformers_plugin` (HF modeling) and
  `plugins/vllm_plugin` (registers `OlmicroForCausalLM` in stock vLLM), plus `flash-linear-attention==0.5.2` for the
  Gated DeltaNet kernels. AI2 tested them with transformers 5.12–5.15 and vLLM 0.19.1–0.25, on A100 and B300.
- **Trainer: verl 0.10.0** (FSDP actor and vLLM rollout on the same GPUs), on its own tested stack: **vLLM 0.34.0,
  torch 2.14.0, transformers 5.18.0** (`constraints.txt`).
  - verl 0.10's weight sync from FSDP to vLLM calls `start_reload` / `finish_reload`, which first appear in vLLM 0.34.
    With vLLM 0.25 the first sync would fail (found by Codex, checked in both sources).
  - verl 0.9.1 doesn't need them, but it requires transformers < 5.11, below the plugin's 5.12.
  - So the OLMicro plugins run past AI2's tested versions, installed with `--no-deps`. Checked on CPU so far: the HF
    model imports and runs on transformers 5.18 / torch 2.14, and the vLLM plugin carries an import fallback for the
    vLLM ≥ 0.22 layout, which vLLM 0.34 still has.
  - **L40 (Ada, sm89) and the plugins on vLLM 0.34 are untested.** Stage 0 checks both.
  - The fallback, if stage 0 fails on the plugins, is a small patch to verl's sync path or TRL's `GRPOTrainer`.
- **verl settings for the recipe** (`recipe.py`; all keys compose against verl 0.10.0's config):
  - Dr.GRPO advantages (`norm_adv_by_std_in_grpo=false`), token-mean loss, clip 0.2 / 0.272, no KL;
  - DAPO dynamic sampling (`filter_groups`);
  - the custom reward manager;
  - and, to match tunix:
    - **old policy = the sampler's log-probs** (`rollout_correction.bypass_mode=true`, PPO-clip). Tunix with
      `use_rollout_logps` (its default) does the same, whereas verl's default recomputes them with the actor;
    - **no dual clip** (`clip_ratio_c=1e9`). Tunix applies one only when `epsilon_c` is set, and verl's default
      is 3.0.
- **Pinned:** model `allenai/olmicro-1.4b-base` @ `fa0993b51e6b1d0152332f4988edb7ddf9c66aeb` (as on TPU), the
  `allenai/olmicro` commit `7bb974d` for both plugins, and the package versions above. Stage 0 checks the installed
  versions and plugin commits against them.

## Recipe (the TPU 1.4B RL-Zero's, `../rlzero-1.4b/recipe.yml`)

| Setting | Value |
|---|---|
| Data | `olmicro-pool-v1/pool.parquet`: 57,799 problems, sha256 `f69ba7ec5dc14af7...`, 10.8 MB, on this controller (built here from local files, so nothing comes from GCS) |
| Prompt | `data/prompts/shared_format.py`, `tokens=OLMICRO` (no BOS, ends with the `<think>\n` prefill) |
| Reward | 0.8 × correct + 0.2 × format-valid (`label-budget/rl/reward.py` logic, `shared_format.grade_math`) |
| Batch | 32 prompts × 8 samples, one optimizer update per step |
| Optimizer | AdamW (b1 0.9, b2 0.999, weight decay 0.0 instead of verl's default 0.01), gradient clipping 1.0, constant LR 1e-6, no warmup, fp32 master weights (FSDP mixed precision, bf16 compute) |
| Loss | Dr.GRPO advantages, token-mean, clip 0.2 / 0.272, no KL |
| Dynamic sampling | drop constant-reward groups and refill. The TPU caps refills at 4 rounds; verl 0.10's V1 replay buffer ignores its cap setting (`max_num_gen_batches`), so here refills aren't capped |
| Sampling | T 1.0, top-p 1.0 |
| Lengths | prompt ≤ 1,024, response ≤ 16,384 tokens (the TPU run's cap; the 2.7B recipe and AI2 use 32K, see Open questions) |
| Steps | 400 |

**Reward port detail.** The TPU reward marks a completion format-valid only when the decoded text ends with
`<|endoftext|>`. verl decodes responses with special tokens skipped by default, so the wrapper must decide whether
EOS is present from the response token IDs (or the valid length) instead of the text. Otherwise every completion
scores format-invalid.

**Comparable with:** the TPU OLMicro-1.4B RL-Zero (same problems, prompt, reward and settings, if the TPU run gets
going), not bitwise: different framework, kernels, sampler and data order. **Not comparable with** AI2's published
1.4B RL-Zero (Dolci prompts, R1 template, difficulty filter).

## Layout on one node (to be confirmed by the smoke test)

- **Actor:** FSDP across 8 GPUs, gradient checkpointing, token-based dynamic batches (one 17K sequence per GPU at a
  time to start). fp32 weights and Adam take about 16 bytes × 1.42B ≈ 23 GB in total, roughly 3 GB per GPU.
- **Rollout:** vLLM, TP 1, one engine per GPU, sharing GPUs with the actor through verl's sleep mode;
  `--mamba-ssm-cache-dtype float32` as AI2's docs give for the GDN state.
- **Reward:** CPU process pool on the node's cores.

## Cost and time (estimates, not measured)

- AI2 reports 22–52 B300 GPU-hours per 400-step GRPO run for models up to 1.4B. Generation is memory-bound, and an
  L40 has roughly a ninth of a B300's memory bandwidth, so that's roughly 200–500 L40 GPU-hours. On one 8-GPU node,
  that's about **1–3 days** of wall time.
- **Money:** none in GCP. It does use the user's Neuronic fairshare, which decays with a 14-day half-life.
- **Disk:** a full checkpoint with optimizer state is about 23 GB. Keep the last 2 plus every 100th step: under
  150 GB in the project space.

## Stages

0. **Environment, parity and a 2-step check run** (`setup_env.sh` in `salloc`, then `sbatch stage0.slurm`: 1 GPU,
   up to 4 hours). `stage0_check.py` runs:
   - versions and plugin commits against the pins;
   - the chat template through the tokenizer verl loads, against `shared_format` on all 512 census problems;
   - the reward self-test, also inside a Ray worker;
   - vLLM vs HF log-probs on 16 sampled completions of up to 16K tokens. The reference is HF in fp32, and HF in bf16
     sets the noise floor. The gate checks the sampled tokens' |Δ log p| overall, per request and past token 4,096,
     plus tie-aware top-1 agreement and padding equivalence. The TPU gate's fp32-vs-fp32 limits don't apply, because
     vLLM samples in bf16.
   - **a 2-step verl run on one GPU** (4 prompts × 4 samples, 1,024 tokens). It exercises verl's real dataset,
     template, vLLM rollout with the FSDP weight sync, and the reward loop. It checks that the rollout-vs-actor
     log-prob mismatch (`rollout_corr/kl`, `k3_kl`) is small at both steps, which a broken sync would make large, and
     that every prompt the reward manager saw equals `shared_format`'s.

   **Gate:** `STAGE0_SUMMARY PASS`.
1. **2-step smoke** (`sbatch`, 1 node, 8 GPUs, about 2 hours). Two RL steps on the 512-problem census pool
   (`label-budget/rl/data/census-smoke.parquet`) at the full 16K cap: rollout, reward, update, a checkpoint save and a
   resume. Measures step time, peak memory per GPU and reward statistics. **Gate:** both steps finish, resume works,
   and the measured step time × 400 is reported before stage 2.
2. **400-step run** (`sbatch` with checkpoints every 20 steps, resubmitted until done). Needs its own approval with
   stage 1's measured time.
3. **Eval** under protocol `olmicro-label-budget-math-v1` (AIME 2026 × 16, MATH-500 × 4, GSM8K-Platinum × 1, T 1.0,
   top-p 0.95, 32K) with GPU vLLM. This is a separate port, proposed after stage 1.

## What Claude writes (each reviewed by Codex before the user gets it)

- `setup_env.sh`: builds the environment and caches the model in the project space.
- `stage0_check.py`: the parity and reward checks.
- `reward_verl.py`: the verl wrapper around `shared_format.grade_math`, with token-ID EOS detection.
- `prepare_data.py`: pool parquet → verl's parquet (prompt as rendered text, ground truth, data source).
- `smoke.slurm`, `run.slurm`: the verl launch, with the recipe above as Hydra overrides.
- A bundle (`tar.gz`) with these files, `data/prompts/`, the pool and the census parquet, sent to the user to copy over.

## Open questions for the user

1. **Response cap:** 16K, to match the TPU 1.4B run, or 32K, the 2.7B recipe and AI2's setting, which only fits on GPU
   here? 32K roughly doubles the time per step.
2. **W&B:** log to the same project as the TPU OLMicro runs, or to a new one? The user logs in on Neuronic; Claude
   never handles the key.
3. **Project directory:** does `/n/fs/vision-mix/<netid>` exist yet? If not, Taiming creates it.
