# OLMicro-2.7B math RL-Zero (B=20K) on Della with verl: design draft (2026-12-11)

On 2026-12-11 the user asked whether the OLMicro-2.7B RL-Zero can run on Princeton's Della cluster. This file says how
it would run. Under `CLAUDE.md` ("Decisions without the user") it is a new design, and each stage below needs its own
go-ahead from the user.

**Status.** User 2026-12-11: "Yes, approve stage 0 at 16K". That approves building and running stage 0 at a 16K
response cap. The stage-0 files are in this folder (listed under "What Claude writes"), and the user runs them on
Della. Stages 1–3 aren't approved.

Siblings this builds on:
- `../rlzero-1.4b-gpu/`: the same recipe in verl 0.10 for OLMicro-1.4B on Neuronic. Its stage 0 is built and approved
  only for 1.4B at a 16K cap ("Yes, at 16K"), and none of it has run on a GPU yet. This design reuses its reward,
  data conversion, recipe and checks, with the model and hardware changed. Its open problems carry over: the plugins on
  vLLM 0.34, and a reward that must keep special tokens.
- The TPU 2.7B B=20K RL-Zero (plan items `olmicro-27b-rlzero-b20k-east5` and `olmicro-27b-rlzero-b20k-euw4`), whose
  recipe this copies. Its settings are in `label-budget/rl/recipe.yml` and `entry.py`, and
  `tpu-parity/tools/rl_driver.py` launches it.
- `../../qwen3vl-geo3k-verl-della/geo3k_v3_della.slurm`, the Della job for verl that was written on 2026-12-11 but has
  not run yet. This design copies its offline setup, its checkpoint-tracker check and its `--array=…%1` resume pattern.
  Its first run will also be the first evidence of how verl behaves on Della.

## Why

The TPU 2.7B RL-Zero has had little capacity and little memory headroom:
- **us-east5:** 26 v6e-32 claims in 24 h, each lost after about 8–30 min (daily review, 2026-12-09). Across the three
  east5 RL-Zero runs that came to about 20 chip-hours per finalized step. The B=20K copy had one finalized step, for
  about 62 chip-hours.
- **v6e-8:** the update fits only with XLA's windowed einsum off. A 2-update fit smoke on 2026-12-10 measured about
  42 min per step. The europe-west4 v6e-8 copy started from update 0 on 2026-12-11.

One Della node has 4 × A100 80 GB (320 GB). The fp32 training state of a 2.7B model (about 43 GB) fits several times
over, and a job keeps its node for its whole time limit unless something fails.

## Where it runs

- **Cluster:** Della (Princeton Research Computing, Slurm). The run uses one node with 4 × A100 80 GB (SXM), selected
  by `--gres=gpu:4 --constraint=gpu80`, and stays on that node. Jobs give no `--partition`: Della refused one when
  stage 0 was submitted (2026-12-11).
- **Account:** `zhuangl-gpu`, falling back to `zhuangl` if the first is refused or its queue is long. Both are the
  user's accounts. They give access to A100s, but not to the PLI H100 or AI Lab H200 partitions.
- **Time:** 24 h per job; jobs of 24 h or less get Della's `gpu-short` QoS. The run is a job array that runs one task at
  a time (`--array=1-N%1`), and each task resumes from the latest complete checkpoint.
- **Network:** compute nodes have no internet. `della-vis1` has internet and, per Princeton's Della page, a 40 GB A100
  (sm80, the same architecture as the compute nodes). Everything the job needs is fetched and built there, onto shared
  GPFS that compute nodes mount.
- **Storage:** everything goes in `/scratch/gpfs/ZHUANGL/<netid>/olmicro-rlzero-2.7b/`: the environment, model, data,
  caches, checkpoints, logs and offline W&B runs.
  - `/home` is small and holds none of it.
  - `/scratch/gpfs` is not backed up.
  - The group quota is shared with the Geo3K run, which keeps two checkpoints of about 105 GB each. The quota itself
    isn't known here; it's a question for the user.
- **Who submits:** the user, from their laptop. This controller can't reach Della. Claude writes files here and builds
  a bundle; the user copies it to Della and runs the commands.
- **GCP:** none. There are no bucket reads or writes, no TPU chip-hours from the harness budget and no egress. The
  model comes from Hugging Face on `della-vis1`. The data comes from this controller in the bundle.

## Model, data and recipe (from the TPU 2.7B B=20K run)

| Setting | Value | Source |
|---|---|---|
| Model | `allenai/olmicro-2.7b-base` @ `7a7826f1f95306b8e8f11da69a4ae6905dceab89`, about 2.7B parameters | `label-budget/sft/supervise_sft.py` `REVISION` (= `model_revision` in `recipe-olmicro27b-sft-*.json`); the TPU launch pins the same revision |
| Data | `olmicro-pool-v1/rl-b20000.parquet`: 20,000 rows, 3,712,300 bytes, sha256 `88d9048110fd37a6...`; columns problem, answer, problem_id, uuid, source. It is the first 20,000 rows of the decontaminated 57,799-problem pool. It sits on this controller under `experiments/gemma4-e4b/openr1-sftrl/runs/.../analysis/olmicro-pool-v1/` and was built from local files, so it travels in the bundle. | `rl_driver.py --data` in both B=20K launches; `label-budget/data/build_pool.py`; the pool manifest |
| Prompt | `data/prompts/shared_format.py` with OLMicro tokens: no BOS, ending with the `<think>\n` prefill; prompts up to 1,024 tokens | `recipe.yml` `max_prefill_predict_length`; `process_data.py` |
| Reward | 0.8 × correct + 0.2 × format-valid, graded by `shared_format.grade_math` (Math-Verify). A completion is format-valid when its decoded text ends with `<\|endoftext\|>` and `shared_format.parse` also finds nonempty reasoning, the expected tags and exactly one nonempty boxed answer. | `label-budget/rl/reward.py` |
| Response cap | **16,384 tokens** (max target 17,408). Both TPU B=20K runs use it: on 2026-12-06 the user moved the 2.7B RL-Zero from 32,768 to 16,384 ("stop it and relaunch at 16k now"). The comment in `recipe.yml` still says 32K, AI2's setting. | journal 2026-12-06; `--max-target 17408` in both launches |
| Batch | 32 prompts × 8 samples, one optimizer update per step (mini-batch 32) | `recipe.yml` |
| Steps | 400 | `--num-batches 400` |
| Optimizer | AdamW (b1 0.9, b2 0.999, weight decay 0.0), gradient clipping 1.0, constant LR 1e-6 with no warmup; fp32 master weights, bf16 compute | `recipe.yml` |
| Loss | GRPO with Dr.GRPO advantages (no std normalization), token-mean, clip 0.2 / 0.272; no KL, no entropy bonus, no dual clip. The old policy is the sampler's **raw** log-probs. | `recipe.yml`; `entry.py` (`drgrpo`, `raw_logprobs`); verl keys in `../rlzero-1.4b-gpu/recipe.py` |
| Sampling | T 1.0, top-p 1.0, top-k off; vLLM keeps the GDN recurrent state in fp32 (`mamba_ssm_cache_dtype=float32`) | `recipe.yml`; AI2's vLLM docs |
| Overlong | no overlong shaping: a truncated sample is format-invalid, but a correct answer still counts | `recipe.yml` `overlong_buffer_length: 0` |

### Where the GPU port can't match the TPU run

- **Dynamic sampling** works differently in the two frameworks, so different prompts train and steps cost different
  amounts of rollout.
  - **TPU** (tunix DAPO with the MaxText resampler):
    - At most 4 rounds per step: 32 + 16 prompts in round 1, then up to 48 fresh prompts in each later round.
    - Replacement prompts come from the whole 20K file, drawn by a seed keyed on step, call and round. They don't
      advance the main iterator, which reads only the first 400 × 32 = 12,800 rows.
    - If 32 groups with mixed rewards still aren't found after 4 rounds, the batch is padded with constant-reward
      groups, which have zero advantage.
  - **verl 0.10** (built-in V1 replay buffer):
    - It pulls replacements from the main iterator and counts two refill credits per evicted equal-reward group.
    - It discards surplus groups.
    - It has no round cap: `max_num_gen_batches` is ignored, and `max_inflight_gen_batches` only bounds concurrency.
    - It never pads. A step whose groups keep coming back constant keeps sampling, and an array task could pass
      without an update.
  - The `reward_verl.py` port can't change this. Matching the TPU exactly would need a custom replay buffer, which is a
    new decision. Stage 1 logs the prompts fetched, evicted, discarded and accepted per step, and its gate checks a
    forced refill and a forced stall.
- **Data order:** verl's iterator shuffles all 20,000 rows and restarts at the end of the file. The TPU reads a fixed
  12,800-row slice. verl's epoch counter comes from optimizer steps divided by nominal steps per epoch (625), so
  `total_epochs=1` with `total_training_steps=400` stops at step 400 even if the iterator wraps first.
- **Old-policy log-probs:**
  - verl's bypass mode copies the rollout log-probs into `old_log_probs` and skips the actor's recompute, which matches
    the TPU's `use_rollout_logps`.
  - The TPU asks for raw log-probs. vLLM's default (processed) log-probs should be the same at T 1.0 / top-p 1.0 /
    top-k off, but the port pins `logprobs_mode=raw_logprobs` and stage 1 checks it.
  - The loss stays verl's PPO-clip on those log-probs. verl's separate actor `bypass_mode` loss isn't used.
- **Reward:** the wrapper (`../rlzero-1.4b-gpu/reward_verl.py`) decodes the valid response ids with special tokens
  kept. verl's stock managers skip them, which would drop `<|endoftext|>` and make every completion format-invalid. The
  same `grade_math` check then runs as on TPU. Timeouts can't match exactly: the TPU gives a whole batch one shared
  deadline of 15 s × (items / 32 + 1), while the wrapper gives each item 30 s once it has a worker and resets the pool
  on a timeout. Grader failures score 0 on both, so stage 1 counts them over all grading attempts, including groups
  the replay buffer later discards.

**Comparable with:** the TPU 2.7B B=20K runs (same problems, prompt, reward, cap and optimizer settings). Not bitwise
comparable: the framework, kernels, sampler, data order and dynamic-sampling rules all differ. **Not comparable with**
AI2's published RL-Zero, which uses Dolci prompts, the R1 template, a difficulty filter and 32K responses.

## Software

The stack is the 1.4B port's (`../rlzero-1.4b-gpu/constraints.txt`):
- verl 0.10.0: FSDP actor and vLLM rollout sharing the GPUs;
- vLLM 0.34.0, torch 2.14.0, transformers 5.18.0;
- `flash-linear-attention==0.5.2` and `math-verify==0.9.0`, on uv's Python 3.12;
- the OLMicro HF and vLLM plugins from `allenai/olmicro@7bb974d`, installed with `--no-deps`.

Notes on that stack:
- **No older verl fits.** verl 0.10's weight sync from FSDP to vLLM needs vLLM 0.34 or later (`start_reload` /
  `finish_reload`). verl 0.9.1 needs transformers < 5.11, below the plugins' 5.12.
- **The PyPI vLLM 0.34 wheel is a CUDA 13.0 build** (pinned in verl 0.10's `pyproject.toml`). CUDA 13 needs NVIDIA
  driver 580 or newer.
- **What carries over from 1.4B:** the checks it ran on CPU don't depend on model size. The overrides compose against
  verl 0.10.0's config, the reward manager resolves and scores a fake batch, and the HF model runs on transformers 5.18.

### Offline compute nodes

Everything is prepared on `della-vis1`, under `/scratch/gpfs/ZHUANGL/<netid>/olmicro-rlzero-2.7b/`:
- **uv,** at a pinned version with its sha256 checked (as `../rlzero-1.4b-gpu/env.sh`). Its managed Python goes in the
  same folder (`UV_PYTHON_INSTALL_DIR`), so the interpreter is on GPFS rather than on the login node's disk.
- **The venv** with every wheel (installed with `constraints.txt`, which is in the bundle) and the OLMicro plugins from
  GitHub.
- **The model snapshot** at the pinned revision, and a copy of its tokenizer whose chat template is
  `data/prompts/chat_template.jinja`.
- **The verl parquet** that `prepare_data.py` makes from `rl-b20000.parquet`. It is made on the controller and
  shipped in the bundle.

Jobs export these settings:
- `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`;
- `WANDB_MODE=offline`, `VLLM_NO_USAGE_STATS=1`, `VLLM_USE_FLASHINFER_SAMPLER=0`;
- every cache (Triton, vLLM, TorchInductor, XDG) under the run folder;
- `unset RAY_ADDRESS`.

**Kernels compiled at first use:**
- **What compiles:** flash-linear-attention's GDN Triton kernels, vLLM's torch.compile graphs and Inductor kernels.
  They are compiled for each GPU architecture.
- **Where they compile:** on the compute node, in stage 0's own job. Compiling needs no network (Triton ships its own
  `ptxas`), and the caches on GPFS then serve later jobs. `della-vis1`'s A100 is sm80 too, but it's a shared node,
  so `setup_env.sh` doesn't start a model there.
- **FlashInfer:** turning off its sampler doesn't turn off its other backends. It can download cubins at runtime, and
  its JIT paths can need a local CUDA toolkit and headers. The port pins vLLM's attention backend explicitly
  (`attention_backend`, passed through `actor_rollout_ref.rollout.engine_kwargs.vllm`) to one that needs neither, and
  stage 1 checks the backend each engine actually selected and that FlashInfer isn't loaded. Otherwise it has to stage FlashInfer's offline
  artifacts.
- **The real test:** a cold run of the production configuration on a compute node. It has to go through generation,
  the weight sync, the backward pass, a save and a resume with no network. Clean logs from a warm node don't prove it.
  This is in stage 1's gate.

**W&B:** runs are written offline under the run folder. The user syncs them from `della-vis1` with `wandb sync`.
Claude never handles the W&B key.

## Layout on one node (the stage-1 smoke measures it)

- **Actor:** FSDP over 4 GPUs with gradient checkpointing.
  - Token-based dynamic batches with `ppo_max_token_len_per_gpu = 17,408`, which is one longest sequence per GPU at a
    time.
  - verl counts valid tokens, but with `use_remove_padding=false` the tensors are padded to a dense shape, so the real
    peak is measured rather than inferred.
  - No optimizer or parameter offload is planned. The Geo3K 8B run needs optimizer offload; 2.7B shouldn't.
- **Rollout:** vLLM with TP 1, one engine per GPU, so four engines with 64 of the 256 sequences each.
  - The engines share GPUs with the actor through verl's sleep mode.
  - `max_model_len=17408` is pinned. verl's default (null) would take the model's full context.
  - `gpu_memory_utilization` starts at 0.5, as in the Geo3K job.
- **Reward:** `reward_verl.py`'s process pools. Each of verl's reward workers starts its own pool, so
  `RLGPU_REWARD_PROCS × reward.num_workers` is kept at or below the job's CPUs (for example 4 × 8 = 32). Stage 1 fails
  if grader errors or timeouts exceed a small share, since otherwise they silently score 0.
- **No validation pass:** `val_before_train=false` and `test_freq=-1`. The 1.4B recipe points `val_files` at the
  training parquet. verl validates after loading a checkpoint by default, so every array task would otherwise
  generate on all 20,000 problems before its first update. The production overrides set this explicitly, and a check
  script asserts it before launch.
- **Slurm:** `--constraint=gpu80 --gres=gpu:4 --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=480G
  --time=24:00:00 --account=zhuangl-gpu`, values copied from the Geo3K job, minus its `--partition=gpu`.

### Memory estimate per GPU (not measured)

| Part | Estimate | Basis |
|---|---|---|
| fp32 weights + gradients + Adam m and v | 16 B × 2.7B ≈ 43 GB in all, **about 11 GB** per GPU | fully sharded |
| bf16 weights gathered for compute | up to about 5 GB if a whole layer group is gathered; usually much less | FSDP gathers one wrapped module at a time |
| Activations for one 17,408-token sequence, checkpointed | a few GB: the stored layer inputs (17,408 × hidden × 2 B per layer) plus one layer's recompute (MLP intermediates, GDN chunk states) | TPU memory report for 1.4B at 17,408 tokens: `bf16[1,17408,10240]` MLP intermediates (340 MiB each), GDN states `f32[272,16,128,256]` (544 MiB); 2.7B's are wider |
| Full-vocabulary logits for the log-probs | 17,408 × ~100K vocabulary: about 3.5 GB in bf16, about 7 GB in fp32, possibly twice during log-softmax | `use_fused_kernels=false` in the 1.4B recipe. The TPU computes log-probs in 1,024-token chunks (`entry.py` `LOGPS_CHUNK`), so the TPU fit says nothing about this peak on GPU. |
| vLLM | about 5.4 GB of bf16 weights per engine, plus KV cache for the full-attention layers and a constant fp32 GDN state per sequence, inside the 0.5 × 80 GB budget. Sleep mode frees weights and KV during the update; CUDA-graph memory may stay. | OLMicro is hybrid: most layers are Gated DeltaNet, with full attention every 5th layer (1.4B: 4 of 20) |

**Three peaks to measure:** vLLM's startup profiling, the actor update, and the weight sync while vLLM wakes. The
update should fit in 80 GB with tens of GB to spare. The parts most likely to surprise are the logits and the GDN
kernels' workspace at 17K tokens. Fixes, in order: a smaller vLLM share, chunked or fused log-probs, then parameter
offload. None of them changes a recipe setting.

## Time and disk (estimates, not measured)

The estimates differ a lot, so stage 1's measured step time is what stage 2 is planned on.

- **AI2's 2.7B number** (from Codex's reading of the OLMicro paper, p. 19; not checked here): 149 B300 GPU-hours and
  11.1 h of wall time for their 2.7B RL run, with a different recipe and topology (32K responses, Dolci prompts).
  - Rollout dominates and is limited by memory bandwidth. An A100 80 GB has roughly a quarter of a B300's bandwidth
    (about 2.0 vs 8 TB/s).
  - So that's about 600 A100 GPU-hours, or **about 150 h (6–7 jobs of 24 h) on 4 GPUs** at their length.
  - The 16K cap shortens the longest rollouts, which could bring it down toward half. But a step takes as long as its
    slowest sequence, and base-model rollouts often run to the cap.
  - AI2's 22–52 B300 GPU-hours for models up to 1.4B scale to a similar or smaller range.
- **The TPU step time, scaled:** 42 min per step (from a 2-update smoke) is 280 h for 400 steps on a v6e-8. Scaling
  by total memory bandwidth (8 v6e chips ≈ 13 TB/s, 4 A100s ≈ 8 TB/s) gives about 450 h. That is one scenario, not a
  bound. It leaves out verl's different efficiency, the uncapped refills, the FSDP traffic between Della's two GPU
  pairs, compiles, saves and queue gaps.
- **Measured in stage 1, not assumed:**
  - the cost of each 24 h restart: loading the checkpoint, starting Ray and vLLM, compiling;
  - the time per save;
  - rollout, refill, log-prob, update and sync time per step.
- **Checkpoints:**
  - A save holds fp32 weights and Adam m and v: 12 B × 2.7B ≈ 32 GB, before metadata, plus the dataloader state.
    Gradients aren't saved. Stage 1 measures the real size.
  - `max_actor_ckpt_to_keep=2` only rotates the checkpoints the current process saved. Each array task starts with an
    empty list, so older `global_step_*` folders build up across tasks. The job script deletes all but the newest two
    complete ones at startup, never the one it resumes from.
  - Space to budget: after pruning, a task can hold the two inherited checkpoints plus two of its own (verl's
    rotation only sees its own), one being written and a partial one left by an earlier crash: up to about 6 × 32 GB
    ≈ 190 GB, plus the environment and caches (call it 220 GB). The job also prunes after each save to keep the
    total at three complete checkpoints, which brings it nearer 130 GB; stage 1 measures the real save size.
- **Save interval:** set from stage 1's step time, aiming at about 1 h of work at risk per cut. At 42 min per step
  even saving every step leaves 42 min plus the save at risk; at 5 min per step, every 10 steps. A planned stop
  before the 24 h limit isn't free: `--signal=B:USR1` reaches only the batch shell, and verl's loop saves only at
  `save_freq` or the last step. So the run script instead gives each task a step budget
  (`total_training_steps` = the next step that fits in the time left, a multiple of `save_freq`) and lets verl end
  with its final save. Stage 1 tests this normal cutoff as well as the crash case.
- **Shared allocation:** the `zhuangl` / `zhuangl-gpu` allocation is also meant for the Qwen3-VL Geo3K verl run, up to
  8 × 24 h on the same node type. Running both at once takes two nodes' worth of the lab's fairshare and about 340–430 GB
  of scratch together. How much it delays each queue isn't known. Whether to run them in parallel or one after the
  other is the user's call.
- **Money:** none in GCP. It uses the lab's Della allocation.

## Risks

1. **NVIDIA driver.** The vLLM 0.34 wheel is CUDA 13.0 and needs driver 580 or newer. Della's driver version isn't
   known here; the Geo3K job prints it and stops early if torch can't use the GPUs. If the driver is older, the options
   are, in order:
   - CUDA 12 builds of the same versions, if both torch and vLLM publish them;
   - NVIDIA's CUDA forward-compatibility package (`cuda-compat`), which datacenter GPUs such as the A100 support for
     some driver branches;
   - asking Research Computing about a driver update.

   An older verl isn't an option (see "Software").
2. **OLMicro plugins past AI2's tested versions.** AI2 tested them with transformers 5.12–5.15 and vLLM 0.19.1–0.25,
   on A100 and B300. Here they run on 5.18 and 0.34. Stage 0 compares vLLM's log-probs with HF's. If they fail, the
   fallback is a small patch to verl's sync path or TRL's `GRPOTrainer`, which would be a new decision.
3. **Memory.** The estimate above isn't measured (see its fixes).
4. **Throughput.** The estimates run from about 3 to about 19 jobs. Stage 1 measures before stage 2 is proposed.
5. **Offline surprises.** A library may try the network at first use: FlashInfer cubins, a config or tokenizer
   lookup. The cold run on a compute node in stage 1 is the check.
6. **Checkpoints and restarts.**
   - verl saves model, optimizer and extra state as one file per rank, and rewrites the tracker file in place. So a
     cut during a save can leave a folder that has `actor/` and `data.pt` but is missing shards, or a torn tracker.
     The Geo3K check would pass the first.
   - With `resume_mode=auto` and no tracker, verl starts from scratch.
   - verl writes `data.pt` after the actor shards and then rewrites its tracker in place, so presence of files isn't
     enough: a kill during `torch.save` can leave a truncated `data.pt`.
   - The job script therefore treats a checkpoint as complete only when every rank's model, optimizer and extra-state
     file is present and loads, and `data.pt` loads (checked with `torch.load` on CPU before launch). It repairs the
     tracker to the newest complete step, writing a temporary file renamed into place. It refuses to start over when `global_step_*` folders exist without a valid tracker.
   - The step-400 exit uses the same completeness check.
   - `%1` only serializes tasks within one array, so a lock file in the run folder stops a second array or a manual
     resubmission from running at the same time.
7. **Uncapped refills.** See "Where the GPU port can't match the TPU run". verl's refill loop polls without a limit, so the run
   script enforces its own limit on generation dispatches or wall time per step and fails the step cleanly; stage 1
   tests a forced stall against it.

## Stages (each needs its own user approval)

### 0. Environment and parity check

Runs on `della-vis1` for setup and on one A100 for the check, up to 4 h. Setup builds the uv env, installs the plugins,
fetches the model and tokenizer, and unpacks the bundle. Then the 1.4B port's `stage0_check.py`, with the 2.7B paths,
checks:
- the installed versions and plugin commits against the pins, and prints the GPU name and driver;
- the chat template, through the tokenizer verl loads, against `shared_format` on the 512 census problems;
- the reward self-test, also inside a Ray worker. Its cases include an EOS-terminated completion (format-valid) and
  a length-truncated one (format-invalid, correctness still counted), encoded with the real tokenizer and decoded
  through the manager's path.
- vLLM against HF log-probs on 16 sampled completions of up to 16K tokens. HF in fp32 is the reference and HF in bf16
  the noise floor. It looks overall, per request and past token 4,096, with tie-aware top-1 agreement and padding
  equivalence, and separately past token 12,288. vLLM returns raw log-probs, as the recipe and the TPU do. The last 2
  requests set `min_tokens=15360`, which blocks EOS until then; raw log-probs are taken before that masking. At least
  2 completions must be 15,360 tokens or longer, so the 16K end is actually compared. The fp32 reference turns TF32
  off in torch and in Triton's default, but fla 0.5.2's GDN triangular solve asks for TF32 explicitly on Ampere, so
  the reference isn't pure fp32 there.
- vLLM's attention backend is pinned to FLASH_ATTN, here and in the recipe, so nothing falls back to FlashInfer on the
  offline node.
- a 2-step verl run on one GPU (8 prompts × 4 samples, 1,024 tokens, LR 1e-4):
  - The FSDP-to-vLLM weight sync must keep `rollout_corr/kl` small at both steps.
  - Every prompt the reward manager saw must equal `shared_format`'s.
  - No grader failed.
  - Format-valid and correct counts are reported, not gated. At 1,024 tokens a base model rarely closes its answer,
    and the reward self-test covers both cases.

**Gate:** `STAGE0_SUMMARY PASS`.

### Stage 0 on Neuronic too

User 2026-12-11, while the Della job waited behind about 450 higher-priority jobs: "we should probably also run on
neuronic". The same bundle runs stage 0 on Neuronic, the lab's SEAS cluster: 8 × L40 46 GB per node, compute nodes
online, driver 620.70.10 seen by the 1.4B setup run.
- **Paths:** `env.sh` picks the cluster from the filesystem, and `RLGPU_CLUSTER` overrides it. On Neuronic everything
  lives in `/n/fs/vision-mix/<netid>/olmicro-rlzero-2.7b`, a separate folder from the 1.4B port's, with caches on the
  node's `/scratch`.
- **Setup:** `setup_env.sh` runs on a compute node (`salloc`, then `srun bash setup_env.sh`).
- **Job:** `stage0-neuronic.slurm` asks for 2 L40s. The vllm, hf and compare checks use the first one, as on Della.
  The tiny verl run uses both: 2.7B's fp32 weights, gradients and Adam (about 43 GB) don't fit one 46 GB L40 next to
  vLLM, and on two they shard to about 20 GB each. vLLM's 0.2 share is about 9 GB per engine, about 5 GB of it
  weights. That fit is an estimate, not measured.
- **Offline anyway:** the job sets the offline variables although Neuronic is online, so both clusters run the same
  code paths.
- **What a pass on each cluster shows:** the plugins and kernels on sm89 (L40) as well as sm80 (A100).

Stage 1 and later stay as designed for Della. Moving them to Neuronic would need a layout of their own (8 L40s,
368 GB) and a new decision.

### 1. Smoke on the full node

4 GPUs, up to 4 h, in the production configuration (bypass mode on, group filtering on, validation off, the
production paths), on a compute node with cold caches and no network.

The run:
- two RL steps at the full 16K cap on the census pool (`label-budget/rl/data/census-smoke.parquet`), then a save;
- a second job that resumes and runs step 3;
- crash cases: the job killed during the actor-shard write and during the `data.pt` write, and a malformed tracker.
  Each time the next job must fall back to the last complete checkpoint, with its optimizer state;
- the normal cutoff: a task with a step budget that ends with verl's final save, and the next task resuming from it;
- a forced refill: a step where some groups are constant (for example by giving one problem a wrong answer), which must
  refill and finish;
- a forced stall: all groups constant (all answers wrong), which must hit the run script's limit on generation
  dispatches or wall time per step and fail cleanly instead of sampling forever;
- at least one batch where a response at the 16K cap survives filtering and goes through the actor update (forced
  with `ignore_eos` on a few prompts if needed), so the dense-logit peak is actually reached.

It measures:
- step time, split into rollout, refill dispatches, reward, log-prob, update and sync;
- peak memory per GPU at vLLM startup, at the update and at the sync;
- save time and size;
- prompts fetched, evicted, discarded and accepted;
- reward statistics, grader errors and timeouts;
- how many responses reach the 16K cap, and the longest sequence in an update microbatch.

**Gate:**
- All steps finish.
- The resumed step is N+1 and draws the expected next problem IDs.
- `old_log_probs` equals the rollout's raw log-probs.
- There is one optimizer update per 32 × 8 batch.
- The first rollout after the resume uses the loaded weights. In bypass mode verl doesn't compute the rollout-vs-actor
  mismatch, and `actor/ppo_kl` is a signed mean whose errors can cancel. So the check does its own actor forward on the
  first resumed responses and compares with vLLM's log-probs by mean |Δ log p|. A control with deliberately stale
  weights (the pre-resume step's) must fail the same tolerance.
- The forced refill finishes, and the forced stall fails at the limit.
- A 16K-cap response went through an update, and peak memory there is reported.
- Grader failures and timeouts stay below 1% of all grading attempts.
- Nothing tried the network.
- Step time × 400, with its range, is reported before stage 2 is proposed.

### 2. 400-step run

On `rl-b20000.parquet`, with `sbatch --array=1-N%1`. N is stage 1's measured time plus a margin; the save interval
comes from stage 1, and the array is resubmitted if it runs out. It needs its own approval, given with stage 1's
numbers, the GPU-hours and the overlap with the Geo3K run.

### 3. Eval

The final checkpoint, and any chosen intermediate ones, under protocol `olmicro-label-budget-math-v1`: AIME 2026 × 16,
MATH-500 × 4, GSM8K-Platinum × 1, T 1.0, top-p 0.95, 32K. It runs with GPU vLLM on Della.
- This needs a port of its own, because the TPU eval runs MaxText.
- It also needs a conversion from verl's FSDP checkpoint to an HF snapshot.
- Before GPU scores are compared with TPU rows, one checkpoint (for example the base) is scored on both, as a parity
  check.

It is proposed after stage 1.

## What Claude writes (Codex reviews each file before the user gets it)

Mostly the 1.4B port's files, with the model, hardware and paths changed. Shared code is copied, not imported, so the
approved 1.4B stage-0 files stay unchanged.

**Built for stage 0** (2026-12-11): `env.sh`, `setup_env.sh`, `stage0.slurm`, `stage0_check.py`, `recipe.py`,
`reward_verl.py`, `prepare_data.py`, `constraints.txt`, `test_reward_verl.py` and `make_bundle.sh`. The stage-0 bundle
carries the census parquet only. The stage-1 and stage-2 files (`smoke.slurm`, `run.slurm`, the converted
`rl-b20000.parquet`) come with those stages' approval.

Checked on the controller, on CPU:
- `recipe.overrides()` and `tiny_overrides()` compose against verl 0.10.0's `ppo_trainer` config;
- the reward tests pass;
- `prepare_data.py` converts the census parquet;
- the shell scripts parse.

Nothing has run on a GPU.

The files:
- `env.sh`: Della paths (`/scratch/gpfs/ZHUANGL/$USER/olmicro-rlzero-2.7b`), the 2.7B model pin, the offline
  variables and the reward pool size.
- `setup_env.sh`: run on `della-vis1`, not inside `salloc`. It refuses to run inside a Slurm job or without
  internet. It builds the env and fetches the model and tokenizer, and starts no model there.
- `stage0.slurm`, `smoke.slurm`, `run.slurm`: Della `#SBATCH` lines. `run.slurm` adds:
  - the completeness-checked tracker, the run lock, pruning to the newest two checkpoints, and the early stop before
    24 h;
  - a config check that asserts the production overrides (no validation, 400 steps, the checkpoint folder, the
    response cap) before the GPUs are used.
- `recipe.py`: the 1.4B recipe plus:
  - `n_gpus=4`, `max_model_len=17408` and `logprobs_mode=raw_logprobs`;
  - `val_before_train=false`, `test_freq=-1`, `total_epochs=1`, `total_training_steps=400`;
  - the checkpoint settings, the reward-worker count and the offline W&B logger.
- `reward_verl.py`, `prepare_data.py`: copied unchanged from `../rlzero-1.4b-gpu/`. `env.sh` sets the reward's
  per-item timeout to 15 s.
- `stage0_check.py`: copied, with the stage-0 changes above (raw log-probs, the forced long completions and the
  12,288 gate, the A100 check, format counts reported).
- `make_bundle.sh`: the bundle, with these files, `constraints.txt`, `data/prompts/`, the converted
  `rl-b20000.parquet`, the census parquet and SHA256SUMS, for the user to copy to Della.

## Open questions for the user

Stage 0 and the 16K cap are approved (user 2026-12-11). Still open, before stage 1 or 2:

1. **Dynamic sampling:** accept verl's rules (uncapped refills from the main iterator, no padding), bounded by a
   stall gate? Or write a custom replay buffer that copies the TPU's 4-round rule?
2. **Geo3K overlap:** run this alongside the Qwen3-VL Geo3K job on the same allocation, or after it?
3. **Scratch quota:** under `/scratch/gpfs/ZHUANGL`, is there room for about 130–220 GB here plus Geo3K's 210 GB or more?
4. **W&B project:** the TPU runs' `olmicro-label-budget`, or a new one?
