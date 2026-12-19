# OLMicro-1.4B RL-Zero on the 60K pool, europe-west4 v6e-8 (design, 2026-12-06)

User 2026-12-06, after asking whether OLMicro RL-Zero can run on europe-west4-a: "how about Olmicro 1.4B", "Yes,
draft it", "Yes, build it"; then, redirecting away from an AI2 replication on Dolci: "no, don't do that. i want you to
do the rl-zero epxerment on the 60k math problems we have. this is the olmicro 1.7b variant". There is no 1.7B OLMicro
(sizes 275M, 450M, 810M, 1.4B, 2.7B); asked, the user chose **1.4B** and **the same recipe as the 2.7B RL-Zero**.
Stages 0-2 (gate + 2-step smoke, 40 chip-hours) have the ready mark (user in the parent session: "launch 1.4b rl-zero
stages0-2"); the budget is 3,500 (user: "Raise budget to 3,500"). The 400-step run needs its own approval.

## What it is

The OLMicro-2.7B RL-Zero (plan item `olmicro-27b-rlzero`, run `olmicro27b-rlzero-60k-*`, us-east5 v6e-32) at 1.4B:

- **Model:** `allenai/olmicro-1.4b-base` @ `fa0993b51e6b1d0152332f4988edb7ddf9c66aeb`, 1,422,110,720 parameters. Its
  config equals the 2.7B one except `hidden_size` 1,280, `intermediate_size` 10,240, 20 layers (full attention at 4, 9,
  14, 19) and `embed_scale` √1280, so the port is a new preset in the MaxText fork.
- **Data:** the 60K pool `olmicro-pool-v1/pool.parquet` (57,799 problems from the 60K OpenR1 SFT set, decontaminated;
  the 2.7B run's file, staged unchanged). 1,806 batches of 32, so 400 steps don't run out.
- **Recipe:** `label-budget/rl/recipe.yml` with only the model changed (and the W&B project): DAPO learner with drgrpo
  advantages, token-mean loss, no KL, clip 0.2 / 0.272, 32 prompts × 8, one update per step, constant LR 1e-6, T 1.0,
  top-p 1.0, dynamic sampling, 1,024 + 32,768 tokens, fp32 weights. Prompt and reward are the 2.7B run's files
  (`label-budget/rl/process_data.py`, `reward.py`: the shared prompt, 0.8 correct + 0.2 format valid), staged unchanged.
- **Comparable with:** the 2.7B RL-Zero, on the same problems and recipe. Not comparable with AI2's published 1.4B
  RL-Zero (their Dolci prompts, R1 template and offline difficulty filter).

## Smoke results so far

- **2026-12-06, 33,792 tokens:** base conversion, port gate (top-1 1.0, mean KL −2.7e-9, max KL 4.1e-7), compile
  (~27 min), the round-0 rollout (384 sequences, ~25 min) and the actor log-probs all worked; the first update failed to
  compile: XLA needs 39.37 GB of HLO temporaries per chip, more than a v6e chip's 31.24 GB (one 33K sequence per chip;
  vLLM's cache had been freed, 9.2 GB in use). 8.61 chip-hours.
- **User 2026-12-06: "16K cap on v6e-8".** The smoke reruns at `--max-target 17408` (1,024 + 16,384), otherwise
  unchanged. This departs from the 2.7B recipe's 32K responses; a 32K update would need a v5p-8 (95 GB per chip).
- **2026-12-06, 17,408 tokens (two attempts, 08:17Z and 14:44Z):** both reached the first update and failed its
  compile the same way: 33.23 GiB of HLO temporaries against 31.24 GiB (9.2 GB in use after vLLM's cache was freed;
  arguments 3.75 GiB). The smoke has used 23.60 chip-hours so far. XLA's memory report (in the slice's
  `/tmp/tpu_logs/tpu_driver*.ERROR*`, read over SSH; `rl_host.sh`'s `RL_DIAG alloc` grep picked a small program's
  report instead) shows that every slot holds an activation for the full 17,408-token sequence: MLP intermediates
  `bf16[1,17408,10240]` (340 MiB each, 17 slots of their own plus many shared), GDN chunk states
  `f32[272,16,128,256]` (544 MiB) and `f32[272,16,64,*]`, and attention projections `bf16[1,17408,16,768]`. No buffer
  is sized like a weight, gradient or optimizer state. So the earlier reading, a ~27 GB part that does not depend on
  length (from 39.37 GiB at 33,792 against 33.23 GiB at 17,408), was wrong. XLA's rematerialization works down to its
  limit (26.92 GiB here), so the reported totals don't scale linearly with length. Per-layer remat is wired: the
  pure-NNX decoder wraps each unscanned layer in `jax.checkpoint` with `prevent_cse`. Why so many per-layer buffers
  are live at once is not found.

## Moved to us-central1-b v6e-32 / v6e-64 (2026-12-06)

Decided by the parent session under the user's overnight mandate (user to it, 2026-12-06 ~10:30Z: "i don't want things
to be block by me. you need to make sure those us-central1-b tpus i have are fully utilized (no idle one)"); journaled
there. After the two v6e-8 failures above, the 16K smoke restarts fresh in us-central1-b on a v6e-32 (8 workers × 4
chips) or v6e-64 (16 workers), using the OLMicro-2.7B layouts of those slices unchanged (`layouts.py`). The 2.7B completed
2 updates at 16K on a central1 v6e-32 with them. Trainer TP 4 splits each sequence's activations four ways.

- **Base:** converted on the VMs from the read-only Hugging Face snapshot into
  `rebecca_central1/afterpretraining/olmicro-1.4b/base-maxtext-fa0993b5-unscanned`, as in Europe. One worker converts
  under the lock; the others wait (as the 2.7B `rl_host.sh`). Nothing is copied from the Europe bucket.
- **Checkpoints and compile cache:** `rebecca_central1/olmicro-rlzero-1.4b/{rl/<run>,xla-cache/rl}`. The run stays in
  us-central1.
- **Gate:** every worker runs `gate14.py` on its own chip 0 before training.
- **Code:** `driver.py` (`--region us-central1 --accs v6e-32,v6e-64`, an idle probe on every worker), `remote_rl.sh`
  (all workers, lines folded as in tpu-parity `remote.sh`) and `rl_host.sh` (zone and bucket per region, per-worker chip
  check, waiting for the converter). The v6e-8 path is unchanged.
- **Staging** sends the ~113 MB bundle to every worker over the controller's ~3 MB/s upload, so expect timeouts and
  retries until bucket staging lands.

## Hardware: one europe-west4-a v6e-8 (8 chips × 31.25 GB)

- **Why here:** the only free capacity in europe-west4-a is the `v6e8-seven` slots, and 2.7B did not fit a v6e-8 (its
  2026-12-04 smoke failed the first update at 9,216 tokens, 22.37 of 31.24 GB in use). Single host also avoids the
  multi-host failure modes.
- **Trainer:** FSDP 8, micro 1 prompt (8 completions, one per chip), full remat, chunked log-probs. fp32 weights +
  gradients + Adam = 22.8 GB, 2.84 GB per chip (2.7B: 5.4).
- **Rollout:** vLLM TP 8, one replica, 256-token pages, hbm 0.35, the 2.7B v6e-8 layout unchanged. The entry frees
  vLLM's KV/GDN cache before trainer-side work (added 2026-12-05, after the 2.7B failure).
- **Main risk:** the first update at 33,792 tokens. Fallbacks, in order, each a new decision: vLLM share 0.25, a 16K
  cap, or a us-east5 v5p-8 (a fresh start there; nothing moves between regions).
- **Compile cache** in `rebecca_europe_west4/olmicro-rlzero-1.4b/xla-cache/rl`.

## Regions and transfers

- Everything is in europe-west4: the base is converted on the VM from a read-only Hugging Face download into
  `rebecca_europe_west4/afterpretraining/olmicro-1.4b/base-maxtext-fa0993b5-unscanned`; checkpoints go to
  `rebecca_europe_west4/olmicro-rlzero-1.4b/rl/<run>`. `rl_host.sh` refuses any other zone or bucket.
- Code and the 10.8 MB pool go controller → VM over SSH at every attempt (~110 MB bundle; GCP ingress, this controller
  is outside GCP); one line comes back. Nothing is uploaded to Hugging Face.

## Stages

| Stage | What | Cap (chip-h) | Gate |
|---|---|---|---|
| 0+2. Gate + smoke (one driver, `--num-batches 2`) | Convert the base; port gate (`gate14.py`: fp32 logits of the preset checkpoint vs the HF plugin, 8 × 1,024 tokens, top-1 ≥ 99.9%, mean KL < 1e-5, max KL < 1e-3; once per VM); then 2 RL steps at 33,792 | 40 | gate passes; rollouts, 2 updates (counted by `rl_host.sh`), checkpoint, no OOM |
| 3. Pilot | 20 steps + one forced resume | from the smoke's step time | measured chip-h/step; reward rising; batches filled; sampler–trainer mismatch small |
| 4. Run | 400 steps (as the 2.7B) | from the pilot | — |

The shared driver claims only while ~10.8 chip-hours of its cap remain (claim, staging, release reserve), so a 40 cap
allows a few attempts. The step-0 prompt probe of the earlier draft is dropped: it priced a Dolci filter, which this
design doesn't use.

## Built (2026-12-06, uncommitted)

- **MaxText fork** (`~/repo/maxtext-olmicro`, uncommitted like the chunked-logprob port already there):
  `configs/models/olmicro-1.4b.yml`, `olmicro_1_4b_dict` / `olmicro_1_4b_config`, and `olmicro-1.4b` in `hf_shape`,
  `param_mapping`, `types` and `globals`. **Bundle:** `build_bundle.sh` → `analysis/olmicro14b-rl/bundle` (the OLMicro
  RL bundle with `maxtext-patched.tar.gz` rebuilt from the fork tree; it differs only by the 1.4B preset).
- **`experiments/olmicro/rlzero-1.4b/`:** `recipe.yml`, `layouts.py`, `entry.py` (the 2.7B entry with the 1.4B check
  and an update count that `rl_host.sh` requires to reach `NUM_BATCHES`), `rl_host.sh`, `prepare_base.sh` and
  `convert_base.py` (the 2.7B ones with repo and preset as parameters), `gate14.py`, `remote_rl.sh`, `driver.py`,
  `build_bundle.sh`, `test_rlzero14.py`.
- **`driver.py`:** the shared OLMicro driver (`tpu-parity/tools/rl_driver.py`), europe-west4 v6e-8 only, with an
  idle-chip check before staging; the broad kill armed only between a passed idle check and the release; no release
  unless the attempt finished, a kill was confirmed or the TPU is gone; no automatic open-claim recovery; one `--cap`
  in (0, 40] required.
- No shared 2.7B or E4B file was changed.
- Codex: c20261205-205638, -210821, -211620, -212040, -212239 on the earlier Dolci build (findings in this code fixed),
  and a review of this version. Left for a separate change to the shared driver: a timed-out `pd.remote` can leave its
  SSH child running; STOPPING/DELETING count as gone; a SIGTERM between the Jobman claim and `state.json` leaves an
  unmetered claim.
- Smoke launch, from the repo root:
  `python3 experiments/olmicro/rlzero-1.4b/driver.py <analysis>/olmicro14b-rl/bundle <analysis>/olmicro14b-smoke --run olmicro14b-rlzero-60k-smoke-<date> --num-batches 2 --data <analysis>/olmicro-pool-v1/pool.parquet --max-target 33792 --cap 40`

## Not verified

- The 1.4B port on TPU (the gate checks it).
- The update's memory at 33,792 tokens on a v6e-8.
- The v6e-8 step time at 1.4B, and so the pilot and run estimates.
