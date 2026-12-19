# Qwen3.5-4B-Base on one v6e-8: SFT and RL-Zero fit check (2026-12-09)

Question (user, through the overnight coordinator session, 2026-12-09: "try Qwen3.5-4B-Base"): can
`Qwen/Qwen3.5-4B-Base` (base checkpoint only, revision `1001bb4d826a52d1f399e183466143f4da7b741b`) run both full-parameter
SFT and RL-Zero on a single v6e-8 (one host, 8 chips of 31.25 GB)? Single-host v6e-8 slices are easier to get in us-east5
than v6e-32s, which spot reclaims after a median of 13 minutes.

## What is reused

- **Model code.** MaxText fork commit `d1e1677e` ("qwen3.5: support the dense Qwen3.5-4B text decoder", the `qwen3.5-4b`
  preset and HF conversion) is an ancestor of the fork tree the OLMicro RL stack ships (`~/repo/maxtext-olmicro`, branch
  `sft-rl/olmicro-proto`). That bundle (`analysis/olmicro14b-rl/bundle`, built by `experiments/olmicro/rlzero-1.4b/build_bundle.sh`)
  runs both paths here: MaxText `train_sft` for SFT, and tunix + vLLM-TPU for RL.
- **The old Qwen3.5 runs** (DeepScaleR GRPO, GSM8K GRPO and SFT, Oct 2026) ran from worktrees on another controller user;
  those worktrees are gone. Their code is on `origin/qwen35-grpo-resident` and related branches. Lessons kept: vLLM needs
  `use_mrope` with sections 11/11/10 in the engine's `maxtext_config`, and the 248K vocabulary ran out of memory under
  data 8 x tensor 4 on a v6e-32.
- **Base checkpoint.** `gs://rebecca_east5/afterpretraining/qwen3.5-4b/base-maxtext-1001bb4d/0/items`, converted by the
  2026-10 run with `scan_layers=false`. The smoke checks it on the VM (in-region) before using it.
- **Drivers.** `experiments/olmicro/rlzero-1.4b/driver.py` on top of `tpu-parity/tools/rl_driver.py` (Jobman claims through
  `claim_slot.py`, idle probe, stage, setup, release only when it is known to be safe), with the launch step swapped.

## Model size

Text decoder only (the vision tower and MTP head are not loaded): 32 layers, 8 gated full-attention layers (16 query
heads, 4 KV heads, head dim 256) and 24 Gated DeltaNet layers (16 key heads, 32 value heads of 128), hidden 2,560, MLP
9,216, vocabulary 248,320 with tied embeddings.

| Part | Parameters |
|---|---|
| Embedding (tied with the LM head) | 0.636B |
| 8 attention layers | 8 x 107.5M = 0.860B |
| 24 GDN layers | 24 x 112.9M = 2.709B |
| **Total** | **4.21B** |

## SFT estimate (recipe of `experiments/gemma4-e4b/openr1-sftrl/sft/recipe.json`)

Settings: 128 sequences per update, no packing, every row padded to 17,408 tokens, fp32 weights, bf16 compute and first
Adam moment, fp32 second moment and fp32 MultiSteps gradient accumulator, full remat, `num_vocab_tiling=16`,
`scan_layers=false`.

Layout: FSDP 8 x TP 1, `per_device_batch_size` 1 (8 rows per microbatch, 16 microbatches per update). This is
`fsdp8-pdbs1`, the layout the Gemma 4 E4B Codeforces SFT ran for 279 updates on us-east5 v6e-8s with this same recipe.

| Per chip | GB | How |
|---|---|---|
| Weights, Adam, gradient, accumulator | 9.5 | 4.21B x (4 + 2 + 4 + 4 + 4) bytes / 8 |
| Saved layer inputs (full remat) | 2.9 | 32 x 17,408 x 2,560 x 2 bytes |
| One layer's recompute | 2-3 | MLP `[17,408, 9,216]` bf16 tensors (0.32 GB each), GDN chunk states `f32[272, 32, 128, 128]` (0.57 GB) |
| Logits, one of 16 vocabulary tiles, fp32, plus its gradient | 2-3 | 17,408 x 248,320 x 4 bytes / 16 = 1.1 GB |
| Gathered bf16 embedding and layer weights | 1.5-2 | 1.27 GB embedding + 1-2 layers |
| **Total** | **~18-20** | of 31.25 |

**SFT is likely to fit, with ~10 GB to spare.** E4B (about 8B stored parameters with its per-layer embeddings, about
18 GB of optimizer state per chip, a 262K vocabulary) fit the same layout. No fallback should be needed;
`fsdp8-pdbs0.5` (32 microbatches) is the one if it is.

Step time: 128 x 17,408 = 2.23M tokens per update, about 7.5e16 FLOPs with remat plus about 1e16 for attention. At
35% of the v6e-8's 7.3 PFLOP/s that is ~35 s per update. GDN in plain JAX is slower than that, so expect 60-120 s. The
smoke measures it. At 90 s, the 26K recipe (606 updates) takes ~15 h on one v6e-8 (~120 chip-h), and the 60K set
(1,404 updates) ~35 h.

## RL estimate (recipe of `experiments/olmicro/label-budget/rl/recipe.yml`)

Settings: DAPO learner, drgrpo advantages, no KL, clip 0.2/0.272, 32 prompts x 8 completions, one update per rollout
step, 1,024-token prompts and 16,384-token responses (17,408 total), fp32 weights, gradients and both Adam moments,
chunked log-probabilities. The trainer and a resident vLLM share the 8 chips.

Layout: trainer FSDP 8 x TP 1, micro 1 prompt (8 completions, one per chip). Rollout: vLLM 2 replicas x TP 4
(`rollout_data_parallelism=2`, `rollout_tensor_parallelism=4`), not TP 8: Qwen3.5 has 4 KV heads, which TP 8 cannot
split. `hbm_utilization_vllm` 0.35.

| Per chip | GB | How |
|---|---|---|
| Trainer state | 8.4 | 4.21B x 16 bytes / 8 |
| vLLM weights (bf16, TP 4) | ~3.1 | the tied 1.27 GB embedding is replicated (Codex review), the other 7.1 GB / 4 |
| vLLM KV and GDN cache (rollout only; freed before the update) | ~7.8 | 0.35 x 31.25 minus weights |
| **Rollout peak** | **~20** | fits |

Rollout capacity: one KV head per chip, 8 attention layers x 256 x 2 x 2 bytes = 8 KB per token per chip, plus about
13 MB of GDN state per sequence per chip, so each attention-DP rank holds about 0.8M tokens at once (128 sequences of
~6K tokens).
Longer rollouts are scheduled in waves (slower, no OOM). Raising `hbm_utilization_vllm` to 0.5 would hold ~1.4M tokens.

**The update is where it breaks.** What the update needs per 17,408-token sequence on this RL stack has been measured
three times, and each time it is far more than per-layer remat would need (about 6-8 GB for this model):

- Gemma 4 E4B, us-east5 v5p-64, one sequence per chip: `jit__train_step` asked for **80.56 GB** (2026-12-07). With TP 2
  (half a sequence per chip) it passed on v5p. On v6e-32 the same TP 2 layout was judged not to fit ("about 40 GB per
  chip or more against 31.25", 2026-12-07).
- OLMicro-1.4B (hidden 1,280, vocabulary 100K), europe-west4 v6e-8, this exact layout: **33.23 GiB** of HLO temporaries at
  17,408 tokens, 39.37 GiB at 33,792 (2026-12-06). XLA's report showed only full-sequence activations, many layers' at
  once.
- OLMicro-2.7B on this layout failed its first update at 9,216 tokens (2026-12-04, before vLLM's cache was freed for the
  update).

Qwen3.5-4B has E4B's hidden size and a similar vocabulary, so its update should need roughly 60-80 GB per sequence at
17,408 tokens. With 8 completions and 8 chips, a v6e-8 cannot hold less than one sequence per chip (tunix's micro batch
counts prompts), whatever the FSDP/TP split. About 20 GB per chip is left after the trainer state and vLLM's weights.

**RL-Zero with 16K responses does not fit on a v6e-8 with the current RL stack.** If the update scales linearly with
length (E4B: ~4.6 GB per 1K tokens; Qwen3.5-4B's 32 layers against E4B's 42 give ~3.5 GB per 1K), about 20 GB of
headroom allows ~4-5K tokens in total, that is 1,024-token prompts plus ~3-4K of response. The smoke measures this.

Ways to get 16K responses with RL on a single host:

1. **Fix the RL update's activation memory.** The SFT path holds one 17,408-token sequence per chip in ~10 GB. The RL
   path (tunix, NNX decoder) needs 4-8x that. The same fix would unblock OLMicro-1.4B on v6e-8. This is engineering
   with an unknown cost: the cause is not found ("why many layers' buffers are live at once").
2. **A v5p-8 does not help either** (4 chips of 95 GB, single host). Its 8 completions over 4 chips put two sequences on
   each chip (~160 GB at E4B's rate).
3. **Shorter responses** (~3-4K): a large departure from the 16K recipe.

Qwen3-1.7B-Base would not change the answer: hidden 2,048 and 28 layers put its update at roughly 50 GB per 17K
sequence on this stack.

## Smoke (one us-east5 v6e-8, after this estimate)

One driver, one claim, two phases on the same VM:

1. **SFT.** The recipe above, 4 updates on the first 512 rows of the 60K OpenR1 SFT file, `fsdp8-pdbs1`. Checks: no OOM,
   peak HBM per chip, seconds per update, checkpoint at update 4 committed under
   `gs://rebecca_east5/qwen35-v6e8-fit/sft/<run>`.
2. **RL.** The RL recipe above, 2 rollout steps on the 512-problem census smoke pool. The response cap is 4,096
   (`--max-target 5120`), the length the estimate says may fit, not 16,384. The estimate and the evidence above say 16K
   cannot fit, and a 16K attempt would spend a full rollout to learn only that. Checks: no OOM, peak HBM per chip, step
   time, checkpoints at steps 1 and 2 under `gs://rebecca_east5/qwen35-v6e8-fit/rl/<run>`. If it runs out of memory, XLA's
   requested size gives the per-token slope, and one retry at `--max-target 3072` follows.

**Padding.** Qwen's tokenizer pads with its EOS (`<|endoftext|>` 248044 is both). MaxText's SFT pipeline drops the pad id
from the loss and tunix masks it out of RL completions, so the EOS would never be trained (Codex review). The smoke's
tokenizer is a copy with pad `<|fim_pad|>` (248063), which leaves the ids and the EOS unchanged.

User 2026-12-09, on the ~4K RL cap: "ok yeah try that".

Not checked: the port's correctness (no logit gate against Hugging Face; the old runs trained on this preset), and
training quality.

Estimate: setup ~0.5 h, SFT ~0.5 h, RL ~1 h, so ~2 h x 8 chips = ~16 chip-h per clean attempt. **40 chip-h** with
room for one retry or preemption.

## Results

(filled in after the smoke)
