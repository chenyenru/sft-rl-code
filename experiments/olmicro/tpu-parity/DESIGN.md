# Design: OLMicro-275M on our TPU stack, parity prototype (draft, 2026-12-01)

Goal: show that AI2's OLMicro-275M runs in our MaxText fork and in our vLLM rollout path on a us-east5 TPU, with
outputs that match the reference Hugging Face implementation. Asked for by the user on 2026-12-01 ("check whether
it's possible to do a tpu version", then "Yes, plan it").

Status: design only. Nothing built, claimed or launched.

## Why OLMicro

For the SFT-vs-RL allocation question, OLMicro would give a base model with a known history:
- public pretraining and mid-training data;
- 1,707 released checkpoints, including the end of pretraining before any mid-training (`stage1-step0161186` at
  275M), a natural start for a warmup we control;
- five sizes (275M-2.7B) on one recipe, with no teacher distillation;
- RL-Zero that is cheap at this size. AI2 reports 22-52 B300 GPU-hours per 400-step GRPO run up to 1.4B.

Sources: blog https://allenai.org/blog/olmicro, report https://allenai.org/papers/olmicro, code
https://github.com/allenai/olmicro at `7bb974d` (read 2026-12-01).

## Non-goals

No training run, no RL run, no SFT data, and no rebase of the forks onto upstream MaxText. Packing support and the
Tokamax kernel are out of scope too. All of these come after the parity gates, as separate plan items.

## What we already have

- **Pinned fork.** MaxText fork `chenyenru/maxtext`, `sft-rl/main` = `551217de` (2026-10-09), pinned by the repo
  submodule. It contains:
  - `Qwen3NextGatedDeltaNet` in `src/maxtext/models/qwen3.py`, with pure-JAX chunked training/prefill
    (`jax_chunk_gated_delta_rule`, `lax.scan`) and a single-token decode step (`jax_ar_gated_delta_rule`);
  - the Qwen3.5 MoE decoder (`models/qwen3_5.py`) and the Olmo3 decoder (`models/olmo3.py`);
  - the vLLM adapter with a Gated DeltaNet paged-state cache (`integration/vllm/`, block names `qwen3_next` and
    `qwen3_5` hard-coded);
  - the GRPO/DAPO path used by our RL (`MaxTextVllmSampler`).
- **Dense Qwen3.5 port.** Branch `sft-rl/keep/qwen35-grpo-resident`, commit `d1e1677`, with parent `551217de`. It
  ran Qwen3.5-4B GRPO to step 190 on v5p-64/v6e-32 in October. It touched seven files, the template for this port:
  - `checkpoint_conversion/utils/{hf_model_configs,hf_shape,param_mapping}.py`
  - `configs/models/qwen3.5-4b.yml`
  - `configs/types.py`
  - `models/qwen3_5.py`
  - `utils/globals.py`
- **Rollout runtime.** tpu-inference `0.0.0.post2` with our patches in `patches/tpu_inference.py`. MaxText's paged
  path calls tpu-inference's fused conv + Gated DeltaNet kernel (`run_jax_gdn_attention`).
- **Serving.** vllm-torchtpu `0.29.0` already serves a Gated DeltaNet hybrid for us on v5p and v6e: the Qwen3.8-27B
  teacher, `Qwen3_5ForConditionalGeneration`.

## OLMicro-275M vs what the fork implements

Read from `plugins/transformers_plugin/src/transformers_plugin/{configuration,modular,modeling}_olmicro.py`.

| | OLMicro-275M | Fork (Qwen3-Next / Qwen3.5 GDN) | Work |
|---|---|---|---|
| Layers | 10, `full_attention` at i % 5 == 4 (layers 4 and 9), d 640, FFN 5,120 SwiGLU | full attention every Nth layer (`inhomogeneous_layer_cycle_interval`) | config only (interval 5) |
| GDN projections | separate q, k, v, g, a, b, o; 8 key and 8 value heads; key dim 128, value dim 256 | fused `in_proj_qkvz`, `in_proj_ba` | converter builds the fused layout |
| Short conv | three depthwise convs (q, k, v), kernel 4, SiLU, no bias | one depthwise conv over concat(q, k, v) | equivalent; converter concatenates |
| β | **2·sigmoid(b)** (`linear_allow_neg_eigval`) | sigmoid(b), hard-coded | new `gdn_beta_scale` flag (train/prefill/decode paths) |
| Decay | g = −exp(A_log)·softplus(a + dt_bias) | same | none |
| q/k L2 norm | in kernel | `use_qk_norm_in_gdn` | config |
| GDN output | RMSNormGated(head_v_dim, eps 1e-5), w·norm(x)·SiLU(g) | gated norm | check weight form in converter |
| Attention | NoPE; per-head QK RMSNorm (one scale shared by heads); sigmoid gate on the output before o_proj; 8 q / 8 kv heads, head dim 128 | Qwen gated attention with partial RoPE | new attention variant (NoPE + per-head QK norm + gate) |
| Block norms | peri-norm: x + post(f(pre(x))) on both sublayers, 4 RMSNorms per layer, plain w·x̂ | Qwen (1+w) norms, pre-norm | new block; plain `rms_norm` as in OLMO3 |
| Embeddings | × sqrt(640), then RMSNorm (eps 1e-6) | none | new, in the decoder |
| Head | untied; final RMSNorm | — | config |
| Tokenizer | dolma2, vocab 100,352; pad 100277, eos 100257 | — | load from the model repo (the docs warn that `AutoTokenizer` on transformers 5.15 pre-tokenizes wrongly) |

The reference PyTorch path takes β as an array, so the plugin's CPU fallback (`torch_chunk_gated_delta_rule`,
`torch_recurrent_gated_delta_rule`) gives a usable reference without flash-linear-attention.

## Code changes

**Branch.** `sft-rl/olmicro-proto` in `chenyenru/maxtext`, off `d1e1677`. Nothing on `sft-rl/main` or in running
experiments changes. TPU hosts clone from GitHub, so the branch has to be pushed before M0; that push needs the
user's OK.

**Files:**
- **`common/common_types.py`:** `DecoderBlockType.OLMICRO`.
- **`configs/types.py`, `utils/globals.py`:** `gdn_beta_scale`, `embed_scale`, `embedding_norm`, an attention-gate
  flag and per-head QK norm reuse; `configs/models/olmicro-275m.yml`.
- **`models/qwen3.py`:** `beta = gdn_beta_scale * sigmoid(b)` in the chunk and decode paths (default 1.0, so
  Qwen behaviour is unchanged).
- **`models/olmicro.py`:** decoder layer and scannable block. It reuses `Qwen3NextGatedDeltaNet`, adds the NoPE
  gated attention and the peri-norm block, and keeps segment IDs as padding masks only (see Risks).
- **`layers/decoders.py`:** dispatch, norm type, and embedding scale plus norm for OLMICRO.
- **`checkpoint_conversion/utils/{hf_model_configs,hf_shape,param_mapping}.py`:** HF → MaxText mapping:
  - fuse q, k, v, g into the `in_proj_qkvz` layout, in Qwen3-Next's per-key-head grouping, and a, b into
    `in_proj_ba`;
  - concatenate the three conv kernels;
  - map the norms.
- **M2 only:**
  - `integration/vllm/{adapter,hybrid_cache_utils}.py` and the other places that hard-code `qwen3_next` / `qwen3_5`
    accept OLMICRO;
  - `patches/tpu_inference.py` in this repo scales β inside `run_jax_gdn_attention`. The √2·k, √2·v trick doesn't
    work there, because the conv and SiLU run inside the fused kernel;
  - the state cache stays fp32 (AI2 sets `mamba_ssm_cache_dtype=float32`).

Every change gets a read-only Codex review (`hx.py codex`) before it is called done.

## Milestones and gates

All on us-east5, claimed through `analysis/claim_slot.py`, one-shot, released at the end. Preferred hardware is a
v6e-8 in us-east5-b; a v5p-8 is the fallback. 275M fits on one chip, so tests run one process per chip.

**M0. Random-weight parity (no Hugging Face download).**
- **Inputs:** a tiny OLMicro config (e.g. d 256, 5 layers, 4 heads) with random weights from the plugin
  (transformers 5.15.1, torch CPU), converted to MaxText.
- **Checks:**
  - teacher-forced logits, fp32: max |Δlogit| < 1e-4;
  - 32-token greedy continuations identical;
  - prefill-then-decode equals a full forward (KV cache + recurrent state);
  - β scale 1.0 reproduces the unmodified Qwen path bit for bit.
- **Cost:** about 2 hours on a v6e-8 (~16 chip-h). Code from GitHub and PyPI only.

**M1. Real 275M weights, MaxText vs Hugging Face.**
- **Inputs:** `allenai/olmicro-275m-base` `main` (= `stage3-step0047684`) and `stage1-step0161186`, both
  revision-pinned, downloaded read-only from Hugging Face on the TPU VM (about 0.6 GB each in bf16). They are converted
  there and kept host-local.
- **Reference:** the transformers plugin in fp32 on the VM's CPU.
- **Checks:**
  - token IDs identical between our tokenization path and the model repo's tokenizer;
  - teacher-forced logits on 64 prompts at 128, 1K, 4K and 16K tokens, with the long ones exercising the chunked scan
    and both attention layers:
    - fp32: top-1 agreement ≥ 99.9% and mean KL(HF ‖ MaxText) < 1e-5;
    - bf16: top-1 ≥ 99% and KL < 1e-3;
  - greedy 128-token generations identical on 16 prompts through MaxText's decode path;
  - the same checks on the stage-1 checkpoint.
- **Cost:** about 2 hours on a v6e-8 (~16 chip-h).

**M2. Rollout parity in our RL path (MaxTextVllmSampler + tpu-inference).**
- **Checks:**
  - greedy outputs equal MaxText decode on 16 prompts × 256 tokens, or the first divergence is reported with its
    logits;
  - for sampled tokens, the mean and p99 |Δ log p| between the vLLM sampler and a MaxText forward (the train/inference
    mismatch). There's no threshold yet: record it, and compare with the Qwen3.5-4B GRPO run if its logs have one;
  - rollout throughput at 8K and 32K tokens on the v6e-8, for planning.
- **Cost:** about 2-4 hours (~16-32 chip-h).

**Stop rule.** If a gate still fails after three debugging rounds, stop and report the failing layer and the size
of the mismatch.

**Total:** about 50-65 chip-hours. Development is about 1-2 weeks.

## Rules this follows

- Hugging Face is used only on the TPU VM, read-only, at pinned revisions. Never from the controller, and nothing is
  uploaded.
- us-east5 only: no cross-region staging and no bucket copies. Outputs stay host-local, or go to `rebecca_east5` if
  kept.
- Slices are claimed through Jobman and released; slices of other ACTIVE experiments aren't touched.
- One status line back per host over SSH; no files pulled to the controller.
- Nothing is committed or pushed without the user's OK.

## Risks and unknowns

- **β > 1 is untested in every TPU kernel.** The chunked WY solve should stay well conditioned for β ≤ 2, but this
  isn't verified. M0 and M1 test the pure-JAX path, and M2 tests the fused kernel.
- **Packing.** In our fork, segment IDs only mask padding, so a packed SFT would leak the recurrent and conv state
  between examples. Unpacked SFT is fine. Upstream MaxText main has `kernels/attention/gdn_packing.py`, which isn't in
  our fork.
- **Our fork is two months behind upstream.** Upstream main (`2dc9f4d`, 2026-12-01) adds the Tokamax Pallas GDN
  kernel (TPU generation ≥ 6, so v6e but not v5p) and context-parallel GDN. On v5p the pure-JAX scan may cost several
  times the FLOPs of attention.
- **No public 16-32K Gated DeltaNet RL run exists on TPU.** AI2's AIME gains need 32K rollouts.

## After the gates (separate items, each with its own approval)

1. **RL-Zero replication at 1.4B** as an end-to-end check. AI2 reports MATH-500 23.5 → 49.9 and GSM8K-Platinum
   55.8 → 73.2 in 400 GRPO steps (Dolci-RL-Zero-Math, R1-style template, difficulty filter 1-14 of 16).
2. **Unpacked SFT** from `stage1` and `main` checkpoints, for the warmup and allocation design.
3. **Packing reset and Tokamax kernel**, via cherry-picks or a rebase onto upstream.

## Questions for the user

1. **Hugging Face downloads:** may the TPU VMs download OLMicro weights read-only from Hugging Face, as the Vero and
   Europe warmup paths did?
2. **Fork branch:** may I push `sft-rl/olmicro-proto` to `chenyenru/maxtext` when M0's code is ready?
3. **Scope:** is 275M parity enough to decide, or should M1 also check 1.4B (about 3 GB, same steps)?
