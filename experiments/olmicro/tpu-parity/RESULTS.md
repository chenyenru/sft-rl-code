# OLMicro-275M TPU parity: results (2026-12-02)

Plan item `olmicro-parity-275m`, design in [DESIGN.md](DESIGN.md). All runs were on one us-east5-b v6e-8
(`rebecca-spare-us-east5-b-v6e8-r6a61a2c49abb1b5ee9ab`, claim `olmicro-parity-20261202T140053Z`, 14:00–14:47 UTC, released
LOST). The four slices claimed before it were preempted 1–21 minutes after the claim. Chip-hours held across all five
claims: about 11 of the 65 approved.

| Gate | Result |
|---|---|
| M0 random-weight parity | Accepted as passed by the user (2026-12-02, "Accept M0"). 13 of 15 checks pass. The fp32 logit bound (max \|Δlogit\| < 1e-4) misses on tiny variant A: 1.65e-4. After three debugging rounds, the miss is fp32 rounding, not a layer: HF's own fp32 forward misses an all-fp64 forward of the same model by 1.14e-4. The bound in DESIGN.md is unchanged. |
| M1 real 275M weights | Pass, both revisions |
| M2 vLLM rollout | Complete. Weights sync exactly; greedy and \|Δ log p\| numbers below; throughput measured |

## M0: random weights, tiny configs (no Hugging Face)

The tiny configs are:
- **Variant A:** d 256, 10 layers, logits up to 22.5. The harness multiplies the lm_head by 6 to widen greedy margins, which also scales the logits.
- **Variant B:** d 192, 5 layers, GQA, unequal GDN heads.

Both are compared with AI2's plugin (transformers 5.15.1, torch CPU), sequence lengths 1, 7, 64, 65 and 200.

| Check | A | B |
|---|---|---|
| fp32 logits, max \|Δ\| (scan 0 and scan 1 identical) | **1.65e-4 (fail)**: 4.1e-5 at length 1, 1.25e-4 at 64, 1.65e-4 at 200 | 9.5e-5 (pass) |
| 32-token greedy (100-token prompt, crosses a 64-token chunk) equals HF | pass | pass |
| prefill then decode equals a full forward | pass | pass |
| HF cache equals HF no-cache greedy | pass | pass |

β scale 1.0 reproduces the unmodified Qwen GDN path:
- **fp32:** parameters, logits, engine parameters, decode logits and decode tokens are all bit-identical.
- **bf16:** the forward is bit-identical.
- **bf16 decode:** the patched decode runs. The pristine tree's bf16 decode fails with a `dynamic_update_slice` dtype error, which the kvcache fp32 fix in this branch removes.

M0 took 86 s.

**Debugging rounds for the variant A logit miss:**
1. **The same MaxText model on the VM's CPU.** MaxText on CPU misses HF fp32 by 1.77e-4, so it isn't a TPU arithmetic effect. Against HF float64, MaxText CPU is 1.56e-4 and MaxText TPU 1.48e-4, while HF fp32 itself is 1.32e-4 away.
2. **Per-layer outputs on the 200-token sequence** (relative to the largest activation; MaxText vs HF64, then HF32 vs HF64):

   | Layer | MaxText | HF fp32 |
   |---|---|---|
   | 0 | 8.4e-7 | 7.2e-7 |
   | 4 (attention) | 3.6e-6 | 2.7e-6 |
   | 9 (attention) | 7.1e-6 | 5.5e-6 |
   | logits | 6.5e-6 | 5.6e-6 |

   This is the CPU run; the TPU run gives logits 6.6e-6 vs 5.6e-6. MaxText stays within 1.6× of HF's own fp32 error at every layer, and the error grows smoothly with depth. No GDN or attention layer jumps. On variant B the two are equal at every layer.
3. **An all-fp64 reference.** Even in float64, the plugin casts RMSNorm, the gated norm, the GDN gates and recurrence, and the eager softmax to fp32. In the diagnostic process only, those casts were patched to float64 (`m0-diag --true-fp64`); the patched logits differ from the mixed ones by 2e-5–6e-5.

   | Distance to the all-fp64 forward | Variant A | Variant B |
   |---|---|---|
   | HF fp32 | 1.14e-4 | 8.9e-5 |
   | MaxText CPU | 1.49e-4 | 6.5e-5 |
   | MaxText TPU | 1.43e-4 | not run |

   The reference itself exceeds the 1e-4 bound on A, so an absolute 1e-4 bound at this logit scale is below fp32 noise.

**Decision:** the user accepted M0 as passed on this evidence (2026-12-02, "Accept M0"). The 1e-4 bound itself was not restated.

**Not verified:**
- That the patched reference is fp64 end to end. Intermediate dtypes weren't traced; the attention backend (SDPA by default) wasn't recorded.
- A relative bound or a smaller lm_head scale for A. The gate wasn't changed.

## M1: real weights, MaxText vs the plugin (fp32, VM CPU)

Revisions:
- `main`: `04437a6ce781aa9fbd3063f74d372cf7e1999c06`
- `stage1-step0161186`: `3d565f20402b1ad7cae8d4dc046161666e15926b`

Both were downloaded read-only from Hugging Face on the VM, without a token.

Checks before scoring:
- the config matches `olmicro_275m_dict`;
- the repo's `modeling_olmicro.py` and `configuration_olmicro.py` are byte-identical to the plugin's;
- the tokenizer matches on 45 texts: MaxText's tokenizer, the repo's tokenizer and raw `tokenizer.json`, "2024" → `202`+`4`, eos 100257, pad 100277, no BOS.

There are 16 prompts per length (64 in total). Each cell is top-1 / mean KL(HF ‖ MaxText).

| Revision | Precision | 128 | 1K | 4K | 16K | Pooled |
|---|---|---|---|---|---|---|
| main | fp32 | 100% / 4.6e-9 | 100% / -7.8e-10 | 100% / 4.4e-10 | 100% / 4.3e-10 | 100% / 4.0e-10 |
| main | bf16 | 100% / 5.0e-5 | 99.57% / 1.1e-4 | 99.52% / 1.1e-4 | 99.54% / 1.3e-4 | 99.54% / 1.24e-4 |
| stage1 | fp32 | 100% / 2.2e-9 | 100% / 1.7e-9 | 100% / 2.2e-10 | 100% / -5.1e-11 | 100% / 9.7e-11 |
| stage1 | bf16 | 99.61% / 3.9e-5 | 99.59% / 8.0e-5 | 99.62% / 8.0e-5 | 99.59% / 9.7e-5 | 99.59% / 9.3e-5 |

- **fp32 KL:** small negative values are fp32 cancellation at the noise floor. The largest per-position KL is under 7e-7.
- **bf16 KL:** the largest per-position KL is 0.06 (main, 16K).
- **Every bucket passes on its own**, not just the pooled number.
- **Greedy:** 128-token greedy through MaxEngine (fp32) matches HF on 16/16 prompts for both revisions.

M1 took 386 s.

## M2: MaxTextVllmSampler + tpu-inference (fused conv + GDN kernel, β scaled in the patch)

- **Weight sync:** all 144 vLLM parameters were written and equal the synced MaxText weights byte for byte (0 missing, 0 differ). The 40 GDN recurrent-cache leaves (`*.attention.cache.*`) are engine state and are skipped.
- **Greedy, 16 prompts × 256 tokens, vs MaxEngine decode:**
  - bf16: 8/16 identical.
  - fp32: 12/16 identical.
  - Every first divergence is a near-tie: MaxEngine prefers its own token by 0–0.062 nats in bf16 and 0.014–0.037 nats in fp32, and vLLM prefers its own by 0.001–0.069 nats.
- **Sampled tokens** (temperature 1, 16 × 256 = 4,096 tokens), vLLM log p vs a MaxText forward on the same tokens:

  | MaxText forward | mean \|Δ log p\| | p99 | max |
  |---|---|---|---|
  | bf16 | 0.0121 | 0.069 | 0.154 |
  | fp32 | 0.0084 | 0.046 | 0.101 |

  There's no threshold. The Qwen3.5-4B GRPO number wasn't found locally (its logs would be in the bucket), so it wasn't compared.
- **Throughput:** 1 chip, 64 sequences, 256-token prompts, every sequence at full length, wall time of one `generate` call.

  | New tokens per sequence | Tokens/s | Wall time |
  |---|---|---|
  | 8,192 | 7,260 | 72 s |
  | 32,768 | 4,791 | 438 s |

M2 took 684 s.

**Not verified:**
- The tpu-inference recurrent state dtype in the paged cache. We pass `beta_scale` only; the fp32 cache leaf is MaxText's.
- Scanned native decode.
- v5p.

## Deviations from DESIGN.md

- **Code reached the VM over scp**, controller → VM, in us-east5. After the gates, the port was committed locally on the fork branch `sft-rl/olmicro-proto` as `7ae74a41` (user 2026-12-02: "Commit, don't push"). Its 18 files are byte-identical to the bundle that ran the gates. The branch is not pushed.
- **Extra fork files:**
  - `layers/nnx_decoders.py`: NNX is the default decoder.
  - `layers/attentions.py`: the attention gate.
  - `inference/kvcache.py`: the fp32 GDN state leaf.
  - `inference/maxengine/maxengine.py`: `prefill_concat` is refused for olmicro.
  - `trainers/post_train/rl/train_rl.py` and `integration/vllm/maxtext_vllm_adapter/adapter.py`: block names.
- **`tensorflow-text==2.21.1`** is pinned after MaxText's lowest-resolution install. 2.21.0 fails to import against tensorflow 2.21.0 with `undefined symbol icudt77_dat`, and MaxEngine imports it through seqio.
- **tpu-inference rejects per-request sampling seeds**, so M2 samples from the engine RNG (engine seed 0).

## Reproduce

Tools live in `tools/`:
- `remote.sh`: run from the controller.
- `pipeline.sh` and `host_setup.sh`: run on the VM.
- `parity.py`: gates and diagnostics.

Stage the code, then run the gates:

```bash
tools/remote.sh stage CLAIM.json STAGE_DIR
tools/remote.sh pipe CLAIM.json setup-base m0 m0-diag m1-fetch m1 setup-vllm m2
tools/remote.sh status CLAIM.json pipeline
```

`m0-diag` and `m0-layers` are debugging aids, not gates. The staged bundle has four archives:
- `maxtext-patched.tar.gz`: the fork working tree at `d1e1677` plus the port, now committed as `7ae74a41`.
- `maxtext-d1e1677.tar.gz`: the pristine tree.
- The plugin at `7bb974d`.
- tunix at `02fd222`.

## Codex reviews (read-only)

There were six rounds. Fixes from the first two rounds are listed in the journal of 2026-12-01/02. The later rounds:
- **Setup and remote fixes.** Codex found no bugs. Fixed: phase validation, `cd || exit`, checksum failures in `tools`.
- **Diagnostics, sync check, pipeline.** Fixed:
  - stale `.done` markers on restage;
  - an empty `pipe` reporting done;
  - `status` on an unstaged VM.

  Codex's mixed-precision point about the fp64 reference led to debugging round 3. Codex's coverage concern about the sync check was settled from the data: 144/144 compared.
- **The true-fp64 patch.** It reaches every explicit fp32 cast; no result-changing issues.
- **The fork's packing guards, before the commit** (`types.py` and `maxengine.py` had changed after round 2). The guards cover the standard config loader and the built-in packed-prefill path, and the enum comparison is correct. Not fixed, so the commit stays the tested code; listed under follow-ups.

Open items (tooling only):
- `stage` keeps old work directories, so `m0` refuses its existing work dir on a reused VM.
- `status` says `running` when no job exists.
- `m0-diag` reuses a reference file by name.
- M2's exit status doesn't depend on greedy agreement; it's a report.

## Follow-ups

- Qwen3.5's `prefill_concat` has the same packed-prefill hazard; olmicro now refuses it.
- The remaining bf16 cast points in the GDN.
- The exporter doesn't fill in the GDN dimensions.
- A duplicate marker in `patches/tpu_inference.py` predates this work.
- Scanned native decode isn't covered.
- Guard gaps from the last Codex round:
  - `RLConfig` doesn't inherit the olmicro checks, so `train_rl` with a `packing=true` override would pass validation. No evidence the RL trainer packs through that flag.
  - Calling `insert_partial` directly bypasses the `prefill_concat` guard, because the GDN state leaves are named `cached_prefill_key/value`.
  - A zero `gdn_num_key_heads` or `inhomogeneous_layer_cycle_interval` raises `ZeroDivisionError`, not a validation error.
  - A custom config that sets `decoder_block=olmicro` without the preset inherits `packing: true` and now fails until it sets `packing=false`.
- Packing reset and the Tokamax kernel; RL-Zero at 1.4B (DESIGN.md "After the gates", each needs approval).
