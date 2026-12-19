# Track V: the Qwen3.5-0.8B vision path (Charts & OCR, PS-Vision)

Owner: build track V. Coordinates with track T (`TRACK-T.md`, MaxText fork `~/repo/maxtext-q35-08b`, branch `qwen35-08b`)
and track D (`TRACK-D.md`). Started 2026-12-18 ~12:00 PST.

## Decision (2026-12-18): option (a), the full ViT in MaxText, built on MaxText's own Qwen3.5 vision code

**What was found.** Upstream MaxText (already in our fork since `d1e1677e`'s base) has Qwen3.5 VL support written for
`qwen3.5-35b-a3b` / `397b-a17b`: the vision tower (`models/qwen3_5_vision.py`, subclasses of the Qwen3-Omni ViT in
`models/qwen3.py`), the projector (merger), HF -> MaxText weight mapping and hooks for `model.visual.*`
(`param_mapping.py`), interleaved M-RoPE in the text attention (`Qwen3OmniMoeThinkerTextRotaryEmbedding`, partial
rotary; same math as HF's `Qwen3_5TextRotaryEmbedding`), `(batch, seq, 3)` positions in training, and the soft-token
merge at `<|image_pad|>` (causal attention over image tokens, as in HF). So (a) is not a port from scratch.

**What it lacks, and what track V adds:**

1. **Variable image sizes and many images per example.** Upstream's ViT takes one fixed-size image per batch row
   (it resizes every image to `image_size_for_vit` x `image_size_for_vit`, ignoring aspect ratio). HF and the stage-0
   eval (vLLM) keep the aspect ratio (smart_resize; the protocol fits each image to one of 45 fixed grids,
   `stage0/protocol.json` `image.grid`), and PS-Vision has ~22 pages per paper. Track V adds a **slot-packed** encoder
   path: each batch row carries `N` image slots of `P` patches (uint8 pixels in HF patch order plus each slot's
   `(t, h, w)` grid); per-patch rotary positions and the bilinear position-embedding interpolation are computed on the
   device from the grid, exactly as `transformers.vision_utils` does; attention stays inside one image; the merger
   output is gathered in image order to the `<|image_pad|>` positions. Same parameter names as upstream, so the
   upstream conversion mapping applies unchanged.
2. **The 0.8B vision config** (12 layers, hidden 768, 12 heads, MLP 3,072, out 1,024, 2,304 position embeddings,
   patch 16, temporal 2, merge 2): added to the `qwen3.5-0.8b` preset; checked on the TPU VM against `config.json`.
3. **Host-side preprocessing** that matches HF: chat-rendered prompt and target, `<|image_pad|>` expanded to
   `(h/2)(w/2)` tokens per image, M-RoPE positions by HF's `Qwen3_5Model.get_rope_index`, patches in HF order. Images
   are first fitted with the eval protocol's own rule (`stage0/images.py`: pixel cap, then fixed grid), so training
   and evaluation see the same pixels.
4. **MaxText -> HF export of the vision weights** (upstream raises `NotImplementedError` for the fused qkv), so trained
   checkpoints can be evaluated through vLLM-TPU like stage 0.
5. **RL (later, separate gate):** the Gemma 4 design (`vero-chart-spatial/DESIGN-RL-IMAGES.md`): the learner runs the
   live ViT in its loss; the sampler gets soft tokens from a copy of the vision weights taken at each sync, through a
   Qwen variant of `MaxTextForConditionalGeneration`, with real M-RoPE positions for image tokens
   (`get_mrope_input_positions` is a text-only stub today). Text RL (track T) uses the same `MaxTextForCausalLM`
   decoder, so all four domains sample through one decoder implementation.

**Why not (b), a frozen ViT.** It saves almost nothing here: the ViT code, its conversion and the merge already exist
in MaxText, and the trainable ViT costs only its activations (12 layers at width 768, ~0.1B parameters). Freezing would
also depart from DESIGN.md's full-parameter training. Not chosen; no deviation to confirm on this point.

**Why not (c), vLLM-TPU's own Qwen3.5 model (torchax) as the RL sampler.** It serves images from the HF checkpoint
(stage 0), and MaxText has a torchax weight converter for the 35B MoE. But: the converter covers the MoE text model
only (a dense + vision variant is new code); tpu-inference compiles its vision tower per image shape; and the vision
RL arms would then sample through a different decoder implementation (vLLM's torch GDN) from the text arms. Kept as
the fallback if the soft-token sampler fails its gate.

## Estimates (wall clock, one agent; TPU checks need a free us-east5 v6e-8)

| Piece | Estimate | Gate |
|---|---|---|
| V1 slot-packed ViT + 0.8B vision config + preprocessing + loss plumbing, CPU tests (HF torch reference on random weights) | ~5-7 h | CPU parity vs `transformers` 5.15.1 on a tiny random Qwen3.5 VL |
| V2 TPU parity: real weights, ChartQA-style chart + multi-page paper prompt, logits vs HF | ~1-2 h after a slice | max/mean logit error and top-1 agreement in the range of the text parity |
| V3 SFT smoke with images (train_sft, a few steps, loss falls, no OOM at PS-Vision length) | ~1-2 h after V2 | |
| V4 MaxText -> HF export of the vision tower (for vLLM evals) | ~2 h | round trip bit-exact |
| V5 RL with images: tunix image plumbing for variable patches, Qwen soft-token vLLM class, M-RoPE positions, 2-step smoke | ~1.5-2.5 days | DESIGN-RL-IMAGES gate items 1-8 |

So Charts & PS-Vision **SFT** (A1, and A3's SFT half) can start ~1 day from now if a v6e-8 frees up; their **RL**
(A2, A3's RL half) ~2-3 days from now.

## Deviations for the user to confirm

- None for SFT so far: the whole vision tower trains (`freeze_vision_encoder_params: false`).
- Image sizes in training follow the eval protocol's fixed grids (45 grids, user 2026-12-18 "round image sizes to a
  small set of fixed grids"), not HF's free smart_resize. Same pixels as the evals; recorded here, not a new choice.

## Status (2026-12-18 ~13:00 PST)

| Piece | State |
|---|---|
| V1 slot-packed ViT in MaxText, 0.8B vision config, host preprocessing, SFT iterator + wrapper | built; MaxText branch `qwen35-08b-vision` commits `e73c6ea3`, `0af49ee1` (local, on T's `006ed84f`) |
| CPU tests (`vision/test_q35v_cpu.py`, 10 pass) vs transformers 5.15.1, tiny random Qwen3.5 VL | patch order and pixels = `Qwen2VLImageProcessor` exactly; M-RoPE positions = `get_rope_index` exactly; ViT + merger per image within 2e-4; full-model logits with 2 images per row within 5e-4 (fp32; chunked, unchunked and padded-chunk attention); gradient reaches patch embed, blocks, pos embed and merger; MaxText `loss_fn` on `build_row` batches = hand-computed masked CE; iterator end to end (spawned workers, image sha256 check) |
| Sharding | 100.6M vision parameters FSDP-sharded on their width-768 side; MaxText's replicated-parameter check passes on an 8-device mesh |
| V2 TPU parity gate (`vision/parity_q35v.py`) + V3 SFT smokes (`vision/v_host.sh`: charts 1 image/row; paper 22 pages/row ~23K tokens) | driver `q35v-gate` (user unit, `vision/driver_v.py`, Jobman experiment `qwen35-08b-per-domain-train-20261218`, bundle `runs/train-bundle/v-2249b2ff`; result in `runs/train/q35v-gate/result.txt`) waiting for a us-east5 v6e-8 (none exists right now; track T's smoke waits for one too) |
| Codex reviews | c20261218-121907, -124250, -125856, -131043, -131858: all findings fixed or recorded here (open: SFT resume does not bind the recipe digest (T's launcher binds the run identity; V's production launcher must too); bundle staging may use the in-region `olmicro-label-budget/bundles/` cache like T's) |

**For track T (affects text RL): the MaxText Gated DeltaNet convolution read left-padding tokens.** In training mode
the GDN layer masked the recurrent update by `decoder_segment_ids` but fed the pads' q/k/v projections into the causal
conv of the first 3 real tokens. Tunix's RL learner left-pads prompts; vLLM (the sampler) does not, so learner and
sampler log-probabilities disagree on every left-padded row (tiny Qwen3.5 on CPU: up to 2.7 in logits; Codex
c20261218-131043). Fixed in `qwen35-08b-vision` commit `2249b2ff` (`models/qwen3.py`: pads are zeros before the conv;
test `vision/test_q35v_cpu.py::test_left_padding_does_not_change_gdn_outputs` fails without it). T's branch `qwen35-08b`
does not have it: cherry-pick `2249b2ff` before the RL smoke, or watch `sampler_trainer/logp_diff_*` there.

For track T: MaxText's tied-embedding logits always round the embedding table to bf16
(`layers/embeddings.attend_on_embedding`, upstream), so an "fp32" parity run still carries ~1% logit noise from that
cast (measured on a tiny model: max |logit diff| 1.7e-3 from position 0 with every layer zeroed). Expect it in the text
parity; the CPU tests here patch it to fp32 to see the rest.

## Code

- MaxText: worktree `~/repo/maxtext-q35-08b-vision`, branch `qwen35-08b-vision`, on track T's `006ed84f` (local only,
  not pushed; shipped to hosts as a tarball/patch).
- Experiment side: `experiments/qwen3.5-0.8b/per-domain-arms/vision/` (preprocessing, parity script, SFT entry).

## Log

- 2026-12-18 ~12:00 PST: decision above. No free us-east5 slice (both READY slices busy with stage 0), so V1 first on CPU.

## V5 plan: RL with images (Gemma 4 design ported; read of the Gemma worktrees 2026-12-18)

The Gemma image-RL diffs (`~/repo/maxtext-rl-images`, `~/repo/tunix-rl-images`, uncommitted) sit on the same MaxText
base as `qwen35-08b-vision` (`983326bc`), and track T's bundle tunix equals `tunix-rl-images`' base `02fd222` file for
file, so both patches apply (small conflicts in `models.py`, `encoders.py`, `nnx_decoders.py`). What changes for Qwen:

1. **Learner positions:** done. `multimodal/qwen3_5_mrope.py` rebuilds `[B, S, 3]` M-RoPE positions on the device from
   (tokens, valid, grid), robust to Tunix's re-padding; CPU test = HF `get_rope_index` with left, right and inner
   padding. Still to wire: `tunix_adapter` passes these instead of 1-D positions when `use_mrope`.
2. **Images through Tunix as a pytree** `{"pixels": u8 [N, P, 3, 16, 16], "grid": [N, 3]}` per sequence: 8 sites in
   `rl_cluster.py`, `grpo_learner.py`, `dapo_learner.py`, `rl_learner.py` treat `images` as one batch-first ndarray;
   route them through `jax.tree.map` helpers (~60 lines + tests). Keep pixels in numpy until sharded
   (`grpo_learner.py:365` puts a whole step's pixels on one device: ~18 GB for PS-Vision).
3. **Adapter:** `tunix_adapter.image_kwargs` takes the dict (no /255: the packed tower normalizes uint8 itself).
4. **Sampler:** a Qwen branch of `MaxTextForConditionalGeneration`: real `get_mrope_input_positions` (grids from
   `mm_feature.data["image_grid_thw"]`, the rule above, delta = max + 1 - L), list-valued `embed_multimodal` (variable
   token counts), `<|image_pad|>` placeholder; `mm_processing` carries `image_grid_thw` beside `image_embeds`;
   `maxtext_vllm_rollout.generate` sends per-prompt lists of soft tokens + grids from a vision copy taken at each sync.
5. **Prompts:** `process_data` expands each `<|image_pad|>` to its (h/2)(w/2) copies in the prompt string itself, so
   T's length filter, the sampler's tokenization and the learner's prompt ids agree with no per-image accounting.
6. **Recipe / entry:** `use_multimodal`, `use_mrope`, `freeze_vision_encoder_params: false`, the multimodal vLLM class,
   `enable_mm_embeds`, `limit_mm_per_prompt` >= slots; T's `rl_entry_q35.check` extended.

**V5 progress (2026-12-18 ~13:30 PST).** MaxText branch `qwen35-08b-vision-rl` (worktree `~/repo/maxtext-q35-08b-vrl`):
the Gemma image-RL diff applied unchanged (its 33 CPU tests pass on this base), then `qwen3_5_mrope` (learner positions
on the device; vLLM positions + decode delta on the host, both = HF), `tunix_adapter` taking `{pixels, grid}`, and
`MaxTextQwen35ForConditionalGeneration` (unregistered). Tunix branch `qwen35-vision-rl` (worktree `~/repo/tunix-q35-vrl`,
on `02fd222` = T's bundle tunix): Gemma diff + image trees at every row site (29 image tests pass). Left: register
the class; `mm_processing` carrying `image_grid_thw`; `maxtext_vllm_rollout.generate` with per-prompt soft-token lists
from the packed tower; suppress `<|image_pad|>` and `<|fim_pad|>` in the sampler head and mirror it in the learner
(Codex c20261218-131858: tpu-inference stores bad_words / logit_bias without applying them); `process_data` with
pre-expanded image pads; recipe/entry keys; then the 2-step smoke.

Riskiest unknowns: vLLM `0ba2aa35`'s processor path for precomputed embeddings with a per-item grid (the Gemma tests
that need vLLM never ran); the encoder-cache budget at ~22 images x ~1,000 tokens per prompt (PS-Vision); host and HBM
size of padded pixels (~70 MB per PS-Vision sequence); M-RoPE in the trainer's RL loss (T's RL uses 1-D positions);
the GDN cache placement patch with the embeddings path. Estimate unchanged: ~1.5-2.5 days to a 2-step RL smoke.

## Non-thinking SFT variants (user 2026-12-18 "we need to try both"; TRAINING-PLAN.md decision 3)

`vision/sft_data_q35v.py --variant final|trace` selects `sft_target_nothink` or `sft_target_nothink_trace` (track D schema
v2), exactly as track T's `train/sft_data_q35.py`: thinking + trace is refused, and only a trace recipe records
`sft_variant` / `target_column` (so a final recipe's bytes and run identity are unchanged). The image SFT launcher (not
built yet) passes the job's `sft_variant` (T's `driver.job_spec`: kind sft, non-thinking only, run name must contain
`-final` / `-trace`, so checkpoint paths differ). CPU test: `test_sft_data_variant_selects_target_column`. The running
gate job's smokes use synthetic rows where both targets are equal; `v_host.sh` and the bundle are unchanged by this.

