# RL with images for Gemma 4 26B-A4B base (design and build, 2026-12-05, code only)

Stage 3a of `DESIGN.md` (user 2026-12-05: "Now, in parallel"). This note covers how an image gets from the data to the
sampler, the vLLM model and the learner, the memory plan, and what the TPU gate has to prove. The code is written and
tested on CPU (results under "Code changes"). Nothing here has run on a TPU. The gate (stage 3b) needs stage 0's
converted base and your ready mark. The three choices under "Decisions for you" are decided (2026-12-06): the whole
vision tower, encoder and projector, trains in RL, and partial credit counts as wrong.

## Recommendation

1. **The vision tower runs in the trainer, never in vLLM.** For the sampler, the trainer process runs the encoder and
   the projector once per distinct image per rollout call, with a copy of the vision weights taken at the last weight
   sync, and sends the image as 280 projected soft tokens. The learner gets the pixels and runs the live encoder and
   projector inside its loss, so the whole vision tower trains (user 2026-12-06: "train it in both. this is because
   this task has vision input"). vLLM never sees pixels and holds no vision weights. (With a frozen encoder the
   learner would get the encoder's features instead and run only the projector; the code still supports that.)
2. **An image interface on MaxText's own vLLM model, not vLLM-TPU's Gemma 4 model.** A subclass of
   `MaxTextForCausalLM`, registered under its own architecture name, takes image embeddings through vLLM's standard
   multimodal request path. Text runs keep using `MaxTextForCausalLM` unchanged.

Why these two:

- **One vision implementation.** Pixels become soft tokens through MaxText's `VisionEncoder` on both sides (the
  sampler's tokens are computed by the same module the loss calls). A pixel path in the sampler would need a second
  resize and encoder inside vLLM that must match MaxText's to rounding; vLLM's Gemma 4 processor sizes images by aspect
  ratio, while MaxText always resizes to 672×960.
- **The same attention over image tokens on both sides.** With `attention=flash` the learner attends to image tokens
  causally. MaxText's vLLM model is the same decoder, so the sampler does too. vLLM-TPU's Gemma 4 model has its own
  image-prefix handling for the full-attention layers (`_clear_mm_prefix_for_full_attn_layers` in vLLM's version); a
  difference there would put the sampler's and the learner's log-probabilities apart on every token after the image.
  This also makes `attention: flash` a requirement: MaxText's dot-product path lets an image's tokens attend to each
  other in both directions, which the sampler never does. A CPU test pins that difference down, and `rl/entry.py`
  refuses any other attention setting.
- **No new weight-sync work.** The direct MaxText-to-MaxText sync copies only parameters the sampler has, so the
  trainer's vision tower is skipped. vLLM-TPU's model would need the converter extended to the vision tower and the
  projector, plus a Hugging Face-shaped checkpoint at engine start. The October 26B runs (233 GRPO steps, 200 DAPO
  steps) all used `MaxTextForCausalLM` with direct sync.
- **Cheap.** The encoder in the loss adds about 3% to an update's compute (a 550M-parameter encoder on 256 images
  against the language model on 256 sequences of up to 19K tokens), and a micro-batch holds one image per chip.

What it costs: the sampler's soft tokens depend on the vision tower, which trains. They are recomputed at every
rollout call from a copy of the vision weights taken at the last weight sync, so the sampler always sees the tokens
its own policy weights would produce. They are never cached across steps. The learner runs the encoder once per
sequence, so each image is encoded 8 times per update (once per generation); at this cost that is not worth removing.

## Facts this rests on (checked in code or with the tokenizer)

- Tokenizer of `google/gemma-4-26B-A4B` (`model-assets/tokenizer.json`, sha256 `12bac982…`): `<|image|>` is one token,
  id 258880; `<|image>` is 255999; `<image|>` is 258882. The shared format renders `User: <|image|>{question}`.
- MaxText expands one 258880 into 255999, 280 × 258880, 258882 (`processor_gemma4.add_extra_tokens_for_images_gemma4`):
  1 token becomes 282. Images are resized to 672×960 by PIL bicubic, ignoring aspect ratio, and divided by 255.
- The encoder output for one image is 280 × 1,152 (fp32). The projector is an RMS norm without parameters and one
  1,152 × 2,816 matrix. `freeze_vision_encoder_params` (default true) is a stop-gradient on the encoder output; the
  RL recipe sets it to false.
- The base's Hugging Face config says `use_bidirectional_attention: "vision"`. Flash attention in the learner and the
  sampler's paged attention are both causal over image tokens, as SFT is; `DESIGN.md` stage 0 measures what that costs.
- tpu-inference 0.0.0.post2 already runs multimodal JAX models: the runner calls `embed_multimodal`, then
  `embed_input_ids(input_ids, mm_embeds, is_multimodal=…)`, and passes `inputs_embeds` to the model in place of
  `input_ids`. It maps each request's placeholder positions through prefill chunks and data-parallel ranks.
- vLLM 0ba2aa35 accepts precomputed image embeddings per request (`enable_mm_embeds`) and checks their width against
  the model's hidden size (2,816). A multimodal model class needs a registered processor; out-of-tree classes register
  one with `MULTIMODAL_REGISTRY.register_processor`.
- Tunix's vLLM sampler tokenizes the prompt string and returns the same ids, left-padded, as the learner's prompt ids.
  Tunix's direct weight sync intersects the source and target trees.

## How an image flows

1. **Data row.** The RL pool parquet has `question`, `image` (the original Vero image bytes, as in the SFT parquet),
   `ground_truth`, `reward_type`, `tolerance`. `rl/process_data.py` renders the prompt with
   `shared_format.render([{"type": "image"}, {"type": "text", "text": question}])` and returns the image as a
   672×960×3 uint8 array, resized by MaxText's own `preprocess_mm_data_gemma4` (the SFT pipeline's function, unchanged).
2. **Prompt length.** `train_rl` counts a prompt as its token ids plus 281 per image when it filters on
   `max_prefill_predict_length`. The caps are SFT's (chart 1,280, spatial 3,072), and `rl/process_data.py` raises on
   a longer prompt, so RL cannot quietly train on fewer prompts than SFT.
3. **Learner to rollout.** Tunix passes `training_input["images"]` with the prompts to `RLCluster.generate(…, images=…)`,
   which hands them to the rollout engine. Reward and metric functions do not receive the pixel arrays.
4. **Rollout, trainer process** (`MaxTextVllmRollout.generate`): distinct images are found by hashing the pixel arrays;
   each distinct image goes once through the encoder and projector copy from the last sync (soft tokens,
   280 × 2,816; the sampler casts them to its bf16, the cast the learner applies after its own merge).
5. **Prompt ids.** `MaxTextVllmSampler.tokenize` expands each 258880 with MaxText's own function, so the ids sent to
   vLLM and the ids returned to the learner are the same list. This is the CPU test "the sampler's prompt ids equal
   MaxText's expanded ids token for token".
6. **vLLM request.** Each prompt is `{"prompt_token_ids": ids, "multi_modal_data": {"image": soft_tokens}}`. The
   registered processor marks the already-expanded run of 280 placeholders as the image's positions and changes no ids.
   The sampler checks that vLLM's `prompt_token_ids` for each request equal the ids it sent, and fails otherwise.
   After each call the rollout empties the engine's cache of image embeddings: tpu-inference's data-parallel scheduler
   never frees them, which would leave about 0.6 GB on the chips per 384-sequence round.
7. **vLLM model** (`MaxTextForConditionalGeneration`): `embed_multimodal` returns the soft tokens as they are.
   `embed_input_ids` looks up the text embeddings with MaxText's token embedder and puts the soft tokens at the image
   positions. The decoder takes these as `decoder_input_embeddings`; everything after the lookup is the text path.
8. **Back to the learner.** The rollout returns each sequence's pixels in `RolloutOutput.images`, as uint8
   [n, 1, 672, 960, 3] (`VisionFeatures.learner_images`; 1.9 MB per sequence). Tunix puts them in
   `TrainExample.images`; the DAPO learner keeps them aligned when it selects groups across rounds. `rl/entry.py`
   refuses a rollout that returns anything else.
9. **Loss and old log-probabilities.** `compute_per_token_logps(images=…)` calls the MaxText adapter with `images`. A
   rank-5 array is pixels: the adapter scales uint8 to [0, 1], as the SFT pipeline does, and MaxText runs the live
   encoder and projector and merges at the 258880 positions, exactly SFT's path. The sampler-mismatch pass
   (`get_actor_per_token_logps`) gets the same pixels and runs the anchor weights, which are the weights the
   sampler's soft tokens were made with. (A rank-4 array would be encoder features, for a frozen encoder: only the
   projector runs then.)

## Code changes

Fork changes are in separate git worktrees on new local branches, uncommitted and unpushed:
`~/repo/maxtext-rl-images` (branch `vero-rl-images`, on 543a9ca8 plus the uncommitted chunked-log-probability edits of
`~/repo/maxtext-olmicro` that the RL bundle already ships) and `~/repo/tunix-rl-images` (branch `vero-rl-images`, on
02fd222). `rl/patches/` holds them as patch files: `maxtext-rl-images.patch` (12 files), `tunix-rl-images.patch`
(16 files), and the MaxText baseline they sit on.

| Piece (`DESIGN.md` list) | Where | Change |
|---|---|---|
| 1. RL rows with an image, learner prompt ids | MaxText `train_rl.py`, `multimodal/rl_images.py` (new); `rl/process_data.py` | Image column kept through the pipeline; prompt-length filter counts 281 extra tokens per image; expansion helper |
| 2. Tunix carries images | `rl/common.py`, `algo_core.py`, `rl_cluster.py`, `rl_learner.py`, `utils.py`, `grpo_learner.py`, `dapo_learner.py`, `rollout/base_rollout.py`; guards in `ppo_learner.py`, `agentic_rl_learner.py` | `TrainExample.images`, `RolloutOutput.images`, `generate(images=)`, `get_actor_per_token_logps(images=)`, both losses pass `images`; the micro-batch re-batcher keeps per-sample arrays whole (it flattened them); packing, PPO and the agentic learner refuse image inputs |
| 3. Adapter forwards images | MaxText `tunix_adapter.py`, `models.py`, `encoders.py` | `images=` on the adapter: uint8 pixels (scaled to [0, 1]) through the whole vision tower, or encoder features through the projector only (`encoder_image_features` on the NNX Transformer, for a frozen encoder); `VisionEncoder.encode` / `.project` |
| 4. Sampler sends the image | Tunix `vllm_sampler.py`; MaxText `maxtext_vllm_rollout.py` | `multi_modal_data` per prompt and the returned-ids check; expanded `tokenize`; encode and project at `generate`; vision copy refreshed at each sync |
| 5. vLLM model takes images | MaxText `maxtext_vllm_adapter/` (`adapter.py`, `mm_processing.py` new, `__init__.py`), `nnx_decoders.py`, `models.py` | `MaxTextForConditionalGeneration` and its vLLM processor; `decoder_input_embeddings` in the decoder |
| 6. Rewards and memory | `rl/reward.py`, `rl/vero_grading.py`, `rl/entry.py`, `rl/layouts.py`, `rl/recipe.yml` | 0.8 × correct (Vero's `acc_reward`, vendored at 025ca3c) + 0.2 × format valid; the 26B memory guards |

Not changed, as agreed: the SFT loss wrapper in `train_sft.py` and the prompt template in `processor_gemma4.py`. RL
needs neither. It renders prompts with `shared_format.py` and only calls `processor_gemma4`'s resize, constants and
token expansion.

The reward follows the shared format: the answer is the `\boxed{}` inside `<answer>` when the format is valid,
otherwise the last `\boxed{}` after the last `</think>`; that answer goes to Vero's grader for the row's reward type
(numeric, string match, multiple choice, number list, web action) with the row's tolerance. An answer counts as
correct only at Vero's full score of 1.0 (decision 3 below).

Launcher files, all under `rl/`: `recipe.yml`, `layouts.py`, `entry.py`, `process_data.py`, `reward.py`,
`vero_grading.py`, `build_pool.py` (the RL pool from the SFT parquet: same rows, same image bytes, plus the ground
truth), `build_bundle.sh` (the stage bundle from the two worktrees), `remote_rl.sh`, `rl_host.sh`, `driver.py`
(the E4B RL-Zero driver with this layout and region), `launch.template.json`, `hf-config-24548b62.json`.

CPU tests (JAX 0.11.0, Flax 0.12.8, the runtime's pins):

| Where | Result | What it covers |
|---|---|---|
| Tunix `tests/rl/rl_images_test.py` | 25 pass | images reach the GRPO and PPO losses and the projector's gradient; DAPO selection, repeat and re-batching keep each row's image; `generate` slices and returns images; the returned-ids check; packing, PPO and the agentic learner refuse images |
| Tunix existing GRPO, DAPO, PPO, loss tests | 141 pass, as on the untouched checkout | text runs unchanged |
| MaxText `tests/post_training/unit/rl_images_test.py` | 34 pass, 1 skipped | expansion equals the SFT function; the RL config rules (flash attention, no prefix cache, no built-in eval, no dropout); with a trained encoder, the gradient reaches the encoder and the projector through the adapter, the learner gets each sequence's pixels, uint8 pixels give the float pixels' output bit for bit, and encoder remat changes no value or gradient; RL pixels equal SFT pixels; features give the pixel path's output; gradient reaches the projector and not the encoder; the sampler-side merge and embedding stage equal the learner's; the vision copy holds the synced weights |
| MaxText existing adapter and multimodal-utility tests | 31 pass | |
| `rl/test_rl_images.py` | 28 pass, 1 skipped | **the sampler's prompt ids equal MaxText's expanded ids token for token** with the real 26B tokenizer; the recipe as MaxText resolves it passes `entry.check`, including the validated 26B settings (205, less the eight hardware-mapping ones); the transformers 5.15.1 config fix; the KV page rule; `process_data` and its prompt cap; the reward cases through the worker pool |

The two skipped tests need vLLM installed (the processor on real vLLM classes, and the sampler class itself). This
machine has no vLLM and too little disk for it, so they run on a TPU host's runtime with `JAX_PLATFORMS=cpu`.

## Memory plan, one v5p-32 (16 chips, 95.7 GiB each)

Measured anchors, from the 26B DAPO verification on a v5p-32 (2026-10-09, text, 16 × 9,216 tokens per micro-batch):
rollout 43.2 GiB per chip in use; actor loaded for training 27.7 GiB; one training micro-batch needs 56 GB of scratch;
with vLLM resident only 50 GB were free and the first update failed, so vLLM was moved to host memory during updates.

| Phase | Per chip | Basis |
|---|---|---|
| Rollout: vLLM weights (bf16) | ~3.2 GiB | 25.2B parameters × 2 bytes / 16; no vision weights in the sampler |
| Rollout: KV cache for 96 full-length sequences | ~31 to 34 GiB | 1.72M (chart) or 1.89M (spatial) tokens × ~0.29 MB (computed from the KV shapes; not measured) |
| Rollout: vision copy and encode scratch | ~0.2 + ≤3 GiB | 2.2 GB fp32 over 16 chips; 4 images per encoder call |
| Update: fp32 actor, Adam moments, gradient accumulator | 27.7 GiB | measured (text) |
| Update: vision tower weights, moments, accumulator | ~0.55 GiB | 550M parameters × 16 bytes / 16 |
| Update: scratch for 8 sequences × 17,664 tokens (chart) | ≤ ~54 GB | 141K tokens against the measured 56 GB at 147K tokens |
| Update: scratch for 8 × 19,456 tokens (spatial) | ~59 GB | 156K tokens, 6% over the measured case, scaled linearly |
| Update: the encoder's activations for its backward | ~1.5 to 2.5 GiB (estimate) | half an image per chip (8 per micro-batch over 16 chips): 2,520 patches × 27 layers at width 1,152 in fp32. Remat policy `minimal` (the validated setting) saves the projections and recomputes the attention weights; `full` would need ~0.2 GiB. Without remat the attention weights alone would be ~5 GiB |
| Update: pixels in the micro-batch | 0.02 GiB | 8 × 1.9 MB uint8 |

- **Layout:** the October layout, trainer FSDP 8 × TP 2, rollout TP 2 × EP 8 with dp-attention. One prompt per training
  micro-batch (8 sequences, one per FSDP group), so 32 accumulation steps per update. One prompt is the smallest
  micro-batch Tunix has.
- **The update needs vLLM off the chips.** 27.7 + 0.55 + 54 to 59 + 1.5 to 2.5 for the trained encoder is about 84
  to 90 GiB, leaving 6 to 12 GiB (spatial is the tight one; stage 0 measures SFT at the same 19,456 length first, and
  SFT with the encoder trained is the same update). With vLLM resident it cannot fit. `rl/entry.py` therefore installs the October guards unchanged (vLLM weights to host
  memory and the KV cache freed before the update, restored at the sync; split accumulate and optimizer programs;
  bounded init; the strict weight transfer; rollout ownership), with `rl_offload_to_cpu: true`, and requires every model, attention,
  kernel, precision and sharding setting to equal the validated 26B run's.
- **Chunked log-probabilities** (1,024 tokens) are on, as in E4B RL-Zero. The October run built full-vocabulary logits
  (about 4.8 GiB per chip in bf16 for that micro-batch), so the scratch above is probably an overestimate.
- **Training the encoder costs memory in the update, not in the rollout.** The rollout's vision pass is the same as
  before (a copy of the vision tower, no gradient). The Gemma 4 encoder ignored `remat_policy_for_vit` (Codex
  c20261206-180437); the RL worktree now rematerializes each encoder block under it (`gemma4_vision.py`; a CPU test
  checks that values and gradients do not change). If spatial still does not fit, the next lever is
  `remat_policy_for_vit: full`; it is one of the validated settings `rl/entry.py` compares, so changing it needs the
  check's allowed list widened. **The SFT side needs the same remat change once its encoder trains**: stage 0's
  MaxText worktree does not have it, and without it each encoder block keeps its attention weights for the backward.
- **Pixels in the anchor pass:** Tunix places the train example's pixels (0.49 GB for 256 sequences) with a
  host-replicated `device_put`, which on this JAX checks equality across the four hosts by gathering the array: about
  2 GB per chip, transiently, during the sampler-mismatch pass, when vLLM is still resident (Codex). The gate's HBM
  record covers it; if it is too much, Tunix's placement can build the array from each host's slices instead.
- **Rollout concurrency:** one round is (32 + 16) × 8 = 384 sequences. On this mesh tpu-inference runs two attention
  ranks, each with its own scheduler, and `max_num_seqs` is per rank: 192 per rank. That keeps KV pages at 32 tokens
  (384 per rank would make them 64 and double the cache). The cache holds a quarter of a round at full length, the
  October rule: 53,760 pages for chart, 59,136 for spatial. The base will run many rollouts to the cap, so vLLM will
  preempt and recompute; the gate measures tokens per second. `rl/entry.py` checks the rank count and the page size
  on the live engine.
- **Host memory:** pixel arrays are 1.9 MB per sequence, 0.74 GB per 384-sequence round, on each host; the pixels in
  the train example are 0.49 GB per step.

## What the TPU gate checks (two rollout steps and one update, one v5p-32)

1. The engine starts with `MaxTextForConditionalGeneration`, `enable_mm_embeds` and one image per prompt, on the
   TP 2 × EP 8 dp-attention mesh, and the first weight sync covers every rollout parameter.
2. Every request's `prompt_token_ids` equal the ids sent (the sampler raises otherwise), and each prompt has 280
   placeholders between 255999 and 258882.
3. Rollouts with images complete on all four hosts, with the same completions' rewards on every host.
4. **The image reaches the sampler:** for a few prompts, the sampler's log-probabilities change when the image is
   replaced by a blank one (a one-off check in the gate script, not in training).
5. **Sampler and learner agree:** `sampler_trainer/logp_diff_mean`, `p99` and `frac_ratio_outside_clip` before any
   update are in the range of the October text run (mean 0.028, p99 0.20, 0.7% outside the clip). A large gap here is
   the signature of a merge, scaling or attention difference between the two sides.
6. One update completes with no out-of-memory, spatial included; the per-phase HBM figures above are recorded, the
   encoder's backward among them.
7. The vision encoder's and the projector's parameters both changed in the update (the whole vision tower trains).
8. The second rollout step runs after the sync with soft tokens from the updated vision tower (the copy was
   refreshed: `vision_refreshes` in the trace line).
9. A checkpoint is written, and its restore keeps the vision tower.
10. Seconds per rollout round and per update, and generated tokens per second.

## Decisions for you

1. **Projector during RL: train it (recommended) or freeze it.** Training it matches the SFT arm, where the projector
   trains. Freezing it means RL changes only the language model, and the soft tokens of an image never change. The
   build does not depend on the answer: freezing is one stop-gradient on the projector's output in the loss.
   **Decided: train it** (user 2026-12-06, asked in the stage 0 session "Should RL train the image projector, as SFT
   does, or freeze it?": "Yes, train it"; and in the RL build session, asked "Should the projector train during RL,
   as it does in SFT?": "Train it"). This is what the build does, so the code does not change.
2. **The vision encoder in RL: frozen or trained.** The first build required it frozen (features computed outside the
   loss). **Decided: train it, in both SFT and RL** (user 2026-12-06, after reading that Vero's RL config sets
   `freeze_vision_tower: false`: "train it in both. this is because this task has vision input"). The RL build now
   gives the learner each sequence's pixels and runs the encoder in the loss (`freeze_vision_encoder_params: false`
   in `rl/recipe.yml`, checked by `rl/entry.py`). The SFT side is `DESIGN.md` decision 2 and stage 0's recipe, which
   are not in this build.
3. **Partial credit: count it as wrong (recommended, built) or use Vero's score.** Vero's number-list and web-action
   graders give partial scores. The build counts only a full score as correct, which is the rule the teacher traces
   were selected by and keeps "correct" binary as in the math reward. Vero's own RL used the partial score. Changing
   it is one line in `rl/vero_grading.py`. **Decided: count it as wrong** (user 2026-12-06, asked "Should partial
   credit from Vero's graders count as wrong, as built?": "Count as wrong"). This is what the build does, so the code
   does not change; `rl/test_rl_images.py` already checks that a half-right number list or web action is not correct.

## Not verified

- Anything on a TPU: the engine start with a multimodal class, the runner's embedding path on the data-parallel
  attention mesh, compile time, speed, and every memory figure above.
- vLLM's processor code is written against the 0ba2aa35 source and Codex read it against that source, but its test
  has not run: this machine has no vLLM. On a host, gate check 2 is the guard.
- That tpu-inference precompiles `embed_input_ids` for the shapes this run produces, and that the embedding path adds
  no recompilation per step.
- The KV bytes per token, and how many base rollouts run to 16,384 tokens with an image in the prompt.
- That the October guard modules work with the image fields (they were written for text; the train example now has one
  more array), and on the current host runtime: October ran transformers 5.12.1, the shared bundle pins 5.15.1, which
  moved two Gemma 4 config fields the sampler is built from (`global_head_dim`, `num_global_key_value_heads`);
  `rl/entry.py` puts both back, tested on CPU against the staged config.
- The vision copy on a multi-host mesh: moving parameters from host memory back to the chips at a sync follows the
  October per-shard method, and none of it can run on CPU.
- A second compile of the sampler's backbone at the first image prefill: tpu-inference warms the embeddings path up
  with a different input sharding from the one its loader produces (Codex, from the source). It costs time, not
  correctness, with the runtime's default settings.
- `rl/remote_rl.sh`, `rl/rl_host.sh` and `rl/driver.py` have not run; they are the E4B RL-Zero scripts with this
  experiment's files. `rl/driver.py` refuses to claim for now (next section).
- The vision tower's sharding on the trainer mesh under FSDP 8 × TP 2 (stage 0 trains it on FSDP 16).
- Prefix caching with image prompts. It is off in the recipe, as in the text runs.
- The RL pool parquet does not exist yet; `rl/build_pool.py` makes it from the SFT parquet and the merged export.

## Before the gate can be launched

1. Stage 0's converted base: the launch file names its `CONVERTED.json`, and `rl/rl_host.sh` checks that it is the
   multimodal conversion of the pinned revision.
2. An RL pool for the gate, built on a TPU VM by `rl/build_pool.py` from the gate's SFT parquet.
3. A Jobman experiment for this run's claims, registered and ACTIVE in Jobman, its id set as `JOBMAN_EXPERIMENT` in
   `rl/driver.py` (an id with "vero" in it; the E4B supervisor's experiment is refused, and so is a
   `--jobman-experiment` on the command line). Since 2026-12-06 the shared claim helper files a claim under the
   experiment it is given (`claim_slot.py claim2 ... --experiment ID`, refused before any claim unless the experiment
   is ACTIVE), and the shared open-claim recovery asks Jobman whether the claim is still this run's, under that
   experiment, before it sends anything to the slice. **Registered 2026-12-13** (user: "register a Jobman experiment
   for Vero RL"): `gemma4-26b-a4b-vero-rl-20261213` (`rl/jobman_register.py`; board row v5p-32, us-east5,
   `rebecca_east5`, base revision 24548b62; board backup `control-board.yaml.bak-20261213012902-...`), set in
   `rl/driver.py`. Its lifecycle is PAUSED, so it owns nothing and the claim helper refuses to claim under it. At the
   stage 3b launch: `jobman board experiment set-lifecycle gemma4-26b-a4b-vero-rl-20261213 active`, and a harness entry.
4. A bundle from `rl/build_bundle.sh`, and on a host: the two tests that need vLLM.
5. Your ready mark for stage 3b.

## Codex review (three reads, then two of the fixes)

Found and fixed: the newer transformers drops `num_global_key_value_heads` as well as `global_head_dim`, so the sampler
would have been built with 2 full-attention KV heads on an 8-way mesh; the October rollout-ownership guard was missing,
so the first rollout would have failed in the strict weight sync; the prompt caps were the first draft's (1,024 and
2,048), which silently dropped SFT prompts; KV pages would have been 64 tokens, doubling the cache; cached image
embeddings were never freed; a chart launch could have read a spatial pool or any other checkpoint; the config check
let a changed number of sampling rounds, a warmup or MaxText's built-in reward through; packing, PPO and the agentic
learner dropped images silently (they now refuse them); the micro-batch re-batcher changed one-element text columns;
a failed grader took the format reward away too, and a grading worker that died could stop the run; an environment
override could have halved the number of updates unnoticed; the config dumps could have held a Hugging Face token.

Not fixed, recorded: checkpoint retention of two, the E4B recipe's setting, which is thin for a long run; the second
backbone compile. The claim registration (item 3 above) was fixed in the shared code on 2026-12-06; what is left of it
is creating the Jobman experiment.
