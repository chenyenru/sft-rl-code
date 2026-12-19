# Gemma 4 26B-A4B base on Vero chart and spatial: SFT, then RL from the base (design, 2026-12-05, proposed)

User 2026-12-05: "let's plan for the visual reasoning chart and spatial. what base model should we use? what test
benchmarks according to the vero paper"; on Qwen3-VL-8B-Instruct and E4B-it: "none of these work because we need a base
model that hasn't gone through post-training"; choosing among the pretrained-only candidates: "Gemma 4 26B-A4B base";
on the spatial length cap (the first draft proposed 8,192): "change the design. i want 16,384 tokens". Asked in the
same session, the user then chose one model per domain with chart first, 672×960 images first, the shared prompt
format, and for the RL image build "Now, in parallel".
Nothing is built or launched. The RL image build may start as code only; every stage that uses TPUs needs your ready
mark.

## What it is

The first visual domain of the SFT-versus-RL study. One pretrained-only model is trained on Vero-600k's "Chart and OCR"
and "Spatial reasoning and action" categories, by SFT on teacher traces and later by RL from the base, and tested on
the Vero paper's benchmarks for those two categories.

- **Model:** `google/gemma-4-26B-A4B` @ `24548b62` (pretrained base, text + image, about 550M vision encoder). The
  text-only MaxText conversion used by the October runs is at
  `gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items`.
- **Data:** the Qwen3.8-27B teacher traces on Vero-600k (`zlab-princeton/Vero-600k` @ `a7ee5f0e`), one correct trace
  per prompt: 62,748 chart rows and 63,392 spatial rows. Merged copy on the controller:
  `~/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged`.
- **Format:** the shared prompt and output format (`data/prompts/SHARED_FORMAT.md`), image before the question.
- **Arms:** base (no training), SFT only (r=1), RL from the base (r=0). Mixes of the two come after both ends exist.
- **Comparable with:** each other, on the same prompts, format and test protocol. Not comparable with the Vero paper's
  rows: all four of its bases are post-trained (Qwen3-VL-8B-Instruct and -Thinking, Qwen2.5-VL-7B-Instruct,
  MiMo-VL-7B-SFT), and its RL saw 2,000 steps × 256 prompts × 8 rollouts.

## Test benchmarks (Vero paper, arXiv 2604.04917, the two categories)

| Category | Benchmark | Size (from memory) | Train split in Vero-600k | Paper: Qwen3-VL-8B-Instruct | Paper: Vero-Qwen3I-8B |
|---|---|---|---|---|---|
| Chart & OCR | ChartQA | 2,500 | yes | 89.6 | 91.6 |
| Chart & OCR | ChartQA-Pro | ~1,950 | no | 44.3 | 60.2 |
| Chart & OCR | InfoVQA (val) | ~2,800 | yes | 83.1 | 87.8 |
| Chart & OCR | CharXiv reasoning | ~1,000 | no | 46.4 | 53.7 |
| Chart & OCR | ChartMuseum | ~1,000 | no | 40.0 | 49.6 |
| Chart & OCR | EvoChart | ~1,250 | yes | 64.0 | 75.7 |
| Spatial & Action | BLINK | ~1,900 | no | 69.1 | 68.7 |
| Spatial & Action | ERQA | ~400 | no | 45.8 | 43.2 |
| Spatial & Action | GameQA-Lite | 2,633 | yes (GameQA) | 34.0 | 52.3 |
| Spatial & Action | EmbSpatial | ~3,640 | no | 78.5 | 79.2 |
| Spatial & Action | CV-Bench | ~2,640 | no | 85.5 | 87.9 |

- **Paper protocol:** lmms-eval with each benchmark's official scoring, one sampled decode per example, 16,384 new
  tokens, the Vero system prompt, judged tasks scored by Qwen3-32B with thinking off.
- **Our protocol (proposed):** the shared system prompt, `<think>\n` prefill, stop on `<eos>`, temperature 0.6, top-p
  0.95, 16,384 new tokens, one sample: the math protocol's decoding. Scoring is each benchmark's official rule applied
  to the `\boxed{}` answer, as the Vero `*_reasoning` tasks do.
- **One protocol for the base and every checkpoint** (user 2026-12-07, relayed by the coordinating session: "make
  sure the system prompt and evaluatoin setting are consistent to how we evaluate the checkpoints"). Visual:
  `eval/visual_protocol.json`, read by the base eval and the chart-sft auto-eval, both of which record its sha. Its
  ChartQA and dev entries come from chart-sft's checkpoint eval. Math (no math eval was defined for these
  checkpoints): the E4B protocol `experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json` at sha e7af1eda6396, with
  the shared prompt (`data/prompts/shared_format.py`). On AIME 2026, MATH-500 and GSM8K-Platinum it matches
  062355133fcc, the protocol of the E4B rows, and OMEGA-500 is an extra column. The base gets no prompt of its own and
  no native chat template; its format-valid and truncation rates are reported instead.
- **Task definitions:** only ChartQA's is on this machine
  (`~/jobman-controller/experiments/qwen38-27b-vero-chartqa-20261023/code/vero`). The other ten come from the Vero eval
  code, cloned on a TPU VM at a pinned commit.
- **Contamination:** four benchmarks have their train split in Vero-600k. Stage 1 matches training rows against every
  test set by image hash and normalized question, and reports clean scores beside the full ones, as the math table does.
- **Dev set:** 1,000 prompts per domain held out of training (stratified by source), scored with the Vero reward.
  Learning rates and checkpoints are chosen on it, never on the test benchmarks.

## Training data

Teacher completion tokens (Qwen tokenizer; the data build recounts with Gemma's and applies the caps to those counts):

| Split | Rows | Median | ≤ 4,096 | ≤ 8,192 | ≤ 16,384 |
|---|---|---|---|---|---|
| chart | 62,748 | 567 | 62,748 | 62,748 | 62,748 |
| spatial | 63,392 | 3,304 | 34,333 | 45,366 | 56,816 |

**The spatial response cap is 16,384 tokens** (user 2026-12-05). It keeps 56,816 rows and 250.9M of 394.7M spatial
tokens. The 6,576 rows it drops are all Visual Jigsaw 2D, which keeps 4,320 of 10,896. Every other source is kept whole:
GameQA 16,662, Spatial-SSRL 13,223, Visual Jigsaw 3D 6,829, AITW 6,613, ST-VQA 5,284, Mind2Web 2,523, Robo2VLM 1,362.
The chart split is 47.8M tokens.

- **Rewrite into the shared format.** Every `prompt_text` ends with Vero's suffix "Please reason step by step, and put
  your final answer within \boxed{}."; it is removed, since the shared format has no per-domain suffix. Each target
  becomes `{reasoning}</think>\n<answer>\n{text after </think>}\n</answer><eos>`. In the first shard of each split
  (10,000 rows), 9,986 chart and 9,993 spatial targets have exactly one `\boxed{}` after `</think>`; the rest have
  several, fail the format check and are dropped (about 0.1%).
- **Lengths,** from prompt lengths measured on every row with the 26B tokenizer. The system prompt, the frame and the
  image alone are 909 tokens.
  - Chart: 1,280 prompt + 4,096 response = 5,376. The longest chart prompt is 1,116 tokens; the first draft's 1,024
    would have dropped 374 arXivQA rows.
  - Spatial: 3,072 prompt + 16,384 response = 19,456 (user 2026-12-06: "raise the prompt budget to 3,072"; the draft's
    2,048 dropped 1,126 GameQA rows). 339 GameQA rows still have longer prompts, up to 3,170 tokens, and are dropped,
    which leaves about 56,480 spatial rows.
  - The 26B's October SFT ran at 16,384 tokens, but with bf16 weights on a v6e-32. fp32 weights at 19,456 with images
    is new, so stage 0 checks memory there (estimate on a v5p-32: about 82 of 95 GB per chip).
- **Padding.** Without packing, about two thirds of the spatial run's padded tokens are padding (the median spatial
  trace is 3,304 tokens). Length-bucketed batches would cut that; they are not in this design.
- **Images.** One image per row, referenced by Vero file and row with sha256. A us-east5 TPU VM downloads the Vero
  shards from Hugging Face (read-only, pinned), checks the hashes, and writes a training parquet with image bytes to
  the us-east5 bucket. Chart images are large (median 1.18 megapixels as the teacher saw them, 0.33 for spatial); see
  the image-size row below.
- **Reward types** (for the dev set and RL): numeric, string match, multiple choice, number list, web action; the
  graders are Vero's, vendored in the trace run (`code/vero_reward/`).
- **Pool for both arms.** RL uses the same prompts as SFT (the teacher-solved ones inside the cap), as the OLMicro pool
  does, so the two ends see the same problems. This pool leans easy: only 63% of each category's prompts have a kept
  correct trace.

## Image path: what exists, what has to be built

From reading the MaxText fork at `543a9ca8` (`~/repo/maxtext-olmicro`) and the Tunix fork (a subagent's read; I
re-checked the rows marked ✓ against the code). No run here has ever set `use_multimodal=true`.

| Piece | Today | Needed |
|---|---|---|
| Base conversion with the vision tower | Supported for `gemma4-26b` with `use_multimodal=true`, eager load only | Reconvert on a us-east5 TPU host; host RAM unmeasured |
| Logit check against Hugging Face on an image | The checker takes golden pixel values; its recipe uses dot-product attention, fp32, KL < 0.03 | Run it. Then measure the gap with `attention=flash`, where image tokens attend causally instead of bidirectionally |
| SFT data pipeline ✓ | The HF pipeline handles image SFT: prompt, response and image columns, at least one image per row, prompt and image tokens out of the loss | A data builder; `max_num_images_per_example=1` (the default pads every row with blank images) |
| Packing ✓ | Refused with images | Rows are padded to the max length, which sets the cost below |
| Micro-batch ✓ | Below one row per chip, MaxText feeds some hosts placeholder batches, and those carry no images | Use at least one row per chip (16 rows per micro-step on a v5p-32). If that does not fit at 19,456 tokens, the fallback needs a fork fix |
| SFT trainer ✓ | The native trainer passes images. The Tunix-based one that `run_sft.py` drives drops them in its loss wrapper | Forward images through that wrapper (small), keeping `run_sft.py`'s fp32 weights, checkpoints and resume |
| Prompt template ✓ | Hard-coded Gemma turn template ending in `<turn|>` | Make it follow the shared format (small) |
| Image size | Every image is resized to 672×960, ignoring aspect ratio: 280 tokens. The constants are in the processor | Keep for stage 0. 560 tokens (960×1,344) or 1,120 (1,344×1,920) need processor edits |
| Vision encoder ✓ | Frozen by default; the projector trains | Keep |
| Image attention | Hugging Face, and so pretraining, lets the tokens of one image attend to each other in both directions. MaxText's flash attention makes them causal, and so does the Gemma 4 model in the RL runtime's vLLM-TPU. Dot-product attention keeps both directions but does not fit at 19,456 tokens | Training and serving agree with each other. Stage 0 measures the gap to Hugging Face (flash against dot-product logits) |
| Export and serving ✓ | `to_huggingface` converts the vision tower and projector. Our `eval/convert.py` is E4B text-only and would copy the base projector. MaxText's vLLM model is text-only | A 26B image convert step, then serve the exported checkpoint with vLLM-TPU's own Gemma 4 model. Eval images are pre-resized to 960×672 so serving sees the pixels training saw |
| RL with images ✓ | Absent. The RL data, the vLLM sampler, the MaxText vLLM model, the Tunix learner and the adapter are all text-only | A large build, started now in parallel with stage 0 (stage 3 below) |

Fork changes ship to hosts in the staged bundle, as the OLMicro launchers do. Nothing is pushed without your OK.

## Arms and recipes

- **SFT (r=1).** One model per domain, chart first. fp32 master weights, batch 32, constant learning rate with a 10%
  cosine cooldown, one epoch with dev reads every quarter epoch, more epochs only if dev is still rising. The learning
  rate comes from a short pilot (1e-5, the 26B's October setting, against 3e-5, the E4B setting; 150 updates each).
- **Chart SFT with a learning-rate sweep and auto-eval (stage 2a; user 2026-12-06 ~13:10Z in the coordinating
  session, journaled: "for sft i meant sft for chart reasoning. add that. and also do learning rate sweep and add
  autoeval.").** This replaces the two-value pilot above:
  - Data: the chart split, minus a 1,000-row dev set (stratified by source, chosen by sha256 of the row id) and minus
    rows whose image or normalized question matches the ChartQA test set; prompt budget 1,280 + response 4,096 = 5,376
    tokens (every chart row fits). Equal shards, a multiple of 16, so every data-loading host gets the same rows.
  - Runs: three learning rates, 5e-6, 1e-5 and 3e-5, constant, one epoch (about 1,925 updates of 32), one us-central1-b
    v6e-64 each, in parallel, from stage 0's multimodal base in `rebecca_central1`. Same recipe and v6e-64 layout as
    stage 0's SFT step. Checkpoints every quarter epoch and at the end. A cooldown of the best run is a later decision.
  - Auto-eval: every committed checkpoint is exported and served once (a ledger keeps each to one eval), on the dev set
    (Vero reward, correct and format-valid counts) and on ChartQA test (2,500, Vero's relaxed accuracy), with the
    stage 0 serving path, on a us-central1-b v6e-64 with one engine per worker. Pattern:
    `experiments/olmicro/tpu-parity/tools/mh_auto_eval.py`. The best learning rate is picked on the dev set.
  - Starts when stage 0 has the converted base and its SFT, export and serve steps have run on a slice. Uncapped.
- **Why per domain.** Without packing, a joint run pads chart rows to the spatial length: about 620 chip-hours per
  epoch, against about 380 for the two separate runs (90 chart + 290 spatial).
- **RL from the base (r=0).** The study's RL-Zero recipe (DAPO learner, drgrpo advantages, 32 prompts × 8, constant
  1e-6, no KL, dynamic sampling, reward 0.8 correct + 0.2 format valid, 16,384-token responses), with the Vero
  graders. Its image build is stage 3, below. For scale, the 26B's text RL took 6.9 minutes per step on a v5p-32 at
  4K tokens (1.8 chip-hours on its 16 chips).

## RL image build (stage 3, in parallel with stage 0)

User 2026-12-05: "Now, in parallel". It gets its own design note (`DESIGN-RL-IMAGES.md` in this folder) and its own
session. Before an RL step with images can run, these have to exist:

1. RL data rows that carry an image, and learner-side prompt ids that contain the expanded image tokens.
2. Tunix: images carried from the rollout through the training example, the old log-probabilities and the loss.
3. The MaxText adapter that Tunix calls forwards images to the model.
4. The vLLM sampler sends the image with each prompt, and its prompt ids match MaxText's expansion token for token.
5. A vLLM model that takes images: an image interface on MaxText's vLLM model, or vLLM-TPU's own Gemma 4 model with
   the weight sync extended to the projector.
6. Rewards from the Vero graders, and memory that fits the sampler and the fp32 learner together at 16,384-token
   responses. The first update is where E4B's and OLMicro's RL-Zero ran out of memory.

One choice for that note: with the vision encoder frozen, its output for an image never changes. The sampler and the
learner could share cached encoder features, leaving only the projector live on both sides. That may be a much
smaller build than a pixel path inside the sampler.

Order: the design note and the code come first and use no TPUs. The TPU gate (two rollout steps and one update with
images) needs stage 0's converted base and your ready mark.

## Hardware, regions, transfers

- **Training:** us-east5-a v5p-32 (16 chips on 4 hosts) or v5p-64 (32 chips on 8 hosts), the 26B's layouts. The 26B
  DAPO config excluded
  v6e-32 (31 GiB per chip) for fp32 weights. E4B big-SFT, its cooldown and E4B RL-Zero wait for the same v5p slices.
- **v6e-32 (user 2026-12-06):** 32 chips on 8 hosts, 31.25 GB per chip. fp32 weights and optimizer state take about
  14.5 GB per chip, leaving about 17 GB for activations at half a row per chip (fsdp16 × tp2, 16 rows per micro-step,
  the October 26B layout). Whether that fits at 19,456 tokens with images is what the v6e-32 gate measures. The RL
  runtime's support table lists 26B image serving as "not enough HBM" on v6e (configuration unknown).
- **v6e-64 (user 2026-12-06: "Yes, add v6e-64"):** 64 chips on 16 hosts, the same 31.25 GB chips. State drops to about
  7.3 GB per chip, leaving about 24 GB for activations at half a row per chip (fsdp32 × tp2, 32 rows per micro-step, so
  one micro-step per update). The us-central1 gate runs on it (user 2026-12-06: "v6e-64 instead"), from the 16 spot
  v6e-64 requested in us-central1-b for the visual experiments. The v6e-32 layout stays in the launcher as an option.
- **Evals:** v6e-8 or v5p-16, the 26B eval runner's layouts (v6e-32 ran out of memory at engine start in October).
- **Region:** each run stays inside one region and uses that region's bucket: us-east5 with `rebecca_east5`, us-central1
  with `rebecca_central1`. A run in a second region starts fresh there (its own base conversion and data build). The merged trace parquet (about 100 MB) is uploaded once
  from the controller to a TPU VM over SSH. Images and benchmarks are downloaded from Hugging Face on the VM. There is
  no cross-region transfer (the Europe-generated rows are already inside the merged file) and nothing is published.
- **Storage:** the October 26B SFT wrote 114.8 GiB per full-state checkpoint with bf16 weights. With fp32 weights the
  estimate is 220–340 GiB each. Stage 0 keeps two, about $0.4–0.5 a day until they are deleted, which needs your OK.
  Later runs keep two train states plus the epoch checkpoints, with the daily cost reported before the run.

## Stages, estimates, gates

Speed basis: the 26B's text SFT ran batch 32 × 8,192 tokens at about 8 s per update on a v5p-64 (32 chips), or 0.27
chip-hours per million padded tokens. (Corrected 2026-12-05: the first draft counted a v5p-64 as 64 chips and a v5p-32
as 32, so its estimates were twice too high.) Images, fp32 weights and the 19,456 length are not in that number, and the estimates assume cost grows in
proportion to padded length.

| Stage | What | Est. chip-h | Gate to the next stage |
|---|---|---|---|
| 0 | Image SFT gate, run once in each region (user 2026-12-06: "do both region"): on one us-east5-a v5p-32 and on one us-central1-b v6e-64 (user 2026-12-06: "v6e-64 instead"; first planned on a v6e-32). Each run reconverts the base with its vision tower in its own region, then: logit check on images, about 20 SFT updates at 19,456, one resume, export, serve, 64 ChartQA questions on the base and on the trained checkpoint. On the v6e-64 the logit check uses bf16 weights and training uses half a row per chip | No cap (user 2026-12-06). Estimate: about 65 on the v5p-32, about 250 on the v6e-64 | KL < 0.03 against Hugging Face; flash gap measured; loss falls; 19,456 fits, with the micro-batch recorded; served logits match MaxText's on an image; seconds per update and tokens per second recorded |
| 1 | Eval harness for the 11 benchmarks, contamination check, base eval on both categories | 80–200 | Harness reproduces a known number (decision 3); base rows recorded |
| 2a | Chart SFT: learning-rate sweep (5e-6, 1e-5, 3e-5), one epoch each on a v6e-64, auto-eval of every checkpoint on dev and ChartQA (user 2026-12-06) | not measured; stage 0 gives seconds per update | Dev reward rising; format-valid rate reported |
| 2b | Spatial SFT at the 16,384 cap: one epoch (about 1,730 updates), dev reads, headline eval | 350–420 | — |
| 3a | RL image build: design note, code, CPU tests, in parallel with stage 0 | 0 | Reviewed; the sampler's and the learner's prompt ids match on CPU |
| 3b | RL image gate on one v5p-32: two rollout steps and one update with images (needs stage 0's converted base) | 60–100 | Rollouts complete; one update; no out-of-memory; sampler and learner log-probabilities agree |
| 3c | RL pilot and run | not estimated until 3b measures a step | — |

Stages 0–2 come to about 650–900 chip-hours, and stage 3b adds 60–100. Every stage after stage 0 needs its own
approval.

## Decisions for you (recommendation first)

1. Stage 0 is approved (see Decided below). The later stages are approved after its measurements.
2. **Vision encoder frozen, projector trained**, or train the encoder too.
3. **Eval:** start with the benchmarks scored without a judge and add CharXiv and ChartMuseum with a judge model later,
   or build the judge now. Also reproduce the paper's Qwen3-VL-8B-Instruct ChartQA 89.6 on our harness first (an eval
   of a reference model, not training), or skip that check.
4. **Capacity:** wait for an idle v5p-32, or give this priority over a named E4B run.

Decided (user 2026-12-05):

- Spatial response cap of 16,384 tokens ("i want 16,384 tokens").
- Spatial prompt budget of 3,072 tokens ("raise the prompt budget to 3,072", 2026-12-06).
- Stage 0 approved ("Approve stage 0", 2026-12-05: 80 chip-hours, one us-east5-a v5p-32), then run in both regions
  ("do both region", 2026-12-06, answering "Move stage 0 to a us-central1-b v6e-32 with a 160 chip-hour cap, or keep
  the approved us-east5-a v5p-32?"): one run on a us-east5-a v5p-32 and one on a us-central1-b v6e-32.
- The us-central1 gate runs on a v6e-64 instead of the v6e-32 ("v6e-64 instead", 2026-12-06, after the user requested
  16 spot v6e-64 in us-central1-b for the visual experiments).
- No chip-hour cap on either stage 0 run ("no need to cap. give it unlimited", 2026-12-06). A run stops when it is
  done, or when a step fails for a reason other than a preemption or an infrastructure failure.
- One model per domain, chart first (not one joint model).
- Images at 672×960 (280 tokens) first, revisited after the base and first SFT reads.
- The shared prompt format (not Gemma's turn template).
- The RL image build starts now, in parallel with stage 0 ("Now, in parallel").

## Not verified

- That the image path works at all: no run here has set `use_multimodal=true`, and the rows above without ✓ rest on a
  subagent's reading of the code.
- That vLLM-TPU's Gemma 4 model takes images from an exported 26B checkpoint, and several images per question (BLINK
  and ERQA have multi-image items).
- How much the fixed 672×960 resize costs on dense charts, and how much causal attention over image tokens costs.
- Memory and speed at 19,456 tokens with images and fp32 weights on a v5p-32 (no 26B SFT has run on a v5p-32 here);
  host RAM for the eager conversion; checkpoint size.
- Every estimate above. Stage 0 replaces them with measurements.
- Benchmark sizes, and which benchmarks need a judge: from memory, to be confirmed from the Vero eval code.
- The paper's table values: read from the arXiv HTML by an automated extraction; each column's rows reproduce its
  reported category average.
- Whether the "train split in Vero-600k" benchmarks overlap our rows; matched by dataset name only so far.
- The size of the Vero image shards to download; the transfer is estimated before it runs.
- The base model card was not read in full; that the base's vision tower is usable untuned is assumed.
