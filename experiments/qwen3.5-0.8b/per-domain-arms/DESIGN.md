# Qwen3.5-0.8B per domain: full SFT vs full RLVR vs half SFT then half RLVR (design, 2026-12-17)

Status: **every design question is answered (2026-12-17), but nothing is approved to run.** Nothing has been built,
claimed or launched. The user paused all experiments on 2026-12-17 (see the 04:46 PST entry in `harness/JOURNAL.md`).
Stage 0 starts only after the user resumes experiments and marks its plan item ready.

Plan items, both proposed:

- `qwen35-08b-domain-subset-eval` covers stage 0, the eval before any training.
- `qwen35-08b-per-domain-arms` covers the training arms and depends on stage 0.

## Source

The user's "hobbyist training" notes, pasted into the session because the Google Drive doc could not be reached. Quoted
verbatim:

> Full SFT vs Full RLVR vs Half data on SFT half data on RLVR
> Qwen3.5 0.8B
> Math / Science / OCR / PaperScorer's ICLR 2025-26 data. Take subset
> Make sure the starting model is usable (no looping etc). And have base accuracy > ~10%
> Let's do 0.8B full finetuning. On the 5 domains. SFT vs half half vs direct RLVR.
> Do a mixture of problems on all the domains. Get a sense of accuracy on each domain.

The user clarified in the session on 2026-12-17: "no it's we're doing the training per domain. but then before trying,
we want to run eval on a subset of each domain". On the start model, also 2026-12-17: "use the post-trained. the goal now
is no longer to start from base model. we're targeting real use cases where people want to finetune model for their
specialized tasks".

That gives two parts:

- **Training is per domain.** Each domain gets its own three arms at each training size (500, 1K, 2K, 4K; see Data per
  domain), so 57 runs, or 69 with PaperScorer's two input variants (below), all from the same
  starting checkpoint. No run trains on a mix of domains.
- **Eval comes first.** Before any training, the starting model is evaluated on one eval set: a subset of each domain,
  mixed together. It answers "get a sense of accuracy on each domain" and checks the gate (usable, no looping, accuracy
  above ~10%).

So this is not the base-model study of the earlier designs here (E4B, OLMicro, Vero). The setting is a practitioner who
takes a strong small post-trained model and fine-tunes it for one specialized task. It matches the 2026-12-14 advisor
meeting notes: the strongest small latest-generation model, post-trained further on a few narrow domains, comparing SFT,
SFT then RL, and RL.

Choices the notes don't state are marked **(proposed)**. The user accepted all of them on 2026-12-17: "keep these
sources, use the defaults". The answers are listed under [Decisions](#decisions-from-the-user).

## Question

Within one domain, take a fixed set of labelled problems. Which use of them post-trains a 0.8B model best on that
domain? The options are SFT on all of them, RLVR on all of them, or SFT on half and RLVR on the other half. Does the
answer change from domain to domain?

## Model

Student: **`Qwen/Qwen3.5-0.8B`, the post-trained release** (user 2026-12-17, quoted above), with **full-parameter**
training, not LoRA, as the notes ask. The model card describes it as the post-trained model, hybrid thinking/non-thinking,
and non-thinking by default. It was checked on Hugging Face on 2026-12-17; the commit hash is pinned when stage 0 is
built. `Qwen/Qwen3.5-0.8B-Base` is not used.

**Architecture.** The model is `Qwen3_5ForConditionalGeneration`, so it is **multimodal**:

- The text decoder has 24 layers: 18 Gated DeltaNet and 6 gated full-attention layers, one in every four.
- The attention layers have 8 query heads, 2 KV heads and head dim 256.
- Hidden size is 1,024 and the dense MLP is 3,584. The vocabulary has 248,320 entries with tied embeddings, and there is
  one MTP layer.
- The vision encoder has 12 layers, hidden size 768, patch 16 and spatial merge 2.

**Size.** The card says 0.8B and the safetensors header says 0.9B. My count is about 0.25B of embedding, 0.5B of decoder
layers and 0.1B of vision encoder.

**Card reference scores.** For the post-trained model, given as thinking / non-thinking: OCRBench 74.5 / 79.1, CC-OCR
63.2 / 66.7, OmniDocBench 1.5 61.0 / 70.6, CharXiv (RQ) 41.3 / 38.2. So the OCR (page parsing) and Charts gates should
pass. Whether math, science and
PaperScorer pass is what stage 0 finds out.

**Looping risk.** The card warns that the 0.8B model "is more prone to entering thinking loops compared to other
Qwen3.5 models, which may prevent it from terminating generation properly". It recommends a presence penalty to reduce
endless repetition. That is exactly what the gate's no-looping check measures, and it is why stage 0 tests both modes
(below).

**Native format.** Prompts and SFT targets use the model's own chat template, not this repo's base-model
`SHARED_FORMAT.md`. A user fine-tuning a post-trained model for a specialized task would keep its template. Existing
traces (R1 for math and science, Qwen3.8-27B for Charts) are converted to the template's thinking format: the reasoning
inside `<think>...</think>`, then the answer with the domain's answer line. The exact template text is pinned with the
checkpoint.

## Domains

Math, Science, OCR, PaperScorer (ICLR 2025-26) and **Charts**. The notes say "5 domains" but name four; the user named
the fifth on 2026-12-17: "Charts".

Charts and OCR are both image domains, but they are different tasks:

- **Charts** is question answering over a chart. Vero-600k files charts under one category, "Chart and OCR", and this
  repo already has teacher traces for it. **(proposed)** Charts uses only that category's chart sources (for example
  ChartQA-style, arXivQA and EvoChart-style plots). The document and infographic sources are left out, so Charts stays a
  chart task. The exact source list is written down when the data is built.
- **OCR** is full-page document parsing (user 2026-12-17: "Page parsing, unit tests"): page image in, the page's text in
  reading order out, scored by unit tests. Details are below.

## Data per domain

Each domain has its own data, split three ways:

- **Train:** a **data-size sweep** of 500, 1,000, 2,000 and 4,000 problems (user 2026-12-18: "500, 1K, 2K, 4K"; it
  replaces the single 2,000 proposed earlier). The sizes are nested: each is the first N of one train list in the
  split's fixed hash order, so 500 ⊂ 1K ⊂ 2K ⊂ 4K, and dev and the stage-0 subset are the same at every size
  (`common.split_groups` takes dev first, then train in the same order; the build keeps the saved dev ids, applies the
  training filters once, and takes prefixes of what is left). Two pools are too small for 4,000: science's largest size
  is all 3,596 problems left after dev and OCR's all ~1,800 pages left after its ~386 dev pages, both before the
  trace-length and decontamination filters (OCR sizes 500, 1K and ~1,800).
- **Dev:** 500 held-out problems from the same source, used for training-time evals.
- **Subset eval:** 200 problems for stage 0, drawn from the dev set.

Every problem has a verifiable answer, which RLVR needs. Every SFT row also needs a response trace that ends in that
answer.

| Domain | Problem source (proposed) | Answer / reward | SFT traces |
|---|---|---|---|
| Math | `olmicro-pool-v1`, the 60K OpenR1-Math set after deduplication and decontamination against AIME 2026, MATH-500, GSM8K-Platinum and OMEGA-500 (`experiments/olmicro/label-budget/data/build_pool.py`) | boxed answer, graded with Math-Verify (`shared_format.grade_math`) | the existing DeepSeek-R1 traces, filtered to the response cap |
| Science | SCP-116K, from the E4B science set (`experiments/scp116k-science/runs/sft-v1`; overlap and rule checks are in that folder) | the rule verifier in `experiments/scp116k-science/verify_rules.py` | the existing R1 traces, filtered to the response cap |
| OCR (page parsing) | `allenai/olmOCR-synthmix-1025` @ `02ce2541` (ODC-BY): 2,186 single PDF pages, re-rendered from HTML, with 30,381 unit tests (~14 per page). Train 1,800 pages, dev the other ~386. See below | fraction of the page's unit tests that pass, using olmOCR's own test runner | the ground-truth markdown that ships with each page (`training/*.md`); answer-only, no teacher |
| PaperScorer, ICLR | `skonan/PaperScorer-Text` @ `c39ba04e`, config `openreview-iclr` (user 2026-12-17: the `zlab-princeton/paperscorer` collection). One row is one paper: full body in markdown plus title. Rows come from the `iclr-21k` release (85/5/10, balanced accept/reject). See below | `\boxed{Accept}` or `\boxed{Reject}` against the label: exact match | answer-only, as in PaperScorer's own SFT (proposed; question 7) |
| Charts | the chart sources of the Vero-600k chart split (`zlab-princeton/Vero-600k` @ `a7ee5f0e`; 62,748 rows with one correct Qwen3.8-27B teacher trace each, merged copy under `~/jobman-controller/experiments/qwen38-27b-vero-sft-traces-20261024/export/merged`; rewrite into the shared format in `experiments/gemma4-26b-a4b/vero-chart-spatial/data/`), minus rows whose image or normalized question matches the ChartQA test set | Vero's accuracy grader for the chart reward types (numeric, string match, multiple choice), already copied in `experiments/gemma4-26b-a4b/vero-chart-spatial/chart-sft/vero_chart_reward.py` | the existing Qwen3.8-27B traces (chart responses fit 4,096 tokens) |

How the data is built:

- **The half split (proposed).** "Half data on SFT, half data on RLVR" is read as **disjoint halves** of the size's
  N problems, assigned by position in the ordered train list so the halves nest across sizes (a hash pick inside each
  size would not). The unit is the split's group, not the row: groups alternate between SFT and RLVR, so a math question
  that appears twice, or a chart image with several questions, lands in one half only (row parity would put 2 math
  groups and 291 chart images in both halves at 4K). Halves are then N/2 rows up to one group. PaperScorer alternates
  within each label (accept rank parity, reject rank parity) before mixing, so both halves stay balanced and a paper
  keeps its half at every size. Question 6 asks whether RL should instead see all N after SFT on half, as in the OLMicro r-sweep.
- **Response cap (proposed).** The cap is 8,192 tokens, not the 16,384 used for E4B and OLMicro. A 0.8B model loops more
  on long thinking, the shorter cap halves RL rollout cost, and R1 traces longer than the cap are dropped. The drop rate
  is reported per domain.
- **Prompt cap.** Prompts are capped at 2,048 tokens, except PaperScorer (see below).
- **Decontamination.** Each domain's training problems are checked against its dev set and public benchmark with the
  conservative matcher from the big-SFT build. PaperScorer uses the release's own paper-level splits.
- **Possible pretraining leak.** Qwen3.5's pretraining likely saw the ICLR 2025 decisions on OpenReview, and maybe
  ICLR 2026's. The PaperScorer test papers are from 2025-26, so starting accuracy there may partly measure
  memorization. This is not verified.
- **Teacher (question 7).** Math and science already have R1 traces, and charts already has Qwen3.8-27B traces. OCR's
  targets are the synthetic pages' ground-truth markdown. PaperScorer's own models were trained answer-only. So no
  domain needs a new teacher unless the user wants rationales. Within a
  domain all arms use the same traces, so a different teacher per domain only affects comparisons across domains.

### OCR details: page parsing scored by unit tests

This follows olmOCR 2 (Ai2; arXiv 2510.19817). It trained Qwen2.5-VL-7B-Instruct with SFT on GPT-4.1 transcriptions,
then with GRPO using unit tests as the reward, on the same synthetic set used here. That took it to 82.4 on
olmOCR-Bench.

- **Training pages:** `allenai/olmOCR-synthmix-1025` @ `02ce25410bbd992e6b1d52ab9913049d81b03342`, license ODC-BY.
  - Claude Sonnet 4 re-rendered 2,186 real single PDF pages as HTML. Each page has unit tests mined from that HTML,
    30,381 in all, and a markdown + PDF pair under `training/`.
  - Splits: arxiv_math, arxiv_cs, arxiv_physics, tables, general.
  - **(proposed)** 1,800 training pages, stratified by split, and a dev set of the other ~386. The stage-0 subset is 200
    of those. This domain therefore tops out at ~1,800 training pages: its sizes are 500, 1,000 and ~1,800 (no 2,000
    or 4,000), and A3's halves at the top size are ~900 and ~900.
  - Still to check when building: the card's file counts (2,187 PDFs, 2,197 renders) don't match 2,186 pages. Pages
    without both tests and a `.md` target are dropped.
- **Test:** `allenai/olmOCR-bench` @ `54a96a6fb6a2bd3b297e59869491db4d3625b711` (ODC-BY, English): 1,403 single-page PDFs
  and 7,010 pass/fail tests.
  - Seven categories: arXiv math, old scans math, tables, old scans, headers and footers, multi-column, long tiny text.
  - Five test types: text present, text absent, reading order, table, math formula.
  - Stage 0 runs 500 pages stratified by category. The training-time evals run all 1,403.
  - The benchmark's pages are distinct from the synthetic training pages. The build checks for overlap anyway, by PDF
    hash and by text.
- **Input:** each PDF page is rendered to an image with its longest side at 1,288 px, olmOCR 2's setting. That is about
  1,000-1,300 Qwen3.5 image tokens.
- **Prompt and output format:** olmOCR's own no-anchoring prompt (`build_no_anchoring_v4_yaml_prompt`), and its output
  conventions (tables as HTML, math as `\[ \]` and `\( \)`), so the unit tests and the benchmark read the output as
  they expect.
- **Reward and score.** The reward is the fraction of the page's tests that pass, in [0, 1]. The benchmark score is
  olmOCR-Bench's own: the share of tests passed, per category, then overall.
  - olmOCR's `grpo_train.py` defines the RL reward. When building, the exact definition is read from there and matched,
    including any extra terms such as an EOS reward.
  - Math tests may need a formula renderer on the host. This is checked when building.
- **SFT:** answer-only. The target is the ground-truth markdown, with an empty thinking block in thinking mode.
  Transcription needs no reasoning, so this domain is the most likely to fall back to non-thinking at the gate.
- **Length:** the response cap of 8,192 tokens should hold dense pages, but long-tiny-text pages may hit it. The
  truncation rate is reported per category.
- **Reference rows (not comparable).** These are self-reported or in-house numbers on olmOCR-Bench, from other models
  and other training data:
  - olmOCR-2-7B: 82.4 ± 1.1;
  - Qwen2.5-VL without anchoring: 65.5 ± 1.2;
  - LightOnOCR-3-0.8B: 85.5, from the benchmark's leaderboard.
  - The Qwen3.5-0.8B card gives OmniDocBench 1.5 at 61.0 thinking / 70.6 non-thinking. No Qwen3.5 olmOCR-Bench score was
    found.
- **Bigger SFT set (not used).** `allenai/olmOCR-mix-1025` has ~270K pages with GPT-4.1 transcriptions (77 GB). It is
  not used: OCR trains on synthmix pages only, at sizes 500, 1,000 and ~1,800.

### PaperScorer details

The source is the `zlab-princeton/paperscorer` collection, read on 2026-12-17. The paper is Konan, Liu and Liu, "PaperScorer:
How Predictable Is Paper Acceptance?" (NeurIPS 2026), and its code is `github.com/zlab-princeton/PaperScorer`.

- **Dataset.** `skonan/PaperScorer-Text` @ `c39ba04eb7d14b6303507762a4438030f0fed4a1`, config `openreview-iclr`,
  split `papers`.
  - Fields: `paper_id`, `title`, `content` (the full paper body in markdown, prompt-stripped), `metadata` (venue,
    year, authors, ratings, decision), `label` ("Accept"/"Reject") and `references`.
  - The `references` field lists the release name and split for each paper, and decides which training or eval set a
    paper is in.
  - The dataset also has arXiv papers, which are not used: the notes name ICLR.
- **Two input variants (user 2026-12-17: "maybe try both").** PaperScorer is run with text input and with page-image
  input, **on the same papers** (matched by `paper_id`), so the two are paired:
  - **PS-Text:** `skonan/PaperScorer-Text` as above.
  - **PS-Vision:** `skonan/PaperScorer-Vision` @ `6b09d6e7d13318fbeb28a720f66faef8fe40253a`, same config and split.
    Here `content` is the title, the abstract and one `<image>` placeholder per page, and `images` holds one PNG per
    page.
  - Both variants go into stage 0. Each is trained (3 arms) only if it passes the gate and the user approves it after
    the stage-0 table, so PaperScorer is 12 or 24 of the runs (3 arms x 4 sizes per variant).
  - Data volume: the Vision dataset is ~506 GB in all (64 arXiv and 64 ICLR shards), and only ~4K papers are needed.
    The build streams the ICLR shards on a us-east5 TPU VM, keeps the selected `paper_id`s, and writes those (est.
    ~10-20 GB of PNGs) to `rebecca_east5`. Nothing passes through this controller.
- **Splits.**
  - Training subsets: 500, 1,000, 2,000 and 4,000 papers from the `iclr-21k` train split (21,141 ICLR training papers
    per the PaperScorer paper's Table B.5), each the first N/2 accept and first N/2 reject papers in hash order, so
    balanced and nested. Still to check when building: at least 2,000 papers per label in the Text-Vision intersection.
  - Dev: 500 papers from its validation split.
  - Public benchmark: the `iclr-balanced-test` set of 2025-26 papers. PaperScorer reports n=1,667 for its text models and
    n=1,670 for its vision models. The paired comparison uses the papers present in both.
  - The exact `references` release names are checked when the data is built.
- **Prompt and target.** PaperScorer's own prompt, sent through Qwen3.5's chat template:
  - system: "You are an expert academic reviewer tasked with evaluating research papers.";
  - user: the ICLR preamble and the paper, asking for `\boxed{Accept}` or `\boxed{Reject}`.
- **Metrics.** Accuracy (chance is 50% on the balanced sets) and AUC.
  - AUC needs a score. PaperScorer uses the log-odds of the Accept vs Reject token; here it is P(Accept) estimated
    from the n samples per paper, or the decision-token log-odds in non-thinking mode.
- **Reference rows.** PaperScorer-3B-Text-OpenReview-ICLR (from Qwen2.5-3B-Instruct, SFT on the full iclr-21k train set
  for 4 epochs, LR 1e-6) scores 67.1% accuracy and AUC 0.718 on n=1,667. The 7B text model scores 66.0% / 0.720, and the
  3B and 7B vision models (from Qwen2.5-VL) 67.1% / 0.728 and 68.3% / 0.736. These come from larger models and ~8x more
  papers, so they are context, not comparable rows.
- **Length.** PaperScorer truncates at 24,480 tokens. **(proposed)** The prompt cap is 24,576 tokens; the paper body is
  cut from the end if longer, and the rate is reported. The response cap is 4,096: the answer is one word, and thinking
  mode may reason before it.
  - These prompts make PaperScorer's RL steps and evals several times costlier per sample than the other domains'.
  - **PS-Vision length (proposed).** Qwen3.5 makes one token per 32x32 pixels (patch 16, 2x2 merge). A page is
    resized to at most ~1M pixels, about 1,000 tokens, so the same 24,576-token prompt cap holds ~22 pages. Pages past
    the cap are dropped from the end, and that rate is reported. PaperScorer's own vision resize setting is checked in
    its repo when the data is built, and matched if it fits.
- **Reward hacking.** With a binary label, a policy that always answers one class scores 50% on the balanced sets.
  **(proposed)** The RL set is balanced, and evals report the predicted-accept rate alongside accuracy.
- **SFT.** **(proposed)** SFT is answer-only, like PaperScorer's: the target is the boxed decision, with an empty
  thinking block in thinking mode. This is the one domain whose SFT has no reasoning trace (question 7).

## Stage 0: subset eval and gate (before any training)

**Code:** `stage0/` (see `stage0/README.md`). It covers the splits, items, chat rendering, host fetch, generation,
scoring, the gate and the serving check. It has CPU tests and has not run on a TPU. The protocol, with every pin and
threshold below, is `stage0/protocol.json`.

Two details of the code differ from the text below:

- **Prompt cap.** The default prompt cap is 4,096 tokens, not 2,048, because one GPQA Diamond item needs 2,737.
- **Final box.** Every non-OCR answer must end in a closed `\boxed{}`.

This stage implements "before trying, we want to run eval on a subset of each domain" and "do a mixture of problems on
all the domains".

**The eval set (proposed).**

- One mixed set: 200 problems from each domain, 1,000 in total, drawn by seeded hash from each domain's dev set.
- The public-benchmark subsets go in as well, as separate rows: MATH-500 (all 500), GPQA Diamond (198), 500 of
  ChartQA test (seeded hash), the same 500 papers of PaperScorer's `iclr-balanced-test` in both input variants, and 500
  olmOCR-Bench pages stratified by category. The 200 PaperScorer dev papers are also run in both variants.

**Settings (proposed).**

- Checkpoint: `Qwen/Qwen3.5-0.8B` (post-trained) only.
- Prompts: the model's chat template with each domain's answer line.
- Modes: **thinking is the study's mode** (user 2026-12-17: "Thinking, fall back"). A domain whose thinking mode fails
  the gate falls back to non-thinking for all three of its arms: its SFT targets, its RL rollouts and its evals. So
  stage 0 runs both modes: thinking decides the gate, and non-thinking gives the fallback's numbers. The card warns that
  thinking mode loops, and non-thinking is the card's default.
- Sampling: **the card's recommended settings for each mode, presence penalty included** (user 2026-12-17: "Card's
  1.5"). These are the settings of the gate and of every eval in the study, frozen for the whole comparison:
  - thinking: temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5;
  - non-thinking: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5.
  - Diagnostic only, not part of the gate: stage 0 also runs both modes once with presence penalty 0, the way RL
    rollouts sample. This shows how much the penalty hides looping, and how far the RL sampler is from the eval
    sampler.
- Length and samples: 8,192 new tokens, n=4. The card suggests 32,768 for most queries, so the truncation rate at 8K is
  reported per mode.

**Reported per domain and per mode:**

- accuracy, with its standard error over problems;
- the chance or majority-class baseline, where there is one;
- truncation rate, end-of-sample loop rate, format-valid rate and mean tokens;
- a few samples of each failure kind.

**The gate.** A domain passes when it meets all of these:

1. **Accuracy is at least 10%**, as the notes say. **(proposed)** For a closed-choice domain, the bar is 10 points above
   chance or the majority-class rate instead. GPQA's chance rate is 25%, and an accept/reject decision is right half the
   time by guessing (question 8).
2. **No looping (proposed).** At most 10% of samples hit the 8,192-token cap, and at most 5% end in a repetition loop. A
   loop is the same span of 50 or more tokens repeated at least three times in a row at the end of the sample. The loop
   detector is new code, so it gets a Codex review.
3. **Answers can be read (proposed).** At least 80% of the finished samples give an answer the verifier can extract.

**After stage 0.** The training stage starts only for domains that pass, and only after the user has seen the stage-0
table. A failing domain waits for the user's choice, with these options:

- an easier slice of that domain, keeping the problems the model sometimes solves;
- the other checkpoint;
- the 2B size;
- dropping the domain.

## Arms, per domain

Every run starts from the same checkpoint and shares the prompt format and response cap. Within a domain and a size N,
the three arms use the same N problems, so they are compared at equal **problems** (a label budget), not equal compute.
The data-size sweep repeats the three arms at each size: 3 arms x 4 sizes for math, charts and PaperScorer, 3 x 4 for
science (top size 3,596), 3 x 3 for OCR, so 57 runs with PS-Text alone and 69 with PS-Vision. Chip-hours are reported
per run. The table gives the 2,000 row; other sizes scale the problem counts and steps by N / 2,000.

| Arm (per domain) | Trains on | Steps (proposed) |
|---|---|---|
| **A1 Full SFT** | traces of all 2,000 problems | 3 epochs at 64 rows per update, ~31 updates per epoch |
| **A2 Full RLVR**, from the start checkpoint | all 2,000 problems, answers only | 2 passes at 32 prompts x 8 samples, ~125 steps |
| **A3 Half SFT, then half RLVR** | SFT on 1,000 problems' traces for 3 epochs, then RLVR on the other 1,000 from the final SFT checkpoint | SFT ~16 updates per epoch; RL 2 passes, ~63 steps |

**SFT.** The learning rate comes from a 3-point sweep (3e-6, 1e-5, 3e-5) on the math A1 run, and the other domains reuse
it, run at the 2,000 size and reused for every size. It is centred lower than the base-model runs because the start is post-trained: the Gemma 4 E4B-it SFT here used 1e-5
cosine, against 4e-5 for OLMicro-2.7B base.

**RL.** The recipe follows OLMicro's (`experiments/olmicro/label-budget/rl/recipe.yml`):

- DAPO learner with Dr.GRPO advantages, no KL, clip 0.2/0.272 and overlong filtering;
- reward 0.8 for a correct answer plus 0.2 for valid format, using the domain's verifier.

A2 starts from the post-trained checkpoint, in the mode chosen at stage 0. It is not RL-Zero.

**RL passes.** RL makes **2 passes** over its problems (user 2026-12-18: "do two RL passes", chosen to fit the size
sweep into the budget); SFT keeps 3 epochs. This replaces the earlier matching of RL passes to SFT epochs (question 6),
so SFT sees each trace 3 times and RL each problem twice (8 samples per visit). At size N, A2 runs N/16 steps and A3's
RL N/32.

## Evaluation during and after training

Each run is evaluated on its own domain's dev set (500 problems; OCR ~386 pages; n=4) and that domain's public benchmark, with the
stage-0 settings and protocol, which stay frozen for the whole comparison. Checkpoints are evaluated at the end of each
SFT epoch, every ~50 RL steps, and at the end.

| Domain | Public benchmark (proposed) |
|---|---|
| Math | MATH-500 (n=4) and GSM8K-Platinum (n=1). AIME 2026 is reported but expected near zero at 0.8B. |
| Science | GPQA Diamond (n=8) and MMLU-Pro science, as in the OLMicro science protocol |
| OCR | olmOCR-Bench, all 1,403 pages: share of tests passed, per category and overall; truncation rate |
| PaperScorer (Text and Vision, scored separately) | `iclr-balanced-test` (2025-26 papers, n≈1,667): accuracy, AUC, predicted-accept rate; Vision minus Text, paired by paper |
| Charts | ChartQA test (2,500, Vero's relaxed accuracy, no judge). ChartQA-Pro and EvoChart can be added later; CharXiv and ChartMuseum need a judge model |

**(optional)** Each final checkpoint is also evaluated on the stage-0 mixed set, to show what training on one domain
does to the others. At 0.8B this costs ~2 chip-h per checkpoint.

## Platform: TPU (user 2026-12-17: "TPU")

The repo's stack is used: MaxText `train_sft` for SFT, tunix with vLLM-TPU for RL, and vLLM-TPU for evals, on Jobman
spot slices under TRC, run by the harness.

**Placement (proposed).**

- One v6e-8 per run; a 0.8B model fits one v6e-8 for both SFT and RL. The 57-69 runs are independent, so any number of
  v6e-8s can run them in parallel.
- Region: us-east5, with bucket `rebecca_east5`. Data and checkpoints stay there.
- The model is downloaded from Hugging Face onto the TPU VM, not through this controller.
- Per the standing rules, a run moves region only by resuming from a checkpoint already in the target region.

**Engineering before the stages, in order.** Each item needs a Codex review, and each TPU check needs the user's go-ahead
after the pause.

1. **Serving Qwen3.5-0.8B on vLLM-TPU, text first.** Stage 0 needs only inference.
   - The October Qwen3.5-4B runs sampled through `MaxTextVllmSampler`, with `use_mrope` and sections 11/11/10.
   - Whether vLLM-TPU serves the Hugging Face checkpoint directly, images included, is **not verified**.
   - A one-slice check settles it, at about 2 chip-h. If text works and images don't, stage 0 runs the text domains
     (math, science, PS-Text) first, and OCR, Charts and PS-Vision wait for item 3.
2. **A MaxText preset for the 0.8B text decoder.**
   - It starts from the fork's `qwen3.5-4b` preset (`d1e1677e`): 24 layers in a 3 GDN : 1 attention pattern, hidden
     1,024, 8 query and 2 KV heads, MLP 3,584, partial rotary 0.25.
   - Weights are converted from Hugging Face, and a **logit parity check** against Hugging Face is the gate. The 4B port
     never had one.
   - The tokenizer gets a separate pad token (`<|fim_pad|>`), because Qwen pads with its EOS.
   - The OLMicro memory fixes carry over: the windowed-einsum flags and the GDN cache placement.
3. **The Qwen3.5 vision encoder in MaxText, for OCR, Charts and PS-Vision (up to 33 of the 69 runs).** This is the largest item, and its
   cost is unknown.
   - It follows the Gemma 4 image-RL design (`experiments/gemma4-26b-a4b/vero-chart-spatial/DESIGN-RL-IMAGES.md`): the
     vision tower runs in the trainer, and the sampler gets projected soft tokens through MaxText's own vLLM model, so
     vLLM never sees pixels.
   - What differs for Qwen3.5 from Gemma 4: the ViT (12 layers, patch 16, 2x2 spatial merge to hidden 1,024),
     image-size-dependent token counts and M-RoPE positions for image tokens.
   - The gate: parity with Hugging Face on image prompts.
   - Until it passes, the text domains go ahead on their own.
4. **Rewards and eval scorers.**
   - Math (Math-Verify), science (`verify_rules.py`) and charts (Vero's grader) already exist.
   - New: OCR (olmOCR's bench test runner, vendored at a pinned commit, plus PDF rendering with poppler on the hosts),
     PaperScorer (boxed Accept/Reject, AUC from P(Accept)) and the loop detector.
5. **PaperScorer length.** Sequences of up to ~28.7K tokens (24,576 + 4,096) in the SFT step and the RL update on a
   v6e-8.
   - On the fixed stack, OLMicro-2.7B measured 11.6 GiB at 17,408 tokens for the RL update. A 0.8B model at ~29K should
     fit, but this is **not measured**.
   - If it doesn't fit, the prompt cap drops, and the truncation rate is reported.

## Chip-hour estimates (TPU, unmeasured)

The numbers below are scaled from measured runs, not measured on this model. They are estimates, not caps: under the
standing preference, every run goes until it is done.

| Stage | Estimate (chip-h) | Basis |
|---|---|---|
| 0. Subset eval, post-trained checkpoint, 2 modes, plus a presence-penalty-0 rerun (1,000 dev problems + ~1,200 benchmark problems, n=4) | ~20 (10-40) | ~14K samples x ~2-3K tokens on a v6e-8, plus setup. Measured reference: OLMicro-2.7B base difficulty did 967 tok/s per v6e-8 with a 16K tail |
| Data: no new teacher traces | ~0-5 | every domain's SFT targets already exist (R1, Vero, olmOCR ground truth, PaperScorer labels). The build (PDF rendering, PS-Vision shard streaming) runs on a CPU or TPU VM |
| SFT: 5 x A1 + 5 x A3 + LR sweep | ~70 (30-120) | the Qwen3.5-4B estimate of ~40 s per 1M tokens on a v6e-8, scaled to 0.8B (~10 s per 1M); each run is a few minutes of steps, so setup and preemptions dominate (~5 chip-h per run) |
| RL: 5 x A2 (~188 steps) + 5 x A3 (~94 steps) = ~1,410 steps | ~1,000 (550-1,800) | OLMicro-2.7B at 16K measured ~7 min per step on a v5p-64 (~3.7 chip-h per step), scaled for 0.8B and the 8K cap to ~0.6-0.8 chip-h per step |
| Evals of every checkpoint (~60 single-domain evals) | ~90 (50-150) | ~1.5 chip-h per dev set + benchmark at 0.8B |
| **Total, 15 runs (PS-Text only), single 2,000 size, 3 RL passes** | **~1,280, with spot churn ~1,600-1,900** | includes ~100 on top of the rows above for PaperScorer's ~20K-token prompts in RL and evals; one RL pass instead of three gives ~600 total |
| PS-Vision's 3 arms, if trained | +~300 (150-500) | RL ~282 steps at ~1 chip-h per step for ~20K-token image prompts, plus SFT and evals; an extra 1-2 chip-h in stage 0 |
| **Total, 18 runs, single 2,000 size, 3 RL passes** | **~1,580, with spot churn ~1,900-2,300** | |

Stage 0 alone is ~20 chip-h, plus ~2 for the vLLM-TPU serving check (Platform item 1) before it.

**With the data-size sweep (user 2026-12-18: "500, 1K, 2K, 4K"; unmeasured).** The table above is the single 2,000
size with 3 RL passes. With the sweep and **2 RL passes** (user 2026-12-18), A2 runs N/16 steps and A3's RL N/32, so
the five domains need ~3,080 RL steps in all (A2 ~2,060, A3 ~1,030), at the table's ~0.7 chip-h per step. SFT runs are
short and setup-dominated, so they scale with the run count instead.

| Stage | Estimate (chip-h) | Basis |
|---|---|---|
| 0. Subset eval (thinking run, then non-thinking run) | ~20-40 | unchanged by the sweep |
| SFT: 2 SFT arms x 19 domain-sizes + LR sweep | ~200 (100-350) | 38 runs at ~5 chip-h each, plus the sweep |
| RL: A2 + A3 at every size, 2 passes | ~2,200 (1,200-4,000) | ~3,080 steps x ~0.7 |
| Evals of every checkpoint | ~295 (165-490) | 196 checkpoints (114 SFT epoch ends, 82 RL: every 50 steps and the final) x ~1.5 |
| PaperScorer prompt overhead | ~300 | ~100 x 2.5 for RL (3.75 sizes x 2/3 passes), x 3.5 for evals |
| **Total, 57 runs (PS-Text only)** | **~3,000, with spot churn ~3,800-4,500** | at the 3,000 chip-hour budget; over it with churn |
| PS-Vision's 12 runs, if trained | +~800 (400-1,400) | ~706 RL steps at ~1 chip-h, 8 SFT stages, 42 evals |
| **Total, 69 runs** | **~3,800, with spot churn ~4,750-5,700** | |

With 3 RL passes the 57 runs were ~4,250 (churn ~5,300-6,400) and 69 runs ~5,350. With 2 passes the 57-run estimate
sits at the 3,000 chip-hour budget and goes over it with spot churn or PS-Vision, so spending past 3,000 still needs
the user's approval. Further cuts if needed: one RL pass (57-run total ~1,700-1,800), a fixed RL step count across sizes, or
no 4,000 size for RL.

**Dollar cost.** TPU chip-hours under TRC cost nothing directly. The spend is bucket storage and egress, which must stay
inside the $10 per day limit, so data and checkpoints stay in one region's bucket.

**Engineering.** The items under Platform (the serving check, the preset, the vision port, the new scorers) are not counted
in the chip-hours above. They need Codex reviews.

## Stages and approvals

0. **Subset eval.** Build the per-domain dev and subset sets. Run the vLLM-TPU serving check (Platform item 1). Then
   evaluate the post-trained checkpoint in both modes, text domains first, and OCR and Charts once images are served.
   Show the user the table per domain. This needs the experiments resumed and the user's ready mark on
   `qwen35-08b-domain-subset-eval`.
1. **Data.** Build the training subsets and the halves for the domains that passed. The SFT targets already exist.
2. **Training.** Run the 3 arms at each eligible size for each passing domain. Runs are independent and can go in parallel.
3. **Evaluation.** Evaluate every checkpoint under the stage-0 protocol, frozen.

Each stage starts only after the user approves it. Stage 0 passing does not approve training, and building data does not
approve training on it (`CLAUDE.md`, "Decisions without the user").

## Decisions from the user

All 2026-12-17, in this design's session.

1. **Fifth domain:** "Charts".
2. **Start model and mode:** the post-trained `Qwen/Qwen3.5-0.8B` ("we're targeting real use cases where people want to
   finetune model for their specialized tasks"), in thinking mode with a fall back to non-thinking for any domain that
   fails the gate ("Thinking, fall back"). Evals use the card's sampling with presence penalty 1.5 ("Card's 1.5").
3. **PaperScorer:** the `zlab-princeton/paperscorer` collection, ICLR, accept/reject, both the Text and Vision variants
   ("maybe try both"). The prompt cap is 24,576 tokens (~1,000 tokens per page for Vision), and the eval uses
   `iclr-balanced-test`.
4. **Platform:** "TPU".
5. **OCR:** "Page parsing, unit tests". It trains on olmOCR-synthmix-1025 (1,800 pages) and tests on olmOCR-Bench.
6. **Half split and RL length:** disjoint halves per domain, and RL for 3 passes, matching the 3 SFT epochs. RL
   length superseded by 2 passes (user 2026-12-18: "do two RL passes"); SFT stays at 3 epochs.
7. **SFT targets ("keep these sources"):**
   - DeepSeek-R1 traces for math (OpenR1-Math-220k) and science (SCP-116K);
   - Qwen3.8-27B traces for charts (Vero-600k);
   - the ground-truth markdown for OCR (olmOCR-synthmix);
   - answer-only labels for PaperScorer.
8. **Sizes and gate ("use the defaults"):**
   - 2,000 training problems per domain (OCR 1,800), 500 dev (OCR ~386), 200 per domain in stage 0. Superseded for
     training by the data-size sweep (user 2026-12-18: "500, 1K, 2K, 4K"; science tops out at 3,596, OCR at ~1,800);
     dev and the stage-0 subset are unchanged;
   - an 8,192-token response cap (4,096 for PaperScorer);
   - the gate: accuracy ≥10%, or 10 points above chance for closed-choice domains; ≤10% of samples hit the cap; ≤5%
     end in a loop; ≥80% give a readable answer;
   - an SFT LR sweep of 3e-6/1e-5/3e-5 on math, reused for the other domains;
   - us-east5, one v6e-8 per run.

9. **After the first serving checks (2026-12-18):**
   - **Sampling:** the model card's settings exactly, per mode and modality ("Yes, card exactly"), with min_p 0 and
     repetition_penalty 1 throughout:

     | Mode | Text (math, science, PS-Text) | VL (charts, OCR, PS-Vision) |
     |---|---|---|
     | Thinking | T 1.0, top_p 0.95, top_k 20, presence 1.5 | T 0.6, top_p 0.95, top_k 20, presence 0.0 |
     | Non-thinking | T 1.0, top_p 1.0, top_k 20, presence 2.0 | T 0.7, top_p 0.8, top_k 20, presence 1.5 |

     The presence-penalty-0 diagnostics run only where the penalty is not already 0.
   - **Serving check, images:** 20 real ChartQA test items, gated at 5/20 ("No, use ChartQA"), instead of a synthetic
     digit image. Both vLLM-TPU and the user's Ollama run read the digit image "7342" as "13".
   - **Serving check, thinking:** sampled as the eval samples (4 samples), not greedy.
   - **Compile cache:** one fixed engine configuration for every process, and vLLM's compile cache shared through the
     us-east5 bucket per runtime and accelerator type ("yes send it to the coordinator").

**Still needed before any spend:** the user resumes experiments and marks `qwen35-08b-domain-subset-eval` ready. Each
later stage needs its own go-ahead: training is approved per domain after the stage-0 table.
