# Short SFT of Gemma 4 E4B-it on the 26K OpenR1-Math set

Plan item `it-sft26k` (status: proposed). Code: `controller/itsft.py`, `controller/itsft/`, `sft/recipe-itsft.json`,
tests `controller/test_itsft.py`. Nothing has run yet.

## Question

Does our SFT data hurt a model that is already good at math?

- `google/gemma-4-E4B-it` @ `ee0ef60` scores **49.0 ± 8.2** avg@16 on AIME 2026. That is gap-check run `it-16k-t06`: its own
  chat template with thinking, t 0.6, top_p 0.95, 16,384 tokens.
- Our best SFT-from-base checkpoint (cosine 6e-5, epoch 3) scores **2.5** (1.3 clean). Its mean AIME completion is 17.6k
  tokens, against 4.8k for E4B-it.

If one short, low-LR pass over the 26K traces pulls E4B-it far down, the data teaches long, looping reasoning, and recipe
work on the base model cannot fix that. If E4B-it holds or improves, the base model's gap comes from what the base lacks,
not from the data.

## 1. Start checkpoint

- E4B-it @ `ee0ef6023621cff504d758262d4e04895a5af4a2`. The revision and every file's SHA-256 come from the 2026-10-25
  reference run, as in the gap check.
- It is converted in-region, on worker 0 of the claimed us-east5-a slice (`controller/itsft/prep_it.sh`):
  - The Hugging Face snapshot downloads to the host, anonymously, with SHA-256 checks
    (`controller/gap_check/it_snapshot.py`).
  - MaxText `to_maxtext` writes it to `gs://rebecca_east5/afterpretraining/gemma4-e4b/it-maxtext-ee0ef602/0/items`, with
    the same arguments as the base conversion (`runtime/convert_base.sh`).
- Checks on the host, before anything trains (`controller/itsft/prep_check.py`):
  - The text config equals the base's. Every eval converts a checkpoint into the base snapshot's shell (`eval/convert.py`).
    That replaces all `model.language_model.*` tensors and keeps the towers and the unused k/v weights of KV-shared layers.
  - The vocabulary equals the base's: token ids, added tokens, normalizer, pre-tokenizer and decoder. Training keeps the
    base tokenizer directory, and evals use the base snapshot's, so the merges and post_processor, which only IT's own
    tokenizer would use, may differ; the record lists them (IT @ ee0ef60 has 253 more merges; user 2026-11-30).
  - A MaxText → HF round trip through `eval/convert.py` reproduces the IT snapshot's text tensors within 1/64. That allows
    bf16 rounding; anything larger is a conversion error.
- The check record goes to `.../itsft-prep.json`. The controller reads one line back.
- Every later placement re-reads the record. It checks that the checkpoint metadata still has the SHA-256 that was
  verified, which is a quick path.
- A create-once lock object, `it-maxtext-ee0ef602.convert-lock`, guards the conversion. A lock found without a finished
  checkpoint is waited for up to 45 minutes, then the run is held: a conversion died holding it, and a person removes the
  lock and the partial output. A lock is never taken over automatically. Only a fresh lock holder removes lock-less
  leftovers. Storage errors are never read as "absent", and a failed metadata read is not a mismatch.
- Training uses only the validated layout, `fsdp16-pdbs2`. Each preparation attempt gets its own work directory on the
  host.
- After 3 failed attempts the run is held: no more claims, and a person must look. A `HOLD` failure (checkpoint changed
  since it was verified) holds the run at once.

## 2. Prompt format: keep the shared base-model prompt (recommended)

Our 26K rows are in the shared format (`data/prompts/shared_format.py`): system text, then `User: …`, then
`Assistant: <think>…</think><answer>…</answer><eos>`. E4B-it was tuned on its own chat template, which uses
`<start_of_turn>` turns and a thought channel.

| | Shared prompt (as the data is) | IT chat template (re-rendered data) |
|---|---|---|
| What changes for the model | Format and content together | Content only, if the mapping is faithful |
| Comparable with | Every base-SFT checkpoint and the dev set, unchanged | Gap-check IT runs only (AIME 2026) |
| New work | None: same file, worker and protocols | Re-render 26K rows (`<think>` → thought channel, `<answer>` → final text). Re-verify tokenization and `<turn\|>`/`<eos>` labels. Write a dev-set protocol with the IT template, since `dev_eval` has none |
| Risk | A drop could come from the format change, not the content | A mapping bug looks like a data effect; about 2× the build |

**Recommendation: shared prompt.** It answers the practical question, whether our recipe with our data on a strong start
helps, on the same footing as every other number we have. The format effect is measured, not assumed:

- The untrained IT checkpoint is evaluated under the shared prompt on the dev set (label `it-base`).
- `it-base` vs `itsft-ep1` on the dev set is the data's effect under one format.
- `itsft-ep1` on AIME 2026 vs the 49.0 IT reference is the headline answer, confounded with format. `it-base` tells how much
  of any drop the prompt alone causes.

Known risk: under the shared prompt the untrained IT model may never emit `<eos>`, since it ends turns with `<turn|>`. Then
`it-base` truncates at 16k and scores low. That itself says the format matters, and it raises `it-base`'s eval cost (below).
If the results are ambiguous, the follow-up is the chat-template arm.

## 3. Length and recipe

Recipe `sft/recipe-itsft.json`. The worker, batch checks and packing are those of the packed 60K trial.

| Setting | Value |
|---|---|
| Data | The 26K file `1b22ce843fa4…/sft/train.jsonl`: SHA-256 `2ff054a6…`, 25,909 rows, file order, MaxText shuffling off |
| Rows | Packed rows of up to 17,408 tokens, 32 per update (validated packing; user 2026-11-29: "yes use packing") |
| Updates | **267**: about 0.8–0.87 of an epoch, roughly 21–22.5K examples |
| LR | **1e-5** peak, cosine, 3% warmup (8 updates), final fraction 0.1 |
| Precision | fp32 weights, bf16 compute and first moment |
| AdamW | b1 0.9, b2 0.95, eps 1e-8, wd 0; clipping 1.0 |
| Checkpoints | Every 20 updates (keep 2), plus update 267 (kept) |
| Output | `gs://rebecca_east5/gemma4-e4b-openr1-sftrl/sft-it/itsft26k-fp32w-cos1e-5-packed/` |
| Placement | One unowned us-east5-a **v5p-32**, the type and layout (fsdp16-pdbs2) the packed trial validated. One host count, so a resume never sees another sharding of the packed rows. Never another type, never a slot of another ACTIVE experiment |

**Why 267 updates.** It is a bound, not a count. A host shard packs into at least ceil(its tokens / 17,408) rows. Counting
only response tokens from the local row index, the smallest shard over 1, 2, 4 and 8 hosts allows 267 updates (8 hosts;
270 on 4). So no host can run out of rows, on any v5p size, without a separate on-host count. Prompts average about 2,980
characters (roughly 700–800 tokens) and are left out of the bound. The true packed-row count is therefore near
10,000–10,500, and the run stops at about 0.8–0.87 of an epoch. That fits "about 1 epoch or less".

**Why 1e-5.** It is the lowest LR in our sweep. On the base model it moved MATH-500 from 10.5 to 26.4 in one epoch, so it
is enough to change behaviour. It is also small next to the 6e-5 that the base needed.

## 4. Evals

| Label | Checkpoint | Where | Protocol |
|---|---|---|---|
| `gemma4-e4b-it-sft26k--it-base` | Converted IT, untrained | Dev unit (manifest) | e4b-hardmath-dev-v1, `ead5488e10ee`: MATH-L5-dev 400 × 4 + AIME-hist-dev 155 × 4, shared prompt, t 0.6, 16k |
| `gemma4-e4b-it-sft26k--itsft-ep1` | Update 267 | Dev unit (manifest) | as above |
| `itsft-ep1` | Update 267 | `gemma4-e4b-it-sft26k-eval` | e4b-openr1-math-benchmarks-v1, `062355133fcc` @ c2eeacf: **AIME 2026** n=16, MATH-500 n=4, GSM8K-Platinum n=1, shared prompt, t 0.6, **16k** |

- **Dev labels.** The controller rewrites `runs/gemma4-e4b-it-sft26k/checkpoints.json` on every save. `it-base` is marked
  saved once the prep record is accepted, `itsft-ep1` once the run is DONE.
- **`dev_eval.py` change.**
  - `gemma4-e4b-it-sft26k` is added to `MANIFEST_EXPERIMENTS`.
  - Exactly one MaxText base-items path, the converted IT one, is accepted next to the usual `…/model_params` checkpoints.
    `eval/convert.py` already accepts base items.
  - It takes effect only when the dev unit restarts. Its queue puts baselines first, then manifest labels in list order,
    so these two run after the 10 validation labels.
- **Headline eval.** It reuses `controller/eval_60k.py` with this experiment's identity, its own clone and units. It waits
  until the run is DONE. With only the finalist (one training checkpoint), the finalist is `itsft-ep1`.
- **Comparisons.**
  - IT reference: 49.0 ± 8.2 (chat template, 16k, t 0.6) and 48.5 (chat template, 32k, t 1.0).
  - Base-SFT best: 2.5 / 1.3 clean on AIME 2026, 50.7 on MATH-500.
  - Report AIME 2026 clean too (without `aime26-01`, which is verbatim in the 26K set).
- **Optional, not in the estimate.** `it-base` under the headline protocol: about 12–16 chip-hours. It measures the
  format effect on AIME 2026 directly.

## 5. Chip-hour estimate

These numbers come from measured runs:

- The packed 60K epoch: 18,016 packed rows in 1.45 h on a v5p-32, 16 chips.
- One headline eval of a base-SFT checkpoint: 1.4 h on a v5p-32, including setup.
- The dev design's figure of 14–16 chip-hours per long-generating checkpoint.

| Step | Chip-hours |
|---|---|
| Claim, setup, stage | ~3 |
| IT preparation on the held v5p-32: download 16 GB, convert, round trip (~35 min) | ~9 |
| Training: 8,544 packed rows at the 60K trial's rate (~12,400 rows/h on 16 chips) | ~11–13 |
| Dev eval, `it-base` | ~8–16 (low if it stops near its native 4.8k tokens, high if it never emits `<eos>`) |
| Dev eval, `itsft-ep1` | ~10–16 |
| Headline eval, `itsft-ep1` | ~12–20 |
| **Total** | **about 55–80, most likely ~70** |

- One spot preemption during training adds about 3–5: resume from the last 20-update checkpoint, plus a new setup.
- A preemption during preparation repeats it. A preemption inside the ~15-minute conversion window holds the run for a person (lock plus partial output).

## Launch (after the user's go)

1. `~/.venvs/jobman-v4/bin/python controller/itsft.py train register` and `… eval register`.
2. Install and start `controller/gemma4-e4b-it-sft26k.service` and `controller/gemma4-e4b-it-sft26k-eval.service`.
3. Restart `gemma4-e4b-hardmath-dev.service` so it reads the new manifest list. Its state survives a restart.
4. In `harness/experiments.json`, set `expect_running` to true for both entries. Mark plan item `it-sft26k` running.

## Dev results (2026-11-30, orchestrator)

Protocol e4b-hardmath-dev-v1 (`ead5488e10ee`), 4 samples per problem, accuracy ± SE over problems.

| Label | MATH-L5-dev | AIME-hist-dev | Format valid | Truncated (L5 / AIME) | Mean tokens (L5 / AIME) |
|---|---|---|---|---|---|
| `it-base` (IT @ ee0ef60, converted, update 0) | 84.8 ± 1.5 (1357/1600) | 28.9 ± 3.2 (179/620) | 0.0 | 59.8% / 69.4% | 10.6K / 12.6K |
| 26K base SFT cosine 6e-5 ep3 (reference) | 24.8 ± 1.6 | 2.1 ± 0.8 | 64.4% / 39.4% | 35.3% / 60.6% | 10.8K / 14.5K |
| `itsft-ep1` | running | | | | |

`it-base` checkpoint: `gs://rebecca_east5/afterpretraining/gemma4-e4b/it-maxtext-ee0ef602/0/items`. The IT model never
emits `<eos>` under the shared prompt (1,386 of 2,220 samples end without it; 813 have no `<answer>` block after
`</think>`; 21 never close `</think>`), so format validity is 0. A high accuracy beside a high truncated share suggests
samples answer and then run on to the 16k cap, but that is not verified: how many truncated samples had already
answered correctly is not counted. Accuracy comes from the grader's answer extraction.

## Not verified

- The IT conversion and the round trip have not run. Their first run is the prep step.
- That the IT text config and vocabulary equal the base's is expected (same model family), not checked. The prep step
  holds the run if they differ.
- The training rate on the 26K rows is taken from the 60K packed trial.
- The 0.8–0.87 epoch fraction rests on a prompt-token estimate from character counts.
- How E4B-it behaves under the shared prompt (`<eos>` vs `<turn|>`) is unknown.
- Known limits of inherited code (`supervisor.py`), not changed here:
  - An out-of-memory failure logs a fallback layout that `itsft.py` never uses. The retry stays on `fsdp16-pdbs2`, up to the
    supervisor's per-slice failure limit.
  - Two crash windows remain: setup dispatch, and a partial multi-host training dispatch.
- Orbax may write `_CHECKPOINT_METADATA` before its final commit. A preemption at that moment would make retries fail the
  round trip three times, then hold the run. Nothing would train on a bad checkpoint.
