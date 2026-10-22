# Gemma 4 26B-A4B base · PostTraining9.8k math SFT (618 updates)

Requested 2026-10-20: retry the PostTraining9.8k SFT, this time with Gemma 4, and design it so the result shows
whether SFT helps. The earlier Gemma-3 1B runs moved the 445-question held-out score from 1 to 2. Their leading
suspect is the update count: 8 × 32K packed rows per update gave only about 50 updates.

User choices (2026-10-20):
- model `google/gemma-4-26B-A4B`, starting from the base (PT) checkpoint;
- batch 32, learning rate 1e-5, 2 epochs, which is 618 updates;
- eval on the 445 held-out questions (greedy, 8192 new tokens) plus AIME 2024+2025 (16384).

- Jobman experiment: `gemma4-26b-a4b-posttraining98k-sft-20261020`.
- Supervisor: `gemma4-pt98k-sft-supervisor.service`.
- Run dir: `/home/rebecca/gemma4-posttraining98k-sft-20261020`.
- W&B: `yec01764/gemma4-posttraining98k-sft`, run `gemma4-26b-a4b-pt98k-sft-r1`.
- Recipe: [`recipe.json`](recipe.json).
- Data manifest: [`data-manifest.json`](data-manifest.json).
- Eval protocol: [`eval/manifest-v1.json`](eval/manifest-v1.json).

| Setting | Value |
|---|---|
| Data | `dureduck/PostTraining9.8k` @e714a7fe, parquet sha256 944e5d13…. 9,888 rows → `train.jsonl` (question, answer), sha256 f033156e…. Target `<think>…</think>\n\boxed{}` |
| Gemma 4 lengths | Rendered prompt + completion (MaxText's SFT path): median 574, p99 2,356, max 8,191 tokens. 183 rows exceed 2K, 2 exceed 4K, 1 exceeds 6K |
| Sequence | 8192, no packing, completion-only loss; no row is truncated |
| Batch | 32 rows per update = 2 microbatches of 16, averaged with optax.MultiSteps (gradient mean) |
| Updates | 309 per epoch × 2 epochs (seed-42 then seed-43 full shuffles) = **618** |
| Tokens per update | ~21.5K real (~18.8K completion), 262,144 padded. The old recipe used ~262K real tokens per update for ~50 updates |
| Optimizer | AdamW: b1 0.9, b2 0.95, eps 1e-8, weight decay 0.1. Clip global norm 1.0 inside MultiSteps. LR 1e-5, cosine, 5% warmup, final 10% |
| Precision | bf16 compute, weights and first moment |
| Checkpoints | Every 103 updates (103, 206, 309 = 1 epoch, 412, 515, 618). Each is the full state (~200 GB) in `gs://rebecca_east5/gemma4-posttraining98k-sft/gemma4-26b-a4b-pt98k-sft-r1/checkpoints/` |
| Layouts | v5p-64 or v6e-32: fsdp16 × tp2, per-device batch 0.5. v5p-32: fsdp16, per-device batch 1. All give one 8192-token row per fsdp shard and are us-east5 only |

## Why these layouts

- **v6e-16 is excluded.** The GSM8K cot6144 SFT on v6e-16 needed 31.96 GB of 31.25 GB HBM at 6144 tokens and fit only with a model-donation patch. 8192 tokens would not fit.
- **2-host slices (v5p-16) are excluded.** MaxText concatenates the two shuffled epochs into a stream with 2 shards. With 1 or 2 data-loading hosts, `split_dataset_by_node` assigns whole shards, so each host would read a different epoch.
  - With 3 or more hosts, the split is round-robin. Every microbatch is then the same 16 rows of the global order on every layout.
  - `tests/test_data_order.py` simulates this with datasets 5.0.1. `worker/run_train.py` refuses fewer than 3 loading hosts.

## Capacity

The supervisor takes only us-east5 slots that are READY and healthy, have no board or central reservation for another experiment, have no active Jobman claim, and have idle chips. The active RL runs keep their capacity. Nothing is staged to other regions.

## Recovery

- The trainer counts microbatches. A restart restores model, optimizer and MultiSteps state from the newest bucket checkpoint and skips the microbatches already consumed.
- The supervisor stops, closes the claim and claims again when hosts fail, logs go stale for 30 minutes, or the slice is lost.
- Failures without progress are counted per TPU instance. A checkpoint is marked restore-verified only when an attempt that restored it then measures a later optimizer step.

## Evaluation

[`eval/manifest-v1.json`](eval/manifest-v1.json) fixes the protocol before any inference:

- **Checkpoints:** base step 0 and SFT updates 103, 309 and 618.
- **Prompt:** zero-shot, training chat template, question verbatim.
- **Decoding:** greedy. 8192 new tokens for held-out, 16384 for AIME. Stop on `<turn|>` or `<eos>`.
- **Graders:** primary is `answers.py` (as every earlier held-out-445 number). Secondary is strict Math-Verify.
- **Comparison:** paired McNemar against step 0.
- **Diagnostics:** truncation, repetition, language mixing and stray braces.

## Evaluation runner (branch `gemma4-posttraining98k-sft-eval`)

[`eval/manifest-v2.json`](eval/manifest-v2.json) keeps the v1 protocol unchanged and pins the evaluator: code revision,
file hashes, MaxText/tunix commits, engine settings and the rendered-prompt hash.

[`eval/manifest-v3.json`](eval/manifest-v3.json) is in force. It is v2 with one disclosed change: where the SFT checkpoints
for updates 103 and 309 come from.
- tunix's default keep-latest-3 retention deleted the production run's `checkpoints/206`, `/412` and `/618`.
- The user chose to regenerate them. The `regen309` run repeats the identical training and stops at update 309.
- Update 103 is now `gemma4-26b-a4b-pt98k-sft-r1-regen309/checkpoints/206`, and update 309 is `.../checkpoints/618`.
- Update 618 is still the production run's `r1/checkpoints/1236`.
- A checkpoint is used only once its `_CHECKPOINT_METADATA` has a `commit_timestamp_nsecs`. Orbax writes that file when a
  save starts, so its presence alone does not mean the save finished.

[`eval/manifest-v4.json`](eval/manifest-v4.json) supersedes v3. It changes no protocol, only decode batches and logging,
both disclosed in `layout_change_v4`.
- **Why:** the first v3 placement, on the us-east5 v5p-64, ran out of memory at its first decode step with batch 32 ×
  9,216 positions. That is 1.125× the KV load earlier evals proved to fit.
- **Rule now:** decode batch × max_target_length stays at or below each mesh's validated load for held-out.
  - That means batch 16 on the v5p-64, 8 on the v5p-32 and 4 on the v5p-16 and v6e-8.
- **AIME exception:** it needs 1.06× the validated load on every mesh, which is the smallest batch fsdp × ep allows. It
  runs under the OOM guard.
- **Logging:** the runner records HBM use after init and after every job.
- **Excluded:** v6e-16 and v6e-32 (v5 adds v6e-32 back, guarded).

[`eval/manifest-v5.json`](eval/manifest-v5.json) is in force. It is v4 plus a guarded v6e-32 layout, disclosed in
`layout_change_v5`. The user chose this ("v6e-32s + adapt the eval"); three us-east5-b v6e-32s are planned.
- **Why the old layouts failed:** with tp2, a v6e-32 needs decode batch ≥ 16. With the KV cache replicated over batch,
  that ran out of memory.
- **Fix:** fork commit e1ffe26d adds `inference_kv_cache_batch_axes`. It shards the decode-state cache on batch over the
  decode-batch axes, 16 ways.
  - It is off by default, so the other layouts are unchanged.
  - CPU check on a 32-device ep4/tp2/fsdp4 mesh: outputs identical to the replicated cache (40/40), and per-device cache
    16× smaller.
- **v6e-32 layout:** ep4/tp2/fsdp4 with decode batch 32, for both held-out and AIME.
- **Guard:** the first v6e-32 placement runs the layout probe before any of its jobs count.

[`eval/manifest-v6.json`](eval/manifest-v6.json) is in force. It is v5 plus a disclosed post-hoc sensitivity score
(`sensitivity_analysis`), at the user's choice on 2026-10-21.
- **Why:** the base model often answers, then opens a fake next user turn (`\n<|turn>user\n` plus the question again).
  The fixed stops [106, 1] leave that repeated question in the scored text.
- **Rule:** each completion is cut before its first `<|turn>` (id 105), decoded from the recorded tokens and graded with
  both graders exactly as before. Nothing is regenerated.
- **Reporting:** the pre-registered scores stay primary. The turn-cut scores appear next to them for every checkpoint
  and dataset, and `results/comparison.json` holds McNemar vs step 0 under both scorings.
- **Base held-out 0–15:** 8 of 16 completions contain `<|turn>`. Strict goes 6 → 9 under the cut, and primary stays 6.

[`eval/manifest-v7.json`](eval/manifest-v7.json) is in force. It is v6 plus MaxText fork db29bf3a, disclosed in
`layout_change_v7`; generation is unchanged.
- **First problem:** the v6e-32 probe ran out of memory while loading the model. `from_pretrained` built its decode-batch
  KV cache replicated over batch: 30.97 GB per chip, plus 1.47 GB of params.
- **Second problem:** MaxEngine also kept an eager, unsharded decode-batch cache on device 0. So chip 0 held params +
  3 × cache on every topology, which matches the measured 17.5 GB on v6e-8 and 48.1 GB on v5p-64.
- **Fix:** both are fixed. The v6e-32 guard is re-armed with the same probe and pass rule.

[`eval/manifest-v8.json`](eval/manifest-v8.json) is in force. It adds a same-hardware control for the v6e-32; the
probe outcome is in `probe_outcome_v7`.
- **Memory:** fine. The v7 v6e-32 used 3.6 GB of 31.2 GB after init.
- **Probe:** it failed the pre-agreed rule. The first 32 tokens matched the v5p-64 outputs on 12 of 16 questions, and 14
  were needed.
- **Why that looks like hardware:** 4 outputs are identical over all 8,192 tokens. Two divergences start at the first
  token, which comes from prefill, and prefill is not touched by the cache change. That points to v6e-vs-v5p numerics.
- **Control (user's choice):** the next v6e-32 re-runs the probe questions with the cache unsplit at batch 16.
  - Compared with the split-cache probe on the same hardware, it decides under the same rule.
  - Compared with the v5p-64 reference, it is disclosed. Only the hardware differs there.

Rows written under v4–v7 stay valid (`compatible_manifests`). The in-force manifest's sha256 goes into every
result, the bucket path and each W&B run's config.

- Jobman experiment: `gemma4-26b-a4b-posttraining98k-sft-eval-20261020`.
- Supervisor: `gemma4-pt98k-eval-supervisor.service` ([`eval/supervisor.py`](eval/supervisor.py)), run from the worktree
  `/home/rebecca/repo/sft-rl-code-gemma4-pt98k-eval`. It refuses to start when any pinned file differs from manifest v2.
- Run dir: `/home/rebecca/gemma4-posttraining98k-sft-20261020/eval`. Status is in `supervisor-status.json`, results in
  `results/<label>/`, and the McNemar comparison in `results/comparison.json`.
- W&B: `yec01764/gemma4-posttraining98k-sft`, one run per checkpoint (`gemma4-pt98k-eval-<label>-<manifest sha8>`),
  logged from the controller.

How it runs:
- **Engine.** MaxText `OfflineEngine` from this repo's fork, `sft-rl/gemma4-eval` (d1e1677e plus two commits). It loads
  checkpoints directly with `load_parameters_path`: the base items, or `checkpoints/<trainer step>/model_params` for SFT.
  - 3e8bd038: the Gemma 4 sliding-window decode-cache fix that every earlier OfflineEngine eval ran with (without it,
    cached decoding drifts from full-prefix inference).
  - b008867c: opt-in synchronous detokenization, so multi-host slices schedule identically.
- **Runtime.** The SFT host recipe plus JetStream 29329e8e, with tensorflow/tensorflow-text pinned to 2.20.0/2.20.1.
  The lowest-resolved tensorflow-text 2.21.0 wheel fails to load.
- **Prompts.** Rendered and tokenized on the controller (`eval/protocol.py`). The TPU runner re-tokenizes every prompt
  and refuses any difference.
- **Scoring.** On the controller (`eval/score.py`): answers.py (primary), strict Math-Verify (secondary), the AIME
  integer check and every manifest diagnostic.
- **Inspection gate.** For each checkpoint, held-out questions 0–15 run alone first. `results/<label>/inspection.md`
  shows prompts, completions, stops and extraction.
  - The automatic checks cover rendering, slicing at the stop, finish reasons and scorer consistency.
  - Base step 0 also needs a reviewer to write `results/base-step0/inspection-approved.json`.
  - No SFT checkpoint work starts before that approval, because the reviewed base inspection is what validates the
    pipeline.
- **Capacity.** Only us-east5 v6e-8, v6e-16 (held-out only), v5p-16, v5p-32 or v5p-64 slots that are READY, have no
  reservation or claim and have idle chips.
  - v5p-32/v5p-64 are left alone while the SFT run waits for capacity.
  - v6e-32 (manifest v4) shards the KV cache on batch. Its first placement re-runs base step 0's held-out 0–15 as a
    probe; the layout counts only after the probe matches the validated outputs, and is disabled if it fails before
    producing outputs.
  - At most one placement per accelerator type for each checkpoint and budget class. A placement with nothing to do
    closes its claim.
- **Pausing.** Setting the Jobman lifecycle to PAUSED stops every placement at once, without counting a failure.
  - Claims are released and the open job returns to the queue. Collected jobs are kept.
  - Setting it back to ACTIVE resumes.
- **Checkpoints.** SFT checkpoints are queued as the SFT run writes them (updates 103, 309, 618). They are detected
  with direct metadata reads.

Nothing is published to Hugging Face.

## Evaluation results (final, 2026-10-22, manifest v8 `8fcdaccd`)

Zero-shot greedy decoding with the training chat template. Budgets: 8,192 new tokens for held-out and 16,384 for AIME.
Primary = answers.py and strict = Math-Verify, both as pre-registered. Cut = the disclosed post-hoc sensitivity score, with
each output cut before its first `<|turn>` (user decision, 2026-10-21).

| Checkpoint | Held-out 445: primary / strict | Cut: primary / strict | AIME 2024 | AIME 2025 | Held-out truncated | Format OK | Median tokens |
|---|---|---|---|---|---|---|---|
| base step 0 | 43 / 52 | 46 / 63 | 0/30 | 0/30 | 233 | 0 | 8,192 |
| SFT update 103 | 131 / 128 | 131 / 128 | 1/30 | 0/30 | 22 | 423 | 537 |
| SFT update 309 | 140 / 137 | 140 / 137 | 2/30 | 0/30 | 24 | 419 | 523 |
| SFT update 618 | 140 / 136 | 140 / 136 | 1/30 | 0/30 | 22 | 422 | 527 |

The AIME integer check agrees with both graders on every checkpoint. No checkpoint shows language mixing. Only the base
has stray braces after its final box (51 held-out outputs).

Paired exact McNemar test against step 0 on held-out. b = questions only the base got right; c = only the SFT checkpoint.

| Checkpoint | Primary | Strict | Cut, primary | Cut, strict |
|---|---|---|---|---|
| update 103 | b=11, c=99, p=7.4e-19 | b=12, c=88, p=1.9e-15 | b=13, c=98, p=2.7e-17 | b=14, c=79, p=3.6e-12 |
| update 309 | b=10, c=107, p=1.2e-21 | b=16, c=101, p=2.9e-16 | b=11, c=105, p=2.1e-20 | b=17, c=91, p=2.1e-13 |
| update 618 | b=7, c=104, p=2.8e-23 | b=11, c=95, p=7.7e-18 | b=7, c=101, p=1.8e-22 | b=11, c=84, p=4.5e-15 |

How to read this:
- **Held-out:** SFT helps strongly from update 103 on, and flattens between update 309 and 618.
- **AIME:** SFT does not help (at most 2 of 60).
- **Base failure mode:** the base mostly fails by looping until it runs out of tokens. It also often opens a fake next user
  turn, which the turn-cut sensitivity score accounts for.

Disclosures:
- **Hardware mix.** Rows came from v5p-64 (decode batch 16), v6e-32 (batch 32, KV cache sharded on batch) and v6e-8 (batch 4).
  - On the same 16 questions, v5p and v6e agreed on the first 32 tokens for 12/16 and were identical for 7/16. These are near-tie flips.
  - Each job's accelerator is recorded in `jobs/*.meta.json`.
- **Checkpoint provenance.** Updates 103 and 309 come from the regenerated, identical `r1-regen309` run (manifest v3).

Artifacts:
- `/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/results/<label>/{summary.json,generations.jsonl,inspection.*}` and
  `results/comparison.json`, mirrored in `gs://rebecca_east5/gemma4-posttraining98k-sft/eval/8fcdaccdb13f/`.
- W&B runs `gemma4-pt98k-eval-base-step0-5d684671` and `gemma4-pt98k-eval-sft-update{103,309,618}-8fcdaccd`.
