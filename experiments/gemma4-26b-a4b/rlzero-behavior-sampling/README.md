# Gemma 4 26B-A4B · RL-Zero step 233 (KL-off r1 and KL-on) · behavior sampling on the repo fork

User, 2026-10-23 (relayed by the digest session, then their own choices): last time's full evaluation for the KL-off
checkpoint. Choices: "Fork, re-run KL-on too"; "Greedy first, then sampling, then KL".

- **Jobman experiment:** `gemma4-rlzero-behavior-sampling-20261023`. Unit: `gemma4-rlzero-behavior-sampling.service`.
  Run dir: `/home/rebecca/gemma4-rlzero-behavior-sampling-20261023`.
- **Protocol (`eval/manifest-v1.json`):** behavior sampling v6 of `gemma4-behavior-sampling-east5-20261009`, unchanged in
  method and inputs. 8 samples per question at T=1 over the full softmax, seeds 0-7, key
  `fold_in(fold_in(PRNGKey(seed), uid), t)`. The fixed 200 GSM8K + 200 MATH-500 subset (`eval/subset.json`, verbatim).
  Keys `gsm8k_rl`, `math500_rl`, `gsm8k`, `math500`; 6,144 new tokens; stops [1, 106]. Per-token chosen log-prob, entropy
  and stop probability. Prompt hashes equal the v6 run's for all four keys.
- **Code:** the v6 sampling patch is a fork module now (`third_party/maxtext/src/maxtext/inference/behavior_sampling.py`,
  fork commit on `sft-rl/gemma4-behavior-sampling`). Its code is identical to the patch apart from the version label. The
  per-placement greedy on/off A/B check and the per-job range and sanity checks are kept.
- **Checkpoints:** `rl0b0_233` = KL-off r1 actor/233 (first). `rl0_233` = KL-on s233, from the user-approved us-east5
  copy of 2026-10-15. Both are sampled on this code, so the table compares like with like. The v6 (old-runtime) KL-on
  summaries are kept in the manifest for disclosure.
- **Capacity:** shared us-east5 pool, run `SAMP`, right after the greedy eval (`EVAL`). It never stops running work.
- **Outputs:** per job `results/<label>/jobs/*.{raw,scored}.jsonl, .npz, .meta.json`. npz files are uploaded create-once
  to `gs://rebecca_east5/afterpretraining/evaluations/gemma4-rlzero-behavior-sampling-20261023/<manifest12>/arrays/`.
- **Next:** the base-scorer KL run reads these samples (separate experiment).
