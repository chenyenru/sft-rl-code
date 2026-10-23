# Gemma 4 26B-A4B · RL-Zero step 233 (KL-off r1 and KL-on) · base-scorer KL on the repo fork

User, 2026-10-23: last time's full evaluation for the KL-off checkpoint ("Greedy first, then sampling, then KL").

- **Jobman experiment:** `gemma4-rlzero-behavior-scoring-20261023`. Unit: `gemma4-rlzero-behavior-scoring.service`.
  Run dir: `/home/rebecca/gemma4-rlzero-behavior-scoring-20261023`.
- **Method (`eval/manifest-v1.json`):** the tier-2 scoring of `gemma4-behavior-scoring-east5-20261016`. The base model
  teacher-forces each sample (prompt + completion + stop token) through `MaxEngine.prefill(return_prompt_logp=True)`,
  with length buckets 1,024–8,192, all compiled up front. KL(generator ‖ base) = mean(log p_gen − log p_base) on the
  generator's own samples, reported per token, per sample, and split by correct/incorrect and stopped/truncated.
- **Sets:** the fork samples of `rl0b0_233` (KL-off) and `rl0_233` (KL-on), 4 keys each. A set becomes scorable when
  its sampling stream is final. Also the base model's own v6 samples (`v6base.gsm8k`, `v6base.math500`).
- **Self-check gate:** the first job scores the base's own 8 samples of GSM8K question 9. It must reproduce their saved
  log-probs (mean |diff| ≤ 0.05 nats/token, corr ≥ 0.99) before any other set runs.
- **Floor:** the base scoring its own v6 samples. Those samples come from the old runtime, so the floor includes
  cross-code numerics and is an upper bound on the same-code floor.
- **Capacity:** us-east5 pool run `KL`, after `EVAL` and `SAMP`. Per-host parts (4 chips, decode batch 2), canary first.
