# Gemma 4 26B-A4B · KL-off RL-Zero (beta=0) r1 step 233 · GSM8K held-out eval

User, 2026-10-23: "do we have gsm8k held out results of rl-zero (KL penalty off) run" → "yes. i want you to put that
evaluation finishing as the top priotity".

- **Jobman experiment:** `gemma4-rlzero-beta0-gsm8k-eval-20261023`. Unit: `gemma4-rlzero-beta0-gsm8k-eval.service`
  (`eval/gemma4-rlzero-beta0-gsm8k-eval.service`). Run dir: `/home/rebecca/gemma4-rlzero-beta0-gsm8k-eval-20261023`
  (`supervisor-status.json`, `results/`).
- **Checkpoint:** r1 `actor/233` in `gs://rebecca_east5` (training experiment
  `gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016`). fp32 master weights evaluated in bf16. The GRPO actor nests
  the model under `base`; the MaxText fork commit `ed523ada` (branch `sft-rl/gemma4-eval-subtree`) adds
  `load_parameters_subtree` for that.
- **Protocol (`eval/manifest-v1.json`):** that of the KL-on RL-Zero step-233 evals. GSM8K test 1,319, zero-shot SFT
  chat template (sha `6dff0dcb`), greedy decoding, 6,144 new tokens, 2,048 prefill, stops `<turn|>`/`<eos>`, bf16,
  numeric exact match (`score.numeric`, copied verbatim). Two prompt variants: `gsm8k-rlprompt` (the RL training system
  prompt, run first) and `gsm8k-standard` (the plain question). The standard prompts reproduce the KL-on eval's recorded
  prompt hash `fd48d50d`.
- **Comparison:** KL-on step 233 scored 1160/1319 with the RL prompt (14 truncated). Its standard-prompt eval was paused
  at 209/1319 (114 correct, 75 truncated), so it is not a full-set number. The code base is different (this repo's fork
  vs the cc79eb8b runtime) and so is the hardware; the KL-on per-question outputs stay in us-central1, so the
  comparison is on counts.
- **Capacity:** top of the shared us-east5 pool (`pt98k-rlvr-20261020/pool.json`, run `EVAL`). The eval takes the next
  free pool slice before the other pool runs, and never stops running work. It also uses the us-east5 v6e-8s assigned
  to this experiment. Layouts: the PostTraining9.8k eval meshes, each with a fallback batch after an OOM.
- **Preflight:** `pytest eval/tests` with the supervisor venv.
