# Qwen3.5-4B-Base · DeepScaleR · RL-zero GRPO

**Status (2026-10-09 08:05 UTC):** waiting for us-east5 v6e-32 capacity; no optimizer step yet.
Parity passed (MaxText vs HF transformers, mean |Δ log p| 0.0024 over 1,050 tokens). Step-0 rollouts ran on all
8 hosts with correct prompts, stopping and scoring. Attempts so far: MRoPE positions in vLLM (fixed), trainer OOM
under data 8 × tensor 4 (now FSDP 8 × tensor 4), a stale kept batch (fixed); then all four us-east5-b spot
v6e-32s were reclaimed. The supervisor resumes automatically when a candidate slot is READY.

Requested 2026-10-09: an RL-zero run of `Qwen/Qwen3.5-4B-Base` on DeepScaleR, following the GRPO setup of
arXiv 2609.13443 ("Learning to Solve Hard Problems in RL for LLMs by Never Giving Up", Section 5, Appendix D.2,
Table 5). The user chose the paper's GRPO baseline (no NGU) and synchronous rollouts.

- Jobman experiment: `qwen35-4b-base-deepscaler-grpo-20261009`, resource `us-east5-v6e32-five-20260914:4` (v6e-32, us-east5-b).
- Protocol: [`worker/protocol.json`](worker/protocol.json), written by [`make_protocol.py`](make_protocol.py); its hash is the checkpoint lineage key.

## Recipe

| Setting | Value | Source |
|---|---|---|
| Data | `mnoukhov/deepscaler-10k-rlvr@15ed42d`, 10k prompts, shuffled once with seed 1 | paper |
| Prompts × completions per step | 8 × 16 = 128 | Table 5 |
| Steps | 1,000 | Table 5 |
| Loss | clipped surrogate, clip 0.2 / 0.272, KL 0, centered advantages (no std division) | Table 5 |
| Optimizer | AdamW, lr 1e-6 constant, no weight decay, FP32 master weights and moments | Table 5 (lr); constant schedule inherited from the Qwen3-4B run |
| Lengths | 2,048 prompt, 8,192 response tokens | Table 5 |
| Sampling | temperature 1, top_p 1, model EOS only | Table 5 |
| Truncation | no non-stop penalty, truncated completions not masked | Table 5 |
| Prompt | `<|im_start|>user …\n\nPlease reason step by step, and put your final answer within \boxed{}<|im_end|>` | reference base generator |
| Reward | binary, open-instruct MathVerifier (boxed, Minerva, last LaTeX, fallback) | reference code `96e70fd0` |

Deviations from the paper, all as in the Qwen3-4B-Base run of this recipe (`qwen3-4b-base-deepscaler-sync-grpo-20260917`):
synchronous rollouts instead of 4 async steps; groups with all-correct or all-wrong completions are skipped
and the next prompt drawn until 8 mixed groups fill a batch; truncated importance sampling (cap 2) for the
vLLM/trainer probability mismatch, with per-update guards on that mismatch.

## Model port

MaxText had only the MoE Qwen3.5 models. The fork commit `qwen3.5: support the dense Qwen3.5-4B text decoder`
(`third_party/maxtext`, branch `sft-rl/qwen35-dense`) adds a dense SwiGLU MLP to `Qwen3_5DecoderLayer`, the
`qwen3.5-4b` config, and dense/tied-embedding checkpoint conversion. Rollouts use the same MaxText model
inside vLLM (the fork's adapter already handles the Gated DeltaNet cache, FP32 recurrent state).

## Running

`supervisor.py` runs as the controller user unit `qwen35-grpo-supervisor.service`: Jobman heartbeats with the
measured optimizer step, W&B sync every 10 minutes, and automatic recovery from the latest durable checkpoint
(restaging first if Jobman replaced the TPU). Status: `/home/rebecca/qwen35-4b-deepscaler-grpo-20261009/supervisor-status.json`.

`launch.py stage | setup | convert | parity | start | status | stop | sync-wandb` from the controller.
Hosts keep code under `/home/rebecca/qwen35-grpo/src/<bundle>` and run state under `/home/rebecca/qwen35-grpo/run`.
Each optimizer step runs a rollout phase (one tensor-4 vLLM engine per host) then an update phase
(FSDP 8 × tensor 4 across the slice), coordinated by `worker/broker.py` on host 0.

Checkpoints: per-step full-state handoffs in host tmpfs; durable full state (~57 GB) to
`gs://rebecca_east5/qwen35-deepscaler-grpo/<run_id>/step-XXXXX` every 2 steps (~17 min at the Qwen3-4B pace) and at the end, keeping the newest 2
plus every 50th. Nothing is ever published to Hugging Face (user instruction, 2026-10-09). W&B (`yec01764/qwen35-deepscaler-grpo`) logs offline on host 0 and is synced from the controller.
