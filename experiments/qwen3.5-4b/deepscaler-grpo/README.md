# Qwen3.5-4B-Base · DeepScaleR · RL-zero GRPO

**Status (2026-10-09 21:45 UTC):** optimizer step 4 (durable `gs://rebecca_east5/qwen35-deepscaler-grpo/f0c89a8a7c844bcc981e9a7019802ec8/step-00004`);
waiting for us-east5 capacity. Steps 1-4 ran on v6e-32 at ~12.5 min/step before the spot slices were reclaimed.
At 21:20 the user moved the run to the us-east5-a v5p-64 (`east5-v5p64-extra-20260915:0`), pausing the Gemma4 GRPO
that had just started there; minutes later Google reclaimed that spot slice too (queued resource SUSPENDED). The
resource is reserved for this run in the central `capacity_reservations` (by resource ID, so Jobman's replacement
inherits it), and Gemma4 is active again on other v5p-64 capacity. The supervisor launches on the replacement, or
on any idle candidate v6e-32, automatically.

Requested 2026-10-09: an RL-zero run of `Qwen/Qwen3.5-4B-Base` on DeepScaleR, following the GRPO setup of
arXiv 2609.13443 ("Learning to Solve Hard Problems in RL for LLMs by Never Giving Up", Section 5, Appendix D.2,
Table 5). The user chose the paper's GRPO baseline (no NGU) and synchronous rollouts.

- Jobman experiment: `qwen35-4b-base-deepscaler-grpo-20261009`; candidate slots are the experiment's board assignment (`assigned_resource_ids` in the Jobman control-board registry), read by `launch.resource_candidates()`
  (v5p-64 `east5-v5p64-extra-20260915:0` in us-east5-a first, then the us-east5-b v6e-32 slots).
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
Each optimizer step runs a rollout phase (one tensor-4 vLLM engine per host, two 16-completion groups per engine
batch) then an update phase (FSDP 8 × tensor 4 across the slice), coordinated by `worker/broker.py` on host 0.

Execution layout (`worker/topology.py`), changed 2026-10-09 for speed; the recipe, effective batch (128) and
precision are unchanged, and `protocol.json` lists the previous protocol hash (`299a5af5…`) as a predecessor so
the step-4 checkpoint resumes under the new hash (`5be1b0b4…`):

| | v6e-32 | v5p-64 |
|---|---|---|
| Update microbatch | 8 rows (16 per step) | 32 rows (4 per step; the v6e grad program reserved 13.3 GiB per row, v5p has 95 GiB) |
| Rollout | 2 groups per host engine batch (was 1) | 2 groups per host engine batch |

Groups are still accepted strictly in cursor order, so rollout concurrency changes throughput, not which prompts
are trained on.

Checkpoints: per-step full-state handoffs in host tmpfs; durable full state (~57 GB) to
`gs://rebecca_east5/qwen35-deepscaler-grpo/<run_id>/step-XXXXX` every 2 steps (~25 min at the measured v6e pace; less once the faster layout runs) and at the end, keeping the newest 2
plus every 50th. Nothing is ever published to Hugging Face (user instruction, 2026-10-09). W&B (`yec01764/qwen35-deepscaler-grpo`) logs offline on host 0 and is synced from the controller.

Cross-attempt retention ([`retention.py`](retention.py), supervisor, since 2026-10-16): each restart attempt writes to
a new `<run_id>` folder that the in-run pruning never sees. The supervisor records every attempt's restore point
create-once (`<run-dir>/checkpoint-retention/attempts/<run_id>.json`, mirrored to `<run_id>/RESTORE_POINT.json`)
and, once that attempt's coordinator reports a step past it, marks it verified (`verified/`, `START_VERIFIED.json`).
Each new verification then deletes closed attempts' step folders except the latest two verified checkpoints,
everything newer than the latest verified one, the running attempt's start point and pinned steps
(`deletions.jsonl`, supervisor log). Nothing is deleted with fewer than two verified checkpoints, and a supervisor restart
deletes nothing; `retention.py plan` dry-runs and `retention.py apply` runs a pass by hand. Restore points before
2026-10-16 were backfilled from supervisor logs and launch-state backups (`source` names the evidence).

Trainer compile cache ([`worker/jax_cache_sync.py`](worker/jax_cache_sync.py), since 2026-10-18): each update is a
fresh process, and a `gs://` JAX cache dir cost a HEAD plus a listing per lookup miss (~900 of each per update,
~$0.55/day). Update processes now use the host-local `/home/rebecca/qwen35-grpo/runtime/jax-cache/trainer`. Before
each update, every host reads `gs://rebecca_east5/qwen35-deepscaler-grpo/jax-cache/trainer/MANIFEST.json` and fetches
the entries it lacks by name. After a successful update, worker 0 (the only process JAX writes from) uploads new
entries create-once and compare-and-swaps the manifest. Steady state is one manifest read per host per step, with no
listings or writes; `<run>/jax-cache-sync.json` on each host records the last sync. `launch.py redeploy` (and `start`,
non-fatally) creates the manifest once from the existing objects.
