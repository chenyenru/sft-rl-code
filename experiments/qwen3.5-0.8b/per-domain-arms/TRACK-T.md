# Track T: the Qwen3.5-0.8B text training path (SFT and RL on TPU)

Owner: build track T (2026-12-18). Coordinates with track D (`TRACK-D.md`, `data/`) and track V (`TRACK-V.md`, which
shares the MaxText worktree). Code in `train/`. Status lines at the bottom are updated as milestones land.

## Pieces

| Piece | Where |
|---|---|
| MaxText preset `qwen3.5-0.8b` (24 layers, 18 GDN + 6 gated attention, hidden 1,024, 8 q / 2 KV heads of 256, MLP 3,584, vocab 248,320 tied, partial rotary 0.25), registered wherever `qwen3.5-4b` is | fork worktree `~/repo/maxtext-q35-08b`, branch `qwen35-08b` (local only, not pushed): `983326bc` = the olmicro-proto working tree the OLMicro RL bundle shipped, `006ed84f` = the preset |
| Stage bundle (MaxText at one fork commit via `git archive`, plus the OLMicro bundle's tunix, plugin, pristine MaxText) | `train/build_bundle.sh OUT [COMMIT]`; current: `runs/train-bundle/006ed84f` |
| HF -> MaxText conversion (text decoder only; `model.visual.*` and `mtp.*` skipped; every other tensor used once; the preset's text_config compared field by field with the downloaded `config.json`) | `train/convert_q35.py`, run by `t_host.sh` on the VM, create-once |
| Converted start checkpoint | `rebecca_east5` `qwen35-08b-per-domain/ckpt/qwen3.5-0.8b-2fc06364-unscanned/0/items` (`CONVERTED.json` beside it when the save is complete, `PARITY_PASS.json` when that conversion passed the gate; SFT and RL runs refuse to start without the second) |
| Logit parity gate (MaxText on one chip, fp32 and bf16-compute, vs HF transformers fp32 on CPU, chat-template prompts + replies, one ~3K-token prompt) | `train/parity_q35.py`; gate: fp32 top-1 >= 0.99 and mean KL <= 1e-3; JSON to `qwen35-08b-per-domain/gate/` |
| SFT | `train/sft_data_q35.py` (track D parquet -> JSONL + recipe) -> `train/sft_q35.py` (wraps the E4B/OLMicro `run_sft.py`) |
| RL | `train/rl_entry_q35.py` (wraps the OLMicro label-budget RL entry, staged as `lb_entry.py`) with `recipe_rl.yml`, `process_data_q35.py`, `reward_q35.py` -> `data/graders.py` |
| Host job | `train/t_host.sh` (one systemd unit per claim on the VM) |
| Controller driver (claims through Jobman experiment `qwen35-08b-per-domain-train-20261218`, ACTIVE; one us-east5 v6e-8 at a time; cap inf, wait inf) | `train/driver.py`, registration `train/jobman_register.py` |

## Launching a run

One driver per run, as a user unit (it survives the session; stopping the unit kills the VM work and releases):

```bash
cd experiments/qwen3.5-0.8b/per-domain-arms
systemd-run --user --unit q35t-<RUN> --collect -p KillMode=mixed -p TimeoutStopSec=7200 --working-directory=$PWD \
  /usr/bin/python3 $PWD/train/driver.py $PWD/runs/train/<RUN> --job $PWD/train/jobs/<RUN>.json
```

Job files (`train/jobs/<RUN>.json`; `driver.job_spec` refuses unknown fields):

```json
{"kind": "sft", "run": "q35-math-a1-n2000-lr1e-5-nt", "mode": "nonthinking",
 "data": "qwen35-08b-per-domain/data/math/train/n2000/full.parquet", "lr": 1e-5, "epochs": 3}
{"kind": "rl", "run": "q35-math-a2-n2000-nt", "mode": "nonthinking",
 "data": "qwen35-08b-per-domain/data/math/train/n2000/full.parquet", "lr": 1e-6, "passes": 2, "init": "base"}
{"kind": "rl", "run": "q35-math-a3rl-n2000-nt", "mode": "nonthinking",
 "data": "qwen35-08b-per-domain/data/math/train/n2000/a3_rl.parquet", "lr": 1e-6, "passes": 2,
 "init": "qwen35-08b-per-domain/sft/q35-math-a3sft-n2000-lr1e-5-nt/checkpoints/<FINAL_STEP>/model_params"}
{"kind": "rl", "run": "q35-sql-a2-n2000-nt", "mode": "nonthinking",
 "data": "qwen35-08b-per-domain/data/sql/train/n2000/full.parquet", "lr": 1e-6, "passes": 2, "init": "base",
 "sql_dbs": "qwen35-08b-per-domain/data/sql/dbs"}
```

- `sft_variant` (SFT, non-thinking only; TRAINING-PLAN.md decision 3, user 2026-12-18 "we need to try both"): `final`
  (default) trains on `sft_target_nothink` (the teacher's text after `</think>`), `trace` on `sft_target_nothink_trace`
  (the full reasoning as the visible answer, then the final answer). The run name must contain `-final` / `-trace`
  when the key is set (driver.py checks), e.g. `q35-math-a1-n2000-lr1e-5-nt-trace`; A3's RL `init` names the matching
  variant's SFT run. Math and Charts & OCR run both; SQL (answer-only) has one target.
- `data` is a path inside `rebecca_east5`; the arm part is the file (`full` = A1 and A2, `a3_sft` / `a3_rl` = A3's
  halves). Every row of the file is used.
- SFT: 64 rows per update, `epochs` (default 3) with a fresh permutation per epoch (recipe `epochs_in_file`), LR cosine
  with 3% warmup to 0.1, Adam 0.9/0.95, clip 1.0, fp32 master weights, bf16 compute, full remat, no packing. Rows are
  padded to the longest row (rounded up to 512; limit 4,096 + 8,192). Checkpoints every 10 updates (one kept for resume)
  plus every epoch end (kept): `qwen35-08b-per-domain/sft/<RUN>/checkpoints/<update x MPU>/`, MPU = 4 microbatches per
  update on v6e-8, so epoch ends of a 2,000-row run (31 updates per epoch) are steps 124, 248, 372.
- RL: DAPO + Dr.GRPO, no KL, clip 0.2/0.272, 32 prompts x 8, LR 1e-6 constant, T 1.0 / top-p 1.0, dynamic sampling
  (16 extra prompts, at most 4 rounds), overlong filtering, `passes` (default 2) x N // 32 steps: the host writes the
  N rows `passes` times into one file and trains one epoch over it, so every row is drawn `passes` times (MaxText's own
  epochs would leave the same N mod 32 rows out of every pass). Prompt cap = longest
  prompt rounded up to 256 (at least 512); response cap 8,192. Checkpoints every 5 steps (2 kept) at
  `qwen35-08b-per-domain/rl/<RUN>/checkpoints/actor/<step>/`; weights of every 20th and 50th step pinned to
  `qwen35-08b-per-domain/rl-eval-pins/<RUN>/<step>/`; per-step metrics in `qwen35-08b-per-domain/rl/<RUN>/metrics/`.
  W&B online when the VM can read the key object in the bucket (the OLMicro pattern), else offline.
- A relaunch with the same run name resumes; a run whose final checkpoint is committed is not trained again. Each run
  prefix holds a create-only `JOB.json` (recipe / data sha256, mode, LR, init); a run name reused for another job stops.
- The SFT completion is the target text as written (sft_q35.py patches MaxText's prompt/completion split, which decodes
  a joint tokenization and would move a token where a thinking prompt's `\n` meets an answer-only target's
  `\n</think>`); prompt and target are tokenized apart, as vLLM sees them.
- Register each run in `harness/experiments.json` and journal it (`python3 harness/hx.py journal "..."`).

## Data interface (track D, `data/schema.py`)

Read from track D's parquet: `order` (0..N-1), `prompt_think` / `prompt_nothink`, `sft_target_think` /
`sft_target_nothink` (each ending in `<|im_end|>`), `grade` (JSON for `graders.grade`). The SFT chat template is a
passthrough (`train/sft_template/chat_template.jinja`), so MaxText trains exactly on `prompt_<mode> | sft_target_<mode>`
with the loss on the target; `sft_data_q35.py` refuses a row whose prompt/target boundary tokenizes differently together,
whose target does not end in one `<|im_end|>` (248046), or that is over the length limit. RL feeds `prompt_<mode>` to
vLLM, stops on `<|im_end|>`, and scores with `graders.grade(grade, completion, thinking, finish_reason)`:
0.8 x correct + 0.2 x format, 0 when unfinished. SQL needs the SQLite DBs on the VM: `sql_dbs` names track D's folder
`qwen35-08b-per-domain/data/sql/dbs` (or a tar); the host copies it in-region, checks every file's md5 against the
listing, and passes it as `SQALE_DB_ROOT`. The listing's hash is part of the run's identity.

Tokenizer on the hosts: the pinned snapshot's, with pad set to `<|fim_pad|>` (Qwen pads with `<|endoftext|>`; a pad id is
dropped from the SFT loss and the RL completion mask, so it must not be a token the model has to produce).

## Not verified / open

- Everything above until the smokes pass (bottom of this file).
- Thinking mode at 8,192 tokens: stage 0 found that 0 of 44 thinking math samples closed `</think>` at 8,192, so a
  thinking-mode RL run would score almost nothing; the runs use the mode stage 0 chose (TRAINING-PLAN decision 3).
- Evals of MaxText checkpoints: no MaxText -> HF export for the text decoder yet (the eval protocol serves HF snapshots
  on vLLM-TPU). Needed before any arm checkpoint is evaluated; not built by this track yet.
- v6e-32 (8 hosts x 4 chips; us-east5 has more of them than v6e-8s): only worker 0, as a standalone 4-chip slice
  (layouts_q35.py `v6e-32`), used by the smokes and by a run whose job lists `"accs": ["v6e-32"]`; the other 7 hosts
  idle. A run keeps the layout it started on (run_sft refuses a restore under another). Running 8 runs per v6e-32 (one
  per host) is not built.

## Status

- 2026-12-18 12:05 PST: preset, conversion, parity, SFT/RL launch code written; smoke driver `q35t-smoke-a` (job
  `train/jobs/smoke-a.json`) waiting for a READY + idle us-east5 v6e-8.
- 2026-12-18 ~12:30 PST: Codex review c20261218-120441 (5 P1, 4 P2) fixed: setup inside the fenced unit, confirmed stop
  before a 'done' release, conversion lock + parity-pass marker, run-name binding, SFT completion split, RL pass file,
  reward EOT/env. Codex confirmed the preset matches the pinned HF config (all 320 text keys map) and pad 248063 / EOT
  248046. Driver restarted on the fixed code; follow-up review running.
- 2026-12-19 05:31Z: **gate and smokes passed** (smoke-b, us-east5-b v6e-8, 4.2 chip-h; fork 40cd82ab with the GDN
  left-padding fix). Converted checkpoint `qwen35-08b-per-domain/ckpt/qwen3.5-0.8b-2fc06364-unscanned/0/items`
  (CONVERTED.json + PARITY_PASS.json beside it).
  - Parity vs HF transformers fp32, 5 chat-template prompts, 2,961 positions: MaxText fp32 max |logit diff| 0.038,
    mean 0.0037, top-1 agreement 0.9997, mean KL 7.5e-7 (the fp32-table run gave the same numbers); bf16 compute (the
    training dtype) max 0.77, mean 0.029, top-1 0.9983, mean KL 7.4e-5.
  - SFT smoke (128 rows x 3 epochs = 6 updates of 64, thinking targets, rows padded to 8,704 tokens, fsdp8 pdbs2):
    median 5.7 s per update, peak HBM 2.13 GiB of 31.24 per chip, loss 0.525 -> 0.434, epoch layout and checkpoint OK.
    Memory leaves room for a larger per-device batch (fewer microbatches), not tried.
  - RL smoke (2 steps of 32 prompts x 8, non-thinking, prompt cap 512, response cap 8,192, TP2 x EP4 vLLM): generate
    253 s and 229 s per step (with dynamic sampling's 16 extra prompts: 384 samples a round), actor update ~10-20 s of
    work per step after compiles (the first launch compiles 4 pad-trim widths at 80-105 s each), wall 1,205 s for the
    2 steps, peak HBM 14.88 GiB of 31.24, W&B online, checkpoint at actor step 2 committed. Extrapolated (unmeasured
    past step 2): ~4 min per step, so a 2,000-problem A2 (125 steps) is ~8-9 h on one v6e-8 (~70 chip-h).
- Job files for n2000 Math (A1 sweep 3e-6/1e-5/3e-5 x final/trace, A2, A3-SFT x final/trace) and SQL (A1, A2, A3-SFT)
  are in `train/jobs/`; A3's RL jobs need the A3-SFT final step in `init`. Not launched by track T.
