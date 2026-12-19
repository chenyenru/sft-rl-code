# Stage 0: image SFT gate for Gemma 4 26B-A4B base

Stage 0 of [`../DESIGN.md`](../DESIGN.md). It checks, on one multi-host TPU slice, that the image path works end to
end for `google/gemma-4-26B-A4B` @ `24548b62` (MaxText `model_name=gemma4-26b`) before any real training is paid for.
Nothing here has run on a TPU yet.

The gate is seven host steps, run in this order on the one slice:

| Step | Runs on | What it does | Status |
|---|---|---|---|
| `setup` | every worker | Host environment: stage 0's own runtime in `~/vero-s0/runtime`, built from the staged bundle by tpu-parity's `pipeline.sh` and `host_setup.sh` (run as a child of the step), plus the packages stage 0 needs | written |
| `base` | every worker | Downloads the Hugging Face snapshot (every file checked against a pinned SHA-256) and converts it to MaxText **with the vision tower** (`use_multimodal=true`, eager load), create-once in the region's bucket. Worker 0 converts; the others wait | written |
| `data` | every worker | Builds the 704-row image SFT parquet on worker 0, uploads it create-once, and every worker downloads it in-region and checks the shard hashes | written |
| `logits` | worker 0 | MaxText forward-pass logits against Hugging Face on three image prompts: the gate (dot-product attention, KL under 0.03) and the flash-attention run, which must work and whose KL is reported (see [The logit check](#the-logit-check)) | written |
| `sft` | every worker | floor(rows / 32) SFT updates with images at 19,456 tokens (697 rows: 21; never fewer than 20), fp32 master weights, constant LR 1e-5, a checkpoint at update 10, 20 and the end, and one deliberate resume: every trainer is stopped after update 12 and the same command must restore update 10 | written |
| `export` | worker 0 | MaxText to Hugging Face with the vision tower and projector, for the base and the final checkpoint, and the tensor checks | written |
| `serve` | worker 0 | The RL runtime's vLLM + tpu-inference with images: 64 ChartQA questions on the exported base and on the exported trained model, and a greedy log-probability probe | written |

The three later steps are described under [The sft, export and serve steps](#the-sft-export-and-serve-steps).

## The two runs

Two independent runs, one per region. Each has its own run name, OUT_DIR, claim names, host directory and bucket
prefix, and each reads and writes only its own region's bucket. Each converts its own multimodal base from Hugging
Face; no checkpoint is copied between regions.

| | us-east5 | us-central1 |
|---|---|---|
| Slice | v5p-32: 4 workers, 16 chips, about 95 GB HBM per chip | v6e-64: 16 workers, 64 chips, 31.25 GB per chip |
| Zone the claim must be in | `us-east5-a` | `us-central1-b` |
| Bucket | `rebecca_east5` | `rebecca_central1` |
| Run name | `s0-us-east5-v5p-32` | `s0-us-central1-v6e-64` |
| Chip-hours counted as | 16 × hours claimed | 64 × hours claimed |
| Logit check weights | float32 (the gate as specified) | bfloat16 (float32 weights, about 103 GB, do not fit worker 0's 4 × 31.25 GB) |

Launch (from the repository root; `--cap` is required, and `inf` means no cap):

```bash
cd /home/chenyenru/repo/sft-rl-code
S0=experiments/gemma4-26b-a4b/vero-chart-spatial

# us-east5, v5p-32
nohup python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-east5-v5p-32 \
  --acc v5p-32 --region us-east5 --cap inf --max-wait-h inf \
  > $S0/runs/stage0/s0-us-east5-v5p-32.out 2>&1 &

# us-central1, v6e-64
nohup python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-central1-v6e-64 \
  --acc v6e-64 --region us-central1 --cap inf --max-wait-h inf \
  > $S0/runs/stage0/s0-us-central1-v6e-64.out 2>&1 &
```

Dry run (prints the plan and every command; creates, claims, copies and runs nothing):

```bash
python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-east5-v5p-32 \
  --acc v5p-32 --region us-east5 --cap inf --max-wait-h inf --dry-run
python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-central1-v6e-64 \
  --acc v6e-64 --region us-central1 --cap inf --max-wait-h inf --dry-run
```

A v6e-32 (8 workers, 32 chips, bfloat16 logit check) is still a supported slice, in `us-central1-b` or `us-east5-b`;
it is not one of the two runs:

```bash
python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-central1-v6e-32 --acc v6e-32 --region us-central1 --cap inf --max-wait-h inf
```

The accelerator table (`ACCELERATORS`) and the approved zones (`ZONES`) are in `driver.py`: v5p-32 in `us-east5-a`;
v6e-32 and v6e-64 in `us-central1-b` and `us-east5-b`. A pair that is not listed cannot be launched.

Before a launch, the run needs its entry in `harness/experiments.json` and its plan item (not part of this folder).
The slices, the regions and the uncapped launch commands above are as the coordinating session relayed the user's
decisions; this folder holds no record of them.

Other options: `--steps setup,base,logits` runs a subset. Prerequisites are added: `logits` needs `base` and `data`,
and `sft`, `export` and `serve` need `logits`, so no targeted launch trains or serves behind a logit gate that did not
pass. Also `--kl-gate 0.03`, `--logit-weight-dtype float32|bfloat16`, `--logit-max-len 2048`,
`--step-max-h sft=12,logits=inf`, `--base-tag TAG`, `--rebuild-bundle`, `--run NAME`.
`python3 stage0/driver.py --help` lists them.

## Where results land

`OUT_DIR` (`runs/stage0/<run>/`, git-ignored; one per run, bound to its run name, region and accelerator):

| File | Content |
|---|---|
| `result.txt` | One line per step result: the step's `S0_DONE step=<name> key=value ...` or `S0_FAIL step=<name> reason=...` line |
| `driver.log` | One line per event: claims, steps started and finished, retries, releases |
| `state.json` | Chip-hours used across all attempts, and the open claim with its phase (`claiming`, `claimed`, `started`) |
| `claims/` | This run's own copy of each claim receipt; the only thing later commands and the release use |
| `run.json`, `launch.json` | The run this OUT_DIR belongs to; what was launched: slice, zones, bucket, bundle hashes, base tag, step keys, limits |
| `bundle/`, `stage/` | The runtime bundle (`build_bundle.sh`) and the staged file set (one tar: the stage-0 files and the bundle) |

In the region's bucket (`gs://rebecca_east5` or `gs://rebecca_central1`):

| Prefix | Content |
|---|---|
| `afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-multimodal-mt<12 hex>/` | The multimodal base. `CONVERTED.json` names the checkpoint (`<attempt>/0/items`) and records the snapshot hashes, the conversion settings, RAM peak and wall time. The text-only `base-maxtext-24548b62-v5p16-a2` is never written |
| `gemma4-26b-a4b-vero-chart-spatial/data/gate-<rows sha 12>-<build 12>/` | The data parquet. `DATA.json` names the shards' directory and carries `report.json` |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/state/` | `<step>-<key>.line` for `logits`, `sft`, `export` and `serve`: the step's result line, stored when the driver has seen `S0_DONE` from every worker the step runs on |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/logits/` | Golden logits and the KL numbers of each finished check |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/sft/<sft key>/` | The SFT gate: `train/checkpoints/<trainer step>/` (20, 40 and the last; all kept), `records/` (one object per finished update), `STOP.json`, `RESUMED.json`, `DONE.json`, `launches/`, `ctl/` |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/export/<export key>/` | `EXPORT.json` names `<attempt>/{base,trained}/{weights,snapshot-files}/` and `<attempt>/checks/` |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/serve/<serve key>/` | `base.json`, `trained.json` (each model's result) and `<attempt>/<model>/`: scored generations, summary, engine settings, `probe.json` |

On a worker: `~/vero-s0/files/<hash>/` (the staged files), `~/vero-s0/runtime` (the venv and code trees the `setup`
step builds; `~/olmicro-parity` is not used) and `~/vero-s0/runs/<run>/{logs,work}`. Each launch of a step has an
attempt id that names its files: `logs/<step>.<attempt>.log`, `.sid`, `.done` or `.fail`.

The numbers the gate is after are in the result lines:

- `base`: `items=` (the checkpoint path), `rss_peak_gb=` and `host_used_peak_gb=` (host RAM of the eager conversion),
  `convert_s=`, `download_s=`.
- `data`: `rows_out=` (697 expected; the step fails below 640), `max_prompt_tokens=`, `max_response_tokens=`,
  `max_total_tokens=`.
- `logits`: `kl_dot=` and `kl_dot_each=` (the gate: every prompt under `kl_gate=`), `kl_flash=` and `kl_flash_each=`
  (reported; each must be a finite number), `weight_dtype=`, `pix_maxdiff=`, `ids=sft_pipeline`, `tokens=`, `max_len=`.
- `sft`: `updates=`, `loss_first=` and `loss_last=`, `sec_per_update=` (median, each launch's first update left out),
  `ckpt_save_s=`, `hbm_peak_gb=` (worker 0's chips), `layout=`, `micro_batch=`, `mpu=` (the MultiSteps factor),
  `restored_update=` (10), `resume_tw_match=` (4/4 on v5p-32, 2/2 on v6e-64), `tw_inflation=` (0 on v5p-32, 622592
  on v6e-64), `tw_data_match=`, `ckpt=` (trainer step 42 on v5p-32, 21 on v6e-64) and
  `ckpt_gib=`, `preflight=`, `n_shards=`, `image_shape=`, `bos_eos=`. The losses are the mean of the update's
  micro-batch losses as MaxText logs them (three decimals).
- `export`: `tensors=` (1013), `lm=` / `vision=` / `proj=` (657 / 355 / 1), `base_roundtrip_max=`,
  `base_roundtrip_differ=`, `vision_same=` (355/355), `lm_changed=`, `proj_fp32_changed=`, `proj_changed_elems=`,
  `proj_export_exact=`, `config_diff_keys=`, `base_rss_gb=`, `trained_rss_gb=`.
- `serve`: for `base` and `trained`: `<m>_acc=` (relaxed accuracy, correct/total), `<m>_human=`, `<m>_aug=`,
  `<m>_trunc=`, `<m>_valid=` (shared format), `<m>_tokens_mean=`, `<m>_tok_s=`, `<m>_prompt_ids=` (64/64); `probe=`.

## Chip-hours, retries and stopping

- **Chip-hours** are counted across all attempts in `state.json` (16, 32 or 64 chips × the time each claim is held,
  from just before the claim call to the release). With a finite `--cap` the driver stops before the cap is exceeded:
  it keeps a worst-case release in reserve, so a new claim needs about 27 chip-hours free on a v5p-32 (53 on a
  v6e-32, 106 on a v6e-64) and a running attempt stops with about 18 (36, 73) left. With `--cap inf` nothing stops
  the run for spend, and with `--max-wait-h inf` nothing stops it for waiting on capacity; the hours are still counted.
- **A preemption** (the slice is gone) is retried without limit: release, claim again. On the new slice `setup`, `base`
  and `data` run again, because they leave files on the workers (the runtime, the tokenizer, the local copy of the
  data); they are quick once the bucket holds the base and the data, and a finished conversion or data build is never
  redone. `logits`, `sft`, `export` and `serve` are skipped when their result is recorded in the bucket.
- **An infrastructure failure on a slice that is still there** is retried at most 3 times in a row for the run (the
  count clears when a step other than `setup`, `base` and `data` finishes). These are: workers that stop answering
  over SSH, the TPU API answering UNKNOWN five times in a row, a copy that does not arrive, an idle probe that does
  not pass (each: stop this run's work, release, pause 5 minutes times the count, claim again), and a failed download
  in a step that marks its failure `infra=1` (the step is rerun in place after its processes are stopped).
- **Any other failed step is never retried**: a failed gate, out of memory, a code error, a refused launch, or a step
  past its time limit. The driver stops the run's work on every worker, releases the claim, writes the line to
  `result.txt` and exits 1.
- **Time limits per step** guard against a hang (`setup` 1 h, `base` 3 h, `data` 1 h, `logits` 3 h, `sft` 6 h,
  `export` 4 h, `serve` 3 h), counted from the launch. The worker ends the step itself at its limit
  (`reason=host_deadline`), even if the controller is gone; the driver gives up five minutes later
  (`reason=driver_timeout`). They are guesses, several times what each step should take; change them with
  `--step-max-h` (`inf` for none).

To stop a run, send the driver SIGTERM:

```bash
pkill -TERM -f '[s]tage0/driver.py .*runs/stage0/s0-us-east5-v5p-32'
```

It stops this run's work on every worker, waits until the claim is 10 minutes old (Jobman's rule), releases it and
exits 143. Do not use SIGKILL: the claim stays open. If a driver did die that way, start the same command again; see
[Claims and what the driver may touch](#claims-and-what-the-driver-may-touch) for what it does first. Exit 6 means a
claim was left open on purpose; `driver.log` says why (the stop could not be confirmed on every worker, Jobman could
not be asked, or the claim helper's receipt file is no longer the one this run recorded).

Exit codes: 0 all steps done, 1 a step failed, 2 bad input, 3 claim outcome unknown, 4 cap, 5 waited too long,
6 claim left open, 143 stopped.

## Claims and what the driver may touch

The claim loop is `driver.py`'s own; it calls the shared claim helper (`claim_slot.py`, unchanged) and nothing of
tpu-parity's `remote.sh`.

- **One driver per run.** A lock file per run name (`~/.local/state/vero-stage0/locks/<run>.lock`) and one per
  OUT_DIR. A second driver for the same run stops with exit 2, whatever OUT_DIR it was given.
- **Claim names and receipts.** A claim's name carries the region, the accelerator, the UTC second, the driver's pid
  and a random part, so two drivers never share one. The name is written to `state.json` before the claim helper
  runs. The helper writes its receipt next to itself under that name; the driver copies it into `OUT_DIR/claims/`,
  and every later command uses that copy. A release goes ahead only while the helper's own file is still byte for
  byte that copy.
- **Phases.** `claiming` (not metered), `claimed` (metered; nothing of this run is on the slice, so it can be released
  without asking the workers anything), `started` (a step was launched: every worker must confirm the stop, or the
  slice be gone, before the release).
- **Placement.** The helper selects by region. A claim that comes back in another zone, or with another worker count,
  is released untouched and the driver waits 30 minutes before the next try.
- **Idle probe** (`slice_probe.sh`, sent before anything is staged). A worker is idle only when it lists its chips,
  root can read the open files of every live process, none holds a chip, and no setup or job process of the TPU user
  is running. A scan that could not read everything is "not idle". A slice that is not idle is released and counts as
  an infrastructure failure.
- **On a restart**, an open claim in `state.json` is reconciled before anything is sent anywhere. No receipt: the claim
  was never made, and the entry is cleared. A receipt: Jobman is asked (`jobman_check.py`, read-only) whether that
  claim is still open on that slot. Closed, or the slot now carries another claim: nothing is sent to the slice and
  only the local record is closed. Jobman cannot be asked: the driver stops (exit 6). Still open: the run's work is
  stopped there if any was started, and the claim is released. The same question is asked before every step launch
  and before every stop.
- **Stopping a run's work** (`slice_stop.sh`) ends only what belongs to the run on that worker: processes in a session
  the run recorded in `~/vero-s0/runs/<run>/logs/*.sid` (as long as the number is still that launch's session), and
  processes of the TPU user that sit in or name `~/vero-s0/runs/<run>/`. No command name is matched and no process's
  environment is read. It relies on the rule that no step starts a session of its own (`test_stage0.py` checks the
  step files for `setsid`, `nohup` and `start_new_session`).
- **Replies over SSH** are capped on the worker: at most two lines of 1,600 characters per worker and call. Nothing is
  copied back.

The claim helper has two limits that the driver cannot remove (the helper is shared and was left unchanged):

- It takes only a slot with no reservation and no assigned experiment. A slot that carries one is skipped: a stale
  assignment left by a PAUSED or COMPLETED experiment, and also a live one, even to this run's own experiment. If the
  only usable slice has one, the driver waits. `python3 harness/hx.py tpus --release-stale` clears the stale ones; a
  slice meant for stage 0 must be left unassigned in Jobman for this helper to claim it.
- It files stage-0 claims under the E4B sweep experiment, which must be ACTIVE in Jobman. If that experiment is
  completed or paused, every claim is refused and the driver waits.

While no slice is free the driver writes the helper's own reason to `driver.log`, on the first try, whenever the
reason changes, and once an hour, so either case shows there.

## The logit check

`host/logits.sh` on worker 0, one JAX process on its four chips. `host/logits_golden.py` makes the Hugging Face side.

- **Prompts.** Three, cut at `--logit-max-len` (2,048) tokens. The first is MaxText's own test prompt and image, a
  prompt with no response. The other two are gate rows as full training examples: the row's prompt and its response
  (reasoning and answer), with the row's image. Only shards listed in `report.json` are read.
- **Token ids.** Built as training builds them: prompt and response go separately through MaxText's own SFT
  tokenizer and tokenization function, MaxText expands the image token, and the two id lists are concatenated. The
  same ids go to Hugging Face and, through the golden file, to MaxText. Two differences are hard failures: the SFT
  tokenizer disagreeing with the `tokenizers` library the data builder counted with, and the Hugging Face processor
  returning other ids for the prompt than the expanded training prompt.
- **Pixels.** Each image is resized to 960×672 before the Hugging Face processor, and the processor's pixels must
  equal MaxText's own preprocessing of the original image within 1.5/255.
- **Gate.** `attention=dot_product`, `dtype=float32`, `matmul_precision=highest`: the checker must exit 0 with all
  three prompts measured and every position's KL under `--kl-gate` (0.03).
- **Flash.** The same run with `attention=flash` and no threshold. Training uses flash, so the run must work: the
  checker must exit 0 with a finite KL for every prompt, or the step fails (`reason=flash_failed`). A finite KL above
  the gate is reported (`kl_flash=`) and does not fail the step.
- **Weights.** float32 on a v5p-32; bfloat16 on a v6e-32 or v6e-64, where float32 weights do not fit worker 0's chips.
  The dtype is in the result line and in the step's key.
- **Environment.** Host steps drop every inherited `M_*` variable (MaxText reads them as config overrides) and name
  the compile cache themselves (`jax_cache_dir`, a directory under the run's own `work/`). Hugging Face is read
  without a token: the token variables are unset, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` is set, and the snapshot and
  dataset downloads pass `token=False`.

## How a retry knows what is done

Every step has a **key**: 12 hex digits over its own files (`host/<step>*` and its `STEP_DIRS` folder), the shared
files (`s0_host.sh`, `host/common.sh`, the helpers, the snapshot pin, and the whole runtime bundle: every code
tarball and tpu-parity's two setup scripts as staged), its settings, and the keys of the steps it builds on. `sft`,
`export` and `serve` carry the `logits` key; the `logits` key covers the accelerator, the weight dtype, the KL gate
and the prompt length.

- `setup`, `base` and `data` run on every claim and are never skipped: they leave files on the workers. `base` uses
  `CONVERTED.json` only if the snapshot, the conversion settings and the checkpoint's commit record still check out;
  `data` empties and refetches a local copy that is not exactly the listed shards.
- `logits`, `sft`, `export` and `serve` are skipped when `<step>-<key>.line` is in the run's `state/` prefix. The
  driver stores that line with a separate call (`remote_s0.sh record`) only after every worker the step runs on
  reported `S0_DONE` for that launch. A step never records itself, so worker 0 finishing while another worker fails
  leaves nothing to skip on.
- At the start of every claim the driver reads the recorded names as one line.
- Editing a step's own files reruns that step and the steps after it. Editing `common.sh`, the MaxText fork or
  tpu-parity's setup scripts changes every key.
- `base` and `data` do not depend on the accelerator; `logits` and `sft` do.
- A changed MaxText tarball also changes the default base tag, so the base is converted again. To keep an earlier
  conversion after fork edits that leave conversion alone, pass that bundle's tag with `--base-tag`.
- The bundle in `OUT_DIR/bundle` is built once and kept; `--rebuild-bundle` rebuilds it from the fork worktree. The
  build is reproducible: the same tree gives the same sha256.

## The sft, export and serve steps

None of the three has run on a TPU. Each script's header says exactly what it does; this is the outline.

**`sft`** (`host/sft.sh`, every worker).

- The trainer is `worker/run_sft.py`, an overlay copy of the E4B SFT worker (with `batch_checks.py` and `tracked.py`).
  The E4B files are not touched. The copy's changes are opt-in and listed at the top of each file: parquet shards
  counted and hashed against `report.json`, a maximum update count, and a per-update chip-memory line.
- `host/sft_recipe.json` holds the MaxText arguments, the gate's numbers and the layout per accelerator. An
  accelerator without a layout is refused. The two layouts that run are the v5p-32's (us-east5) and the v6e-64's
  (us-central1):

  | | v5p-32 (us-east5) | v6e-64 (us-central1) |
  |---|---|---|
  | Slice | 4 workers, 16 chips | 16 workers, 64 chips |
  | Layout | fsdp16, tp1, per-device batch 1 | fsdp32 × tp2, per-device batch 0.5, `allow_split_physical_axes=true` |
  | Rows per micro-batch | 16 loaded, 16 trained; every worker loads 4 real rows | 64 loaded, 32 trained: eight workers load 4 real rows each, eight supply placeholder rows with zero images |
  | MultiSteps factor (global batch 32 / micro-batch) | 2 | 1: a trainer step is an update |
  | Checkpoint at update 10 | trainer step 20 | trainer step 10 |
  | Stop for the resume, after update 12 | trainer step 24 | trainer step 12 |
  | Last update (21) and its checkpoint | trainer step 42 | trainer step 21 |
  | `learning/total_weights` per micro-batch | the rows' response tokens | the same plus a constant 32 placeholder rows × 19,456 = 622,592 |
  | Micro-batches compared across the resume | 4 (trainer steps 21 to 24) | 2 (trainer steps 11 and 12) |

  The gate's numbers are in optimizer updates everywhere; `host/sft_run.py` (`plan()`) derives the trainer steps, the
  placeholder rows and the `total_weights` constant from the layout, and the restored update is the restored trainer
  step divided by the factor. Tensor parallelism is never above 2 (the model has 2 global KV heads).

  A v6e-32 layout is kept as a supported option, not one of the two runs: fsdp16 × tp2, per-device batch 0.5,
  `allow_split_physical_axes=true`; 32 rows loaded, 16 trained (four of eight workers load real rows); factor 2, so
  the trainer steps are the v5p-32's; `total_weights` carries 16 × 19,456 = 311,296.

- Worker 0 first runs a CPU preflight (`host/sft_preflight.py`): the parquet through MaxText's
  `vision_sft_preprocessing_pipeline`, checking the image array shape, the 282-token expansion and one `<bos>` / one
  `<eos>` per row, and reporting the number of dataset shards `datasets` sees. A wrong batch fails the step. If the
  pipeline cannot be set up on the CPU at all, the result line says `preflight=pipeline_unavailable` and the step goes
  on with the tokenizer-level checks (the trainer checks its own first batches on every worker).
- `host/sft_run.py` runs on every worker. Workers agree through create-once objects under `sft/<key>/ctl/`: worker 0
  writes `go-<n>`, every worker starts its trainer; after update 12, with the update-10 checkpoint committed, worker 0
  writes `STOP.json` and `stop-<n>`, every worker stops its trainer, and the same command starts again. That launch
  must restore update 10; `RESUMED.json` records it.
- After a preemption the step starts over on a new slice. The trainer restores the latest committed checkpoint;
  `STOP.json` and `RESUMED.json` tell worker 0 whether the deliberate resume is still owed; `records/` gives the loss
  of update 1 and the pre-stop `total_weights` even though the slice that measured them is gone.
- Failures: `oom` (a trainer log shows `RESOURCE_EXHAUSTED` or "out of memory"; never `infra=1`), `nonfinite_loss`,
  `resume_restored_<n>`, `resume_data_differs` (a micro-batch between update 10 and 12 carried other
  `total_weights` after the resume), `no_layout`, `too_few_rows`, `preflight`, `trainer_failed`.
- Every checkpoint is kept (three of them, each a full fp32 train state), so nothing is deleted from the bucket.

**`export`** (`host/export.sh`, worker 0, CPU).

- MaxText's `to_huggingface` with `use_multimodal=true` writes each model straight into the bucket (3 GB shards), so
  the worker's disk only holds the local snapshot and one shard at a time.
- `host/export_check.py` compares every exported tensor with the snapshot: all 1,013 covered (657 language model,
  355 vision tower, 1 projector), same shape and dtype; base round trip within two bf16 steps; trained vision tower
  bit-identical to the base export; language model changed.
- `host/export_projector.py` reads the trained projector from the checkpoint in float32. It must differ from the base
  (20 updates at 1e-5 can round away in bf16), and the exported bf16 projector must be that tensor rounded.
- The snapshot's own `config.json`, `generation_config.json`, `processor_config.json` and tokenizer files are stored
  beside the weights and are what gets served; the difference of MaxText's generated config is recorded.

**`serve`** (`host/serve.sh`, worker 0, one TP4 engine on its four chips).

- Engine: the RL runtime's vLLM `0ba2aa35` + `tpu-inference 0.0.0.post2`, whose native JAX
  `Gemma4ForConditionalGeneration` must be the class that loads (checked from the package's registry and, when the
  runner can be reached, on the loaded model).
- Each image is resized to 960×672 with PIL BICUBIC before it reaches the engine, so the engine makes exactly 280
  image tokens from the pixels training saw. The prompt is the shared format with one image part, sent as token ids;
  the engine's prompt token ids must equal MaxText's expansion.
- 64 ChartQA test questions (`lmms-lab-encoder/ChartQA` @ `9e63b7df`, sha256 pinned in `serve.sh`): 32 human and 32
  augmented, chosen by sha256 of the row index. Temperature 0.6, top-p 0.95, up to 16,384 new tokens, stop on `<eos>`.
- Scoring: Vero's ChartQA rule from the vendored files under `vero/` (source and hashes in `vero/SOURCE.json`), and
  `shared_format.parse` for the format.
- A greedy 64-token probe with top-20 log-probabilities on one image prompt is saved as `probe.json`. The comparison
  with MaxText's logits is **not implemented**.
- An engine that does not fit the worker's chips ends the step with `reason=engine_oom`, not `infra=1`.
  tpu-inference's own table lists this model with images as "not enough HBM" on v6e.

## Writing a step

Put the step in `host/<step>.sh`; further files named `host/<step>*` are staged with it and are part of its key, and
so is a whole folder listed for the step in `STEP_DIRS` in `driver.py` (`worker/` for `sft`, `vero/` for `serve`).
Leave `common.sh` alone unless every step needs the change. A step that needs another step's bucket prefix reads that
step's key from `S0_KEYS` (`step:key/step:key/...`, from the driver); a step that runs on every worker and has to agree
on something uses `S0_ATTEMPT`, which is the same on all workers of one launch.

**Start** with:

```bash
set -Euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
```

**Inputs**, each made locally on the worker that asks, whatever slice produced the bucket copy. Call them in the
script's own shell, not in `$(...)`:

| Call | Gives |
|---|---|
| `s0_need_base` | `$S0_BASE_ITEMS`: the multimodal base (`load_parameters_path`; saved with `scan_layers=false`, OCDBT and Zarr3 off). Returns 1 if not converted yet, 2 on an error (message on stderr) |
| `s0_need_data` | `$S0_DATA_DIR/train-*.parquet` (columns `id`, `domain`, `data_source`, `prompt`, `response`, `image`) and `report.json`, hashes checked. Same return codes |
| `s0_snapshot_or_fail small` | `$S0_SNAPSHOT/tokenizer.json` and the configs. `full` adds the weights (about 52 GB) |

**Names** from `common.sh`:

| Variable | Meaning |
|---|---|
| `S0_PY`, `S0_UV`, `S0_MAXTEXT`, `S0_TUNIX` | The venv's Python, uv, the staged MaxText fork tree, the tunix tree |
| `S0_ACC`, `S0_HOSTS`, `S0_CHIPS`, `S0_CHIPS_PER_HOST`, `S0_WORKER` | The slice and this worker's index. Never assume 4 workers or 16 chips |
| `S0_MAX_TARGET_LENGTH`, `S0_MAX_PROMPT_TOKENS`, `S0_MAX_RESPONSE_TOKENS` | 19,456 = 3,072 + 16,384 |
| `S0_MODEL_NAME`, `S0_IMAGE_TOKENS` | `gemma4-26b`, 280 |
| `S0_RUN`, `S0_RUN_PREFIX` | The run's name and its bucket prefix: write outputs under `$S0_RUN_PREFIX/<step>/` |
| `S0_WORK`, `S0_LOGS` | Scratch (`$S0_WORK/<step>/`) and the logs directory |
| `S0_SPLIT_ENV` | One JAX process on this worker's own chips: `env "${S0_SPLIT_ENV[@]}" JAX_PLATFORMS=tpu ...` |
| `s0_is_w0`, `s0_tpu_unlock`, `s0_gs_exists`, `s0_gs_get`, `s0_gs_put_once` | Worker 0 test, stale libtpu lock, fail-closed bucket helpers |

**Progress and result.** Everything the script prints goes to `~/vero-s0/runs/<run>/logs/<step>.<attempt>.log`. Keep
that log short: send a noisy command's output to a file under `$S0_WORK/<step>/`.

- `s0_phase key=value ...` prints `S0_PHASE step=<step> ...`. The driver's status poll shows the last one.
- `s0_done key=value ...` ends the step with `S0_DONE step=<step> key=value ...`.
- `s0_fail REASON detail` ends it with `S0_FAIL step=<step> reason=REASON detail=...`. The driver stops and never
  reruns the step.
- `s0_fail_infra REASON detail` adds `infra=1`. Use it only for a download that did not arrive; the driver reruns the
  step in place, at most 3 such reruns in a row.

Every value is one token; spaces become `_`. Call these at the top level of the script, since they `exit`. The
dispatcher runs the script under the step's time limit, prints the one final line, appends `key=<key>` on worker 0,
and writes `logs/<step>.<attempt>.done` or `.fail`. A script that ends without calling either gets
`S0_FAIL ... reason=no_result`; one still running at its limit gets `reason=host_deadline`.

**Rules.**

- A step that runs on every worker (`sft`) is started on all of them at once. Worker 0's `S0_DONE` line is the step's
  result. Once every worker has printed `S0_DONE`, the driver stores that line in the bucket and later claims skip the
  step on it, so print it only when the result is durable in the bucket. If any worker prints `S0_FAIL`, the step
  failed and nothing is stored.
- Make the step safe to run again: after a preemption it starts from the top on a new slice. Check for your own
  finished output first.
- Bucket calls only against `$S0_GS` (the dispatcher has checked the VM's zone against it). Never delete or overwrite
  an object; write create-once with `s0_gs_put_once` or into a fresh `$(s0_attempt)/` prefix.
- Start nothing in a session of its own (no `setsid`, no `nohup ... &` left behind, no `start_new_session`; a test
  checks the step files). The driver stops a step by its session. A server must be a child of the script and be
  stopped before it ends.
- To change where a step runs (every worker or worker 0), its prerequisites or its time limit, edit `SCOPE`, `DEPS`
  and `STEP_MAX_S` in `driver.py`.

## Files

| File | Role |
|---|---|
| `driver.py` | Controller: its own claim loop (claim, placement check, idle probe, staging, steps, retries, release), with the shared claim helper and tpu-parity's command runner and release rule |
| `remote_s0.sh` | Controller to VM, every call the driver makes: probe, stage the hashed file set, start a step under an attempt id, poll one status line, read result lines, record a result, read the state line, stop |
| `slice_probe.sh`, `slice_stop.sh` | Sent as text over SSH: is this worker idle (fail closed); end what one run started on this worker |
| `jobman_check.py` | Controller, read-only: is this receipt's claim still open in Jobman on the same slot |
| `build_bundle.sh` | The runtime bundle: rebuilds `maxtext-patched.tar.gz` from `~/repo/maxtext-vero-sft` (working tree, reproducible) and copies the OLMicro plugin, tunix and tpu-inference tarballs, the tpu-inference patch and tpu-parity's `host_setup.sh` and `pipeline.sh` |
| `s0_host.sh` | Host dispatcher: worker and zone checks, runs `host/<step>.sh` under its time limit, the one final line, the attempt's markers; `record` and `state` for the driver |
| `host/common.sh` | Shared paths, names and helpers |
| `host/setup.sh`, `base.sh`, `data.sh`, `logits.sh` | The four written steps |
| `host/sft.sh`, `sft_run.py`, `sft_preflight.py`, `sft_recipe.json` | The SFT gate: step script, launch and bookkeeping, CPU preflight, recipe |
| `worker/run_sft.py`, `batch_checks.py`, `tracked.py` | Overlay copy of the E4B SFT worker (source and changes at the top of each file) |
| `host/export.sh`, `export_check.py`, `export_projector.py` | The export, its tensor checks, the float32 projector read |
| `host/serve.sh`, `serve_run.py`, `serve_score.py` | Serving with images, the engine run, question choice and scoring |
| `vero/` | Vero's ChartQA scoring files, vendored (`SOURCE.json`: where from, SHA-256) |
| `host/snapshot.py`, `measure.py`, `base_marker.py`, `data_check.py`, `logits_golden.py`, `logits_kl.py` | Step helpers |
| `snapshot-24548b62.json` | The base snapshot's per-file SHA-256 |
| `test_stage0.py` | Local tests of the launcher: `python3 -m unittest test_stage0` from this folder |
| `test_stage0_steps.py` | Local tests of `sft`, `export` and `serve`: `python3 -m unittest test_stage0_steps` |

## Not verified

No step has run on a TPU. In particular: the host RAM of the eager multimodal conversion; that transformers on the
host loads this model and its processor for the golden logits; that the checker accepts every flag passed to it; that
the checker fits on one worker's four chips; the step time limits. The first run measures these.

For the launcher, also unverified (the tests use stand-ins for Jobman, the TPU API, SSH and the bucket):

- **Jobman.** That the claim helper finds v6e-64 slots and that its receipt gives 16 workers for one (the driver
  releases a claim with another worker count); what `active_claims` returns for a claim that was reassigned, which
  `jobman_check.py` reads by run id and slot.
- **The idle probe.** `sudo -n` on the workers, and that root's scan of `/proc` there reads every live process.
- **The runtime setup.** tpu-parity's `pipeline.sh setup-base setup-vllm` run as a child of the `setup` step with
  `OLMICRO_BASE=~/vero-s0/runtime` (the E4B hosts start it detached in `~/olmicro-parity`), and how long it takes
  inside the step's one-hour limit.
- **The stop.** That nothing a step starts leaves its session on a real worker (checked here only by reading the
  step files); process numbers running past the kernel's limit within one claim would be needed to mislead it.
- **The golden logits.** That the Hugging Face processor returns exactly the expanded training prompt ids for these
  prompts (the step fails if not), and the pixel tolerance of 1.5/255.
- **Known and not fixed.** If worker 0 dies after the conversion's commit but before `CONVERTED.json` is written, the
  next claim converts again. The snapshot's weight files are trusted by size and mtime after their one full hash
  (the tokenizer and config files are hashed on every call).

For `sft`, `export` and `serve`, also unverified:

- **Memory.** fp32 master weights at 19,456 tokens on either slice (no 26B SFT has run on a v5p-32 or a v6e-64; the
  October v6e-32 run used bf16 weights at 16,384); the host RAM of the two exports; the engine on four v5p chips, and
  on four v6e chips (the us-central1 run's worker 0), where it may not fit and the step then ends with `engine_oom`.
- **Images in training.** `per_device_batch_size=0.5` with placeholder images (the v6e-64 run, and the v6e-32 option)
  and the image path through the Tunix SFT loss are fork edits that have only run in unit tests. The v6e-64 layout
  (fsdp32 × tp2) has never run for this model, and the E4B worker has not been used with a MultiSteps factor of 1: its
  own per-update line then carries the previous update's loss, which is why the result line takes the losses from
  MaxText's micro-batch lines.
- **The worker overlay.** Its parquet branch, and that `device.memory_stats()` gives `peak_bytes_in_use` on a TPU
  (otherwise the result line says `hbm_peak_gb=na/...`).
- **Checkpoints.** That a committed tunix checkpoint on Cloud Storage has `commit_success.txt` in its step folder
  beside `model_params/` and `optimizer_state/` (as the E4B cooldown controller assumes); its size; that
  `to_huggingface` reads it with Orbax's default settings and the base with OCDBT and Zarr3 off.
- **The CPU preflight.** That MaxText's config and vision pipeline can be built on the host CPU with these arguments.
- **The export.** `to_huggingface` writing to `gs://` from the worker; the base round trip staying within two bf16
  steps; the single-leaf float32 restore of the projector.
- **Serving.** That this vLLM accepts `{'prompt_token_ids', 'multi_modal_data': {'image'}}` and returns the expanded
  ids as `prompt_token_ids`; the engine flags (`limit_mm_per_prompt`, `disable_chunked_mm_input`, the sharding
  `additional_config`); that the runtime venv has what vLLM's image processor needs (installed with `--no-deps`); the
  wording of an engine out-of-memory error, which `serve.sh` matches by pattern.
- **Disk.** The worker's free disk: the export needs about 20 GB beside the 52 GB snapshot, serving 58 GB (it removes
  the local snapshot weights first if short).
