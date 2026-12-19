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
| `sft` | every worker | floor(rows / 32) SFT updates with images at 19,456 tokens (697 rows: 21; never fewer than 20), fp32 master weights, constant LR 1e-5, a checkpoint at update 10, 20 and the end, and one deliberate resume: every trainer is stopped as soon as the update-10 checkpoint is committed, and the same command must restore update 10 and load the same data again | written |
| `export` | worker 0 | MaxText to Hugging Face with the vision tower and projector, for the base and the final checkpoint, and the tensor checks (coverage, no NaN or infinity, the exported index, the projector gate) | written |
| `serve` | worker 0 | The RL runtime's vLLM + tpu-inference with images: 64 ChartQA questions on the exported base and on the exported trained model, a check that the engine used the image, and a greedy log-probability probe | written |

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
| Logit check | float32, on worker 0's chips (the gate as specified) | float32, on worker 0's CPU (the checker ran out of HBM on worker 0's 4 × 31.25 GB); no flash run |

Launch (from the repository root; `--cap` is required, and `inf` means no cap). The first launch of each run
(2026-12-06) asked for the first four steps only, `--steps setup,base,data,logits`, because `sft`, `export` and `serve`
were not ready to run. Restart a driver of that launch with the same command:

```bash
cd /home/chenyenru/repo/sft-rl-code
S0=experiments/gemma4-26b-a4b/vero-chart-spatial

# first launch: setup, base, data, logits
# us-east5, v5p-32
nohup python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-east5-v5p-32 \
  --acc v5p-32 --region us-east5 --cap inf --max-wait-h inf --steps setup,base,data,logits \
  >> $S0/runs/stage0/s0-us-east5-v5p-32.out 2>&1 &

# us-central1, v6e-64
nohup python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-central1-v6e-64 \
  --acc v6e-64 --region us-central1 --cap inf --max-wait-h inf --steps setup,base,data,logits \
  >> $S0/runs/stage0/s0-us-central1-v6e-64.out 2>&1 &
```

Once the remaining steps are ready, the full command (no `--steps`: all seven steps) is used. A `logits` result
already recorded in the bucket under the same key is skipped; `setup`, `base` and `data` run again on the new claim:

```bash
# all steps: setup, base, data, logits, sft, export, serve
nohup python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-east5-v5p-32 \
  --acc v5p-32 --region us-east5 --cap inf --max-wait-h inf \
  >> $S0/runs/stage0/s0-us-east5-v5p-32.out 2>&1 &
nohup python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-central1-v6e-64 \
  --acc v6e-64 --region us-central1 --cap inf --max-wait-h inf \
  >> $S0/runs/stage0/s0-us-central1-v6e-64.out 2>&1 &
```

A command without `--steps` asks for all seven steps, so do not use the full command to restart a first-launch driver
before the remaining steps are ready.

Dry run (prints the plan and every command; creates, claims, copies and runs nothing):

```bash
python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-east5-v5p-32 \
  --acc v5p-32 --region us-east5 --cap inf --max-wait-h inf --dry-run
python3 $S0/stage0/driver.py $S0/runs/stage0/s0-us-central1-v6e-64 \
  --acc v6e-64 --region us-central1 --cap inf --max-wait-h inf --dry-run
```

A v6e-32 (8 workers, 32 chips, logit check on worker 0's CPU) is still a supported slice, in `us-central1-b` or `us-east5-b`;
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
pass. Also `--kl-gate 0.03`, `--logit-device tpu|cpu`, `--logit-weight-dtype float32|bfloat16`, `--logit-max-len 2048`,
`--step-max-h sft=12,logits=inf`, `--base-tag TAG`, `--rebuild-bundle`, `--run NAME`.
`python3 stage0/driver.py --help` lists them.

## Where results land

`OUT_DIR` (`runs/stage0/<run>/`, git-ignored; one per run, bound to its run name, region and accelerator):

| File | Content |
|---|---|
| `result.txt` | One line per step result: the step's `S0_DONE step=<name> key=value ...` or `S0_FAIL step=<name> reason=...` line |
| `driver.log` | One line per event: claims, steps started and finished, retries, releases. Never a claim's run id or token |
| `state.json` | Chip-hours used across all attempts, and the open claim: its phase (`claiming`, `claimed`, `started`, `orphan`), the sha256 of the kept receipt with the TPU name, zone and worker count it named at claim time, the ids of the claim's launches, and when Jobman last listed the claim as open |
| `claims/` | This run's own copy of each claim receipt, owner-only (a receipt holds the claim's release token); the only thing later commands and the release use |
| `helpers/<hash>/` | This driver's own copies of `remote_s0.sh`, `slice_probe.sh`, `slice_stop.sh` and `jobman_check.py`, made at start and named by their hashes; every call to the slice and to Jobman uses these copies |
| `run.json`, `launch.json` | The run this OUT_DIR belongs to; what was launched: slice, zones, bucket, bundle hashes, base tag, step keys, limits, the helper copies |
| `bundle/`, `stage/` | The runtime bundle (`build_bundle.sh`) and the staged file set in two parts: `s0-bundle-<hb>.tar` (the bundle, with its own `BUNDLE.sha256`) and `s0-code-<hash>.tar` (the stage-0 files and the one `MANIFEST.sha256` that lists both parts' files). Their members carry fixed owners, modes and times, so the same files give the same tar |

In the region's bucket (`gs://rebecca_east5` or `gs://rebecca_central1`):

| Prefix | Content |
|---|---|
| `vero-s0/stage/s0-bundle-<hb>-<16 hex>.tar`, `vero-s0/stage/s0-code-<hash>-<16 hex>.tar` | The two staged parts (the 16 hex are the tar's sha256). The controller copies a part to worker 0 of the first claim in the region that stages it, and worker 0 uploads it create-once (no parallel composite upload); every worker of every claim pulls it from here and checks the whole tar's sha256. A code change makes a new code part only: the large bundle part crosses the controller's uplink once per region and bundle. Only a "not found" answer is a miss; any other bucket error stops the staging before the tar is sent. An object under that name with other bytes is refused (`cached_object_differs`) and never replaced: a person must look. (`s0-files-<hash>-<16 hex>.tar`, the single tar, is what the driver of the earlier version staged) |
| `afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-multimodal-mt<12 hex>/` | The multimodal base. `CONVERTED.json` names the checkpoint (`<attempt>/0/items`) and records the snapshot hashes, the conversion settings, RAM peak and wall time. The text-only `base-maxtext-24548b62-v5p16-a2` is never written |
| `gemma4-26b-a4b-vero-chart-spatial/data/gate-<rows sha 12>-<build 12>/` | The data parquet. `DATA.json` names the shards' directory and carries `report.json` |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/state/` | `<step>-<key>.line` for `logits`, `sft`, `export` and `serve`: the step's result line, stored when the driver has seen `S0_DONE` from every worker the step runs on |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/logits/` | Golden logits and the KL numbers of each finished check |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/sft/<sft key>/` | The SFT gate: `train/checkpoints/<trainer step>/` (update 10, 20 and the last; all kept), `records/<pre\|post>-u<update>.json` (one per finished update), `STOP-<seq>.json` (stop number reserved by one launch before its trainers start), `stop-<seq>/pre-w<k>.json` (each worker's digests and target counts before the stop) and `post-<attempt>-<n>-w<k>.json` (its comparison in one relaunch), `STOPPED-<seq>.json` (a clean stop: no trainer had ended before the marker, every process group gone), `RESUMED.json`, `DONE.json`, `launches/`, `ctl/<attempt>-<slice>/` |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/export/<export key>/` | `EXPORT.json` names `<attempt>/{base,trained}/{weights,snapshot-files}/` and `<attempt>/checks/` |
| `gemma4-26b-a4b-vero-chart-spatial/stage0/<run>/serve/<serve key>/` | `base.json`, `trained.json` (each model's result) and `<attempt>/<model>/`: scored generations, summary, engine settings (`meta.json`), `image-evidence.json`, `probe.json` |

On a worker: `~/vero-s0/files/<hash>/` (the staged files, with `bundle` linking to `~/vero-s0/bundles/<hb>/bundle`,
the unpacked bundle part, which a later staging keeps when it is intact; each staging call works in its own
`files/.stage-<call>/`, removed when the call ends, and leftovers older than an hour are cleared; its upload and pull
run in sessions recorded as `logs/stage-upload.<attempt>.sid` and `stage-pull.<attempt>.sid`), `~/vero-s0/runtime` (the venv and code trees the `setup`
step builds; `~/olmicro-parity` is not used) and `~/vero-s0/runs/<run>/{logs,work}`. Each launch of a step has an
attempt id that names its files: `logs/<step>.<attempt>.log`, `.sid` (the launch's session id and its leader's start
time), `.done` or `.fail`. `logs/stop.<attempt>` is the stop marker: a launch whose marker exists does not start.

The numbers the gate is after are in the result lines:

- `base`: `items=` (the checkpoint path), `rss_peak_gb=` and `host_used_peak_gb=` (host RAM of the eager conversion),
  `convert_s=`, `download_s=`.
- `data`: `rows_out=` (697 expected; the step fails below 640), `max_prompt_tokens=`, `max_response_tokens=`,
  `max_total_tokens=`.
- `logits`: `kl_dot=` and `kl_dot_each=` (the gate: every prompt under `kl_gate=`), `kl_flash=` and `kl_flash_each=`
  (reported; each must be a finite number; `not_measured_cpu` on a CPU check), `device=`, `weight_dtype=`,
  `pix_maxdiff=`, `ids=sft_pipeline`, `tokens=`, `max_len=`.
- `sft`: `updates=`, `loss_first=` and `loss_last=`, `sec_per_update=` (median, each launch's first update left out),
  `ckpt_save_s=`, `hbm_peak_gb=` (worker 0's chips), `layout=`, `micro_batch=`, `mpu=` (the MultiSteps factor),
  `stop_update=` (the update of the last microbatch loaded when stopped, usually 11), `restored_update=` (10),
  `resume_skipped_mb=` (20 on v5p-32, 10 on v6e-64), `resume_tw_match=` (`total_weights` of the microbatches after the
  checkpoint loaded before the stop, as MaxText logged them or as the workers counted them in the batch, against
  MaxText's after the resume; usually 1/1 or 2/2, 0/0 when some worker aborted before its first digest),
  `resume_digest_match=` (the digests of the reloaded microbatches, over the workers that had one before the stop),
  `resume_digest_workers=` (how many workers had one: worker 0 always, e.g. 5/16), `resume_workers=` (4, 16),
  `tw_inflation=` (0 on v5p-32, 622592 on v6e-64),
  `tw_data_match=` (every logged `total_weights` against the parquet's count; the line of the step just before the
  stop may be missing), `ckpt=` (trainer step 42 on v5p-32, 21 on v6e-64), `ckpt_gib=`, `checkpoints=`, `launches=`,
  `preflight=`, `n_shards=`, `image_shape=`, `bos_eos=`, and `finished=from_records finished_by=<launch>/<n>` when the
  result was made after a lost slice. The losses are the mean of the update's micro-batch losses as MaxText logs them
  (three decimals).
- `export`: `tensors=` (1013), `lm=` / `vision=` / `proj=` (657 / 355 / 1), `base_roundtrip_max_steps=` (bf16 steps),
  `base_roundtrip_max=`, `base_roundtrip_differ=`, `base_index_entries=` / `trained_index_entries=` (1013),
  `vision_same=` (355/355), `lm_changed=`, `proj_fp32_changed=`, `proj_changed_elems=`, `proj_export_exact=` (all),
  `proj_stored=` (`f32/...`), `config_diff_keys=`, `base_rss_gb=`, `trained_rss_gb=`.
- `serve`: for `base` and `trained`: `<m>_acc=` (relaxed accuracy, correct/total), `<m>_human=`, `<m>_aug=`,
  `<m>_trunc=`, `<m>_valid=` (shared format), `<m>_tokens_mean=`, `<m>_tok_s=`, `<m>_prompt_ids=` (64/64),
  `<m>_image_gap=` (the smallest change another image made to the greedy log-probabilities); `engine=`, `probe=`.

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
  count clears when a step other than `setup`, `base` and `data` finishes). These are, each bounded whatever the step's
  time limit (`--step-max-h inf` included):
  - workers that stop answering over SSH (10 status polls in a row without a reply);
  - only some of the workers answering, say 15 of 16 (15 polls in a row);
  - the TPU API answering UNKNOWN five times in a row;
  - the TPU in a state that is neither READY nor gone, such as REPAIRING (10 polls in a row). It is not taken for a
    preemption, so a slice that keeps going into REPAIRING uses up the retries instead of being claimed again forever;
  - a step's dispatcher gone from a worker without a result (killed, or the worker restarted);
  - Jobman giving no answer to whether the claim is still open (see
    [Claims and what the driver may touch](#claims-and-what-the-driver-may-touch));
  - a copy that does not arrive, an idle probe that does not pass.

  Each of these: stop this run's work, release, pause 5 minutes times the count, claim again. One more kind is retried
  on the same slice: a failed download in a step that marks its failure `infra=1`. The step is rerun in place after its
  processes are stopped. A result marked `infra=1` is accepted only after three more reads 20 seconds apart, so a
  failure that no rerun fixes, arriving a moment later from another worker, wins. `setup` marks a failed package
  install `infra=1` only when its log names the network; a resolution failure (no version fits) is a plain failure
  (`deps_install`).
- **Any other failed step is never retried**: a failed gate, out of memory, a code error, a refused launch, or a step
  past its time limit. The driver stops the run's work on every worker, releases the claim (only once every worker
  confirmed the stop), writes the line to `result.txt` and exits 1.
- **Time limits per step** guard against a hang (`setup` 1 h, `base` 3 h, `data` 1 h, `logits` 3 h, `sft` 6 h,
  `export` 4 h, `serve` 3 h), counted from the launch. The worker ends the step itself at its limit, its own checks
  of the worker and the staged files included (`reason=host_deadline`), even if the controller is gone; the driver
  gives up five minutes later (`reason=driver_timeout`). They are guesses, several times what each step should take;
  change them with `--step-max-h` (`inf` for none).

To stop a run, send the driver SIGTERM:

```bash
pkill -TERM -f '[s]tage0/driver.py .*runs/stage0/s0-us-east5-v5p-32'
```

It stops this run's work on every worker, waits until the claim is 10 minutes old (Jobman's rule), releases it and
exits 143. Do not use SIGKILL: the claim stays open. If a driver did die that way, start the same command again; see
[Claims and what the driver may touch](#claims-and-what-the-driver-may-touch) for what it does first. Exit 6 means a
claim was left open on purpose, and `driver.log` says why:

- the stop could not be confirmed on every worker of a slice that still exists. This holds whatever the result, so a
  run whose every step finished also exits 6 then, with its results in `result.txt`;
- Jobman could not be asked whether a claim on which a step was started is still this run's;
- the claim helper made a claim and died before writing its receipt, so nobody holds that claim's release token;
- this run's kept receipt is no longer the one recorded at claim time, or the helper's receipt file changed while the
  release ran.

Each case stays open in `state.json`. The next start of the same command deals with it before anything else, and
stops again with exit 6 while the cause remains (the last two cases need a person: check Jobman and the slice).

Exit codes: 0 all steps done, 1 a step failed, 2 bad input, 3 claim outcome unknown, 4 cap, 5 waited too long,
6 claim left open, 143 stopped.

## Claims and what the driver may touch

The claim loop is `driver.py`'s own; it calls the shared claim helper (`claim_slot.py`, unchanged) and nothing of
tpu-parity's `remote.sh`.

- **One driver per run.** A lock file per run name (`~/.local/state/vero-stage0/locks/<run>.lock`) and one per
  OUT_DIR. A second driver for the same run stops with exit 2, whatever OUT_DIR it was given.
- **Its own copies of the helpers.** At start the driver copies `remote_s0.sh`, `slice_probe.sh`, `slice_stop.sh` and
  `jobman_check.py` into `OUT_DIR/helpers/<hash>/` and calls only those copies (`remote_s0.sh` sends the probe and
  stop scripts from beside itself), so an edit to the working tree while a driver waits or runs changes nothing it
  does. Two files are not copied and are read from where they are at each call: the shared claim helper
  `claim_slot.py` (it keeps its receipts beside itself) and the E4B supervisor it loads to reach Jobman, which
  `jobman_check.py` loads too, to ask Jobman the same way. An edit to either reaches a running driver.
- **Driving the earlier version's calls.** A driver of the earlier version calls the working tree's helpers at each
  call, so these files keep accepting its call forms: `jobman_check.py RECEIPT` (the supervisor found beside the tree;
  the answer now carries the claim's status only), `remote_s0.sh stage CLAIM TAR HASH` (its single tar), `stop CLAIM
  RUN` without attempt ids, and no `S0_EXPECT_*` in the environment. The stop ends that version's launches too, whose
  records carry the session number only (see the stop below). `test_stage0.py` runs those forms against these files.
- **Claim names and receipts.** A claim's name carries the region, the accelerator, the UTC second, the driver's pid
  and a random part, so two drivers never share one. The name is written to `state.json` before the claim helper
  runs. The helper writes its receipt next to itself under that name; the driver copies it into `OUT_DIR/claims/`
  (owner-only, and the helper's own file is made owner-only too) and records the copy's sha256 in `state.json`, with
  the TPU name, zone and worker count it names. Every later command uses that copy, and only while it still has that
  sha256 and names that TPU, zone and worker count; `remote_s0.sh` also refuses a receipt that names another TPU or
  zone than the driver recorded. A copy that changed is never used: nothing more is sent on it, it is not released,
  and the claim stays open (exit 6). The helper's release reads the receipt by the claim's name only, so the driver
  puts its verified copy in the helper's place right before each release call and checks the file again after it;
  a file that changed meanwhile leaves the claim open (exit 6).
- **Phases.** `claiming` (the name is recorded and the helper runs; not metered), `claimed` (the receipt is kept;
  metered from the claim call; nothing of this run runs on the slice, so it can be released without asking the workers
  anything; this stays so through the idle probe, the staging's bucket checks and its copies to worker 0), `started`
  (a staging upload or pull, or a step, was started: every worker must confirm the stop, or the slice be gone, before
  the release, whatever the result; the staging call's id is recorded with the launches' and the stop names it),
  `orphan` (Jobman lists a claim made under the name and no receipt of it exists; metered, and nothing can be sent or
  released by this run).
- **Is the claim still this run's: before every operation on the slice.** Right before the idle probe, each staging
  sub-operation (each part's bucket check, copy to worker 0 and upload, and the pull on every worker: one remote call
  each), each state read, each step launch, each status poll round, each result read, each record and each stop (in
  the final cleanup, after the TPU lookup that precedes every stop attempt), the driver
  asks Jobman (`jobman_check.py`, read-only) whether the claim is still open on that slot, and checks the kept receipt
  as above. `jobman_check.py` prints one status word (`{"claim": "active"}` or `"closed"`) and nothing else: no run
  id, no token (Jobman uses one value as a claim's run id and as its release token), no Jobman error text. Closed
  (released, superseded, or the slot now carries someone else's claim): nothing more is sent to that slice, nothing is
  released on the old token, the local record is closed (a claim found closed on a restart is metered up to the last
  time Jobman listed it as open), and the run claims again after a pause of at least 5 minutes. That is not counted as
  an infrastructure failure, so a run whose claims keep being closed by someone keeps claiming, a pause apart. No
  answer from Jobman:

  | When | What the driver does |
  |---|---|
  | before the probe, a staging sub-operation, a state read, a launch, a result read, a record, or a stop to rerun a step in place | asks 3 times, a minute apart; then sends nothing, and the claim ends as an infrastructure failure (counted, so it cannot loop) |
  | a status poll round | sends nothing that round; the step runs on under its own limit on the worker. After 30 such rounds in a row, an infrastructure failure |
  | the end of a claim on which nothing was started | releases it without asking the workers anything (the release goes to Jobman and fails there if it must: exit 6) |
  | the end of a claim on which a staging upload or pull, or a step, was started | asks 30 times, a minute apart; then leaves the claim open (exit 6): it cannot be stopped without knowing it is still this run's, nor released without a confirmed stop. The next start asks again |
  | a restart, for a claim name with no receipt | stops with exit 3 and keeps the entry |

- **Placement.** The helper selects by region and takes the first free candidate there; the driver then checks the
  zone and the worker count. A claim in another zone, or with another worker count, is released untouched and the
  driver waits 30 minutes before the next try. So if a free slot of the accelerator in a zone that is not approved
  sorts first, it is claimed and released every 30 minutes for as long as it stays free, and an approved slot behind
  it is never reached.
- **Idle probe** (`slice_probe.sh`, sent before anything is staged). A worker is idle only when it lists its chips,
  root can read the open files of every live process, none holds a chip, and no setup or job process of the TPU user
  is running. A scan that could not read everything is "not idle". A slice that is not idle is released and counts as
  an infrastructure failure. The probe is one look before the staging; CPU-only work that matches none of its patterns
  is not seen.
- **On a restart**, an open claim in `state.json` is dealt with before the inputs are checked, the bundle is built or
  anything is claimed, so a missing input file cannot keep an earlier claim from being ended:
  - `claiming` with this run's copy of the receipt (the driver died after keeping it): the claim is recorded now,
    metered from the claim call, and ended as below;
  - `claiming` with only the helper's receipt (the driver died before keeping it): it is kept, then as above;
  - `claiming` with no receipt: a claim helper of an earlier driver still running is waited for (15 minutes at most;
    still running: exit 3). Then Jobman is asked whether it lists an open claim made under that name (the helper files
    a claim as shard `<name>-<8 hex>`). None: no claim was made, and the entry is cleared. One: the helper died after
    claiming and before writing its receipt, so nobody holds its release token. The entry becomes `orphan`, no other
    slice is claimed, and the driver stops with exit 6 until someone closes that claim in Jobman; then its time is
    counted and the run goes on;
  - `claimed` or `started`: ended as at the end of any claim, after Jobman confirms it is still open and this run's.
    Closed: nothing is sent and only the local record is closed. `started`: the run's work is stopped on every worker
    (confirmed) before the release.
- **Stopping a run's work** (`remote_s0.sh stop` -> `slice_stop.sh`, on every worker):
  1. It first writes a stop marker `~/vero-s0/runs/<run>/logs/stop.<attempt>` for every launch and staging call the
     driver made on the claim. `remote_s0.sh run` refuses to start a launch whose marker exists, `s0_host.sh` checks
     for it after its worker checks and again right before the step starts, and a staging upload or pull checks it
     right after recording its session, so one that reaches a worker after the stop (an SSH call that outlived a dead
     driver, say) does not start.
  2. It ends only processes this run started there, from one read of the process table (`/proc/<pid>/stat`), each
     identified as a process (number and start time) and identified again right before every signal: the members of
     a session a launch or staging call recorded in `<name>.<attempt>.sid` as its session id and its leader's start
     time, while the process with that number still has that start time (then it is the launch's dispatcher, or the
     staging call's worker script); and the processes that descend from those, parent by parent (a child that left
     the session is still its parent's). A record an earlier version wrote with the number only counts while its
     leader is alive, the TPU user's, and started within 5 seconds of the record's time (the leader wrote it as it
     started). Where a process sits counts for nothing (a log reader in the run's directory is not touched), no
     command name or command line is matched (nor a log collector that names the run's files), and no process's
     environment is read.
  3. A recorded session whose leader is gone while processes still carry its number cannot be told from a later,
     unrelated session with the same number: those processes are counted and not signalled, the answer is
     `STILL_RUNNING n unverified=u`, and the driver keeps the claim. `s0_host.sh` ends everything in its own session
     before it exits, so this happens only when a dispatcher was killed outright (its children are then no longer
     its descendants either).
  4. A process table that cannot be read is never "nothing left": the answer is `STILL_RUNNING scan_failed`.

  The stop relies on the rule that no step starts a session of its own (`test_stage0.py` checks the step files for
  `setsid`, `nohup` and `start_new_session`); one that did would still be found by its parent while that lives. A
  release follows only when every worker answered `KILLED`, or the slice is gone.
- **Replies over SSH** are capped on the worker: at most two lines of 1,600 characters per worker and call. Nothing is
  copied back.

The claim helper (`experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/claim_slot.py`)
is shared and was left unchanged, so the driver cannot remove its limits:

- It takes the first free candidate of the accelerator in the region (see Placement above).
- It takes only a slot with no reservation and no assigned experiment. A slot that carries one is skipped: a stale
  assignment left by a PAUSED or COMPLETED experiment, and also a live one, even to this run's own experiment. If the
  only usable slice has one, the driver waits. `python3 harness/hx.py tpus --release-stale` clears the stale ones; a
  slice meant for stage 0 must be left unassigned in Jobman for this helper to claim it.
- It files stage-0 claims under the E4B sweep experiment, so stage 0 depends on that experiment staying ACTIVE in
  Jobman. If it is completed or paused, every claim is refused and the driver waits, with usable capacity free.

While no slice is free the driver writes the helper's own reason to `driver.log`, on the first try, whenever the
reason changes, and once an hour, so either case shows there.

## The logit check

`host/logits.sh` on worker 0, one JAX process: on its four chips on a v5p-32, on its CPU on a v6e-32 or v6e-64
(`--logit-device`; see Device below). `host/logits_golden.py` makes the Hugging Face side.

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
  the gate is reported (`kl_flash=`) and does not fail the step. On a CPU check there is no flash run (flash is a TPU
  kernel): the result line says `kl_flash=not_measured_cpu`.
- **Device and weights.** float32 weights everywhere (`--logit-weight-dtype` still accepts bfloat16 for a TPU check).
  On a v5p-32 the check runs on worker 0's chips. On a v6e-32 or v6e-64 it runs on worker 0's CPU (about 708 GB of
  RAM; `JAX_PLATFORMS=cpu hardware=cpu`, the MoE dense with `megablox=false sparse_matmul=false`): on 2026-12-06 the
  checker ran out of HBM on one v6e worker's four chips (XLA E0100), even with bfloat16 weights. The device and the
  dtype are in the result line (`device=`, `weight_dtype=`) and in the step's key.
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
  `CONVERTED.json` only if the snapshot, the conversion settings, the checkpoint's commit record and its checkpoint
  metadata (`_CHECKPOINT_METADATA`, which a fresh conversion must also leave) still check out; `data` empties and
  refetches a local copy that is not exactly the listed shards.
- `logits` keeps each finished check's KL row in the bucket under its key. A later attempt uses a stored row only when
  its values are three finite numbers (each under the gate, for the gate's run); the row's own flags are not trusted,
  and an unusable row is measured again. The row keeps three significant figures, so a gate KL just under 0.03 can
  read as 0.03 from the store and is then measured again.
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
  counted and hashed against `report.json`, a maximum update count, a per-update chip-memory line, an image assertion
  (EVERY batch must carry an `images` array of (rows, 1, 672, 960, 3) float32 with a non-zero image on every real row,
  else the trainer stops before that batch is trained: MaxText's loss would otherwise run without images; one
  `SFT_IMAGE_CHECK` line per microbatch, and `host/sft_run.py` fails the step on any loaded or completed microbatch
  without its own line), and a
  digest line per loaded microbatch (SHA-256 over that worker's inputs, targets, positions, segmentation and images,
  and its count of loss-counted targets).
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
  | Stop for the resume | as soon as step 20 is committed (microbatch 21 loaded) | as soon as step 10 is committed (microbatch 11 loaded) |
  | Last update (21) and its checkpoint | trainer step 42 | trainer step 21 |
  | `learning/total_weights` per micro-batch | the rows' response tokens | the same plus a constant 32 placeholder rows × 19,456 = 622,592 |
  | Compared across the resume | every worker's digest of each microbatch it loaded after step 20 before the stop; their `total_weights` (workers' count + placeholder constant, or MaxText's line) against MaxText's after the resume | the same after step 10 |

  The gate's numbers are in optimizer updates everywhere; `host/sft_run.py` (`plan()`) derives the trainer steps, the
  placeholder rows and the `total_weights` constant from the layout, and the restored update is the restored trainer
  step divided by the factor. Tensor parallelism is never above 2 (the model has 2 global KV heads).

  A v6e-32 layout is kept as a supported option, not one of the two runs: fsdp16 × tp2, per-device batch 0.5,
  `allow_split_physical_axes=true`; 32 rows loaded, 16 trained (four of eight workers load real rows); factor 2, so
  the trainer steps are the v5p-32's; `total_weights` carries 16 × 19,456 = 311,296.

- Worker 0 first runs a CPU preflight (`host/sft_preflight.py`): the parquet through MaxText's
  `vision_sft_preprocessing_pipeline`, checking the image array shape and dtype, a non-zero image per row, the
  282-token expansion, one `<bos>` / one `<eos>` per row and the target count, and reporting the number of dataset
  shards `datasets` sees. Once a batch exists, anything wrong with it fails the step: a batch without `images`, with
  another shape or dtype, or one that cannot be read. Only when the pipeline cannot be set up on the CPU at all does
  the result line say `preflight=pipeline_unavailable`; the step then goes on with the tokenizer-level checks, and the
  trainer's image assertion on every worker still stands between it and training without images.
- `host/sft_run.py` runs on every worker. Workers agree through create-once objects under `sft/<key>/ctl/`. Each
  worker publishes the hash of the plan it computed (`ready-w<k>`); worker 0 refuses to start unless all agree, and
  its `go-<n>` carries the hash, which every worker checks before it starts its trainer.
- A launch that owes the deliberate stop reserves its stop number first (`STOP-<seq>.json`, create-once, before
  `go`): only that launch may issue and record stop `<seq>`, and a launch that finds the number taken starts no
  trainer (`another_leader`).
- The deliberate stop comes as soon as the update-10 checkpoint is committed: once worker 0's trainer has loaded the
  microbatch after it (it does so right after the save), one listing confirms the commit and the very next bucket call
  is the stop marker, whatever update the trainers are in. (Tunix logs "completed step: N" only after step N+1 was
  dispatched, and every second of delay narrows the window before the update-20 checkpoint.) The marker carries worker
  0's wall time. Every other worker (polling every 5 s in such a launch) waits, while its trainer runs, until the
  trainer has loaded the first microbatch after the checkpoint, stops it if it still runs (TERM, then KILL, to the
  process group, confirmed gone), records durably the digests and target counts of the microbatches it loaded after
  the checkpoint (`stop-<seq>/pre-w<k>.json`, possibly none) and acknowledges: whether its trainer had ended before
  the marker's time, whether its process group is gone, the exit status and exit time. Worker 0 stops its own trainer
  after the acknowledgements (at most 60 s after the marker), so it always has the digest of that microbatch.
- What a clean deliberate stop is: the update-10 checkpoint was committed before the marker was written; when the
  marker was written every worker's trainer was running; afterwards every worker's process group is gone; and no
  checkpoint later than update 10 is committed. In a multi-host JAX job the other processes usually abort once one is
  stopped, so ANY exit after the marker, with any exit code, worker 0's included, is part of a clean stop; a crash or
  exit BEFORE the marker fails the step (with the crash's own reason, else `stop_unclean`). A trainer counts as ended
  before the marker when its exit time (recorded by a watcher thread on its own VM) is earlier than the marker's
  time; one still running when its worker saw the marker ended after it, and a crash seen with no marker in the
  listing that followed ended before it. A process group that survives fails the step (`trainer_not_stopped`), a later
  checkpoint too (`later_checkpoint_committed`). Worker 0 must have recorded its digest of the first microbatch after
  the checkpoint; the other workers' digests are compared where they exist (a worker that aborted before loading it
  has none). The stop counts as executed (`STOPPED-<seq>.json`, with every worker's record) only when all of it holds;
  worker 0 waits for the acknowledgements with a deadline (`workers_not_stopped`).
- The same command starts again. Only the first launch after `STOPPED-<seq>.json` is the deliberate resume: every
  worker must restore update 10, report a positive count of skipped microbatches equal to the checkpoint's trainer
  step, and reload each microbatch it loaded before the stop with the same digest (worker 0 always has at least one;
  a worker without any compares nothing, and the result line counts the workers compared, `resume_digest_workers=`).
  Each writes its comparison under its own launch (`stop-<seq>/post-<attempt>-<n>-w<k>.json`, naming launch and
  slice), and worker 0 writes `RESUMED.json` only from a complete set of the current launch's records: comparisons left
  by a launch lost halfway through its resume are never counted. The `total_weights` comparison across the resume
  must show no difference, and at least one microbatch when every worker had its digest (the workers' count sums over
  all of them); every logged `total_weights` must be the parquet's count for that microbatch plus the layout's
  placeholder constant.
- After a preemption the step starts over on a new slice. The trainer restores the latest committed checkpoint. A
  reserved or issued stop that was not executed counts for nothing: the restore is an ordinary one and a new stop is
  made under a new number. `STOPPED-<seq>.json` without `RESUMED.json` means only the resume is owed; a checkpoint
  later than update 10 committed at that point fails the step (`resume_restored_<n>`). `records/` gives the loss of
  update 1 and the pre-stop `total_weights` even though the slice that measured them is gone.
- `DONE.json` is written only after every worker acknowledged the end, carries the plan hash, and is honoured later
  only for the same plan. If the last checkpoint is already committed and only `DONE.json` is missing, nothing is
  trained, and the result is made from the records (`finished=from_records finished_by=<launch>/<n>`) only with the
  proof the launch that trained the last update left: worker 0's `end-<n>.json` (written after its trainer exited 0 at
  the last step) and every other worker's `finished-<n>-w<k>.json` with exit status 0, and the record of the last
  update's loss. Without it the step fails (`final_unverified`): a committed checkpoint does not show that every worker
  finished, and a new slice's records prove nothing.
- Before a trainer starts, a trainer of an earlier launch still alive on the worker (found by its command line,
  `base_output_directory=` this step's prefix) is stopped, or the step fails (`stale_trainer`). This matters because
  Orbax treats a step folder without `commit_success.txt` as unfinished and replaces it when that step is saved
  again: a replayed step after a lost save removes what was there, so no other writer may still be at work. The E4B
  SFT runs replay a lost save into the same prefix in the same way; the check here only covers the worker's own VM
  (a writer left on another slice is not seen).
- Failures (never `infra=1`): `oom` (a trainer log shows `RESOURCE_EXHAUSTED`, "out of memory" or the HBM cap
  message), `nonfinite_loss` (the worker's check or MaxText's NaN / Inf abort), `images_missing`,
  `image_check_missing`, `resume_restored_<n>`, `later_checkpoint_committed`, `resume_data_skip`,
  `resume_data_differs`, `resume_data_unchecked`, `data_count_differs`, `plan_mismatch`, `another_leader`,
  `stale_trainer`, `stop_unclean`, `trainer_not_stopped`, `final_unverified`, `workers_not_ready` / `_stopped` /
  `_resumed` / `_finished` (deadlines in elapsed time, however slowly the bucket answers), `no_deliberate_resume`,
  `no_layout`, `too_few_rows`, `preflight`, `trainer_failed`. One worker's failure makes every worker fail with the
  same reason (an out-of-memory report wins).
- Every checkpoint is kept (three of them, each a full fp32 train state), so nothing is deleted from the bucket.

**`export`** (`host/export.sh`, worker 0, CPU).

- MaxText's `to_huggingface` with `use_multimodal=true` writes each model straight into the bucket (3 GB shards). It
  stages up to four shards in its temporary directory, which the step points into its own work directory, where the
  free space is checked; the checks then hold one shard at a time.
- `host/export_check.py` compares every exported tensor with the snapshot: all 1,013 covered (657 language model,
  355 vision tower, 1 projector), same shape and dtype, a byte span of exactly numel × the dtype's size (the
  snapshot's too), no NaN or infinity in any tensor (a non-finite value never counts as "changed"); the exported
  `model.safetensors.index.json` lists exactly those tensors, each at the shard that holds it; base round trip within
  two adjacent bf16 values per element (counted in bf16 steps, not as a relative error); trained vision tower
  bit-identical to the base export (the gate's frozen encoder; a profile eval of a checkpoint whose encoder trained
  checks the tower against that checkpoint instead, `verdict vision`: see Run profiles); language model changed. In the trained model an element more than two bf16 steps
  from the snapshot is training, not a fault (21 Adam updates at 1e-5 move small weights by many bf16 steps); a tensor
  that cannot be compared element by element fails both models.
- `host/export_projector.py` reads the projector from each checkpoint as it is stored (the leaf's dtype from the
  checkpoint's metadata, read in that dtype, nothing cast). The gate: the trained checkpoint stores it in float32; it
  differs from the multimodal base checkpoint's, float32 against float32 (20 updates at 1e-5 can round away in bf16);
  and the exported bf16 projector equals that float32 tensor rounded to bf16 in every element (the base export
  likewise equals the base checkpoint's). How many bf16 elements changed is reported separately.
- The snapshot's own `config.json`, `generation_config.json`, `processor_config.json` and tokenizer files are stored
  beside the weights and are what gets served; the difference of MaxText's generated config is recorded.

**`serve`** (`host/serve.sh`, worker 0, one TP4 engine on its four chips).

- Engine: the RL runtime's vLLM `0ba2aa35` + `tpu-inference 0.0.0.post2`, whose native JAX
  `Gemma4ForConditionalGeneration` must be the class that loads: checked from the package's registry and on the model
  the engine's runner holds (the path Tunix's vLLM sampler uses). A runner that cannot be inspected fails the step.
- Each image is resized to 960×672 with PIL BICUBIC before it reaches the engine, so the engine makes exactly 280
  image tokens from the pixels training saw. The prompt is the shared format with one image part, sent as token ids;
  the engine's prompt token ids must equal MaxText's expansion.
- 64 ChartQA test questions (`lmms-lab-encoder/ChartQA` @ `9e63b7df`, sha256 pinned in `serve.sh`): 32 human and 32
  augmented, chosen by sha256 of the row index. Temperature 0.6, top-p 0.95, up to 16,384 new tokens, stop on `<eos>`.
- Image use: matching prompt ids do not show that the model used the image (the engine expands the ids before the
  model runs). For three questions a greedy 16-token decode with top-20 log-probabilities is made with the real
  image, with it again, and with another question's different image under the same prompt ids, in a slot order that
  rotates from question to question; every one of these requests must come back with MaxText's expansion as its
  prompt ids (`prompt_ids`). The other image must move the output distribution by at least 0.01 in log-probability
  and at least 4 times what the repeat moved it, over tokens both top-20 lists hold; lists with no token in common
  prove nothing and fail (`image-evidence.json`, else `image_not_consumed`). Missing log-probabilities, a position
  whose list lacks the chosen token or holds a NaN, or a chosen token without a finite log-probability fail the step
  (`probe_logprobs`).
- Scoring: Vero's ChartQA rule from the vendored files under `vero/` (source and hashes in `vero/SOURCE.json`), and
  `shared_format.parse` for the format, credited only when the generation's last token is `<eos>` (a row scored on its
  own without that record gets none). Only rows of type exactly `human_test` or `augmented_test` are asked.
- A greedy 64-token probe with top-20 log-probabilities on one image prompt is saved as `probe.json` (its returned
  prompt ids must be MaxText's expansion, else `prompt_ids`; its log-probabilities are held to the same rules). The comparison
  with MaxText's logits is **not implemented**.
- An engine that does not fit the worker's chips ends the step with `reason=engine_oom`, not `infra=1` (the patterns
  include tpu-inference's `total_hbm_used_gb ... exceeds total_hbm_limit_cap_gb`). tpu-inference's own table lists
  this model with images as "not enough HBM" on v6e. A download that did not arrive for a passing reason is
  `infra=1`; a 404 or refusal, a full disk or a dependency conflict is a plain failure. A retry on the same VM first
  removes what an earlier attempt left in its model directories.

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
| `driver.py` | Controller: its own claim loop (claim, placement check, idle probe, staging, steps, retries, release, recovery of a claim an earlier driver left open), with the shared claim helper and tpu-parity's command runner and release rule |
| `remote_s0.sh` | Controller to VM, every call the driver makes: probe, stage the hashed file set through the zone's bucket in two parts (one call per sub-operation; the single-tar form of the earlier driver too), start a step under an attempt id, poll one status line, read result lines, record a result, read the state line, stop |
| `slice_probe.sh`, `slice_stop.sh` | Sent as text over SSH: is this worker idle (fail closed); mark the claim's launches stopped, then end what one run started on this worker |
| `jobman_check.py` | Controller, read-only: is this receipt's claim still open in Jobman on the same slot; is there an open claim made under this claim name. Prints one status word |
| `build_bundle.sh` | The runtime bundle: rebuilds `maxtext-patched.tar.gz` from `~/repo/maxtext-vero-sft` (working tree, reproducible) and copies the OLMicro plugin, tunix and tpu-inference tarballs, the tpu-inference patch and tpu-parity's `host_setup.sh` and `pipeline.sh`. The 2a training bundle (below) is built with it into `../runs/chart-sft/train-bundle` |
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
| `host/pdata.sh`, `pdata_check.py`, `host/psft.sh`, `host/pexport.sh` | The run-profile steps (below) |
| `test_profile.py` | Local tests of the run profiles and their steps: `python3 -m unittest test_profile` |

## Run profiles (the chart SFT sweep and its auto-eval)

`driver.py --profile PROFILE.json` drives the same claim loop, staging, retries and release through a profile's steps
instead of the gate's. Without `--profile` the gate's behaviour, tables, plan and staged set are what they were and
`test_stage0.py` and `test_stage0_steps.py` pass unchanged, but its step KEYS differ from `stage0/`'s: this copy's
`s0_host.sh` and `host/common.sh` changed, and both are shared files of every gate key. A gate driven from here would
miss the gate's recorded results and run its steps again. **The gate launches from `stage0/`; this copy is for the
profiles.** (`stage0/` also hashes the data builder and the prompt files, so editing those changes a future gate launch's
keys too.) The profiles of DESIGN.md stage 2a are in
`../chart-sft/profiles/`: `train-base.json` (shared), `train-lr5e-6.json`, `train-lr1e-5.json`, `train-lr3e-5.json`,
and `eval.json`, which `../chart-sft/auto_eval.py` extends once per committed checkpoint.

| Step | Runs on | What it does |
|---|---|---|
| `pdata` | every worker, every claim | The profile's parquet (equal shards, a test set excluded), built ONCE per region and shared by every run with the same inputs (the learning rate is not one of them). The builder is whoever creates the build lease's next generation, `lease/LEASE-<n>.json` (create-once at a fixed path, so one winner per generation); it is free when absent, released (`end-<n>`, written on any exit) or stale (no start or heartbeat `hb-<n>-<t>` for 20 minutes). The generation is a fencing token: checked before the upload and right before `DATA.json`, so a builder that was taken over publishes nothing and waits for the new builder's data. Disk and RAM are checked before a lease is taken; an earlier attempt's build in the cache is removed first. Waiting lasts until the step's own limit (less 30 minutes). Every worker keeps one copy per data key in `~/vero-s0/cache/data/` and takes all shards: which processes load real rows is decided by MaxText's mesh at run time, the HF pipeline counts the shards from the glob, and the overlay worker hashes every listed shard |
| `psft` | every worker | SFT with the gate's recipe changed only by the profile (`host/sft_run.py recipe`: the learning rate, the caps and length, a checkpoint every ceil(updates / k) updates and at the end, keep = their count + `keep_extra`), no deliberate stop: every launch restores the latest committed checkpoint. Bucket prefix `<group>/<run>/psft/<train key>/`: the train key covers what changes the trained weights or which checkpoints are saved and kept (the data's identity and caps, shards, excluded test set, and what the worker's data key reads beyond the staged files: the tokenizer pin and the excluded ChartQA parquet's pinned SHA-256; the base, the slice, the gate recipe, the learning rate, whether the vision encoder trains; the checkpoint period, `keep_extra`, `max_updates`, `min_updates`), never code, watchdogs or host checks. With `sft.train_vision_encoder: true` (the 2a sweep, user 2026-12-13: "no we want to train vision encoder") the vision encoder trains with the language model at the same learning rate: the derived recipe sets `freeze_vision_encoder_params=false` and adds `remat_policy_for_vit=full` (each of the 27 encoder blocks rematerialized: the fork's per-block remat), and the overlay worker refuses to start unless MaxText's resolved config says the same and the MaxText tree has that remat (`SFT_VISION_ENCODER`); such a profile must pin its bundle (`bundle_sha256`). At the start of every launch, before it writes any record, worker 0 writes the plan create-once or matches the stored one (`PLAN.json`: mpu, planned updates, total, train key, `vision_encoder` trained or frozen; a launch with another plan stops with `plan_record` and writes no record at all, its failure line included). A record's identity is its checkpoint (path, step, update x mpu), not `plan_id`, and a stored result is taken by a launch with the same schedule, so every launch that passes the plan check writes and accepts the same records. Worker 0 records every committed planned checkpoint create-once (`committed/u<update>.json`) at the start of each launch, before anything can end it, and whenever it lists them; its phase lines name them with the plan and the update reached, and so does a failure line (`committed=... mpu=... planned=...`; a list too long for the status read is shown as `long`), so the driver's `OUT_DIR/checkpoints.json` misses none. A trainer without progress for `stall_s` fails the step |
| `pexport` | worker 0 | One recorded checkpoint (the eval profile names it), exported with stage 0's checks; the base export is made once per base tag and code and shared (`base-export/<tag>-<key>/BASE_EXPORT.json`; it also keeps the base checkpoint's vision tower as a fingerprint, `tower-base.json`: float32 hashes per tower tensor). The training run's `PLAN.json` is always read (none yet: `not_yet`; one that names no `vision_encoder`: `plan_mismatch`) and decides the tower check. Frozen: the exported tower bit-identical to the base export (the gate's check). Trained (`export_check.py verdict vision`): the checkpoint's tower is read as stored before the export (`export_projector.py --tower`, every tensor float32), each exported tower tensor must be that tensor rounded to bf16 in every element (compared shard by shard), and every one of the 355 tower tensors must differ from the base checkpoint's in float32 (a frozen or partly frozen encoder fails `vision_unchanged`); the trained tower's fingerprint and the `PLAN.json` read are uploaded with the checks. Without its record (worker 0 died between Orbax's commit and the record), a checkpoint of the training run's own plan (`PLAN.json`, which psft writes create-once under the train prefix at its first start: the update must be planned there and the step must be update x its mpu; `eval.mpu`, when given, must match; no `PLAN.json` yet: `not_yet`) whose commit is whole under that prefix is taken too (`record=absent` in the result line and `EXPORT.json`; no record is uploaded with the checks, and a local one from an earlier attempt is removed first); in neither place: `not_yet`. A recorded checkpoint whose listing answered without its committed objects: `checkpoint_missing` (the watcher retries both a bounded number of times); a Storage call that failed otherwise: `infra=1` (rerun in place) |
| `cserve` | every worker | The visual protocol (`../eval/visual_protocol.json`, staged as `protocol/visual_protocol.json` with every cserve run and in cserve's key only) is read once into OUT_DIR and checked first, by the driver before it claims and on every worker before anything is generated (`ceval_tasks.py protocol-check`: every cserve-own file and the snapshot pin it names staged with its sha256 and no other, the bundle likewise, its cserve inputs digest recomputed as the builder computes it, which adds `host/setup.sh`; the serve setting with `ceval_tasks.SERVE_DEFAULTS` filled in on both sides; the ChartQA pin and chip split, from the staged `host/common.sh` on the driver and as run on the worker); otherwise `protocol_stale` (not infra: the watcher fails the eval with an ALERT; rebuild and review the protocol). Then it is hashed on the worker: `visual_protocol=<12 hex>` in the result line and `visual_protocol_sha256` in `EVAL.json` (never written into a file the protocol names); the watcher keeps it in the ledger. `../chart-sft/cserve.sh`: one TP4 engine per worker on its share of the 2,500 ChartQA test rows and the 1,000 dev rows, worker 0 merges and scores (Vero's ChartQA rule; `chart-sft/dev_score.py` in a process of its own) once every worker's generations AND engine record are there; `EVAL.json`. Its key covers everything inference and scoring read (the prompt files, the dev rows, the dev questions' rule, the chart files, the Vero files) |

What a profile sets, and how it reaches the steps: `group` (the bucket prefix group, not `stage0`), `steps`, `region`,
`acc`, `run`, `base_tag` (the converted base to use: profile steps never convert one), `bundle_from` (a bundle copied into
`OUT_DIR/bundle` at the first start, never rebuilt), `bundle_sha256` (the MaxText tarball the run must use: a bundle with
another one stops the dry run and the start before anything is staged or claimed), `stage` (staged name -> file, relative
to the experiment folder), `rows_file`, `data`, `sft` (`sft.train_vision_encoder`: true trains the vision encoder too;
false or absent is the gate's frozen encoder, one train key), `serve`, `eval`, `require_done` (`GROUP/RUN:STEP...`: steps another run must have recorded;
`pdata` and `psft` check it on worker 0 before anything else), `evict_runs` (finished runs whose downloads on a worker
may be removed for room; default none), `step_max_h`. They reach the hosts as `S0_*` variables (the dry run prints them)
and enter the profile steps' keys. A profile's runs keep their large downloads and scratch in `~/vero-s0/cache/` (the
snapshot, the data, data builds, the served model copy, the export's scratch: one copy per worker for all run names).
`s0_make_room` frees room only there (and in the runs `evict_runs` names), never another run's files, the gate's
included, and never what the calling step uses. So on a VM the gate used, its 52 GB snapshot stays unless the profile
names the gate run in `evict_runs`, and a step short of disk fails with `disk` / `data_disk`. A new committed checkpoint
clears the run's count of infrastructure failures in a row. `driver.py --recover-only` ends a claim an earlier driver
of that OUT_DIR left open (asking Jobman first) and claims nothing; `chart-sft/auto_eval.py` uses it for an eval whose
driver died holding a claim. At the end of every claim on which work started (and on a recovery), one read on worker 0
lists psft's committed-checkpoint records (`s0_host.sh ckpts`: the listing, then each record read on its own, 16 at a
time, tagged with its name; any error of either, or an object that does not hold exactly one JSON record of its own
update, is a failure, never an empty or partial list; parts of 200 updates and a closing summary with the count, a hash and an
end sentinel, so the list's length never matters and a cut reply is never taken) and merges them
into `checkpoints.json` (`reconciled: true`). Every claim that starts psft first sets `reconciled: false`, so only that
claim's own successful end read sets it true again; a read without a whole answer, or a slice gone before it, leaves it
false, and the next claim's end (or `--recover-only` of a claim left open) reads again. Neither that read nor a `checkpoints.json` that cannot be written
keeps a claim from being stopped and released (logged as ALERT, written again with the next note). The file also keeps
the plan (`planned`), the furthest update reached (`progress`) and `finished`; the watcher queues a planned checkpoint
no record names once the training finished, or once the file is unreconciled and the training is 20 updates past it
(the plan's last update once reached, with no margin and whatever the last read said: there is no later progress to
wait for, and its record may come after the read or never; pexport's checks decide).
The driver takes an update list (and `mpu`) only from a line it knows whole: psft's phase lines end with `end=1`, its
result lines with its step key (then the fold's `workers=`/`worker=`); a line a read may have cut gives none. A whole
claim-end read is merged like any other note (a read that lists fewer removes nothing; an update a whole line names
replaces a local entry of that update at another step); then an entry that is not a planned checkpoint at step update x
mpu is removed (logged). An OUT_DIR belongs to one run name, region, slice and, for a profile, bucket group and
(for training) train key (`run.json`): a start with another group or train key is refused, index or not
(`--recover-only` does not check the group, so a recovery can always stop and release). A training start whose
OUT_DIR's `checkpoints.json` names another train key, group or run is refused (use a new run name and OUT_DIR); a start
replays only `result.txt` lines of its own psft key; the watcher builds no candidate from a file whose entries are not
all its own train key's; when the index names another step for a label's update (an entry a read repaired), a row not
done is replaced once its driver has ended and the new checkpoint queued, a done row keeps its result. Its labels are `<run, first 24 characters>-<8 hex of group and whole run>-<key6>-u<update>`
(at most 49 characters, so every run name the driver accepts gives an eval run name within 60). A profile run's
`run.json` carries `format` (`RUN_FORMAT`, now 6): a start refuses an OUT_DIR of another or no format, `--recover-only`
ends a claim in an OUT_DIR of any format (its staged scripts from `launch.json`; the earlier one-line claim-end reply
is taken for a recovery only). Nothing has run on any earlier format: the sweep starts fresh on this one. Lists too
long for a line (phase lines, the DONE and failure tokens) are shown as `long`, never cut; a plan of more than about 50
checkpoints therefore reaches the watcher only through the records (no planned-queue fallback for it).

**The trained vision encoder and its bundle (2a; user 2026-12-13 "no we want to train vision encoder").** The gate
trains with the encoder frozen (`freeze_vision_encoder_params=true` in `host/sft_recipe.json`, a stop_gradient on the
encoder output in the fork's `layers/encoders.py`); the gate recipe and the gate's own steps (`sft`, `export`) are
unchanged. The 2a profiles set `sft.train_vision_encoder: true`: one learning rate for the encoder and the language
model, no per-group rate. Training the encoder needs the fork's per-block encoder remat (`models/gemma4_vision.py`
`vit_remat_policy`, ported from the RL fork; without it every block keeps its float32 activations and the attention
weights over all 2,520 patches of each image for the backward). The gate's bundle (`mt09e0f343078e`) has no such remat,
so the training profiles use their own bundle, the **2a training bundle**: the gate's fork tree plus that file and its CPU
test (`tests/unit/gemma4_vision_remat_test.py`), nothing else. It is built once on the controller,
`bash build_bundle.sh ../runs/chart-sft/train-bundle` (reproducible: the same tree gives the same sha256), and
`train-base.json` names it (`bundle_from`) and pins its MaxText tarball (`bundle_sha256`): every LR run copies that one
bundle into its OUT_DIR, and a bundle with another tarball stops the run before anything is staged. The parameter tree
is unchanged, so the gate's converted base (`base_tag` `mt09e0f343078e`) still loads; the train key does not cover code,
the bundle included: a new bundle pinned under the same settings resumes the same train prefix (accepted, Codex
c20261213-002741: that is how a launcher or fork fix resumes; a change that alters what trains needs a new setting or
run name). The pin is checked at every start and every dry run (a missing `bundle_from` stops both), never by
`--recover-only`. The eval profile and the visual protocol keep the gate's bundle (serving runs vLLM's own Gemma 4
model on the exported weights, never the remat). A VM that switches between a training and an eval claim rebuilds its
runtime (`setup` rebuilds when the bundle differs), which costs setup time, not correctness.

Profile runs yield like the gate (user 2026-12-07 "rl-zero should come ahead of Vero"): before each claim on a v6e slice,
a driver whose `--yield-to` RL-Zero driver (default `olmicro-rlzero-central1`, `olmicro-rlzero-full-central1`; `''` for
none) is live and holds no claim waits instead of claiming (a slice it already holds is kept), and the auto-eval watcher
starts no new eval driver meanwhile (a recovery still runs).

Operator notes:
- Do not change the prompt files (`data/prompts/`) or the data builder mid-sweep: evals already done keep their scores,
  later checkpoints would be scored with the new prompt, and the train runs' data key would change.
- `evict_runs` must name only finished runs: their downloads on a worker are removed while nothing guards a reader.
- The data lease's staleness compares times written by different VMs: their clocks are assumed NTP-synced. A clock far
  ahead keeps a dead builder's lease live past the waiters' limits; one far behind lets a live builder be taken over.
- The other runs of the sweep are best started once the first run's `pdata` is done (the launch commands do this): a
  run that starts waiting more than 1.5 hours before the builder took the lease can reach its own limit first.

## Not verified
For the run profiles (the chart sweep), beyond everything below:

- **A trained vision encoder on TPU.** Its memory and speed at fsdp32 x tp2 with half an image per chip (the remat
  keeps each block's input, about 12 MB per image per block in float32, and recomputes one block at a time; the
  encoder's forward is about 2% of a 5,376-token row's decoder FLOPs) are unmeasured, and so is the first step's
  compile time. The per-block remat inside the SFT trainer's own step (`MaxTextPeftTrainer`: jax.value_and_grad over an
  NNX split/merge under nnx.jit) and one Adam update moving every tower parameter are checked on CPU only, with the
  bundle's Tunix (`tests/unit/gemma4_vision_remat_test.py`).
- **The served model's logits against MaxText's with a trained tower.** Stage 0 measured the serve-vs-MaxText gap with
  the base tower; a trained tower's gap is not measured. `pexport` proves the exported tower is the checkpoint's
  (rounded to bf16), not that vLLM's Gemma 4 vision path computes what MaxText's does with it.
- **The tower mapping on a real checkpoint.** `export_check.TOWER_MAP` agrees with the fork converter's mapping and
  hooks on a tiny real encoder (checked once on CPU, not a checked-in test), and `export_projector.py --tower` reads
  small Orbax checkpoints (NNX-style and items-style paths, bf16 and float32: `test_stage0_steps.ExportProjectorCase`,
  which needs JAX and Orbax and is skipped on the controller's python); the tunix 26B checkpoint's exact leaf paths
  are first read on the TPU VM.

- **The lease's fencing is not atomic with publication.** A builder checks its generation right before `DATA.json`;
  one that stalls between that check and the create-once write can still win `DATA.json` after a takeover, and one
  that stalls in its upload can finish it under its own `<attempt>-g<n>/` prefix. Either way the published data is one
  complete build of the same inputs (create-once picks one marker); a late upload leaves unreferenced objects.
- **Waiting limits after a takeover:** a takeover late in a builder's window followed by a long rebuild can outlast a
  waiting run's own limit (`data_wait`; the run stops and is restarted by hand).
- **The profile cache is shared by every profile run on a VM.** A launch of an earlier claim that reaches a worker after
  the next claim's idle probe (the stop markers are per run) could remove `cache/serve-model` or a build another
  eval is using; only the gate's run-local files are guaranteed untouched. The same holds for the checkpoint tower
  dumps in `cache/export-scratch` (Codex c20261213-004540): one removed mid-export fails that export's shard checks,
  never passes them.
- **A receipt-less claim** (the claim helper died between claiming and writing its receipt) still needs a person to
  close it in Jobman (manual closure); until then the eval holds a watcher slot (stuck).
- **Lease race after a failed upload** (accepted, Codex c20261206-184847): a builder whose upload failed releases its
  lease and a waiter takes the next generation; if the failed builder's late objects land under its own
  `<attempt>-g<n>/` prefix meanwhile, they stay unreferenced (DATA.json is create-once and names one complete build).
- **Two generations per row after a preemption** (accepted): a cserve launch lost before `EVAL.json` exists runs
  again from the start on the next claim (`gen/<launch>/`), so its 1,000 dev rows and 2,500 ChartQA rows are generated
  a second time; the cut launch's files stay unused and the result comes from one complete launch (`EVAL.json` is
  create-once). It costs a second serve, not a second result.
- **Stale-stop window** (accepted): the claim-end checkpoint read runs after the last ownership check and before the
  stop, so a slice reassigned in between gets the read (read-only, worker 0) and the stop markers a little later than
  before; the stop itself is unchanged.
- **An eval driver's own claim loop is unbounded** (accepted, Codex c20261206-193010): the watcher's budgets count
  driver exits, and eval drivers run `--cap inf --max-wait-h inf` (the user's no-cap rule). A claim helper that keeps
  returning a v6e-64 in a zone outside the profile's (`unfit`: released at once, no setup) or repeated preemptions keep
  one driver claiming; each `unfit` claim costs a claim and a release, not chip-hours of work. `claim_slot.py claim`
  takes no zone filter, so the profile's zones are not passed to it.
- **Label hash clashes** (accepted): the 8 hex of the group and run name can still collide for names built to collide
  (two such runs with one train key and update share a label; the ledger logs the path mismatch and evaluates one).
- **A custom `evict_runs` that names the gate run** lets a profile step remove the gate worker's local downloads under
  disk pressure; the stock profiles name none.
- **An eval launch for a checkpoint queued from the plan** claims a v6e-64 and runs setup before pexport can say
  `not_yet`; with the default `--max-waits 6` a checkpoint that never gets a record costs up to 7 such short claims
  over about 20 hours. A training driver killed (not stopped) mid-claim leaves `checkpoints.json` as its last note
  said, and possibly `reconciled: true` from an earlier claim: the read happens only when that driver is started
  again (or with `--recover-only`), which its open claim needs anyway.
- **`--recover-only` on a reassigned VM:** a stop sent after the last ownership check can still write stop markers on
  that VM, and its process scan covers the run name.
- **Orbax's handling of a partial save** (an uncommitted step folder replaced when the step is saved again) is not
  checked against the no-delete rule.
- Training directories written by an earlier revision of `pdata` (under `runs/<run>/work/pdata/`) are not cleared;
  no worker has run that revision.

For the gate:

No step has run on a TPU. In particular: the host RAM of the eager multimodal conversion; that transformers on the
host loads this model and its processor for the golden logits; that the checker accepts every flag passed to it; that
the checker fits on a v5p-32 worker's four chips; that it runs on a v6e worker's CPU (`hardware=cpu`, dense MoE) and
how long that takes inside the step's limit; the step time limits. The first run measures these. (The v6e-64 run's
checker did run out of HBM on worker 0's four chips, which is why v6e checks on the CPU.)

For the launcher, also unverified (the tests use stand-ins for Jobman, the TPU API, SSH and the bucket):

- **Jobman.** That the claim helper finds v6e-64 slots and that its receipt gives 16 workers for one (the driver
  releases a claim with another worker count); what `active_claims` returns for a claim that was reassigned, which
  `jobman_check.py` reads by run id and slot; that `jobman_check.py --named` (Jobman's own Python reading the E4B
  experiment's claim rows) finds a claim by the helper's shard name. Opening Jobman's database is not free of side
  effects (its `Database()` checks the schema and takes its locks, as for the helper's own calls); one question per
  status poll adds a Jobman call a minute while a step runs.
- **The staging.** `gcloud compute tpus tpu-vm scp --worker=0`, and `gcloud storage` on the workers (the uploads and
  the pulls of the two parts inside the region); `setsid -w` on the workers. The copy to worker 0 runs on the
  controller: if the driver dies during it, that copy can go on after a release and leave a file in the call's
  directory on worker 0 (cleared an hour later). Two calls in a region that both miss a part both copy it to their
  worker 0; one upload wins (create-once) and the other is accepted on its 412. A call that times out on the
  controller can still be unpacking on a worker while the retry unpacks the same part: each works in its own
  directory, and the last placement keeps or replaces an identical copy.
- **The idle probe.** `sudo -n` on the workers, and that root's scan of `/proc` there reads every live process.
- **The runtime setup.** tpu-parity's `pipeline.sh setup-base setup-vllm` run as a child of the `setup` step with
  `OLMICRO_BASE=~/vero-s0/runtime` (the E4B hosts start it detached in `~/olmicro-parity`), and how long it takes
  inside the step's one-hour limit.
- **The stop.** That nothing a step starts leaves its session on a real worker (checked here only by reading the
  step files); that `/proc/<pid>/stat` reads there as on this machine. The processes of a session whose dispatcher was
  killed outright are counted and not signalled, and then the claim is kept for a person. The stop markers keep a late
  launch from starting only on a worker the stop reached.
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
  (otherwise the result line says `hbm_peak_gb=na/...`). The image assertion and the digest read the batch's global
  arrays shard by shard (tested here on numpy only); an `images` array split along an axis other than the batch fails
  the trainer with `images_missing`.
- **The deliberate stop.** The comparison of a trainer's exit time with the marker's time across VMs relies on their
  clocks agreeing (NTP-synced; a stop-caused exit comes at least one bucket write after the marker's time, a crash
  within that margin before the marker would count as clean). How far past the checkpoint the trainers get depends on
  the poll and the bucket's answer time; a later checkpoint committed before every trainer stopped fails the step. The
  lockstep of the workers, with trainers that abort once a peer is stopped and with most of 16 workers aborting before
  their first digest, is a stand-in in the tests.
- **Checkpoints.** That a committed tunix checkpoint on Cloud Storage has `commit_success.txt` in its step folder
  beside `model_params/` and `optimizer_state/` (as the E4B cooldown controller assumes); its size; that
  `to_huggingface` reads it with Orbax's default settings and the base with OCDBT and Zarr3 off.
- **The CPU preflight.** That MaxText's config and vision pipeline can be built on the host CPU with these arguments.
- **The export.** `to_huggingface` writing to `gs://` from the worker; the base round trip staying within two bf16
  steps; the single-leaf float32 restore of the projector.
- **Serving.** That this vLLM accepts `{'prompt_token_ids', 'multi_modal_data': {'image'}}` and returns the expanded
  ids as `prompt_token_ids`; the engine flags (`limit_mm_per_prompt`, `disable_chunked_mm_input`, the sharding
  `additional_config`); that the runtime venv has what vLLM's image processor needs (installed with `--no-deps`); the
  wording of an engine out-of-memory error, which `serve.sh` matches by pattern; that this vLLM keeps `<eos>` as the
  last of an output's `token_ids` (read from vLLM's detokenizer, not run here; otherwise no row gets format credit);
  the image-evidence thresholds (0.01 and 4 times the repeat's change), which are a guess.
- **Disk.** The worker's free disk: the export needs about 20 GB beside the 52 GB snapshot, serving 58 GB (it removes
  the local snapshot weights first if short).
