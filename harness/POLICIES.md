# Policies the harness enforces

Sources:

- **[CG]** the lab TPU guide, `zlab-princeton-internal/cluster-guide/tpu/README.md`
- **[AG]** `~/AGENTS.md`, the global agent defaults, kept in `chenyenru/jobman-agents`
- **[MEM]** Claude memory files in `jobman-agents/memory/`
- **[HO]** `experiments/gemma4-e4b/openr1-sftrl/HANDOFF.md`

**Enforced by** says how each rule is applied. *guard* is the PreToolUse hook (`hxlib/guard.py`), which blocks the tool
call and gives the reason. *prompt* is `ORCHESTRATOR.md`, which the agent follows but no hook can check. *ask* means an
interactive session asks you to confirm, and a headless orchestrator run is refused, because nobody is there to confirm.

| Rule | Source | Enforced by |
|---|---|---|
| No cross-region bucket transfers. A bucket must be in the same region as the VM that touches it. | [CG] Cost 2, 8; [AG] Cloud Storage; [HO] | guard: a bucket that is not in `config.json` `buckets` is refused, and so is a bucket whose region differs from the `--zone` of the `tpu-vm ssh` it runs in |
| The controller makes no Cloud Storage calls (`gcloud storage`, `gsutil`, gcsfuse, `storage.Client`), metadata included | [MEM] vis-della-no-bucket-reads | guard: refused unless the command runs inside `gcloud compute tpus tpu-vm ssh --command` |
| No bucket-to-bucket copies and no processing data inside a bucket | [CG] Cost 5 | guard: `cp`/`mv`/`rsync` where every path is `gs://` |
| SSH output that returns to the controller is billed egress: at most 64 KB per read, and no `scp` from a TPU | MIGRATION-VIS-DELLA.md §5 | guard: `tpu-vm scp` from a TPU is refused; an `ssh --command` that ends in `cat FILE`, `tar c` to stdout, `tail -f`, `tail`/`head -n` over 200 lines, or `journalctl` without `-n` is ask (refused in headless runs) unless capped with `head -c` |
| Controller egress stays under 300 MB/day, hard cap 1 GB/day | MIGRATION-VIS-DELLA.md §5 | watcher: an `egress_high` event from the egress meter |
| Stage large inputs once per region, not per host and attempt; estimate repeated transfers before running them | 2026-10-06 and 2026-10-30 incidents | prompt (ORCHESTRATOR.md "Transfer cost") |
| Single-region buckets only, soft delete disabled, named `{user}-{name}` | [CG] Cost 3, 4; Job Requirements | guard on `gcloud storage buckets create` (always refused in headless runs) |
| TPU VMs are named `{user}-{accelerator}-{suffix}` | [CG] Job Requirements | guard on `tpu-vm create` / `queued-resources create` (ask) |
| Do not provision TPUs for recovery; use existing Jobman capacity | [AG] Capacity | guard: TPU create is refused in headless runs |
| Only ACTIVE experiments own slots; assignments of COMPLETED, ABANDONED or PAUSED experiments are stale and the slot is free | user 2026-11-28 | watcher: `stale_assignment` event; `hx tpus --release-stale` (backs up the Jobman registry); E4B supervisor `unowned()` and `jobman_ops claim` ignore non-ACTIVE owners; brief shows slots by owner class |
| Training reads and writes the bucket of the region it runs in; it changes region only by resuming from a checkpoint already there. Evals are exempt from the bucket requirement, not from the no-copy rules. | user 2026-11-28; [MEM] cross-region-resume-10-step-rule | `plan start` refuses a training experiment without a region→own-bucket map; watcher: `training_region` when placed outside it, `registry_error` for a bad map |
| Never stop or delete Jobman capacity holds (`jobman queue stop`, `jobman cancel`, TPU or queued-resource delete) | [MEM] keep-capacity-requests-reassign-only, jobman-stopped-20261113 | guard (ask; refused in headless runs) |
| Do not stop Jobman recovery or the board units | [MEM] jobman-stopped-20261113 | guard (ask; refused in headless runs) |
| Never publish anything to Hugging Face | [AG] Checkpoints; [MEM] never-publish-to-huggingface | guard: `huggingface-cli upload`, `hf upload`, `push_to_hub`, `upload_folder`, `create_repo(`, `jobman checkpoint publish` |
| Never read, print or copy credentials | [AG]; [MEM] never-read-credential-files | guard: Read, Grep and shell readers of credential paths; environment dumps; token variable names |
| Never edit `supervisor-state.json` while its unit runs | [HO] Editing state | guard: Edit, Write, `sed -i`, `>` and `cp`/`mv` onto it while the mapped unit is active |
| Commit and push only when the user asks | [HO] Rules | guard: a headless run may push only `harness/*` branches; force pushes and branch deletes are refused |
| Only registered supervisors may be started in a headless run | harness | guard: `systemctl start`/`enable`/`restart` of a unit that is not in `experiments.json` |
| Deleting run folders or bucket objects needs confirmation | [AG] Checkpoints retention | guard (ask; refused in headless runs) |
| Restart a supervisor after editing its code and confirm its `code_sha` | [AG] Observability | PostToolUse reminder after edits under `code_paths` |
| Host code takes effect only after commit, push and moving the pin | [HO] How it runs | PostToolUse reminder after edits under `host_paths` |
| Progress means a measured step or completed count increasing, not a live process | [AG] Observability | watcher (`stalled` events), prompt |
| Eval manifests, a fixed protocol, and reporting correct/total with SE | [AG] Evaluation; [HO] | prompt |
| Keep the latest two verified checkpoints, and all unverified ones | [AG] Checkpoints | prompt |
| Figures follow the lab figure guide | [HO] | prompt (`figure-guide` skill) |
| Only you approve new work: a plan item becomes `ready` only by your edit; launches are capped by chip-hours | harness | `hx plan` refuses `ready` in headless runs; guard blocks direct edits to `plan.json`; `plan start` checks the budget |

## Where the sources disagree

- **Checkpoints.** [CG] Cost 6 says to keep one checkpoint per run "unless deliberate and necessary". [AG] keeps the
  latest two verified checkpoints, which spot preemption makes necessary, since a checkpoint can be corrupted
  mid-upload. The harness follows [AG], and the current runs use `keep_resume_checkpoints = 2`.
- **Bucket naming.** `gs://rebecca_east5` predates the `{user}-{bucket_name}` rule. The guard checks names only when a
  bucket is created.

## Limits of the guard

The guard parses shell commands with `shlex` and recurses into `tpu-vm ssh --command`. It cannot see inside scripts it
does not run inline, such as `python my_script.py` or `bash run.sh`. Code that supervisors run is therefore not checked.
Review supervisor and worker code against these rules when you change it. If the guard itself crashes, interactive
sessions fail open: the call goes ahead and an error goes to stderr. Headless runs fail closed and refuse the call.
