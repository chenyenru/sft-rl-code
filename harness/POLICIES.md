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
| The watcher's own cloud calls: one `gcloud compute tpus tpu-vm list` per queue zone every 30 min (TPU API, a few MB/day); never Cloud Storage | MIGRATION-VIS-DELLA.md §5 | `hxlib/fleet.py` (`fleet_poll_minutes`, `fleet_enabled` in config.json) |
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
| Sessions decide covered questions without you: continue an approved run to the first of its authorized chip-hours or target, retry in the same region as the same run, start the next stage of a design you approved (recorded decision, gates passed) as an auto item, evaluate finished checkpoints. Anything no grant covers is recorded as waiting, kept unstartable, and notified once by the owning session; Hugging Face publishing and stopping capacity holds stay forbidden | user 2026-12-02 ("Yes, apply it"); `CLAUDE.md` "Decisions without the user" | prompt; `plan start` admits an auto item only if its estimate fits the auto caps (250 per item, 1,000 total) and the budget, but does not meter spend; `plan auto` and `propose --auto` refuse training in headless runs |

## Codex

`.codex/hooks.json` runs the same guard, brief, event and reminder hooks for Codex sessions in this repo. Codex sends
shell commands as `Bash` and file edits as `apply_patch`, and the guard reads every file path in a patch. This was
verified on Codex 0.172 on 2026-11-28: a deny blocks the command, and the SessionStart brief arrives.

- **Headless Codex workers** (`hx.py codex`) run with `HARNESS_ORCHESTRATOR=1`, so every *ask* becomes *deny*. They
  also run inside Codex's own sandbox, `read-only` or `workspace-write`, both with no network.
- **Interactive Codex sessions** get the interactive rules. Codex may ask you once to trust the project's hooks; until
  you do, the guard does not run there.
- `.codex/config.toml` and `.codex/agents/*.toml` are generated from `.claude/agents/*.md` by `hx.py agents --sync`, and
  a test fails when they drift.

## Where the sources disagree

- **Checkpoints.** [CG] Cost 6 says to keep one checkpoint per run "unless deliberate and necessary". [AG] keeps the
  latest two verified checkpoints, which spot preemption makes necessary, since a checkpoint can be corrupted
  mid-upload. The harness follows [AG], and the current runs use `keep_resume_checkpoints = 2`.
- **Bucket naming.** `gs://rebecca_east5` predates the `{user}-{bucket_name}` rule. The guard checks names only when a
  bucket is created.

## Limits of the guard

**How it reads commands.** The guard parses shell commands with `shlex`. Before applying the rules it:
- drops shell keywords (`for`, `do`, `if`, `then`, `!`, `{`) and wrappers (`sudo`, `timeout`, `env`, `xargs`);
- follows `cd` from one segment to the next;
- re-checks nested command strings: `bash -c`, `sh -lc`, `eval`, `$(...)` and backticks (skipping single-quoted text);
- re-checks remote commands: `tpu-vm ssh --command`, `tpu-vm ssh VM -- cmd`, and plain `ssh host cmd`;
- treats heredoc bodies as data (commit messages, `cat > file`), except when they are fed to a shell, an interpreter
  (`python3 -`, `bash`, `cat <<EOF | python3`) or `ssh ... bash -s`: then they are checked as code. A `$(...)` inside an
  unquoted heredoc is checked too. Content rules (Cloud Storage, credentials, Hugging Face) apply only to inline code
  (`-c`/`-e`, heredoc bodies), so a script's arguments or `hx.py journal "... gs://..."` notes are not read as code.

These shapes were added after the 2026-11-28 review. The tests in `tests/test_guard.py` list each one.

**What it cannot see.**
- Code inside scripts it does not run inline, such as `python my_script.py` or `bash run.sh`. That includes the
  supervisors' own code. Review supervisor and worker code against these rules when you change it.
- A determined attempt to evade it. It aims at the shapes a well-meaning agent plausibly types. In headless runs, a
  command that mentions Cloud Storage in a form the guard could not examine is refused.

**When the guard itself fails.**
- *Headless runs fail closed.* The hook wrapper in `.claude/settings.json` and `.codex/hooks.json` refuses the call
  (exit 2) when `harness/hx.py` is missing, when it crashes, or when it runs longer than 15 seconds.
- *Interactive sessions fail open.* The call goes ahead, and the error goes to stderr.

**The harness lives on its own branch.** Until `harness/research-orchestrator` is merged into `main`, switching this
checkout to a branch without it removes `harness/`, `.claude/` and `.codex/`, and stops the watcher. The guard asks
before `git checkout <branch>`, `git switch`, `git stash`, `git reset --hard` and `git clean -f` here, and refuses
them in headless runs.
