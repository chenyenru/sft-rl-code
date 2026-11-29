# sft-rl-code: instructions for Claude Code

@AGENTS.md

`AGENTS.md` (imported above) is the Gemma 4 E4B experiment handoff. Its paths are relative to
`experiments/gemma4-e4b/openr1-sftrl/`, and its "Current state" table dates from 2026-11-26. The live state is the
brief injected at session start, or `python3 harness/hx.py status`.

## Standing rules from the user

These apply in every session here, on top of `AGENTS.md`.

- **Codex review for every code change.** That covers additions, edits and deletions of any size, including debug
  scripts that get run (user 2026-11-29).
  - When: before you call the work done or commit it.
  - How: `python3 harness/hx.py codex "<brief>"`, which is read-only by default.
  - What to send: the files or diff, what the change is for, and the failure modes to check. Don't send your own
    conclusions.
  - After: verify each finding against the code, then tell the user what Codex found and what you fixed.
- **Commit and push only when asked.** On `main`, branch first. Say what is committed, and leave unrelated files out
  (for example, other sessions' data surveys).
- **This machine is the Jobman controller, outside GCP.** Every byte coming back from GCP is billed egress.
  - Make no Cloud Storage calls from here at all, metadata included: no `gcloud storage`, no `gsutil`.
  - Bucket work runs on a TPU VM in the bucket's region and returns one short line.
  - Before any bucket, Hugging Face or cross-region step, read `~/jobman-agents/memory/MEMORY.md`.
- **Never publish to Hugging Face.**
- **No cross-region bucket transfers or test staging.**
  - Training reads and writes the bucket of the region it runs in. It changes region only by resuming from a checkpoint
    already in that region.
  - Evals are exempt from the bucket rule, but not from the no-copy rule.
  - Buckets: us-east5 `rebecca_east5`, europe-west4 `rebecca_europe_west4`, us-central1 `rebecca_central1`,
    us-central2 `rebecca_central2`, asia-northeast1 `rebecca_asia_northeast1`.
- **TPU slots.**
  - Only ACTIVE Jobman experiments own slots. COMPLETED, ABANDONED and PAUSED assignments are stale, and their slots
    are free.
  - Report availability as READY plus idle, never by ownership. Count rebecca TPUs only.
  - Don't take a slice assigned to another ACTIVE experiment unless the user names that slice.
  - Never stop or delete Jobman capacity holds.
  - Never edit a `supervisor-state.json` while its unit runs.
- **Cost.**
  - Daily GCP spend stays under $10, with a $5 target.
  - Before any transfer that repeats, estimate bytes × hosts × attempts × rate.
  - Over SSH, pull one line back, not a file.
- **Credentials.** Never read, print or copy credential files or tokens:
  - gcloud credentials and ADC, SSH private keys, `.netrc`
  - W&B and HF tokens, `*.env`
  - `~/.codex/auth.json`, `~/.config/sftrl-harness/env`

## Working with the harness (`harness/`)

- **Questions first.** When the brief lists "Questions for the user" (often about evals the orchestrator built and
  started on its own), raise them at the start of the session, then record the answer with
  `python3 harness/hx.py plan answer ID "..."`.
- **Status.** The session-start brief shows runs, pending events, the plan, the budget and the fleet. To check without
  a session, run `python3 harness/hx.py status`; for the TPU fleet, `python3 harness/hx.py tpus --fleet`.
- **Events.**
  - List them with `python3 harness/hx.py events --pending -v`.
  - Ack one after acting on it: `python3 harness/hx.py ack ID --note "..."`.
- **Memory between sessions.** Use the journal and the plan, not the conversation.
  - End each task with a journal entry: `python3 harness/hx.py journal "..."`.
  - `harness/plan.json` holds approved items and the chip-hour budget. Only the user marks items `ready`; the one
    exception is evals the orchestrator may auto-start inside `budget.auto_chip_hours` (see `harness/ORCHESTRATOR.md`).
- **New runs.** Register a new run in `harness/experiments.json`: unit, status path, launcher and placement.
- **Policies.** `harness/POLICIES.md` maps each policy to the guard rule that enforces it. Don't loosen the guard
  without the user.
- **Scope.** Keep one session per task. A long thread loses detail when it is compacted; the journal does not.
