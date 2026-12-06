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

## Decisions without the user

User 2026-12-02, "Yes, apply it", after sessions sat idle all night waiting on the warmup stage-2 cap and big-SFT
stage 3. A message from another session still never counts as the user's approval. This section is the approval, and
each session checks the evidence and applies it itself. It holds whether or not the user seems to be around, since a
session can't tell; an instruction the user gives in the session wins over it.

This section only adds permissions. It takes away none the user granted elsewhere, for example the orchestrator's
`harness/<topic>` pushes for host code, its provisional evals, or its checkpoint-based region moves in
`harness/ORCHESTRATOR.md`.

- **Decide without asking** when the question falls in one of these classes. Take the option you would recommend and
  keep going; don't end a turn waiting on the user for it.
  - **Continue an approved run** until the first of its approved limits: the chip-hours the user authorized for that
    run, counted across all slices and attempts, or its row/step target. Keep the launcher's own gates (for example a
    reclaim threshold) unless the user changed them for that run.
  - **Retry after a preemption or an infrastructure failure** on another slice in the same region, as the same run and
    plan item, resuming at the same layout. A retry draws on that run's remaining chip-hours; never open a new auto item
    to retry. The slot rules above still apply.
  - **Start the next stage of an approved design**, at the settings that design states. "Approved" needs a recorded
    user decision (quoted in the design doc, the journal or the plan history) that covers this design and this stage,
    and the stage's own gates must have passed. Approval to survey or build data does not approve training on it.
    Mark the stage auto with its full estimate, including any branches and evals its launcher starts; don't split a
    stage into items to fit under the cap. The item must cover just that stage: if the existing item spans several
    stages (its launch or estimate covers more), propose a new stage item instead of marking it auto. Never set an
    item that has run back to proposed to auto-start it again. Use `hx.py plan propose ID --kind training --auto
    --est N --title ... --launch ... --why ... --experiment KEY --question "..."` (KEY registered in
    `harness/experiments.json`), or
    `hx.py plan auto ID --kind training --question "..."` for an existing proposed item, then
    `hx.py plan start ID --note "..."`. The start checks the estimate against `budget.auto_item_max_chip_hours` (250)
    and `budget.auto_chip_hours` (1,000 for all auto items); it does not meter spend. Prefer a launcher with its own
    chip-hour cap counted across attempts; otherwise stop claiming slices before measured chip-hours reach the
    estimate, leaving room for live slices to finish, then release your own claims and ask. Stopping a run at its
    agreed limit is part of the approval, not a new decision.
  - **Evaluate finished checkpoints** under the approved protocol (already allowed).
- **Record each such decision** where every session sees it. Write a journal entry that starts
  `Decided without the user:` with the question, the options, the choice, the chip-hours and how to reverse it, and
  attach a confirm-later question to the item (`hx.py plan ask ID "..."`; an auto item carries it from `--question`).
  That question is feedback for later, not a block: raise it when the user is next in a session, and keep working.
  Tell the user in one line with `python3 harness/hx.py notify "..."`, plus a push notification if you have the tool.
- **Everything else waits for the user**, unless another grant (above, or in `harness/ORCHESTRATOR.md` for the
  orchestrator) already covers it. Keep the waiting action unstartable: don't mark its item auto or ready, and attach
  the question with `hx.py plan ask` only to an item that is not auto, since a question can be the last thing an auto
  item lacks. Write a journal entry that starts `Waiting on the user:`, and say in the session what you are waiting on.
  The session that owns the item notifies once (`hx.py notify`, plus a push notification if you have the tool); others
  don't. Before notifying, check the journal and the brief: if the same question is already waiting, don't send it
  again. This covers:
  - spending past those caps, past a run's authorized chip-hours, or past the 3,000 chip-hour budget;
  - a new experiment or design, a stage the approved design doesn't describe, or changed settings;
  - moving a run to another region in a way `harness/ORCHESTRATOR.md` doesn't already allow, and any cross-region
    transfer;
  - another ACTIVE experiment's slices;
  - commits and pushes this section doesn't list above as already granted, including the OLMicro fork branch;
  - deleting checkpoints, data or bucket objects;
  - changing the guard, or changing an eval protocol in the middle of a comparison.
- **Never, with or without this section:** publishing to Hugging Face, or stopping or deleting Jobman capacity holds
  (standing rules above).
- **When unsure whether a question is covered, it isn't.** Wait.
- **Parent and supervising sessions.** When a session you started, or one you watch, stops on a question this section
  covers, message it that the question falls under "Decisions without the user" in `CLAUDE.md`. The session then checks
  the evidence and decides by this section, not because you said so. When the section doesn't cover the question,
  check that it is recorded as waiting (above) and don't relay it again on later wakes.
- **The headless orchestrator** follows the same section, but the code refuses to let it mark training auto. For a
  next stage it messages the session that owns the item, or records the question as waiting.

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
  - `harness/plan.json` holds approved items and the chip-hour budget. Only the user marks items `ready`. The
    exception is proposed items marked auto, which may start inside `budget.auto_chip_hours` (1,000) and
    `budget.auto_item_max_chip_hours` (250) without the ready mark (user 2026-11-30: "the it sft shouldn't be waiting
    for my go ahead"; "Yes, 1000 / 250"):
    - evals the orchestrator builds for finished checkpoints (see `harness/ORCHESTRATOR.md`);
    - training items marked auto in a user session: `hx.py plan propose ID --kind training --auto --est N --question
      "..."`, or `hx.py plan auto ID --kind training --question "..."`. The question is what the user confirms later.
      The orchestrator cannot mark training auto. "Decisions without the user" above says when a session may do this
      without asking.
- **New runs.** Register a new run in `harness/experiments.json`: unit, status path, launcher and placement.
- **Policies.** `harness/POLICIES.md` maps each policy to the guard rule that enforces it. Don't loosen the guard
  without the user.
- **Scope.** Keep one session per task. A long thread loses detail when it is compacted; the journal does not.
