# sft-rl research harness

A Claude Code agent orchestrates the sft-rl experiments. Hooks and a Jobman watcher drive it.

```
 systemd timer (10 min)                       experiment supervisors (systemd --user)
   hx.py watch ──reads──▶ jobman board status --json        claim Jobman slots, stage, train, eval,
        │                 supervisor-status.json files ◀─── recover; write status files
        │                 systemctl --user is-active
        ▼
   events.jsonl  ── action events, unacked ──▶ wake policy ──▶ sftrl-harness-orchestrator.service
        ▲                                                        hx.py orchestrate
        │                                                        └─ claude -p (headless), cwd = repo
        │   ack / journal / plan / notify                              │
        └──────────────────────────────────────────────────────────────┘
                     hooks in .claude/settings.json run in every Claude session in this repo:
                     SessionStart brief · UserPromptSubmit new events · PreToolUse policy guard ·
                     PostToolUse restart/pin reminders · Stop: ack + journal before a headless run ends
```

- **Watcher** (`hx.py watch`, every 10 min). It reads Jobman's local database through `jobman board status --json`,
  the supervisor status files and the systemd unit states. It makes no cloud calls and no Cloud Storage operations. It
  diffs against the last snapshot and appends events:
  - *action* events wake the agent: run or eval finished or failed, epoch checkpoint, stall without measured steps,
    supervisor down or stale, board mismatch, a plan item ready to start, low disk, and a daily review.
  - *user* events need you, and are shown in sessions but never wake the agent: a failed wake, notes the agent left
    for you, Jobman recovery being down.
  - *info* events are history.

  Problems that persist, such as a stall or low disk, fire once when they start and are auto-acked when they clear.
- **Fleet, discovery and pace** (from the same poll):
  - Every 30 minutes the watcher lists your TPUs once per zone that has a Jobman queue. This is TPU API only, a few
    MB a day, with no Cloud Storage calls.
  - A TPU that stays READY with no claim for 10 minutes raises `idle_tpu`. The event names the waiting runs it fits
    and the ones whose `placement` excludes it.
  - An ACTIVE Jobman experiment with no harness entry raises `unmonitored`.
  - A supervisor relaunched under another unit name is found again by its `launcher`, and `experiments.json` is
    updated (`unit_renamed`).
  - A per-run progress log gives the brief each run's step rate while placed, its share of time placed, its
    preemptions in the last 24 h, and an ETA. `hx.py tpus --fleet` prints the fleet.
- **Wake policy.** The watcher wakes the agent when unacked action events exist, at most once per 30 minutes (sooner for
  new events), with exponential backoff after failed wakes, and with no daily cap since 2026-11-30 (`max_per_day` 144
  matches the 10-minute watcher). Each wake is a fresh headless session with a dollar cap and a time cap. Its memory is the journal, the plan, the experiment READMEs and the brief.
- **Orchestrator** (`ORCHESTRATOR.md` is its system prompt). It diagnoses, repairs, records results, acks events,
  writes a journal entry and notifies you. Inside the chip-hour budget it starts plan items that you have marked
  `ready`. Since 2026-11-29 it also:
  - builds and starts evals for finished checkpoints inside the auto caps, then asks you about them;
  - starts training items that a session marked auto, inside the same caps and without your ready mark (since
    2026-11-30);
  - moves a waiting run that has never trained to idle capacity in another region (region-local inputs only);
  - works through each idle-TPU alert: confirm, unblock a run that fits, move one, start an eval, or propose a use.
- **Guard** (`POLICIES.md`). It enforces the TPU cluster-guide cost rules, `~/AGENTS.md` and the HANDOFF rules on every
  tool call.

## Subagents (Claude and Codex)

| Agent | Does | Claude | Codex |
|---|---|---|---|
| `run-diagnoser` | finds why a run failed, stalled or went stale (read-only) | `.claude/agents/run-diagnoser.md` | `.codex/agents/run-diagnoser.toml` |
| `capacity-scout` | reports slots that are really available (READY, idle, owned by no other ACTIVE experiment), and why when none are | `.claude/agents/capacity-scout.md` | `.codex/agents/capacity-scout.toml` |
| `eval-reporter` | adds a checked results row (correct/total, SE, truncation, checkpoint) | `.claude/agents/eval-reporter.md` | `.codex/agents/eval-reporter.toml` |

- **Where they are defined:** edit the Claude files, then run `python3 harness/hx.py agents --sync` to regenerate the
  Codex roles and `.codex/config.toml`. That config also turns on Codex's `multi_agent_v2` for this repo. A test fails
  when the two sides drift.
- **Codex worker:** the orchestrator hands self-contained code tasks to Codex with
  `python3 harness/hx.py codex "<task>" [--write]`. It runs headless in the repo with the same guard, in strict mode,
  inside Codex's sandbox with no network. The answer comes back to the orchestrator, and the log is kept under
  `~/.local/state/sftrl-harness/codex/`.
- **Codex hooks:** `.codex/hooks.json` gives Codex sessions here the same brief, events, guard and reminders as Claude
  sessions.

## Steering it

| You want | Do |
|---|---|
| Approve work | In `plan.json`, set an item's `status` to `ready` and give it `est_chip_hours` and a concrete `launch`. |
| Allow spending | Set `plan.json` `budget.chip_hours`. Until you do, nothing new launches. |
| Let it start work on its own | `budget.auto_chip_hours` (all auto-started items together; 1,000 now) and `budget.auto_item_max_chip_hours` (one item; 250 now). Set either to `null` to turn auto-start off. Auto items also count toward `chip_hours`, and the item's kind must match its registry entry. Evals qualify when the orchestrator builds them or a session marks them; training items only when a session marks them (`hx.py plan auto ID --kind training --question "..."`). |
| Answer its questions | The brief lists "Questions for the user"; answer in a session, which records it with `hx.py plan answer ID "..."`. |
| See what happened | Run `python3 harness/hx.py status`, or open a Claude session in this repo, where the brief is injected. Read `JOURNAL.md`. |
| Pause the agent | Set `"enabled": false` under `wake` in `config.json`. The watcher keeps recording events. |
| Stop everything | `systemctl --user disable --now sftrl-harness-watch.timer` |
| Monitor a new run | Add it to `experiments.json`, or let the agent do so when it starts a plan item. |
| Wake it now | `python3 harness/hx.py wake --force` |

## Commands

```bash
python3 harness/hx.py status                  # brief: runs, pending events, plan, budget, last wake
python3 harness/hx.py watch --no-wake         # one poll without waking the agent
python3 harness/hx.py events --pending -v     # what needs attention
python3 harness/hx.py ack ID --note "..."     # [--snooze 6h]
python3 harness/hx.py plan show               # items, budget, why a ready item cannot start
python3 harness/hx.py journal "..."           # add a journal entry yourself
python3 -I -m pytest -q harness/tests         # tests
```

State lives in `~/.local/state/sftrl-harness/` and stays small: the snapshot, the event queue (trimmed to 3000), acks,
the chip-hour ledger, wake records and the orchestrator's command audit (`actions.jsonl`).

## Install

```bash
harness/install.sh      # links the units into ~/.config/systemd/user and starts the watcher timer
```

The hooks take effect in any Claude Code session whose project directory is this repo, after you restart the session.

## Authentication for headless wakes

The watcher runs Claude Code's CLI headless: `claude` on `PATH`, otherwise the desktop app's bundled
`~/.claude/remote/ccd-cli/<version>`. That bundled CLI has no login of its own (it reported "OAuth session expired" when
tested on 2026-11-28), so headless wakes need credentials you provide:

```bash
~/.claude/remote/ccd-cli/$(ls -t ~/.claude/remote/ccd-cli | head -1) setup-token   # prints a long-lived token
```

Put it in `~/.config/sftrl-harness/env` as `CLAUDE_CODE_OAUTH_TOKEN=...`, then run `chmod 600` on the file. The
orchestrator unit loads that file, and the guard stops the agent from reading the file or printing the variable. Until
you do this, wakes fail, each failure is recorded as a *user* event, and the backoff keeps retries rare.

## Known limits

- The guard sees only the commands the agent types. Scripts it runs (`python x.py`) are not inspected (see `POLICIES.md`).
- Chip-hours are measured from supervisor placements that the watcher sees live in two consecutive polls. Gaps longer
  than 30 minutes are not billed, so the ledger undercounts when the watcher is down. Capacity holds that no run uses are
  not counted.
- In headless mode the PushNotification tool may be unavailable. Messages always land in the event queue as well (`hx.py
  notify`) and appear at the start of your next session here.
