# Plan: switch the launchers to `src/sftrl/hw/layouts/*.json`

Status: steps 0-2 merged and live (step 2 phase B in the main checkout since 2026-12-06T05:38:11Z, PR #6). Step 3 built and tested on branch `sftrl-hw-step3`, not landed. Step 4 not started.

## Goal

The launchers read their layouts from the JSON files instead of their own tables (E4B `sft/sweep.json` `layouts`,
`rl/zero/layouts.py`, OLMicro `rl/layouts.py`). After that, the old tables, `legacy.py` and `convert_legacy.py` are
deleted.

Every step must give each run the same layout it gets today: the same dicts, the same `SFT_LAYOUT` environment and
the same MaxText argv. That is checked by tests before a step lands, so no step changes a recipe, a setting or a
resume. The one exception is step 3, which changes the argv's literal form but not its effective config.

## Who reads the tables today

| Reader | Where it runs | What it reads | Notes |
|---|---|---|---|
| E4B `supervisor.py` | controller | `LAYOUTS = SWEEP['layouts']` | The choke point for SFT. Imported by every SFT controller below. |
| E4B `controller/{itsft,lencap,eval_60k,supervise_packed}.py`, Codeforces `eval_codeforces.py`, `smoke_sft.py` | controller | `sweep.LAYOUTS` via `import supervisor as sweep` | Follow `supervisor.py` with no change. |
| E4B `controller/supervise_bigsft.py` | controller | own `LAYOUTS` (acc -> zone, layout name, chips), definitions from `sweep.LAYOUTS` | The zone and name choice are run policy and stay in the run. |
| OLMicro `sft/supervise_sft.py` | controller | `sweep.LAYOUTS`, filtered in `configure()`; `CANON_LAYOUTS` copy | The filters (whole batch only, v5p-64 only `fsdp32-pdbs1`) are run policy and stay. |
| E4B `controller/cooldown.py` | controller | `sweep.json` **at the pinned commit** (`git show PIN:.../sweep.json`) | Must keep working for old pins after the tables are deleted (step 4). |
| SFT workers `sft/worker/run_sft.py` and the two cooldown copies | TPU host | `SFT_LAYOUT` env (JSON of one sweep entry) | Unchanged if the controller passes the same dict. |
| E4B RL `rl/zero/entry.py`, `rl_host.sh` | TPU host | `layouts.py` copied flat into the run dir by `remote_rl.sh` (hash-checked list) | The driver restages from the working tree on every attempt. |
| OLMicro RL `rl/entry.py`, `rl_host.sh` | TPU host | `layouts.py` copied flat by tpu-parity `remote.sh rl` (hash-checked list) | Same restaging. |
| tpu-parity `rl_driver.py` | controller | hard-coded `HOSTS = {'v6e-8': 1, ...}` | Duplicates `layouts.py` `hosts`. |
| DeepScaleR `launch.py`, `runtime/*.py` | controller + host | its own `layouts.py` (`current()` checks zone and env) | Not switched; see below. |

## Steps

### Step 0: adapters, no behavior change

- `store.sweep_entry(layout)` returns the exact sweep.json dict (`name, devices, processes, ici_fsdp_parallelism,
  ici_tensor_parallelism, per_device_batch_size, extra_args`). `store.sweep_table(name)` returns `{acc: [dict, ...]}`
  in file order.
- Tests: `sweep_table('gemma4-e4b-sft') == json.load(sweep.json)['layouts']`, with the same key order, value types
  and `json.dumps` strings.
- Codex review (c20261205-203820).
- Done. The RL adapter moved to step 2: rebuilding each old `layouts.py` dict exactly means deciding which keys the old
  dict set itself and which the recipe supplied, and only step 2 needs that.

### Step 1: SFT controllers read the JSON (controller only)

- `supervisor.py`: `LAYOUTS = store.sweep_table('gemma4-e4b-sft')` in place of `SWEEP['layouts']`, with `REPO/src`
  added to `sys.path` at that one import. That line goes away when `pyproject.toml` lands, and it is the only place
  that adds it.
- If `src/` is missing or older than `supervisor.py` (a checkout without the package), the import falls back to
  `SWEEP['layouts']` with one stderr line, instead of every importer failing to start. `LAYOUTS_SOURCE` records which
  table was used. The fallback is safe only while the two tables are identical, and it goes away in step 4.
- No other SFT controller changes; they read `sweep.LAYOUTS`.
- Hosts see nothing new. Codex captured worker argv and `SFT_LAYOUT` from 32 mocked launches (every entry, pinned and
  unpinned), and both were byte-identical. Pins name the same layouts.
- **Editing layouts until step 4:** keep the two tables identical. Edit `sweep.json` `layouts`, then run
  `python3 -m sftrl.hw.convert_legacy`; the tests fail if they differ. `register.py`, the packing and trial tests, and
  `cooldown.py`'s pinned reads still use `sweep.json`, so a JSON-only edit would split them.
- **Commit together:** `supervisor.py` and `src/sftrl/hw` (with `sweep_table`) must land in the same commit.
- Running units keep the code they imported until restarted; after a restart each gets an identical table.
- Cost: no TPU time.
- Done. The tpu-parity `rl_driver.py` `HOSTS` change moved to step 2: that file belongs to the running OLMicro RL-Zero
  driver, and it would need a second `sys.path` line.

### Step 2: RL hosts read the JSON, with identical argv

As built (branch `sftrl-hw-step2`):

- Each RL file gains `recipe_settings`: the hardware settings its `recipe.yml` sets at top level, which its layouts
  inherit (E4B: HBM share 0.4 and 108,000 KV blocks; OLMicro: 0.35). Tests check them against the recipes.
- The E4B and OLMicro `layouts.py` become plain-`json` shims: no `sftrl` import, so `rl_host.sh`'s system `python3`
  check still works. They rebuild the old dicts: the keys every old dict had, plus a key the old dict set only when it
  differed from the recipe or MaxText's default. `command_args()` is kept verbatim. On a host they read the JSON staged
  beside them; in the repo, the `src/` copy; otherwise they raise.
- A per-layout setting the kept argument builder cannot pass is refused instead of silently dropped: `kv_blocks` (both
  experiments) and `block_size` (E4B) that differ from the inherited value. Step 3's shared translator passes them.
- `remote_rl.sh` (E4B) and tpu-parity `remote.sh rl` (OLMicro) stage the JSON right after `layouts.py`, both in the
  copied files and in the names the host hashes.
- tpu-parity `rl_driver.py` `HOSTS`/`RL_ACCS` and the E4B driver's `LAYOUT_HOSTS` come from the shims, each loaded under
  its own module name.
- `convert_legacy` no longer writes `gemma4-e4b-rl.json` or `olmicro-2.7b-rl.json`; those two files are the source now.
  It still writes the SFT file and DeepScaleR's.
- Checks:
  - 135 hardware tests, including shim versus a frozen fixture of the old tables (dicts, order, value types, argv),
    the staged copy, refusal of another model's file, the staging order, and E4B always keeping `rollout_ep` and
    `dp_attention` (its argument builder reads both unconditionally).
  - `test_zero.py` 12 of 12.
  - A local dry run of both staging scripts: controller and host hashes match, and the staged shim reads its JSON
    under the system `python3`.
  - Codex c20261205-211527 confirmed equivalence for all seven accelerators. Its findings (KV override dropped,
    parity test could skip, landing overlap) and c20261205-212028's (E4B builder keys; the `pgrep` check is only a
    snapshot) are handled here.

**Landing in two phases.** A staging call that overlaps a one-shot landing can copy the new `layouts.py` without its
JSON. The hashes still match, and the attempt then fails on the host (`RL_FAIL no layout`). A `pgrep` check right
before landing is only a snapshot, so land in two commits instead:

1. **Phase A, ship the JSON:** both staging scripts add the JSON to their lists; `store.py` gains `recipe_settings`;
   `convert_legacy` writes it; and the regenerated RL files. With the old `layouts.py` tables still in place, the extra
   staged file is ignored and both hashes include it, so this is safe at any moment.
2. **Phase B, switch to the shims:** the two `layouts.py` shims, the driver host tables, `convert_legacy` no longer
   writing the E4B/OLMicro RL files, and the step 2 tests. Fast-forward the main checkout only when no RL staging call
   is running at all and neither RL driver holds an open claim (`"open": null` in its `state.json`), and do it right
   after the check. A staging call that is running when phase B lands can hash the old `layouts.py` and then copy the
   new one, and the worker rejects that with `STAGE_MISMATCH` (Codex c20261205-213522). A driver stages only after it
   claims a slice and the slice is ready, so with no open claim nothing can start staging in the seconds between the
   check and the fast-forward:

```bash
pgrep -af '^bash [^ ]*remote(_rl)?\.sh (stage|rl) ' || echo "no RL staging in progress"
grep -H '"open"' <each RL driver's OUT_DIR>/state.json        # both must show "open": null
```

The pattern is anchored to the `bash .../remote.sh stage|rl ...` and `bash .../remote_rl.sh rl ...` commands the drivers
start. An unanchored one also matched other processes whose arguments mention the script names (another session's
Codex review did).

Both running drivers keep their imported host tables, which are identical, and pick up the new files on their next
attempt without a restart.

Landed: phase A merged in PR #5 (89bbca07) and reached the main checkout at 2026-12-06T05:33:55Z. Phase B follows.

Original plan text:

- First, the RL adapter from step 0: rebuild each experiment's old `layouts.py` dict key for key, and leave out what
  the old dict left to the recipe. Tests compare it with the old dicts.
- tpu-parity `rl_driver.py`: `HOSTS[acc]` comes from the layouts, keeping the same accelerator set.

- Ship the layout file flat beside `layouts.py`. Add `layouts.json` (the model's `*-rl.json`) to the staged file list
  and to the hash-checked `names` in `remote_rl.sh` (E4B) and `remote.sh rl` (OLMicro).
- `layouts.py` keeps its `command_args()` and its module interface. Only `LAYOUTS` changes: it is built from
  `layouts.json` with plain `json` (no `sftrl` import on the host, so `rl_host.sh`'s system `python3` check still
  works).
- Tests: the new `LAYOUTS` equals the old dict for every accelerator, and `command_args(acc)` returns the same list
  string for string.
- Before an attempt: run the staging step's file list and hash locally (dry run), so a missing file can't cost a
  slice's 12-minute setup.
- Timing: both RL drivers are running now (OLMicro RL-Zero pid 3340302, E4B smoke pid 3189436) and restage from the
  tree on every attempt. Make this change only between runs, or with the owning session's agreement. It changes
  nothing a run computes, but a staging mistake would fail the next attempt.
- Cost: no extra TPU time. The first attempt after the change is the check (`OLMICRO_RL_CONFIG_OK`, `RL_PHASE`
  markers).

### Step 3: the shared translator on hosts

- Ship the `sftrl/` package (no `legacy.py` or `convert_legacy.py`, so no `yaml`) into the run dir, beside
  `entry.py`. The venv is Python 3.12.
- `layouts.py` becomes a thin shim: `LAYOUTS` from `store`, `command_args = maxtext.maxtext_args`.
- The argv's literal form changes: defaults become explicit (`enable_dp_attention=false`, `rollout_expert_parallelism=1`,
  `allow_split_physical_axes=false`, the recipe's HBM share and KV blocks). The effective config does not change; the
  existing parity test covers this.
- Settings that are not about hardware stay with each entry: OLMicro's multi-host `skip_jax_distributed_system=false`
  and its `block_size` engine override (`maxtext.vllm_engine_overrides`).
- The entries' own config checks (`expected` dicts in `entry.py`) compare resolved values, so they should pass
  unchanged. The first real attempt confirms it; no separate smoke run is needed.
- Timing and cost: as for step 2, between runs, and folded into a real attempt.

As built (branch `sftrl-hw-step3`):

- **`sftrl/hw/rl_view.py`** takes over what the step 2 shims did: `tables()` returns the `Layout` objects and the
  old-format dicts. `layout.py` and `models.py` gain `from __future__ import annotations`, so the package imports under
  a worker's system `python3`; it was checked under 3.8 and 3.10.
- **The E4B and OLMicro `layouts.py`** add the `sftrl` package to the path (staged beside them on a worker, the repo's
  `src/` otherwise; a missing package raises `ImportError`). `LAYOUTS` comes from `rl_view.tables()`, and
  `command_args(acc)` is `maxtext.maxtext_args()`. OLMicro adds `skip_jax_distributed_system=false` on multi-host
  slices. E4B refuses a per-layout `block_size` (its entry applies no engine overrides) and a per-layout `kv_blocks`
  (its entry check requires the recipe's 108,000). On OLMicro, a per-layout `kv_blocks` now reaches the arguments.
  `LAYOUTS` keeps the old dicts' key order too.
- **No `M_*` overrides for layout keys:** MaxText rejects a key given both as an argument and as an `M_*` environment
  variable, even when the values match. Since every layout key is now an explicit argument, a launcher must not export
  `M_` variables for them. Neither does today; `rl_host.sh` sets only `M_JAX_CACHE_DIR`.
- **Arguments:** no old argument is lost. The new ones only write out values that were already in force:
  - E4B: `hbm_utilization_vllm` and `vllm_num_gpu_blocks_override` (the recipe's values), and
    `allow_split_physical_axes=false` on v5p.
  - OLMicro single-host: `enable_dp_attention=false`, `rollout_expert_parallelism=1`,
    `allow_split_physical_axes=false` and the recipe's `hbm_utilization_vllm`.
  - OLMicro multi-host: unchanged.
- **Staging:** both scripts copy `sftrl/__init__.py` and eight `sftrl/hw` modules (`__init__`, `accelerators`,
  `layout`, `maxtext`, `models`, `rl_view`, `store`, `validate`) into `sftrl/hw/` beside `layouts.py`. Both hashes
  include them, after the files and before the prompts.
- **Checks:**
  - 149 hardware tests: `LAYOUTS` equal to the frozen old tables; arguments with the old effective config (CLI
    argument, else recipe, else MaxText default) and no old argument lost; OLMicro's own `entry.check` passing on the
    resolved recipe plus the new arguments; the staged copy using its own package and file; a missing package failing
    loudly; a subprocess import under `/usr/bin/python3` and `/usr/local/bin/python3.8`; the staging order.
  - `test_zero.py` 12 of 12, which runs E4B's `entry.check` on the new arguments.
  - A local dry run of both staging scripts: controller and worker hashes match, and the staged copy runs under the
    system `python3` in isolated mode, outside the repo.
- **Landing:** one commit, behind phase B's gate: fast-forward the main checkout only with no RL staging running and
  no open claim in either RL driver, right after the check. A staging call running at landing could copy the new
  `layouts.py` without the package, or hash old files and copy new ones. Codex (c20261205-214537) asked whether a
  claim made just after the check could race the landing. It can't: after a claim, the driver copies its code bundle
  (`remote.sh stage`), runs setup and polls it, and only then copies the RL files (`remote.sh rl` / `remote_rl.sh`).
  That is many minutes later, while the fast-forward takes about a second.
- **Other sessions' uncommitted edits:** the main checkout may hold another session's uncommitted change to a file this
  commit touches. On 2026-12-05 that was tpu-parity `remote.sh`'s `OLMICRO_EVAL_DATA` change for the science evals.
  Don't land over it with `--autostash`. The stash dance briefly puts back the version without that edit, and
  `remote.sh` is also run by every fresh claim and by the OLMicro eval drivers' status polls (Codex c20261205-215114),
  so one of their calls could run the wrong script. Wait until that session has committed its edit (or set it aside),
  then fast-forward plainly behind the gate above. A plain fast-forward rewrites each file in milliseconds; phase A
  and phase B landed the same way.

### Step 4: delete the old tables

- `cooldown.py` `pinned_sweep()`: read `src/sftrl/hw/layouts/gemma4-e4b-sft.json` at the pinned commit through
  `store.sweep_table`. Fall back to `sweep.json` `layouts` for pins from before step 1. Test both with a real old pin
  (`c2eeacf`).
- Delete `sweep.json` `layouts` and the three `LAYOUTS` dicts (each `layouts.py` is now a shim), then delete
  `legacy.py` and `convert_legacy.py`. The drift tests become plain schema and validator tests.
- Commits pinned before this keep their own copies, so old runs still resume from their pins.

## Not switched

- **DeepScaleR (Gemma 4 26B-A4B):** its supervisor unit is inactive, and it isn't in `harness/experiments.json`. Its
  launcher archives the whole pinned commit and checks zone and environment in `layouts.current()`. Leave it on its own
  `layouts.py`; its JSON file stays as a record. Switch it only if a new DeepScaleR run is planned.
- **`supervise_bigsft.py`'s zone-per-accelerator map and OLMicro's SFT filters:** run policy, not layouts.

## Order, gates and decisions

| Step | Gate before landing | Who decides |
|---|---|---|
| 0 | tests and Codex (done) | this session |
| 1 | identical-table test, Codex (done) | user: commit and push |
| 2 | identical dict and argv tests, local staging dry run, Codex (done); land as phase A, then phase B | user, plus each RL run's session |
| 3 | dict, effective-argument and entry-check tests, staging dry run, Codex; same landing gate as phase B | user, plus each RL run's session |
| 4 | old-pin test for `cooldown.py`, Codex | user (it deletes tables) |

Steps 0 and 1 are merged. Step 2 waits for commits and PRs, landed as phase A, then phase B. Steps 2 and 3 wait for the RL runs' sessions. Step 4 comes last.
