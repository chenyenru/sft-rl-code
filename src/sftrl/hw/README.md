# `sftrl.hw`: hardware layouts (prototype)

A recipe (global batch, sequence length, rollouts, LR) stays fixed across hardware. A layout maps the recipe onto one
TPU slice, and it is the only part that changes from slice to slice.

| Module | Holds |
|---|---|
| `accelerators.py` | Slice facts: hosts, JAX devices, HBM per device, topology (`get('v6e-32')`) |
| `models.py` | Parameters, query/KV heads, what the sampler replicates, MoE or not |
| `layout.py` | `Layout`, `SftRecipe`, `RlRecipe`, and `resume_key()` (trainer fields that must match to resume a pinned run) |
| `validate.py` | `check(layout, model, recipe)` returns findings at error, warn or info level |
| `maxtext.py` | `maxtext_args(layout)` and `vllm_engine_overrides(layout)`, replacing each experiment's `command_args()` |
| `layouts/*.json` | The layout files, one per model and kind (`gemma4-e4b-sft`, `gemma4-e4b-rl`, `olmicro-2.7b-rl`, `gemma4-26b-a4b-rl`) |
| `store.py` | Strict loader for the layout files (schema in its docstring) |
| `rl_view.py` | What the RL launchers read: `Layout` objects and the old-format `LAYOUTS` dicts (step 3) |
| `legacy.py` | Read-only loaders for today's tables (E4B `sft/sweep.json`, the three RL `layouts.py` + `recipe.yml`) |
| `convert_legacy.py` | Regenerates `layouts/*.json` from today's tables; `--check` reports drift |
| `report.py` | `PYTHONPATH=src python3 -m sftrl.hw.report [-v] [--legacy]` validates every layout file |

Each layout file states the recipe it was sized for (`sized_for`). Per accelerator it holds an ordered fallback list.
Every hardware setting is written out, with no hidden defaults. Each layout carries `notes` (the reasoning, copied from
the old comments) and `verified` (runs it trained in, with the evidence and any recipe difference). Unknown or missing
keys are errors.

Which file to edit (see `SWITCH_PLAN.md`):
- `gemma4-e4b-rl.json`, `olmicro-2.7b-rl.json`: edit directly. Their `layouts.py` modules read them (step 2).
- `gemma4-e4b-sft.json`: `supervisor.py` reads it, but until step 4 keep `sft/sweep.json` identical. Edit `sweep.json`,
  then run `python3 -m sftrl.hw.convert_legacy`.
- `gemma4-26b-a4b-rl.json`: a record. DeepScaleR's own `runtime/layouts.py` stays the source.

`tests/test_store.py` fails if a generated file drifts from its table.

Rules checked:
- hosts and devices match the slice;
- FSDP x TP = devices;
- `allow_split_physical_axes` is set when the mesh does not fit the physical grid;
- the SFT microbatch divides the global batch;
- RL: micro divides prompts per update, completions per microbatch divide over FSDP, and rollout DP x TP x EP = devices;
- RL: rollout DP is 1 on multi-host slices, and vLLM TP divides the query heads;
- RL: attention ranks x `max_num_seqs` hold one generation call (a warning: the excess queues);
- the vLLM HBM share leaves a positive cache budget (a warning);
- trainer state fits in HBM (an error), and trainer state plus sampler weights fit (a warning).

The memory check is a rough estimate: it leaves out activations, logits and the KV cache, which caused every OOM seen
so far. A layout that passes can still run out of memory. That is why layouts stay an ordered fallback list and carry a
`verified` record once they have run.

Not done yet:
- the supervisors and entries reading `layouts/*.json` instead of their own tables (new runs only; a running unit
  keeps its code). After that, delete `legacy.py` and `convert_legacy.py`;
- `verified` filled in automatically when a run finishes;
- `pyproject.toml`.

Tests: `PYTHONPATH=src python3 -m pytest -q src/sftrl/hw/tests`.
