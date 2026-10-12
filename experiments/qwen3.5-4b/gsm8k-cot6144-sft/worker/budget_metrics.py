"""Per-optimizer-step compute-budget accounting (TPU time, FLOPs, tokens).

Observation only: nothing here changes batches, precision, losses, or checkpoints.
Each completed optimizer step yields one record that is
  * appended to a local JSONL file,
  * printed as one ``BUDGET_METRICS {json}`` log line (the tracked wrapper folds the
    latest record into its atomic status file),
  * logged to W&B under ``budget/*`` against its own step axis
    (``budget/optimizer_step``) with ``commit=False``, so the trainer's own W&B step
    sequence is untouched, and mirrored into ``run.summary`` (cumulative totals).

FLOP conventions (documented in BUDGET.md):
  training       6 * N_active * tokens      (forward + backward)
  forward only   2 * N_active * tokens      (rollout prefill/decode, logprob scoring)
"useful" counts real (non-pad) tokens; "padded" counts the fixed shapes the step
actually executes. Attention score FLOPs are excluded from both.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import threading
import time

SCHEMA_VERSION = 1
PHASES = ("rollout", "scoring", "train", "weight_sync", "checkpoint")


def active_params_from_hf_config(config: dict) -> dict:
    """Parameters touched per token for a Gemma-4 style (dense MLP + top-k MoE) decoder.

    Returns non-embedding active params, the LM-head (tied embedding) params, their
    sum (the N used in 6N/2N FLOP formulas) and the total parameter count.
    """
    t = config.get("text_config", config)
    h, layers, heads = t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"]
    kinds = t.get("layer_types") or ["full_attention"] * layers
    experts = t.get("num_experts") or 0
    top_k = t.get("top_k_experts") or 0
    moe_ff = t.get("moe_intermediate_size") or 0
    dense_ff = t["intermediate_size"]
    gated = 3  # gate, up, down projections

    def attention(kind):
        if kind == "full_attention" and t.get("global_head_dim"):
            hd, kv = t["global_head_dim"], t.get("num_global_key_value_heads") or t["num_key_value_heads"]
            k_and_v = 1 if t.get("attention_k_eq_v") else 2
        else:
            hd, kv, k_and_v = t["head_dim"], t["num_key_value_heads"], 2
        return 2 * h * heads * hd + k_and_v * h * kv * hd  # q + o, k (+ v)

    dense = gated * h * dense_ff
    expert = gated * h * moe_ff
    router = h * experts if experts else 0
    active = total = 0
    for kind in kinds:
        a = attention(kind)
        active += a + dense + top_k * expert + router
        total += a + dense + experts * expert + router
    lm_head = t["vocab_size"] * h
    return {"non_embedding_active": active, "lm_head": lm_head,
            "n_active_flops": active + lm_head, "total_text_params": total + lm_head}


def train_flops(n_active: float, tokens: float) -> float:
    return 6.0 * n_active * tokens


def forward_flops(n_active: float, tokens: float) -> float:
    return 2.0 * n_active * tokens


class StepBudget:
    """Accumulates one optimizer step's phase time, tokens and FLOPs."""

    def __init__(self, *, run_id: str, arm: str, accelerator: str, chips: int,
                 n_active: float, output_dir: Path | str, total_steps: int,
                 emit: bool = True, wandb_module=None, clock=time.time,
                 state_path: Path | str | None = None):
        self.run_id, self.arm, self.accelerator = run_id, arm, accelerator
        self.chips, self.n_active, self.total_steps = int(chips), float(n_active), total_steps
        self.output_dir = Path(output_dir)
        self.emit = emit
        self.clock = clock
        self._wandb = wandb_module
        self._lock = threading.Lock()
        self._stack = threading.local()
        self._wandb_axis_defined = False
        self.jsonl = self.output_dir / "budget-metrics.jsonl"
        self.state_path = Path(state_path) if state_path else self.output_dir / "budget-cumulative.json"
        self.cumulative = self._load_cumulative()
        self._reset(self.clock())

    # -- persistence -------------------------------------------------------
    def _load_cumulative(self) -> dict:
        # A recovered attempt continues the run's cumulative totals and appends
        # the new attempt's (restore/compile) time as non-step overhead.
        try:
            value = json.loads(self.state_path.read_text())
            if value.get("run_id") == self.run_id:
                return value
        except (OSError, ValueError):
            pass
        return {"run_id": self.run_id, "steps": 0, "last_optimizer_step": None,
                "wall_s": 0.0, "chip_s": 0.0, "phase_s": {p: 0.0 for p in PHASES + ("other",)},
                "tokens": {}, "flops": {}, "attempts": 0}

    def _reset(self, now: float) -> None:
        self.step_started = now
        self.phase_s = {p: 0.0 for p in PHASES}
        self.tokens: dict[str, int] = {}
        self.flops: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    # -- recording -----------------------------------------------------------
    def start_attempt(self, started_at: float | None = None) -> None:
        """Mark process start; time until the first step end counts as that step's 'other'."""
        with self._lock:
            self.cumulative["attempts"] = self.cumulative.get("attempts", 0) + 1
            self._reset(started_at if started_at is not None else self.clock())

    @contextlib.contextmanager
    def phase(self, name: str):
        """Time a phase; a nested phase (e.g. checkpoint inside train) is exclusive of its parent."""
        if name not in PHASES:
            raise ValueError(name)
        stack = self._stack.__dict__.setdefault("names", [])
        began = self.clock()
        stack.append(name)
        try:
            yield
        finally:
            stack.pop()
            elapsed = self.clock() - began
            with self._lock:
                self.phase_s[name] += elapsed
                if stack:
                    self.phase_s[stack[-1]] -= elapsed

    def add_phase(self, name: str, seconds: float) -> None:
        """Charge a duration measured elsewhere (e.g. by a coordinator) to a phase."""
        if name not in PHASES:
            raise ValueError(name)
        with self._lock:
            self.phase_s[name] += max(0.0, float(seconds))

    def add_tokens(self, **counts) -> None:
        with self._lock:
            for key, value in counts.items():
                self.tokens[key] = self.tokens.get(key, 0) + int(value)

    def add_flops(self, **values) -> None:
        with self._lock:
            for key, value in values.items():
                self.flops[key] = self.flops.get(key, 0.0) + float(value)

    def count(self, **counts) -> None:
        with self._lock:
            for key, value in counts.items():
                self.counts[key] = self.counts.get(key, 0) + int(value)

    # -- step boundary -------------------------------------------------------
    def end_step(self, optimizer_step: int, extra: dict | None = None) -> dict:
        with self._lock:
            now = self.clock()
            wall = max(0.0, now - self.step_started)
            phases = dict(self.phase_s)
            phases["other"] = max(0.0, wall - sum(phases.values()))
            flops = dict(self.flops)
            flops["total_useful"] = sum(v for k, v in flops.items() if k.endswith("_useful"))
            flops["total_padded"] = sum(v for k, v in flops.items() if k.endswith("_padded"))
            c = self.cumulative
            c["steps"] += 1
            c["last_optimizer_step"] = optimizer_step
            c["wall_s"] += wall
            c["chip_s"] += wall * self.chips
            for k, v in phases.items():
                c["phase_s"][k] = c["phase_s"].get(k, 0.0) + v
            for k, v in self.tokens.items():
                c["tokens"][k] = c["tokens"].get(k, 0) + v
            for k, v in flops.items():
                c["flops"][k] = c["flops"].get(k, 0.0) + v
            record = {
                "schema_version": SCHEMA_VERSION, "run_id": self.run_id, "arm": self.arm,
                "optimizer_step": optimizer_step, "total_optimizer_steps": self.total_steps,
                "step_started_at": self.step_started, "step_ended_at": now,
                "accelerator": self.accelerator, "chips": self.chips,
                "wall_s": wall, "chip_s": wall * self.chips, "phase_s": phases,
                "tokens": dict(self.tokens), "counts": dict(self.counts),
                "flops": flops, "n_active_flops": self.n_active,
                "cumulative": json.loads(json.dumps(c)),
            }
            if extra:
                record.update(extra)
            self._reset(now)
        if self.emit:
            self._write(record)
        return record

    def _write(self, record: dict) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with self.jsonl.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp = self.state_path.with_name(f".{self.state_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record["cumulative"], sort_keys=True))
        os.replace(tmp, self.state_path)
        print("BUDGET_METRICS " + line, flush=True)
        self._log_wandb(record)

    def _log_wandb(self, record: dict) -> None:
        wandb = self._wandb
        if wandb is None:
            try:
                import wandb  # noqa: PLC0415
            except ImportError:
                return
        run = getattr(wandb, "run", None)
        if run is None:
            return
        try:
            if not self._wandb_axis_defined:
                wandb.define_metric("budget/optimizer_step")
                wandb.define_metric("budget/*", step_metric="budget/optimizer_step")
                self._wandb_axis_defined = True
            flat = {"budget/optimizer_step": record["optimizer_step"],
                    "budget/chips": record["chips"],
                    "budget/step_wall_s": record["wall_s"],
                    "budget/step_chip_hours": record["chip_s"] / 3600.0}
            flat.update({f"budget/phase_s/{k}": v for k, v in record["phase_s"].items()})
            flat.update({f"budget/tokens/{k}": v for k, v in record["tokens"].items()})
            flat.update({f"budget/flops/{k}": v for k, v in record["flops"].items()})
            c = record["cumulative"]
            flat.update({"budget/cum/chip_hours": c["chip_s"] / 3600.0, "budget/cum/wall_hours": c["wall_s"] / 3600.0})
            flat.update({f"budget/cum/tokens/{k}": v for k, v in c["tokens"].items()})
            flat.update({f"budget/cum/flops/{k}": v for k, v in c["flops"].items()})
            flat.update({f"budget/cum/phase_hours/{k}": v / 3600.0 for k, v in c["phase_s"].items()})
            wandb.log(flat, commit=False)
            for key, value in flat.items():
                if key.startswith("budget/cum/") or key == "budget/optimizer_step":
                    run.summary[key] = value
        except Exception as error:  # observability must never stop training
            print(f"BUDGET_METRICS_WANDB_ERROR {type(error).__name__}: {error}", flush=True)


def safe(fn, *args, **kwargs):
    """Run an accounting step; log and swallow any error so observation never stops training."""
    try:
        return fn(*args, **kwargs)
    except Exception as error:
        print(f"BUDGET_METRICS_ERROR {getattr(fn, '__name__', fn)}: {type(error).__name__}: {error}", flush=True)
        return None


def fold_into_status(state: dict, line: str) -> bool:
    """Tracked-wrapper helper: keep the latest budget record in the atomic status."""
    marker = "BUDGET_METRICS "
    at = line.find(marker)
    if at < 0:
        return False
    try:
        record = json.loads(line[at + len(marker):].strip())
    except ValueError:
        return False
    c = record.get("cumulative", {})
    state["budget"] = {
        "optimizer_step": record.get("optimizer_step"),
        "observed_at": record.get("step_ended_at"),
        "accelerator": record.get("accelerator"), "chips": record.get("chips"),
        "step_wall_s": record.get("wall_s"), "step_phase_s": record.get("phase_s"),
        "step_tokens": record.get("tokens"), "step_flops": record.get("flops"),
        "cum_chip_hours": c.get("chip_s", 0.0) / 3600.0, "cum_tokens": c.get("tokens"),
        "cum_flops": c.get("flops"), "cum_phase_s": c.get("phase_s"),
    }
    return True
