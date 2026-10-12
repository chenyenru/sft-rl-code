#!/usr/bin/env python3
"""Run one worker command with local logs and an atomic progress/status sidecar."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_metrics  # noqa: E402  (stdlib-only at import time)


WANDB_URL = re.compile(r"https://(?:www\.)?wandb\.ai/[^\s<>\"']+/runs/[^\s<>\"']+")
STEP_PATTERNS = (
    re.compile(r"\boptimizer_step[=: ]+(\d+)\b", re.I),
    re.compile(r"\b(?:training|global)[ _-]?step[=: ]+(\d+)\b", re.I),
    re.compile(r"Actor Training[^\r\n]*?\b(\d+)\s*/\s*(\d+)\b", re.I),
)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def phase_for(line: str, current: str) -> str:
    lower = line.lower()
    if "traceback (most recent call last)" in lower:
        return "runtime-error"
    if "actor training" in lower or "optimizer_step" in lower:
        return "training"
    if "compil" in lower or "warmup" in lower:
        return "compiling"
    if "restore" in lower or "checkpoint" in lower:
        return "restoring-checkpoint"
    if "init engine" in lower or "creating policy model" in lower:
        return "initializing-model"
    return current


def parse_progress(text: str, state: dict, total_steps: int) -> None:
    state["phase"] = phase_for(text, state["phase"])
    for pattern in STEP_PATTERNS:
        matches = list(pattern.finditer(text))
        if matches:
            step = int(matches[-1].group(1))
            if 0 <= step <= total_steps:
                state["optimizer_step"] = max(state["optimizer_step"] or 0, step)
                state["phase"] = "training"
    for line in text.splitlines():
        if budget_metrics.fold_into_status(state, line):
            state["phase"] = "training"
            step = state["budget"].get("optimizer_step")
            if isinstance(step, int) and 0 <= step <= total_steps:
                state["optimizer_step"] = max(state["optimizer_step"] or 0, step)
    urls = WANDB_URL.findall(text)
    if urls:
        state["wandb"]["url"] = urls[-1].rstrip(".,;)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--worker", required=True, type=int)
    parser.add_argument("--total-steps", required=True, type=int)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing command after --")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.status.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    state = {
        "schema_version": 1,
        "run_id": args.run_id,
        "job_id": args.job_id,
        "worker": args.worker,
        "state": "STARTING",
        "phase": "starting",
        "started_at": started,
        "updated_at": started,
        "last_log_at": None,
        "optimizer_step": None,
        "total_optimizer_steps": args.total_steps,
        "wandb": {
            "project": args.wandb_project,
            "run_name": args.wandb_run_name,
            "url": None,
        },
        "wrapper_pid": os.getpid(),
        "child_pid": None,
        "exit_code": None,
    }
    atomic_json(args.status, state)

    child = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        start_new_session=True,
    )
    state.update(state="RUNNING", child_pid=child.pid, updated_at=time.time())
    atomic_json(args.status, state)

    def forward(signum, _frame):
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    selector = selectors.DefaultSelector()
    assert child.stdout is not None
    selector.register(child.stdout, selectors.EVENT_READ)
    pending = b""
    last_status_write = 0.0
    with args.log.open("ab", buffering=0) as log:
        header = (
            f"TRACKED_RUN_START run_id={args.run_id} job_id={args.job_id} "
            f"worker={args.worker} total_optimizer_steps={args.total_steps} "
            f"wandb_project={args.wandb_project} wandb_run_name={args.wandb_run_name}\n"
        ).encode()
        log.write(header)
        while True:
            events = selector.select(timeout=5)
            for key, _ in events:
                block = os.read(key.fd, 65536)
                if not block:
                    selector.unregister(key.fileobj)
                    continue
                log.write(block)
                pending += block
                pieces = re.split(b"([\r\n])", pending)
                pending = pieces.pop() if len(pieces) % 2 else b""
                text = b"".join(pieces).decode(errors="replace")
                now = time.time()
                state["last_log_at"] = now
                parse_progress(text, state, args.total_steps)
            now = time.time()
            if now - last_status_write >= 5:
                state["updated_at"] = now
                atomic_json(args.status, state)
                last_status_write = now
            if child.poll() is not None and not selector.get_map():
                break
        if pending:
            parse_progress(pending.decode(errors="replace"), state, args.total_steps)
    finished = time.time()
    state.update(
        state="SUCCEEDED" if child.returncode == 0 else "FAILED",
        phase="complete" if child.returncode == 0 else "failed",
        updated_at=finished,
        finished_at=finished,
        exit_code=child.returncode,
    )
    atomic_json(args.status, state)
    return int(child.returncode or 0)


if __name__ == "__main__":
    sys.exit(main())
