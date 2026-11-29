"""Exercise the math SFT worker with one coding update on an explicitly authorized TPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

MATH = Path(__file__).resolve().parents[1] / "gemma4-e4b/openr1-sftrl"
sys.path.insert(0, str(MATH / "controller"))
import supervise_60k as math

sweep = math.sweep
ROOT = Path("/tmp/open-r1-codeforces-lowdata/sft-smoke")
ZONE = "us-east5-b"


class SmokeSupervisor(math.Supervisor):
    def stage(self, placement):
        remote = f"{self.src()}/experiments/gemma4-e4b/openr1-sftrl/sft"
        data = self.data_path()
        checksum = math.RECIPE["train_jsonl_sha256"]
        check = f"echo {shlex.quote(checksum + '  ' + data)} | sha256sum --check --status"
        temporary = data + ".staging"
        verify = f"echo {shlex.quote(checksum + '  ' + temporary)} | sha256sum --check --status"

        def stage_worker(worker):
            for source, path in (
                (math.RECIPE_PATH, f"{remote}/recipe.json"),
                (math.SOURCE / "worker/run_sft.py", f"{remote}/worker/run_sft.py"),
                (math.SOURCE / "worker/batch_checks.py", f"{remote}/worker/batch_checks.py"),
            ):
                self.configure_worker(placement, worker, source, path)
            directory = shlex.quote(str(Path(data).parent))
            present = sweep.ssh(placement, f"mkdir -p {directory} && {check}", worker, check=False)
            if present.returncode:
                subprocess.run([
                    "gcloud", "compute", "tpus", "tpu-vm", "scp", str(ROOT / "train.jsonl"),
                    f"{sweep.TPU_USER}@{placement['tpu_name']}:{temporary}",
                    f"--project={sweep.PROJECT}", f"--zone={placement['zone']}",
                    f"--worker={worker}", f"--ssh-key-file={sweep.SSH_KEY}", "--quiet",
                ], check=True, timeout=180, capture_output=True, text=True)
                sweep.ssh(placement, f"set -e; {verify}; mv {shlex.quote(temporary)} {shlex.quote(data)}; {check}",
                          worker)

        sweep.per_host(placement, stage_worker)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node")
    parser.add_argument("resource")
    parser.add_argument("owner")
    parser.add_argument("accelerator", choices=sweep.LAYOUTS)
    args = parser.parse_args()
    original = json.loads((ROOT / "recipe.json").read_text())
    run_root = ROOT / args.node
    run_root.mkdir(parents=True, exist_ok=True)
    recipe_path = run_root / "recipe.json"
    recipe = dict(original, experiment=f"{original['experiment']}-{args.node.rsplit('-', 1)[-1][:9]}")
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    name = recipe["experiment"]
    train = (ROOT / "train.jsonl").read_bytes()
    if hashlib.sha256(train).hexdigest() != recipe["train_jsonl_sha256"] or train.count(b"\n") != 128:
        raise ValueError("Smoke data does not match the one-batch math recipe")
    math.RECIPE_PATH, math.RECIPE, math.NAME, math.ZONE = recipe_path, recipe, name, ZONE
    math.TARGET_NAME, math.TARGET_RESOURCE, math.TARGET_OWNER = args.node, args.resource, args.owner
    sweep.RECIPE = recipe
    sweep.POOL_RUN = "OPENR1-CODEFORCES-SMOKE"
    sweep.UNIT = "e4b-code-smoke"
    sweep.POLL_EVERY = 25
    sweep.RUN_DIR = run_root
    sweep.STATE_PATH = run_root / "supervisor-state.json"
    sweep.STATUS_PATH = run_root / "supervisor-status.json"
    sweep.SWEEP = dict(sweep.SWEEP, prefix=recipe["output_prefix"].rsplit("/", 1)[0])
    sweep.RUNS = {name: dict(lr=recipe["learning_rate"], epochs=1, checkpoint_every=1,
                            keep=2, output="sft-smoke", epoch_checkpoints=True)}
    sweep.eval_labels = lambda: []
    controller = SmokeSupervisor()
    placement = next(iter(controller.live()), None)
    try:
        if not placement:
            board = [row for row in controller.board() if row["resource_id"] == args.resource]
            if len(board) != 1 or board[0].get("assigned_experiment_id") != args.owner:
                raise RuntimeError("Named slice assignment changed")
            central = sweep.jobman("central_reservations")
            probe = controller.probe_slot(args.resource, args.accelerator, central, {args.owner})
            if isinstance(probe, str):
                raise RuntimeError(probe)
            controller.claim(args.resource, *probe, args.accelerator, [])
            placement = controller.live()[0]
        deadline = time.monotonic() + 3600
        while controller.live() and time.monotonic() < deadline:
            controller.drive(placement)
            controller.save()
            controller.write_status("ACTIVE")
            if not controller.live():
                break
            if controller.state["node_failures"].get(placement["node_id"], {}).get("count", 0) >= 1:
                raise RuntimeError("Smoke worker failed; inspect the worker logs")
            time.sleep(15)
        if not controller.all_done():
            raise RuntimeError("Smoke run ended before completing one optimizer update")
    finally:
        for item in controller.live():
            controller.release(item, "Codeforces SFT smoke finished or interrupted")
            controller.drive(item)
        controller.save()
        controller.write_status("ACTIVE")
        if controller.agent:
            controller.agent.close()


if __name__ == "__main__":
    main()
