"""Run Codeforces SFT with the proven Gemma math worker on us-east5 v6e-8."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

EXP = "gemma4-e4b-openr1-codeforces-lowdata-sft"
CODE = Path(__file__).resolve().parent
MATH = CODE.parent / "gemma4-e4b/openr1-sftrl"
RUN = MATH / "runs" / EXP
NAMED_TPU = "rebecca-spare-us-east5-b-v6e8-rf424e42e5d7338fa8314"
NAMED_RESOURCE = "olmo3-v6e8-retry4-east5b-20260826:2"
NAMED_OWNER = "qwen38-27b-vero-sft-traces-20261024"
sys.path.insert(0, str(MATH / "controller"))
import supervise_60k as math

sweep = math.sweep


class Controller(math.Supervisor):
    def usable(self):
        return [acc for acc in super().usable() if acc == "v6e-8"]

    def stage(self, placement):
        remote = f"{self.src()}/experiments/gemma4-e4b/openr1-sftrl/sft"
        data = self.data_path()
        checksum = math.RECIPE["train_jsonl_sha256"]
        check = f"echo {shlex.quote(checksum + '  ' + data)} | sha256sum --check --status"
        temporary = data + ".staging"
        verify = f"echo {shlex.quote(checksum + '  ' + temporary)} | sha256sum --check --status"

        def stage_worker(worker):
            for source, destination in (
                (math.RECIPE_PATH, f"{remote}/recipe.json"),
                (RUN / "worker/run_sft.py", f"{remote}/worker/run_sft.py"),
                (RUN / "worker/batch_checks.py", f"{remote}/worker/batch_checks.py"),
            ):
                self.configure_worker(placement, worker, source, destination)
            directory = shlex.quote(str(Path(data).parent))
            present = sweep.ssh(placement, f"mkdir -p {directory} && {check}", worker, check=False)
            if present.returncode:
                process = subprocess.run([
                    "gcloud", "compute", "tpus", "tpu-vm", "scp", str(RUN / "train.jsonl"),
                    f"{sweep.TPU_USER}@{placement['tpu_name']}:{temporary}",
                    f"--project={sweep.PROJECT}", f"--zone={placement['zone']}",
                    f"--worker={worker}", f"--ssh-key-file={sweep.SSH_KEY}", "--quiet",
                ], timeout=1200, capture_output=True, text=True)
                if process.returncode:
                    raise RuntimeError(f"Training data SCP failed: {process.stderr[-600:]}")
                sweep.ssh(placement, f"set -e; {verify}; mv {shlex.quote(temporary)} {shlex.quote(data)}; {check}",
                          worker)

        sweep.per_host(placement, stage_worker)
        return True

    def probe_slot(self, rid, acc, central, allowed):
        return sweep.Supervisor.probe_slot(self, rid, acc, central, allowed)

    def claim(self, rid, ident, node_id, acc, pool_exps):
        if acc != "v6e-8" or not ident["zone"].startswith("us-east5-"):
            raise ValueError("Placement is outside the authorized v6e-8 region")
        allowed = [NAMED_OWNER] if (rid, ident["tpu_name"]) == (NAMED_RESOURCE, NAMED_TPU) else []
        return sweep.Supervisor.claim(self, rid, ident, node_id, acc, allowed)

    def capacity(self, dry=False):
        if self.wants_slot():
            row = next((item for item in self.board() if item["resource_id"] == NAMED_RESOURCE), None)
            assigned = row.get("assigned_experiment_id") if row else None
            claimed = {run["resource_id"] for run in sweep.jobman("active_claims")}
            if (row and row.get("tpu_name") == NAMED_TPU and assigned == NAMED_OWNER
                    and NAMED_RESOURCE not in claimed):
                probe = self.probe_slot(NAMED_RESOURCE, "v6e-8", sweep.jobman("central_reservations"),
                                        {EXP, NAMED_OWNER})
                if not isinstance(probe, str) and probe[0]["tpu_name"] == NAMED_TPU:
                    if dry:
                        self.pool_note = f"would claim the authorized slice {NAMED_TPU}"
                        return
                    try:
                        self.claim(NAMED_RESOURCE, *probe, "v6e-8", [])
                    except RuntimeError as exc:
                        if not str(exc).startswith("jobman claim failed"):
                            raise
                        self.verdicts[NAMED_RESOURCE] = f"authorized slice claim refused: {exc}"
                    else:
                        return
                else:
                    self.verdicts[NAMED_RESOURCE] = f"authorized slice: {probe if isinstance(probe, str) else 'replaced'}"
        return super().capacity(dry=dry)

    def run(self):
        sweep.log(f"Starting {EXP}")
        try:
            while True:
                try:
                    self.tick()
                    if self.all_done() and not self.live():
                        sweep.jobman("lifecycle", experiment=EXP, state="COMPLETED",
                                     note="Completed all 279 Codeforces SFT optimizer updates.")
                        self.write_status("COMPLETED")
                        return
                except Exception as exc:
                    sweep.log(f"Controller tick failed: {type(exc).__name__}: {exc}")
                time.sleep(sweep.TICK)
        finally:
            if self.agent:
                self.agent.close()


def configure():
    recipe_path = RUN / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    name = recipe["experiment"]
    math.RECIPE_PATH, math.RECIPE, math.NAME = recipe_path, recipe, name
    math.TARGET_NAME = math.TARGET_RESOURCE = math.TARGET_OWNER = None
    sweep.EXPERIMENT_ID = EXP
    sweep.POOL_RUN = "OPENR1-CODEFORCES-FULL"
    sweep.UNIT = "e4b-codeforces"
    sweep.POLL_EVERY = 60
    sweep.RECIPE = recipe
    sweep.RUN_DIR = RUN
    sweep.STATE_PATH = RUN / "supervisor-state.json"
    sweep.STATUS_PATH = RUN / "supervisor-status.json"
    sweep.SWEEP = dict(sweep.SWEEP, prefix=recipe["output_prefix"].rsplit("/", 1)[0])
    sweep.RUNS = {name: dict(lr=recipe["learning_rate"], epochs=recipe["epochs"],
                            checkpoint_every=recipe["checkpoint_every_updates"],
                            keep=recipe["keep_resume_checkpoints"], output="sft", epoch_checkpoints=True)}
    sweep.eval_labels = lambda: []
    return recipe


def register(recipe):
    import yaml
    from jobman.board import BoardRegistry, default_registry_path
    from jobman.board_assignments import request_lock
    from jobman.database import Database

    db = Database()
    entry = dict(id=EXP, title="Gemma 4 E4B base · Open-R1 Codeforces · full low-data SFT",
                 task_kind="training", portable_task=str(Path(__file__).resolve()),
                 compatible_accelerators=["v6e-8"], allowed_regions=["us-east5"],
                 artifact_buckets={"us-east5": ["rebecca_east5"]}, assigned_resource_ids=[],
                 checkpoint_id=f"google/gemma-4-E4B@{recipe['model_revision']}")
    with request_lock(db.root):
        registry = default_registry_path(db)
        original = registry.read_text()
        data = yaml.safe_load(original)
        if not any(row["id"] == EXP for row in data["experiments"]):
            data["experiments"].append(entry)
            BoardRegistry.model_validate(data)
            (RUN / "control-board.before-register.yaml").write_text(original)
            staging = registry.with_suffix(".yaml.codeforces-staging")
            staging.write_text(yaml.safe_dump(data, sort_keys=False))
            staging.replace(registry)
    db.register_experiment_shards(EXP, ["sft"])
    db.set_experiment_lifecycle(EXP, "ACTIVE",
        note=f"Verified Codeforces SFT: 1008 distinct problems, 12000 rows, 279 updates. "
             f"Same Gemma 4 E4B base and full math worker recipe. v6e-8 only. Local status: {sweep.STATUS_PATH}")
    print(f"Jobman ACTIVE: {EXP}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "candidates", "run"))
    args = parser.parse_args()
    recipe = configure()
    with (RUN / "train.jsonl").open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
        if digest is None:
            check = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                check.update(chunk)
            digest = check.hexdigest()
    if digest != recipe["train_jsonl_sha256"]:
        raise ValueError("Local training data checksum mismatch")
    if args.action == "register":
        register(recipe)
    elif args.action == "candidates":
        controller = Controller()
        controller.capacity(dry=True)
        print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=2))
    else:
        Controller().run()


if __name__ == "__main__":
    main()
