"""Science SFT of Gemma 4 E4B base on the SCP-116K R1 set, with the Codeforces launcher's proven worker on us-east5 v6e.

Copied from experiments/open-r1-codeforces-sftrl/full_sft.py (completed 279 updates on a us-east5 v6e-8, 2026-11-29)
without its named-slice exception: claims only unowned or own us-east5 v6e-8 or v6e-32 slots through the 60K
supervisor's capacity logic (v6e-32 added 2026-12-05: the 60K SFT trained on it with layout fsdp32-pdbs1; the run pins
to whichever it trains on first). Run folder: experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-scp116k-science-sft (recipe.json,
train.jsonl, worker/ = the Codeforces run's worker files, byte for byte). Training data is copied to each host by
scp from the controller (upload only) and SHA-256 checked there; checkpoints go to gs://rebecca_east5.

  sft_e4b.py [--site east5|central1] register     Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  sft_e4b.py [--site east5|central1] candidates   dry run of the capacity step
  sft_e4b.py [--site east5|central1] run          the controller loop (unit gemma4-e4b-scp116k-science-sft[-central1])

--site central1 (user 2026-12-06 in this session: "Yes, add the central1 run", in parallel with us-east5): a separate,
fresh run with its own experiment id, run folder, state, Jobman experiment, unit and checkpoints in rebecca_central1, on
us-central1-b v6e-32 only. The shared supervisor's region settings (REGION, ZONES, BUCKET, SWEEP base_checkpoint/prefix)
are overridden for it. The E4B base is the MaxText conversion under rebecca_central1 afterpretraining/gemma4-e4b/
base-maxtext-11b8250e (made create-once by the E4B RL-Zero central1 run with runtime/convert_base.sh's arguments); a
placement trains only once that checkpoint's CONVERTED.json marker exists (checked over SSH on the TPU host, in region).
The two sites never read each other's buckets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
MATH = CODE.parent / "gemma4-e4b/openr1-sftrl"
sys.path.insert(0, str(MATH / "controller"))
import supervise_60k as math  # noqa: E402  pylint: disable=wrong-import-position

sweep = math.sweep
GS = "gs:" + "//"
SITES = {
    "east5": dict(exp="gemma4-e4b-scp116k-science-sft", region="us-east5",
                  zones=["us-east5-a", "us-east5-b", "us-east5-c"], bucket="rebecca_east5",
                  base=f"{GS}rebecca_east5/afterpretraining/gemma4-e4b/base-maxtext-11b8250e",
                  accelerators=("v6e-8", "v6e-32"), pool_run="SCP116K-SCIENCE-SFT", unit="e4b-science",
                  check_base=False),
    "central1": dict(exp="gemma4-e4b-scp116k-science-sft-central1", region="us-central1", zones=["us-central1-b"],
                     bucket="rebecca_central1",
                     base=f"{GS}rebecca_central1/afterpretraining/gemma4-e4b/base-maxtext-11b8250e",
                     accelerators=("v6e-32",), pool_run="SCP116K-SCIENCE-SFT-C1", unit="e4b-sci-c1",
                     check_base=True),
}
SITE = SITES["east5"]
EXP = SITE["exp"]
RUN = MATH / "runs" / EXP
ACCELERATORS = SITE["accelerators"]


def set_site(name):
    global SITE, EXP, RUN, ACCELERATORS  # pylint: disable=global-statement
    SITE = SITES[name]
    EXP, ACCELERATORS = SITE["exp"], SITE["accelerators"]
    RUN = MATH / "runs" / EXP


BASE_RECHECK = 3600   # after a "base missing" release, wait this long before claiming again


class Controller(math.Supervisor):
    base_missing_until = 0.0

    def wants_slot(self):
        return time.time() >= self.base_missing_until and super().wants_slot()

    def usable(self):
        return [acc for acc in super().usable() if acc in ACCELERATORS]

    def stage(self, placement):
        if SITE["check_base"]:
            marker = f"{SITE['base']}/CONVERTED.json"
            found = sweep.ssh(placement, f"gcloud storage ls {shlex.quote(marker)} 2>&1", 0, timeout=120, check=False)
            if found.returncode:
                text = (found.stdout or "") + (found.stderr or "")
                if "matched no objects" in text or "not found: 404" in text:
                    # the region has no converted base: do not sit on the slice waiting for another run to make it
                    sweep.log(f"{placement['session']} releasing: the region's E4B base is missing ({marker}); "
                              f"no new claim for {BASE_RECHECK // 60} min")
                    self.release(placement, "region E4B base not converted yet")
                    self.base_missing_until = time.time() + BASE_RECHECK
                else:
                    sweep.log(f"{placement['session']} base check failed, retrying: {text.strip()[-200:]}")
                return False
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
        if acc not in ACCELERATORS or ident["zone"] not in SITE["zones"]:
            raise ValueError(f"Placement {acc} in {ident['zone']} is outside this site's {ACCELERATORS} in {SITE['zones']}")
        return sweep.Supervisor.claim(self, rid, ident, node_id, acc, [])

    def run(self):
        sweep.log(f"Starting {EXP}")
        try:
            while True:
                try:
                    self.tick()
                    if self.all_done() and not self.live():
                        total = math.RECIPE["optimizer_updates"]
                        sweep.jobman("lifecycle", experiment=EXP, state="COMPLETED",
                                     note=f"Completed all {total} science SFT optimizer updates.")
                        self.write_status("COMPLETED")
                        return
                except Exception as exc:  # pylint: disable=broad-except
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
    assert recipe["output_prefix"].startswith(f"{GS}{SITE['bucket']}/"), recipe["output_prefix"]
    sweep.EXPERIMENT_ID = EXP
    sweep.POOL_RUN = SITE["pool_run"]
    sweep.UNIT = SITE["unit"]
    sweep.REGION, sweep.ZONES, sweep.BUCKET = SITE["region"], list(SITE["zones"]), SITE["bucket"]
    sweep.POLL_EVERY = 60
    sweep.RECIPE = recipe
    sweep.RUN_DIR = RUN
    sweep.STATE_PATH = RUN / "supervisor-state.json"
    sweep.STATUS_PATH = RUN / "supervisor-status.json"
    sweep.SWEEP = dict(sweep.SWEEP, prefix=recipe["output_prefix"].rsplit("/", 1)[0], bucket=SITE["bucket"],
                       base_checkpoint=SITE["base"])
    sweep.RUNS = {name: dict(lr=recipe["learning_rate"], epochs=recipe["epochs"],
                            checkpoint_every=recipe["checkpoint_every_updates"],
                            keep=recipe["keep_resume_checkpoints"], output="sft", epoch_checkpoints=True)}
    sweep.eval_labels = lambda: []
    return recipe


def register(recipe):
    import yaml  # pylint: disable=import-outside-toplevel
    from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
    from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
    from jobman.database import Database  # pylint: disable=import-outside-toplevel

    db = Database()
    entry = dict(id=EXP, title=f"Gemma 4 E4B base · SCP-116K science R1 SFT ({SITE['region']})",
                 task_kind="training", portable_task=str(Path(__file__).resolve()),
                 compatible_accelerators=list(ACCELERATORS), allowed_regions=[SITE["region"]],
                 artifact_buckets={SITE["region"]: [SITE["bucket"]]}, assigned_resource_ids=[],
                 checkpoint_id=f"google/gemma-4-E4B@{recipe['model_revision']}")
    with request_lock(db.root):
        registry = default_registry_path(db)
        original = registry.read_text()
        data = yaml.safe_load(original)
        if not any(row["id"] == EXP for row in data["experiments"]):
            data["experiments"].append(entry)
            BoardRegistry.model_validate(data)
            (RUN / "control-board.before-register.yaml").write_text(original)
            staging = registry.with_suffix(".yaml.science-staging")
            staging.write_text(yaml.safe_dump(data, sort_keys=False))
            staging.replace(registry)
    db.register_experiment_shards(EXP, ["sft"])
    db.set_experiment_lifecycle(EXP, "ACTIVE",
        note=f"SCP-116K science SFT: {recipe['training_rows']} rows, {recipe['optimizer_updates']} updates "
             f"({recipe['epochs']} epochs, constant {recipe['learning_rate']}). Same E4B base and worker as the "
             f"Codeforces SFT. {SITE['region']} {'/'.join(ACCELERATORS)}, bucket {SITE['bucket']}. "
             f"Local status: {sweep.STATUS_PATH}")
    print(f"Jobman ACTIVE: {EXP}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", choices=sorted(SITES), default="east5")
    parser.add_argument("action", choices=("register", "candidates", "run"))
    args = parser.parse_args()
    set_site(args.site)
    recipe = configure()
    check = hashlib.sha256()
    with (RUN / "train.jsonl").open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            check.update(chunk)
    if check.hexdigest() != recipe["train_jsonl_sha256"]:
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
