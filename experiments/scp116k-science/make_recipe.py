"""Write the science SFT run folder: recipe.json (from the Codeforces SFT recipe), train.jsonl and the worker files.

The Codeforces recipe (runs/gemma4-e4b-openr1-codeforces-lowdata-sft/recipe.json, 279 updates done on a us-east5 v6e-8)
is copied with only the data, epochs, schedule length, checkpoints and output prefix changed. User 2026-12-05: open-ended
natural-science SCP-116K rows, constant LR 3e-5 (3% warmup), 6 epochs, batch 128, fp32 weights, every epoch kept.

  python3 make_recipe.py runs/sft-v1
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

CODE = Path(__file__).resolve().parent
MATH = CODE.parent / "gemma4-e4b/openr1-sftrl"
SOURCE_RUN = MATH / "runs/gemma4-e4b-openr1-codeforces-lowdata-sft"
GS = "gs:" + "//"
SITES = {   # run folder, experiment (run) name, output prefix, base checkpoint item
    # run names carry -3968 since 2026-12-06: user "olmicro and e4b should be using the same number, as well as olmicro
    # science sft and rl-zero" -> all use the OLMicro science SFT set (3,968 rows, sha 06e4382b); the 4,096-row runs
    # (full-fp32w-scp116k-science-sft[-c1]) never saved a checkpoint.
    "east5": (MATH / "runs/gemma4-e4b-scp116k-science-sft", "full-fp32w-scp116k-science-sft-3968",
              f"{GS}rebecca_east5/gemma4-e4b-scp116k-science/sft",
              f"{GS}rebecca_east5/afterpretraining/gemma4-e4b/base-maxtext-11b8250e/0/items"),
    "central1": (MATH / "runs/gemma4-e4b-scp116k-science-sft-central1", "full-fp32w-scp116k-science-sft-c1-3968",
                 f"{GS}rebecca_central1/gemma4-e4b-scp116k-science/sft",
                 f"{GS}rebecca_central1/afterpretraining/gemma4-e4b/base-maxtext-11b8250e/0/items"),
}
EPOCHS, BATCH, LR = 6, 128, 3e-5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sft_dir", type=Path, help="build_sft.py output (train.jsonl, summary.json)")
    parser.add_argument("--site", choices=sorted(SITES), default="east5")
    args = parser.parse_args()
    run_dir, experiment, output_prefix, base_checkpoint = SITES[args.site]
    if (run_dir / "supervisor-state.json").exists():
        raise SystemExit(f"{run_dir} already has a supervisor state: refusing to rewrite a started run's recipe")
    summary = json.loads((args.sft_dir / "summary.json").read_text())
    data = (args.sft_dir / "train.jsonl").read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    assert sha == summary["train_jsonl_sha256"], "train.jsonl differs from its summary"
    rows = data.count(b"\n")
    assert rows == summary["rows"], (rows, summary["rows"])
    assert rows >= BATCH and rows % BATCH == 0, f"{rows} rows: build_sft.py trims to a multiple of {BATCH}"

    recipe = json.loads((SOURCE_RUN / "recipe.json").read_text())
    per_epoch = rows // BATCH                       # the worker drops the last partial batch
    updates = per_epoch * EPOCHS
    recipe.update(
        experiment=experiment,
        base_checkpoint=base_checkpoint,
        status="validated local inputs",
        dataset="EricLu/SCP-116K (R1 traces) + shizhediao/SCP-116K-cleaned (answer keys)",
        dataset_revision="raw parquet convert 531028e0; cleaned ef01542b",
        selection=str(args.sft_dir.resolve() / "summary.json"),
        train_jsonl=str(run_dir / "train.jsonl"),
        train_jsonl_sha256=sha,
        training_rows=rows,
        epochs=EPOCHS,
        max_epochs=EPOCHS,
        optimizer_updates=updates,
        updates_per_epoch=per_epoch,
        epoch_checkpoint_updates=[per_epoch * k for k in range(1, EPOCHS + 1)],
        output_prefix=output_prefix,
        learning_rate=LR,
        lr_schedule="3% linear warmup, then constant at 3e-5",
        decided="user 2026-12-05: open-ended natural-science rows only; constant 3e-5, 6 epochs; eval GPQA Diamond avg@8 + "
                "MMLU-Pro physics/chemistry/biology 1K on base and epochs 2, 4, 6",
    )
    assert recipe["global_batch_size"] == BATCH and recipe["packing"] is False
    args_list = recipe["maxtext_args"]
    for i, item in enumerate(args_list):
        if item.startswith("num_epoch="):
            args_list[i] = f"num_epoch={EPOCHS}"
        if item.startswith("learning_rate="):
            assert item == "learning_rate=3e-5", item
        if item.startswith("learning_rate_final_fraction="):
            assert item == "learning_rate_final_fraction=1.0", item   # constant after warmup
    assert f"num_epoch={EPOCHS}" in args_list

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "worker").mkdir(exist_ok=True)
    for name in ("run_sft.py", "batch_checks.py"):
        shutil.copyfile(SOURCE_RUN / "worker" / name, run_dir / "worker" / name)
    staging = run_dir / "train.jsonl.staging"
    staging.write_bytes(data)
    staging.replace(run_dir / "train.jsonl")
    (run_dir / "recipe.json").write_text(json.dumps(recipe, indent=1) + "\n")
    print(json.dumps(dict(rows=rows, updates_per_epoch=per_epoch, optimizer_updates=updates, sha256=sha,
                          epoch_checkpoints=recipe["epoch_checkpoint_updates"]), indent=1))


if __name__ == "__main__":
    main()
