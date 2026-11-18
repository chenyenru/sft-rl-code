"""Preflight checks for the E4B OpenR1-Math SFT recipe. Run: python -I -m pytest -q tests/test_preflight.py"""
import hashlib, json, math, sys
from pathlib import Path
import pytest

SFT = Path(__file__).resolve().parents[1]
PROMPTS = SFT.parents[3] / "data" / "prompts"
sys.path.insert(0, str(PROMPTS))
import shared_format as fmt  # noqa: E402

RECIPE = json.loads((SFT / "recipe.json").read_text())
ARGS = dict(a.split("=", 1) for a in RECIPE["maxtext_args"])


def test_sft_rows_use_the_shared_template():
    # MaxText SFT renders [system, user] (prompt) and [system, user, assistant] (full) with one template and trains on
    # the difference, so the difference must be exactly the target + <eos>.
    target = "r</think>\n<answer>\n\\boxed{5}\n</answer>"
    assert fmt.render("q", target) == fmt.render("q") + target + "<eos>"


def test_recipe_matches_maxtext_args():
    assert ARGS["max_target_length"] == str(RECIPE["max_length"])
    assert RECIPE["max_length"] >= RECIPE["max_response_tokens"] + 1024
    assert float(ARGS["learning_rate"]) == RECIPE["learning_rate"]
    assert ARGS["num_epoch"] == str(RECIPE["epochs"]) and ARGS["packing"] == "false"
    assert ARGS["sft_train_on_completion_only"] == "true" and ARGS["train_data_columns"] == "[messages]"
    assert float(ARGS["adam_weight_decay"]) == RECIPE["adam"]["weight_decay"]
    assert ARGS["scan_layers"] == "false"  # MaxText rejects scan_layers=True for gemma4-e4b (per-layer KV sharing)
    # fp32 weights by default (2026-11-18); run_sft.py checks the built parameters against "precision"
    assert {k: ARGS[k] for k in ("dtype", "weight_dtype", "mu_dtype")} == RECIPE["precision"]
    assert RECIPE["precision"] == {"dtype": "bfloat16", "weight_dtype": "float32", "mu_dtype": "bfloat16"}


def test_data_matches_recipe():
    stats_path = Path(RECIPE["train_jsonl"]).parents[1] / "stats.json"  # build_data.py out_dir
    if RECIPE["train_jsonl_sha256"] is None:
        pytest.skip("data not frozen in recipe.json yet")
    stats = json.loads(stats_path.read_text())
    assert hashlib.sha256(Path(RECIPE["train_jsonl"]).read_bytes()).hexdigest() == RECIPE["train_jsonl_sha256"]
    assert stats["sft"]["rows"] == RECIPE["training_rows"]
    assert stats["sft"]["tokens"]["total"]["max"] <= RECIPE["max_length"]
    assert stats["sft"]["tokens"]["response"]["max"] <= RECIPE["max_response_tokens"]
    assert RECIPE["optimizer_updates"] == math.ceil(RECIPE["training_rows"] / RECIPE["global_batch_size"]) * RECIPE["epochs"]
