"""Fail-closed formal export + W&B completion check + SGLang reload for Raven/Huginn."""

import argparse
import math
import os
from pathlib import Path
import time

from common import HERE, ROOT, get_spec, hashes, provenance, read, save, sha
from gate_target import reload_model
from gate_train import backup, check_files
from preflight import export


def validate_completion(outcome, recipe, checkpoint, validation):
    if outcome.get("smoke") or not outcome.get("full_epoch"):
        raise ValueError("Only a completed formal run can be exported")
    epochs = recipe["dataset_epochs"]
    if checkpoint["recipe"] != recipe or checkpoint["epoch_cursor"] != epochs or checkpoint["step_in_epoch"] != 0:
        raise ValueError("Checkpoint recipe or cursor disagrees with the completed run")
    if (
        epochs < 1
        or outcome.get("epochs_completed") != epochs
        or outcome.get("step_in_epoch") != 0
    ):
        raise ValueError("Incomplete epoch cursor")
    if recipe["total_steps"] != recipe["steps_per_epoch"] * epochs:
        raise ValueError("Invalid epoch schedule")
    if outcome["consumed_samples"] != recipe["train_rows"] * epochs:
        raise ValueError("Training source coverage is incomplete")
    if not outcome["step"] == checkpoint["step"] == recipe["total_steps"]:
        raise ValueError("Final optimizer step mismatch")
    if checkpoint["consumed_samples"] != recipe["train_rows"] * epochs:
        raise ValueError("Checkpoint source coverage is incomplete")
    if (
        not validation["full"]
        or validation["samples"] != recipe["val_rows"]
        or validation["step"] != outcome["step"]
    ):
        raise ValueError("Final full validation is required")
    loss = validation["metrics"]["loss"]
    if not math.isfinite(loss["value"]) or not loss["denominator"] > 0:
        raise ValueError("Final validation loss must be finite and observed")


def wandb_final(model_key, run, recipe):
    import wandb

    spec = get_spec(model_key)
    info = read(run / "wandb-events/state.json")
    assert recipe["wandb_mode"] == "online" and info["wandb_project"] == spec["wandb_project"]
    assert info["wandb_run_id"] == recipe["wandb_run_id"] and info["status"] == "finished"
    assert info["wandb_last_uploaded_step"] == recipe["total_steps"]
    for _ in range(12):
        public = wandb.Api(timeout=30).run(
            f"{info['entity']}/{spec['wandb_project']}/{info['wandb_run_id']}"
        )
        if public.state == "finished" and int(public.lastHistoryStep) == recipe["total_steps"]:
            break
        time.sleep(10)
    else:
        raise ValueError("W&B incomplete")
    seen = 0
    for row in public.scan_history(keys=["_step", "train/lr", "train/loss"], page_size=1000):
        seen += 1
        assert row["_step"] == seen and math.isfinite(row["train/loss"])
        assert math.isfinite(row["train/lr"])
    assert seen == recipe["total_steps"]
    assert row["train/lr"] == (0.0 if recipe["stage"] == 2 else recipe["learning_rate"])
    return info


def publish(model_key, run, target_gate, gpu):
    spec = get_spec(model_key)
    source = provenance()
    recipe = read(run / "recipe.json")
    assert recipe["training_script_sha256"] == sha(HERE / "train_anneal.py")
    assert recipe["config_sha256"] == sha(HERE / spec["config_file"])
    outcome = read(run / "outcome.json")
    assert read(run / "exit.json")["rc"] == 0 and not outcome["stopped_by_signal"]
    stage = recipe["stage"]
    assert stage in (1, 2) and recipe["model_key"] == model_key and recipe["source"] == source
    final = spec["stage1_export"] if stage == 1 else spec["stage2_export"]
    seed = ROOT / "seed-checkpoints" / f"{model_key}-epoch1"
    report = ROOT / "evidence" / f"{model_key}-stage{stage}-export.json"
    if report.exists() or final.exists() or final.is_symlink():
        raise FileExistsError(final)
    step = outcome["step"]
    folder = run / f"step-{step:07d}"
    meta = check_files(folder)
    val = read(run / f"validation-step-{step}.json")
    validate_completion(outcome, recipe, meta, val)
    wandb_info = wandb_final(model_key, run, recipe)
    tmp = final.with_name(f".{final.name}-candidate-{os.getpid()}")
    published = export(model_key, folder / "canonical", tmp)
    assert meta["canonical_sha256"] == hashes(folder / "canonical")
    gate = read(target_gate / "gate-target.json")
    assert gate["passed"] and gate["source"] == source and gate["model_key"] == model_key
    reload_model(
        model_key,
        tmp,
        ROOT / "evidence" / f"reload-{model_key}-s{stage}-{os.getpid()}",
        read(target_gate / "preflight/inputs.json"),
        gpu,
        expected_uuid=gate["uuid"],
    )
    assert hashes(tmp) == published
    if stage == 1:
        backup(folder, seed)
    assert not final.exists() and not final.is_symlink()
    tmp.rename(final)
    assert published == hashes(final)
    save(
        report,
        dict(
            model_key=model_key,
            run=str(run),
            stage=stage,
            source=source,
            canonical=meta["canonical_sha256"],
            weights=meta["weight_tensor_sha256"],
            seed=hashes(seed) if stage == 1 else None,
            published=published,
            path=str(final),
            wandb=wandb_info,
        ),
    )
    print("Published", final, wandb_info["wandb_url"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=["raven", "huginn"], required=True)
    p.add_argument("run", type=Path)
    p.add_argument("target_gate", type=Path)
    p.add_argument("gpu", type=int)
    a = p.parse_args()
    publish(a.model_key, a.run, a.target_gate, a.gpu)
