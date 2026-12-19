"""Publish only a complete, reloaded formal model. Always use a fresh sibling."""

import argparse
import math
import os
from pathlib import Path
import time

from common import (
    CONFIG,
    ROOT,
    PROJECT,
    STAGE1,
    STAGE2,
    hashes,
    read,
    save,
    sha,
    provenance,
)
from preflight import export, target_view
from gate_train import check_files, backup, reload_model

SEED = ROOT / "seed-checkpoints" / "epoch1"
STAGE1_REPORT = ROOT / "evidence" / "stage1-export.json"


def validate_completion(outcome, recipe, checkpoint, validation):
    if outcome.get("smoke") or not outcome.get("full_epoch"):
        raise ValueError("Only a completed formal multi-epoch run can be exported")
    epochs = recipe["dataset_epochs"]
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
    if checkpoint["recipe"] != recipe:
        raise ValueError("Checkpoint recipe mismatch")
    if checkpoint.get("epoch_cursor") != epochs or checkpoint.get("step_in_epoch") != 0:
        raise ValueError("Checkpoint epoch cursor mismatch")
    loss = validation["metrics"]["loss"]
    if not math.isfinite(loss["value"]) or not loss["denominator"] > 0:
        raise ValueError("Final validation loss must be finite and observed")


def protected():
    record = read(STAGE1_REPORT)
    assert hashes(STAGE1) == record["published"]
    assert hashes(SEED) == record["seed"] == read(SEED.with_suffix(".sha256.json"))
    assert check_files(SEED)["weight_tensor_sha256"] == record["weights"]
    return record


def wandb_final(run, recipe):
    import wandb

    info = read(run / "wandb-events/state.json")
    assert recipe["wandb_mode"] == "online" and info["wandb_project"] == PROJECT
    assert (
        info["wandb_run_id"] == recipe["wandb_run_id"] and info["status"] == "finished"
    )
    assert info["wandb_last_uploaded_step"] == recipe["total_steps"]
    for i in range(12):
        public = wandb.Api(timeout=30).run(
            f"{info['entity']}/{PROJECT}/{info['wandb_run_id']}"
        )
        if (
            public.state == "finished"
            and int(public.lastHistoryStep) == recipe["total_steps"]
        ):
            break
        time.sleep(10)
    else:
        raise ValueError("W&B incomplete")
    points = list(
        public.scan_history(keys=["_step", "train/lr", "train/loss"], page_size=1000)
    )
    assert [r["_step"] for r in points] == list(range(1, recipe["total_steps"] + 1))
    if recipe["stage"] == 2:
        assert points[-1]["train/lr"] == 0
    return info


def publish(run, target, gpu):
    source = provenance()
    target_view()
    recipe = read(run / "recipe.json")
    outcome = read(run / "outcome.json")
    assert read(run / "exit.json")["rc"] == 0 and not outcome["stopped_by_signal"]
    stage = recipe["stage"]
    assert stage in (1, 2) and recipe["source"] == source
    final = STAGE1 if stage == 1 else STAGE2
    report = ROOT / "evidence" / f"stage{stage}-export.json"
    if report.exists() or final.exists() or final.is_symlink():
        raise FileExistsError(final)
    if stage == 2:
        protected()
        assert (
            recipe["train_rows"],
            recipe["val_rows"],
            recipe["total_steps"],
            outcome["consumed_samples"],
        ) == (100000, 1024, 4689, 300000)
        assert Path(recipe["init_checkpoint"]) == SEED
        assert read(run / "validation-legacy-step-4689.json")["full"]
    else:
        assert recipe["dataset_epochs"] == 1 and not SEED.exists()
    assert sha(CONFIG) == recipe["config_sha256"]
    assert (
        sha(Path(__file__).with_name("train_anneal.py"))
        == recipe["training_script_sha256"]
    )
    step = outcome["step"]
    folder = run / f"step-{step:07d}"
    meta = check_files(folder)
    val = read(run / f"validation-step-{step}.json")
    validate_completion(outcome, recipe, meta, val)
    wandb = wandb_final(run, recipe)
    tmp = final.with_name(f".{final.name}-candidate-{os.getpid()}")
    published = export(folder / "canonical", tmp)
    assert meta["canonical_sha256"] == hashes(folder / "canonical")
    root = ROOT / "evidence" / f"reload-{stage}-{os.getpid()}"
    uuid = read(target / "target.json")["uuid"]
    reload_model(tmp, root, read(target / "inputs.json"), gpu, uuid)
    assert hashes(tmp) == published
    if stage == 1:
        backup(folder, SEED)
    else:
        protected()
    assert not final.exists() and not final.is_symlink()
    tmp.rename(final)
    assert published == hashes(final)
    save(
        report,
        dict(
            run=str(run),
            stage=stage,
            source=source,
            canonical=meta["canonical_sha256"],
            weights=meta["weight_tensor_sha256"],
            seed=hashes(SEED),
            published=published,
            path=str(final),
            reload=str(root),
            wandb=wandb,
        ),
    )
    protected()
    print("Published", final, wandb["wandb_url"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("gpu", type=int)
    a = p.parse_args()
    publish(a.run, a.target, a.gpu)
