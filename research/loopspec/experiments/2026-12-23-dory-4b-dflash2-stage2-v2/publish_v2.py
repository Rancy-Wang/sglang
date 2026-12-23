"""Validate the full training lineage and W&B history before a dated publication."""

import argparse
import json
import math
from pathlib import Path
import shutil
import time

from anneal_v2 import NAME
from common import CONFIG, ROOT, PROJECT, hashes, read, save, sha, tokenizer
from export_dory import validate_completion, wandb_final
from gate_train import check_files, reload_model
from preflight import target_view, export, inputs
from recipe import TASK, SEED, DATA, STAGE2_V2, protected, sources

FINAL = 2346
VAL_KEYS = ("loss", "ce_loss", "acc", "accepted_draft_tokens")
FILES = {
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
}


def expected_samples(step):
    epochs, rem = divmod(step, 782)
    return epochs * 100000 + rem * 128


def validate_recipe(recipe):
    expected = dict(
        stage=2,
        train_rows=100000,
        val_rows=1024,
        v1_val_rows=1024,
        legacy_val_rows=1218,
        total_steps=FINAL,
        dataset_epochs=3,
        steps_per_epoch=782,
        anchors=1024,
        gamma=4.0,
        world_size=8,
        batch_size=2,
        accumulation=8,
        global_batch_size=128,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        min_lr_ratio=0.0,
        scheduler="cosine",
        init_checkpoint=str(SEED),
        smoke=False,
        wandb_mode="online",
        wandb_project=PROJECT,
        target_total_ut_steps=4,
        target_layer_ids=[7, 47, 67, 87, 94],
    )
    for k, v in expected.items():
        assert recipe[k] == v, k
    assert recipe["chunk_size"] in (256, 128)


def complete(run, src):
    recipe = read(run / "recipe.json")
    validate_recipe(recipe)
    assert read(run / "exit.json")["rc"] == 0
    outcome = read(run / "outcome.json")
    assert not outcome["stopped_by_signal"] and outcome["consumed_samples"] == 300000
    for k, v in src.items():
        if k != "driver_sha":
            assert recipe["source"][k] == v, k
    assert (
        sha(CONFIG) == recipe["config_sha256"]
        and sha(DATA / "manifest.json") == recipe["data_manifest_sha256"]
    )
    assert sha(TASK / "anneal_v2.py") == recipe["training_script_sha256"]
    assert read(run / "wandb-events/config.json")["name"] == NAME
    roots = [*map(Path, recipe["history_runs"]), run]
    assert all(
        root.resolve().parent == (ROOT / "checkpoints").resolve() for root in roots
    )
    assert read(roots[0] / "init-check.json")["passed"]
    checkpoints = {}
    train = {}
    validation = {}
    for root in roots:
        for line in (root / "training.jsonl").read_text().splitlines():
            row = json.loads(line)
            i = row["step"]
            assert row["consumed_samples"] == expected_samples(i)
            assert all(math.isfinite(row["metrics"][k]) for k in ("loss", "grad_norm"))
            train[i] = row["learning_rate"]
        for p in sorted(root.glob("step-*/complete.json")):
            meta = check_files(p.parent)
            i = meta["step"]
            assert meta["consumed_samples"] == expected_samples(i)
            checkpoints[i] = dict(
                path=str(p.parent),
                complete=sha(p),
                model=meta["model_file_sha256"],
                weights=meta["weight_tensor_sha256"],
                canonical=meta["canonical_sha256"],
            )
        for key, tag, n in [
            ("val", "", 1024),
            ("val_v1", "v1-", 1024),
            ("val_legacy", "legacy-", 1218),
        ]:
            for p in root.glob("validation-" + tag + "step-*.json"):
                v = read(p)
                i = v["step"]
                if i in (0, 782, 1564, FINAL):
                    assert v["full"] and v["samples"] == n
                row = {k: v["metrics"][k]["value"] for k in VAL_KEYS}
                assert all(math.isfinite(f) for f in row.values())
                validation.setdefault(key, {})[i] = dict(
                    row, samples=v["samples"], full=int(v["full"])
                )
    assert sorted(train) == list(range(1, FINAL + 1)) and train[FINAL] == 0.0
    assert {500, 782, 1000, 1500, 1564, 2000, FINAL} <= checkpoints.keys()
    assert (
        set(range(250, FINAL, 250)) | {0, 782, 1564, FINAL} <= validation["val"].keys()
    )
    for key in ("val_v1", "val_legacy"):
        assert set(validation[key]) == {0, FINAL}
    final = run / f"step-{FINAL:07d}"
    validate_completion(
        outcome, recipe, check_files(final), read(run / f"validation-step-{FINAL}.json")
    )
    return recipe, final, checkpoints, validation


def online(run, recipe, validation):
    import wandb

    info = wandb_final(run, recipe)
    public = wandb.Api(timeout=30).run(
        f"{info['entity']}/{PROJECT}/{info['wandb_run_id']}"
    )
    assert public.name == NAME and public.state == "finished"
    for key, expected in validation.items():
        keys = list(VAL_KEYS) + ["samples", "full"]
        points = list(
            public.scan_history(
                keys=["_step", *[key + "/" + k for k in keys]], page_size=500
            )
        )
        assert {p["_step"] for p in points} == set(expected), key
        for point in points:
            for k in keys:
                assert math.isclose(
                    point[key + "/" + k],
                    expected[point["_step"]][k],
                    rel_tol=1e-5,
                    abs_tol=1e-7,
                ), (key, k, point["_step"])
    return info


def publish(run, tag, gpu):
    from devices import inventory

    src = sources()
    before = protected()
    target_view()
    recipe, final, checkpoints, val = complete(run, src)
    assert read(Path(checkpoints[FINAL]["path"]) / "complete.json")["recipe"] == recipe
    assert (
        read(ROOT / "evidence" / run.name / "gates.json")["warm_start"][
            "weight_tensor_sha256"
        ]
        == before["weights"]
    )
    report = ROOT / "evidence/v2-export.json"
    assert not report.exists()
    work = ROOT / "evidence" / tag
    work.mkdir(exist_ok=False)
    w = online(run, recipe, val)
    print("Training and W&B verified", w, flush=True)
    save(work / "verified.json", dict(checkpoints=checkpoints, validation=val, wandb=w))
    candidate = work / "candidate"
    table = export(final / "canonical", candidate)
    assert (
        set(table) == FILES
        and hashes(final / "canonical") == checkpoints[FINAL]["canonical"]
    )
    ids = inputs(tokenizer())
    assert [len(ids[k]) for k in ("short", "1025", "2049")] == [31, 1025, 2049]
    uuid = inventory(gpu)["uuid"]
    reload_model(candidate, work / "candidate-reload", ids, gpu, uuid)
    assert hashes(candidate) == table and before == protected()
    # copytree creates the destination exclusively even on NFS; never merge.
    shutil.copytree(candidate, STAGE2_V2)
    assert hashes(STAGE2_V2) == table
    time.sleep(5)
    reload_model(STAGE2_V2, work / "published-reload", ids, gpu, uuid)
    assert before == protected(published=True) and hashes(STAGE2_V2) == table
    save(
        report,
        dict(
            source=src,
            path=str(STAGE2_V2),
            published=table,
            uuid=uuid,
            protected=before,
            wandb=w,
            run=str(run),
            reload=str(work),
            checkpoints=checkpoints,
            validation=val,
        ),
    )
    print("Published", STAGE2_V2, table, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--run", default=NAME)
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    assert a.tag.isidentifier() and a.run.startswith(NAME) and Path(a.run).name == a.run
    publish(ROOT / "checkpoints" / a.run, a.tag, a.gpu)
