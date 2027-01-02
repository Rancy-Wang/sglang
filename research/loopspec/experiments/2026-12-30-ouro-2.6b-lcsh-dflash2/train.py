"""Identical windows for eight-rank pilots and sixteen-rank continuation."""

import json
import math
import os
import random
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from admit import HOME, HOST, check_cpu, permitted
from audit import LEGACY, MANIFEST, ROOT, SEED, THINK, read, save, sha, state_hash
from contract import OLD, legacy, load_draft
from features import Capture

CASES = {"C0": None, "C1": "off", "C3": "replay"}
TRIALS = {f"{c}-{lr}": (c, float(lr)) for c in CASES for lr in ("1e-4", "3e-4")}
SIZES = {"3A": (893469, 1, 13961), "3B": (100000, 3, 4689), "pilot": (16384, 1, 256)}
BASE = ROOT / "checkpoints"


def best_c3(report):
    """Recheck the same-LR controls when consuming a saved selection."""
    assert set(report) == set(TRIALS)
    eligible = {}
    for name, (case, _) in TRIALS.items():
        if case != "C3":
            continue
        row = report[name]
        base = report["C0" + name[2:]]
        lower = row["vs_C0"]["ci95"][0]
        score = row["net_tail_adt"]
        assert all(math.isfinite(v) for v in (lower, score, row["h1"], base["h1"]))
        if lower > 0 and row["h1"] >= base["h1"] - 0.02:
            eligible[name] = score
    return max(eligible, key=eligible.get, default=None)


def configure(name):
    source = check_cpu()
    gate = read(HOME / "gate2.json")
    assert gate["passed"] and gate["source"] == source and gate["proxy"] == "C3"
    if name in TRIALS:
        stage = "pilot"
        case, lr = TRIALS[name]
    else:
        assert name in ("3A", "3B")
        stage = name
        selected = read(HOME / "selection.json")
        assert selected["passed"] and selected["source"] == source
        winner = best_c3(selected["paired"])
        assert winner is not None and selected["winner"] == winner
        case, lr = TRIALS[winner]
        assert case == "C3"
        if stage == "3B":
            lr = 3e-4
            prior = read(ROOT / "evidence/3A-export.json")
            assert prior["source"] == source and prior["passed"]
    n, epochs, steps = SIZES[stage]
    data = THINK if stage == "3B" else LEGACY
    assert sha(data / "manifest.json") == MANIFEST[data]
    return {
        "name": name,
        "stage": stage,
        "source": source,
        "case": case,
        "learning_rate": lr,
        "data": str(data),
        "data_sha256": MANIFEST[data],
        "rows": n,
        "epochs": epochs,
        "total_steps": steps,
        "scheduler": "cosine" if stage == "3B" else "constant",
        "warmup": 0.05,
        "gbs": 64,
        "anchors": 512,
        "gamma": 7.0,
        "selector": 1.0,
        "weights_only": str(ROOT / "seed-checkpoints/3A" if stage == "3B" else SEED),
        "prior": [0.22, 0.02, 0.25, 0.51],
        "w8": 0.6,
        "gate": sha(HOME / "gate2.json"),
    }


def order_for(stage, epoch):
    size, epochs, _ = SIZES[stage]
    assert 0 <= epoch < epochs
    rows = list(range(100000 if stage == "3B" else 893469))
    random.Random(42 + epoch).shuffle(rows)
    return rows[:size]


def window(order, step, rank, world):
    assert (
        world in (8, 16)
        and 0 <= rank < world
        and 0 <= step < math.ceil(len(order) / 64)
    )
    start = step * 64
    return [
        order[j + rank] if j + rank < len(order) else None
        for j in range(start, min(start + 64, len(order)), world)
    ]


def batch_for(dataset, index, epoch, case, capture, *, head=None, width=None):
    from specforge.algorithms.objectives.lcsh import plan
    from specforge.runtime.contracts import TrainBatch

    row = dataset[index if index is not None else 0]
    if index is None:
        row["loss_mask"].zero_()
        row["sample_id"] = -1
    batch = legacy().collate([row])
    ids = list(map(str, batch.pop("sample_ids")))
    b = plan(batch, ids, epoch, head=head, width=width)
    batch.update(b)
    mode = CASES[case]
    result = capture.capture(batch, [mode] if mode == "replay" else [])
    batch["hidden_states"] = result["hidden_states"]
    if not mode:
        del batch["lcsh_h"], batch["lcsh_w"]
    elif mode == "off":
        batch["lcsh_off"] = torch.ones_like(batch["anchors"], dtype=torch.bool)
    else:
        batch["lcsh_valid"] = result["lcsh_valid"]
        batch["lcsh_shallow"] = result[mode]
    return TrainBatch(ids, "dflash", batch)


def checkpoint(backend, objective, folder, recipe, step, consumed, final):
    from specforge.checkpoint.draft_dir import save_draft

    rank = dist.get_rank()
    dst = folder / f"step-{step:07d}"
    if rank == 0:
        dst.mkdir()
    dist.barrier()
    state = backend.state_dict()
    tmp = dst / f"rank{rank}.tmp"
    with tmp.open("xb") as f:
        torch.save({k: state[k] for k in ("optimizer", "rng")}, f)
    tmp.rename(dst / f"rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        weights = state["model"]
        with (dst / "model.pt").open("xb") as f:
            torch.save(weights, f)
        if final:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                clone = legacy().make_draft("ouro-2.6b")
                clone.load_state_dict(objective.draft_state(weights), strict=True)
                save_draft(clone, dst / "canonical")
        assert all(
            (dst / f"rank{i}.pt").stat().st_size for i in range(dist.get_world_size())
        )
        save(
            dst / "complete.json",
            {
                "recipe": recipe,
                "step": step,
                "consumed_samples": consumed,
                "model_file_sha256": sha(dst / "model.pt"),
                "weight_tensor_sha256": state_hash(weights),
                "canonical": {
                    p.name: sha(p) for p in (dst / "canonical").glob("*") if p.is_file()
                },
            },
        )
        older = sorted(folder.glob("step-*/complete.json"))
        for old in older[:-2]:
            # Only regular files from our own non-final periodic checkpoints.
            meta = read(old)
            assert meta["recipe"] == recipe and not meta["canonical"]
            for p in [
                old,
                old.parent / "model.pt",
                *(old.parent / f"rank{i}.pt" for i in range(dist.get_world_size())),
            ]:
                assert p.is_file() and not p.is_symlink()
                p.unlink()
            old.parent.rmdir()
    dist.barrier()


def execute(name):
    from specforge.modeling.draft.layers.kernels import configure_kernels
    from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
    from specforge.training.contracts import (
        OptimizerSpec,
        PrecisionSpec,
        SchedulerSpec,
        StepContext,
    )
    from specforge.training.program import program_spec
    from specforge.training.runner import DataParallelRunner

    recipe = configure(name)
    stage = recipe["stage"]
    pilot = stage == "pilot"
    assert permitted(pilot)
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=40))
    rank, world = dist.get_rank(), dist.get_world_size()
    hosts = [None] * world
    dist.all_gather_object(hosts, (HOST, local, recipe))
    assert all(x[-1] == recipe for x in hosts)
    assert world == (8 if pilot else 16)
    assert {(h, g) for h, g, _ in hosts} == {
        (h, g) for h in (["a11"] if pilot else ["a10", "a11"]) for g in range(8)
    }
    folder = BASE / name
    if rank == 0:
        save(folder / "recipe.json", recipe)
    dist.barrier()
    dataset = legacy().TokenCache(recipe["data"])
    seed = ROOT / "seed-checkpoints/3A" if stage == "3B" else SEED
    total = recipe["total_steps"]
    capture = Capture(local, folder / f"capture-{rank}.log")
    tracker = None
    try:
        torch.manual_seed(42)
        draft, objective = load_draft(seed, "flex_attention", "cuda")
        configure_kernels(draft, use_liger=True, use_fused_conv=None)
        spec = program_spec(objective)
        backend = FSDPTrainingBackend(
            ParallelConfig(world, "SHARD_GRAD_OP", fsdp_process_group=dist.group.WORLD),
            precision=PrecisionSpec.resolve(
                runtime="fsdp",
                model_dtype=torch.bfloat16,
                sharding_strategy="SHARD_GRAD_OP",
            ),
            optimizer_spec=OptimizerSpec(lr=recipe["learning_rate"]),
            scheduler_spec=SchedulerSpec(
                kind=recipe["scheduler"],
                total_steps=total,
                warmup_ratio=0.05,
                min_lr_ratio=0.0,
            ),
            max_grad_norm=1.0,
        )
        wrapped = backend.prepare_model(
            objective,
            frozen_modules=objective.frozen_modules,
            blocks=spec.partition.blocks,
        )
        runner = DataParallelRunner(wrapped, backend, spec)
        torch.manual_seed(42 + rank)
        loaded = backend._module_state_dict()
        if rank == 0:
            assert (
                state_hash(loaded)
                == read(seed / "complete.json")["weight_tensor_sha256"]
            )
            if not pilot:
                sys.path.insert(0, str(OLD))
                from wandb_tracking import Tracker

                tracker = Tracker(
                    folder,
                    recipe,
                    "ouro-2.6b-thinking-lcsh-dflash2",
                    "ouro-lcsh-" + name,
                    "online",
                    tags=["LCSH", stage],
                )
                assert tracker.refresh()["wandb_url"]
        del loaded
        dist.barrier()
        selected = [
            r
            for g in read(ROOT / "evidence/holdout.json")["groups"]["pilot"]
            for r in g["rows"]
        ]
        development = legacy().TokenCache(LEGACY, "val")
        step = consumed = 0

        def validate():
            sums = {}
            with runner.evaluation():
                for start in range(0, len(selected), world):
                    i = start + rank
                    b = batch_for(
                        development,
                        selected[i] if i < len(selected) else None,
                        0,
                        recipe["case"],
                        capture,
                        head=1,
                        width=8,
                    )
                    r = runner.evaluate(
                        b, StepContext(global_step=step, total_steps=total)
                    )
                    for key, pair in dict(
                        r.ratios, loss=(r.numerator, r.denominator)
                    ).items():
                        x = torch.stack([z.detach().float() for z in pair])
                        sums[key] = sums.get(key, torch.zeros_like(x)) + x
            report = {}
            for key, x in sorted(sums.items()):
                dist.all_reduce(x)
                assert torch.isfinite(x).all()
                report[key] = float(x[0] / x[1].clamp_min(1))
            if rank == 0:
                save(
                    folder / f"h1-step-{step}.json",
                    {"step": step, "rows": len(selected), "metrics": report},
                )
            return {"dev_h1/" + k: v for k, v in report.items()}

        if not pilot:
            initial = validate()
            if tracker:
                tracker.event(0, initial)
        for epoch in range(recipe["epochs"]):
            order = order_for(stage, epoch)
            for block in range(math.ceil(len(order) / 64)):
                chunk = window(order, block, rank, world)
                start = time.monotonic()
                for j, index in enumerate(chunk):
                    batch = batch_for(dataset, index, epoch, recipe["case"], capture)
                    pending = runner.forward_backward(
                        batch,
                        StepContext(
                            global_step=step,
                            total_steps=total,
                            accumulation_steps=len(chunk),
                            collect_detailed_metrics=True,
                        ),
                        is_boundary=j + 1 == len(chunk),
                    )
                metrics = runner.apply_step(pending)
                values = metrics.materialize()
                assert all(math.isfinite(values[k]) for k in ("loss", "grad_norm"))
                step += 1
                consumed += min(64, len(order) - block * 64)
                lr = float(metrics.learning_rate)
                assert math.isfinite(lr)
                if rank == 0:
                    event = {
                        "step": step,
                        "epoch": epoch,
                        "consumed_samples": consumed,
                        "lr": lr,
                        "metrics": values,
                        "seconds": time.monotonic() - start,
                        "peak": torch.cuda.max_memory_allocated(),
                    }
                    with (folder / "training.jsonl").open("a") as f:
                        f.write(json.dumps(event, allow_nan=False) + "\n")
                    print(json.dumps(event), flush=True)
                if (
                    (not pilot and step % 1000 == 0)
                    or step == total
                    or (block + 1) * 64 >= len(order)
                ):
                    dev = validate()
                else:
                    dev = {}
                if tracker:
                    tracker.event(
                        step,
                        {
                            **{"train/" + k: v for k, v in values.items()},
                            "train/lr": lr,
                            "train/consumed_samples": consumed,
                            **dev,
                        },
                    )
                if step == total or (not pilot and step % 500 == 0):
                    checkpoint(
                        backend,
                        objective,
                        folder,
                        recipe,
                        step,
                        consumed,
                        step == total,
                    )
        assert step == total and consumed == recipe["rows"] * recipe["epochs"]
        assert lr == (0 if stage == "3B" else recipe["learning_rate"])
        if tracker:
            tracker.close()
            tracker = None
            info = read(folder / "wandb-events/state.json")
            assert (
                info["status"] == "finished"
                and info["wandb_last_uploaded_step"] == total
            )
        dist.barrier()
        if rank == 0:
            save(
                folder / "outcome.json",
                {
                    "source": recipe["source"],
                    "step": step,
                    "consumed_samples": consumed,
                    "lr": lr,
                    "hosts": [h for h, _, _ in hosts],
                },
            )
    finally:
        if tracker:
            tracker.close()
        capture.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    execute(sys.argv[1])
