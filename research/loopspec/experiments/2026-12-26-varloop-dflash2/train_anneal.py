"""Ouro-aligned Stage 1 & Stage 2 trainer for variable-depth VarLoop DFlash2."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

from common import (
    DATA,
    DEPTHS,
    EFFORT,
    ROOT,
    SEED,
    SPEC_SHA,
    TokenCache,
    cluster_digest,
    collate,
    get_spec,
    hashes,
    make_draft,
    make_objective,
    provenance,
    read,
    require_environment,
    save,
    sha,
    taps,
)


def local_slice(order, micro, rank, world, batch):
    start = (micro * world + rank) * batch
    return order[start : start + batch]


def windows(size, world, batch, accumulation):
    micros = math.ceil(size / (world * batch))
    return [
        list(range(i, min(i + accumulation, micros)))
        for i in range(0, micros, accumulation)
    ]


def cpu_contract():
    for n in (1, 100, 1000, 100000, 881041, 881458):
        for world, batch, acc in ((8, 2, 4), (8, 1, 8), (16, 1, 4)):
            order = list(range(n))
            random.Random(42).shuffle(order)
            sched = windows(n, world, batch, acc)
            seen = [
                i
                for w in sched
                for m in w
                for r in range(world)
                for i in local_slice(order, m, r, world, batch)
            ]
            assert seen == order and sorted(seen) == list(range(n))
    assert len(windows(100000, 8, 1, 8)) * 3 == 4689
    assert len(windows(100000, 8, 2, 4)) == 1563
    assert len(windows(100000, 16, 1, 4)) == 1563
    assert len(windows(881041, 8, 2, 4)) == 13767
    assert len(windows(881458, 8, 1, 8)) == 13773
    print("VarLoop schedule contracts passed (GBS=64).")


def state_hash(state):
    import torch

    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def shape_profile(torch, model_key, output, resume, rank):
    from torch._dynamo import pgo

    torch.compiler.config.job_id = (
        f"{model_key}-"
        + hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:24]
    )
    path = Path(pgo.code_state_path(pgo.get_cache_key()))
    assert not path.exists()
    if resume:
        source = resume / "profiles" / f"rank{rank}.pkl"
        assert sha(source) == read(resume / "complete.json")["profiles"][source.name]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        assert pgo.get_code_state(), "Missing dynamic shape profile"
    return path


def prune_old_checkpoints(output, keep_last, protected_steps):
    if keep_last <= 0:
        return
    ckpts = sorted(
        p
        for p in Path(output).glob("step-*")
        if p.is_dir() and (p / "complete.json").exists()
    )
    for p in ckpts[:-keep_last]:
        try:
            step = int(p.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        if step in protected_steps:
            continue
        shutil.rmtree(p, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu-contract", action="store_true")
    p.add_argument("--model-key", choices=["varloop"], default="varloop")
    p.add_argument("--stage", type=int, choices=[1, 2], default=1)
    p.add_argument("--data", type=Path)
    p.add_argument("--legacy-val", type=Path, default=None)
    p.add_argument("--output", type=Path)
    p.add_argument("--init-checkpoint", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--formal-gates", type=Path)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-name", default=None)
    p.add_argument("--wandb-mode", choices=["online", "disabled"], default="disabled")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=8)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--scheduler", choices=["cosine", "constant"], default=None)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.0)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--val-interval", type=int, default=250)
    p.add_argument("--quick-val", type=int, default=128)
    p.add_argument("--keep-last", type=int, default=2)
    p.add_argument("--cluster", type=Path)
    a = p.parse_args()

    if a.cpu_contract:
        cpu_contract()
        return

    stage = a.stage
    if a.epochs is None:
        a.epochs = 1 if stage == 1 else 3
    if a.lr is None:
        a.lr = 5e-4 if stage == 1 else 3e-4
    if a.scheduler is None:
        a.scheduler = "constant" if stage == 1 else "cosine"

    require_environment()
    from service import released

    released()
    assert a.output and a.output.resolve().is_relative_to(ROOT / "checkpoints")
    assert a.cluster.resolve().is_relative_to(ROOT / "clusters")
    cluster = read(a.cluster / "ready.json")
    assert (
        cluster["passed"]
        and (
            cluster["stage"] == stage
            or (
                a.stop_after
                and stage == 2
                and a.init_checkpoint
                and cluster["stage"] == 1
            )
        )
        and cluster["transport_check"]
        and cluster["source"] == provenance()
    )
    if a.resume:
        assert a.resume.resolve().is_relative_to(ROOT / "checkpoints")
    if not a.stop_after:
        assert a.data == DATA[stage]
        if stage == 2:
            assert a.legacy_val == DATA[1] and (a.resume or a.init_checkpoint == SEED)
    assert a.data and a.epochs > 0 and a.batch_size > 0 and a.accumulation > 0
    source = provenance()
    spec_info = get_spec(a.model_key)
    assert a.chunk_size > 0 and (a.stop_after is None or a.stop_after > 0)
    if stage == 1:
        assert not a.init_checkpoint and not a.legacy_val
    elif bool(a.init_checkpoint) == bool(a.resume):
        raise ValueError("Specify exactly one of --init-checkpoint or --resume")
    if a.init_checkpoint:
        assert a.init_checkpoint.resolve().is_relative_to(
            (ROOT / "seed-checkpoints").resolve()
        )
    if not a.stop_after:
        assert (a.epochs, a.lr, a.scheduler) == (
            (1, 5e-4, "constant") if stage == 1 else (3, 3e-4, "cosine")
        )
        assert a.warmup_ratio == 0.05 and a.min_lr_ratio == 0.0
        assert a.wandb_mode == "online"
        assert a.wandb_project in (None, spec_info["wandb_project"])
        gates = read(a.formal_gates)
        assert (
            gates["model_key"] == a.model_key
            and gates["stage"] == stage
            and gates["source"] == source
            and gates["passed"] is True
        )
        assert gates["manifest"] == sha(a.data / "manifest.json")
        assert gates["exact_resume"] and gates["warm"] and gates["reload"]
        assert set(gates["peak_mib"]) == {"first", "resume", "continuous", "warm"}
        assert all(0 < peak < 72 * 1024 for peak in gates["peak_mib"].values())
        assert gates["cluster"] == cluster_digest(cluster)
        if stage == 2:
            assert gates["legacy"] == sha(a.legacy_val / "manifest.json")
            if a.init_checkpoint:
                assert gates["seed"] == sha(a.init_checkpoint / "complete.json")
    else:
        assert a.wandb_mode == "disabled"

    import numpy as np
    import torch
    import torch.distributed as dist
    from specforge.checkpoint.draft_dir import save_draft
    from specforge.modeling.draft.layers.kernels import configure_kernels
    from specforge.runtime.contracts import TrainBatch
    from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
    from specforge.training.contracts import (
        OptimizerSpec,
        PrecisionSpec,
        SchedulerSpec,
        StepContext,
    )
    from specforge.training.program import program_spec
    from specforge.training.runner import DataParallelRunner

    from capture import Capture

    local = int(os.environ["LOCAL_RANK"])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    rank, world = dist.get_rank(), dist.get_world_size()
    profile = shape_profile(torch, a.model_key, a.output, a.resume, rank)
    hosts = [None] * world
    dist.all_gather_object(hosts, socket.gethostname().split(".")[0])
    capture_gpu = visible[local]

    assert world * a.batch_size * a.accumulation == 64
    expected = ["a11"] * 8 if cluster["mode"] == "split" else ["a10"] * 8 + ["a11"] * 8
    assert (
        hosts == expected
        and a.batch_size == 1
        and rank % 8 == local
        and len(visible) == 8
    )
    assert cluster["draft"][rank] == capture_gpu
    save(
        a.output / f"worker-rank{rank}.json",
        {"pid": os.getpid(), "host": hosts[rank], "uuid": capture_gpu},
    )
    train, val = TokenCache(a.data, "train"), TokenCache(a.data, "val")
    legacy_val = (
        TokenCache(a.legacy_val, "val")
        if a.legacy_val and (a.legacy_val / "manifest.json").exists()
        else None
    )
    if not a.stop_after and stage == 2:
        assert legacy_val and len(train) == 100000 and len(val) == 1024

    schedule = windows(len(train), world, a.batch_size, a.accumulation)
    steps_per_epoch = len(schedule)
    total_steps = steps_per_epoch * a.epochs
    assert not a.stop_after or a.stop_after <= total_steps
    if not a.stop_after:
        assert (world, a.batch_size, a.chunk_size) == tuple(gates["layout"])

    random.seed(42 + rank)
    np.random.seed(42 + rank)

    def epoch_order(epoch):
        order = list(range(len(train)))
        random.Random(42 + epoch).shuffle(order)
        return order

    a.output.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    assert not (a.output / "recipe.json").exists()
    dist.barrier()

    record = {
        "source": source,
        "stage": stage,
        "chunk_size": a.chunk_size,
        "model_key": a.model_key,
        "model_name": spec_info["model_name"],
        "target": str(spec_info["target"]),
        "specforge_sha": SPEC_SHA,
        "sglang_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.environ["D2_REPO"], text=True
        ).strip(),
        "actual_specforge_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.environ["D2_SPEC"], text=True
        ).strip(),
        "training_script_sha256": sha(Path(__file__)),
        "config_sha256": sha(spec_info["config_file"]),
        "cluster_sha256": cluster_digest(cluster),
        "reasoning_effort": EFFORT,
        "data_manifest_sha256": sha(a.data / "manifest.json"),
        "rank_hosts": hosts,
        "world_size": world,
        "batch_size": a.batch_size,
        "accumulation": a.accumulation,
        "global_batch_size": world * a.batch_size * a.accumulation,
        "dataset_epochs": a.epochs,
        "train_rows": len(train),
        "val_rows": len(val),
        "legacy_val_rows": len(legacy_val) if legacy_val else 0,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "learning_rate": a.lr,
        "scheduler": a.scheduler,
        "warmup_ratio": a.warmup_ratio,
        "min_lr_ratio": a.min_lr_ratio,
        "anchors": 512,
        "weighting": "exponential",
        "gamma": 7.0,
        "selector_coefficient": 1.0,
        "init_checkpoint": str(a.init_checkpoint) if a.init_checkpoint else None,
        "smoke": bool(a.stop_after),
        "target_depths": list(DEPTHS) if stage == 2 else [3],
        "target_physical_layers": spec_info["physical_layers"],
        "target_layer_ids": {str(r): taps(r) for r in (DEPTHS if stage == 2 else (3,))},
        "max_length": spec_info["max_length"],
    }
    assert record["actual_specforge_sha"] == SPEC_SHA

    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))

    capture = backend = pool = tracker = None
    step = 0
    consumed = 0
    stopping = torch.tensor(0, device="cuda")
    try:
        torch.manual_seed(42)
        draft = make_draft(a.model_key, "cuda", backend="flex_attention")
        configure_kernels(draft, use_liger=True, use_fused_conv=None)
        objective = make_objective(draft, anchors=512, chunk=a.chunk_size, gamma=7.0)

        init_info = None
        if a.init_checkpoint:
            init_info = json.loads((a.init_checkpoint / "complete.json").read_text())
            assert init_info["recipe"]["stage"] == 1
            assert init_info["recipe"]["model_key"] == a.model_key
            if not a.stop_after:
                assert (
                    not init_info["recipe"]["smoke"]
                    and init_info["step"] == init_info["recipe"]["total_steps"]
                )
            assert (
                hashes(a.init_checkpoint / "canonical") == init_info["canonical_sha256"]
            )
            assert sha(a.init_checkpoint / "model.pt") == init_info["model_file_sha256"]
            seed_state = torch.load(
                a.init_checkpoint / "model.pt", map_location="cpu", weights_only=False
            )
            draft.load_state_dict(objective.draft_state(seed_state), strict=True)
            del seed_state

        spec = program_spec(objective)
        backend = FSDPTrainingBackend(
            ParallelConfig(world, "SHARD_GRAD_OP", fsdp_process_group=dist.group.WORLD),
            precision=PrecisionSpec.resolve(
                runtime="fsdp",
                model_dtype=torch.bfloat16,
                sharding_strategy="SHARD_GRAD_OP",
            ),
            optimizer_spec=OptimizerSpec(lr=a.lr),
            scheduler_spec=SchedulerSpec(
                kind=a.scheduler,
                total_steps=total_steps,
                warmup_ratio=a.warmup_ratio,
                min_lr_ratio=a.min_lr_ratio,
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

        previous = {}
        if a.init_checkpoint:
            restored = backend._module_state_dict()
            if rank == 0:
                digest = state_hash(restored)
                assert digest == init_info["weight_tensor_sha256"]
                save(
                    a.output / "init-check.json",
                    {
                        "passed": True,
                        "seed_step": init_info["step"],
                        "weight_tensor_sha256": digest,
                        "source": str(a.init_checkpoint),
                    },
                )
            del restored
        elif a.resume:
            info = json.loads((a.resume / "complete.json").read_text())
            previous = info["recipe"]
            for key in (
                "stage",
                "batch_size",
                "accumulation",
                "specforge_sha",
                "learning_rate",
                "chunk_size",
                "training_script_sha256",
                "warmup_ratio",
                "min_lr_ratio",
                "smoke",
                "model_key",
                "world_size",
                "source",
                "cluster_sha256",
                "global_batch_size",
                "total_steps",
                "config_sha256",
                "data_manifest_sha256",
                "scheduler",
            ):
                assert info["recipe"][key] == record[key], key
            assert sha(a.resume / "model.pt") == info["model_file_sha256"]
            assert sha(a.resume / f"rank{rank}.pt") == info["ranks_sha256"][rank]
            assert hashes(a.resume / "canonical") == info["canonical_sha256"]
            record["init_checkpoint"] = previous["init_checkpoint"]
            model_state = torch.load(
                a.resume / "model.pt", map_location="cpu", weights_only=False
            )
            local_state = torch.load(
                a.resume / f"rank{rank}.pt", map_location="cpu", weights_only=False
            )
            backend.load_state_dict(dict(model=model_state, **local_state))
            del model_state, local_state
            step, consumed = info["step"], info["consumed_samples"]
            assert (info["epoch_cursor"], info["step_in_epoch"]) == divmod(
                step, steps_per_epoch
            )
            assert (
                consumed
                == (step // steps_per_epoch) * len(train)
                + (step % steps_per_epoch) * 64
            )
            assert step < total_steps and (a.stop_after is None or a.stop_after > step)
            assert not info["recipe"]["smoke"] or a.stop_after
            restored = backend._module_state_dict()
            if rank == 0:
                digest = state_hash(restored)
                assert digest == info["weight_tensor_sha256"]
                save(
                    a.output / "resume-check.json",
                    {
                        "passed": True,
                        "step": step,
                        "consumed_samples": consumed,
                        "weight_tensor_sha256": digest,
                        "source": str(a.resume),
                    },
                )
            del restored

        if rank == 0:
            from wandb_tracking import Tracker, train_metrics, val_metrics

            history = list(previous.get("history_runs", []))
            if a.resume:
                history.append(str(a.resume.parent))
            record["history_runs"] = list(dict.fromkeys(history))
            project = a.wandb_project or spec_info["wandb_project"]
            wname = (
                a.wandb_name
                or f"{a.model_key}-dflash2-stage{stage}-{a.scheduler}-e{a.epochs}"
            )
            tracker = Tracker(
                a.output,
                record,
                project,
                wname,
                a.wandb_mode,
                previous,
                tags=[
                    "smoke" if a.stop_after else f"stage{stage}",
                    a.scheduler,
                    a.model_key,
                ],
            )
            record.update(tracker.refresh())
            save(a.output / "recipe.json", record)
            tracker.replay(record["history_runs"], step, len(train))

        capture = Capture(a.cluster, rank)
        assert all(capture.provenance[k] == v for k, v in source.items())
        save(a.output / f"capture-provenance-rank{rank}.json", capture.provenance)
        pool = ThreadPoolExecutor(max_workers=1)

        def make_batch(dataset, indices):
            rows = [dataset[i] for i in indices]
            if not rows:
                row = dataset[0]
                row["loss_mask"].zero_()
                row["sample_id"] = -1
                rows = [row]
            batch = collate(rows)
            batch["hidden_states"] = capture(
                batch.pop("depths"), batch["input_ids"], batch["attention_mask"]
            )
            ids = [str(i) for i in batch.pop("sample_ids")]
            if a.stop_after and dataset is train:
                digest = hashlib.sha256()
                for tensor in batch.values():
                    digest.update(tensor.contiguous().view(torch.uint8).numpy())
                with (a.output / f"batches-{rank}.jsonl").open("a") as f:
                    print(json.dumps([ids, digest.hexdigest()]), file=f)
            return TrainBatch(ids, "dflash", batch)

        def checkpoint():
            state = backend.state_dict()
            destination = a.output / f"step-{step:07d}"
            if rank == 0:
                destination.mkdir(exist_ok=False)
                (destination / "profiles").mkdir()
            dist.barrier()
            destination.mkdir(parents=True, exist_ok=True)
            final_profile = destination / "profiles" / f"rank{rank}.pkl"
            pending_profile = final_profile.with_suffix(".pkl.partial")
            shutil.copyfile(profile, pending_profile)
            pending_profile.replace(final_profile)
            dist.barrier()
            tmp = destination / f"rank{rank}.pt.partial"
            torch.save({"optimizer": state["optimizer"], "rng": state["rng"]}, tmp)
            tmp.rename(destination / f"rank{rank}.pt")
            rank_shas = [None] * world
            dist.all_gather_object(rank_shas, sha(destination / f"rank{rank}.pt"))
            if rank == 0:
                model_state = state["model"]
                digest = state_hash(model_state)
                torch.save(model_state, destination / "model.pt")
                with torch.random.fork_rng(devices=[]):
                    replica = make_draft(a.model_key, "cpu")
                    replica.load_state_dict(
                        objective.draft_state(model_state), strict=True
                    )
                    save_draft(replica, destination / "canonical")
                    del replica
                if tracker:
                    record.update(tracker.refresh())
                    save(a.output / "recipe.json", record)
                info = {
                    "step": step,
                    "consumed_samples": consumed,
                    "recipe": record,
                    "epoch_cursor": step // steps_per_epoch,
                    "step_in_epoch": step % steps_per_epoch,
                    "canonical_sha256": hashes(destination / "canonical"),
                    "profiles": {
                        f"rank{i}.pkl": sha(destination / "profiles" / f"rank{i}.pkl")
                        for i in range(world)
                    },
                    "ranks_sha256": rank_shas,
                    "model_file_sha256": sha(destination / "model.pt"),
                    "weight_tensor_sha256": digest,
                }
            dist.barrier()
            if rank == 0:
                save(destination / "complete.json", info)
                if not a.stop_after:
                    prune_old_checkpoints(
                        a.output,
                        a.keep_last,
                        protected_steps={steps_per_epoch, total_steps},
                    )
            dist.barrier()
            del state
            return destination

        def validate(dataset, limit, *, filename, prefix):
            totals = {}
            with runner.evaluation():
                count = min(limit, len(dataset))
                for micro in range(math.ceil(count / (world * a.batch_size))):
                    indices = local_slice(
                        list(range(count)), micro, rank, world, a.batch_size
                    )
                    b = make_batch(dataset, indices)
                    result = runner.evaluate(
                        b, StepContext(global_step=step, total_steps=total_steps)
                    )
                    metrics = dict(
                        result.ratios, loss=(result.numerator, result.denominator)
                    )
                    for key, pair in metrics.items():
                        pair = torch.stack([v.detach().float() for v in pair])
                        totals[key] = totals.get(key, torch.zeros_like(pair)) + pair
            report = {}
            for key, value in sorted(totals.items()):
                dist.all_reduce(value)
                assert torch.isfinite(value).all(), key
                report[key] = {
                    "numerator": value[0].cpu().tolist(),
                    "denominator": value[1].cpu().tolist(),
                    "value": (value[0] / value[1].clamp_min(1)).cpu().tolist(),
                }
            assert report["loss"]["denominator"] > 0
            if rank == 0:
                validation = {
                    "step": step,
                    "full": count == len(dataset),
                    "samples": count,
                    "metrics": report,
                }
                save(a.output / filename, validation)
                if tracker:
                    tracker.event(step, val_metrics(validation, prefix=prefix))

        if step == 0 and not a.stop_after:
            rng = backend._rng_state()
            try:
                validate(val, len(val), filename="validation-step-0.json", prefix="val")
                if legacy_val is not None:
                    validate(
                        legacy_val,
                        len(legacy_val),
                        filename="validation-legacy-step-0.json",
                        prefix="val_legacy",
                    )
            finally:
                backend._set_rng_state(rng)

        timer = time.perf_counter()
        start_consumed = consumed
        smoke_end = False
        while step < total_steps:
            epoch = step // steps_per_epoch
            order = epoch_order(epoch)
            micros = [
                m for window in schedule[step % steps_per_epoch :] for m in window
            ]
            iterator = iter(micros)

            def submit_next(iterator=iterator, order=order):
                m = next(iterator, None)
                return (
                    None
                    if m is None
                    else pool.submit(
                        make_batch,
                        train,
                        local_slice(order, m, rank, world, a.batch_size),
                    )
                )

            future = submit_next()
            while step < (epoch + 1) * steps_per_epoch:
                window = schedule[step % steps_per_epoch]
                began = time.perf_counter()
                for j, _micro in enumerate(window):
                    batch = future.result()
                    future = submit_next()
                    pending = runner.forward_backward(
                        batch,
                        StepContext(
                            global_step=step,
                            total_steps=total_steps,
                            accumulation_steps=len(window),
                            collect_detailed_metrics=True,
                        ),
                        is_boundary=(j == len(window) - 1),
                    )
                metrics = runner.apply_step(pending)
                values = metrics.materialize()
                assert math.isfinite(values["loss"]) and math.isfinite(
                    values["grad_norm"]
                ), values
                step += 1
                consumed = epoch * len(train) + min(
                    (window[-1] + 1) * world * a.batch_size, len(train)
                )
                if rank == 0:
                    elapsed = time.perf_counter() - timer
                    rate = (consumed - start_consumed) / elapsed
                    row = {
                        "step": step,
                        "total_steps": total_steps,
                        "epoch_cursor": step // steps_per_epoch,
                        "step_in_epoch": step % steps_per_epoch,
                        "consumed_samples": consumed,
                        "step_seconds": time.perf_counter() - began,
                        "elapsed_seconds": elapsed,
                        "samples_per_second": rate,
                        "eta_seconds": (a.epochs * len(train) - consumed) / rate,
                        "learning_rate": metrics.learning_rate,
                        "metrics": values,
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                        "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                    }
                    with (a.output / "training.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                    if tracker:
                        tracker.event(step, train_metrics(row, len(train)))

                stopping = torch.tensor(int(stop[0]), device="cuda")
                dist.all_reduce(stopping, op=dist.ReduceOp.MAX)
                epoch_end = step % steps_per_epoch == 0
                smoke_end = bool(a.stop_after and step >= a.stop_after)
                need_val = (
                    epoch_end
                    or smoke_end
                    or bool(stopping)
                    or (step % a.val_interval == 0)
                    or (step % a.save_interval == 0)
                )
                need_ckpt = (
                    epoch_end
                    or smoke_end
                    or bool(stopping)
                    or (step % a.save_interval == 0)
                )
                if need_val or need_ckpt:
                    if future is not None:
                        future.result()
                    rng = backend._rng_state()
                    try:
                        validate(
                            val,
                            len(val) if epoch_end else a.quick_val,
                            filename=f"validation-step-{step}.json",
                            prefix="val",
                        )
                        if step == total_steps and legacy_val is not None:
                            validate(
                                legacy_val,
                                len(legacy_val),
                                filename=f"validation-legacy-step-{step}.json",
                                prefix="val_legacy",
                            )
                    finally:
                        backend._set_rng_state(rng)
                    if need_ckpt:
                        checkpoint()
                if epoch_end or smoke_end or bool(stopping):
                    break
            if smoke_end or bool(stopping):
                break

        save(
            a.output / f"memory-{rank}.json",
            {
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
                "gpu": capture_gpu,
            },
        )
        if rank == 0:
            save(
                a.output / "outcome.json",
                {
                    "step": step,
                    "consumed_samples": consumed,
                    "full_epoch": (step == total_steps),
                    "epochs_completed": step // steps_per_epoch,
                    "epoch_cursor": step // steps_per_epoch,
                    "step_in_epoch": step % steps_per_epoch,
                    "stopped_by_signal": bool(stopping),
                    "smoke": bool(a.stop_after),
                },
            )
    finally:
        if tracker is not None:
            tracker.close()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if capture is not None:
            capture.close()
        if backend is not None:
            backend.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
