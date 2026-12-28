"""Explicit, stop-on-error phase transitions for the two VarLoop stages."""

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import (
    DATA,
    END,
    EOM,
    EXPORT,
    HERE,
    MASK,
    MAX_LEN,
    MODEL_ROLE,
    ROOT,
    RUNTIME_REPO,
    SEED,
    TARGET,
    TEXT,
    TOOL_REPO,
    VOCAB,
    cluster_digest,
    get_spec,
    hashes,
    pipeline_scope,
    provenance,
    read,
    revision,
    save,
    serialize_prompt,
    sha,
    taps,
    tokenizer,
)
from rollout import verify_data
from service import HOST, IB, IPS, admit, check_devices, free_port, released

# isort: split
from cache import Writer

PARTS = {"first": 2, "resume": 8, "continuous": 8, "warm": 1}


def checkpoint(run):
    return run / f"step-{read(run / 'outcome.json')['step']:07d}"


def smoke_data(path, stage):
    tok = tokenizer()
    head = serialize_prompt(
        tok,
        [{"role": "user", "content": "List some fruits and count how many there are."}],
    )
    pattern = tok.encode(" apple orange pear banana mango", add_special_tokens=False)
    writer = Writer(
        path,
        vocab_size=VOCAB,
        max_length=MAX_LEN,
        mask_token_id=MASK,
        tokenizer_sha=sha(TARGET / "tokenizer.json"),
    )
    indices = list(range(512))
    random.Random(42).shuffle(indices)
    for split, n in (("train", 512), ("val", 16)):
        for i in range(n):
            length = MAX_LEN if split == "train" and i in indices[:16] else 640
            body = length - len(head) - 4
            ids = (
                head
                + [MODEL_ROLE, TEXT]
                + (pattern * (body // len(pattern) + 1))[:body]
                + [EOM, END]
            )
            r = 3 if stage == 1 else 3 + (i % 3)
            writer.add(
                split, i * 10 + r, ids, [0] * len(head) + [1] * (length - len(head))
            )
    assert writer.publish(stage=stage, smoke=True)["train"]["longest"] == MAX_LEN


def export(directory, output):
    from safetensors import safe_open

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    provenance()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "specforge.cli",
            "export",
            "--converter",
            "sglang",
            "--checkpoint",
            str(directory),
            "--target-model",
            str(TARGET),
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    meta = read(output / "config.json")
    d = meta["dflash_config"]
    assert meta["architectures"] == ["DFlash2DraftModel"]
    assert (
        meta["num_hidden_layers"],
        meta["hidden_size"],
        meta["num_attention_heads"],
        meta["num_key_value_heads"],
        meta["head_dim"],
        meta["sliding_window"],
    ) == (5, 2304, 32, 8, 128, 2048)
    assert meta["is_causal"] is False
    assert d["target_layer_ids"] == taps(3) and d["capture_final_norm"]
    assert (
        d["mask_token_id"],
        d["block_size"],
        d["selector_rank"],
        d["selector_top_k"],
    ) == (MASK, 8, 256, 16)
    assert (
        d["valid_vocab_size"],
        d["selector_softcap_mode"],
        d["final_logit_softcapping"],
    ) == (VOCAB, "after_correction", 30.0)
    assert not (output / "mask_embedding.pt").exists()
    files = list(output.glob("*.safetensors"))
    assert files
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            names = f.keys()
            assert names and not any(
                k.endswith(("embed_tokens.weight", "lm_head.weight")) for k in names
            )
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        src = TARGET / name
        if src.is_file():
            if not (output / name).exists():
                shutil.copyfile(src, output / name)
            assert sha(src) == sha(output / name)
    return hashes(output)


def check_files(folder):
    meta = read(folder / "complete.json")
    assert meta["model_file_sha256"] == sha(folder / "model.pt")
    assert meta["canonical_sha256"] == hashes(folder / "canonical")
    assert meta["profiles"] == hashes(folder / "profiles")
    assert len(meta["profiles"]) == meta["recipe"]["world_size"]
    assert len(meta["ranks_sha256"]) == meta["recipe"]["world_size"]
    for rank, digest in enumerate(meta["ranks_sha256"]):
        assert sha(folder / f"rank{rank}.pt") == digest
    return meta


def compare(a, b):
    import numpy as np
    import torch

    def same(x, y):
        assert type(x) is type(y)
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for k in x:
                same(x[k], y[k])
        elif isinstance(x, (list, tuple)):
            assert len(x) == len(y)
            for v, w in zip(x, y, strict=True):
                same(v, w)
        elif isinstance(x, np.ndarray):
            assert np.array_equal(x, y)
        elif isinstance(x, torch.Tensor):
            assert torch.equal(x, y), (x.shape, x.dtype)
        else:
            assert x == y

    ma, mb = map(check_files, (a, b))
    for rank in range(ma["recipe"]["world_size"]):

        def batches(root, rank=rank):
            return (root / f"batches-{rank}.jsonl").read_text().splitlines()

        assert (
            batches(a.parent) == batches(b.parent)[2 * ma["recipe"]["accumulation"] :]
        )
    for field in (
        "step",
        "consumed_samples",
        "epoch_cursor",
        "step_in_epoch",
        "weight_tensor_sha256",
    ):
        same(ma[field], mb[field])
    for rank in range(ma["recipe"]["world_size"]):
        x, y = [
            torch.load(base / f"rank{rank}.pt", map_location="cpu", weights_only=False)
            for base in (a, b)
        ]
        assert set(x) == {"optimizer", "rng"}
        same(x, y)
        del x, y

    def trace(run):
        return [
            (r["step"], r["consumed_samples"], r["learning_rate"], r["metrics"])
            for r in map(json.loads, (run / "training.jsonl").read_text().splitlines())
        ]

    same(trace(a.parent), trace(b.parent)[2:])
    same(
        read(a.parent / "validation-step-8.json"),
        read(b.parent / "validation-step-8.json"),
    )
    return ma["weight_tensor_sha256"]


def backup(src, dst):
    check_files(src)
    assert not dst.exists() and not dst.is_symlink()
    shutil.copytree(src, dst)
    expected = hashes(src)
    assert hashes(dst) == expected
    save(dst.with_suffix(".sha256.json"), expected)


def validate_completion(outcome, recipe, checkpoint, validation):
    if outcome.get("smoke") or not outcome.get("full_epoch"):
        raise ValueError("Only a completed formal run can be exported")
    epochs = recipe["dataset_epochs"]
    if (
        checkpoint["recipe"] != recipe
        or checkpoint["epoch_cursor"] != epochs
        or checkpoint["step_in_epoch"] != 0
    ):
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
    from wandb_tracking import val_metrics

    spec = get_spec(model_key)
    info = read(run / "wandb-events/state.json")
    assert (
        recipe["wandb_mode"] == "online"
        and info["wandb_project"] == spec["wandb_project"]
    )
    assert (
        info["wandb_run_id"] == recipe["wandb_run_id"] and info["status"] == "finished"
    )
    assert info["wandb_last_uploaded_step"] == recipe["total_steps"]
    for _ in range(12):
        public = wandb.Api(timeout=30).run(
            f"{info['entity']}/{spec['wandb_project']}/{info['wandb_run_id']}"
        )
        if (
            public.state == "finished"
            and int(public.lastHistoryStep) == recipe["total_steps"]
        ):
            break
        time.sleep(10)
    else:
        raise ValueError("W&B incomplete")

    # Resumes start after the checkpoint. Only the original run owns step zero.
    history = recipe.get("history_runs", [])
    origin = Path(history[0]) if history else run
    (initial,) = public.scan_history(min_step=0, max_step=1, use_cache=False)
    assert initial["_step"] == 0
    assert initial.get("train/loss") is None and initial.get("train/lr") is None
    validations = [("validation-step-0.json", "val", recipe["val_rows"])]
    if recipe.get("legacy_val_rows"):
        validations.append(
            ("validation-legacy-step-0.json", "val_legacy", recipe["legacy_val_rows"])
        )
    for filename, prefix, samples in validations:
        report = read(origin / filename)
        assert report["step"] == 0 and report["full"] and report["samples"] == samples
        assert {"loss", "ce_loss", "acc", "accepted_draft_tokens"} <= report[
            "metrics"
        ].keys()
        for key, value in val_metrics(report, prefix).items():
            assert math.isfinite(value) and initial[key] == value, key

    seen = 0
    for row in public.scan_history(
        keys=["_step", "train/lr", "train/loss"],
        min_step=1,
        page_size=1000,
        use_cache=False,
    ):
        seen += 1
        assert row["_step"] == seen and math.isfinite(row["train/loss"])
        assert math.isfinite(row["train/lr"])
    assert seen == recipe["total_steps"]
    assert row["train/lr"] == (0.0 if recipe["stage"] == 2 else recipe["learning_rate"])
    return info


def wait_file(path, timeout=1200):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(1)
    return read(path)


def job_args(part, base, stage, cluster, world, chunk, resume=None):
    formal = part == "formal"
    data = DATA[stage] if formal else base / "smoke-data"
    args = [
        str(HERE / "train_anneal.py"),
        "--stage",
        str(2 if part == "warm" else stage),
        "--cluster",
        str(cluster),
        "--data",
        str(data),
        "--batch-size",
        "1",
        "--accumulation",
        str(64 // world),
        "--chunk-size",
        str(chunk),
        "--keep-last",
        "2",
    ]
    if formal:
        args += [
            "--wandb-mode",
            "online",
            "--wandb-project",
            "varloop-dflash2",
            "--formal-gates",
            str(base / "formal-gates.json"),
        ]
        if stage == 2:
            args += ["--legacy-val", str(DATA[1])]
    else:
        args += [
            "--stop-after",
            str(PARTS[part]),
            "--quick-val",
            "16",
            "--save-interval",
            "2",
            "--val-interval",
            "2",
        ]
    if part == "resume":
        args += ["--resume", str(base / "first/step-0000002")]
    elif resume:
        assert formal
        args += ["--resume", str(resume)]
    elif stage == 2:
        args += ["--init-checkpoint", str(SEED)]
    elif part == "warm":
        args += [
            "--init-checkpoint",
            str(ROOT / "seed-checkpoints" / ("smoke-" + base.name)),
        ]
    return args


def transport():
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    released()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    world = dist.get_world_size()
    value = torch.full((1 << 22,), float(dist.get_rank() + 1), device="cuda")
    dist.all_reduce(value)
    assert world in (8, 16) and torch.all(value == world * (world + 1) // 2)
    from capture import Capture
    from common import BOS

    cluster = Path(os.environ["VARLOOP_CAPTURE"])
    cap = Capture(cluster, dist.get_rank())
    for r in (3,) if read(cluster / "ready.json")["stage"] == 1 else (3, 4, 5):
        ids = torch.tensor([[BOS, *range(1, 31)]])
        features = cap([r], ids, torch.ones_like(ids))
        assert tuple(features.shape) == (1, 31, 9216) and torch.isfinite(features).all()
    cap.close()
    dist.barrier()
    dist.destroy_process_group()


def expected_nodes(cluster):
    return ["a11"] if cluster["mode"] == "split" else list(IPS)


def launch(base, folder, part, out, resume):
    from contextlib import nullcontext

    released()
    config = read(folder / "ready.json")
    stage = config["stage"]
    src = provenance()
    assert src == config["source"] and config["transport_check"]
    hosts = expected_nodes(config)
    idx = hosts.index(HOST)
    nodes = len(hosts)
    world = 8 * nodes
    key = cluster_digest(config)
    params = read(base / "experiment.json")
    assert key == params["cluster"]
    chunk = params["chunk"]
    if part == "formal":
        evidence = read(base / "formal-gates.json")
        assert evidence["passed"] and evidence["cluster"] == key
        assert evidence["source"] == src
        assert evidence["smoke_export"] == hashes(base / "smoke-export")
        assert evidence["target"] == sha(base / "native/report.json")
        verify_data(stage)
        if stage == 2:
            verify_data(1)
        if resume:
            assert resume.resolve().is_relative_to(base)
            check_files(resume)
    if stage == 2:
        assert hashes(SEED) == read(SEED.with_suffix(".sha256.json"))
        assert (
            hashes(EXPORT[1])
            == read(ROOT / "evidence/varloop-stage1-export.json")["files"]
        )
    if part != "transport":
        for h in hosts:
            assert read(base / f"transport/exit-{h}.json")["rc"] == 0
    layout = config["nodes"][list(IPS).index(HOST)]
    ids = layout["uuids"]
    owners = layout["owners"]
    assert ids == config["draft"][idx * 8 : idx * 8 + 8]
    master = IPS["a10"] if nodes == 2 else "127.0.0.1"
    if idx == 0:
        out.mkdir(exist_ok=False)
        save(
            out / "rendezvous.json",
            {"master": master, "port": free_port(master), "cluster": key},
        )
    spec = wait_file(out / "rendezvous.json")
    assert spec["master"] == master and spec["cluster"] == key
    marker = folder / "running" / f"{HOST}-{part}.json"
    ctx = (
        nullcontext(ids)
        if owners
        else admit(out / f"admit-{HOST}", list(range(8)), spec["port"])
    )
    with ctx as devices:
        assert devices == ids
        if shutil.disk_usage(ROOT).free < 200 * (1 << 30):
            raise BlockingIOError("Less than 200 GiB free on experiment volume")
        check_devices(ids, owners)
        entry = (
            [str(HERE / "pipeline.py"), "transport-worker"]
            if part == "transport"
            else job_args(part, base, stage, folder, world, chunk, resume)
            + ["--output", str(out)]
        )
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            f"--nnodes={nodes}",
            f"--node-rank={idx}",
            "--nproc-per-node=8",
            f"--master-addr={master}",
            f"--master-port={spec['port']}",
            *entry,
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=",".join(ids),
            VARLOOP_CAPTURE=str(folder),
            **IB,
        )
        if part == "transport":
            env.update(
                NCCL_DEBUG="INFO",
                NCCL_DEBUG_SUBSYS="INIT,NET",
                NCCL_DEBUG_FILE=str(out / f"nccl-{HOST}-%p.log"),
            )
        save(out / f"command-{HOST}.json", {"args": cmd, "cluster": key, "ids": ids})
        for h in hosts:
            peer = wait_file(out / f"command-{h}.json")
            assert peer["cluster"] == key and peer["args"][7:] == cmd[7:]
        peak = {u: 0 for u in ids}
        with (
            (out / f"torchrun-{HOST}.log").open("x") as log,
            (out / f"gpu-{HOST}.jsonl").open("x") as trace,
        ):
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(marker, {"pid": proc.pid})
            try:
                while proc.poll() is None:
                    stats = check_devices(ids, [proc.pid, *owners], require_all=False)
                    print(json.dumps(stats), file=trace, flush=True)
                    for u, (used, _) in stats.items():
                        peak[u] = max(peak[u], used)
                    if max(peak.values()) >= 72 * 1024:
                        raise MemoryError(peak)
                    time.sleep(1)
                assert proc.returncode == 0
                if part == "transport" and nodes == 2:
                    assert any(
                        "Using network IB" in p.read_text(errors="replace")
                        for p in out.glob(f"nccl-{HOST}-*.log")
                    )
                save(
                    out / f"exit-{HOST}.json",
                    {"rc": 0, "peak": peak, "source": src, "cluster": key},
                )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=180)
                marker.unlink(missing_ok=True)
                if not (out / f"exit-{HOST}.json").exists():
                    save(
                        out / f"exit-{HOST}.json",
                        {"rc": proc.returncode or 1, "peak": peak},
                    )
    for h in hosts:
        assert wait_file(out / f"exit-{h}.json")["rc"] == 0


def check_run(out, cluster, step=None):
    peaks = []
    for host in expected_nodes(cluster):
        report = read(out / f"exit-{host}.json")
        assert report["rc"] == 0 and report["cluster"] == cluster_digest(cluster)
        assert report["source"] == cluster["source"]
        assert len(report["peak"]) == 8 and min(report["peak"].values()) > 0
        peaks.extend(report["peak"].values())
    assert max(peaks) < 72 * 1024
    outcome = read(out / "outcome.json")
    assert not outcome["stopped_by_signal"] and outcome["smoke"] == (step is not None)
    meta = check_files(checkpoint(out))
    recipe = read(out / "recipe.json")
    assert meta["recipe"] == recipe and recipe["source"] == provenance()
    assert recipe["cluster_sha256"] == cluster_digest(cluster)
    if step:
        assert meta["step"] == step and meta["consumed_samples"] == step * 64
    return max(peaks)


def finish_smoke(base, folder, gpus):
    from evaluate import reload_model

    cluster = read(folder / "ready.json")
    stage = cluster["stage"]
    source = provenance()
    assert source == cluster["source"]
    native = read(base / "native/report.json")
    assert (
        native["passed"]
        and native["source"] == source
        and native["storage"] == cluster["storage"]
    )
    peaks = {k: check_run(base / k, cluster, n) for k, n in PARTS.items()}
    assert read(base / "resume/resume-check.json")["passed"]
    digest = compare(checkpoint(base / "resume"), checkpoint(base / "continuous"))
    init = read(base / "warm/init-check.json")
    warm = SEED if stage == 2 else ROOT / "seed-checkpoints" / ("smoke-" + base.name)
    assert init["passed"] and hashes(warm) == read(warm.with_suffix(".sha256.json"))
    assert init["weight_tensor_sha256"] == (
        check_files(SEED)["weight_tensor_sha256"] if stage == 2 else digest
    )
    if stage == 2:
        assert (
            read(base / "first/init-check.json")["weight_tensor_sha256"]
            == init["weight_tensor_sha256"]
        )
    if cluster["mode"] == "split":
        mem = folder / "a10-memory.jsonl"
        capture_peak = max(
            pair[0]
            for line in mem.read_text().splitlines()
            for pair in json.loads(line).values()
        )
        assert 0 < capture_peak < 72 * 1024
        peaks = {k: max(v, capture_peak) for k, v in peaks.items()}
    sizes = verify_data(stage)
    if stage == 2:
        verify_data(1)
        assert (
            read(DATA[2] / "manifest.json")["metadata"]["storage"] == cluster["storage"]
        )
    draft = base / "smoke-export"
    files = export(checkpoint(base / "resume") / "canonical", draft)
    reload = reload_model(base / "smoke-reload", draft, stage, gpus, cluster["storage"])
    assert reload["passed"] and files == hashes(draft)
    save(
        base / "formal-gates.json",
        {
            "passed": True,
            "stage": stage,
            "source": source,
            "model_key": "varloop",
            "cluster": cluster_digest(cluster),
            "target": sha(base / "native/report.json"),
            "peak_mib": peaks,
            "exact_resume": True,
            "warm": True,
            "reload": reload["passed"],
            "sizes": sizes,
            "smoke_export": files,
            "weights": digest,
            "layout": [
                len(cluster["draft"]),
                1,
                read(base / "experiment.json")["chunk"],
            ],
            "legacy": sha(DATA[1] / "manifest.json"),
            "manifest": sha(DATA[stage] / "manifest.json"),
            "seed": sha(SEED / "complete.json") if stage == 2 else None,
        },
    )


def publish(base, folder, run, gpus):
    from evaluate import reload_model

    cluster = read(folder / "ready.json")
    stage = cluster["stage"]
    assert TOOL_REPO == RUNTIME_REPO or stage == 1
    publisher_sha = revision(TOOL_REPO)
    source = provenance()
    assert source == read(folder / "plan.json")["source"]
    gates = read(base / "formal-gates.json")
    assert gates["passed"] and gates["source"] == source == cluster["source"]
    check_run(run, cluster)
    recipe = read(run / "recipe.json")
    assert recipe["stage"] == stage and not recipe["smoke"]
    assert (
        recipe["data_manifest_sha256"]
        == gates["manifest"]
        == sha(DATA[stage] / "manifest.json")
    )
    assert recipe["cluster_sha256"] == gates["cluster"] == cluster_digest(cluster)
    end = recipe["total_steps"]
    assert end == math.ceil(recipe["train_rows"] / 64) * (1 if stage == 1 else 3)
    if stage == 2:
        assert end == 4689 and hashes(SEED) == read(SEED.with_suffix(".sha256.json"))
        assert (
            hashes(EXPORT[1])
            == read(ROOT / "evidence/varloop-stage1-export.json")["files"]
        )
        final = read(run / f"validation-legacy-step-{end}.json")
        assert (
            final["full"]
            and final["samples"] == recipe["legacy_val_rows"]
            and math.isfinite(final["metrics"]["loss"]["value"])
        )
    check = checkpoint(run)
    meta = check_files(check)
    validate_completion(
        read(run / "outcome.json"),
        recipe,
        meta,
        read(run / f"validation-step-{end}.json"),
    )
    info = wandb_final("varloop", run, recipe)
    dest = EXPORT[stage]
    if (
        dest.exists()
        or dest.is_symlink()
        or (stage == 1 and (SEED.exists() or SEED.is_symlink()))
    ):
        raise FileExistsError(dest)
    tmp = dest.with_name(f".{dest.name}.{base.name}.staging")
    files = export(check / "canonical", tmp)
    reload = reload_model(base / "formal-reload", tmp, stage, gpus, cluster["storage"])
    assert reload["passed"] and files == hashes(tmp) and meta == check_files(check)
    assert reload["source"] == source == provenance()
    assert revision(TOOL_REPO) == publisher_sha
    if stage == 1:
        backup(check, SEED)
        for p in SEED.rglob("*"):
            if p.is_file():
                p.chmod(0o400)
    assert not dest.exists() and not dest.is_symlink()
    tmp.rename(dest)
    assert hashes(dest) == files
    save(
        ROOT / f"evidence/varloop-stage{stage}-export.json",
        {
            "source": source,
            "publisher_sglang_sha": publisher_sha,
            "files": files,
            "wandb": info,
            "reload": reload,
            "recipe": recipe,
            "checkpoint_sha256": sha(check / "complete.json"),
            "path": str(dest),
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["prepare", "smoke", "gate", "formal", "publish", "transport-worker"],
    )
    p.add_argument("--base", type=Path)
    p.add_argument("--cluster", type=Path)
    p.add_argument("--run", default="formal")
    p.add_argument("--resume", type=Path)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    a = p.parse_args()
    with pipeline_scope(a.action):
        dispatch(a)


def dispatch(a):
    if a.action == "transport-worker":
        return transport()
    base, folder = a.base.resolve(), a.cluster.resolve()
    assert (
        base.parent == ROOT / "checkpoints"
        and folder.parent == ROOT / "clusters"
        and a.chunk > 0
    )
    assert Path(a.run).name == a.run and a.run.startswith("formal")
    plan = read(folder / "plan.json")
    assert provenance() == plan["source"]
    if a.action == "prepare":
        base.mkdir(exist_ok=False)
        smoke_data(base / "smoke-data", plan["stage"])
        save(base / "settings.json", {"chunk": a.chunk, "plan": plan})
        return
    released()
    cfg = read(folder / "ready.json")
    assert read(base / "settings.json")["plan"] == plan
    if a.action == "smoke":
        native = read(base / "native/report.json")
        assert (
            native["passed"]
            and native["storage"] == cfg["storage"]
            and native["source"] == cfg["source"]
        )
        lead = expected_nodes(cfg)[0]
        if HOST == lead:
            save(
                base / "experiment.json",
                {
                    "cluster": cluster_digest(cfg),
                    "chunk": read(base / "settings.json")["chunk"],
                },
            )
        wait_file(base / "experiment.json")
        for part in ("transport", *PARTS):
            if part == "warm" and plan["stage"] == 1:
                seed = ROOT / "seed-checkpoints" / ("smoke-" + base.name)
                if HOST == lead:
                    backup(checkpoint(base / "resume"), seed)
                wait_file(seed.with_suffix(".sha256.json"))
            launch(base, folder, part, base / part, None)
    elif a.action == "gate":
        finish_smoke(base, folder, a.gpus)
    elif a.action == "formal":
        launch(base, folder, "formal", base / a.run, a.resume)
    else:
        publish(base, folder, base / a.run, a.gpus)


if __name__ == "__main__":
    main()
