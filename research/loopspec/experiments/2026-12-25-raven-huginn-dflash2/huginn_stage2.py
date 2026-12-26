"""Two independent tmux controllers, shared gates, one publisher on A10 GPU 0."""

import argparse
from datetime import timedelta
import math
import os
import re
import shutil
import subprocess
import sys
import traceback

from cache import verify, verify_stage1
from common import HERE, ROOT, hashes, read, save, sha
from huginn_prompts import (
    HOST,
    COUNTS,
    DATA,
    GPU0,
    LEGACY,
    LEGACY_SHA,
    OUT,
    SPEC,
    ready,
)
from launch import COORD, HOSTS, IB, await_file, inventory, training
from raven_prompts import lines

GPUS = list(range(8))
TARGET = ROOT / "evidence/gate-target-huginn-s2"
S1 = ROOT / "evidence/huginn-stage1-export.json"
SEED = ROOT / "seed-checkpoints/huginn-epoch1"
PROBE = COORD / "probe"
SMOKE = ROOT / "checkpoints/smoke-huginn-s2"
RUN = ROOT / "checkpoints/huginn-stage2-e3"
GATES = ROOT / "evidence/formal-gates-huginn-s2.json"
OLD = "c46973a2473202fb8e1f04ab62c0970fae90cf4e"
PAIR = ["a10"] * 8 + ["a11"] * 8


def ib_worker():
    import torch
    import torch.distributed as dist

    assert all(os.environ[k] == v for k, v in IB.items())
    local, rank = map(int, (os.environ["LOCAL_RANK"], os.environ["RANK"]))
    assert (
        rank % 8 == local and HOST == PAIR[rank] and int(os.environ["WORLD_SIZE"]) == 16
    )
    torch.cuda.set_device(local)
    timeout = timedelta(seconds=150)
    dist.init_process_group("gloo", timeout=timeout)
    hosts = [None] * 16
    dist.all_gather_object(hosts, HOST)
    assert hosts == PAIR
    group = dist.new_group(backend="nccl", timeout=timeout)
    x = torch.full((1 << 22,), rank, device="cuda", dtype=torch.float32)
    dist.all_reduce(x, group=group)
    assert torch.all(x == 120).item()
    dist.barrier(group=group, device_ids=[local])
    save(
        PROBE / f"rank{rank}.json",
        dict(
            host=HOST,
            rank=rank,
            pid=os.getpid(),
            uuid=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[local],
            total=120,
        ),
    )
    dist.destroy_process_group(group)
    dist.destroy_process_group()


def ib_used(log):
    return bool(re.search(r"Using network IB\b", log)) and not re.search(
        r"Using network Socket\b", log
    )


def transport_failure(text):
    # A failed assertion, OOM, missing dependency or foreign process never
    # permits a topology change. Only an identified transport failure does.
    if re.search(
        r"AssertionError|out of memory|ImportError|ModuleNotFound|SyntaxError|Traceback.*BlockingIOError",
        text,
        re.I,
    ):
        return False
    return bool(
        re.search(
            r"ibv_[a-z_]+.*failed|NET/IB.*(?:failed|error)|ncclRemoteError|"
            r"Connection (?:timed out|refused|reset)|No route to host|"
            r"connectFullMesh failed|no socket interface found|"
            r"failed to find interface|TCP client failed to connect",
            text,
            re.I,
        )
    )


def aggregate(path, probe=False):
    statuses = [read(await_file(path / f"exit-node{i}.json")) for i in range(2)]
    uuids = [u for s in statuses for u in s["uuids"]]
    assert len(set(uuids)) == len(uuids) == 16 and uuids[0] == GPU0
    peaks = {k: v for s in statuses for k, v in s["peak_mib"].items()}
    assert set(peaks) == set(uuids)
    rc = next((s["rc"] for s in statuses if s["rc"]), 0)
    assert probe or rc == 0
    info = dict(
        rc=rc,
        peak_mib=peaks,
        uuids=uuids,
        transport_timeout=any(s.get("transport_timeout") for s in statuses),
    )
    save(path / "exit.json", info)
    return info


def network():
    training("huginn", PROBE, 2, GPUS, DATA, 1, 256, [], nodes=2, probe=True)
    save(COORD / f"probe-done-{HOST}.json", dict(ready=True))
    path = COORD / "network.json"
    if HOST == "a10":
        await_file(COORD / "probe-done-a11.json")
        status = aggregate(PROBE, probe=True)
        if status["rc"]:
            logs = "\n".join(f.read_text(errors="replace") for f in PROBE.glob("*.log"))
            if not transport_failure(logs) and not (
                status["transport_timeout"]
                and "Traceback" not in logs
                and "out of memory" not in logs.lower()
            ):
                raise RuntimeError(
                    "Unclassified torchrun failure. No automatic fallback."
                )
            reason = "IB transport failure"
        else:
            reason = ""
            for rank, host in enumerate(PAIR):
                r = read(await_file(PROBE / f"rank{rank}.json"))
                assert r["host"] == host and r["rank"] == rank and r["total"] == 120
                assert r["uuid"] == status["uuids"][rank]
                log = await_file(PROBE / f"nccl-node{rank // 8}-{r['pid']}.log")
                text = log.read_text(errors="replace")
                if not ib_used(text):
                    assert "Using network Socket" in text, log
                    reason = "NCCL explicitly selected Socket"
        save(
            path,
            dict(
                passed=not reason,
                reason=reason,
                env=IB,
                uuids=status["uuids"],
                evidence=hashes(PROBE),
            ),
        )
    result = read(await_file(path))
    print("Network", result["passed"], result["reason"], flush=True)
    return result


def protected():
    from gate_train import check_files

    subprocess.run(["sha256sum", "-c", ROOT / "evidence/protected.sha256"], check=True)
    s = read(S1)
    assert (
        s["source"]["sglang_sha"] == OLD
        and s["model_key"] == "huginn"
        and s["stage"] == 1
    )
    assert (
        s["path"] == str(SPEC["stage1_export"]) and hashes(s["path"]) == s["published"]
    )
    assert (
        s["wandb"]["status"] == "finished"
        and s["wandb"]["wandb_last_uploaded_step"] == 13773
    )
    assert hashes(SEED) == read(SEED.with_suffix(".sha256.json")) == s["seed"]
    m = check_files(SEED)
    assert (
        m["step"] == 13773
        and m["consumed_samples"] == 881458
        and not m["recipe"]["smoke"]
    )
    assert (
        m["recipe"]["source"] == s["source"]
        and m["recipe"]["data_manifest_sha256"] == LEGACY_SHA
    )
    assert m["weight_tensor_sha256"] == s["weights"]
    return s["weights"]


def inputs():
    from huginn_rollout import contract

    source = ready()
    verify_stage1(LEGACY, "huginn")
    sizes = verify(DATA)
    manifest = read(DATA / "manifest.json")
    m = manifest["metadata"]
    assert m["counts"] == COUNTS and m["stage"] == 2 and m["model_key"] == "huginn"
    assert m["stage1_overlap"] == m["eval_hits"] == m["shared_users"] == 0
    assert all(
        sizes[s]["rows"] == n and not sizes[s]["mask_conflicts"]
        for s, n in COUNTS.items()
    )
    assert all(
        manifest[k] == SPEC[k] for k in ("max_length", "mask_token_id", "vocab_size")
    )
    assert manifest["tokenizer"] == sha(SPEC["target"] / "tokenizer.json")
    assert m["legacy"] == LEGACY_SHA and read(OUT / "contract.json") == contract(source)
    assert m["contract"] == sha(OUT / "contract.json") and m["rollout"] == sha(
        OUT / "complete.json"
    )
    g = read(TARGET / "gate-target.json")
    assert (
        g["source"] == source
        and g["passed"]
        and g["uuid"] == GPU0
        and g["model_key"] == "huginn"
    )
    assert (
        g["diagnose"]["passed"]
        and g["reload"]["passed"]
        and len(g["reload"]["rows"]) == 6
    )
    assert all(v["spec_verify_ct"] > 0 for v in g["reload"]["rows"].values())
    return dict(
        model_key="huginn",
        stage=2,
        source=source,
        formal_sizes=sizes,
        manifest=sha(DATA / "manifest.json"),
        legacy=LEGACY_SHA,
        seed=sha(SEED / "complete.json"),
        seed_weights=protected(),
        target_gate=sha(TARGET / "gate-target.json"),
        stage1=sha(S1),
    )


def check_cards(uuids):
    if shutil.disk_usage(ROOT).free < 200 * (1 << 30):
        raise OSError("Insufficient checkpoint space")
    assert len(uuids) == 8 and [inventory(i)["uuid"] for i in GPUS] == uuids


def run(path, args, report, *, smoke=False):
    nodes = report["layout"][0] // 8
    first = 0 if HOST == "a10" or nodes == 1 else 8
    local = report["uuids"][first : first + 8]
    check_cards(local)
    training(
        "huginn",
        path,
        2,
        GPUS,
        SMOKE / "cache" if smoke else DATA,
        1,
        256,
        [*args, "--legacy-val", LEGACY],
        nodes=nodes,
    )
    if nodes == 2:
        if HOST == "a10":
            aggregate(path)
        else:
            await_file(path / "exit.json")
    exited = read(path / "exit.json")
    assert exited["rc"] == 0 and exited["uuids"] == report["uuids"]
    assert read(path / "recipe.json")["rank_hosts"] == report["hosts"]
    if nodes == 2:
        # Only rank processes count. Capture workers may also write NCCL logs.
        for rank, host in enumerate(PAIR):
            worker = read(await_file(path / f"worker-rank{rank}.json"))
            assert worker["host"] == host and worker["uuid"] == report["uuids"][rank]
            log = await_file(path / f"nccl-node{rank // 8}-{worker['pid']}.log")
            assert ib_used(log.read_text(errors="replace")), log
    return exited


def gate(report, leader):
    from gate_train import check_files, compare, make_smoke_cache, publish_once
    from gate_target import reload_model
    from preflight import export

    if leader:
        SMOKE.mkdir()
        sizes = make_smoke_cache("huginn", SMOKE / "cache")
        assert sizes["train"]["longest"] == 4096
        save(SMOKE / "ready.json", report)
    assert read(await_file(SMOKE / "ready.json")) == report
    peaks = {}

    def smoke(name, end, resume=None):
        path = SMOKE / name
        init = ["--resume", resume] if resume else ["--init-checkpoint", SEED]
        exited = run(
            path, ["--stop-after", end, "--quick-val", 16, *init], report, smoke=True
        )
        mem = exited["peak_mib"]
        assert set(mem) == set(report["uuids"]) and all(
            0 < x < 72 * 1024 for x in mem.values()
        )
        peaks[name] = max(mem.values())
        outcome = read(path / "outcome.json")
        assert outcome["smoke"] and not outcome["stopped_by_signal"]
        assert outcome["step"] == end and outcome["consumed_samples"] == 64 * end
        if resume:
            assert read(path / "resume-check.json")["passed"]
        else:
            warm = read(path / "init-check.json")
            assert warm["passed"] and warm["seed_step"] == 13773
            assert warm["weight_tensor_sha256"] == report["seed_weights"]
        result = path / f"step-{end:07d}"
        if leader:
            assert check_files(result)["recipe"]["source"] == report["source"]
            save(path / "checked.json", dict(ok=True))
        await_file(path / "checked.json")
        print(name, end, peaks, flush=True)
        return result

    first = smoke("first", 2)
    resumed = smoke("resume", 8, first)
    continuous = smoke("continuous", 8)
    if leader:
        digest = compare(resumed, continuous)
        dest = SMOKE / "export"
        files = export("huginn", resumed / "canonical", dest)
        reload_model(
            "huginn",
            dest,
            SMOKE / "reload",
            read(TARGET / "preflight/inputs.json"),
            0,
            expected_uuid=report["uuids"][0],
        )
        assert files == hashes(dest) and all(
            report[k] == v for k, v in inputs().items()
        )
        result = dict(
            report,
            peak_mib=peaks,
            exact_resume=True,
            warm=True,
            passed=True,
            export=files,
            weights=digest,
        )
        publish_once(SMOKE / "report.json", result)
        publish_once(GATES, result)
    g = read(await_file(GATES, 7200))
    assert g == read(SMOKE / "report.json") and all(
        g[k] == v for k, v in report.items()
    )
    assert g["peak_mib"] == peaks and g["passed"] and g["warm"] and g["exact_resume"]
    print("Smoke passed", peaks, g["weights"], flush=True)


def train(report):
    assert not SPEC["stage2_export"].exists()
    run(
        RUN,
        [
            "--init-checkpoint",
            SEED,
            "--formal-gates",
            GATES,
            "--epochs",
            3,
            "--lr",
            0.0003,
            "--scheduler",
            "cosine",
            "--warmup-ratio",
            0.05,
            "--min-lr-ratio",
            0,
            "--keep-last",
            2,
            "--wandb-mode",
            "online",
            "--wandb-project",
            SPEC["wandb_project"],
            "--wandb-name",
            "huginn-3.5b-dflash2-stage2-e3",
        ],
        report,
    )


def publish():
    from export_model import publish as export

    assert HOST == "a10"
    g = read(GATES)
    assert (
        g["passed"]
        and g["exact_resume"]
        and g["warm"]
        and g == read(SMOKE / "report.json")
    )
    assert all(g[k] == v for k, v in inputs().items())
    assert g["seed_weights"] == read(RUN / "init-check.json")["weight_tensor_sha256"]
    result = read(RUN / "outcome.json")
    assert (
        not result["stopped_by_signal"] and not result["smoke"] and result["full_epoch"]
    )
    assert (result["step"], result["consumed_samples"], result["epochs_completed"]) == (
        4689,
        300000,
        3,
    )
    for j, row in enumerate(lines(RUN / "training.jsonl"), 1):
        assert row["step"] == j and all(
            math.isfinite(row["metrics"][k]) for k in ("loss", "grad_norm")
        )
        assert math.isfinite(row["learning_rate"])
    assert j == 4689 and row["learning_rate"] == 0
    for step in (0, 4689):
        for name, n in [("validation", 1024), ("validation-legacy", 876)]:
            v = read(RUN / f"{name}-step-{step}.json")
            assert v["full"] and v["samples"] == n and v["step"] == step
            assert all(math.isfinite(x["value"]) for x in v["metrics"].values())
    assert inventory(0)["uuid"] == GPU0
    export("huginn", RUN, TARGET, 0)
    protected()
    assert (
        hashes(SPEC["stage2_export"])
        == read(ROOT / "evidence/huginn-stage2-export.json")["published"]
    )


def coordinate():
    COORD.mkdir(parents=True, exist_ok=True)
    (COORD / f"controller-{HOST}").mkdir()
    for task in ("rollout-huginn-s2", "wait-gpu0-huginn", "export-huginn-s1-h10"):
        rc = await_file(ROOT / "logs" / f"{task}.rc", 72 * 3600)
        assert rc.read_text().strip() == "0", task
    assert (
        not GATES.exists() and not SPEC["stage2_export"].exists() and not RUN.exists()
    )
    report = inputs()
    uuids = [inventory(i)["uuid"] for i in GPUS]
    check_cards(uuids)
    save(COORD / f"ready-{HOST}.json", dict(uuids=uuids, report=report))
    peer = HOSTS[1 - HOSTS.index(HOST)]
    other = read(await_file(COORD / f"ready-{peer}.json", 3600))
    assert other["report"] == report
    expected = uuids + other["uuids"] if HOST == "a10" else other["uuids"] + uuids
    assert expected[0] == GPU0 and len(set(expected)) == 16
    ib = network()
    assert ib["uuids"] == expected
    dual = ib["passed"]
    if dual or HOST == "a11":
        report.update(
            layout=[16 if dual else 8, 1, 256],
            ib=ib,
            hosts=PAIR if dual else PAIR[8:],
            uuids=expected if dual else expected[8:],
        )
        gate(report, HOST == "a10" or not dual)
        train(report)
        save(
            COORD / f"trained-{HOST}.json",
            dict(passed=True, exit=sha(RUN / "exit.json")),
        )
    if HOST == "a10":
        done = read(await_file(COORD / "trained-a11.json", 72 * 3600))
        assert done["passed"] and done["exit"] == sha(RUN / "exit.json")
        publish()
        subprocess.run(
            [sys.executable, "-u", HERE / "huginn_eval.py", "part2"], check=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["ib-worker", "coordinate", "publish"])
    args = p.parse_args()
    if args.phase == "ib-worker":
        ib_worker()
    else:
        ready()
        if args.phase == "publish":
            publish()
        else:
            try:
                coordinate()
            except BaseException:
                save(COORD / f"failed-{HOST}.json", dict(error=traceback.format_exc()))
                raise
