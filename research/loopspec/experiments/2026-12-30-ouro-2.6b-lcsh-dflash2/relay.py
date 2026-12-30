"""Two CPU sentinels. A11 owns probe/pilot, A10 coordinates after paired eval."""

import json
import math
import os
import shutil
import subprocess
import sys
import time

from admit import HOME, HOST, check_cpu, free_node, permitted, waiting
from audit import ROOT, TARGET, read, save, sha
from contract import EXPORT, FINAL, HERE, S

BASE = ROOT / "checkpoints"


def wait(path, limit=7 * 86400):
    def check():
        for host in ("a10", "a11"):
            if (HOME / f"{host}-failed.json").exists():
                raise RuntimeError("peer stopped")
        return path.is_file()

    waiting(check, limit, 5)
    return read(path)


def launch(job, commands):
    folder = HOME / "logs"
    folder.mkdir(exist_ok=True)
    active = []
    for i, (cmd, env) in enumerate(commands):
        log = folder / f"{job}-{HOST}-{i}"
        save(log.with_suffix(".json"), {"cmd": cmd, "time": time.time()})
        with log.with_suffix(".log").open("xb") as out:
            active.append(
                subprocess.Popen(
                    cmd,
                    env={**os.environ, **env},
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    cwd=S,
                )
            )
    status = [x.wait() for x in active]
    save(folder / f"{job}-{HOST}-exit.json", {"rc": status, "source": check_cpu()})
    if any(status):
        raise RuntimeError((job, status))


def node(job, script, *args):
    early = job == "probe" or job.startswith("pilot")
    waiting(lambda: free_node(early), 1200, 5)
    launch(
        job,
        [
            (
                [sys.executable, "-B", "-u", str(HERE / script), *args, str(i)],
                {"CUDA_VISIBLE_DEVICES": str(i)},
            )
            for i in range(8)
        ],
    )


def train(name, pilot):
    local = waiting(lambda: free_node(pilot), 1800, 5)
    save(HOME / f"{name}-admit-{HOST}.json", local)
    if not pilot:
        peer = wait(
            HOME / f"{name}-admit-{'a11' if HOST == 'a10' else 'a10'}.json", 1800
        )
        assert time.time() - peer["time"] < 1800 and peer["host"] != HOST
        assert free_node()["gpus"] == local["gpus"]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        "--max-restarts=0",
        "--nproc-per-node=8",
    ]
    if pilot:
        cmd += ["--standalone"]
    else:
        cmd += [
            "--nnodes=2",
            "--node-rank=" + str(int(HOST == "a11")),
            "--master-addr=10.0.1.170",
            "--master-port=" + ("29864" if name == "3A" else "29865"),
        ]
    cmd += [str(HERE / "train.py"), name]
    launch(
        name,
        [
            (
                cmd,
                {
                    "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
                    "NCCL_SOCKET_IFNAME": "ibp169s0f1",
                    "GLOO_SOCKET_IFNAME": "ibp169s0f1",
                    "NCCL_IB_HCA": "mlx5_0,mlx5_1",
                    "NCCL_IB_DISABLE": "0",
                },
            )
        ],
    )


def verify_wandb(folder, steps):
    import wandb

    state = read(folder / "wandb-events/state.json")
    assert state["status"] == "finished" and state["wandb_last_uploaded_step"] == steps
    assert (
        state["wandb_mode"] == "online"
        and state["wandb_project"] == "ouro-2.6b-thinking-lcsh-dflash2"
    )
    url = state["wandb_url"].rstrip("/").split("/")
    assert url[-1] == state["wandb_run_id"] and url[-3] == state["wandb_project"]
    run = waiting(
        lambda: finished(
            wandb.Api(timeout=45).run(f"{url[-4]}/{url[-3]}/{url[-1]}"), steps
        ),
        600,
        20,
    )
    count = 0
    with (folder / "training.jsonl").open() as f:
        for rec in run.scan_history(
            keys=["_step", "train/lr", "train/loss"],
            min_step=1,
            page_size=1000,
            use_cache=False,
        ):
            count += 1
            row = json.loads(next(f))
            assert rec["_step"] == row["step"] == count
            assert math.isclose(row["lr"], rec["train/lr"], rel_tol=1e-6)
            assert math.isclose(row["metrics"]["loss"], rec["train/loss"], rel_tol=1e-6)
        assert count == steps and not f.readline()
    return state


def finished(run, steps):
    return (
        run if run.state == "finished" and int(run.lastHistoryStep) == steps else None
    )


def publish(name, pilot):
    from serve import definitions, server
    from train import configure

    source = check_cpu()
    folder = BASE / name
    recipe = configure(name)
    assert recipe == read(folder / "recipe.json")
    for host in ["a11"] if pilot else ["a10", "a11"]:
        status = wait(HOME / "logs" / f"{name}-{host}-exit.json", 1200)
        assert status == {"source": source, "rc": [0]}
    steps = recipe["total_steps"]
    result = read(folder / "outcome.json")
    check = folder / f"step-{steps:07d}"
    final = read(check / "complete.json")
    assert final["recipe"] == recipe and result["source"] == source
    assert steps == final["step"] == result["step"] and result["lr"] == (
        0 if name == "3B" else recipe["learning_rate"]
    )
    assert (
        final["consumed_samples"]
        == result["consumed_samples"]
        == recipe["rows"] * recipe["epochs"]
    )
    assert int(read(folder / f"h1-step-{steps}.json")["rows"]) == 611
    assert sha(check / "model.pt") == final["model_file_sha256"]
    assert final["canonical"] == {
        p.name: sha(p) for p in (check / "canonical").iterdir() if p.is_file()
    }
    assert {"config.json", "model.safetensors"} <= final["canonical"].keys()
    with (folder / "training.jsonl").open() as f:
        for step, line in enumerate(f, 1):
            entry = json.loads(line)
            assert step == entry["step"] and all(
                math.isfinite(entry["metrics"][k]) for k in ("loss", "grad_norm")
            )
        assert step == steps
    dest = folder / "pilot-draft" if pilot else (EXPORT if name == "3A" else FINAL)
    tmp = dest.with_name("." + dest.name + "-ol30")
    assert all(not x.exists() and not x.is_symlink() for x in (tmp, dest))
    tracker = None if pilot else verify_wandb(folder, steps)
    cmd = [
        sys.executable,
        "-m",
        "specforge.cli",
        "export",
        "--converter",
        "sglang",
        "--checkpoint",
        str(check / "canonical"),
        "--target-model",
        str(TARGET),
        "--output-dir",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    for file in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
    ):
        src = TARGET / file
        if src.is_file() and not (tmp / file).exists():
            shutil.copyfile(src, tmp / file)
    files = {p.name: sha(p) for p in tmp.iterdir() if p.is_file()}
    assert {
        "model.safetensors",
        "config.json",
        "tokenizer_config.json",
    } <= files.keys() and "mask_embedding.pt" not in files
    config = read(tmp / "config.json")
    assert (
        config["architectures"] == ["DFlash2DraftModel"]
        and config["num_hidden_layers"] == 5
    )
    evidence = {
        "files": files,
        "source": source,
        "wandb": tracker,
        "checkpoint_sha": sha(check / "complete.json"),
        "path": str(dest),
    }
    if not pilot:
        reloads = []
        b = definitions()
        for mode in ("Pure", "V1", "V3"):
            with server(folder / f"reload-{mode}", 0, mode, tmp, 1, True) as (
                url,
                _,
                uuid,
            ):
                for length in (31, 1025, 2049):
                    for sampling in (False, True):
                        ids = [1] + [200] * (length - 1)
                        run = b.stream(url, ids, b.params(sampling, 32, []))
                        assert (
                            len(run["output_ids"]) == 32
                            and run["meta"]["num_retractions"] == 0
                        )
                        if mode == "Pure":
                            assert run["meta"]["spec_verify_ct"] > 0
                        reloads.append(
                            {
                                "uuid": uuid,
                                "length": length,
                                "mode": mode,
                                "sampling": sampling,
                                "ids": run["output_ids"],
                            }
                        )
        assert len(reloads) == 18 and len({x["uuid"] for x in reloads}) == 1
        evidence["reloads"] = reloads
        if name == "3A":
            seed = ROOT / "seed-checkpoints/3A"
            seed.mkdir()
            for key in ("model.pt", "complete.json"):
                shutil.copyfile(check / key, seed / key)
                assert sha(seed / key) == sha(check / key)
                (seed / key).chmod(0o400)
            seed.chmod(0o500)
            evidence["seed_sha"] = sha(seed / "model.pt")
    assert files == {p.name: sha(p) for p in tmp.iterdir() if p.is_file()}
    assert not dest.exists() and not dest.is_symlink()
    tmp.rename(dest)
    save(ROOT / f"evidence/{name}-export.json", dict(evidence, passed=True))


def select():
    from measure import paired
    from serve import pilot_ids
    from train import TRIALS

    source = check_cpu()
    gate = read(HOME / "gate2.json")
    by_group = {}
    h1 = {}
    for name in TRIALS:
        h1[name] = read(BASE / name / "h1-step-256.json")["metrics"][
            "accepted_draft_tokens"
        ]
        by_group[name] = {}
        for i in range(8):
            x = read(HOME / f"pilot-{name}-{i}.json")
            assert x["source"] == source
            for g, val in x["scores"].items():
                assert g not in by_group[name]
                by_group[name][g] = val
        assert set(by_group[name]) == {str(g) for g, _ in pilot_ids(192)}

    def gain(name, base):
        return paired([v - by_group[base][g] for g, v in by_group[name].items()])

    eligible = {}
    report = {}
    for name, (case, _) in TRIALS.items():
        base = "C0" + name[2:]
        delta = gain(name, base)
        report[name] = {
            "vs_C0": delta,
            "h1": h1[name],
            "h1_change": h1[name] - h1[base],
        }
        if (
            case in ("C1", gate["proxy"])
            and h1[name] >= h1[base] - 0.02
            and delta["ci95"][0] > 0
        ):
            eligible[name] = sum(by_group[name].values()) / len(by_group[name])
    winner = max(eligible, key=eligible.get) if eligible else None
    save(
        HOME / "selection.json",
        {"source": source, "passed": bool(winner), "winner": winner, "paired": report},
    )
    if not winner:
        raise RuntimeError(
            "inconclusive pilot or h1 regression; inspect paired evidence before B1"
        )


def main():
    source = check_cpu()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    HOME.mkdir(exist_ok=True)
    save(HOME / f"waiting-{HOST}.json", {"source": source, "start": time.time()})
    print("CPU wait only", HOST, source, flush=True)
    # A11 is the only possible early host. No GPU commands before this point.
    waiting(lambda: permitted(HOST == "a11"), 30 * 86400, 30)
    if HOST == "a11":
        from probe import collect
        from train import TRIALS

        save(HOME / "pilot-admit.json", waiting(lambda: free_node(True), 86400))
        node("probe", "probe.py")
        collect()
        for name in TRIALS:
            train(name, True)
            publish(name, True)
            node("pilot-" + name, "evaluate.py", "pilot", name)
        select()
    chosen = wait(HOME / "selection.json")
    assert chosen["passed"] and chosen["source"] == source
    waiting(lambda: permitted(False), 30 * 86400)
    save(HOME / f"formal-{HOST}.json", waiting(free_node, 86400))
    for stage in ("3A", "3B"):
        train(stage, False)
        if HOST == "a10":
            publish(stage, False)
        result = wait(ROOT / f"evidence/{stage}-export.json")
        assert result["passed"] and result["source"] == source
    node("buckets", "evaluate.py", "offline")
    if HOST == "a10":
        assert wait(HOME / "logs/buckets-a11-exit.json")["rc"] == [0] * 8
        waiting(free_node, 1800)
        launch(
            "paired",
            [
                (
                    [sys.executable, "-u", str(HERE / "evaluate.py"), "paired", "0"],
                    {"CUDA_VISIBLE_DEVICES": "0"},
                )
            ],
        )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        if HOME.is_dir() and HOST in ("a10", "a11"):
            save(HOME / f"{HOST}-failed.json", {"time": time.time()})
        raise
