"""Paired NFS queue. Run the same watcher in the A12 and A13 persistent shells."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from campaign import HERE, jobs, key, read, run
from prompts import MODELS, ROOT, save
from report import aggregate, require_gate
from safety import HOST, REPO, command, identity, inventory

PERIOD = 10
PAIR = ("a12", "a13")


@contextmanager
def lease(path):
    # mkdir is atomic across the NFS clients. Never steal a stale lock:
    # the original process and any orphaned children must be checked first.
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError:
        yield False
        return
    try:
        save(path / "owner.json", dict(host=HOST, pid=os.getpid(), start=time.time()))
        yield True
    finally:
        (path / "env.json").unlink(missing_ok=True)
        (path / "owner.json").unlink(missing_ok=True)
        path.rmdir()


def pair_valid(states, tick, now):
    return (
        {s["host"] for s in states} == set(PAIR)
        and len(states) == 2
        and all(
            int(s["time"] // PERIOD) == tick
            and -0.5 <= now - s["time"] <= 6
            and len(s["gpus"]) == 8
            for s in states
        )
        and abs(states[0]["time"] - states[1]["time"]) < 3
    )


def paired(base, tick):
    if HOST not in PAIR:
        raise RuntimeError("A12/A13 only")
    here = base / "polls" / str(tick // 360)
    state = inventory()
    state["dflash2"] = [
        str(p)
        for p in (Path.home() / "models").glob("*DFlash2*")
        if (p / "config.json").is_file() and any(p.glob("*.safetensors"))
    ]
    save(here / f"{tick}-{HOST}.json", state)
    paths = [here / f"{tick}-{h}.json" for h in PAIR]
    while time.time() < tick * PERIOD + 6:
        if all(p.exists() for p in paths):
            states = list(map(read, paths))
            if pair_valid(states, tick, time.time()):
                print(
                    tick,
                    [(s["host"], s["idle"]) for s in states],
                    state["dflash2"],
                    flush=True,
                )
                return state
            break
        time.sleep(0.15)
    print("Skipped unmatched or stale snapshots", tick, flush=True)
    return None


def eligible(base, job, uuid):
    folder = base / key(job)
    if (folder / "result.json").exists() or (folder / "failed.json").exists():
        return False
    if (folder / "binding.json").exists():
        binding = read(folder / "binding.json")
        if (binding["host"], binding["uuid"]) != (HOST, uuid):
            return False
    if job["stage"] == "main":
        return True
    prerequisites = []
    for candidate in jobs():
        if candidate["stage"] == "smoke" and candidate["model"] == job["model"]:
            if job["stage"] != "smoke" or (
                job["sampling"] and not candidate["sampling"]
            ):
                prerequisites.append(candidate)
        if candidate["stage"] == "law" and job["stage"] == "align":
            prerequisites.append(candidate)
    for dep in prerequisites:
        path = base / key(dep) / "result.json"
        if not path.exists() or read(path)["issues"]:
            return False
    return True


def completed(base, planned):
    return all((base / key(j) / "result.json").is_file() for j in planned)


def launch(base, env, plan, uuid):
    # A separate child owns both locks for the full group, including AR and
    # all methods. On failure only the original UUID can resume the ledger.
    with lease(ROOT / "locks" / uuid) as acquired:
        if not acquired or uuid not in inventory()["idle"]:
            return
        for item in plan:
            if not eligible(base, item, uuid):
                continue
            name = key(item)
            folder = base / name
            with lease(base / "locks" / name) as group:
                if not group or not eligible(base, item, uuid):
                    continue
                if item["stage"] == "main":
                    require_gate(env)
                print("claim", name, HOST, uuid, time.time(), flush=True)
                try:
                    result = run(folder, item, env, uuid)
                    with lease(base / "aggregate.lock") as writer:
                        if writer:
                            aggregate(env, item["stage"] == "main")
                    print("group complete", name, len(result["issues"]), flush=True)
                except Exception:
                    save(
                        folder / "failed.json",
                        dict(
                            host=HOST,
                            uuid=uuid,
                            time=time.time(),
                            error=traceback.format_exc(),
                        ),
                    )
                    raise
                return


def watch(args):
    main = args.mode == "main"
    if args.worker:
        if not args.sha or not args.tick or HOST not in PAIR:
            raise RuntimeError("No paired controller")
        base = ROOT / ("main" if main else "stage1") / args.sha
        env = read(base / ("watch-" + HOST) / "env.json")
        paths = [
            base / "polls" / str(args.tick // 360) / f"{args.tick}-{h}.json"
            for h in PAIR
        ]
        pair = list(map(read, paths))
        if not pair_valid(pair, args.tick, time.time()) or not any(
            s["host"] == HOST and args.worker in s["idle"] for s in pair
        ):
            raise RuntimeError("No live simultaneous dispatch evidence")
    else:
        env = identity()
    print("verified", env, HOST, flush=True)
    if args.sha and args.sha != env["sha"]:
        raise RuntimeError("Checkout changed")
    if main:
        if HOST not in PAIR:
            raise RuntimeError("Main requires both hosts")
        require_gate(env)
    base = ROOT / ("main" if main else "stage1") / env["sha"]
    plan = jobs(main)
    if args.mode == "audit":
        from campaign import inputs, DATASETS

        n = 0
        for m in MODELS:
            for ds in DATASETS:
                n += len(inputs(m, ds))
        print(
            "input rows",
            n,
            "2K",
            len(inputs(MODELS[0], "2K")[0]["input_ids"]),
            "planned",
            len(jobs()),
            len(jobs(True)),
            flush=True,
        )
        try:
            require_gate(env)
        except FileNotFoundError:
            print("no reviewed gate; main closed", flush=True)
        return
    if args.worker:
        if args.mode not in ("main", "stage1") or not args.sha:
            raise RuntimeError("No dry-run worker")
        launch(base, env, plan, args.worker)
        return
    children = {}
    if args.mode == "dry":
        base = ROOT / "dry" / env["sha"]
    with lease(base / ("watch-" + HOST)) as acquired:
        if not acquired:
            raise RuntimeError("Existing watcher, do not replace")
        save(base / ("watch-" + HOST) / "env.json", env)
        rounds = 0
        while not args.cycles or rounds < args.cycles:
            if (base / "pause").exists() or completed(base, plan):
                break
            if command("git", "-C", str(REPO), "rev-parse", "HEAD") != env["sha"]:
                raise RuntimeError("Checkout moved")
            tick = int(time.time() // PERIOD) + 1
            time.sleep(max(0.0, tick * PERIOD - time.time() + 0.1))
            rounds += 1
            state = paired(base, tick)
            if not state or args.mode == "dry":
                continue
            for gpu, proc in list(children.items()):
                rc = proc.poll()
                if rc is not None:
                    print("worker exit", gpu, proc.pid, rc, flush=True)
                    del children[gpu]
            for gpu in state["idle"]:
                if gpu in children or not any(eligible(base, j, gpu) for j in plan):
                    continue
                with (base / f"{HOST}-{gpu}-{tick}.log").open("x") as log:
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            str(HERE / "dispatch.py"),
                            args.mode,
                            "--worker",
                            gpu,
                            "--sha",
                            env["sha"],
                            "--tick",
                            str(tick),
                        ],
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                children[gpu] = proc
                print("dispatch", tick, gpu, proc.pid, flush=True)
        for gpu, proc in children.items():
            print("worker exit", gpu, proc.pid, proc.wait(), flush=True)
        if args.mode != "dry":
            result = aggregate(env, main)
            print(
                "complete",
                len(result["evidence"]),
                "issues",
                result["issues"],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dry", "audit", "stage1", "main"])
    parser.add_argument("--cycles", type=int, default=0)
    parser.add_argument("--worker")
    parser.add_argument("--tick", type=int)
    parser.add_argument("--sha")
    watch(parser.parse_args())
