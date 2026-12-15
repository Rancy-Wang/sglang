"""Shared paper leases with paired A12/A13 and independent A10 polls."""

import argparse
from contextlib import contextmanager
import os
import json
import fcntl
from pathlib import Path
import subprocess
import sys
import time
import traceback

from campaign import (
    HERE,
    jobs,
    key,
    matrix,
    nucleus_job,
    profile_jobs,
    read,
    release_jobs,
    run,
)
from prompts import DATASETS, MODELS, ROOT, save
from report import aggregate, csv_file, paper_report, require_gate
from safety import HOST, REPO, command, identity, inventory, run_root
from watch_claims import A10_CARDS, PAPER_HOSTS, approved_device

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


def poll_valid(host, states, tick, now):
    if host in PAIR:
        return pair_valid(states, tick, now)
    if host != "a10" or len(states) != 1:
        return False
    s = states[0]
    return (
        s["host"] == host
        and len(s["gpus"]) == 8
        and int(s["time"] // PERIOD) == tick
        and -0.5 <= now - s["time"] <= 6
        and all(
            u in A10_CARDS and s["gpus"][u]["index"] == A10_CARDS.index(u)
            for u in s["idle"]
        )
    )


def ordered_plan(base, plan, uuid):
    if HOST != "a10":
        return plan
    slot = A10_CARDS.index(uuid)
    preferred = (MODELS[1], MODELS[2], MODELS[3], MODELS[1])[slot]

    def priority(j):
        (ds,) = j["datasets"]
        return (
            not (base / key(j) / "binding.json").is_file(),
            ds != "AIME25",
            j["model"] != preferred,
            j["sampling"] != (slot == 3),
            (DATASETS[ds][2] + j["batch"] - 1) // j["batch"],
            j["batch"] > 4,
        )

    return sorted(plan, key=priority)


def mailbox(base, host, state=None):
    # Stable inodes avoid NFS caching ENOENT on a fresh per-tick path.
    # Close-to-open plus locking cover this read/write transaction.
    with (base / f"last-{host}").open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX if state is not None else fcntl.LOCK_SH)
        f.seek(0)
        if state is not None:
            f.truncate()
            f.write(json.dumps(state, allow_nan=False).encode())
            f.flush()
            os.fsync(f.fileno())
            return state
        data = f.read()
        return json.loads(data) if data else None


def paired(base, tick):
    if HOST not in PAPER_HOSTS:
        raise RuntimeError("Unapproved host")
    here = base / "polls" / str(tick // 360)
    state = inventory()
    state["dflash2"] = [
        str(p)
        for p in (Path.home() / "models").glob("*DFlash2*")
        if (p / "config.json").is_file() and any(p.glob("*.safetensors"))
    ]
    save(here / f"{tick}-{HOST}.json", state)
    mailbox(base, HOST, state)
    if HOST == "a10":
        if not poll_valid(HOST, [state], tick, time.time()):
            return None
        save(here / f"{tick}-{HOST}-paired.json", [state])
        print(tick, [(HOST, state["idle"])], state["dflash2"], flush=True)
        guard = base / "pmon-a10.json"
        if not guard.is_file():
            return None
        monitor = read(guard)
        if (
            monitor["host"] != HOST
            or monitor["error"]
            or not 0 <= time.time() - monitor["time"] < 8
        ):
            return None
        state["idle"] = [u for u in state["idle"] if u not in monitor["blocked"]]
        return state
    peer = next(h for h in PAIR if h != HOST)
    while time.time() < tick * PERIOD + 6:
        other = mailbox(base, peer)
        states = [state, other]
        if other and pair_valid(states, tick, time.time()):
            save(here / f"{tick}-{HOST}-paired.json", states)
            print(
                tick,
                [(s["host"], s["idle"]) for s in states],
                state["dflash2"],
                flush=True,
            )
            return state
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
    if job["stage"] == "nucleus":
        return job == nucleus_job()
    if job["stage"] == "profile":
        return job in profile_jobs()
    if job["stage"] == "release":
        return job in release_jobs()
    # Greedy align has its own untimed native AR replay at the requested B. This
    # lets its preflight run in parallel with B1 smoke on other free cards.
    # Sampling align and main still require their complete prior evidence.
    if job["stage"] == "main" or (job["stage"] == "align" and not job["sampling"]):
        return True
    prerequisites = []
    for candidate in jobs():
        if candidate["stage"] == "smoke" and candidate["model"] == job["model"]:
            if job["stage"] != "smoke" or (
                job["sampling"] and not candidate["sampling"]
            ):
                prerequisites.append(candidate)
        if (
            candidate["stage"] == "law"
            and job["stage"] == "align"
            and candidate["model"] == job["model"]
        ):
            prerequisites.append(candidate)
    for dep in prerequisites:
        path = base / key(dep) / "result.json"
        if not path.exists() or read(path)["issues"]:
            return False
    return True


def completed(base, planned):
    return all((base / key(j) / "result.json").is_file() for j in planned)


def launch(base, env, plan, uuid):
    if HOST == "a10" and uuid not in A10_CARDS:
        raise RuntimeError("Excluded A10 device")
    # A separate child owns both locks for the full group, including AR and
    # all methods. On failure only the original UUID can resume the ledger.
    with lease(ROOT / "locks" / uuid) as acquired:
        if not acquired or uuid not in inventory()["idle"]:
            return
        for item in ordered_plan(base, plan, uuid):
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
                    if item["stage"] == "main":
                        aggregate(env, True)
                    elif item["stage"] not in ("nucleus", "profile"):
                        with lease(base / "aggregate.lock") as writer:
                            if writer:
                                aggregate(env)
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
                    if item["stage"] == "main":
                        aggregate(env, True)
                    raise
                return


def watch(args):
    if args.mode == "matrix":
        csv_file(HERE / "matrix-status.csv", list(matrix()))
        return
    main = args.mode == "main"
    if HOST == "a10" and args.mode not in ("main", "audit", "dry"):
        raise RuntimeError("A10 admission is limited to the paper run")
    if args.worker:
        if not args.sha or not args.tick or HOST not in PAPER_HOSTS:
            raise RuntimeError("No paired controller")
        base = run_root(args.sha, main)
        env = read(base / ("watch-" + HOST) / "env.json")
        pair = read(
            base / "polls" / str(args.tick // 360) / f"{args.tick}-{HOST}-paired.json"
        )
        if not poll_valid(HOST, pair, args.tick, time.time()) or not any(
            s["host"] == HOST and args.worker in s["idle"] for s in pair
        ):
            raise RuntimeError("No live simultaneous dispatch evidence")
    else:
        env = identity()
    print("verified", env, HOST, flush=True)
    if args.sha and args.sha != env["sha"]:
        raise RuntimeError("Checkout changed")
    if args.mode == "paper-check":
        base = run_root(env["sha"], True)
        base.mkdir(exist_ok=True)
        with lease(base / "plan.lock") as writer:
            if (
                not writer
                or any((base / key(j)).exists() for j in jobs(True))
                or (base / "approval.json").exists()
            ):
                raise RuntimeError("Cannot replace an active paper ledger")
            paper_report(base, [], approved=False)
            print("NFS paper plan only", base, len(jobs(True)), flush=True)
        return
    base = run_root(env["sha"], main)
    if main:
        if HOST not in PAPER_HOSTS:
            raise RuntimeError("Unapproved host")
        gate = require_gate(env)
        if HOST == "a10":
            if read(base / "approval.json") != gate:
                raise RuntimeError("Existing approval required")
        elif not args.worker and not args.retry:
            with lease(base / "plan.lock") as writer:
                if writer:
                    save(base / "approval.json", gate)
            aggregate(env, True)
    diagnostic = args.mode in ("profile", "nucleus")
    if args.mode == "profile":
        plan = profile_jobs()
    elif args.mode == "nucleus":
        plan = [nucleus_job()]
    else:
        plan = jobs(True) if main else release_jobs()
    if args.mode == "audit":
        from campaign import inputs

        n = 0
        for m in MODELS:
            for ds in DATASETS:
                n += len(inputs(m, ds))
        print(
            "input rows",
            n,
            "paper datasets",
            list(DATASETS),
            "planned",
            len(release_jobs()),
            len(jobs(True)),
            flush=True,
        )
        try:
            require_gate(env)
        except FileNotFoundError:
            print("no reviewed gate; main closed", flush=True)
        return
    if args.worker:
        if args.mode not in ("main", "stage1", "nucleus", "profile") or not args.sha:
            raise RuntimeError("No dry-run worker")
        launch(base, env, plan, args.worker)
        return
    if args.retry:
        if args.mode not in (
            "main",
            "stage1",
            "nucleus",
            "profile",
        ) or args.retry not in {key(s) for s in plan}:
            raise ValueError("Unknown group")
        folder = base / args.retry
        with lease(base / "locks" / args.retry) as owner:
            if not owner or (folder / "result.json").exists():
                raise RuntimeError("Already running or complete")
            binding = read(folder / "binding.json")
            failure = read(folder / "failed.json")
            if HOST == "a10" and not approved_device(HOST, binding["uuid"]):
                raise RuntimeError("Excluded A10 device")
            if (binding["host"], binding["env"], failure["host"], failure["uuid"]) != (
                HOST,
                env,
                HOST,
                binding["uuid"],
            ):
                raise RuntimeError("Retry on the original host and UUID only")
            (folder / "failed.json").rename(folder / f"failure-{time.time_ns()}.json")
        return
    children = {}
    if args.mode == "dry":
        base = ROOT / "dry" / env["sha"]
    with lease(base / ("watch-" + HOST)) as acquired:
        if not acquired:
            raise RuntimeError("Existing watcher, do not replace")
        save(base / ("watch-" + HOST) / "env.json", env)
        rounds = matched = 0
        while not args.cycles or rounds < args.cycles:
            if diagnostic and all(
                (base / key(j) / "failed.json").exists()
                or (base / key(j) / "result.json").exists()
                for j in plan
            ):
                break
            if (base / "pause").exists() or completed(base, plan):
                break
            if command("git", "-C", str(REPO), "rev-parse", "HEAD") != env["sha"]:
                raise RuntimeError("Checkout moved")
            tick = int(time.time() // PERIOD) + 1
            time.sleep(max(0.0, tick * PERIOD - time.time() + 0.1))
            rounds += 1
            state = paired(base, tick)
            matched += int(state is not None)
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
                        cwd=base if main else ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                children[gpu] = proc
                print("dispatch", tick, gpu, proc.pid, flush=True)
        for gpu, proc in children.items():
            print("worker exit", gpu, proc.pid, proc.wait(), flush=True)
        print("matched", matched, "of", rounds, flush=True)
        if args.mode == "dry" and matched < max(1, rounds - 1):
            raise RuntimeError("Too few matched dual-host snapshots")
        if diagnostic:
            print("diagnostic complete", completed(base, plan), flush=True)
            if any((base / key(j) / "failed.json").exists() for j in plan):
                raise RuntimeError("Check diagnostic log")
        elif args.mode != "dry":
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
    parser.add_argument(
        "mode",
        choices=[
            "dry",
            "audit",
            "stage1",
            "nucleus",
            "profile",
            "main",
            "matrix",
            "paper-check",
        ],
    )
    parser.add_argument("--cycles", type=int, default=0)
    parser.add_argument("--worker")
    parser.add_argument("--retry")
    parser.add_argument("--tick", type=int)
    parser.add_argument("--sha")
    watch(parser.parse_args())
