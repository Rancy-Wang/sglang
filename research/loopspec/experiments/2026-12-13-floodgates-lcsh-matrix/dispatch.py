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
from prompts import DATASETS, MODELS, ROOT, save, digest
from paper_schema import SEGMENT, split_group, base_spec
from report import aggregate, csv_file, paper_report, require_gate
from safety import HOST, REPO, command, identity, inventory, run_root
from watch_claims import (
    A10_CARDS,
    A10_EXTRA,
    PAPER_HOSTS,
    approved_device,
    local_device,
)

PERIOD = 10
PAIR = ("a12", "a13")
FAST_PERIOD = 2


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
        and all(s["gpus"].get(u, {}).get("index") == i for i, u in enumerate(A10_CARDS))
        and all(local_device(host, u) for u in s["idle"])
    )


def ordered_plan(base, plan, uuid):
    if HOST != "a10":
        return plan
    slot = A10_CARDS.index(uuid)
    preferred = (
        MODELS[1],
        MODELS[2],
        MODELS[3],
        MODELS[1],
        MODELS[2],
        MODELS[3],
        MODELS[0],
        MODELS[0],
    )[slot]

    def priority(j):
        (ds,) = j["datasets"]
        return (
            not (base / key(j) / "binding.json").is_file(),
            ds != "AIME25",
            j["model"] != preferred,
            j["sampling"] != (slot in (3, 4, 5, 7)),
            (DATASETS[ds][2] + j["batch"] - 1) // j["batch"],
            j["batch"] > 4,
        )

    return sorted(plan, key=priority)


def fresh_plan(base, plan, uuid):
    """Reserve one new group per released card, then resume it on that card."""
    directory = base / "quick"
    pin = directory / (uuid + ".json")
    if pin.is_file():
        name = read(pin)["group"]
        group = base / name
        if (group / "binding.json").is_file():
            # The five-method source can finish before the pinned v1 segment.
            pinned = [j for j in plan if key(j) == name]
            if not pinned or not completed(base, pinned):
                return [j for j in pinned if eligible(base, j, uuid)]

    def cost(j):
        (dataset,) = j["datasets"]
        rows = DATASETS[dataset][2] * (2 if dataset == "MT-Bench" else 1)
        return (rows / j["batch"], j["batch"], j["sampling"])

    return sorted(
        (
            j
            for j in plan
            if not (base / key(j) / "binding.json").exists() and eligible(base, j, uuid)
        ),
        key=cost,
    )


def fresh_pair(states, tick, now):
    return (
        len(states) == 2
        and {s["host"] for s in states} == set(PAIR)
        and all(
            len(s["gpus"]) == 8
            and int(s["time"] // FAST_PERIOD) == tick
            and -0.5 <= now - s["time"] <= 4
            for s in states
        )
    )


def queue_bound_ouro14(base, env, name):
    """Hand an existing binding to a live quick watcher. Never launch or take a GPU."""
    from paper_ouro14 import paired

    plan = {key(j): j for j in jobs(True)}
    root = base / "quick"
    if (
        HOST != "a13"
        or os.environ.get("LOOPSPEC_QUICK") != "1"
        or name not in plan
        or not split_group(plan[name])
        or any(not (base / k / "binding.json").is_file() for k in plan)
        or any((p / "pause").exists() for p in (base, root, base / SEGMENT))
        or any(read(base / ("watch-" + host) / "env.json") != env for host in PAIR)
        or not guards_live(base)
        or not guards_live(base, addendum=True)
    ):
        raise RuntimeError("Not a fully bound, guarded A13 queue")
    job = plan[name]
    with lease(base / "locks" / name) as owner:
        if not owner:
            raise RuntimeError("Already in progress")
        host, uuid, state = paired(base, job, env)
        if (
            host != HOST
            or state not in ("waiting_for_ar", "waiting_for_lcs", "base_ready")
            or (base / name / "result.json").exists()
            or not eligible(base, job, uuid)
            or (base / SEGMENT / name / "binding.json").exists()
        ):
            raise RuntimeError("No resumable original binding")
        pin = root / (uuid + ".json")
        old = read(pin)
        if old["uuid"] != uuid or old["group"] not in plan:
            raise RuntimeError("Unrecognized pin")
        if old["group"] == name:
            print("already queued", name, uuid, flush=True)
            return
        previous = base / old["group"]
        prior = plan[old["group"]]
        if (
            (base / "locks" / previous.name).exists()
            or (previous / "failed.json").exists()
            or not completed(base, [prior])
            or split_group(prior)
        ):
            raise RuntimeError("Previous quick group not settled")
        result = read(previous / "result.json")
        expected = dict(base_spec(prior), host=host, uuid=uuid, env=env)
        if (
            result["issues"]
            or result["binding"] != expected
            or read(previous / "binding.json") != expected
        ):
            raise RuntimeError("Wrong previous binding")
        archive = root / "previous" / (digest(pin.read_bytes()) + ".json")
        if not archive.exists():
            save(archive, old)
        if read(archive) != old or read(pin) != old:
            raise RuntimeError("Changed quick pin")
        save(pin, dict(group=name, uuid=uuid, time=time.time()))
        print("queued", name, host, uuid, "previous", archive, flush=True)


def guards_live(base, *, addendum=False):
    """Require the expected owner, command and scope of each local guard."""
    v2 = os.environ.get("LOOPSPEC_OURO26") == "1"
    if v2:
        from watch_claims import guard_directory

        if not addendum or HOST not in PAIR:
            return False
        base = guard_directory(base)
    scope, flag = (
        (f"add-{HOST}", b"LOOPSPEC_ADDENDUM=1")
        if addendum
        else ("quick-a13", b"LOOPSPEC_QUICK=1")
    )
    guards = (
        ("guard", "watch_claims"),
        ("reap", "reap_detokenizer") if addendum else ("interrupt", "paper_rearm"),
        ("release", "paper_release"),
    )
    if A10_EXTRA:
        scope = "add-extra-a10" if addendum else "extra-a10"
        flag = b"LOOPSPEC_A10_EXTRA=1"
        if not addendum:
            guards += (("pmon", "paper_monitor"), ("reap", "reap_detokenizer"))
    for label, script in guards:
        pid = int((base / f"{label}-{scope}.pid").read_text())
        proc = Path("/proc") / str(pid)
        flags = (proc / "environ").read_bytes().split(b"\0")
        if (
            proc.stat().st_uid != os.getuid()
            or (proc / "cmdline").read_bytes().decode().strip("\0").split("\0")
            != [sys.executable, "-u", str(HERE / (script + ".py")), "--execute"]
            or flag not in flags
            or (b"LOOPSPEC_ADDENDUM=1" in flags) != addendum
            or (b"LOOPSPEC_OURO26=1" in flags) != v2
        ):
            return False
    return True


def quick_watch(base, env):
    """A12 supplies the paired census. A13 launches only on an actual idle poll."""
    from paper_monitor import occupied

    if (
        HOST not in PAIR
        or os.environ.get("LOOPSPEC_QUICK") != "1"
        or read(base / ("watch-" + HOST) / "env.json") != env
    ):
        raise RuntimeError("Missing active paired controller")
    root = base / "quick"
    root.mkdir(exist_ok=True)
    children = {}
    plan = jobs(True)
    with (root / (HOST + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while all((base / ("watch-" + h)).is_dir() for h in PAIR) and not (
            (base / "pause").exists() or (root / "pause").exists()
        ):
            for gpu, proc in list(children.items()):
                if proc.poll() is not None:
                    print("worker exit", gpu, proc.pid, proc.returncode, flush=True)
                    del children[gpu]
            tick = int(time.time() // FAST_PERIOD) + 1
            time.sleep(max(0, tick * FAST_PERIOD + 0.03 - time.time()))
            try:
                state = inventory()
                if not state["pmon"]:
                    raw = command("nvidia-smi", "pmon", "-c", "1")
                    state["pmon"] = [
                        r.split()[:3]
                        for r in raw.splitlines()
                        if r.strip() and not r.lstrip().startswith("#")
                    ]
                devices = {str(v["index"]): u for u, v in state["gpus"].items()}
                busy = occupied("\n".join(" ".join(x) for x in state["pmon"]), devices)
                state["idle"] = [u for u in state["idle"] if u not in busy]
                state["time"] = time.time()
                mailbox(root, HOST, state)
                if HOST == "a12":
                    continue
                other = mailbox(root, "a12")
                while time.time() < tick * FAST_PERIOD + 1.85 and (
                    not other or int(other["time"] // FAST_PERIOD) < tick
                ):
                    time.sleep(0.05)
                    other = mailbox(root, "a12")
                if not other or not fresh_pair([other, state], tick, time.time()):
                    continue
                monitor = read(base / "pmon-a13.json")
                if (
                    monitor["host"] != HOST
                    or monitor["error"]
                    or not -0.5 <= time.time() - monitor["time"] < 6
                    or not guards_live(base)
                ):
                    continue
                for gpu in state["idle"]:
                    if (
                        gpu in children
                        or gpu in monitor["blocked"]
                        or (ROOT / "locks" / gpu).exists()
                        or not fresh_plan(base, plan, gpu)
                    ):
                        continue
                    proof = root / str(tick // 1800) / f"{tick}.json"
                    save(proof, [other, state])
                    with (root / f"{gpu}-{tick}.log").open("x") as log:
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                str(HERE / "dispatch.py"),
                                "main",
                                "--worker",
                                gpu,
                                "--quick",
                                "--sha",
                                env["sha"],
                                "--tick",
                                str(tick),
                            ],
                            cwd=base,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    children[gpu] = proc
                    print("dispatch", tick, gpu, proc.pid, flush=True)
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as e:
                print("skipped", tick, str(e), flush=True)
        for child in children.values():
            child.wait()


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


def poll_root(base):
    return base / "extra-a10" if A10_EXTRA else base


def paired(base, tick):
    if HOST not in PAPER_HOSTS:
        raise RuntimeError("Unapproved host")
    here = poll_root(base) / "polls" / str(tick // 360)
    state = inventory()
    if HOST == "a10":
        state["idle"] = [u for u in state["idle"] if local_device(HOST, u)]
    state["dflash2"] = [
        str(p)
        for p in (Path.home() / "models").glob("*DFlash2*")
        if (p / "config.json").is_file() and any(p.glob("*.safetensors"))
    ]
    save(here / f"{tick}-{HOST}.json", state)
    mailbox(poll_root(base), HOST, state)
    if HOST == "a10":
        if not poll_valid(HOST, [state], tick, time.time()):
            return None
        save(here / f"{tick}-{HOST}-paired.json", [state])
        print(tick, [(HOST, state["idle"])], state["dflash2"], flush=True)
        guard = base / ("pmon-extra-a10.json" if A10_EXTRA else "pmon-a10.json")
        if not guard.is_file():
            return None
        monitor = read(guard)
        if (
            monitor["host"] != HOST
            or monitor["error"]
            or not 0 <= time.time() - monitor["time"] < 8
            or (A10_EXTRA and not extra_ready(base, monitor))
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


def extra_ready(base, monitor):
    try:
        return (
            monitor["pid"] == int((base / "pmon-extra-a10.pid").read_text())
            and guards_live(base)
            and guards_live(base, addendum=True)
        )
    except (OSError, ValueError, KeyError):
        return False


def needs_v1(base, job, uuid):
    if not split_group(job) or not local_device(HOST, uuid):
        return False
    name = key(job)
    source, extra = base / name, base / SEGMENT / name
    if (
        not (source / "result.json").is_file()
        or (source / "failed.json").exists()
        or (extra / "result.json").exists()
        or (extra / "failed.json").exists()
        or (base / "locks" / name).exists()
        or (extra.parent / "locks" / name).exists()
        or (extra.parent / "pause").exists()
    ):
        return False
    binding = read(source / "binding.json")
    return (binding["host"], binding["uuid"]) == (HOST, uuid)


def eligible(base, job, uuid):
    folder = base / key(job)
    if (folder / "result.json").exists():
        return needs_v1(base, job, uuid)
    if (folder / "failed.json").exists():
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
    return all(
        (base / key(j) / "result.json").is_file()
        and (not split_group(j) or (base / SEGMENT / key(j) / "result.json").is_file())
        for j in planned
    )


def finish_watch(base, env, plan, *, v2=False):
    """Use the live controller's evidence, never issue competing device polls."""
    if v2:
        from paper_ouro26 import EXTRA, assigned, candidate

        root = EXTRA
        plan = assigned(env)
    else:
        root = base / SEGMENT
        plan = [j for j in plan if split_group(j)]
    tag = "extra-a10" if A10_EXTRA else HOST
    children = {}
    last = None
    with (root / f"finish-{tag}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while (base / ("watch-" + HOST)).is_dir() and not (base / "pause").exists():
            time.sleep(0.5)
            for gpu, proc in list(children.items()):
                if proc.poll() is not None:
                    print("worker exit", gpu, proc.pid, proc.returncode, flush=True)
                    del children[gpu]
            tick = int(time.time() // PERIOD)
            path = (
                poll_root(base)
                / "polls"
                / str(tick // 360)
                / f"{tick}-{HOST}-paired.json"
            )
            if tick == last or not path.is_file() or (root / "pause").exists():
                continue
            last = tick
            try:
                pair = read(path)
                if not poll_valid(HOST, pair, tick, time.time()):
                    continue
                if not children and completed(root if v2 else base, plan):
                    break
                state = next(s for s in pair if s["host"] == HOST)
                for gpu in state["idle"]:
                    if gpu in children or (ROOT / "locks" / gpu).exists():
                        continue
                    ready = (
                        candidate(plan, gpu)
                        if v2
                        else any(needs_v1(base, j, gpu) for j in plan)
                    )
                    if not ready or not finish_ready(base, gpu):
                        continue
                    with (root / f"{HOST}-{gpu}-{tick}.log").open("x") as log:
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                str(HERE / "dispatch.py"),
                                "main",
                                "--finish-ouro26" if v2 else "--finish-ouro14",
                                "--worker",
                                gpu,
                                "--sha",
                                env["sha"],
                                "--tick",
                                str(tick),
                            ],
                            cwd=base,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    children[gpu] = proc
                    print("dispatch", tick, gpu, proc.pid, flush=True)
            except (OSError, KeyError, ValueError):
                traceback.print_exc()
    for proc in children.values():
        proc.wait()


def finish_ready(base, gpu):
    tag = "extra-a10" if A10_EXTRA else HOST
    pmon = read(base / f"pmon-{tag}.json")
    return (
        local_device(HOST, gpu)
        and pmon["host"] == HOST
        and not pmon["error"]
        and pmon["pid"] == int((base / f"pmon-{tag}.pid").read_text())
        and -0.5 <= time.time() - pmon["time"] < 6
        and gpu not in pmon["blocked"]
        and not (base / "pause").exists()
        and not (poll_root(base) / "pause").exists()
        and guards_live(base, addendum=True)
    )


def launch(base, env, plan, uuid, quick=False, *, finish_only=False):
    if HOST == "a10" and not local_device(HOST, uuid):
        raise RuntimeError("Excluded A10 device")
    # A separate child owns both locks for the full group, including AR and
    # all methods. On failure only the original UUID can resume the ledger.
    with lease(ROOT / "locks" / uuid) as acquired:
        if not acquired or uuid not in inventory()["idle"]:
            return
        if A10_EXTRA:
            monitor = read(base / "pmon-extra-a10.json")
            if (
                monitor["host"] != HOST
                or monitor["error"]
                or uuid in monitor["blocked"]
                or not 0 <= time.time() - monitor["time"] < 8
                or not extra_ready(base, monitor)
                or (base / "pause").exists()
                or (poll_root(base) / "pause").exists()
            ):
                return
        if plan and plan[0]["stage"] == "main":
            from paper_ouro14 import supplement

            if any(needs_v1(base, j, uuid) for j in plan):
                if finish_ready(base, uuid) and supplement(
                    base, env, uuid, plan, lease, guards_live
                ):
                    aggregate(env, True)
                return
            if finish_only:
                return
        ordered = (
            fresh_plan(base, plan, uuid) if quick else ordered_plan(base, plan, uuid)
        )
        for item in ordered:
            if (base / key(item) / "result.json").exists() or not eligible(
                base, item, uuid
            ):
                continue
            name = key(item)
            folder = base / name
            with lease(base / "locks" / name) as group:
                if not group or not eligible(base, item, uuid):
                    continue
                if quick:
                    from paper_release import adopt_descendants, finish_attempt

                    if (
                        HOST != "a13"
                        or not guards_live(base)
                        or uuid not in inventory()["idle"]
                        or (base / "pause").exists()
                        or (base / "quick" / "pause").exists()
                    ):
                        return
                    adopted = adopt_descendants()
                    save(
                        base / "quick" / (uuid + ".json"),
                        {"group": name, "uuid": uuid, "time": time.time()},
                    )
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
                    print(
                        "source complete" if split_group(item) else "group complete",
                        name,
                        len(result["issues"]),
                        flush=True,
                    )
                except Exception:
                    if quick and adopted:
                        finish_attempt(folder, uuid)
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
            # Preserve the UUID lease across the two evidence trees, but release
            # the source lock first. A preemption can resume only the missing work.
            if (
                split_group(item)
                and needs_v1(base, item, uuid)
                and finish_ready(base, uuid)
            ):
                if supplement(base, env, uuid, [item], lease, guards_live):
                    aggregate(env, True)
            return


def watch(args):
    if args.finish_ouro26 != (os.environ.get("LOOPSPEC_OURO26") == "1") or (
        args.finish_ouro26
        and (
            args.mode != "main"
            or args.finish_ouro14
            or args.quick
            or args.retry
            or args.queue_ouro14
            or HOST not in PAIR
            or not args.sha
            or os.environ.get("LOOPSPEC_ADDENDUM") != "1"
        )
    ):
        raise RuntimeError("v2 requires the dedicated paired paper controller")
    if args.queue_ouro14 is not None and (
        args.mode != "main"
        or HOST != "a13"
        or not args.quick
        or args.worker
        or args.retry
        or args.finish_ouro14
        or not args.sha
    ):
        raise RuntimeError("Queueing requires main --quick on A13")
    if args.finish_ouro14 and (
        args.mode != "main"
        or args.quick
        or args.retry
        or os.environ.get("LOOPSPEC_ADDENDUM") != "1"
    ):
        raise RuntimeError("Only a guarded paper controller can finish Ouro-1.4B")
    if A10_EXTRA and (HOST != "a10" or args.mode != "main" or args.quick):
        raise RuntimeError("Extra A10 leases require the active main run")
    if args.mode == "matrix":
        csv_file(HERE / "matrix-status.csv", list(matrix()))
        return
    main = args.mode == "main"
    if args.quick and (not main or HOST not in PAIR or args.retry):
        raise RuntimeError("Quick dispatch requires the active pair")
    if HOST == "a10" and args.mode not in ("main", "audit", "dry"):
        raise RuntimeError("A10 admission is limited to the paper run")
    if args.worker:
        if not args.sha or not args.tick or HOST not in PAPER_HOSTS:
            raise RuntimeError("No paired controller")
        base = run_root(args.sha, main)
        env = read(base / ("watch-" + HOST) / "env.json")
        if args.quick:
            pair = read(base / "quick" / str(args.tick // 1800) / f"{args.tick}.json")
            valid = (
                HOST == "a13"
                and os.environ.get("LOOPSPEC_QUICK") == "1"
                and fresh_pair(pair, args.tick, time.time())
            )
        else:
            pair = read(
                poll_root(base)
                / "polls"
                / str(args.tick // 360)
                / f"{args.tick}-{HOST}-paired.json"
            )
            valid = poll_valid(HOST, pair, args.tick, time.time())
        if not valid or not any(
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
        if HOST == "a10" or args.quick or args.finish_ouro14 or args.finish_ouro26:
            if read(base / "approval.json") != gate:
                raise RuntimeError("Existing approval required")
            if A10_EXTRA and read(base / "watch-a10" / "env.json") != env:
                raise RuntimeError("Original A10 environment changed")
            if args.quick and not args.worker:
                if args.queue_ouro14 is not None:
                    return queue_bound_ouro14(base, env, args.queue_ouro14)
                return quick_watch(base, env)
            if args.finish_ouro26 and args.worker:
                from paper_ouro26 import run_one

                return run_one(env, args.worker, lease, finish_ready)
            if (args.finish_ouro14 or args.finish_ouro26) and not args.worker:
                if read(base / ("watch-" + HOST) / "env.json") != env:
                    raise RuntimeError("Original environment changed")
                return finish_watch(base, env, jobs(True), v2=args.finish_ouro26)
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
        launch(base, env, plan, args.worker, args.quick, finish_only=args.finish_ouro14)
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
    watch_dir = poll_root(base) / ("watch-" + HOST)
    with lease(watch_dir) as acquired:
        if not acquired:
            raise RuntimeError("Existing watcher, do not replace")
        save(watch_dir / "env.json", env)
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
            if A10_EXTRA and (
                (poll_root(base) / "pause").exists()
                or not (base / "watch-a10").is_dir()
            ):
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
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--finish-ouro14", action="store_true")
    parser.add_argument("--finish-ouro26", action="store_true")
    parser.add_argument("--queue-ouro14", metavar="BOUND_GROUP")
    parser.add_argument("--retry")
    parser.add_argument("--tick", type=int)
    parser.add_argument("--sha")
    watch(parser.parse_args())
