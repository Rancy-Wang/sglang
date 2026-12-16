"""Untimed diagnostics and CUDA event measurements. Never a paper settlement."""

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import threading
import time
from contextlib import contextmanager
import subprocess

import bench
from campaign import HERE, jobs, key, read
from dispatch import lease, mailbox
from paper_ouro14 import checksum
from paper_ouro26 import verify_export
from prompts import MODELS, ROOT, save
from safety import HOST, REPO, fast_env, inventory, run_root, identity, command
from watch_claims import A10_CARDS, PAPER, SHA

HOSTS = ("a10", "a12", "a13")


def current():
    if (
        HOST not in HOSTS
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or Path.cwd() != REPO
    ):
        raise RuntimeError("Only verified CPU controllers can dispatch")
    env = identity()
    old = read(PAPER / "approval.json")["env"]
    if (
        env["sha"] == SHA
        or env["python"] != old["python"]
        or env["versions"] != old["versions"]
        or HERE.parents[3] != REPO
    ):
        raise ValueError("Expected new runtime and original venv")
    if read(PAPER / ("watch-" + HOST) / "env.json") != old:
        raise ValueError("Original campaign changed")
    return env


def idle(index):
    # The same NFS lease as the original controllers and pmon vetoes.
    if HOST not in HOSTS or not 0 <= index < 8:
        raise ValueError("Unsupported host")
    if HOST in ("a12", "a13"):
        pair = [mailbox(PAPER / "quick", h) for h in ("a12", "a13")]
        if (
            any(
                len(s["gpus"]) != 8 or not -1 <= time.time() - s["time"] < 8
                for s in pair
            )
            or abs(pair[0]["time"] - pair[1]["time"]) > 4
        ):
            return None
    data = inventory()
    (uuid,) = [u for u, g in data["gpus"].items() if g["index"] == index]
    if HOST == "a10" and uuid != A10_CARDS[index]:
        raise ValueError("A10 UUID changed")
    tag = "extra-a10" if HOST == "a10" and index >= 4 else HOST
    m = read(PAPER / ("pmon-" + tag + ".json"))
    if (
        m["host"] != HOST
        or m["error"]
        or not -1 <= time.time() - m["time"] < 7
        or uuid in m["blocked"]
        or uuid not in data["idle"]
        or (PAPER / "pause").exists()
    ):
        return None
    return uuid


def precheck(folder, env, index, uuid):
    if identity(verified=env) != env or idle(index) != uuid:
        raise RuntimeError("Card or runtime changed")
    save(
        folder / "preflight.json",
        dict(
            uuid=uuid,
            env=env,
            memory=command("free", "-h"),
            processes=command(
                "ps", "-eo", "user,pid,comm,%cpu,%mem", "--sort=-%cpu"
            ).splitlines()[:16],
            listeners=command("ss", "-ltnH"),
            disk=command("df", "-h", str(folder)),
            **inventory(),
        ),
    )
    if uuid not in read(folder / "preflight.json")["idle"]:
        raise RuntimeError("Lost idle check")


@contextmanager
def protect(folder, uuid, index):
    """Interrupt this foreground benchmark only. Never signal another GPU client."""
    stop = threading.Event()

    def watch():
        while not stop.wait(0.6):
            try:
                path = folder / "launch.json"
                pid = read(path)["pid"] if path.exists() else None
                apps = command(
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader,nounits",
                )
                clients = {
                    int(r.split(",")[1])
                    for r in apps.splitlines()
                    if r.split(",")[0] == uuid
                }
                pmon = command("nvidia-smi", "pmon", "-c", "1", "-i", str(index))
                rows = [
                    r.split()
                    for r in pmon.splitlines()
                    if r.strip() and not r.lstrip().startswith("#")
                ]
                if not rows or any(r[0] != str(index) for r in rows):
                    raise ValueError("No pmon evidence")
                clients.update(int(r[1]) for r in rows if r[1] != "-")
                other = []
                for client in clients:
                    try:
                        if (
                            pid is None
                            or os.getpgid(client) != pid
                            or (Path("/proc") / str(client)).stat().st_uid
                            != os.getuid()
                        ):
                            other.append(client)
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                if not other:
                    continue
                reason = dict(contested=other)
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                subprocess.SubprocessError,
            ) as exc:
                reason = dict(inventory_error=str(exc))
            if not stop.is_set():
                save(
                    folder / f"yield-{time.time_ns()}.json",
                    dict(time=time.time(), uuid=uuid, **reason),
                )
                os.kill(os.getpid(), signal.SIGINT)
            return

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(6)


def cycle_ms(row):
    cycles = max(int(x["meta"].get("spec_verify_ct") or 0) for x in row["raw"])
    return 1000 * row["unaligned_decode_s"] / cycles if cycles else None


def contexts(cases, job):
    size = max(len(row["input_ids"]) for case in cases for row in case["rows"])
    if job["datasets"] == ["MT-Bench"]:
        size = max(size, 2048)
    return max(512, ((size + job["limit"] + 127) // 64) * 64), size


def timings(folder, first, last, batch, stages, *, full=True):
    groups = {}
    counts = {}
    text = next(folder.glob("server-*.log")).read_text(errors="replace")[first:last]
    for line in text.splitlines():
        if "LCS_GPU_PROFILE " not in line:
            continue
        event = json.loads(line.split("LCS_GPU_PROFILE ", 1)[1])
        if event["batch"] == batch and (not full or event["active_rows"] == batch):
            count = event["active_rows"]
            counts[count] = counts.get(count, 0) + 1
            stage = (
                str(event["phase"]) if event["graph"] != "HybridTailGraph" else "tail"
            )
            groups.setdefault(stage, []).append(event["ms"])
    med = {
        k: {name: statistics.median(e[name] for e in events) for name in events[0]}
        for k, events in groups.items()
    }
    if not all(str(i) in med for i in range(stages)):
        raise ValueError(("No complete fixed-phase CUDA capture", med.keys()))
    return dict(
        active_phase_counts=counts,
        samples={p: len(v) for p, v in groups.items()},
        phases=med,
        replay_sum_ms=sum(m["replay"] for m in med.values()),
    )


def diagnose(env, index, spec, method, n):
    version = env["sha"]
    if method == "lcsh-dflash2":
        if spec["model"] == MODELS[0]:
            verify_export(targets=True)
        else:
            raise ValueError("No Ouro-1.4B LCSH or R32 LCSH retest")
    src = PAPER / key(spec) / "full"
    old = read(src / "job.json")
    if checksum(src / "cases.json") != old["input_sha256"] or not spec["sampling"]:
        raise ValueError("Input drift")
    cases = read(src / "cases.json")
    uuid = idle(index)
    if not uuid:
        raise RuntimeError("No empty card")
    with lease(ROOT / "locks" / uuid) as acquired:
        if not acquired or idle(index) != uuid:
            raise RuntimeError("Card in use")
        folder = (
            run_root(version, True)
            / "diagnostics"
            / key(spec)
            / method
            / (HOST + f"-{index}-{time.time_ns()}")
        )
        folder.mkdir(parents=True)
        job = dict(
            old, env=env, host=HOST, uuid=uuid, stage="sampling-check", methods=[method]
        )
        save(folder / "job.json", job)
        print("trial", folder, uuid, flush=True)
        precheck(folder, env, index, uuid)
        os.environ.update(fast_env(uuid))
        cap, calibration = contexts(cases, job)
        results = []
        with (
            protect(folder, uuid, index),
            bench.server(
                folder,
                job,
                method,
                cap,
                calibration,
                sampling_v2=method == "lcsh-dflash2",
                profile_sampling=True,
            ) as run,
        ):

            def offset():
                return len(
                    next(folder.glob("server-*.log")).read_text(errors="replace")
                )

            ids = [r["input_ids"] for r in cases[0]["rows"]]
            begin = offset()
            run(ids, 32, set())
            first = offset()
            stages = 4 if spec["model"] in MODELS[:2] else 8
            warm = timings(folder, begin, first, job["batch"], stages)
            for i, case in enumerate(cases[:n]):
                stops = set(case["stops"])
                prompts = [r["input_ids"] for r in case["rows"]]
                data = run(prompts, job["limit"], stops)
                bench.validate(data, prompts, stops, job["limit"])
                save(folder / f"batch-{i}.json", data)
                prev = src / method / f"{i}-0-0.json"
                ms = cycle_ms(data)
                results.append(
                    dict(
                        ms=ms,
                        active=data["active_row_cycles"],
                        tokens=data["decode_tokens"],
                        old_ms=cycle_ms(read(prev))
                        if prev.is_file() and (old["host"], old["uuid"]) == (HOST, uuid)
                        else None,
                    )
                )
                print("batch", i, results[-1], flush=True)
            last = offset()
            audit = run([ids[0]], 32, set(cases[0]["stops"]), audit_sampling=True)
            save(folder / "audit.json", audit)
            rid = audit["raw"][0]["rid"]
            trace = [
                json.loads(line)
                for line in (folder / "sampling.nucleus.jsonl").read_text().splitlines()
            ]
            events = [r for r in trace if r["source"] == "lcs" and r["rid"] == rid]
            if (
                not events
                or len(events) != audit["decode_tokens"]
                or any(row["support"] < 1 for row in events)
            ):
                raise ValueError(
                    ("nucleus_audit incomplete", len(events), audit["decode_tokens"])
                )
            profile = timings(
                folder,
                first,
                last,
                job["batch"],
                stages,
                full=False,
            )
            summary = dict(
                diagnostic_only=True,
                env=env,
                host=HOST,
                uuid=uuid,
                model=job["model"],
                batch=job["batch"],
                method=method,
                input_hash=old["input_sha256"],
                cases=results,
                full_active_warmup=warm,
                nucleus_exact=len(events),
                **profile,
            )
            print("validated", json.dumps(summary), flush=True)
        save(folder / "result.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("model", type=int, choices=range(4))
    parser.add_argument("batch", type=int, choices=[8, 16])
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument(
        "--dataset", default="MATH-500", choices=("MATH-500", "HumanEval")
    )
    parser.add_argument("--cases", type=int, default=3)
    args = parser.parse_args()
    (spec,) = [
        j
        for j in jobs(True)
        if j["model"] == MODELS[args.model]
        and j["sampling"]
        and j["batch"] == args.batch
        and j["datasets"] == [args.dataset]
    ]
    diagnose(
        current(),
        args.index,
        spec,
        "lcsh-dflash2" if args.hybrid else "lcs",
        args.cases,
    )
