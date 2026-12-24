"""Finish the Dory 2K incremental track on its remaining A12 cards."""

import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import protocol as p
from protocol import HOST, legacy, m, read, require


def export(root):
    all_jobs = p.matrix()
    settled = legacy.names(root / "settled")
    exclusions = legacy.export_exclusions(root, all_jobs, settled)
    jobs = m.active_jobs(all_jobs)
    bindings = {
        k: read(root / "bindings" / (k + ".json"))
        for k in legacy.names(root / "bindings") & jobs.keys()
    }
    points = {
        k: read(root / "points" / (k + ".json"))
        for k in sorted(legacy.point_names(root, jobs))
    }
    status, summary = [], []
    for key, job in jobs.items():
        card = bindings.get(key, {})
        if card:
            require(card == p.bind(root, job, card), "binding drift")
        for segment in job["segments"]:
            for method in p.METHODS:
                pt = points.get(f"{key}.{segment}.{method}")
                if pt:
                    ar = points[f"{key}.{segment}.ar"]
                    require(
                        card
                        and pt["status"] == "complete"
                        and pt["num_retractions"] == 0
                        and all(
                            pt[x] == card[x]
                            for x in (
                                "host",
                                "uuid",
                                "index",
                                "runtime_sha",
                                "manifest_sha256",
                                "key",
                            )
                        )
                        and (pt["segment"], pt["method"]) == (segment, method)
                        and pt["draft_sha256"]
                        == (None if method == "ar" else p.DRAFT_SHA)
                        and pt["input_hash"] == ar["input_hash"]
                        and pt["ar_whole_decode_tok_s"] == ar["whole_decode_tok_s"],
                        ("point drift", key, segment, method),
                    )
                state = pt["status"] if pt else ("bound" if card else "queued")
                status.append(
                    {
                        "key": key,
                        "segment": segment,
                        "method": method,
                        "status": state,
                        "host": card.get("host"),
                        "uuid": card.get("uuid"),
                        "index": card.get("index"),
                        "actual_batch": job["segments"][segment][2],
                        "runtime_sha": p.revision(root),
                        "draft_sha256": p.DRAFT_SHA
                        if method in p.DRAFT_METHODS
                        else None,
                    }
                )
                if pt and state == "complete":
                    summary.append(pt)
    legacy.csv_out(root / "matrix-status.csv", status)
    legacy.csv_out(root / "method-points.csv", list(points.values()))
    legacy.csv_out(root / "main-summary.csv", summary)
    state = {
        **exclusions,
        "runtime_sha": p.revision(root),
        "baseline_sha": p.BASE_SHA,
        "driver_sha": m.DRIVER_SHA,
        "bound_units_by_host": dict(Counter(b["host"] for b in bindings.values())),
        "settled_units": len(settled & jobs.keys()),
        "units": len(jobs),
        "method_segments": len(summary),
        "expected_method_segments": len(status),
        "physical_points": dict(Counter(x["status"] for x in status)),
        "time": time.time(),
    }
    m.save(root / "status.json", state)
    print("summary", state, flush=True)


def spawn(root, card, fd):
    folder = root / "runs" / HOST / f"gpu-{card['index']}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{time.time_ns()}.log"
    with log.open("x") as f:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(p.HERE / "runner.py"),
                str(card["index"]),
                card["uuid"],
            ],
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(fd,),
        )
    print("start", HOST, card["index"], card["uuid"], proc.pid, log, flush=True)
    return proc, card["uuid"], str(log)


def control(root):
    jobs = m.active_jobs(p.manifest(root)["jobs"])
    bindings = legacy.resume_bindings(root, jobs, {1, 5})
    require(
        all(
            (root / "gates" / str(i) / "pass.json").is_file()
            for i in range(len(p.GATES))
        ),
        "missing prior gates",
    )
    p.environment(root)
    pool = ThreadPoolExecutor(max_workers=8)
    children, cooldown = {}, {}
    failures = Counter()
    last = None
    while True:
        try:
            now = time.time()
            for i, (proc, uuid, log) in list(children.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del children[i]
                print("exit", HOST, i, uuid, rc, log, flush=True)
                if rc:
                    failures[i] += int(rc != 75)
                    cooldown[i] = now + (
                        1 if rc == 75 else min(120, 5 * 2 ** min(failures[i], 5))
                    )
                else:
                    failures[i] = 0
                    cooldown[i] = now + 1
            settled = legacy.names(root / "settled") & jobs.keys()
            pending = {b["index"] for k, b in bindings.items() if k not in settled}
            primary, active = legacy.workers(p.BASE, HOST)
            if not (root / "pause").exists() and len(settled) < len(jobs):
                free = [
                    i
                    for i in pending
                    if i not in children
                    and i not in active
                    and i not in primary
                    and cooldown.get(i, 0) <= now
                ]
                for card in pool.map(legacy.admit, free):
                    if not card:
                        continue
                    if p.primary_busy(HOST, card["index"]):
                        continue
                    key = legacy.choose(jobs, bindings, settled, card, set())
                    if key not in bindings:
                        continue
                    try:
                        with legacy.reservation(p.BASE, card) as fd:
                            if not legacy.still_pending(root, bindings[key]):
                                continue
                            children[card["index"]] = spawn(root, card, fd)
                    except BlockingIOError:
                        continue
            active.update(
                {
                    i: {"pid": proc.pid, "uuid": uuid, "log": log}
                    for i, (proc, uuid, log) in children.items()
                }
            )
            m.save(
                root / f"heartbeat-{HOST}.json",
                {
                    "time": time.time(),
                    "pid": os.getpid(),
                    "runtime_sha": p.revision(root),
                    "driver_sha": m.DRIVER_SHA,
                    "active": active,
                    "pending_indices": sorted(pending),
                    "units": len(jobs),
                    "excluded_datasets": sorted(m.EXCLUDED_DATASETS),
                    "settled": len(settled),
                    "primary": primary,
                    "gates": [
                        i
                        for i in range(len(p.GATES))
                        if (root / "gates" / str(i) / "pass.json").exists()
                    ],
                },
            )
            done = len(settled) == len(jobs) and not active
            if HOST == "a12" or done:
                stamp = (len(settled), len(legacy.point_names(root, jobs)))
                if last != stamp or done:
                    with legacy.exclusive(root / "locks/export.lock"):
                        export(root)
                    last = stamp
            if done:
                break
        except (OSError, ValueError, subprocess.SubprocessError):
            traceback.print_exc()
        time.sleep(1)


def main():
    root = p.workspace()
    action = sys.argv[1]
    if action == "prepare":
        p.prepare(root)
    elif action == "control":
        with legacy.exclusive(root / "locks" / (HOST + ".lock")):
            control(root)
    elif action == "export":
        with legacy.exclusive(root / "locks/export.lock"):
            export(root)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
