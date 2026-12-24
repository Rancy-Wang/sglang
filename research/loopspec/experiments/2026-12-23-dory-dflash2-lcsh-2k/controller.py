"""Multi-host controller for Dory 1.0-4B DFlash2 + LCSH 2K main table."""

import os
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import protocol as p
from protocol import HOST, legacy, m, read, require


def merge_bbh(keys, points, method):
    if not all(f"{k}.full.{method}" in points for k in keys):
        return None
    rows = [points[f"{k}.full.{method}"] for k in keys]
    ars = [points[f"{k}.full.ar"] for k in keys]
    require(
        [(r["key"], r["host"], r["uuid"], r["input_hash"]) for r in rows]
        == [(r["key"], r["host"], r["uuid"], r["input_hash"]) for r in ars],
        "BBH unpaired",
    )
    out = legacy.group_bbh(rows)
    rate = legacy.group_bbh(ars)["whole_decode_tok_s"]
    out.update(
        ar_whole_decode_tok_s=rate, same_gpu_speedup=out["whole_decode_tok_s"] / rate
    )
    return out


def export(root):
    jobs = p.matrix()
    bindings = {
        k: read(root / "bindings" / (k + ".json"))
        for k in legacy.names(root / "bindings")
    }
    points = {
        k: read(root / "points" / (k + ".json")) for k in legacy.names(root / "points")
    }
    status, summary, shards = [], [], defaultdict(list)
    for key, job in jobs.items():
        card = bindings.get(key, {})
        if card:
            require(card == p.bind(root, job, card), "binding drift")
        if job["dataset"] == "BBH":
            shards.setdefault(job["group"], []).append(key)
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
                if pt and state == "complete" and job["dataset"] != "BBH":
                    summary.append(pt)
    for group, keys in sorted(shards.items()):
        for method in p.METHODS:
            row = merge_bbh(keys, points, method)
            if row is not None:
                summary.append(row)
    legacy.csv_out(root / "matrix-status.csv", status)
    legacy.csv_out(root / "method-points.csv", list(points.values()))
    legacy.csv_out(root / "main-summary.csv", summary)
    state = {
        "runtime_sha": p.revision(root),
        "baseline_sha": p.BASE_SHA,
        "driver_sha": m.DRIVER_SHA,
        "bound_units_by_host": dict(Counter(b["host"] for b in bindings.values())),
        "settled_units": len(legacy.names(root / "settled")),
        "units": len(jobs),
        "method_segments": len(summary),
        "expected_method_segments": len(
            {(j["group"], seg) for j in jobs.values() for seg in j["segments"]}
        )
        * len(p.METHODS),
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


def can_dispatch(root, card, settled):
    """No repeated Python workers on an idle GPU waiting for the last gate/shard."""
    missing = [
        i
        for i in range(len(p.GATES))
        if not (root / "gates" / str(i) / "pass.json").exists()
    ]
    for i in missing:
        if i == 1 and 0 in missing:
            continue
        try:
            with legacy.exclusive(root / "gates" / str(i) / "probe.lock"):
                return True
        except BlockingIOError:
            continue
    if missing:
        return False
    for key in p.matrix().keys() - settled:
        assignment = root / "bindings" / (key + ".json")
        if not assignment.exists() or read(assignment)["uuid"] == card["uuid"]:
            return True
    return False


def control(root):
    p.environment(root)
    p.manifest(root)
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
            settled = legacy.names(root / "settled")
            primary, active = legacy.workers(p.BASE, HOST)
            if not (root / "pause").exists() and len(settled) < len(p.matrix()):
                free = [
                    i
                    for i in p.CARDS[HOST]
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
                    if not can_dispatch(root, card, settled):
                        continue
                    try:
                        with legacy.reservation(p.BASE, card) as fd:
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
                    "settled": len(settled),
                    "primary": primary,
                    "gates": [
                        i
                        for i in range(len(p.GATES))
                        if (root / "gates" / str(i) / "pass.json").exists()
                    ],
                },
            )
            done = len(settled) == len(p.matrix()) and not active
            if HOST == "a12" or done:
                stamp = (
                    len(legacy.names(root / "bindings")),
                    len(settled),
                    len(legacy.names(root / "points")),
                )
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
