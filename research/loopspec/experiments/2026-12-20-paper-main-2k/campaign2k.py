"""Start one controller per approved host. Shared immutable NFS bindings."""

import csv
import fcntl
import os
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import matrix2k as m
from matrix2k import read, require, save
from measure2k import GATES, reduce_rows


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def csv_out(path, rows):
    tmp = path.with_suffix(f".{m.HOST}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as f:
        cols = dict.fromkeys(k for row in rows for k in row)
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def choose(jobs, bindings, settled, card, skip):
    """Never take a BBH unit while another dataset is outstanding anywhere."""
    before = any(k not in settled and j["dataset"] != "BBH" for k, j in jobs.items())
    for key, job in jobs.items():
        if key in settled or key in skip:
            continue
        if before and job["dataset"] == "BBH":
            break
        bound = bindings.get(key)
        if bound is None or all(bound[k] == card[k] for k in ("host", "index", "uuid")):
            return key


def names(path):
    return {p.stem for p in path.glob("*.json") if not p.name.startswith(".")}


def admit(i):
    try:
        return m.devices.inventory(i)
    except BlockingIOError:
        return None
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print("inventory unavailable", i, repr(exc), flush=True)
        return None


def group_bbh(parts):
    """Only merge a complete exact partition. Keep shard-level UUIDs in points."""
    parts = sorted(parts, key=lambda x: x["start"])
    require(
        len(parts) == m.SHARDS and parts[0]["start"] == 0 and parts[-1]["end"] == 6511,
        "shard count",
    )
    for i, r in enumerate(parts):
        require(
            (r["start"], r["end"]) == (6511 * i // m.SHARDS, 6511 * (i + 1) // m.SHARDS)
            and r["end"] - r["start"] == r["requests"] == r["samples"]
            and all(
                r[k] == parts[0][k]
                for k in (
                    "group",
                    "runtime_sha",
                    "method",
                    "mode",
                    "draft_sha256",
                    "manifest_sha256",
                )
            )
            and r["num_retractions"] == 0
            and r["status"] == "complete",
            "BBH hole/overlap or mixed protocol",
        )
    out = {
        k: parts[0][k]
        for k in (
            "runtime_sha",
            "manifest_sha256",
            "model",
            "dataset",
            "group",
            "mode",
            "batch",
            "actual_batch",
            "method",
            "segment",
            "draft_sha256",
            "status",
            "clock",
            "max_new_tokens",
        )
    }
    out.update(
        key=out["group"],
        samples=6511,
        requests=6511,
        num_retractions=0,
        start=0,
        end=6511,
        shard_devices="|".join(r["host"] + "/" + r["uuid"] for r in parts),
        input_hash=m.digest([r["input_hash"] for r in parts]),
        raw_hash=m.digest([r["raw_hash"] for r in parts]),
    )
    for k in ("first_diffs", "stop_diffs"):
        out[k] = sum(r[k] for r in parts) if out["mode"] == "greedy" else None
    out.update(
        {
            k: v
            for k, v in reduce_rows(parts).items()
            if not k.endswith(("_min", "_max", "_median"))
        }
    )
    return out


def export(root, jobs):
    points = {
        name: read(root / "points" / (name + ".json"))
        for name in names(root / "points")
    }
    settled = names(root / "settled")
    status, summary, shards = [], [], defaultdict(list)
    for key, job in jobs.items():
        p = root / "bindings" / (key + ".json")
        bind = read(p) if p.exists() else {}
        if bind:
            require(bind == m.bind(root, job, bind), key)
        for seg in job["segments"]:
            for method in m.methods(job["model"]):
                point = points.get(f"{key}.{seg}.{method}")
                state = point["status"] if point else ("bound" if bind else "queued")
                status.append(
                    {
                        "key": key,
                        "segment": seg,
                        "method": method,
                        "status": state,
                        "host": bind.get("host"),
                        "uuid": bind.get("uuid"),
                        "index": bind.get("index"),
                        "actual_batch": job["segments"][seg][2],
                        "runtime_sha": root.name,
                        "draft_sha256": m.DRAFTS[job["model"]]
                        if method in m.EXTRA
                        else None,
                    }
                )
                if state != "complete":
                    continue
                require(
                    all(point[k] == v for k, v in bind.items() if k != "segments")
                    and bind
                    and point["method"] == method
                    and point["segment"] == seg,
                    key,
                )
                if job["dataset"] != "BBH":
                    summary.append(point)
                else:
                    shards[job["group"], method].append(point)
    for (group, method), rows in shards.items():
        if len(rows) != m.SHARDS:
            continue
        ar = shards[group, "ar"]
        require(
            len(ar) == m.SHARDS
            and [(r["key"], r["uuid"], r["host"], r["input_hash"]) for r in rows]
            == [(r["key"], r["uuid"], r["host"], r["input_hash"]) for r in ar],
            "unpaired shards",
        )
        row = group_bbh(rows)
        baseline = group_bbh(ar)["whole_decode_tok_s"]
        row.update(
            ar_whole_decode_tok_s=baseline,
            same_gpu_speedup=row["whole_decode_tok_s"] / baseline,
        )
        summary.append(row)
    csv_out(root / "matrix-status.csv", status)
    csv_out(root / "method-points.csv", list(points.values()))
    csv_out(root / "main-summary.csv", summary)
    state = {
        "runtime_sha": root.name,
        "settled_units": len(settled),
        "units": len(jobs),
        "method_segments": len(summary),
        "expected_method_segments": 722,
        "physical_points": dict(Counter(x["status"] for x in status)),
        "time": time.time(),
    }
    save(root / "status.json", state)
    print("summary", state, flush=True)


def gates(root):
    for i, (model, method, b, mode) in enumerate(GATES):
        check = read(root / "gates" / str(i) / "pass.json")
        job = check["binding"]
        require(
            job == m.bind(root, m.matrix()[job["key"]], job)
            and (job["model"], check["method"], job["batch"], job["mode"])
            == (model, method, b, mode)
            and check["num_retractions"] == 0
            and check["draft_sha256"]
            == (m.DRAFTS[model] if method in m.EXTRA else None),
            "gate mismatch",
        )
        if b == 16 and method == "lcsh-dflash2":
            require(
                check["output_tokens"] == 32768
                and check["decode_peak_running"] == 16
                and check["live_B_seconds"] > 0,
                "missing saturation evidence",
            )


def spawn(root, job):
    folder = root / "runs" / job["key"]
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{time.time_ns()}.log"
    with log.open("x") as f:
        p = subprocess.Popen(
            [sys.executable, "-u", str(m.HERE / "measure2k.py"), "worker", job["key"]],
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(
        "start", m.HOST, job["index"], job["uuid"], job["key"], p.pid, log, flush=True
    )
    return p, job["key"], str(log)


def control(root):
    m.environment(root)
    jobs = m.matrix()
    m.manifest(root)
    gates(root)
    host = m.HOST
    pool = ThreadPoolExecutor(max_workers=8)
    children, bindings, cooldown = {}, {}, {}
    failures = Counter()
    last = None
    while True:
        try:
            now = time.time()
            for i, (p, key, log) in list(children.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del children[i]
                print("exit", key, rc, log, flush=True)
                if rc:
                    failures[key] += int(rc != 75)
                    cooldown[key] = now + (
                        10 if rc == 75 else min(1800, 30 * 2 ** min(failures[key], 6))
                    )
                    save(
                        root / "retry" / (key + ".json"),
                        {"log": log, "status": rc, "retry": cooldown[key], "time": now},
                    )
            settled = names(root / "settled")
            for k in names(root / "bindings") - bindings.keys():
                bindings[k] = read(root / "bindings" / (k + ".json"))
            if not (root / "pause").exists():
                free = [i for i in m.CARDS[host] if i not in children]
                for card in pool.map(admit, free):
                    if not card:
                        continue
                    skip = {k for k, t in cooldown.items() if t > now} | {
                        k for _, k, _ in children.values()
                    }
                    while key := choose(jobs, bindings, settled, card, skip):
                        if key not in bindings:
                            path = root / "bindings" / (key + ".json")
                            proposed = m.bind(root, jobs[key], card)
                            if not m.claim(path, proposed):
                                bindings[key] = read(path)
                                continue
                            bindings[key] = proposed
                        children[card["index"]] = spawn(root, bindings[key])
                        break
            save(
                root / f"heartbeat-{host}.json",
                {
                    "time": time.time(),
                    "pid": os.getpid(),
                    "runtime_sha": root.name,
                    "active": {
                        i: {"pid": p.pid, "key": k, "log": log}
                        for i, (p, k, log) in children.items()
                    },
                    "settled": len(settled),
                },
            )
            done = len(settled) == len(jobs) and not children
            if host == "a12" or done:
                stamp = (len(bindings), len(settled), len(names(root / "points")))
                if last != stamp or done:
                    with exclusive(root / "locks/export.lock"):
                        export(root, jobs)
                    last = stamp
            if done:
                break
        except (OSError, ValueError, subprocess.SubprocessError):
            traceback.print_exc()
        time.sleep(6)


def main():
    root = m.checkout()
    action = sys.argv[1]
    if action == "prepare":
        m.prepare(root)
    elif action == "control":
        with exclusive(root / "locks" / (m.HOST + ".lock")):
            control(root)
    elif action == "export":
        with exclusive(root / "locks/export.lock"):
            export(root, m.matrix())
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
