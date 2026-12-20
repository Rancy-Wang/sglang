"""Observe both queues, run one guarded child per free card, export separately."""

import csv
import os
import subprocess
import sys
import time
import traceback

import protocol as p
import runner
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
    return p.annotate(out)


def comparison(summary):
    lookup = {(r["group"], r["segment"], r["method"]): r for r in summary}
    path = p.BASE / "main-summary.csv"
    with path.open() as f:
        previous = [r for r in csv.DictReader(f) if r["status"] == "complete"]
    require(
        all(
            r["runtime_sha"] == p.BASE_SHA and r["manifest_sha256"] == p.BASE_HASH
            for r in previous
        ),
        "foreign base summary",
    )
    base = {(r["group"], r["segment"], r["method"]): r for r in previous}
    out = []
    for j in m.matrix().values():
        if j["dataset"] == "BBH" and not j["key"].endswith("-s00"):
            continue
        for segment in j["segments"]:
            group = j["group"]
            row = {"group": group, "segment": segment, "baseline_sha": p.BASE_SHA}
            for method in m.methods(j["model"]):
                old = base.get((group, segment, method), {})
                row[f"base_{method}_tok_s"] = old.get("whole_decode_tok_s")
                row[f"base_{method}_vs_own_ar"] = old.get("same_gpu_speedup")
            new = lookup.get((group, segment, "loopcache"), {})
            ar = lookup.get((group, segment, "ar"), {})
            row.update(
                loopcache_status="N/A (unsupported model)"
                if j["model"] not in p.MODELS
                else "N/A (greedy-only)"
                if j["mode"] != "greedy"
                else "complete"
                if new
                else "pending",
                paired_ar_tok_s=ar.get("whole_decode_tok_s"),
                loopcache_tok_s=new.get("whole_decode_tok_s"),
                loopcache_vs_own_ar=new.get("same_gpu_speedup"),
                gamma_per_tick=new.get("gamma_per_tick"),
                depth_equivalent_gamma=new.get("depth_equivalent_gamma"),
            )
            out.append(row)
    require(len(out) == 190, "comparison shape")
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
    status, summary, shards = [], [], {}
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
                    require(
                        card
                        and all(pt[k] == v for k, v in card.items() if k != "segments")
                        and pt["method"] == method
                        and pt["segment"] == segment
                        and pt["status"] == "complete"
                        and pt["num_retractions"] == 0,
                        key,
                    )
                    if job["dataset"] != "BBH":
                        summary.append(pt)
                status.append(
                    {
                        "key": key,
                        "segment": segment,
                        "method": method,
                        "status": "complete" if pt else "bound" if card else "queued",
                        "host": card.get("host"),
                        "index": card.get("index"),
                        "uuid": card.get("uuid"),
                        "runtime_sha": p.revision(root),
                    }
                )
    for keys in shards.values():
        for method in p.METHODS:
            result = merge_bbh(keys, points, method)
            if result:
                summary.append(result)
    legacy.csv_out(root / "matrix-status.csv", status)
    legacy.csv_out(root / "method-points.csv", [points[k] for k in sorted(points)])
    legacy.csv_out(root / "main-summary.csv", summary)
    legacy.csv_out(
        root / "comparison.csv",
        [dict(r, incremental_sha=p.revision(root)) for r in comparison(summary)],
    )
    state = {
        "runtime_sha": p.revision(root),
        "time": time.time(),
        "gates": [m.SHORT[n] for n in p.MODELS if runner.pass_file(root, n).exists()],
        "units": 60,
        "bound": len(bindings),
        "settled": len(legacy.names(root / "settled")),
        "physical_complete": len(points),
        "physical_expected": 136,
        "segments_complete": len(summary),
        "segments_expected": 76,
    }
    m.save(root / "status.json", state)
    print("summary", state, flush=True)


def available(root, children, blocked):
    # Do not probe a card in the gap between an incumbent worker's services.
    candidates = [
        i
        for i in m.CARDS[HOST]
        if i not in children
        and time.time() >= blocked.get(i, 0)
        and not p.primary_busy(HOST, i)
    ]
    if not candidates:
        return
    ids = ",".join(map(str, candidates))
    cmd = m.devices.command
    gpus = cmd(
        "nvidia-smi",
        "-i",
        ids,
        "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    apps = cmd(
        "nvidia-smi",
        "-i",
        ids,
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    )
    trace = cmd("nvidia-smi", "pmon", "-i", ids, "-c", "1", "-s", "u")
    for i in candidates:
        try:
            uuid = m.devices.parse(gpus, apps, trace, HOST, i)
        except BlockingIOError:
            continue
        card = {"host": HOST, "index": i, "uuid": uuid}
        if not p.shared_path(card).exists() and not p.primary_busy(HOST, i):
            yield card


def spawn(root, card):
    i = card["index"]
    path = root / "runs" / HOST / f"{time.time_ns()}-gpu{i}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as log:
        child = subprocess.Popen(
            [sys.executable, "-u", str(p.HERE / "runner.py"), str(i), card["uuid"]],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print("candidate", time.time(), i, child.pid, path, flush=True)
    return child, card, str(path)


def control(root):
    p.environment(root)
    p.manifest(root)
    jobs = p.matrix()
    children, blocked = {}, {}
    stamp = None
    passed = False
    while True:
        try:
            for i, (child, card, log) in list(children.items()):
                rc = child.poll()
                if rc is None:
                    continue
                del children[i]
                print("return", i, rc, log, flush=True)
                if rc:
                    blocked[i] = time.time() + (3 if rc == 75 else 90)
                    m.save(
                        root / "events" / f"{HOST}-{i}-{time.time_ns()}.json",
                        {"rc": rc, "card": card, "log": log},
                    )
                    if rc != 75 and not runner.gated(root):
                        m.claim(
                            root / "gate-failed.json",
                            {"exit": rc, "log": log, "time": time.time()},
                        )
            settled = legacy.names(root / "settled")
            passed = runner.gated(root)
            bindings = {
                k: read(root / "bindings" / (k + ".json"))
                for k in legacy.names(root / "bindings")
            }
            if not (
                (root / "pause").exists()
                or (root / "gate-failed.json").exists()
                or len(settled) == len(jobs)
            ):
                waiting = set()
                slots = len(m.CARDS[HOST]) if passed else 0
                if not passed:
                    for model in p.MODELS:
                        dest = runner.pass_file(root, model)
                        if not dest.exists():
                            with runner.candidate(dest) as acquired:
                                slots += int(acquired)
                for card in available(root, children, blocked) if slots else ():
                    if not passed:
                        if slots <= 0:
                            break
                    else:
                        key = legacy.choose(jobs, bindings, settled, card, waiting)
                        if not key:
                            continue
                        waiting.add(key)
                    children[card["index"]] = spawn(root, card)
                    slots -= 1
            m.save(
                root / f"heartbeat-{HOST}.json",
                {
                    "time": time.time(),
                    "pid": os.getpid(),
                    "host": HOST,
                    "runtime_sha": p.revision(root),
                    "gates_passed": passed,
                    "active": {
                        i: {"pid": ch.pid, "uuid": card["uuid"], "log": log}
                        for i, (ch, card, log) in children.items()
                    },
                },
            )
            done = len(settled) == len(jobs) and not children
            if HOST == "a12" or done:
                current = (
                    len(bindings),
                    len(settled),
                    len(legacy.names(root / "points")),
                    (p.BASE / "main-summary.csv").stat().st_mtime_ns,
                    tuple(runner.pass_file(root, n).exists() for n in p.MODELS),
                )
                if current != stamp or done:
                    with legacy.exclusive(root / "locks/export.lock"):
                        export(root)
                    stamp = current
            if done:
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            traceback.print_exc()
        time.sleep(1.25 if not passed else 2.5)


def main():
    root = p.workspace()
    action = sys.argv[1]
    if action == "prepare":
        p.prepare(root)
        export(root)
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
