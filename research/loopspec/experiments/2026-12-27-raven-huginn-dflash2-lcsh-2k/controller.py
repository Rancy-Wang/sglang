"""Run one dynamic dispatcher per permitted machine against a shared NFS queue."""

import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import protocol as p
from protocol import HOST, legacy, m, read, require, save
from runner import GATES, gated, pass_file, passed


def export(root):
    jobs = p.active()
    settled = legacy.names(root / "settled")
    require(settled <= jobs.keys(), "unknown settlement")
    excluded = legacy.export_exclusions(root, p.matrix(), settled)
    points = legacy.point_names(root, jobs)
    bindings = {
        k: read(root / "bindings" / (k + ".json"))
        for k in legacy.names(root / "bindings")
    }
    status, summary = [], []
    for key, job in jobs.items():
        card = bindings.get(key, {})
        if card:
            require(card == p.bind(root, job, card), "binding drift")
        if key in settled:
            require(
                card and read(root / "settled" / (key + ".json")) == card,
                "settlement drift",
            )
        for segment, (_, _, b) in job["segments"].items():
            ar = None
            for method in p.METHODS:
                name = f"{key}.{segment}.{method}"
                weight = p.DRAFTS[job["model"]] if method != "ar" else None
                state = "bound" if card else "queued"
                if name in points:
                    pt = read(root / "points" / (name + ".json"))
                    state = pt["status"]
                    if method == "ar":
                        ar = pt
                    require(
                        card
                        and ar
                        and all(
                            pt[k] == card[k] for k in ("key", "runtime_sha", "uuid")
                        )
                        and (pt["segment"], pt["method"]) == (segment, method),
                        name,
                    )
                    if state == "complete":
                        require(
                            all(
                                pt[k] == card[k]
                                for k in ("index", "host", "manifest_sha256")
                            )
                            and pt["actual_batch"] == b
                            and pt["num_retractions"] == 0
                            and pt["draft_sha256"] == weight
                            and pt["input_hash"] == ar["input_hash"]
                            and pt["ar_whole_decode_tok_s"] == ar["whole_decode_tok_s"],
                            name,
                        )
                        summary.append(pt)
                    else:
                        require(
                            job["model"] == m.HUG
                            and job["batch"] == 16
                            and segment == "full"
                            and (
                                state == "capacity"
                                or (
                                    state == "blocked_ar"
                                    and method != "ar"
                                    and ar["status"] == "capacity"
                                )
                            ),
                            ("invalid incomplete point", name),
                        )
                elif key in settled:
                    raise ValueError(("missing point", name))
                status.append(
                    {
                        "key": key,
                        "segment": segment,
                        "method": method,
                        "status": state,
                        "host": card.get("host"),
                        "index": card.get("index"),
                        "uuid": card.get("uuid"),
                        "actual_batch": b,
                        "runtime_sha": p.revision(root),
                        "draft_sha256": weight,
                    }
                )
    require(len(status) == 216, "expected 72 segments x 3 methods")
    legacy.csv_out(root / "matrix-status.csv", status)
    legacy.csv_out(root / "main-summary.csv", summary)
    report = dict(
        **excluded,
        runtime_sha=p.revision(root),
        baseline_sha=m.BASE_SHA,
        units=len(jobs),
        settled_units=len(settled),
        method_segments=len(summary),
        expected_method_segments=len(status),
        physical_points=dict(Counter(s["status"] for s in status)),
        bound_units_by_host=dict(Counter(c["host"] for c in bindings.values())),
        time=time.time(),
    )
    save(root / "status.json", report)
    print(report, flush=True)


def idle(i):
    try:
        card = p.inventory(i)
        if not (p.BASE / "locks" / card["uuid"]).exists() and not p.busy(card):
            return card
    except BlockingIOError:
        pass
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print("inventory unavailable", i, repr(exc), flush=True)


def spawn(root, card):
    index = card["index"]
    folder = root / "runs" / HOST / f"gpu-{index}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{time.time_ns()}.log"
    with log.open("x") as f:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(p.HERE / "runner.py"),
                "unit",
                str(index),
                card["uuid"],
            ],
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print("start", HOST, index, proc.pid, log, flush=True)
    return proc, {"pid": proc.pid, "uuid": card["uuid"], "log": str(log)}


def control(root):
    p.manifest(root)
    gated(root)
    p.environment(root)
    jobs = p.active()
    children, cooldown = {}, {}
    failures = Counter()
    last = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        while True:
            try:
                now = time.time()
                for i, (proc, data) in list(children.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del children[i]
                    print("exit", HOST, i, rc, data, flush=True)
                    failures[i] = failures[i] + 1 if rc not in (0, 75) else 0
                    cooldown[i] = now + (
                        min(300, 10 * 2 ** min(5, failures[i])) if failures[i] else 2
                    )
                settled = legacy.names(root / "settled")
                bound = legacy.names(root / "bindings")
                pending = jobs.keys() - settled
                todo = pending - bound
                resume = {
                    read(root / "bindings" / (k + ".json"))["uuid"]
                    for k in pending & bound
                }
                if pending and not (root / "pause").exists():
                    allowed = [
                        i
                        for i in p.CARDS[HOST]
                        if i not in children and now >= cooldown.get(i, 0)
                    ]
                    for card in pool.map(idle, allowed):
                        if card and (todo or card["uuid"] in resume):
                            children[card["index"]] = spawn(root, card)
                save(
                    root / f"heartbeat-{HOST}.json",
                    {
                        "runtime_sha": p.revision(root),
                        "time": now,
                        "pid": os.getpid(),
                        "active": {i: data for i, (_, data) in children.items()},
                        "pending": len(pending),
                        "failures": dict(failures),
                    },
                )
                done = not pending and not children
                stamp = (len(bound), len(settled), len(legacy.point_names(root, jobs)))
                if done or stamp != last:
                    with legacy.exclusive(root / "locks/export.lock"):
                        export(root)
                    last = stamp
                if done:
                    break
            except BlockingIOError:
                pass
            except (OSError, subprocess.SubprocessError):
                traceback.print_exc()
            time.sleep(3)


def gates(root):
    """Each attempt owns one UUID. Retry only admission losses, never a failed check."""
    require(HOST == "a13", "A13 gates only")
    p.manifest(root)
    running, cooldown = {}, {}
    with ThreadPoolExecutor(max_workers=7) as pool:
        for gate in GATES:
            failed = []
            while True:
                for i, (proc, name) in list(running.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del running[i]
                    print("exit", gate, i, name, rc, flush=True)
                    if rc == 75:
                        cooldown[i] = time.time() + 20
                    elif rc:
                        failed.append((name, i, rc))
                if failed:
                    if running:
                        time.sleep(2)
                        continue
                    raise RuntimeError((gate, failed))
                todo = [
                    model
                    for model in p.MODELS
                    if not pass_file(root, gate, model).exists()
                    and m.SHORT[model] not in [x[1] for x in running.values()]
                ]
                if not todo and not running:
                    passed(root, gate)
                    print("PASS", gate, flush=True)
                    break
                if todo and not (root / "pause").exists():
                    candidates = [
                        i
                        for i in (5, 2, 1, 3, 4, 6, 7)
                        if i in p.CARDS[HOST]
                        and i not in running
                        and cooldown.get(i, 0) <= time.time()
                    ]
                    cards = [c for c in pool.map(idle, candidates) if c]
                    while todo and cards:
                        # Prefer the same physical device after a preemption.
                        def progress(pair):
                            model, card = pair
                            folder = (
                                root / "gate-points" / m.SHORT[model] / card["uuid"]
                            )
                            return len(list(folder.glob("*.json")))

                        model, card = max(
                            ((x, c) for x in todo for c in cards), key=progress
                        )
                        todo.remove(model)
                        cards.remove(card)
                        name, i = m.SHORT[model], card["index"]
                        folder = root / "gates" / gate / name
                        folder.mkdir(parents=True, exist_ok=True)
                        log = folder / f"worker-{time.time_ns()}.log"
                        with log.open("x") as f:
                            child = subprocess.Popen(
                                [
                                    sys.executable,
                                    "-u",
                                    str(p.HERE / "runner.py"),
                                    gate,
                                    str(i),
                                    name,
                                ],
                                stdin=subprocess.DEVNULL,
                                stdout=f,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                        print("start", gate, i, name, child.pid, log, flush=True)
                        running[i] = child, name
                        if not todo:
                            break
                time.sleep(3)


def main():
    root = p.workspace()
    action = sys.argv[1]
    if action == "prepare":
        p.prepare(root)
    elif action == "gates":
        with legacy.exclusive(root / "locks/gates.lock"):
            gates(root)
    elif action == "control":
        with legacy.exclusive(root / "locks" / (HOST + ".lock")):
            control(root)
    elif action == "export":
        p.manifest(root)
        with legacy.exclusive(root / "locks/export.lock"):
            export(root)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
