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
from runner import gated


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
                    dict(
                        key=key,
                        segment=segment,
                        method=method,
                        status=state,
                        host=card.get("host"),
                        index=card.get("index"),
                        uuid=card.get("uuid"),
                        actual_batch=b,
                        runtime_sha=p.revision(root),
                        draft_sha256=weight,
                    )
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
    return proc, dict(pid=proc.pid, uuid=card["uuid"], log=str(log))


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
                    dict(
                        runtime_sha=p.revision(root),
                        time=now,
                        pid=os.getpid(),
                        active={i: data for i, (_, data) in children.items()},
                        pending=len(pending),
                        failures=dict(failures),
                    ),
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


def main():
    root = p.workspace()
    action = sys.argv[1]
    if action == "prepare":
        p.prepare(root)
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
