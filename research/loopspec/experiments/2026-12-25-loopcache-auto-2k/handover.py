"""A12-only handover of interrupted attempts and CPU export for live r6 workers."""

import argparse
import os
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import control_auto as ctl
import paper as p
from retire_partial import archive

m, require, read, exclusive = p.m, p.require, p.read, p.d.legacy.exclusive
STOPPED = {"a10": 3777033, "a11": 1633908}
OLD_WORKERS = (1634511, 1634515, 1634516, 1699643, 1785750, 1798121, 1634519, 1824204)


def inspect_attempt(root, card, owner):
    key, i, u = card["key"], card["index"], card["uuid"]
    require(
        card["host"] == "a11" and owner["uuid"] == u and owner["pid"] == OLD_WORKERS[i],
        "owner",
    )
    require(not (root / "settled" / f"{key}.json").exists(), "sealed")
    require(
        not (root / "locks" / u).exists() and not (p.d.BASE / "locks" / u).exists(),
        "lease",
    )
    cursor = read(root / "current" / f"{key}.json")
    stage, method = cursor["segment"], cursor["method"]
    require(stage in card["segments"] and method in p.METHODS, "cursor")
    service = Path(cursor["service"])
    require(service.parent == root / "services" / key / stage / method, "service")
    pre = read(service / "preflight.json")
    log = Path(owner["log"])
    require(
        log.parent == root / "controllers" / f"a11-{STOPPED['a11']}"
        and "KeyboardInterrupt" in log.read_text(errors="replace")
        and pre["pid"] == owner["pid"]
        and pre["revision"] == card["runtime_sha"]
        and all(pre[k] == card[k] for k in ("host", "index", "uuid"))
        and read(service / "exit.json")["rc"] in (0, -15),
        "missing shutdown evidence",
    )
    points = {}
    valid = {f"{key}.{s}.{a}.json" for s in card["segments"] for a in p.METHODS}
    for path in sorted((root / "points").glob(key + ".*.json")):
        x = read(path)
        require(
            path.name in valid
            and x["status"] == "complete"
            and all(x[k] == v for k, v in card.items() if k != "segments"),
            "point identity",
        )
        points[path.name] = m.sha(path)
    require(len(points) < len(valid), "finish fully measured pair in place")
    work = root / "jobs" / key
    hashes = {str(f.relative_to(work)): m.sha(f) for f in work.rglob("*.json")}
    require(
        hashes
        and all(read(work / f)["binding"] == card for f in hashes if "/raw/" in f),
        "raw binding",
    )
    return hashes, points


def move_attempt(root, card, incident, hashes, points):
    """No live controller can claim the key until the final binding rename."""
    key = card["key"]
    dest = incident / "interrupted" / key
    dest.mkdir(parents=True)
    moved = []
    try:
        for name, sha in points.items():
            src = root / "points" / name
            dst = dest / name
            require(
                src.resolve() == src and m.sha(src) == sha and not dst.exists(),
                "point changed",
            )
            src.rename(dst)
            moved.append((src, dst))
            require(m.sha(dst) == sha, "archived point")
        m.once(dest / "point-hashes.json", points)
        require(
            read(root / "bindings" / (key + ".json")) == card
            and not (root / "settled" / (key + ".json")).exists(),
            "changed binding",
        )
        archive(root, key, incident, hashes)
    except Exception:
        for src, dst in reversed(moved):
            require(not src.exists(), "concurrent write")
            dst.rename(src)
        raise


def transfer(root, env, apply):
    evidence = {}
    jobs = p.manifest(root)["jobs"]
    with ExitStack() as stack:
        for host, pid in STOPPED.items():
            stack.enter_context(exclusive(root / "locks" / (host + ".lock")))
            hb = read(root / f"heartbeat-{host}.json")
            require(
                (hb["host"], hb["pid"], hb["runtime_sha"])
                == (host, pid, env["runtime_sha"])
                and time.time() - hb["time"] > 30,
                "controller not confirmed stopped",
            )
            evidence[host] = hb
        stack.enter_context(exclusive(root / "locks/export.lock"))
        bound = ctl.bindings(root, jobs)
        sealed = ctl.legacy.names(root / "settled")
        old = [x for k, x in bound.items() if k not in sealed and x["host"] in STOPPED]
        require(
            not evidence["a10"]["active"]
            and len(old) == 8
            and {x["index"] for x in old if x["host"] == "a11"} == set(range(8)),
            "unexpected scope",
        )
        require(
            sum(k in sealed and b["host"] == "a11" for k, b in bound.items()) == 3,
            "settled set",
        )
        verified = []
        for card in sorted(old, key=lambda x: x["index"]):
            uuid = card["uuid"]
            stack.enter_context(exclusive(p.d.BASE / "locks" / f"dispatch-{uuid}.lock"))
            owner = evidence["a11"]["active"][str(card["index"])]
            hashes, points = inspect_attempt(root, card, owner)
            verified.append((card, hashes, points))
            print(
                "confirmed",
                card["index"],
                card["key"],
                len(hashes),
                len(points),
                flush=True,
            )
        require(sum(len(x[2]) for x in verified) == 5, "unexpected partials")
        if not apply:
            return
        for host, pid in STOPPED.items():
            inc = root / "incidents" / f"{host}-{pid}"
            inc.mkdir()
            hb = root / f"heartbeat-{host}.json"
            require(read(hb) == evidence[host], "new controller")
            hb.rename(inc / "last-heartbeat.json")
        incident = root / "incidents" / f"a11-{STOPPED['a11']}"
        m.once(incident / "transfer.json", env)
        for card, hashes, points in verified:
            move_attempt(root, card, incident, hashes, points)
            print("released", card["key"], flush=True)


def follow(root, env):
    """The r6 controllers on A12/A13 keep their GPU leases and children."""
    with ExitStack() as stack:
        for scope in ("a10", "a11", "a12-export"):
            stack.enter_context(exclusive(root / "locks" / f"{scope}.lock"))
        while True:
            try:
                with exclusive(root / "locks/export.lock"):
                    status = ctl.export(root)
                m.save(
                    root / "exporter-a12.json",
                    {**env, "pid": os.getpid(), "time": time.time(), "status": status},
                )
                print(status, flush=True)
                if status["settled"] == 28:
                    return
            except (ValueError, KeyError, OSError):
                traceback.print_exc()
            time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("check", "release", "follow"))
    opt = ap.parse_args()
    require(p.HOST == "a12", "run handover on A12 only")
    root, env = p.workspace()
    print(env, flush=True)
    if opt.action == "follow":
        follow(root, env)
    else:
        transfer(root, env, opt.action == "release")


if __name__ == "__main__":
    main()
