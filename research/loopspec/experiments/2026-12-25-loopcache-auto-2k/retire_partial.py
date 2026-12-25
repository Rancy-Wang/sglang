"""Archive a dead attempt before an entire pair is reassigned. No signals."""

import argparse
import csv
import os
from pathlib import Path

import paper as p

m, read, require, legacy = p.m, p.read, p.require, p.d.legacy


PROC = Path("/proc")


def absent(pid):
    require((PROC / str(os.getpid())).is_dir(), "cannot verify process table")
    require(type(pid) is int and pid > 0, "invalid process identity")
    try:
        (PROC / str(pid)).stat()
    except FileNotFoundError:
        return True
    return False


def occupied(card):
    """Read only the original assigned device. No process manipulation."""
    index = str(card["index"])
    uuid = m.devices.command(
        "nvidia-smi", "-i", index, "--query-gpu=uuid", "--format=csv,noheader"
    )
    require(uuid == card["uuid"], "changed card")
    rows = m.devices.command(
        "nvidia-smi",
        "-i",
        index,
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    )
    return any(
        u.strip() == uuid and pid.strip().isdigit()
        for u, pid in csv.reader(rows.splitlines())
    )


def validate(root, card, incident, owner):
    key, idx, uuid = card["key"], card["index"], card["uuid"]
    require(
        m.allowed(card) and card["host"] == m.HOST and owner["uuid"] == uuid,
        "wrong card",
    )
    require(
        not (root / "locks" / uuid).exists() and not p.shared_path(card).exists(),
        "active lease",
    )
    for kind in ("shared", "service"):
        stamp = read(incident / f"{kind}-{uuid}" / "owner.json")
        require((stamp["host"], stamp["pid"]) == (m.HOST, owner["pid"]), "wrong lease")
    require(
        str(idx) not in read(root / f"heartbeat-{m.HOST}.json")["active"], "new worker"
    )
    require(
        not (root / "settled" / f"{key}.json").exists()
        and not any((root / "points").glob(f"{key}.*.json")),
        "sealed",
    )
    work = root / "jobs" / key
    require(
        not any(work.rglob("result.json"))
        and not (work / "tail").exists()
        and not (work / "full/loopcache").exists(),
        "method already measured",
    )
    current = read(root / "current" / f"{key}.json")
    svc = Path(current["service"])
    require(
        current["method"] == "ar"
        and current["segment"] == "full"
        and svc.parent == root / "services" / key / "full/ar"
        and not (svc / "exit.json").exists()
        and "SIGTERM received" in (svc / "service.log").read_text(errors="replace"),
        "not interrupted AR",
    )
    pre = read(svc / "preflight.json")
    require(
        all(pre[k] == card[k] for k in ("index", "uuid", "host"))
        and pre["pid"] == owner["pid"]
        and pre["revision"] == card["runtime_sha"],
        "stale preflight",
    )
    for pid in (pre["pid"], read(svc / "options.json")["pid"]):
        require(absent(pid), "owner alive")
    require(occupied(card), "original device has no compute clients")
    files = sorted(work.rglob("*.json"))
    require(
        all(read(f)["binding"] == card for f in files if f.parent.name == "raw"),
        "wrong source",
    )
    return {str(f.relative_to(work)): m.sha(f) for f in files}


def archive(root, key, incident, hashes):
    """Move the binding last. Its absence is the sole requeue event."""
    dest = incident / "attempts" / key
    dest.mkdir(parents=True)
    paths = [
        Path("jobs") / key,
        Path("current") / f"{key}.json",
        Path("bindings") / f"{key}.json",
    ]
    moves = []
    try:
        for rel in paths:
            old = root / rel
            new = dest / rel
            require(
                old.resolve() == old and old.exists() and not new.exists(),
                "unsafe move",
            )
            new.parent.mkdir(parents=True, exist_ok=True)
            if rel == paths[-1]:
                require(
                    all(m.sha(dest / paths[0] / n) == v for n, v in hashes.items()),
                    "hash drift",
                )
                m.once(dest / "hashes.json", hashes)
            old.rename(new)
            moves.append((old, new))
    except Exception:
        for old, new in reversed(moves):
            require(not old.exists(), "concurrent mutation")
            new.rename(old)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("controller", type=int)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root, env = p.workspace()
    jobs = p.manifest(root)["jobs"]
    incident = root / "incidents" / f"{m.HOST}-{args.controller}"
    prior = read(incident / "last-heartbeat.json")
    require(
        prior["pid"] == args.controller
        and prior["host"] == m.HOST
        and prior["runtime_sha"] == env["runtime_sha"]
        and absent(args.controller),
        "unexpected former controller",
    )
    with legacy.exclusive(root / "locks/export.lock"):
        for path in sorted((root / "bindings").glob("*.json")):
            if path.name.startswith("."):
                continue
            card = read(path)
            owner = prior["active"].get(str(card["index"]))
            if card["host"] != m.HOST or not owner or owner["uuid"] != card["uuid"]:
                continue
            key = card["key"]
            require(
                path.stem == key and card == p.binding(root, jobs[key], card),
                "bad binding",
            )
            if not occupied(card):
                print("retain", key, flush=True)
                continue
            with legacy.reservation(p.d.BASE, card):
                require(read(path) == card, "changed binding")
                evidence = validate(root, card, incident, owner)
                if args.apply:
                    archive(root, key, incident, evidence)
                print(
                    "archived" if args.apply else "eligible",
                    key,
                    card["index"],
                    len(evidence),
                    flush=True,
                )


if __name__ == "__main__":
    main()
