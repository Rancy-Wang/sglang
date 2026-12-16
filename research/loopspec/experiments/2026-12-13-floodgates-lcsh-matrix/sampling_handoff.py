"""Release only a pre-identified, stopped CPU dispatcher after its benchmark exits."""

import argparse
import os
from pathlib import Path
import select
import signal
import time

from prompts import ROOT, DATASETS, save
from safety import HOST, inventory
from sampling_queue import BASE, ENGINE
from watch_claims import PAPER, SHA, argv, read


def check(value):
    if not value:
        raise RuntimeError("Dispatcher identity, locks or completion proof changed")


def identities(parent, child, expected):
    check(parent == ("T", *expected[:3]))
    check(child[1:] == expected[3:])
    return child[0] == "Z"


def proc(pid):
    path = Path("/proc") / str(pid)
    check(path.stat().st_uid == os.getuid())
    fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
    return fields[0], int(fields[1]), int(fields[2]), int(fields[19])


def pending(status):
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    bit = 1 << (signal.SIGINT - 1)
    check(int(fields["SigCgt"], 16) & bit and not int(fields["SigBlk"], 16) & bit)
    return bool((int(fields["SigPnd"], 16) | int(fields["ShdPnd"], 16)) & bit)


def inspect(args):
    check(
        HOST == "a13"
        and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == args.boot
    )
    check(read(BASE / "sampling-approval.json")["env"]["sha"] == ENGINE)
    sub = PAPER / "main__Ouro-2.6B-Thinking__BBH__1__sampling" / "full"
    job = read(sub / "job.json")
    uuid = job["uuid"]
    old = job["env"]
    check(
        old == read(PAPER / "approval.json")["env"]
        and old["sha"] == SHA
        and job["host"] == HOST
        and uuid == args.uuid
        and job["sampling"]
        and job["batch"] == 1
    )
    group = PAPER / "locks" / sub.parent.name
    gpu = ROOT / "locks" / uuid
    for folder, stamp in ((group, args.group_lock), (gpu, args.device_lock)):
        check(
            read(folder / "owner.json") == dict(host=HOST, pid=args.parent, start=stamp)
        )
    parent = Path("/proc") / str(args.parent)
    child = Path("/proc") / str(args.child)
    root = Path(old["sglang"]).parents[2]
    scripts = root / Path(__file__).resolve().parent.relative_to(
        Path(__file__).resolve().parents[4]
    )
    check(
        parent.joinpath("cwd").resolve() == PAPER
        and argv(parent)
        == [
            old["python"],
            str(scripts / "dispatch.py"),
            "main",
            "--worker",
            uuid,
            "--sha",
            SHA,
            "--tick",
            args.tick,
        ]
    )
    check(
        (parent / "task" / str(args.parent) / "children").read_text().split()
        == [str(args.child)]
    )
    check(not pending((parent / "status").read_text()))
    child_cmd = [old["python"], str(scripts / "bench.py"), str(sub), "loopspec"]
    done = identities(
        proc(args.parent),
        proc(args.child),
        (
            args.ppid,
            args.pgid,
            args.parent_start,
            args.parent,
            args.pgid,
            args.child_start,
        ),
    )
    folder = sub / "loopspec"
    launches = [read(p) for p in folder.glob("*.launch.json")]
    check(
        any(
            meta["pid"] == args.child
            and meta["cmd"] == child_cmd
            and meta["uuid"] == uuid
            and meta["host"] == HOST
            for meta in launches
        )
    )
    if not done:
        check(argv(child) == child_cmd and child.joinpath("cwd").resolve() == folder)
        return group, gpu, False
    if not (folder / "done.json").is_file():
        return group, gpu, False
    check(
        read(folder / "done.json") == {"ok": True}
        and len(list(folder.glob("*-0-0.json"))) == DATASETS["BBH"][2]
    )
    return group, gpu, True


def main(args):
    group, gpu, ready = inspect(args)
    print(
        time.time(),
        "verified CPU parent",
        args.parent,
        "benchmark finished",
        ready,
        flush=True,
    )
    if not args.execute:
        return
    fd = os.pidfd_open(args.parent)
    try:
        while True:
            _, _, ready = inspect(args)
            if ready:
                state = inventory()
                if (
                    args.uuid in state["idle"]
                    and state["gpus"][args.uuid]["index"] == 4
                    and any(r == ["4", "-", "-"] for r in state["pmon"])
                ):
                    break
            time.sleep(10)
        check(inspect(args)[2])
        # Keep the old group unclaimable even between release of the two
        # nested leases. The device directory has no added files.
        marker = group / "sampling-hold"
        with marker.open("x") as f:
            f.write("Sampling moved to " + ENGINE + "\n")
        check(inspect(args)[2])
        signal.pidfd_send_signal(fd, signal.SIGINT)
        status = Path("/proc") / str(args.parent) / "status"
        check(pending(status.read_text()) and proc(args.parent)[0] == "T")
        signal.pidfd_send_signal(fd, signal.SIGCONT)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        check(poller.poll(30000))
        check(marker.exists() and not (group / "owner.json").exists())
        if (gpu / "owner.json").exists():
            check(read(gpu / "owner.json")["pid"] != args.parent)
        save(
            BASE / "bbh-handoff.json",
            dict(
                time=time.time(),
                host=HOST,
                uuid=args.uuid,
                dispatcher=args.parent,
                child=args.child,
                sha=ENGINE,
            ),
        )
        print(
            "Stopped CPU dispatcher retired. Benchmark and GPU processes untouched.",
            flush=True,
        )
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("parent", "ppid", "pgid", "parent-start", "child", "child-start"):
        parser.add_argument("--" + name, type=int, required=True)
    for name in ("boot", "uuid", "tick"):
        parser.add_argument("--" + name, required=True)
    for name in ("group-lock", "device-lock"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument("--execute", action="store_true")
    main(parser.parse_args())
