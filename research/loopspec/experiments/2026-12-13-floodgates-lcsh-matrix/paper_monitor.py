"""Extra pmon veto for new paper leases, independent of the frozen workers."""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack

from watch_claims import (
    A10_EXTRA,
    PAPER_HOSTS,
    HERE,
    HOST,
    PAPER,
    REPO,
    SHA,
    local_device,
    read,
)


def occupied(raw, devices):
    # A device may have both compute and graphics clients. Only a positive
    # empty row, with no other occupying row, counts as a free sample.
    empty, active = set(), set()
    for line in raw.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) < 3 or fields[0] not in devices:
            raise ValueError("Invalid pmon record")
        index = fields[0]
        if fields[1:3] == ["-", "-"]:
            empty.add(index)
        else:
            active.add(index)
    return {uuid for i, uuid in devices.items() if i not in empty - active}


def reconcile(blocked, held, root, lease):
    # Never replace an existing lock, including a live worker's lease.
    for uuid in held.keys() - blocked:
        held.pop(uuid).close()
    for uuid in blocked - held.keys():
        with ExitStack() as stack:
            if stack.enter_context(lease(root / "locks" / uuid)):
                held[uuid] = stack.pop_all()


def run(execute):
    sys.path.insert(0, str(HERE))
    from dispatch import lease, mailbox
    from prompts import ROOT, save
    from safety import command, run_root

    if (
        HOST not in PAPER_HOSTS
        or command("git", "-C", str(REPO), "rev-parse", "HEAD") != SHA
        or run_root(SHA, True) != PAPER
        or read(PAPER / "approval.json")["env"]["sha"] != SHA
        or (ROOT / "locks").resolve() != ROOT / "locks"
    ):
        raise RuntimeError("Wrong environment")
    devices = {}
    for line in command(
        "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"
    ).splitlines():
        index, uuid = map(str.strip, line.split(","))
        devices[index] = uuid
    if (
        set(devices) != set("01234567")
        or len(set(devices.values())) != 8
        or set(devices.values()) != set(mailbox(PAPER, HOST)["gpus"])
    ):
        raise RuntimeError("Inventory changed")
    held = {}
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    try:
        while (PAPER / ("watch-" + HOST)).is_dir() and not stopping.is_set():
            start = time.time()
            error = ""
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", "pmon", "-c", "1"], text=True, timeout=5
                )
                blocked = occupied(raw, devices)
            except (ValueError, OSError, subprocess.SubprocessError) as e:
                blocked = set(devices.values())
                error = str(e)
            if HOST == "a10":
                blocked = {u for u in blocked if local_device(HOST, u)}
            if execute:
                reconcile(blocked, held, ROOT, lease)
            stamp = {
                "host": HOST,
                "time": time.time(),
                "pid": os.getpid(),
                "blocked": sorted(blocked),
                "vetoes": sorted(held),
                "error": error,
            }
            if not execute:
                print(stamp)
                return
            save(
                PAPER / ("pmon-extra-a10.json" if A10_EXTRA else f"pmon-{HOST}.json"),
                stamp,
            )
            if error or int(start // 10) != int((start - 2) // 10):
                print(stamp, flush=True)
            stopping.wait(max(0.1, start + 2 - time.time()))
    finally:
        reconcile(set(), held, ROOT, lease)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args().execute)
