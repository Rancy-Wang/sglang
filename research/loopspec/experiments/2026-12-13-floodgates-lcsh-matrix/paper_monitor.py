"""Require four idle checks before releasing a frozen controller's GPU veto."""

import argparse
import fcntl
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack

from watch_claims import (
    A10_EXTRA,
    PAPER_HOSTS,
    HOST,
    PAPER,
    REPO,
    SHA,
    argv,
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


def blocked_devices(devices, state):
    if (
        state["host"] != HOST
        or {str(g["index"]): u for u, g in state["gpus"].items()} != devices
        or len(state["gpus"]) != 8
    ):
        raise ValueError("Changed physical inventory")
    return set(devices.values()) - set(state["idle"])


def verify_previous(pid, ticks, boot, pidfile, status):
    """Check the exact original CPU monitor, never a PID from an NVML query."""
    proc = Path("/proc") / str(pid)
    script = Path(__file__).resolve()
    old = REPO.parent / "sglang-fg-01a26ffa" / script.relative_to(script.parents[4])
    env = (proc / "environ").read_bytes().split(b"\0")
    if (
        HOST not in ("a12", "a13")
        or (Path("/proc/sys/kernel/random/boot_id").read_text().strip() != boot)
        or int(pidfile.read_text()) != pid
        or pidfile.resolve() != pidfile
        or pid <= 1
        or status["host"] != HOST
        or status["pid"] != pid
        or status["error"]
        or not -1 <= time.time() - status["time"] < 8
        or proc.stat().st_uid != os.getuid()
        or (proc / "stat").read_text().rsplit(") ", 1)[1].split()[19] != ticks
        or (proc / "cwd").resolve() != REPO
        or argv(proc) != [sys.executable, "-u", str(old), "--execute"]
        or b"CUDA_VISIBLE_DEVICES=" not in env
        or os.fsencode("REPO=" + str(REPO)) not in env
    ):
        raise RuntimeError("Original CPU monitor identity changed")


def replace_previous(token, execute, state):
    pid, ticks, boot = token
    pid = int(pid)
    pidfile = PAPER / f"pmon-{HOST}.pid"
    if any(int(r[1]) == pid for r in state["apps"]) or any(
        r[1] == str(pid) for r in state["pmon"]
    ):
        raise RuntimeError("Cannot target a GPU process")
    fd = os.pidfd_open(pid)
    try:
        verify_previous(pid, ticks, boot, pidfile, read(PAPER / f"pmon-{HOST}.json"))
        if not execute:
            return
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not poller.poll(15000):
            raise RuntimeError("Monitor did not shut down")
    finally:
        os.close(fd)
    tmp = pidfile.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(f"{os.getpid()}\n")
    tmp.replace(pidfile)


def run(execute, replace=None):
    # Import the operations checkout, leaving both pinned runtimes untouched.
    from dispatch import lease, mailbox
    from prompts import ROOT, save
    from safety import command, inventory, run_root

    if (
        HOST not in PAPER_HOSTS
        or command("git", "-C", str(REPO), "rev-parse", "HEAD") != SHA
        or run_root(SHA, True) != PAPER
        or read(PAPER / "approval.json")["env"]["sha"] != SHA
        or (ROOT / "locks").resolve() != ROOT / "locks"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or not (PAPER / ("watch-" + HOST)).is_dir()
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
    if replace:
        state = inventory()
        blocked_devices(devices, state)
        if {r[0] for r in state["pmon"]} != set(devices):
            raise ValueError("Incomplete handover sample")
        if HOST == "a12" and execute and len({r[0] for r in state["apps"]}) != 8:
            raise RuntimeError("Only hand over the A12 veto during full occupancy")
        replace_previous(replace, execute, state)
    try:
        while (PAPER / ("watch-" + HOST)).is_dir() and not stopping.is_set():
            start = time.time()
            error = ""
            try:
                state = inventory()
                blocked = blocked_devices(devices, state)
                if time.time() - start > 7:
                    raise ValueError("Stale device inventory")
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
                "memory_limit_mib": 4,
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
    parser.add_argument("--replace", nargs=3, metavar=("PID", "START_TICKS", "BOOT_ID"))
    opts = parser.parse_args()
    tag = "extra-a10" if A10_EXTRA else HOST
    if opts.execute:
        if HOST not in PAPER_HOSTS:
            raise RuntimeError("Wrong host")
        with (PAPER / f"pmon-{tag}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(True, opts.replace)
    else:
        run(False, opts.replace)
