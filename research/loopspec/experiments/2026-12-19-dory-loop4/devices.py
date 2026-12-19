"""Exclusive, fail-closed A-series admission and supervised child execution."""

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "2026-12-13-floodgates-lcsh-matrix"
HOST = socket.gethostname().split(".")[0].lower()
VALID = {"a10": range(8), "a11": range(8), "a12": range(8), "a13": range(1, 8)}


def command(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=25).strip()


def parse(gpus, clients, pmon, host, index):
    if index not in VALID.get(host, ()):
        raise PermissionError((host, index))
    selected = [
        row
        for row in csv.reader(gpus.splitlines(), skipinitialspace=True)
        if int(row[0]) == index
    ]
    if len(selected) != 1:
        raise ValueError("Missing or duplicate GPU")
    _, name, uuid, used, util = selected[0]
    active = [
        int(pid)
        for gpu, pid in csv.reader(clients.splitlines(), skipinitialspace=True)
        if gpu.strip() == uuid
    ]
    stats = [
        s.split()
        for s in pmon.splitlines()
        if s.strip() and not s.lstrip().startswith("#")
    ]
    rows = [r for r in stats if r[0] == str(index)]
    if (
        "A100" not in name
        or not uuid.startswith("GPU-")
        or int(used) > (32 if host == "a13" else 4)
        or int(util) != 0
        or active
        or len(rows) != 1
        or rows[0][1:3] != ["-", "-"]
    ):
        raise BlockingIOError((name, uuid, used, util, active, rows))
    return uuid


def inventory(index):
    if index not in VALID.get(HOST, ()):
        raise PermissionError((HOST, index))
    lines = command("nvidia-smi", "pmon", "-c", "1", "-i", str(index), "-s", "u")
    clients = command(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    )
    gpus = command(
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    return {
        "host": HOST,
        "index": index,
        "uuid": parse(gpus, clients, lines, HOST, index),
        "pmon": lines,
        "apps": clients,
        "gpus": gpus,
        "time": time.time(),
    }


@contextmanager
def lease(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()
    owner = path / "owner.json"
    try:
        owner.write_text(
            json.dumps({"host": HOST, "pid": os.getpid(), "timestamp": time.time()})
        )
        yield
    finally:
        owner.unlink(missing_ok=True)
        path.rmdir()


def preflight(folder, index, port):
    env = {
        "host": HOST,
        "index": index,
        "pid": os.getpid(),
        "python": sys.executable,
        "revision": command("git", "rev-parse", "HEAD"),
        "port": port,
        "mem": command("free", "-m"),
        "ports": command("ss", "-ltn"),
        "processes": command(
            "ps", "-u", str(os.getuid()), "-o", "pid,ppid,pgid,stat,comm"
        ),
        "mount": command(
            "findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", os.environ["PAPER"]
        ),
    }
    if command("git", "branch", "--show-current") != "loopspec-test" or command(
        "git", "status", "--porcelain"
    ):
        raise RuntimeError("Need clean loopspec-test")
    if int(env["mem"].splitlines()[1].split()[-1]) < 32000:
        raise BlockingIOError("Insufficient available RAM")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    env.update(inventory(index))
    (folder / "preflight.json").write_text(json.dumps(env, indent=2))
    return env


def release_service_children(leader, log, cwd):
    """A server can lose the GPU before installing its own signal handlers."""
    import signal

    import psutil

    if psutil.pid_exists(leader):
        return
    # A GPU client list is never a source of signal targets. Only children of
    # this now-dead private session can inherit our exclusive log descriptor.
    for proc in psutil.process_iter(["pid", "uids"]):
        if not proc.info["uids"] or proc.info["uids"].real != os.getuid():
            continue
        try:
            pid = proc.pid
            if os.getsid(pid) != leader:
                continue
            fd = os.pidfd_open(pid)
            try:
                if (
                    os.getsid(pid) != leader
                    or os.getpgid(pid) != leader
                    or proc.ppid() != 1
                    or proc.uids().real != os.getuid()
                    or Path(proc.cwd()) != cwd
                    or proc.cmdline()[:1]
                    not in (["sglang::scheduler"], ["sglang::detokenizer"])
                    or not os.path.samefile(f"/proc/{pid}/fd/1", log)
                ):
                    continue
                print("Releasing orphaned private service", leader, pid, flush=True)
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                try:
                    proc.wait(5)
                except psutil.TimeoutExpired:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
            finally:
                os.close(fd)
        except (ProcessLookupError, FileNotFoundError, psutil.NoSuchProcess):
            continue


@contextmanager
def supervised(folder, index, port, argv, *, extra_env=None):
    sys.path.insert(0, str(PREVIOUS))
    from sampling_guard import protect

    folder.mkdir(parents=True, exist_ok=False)
    wall = time.time()
    data = preflight(folder, index, port)
    uuid = data["uuid"]
    (folder / "command.json").write_text(json.dumps(argv))
    with (
        lease(Path(os.environ["ROOT"]) / "locks" / uuid),
        protect(folder, uuid, index) as guard,
    ):
        if inventory(index)["uuid"] != uuid:
            raise RuntimeError("GPU assignment changed")
        with (folder / "service.log").open("x") as log:
            proc = subprocess.Popen(
                argv,
                env=dict(os.environ, **(extra_env or {}), CUDA_VISIBLE_DEVICES=uuid),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                guard.bind(proc)
                yield proc, guard, data
                guard.finish()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                if proc.returncode or guard.reason:
                    release_service_children(
                        proc.pid, folder / "service.log", Path.cwd()
                    )
                (folder / "exit.json").write_text(
                    json.dumps(
                        {
                            "rc": proc.returncode,
                            "elapsed": time.time() - wall,
                            "contested": guard.reason,
                        }
                    )
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("loops", type=int)
    p.add_argument("mode", choices=["per_loop", "last_loop"])
    args = p.parse_args()
    name = f"{args.loops}-{args.mode}"
    folder = (
        Path(os.environ["ROOT"])
        / command("git", "rev-parse", "HEAD")
        / "phase1"
        / name
        / str(time.time_ns())
    )
    port = 24700 + args.index * 20
    print("Attempt", folder, flush=True)
    argv = [
        sys.executable,
        "-u",
        str(HERE / "verify_ar.py"),
        str(folder),
        str(port),
        str(args.loops),
        args.mode,
    ]
    with supervised(folder, args.index, port, argv) as (proc, guard, data):
        rc = proc.wait()
        guard.ready()
        if rc:
            raise SystemExit(rc)
        guard.record(folder / "evidence.json")
    print("Verified", name, data["uuid"], flush=True)


if __name__ == "__main__":
    main()
