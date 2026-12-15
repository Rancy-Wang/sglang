"""Release only our interrupted service's orphaned CPU detokenizer."""

import argparse
import os
import signal
import subprocess
import time

from watch_claims import (
    guard_directory,
    PAPER_HOSTS,
    approved_device,
    HOST,
    PAPER,
    PROC,
    REPO,
    SHA,
    argv,
    read,
)


def matches(proc, log, *, group, session, uid):
    root = guard_directory(PAPER)
    if not log.is_relative_to(root) or log.resolve() != log:
        return False
    rel = log.relative_to(root).parts
    if (
        len(rel) != 4
        or not rel[0].startswith("main__")
        or rel[1] not in ("full", "tail")
        or not log.match("server-*.log")
        or not log.is_file()
    ):
        return False
    if not (
        uid == os.getuid()
        and group == session
        and group > 1
        and not (PROC / str(group)).exists()
    ):
        return False
    if argv(proc) != ["sglang::detokenizer"] or (proc / "cwd").resolve() != REPO:
        return False
    job = read(log.parents[1] / "job.json")
    launch = read(log.parent / "launch.json")
    if (
        job["stage"] != "main"
        or job["env"]["sha"] != SHA
        or (HOST == "a10" and not approved_device(HOST, job["uuid"]))
        or job["host"] != HOST
        or launch["host"] != HOST
        or job["uuid"] != launch["uuid"]
        or launch["pid"] != group
        or launch["command"][1:3] != ["-m", "sglang.launch_server"]
    ):
        return False
    if ("CUDA_VISIBLE_DEVICES=" + job["uuid"]).encode() not in (
        proc / "environ"
    ).read_bytes().split(b"\0"):
        return False
    started = int(log.stem.removeprefix("server-")) / 1e9
    for notice in log.parent.glob("*.launch.yield.json"):
        mark = read(notice)
        bench = read(notice.with_name(notice.name.replace(".yield.", ".")))
        if (
            bench["pid"] == mark["bench"]
            and bench["host"] == HOST
            and bench["uuid"] == job["uuid"]
            and bench["start"] <= started <= mark["time"]
            and mark["time"] + 4 < time.time()
            and not (PROC / str(bench["pid"])).exists()
        ):
            return True
    return False


def orphan(pid):
    p = PROC / str(pid)
    if (p / "stat").read_text().rsplit(")", 1)[1].split()[1] != "1":
        return False
    return matches(
        p,
        (p / "fd/1").resolve(),
        group=os.getpgid(pid),
        session=os.getsid(pid),
        uid=p.stat().st_uid,
    )


def sweep(execute):
    output = subprocess.check_output(
        ["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,comm="], text=True, timeout=10
    )
    for line in output.splitlines():
        fields = line.split()
        if (
            len(fields) != 3
            or fields[1] != "1"
            or not fields[2].startswith("sglang::detoken")
        ):
            continue
        pid = int(fields[0])
        try:
            if not orphan(pid):
                continue
            fd = os.pidfd_open(pid)
            try:
                gpu_pids = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=10,
                ).split()
                if (
                    not all(s.isdigit() for s in gpu_pids)
                    or str(pid) in gpu_pids
                    or not orphan(pid)
                ):
                    continue
                print(
                    time.time(), "verified orphan", pid, "execute", execute, flush=True
                )
                if execute:
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
            finally:
                os.close(fd)
        except (ValueError, KeyError, OSError, IndexError, subprocess.SubprocessError):
            continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    assert HOST in PAPER_HOSTS and read(PAPER / "approval.json")["env"]["sha"] == SHA
    while (PAPER / ("watch-" + HOST)).is_dir():
        sweep(args.execute)
        if not args.execute:
            break
        time.sleep(10)
