"""Release only our interrupted service's orphaned CPU detokenizer."""

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from watch_claims import (
    A10_EXTRA,
    guard_directory,
    PAPER_HOSTS,
    local_device,
    HOST,
    PAPER,
    PROC,
    REPO,
    SHA,
    argv,
    read,
)


def same_tracker(pid, group, log, uuid):
    """Recognize Python's passive pipe listener. It is never a signal target."""
    p = PROC / str(pid)
    try:
        cmd = argv(p)
        return (
            len(cmd) == 4
            and cmd[:3] == [sys.executable, "-B", "-c"]
            and re.fullmatch(
                r"from multiprocessing\.resource_tracker import main;main\(\d+\)",
                cmd[3],
            )
            is not None
            and p.stat().st_uid == os.getuid()
            and os.getpgid(pid) == os.getsid(pid) == group
            and (p / "stat").read_text().rsplit(")", 1)[1].split()[1] == "1"
            and (p / "exe").resolve() == Path(sys.executable).resolve()
            and (p / "cwd").resolve() == REPO
            and all(os.path.samefile(p / f"fd/{n}", log) for n in (1, 2))
            and f"CUDA_VISIBLE_DEVICES={uuid}".encode()
            in (p / "environ").read_bytes().split(b"\0")
        )
    except (OSError, ValueError, IndexError):
        return False


def released(proc, log, group, job, *, failed_start=False):
    """An old launch.json may have been superseded by a new retry.

    Require the exact server PGID and log from a proven sibling scheduler
    release, plus the immutable bench receipt and live process identity.
    """
    from watch_claims import HERE
    from prompts import ROOT

    uuid = job["uuid"]
    if HOST == "a10":
        # Require a sibling scheduler release in this exact main partition.
        if (
            failed_start
            or not local_device(HOST, uuid)
            or os.environ.get("LOOPSPEC_ADDENDUM") == "1"
            or os.environ.get("LOOPSPEC_QUICK") == "1"
        ):
            return False
        receipt_log = "release-extra-a10.log" if A10_EXTRA else "release-a10.log"
    elif HOST == "a13" and os.environ.get("LOOPSPEC_QUICK") == "1":
        receipt_log = "release-quick-a13.log"
    else:
        return False
    env = (proc / "environ").read_bytes().split(b"\0")
    cuda = [v for v in env if v.startswith(b"CUDA_VISIBLE_DEVICES=")]
    # Process titles may overwrite the front of /proc/.../environ. Never
    # accept a conflicting device, or a missing campaign-specific cache key.
    if (
        job["env"]["python"] != sys.executable
        or (proc / "exe").resolve() != Path(sys.executable).resolve()
        or (proc / "fd/2").resolve(strict=True) != log
        or not os.path.samefile(proc / "fd/1", log)
        or not os.path.samefile(proc / "fd/2", log)
        or (cuda and cuda != [f"CUDA_VISIBLE_DEVICES={uuid}".encode()])
        or [v for v in env if v.startswith(b"SGLANG_CACHE_DIR=")]
        != [f"SGLANG_CACHE_DIR={ROOT}/cache/{HOST}/{uuid}".encode()]
    ):
        return False
    binding = read(log.parents[2] / "binding.json")
    if (
        any(job[k] != v for k, v in binding.items() if k != "batch")
        or job["requested_batch"] != binding["batch"]
    ):
        return False
    boot = next(
        int(s.split()[1])
        for s in (PROC / "stat").read_text().splitlines()
        if s.startswith("btime ")
    )
    ticks = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])
    born = boot + ticks / os.sysconf("SC_CLK_TCK")
    start = int(log.stem.removeprefix("server-")) / 1e9
    lines = (PAPER / receipt_log).read_text().splitlines()
    for notice in log.parent.glob("*.launch.yield.json"):
        event = read(notice)
        launch = notice.with_name(notice.name.replace(".yield.", "."))
        bench = read(launch)
        if not bench["start"] <= start <= event["time"]:
            continue
        receipt = read(
            notice.with_name(notice.name.replace(".launch.yield.", ".exit."))
        )
        if (
            bench["cmd"]
            != [
                sys.executable,
                str(HERE / "bench.py"),
                str(log.parents[1]),
                log.parent.name,
            ]
            or bench["host"] != HOST
            or bench["uuid"] != uuid
            or bench["pid"] != event["bench"]
            or not event["other"]
            or (PROC / str(bench["pid"])).exists()
            or not start - 1 <= born <= event["time"] + 1
            or not event["time"] <= receipt["end"] < time.time() - 6
            or receipt["exit"] not in (-2, 1)
            or receipt != {**bench, "exit": receipt["exit"], "end": receipt["end"]}
        ):
            return False
        proof = (uuid, group, str(log), str(launch), bench["pid"], receipt["end"])
        if failed_start:
            # Scheduler exited by itself after losing its server parent.
            # A single launch and no other workers may remain.
            members = subprocess.check_output(
                ["ps", "-e", "-o", "pid=,pgid="], text=True, timeout=5
            )
            peers = [
                s.split()[0] for s in members.splitlines() if s.split()[1] == str(group)
            ]
            if proc.name not in peers:
                return False
            peers.remove(proc.name)
            if peers and (
                len(peers) != 1 or not same_tracker(int(peers[0]), group, log, uuid)
            ):
                return False
            source = Path(bench["log"])
            payload = log.read_text(errors="replace")
            return (
                source == launch.with_name(launch.name.replace(".launch.json", ".log"))
                and source.read_text(errors="replace")
                .rstrip()
                .endswith("KeyboardInterrupt")
                and "Scheduler hit an exception: Traceback" in payload
                and "parent_process.send_signal(signal.SIGQUIT)" in payload
                and payload.rstrip().endswith("psutil.AccessDenied: (pid=1)")
                and [
                    f
                    for f in log.parent.glob("server-*.log")
                    if bench["start"] <= int(f.stem[7:]) / 1e9 <= event["time"]
                ]
                == [log]
            )
        for row in lines:
            parts = row.split(maxsplit=4)
            if (
                len(parts) == 5
                and parts[1:3] == ["verified", HOST]
                and parts[3].isdigit()
                and parts[3] != proc.name
                and parts[4] == repr(proof) + " execute True"
                and any(l.endswith(" sent TERM " + parts[3]) for l in lines)
            ):
                return True
    return False


def matches(proc, log, *, group, session, uid, historical=False):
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
    if historical:
        return (
            job["stage"] == "main"
            and job["host"] == HOST
            and job["env"]["sha"] == SHA
            and released(proc, log, group, job, failed_start=historical == "startup")
        )
    launch = read(log.parent / "launch.json")
    if (
        job["stage"] != "main"
        or job["env"]["sha"] != SHA
        or (HOST == "a10" and not local_device(HOST, job["uuid"]))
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


def orphan(pid, historical=False):
    p = PROC / str(pid)
    if (p / "stat").read_text().rsplit(")", 1)[1].split()[1] != "1":
        return False
    return matches(
        p,
        (p / "fd/1").resolve(),
        group=os.getpgid(pid),
        session=os.getsid(pid),
        uid=p.stat().st_uid,
        historical=historical,
    )


def pmon_excludes(pid):
    sample = subprocess.check_output(
        ["nvidia-smi", "pmon", "-c", "1"], text=True, timeout=8
    )
    rows = [
        s.split()
        for s in sample.splitlines()
        if s.strip() and not s.lstrip().startswith("#")
    ]
    return {r[0] for r in rows} == set("01234567") and all(
        len(r) >= 3 and (r[1:3] == ["-", "-"] or (r[1].isdigit() and int(r[1]) != pid))
        for r in rows
    )


def sweep(execute, historical=False):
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
            if not orphan(pid, historical):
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
                    or (HOST == "a10" and historical and not pmon_excludes(pid))
                    or not orphan(pid, historical)
                ):
                    continue
                print(
                    time.time(), "verified orphan", pid, "execute", execute, flush=True
                )
                if execute:
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
            finally:
                os.close(fd)
        except (
            ValueError,
            KeyError,
            OSError,
            IndexError,
            StopIteration,
            subprocess.SubprocessError,
        ):
            continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--released-only", action="store_true")
    group.add_argument("--failed-start-only", action="store_true")
    args = parser.parse_args()
    assert HOST in PAPER_HOSTS and read(PAPER / "approval.json")["env"]["sha"] == SHA
    while (PAPER / ("watch-" + HOST)).is_dir():
        sweep(args.execute, "startup" if args.failed_start_only else args.released_only)
        if not args.execute:
            break
        time.sleep(10)
