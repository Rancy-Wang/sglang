"""Finish releasing only this campaign's proven, abandoned startup schedulers."""

import argparse
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from watch_claims import (
    guard_directory,
    PAPER_HOSTS,
    A10_EXTRA,
    local_device,
    HERE,
    HOST,
    PAPER,
    PROC,
    REPO,
    SHA,
    argv,
    read,
)


def evidence(log, group, *, owner=None):
    root = guard_directory(PAPER)
    if not log.is_relative_to(root) or log.resolve(strict=True) != log:
        return None
    parts = log.relative_to(root).parts
    if (
        len(parts) != 4
        or not parts[0].startswith("main__")
        or parts[1] not in ("full", "tail")
        or not re.fullmatch(r"server-[0-9]+\.log", log.name)
    ):
        return None
    folder, sub, d = log.parents[2], log.parents[1], log.parent
    lock = root / "locks" / folder.name
    if (folder / "result.json").exists() or (d / "done.json").exists():
        return None
    if owner is None and lock.exists():
        return None
    if owner is not None and (
        folder != owner
        or HOST != "a13"
        or os.environ.get("LOOPSPEC_QUICK") != "1"
        or read(lock / "owner.json")["pid"] != os.getpid()
    ):
        return None
    binding = read(folder / "binding.json")
    job = read(sub / "job.json")
    launch = read(d / "launch.json")
    uuid = job["uuid"]
    if (
        not re.fullmatch(r"GPU-[a-f0-9-]{36}", uuid)
        or (HOST == "a10" and not local_device(HOST, uuid))
        or job["stage"] != "main"
        or job["env"]["sha"] != SHA
        or job["env"]["python"] != sys.executable
        or any(
            job[k] != binding[k]
            for k in (
                "model",
                "datasets",
                "sampling",
                "stage",
                "host",
                "uuid",
                "env",
                "methods",
            )
        )
        or job["requested_batch"] != binding["batch"]
        or d.name not in job["methods"]
        or not HOST == job["host"] == launch["host"]
        or launch["uuid"] != uuid
        or launch["pid"] != group
        or launch["command"][:3] != [sys.executable, "-m", "sglang.launch_server"]
    ):
        return None
    start = int(log.stem[7:]) / 1e9
    notice = max(d.glob("*.launch.json"))
    bench = read(notice)
    result = read(notice.with_name(notice.name.replace(".launch.", ".exit.")))
    event = read(notice.with_suffix(".yield.json"))
    trace = notice.with_name(notice.name.replace(".launch.json", ".log"))
    if (
        bench["cmd"] != [sys.executable, str(HERE / "bench.py"), str(sub), d.name]
        or bench["host"] != HOST
        or bench["uuid"] != uuid
        or (owner is not None and read(lock / "owner.json")["start"] > bench["start"])
        or bench["log"] != str(trace)
        or event["bench"] != bench["pid"]
        or not event["other"]
        or (PROC / str(bench["pid"])).exists()
        or not bench["start"]
        <= start
        <= event["time"]
        <= result["end"]
        < time.time() - (6 if owner is None else 0)
        or result["exit"] not in (-2, 1)
        or result != {**bench, "exit": result["exit"], "end": result["end"]}
    ):
        return None
    failure = trace.read_text(errors="replace").rstrip()
    if not failure.endswith("\nKeyboardInterrupt") or not re.search(
        re.escape(str(HERE / "bench.py")) + r'", line \d+, in server\n', failure
    ):
        return None
    return uuid, group, str(log), str(notice), bench["pid"], result["end"]


def adopt_descendants():
    """Only the per-UUID worker adopts children orphaned by its own server."""
    import ctypes

    if (
        HOST != "a13"
        or os.environ.get("LOOPSPEC_QUICK") != "1"
        or sys.platform != "linux"
    ):
        return False
    # PR_SET_CHILD_SUBREAPER is scoped to the calling process, not inherited.
    ok = ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0
    print("subreaper", os.getpid(), ok, flush=True)
    return ok


def adopted_child(pid, folder, uuid):
    from prompts import ROOT

    proc = PROC / str(pid)
    group = os.getpgid(pid)
    if (
        pid <= 1
        or group <= 1
        or os.getsid(pid) != group
        or (PROC / str(group)).exists()
        or proc.stat().st_uid != os.getuid()
        or (proc / "stat").read_text().rsplit(")", 1)[1].split()[1] != str(os.getpid())
        or (proc / "exe").resolve() != Path(sys.executable).resolve()
        or (proc / "cwd").resolve() != REPO
    ):
        return None
    cmd = argv(proc)
    if cmd not in (["sglang::scheduler"], ["sglang::detokenizer"]) and not (
        cmd[:-2] in ([sys.executable, "-c"], [sys.executable, "-B", "-c"])
        and cmd[-1] == "--multiprocessing-fork"
        and re.fullmatch(
            r"from multiprocessing\.spawn import spawn_main; spawn_main\(tracker_fd=\d+, pipe_handle=\d+\)",
            cmd[-2],
        )
        is not None
    ):
        return None
    log = (proc / "fd/1").resolve(strict=True)
    if (
        not log.is_relative_to(folder)
        or (proc / "fd/2").resolve(strict=True) != log
        or not all(os.path.samefile(proc / f"fd/{i}", log) for i in (1, 2))
    ):
        return None
    env = (proc / "environ").read_bytes().split(b"\0")
    if f"SGLANG_CACHE_DIR={ROOT}/cache/a13/{uuid}".encode() not in env or any(
        v.startswith(b"CUDA_VISIBLE_DEVICES=")
        and v != f"CUDA_VISIBLE_DEVICES={uuid}".encode()
        for v in env
    ):
        return None
    proof = evidence(log, group, owner=folder)
    return proof if proof and proof[0] == uuid else None


def finish_attempt(folder, uuid):
    """The benchmark has exited. Never signal a process outside this attempt."""
    try:
        me = str(os.getpid())
        children = (PROC / me / "task" / me / "children").read_text().split()
    except OSError:
        return
    for child in children:
        pid = int(child)
        try:
            # waitpid rejects non-children even if a PID was reused.
            if os.waitpid(pid, os.WNOHANG)[0]:
                continue
            fd = os.pidfd_open(pid)
            try:
                proof = adopted_child(pid, folder, uuid)
                if (
                    proof
                    and adopted_child(pid, folder, uuid) == proof
                    and not os.waitpid(pid, os.WNOHANG)[0]
                ):
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                    print("returned interrupted service child", pid, proof, flush=True)
            finally:
                os.close(fd)
        except (OSError, KeyError, IndexError, ValueError, TypeError):
            continue


def orphan(pid):
    proc = PROC / str(pid)
    group = os.getpgid(pid)
    if (
        pid <= 1
        or group <= 1
        or group != os.getsid(pid)
        or (PROC / str(group)).exists()
        or proc.stat().st_uid != os.getuid()
        or (proc / "stat").read_text().rsplit(")", 1)[1].split()[1] != "1"
        or argv(proc) != ["sglang::scheduler"]
        or (proc / "cwd").resolve() != REPO
        or (proc / "exe").resolve() != Path(sys.executable).resolve()
    ):
        return None
    log = (proc / "fd/1").resolve(strict=True)
    if (proc / "fd/2").resolve(strict=True) != log:
        return None
    data = evidence(log, group)
    if data and ("CUDA_VISIBLE_DEVICES=" + data[0]).encode() in (
        proc / "environ"
    ).read_bytes().split(b"\0"):
        return data
    return None


def check(pid, sent, execute):
    proof = orphan(pid)
    if not proof or (pid, proof) in sent:
        return
    fd = os.pidfd_open(pid)
    try:
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        )
        if [s.strip() for s in apps.splitlines() if s.endswith(f", {pid}")] != [
            f"{proof[0]}, {pid}"
        ]:
            return
        if orphan(pid) != proof:
            return
        print(time.time(), "verified", HOST, pid, proof, "execute", execute, flush=True)
        if execute:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            sent.add((pid, proof))
            print(time.time(), "sent TERM", pid, flush=True)
    finally:
        os.close(fd)


def sweep(sent, execute):
    output = subprocess.check_output(
        ["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,comm="],
        text=True,
        timeout=8,
    )
    for line in output.splitlines():
        fields = line.split()
        if (
            len(fields) == 3
            and fields[1] == "1"
            and fields[2].startswith("sglang::schedul")
        ):
            try:
                check(int(fields[0]), sent, execute)
            except (
                OSError,
                ValueError,
                IndexError,
                KeyError,
                TypeError,
                subprocess.SubprocessError,
            ):
                continue


def main(execute):
    if (
        HOST not in PAPER_HOSTS
        or PAPER.resolve() != PAPER
        or Path.cwd() != REPO
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or read(PAPER / "approval.json")["env"]["sha"] != SHA
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != SHA
    ):
        raise RuntimeError("Not the approved paper environment")
    root = guard_directory(PAPER)
    sent = set()
    if not execute:
        sweep(sent, False)
        return
    suffix = "-quick" if os.environ.get("LOOPSPEC_QUICK") == "1" else ""
    if A10_EXTRA:
        suffix = "-extra"
    with (root / (".release-" + HOST + suffix + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while (PAPER / ("watch-" + HOST)).is_dir() and not (PAPER / "pause").exists():
            try:
                sweep(sent, True)
            except (OSError, subprocess.SubprocessError) as error:
                print(time.time(), "inventory unavailable", error, flush=True)
            time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    main(parser.parse_args().execute)
