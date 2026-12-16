"""Observe the frozen queue. Only its own bench.py can receive an interrupt."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

SHA = "f4df24412d13df3fed18efb5ce4325cfb342a71f"
PAPER_HOSTS = ("a12", "a13", "a10")
# Physical index order, verified on A10. The live controllers own disjoint halves.
A10_CARDS = (
    "GPU-28724466-676c-013c-747a-ae88ed3f11ec",
    "GPU-148b5edb-ba34-b6a7-fbdd-17480baea43f",
    "GPU-7d4b6573-1ea1-7389-a083-e9eb003347cd",
    "GPU-70c9272b-3d2a-e46d-bf9b-411e3f17870c",
    "GPU-575dd5f1-b403-133c-30e6-0b044cde33d7",
    "GPU-82009e07-07c1-3a6c-5613-df2e45f63980",
    "GPU-cb6f61c7-9ca8-fe07-b00e-6f4b177a93e6",
    "GPU-e6c98e24-0316-204b-2aa5-a657d5b7a113",
)
HOST = socket.gethostname().split(".")[0].lower()
A10_EXTRA = os.environ.get("LOOPSPEC_A10_EXTRA") == "1"
if A10_EXTRA and HOST != "a10":
    raise RuntimeError("The extra A10 controller must run on A10")
PAPER = Path("/homes/ruoxi07/local/lcs/data_for_paper") / SHA
REPO = Path(os.environ.get("REPO", ".")).resolve()
HERE = REPO / "research/loopspec/experiments/2026-12-13-floodgates-lcsh-matrix"
if (
    HOST == "a10"
    or os.environ.get("LOOPSPEC_QUICK") == "1"
    or os.environ.get("LOOPSPEC_ADDENDUM") == "1"
):
    HERE = Path(__file__).resolve().parent
PROC = Path("/proc")


def guard_directory(base):
    if os.environ.get("LOOPSPEC_OURO26") == "1":
        from paper_schema import V2_SEGMENT

        root = base / V2_SEGMENT
        if (
            os.environ.get("LOOPSPEC_ADDENDUM") != "1"
            or HOST not in ("a12", "a13")
            or base != PAPER
            or root.resolve() != root
        ):
            raise RuntimeError("Invalid v2 guard scope")
        return root
    if os.environ.get("LOOPSPEC_ADDENDUM") != "1":
        return base
    from paper_ouro14 import EXTRA

    if HOST not in PAPER_HOSTS or EXTRA.resolve() != EXTRA or EXTRA.parent != base:
        raise RuntimeError("Bad addendum location")
    return EXTRA


def approved_device(host, uuid):
    return (
        host in PAPER_HOSTS
        and uuid.startswith("GPU-")
        and (host != "a10" or uuid in A10_CARDS)
    )


def local_device(host, uuid):
    """Scope active guards and new leases, never the historical ledger."""
    if host == "a10":
        return uuid in (A10_CARDS[4:] if A10_EXTRA else A10_CARDS[:4])
    return approved_device(host, uuid)


def read(p):
    return json.loads(p.read_bytes())


def argv(p):
    return (p / "cmdline").read_bytes().decode().rstrip("\0").split("\0")


def valid_worker(cmd, parent, job, launch, directory):
    uuid = job["uuid"]
    if HOST == "a10" and not local_device(HOST, uuid):
        return False
    if os.environ.get("LOOPSPEC_OURO26") == "1":
        from paper_schema import V2_WEIGHT, V2_METHOD, OURO26

        if (
            "--finish-ouro26" not in parent
            or directory.parents[2] != guard_directory(PAPER)
            or job.get("draft_sha256") != V2_WEIGHT
            or job["model"] != OURO26
            or job["methods"] != [V2_METHOD]
            or directory.name != V2_METHOD
        ):
            return False
    return (
        cmd
        == [
            sys.executable,
            str(HERE / "bench.py"),
            str(directory.parent),
            directory.name,
        ]
        and launch["cmd"] == cmd
        and job["stage"] == "main"
        and job["host"] == launch["host"] == HOST
        and job["env"]["sha"] == SHA
        and launch["uuid"] == uuid
        and parent[:3] == [sys.executable, str(HERE / "dispatch.py"), "main"]
        and "--worker" in parent
        and parent[parent.index("--worker") + 1] == uuid
        and "--sha" in parent
        and parent[parent.index("--sha") + 1] == SHA
    )


def live(directory, meta):
    p = PROC / str(meta["pid"])
    if p.stat().st_uid != os.getuid():
        return False
    cmd = argv(p)
    if cmd != meta["cmd"]:
        return False
    parent = PROC / (p / "stat").read_text().split()[3]
    if parent.stat().st_uid != os.getuid():
        return False
    job = read(directory.parent / "job.json")
    return (
        valid_worker(cmd, argv(parent), job, meta, directory)
        and (p / "cwd").resolve() == directory
        and ("CUDA_VISIBLE_DEVICES=" + job["uuid"]).encode()
        in (p / "environ").read_bytes().split(b"\0")
    )


def competition(directory, apps):
    if not apps:
        return False
    server = directory / "launch.json"
    if not server.exists():
        return True
    group = read(server)["pid"]
    for pid in apps:
        try:
            if (
                os.getpgid(pid) != group
                or (PROC / str(pid)).stat().st_uid != os.getuid()
            ):
                return True
        except ProcessLookupError:
            continue
    return False


def check(directory, path, apps, execute):
    meta = read(path)
    if not live(directory, meta):
        return
    with_pid = meta["pid"]
    if not execute:
        print("verified", directory, with_pid, flush=True)
    notice = path.with_suffix(".yield.json")
    if notice.exists() or not competition(directory, apps):
        return
    print("contested", directory, with_pid, apps, flush=True)
    if not execute:
        return
    fd = os.pidfd_open(with_pid)
    try:
        if live(directory, meta) and not (directory / "done.json").exists():
            signal.pidfd_send_signal(fd, signal.SIGINT)
            notice.write_text(
                json.dumps(dict(bench=with_pid, other=apps, time=time.time()))
            )
    finally:
        os.close(fd)


def lost_card(folder, failure):
    if "Assigned UUID still occupied" in failure["error"]:
        return True
    # Only the latest invocation of the failing method is eligible.
    for p in folder.glob("*/*/*.exit.json"):
        data = read(p)
        log = Path(data["log"])
        if str(log) not in failure["error"] or log.parent != p.parent:
            continue
        if data["uuid"] != failure["uuid"] or data["host"] != HOST:
            continue
        if data["exit"] == -2 and log.with_suffix(".launch.yield.json").exists():
            return True
        if (
            data["exit"] == 1
            and ("GPU " + data["uuid"] + " is unavailable")
            in log.read_text(errors="replace")[-2048:]
        ):
            return True
    return False


def run(execute):
    root = guard_directory(PAPER)
    assert HOST in PAPER_HOSTS and PAPER.resolve() == PAPER
    assert read(PAPER / "approval.json")["env"]["sha"] == SHA
    assert (
        subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
        == SHA
    )
    pending = {}
    while (PAPER / ("watch-" + HOST)).is_dir() and not (PAPER / "pause").exists():
        apps = {}
        try:
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
        except subprocess.SubprocessError as e:
            print("inventory unavailable", e, flush=True)
            if not execute:
                raise
            time.sleep(2)
            continue
        for line in raw.splitlines():
            if "," not in line or not line.split(",")[1].strip().isdigit():
                continue
            uuid, pid = line.split(",")
            apps.setdefault(uuid, []).append(int(pid))
        for p in (root / "locks").glob("main__*/owner.json"):
            try:
                if read(p)["host"] != HOST:
                    continue
                folder = root / p.parent.name
                info = read(folder / "binding.json")
                gpu = info["uuid"]
                if (
                    info["host"] != HOST
                    or not local_device(HOST, gpu)
                    or info["env"]["sha"] != SHA
                    or not apps.get(gpu)
                ):
                    continue
                for launch in folder.glob("*/*/*.launch.json"):
                    if not launch.with_name(
                        launch.name.replace(".launch.", ".exit.")
                    ).exists():
                        check(launch.parent, launch, apps[gpu], execute)
            except (OSError, ValueError, KeyError, IndexError):
                continue
        if A10_EXTRA or os.environ.get("LOOPSPEC_QUICK") == "1" or root != PAPER:
            # Extra and quick jobs use the original queue's retry loop. The independent
            # addendum handles proven interruptions under its own lease.
            if not execute:
                return
            time.sleep(1)
            continue
        for name, proc in list(pending.items()):
            if proc.poll() is not None:
                print("rearm", name, proc.returncode, flush=True)
                del pending[name]
        for f in PAPER.glob("main__*/failed.json"):
            try:
                group = f.parent.name
                if group in pending or (PAPER / "locks" / group).exists():
                    continue
                failure = read(f)
                if failure["host"] != HOST or not lost_card(f.parent, failure):
                    continue
                print("preemption", group, failure["uuid"], flush=True)
                if execute:
                    pending[group] = subprocess.Popen(
                        [
                            sys.executable,
                            str(HERE / "dispatch.py"),
                            "main",
                            "--sha",
                            SHA,
                            "--retry",
                            group,
                        ],
                        cwd=REPO,
                    )
            except (OSError, ValueError, KeyError):
                continue
        if not execute:
            break
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args().execute)
