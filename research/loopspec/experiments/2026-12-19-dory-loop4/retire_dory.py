"""Validate the private A13 c277b2cf1 process tree before draining its servers."""

import os
import signal
import sys
import time
from pathlib import Path

import psutil
from devices import HOST, VALID, command
from mq_ab import OLD_SHA
from paper_matrix import GATE, PAPER, ROOT, read, require, verify_gate, workspace

PID = 1904645


def main(drain):
    require(HOST == "a13" and os.getuid() != 0 and not sys.flags.optimize, "host/user")
    dest = workspace()
    old = Path(os.environ["OLD"])
    require(dest.parent.name == GATE and not dest.exists(), "unexpected release")
    require(
        command("git", "-C", str(old), "rev-parse", "HEAD") == OLD_SHA
        and command("git", "-C", str(old), "branch", "--show-current")
        == "loopspec-test"
        and not command("git", "-C", str(old), "status", "--porcelain"),
        "old checkout",
    )
    if drain:
        print("A11 gate files", len(verify_gate()), flush=True)
    root = PAPER / OLD_SHA / "dory"
    hb = read(root / "heartbeat.json")
    require(
        hb["controller"] == PID and 0 <= time.time() - hb["time"] < 60, "old heartbeat"
    )
    paper = Path(os.environ["D"]) / "paper.py"
    controller = psutil.Process(PID)

    def check(p, cmd):
        require(
            p.username() == "ruoxi07"
            and p.uids().real == os.getuid()
            and p.cwd() == str(old)
            and p.environ().get("REPO") == str(old)
            and p.cmdline() == cmd
            and p.is_running(),
            "unexpected process",
        )
        print(p.pid, p.ppid(), cmd[:5], flush=True)

    control = [sys.executable, "-u", str(paper), "control"]
    check(controller, control)
    targets = []
    workers = []

    def verify_children():
        require(
            {p.pid for p in controller.children()}
            == {p for p, _ in hb["running"].values()},
            "worker change",
        )

    verify_children()
    for key, (pid, index) in hb["running"].items():
        b = read(root / "groups" / key / "binding.json")
        require(
            index in VALID["a13"]
            and (b["runtime_sha"], b["host"], b["index"], b["key"])
            == (OLD_SHA, "a13", index, key),
            key,
        )
        worker = psutil.Process(pid)
        check(worker, [sys.executable, "-u", str(old / paper), "worker", key])
        require(worker.ppid() == PID and os.getsid(pid) == pid, key)
        workers.append(worker)
        (service,) = worker.children()
        (path,) = (
            p.parent
            for p in (ROOT / OLD_SHA / "services" / key).glob("*/*/*/options.json")
            if read(p)["pid"] == service.pid and not (p.parent / "exit.json").exists()
        )
        cmd = read(path / "command.json")
        check(service, cmd)
        require(
            cmd[:5]
            == [sys.executable, "-u", "-m", "sglang.launch_server", "--model-path"]
            and cmd[5] == os.environ["M"]
            and service.ppid() == pid
            and os.getsid(service.pid) == os.getpgid(service.pid) == service.pid
            and service.environ()["CUDA_VISIBLE_DEVICES"] == b["uuid"]
            and read(path / "preflight.json")["uuid"] == b["uuid"],
            key,
        )
        for child in service.children(recursive=True):
            require(
                child.uids().real == os.getuid()
                and os.getsid(child.pid) == service.pid,
                "foreign child",
            )
        print("owned", key, index, b["uuid"], path, flush=True)
        targets.append((service, cmd))
    if not drain:
        return
    # pidfds cannot point to a different process if a numeric PID is recycled.
    handles = [
        (os.pidfd_open(p.pid), p, cmd) for p, cmd in [(controller, control), *targets]
    ]
    for _, p, cmd in handles:
        check(p, cmd)
    verify_children()
    for fd, p, _ in handles:
        print("drain", p.pid, flush=True)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        os.close(fd)
    # HTTP termination unwinds the owning workers' guard and lease contexts.
    gone, alive = psutil.wait_procs(
        [controller, *workers, *(p for p, _ in targets)], timeout=120
    )
    require(not alive, ("still active", alive))
    print("retired", sorted(p.pid for p in gone), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["inspect"], ["drain"]):
        raise SystemExit("choose inspect or drain")
    main(sys.argv[1] == "drain")
