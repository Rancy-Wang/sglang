"""Single-use, audited retirement of the inspected idle 128-token monitors."""

import os
import signal
import sys
import time
from pathlib import Path

import matrix2k as m
import psutil

# PIDs observed on these hosts before this campaign. Never match by name alone.
REVIEWED = {
    "a12": [
        47241,
        2268459,
        1850532,
        1908123,
        1908126,
        1850511,
        2894185,
        2873210,
        58944,
        209485,
        624508,
        840257,
        1850464,
        1850481,
        1850501,
        2885590,
        2885615,
        2885651,
        183173,
    ],
    "a13": [
        1730698,
        1709773,
        2207583,
        2344519,
        53737,
        444421,
        444443,
        444463,
        1751023,
        1773772,
        2207534,
        2207559,
        2207568,
        2685567,
        2685602,
        2685617,
        2731093,
        3372023,
        3974221,
    ],
}
OLD = "f4df24412d13df3fed18efb5ce4325cfb342a71f"
SAMPLING = "38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e"
PREFIX = m.HOME / "repo/sglang-fg-01a26ffa-paper"
SCRIPTS = {
    "dispatch.py",
    "paper_monitor.py",
    "watch_claims.py",
    "paper_rearm.py",
    "paper_release.py",
    "reap_detokenizer.py",
    "paper_progress.py",
    "paper_ouro26.py",
    "sampling_queue.py",
}


def identify(p):
    pid = p.pid
    argv = p.cmdline()
    cwd = Path(p.cwd())
    log = Path(os.readlink(f"/proc/{pid}/fd/1"))
    m.require(
        p.uids().real == p.uids().effective == os.getuid()
        and p.username() == "ruoxi07"
        and time.time() - p.create_time() > 86400,
        pid,
    )
    # setproctitle clears the unused original argv storage with NUL bytes.
    if argv[:1] == ["sglang::detokenizer"] and not any(argv[1:]):
        m.require(
            m.HOST == "a12"
            and pid == 183173
            and cwd == PREFIX
            and p.ppid() == 1
            and os.getsid(pid) == os.getpgid(pid) == 182531
            and not psutil.pid_exists(182531)
            and log
            == m.PAPER
            / OLD
            / "main__Ouro-2.6B-Thinking__HumanEval__8__sampling/full/ar/server-1797228144077283968.log",
            pid,
        )
    else:
        m.require(argv[0] == sys.executable, argv)
        i = 2 if argv[1] == "-u" else 1
        script = Path(argv[i])
        m.require(
            script.name in SCRIPTS and script.parent.name == m.LEGACY.name, script
        )
        sample = script.name == "sampling_queue.py"
        expected = m.HOME / "repo/sglang-fg-01a26ffa-sampling-pre" if sample else PREFIX
        m.require(
            cwd == expected
            and log.is_relative_to(m.PAPER / (SAMPLING if sample else OLD))
            and log.suffix == ".log",
            log,
        )
        if script.name == "dispatch.py":
            m.require(
                argv[i + 1 :]
                in (
                    ["main", "--cycles", "0", "--sha", OLD],
                    ["main", "--quick", "--sha", OLD, "--cycles", "0"],
                    ["main", "--finish-ouro26", "--sha", OLD],
                ),
                argv,
            )
        else:
            m.require(
                any(x in argv for x in ("--watch", "--report", "--execute")), argv
            )
    return {
        "pid": pid,
        "argv": argv,
        "started": p.create_time(),
        "cwd": str(cwd),
        "log": str(log),
        "sid": os.getsid(pid),
    }


def active_children(p):
    return any(child.status() != psutil.STATUS_ZOMBIE for child in p.children())


def main():
    root = m.checkout()
    execute = sys.argv[1:] == ["--execute"]
    m.require(execute or sys.argv[1:] == [], sys.argv)
    out = root / "retirement" / m.HOST
    for pid in REVIEWED[m.HOST]:
        if not psutil.pid_exists(pid):
            continue
        fd = os.pidfd_open(pid)
        try:
            p = psutil.Process(pid)
            data = identify(p)
            print(
                pid, Path(data["log"]).name, "children", len(p.children()), flush=True
            )
            path = out / f"{pid}.json"
            if not execute:
                m.once(path, data)
                continue
            m.require(m.read(path) == data, pid)
            # Wait for a quiet poll boundary. No descendant or shell is signalled.
            for _ in range(100):
                if not active_children(p):
                    break
                time.sleep(0.2)
            if active_children(p) or p.status() == psutil.STATUS_ZOMBIE:
                raise RuntimeError(("still active", pid))
            m.require(data == identify(p) and not active_children(p), pid)
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            p.wait(timeout=15)
            m.once(out / f"{pid}.retired.json", {"pid": pid, "time": time.time()})
        finally:
            os.close(fd)


if __name__ == "__main__":
    main()
