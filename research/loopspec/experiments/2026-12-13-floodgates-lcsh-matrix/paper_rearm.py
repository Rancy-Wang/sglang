"""Recover only proven exit-1 startup interruptions missed by watch_claims."""

import argparse
import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from watch_claims import (
    PAPER_HOSTS,
    A10_EXTRA,
    local_device,
    HERE,
    HOST,
    PAPER,
    REPO,
    SHA,
    read,
)


def evidence(folder, failure):
    """Pure check, also usable with archived failure records."""
    if failure["host"] != HOST or folder.parent != PAPER or folder.resolve() != folder:
        return None
    binding = read(folder / "binding.json")
    if (
        not folder.name.startswith("main__")
        or binding["stage"] != "main"
        or binding["env"]["sha"] != SHA
        or (HOST == "a10" and not local_device(HOST, binding["uuid"]))
        or binding["host"] != HOST
        or binding["uuid"] != failure["uuid"]
    ):
        return None
    last = failure["error"].rstrip().splitlines()[-1]
    m = re.search(r", 1, '([^']+\.log)'\)$", last)
    if not m:
        return None
    log = Path(m[1])
    sub = log.parent.parent
    method = log.parent.name
    if (
        log.resolve() != log
        or sub.parent != folder
        or sub.name not in ("full", "tail")
        or not log.stem.isdecimal()
        or method not in binding["methods"]
        or last != "RuntimeError: " + repr((folder.name, method, 1, str(log)))
    ):
        return None
    notice = log.with_suffix(".launch.yield.json")
    if not notice.is_file():
        return None
    event = read(notice)
    launch = read(log.with_suffix(".launch.json"))
    exit_info = read(log.with_suffix(".exit.json"))
    expected = [sys.executable, str(HERE / "bench.py"), str(sub), method]
    if (
        launch["cmd"] != expected
        or launch["log"] != str(log)
        or launch["host"] != HOST
        or launch["uuid"] != binding["uuid"]
        or launch["pid"] != event["bench"]
        or not event["other"]
        or not launch["start"] <= event["time"] <= exit_info["end"] <= failure["time"]
        or exit_info != {**launch, "exit": 1, "end": exit_info["end"]}
    ):
        return None
    tail = log.read_text(errors="replace").rstrip()
    if (
        not tail.endswith("\nKeyboardInterrupt")
        or not re.search(
            re.escape(str(HERE / "bench.py")) + r'", line \d+, in server\n', tail
        )
        or ("GPU " + launch["uuid"] + " is unavailable") in tail
    ):
        return None
    return log


def candidates():
    for f in PAPER.glob("main__*/failed.json"):
        group = f.parent
        try:
            if (PAPER / "locks" / group.name).exists() or (
                group / "result.json"
            ).exists():
                continue
            failure = read(f)
            log = evidence(group, failure)
            if (
                log
                and not (log.parent / "done.json").exists()
                and not (PAPER / "locks" / group.name).exists()
                and read(f) == failure
            ):
                yield group.name, log
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue


def run(execute):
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
    if not execute:
        print("verified", list(candidates()))
        return
    suffix = "-quick" if os.environ.get("LOOPSPEC_QUICK") == "1" else ""
    if A10_EXTRA:
        suffix = "-extra"
    with (PAPER / (".interrupt-" + HOST + suffix + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = {}
        attempted = set()
        while (PAPER / ("watch-" + HOST)).is_dir() and not (PAPER / "pause").exists():
            for name, proc in list(pending.items()):
                if proc.poll() is not None:
                    print("rearm", name, proc.returncode, flush=True)
                    del pending[name]
            for name, log in candidates():
                if name in pending or log in attempted:
                    continue
                attempted.add(log)
                print("verified interruption", time.time(), name, log, flush=True)
                pending[name] = subprocess.Popen(
                    [
                        sys.executable,
                        str(HERE / "dispatch.py"),
                        "main",
                        "--sha",
                        SHA,
                        "--retry",
                        name,
                    ],
                    cwd=REPO,
                )
            time.sleep(3)
        for name, proc in pending.items():
            print("rearm", name, proc.wait(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args().execute)
