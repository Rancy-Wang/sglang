"""Monitor one microprobe's GPU ownership; see docs/F14-gpu-monitor-plan.md.

Preflight requires CUDA_VISIBLE_DEVICES to equal the physical index exactly
and an idle physical GPU. The command runs in a new session;
two-second probes accept only its PID/group/descendants. A foreign GPU PID
causes SIGTERM of our group, never the foreign process. This is sampled
evidence, not a GPU reservation. There is no retry, timer change or service
cleanup support. Child stdout/stderr are inherited without interception.
PID attribution assumes a verified shared NVML/OS PID namespace. Unresolvable
GPU PIDs are monitoring failures, never evidence of foreign competition.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


INTERVAL = 2.0
TERM_GRACE = 10.0
GPU_FIELDS = ("index", "uuid", "name", "driver_version", "pstate",
              "utilization.gpu", "memory.used", "memory.total")
APP_FIELDS = ("pid", "process_name", "used_gpu_memory")


class StopRequested(Exception):
    def __init__(self, signum):
        self.signum = signum


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def pid_namespace(pid):
    info = {"pid": pid, "nspid": None, "pid_namespace": None}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("NSpid:"):
                info["nspid"] = list(map(int, line.split()[1:]))
        info["pid_namespace"] = os.readlink(f"/proc/{pid}/ns/pid")
    except OSError:
        pass
    return info


def query(gpu, kind, fields):
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), f"--query-{kind}=" + ",".join(fields),
         "--format=csv,noheader,nounits"],
        text=True, capture_output=True, timeout=10, check=True,
    )
    rows = []
    for values in csv.reader(result.stdout.splitlines()):
        if not values or not any(value.strip() for value in values):
            continue
        if len(values) != len(fields):
            raise RuntimeError(f"Unexpected nvidia-smi {kind} row: {values!r}")
        rows.append(dict(zip(fields, (value.strip() for value in values))))
    return rows


def process_table():
    result = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,pgid="], text=True, capture_output=True,
        timeout=5, check=True,
    )
    rows = {}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        pid, ppid, pgid = map(int, line.split())
        rows[pid] = {"ppid": ppid, "pgid": pgid}
    return rows


def owned_pids(child_pid, table):
    if child_pid is None:
        return set()
    owned = {child_pid}
    owned.update(pid for pid, row in table.items() if row["pgid"] == child_pid)
    while True:
        descendants = {pid for pid, row in table.items() if row["ppid"] in owned}
        new = descendants - owned
        if not new:
            return owned
        owned.update(new)


def probe(gpu, started, child=None, child_started=None):
    child_pid = child.pid if child is not None else None
    before = process_table()
    gpu_info = query(gpu, "gpu", GPU_FIELDS)
    if len(gpu_info) != 1 or int(gpu_info[0]["index"]) != gpu:
        raise RuntimeError("Physical GPU selection did not resolve to exactly one GPU")
    apps = query(gpu, "compute-apps", APP_FIELDS)
    after = process_table()
    # Two snapshots reduce false foreign classifications for an exiting child.
    # Unknown ancestry is conservatively foreign; do not retain stale PID IDs.
    owned = owned_pids(child_pid, before) | owned_pids(child_pid, after)
    for app in apps:
        app["pid"] = int(app["pid"])
        app["owned"] = app["pid"] in owned
        app["process"] = after.get(app["pid"], before.get(app["pid"]))
        app["ownership"] = ("owned" if app["owned"] else
                            "unknown" if app["process_name"].casefold() == "[not found]" else
                            "foreign" if app["process"] is not None else "unknown")
    now = time.monotonic()
    return {
        "time": utc_now(), "elapsed_s": now - started,
        "child_elapsed_s": None if child_started is None else now - child_started,
        "gpu_info": gpu_info[0], "apps": apps,
        "pids": sorted({app["pid"] for app in apps}),
        "owned_pids": sorted(owned),
        "foreign_pids": sorted({app["pid"] for app in apps if app["ownership"] == "foreign"}),
        "unknown_pids": sorted({app["pid"] for app in apps if app["ownership"] == "unknown"}),
    }


def save(path, receipt):
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temporary, path)


def stop_child(child, receipt, reason):
    # Do not send a signal after poll has reaped the root process: its PID/group
    # could subsequently be reused. Ordinary microprobe children share this group.
    if child is None or child.poll() is not None:
        return
    for signum, timeout in ((signal.SIGTERM, TERM_GRACE), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            break
        receipt["signals"].append({"time": utc_now(), "pgid": child.pid,
                                   "signal": int(signum), "reason": reason})
        try:
            child.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue
    child.poll()


def run(gpu, receipt_path, command):
    started = time.monotonic()
    environment = {name: os.environ.get(name) for name in (
        "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NVIDIA_VISIBLE_DEVICES")}
    device_mapping_valid = environment["CUDA_VISIBLE_DEVICES"] == str(gpu)
    receipt = {
        "physical_gpu_index": gpu, "command": command, "cwd": os.getcwd(),
        "environment": environment, "device_mapping_valid": device_mapping_valid,
        "started_at": utc_now(), "poll_interval_s": INTERVAL,
        "pre": None, "post": None, "probes": [], "foreign_pids": [],
        "child_pid": None, "child_returncode": None, "signals": [],
        "namespace": {"monitor": pid_namespace(os.getpid()), "child": None,
                      "attribution_contract": "NVML and OS PID identity must be independently verified for containers"},
        "identity_unknown": False, "unknown_pids": [],
        "identity_diagnostic": None,
        "completed": False, "contaminated": False, "state": "preflight",
        "errors": [],
    }
    # Reserve the exact requested path; never overwrite an earlier run receipt.
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    if not device_mapping_valid:
        reason = (f"CUDA_VISIBLE_DEVICES must equal {str(gpu)!r} exactly for --gpu {gpu}; "
                  f"received {environment['CUDA_VISIBLE_DEVICES']!r}. "
                  "Environment was not changed; no GPU query or child launch was attempted.")
        receipt["state"] = "invalid_device_mapping"
        receipt["errors"].append(reason)
        receipt["finished_at"] = utc_now()
        receipt["elapsed_s"] = time.monotonic() - started
        save(receipt_path, receipt)
        print(reason, file=sys.stderr, flush=True)
        return 98
    child, child_started = None, None
    interruption = None

    def observe(snapshot):
        unknown = snapshot["unknown_pids"]
        if unknown:
            receipt["identity_unknown"] = True
            receipt["unknown_pids"] = sorted(set(receipt["unknown_pids"]) | set(unknown))
            receipt["identity_diagnostic"] = (
                "Unresolved NVML PID: possible PID namespace mismatch or exited process; "
                "not evidence of foreign competition. Verify NVML PID against os.getpid/NSpid."
            )
        foreign = snapshot["foreign_pids"]
        if foreign:
            receipt["contaminated"] = True
            receipt["foreign_pids"] = sorted(set(receipt["foreign_pids"]) | set(foreign))
        return bool(foreign or unknown)

    try:
        receipt["pre"] = probe(gpu, started)
        if observe(receipt["pre"]):
            receipt["state"] = "identity_unknown" if receipt["identity_unknown"] else "preflight_busy"
        else:
            child = subprocess.Popen(command, start_new_session=True)
            child_started = time.monotonic()
            receipt["child_pid"] = child.pid
            receipt["namespace"]["child"] = pid_namespace(child.pid)
            receipt["state"] = "running"
            save(receipt_path, receipt)
            next_probe = child_started
            while True:
                snapshot = probe(gpu, started, child, child_started)
                receipt["probes"].append(snapshot)
                if observe(snapshot):
                    receipt["state"] = "identity_unknown" if receipt["identity_unknown"] else "contaminated"
                    stop_child(child, receipt, "gpu_pid_identity_unknown" if receipt["identity_unknown"] else "foreign_gpu_pid")
                    break
                save(receipt_path, receipt)
                if child.poll() is not None:
                    break
                next_probe += INTERVAL
                timeout = max(0.0, next_probe - time.monotonic())
                try:
                    child.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    pass
    except (KeyboardInterrupt, StopRequested) as exc:
        interruption = exc.signum if isinstance(exc, StopRequested) else signal.SIGINT
        receipt["state"] = "interrupted"
        stop_child(child, receipt, "monitor_interrupted")
    except Exception as exc:
        receipt["state"] = "monitor_failed"
        receipt["errors"].append(f"{type(exc).__name__}: {exc}")
        stop_child(child, receipt, "monitor_or_launch_failure")
    finally:
        try:
            receipt["post"] = probe(gpu, started, child, child_started)
            observe(receipt["post"])
        except Exception as exc:
            receipt["errors"].append(f"post: {type(exc).__name__}: {exc}")
        if child is not None:
            receipt["child_returncode"] = child.poll()
        receipt["finished_at"] = utc_now()
        receipt["elapsed_s"] = time.monotonic() - started
        receipt["completed"] = (child is not None and child.returncode == 0
                                and not receipt["contaminated"]
                                and not receipt["identity_unknown"]
                                and not receipt["errors"] and interruption is None)
        if receipt["completed"]:
            receipt["state"] = "completed"
        elif receipt["state"] == "running":
            receipt["state"] = ("identity_unknown" if receipt["identity_unknown"] else
                                "contaminated" if receipt["contaminated"] else
                                "monitor_failed" if receipt["errors"] else "child_failed")
        save(receipt_path, receipt)
    if interruption is not None:
        return 128 + int(interruption)
    if receipt["identity_unknown"]:
        return 98
    if receipt["contaminated"]:
        return 97
    if receipt["errors"] or child is None:
        return 98
    code = child.returncode
    return code if code is not None and code >= 0 else 128 - code if code is not None else 98


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="Physical nvidia-smi GPU index")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.gpu < 0 or not command:
        parser.error("Use --gpu NONNEGATIVE_INDEX --receipt PATH -- COMMAND ...")
    if args.receipt.exists():
        parser.error(f"Receipt already exists: {args.receipt}")

    def interrupted(signum, frame):
        raise StopRequested(signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    return run(args.gpu, args.receipt, command)


if __name__ == "__main__":
    sys.exit(main())
