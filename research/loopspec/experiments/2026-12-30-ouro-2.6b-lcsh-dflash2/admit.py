"""CPU-only while waiting. No polling of any training process or CUDA device."""

import csv
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from threading import Event

from audit import ROOT, read, sha
from contract import SPEC_SHA, provenance

VAR = ROOT.parent / "2026-12-26-varloop-dflash2"
HOST = socket.gethostname().split(".")[0].lower()
HOME = ROOT / "relay"
HOLDOUT_SHA = "15695dd6e83a055ca4e3767c8ca18d3470b2ef0e005a229fe1baf164e5b799a3"
WARM_SHA = "96f8ea5f449a28cbcc4189caa17dbac24690e3301fb9aedea4b374f19558235d"


def ready(host, var=VAR):
    if host not in ("a10", "a11"):
        raise PermissionError(host)
    rc = {h: var / f"logs/vl-{h}-s2-chain-r18.rc" for h in ("a10", "a11")}
    export = var / "evidence/varloop-stage2-export.json"
    paired = var / "results/paired"
    for marker in rc.values():
        if marker.is_file() and marker.read_text().strip() not in ("", "0"):
            raise RuntimeError(f"predecessor failed: {marker}")
    if not (
        rc["a11"].is_file()
        and rc["a11"].read_text().strip() == "0"
        and export.is_file()
        and (paired / "suite.json").is_file()
    ):
        return "wait"
    record = read(export)
    assert record["reload"]["passed"] is True and record["reload"]["cases"]
    assert record["recipe"]["stage"] == 2 and record["recipe"]["total_steps"] == 4689
    assert (
        record["wandb"]["status"] == "finished"
        and record["wandb"]["wandb_last_uploaded_step"] == 4689
    )
    assert (
        record["source"] == record["reload"]["source"]
        and record["files"]
        and record["checkpoint_sha256"]
    )
    assert read(paired / "suite.json")
    report = paired / "report.json"
    if report.is_file():
        result = read(report)
        assert result["passed"] is True and result["source"] == record["source"]
        assert (
            result["rows"]
            and result["devices"]
            and (paired / "paired-metrics.csv").stat().st_size > 0
        )
        if rc["a10"].is_file() and rc["a10"].read_text().strip() == "0":
            return "released"
    if host == "a11" and not rc["a10"].exists() and not report.exists():
        return "pilot"
    return "wait"


def check_cpu():
    source = provenance()
    assert (
        os.environ["OL30_PIN"] == source["sglang"] and source["specforge"] == SPEC_SHA
    )
    assert os.environ.get("TMUX") and HOST in ("a10", "a11")
    assert (
        sha(ROOT / "evidence/holdout.json") == HOLDOUT_SHA
        and sha(ROOT / "evidence/warm-start.json") == WARM_SHA
    )
    receipt = read(ROOT / f"evidence/gate1-{source['sglang']}.json")
    cases = receipt["real_cpu_cases"]
    assert len(cases) == 8 and {(r["h"], r["W"]) for r in cases} == {
        (h, w) for h in range(1, 5) for w in [7, 8]
    }
    pure = next(r for r in cases if (r["h"], r["W"]) == (1, 8))
    assert pure["loss"] == pure["pure_loss"]
    assert receipt["source"] == source and receipt["passed"] is True
    return source


def waiting(fn, deadline, interval=30):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        try:
            result = fn()
            if result:
                return result
        except BlockingIOError as exc:
            print("Occupied, waiting", exc, flush=True)
        Event().wait(interval)
    raise TimeoutError(str(fn))


def permitted(early):
    state = ready(HOST)
    return state == "released" or (state == "pilot" and early and HOST == "a11")


def command(*args):
    return subprocess.check_output(args, timeout=30, text=True).strip()


def swap_counters():
    stats = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("pswpin", "pswpout"):
            stats[parts[0]] = int(parts[1])
    assert set(stats) == {"pswpin", "pswpout"}
    return stats


def check_host_memory(mem=None, sample_seconds=1.0):
    if mem is None:
        mem = {
            line.split(":")[0]: int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemAvailable:", "SwapTotal:", "SwapFree:"))
        }
    if mem["MemAvailable"] < 128 * 1024**2:
        raise BlockingIOError(mem)
    swap_pages = 0
    if mem["SwapTotal"] - mem["SwapFree"] > 4 * 1024**2:
        if mem["MemAvailable"] < 256 * 1024**2:
            raise BlockingIOError(mem)
        before = swap_counters()
        Event().wait(sample_seconds)
        after = swap_counters()
        swap_pages = (after["pswpin"] - before["pswpin"]) + (
            after["pswpout"] - before["pswpout"]
        )
        if swap_pages > 1024:
            raise BlockingIOError({"mem": mem, "swap_pages_1s": swap_pages})
    return mem, swap_pages


def free_node(early=False, indices=tuple(range(8))):
    assert permitted(early) and os.environ.get("TMUX") and __debug__
    mem, swap_pages = check_host_memory()
    if (
        shutil.disk_usage(ROOT).free < 150 * 2**30
        or shutil.disk_usage("/dev/shm").free < 32 * 2**30
    ):
        raise BlockingIOError("low disk")
    rows = command(
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu,ecc.errors.uncorrected.volatile.total",
        "--format=csv,noheader,nounits",
    )
    clients = command(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    )
    pmon = command("nvidia-smi", "pmon", "-c", "1", "-s", "u")
    ids = {}
    for i, uuid, name, m, u, ecc in csv.reader(
        rows.splitlines(), skipinitialspace=True
    ):
        i = int(i)
        if i in indices:
            pids = [
                r.split()[1:3]
                for r in pmon.splitlines()
                if r.strip() and r.split()[0] == str(i)
            ]
            if (
                "A100" not in name
                or "80GB" not in name
                or not uuid.startswith("GPU-")
                or int(m) > 4
                or int(u)
                or int(ecc)
                or uuid in clients
                or pids != [["-", "-"]]
            ):
                raise BlockingIOError(f"{HOST} gpu {i} is not free and healthy")
            ids[str(i)] = uuid
    assert set(ids) == set(map(str, indices)) and len(set(ids.values())) == len(indices)
    ports = command("ss", "-Hltn")
    return {
        "host": HOST,
        "gpus": ids,
        "memory_kib": mem,
        "swap_pages_1s": swap_pages,
        "listeners": len(ports.splitlines()),
        "time": time.time(),
    }


def check_gpu(gpu):
    assert HOST == "a11" or permitted(False)
    expected = (
        read(HOME / "pilot-admit.json")
        if HOST == "a11" and not (HOME / f"formal-{HOST}.json").exists()
        else read(HOME / f"formal-{HOST}.json")
    )

    def test():
        got = free_node(True, (gpu,))["gpus"][str(gpu)]
        assert expected["gpus"][str(gpu)] == got
        return got

    return waiting(test, 180, 3)
