"""Read-only hardware census and per-launch origin checks. Never signal other jobs."""

import csv
import io
import importlib.metadata as metadata
import os
import re
from pathlib import Path
import socket
import subprocess
import sys
import time

from prompts import ROOT, save
from watch_claims import A10_CARDS, PAPER_HOSTS

REPO = Path(os.environ["REPO"])
HOST = socket.gethostname().split(".")[0].lower()
PAPER = Path("/homes/ruoxi07/local/lcs/data_for_paper")
NFS = "s1-ib:/data_raid5/NFS/home"


def run_root(sha, main=False):
    if not main:
        return ROOT / "stage1" / sha
    if HOST not in PAPER_HOSTS or not re.fullmatch("[a-f0-9]{40}", sha):
        raise RuntimeError("Unverified formal host or commit")
    dst = PAPER / sha
    if not PAPER.is_dir() or dst.resolve() != dst:
        raise RuntimeError("Missing or redirected paper directory")
    mount = command("findmnt", "-n", "-T", str(PAPER), "-o", "SOURCE,FSTYPE").split()
    if mount != [NFS, "nfs4"]:
        raise RuntimeError(("Unexpected paper filesystem", mount))
    return dst


def command(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=30).strip()


def inventory():
    def query(kind, fields):
        text = command(
            "nvidia-smi",
            "--query-" + kind + "=" + fields,
            "--format=csv,noheader,nounits",
        )
        return list(csv.reader(io.StringIO(text), skipinitialspace=True))

    gpus = query("gpu", "index,uuid,memory.used,utilization.gpu")
    processes = query("compute-apps", "gpu_uuid,pid,used_memory")
    if (
        not gpus
        or any(len(r) != 4 for r in gpus)
        or any(len(r) != 3 for r in processes)
    ):
        raise ValueError("Incomplete NVML snapshot")
    used = {r[0] for r in processes}
    by_id = {
        uuid: dict(index=int(index), memory=int(memory), util=int(util))
        for index, uuid, memory, util in gpus
    }
    if (
        not used.issubset(by_id)
        or len(by_id) != len(gpus)
        or (HOST in ("a10", "a11", "a12", "a13") and len(by_id) != 8)
    ):
        raise ValueError("Invalid UUID or incomplete physical inventory")
    idle = [
        gpu
        for gpu, s in by_id.items()
        if gpu not in used and 0 <= s["memory"] <= 32 and s["util"] == 0
    ]
    # A13 has a per-device 9-11 MiB idle floor. Check the process monitor
    # too, including graphics clients and processes starting between queries.
    pmon = []
    if HOST == "a10":
        idle = [
            gpu
            for i, gpu in enumerate(A10_CARDS)
            if gpu in idle and by_id[gpu]["index"] == i
        ]
    if (
        HOST == "a10"
        or os.environ.get("LOOPSPEC_QUICK") == "1"
        or os.environ.get("LOOPSPEC_ADDENDUM") == "1"
        or any(by_id[gpu]["memory"] > 4 for gpu in idle)
    ):
        pmon = [
            line.split()[:3]
            for line in command("nvidia-smi", "pmon", "-c", "1").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        empty = {r[0] for r in pmon if len(r) == 3 and r[1:] == ["-", "-"]}
        busy = {r[0] for r in pmon if r[1:] != ["-", "-"]}
        idle = [gpu for gpu in idle if str(by_id[gpu]["index"]) in empty - busy]
    return dict(
        host=HOST, time=time.time(), gpus=by_id, apps=processes, pmon=pmon, idle=idle
    )


def identity(*, verified=None):
    def git(*args):
        return command("git", "--no-optional-locks", "-C", str(REPO), *args)

    if git("branch", "--show-current") != "loopspec-test" or git(
        "status", "--porcelain"
    ):
        raise RuntimeError("Wrong branch or dirty remote checkout")
    if git("remote", "get-url", "origin") not in (
        "https://github.com/Rancy-Wang/sglang.git",
        "git@github.com:Rancy-Wang/sglang.git",
    ):
        raise RuntimeError("Wrong repository")
    probe = "import sglang; print(sglang.__file__)"
    if verified is not None:
        # The paired controllers have already imported the frozen module.
        # Resolve it again in a fresh interpreter with the server's cwd.
        probe = (
            "from importlib.util import find_spec; print(find_spec('sglang').origin)"
        )
    imported = (
        subprocess.check_output(
            [sys.executable, "-c", probe],
            cwd=REPO,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            text=True,
            timeout=90,
        )
        .strip()
        .splitlines()[-1]
    )
    if Path(imported).resolve() != (REPO / "python/sglang/__init__.py").resolve():
        raise RuntimeError(imported)
    current = dict(
        sha=git("rev-parse", "HEAD"),
        python=sys.executable,
        sglang=imported,
        versions={
            k: metadata.version(k)
            for k in ("torch", "triton", "transformers", "sglang", "flashinfer-python")
        },
    )
    if verified is not None and current != verified:
        raise RuntimeError("Controller and worker environment differ")
    return current


def quick_environment(base, expected):
    from watch_claims import SHA, read

    if HOST != "a13" or os.environ.get("LOOPSPEC_QUICK") != "1":
        return None
    if (
        base != PAPER / SHA
        or expected["sha"] != SHA
        or read(base / "watch-a13" / "env.json") != expected
        or read(base / "approval.json")["env"] != expected
        or not (base / "quick" / "last-a13").is_file()
    ):
        raise RuntimeError("No approved controller environment")
    return expected


def preflight(directory, uuid, expected, *, main=False):
    base = run_root(expected["sha"], main)
    verified = quick_environment(base, expected) if main else None
    if (
        not directory.resolve().is_relative_to(base)
        or identity(verified=verified) != expected
    ):
        raise RuntimeError("Wrong output location or environment changed")
    info = dict(
        memory=command("free", "-h"),
        processes=command(
            "ps", "-eo", "user,pid,comm,%cpu,%mem", "--sort=-%cpu"
        ).splitlines()[:16],
        listeners=command("ss", "-ltnH"),
        disk=command("df", "-h", "/", str(base)),
        env=expected,
    )
    s = inventory()
    save(directory / "preflight.json", dict(**info, **s))
    if uuid not in s["idle"]:
        raise RuntimeError(f"GPU {uuid} is unavailable")
    return s


def fast_env(uuid):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        CXX="/usr/bin/g++-13",
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_RECURRENT_AR_CDB="0",
        SGLANG_CACHE_DIR=str(ROOT / "cache" / HOST / uuid),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    if HOST == "a10":
        if uuid not in A10_CARDS:
            raise RuntimeError("Unapproved A10 GPU")
        tools = ROOT.parent / "tp2-20261106/environment/venv/bin"
        env["PATH"] = os.pathsep.join(
            (str(Path(sys.executable).parent), str(tools), env["PATH"])
        )
        env["TRITON_CACHE_DIR"] = str(ROOT / "triton" / HOST)
    for key in (
        "DET",
        "SHARE",
        "SPECVQ_GEMM_FULL_PRECISION",
        "SPECVQ_INVARIANT_MATH",
        "SGLANG_LCS_DEBUG_INVARIANT_LINEAR",
        "SGLANG_LCS_AR_EQUIVALENT_VERIFY",
        "SGLANG_ENABLE_DETERMINISTIC_INFERENCE",
        "SGLANG_BATCH_INVARIANT",
        "TORCH_COMPILE_DISABLE",
        "SGLANG_LCS_TRACE_LOGITS",
        "SGLANG_LCS_GPU_PROFILE",
        "SGLANG_LCS_HOST_TIMING",
        "CALIB",
        "ADAPT_MAX",
    ):
        env.pop(key, None)
    return env
