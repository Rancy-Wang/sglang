"""Serial single-GPU profiler for Huginn-3.5B (+ Raven B=1 Greedy control).

Reuses the exact pinned runtime checkout (5fd83a2299) and Track A MATH-500 inputs.
Never modifies production code or formal 2K tables.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parent
sys.path.insert(0, str(EXP_ROOT / "2026-12-20-paper-main-2k"))
import matrix2k as m
import measure2k as measure
from matrix2k import read, require, save
from measure2k import bench

CARDS = {"a12": range(8), "a13": range(1, 8)}
m.devices.VALID = CARDS
SHA = "5fd83a2299127e577f016b9c98b0ea5bdf2f6d46"
RUNTIME = m.HOME / "repo/sglang-raven-huginn-lcsh-2k"
BASE = m.PAPER / "max2048" / m.BASE_SHA
RH_ROOT = BASE.parent / ("raven-huginn-dflash2-lcsh-" + SHA)
LOG_ROOT = m.HOME / "experiments/loopspec" / HERE.name
HOST = m.HOST
DRIVER = HERE.parents[3]
DRAFTS = {
    m.HUG: ("Huginn-3.5B-DFlash2-onpolicy100k", "77b48dfef6239ee2ba0ce42528cf185ee66b17fce288d386452c7c7e194642e4"),
    m.RAVEN: ("Raven-Llama-3.2-DFlash2-onpolicy100k", "894dc3b718f729e2935777de63a43636535bcd4d1f4db30900d46859c7a35c85"),
}
STOPS = {m.RAVEN: [128001, 128009], m.HUG: [65505, 65508]}

os.environ.update(ROOT=str(BASE), REPO=str(RUNTIME))


def git(path, *args):
    return m.devices.command("git", "-C", str(path), *args)


def check_env():
    require(HOST in CARDS and m.devices.command("hostname", "-f") == HOST + ".mit.edu", "host")
    for p in (DRIVER, RUNTIME):
        require(git(p, "branch", "--show-current") == "loopspec-test", ("branch", p))
        require(not git(p, "status", "--porcelain"), ("dirty", p))
    require(git(RUNTIME, "rev-parse", "HEAD") == SHA, "runtime sha")
    pkg = (
        subprocess.check_output(
            [sys.executable, "-c", "import sglang; print(sglang.__file__)"],
            env={**os.environ, "PYTHONPATH": str(RUNTIME / "python")},
            text=True,
        )
        .strip()
        .splitlines()[-1]
    )
    require(Path(pkg).resolve() == RUNTIME / "python/sglang/__init__.py", ("pkg", pkg))
    print("env_ok", HOST, pkg, SHA, git(DRIVER, "rev-parse", "HEAD"), flush=True)


def load_inputs(model, dataset="MATH-500"):
    base_manifest = read(BASE / "manifest.json")
    info = base_manifest["models"][model]
    short = m.SHORT[model]
    src = BASE / "inputs" / short / f"{dataset}.json"
    require(m.sha(src) == info["inputs"][dataset]["sha256"], ("inputs", model, dataset))
    return [x["input_ids"] for x in read(src)], info


def build_cli(model, method, b, port, ctx):
    args = bench.service_command(model, "ar" if method != "lcs" else "lcs", port, b, ctx)
    if method in ("dflash2", "lcsh-dflash2"):
        draft_name, draft_sha = DRAFTS[model]
        draft_path = m.HOME / "models" / draft_name
        require(m.sha(draft_path / "model.safetensors") == draft_sha, ("draft", model))
        args += [
            "--speculative-algorithm",
            measure.ALGO[method],
            "--speculative-draft-model-path",
            str(draft_path),
        ]
        if method == "dflash2":
            args += ["--speculative-dflash-block-size", "8"]
        else:
            args += ["--lcs-draft-variant", "dflash2", "--lcsh-verify-width", "8"]
    return args


def wait_idle(card, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        try:
            cur = m.devices.inventory(card["index"])
            require(cur["uuid"] == card["uuid"], ("uuid drift", cur, card))
            return cur
        except BlockingIOError as exc:
            info = exc.args[0] if exc.args else ()
            if (
                len(info) >= 5
                and info[1] == card["uuid"]
                and info[2] == "0"
                and not info[4]
                and time.monotonic() < deadline
            ):
                time.sleep(2)
                continue
            raise


def run_service(tag, model, mode, method, service_b, eval_batches, card):
    rows_bank, model_info = load_inputs(model, "MATH-500")
    longest = max(len(x) for x in rows_bank[: max(eval_batches) * 2])
    ctx = m.context(model, "MATH-500", longest)
    port = bench.paired_port(card["index"])
    args = build_cli(model, method, service_b, port, ctx)
    url = f"http://127.0.0.1:{port}"
    attempt = LOG_ROOT / "runs" / tag
    attempt.parent.mkdir(parents=True, exist_ok=True)
    expected = [attempt / f"b{b}-t{t}.json" for b in eval_batches for t in (-1, 0, 1)]
    if attempt.exists() and all(p.exists() for p in expected):
        origin = read(attempt / "origin.json")
        if origin.get("runtime_sha") == SHA and origin.get("binding", {}).get("uuid") == card["uuid"]:
            print("skip_done", tag, flush=True)
            return
    if attempt.exists():
        raise FileExistsError(f"Attempt directory already exists: {attempt}")
    wait_idle(card)
    env = {
        "CXX": "/usr/bin/g++-13",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SGLANG_RECURRENT_AR_CDB": "0",
        "SGLANG_CACHE_DIR": str(LOG_ROOT / "cache" / card["uuid"]),
        "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER": "0",
        "SGLANG_LCS_PRECAPTURE_SAMPLING": str(
            int(method in ("lcs", "lcsh-dflash2") and mode == "sampling")
        ),
        "SGLANG_LCS_HOST_TIMING": "1",
        "SGLANG_LCS_CYCLE_PROFILE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "REPO": str(RUNTIME),
    }
    if method != "ar":
        env.update(
            AUDIT_PROBE="timed",
            PYTHONPATH=str(HERE / "hooks") + ":" + str(RUNTIME / "python"),
        )
    else:
        env["PYTHONPATH"] = str(RUNTIME / "python")

    with m.devices.supervised(attempt, card["index"], port, args, extra_env=env) as (
        proc,
        guard,
        pre,
    ):
        require(pre["uuid"] == card["uuid"], ("uuid drift", pre, card))
        save(
            attempt / "origin.json",
            {
                "tag": tag,
                "model": model,
                "mode": mode,
                "method": method,
                "service_b": service_b,
                "eval_batches": list(eval_batches),
                "binding": card,
                "runtime_sha": SHA,
                "driver_sha": git(DRIVER, "rev-parse", "HEAD"),
                "env": env,
                "context": ctx,
            },
        )
        log = attempt / "service.log"
        deadline = time.monotonic() + 1400
        while True:
            guard.ready()
            require(proc.poll() is None and time.monotonic() < deadline, ("server failed", tag))
            if "The server is fired up and ready to roll!" in log.read_text(errors="replace"):
                break
            time.sleep(1)
        bench.listener(proc, port)
        with bench.http(url, "/get_server_info", timeout=30) as response:
            info = json.load(response)
        bench.verify_info(info, args)
        save(attempt / "info.json", info)
        print("ready", tag, flush=True)

        with log.open(errors="replace") as stream:
            for b in eval_batches:
                for trial in (-1, 0, 1):
                    ids = rows_bank[max(0, trial) * b : max(0, trial) * b + b]
                    limit = 32 if trial < 0 else 256
                    stream.seek(0, os.SEEK_END)
                    begin = stream.tell()
                    metrics = measure.run_batch(
                        proc,
                        guard,
                        stream,
                        url,
                        ids,
                        method,
                        mode == "sampling",
                        limit,
                        set(),
                    )
                    guard.finish()
                    require(
                        metrics["output_tokens"] == limit * b and not metrics["num_retractions"],
                        ("bad metrics", tag, b, trial),
                    )
                    end = stream.tell()
                    rec = {
                        "tag": tag,
                        "model": model,
                        "mode": mode,
                        "method": method,
                        "service_b": service_b,
                        "batch": b,
                        "trial": trial,
                        "limit": limit,
                        "start": begin,
                        "end": end,
                        "decode_s": metrics["decode_s"],
                        "whole_decode_tok_s": metrics["whole_decode_tok_s"],
                        "live_B_tok_s": metrics["live_B_tok_s"],
                        "accept_length": metrics["accept_length"],
                        "verify_cycles": metrics["verify_cycles"],
                        "active_row_cycles": metrics["active_row_cycles"],
                        "num_retractions": metrics["num_retractions"],
                        "decode_peak_running": metrics["decode_peak_running"],
                    }
                    save(attempt / f"b{b}-t{trial}.json", rec)
                    print(
                        f"done {tag} b={b} t={trial} tok/s={rec['whole_decode_tok_s']:.2f} "
                        f"AL={rec['accept_length']:.3f} cycles={rec['verify_cycles']}",
                        flush=True,
                    )
    print("closed", tag, flush=True)


def main(gpu_index_str):
    gpu_index = int(gpu_index_str)
    check_env()
    card = m.devices.inventory(gpu_index)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    save(LOG_ROOT / "binding.json", {"host": HOST, "card": card, "runtime_sha": SHA})
    jobs = []
    for mode in ("greedy", "sampling"):
        for method in ("ar", "dflash2", "lcs", "lcsh-dflash2"):
            jobs.append((f"huginn-{mode}-{method}", m.HUG, mode, method, 8, (1, 8)))
    for method in ("ar", "dflash2", "lcsh-dflash2"):
        jobs.append((f"raven-greedy-{method}", m.RAVEN, "greedy", method, 1, (1,)))
    for spec in jobs:
        run_service(*spec, card)
    print("ALL_PROFILE_JOBS_DONE", len(jobs), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
