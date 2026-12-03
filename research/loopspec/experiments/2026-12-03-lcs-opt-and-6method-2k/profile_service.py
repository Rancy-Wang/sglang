"""Read-only historical/current server acquisition on one fixed GPU.

One server per method, shared graph buckets across batch sizes. Performance and
instrumented profile are separate invocations. Every SSE event is retained.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import bench_sglang_4methods as bench

HERE = Path(__file__).resolve().parent


def idle(gpu, deadline=90):
    end = time.monotonic() + deadline
    while True:
        try:
            return bench.require_idle(gpu)
        except RuntimeError:
            if time.monotonic() >= end:
                raise
            time.sleep(1)


def acquire(args, method):
    directory = args.output / method
    directory.mkdir(parents=True, exist_ok=False)
    snapshot = idle(args.gpu)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip()
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=args.repo, text=True)
    if tracked:
        raise RuntimeError(f"Runtime worktree has tracked changes: {tracked}")
    legacy = (args.repo / "python/sglang/srt/speculative/lcs_v2_worker.py").exists()
    if args.legacy_math and not (legacy and method == "lcs"):
        raise ValueError("--legacy-math is only for the legacy LCS worker")
    if legacy and method == "lcs" and not args.legacy_math:
        raise ValueError("Legacy LCS requires explicit --legacy-math native/default-diagnostic")
    command = bench.build_command(args, method, max(args.batches))
    if legacy and method == "lcs":
        command[command.index("LCS")] = "LCS_V2"
    if args.decoupled_layers is not None and method != "ar":
        command += ["--lcs-decoupled-layers", str(args.decoupled_layers)]
    command[command.index("--stream-interval") + 1] = str(args.stream_interval)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(args.repo / "python"),
               SGLANG_CACHE_DIR=str(args.cache_dir), SGLANG_RECURRENT_AR_CDB="0")
    for name in ("SPECVQ_GEMM_FULL_PRECISION", "SPECVQ_INVARIANT_MATH", "SGLANG_LCS_DEBUG_INVARIANT_LINEAR",
                 "SGLANG_LCS_AR_EQUIVALENT_VERIFY", "SGLANG_RECURRENT_TRACE", "SGLANG_LCS_CYCLE_PROFILE",
                 "SGLANG_LCS_HOST_TIMING", "LCS_DIAGNOSTIC_NATIVE_LEGACY", "LCS_DIAGNOSTIC_TRACE_COMPAT"):
        env.pop(name, None)
    if args.legacy_math == "native":
        env["LCS_DIAGNOSTIC_NATIVE_LEGACY"] = "1"
    if args.profile:
        env.update(SGLANG_RECURRENT_TRACE="1", SGLANG_PROFILE_V2="0",
                   SGLANG_LCS_CYCLE_PROFILE="1", SGLANG_LCS_HOST_TIMING="1",
                   LCS_DIAGNOSTIC_TRACE_COMPAT="1")
    if args.profile or args.legacy_math == "native":
        env["PYTHONPATH"] = str(HERE / "profile_hooks") + ":" + env["PYTHONPATH"]
    data = json.loads(args.fixture.read_text())
    bench.save(directory / "fixture.json", data)
    bench.save(directory / "launch.json", {"sha": sha, "command": command, "gpu": snapshot,
        "host": socket.gethostname(), "env": {k: v for k, v in env.items() if k.startswith(("SGLANG", "LCS_DIAGNOSTIC")) or k in ("CUDA_HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "PYTHONPATH")},
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "diagnostic_only": args.profile or args.legacy_math == "default-diagnostic",
        "legacy_math": args.legacy_math, "driver_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
        "preflight": {"memory": subprocess.check_output(["free", "-b"], text=True),
                      "processes": subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"], text=True)}})
    process = None
    results = []
    log_path = directory / "server.log"
    url = f"http://127.0.0.1:{args.port}"
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=args.repo, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        bench.save(directory / "process.json", {"pid": process.pid})
        deadline = time.monotonic() + 1800
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"Server exited {process.returncode}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Ready log and health deadline")
            if "The server is fired up and ready to roll!" in log_path.read_text(errors="replace"):
                try:
                    with bench.http(url, "/get_server_info", timeout=5) as response:
                        server_info = json.load(response)
                    break
                except (OSError, ValueError):
                    pass
            time.sleep(1)
        bench.save(directory / "server-info.json", server_info)
        for batch in args.batches:
            cell = directory / f"B{batch}"
            cell.mkdir()
            inputs = data["input_ids"][str(args.length)]
            chosen = [inputs[i % len(inputs)] for i in range(batch)]
            cap = server_info.get("max_total_num_tokens")
            if cap is not None and cap < batch * (args.length + args.gen_len + 4):
                raise RuntimeError(f"KV capacity {cap} cannot admit B{batch}")
            warm, rows = bench.run_batch(url, chosen, "warmup", 32)
            bench.save(cell / "warmup.json", {"summary": warm, "rows": rows})
            for repeat in range(1 if args.profile else args.repeats):
                if args.profile:
                    with bench.http(url, "/start_profile", {"output_dir": str(cell / "trace"),
                        "activities": ["CPU", "GPU"], "profile_id": f"{method}-B{batch}",
                        "record_shapes": True, "with_stack": False, "detailed_annotations": True}) as response:
                        response.read()
                summary, rows = bench.run_batch(url, chosen, f"rep{repeat}", args.gen_len)
                if args.profile:
                    with bench.http(url, "/stop_profile", {}) as response:
                        response.read()
                acceptance = bench.extract_acceptance(rows, method)
                result = {"B": batch, "repeat": repeat, "method": method,
                          "diagnostic_only": args.profile or args.legacy_math == "default-diagnostic",
                          **summary, **acceptance}
                bench.save(cell / f"rep{repeat}.json", {"summary": result, "rows": rows})
                results.append(result)
                bench.save(directory / "results.json", results)
                print(json.dumps(result), flush=True)
        bench.save(directory / "execution.json", {"completed": True, "sha": sha})
    except BaseException as error:
        bench.save(directory / "execution.json", {"completed": False, "sha": sha, "error": repr(error)})
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
        bench.save(directory / "gpu-after.json", {"snapshot": idle(args.gpu)})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "model", "fixture", "output", "cache-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model-kind", choices=("ouro", "raven", "huginn"), required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--port", type=int, default=31491)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--methods", nargs="+", default=["ar", "lcs"])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16])
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--gen-len", type=int, default=128)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--memory-fraction", type=float, default=.90)
    p.add_argument("--context-length", type=int, default=4096)
    p.add_argument("--chunked-prefill-size", type=int, default=8192)
    p.add_argument("--stream-interval", type=int, default=1)
    p.add_argument("--init-mode", default="position")
    p.add_argument("--loopspec-depths", nargs="+", type=int)
    p.add_argument("--draft-model", type=Path)
    p.add_argument("--draft-checkpoint", type=Path)
    p.add_argument("--decoupled-layers", type=int)
    p.add_argument("--legacy-math", choices=("native", "default-diagnostic"))
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for method in args.methods:
        acquire(args, method)


if __name__ == "__main__":
    main()
