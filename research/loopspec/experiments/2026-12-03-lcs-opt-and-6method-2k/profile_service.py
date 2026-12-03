"""Read-only historical/current server acquisition on one fixed GPU.

One server per method, shared graph buckets across batch sizes. Performance and
instrumented profile are separate invocations. Every SSE event is retained.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

import bench_sglang_4methods as bench

HERE = Path(__file__).resolve().parent


def run_batch(url, chosen, prefix, count, envelope=False, first_events=None, first_times=None,
              late_wave_size=0, failure_path=None):
    params = dict(temperature=0, top_k=1, top_p=1., ignore_eos=True, max_new_tokens=count)
    rows = [dict(rid=f"{prefix}-{i}", input_ids=ids, sampling_params=params,
                 output_ids=[], events=[], meta=None) for i, ids in enumerate(chosen)]
    if not 0 <= late_wave_size < len(rows) or (late_wave_size and (envelope or count < 2)):
        raise ValueError("Late-wave diagnostics need independent requests and a nonempty initial wave")
    initial_count = len(rows) - late_wave_size
    decode_ready = [threading.Event() for _ in range(initial_count)] if late_wave_size else []

    def consume(indices):
        selected = [rows[i] for i in indices]
        sent = time.perf_counter()
        for row in selected:
            row["sent"] = sent
        payload = dict(stream=True, sampling_params=params,
                       rid=[r["rid"] for r in selected] if envelope else selected[0]["rid"],
                       input_ids=[r["input_ids"] for r in selected] if envelope else selected[0]["input_ids"])
        with bench.http(url, "/generate", payload) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                event = json.loads(raw)
                if "error" in event:
                    raise RuntimeError(event)
                i = indices[event["index"]] if envelope else indices[0]
                row, meta = rows[i], event["meta_info"]
                assert meta["id"] == row["rid"], (meta["id"], row["rid"])
                n, current = meta["completion_tokens"], event.get("output_ids", [])
                row["output_ids"] = current if len(current) == n else row["output_ids"] + current
                assert len(row["output_ids"]) == n, (row["rid"], n)
                now = time.perf_counter()
                row["events"].append(dict(time=now, tokens=n))
                row["meta"] = meta
                if late_wave_size and i < initial_count and n > 1 and not decode_ready[i].is_set():
                    decode_ready[i].set()
                if first_events is not None and n > 0 and not first_events[i].is_set():
                    first_times[i] = now
                    first_events[i].set()

    try:
        if envelope:
            consume(list(range(len(rows))))
        else:
            with ThreadPoolExecutor(max_workers=len(rows)) as pool:
                futures = [pool.submit(consume, [i]) for i in range(initial_count)]
                if late_wave_size:
                    deadline = time.monotonic() + 1800
                    while not all(event.is_set() for event in decode_ready):
                        for future in futures:
                            if future.done():
                                future.result()
                        if all(future.done() for future in futures):
                            raise RuntimeError("Initial wave ended before generating a decode token")
                        if time.monotonic() > deadline:
                            raise TimeoutError("Initial-wave decode barrier")
                        time.sleep(.001)
                    futures += [pool.submit(consume, [i]) for i in range(initial_count, len(rows))]
                for future in futures:
                    future.result()
        for row in rows:
            assert len(row["output_ids"]) == count and row["meta"]["finish_reason"], row["rid"]
    except BaseException as error:
        if failure_path is not None:
            bench.save(failure_path, {"error": repr(error), "rows": rows})
        raise
    firsts = [next(e["time"] for e in r["events"] if e["tokens"] > 0) for r in rows]
    start, end = max(firsts), max(r["events"][-1]["time"] for r in rows)
    at = lambda t: [max((e["tokens"] for e in r["events"] if e["time"] <= t), default=0) for r in rows]
    consumed = at(start)
    valid = end > start and all(0 < n < count for n in consumed)
    whole_tokens = count * len(rows) - sum(consumed)
    live_end = min(r["events"][-1]["time"] for r in rows)
    live_s, live_tokens = max(0., live_end - start), sum(at(live_end)) - sum(consumed)
    e2e = end - min(r["sent"] for r in rows)
    return dict(decode_valid=valid, whole_decode_tok_s=whole_tokens / (end-start) if valid else None,
                whole_decode_tokens=whole_tokens, whole_decode_seconds=end-start,
                live_B_tok_s=live_tokens / live_s if live_s else None, live_B_tokens=live_tokens,
                live_B_seconds=live_s, e2e_tok_s=count*len(rows)/e2e, e2e_seconds=e2e,
                retractions=sum(r["meta"].get("num_retractions", 0) for r in rows)), rows


def measured_batch(args, url, chosen, prefix, cell, method):
    diagnostic = args.profile or args.events
    if not diagnostic:
        return run_batch(url, chosen, prefix, args.gen_len, args.envelope,
                         late_wave_size=args.late_wave_size, failure_path=cell / "failed-stream.json")
    first_events = [threading.Event() for _ in chosen]
    first_times = [None for _ in chosen]
    transition = {"before_prefill": args.profile_before_prefill, "event_only": args.events}
    payload = dict(output_dir=str(cell / "trace"), activities=["CUDA_PROFILER"] if args.events else ["CPU", "GPU"],
                   profile_id=f"{method}-B{len(chosen)}", record_shapes=True, with_stack=False,
                   detailed_annotations=True)

    def start():
        transition["start_request_time"] = time.perf_counter()
        with bench.http(url, "/start_profile", payload) as response:
            transition["start_response"] = response.read().decode()
        transition["start_response_time"] = time.perf_counter()
        transition["first_token_times"] = list(first_times)

    started = False
    try:
        if args.profile_before_prefill:
            start()
            started = True
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_batch, url, chosen, prefix, args.gen_len,
                                 args.envelope, first_events, first_times,
                                 args.late_wave_size, cell / "failed-stream.json")
            if not started:
                deadline = time.monotonic() + 1800
                while not all(event.is_set() for event in first_events):
                    if future.done():
                        future.result()
                        raise RuntimeError("Batch completed before all first-token events")
                    if time.monotonic() > deadline:
                        raise TimeoutError("First-token barrier")
                    time.sleep(.001)
                start()
                started = True
            return future.result()
    finally:
        if started:
            with bench.http(url, "/stop_profile", {}) as response:
                transition["stop_response"] = response.read().decode()
        bench.save(cell / "profile-transition.json", transition)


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
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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
                 "SGLANG_LCS_HOST_TIMING", "LCS_DIAGNOSTIC_NATIVE_LEGACY", "LCS_DIAGNOSTIC_TRACE_COMPAT",
                 "LCS_DIAGNOSTIC_NO_COALESCE"):
        env.pop(name, None)
    if args.legacy_math == "native":
        env["LCS_DIAGNOSTIC_NATIVE_LEGACY"] = "1"
    if args.profile or args.events:
        env.update(SGLANG_RECURRENT_TRACE="1", SGLANG_PROFILE_V2="0",
                   SGLANG_LCS_CYCLE_PROFILE="1" if args.profile or args.graph_events else "0",
                   SGLANG_LCS_HOST_TIMING="1" if args.profile else "0",
                   LCS_DIAGNOSTIC_TRACE_COMPAT="1")
    if args.no_coalesce:
        env.update(LCS_DIAGNOSTIC_TRACE_COMPAT="1", LCS_DIAGNOSTIC_NO_COALESCE="1")
    if args.envelope:
        env["SGLANG_ENABLE_COLOCATED_BATCH_GEN"] = "1"
    if args.profile or args.events or args.no_coalesce or args.legacy_math == "native":
        env["PYTHONPATH"] = str(HERE / "profile_hooks") + ":" + env["PYTHONPATH"]
    data = json.loads(args.fixture.read_text())
    bench.save(directory / "fixture.json", data)
    bench.save(directory / "launch.json", {"sha": sha, "command": command, "gpu": snapshot,
        "host": socket.gethostname(), "env": {k: v for k, v in env.items() if k.startswith(("SGLANG", "LCS_DIAGNOSTIC")) or k in ("CUDA_HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "PYTHONPATH")},
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "diagnostic_only": args.profile or args.events or args.no_coalesce or args.late_wave_size > 0 or args.legacy_math == "default-diagnostic",
        "measurement_options": {k: getattr(args, k) for k in ("events", "graph_events", "profile_before_prefill", "envelope", "no_coalesce", "stream_interval", "late_wave_size")},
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
            warm, rows = run_batch(url, chosen, f"B{batch}-warmup", 32, args.envelope,
                                   failure_path=cell / "failed-warmup.json")
            bench.save(cell / "warmup.json", {"summary": warm, "rows": rows})
            for repeat in range(1 if args.profile or args.events else args.repeats):
                summary, rows = measured_batch(args, url, chosen, f"B{batch}-rep{repeat}", cell, method)
                acceptance = bench.extract_acceptance(rows, method)
                result = {"B": batch, "repeat": repeat, "method": method,
                          "diagnostic_only": args.profile or args.events or args.no_coalesce or args.late_wave_size > 0 or args.legacy_math == "default-diagnostic",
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
    p.add_argument("--events", action="store_true", help="CUDA events without torch.profiler/CUPTI")
    p.add_argument("--graph-events", action="store_true", help="Also capture nested event nodes; explicit extra instrumentation")
    p.add_argument("--profile-before-prefill", action="store_true", help="Explicit admission-observer diagnostic")
    p.add_argument("--envelope", action="store_true", help="One colocated batch request")
    p.add_argument("--late-wave-size", type=int, default=0,
                   help="Diagnostic: submit this many requests only after the initial wave has decoded")
    p.add_argument("--no-coalesce", action="store_true", help="Diagnostic one-tick dispatch; never production performance")
    args = p.parse_args()
    if args.profile and args.events:
        p.error("Choose --profile or --events")
    if args.late_wave_size < 0 or args.late_wave_size >= min(args.batches):
        p.error("--late-wave-size must leave at least one initial request in every batch")
    if args.late_wave_size and (args.envelope or args.gen_len < 2):
        p.error("Late-wave diagnostics require independent requests and at least two output tokens")
    args.output.mkdir(parents=True, exist_ok=False)
    for method in args.methods:
        acquire(args, method)


if __name__ == "__main__":
    main()
