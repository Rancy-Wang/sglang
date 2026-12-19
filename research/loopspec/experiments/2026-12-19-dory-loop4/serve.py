"""Shared launch, exclusive supervision and streaming instrumentation for Dory."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from devices import PREVIOUS, supervised

sys.path.insert(0, str(PREVIOUS))
import bench
from prompts import save

M = Path(os.environ["M"])
STOPS = {2, 11}
METHODS = ("ar", "loopspec", "lcs")
SIZES = (1, 2, 4, 8, 16)
ALGO = {"ar": None, "loopspec": "LOOPSPEC", "lcs": "LCS"}


def cli(method, port, max_batch, context, capacity):
    if method not in METHODS or max_batch not in SIZES:
        raise ValueError("Unsupported Dory method or batch")
    sizes = [str(bs) for bs in SIZES if bs <= max_batch]
    overrides = {
        "n_recurrent_loops": 4,
        "recurrent_kv_cache_mode": "per_loop",
        "post_kv_repeats": 4 if method == "loopspec" else 1,
    }
    args = [
        sys.executable,
        "-u",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(M),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--json-model-override-args",
        json.dumps(overrides),
        "--dtype",
        "bfloat16",
        "--context-length",
        str(context),
        "--max-running-requests",
        str(max_batch + 1),
        "--max-total-tokens",
        str(capacity),
        "--mem-fraction-static",
        "0.85",
        "--disable-radix-cache",
        "--page-size",
        "1",
        "--chunked-prefill-size",
        "4096",
        "--attention-backend",
        "triton",
        "--triton-attention-num-kv-splits",
        "8",
        "--sampling-backend",
        "pytorch",
        "--sampling-defaults",
        "model",
        "--disable-overlap-schedule",
        "--enable-metrics",
        "--return-output-ids",
        "--incremental-streaming-output",
        "--stream-interval",
        "1",
        "--random-seed",
        "0",
        "--cuda-graph-backend-decode",
        "full",
        "--cuda-graph-bs-decode",
        *sizes,
        "--cuda-graph-backend-prefill",
        "disabled",
    ]
    if ALGO[method]:
        args += ["--speculative-algorithm", ALGO[method]]
    if method == "loopspec":
        args += ["--speculative-draft-depth", "1"]
    return args


@contextmanager
def server(
    folder,
    index,
    method,
    sampling,
    max_batch=16,
    context=4096,
    capacity=32768,
    *,
    audit=False,
    expected=None,
):
    port = bench.paired_port(index)
    args = cli(method, port, max_batch, context, capacity)
    env = {
        "SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS": "1",
        "SGLANG_DISABLE_LEAN_ATTENTION": "1",
        "SGLANG_LCS_PRECAPTURE_SAMPLING": str(int(sampling and method == "lcs")),
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "1",
        "SPECVQ_REQUIRE_CUDA_GRAPH": "1" if audit else "0",
    }
    record_ar = audit and method == "ar" and not sampling
    if record_ar:
        trace_path = folder / "ar.jsonl"
        env["SGLANG_LOOPSPEC_AR_AUDIT"] = str(trace_path)
        timed_path = folder / "ar.jsonl.timed"
    if audit and sampling:
        env.update(
            SGLANG_LOOPSPEC_NUCLEUS_AUDIT=str(folder / "trace.jsonl"),
            SGLANG_LCS_VALIDATE_AR="1",
        )
    url = f"http://127.0.0.1:{port}"
    path = folder / "service.log"
    with supervised(folder, index, port, args, extra_env=env) as (proc, guard, data):
        if (
            expected is not None
            and (data["host"], data["uuid"], data["revision"]) != expected
        ):
            raise RuntimeError("Device, host or revision changed")
        save(folder / "options.json", {"env": env, "pid": proc.pid})
        deadline = time.monotonic() + 1200
        while True:
            guard.ready()
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(("Startup failed", proc.returncode, path))
            text = path.read_text(errors="replace")
            if "The server is fired up and ready to roll!" in text:
                break
            time.sleep(1)
        owner = bench.listener(proc, port)
        with bench.http(url, "/get_server_info", timeout=30) as response:
            info = json.load(response)
        bench.verify_info(info, args)
        if info.get("speculative_algorithm") != ALGO[method]:
            raise ValueError(
                ("unexpected algorithm", info.get("speculative_algorithm"))
            )
        save(folder / "info.json", info)
        save(folder / "listener.json", {"index": index, "owner": owner})
        if "Loaded 507 Dory checkpoint tensors" not in text:
            raise RuntimeError("No evidence of strict Dory checkpoint load")
        if method == "lcs":
            for bs in SIZES:
                if (
                    bs <= max_batch
                    and f"LCS captured mixed-depth graph BS={bs} " not in text
                ):
                    raise RuntimeError(("Missing LCS graph", bs))
        elif method == "loopspec" and "LoopSpec reuses CDB graphs" not in text:
            raise RuntimeError("Missing LoopSpec graphs")
        elif method == "ar" and "Capture target decode CUDA graph end" not in text:
            raise RuntimeError("Missing AR capture")
        print("ready", folder, flush=True)
        with path.open(errors="replace") as logs:

            def run(ids, limit=128, stops=STOPS, *, trace=False):
                guard.ready()
                if trace and (not sampling or not audit or len(ids) != 1):
                    raise ValueError("Only single-request Sampling traces")
                if proc.poll() is not None:
                    raise InterruptedError("Lost our own listener")
                opts = bench.params(sampling, limit, stops)
                with ThreadPoolExecutor(max_workers=len(ids)) as pool:
                    rows = list(
                        pool.map(
                            lambda x: bench.stream(
                                url, x, opts, nucleus=trace, record=record_ar
                            ),
                            ids,
                        )
                    )
                if proc.poll() is not None:
                    raise InterruptedError("Server died during measurement")
                guard.ready()
                text = logs.read()
                for attempt in range(101):
                    try:
                        stats = bench.counts(method, rows, text)
                        break
                    except LookupError:
                        if attempt == 100:
                            raise
                        time.sleep(0.02)
                        text += logs.read()
                data = bench.http_metrics(rows, len(ids), method, stats, stops)
                bench.validate(data, ids, stops, limit)
                data["sampling_params"] = opts
                if record_ar:
                    # One post-measurement request flushes snapshots from the
                    # original stream. No second decode contributes to timing.
                    timed_path.touch()
                    with timed_path.open() as recorded:
                        recorded.seek(0, os.SEEK_END)
                        bench.stream(
                            url, ids[0], bench.params(False, 1, stops), audit=True
                        )
                        data["ar_original"] = bench.replay(rows, recorded)
                return data

            yield run, guard, data
            if proc.poll() is not None:
                raise RuntimeError("Server failed before clean retirement")
