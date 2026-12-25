"""Shared Raven-Llama-3.2 / Huginn-3.5B SGLang server wrapper and HTTP client."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import socket
import sys
import tempfile
import time
from threading import Barrier

from common import DORY_UTILS, OVERRIDES, get_spec, runtime_target, save

sys.path.insert(0, str(DORY_UTILS))
sys.path.insert(0, str(DORY_UTILS.parent / "2026-12-13-floodgates-lcsh-matrix"))
from devices import supervised
import bench


def build_cli(model_key, method, port, max_batch, context, capacity, draft=None):
    spec = get_spec(model_key)
    if model_key == "huginn" and context > 4096:
        raise ValueError("Huginn context cannot exceed 4096")
    sizes = [str(bs) for bs in (1, 2, 4, 8, 16) if bs <= max_batch]
    args = [
        sys.executable,
        "-u",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(runtime_target(spec)),
        "--skip-tokenizer-init",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--json-model-override-args",
        json.dumps(OVERRIDES),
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
    if draft:
        block = 16 if method == "dflash" else 8
        args += [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft),
            "--speculative-dflash-block-size",
            str(block),
        ]
    return args


@contextmanager
def server(
    model_key,
    folder,
    gpu,
    method,
    draft=None,
    *,
    mode="graph",
    bs=1,
    capacity=16384,
    context=4096,
    expected=None,
):
    spec = get_spec(model_key)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = build_cli(model_key, method, port, bs, context, capacity, draft=draft)
    env = {
        "SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS": "1",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "1",
        "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER": str(int(mode == "eager")),
    }
    if mode == "eager":
        i = cmd.index("--cuda-graph-backend-decode")
        cmd[i + 1 : cmd.index("--cuda-graph-backend-prefill")] = ["disabled"]
    url = f"http://127.0.0.1:{port}"
    print("launch", model_key, method, folder, flush=True)
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm", prefix=f"{model_key}-http-") as tmp,
        supervised(
            folder, gpu, port, cmd, extra_env=dict(env, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
        ) as (proc, guard, device),
    ):
        if expected and device["uuid"] != expected:
            raise ValueError("Physical GPU changed")
        path = folder / "service.log"
        deadline = time.monotonic() + 1200
        while True:
            guard.ready()
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(("Server startup failed", path))
            text = path.read_text(errors="replace")
            if "The server is fired up and ready to roll!" in text:
                break
            time.sleep(1)
        owner = bench.listener(proc, port)
        with bench.http(url, "/get_server_info", timeout=30) as resp:
            info = json.load(resp)
        assert info.get("speculative_algorithm") == ("DFLASH" if draft else None)
        if mode == "graph":
            markers = (
                [
                    "Capture target verify CUDA graph end",
                    "Capture draft verify CUDA graph end",
                    "DFLASH selector decode folded",
                ]
                if method == "dflash2"
                else (
                    [
                        "Capture target verify CUDA graph end",
                        "Capture draft verify CUDA graph end",
                    ]
                    if method == "dflash"
                    else ["Capture target decode CUDA graph end"]
                )
            )
            for marker in markers:
                assert marker in text, marker
        save(folder / "server.json", dict(info=info, owner=owner, env=env, cmd=cmd))
        print("ready", model_key, method, device["uuid"], flush=True)

        def run(rows, limit, sampling=False, stops=None, *, top_p=0.95, measure=False):
            guard.ready()
            assert proc.poll() is None
            stop_ids = spec["stops"] if stops is None else stops
            opts = bench.params(sampling, limit, stop_ids)
            if sampling:
                opts["top_p"] = top_p
            barrier = Barrier(len(rows))

            def client(ids):
                barrier.wait(timeout=30)
                return bench.stream(url, ids, opts)

            with ThreadPoolExecutor(max_workers=len(rows)) as pool:
                records = list(pool.map(client, rows))
            guard.ready()
            assert proc.poll() is None
            for row, prompt in zip(records, rows, strict=True):
                meta, ids = row["meta"], row["output_ids"]
                assert meta["prompt_tokens"] == len(prompt)
                assert not set(stop_ids).intersection(ids[:-1])
                if meta["finish_reason"]["type"] == "stop":
                    assert ids[-1] in stop_ids
                else:
                    assert len(ids) == limit
            if not measure:
                return records
            algo = method if draft else "ar"
            if algo == "dflash":
                counts = []
                for row in records:
                    meta = row["meta"]
                    cycles = meta["spec_verify_ct"]
                    correct = meta["spec_num_correct_drafts"]
                    slots = meta["spec_num_proposed_drafts"]
                    assert cycles > 0 and 0 <= correct <= slots == 15 * cycles
                    counts.append((cycles, correct, slots))
                stats = tuple(map(sum, zip(*counts)))
            else:
                stats = bench.counts(algo, records, "")
            data = bench.http_metrics(records, len(rows), algo, stats, stop_ids)
            if algo == "dflash":
                data["counter_source"] = "scheduler"
            bench.validate(data, rows, set(stop_ids), limit)
            data.update(
                input_ids=rows,
                sampling_params=opts,
                uuid=device["uuid"],
                retractions=sum(r["meta"].get("num_retractions", 0) for r in records),
            )
            return data

        yield run, device
        guard.ready()
        assert proc.poll() is None
