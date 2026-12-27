"""Local-only native HTTP server and admission checks. Never take an occupied device."""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from urllib.request import Request, urlopen

from common import HERE, MAX_LEN, MODELS, ROOT, TARGET, VOCAB, provenance, save, taps

sys.path.append(str(HERE.parent / "2026-12-19-dory-loop4"))
from devices import HOST, command, lease, preflight

IPS = {"a10": "10.0.1.170", "a11": "10.0.1.171"}
MINI_TARGET = MODELS / "Inkling-2-Mini"
IB = {
    "NCCL_SOCKET_IFNAME": "ibp169s0f1",
    "GLOO_SOCKET_IFNAME": "ibp169s0f1",
    "NCCL_IB_HCA": "mlx5_0,mlx5_1",
    "NCCL_IB_DISABLE": "0",
}


def released():
    if not __debug__ or HOST not in IPS or os.getenv("VARLOOP_GPU_RELEASED") != "1":
        raise PermissionError(
            "Both nodes must first be released and independently checked"
        )
    if not os.getenv("TMUX"):
        raise RuntimeError("Use a dedicated persistent VarLoop tmux session")


def free_port(host="127.0.0.1"):
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


@contextmanager
def admit(folder, gpus, port):
    released()
    source = provenance()
    assert (
        folder.resolve().is_relative_to(ROOT)
        and gpus
        and len(set(gpus)) == len(gpus)
        and set(gpus) <= set(range(8))
    )
    folder.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        uuids = []
        for i in sorted(gpus):
            stack.enter_context(lease(ROOT / "locks" / f"{HOST}-{i}"))
        for i in gpus:
            d = folder / f"admit-{i}"
            d.mkdir()
            uuids.append(preflight(d, i, port)["uuid"])
        save(
            folder / "hardware.json",
            {
                "source": source,
                "host": HOST,
                "uuids": uuids,
                "df": command("df", "-B1", "/homes", "/dev/shm"),
            },
        )
        assert len(set(uuids)) == len(gpus)
        check_devices(uuids)
        yield uuids


def check_devices(uuids, owners=(), require_all=True):
    """Never signal a foreign PID. Colocation permits only our capture processes."""
    import psutil

    apps = command(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    )
    active = set()
    for row in apps.splitlines():
        device, pid = map(str.strip, row.split(","))
        if device in uuids:
            p = psutil.Process(int(pid))
            if not ({p.pid, *(q.pid for q in p.parents())} & set(owners)):
                raise BlockingIOError(f"GPU {device} has another client")
            active.add(device)
    if owners and require_all and set(uuids) != active:
        raise RuntimeError("Local capture process absent")
    rows = command(
        "nvidia-smi",
        "--query-gpu=uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    result = {}
    for line in rows.splitlines():
        dev, mem, util = map(str.strip, line.split(","))
        if dev in uuids:
            if not owners and (int(mem) > 4 or int(util)):
                raise BlockingIOError(line)
            result[dev] = [int(mem), int(util)]
    assert set(result) == set(uuids)
    return result


def base_args(depth, tp, storage, target=TARGET):
    taps(depth)
    assert storage in ("w4a16", "bf16") and tp in (1, 2, 4, 8)
    args = [
        "--model-path",
        str(target),
        "--tp-size",
        str(tp),
        "--dtype",
        "bfloat16",
        "--json-model-override-args",
        json.dumps({"inkling2_expert_storage": storage}),
        "--attention-backend",
        "triton",
        # Use the same batch-invariant GEMMs and unified extend attention
        # for offline captures, chunked serving and speculative verification.
        "--enable-deterministic-inference",
        "--sampling-backend",
        "pytorch",
        "--sampling-defaults",
        "model",
        "--triton-attention-num-kv-splits",
        "8",
        "--page-size",
        "1",
        "--random-seed",
        "0",
    ]
    if target == TARGET:
        args += ["--inkling2-loop-num-passes", str(depth)]
    else:
        assert target == MINI_TARGET and depth == 3
    return args


def cli(port, depth, tp, storage, bs, draft, share, graph, target, chunk, radix):
    context = MAX_LEN + 64
    requests = bs + 1
    args = [
        sys.executable,
        "-u",
        "-m",
        "sglang.launch_server",
        *base_args(depth, tp, storage, target),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--context-length",
        str(context),
        "--max-running-requests",
        str(requests),
        "--chunked-prefill-size",
        str(chunk),
        "--mem-fraction-static",
        "0.87",
        "--swa-full-tokens-ratio",
        "0.5",
        "--enable-metrics",
        "--return-output-ids",
        "--incremental-streaming-output",
        "--stream-interval",
        "1",
    ]
    if graph:
        args += [
            "--cuda-graph-backend-decode",
            "full",
            "--cuda-graph-bs-decode",
            *(str(i) for i in (1, 2, 4, 8, 16) if i <= bs),
        ]
    else:
        args += [
            "--cuda-graph-backend-decode",
            "disabled",
            "--cuda-graph-backend-prefill",
            "disabled",
        ]
    if not radix:
        args += ["--disable-radix-cache"]
        if chunk > 0:
            # The request-capped SWA allocator gives all surplus to the full
            # pool. DFlash mirrors that capacity, starving the sampling graphs.
            args += ["--max-total-tokens", str(requests * context)]
    if share:
        assert target == TARGET
        args += ["--inkling2-loop-share-cache"]
    if draft:
        args += [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft),
            "--speculative-dflash-block-size",
            "8",
        ]
    return args


@contextmanager
def server(
    folder,
    gpus,
    depth,
    *,
    storage="bf16",
    draft=None,
    bs=1,
    share=False,
    graph=True,
    expected=None,
    target=TARGET,
    chunk=4096,
    radix=True,
):
    port = free_port()
    args = cli(
        port, depth, len(gpus), storage, bs, draft, share, graph, target, chunk, radix
    )
    url = f"http://127.0.0.1:{port}"
    with (
        admit(folder, gpus, port) as ids,
        (folder / "service.log").open("x") as log,
        tempfile.TemporaryDirectory(dir="/dev/shm", prefix="varloop-") as tmp,
    ):
        if expected is not None and ids != expected:
            raise RuntimeError("Physical devices changed")
        save(folder / "command.json", args)
        env = dict(
            os.environ,
            TMPDIR=tmp,
            TEMP=tmp,
            TMP=tmp,
            CUDA_VISIBLE_DEVICES=",".join(ids),
            SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS="1",
            SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE="1",
            SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=str(int(not graph)),
        )
        proc = subprocess.Popen(
            args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        completed = False
        try:
            deadline = time.monotonic() + 1800
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Server startup failed at {folder}")
                text = (folder / "service.log").read_text(errors="replace")
                if "The server is fired up and ready to roll!" in text:
                    break
                time.sleep(1)
            listener(proc, port)
            with http(url, "/get_server_info", timeout=30) as reply:
                info = json.load(reply)
            assert info["model_path"] == str(target) and int(info["port"]) == port
            assert info.get("speculative_algorithm") == ("DFLASH" if draft else None)
            if graph:
                markers = (
                    ["Capture target decode CUDA graph end"]
                    if not draft
                    else [
                        "Capture target verify CUDA graph end",
                        "Capture draft verify CUDA graph end",
                        "DFLASH selector decode folded",
                    ]
                )
                assert all(mark in text for mark in markers), folder
            yield url
            listener(proc, port)
            completed = True
        finally:
            # Signal the HTTP parent only. It drains, stops the watchdog, and
            # dispatches ShutdownReq before reaping its own schedulers.
            timed_out = False
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                timed_out = True
                if proc.poll() is None and os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=30)
                raise
            finally:
                save(
                    folder / "exit.json",
                    {
                        "pid": proc.pid,
                        "rc": proc.returncode,
                        "completed": completed,
                        "timed_out": timed_out,
                    },
                )
            if completed and proc.returncode != 0:
                raise RuntimeError(f"Server exited with {proc.returncode} at {folder}")
            if completed:
                # Device utilization is sampled over an interval. Wait for
                # a fresh idle sample under the lease before re-admission.
                deadline = time.monotonic() + 15
                while True:
                    try:
                        check_devices(ids)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.5)


def post(url, ids, opts):
    assert (
        ids
        and len(ids) + opts["max_new_tokens"] <= MAX_LEN
        and 0 <= min(ids) <= max(ids) < VOCAB
    )
    with http(
        url,
        "/generate",
        {"input_ids": ids, "sampling_params": opts, "return_output_ids": True},
    ) as resp:
        obj = json.load(resp)
    meta = obj["meta_info"]
    assert meta["prompt_tokens"] == len(ids) and meta["completion_tokens"] == len(
        obj["output_ids"]
    )
    assert meta["finish_reason"]["type"] in ("stop", "length") and not meta.get(
        "num_retractions"
    )
    return obj


def http(url, route, payload=None, timeout=1800):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(
        url + route, data=body, headers={"Content-Type": "application/json"}
    )
    return urlopen(request, timeout=timeout)


def stream(url, ids, options, *, audit=False, record=False, nucleus=False):
    rid = ("audit-" if audit else "meter-" if record else "") + uuid.uuid4().hex
    if nucleus:
        rid = "nucleus-" + rid
    start = time.perf_counter()
    events = []
    out = []
    final = None
    with http(
        url,
        "/generate",
        {"rid": rid, "input_ids": ids, "stream": True, "sampling_params": options},
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            obj = json.loads(raw)
            if "error" in obj:
                raise RuntimeError(obj)
            final = obj["meta_info"]
            n = final["completion_tokens"]
            cur = obj.get("output_ids") or []
            out = cur if len(cur) == n else out + cur
            if n != len(out):
                raise ValueError((rid, len(out), n))
            if n:
                events.append((time.perf_counter(), n))
    if (
        not events
        or not final
        or not final.get("finish_reason")
        or final["finish_reason"]["type"] not in ("stop", "length")
        or final.get("num_retractions", 0)
    ):
        raise RuntimeError((rid, final))
    return {
        "rid": rid,
        "sent": start,
        "output_ids": out,
        "events": events,
        "meta": final,
    }


def listener(proc, port):
    lines = subprocess.check_output(
        ["ss", "-Hltnp", f"sport = :{port}"], text=True, timeout=10
    ).splitlines()
    if (
        proc.poll() is not None
        or len(lines) != 1
        or f"127.0.0.1:{port}" not in lines[0].split()
        or set(re.findall(r"pid=(\d+)", lines[0])) != {str(proc.pid)}
    ):
        raise InterruptedError("HTTP listener does not belong to our child")
    return lines[0]
