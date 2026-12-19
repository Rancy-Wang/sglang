"""Shared Dory launch parameters and exclusive paired HTTP client."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import socket
import sys
import tempfile
import time
from threading import Barrier

from common import HERE, DORY, STOPS, save

sys.path.insert(0, str(DORY))
from devices import supervised
from serve import cli, bench


@contextmanager
def server(
    folder,
    gpu,
    method,
    draft=None,
    *,
    mode="graph",
    audit=False,
    bs=1,
    capacity=16384,
    context=4096,
    expected=None,
):
    # Previous HTTP connections can still be in TIME_WAIT. supervised()
    # independently checks the port and we also verify the listener PID.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = cli("ar" if draft else method, port, bs, context, capacity)
    env = {
        "SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS": "1",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "1",
        "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER": str(int(mode == "eager")),
    }
    if draft:
        cmd += [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            str(draft),
            "--speculative-dflash-block-size",
            "8",
        ]
    if mode == "eager":
        i = cmd.index("--cuda-graph-backend-decode")
        cmd[i + 1 : cmd.index("--cuda-graph-backend-prefill")] = ["disabled"]
    if audit:
        assert draft
        assert cmd[2:4] == ["-m", "sglang.launch_server"]
        cmd[2:4] = [str(HERE / "audit_server.py")]
        env["D2_AUDIT"] = str(folder)
    print("launch", folder, flush=True)
    url = f"http://127.0.0.1:{port}"
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm", prefix="dory-http-") as tmp,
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
        bench.verify_info(info, cmd)
        assert info.get("speculative_algorithm") == (
            "DFLASH"
            if draft
            else {"ar": None, "loopspec": "LOOPSPEC", "lcs": "LCS"}[method]
        )
        assert "Loaded 507 Dory checkpoint tensors" in text
        if mode == "graph":
            markers = {
                "ar": ["Capture target decode CUDA graph end"],
                "dflash2": [
                    "Capture target verify CUDA graph end",
                    "Capture draft verify CUDA graph end",
                    "DFLASH selector decode folded",
                ],
                "loopspec": ["LoopSpec reuses CDB graphs"],
                "lcs": [f"LCS captured mixed-depth graph BS={bs} "],
            }
            for marker in markers[method]:
                assert marker in text, marker
        save(folder / "server.json", dict(info=info, owner=owner, env=env))
        print("ready", device["uuid"], flush=True)

        def run(rows, limit, sampling=False, stops=STOPS, *, measure=False):
            guard.ready()
            assert proc.poll() is None
            opts = bench.params(sampling, limit, stops)
            if sampling:
                opts["top_p"] = 0.95
            barrier = Barrier(len(rows))

            def client(ids):
                barrier.wait(timeout=30)
                return bench.stream(url, ids, opts)

            with ThreadPoolExecutor(max_workers=len(rows)) as pool:
                records = list(pool.map(client, rows))
            guard.ready()
            assert proc.poll() is None
            if not measure:
                return records
            algo = "dflash2" if draft else method
            data = bench.http_metrics(
                records, len(rows), algo, bench.counts(algo, records, ""), stops
            )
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
