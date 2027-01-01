"""Use the established Ouro model/graph settings and timing definitions, TP1."""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from urllib.request import urlopen

from admit import HOST, check_gpu
from audit import LEGACY, ROOT, TARGET, read, save, sha
from contract import HERE, S, legacy, provenance
from measure import observe

OLD_STAGE1 = TARGET.with_name(TARGET.name + "-DFlash2")
OLD_FINAL = OLD_STAGE1.with_name(OLD_STAGE1.name + "-onpolicy100k")
MODES = {
    "AR": "ar",
    "LCS": "lcs",
    "Pure": "dflash2",
    "Baseline": "lcsh-dflash2",
    "V1": "lcsh-dflash2",
    "V3": "lcsh-dflash2",
}


def definitions():
    os.environ.update(ROOT=str(ROOT), REPO=str(S))
    sys.path.insert(0, str(HERE.parent / "2026-12-13-floodgates-lcsh-matrix"))
    try:
        import bench

        return bench
    finally:
        sys.path.pop(0)


def cli(version, draft, batch, port):
    b = definitions()
    # The old CLI restricts paired_draft to one historical name. Always replace
    # just its value, after the ordinary production flags have been assembled.
    cmd = b.service_command(TARGET.name, MODES[version], port, batch, 4096)
    assert cmd[cmd.index("--model-path") + 1] == str(TARGET)
    if version in ("AR", "LCS"):
        assert draft is None
    else:
        cfg = read(draft / "config.json")
        assert cfg["dflash_config"]["block_size"] == 8 and cfg["dflash_config"][
            "target_layer_ids"
        ] == [1, 12, 23, 34, 45]
        cmd[cmd.index("--speculative-draft-model-path") + 1] = str(draft)
        if version == "Pure":
            cmd[cmd.index("--speculative-algorithm") + 1] = "DFLASH2"
        else:
            cmd[cmd.index("--lcsh-verify-width") + 1] = "7" if version == "V3" else "8"
    return cmd + ["--decode-log-interval", "1"]


def server_flags(gpu, version, sampling, details=False, tensors=False, folder=None):
    opt = str(int(version in ("V1", "V3")))
    flags = {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "SGLANG_LCSH_P0_PIVOT": opt,
        "SGLANG_LCSH_SPLIT_APPEND": opt,
        "SGLANG_LCSH_R9_G4": "0",
        "SGLANG_LCSH_COUNTERS": "1",
        "SGLANG_LCS_PRECAPTURE_SAMPLING": str(int(sampling)),
        "SGLANG_LCSH_GREEDY_HEAD_CONTEXT": "1",
        "SGLANG_LCS_CYCLE_PROFILE": "0",
        "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "1",
        "SGLANG_LCS_TRACE_LOGITS": "0",
    }
    if details:
        assert folder is not None
        pythonpath = ":".join(
            p for p in (str(HERE / "hooks"), os.environ.get("PYTHONPATH", "")) if p
        )
        flags.update(
            OL30_OBSERVE=str(folder),
            OL30_SAVE_TENSORS=str(int(tensors)),
            PYTHONPATH=pythonpath,
        )
        if tensors:
            # Untimed Gate 2 tensor equivalence probe only: remove cuBLAS
            # M-dependent BF16 reduction drift across Ouro's 192 recurrent layers.
            flags["SGLANG_LCS_DEBUG_INVARIANT_LINEAR"] = "1"
    return flags


@contextmanager
def server(folder, gpu, version, draft, batch, sampling, details=False, tensors=False):
    uuid = check_gpu(gpu)
    assert not details or (batch == 1 and version in ("Baseline", "V1", "V3"))
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = cli(version, draft, batch, port)
    flags = server_flags(gpu, version, sampling, details, tensors, folder)
    save(
        folder / "command.json",
        {
            "source": provenance(),
            "uuid": uuid,
            "host": HOST,
            "cmd": cmd,
            "env": flags,
            "model_sha": sha(draft / "model.safetensors") if draft else None,
        },
    )
    url = f"http://127.0.0.1:{port}"
    log = folder / "server.log"
    with log.open("xb") as f:
        proc = subprocess.Popen(
            cmd,
            cwd=S,
            env={**os.environ, **flags},
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            end = time.monotonic() + 1200
            while time.monotonic() < end:
                if proc.poll() is not None:
                    raise RuntimeError((proc.returncode, log))
                try:
                    with urlopen(url + "/health", timeout=3) as answer:
                        if answer.status == 200:
                            break
                except OSError:
                    pass
                Event().wait(1)
            else:
                raise TimeoutError(log)
            yield url, log, uuid
            assert proc.poll() is None
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise
            save(folder / "exit.json", {"service_returncode": proc.returncode})


def pilot_ids(count=128):
    assert 128 <= count <= 256
    cache = legacy().TokenCache(LEGACY, "val")
    rows = []
    groups = read(ROOT / "evidence/holdout.json")["groups"]["pilot"]
    for group in sorted(groups, key=lambda x: x["group"] * 2654435761 % 2**32):
        item = cache[group["rows"][0]]
        stop = int(item["loss_mask"].argmax())
        ids = item["input_ids"][:stop].tolist()
        # Cached legacy conversations stop at the assistant heading. Add the
        # original Ouro Thinking generation suffix, verified by the CPU preflight.
        if ids[-2:] != [9531, 198]:
            continue
        ids.extend([3, 198])
        if 1 < len(ids) <= 2048 and 16 not in ids:
            rows.append((group["group"], ids))
            if len(rows) == count:
                return rows
    raise RuntimeError("insufficient clean groups")


def trace(folder, url, group, ids, sampling):
    b = definitions()
    rid = f"ol30-{group}"
    body = {
        "rid": rid,
        "input_ids": ids,
        "sampling_params": b.params(sampling, 128, [2]),
    }
    with b.http(url, "/generate", body) as r:
        reply = json.load(r)
    out = reply["output_ids"]
    assert out and reply["meta_info"]["num_retractions"] == 0
    entries = (
        [json.loads(x) for x in (folder / f"{rid}.jsonl").read_text().splitlines()]
        if len(out) > 1
        else []
    )
    assert len(out) <= 1 or entries
    for x in entries:
        assert x["rid"] == rid and x["sampling"] == sampling and x["a"] >= len(ids)
        assert out[x["a"] - len(ids)] == x["tokens"][0]
    return {"group": group, "ids": ids, "out": out, "events": entries}


def details(folder, gpu, version, draft, sampling, items, tensors=False):
    with server(folder, gpu, version, draft, 1, sampling, True, tensors) as (
        url,
        _,
        uuid,
    ):
        rows = [trace(folder, url, g, ids, sampling) for g, ids in items]
    events = [e for x in rows for e in x["events"]]
    summary = observe(events)
    save(
        folder / "probe.json",
        {
            "uuid": uuid,
            "version": version,
            "sampling": sampling,
            "rows": rows,
            "summary": summary,
        },
    )
    return rows


def measure(service, version, ids, sampling, limit, stops):
    b = definitions()
    url, log, uuid = service
    offset = log.stat().st_size
    stops = set(stops)
    opts = b.params(sampling, limit, stops)
    with ThreadPoolExecutor(len(ids)) as pool:
        rows = list(pool.map(lambda x: b.stream(url, x, opts), ids))
    for _ in range(100):
        with log.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
        try:
            stats = b.counts(MODES[version], rows, text)
            break
        except LookupError:
            Event().wait(0.1)
    else:
        raise RuntimeError("missing counters")
    result = b.http_metrics(rows, len(ids), MODES[version], stats, stops)
    b.validate(result, ids, stops, limit)
    result.pop("raw")
    assert all(x["meta"]["num_retractions"] == 0 for x in rows)
    if version in ("AR", "Pure"):
        flags = re.findall(r"Decode batch[^\n]+cuda graph: (True|False)", text)
        hits, total = flags.count("True"), len(flags)
    else:
        counts = [json.loads(x) for x in re.findall(r"LCS_COUNTERS (\{[^\n]+\})", text)]
        hits = sum(x["captured"] for x in counts)
        total = sum(x["cycles"] for x in counts)
        assert total == stats[0]
    assert hits == total and (total > 0 or all(len(r["output_ids"]) == 1 for r in rows))
    if not stops and len(ids) > 1:
        assert result["live_B_seconds"] > 0
    result.update(
        ids=ids,
        params=opts,
        uuid=uuid,
        version=version,
        retractions=0,
        graph_hits=hits,
        graph_total=total,
        finish=[x["meta"]["finish_reason"] for x in rows],
    )
    return result
