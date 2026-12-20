"""One child per shared GPU lease. Gates, then one paired formal unit."""

import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import protocol as p
from protocol import HOST, legacy, m, old, read, require

bench = old.bench
LOG = re.compile(
    r"LoopCache rid=(\S+) method=(\d+) steps=(\d+) emitted=(\d+) accepted=(\d+) verified=(\d+) graph_steps=(\d+) peak_batch=(\d+)"
)


def command(model, method, port, b, context):
    require(
        model in p.MODELS and method in p.METHODS and b in (1, 2, 4, 8, 16),
        "unsupported cell",
    )
    cmd = bench.service_command(model, "ar", port, b, context)
    if method == "loopcache":
        cmd += ["--speculative-algorithm", "LOOPCACHE", "--loopcache-method", "1"]
    for flag, value in (
        ("--ouro-decode-profile", "optimized"),
        ("--triton-attention-num-kv-splits", "8"),
        ("--mem-fraction-static", "0.88"),
        ("--cuda-graph-backend-decode", "full"),
        ("--attention-backend", "triton"),
        ("--sampling-backend", "pytorch"),
    ):
        require(cmd[cmd.index(flag) + 1] == value, flag)
    require(
        "--ouro-fused-sandwich" in cmd and "--enable-fp32-lm-head" in cmd,
        "Ouro profile",
    )
    return cmd


def ticks(rows, text):
    by_id = {}
    for rid, method, steps, n, accepted, verified, graph, peak in LOG.findall(text):
        require(rid not in by_id and method == "1", "repeated or unexpected method")
        require(int(graph) == int(steps), ("missed graph replay", rid))
        require(
            0 <= int(peak) <= len(rows) and bool(int(peak)) == bool(int(steps)),
            "bad batch size",
        )
        by_id[rid] = {
            **p.tick_fields(int(steps), int(n), int(accepted), int(verified)),
            "graph_steps": int(graph),
            "peak_batch": int(peak),
        }
    ids = {r["rid"] for r in rows}
    require(len(ids) == len(rows) and by_id.keys() <= ids, "foreign/duplicate RID")
    if by_id.keys() != ids:
        raise LookupError(ids - by_id.keys())
    for row in rows:
        counters = by_id[row["rid"]]
        require(
            counters["emitted"] == len(row["output_ids"]) - 1,
            "scheduler/worker token discrepancy",
        )
        row["loopcache"] = counters
    return tuple(
        sum(r[k] for r in by_id.values()) for k in ("steps", "accepted", "verified")
    )


def loopcache_batch(proc, guard, logs, url, ids, limit, stops):
    opts = bench.params(False, limit, stops)
    guard.ready()
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        rows = list(pool.map(lambda x: bench.stream(url, x, opts), ids))
    guard.ready()
    require(proc.poll() is None, "lost server")
    text = logs.read()
    for attempt in range(101):
        try:
            stats = ticks(rows, text)
            break
        except LookupError:
            if attempt == 100:
                raise
            time.sleep(0.02)
            text += logs.read()
    row = bench.http_metrics(rows, len(ids), "loopcache", stats, stops)
    bench.validate(row, ids, stops, limit)
    peak = max(
        map(int, re.findall(r"Decode batch[^\n]*?#running-req: (\d+)", text)), default=0
    )
    row.update(
        method="loopcache",
        input_ids=ids,
        sampling_params=opts,
        # CDB publishes one request at a time. Count actual co-executed rows.
        scheduler_publish_peak=peak,
        decode_peak_running=max(x["loopcache"]["peak_batch"] for x in rows),
        num_retractions=sum(x["meta"]["num_retractions"] for x in rows),
        graph_steps=stats[0],
    )
    require(
        not row["num_retractions"]
        and (
            len(ids) == 1
            or min(map(len, row["output_ids"])) < 32
            or row["live_B_seconds"] > 0
        ),
        "capacity failure",
    )
    return p.annotate(row)


@contextmanager
def server(root, path, job, method, b, longest):
    p.owns(job)
    port = bench.paired_port(job["index"])
    ctx = m.context(job["model"], job["dataset"], longest)
    args = command(job["model"], method, port, b, ctx)
    env = {
        "CXX": "/usr/bin/g++-13",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SGLANG_CACHE_DIR": str(root / "cache" / HOST / job["uuid"]),
        "SGLANG_RECURRENT_AR_CDB": "0",
        "SPECVQ_REQUIRE_CUDA_GRAPH": "1" if method == "loopcache" else "0",
    }
    url = f"http://127.0.0.1:{port}"
    with m.devices.supervised(path, job["index"], port, args, extra_env=env) as (
        proc,
        guard,
        pre,
    ):
        require(
            (pre["host"], pre["uuid"], pre["revision"])
            == (HOST, job["uuid"], job["runtime_sha"]),
            "device/commit",
        )
        m.save(
            path / "options.json",
            {
                "pid": proc.pid,
                "env": env,
                "draft_sha256": None,
                "shared_lock": str(p.shared_path(job)),
            },
        )
        deadline = time.monotonic() + 1200
        log = path / "service.log"
        while True:
            guard.ready()
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(("server failed", proc.returncode, path))
            if "The server is fired up and ready to roll!" in log.read_text(
                errors="replace"
            ):
                break
            time.sleep(1)
        owner = bench.listener(proc, port)
        with bench.http(url, "/get_server_info", timeout=30) as response:
            info = json.load(response)
        m.save(path / "info.json", info)
        m.save(path / "listener.json", {"port": port, "owner": owner})
        bench.verify_info(info, args)
        expected = "LOOPCACHE" if method == "loopcache" else None
        require(info.get("speculative_algorithm") == expected, "algorithm")
        if expected:
            require(
                str(info.get("loopcache_method")) == "1"
                and info.get("ouro_decode_profile") == "optimized",
                "method/profile",
            )
        print("ready", path, flush=True)
        with log.open(errors="replace") as logs:
            logs.seek(0, os.SEEK_END)

            def run(ids, limit, stops):
                require(
                    proc.poll() is None
                    and 0 < len(ids) <= b
                    and all(len(x) < 8192 and len(x) + limit + 16 <= ctx for x in ids),
                    "server/budget",
                )
                if method == "ar":
                    return old.run_batch(
                        proc, guard, logs, url, ids, method, False, limit, stops
                    )
                return loopcache_batch(proc, guard, logs, url, ids, limit, stops)

            yield run, guard
        require(proc.poll() is None, "server failed on retirement")


def pass_file(root, model):
    return root / "gates" / m.SHORT[model] / "pass.json"


def gate(root, card, model):
    b = p.GATE_SIZES[model]
    key = f"{m.SHORT[model]}-greedy-MATH-500-b{b}"
    job = p.bind(root, p.matrix()[key], card)
    src = p.inputs(root, job)
    ordered = sorted(src, key=lambda row: len(row["input_ids"]))
    stress = [r["input_ids"] for r in ordered[-b:]]
    short = [r["input_ids"] for r in ordered[:2]]
    dest = pass_file(root, model)
    trial = dest.parent / str(time.time_ns())
    rows = {}
    summary = {"job": job, "trial": str(trial), "model": model, "probes": {}}
    for method in p.METHODS:
        path = trial / method
        rows[method] = []
        with server(root, path, job, method, b, max(map(len, stress))) as (run, guard):
            warm = run(stress, 32, set())
            m.save(path / "warm.json", warm)
            for i, x in enumerate(short):
                row = run([x], 48, set(m.STOPS[model]))
                f = path / f"short-{i}.json"
                m.save(f, row)
                guard.record(f)
                rows[method].append(row)
            if method == "loopcache" and b == 16:
                row = run(stress, m.LIMIT, set())
                m.save(path / "capacity.json", row)
                guard.record(path / "capacity.json")
                require(
                    row["decode_peak_running"] == 16
                    and all(x["loopcache"]["peak_batch"] == 16 for x in row["raw"])
                    and row["output_tokens"] == 32768
                    and row["num_retractions"] == 0
                    and row["live_B_seconds"] > 0,
                    "B16 capacity",
                )
                summary["capacity"] = {
                    k: row[k]
                    for k in (
                        "output_tokens",
                        "decode_peak_running",
                        "num_retractions",
                        "steps",
                        "graph_steps",
                        "whole_decode_tok_s",
                        "live_B_tok_s",
                        "gamma_per_tick",
                        "depth_equivalent_gamma",
                    )
                }
            guard.finish()
        summary["probes"][method] = [
            {
                k: r[k]
                for k in (
                    "input_ids",
                    "output_tokens",
                    "num_retractions",
                    "whole_decode_tok_s",
                    "graph_steps",
                    "steps",
                )
                if k in r
            }
            for r in rows[method]
        ]
        time.sleep(3)
    for a, l in zip(rows["ar"], rows["loopcache"], strict=True):
        require(
            a["input_ids"] == l["input_ids"]
            and a["sampling_params"] == l["sampling_params"],
            "short inputs",
        )
        require(
            not a["num_retractions"]
            and not l["num_retractions"]
            and l["graph_steps"] == l["steps"] > 0,
            "short graph",
        )
    summary["first_diffs"] = sum(
        a["output_ids"] != l["output_ids"]
        for a, l in zip(rows["ar"], rows["loopcache"], strict=True)
    )
    summary["stop_diffs"] = sum(
        (a["stop_reasons"], a["output_tokens"])
        != (l["stop_reasons"], l["output_tokens"])
        for a, l in zip(rows["ar"], rows["loopcache"], strict=True)
    )
    m.once(trial / "audit.json", summary)
    require(
        not summary["first_diffs"] and not summary["stop_diffs"],
        "check short greedy differences",
    )
    m.once(dest, summary)
    print("PASS", model, HOST, card["index"], trial, flush=True)


def gated(root):
    for model in p.MODELS:
        path = pass_file(root, model)
        if not path.is_file():
            return False
        result = read(path)
        job = result["job"]
        require(
            job["model"] == model
            and job == p.bind(root, p.matrix()[job["key"]], job)
            and result["first_diffs"] == result["stop_diffs"] == 0,
            "gate mismatch",
        )
        for method in p.METHODS:
            probes = result["probes"][method]
            require(
                len(probes) == 2
                and all(
                    r["num_retractions"] == 0
                    and (method == "ar" or r["graph_steps"] == r["steps"] > 0)
                    for r in probes
                ),
                "short gate",
            )
        if model == m.O26:
            cap = result["capacity"]
            require(
                cap["output_tokens"] == 32768
                and cap["decode_peak_running"] == 16
                and cap["num_retractions"] == 0
                and cap["steps"] == cap["graph_steps"] > 0,
                "long gate",
            )
    return True


def formal(root, job, src, segment, method):
    seg = root / "jobs" / job["key"] / segment
    folder = seg / method
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = list(m.batches(job, segment))
    missing = [x for x in plan if not (raw / old.name(*x[:2])).exists()]
    if missing:
        path = root / "services" / job["key"] / segment / method / str(time.time_ns())
        m.save(
            root / "current" / (job["key"] + ".json"),
            {
                "method": method,
                "segment": segment,
                "service": str(path),
                "time": time.time(),
            },
        )
        if method == "ar" and job["dataset"] == "MT-Bench":
            m.tokenizer(job["model"])
        pending = []
        i, _, b = plan[0]
        with server(
            root, path, job, method, b, max(len(x["input_ids"]) for x in src)
        ) as (run, guard):
            warm = run([x["input_ids"] for x in src[i : i + b]], 32, set())
            m.save(path / "warm.json", warm)
            for j, (i, t, b) in enumerate(missing):
                if t and method == "ar":
                    guard.finish()
                old.promote(guard, pending, raw)
                rows = old.batch_rows(seg, src, job, i, t, b, method == "ar")
                ids = [x["input_ids"] for x in rows]
                row = run(ids, m.LIMIT, set(m.STOPS[job["model"]]))
                row.update(
                    binding=job,
                    method=method,
                    segment=segment,
                    position=i,
                    turn=t,
                    input_hash=m.digest(rows),
                    actual_batch=b,
                    service=str(path),
                    draft_sha256=None,
                )
                old.check(row, job, method, segment, rows, i, t)
                out = path / "pending" / old.name(i, t)
                m.save(out, row)
                guard.record(out)
                pending.append((len(guard.outputs), out))
                m.save(
                    folder / "progress.json",
                    {
                        "total": len(plan),
                        "returned": len(plan) - len(missing) + j + 1,
                        "service": str(path),
                        "time": time.time(),
                        "last_tok_s": row["whole_decode_tok_s"],
                    },
                )
            guard.finish()
            old.promote(guard, pending, raw)
            require(not pending, "unverified outputs")
        time.sleep(3)
    result = p.annotate(old.reduce(seg, job, segment, method, src))
    m.once(
        root / "points" / f"{job['key']}.{segment}.{method}.json",
        {"status": "complete", **result},
    )
    print(
        "settled", job["key"], segment, method, result["whole_decode_tok_s"], flush=True
    )


def task(root, card):
    require(gated(root), "incomplete gates")
    jobs = p.matrix()
    bindings = {
        k: read(root / "bindings" / (k + ".json"))
        for k in legacy.names(root / "bindings")
    }
    settled = legacy.names(root / "settled")
    skip = set()
    while key := legacy.choose(jobs, bindings, settled, card, skip):
        path = root / "bindings" / (key + ".json")
        expected = p.bind(root, jobs[key], card)
        if key not in bindings and not m.claim(path, expected):
            bindings[key] = read(path)
            continue
        job = read(path)
        require(job == expected, "changed assignment")
        print("paired", key, card["uuid"], flush=True)
        src = p.inputs(root, job)
        for segment in job["segments"]:
            for method in p.METHODS:
                if not (root / "points" / f"{key}.{segment}.{method}.json").exists():
                    formal(root, job, src, segment, method)
        m.once(root / "settled" / (key + ".json"), job)
        return


def run(root, card):
    with p.device(root, card):
        for model in p.MODELS:
            dest = pass_file(root, model)
            if dest.exists():
                continue
            with candidate(dest) as acquired:
                if not acquired or dest.exists():
                    continue
                print("gate", model, card["uuid"], flush=True)
                gate(root, card, model)
        if gated(root) and not (root / "pause").exists():
            task(root, card)


@contextmanager
def candidate(dest):
    # One gate attempt per model across both hosts, released even after a crash.
    with ExitStack() as stack:
        try:
            stack.enter_context(legacy.exclusive(dest.parent / "probe.lock"))
        except BlockingIOError:
            yield False
        else:
            yield True


if __name__ == "__main__":
    root = p.workspace()
    index = int(sys.argv[1])
    require(index in m.CARDS[HOST], "excluded device")
    try:
        card = m.devices.inventory(index)
        require(card["uuid"] == sys.argv[2], "GPU mapping")
        run(root, card)
    except (BlockingIOError, InterruptedError, FileExistsError) as exc:
        print("defer", exc, flush=True)
        sys.exit(75)
    except (OSError, ValueError, RuntimeError, LookupError):
        traceback.print_exc()
        sys.exit(1)
