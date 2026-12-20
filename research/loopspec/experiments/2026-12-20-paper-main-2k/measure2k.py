"""Guarded native SGLang SSE measurement. One worker owns one paired unit."""

import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import matrix2k as m
from matrix2k import digest, once, read, require, save

# isort: split
import bench
import serve
from report import MED, SUM, reduce_rows

ALGO = {
    "ar": None,
    "loopspec": "LOOPSPEC",
    "lcs": "LCS",
    "lcsh-dflash2": "LCSH",
    "dflash2": "DFLASH",
}
GATES = [
    (m.O26, "lcsh-dflash2", 16, "greedy"),
    (m.O26, "lcsh-dflash2", 16, "sampling"),
    (m.O26, "dflash2", 1, "greedy"),
    (m.O14, "dflash2", 1, "sampling"),
    (m.O14, "lcsh-dflash2", 1, "greedy"),
    (m.DORY_NAME, "ar", 16, "greedy"),
    (m.HUG, "ar", 1, "greedy"),
    (m.RAVEN, "ar", 1, "greedy"),
]


class CapacityError(RuntimeError):
    pass


def launch(root, job, method, b, port, longest):
    model = job["model"]
    require(method in m.methods(model) and b in serve.SIZES, "unknown method or batch")
    ctx = m.context(model, job["dataset"], longest)
    env = {
        "CXX": "/usr/bin/g++-13",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SGLANG_CACHE_DIR": str(root / "cache" / job["host"] / job["uuid"]),
        "SGLANG_LCS_PRECAPTURE_SAMPLING": str(
            int(job["mode"] == "sampling" and method in ("lcs", "lcsh-dflash2"))
        ),
    }
    draft_sha = None
    if model == m.M.name:
        args = serve.cli(
            method, port, b, ctx, max(65536, (longest + m.LIMIT + 128) * b)
        )
        env.update(
            SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS="1",
            SGLANG_DISABLE_LEAN_ATTENTION="1",
            SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE="1",
        )
    else:
        env["SGLANG_RECURRENT_AR_CDB"] = "0"
        p = None
        if method in m.EXTRA:
            meta = m.verify_draft(model)
            require(meta == m.manifest(root)["models"][model]["draft"], "changed draft")
            p = m.draft(model)
            draft_sha = meta["sha256"]
        pure26 = method == "dflash2" and model == m.O26
        args = bench.service_command(
            model, method, port, b, ctx, paired_draft=p, pure_v2=pure26
        )
        if pure26:
            # Use the native registration on both models. The previous alias
            # plugin also resolved DFLASH2 to DFLASH before dispatch.
            args[args.index("--speculative-algorithm") + 1] = "DFLASH"
        if p:
            require(args[args.index("--speculative-draft-model-path") + 1] == str(p), p)
    require(
        args[args.index("--model-path") + 1]
        == str(m.manifest(root)["models"][model]["path"]),
        args,
    )
    require(
        (
            args[args.index("--speculative-algorithm") + 1]
            if "--speculative-algorithm" in args
            else None
        )
        == ALGO[method],
        args,
    )
    return args, env, ctx, draft_sha


def run_batch(proc, guard, logs, url, ids, method, sampling, limit, stops):
    guard.ready()
    require(proc.poll() is None, "server down")
    opts = bench.params(sampling, limit, stops)
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        rows = list(pool.map(lambda x: bench.stream(url, x, opts), ids))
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
    row = bench.http_metrics(rows, len(ids), method, stats, stops)
    bench.validate(row, ids, stops, limit)
    row.update(
        sampling_params=opts,
        input_ids=ids,
        num_retractions=sum(x["meta"]["num_retractions"] for x in rows),
        decode_peak_running=max(
            map(int, re.findall(r"Decode batch[^\n]*?#running-req: (\d+)", text)),
            default=0,
        ),
    )
    if row["num_retractions"] or (
        len(ids) > 1
        and min(map(len, row["output_ids"])) >= 32
        and not row["live_B_seconds"]
    ):
        raise CapacityError("retraction or requested batch did not overlap")
    return row


@contextmanager
def service(root, path, job, method, b, longest):
    port = bench.paired_port(job["index"])
    args, env, ctx, weight = launch(root, job, method, b, port, longest)
    url = f"http://127.0.0.1:{port}"
    with m.devices.supervised(path, job["index"], port, args, extra_env=env) as (
        proc,
        guard,
        pre,
    ):
        require(
            (pre["host"], pre["uuid"], pre["revision"])
            == (job["host"], job["uuid"], root.name),
            "stale device or code",
        )
        save(
            path / "options.json",
            {"pid": proc.pid, "env": env, "draft_sha256": weight, "context": ctx},
        )
        log = path / "service.log"
        deadline = time.monotonic() + 1200
        while True:
            guard.ready()
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(("Startup failed", proc.returncode, path))
            text = log.read_text(errors="replace")
            if "The server is fired up and ready to roll!" in text:
                break
            time.sleep(1)
        owner = bench.listener(proc, port)
        with bench.http(url, "/get_server_info", timeout=30) as response:
            info = json.load(response)
        save(path / "info.json", info)
        save(path / "listener.json", {"port": port, "owner": owner})
        bench.verify_info(info, args)
        require(
            info.get("speculative_algorithm") == ALGO[method],
            info.get("speculative_algorithm"),
        )
        if weight:
            require(
                info["speculative_draft_model_path"] == str(m.draft(job["model"])),
                "server draft mismatch",
            )
        if job["model"] == m.M.name:
            require("Loaded 507 Dory checkpoint tensors" in text, "Dory load")
        print("ready", path, flush=True)
        with log.open(errors="replace") as logs:
            logs.seek(0, os.SEEK_END)

            def run(ids, limit, stops):
                require(
                    len(ids) == b and all(len(x) + limit + 16 <= ctx for x in ids),
                    ("context or batch", ctx, b, limit, list(map(len, ids))),
                )
                return run_batch(
                    proc,
                    guard,
                    logs,
                    url,
                    ids,
                    method,
                    job["mode"] == "sampling",
                    limit,
                    stops,
                )

            yield run, guard
        require(proc.poll() is None, "server failed before retirement")


def gate(root, index, number):
    model, method, b, mode = GATES[number]
    key = f"{m.SHORT[model]}-{mode}-MATH-500-b{b}"
    job = m.bind(root, m.matrix()[key], m.devices.inventory(index))
    src = m.inputs(root, job)
    ids = [x["input_ids"] for x in sorted(src, key=lambda x: -len(x["input_ids"]))[:b]]
    base = root / "gates" / str(number)
    path = base / str(time.time_ns())
    stress = method == "lcsh-dflash2" and b == 16
    with service(root, path, job, method, b, len(ids[0])) as (run, guard):
        warm = run(ids, 32, set())
        save(path / "warm.json", warm)
        # Only this separate stress test forces generation beyond an EOS.
        row = run(ids, 2048 if stress else 48, set() if stress else set(m.STOPS[model]))
        save(path / "probe.json", row)
        guard.record(path / "probe.json")
        guard.finish()
        if stress:
            require(
                row["output_tokens"] == 32768
                and row["live_B_seconds"] > 0
                and row["decode_peak_running"] == 16,
                "B16 capacity gate",
            )
    result = dict(
        binding=job,
        method=method,
        service=str(path),
        draft_sha256=m.DRAFTS[model] if method in m.EXTRA else None,
        **{
            k: row[k]
            for k in (
                "num_retractions",
                "output_tokens",
                "decode_peak_running",
                "whole_decode_tok_s",
                "accept_length",
                "sampling_params",
                "live_B_seconds",
            )
        },
    )
    once(base / "pass.json", result)
    print("PASS", number, result, flush=True)


def name(i, t):
    return f"{i:05d}-{t}.json"


def batch_rows(seg, src, job, i, t, b, write=False):
    if not t:
        return src[i : i + b]
    require(b == 1 and job["dataset"] == "MT-Bench", "invalid turn")
    first = read(seg / "ar" / "raw" / name(i, 0))["output_ids"][0]
    path = seg / "history" / name(i, t)
    if write and not path.exists():
        once(
            path,
            m.prompts.render(
                m.tokenizer(job["model"]), job["model"], src[i]["turns"], first
            ),
        )
    row = read(path)
    require(
        row["history"] == first and row["turns"] == src[i]["turns"],
        "changed MT history",
    )
    return [row]


def check(row, job, method, segment, rows, i, t):
    ids = [x["input_ids"] for x in rows]
    model = job["model"]
    stops = set(m.STOPS[model])
    cap = m.budget(model, job["dataset"], t, len(ids[0]))
    require(
        (row["binding"], row["method"], row["segment"], row["position"], row["turn"])
        == (job, method, segment, i, t),
        "binding mismatch",
    )
    require(
        row["input_hash"] == digest(rows)
        and row["input_ids"] == ids
        and row["actual_batch"] == len(ids),
        "input mismatch",
    )
    require(
        row["sampling_params"] == bench.params(job["mode"] == "sampling", cap, stops)
        and row["draft_sha256"] == (m.DRAFTS[model] if method in m.EXTRA else None),
        "decode protocol",
    )
    require(
        row["clock"] == "http-stream"
        and row["prefill_s"] >= 0
        and row["e2e_s"] >= row["decode_s"] >= 0
        and row["num_retractions"] == 0,
        "timing/retraction",
    )
    bench.validate(row, ids, stops, cap)
    for raw, x, y in zip(row["raw"], ids, row["output_ids"], strict=True):
        meta = raw["meta"]
        require(
            raw["output_ids"] == y
            and meta["prompt_tokens"] == len(x)
            and meta["completion_tokens"] == len(y)
            and meta["num_retractions"] == 0
            and meta["finish_reason"]["type"] in ("stop", "length"),
            "request audit",
        )


def compare(ar, row):
    require(
        ar["method"] == "ar"
        and all(
            ar[k] == row[k]
            for k in (
                "binding",
                "segment",
                "position",
                "turn",
                "input_hash",
                "input_ids",
                "sampling_params",
                "actual_batch",
            )
        ),
        "not paired",
    )
    if row["binding"]["mode"] == "sampling":
        return []
    diffs = []
    for lane, (x, y) in enumerate(
        zip(ar["output_ids"], row["output_ids"], strict=True)
    ):
        stop = (len(x), ar["stop_reasons"][lane]) != (len(y), row["stop_reasons"][lane])
        if x != y or stop:
            at = next(
                (n for n, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
            )
            diffs.append(
                {
                    "index": row["position"] + lane,
                    "turn": row["turn"],
                    "first": at,
                    "ar": x[at : at + 1],
                    "observed": y[at : at + 1],
                    "ar_length": len(x),
                    "length": len(y),
                    "stop_diff": stop,
                }
            )
    return diffs


def reduce(seg, job, segment, method, src):
    folder = seg / method
    items, hashes, ar_hashes, observations, errors = [], [], [], [], []
    seen = set()
    services = {}
    lo, hi, b = job["segments"][segment]
    plan = list(m.batches(job, segment))
    require(
        {p.name for p in (folder / "raw").glob("*.json")}
        == {name(i, t) for i, t, _ in plan},
        "batch coverage",
    )
    for i, t, b in plan:
        f = folder / "raw" / name(i, t)
        row = read(f)
        check(row, job, method, segment, batch_rows(seg, src, job, i, t, b), i, t)
        for raw in row["raw"]:
            require(raw["rid"] not in seen, "duplicate request")
            seen.add(raw["rid"])
        run = Path(row["service"])
        if str(run) not in services:
            pre = read(run / "preflight.json")
            require(
                all(pre[k] == job[k] for k in ("host", "uuid", "index"))
                and pre["revision"] == job["runtime_sha"]
                and read(run / "options.json")["draft_sha256"] == row["draft_sha256"],
                "preflight drift",
            )
            services[str(run)] = m.sha(run / "command.json")
        if method != "ar":
            ar = seg / "ar" / "raw" / f.name
            errors.extend(compare(read(ar), row))
            ar_hashes.append(m.sha(ar))
        items.append({k: row[k] for k in (*SUM, *MED)})
        hashes.append([row["input_hash"], row["sampling_params"]])
        observations.append(m.sha(f))
    totals = reduce_rows(items)
    require(
        totals["whole_decode_tok_s"]
        and totals["accept_length"]
        and len(seen) == len(plan) * b,
        "invalid totals",
    )
    ar_rate = totals["whole_decode_tok_s"]
    if method != "ar":
        ar = read(seg / "ar" / "result.json")
        require(
            digest(ar_hashes) == ar["raw_hash"] and digest(hashes) == ar["input_hash"],
            "AR drift",
        )
        ar_rate = ar["whole_decode_tok_s"]
    greedy = job["mode"] == "greedy"
    result = {k: v for k, v in job.items() if k != "segments"}
    result.update(
        method=method,
        segment=segment,
        actual_batch=b,
        start=lo,
        end=hi,
        samples=hi - lo,
        requests=len(seen),
        clock="http-stream",
        max_new_tokens=m.LIMIT,
        draft_sha256=row["draft_sha256"],
        num_retractions=0,
        input_hash=digest(hashes),
        raw_hash=digest(observations),
        ar_whole_decode_tok_s=ar_rate,
        same_gpu_speedup=totals["whole_decode_tok_s"] / ar_rate,
        first_diffs=len(errors) if greedy else None,
        stop_diffs=sum(d["stop_diff"] for d in errors) if greedy else None,
        **totals,
    )
    once(folder / "audit.json", {"services": services, "errors": errors})
    once(folder / "result.json", result)
    return result


def promote(guard, pending, raw):
    guard.ready()
    while pending and pending[0][0] <= guard.safe:
        _, p = pending.pop(0)
        os.link(p, raw / p.name)
        p.unlink()


def measure(root, seg, job, segment, method, src, path):
    folder = seg / method
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = list(m.batches(job, segment))
    missing = [x for x in plan if not (raw / name(*x[:2])).exists()]
    if missing:
        model = job["model"]
        weight = m.DRAFTS[model] if method in m.EXTRA else None
        pending = []
        b = plan[0][2]
        if method == "ar" and job["dataset"] == "MT-Bench":
            m.tokenizer(model)
        with service(
            root, path, job, method, b, max(len(x["input_ids"]) for x in src)
        ) as (run, guard):
            warm = run(
                [x["input_ids"] for x in src[plan[0][0] : plan[0][0] + b]], 32, set()
            )
            save(path / "warm.json", warm)
            for j, (i, t, b) in enumerate(missing):
                if t and method == "ar":
                    guard.finish()
                promote(guard, pending, raw)
                rows = batch_rows(seg, src, job, i, t, b, method == "ar")
                ids = [x["input_ids"] for x in rows]
                row = run(
                    ids,
                    m.budget(model, job["dataset"], t, len(ids[0])),
                    set(m.STOPS[model]),
                )
                row.update(
                    binding=job,
                    method=method,
                    segment=segment,
                    position=i,
                    turn=t,
                    input_hash=digest(rows),
                    actual_batch=b,
                    service=str(path),
                    draft_sha256=weight,
                )
                check(row, job, method, segment, rows, i, t)
                p = path / "pending" / name(i, t)
                save(p, row)
                guard.record(p)
                pending.append((len(guard.outputs), p))
                if j == 0 or j % 5 == 0 or j + 1 == len(missing):
                    save(
                        folder / "progress.json",
                        {
                            "total": len(plan),
                            "sent": len(plan) - len(missing) + j + 1,
                            "service": str(path),
                            "time": time.time(),
                            "last_tok_s": row["whole_decode_tok_s"],
                        },
                    )
            guard.finish()
            promote(guard, pending, raw)
            require(not pending, "guard did not finish")
        time.sleep(3)
    return reduce(seg, job, segment, method, src)


def worker(root, key):
    job = read(root / "bindings" / (key + ".json"))
    require(
        job == m.bind(root, m.matrix()[key], job) and job["host"] == m.HOST,
        "bad binding",
    )
    src = m.inputs(root, job)
    for segment in job["segments"]:
        seg = root / "jobs" / key / segment
        for method in m.methods(job["model"]):
            stamp = root / "points" / f"{key}.{segment}.{method}.json"
            if stamp.exists():
                continue
            path = root / "services" / key / segment / method / str(time.time_ns())
            state = {
                "key": key,
                "segment": segment,
                "method": method,
                "service": str(path),
                "pid": os.getpid(),
                "time": time.time(),
            }
            save(root / "current" / (key + ".json"), state)
            if method != "ar" and not (seg / "ar/result.json").exists():
                once(stamp, dict(**state, status="blocked_ar"))
                continue
            try:
                result = measure(root, seg, job, segment, method, src, path)
            except (BlockingIOError, InterruptedError):
                raise
            except Exception as exc:
                log = path / "service.log"
                tail = ""
                if log.exists():
                    with log.open("rb") as f:
                        f.seek(max(0, log.stat().st_size - 32768))
                        tail = f.read().decode(errors="replace")
                msg = str(exc) + "\n" + tail
                oom = re.search(
                    r"out of memory|OutOfMemoryError|Not enough memory|CUDA_ERROR_OUT_OF_MEMORY",
                    msg,
                    re.IGNORECASE,
                )
                if not (
                    oom
                    or isinstance(exc, CapacityError)
                    or re.search(
                        r"num_retractions['\"]?: [1-9]|retracting requests",
                        msg,
                        re.IGNORECASE,
                    )
                ):
                    raise
                traceback.print_exc()
                failure = dict(
                    **state, status="oom" if oom else "capacity", reason=str(exc)[:1000]
                )
                once(seg / method / "failure.json", failure)
                once(stamp, failure)
            else:
                once(stamp, dict(status="complete", **result))
                print(
                    "settled",
                    key,
                    segment,
                    method,
                    result["whole_decode_tok_s"],
                    flush=True,
                )
    once(root / "settled" / (key + ".json"), job)


if __name__ == "__main__":
    root = m.checkout()
    try:
        if sys.argv[1] == "gate":
            gate(root, int(sys.argv[2]), int(sys.argv[3]))
        elif sys.argv[1] == "worker":
            worker(root, sys.argv[2])
        else:
            raise ValueError(sys.argv)
    except (BlockingIOError, InterruptedError) as exc:
        print("DEFER", exc, flush=True)
        sys.exit(75)
