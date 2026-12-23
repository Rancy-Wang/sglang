"""One child per shared GPU lease for Dory 1.0-4B DFlash2 + LCSH 2K main table."""

import json
import os
import re
import sys
import time
import traceback
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

import protocol as p
from protocol import HOST, legacy, m, old, read, require

bench = old.bench
serve = old.serve
ALGO = {"ar": None, "dflash2": "DFLASH", "lcsh-dflash2": "LCSH"}


def launch(root, job, method, b, port, longest, *, narrow=None):
    require(method in p.METHODS and b in serve.SIZES, "unknown method or batch")
    ctx = m.context(m.DORY_NAME, job["dataset"], longest)
    capacity = max(65536, (longest + m.LIMIT + 128) * b)
    args = serve.cli("ar", port, b, ctx, capacity)
    if narrow is None:
        narrow = method == "dflash2" and read(root / "gates/0/pass.json")["narrow"]
    require(not narrow or method == "dflash2", "wrong verify path")
    env = {
        "SGLANG_DORY_DFLASH_VERIFY_LAYOUT": narrow or "",
        "SGLANG_LCS_CYCLE_PROFILE": "0",
        "CXX": "/usr/bin/g++-13",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SGLANG_CACHE_DIR": str(root / "cache" / job["host"] / job["uuid"]),
        "SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS": "1",
        "SGLANG_DISABLE_LEAN_ATTENTION": "1",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "1",
        "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER": "0",
        "SGLANG_LCS_PRECAPTURE_SAMPLING": str(
            int(job["mode"] == "sampling" and method == "lcsh-dflash2")
        ),
    }
    draft_sha = None
    if method in p.DRAFT_METHODS:
        meta = p.verify_draft()
        require(
            meta == p.manifest(root)["models"][m.DORY_NAME]["draft"], "changed draft"
        )
        draft_sha = meta["sha256"]
        if method == "dflash2":
            args += [
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                str(p.DRAFT_PATH),
                "--speculative-dflash-block-size",
                "8",
            ]
        else:
            args += [
                "--speculative-algorithm",
                "LCSH",
                "--lcs-draft-variant",
                "dflash2",
                "--lcsh-verify-width",
                "8",
                "--speculative-draft-model-path",
                str(p.DRAFT_PATH),
            ]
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


@contextmanager
def server(root, path, job, method, b, longest, *, narrow=None):
    p.owns(job)
    port = bench.paired_port(job["index"])
    args, env, ctx, weight = launch(root, job, method, b, port, longest, narrow=narrow)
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
                "draft_sha256": weight,
                "context": ctx,
                "shared_lock": str(p.shared_path(job)),
            },
        )
        deadline = time.monotonic() + 1200
        log = path / "service.log"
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
        m.save(path / "info.json", info)
        m.save(path / "listener.json", {"port": port, "owner": owner})
        bench.verify_info(info, args)
        require(info.get("speculative_algorithm") == ALGO[method], "algorithm")
        require("Loaded 507 Dory checkpoint tensors" in text, "Dory load")
        if method == "ar":
            require("Capture target decode CUDA graph end" in text, "AR graph")
        elif method == "dflash2":
            for marker in (
                "Capture target verify CUDA graph end",
                "Capture draft verify CUDA graph end",
                "DFLASH selector decode folded",
            ):
                require(marker in text, marker)
        else:
            for size in serve.SIZES:
                if size <= b:
                    require(
                        f"LCS captured mixed-depth graph BS={size} " in text,
                        ("LCSH graph", size),
                    )
        if layout := env["SGLANG_DORY_DFLASH_VERIFY_LAYOUT"]:
            require(f"Dory DFLASH SM80 verify layout={layout}" in text, "tile inactive")
        print("ready", path, flush=True)
        with log.open(errors="replace") as logs:
            logs.seek(0, os.SEEK_END)

            def run(ids, limit, stops, *, ordered=False):
                require(
                    len(ids) == b and all(len(x) + limit + 16 <= ctx for x in ids),
                    ("context or batch", ctx, b, limit, list(map(len, ids))),
                )
                if ordered:
                    return ordered_probe(url, ids, limit, guard, logs, method)
                return old.run_batch(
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


def check(row, job, method, segment, rows, i, t):
    ids = [x["input_ids"] for x in rows]
    stops = set(m.STOPS[m.DORY_NAME])
    cap = m.budget(m.DORY_NAME, job["dataset"], t, len(ids[0]))
    expected_draft = p.DRAFT_SHA if method in p.DRAFT_METHODS else None
    require(
        (row["binding"], row["method"], row["segment"], row["position"], row["turn"])
        == (job, method, segment, i, t),
        "binding mismatch",
    )
    require(
        row["input_hash"] == m.digest(rows)
        and row["input_ids"] == ids
        and row["actual_batch"] == len(ids),
        "input mismatch",
    )
    require(
        row["sampling_params"] == bench.params(job["mode"] == "sampling", cap, stops)
        and row["draft_sha256"] == expected_draft,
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


def reduce_segment(seg, job, segment, method, src):
    folder = seg / method
    items, hashes, ar_hashes, observations, errors = [], [], [], [], []
    seen = set()
    services = {}
    lo, hi, b = job["segments"][segment]
    plan = list(m.batches(job, segment))
    require(
        {x.name for x in (folder / "raw").glob("*.json")}
        == {old.name(i, t) for i, t, _ in plan},
        "batch coverage",
    )
    for i, t, b in plan:
        f = folder / "raw" / old.name(i, t)
        row = read(f)
        check(row, job, method, segment, old.batch_rows(seg, src, job, i, t, b), i, t)
        for raw in row["raw"]:
            require(raw["rid"] not in seen, "duplicate request")
            seen.add(raw["rid"])
        run_dir = Path(row["service"])
        if str(run_dir) not in services:
            pre = read(run_dir / "preflight.json")
            require(
                all(pre[k] == job[k] for k in ("host", "uuid", "index"))
                and pre["revision"] == job["runtime_sha"]
                and read(run_dir / "options.json")["draft_sha256"]
                == row["draft_sha256"],
                "preflight drift",
            )
            services[str(run_dir)] = m.sha(run_dir / "command.json")
        if method != "ar":
            ar_file = seg / "ar" / "raw" / f.name
            errors.extend(old.compare(read(ar_file), row))
            ar_hashes.append(m.sha(ar_file))
        items.append({k: row[k] for k in (*old.SUM, *old.MED)})
        hashes.append([row["input_hash"], row["sampling_params"]])
        observations.append(m.sha(f))
    totals = old.reduce_rows(items)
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
            m.digest(ar_hashes) == ar["raw_hash"]
            and m.digest(hashes) == ar["input_hash"],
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
        pure_verify_layout=(
            read(Path(row["service"]) / "options.json")["env"][
                "SGLANG_DORY_DFLASH_VERIFY_LAYOUT"
            ]
            or "64x8"
        )
        if method == "dflash2"
        else None,
        max_new_tokens=m.LIMIT,
        draft_sha256=row["draft_sha256"],
        num_retractions=0,
        input_hash=m.digest(hashes),
        raw_hash=m.digest(observations),
        ar_whole_decode_tok_s=ar_rate,
        same_gpu_speedup=totals["whole_decode_tok_s"] / ar_rate,
        first_diffs=len(errors) if greedy else None,
        stop_diffs=sum(d["stop_diff"] for d in errors) if greedy else None,
        **totals,
    )
    m.once(folder / "audit.json", {"services": services, "errors": errors})
    m.once(folder / "result.json", result)
    return result


def check_tiles(path, job):
    """Use the same UUID lease, preflight and competition guard as the services."""
    from tile_probe import winner

    folder = path / "kernel"
    evidence = folder / "tiles.json"
    p.owns(job)
    port = bench.paired_port(job["index"])
    args = [sys.executable, "-u", str(p.HERE / "tile_probe.py"), str(evidence)]
    with m.devices.supervised(folder, job["index"], port, args) as (proc, guard, pre):
        require(
            pre["uuid"] == job["uuid"] and pre["revision"] == job["runtime_sha"],
            "wrong probe device or build",
        )
        require(proc.wait(timeout=600) == 0, "kernel probe failed")
        guard.record(evidence)
        guard.finish()
    result = read(evidence)
    cases = result["cases"]
    require(
        result["uuid"] == job["uuid"]
        and len(cases) == 12
        and {(x["batch"], x["window"], x["prefix"][0]) for x in cases}
        == {(b, w, n) for b in (1, 16) for w in (-1, 1023) for n in (49, 1020, 2353)}
        and winner(cases) == result["selected"],
        "unexpected probe",
    )
    print("bitwise tile selection", result["selected"], flush=True)
    return result["selected"]


def ordered_probe(url, ids, limit, guard, logs, method):
    """One ordered batch for A/B only. Formal runs still use the Track A client.

    The pretokenized batch follows TokenizerManager._send_batch_request.
    Independent TCP connections can otherwise reorder lanes during prefill.
    """
    params = bench.params(False, limit, set())
    rids = [uuid.uuid4().hex for _ in ids]
    guard.ready()
    sent = time.perf_counter()
    rows = [dict(rid=rid, sent=sent, output_ids=[], events=[]) for rid in rids]
    with bench.http(
        url,
        "/generate",
        dict(rid=rids, input_ids=ids, stream=True, sampling_params=params),
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            part = json.loads(raw)
            if "error" in part:
                raise RuntimeError(part)
            lane = part["index"]
            state = rows[lane]
            meta = part["meta_info"]
            n = meta["completion_tokens"]
            current = part.get("output_ids") or []
            state["output_ids"] = (
                current if len(current) == n else state["output_ids"] + current
            )
            require(
                meta["id"] == rids[lane] and len(state["output_ids"]) == n,
                "ordered stream drift",
            )
            if n:
                state["events"].append((time.perf_counter(), n))
            state["meta"] = meta
    guard.ready()
    require(
        all(
            r["meta"]["finish_reason"]["type"] == "length"
            and r["meta"]["num_retractions"] == 0
            and len(r["output_ids"]) == limit
            for r in rows
        ),
        "incomplete ordered probe",
    )
    logtext = logs.read()
    for attempt in range(101):
        try:
            stats = bench.counts(method, rows, logtext)
            break
        except LookupError:
            if attempt == 100:
                raise
            time.sleep(0.02)
            logtext += logs.read()
    row = bench.http_metrics(rows, len(ids), method, stats, set())
    bench.validate(row, ids, set(), limit)
    row.update(
        input_ids=ids,
        sampling_params=params,
        num_retractions=sum(r["meta"]["num_retractions"] for r in rows),
        decode_peak_running=max(
            map(int, re.findall(r"Decode batch[^\n]*?#running-req: (\d+)", logtext)),
            default=0,
        ),
    )
    return row


def prefer_narrow(stock, trial):
    require(
        stock["input_ids"] == trial["input_ids"]
        and stock["sampling_params"] == trial["sampling_params"],
        "unpaired A/B",
    )
    return (
        trial["output_ids"] == stock["output_ids"]
        and trial["stop_reasons"] == stock["stop_reasons"]
        and trial["whole_decode_tok_s"] > stock["whole_decode_tok_s"]
        and trial["live_B_tok_s"] > stock["live_B_tok_s"]
    )


def gate(root, card, number):
    method, b, mode = p.GATES[number]
    key = f"{m.SHORT[m.DORY_NAME]}-{mode}-MATH-500-b{b}"
    job = p.bind(root, p.matrix()[key], card)
    src = p.inputs(root, job)
    ids = [x["input_ids"] for x in sorted(src, key=lambda x: -len(x["input_ids"]))[:b]]
    base = root / "gates" / str(number)
    path = base / str(time.time_ns())

    def measure(label, algo, narrow, n, *, check_trial=False):
        folder = path / label
        with server(root, folder, job, algo, b, len(ids[0]), narrow=narrow) as (
            run,
            guard,
        ):
            m.save(folder / "warm.json", run(ids, 32, set()))
            probe = run(ids, n, set(), ordered=n == 128)
            m.save(folder / "probe.json", probe)
            guard.record(folder / "probe.json")
            guard.finish()
            require(
                probe["output_tokens"] == n * b
                and probe["live_B_seconds"] > 0
                and probe["num_retractions"] == 0,
                "bad gate probe",
            )
            print(label, algo, n, probe["whole_decode_tok_s"], flush=True)
            if check_trial and prefer_narrow(stock, probe):
                full = run(ids, 2048, set())
                m.save(folder / "full.json", full)
                guard.record(folder / "full.json")
                guard.finish()
                return probe, full
        return probe, None

    narrow = False
    row = None
    selected = check_tiles(path, job) if number == 0 else None
    if mode == "greedy":
        ref, _ = measure("reference", "ar", False, 128)
        stock, _ = measure("baseline", method, False, 128)
        audit = []
        for i, (x, y) in enumerate(
            zip(ref["output_ids"], stock["output_ids"], strict=True)
        ):
            first = next(
                (j for j, (a, c) in enumerate(zip(x, y, strict=True)) if a != c), None
            )
            if first is not None:
                audit.append(dict(lane=i, first=first, ar=x[first], observed=y[first]))
        m.save(path / "first-diffs.json", audit)
        require(all(a["first"] > 0 for a in audit), ("first token mismatch", audit))
        if method == "dflash2" and selected:
            trial, row = measure("narrow", method, selected, 128, check_trial=True)
            narrow = selected if row is not None else False
            m.save(
                path / "decision.json",
                dict(
                    narrow=narrow,
                    candidate=selected,
                    identical=trial["output_ids"] == stock["output_ids"],
                    rates=[
                        (r["whole_decode_tok_s"], r["live_B_tok_s"])
                        for r in (stock, trial)
                    ],
                    binding=job,
                ),
            )
    elif method == "dflash2":
        narrow = read(root / "gates/0/pass.json")["narrow"]
    if row is None:
        row, _ = measure("saturation", method, narrow, 2048)
    require(
        row["output_tokens"] == 32768
        and row["decode_peak_running"] == 16
        and row["num_retractions"] == 0,
        "B16 capacity gate",
    )
    result = dict(
        binding=job,
        method=method,
        service=str(path / ("narrow" if number == 0 and narrow else "saturation")),
        narrow=narrow,
        draft_sha256=p.DRAFT_SHA,
        **{
            k: row[k]
            for k in (
                "num_retractions",
                "output_tokens",
                "decode_peak_running",
                "whole_decode_tok_s",
                "accept_length",
                "accept_rate",
                "sampling_params",
                "live_B_seconds",
            )
        },
    )
    m.once(base / "pass.json", result)
    print("PASS", number, result, flush=True)


def gated(root):
    for number, (method, b, mode) in enumerate(p.GATES):
        path = root / "gates" / str(number) / "pass.json"
        if not path.is_file():
            return False
        res = read(path)
        job = res["binding"]
        require(
            job == p.bind(root, p.matrix()[job["key"]], job)
            and (res["method"], job["batch"], job["mode"]) == (method, b, mode)
            and res["num_retractions"] == 0
            and res["draft_sha256"] == p.DRAFT_SHA,
            "gate mismatch",
        )
        require(
            res["narrow"]
            == (method == "dflash2" and read(root / "gates/0/pass.json")["narrow"]),
            "verify configuration changed",
        )
        if b == 16:
            require(
                res["output_tokens"] == 32768
                and res["decode_peak_running"] == 16
                and res["live_B_seconds"] > 0,
                "missing saturation evidence",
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
                "pid": os.getpid(),
                "time": time.time(),
            },
        )
        weight = p.DRAFT_SHA if method in p.DRAFT_METHODS else None
        pending = []
        b = plan[0][2]
        if method == "ar" and job["dataset"] == "MT-Bench":
            m.tokenizer(m.DORY_NAME)
        with server(
            root, path, job, method, b, max(len(x["input_ids"]) for x in src)
        ) as (run, guard):
            warm = run(
                [x["input_ids"] for x in src[plan[0][0] : plan[0][0] + b]], 32, set()
            )
            m.save(path / "warm.json", warm)
            for j, (i, t, b) in enumerate(missing):
                if t and method == "ar":
                    guard.finish()
                old.promote(guard, pending, raw)
                rows = old.batch_rows(seg, src, job, i, t, b, method == "ar")
                ids = [x["input_ids"] for x in rows]
                row = run(
                    ids,
                    m.budget(m.DORY_NAME, job["dataset"], t, len(ids[0])),
                    set(m.STOPS[m.DORY_NAME]),
                )
                row.update(
                    binding=job,
                    method=method,
                    segment=segment,
                    position=i,
                    turn=t,
                    input_hash=m.digest(rows),
                    actual_batch=b,
                    service=str(path),
                    draft_sha256=weight,
                )
                check(row, job, method, segment, rows, i, t)
                out = path / "pending" / old.name(i, t)
                m.save(out, row)
                guard.record(out)
                pending.append((len(guard.outputs), out))
                if j == 0 or j % 5 == 0 or j + 1 == len(missing):
                    m.save(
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
            old.promote(guard, pending, raw)
            require(not pending, "unverified outputs")
        time.sleep(3)
    result = reduce_segment(seg, job, segment, method, src)
    m.once(
        root / "points" / f"{job['key']}.{segment}.{method}.json",
        {"status": "complete", **result},
    )
    print(
        "settled", job["key"], segment, method, result["whole_decode_tok_s"], flush=True
    )


def choose(jobs, bindings, settled, card, skip):
    """Run non-BBH first; once all non-BBH are bound/settled, start BBH shards immediately."""
    unbound_non_bbh = any(
        k not in settled and k not in bindings and j["dataset"] != "BBH"
        for k, j in jobs.items()
    )
    for key, job in jobs.items():
        if key in settled or key in skip:
            continue
        bound = bindings.get(key)
        if bound is not None and all(
            bound[k] == card[k] for k in ("host", "index", "uuid")
        ):
            return key
        if bound is not None:
            continue
        if unbound_non_bbh and job["dataset"] == "BBH":
            continue
        return key


@contextmanager
def candidate(dest):
    with ExitStack() as stack:
        try:
            stack.enter_context(legacy.exclusive(dest.parent / "probe.lock"))
        except BlockingIOError:
            yield False
        else:
            yield True


def run(root, card):
    with p.device(root, card):
        for number in range(len(p.GATES)):
            dest = root / "gates" / str(number) / "pass.json"
            if (root / "pause").exists():
                return
            if dest.exists() or (
                number == 1 and not (root / "gates/0/pass.json").exists()
            ):
                continue
            with candidate(dest) as acquired:
                if not acquired or dest.exists():
                    continue
                print("gate", number, card["uuid"], flush=True)
                gate(root, card, number)
        if not gated(root) or (root / "pause").exists():
            return
        jobs = p.matrix()
        bindings = {
            k: read(root / "bindings" / (k + ".json"))
            for k in legacy.names(root / "bindings")
        }
        settled = legacy.names(root / "settled")
        skip = set()
        while key := choose(jobs, bindings, settled, card, skip):
            path = root / "bindings" / (key + ".json")
            expected = p.bind(root, jobs[key], card)
            if key not in bindings and not m.claim(path, expected):
                bindings[key] = read(path)
                continue
            job = read(path)
            if (root / "settled" / (key + ".json")).exists():
                settled.add(key)
                continue
            require(job == expected, "changed assignment")
            print("paired", key, card["uuid"], flush=True)
            src = p.inputs(root, job)
            for segment in job["segments"]:
                for method in p.METHODS:
                    stamp = root / "points" / f"{key}.{segment}.{method}.json"
                    if stamp.exists():
                        continue
                    try:
                        formal(root, job, src, segment, method)
                    except (BlockingIOError, InterruptedError):
                        raise
                    except Exception as exc:
                        traceback.print_exc()
                        msg = str(exc)
                        oom = re.search(
                            r"out of memory|OutOfMemoryError|Not enough memory|CUDA_ERROR_OUT_OF_MEMORY",
                            msg,
                            re.IGNORECASE,
                        )
                        if not (
                            oom
                            or isinstance(exc, old.CapacityError)
                            or "num_retractions" in msg
                        ):
                            raise
                        failure = dict(
                            key=key,
                            segment=segment,
                            method=method,
                            status="oom" if oom else "capacity",
                            reason=msg[:1000],
                            time=time.time(),
                        )
                        m.save(
                            root
                            / "failures"
                            / key
                            / segment
                            / method
                            / f"{time.time_ns()}.json",
                            failure,
                        )
                        raise
            m.once(root / "settled" / (key + ".json"), job)
            return


if __name__ == "__main__":
    root = p.workspace()
    index = int(sys.argv[1])
    require(index in p.CARDS[HOST], "excluded device")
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
