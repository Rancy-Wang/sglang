"""Paired diagnostics only. Never writes to either formal result archive."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-21-paper-main-2k-loopcache"))
import runner as old
from protocol import BASE, BASE_HASH, MODELS, legacy, m, read, require, verify_model

# Dispatch policy for this experiment only. Archived bindings keep their
# original device identities for the same-card and manifest checks.
ACTIVE_CARDS = {"a12": range(8), "a13": range(1, 8)}
BENCH = old.bench
OFFICIAL = m.HOME / "repo/LoopCache-official"
REF_SHA = "e8bb649c260dce7ece85958ce1288b131596c74e"
GRID = [(1, 512), (1, 2048), (1, 16384), (2, 2048), (4, 2048), (8, 2048), (16, 2048)]


def cases(model, grid):
    manifest = read(BASE / "manifest.json")
    spec = manifest["models"][model]
    verify_model(model, spec)
    path = BASE / "inputs" / m.SHORT[model] / "MATH-500.json"
    require(m.sha(path) == spec["inputs"]["MATH-500"]["sha256"], "data")
    rows = read(path)
    if grid in ("stress", "audit"):
        ordered = sorted((r["input_ids"] for r in rows), key=len)
        sizes = [16] if grid == "stress" else [1, 2, 4, 8, 16]
        batches = {}
        for b in sizes:
            ids = (
                ordered[-b:]
                if grid == "stress"
                else ordered[40 * b // 2 : 40 * b // 2 + b]
            )
            batches[f"b{b}-{grid}"] = ids
        return [
            {"case": k, "ids": v, "input_hash": m.digest(v)} for k, v in batches.items()
        ]
    bank = [t for r in rows for t in r["input_ids"]]
    out = []
    for b, length in grid:
        ids = []
        for i in range(b):
            # Keep the final question, generation prefix and stop contract intact.
            question = next(
                r["input_ids"] for r in rows[i:] if len(r["input_ids"]) < length
            )
            start = 997 * i
            ids.append(bank[start : start + length - len(question)] + question)
        require(all(len(x) == length for x in ids), "context")
        out.append({"case": f"b{b}-l{length}", "ids": ids, "input_hash": m.digest(ids)})
    return out


def run_official(args, folder, model, card, inputs):
    cmd = m.devices.command
    require(
        cmd("git", "-C", str(OFFICIAL), "rev-parse", "HEAD") == REF_SHA
        and not cmd("git", "-C", str(OFFICIAL), "diff", "HEAD", "--name-only"),
        "official checkout",
    )
    config = folder / "reference.json"
    m.once(
        config,
        {
            "model": model,
            "path": str(m.prompts.model_path(model)),
            "reference": str(OFFICIAL),
            "revision": REF_SHA,
            "cases": inputs,
            "tokens": args.tokens,
            "repeats": args.repeats,
        },
    )
    hf = m.HOME / "experiments/loopspec/2026-12-03-lcs-opt-and-6method-2k/profile_r3"
    env = {
        "PYTHONPATH": f"{OFFICIAL}:{hf}/hf457-kernels:{hf}/hf457",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    argv = [sys.executable, "-u", str(HERE / "official.py"), str(config)]
    with m.devices.supervised(
        folder / "server",
        card["index"],
        BENCH.paired_port(card["index"]),
        argv,
        extra_env=env,
    ) as (proc, guard, pre):
        require(pre["uuid"] == card["uuid"], "uuid")
        require(proc.wait(timeout=5400) == 0, "official process failed")
        guard.ready()
        for file in folder.glob("m*.json"):
            guard.record(file)
        guard.finish()


def run_kernels(folder, card):
    argv = [sys.executable, "-u", str(HERE / "test_auto.py")]
    with m.devices.supervised(
        folder / "server",
        card["index"],
        BENCH.paired_port(card["index"]),
        argv,
        extra_env={"LOOPCACHE_KERNEL_GATE": "1"},
    ) as (proc, guard, pre):
        require(pre["uuid"] == card["uuid"], "uuid")
        require(proc.wait(timeout=900) == 0, "GPU unit tests failed")
        guard.ready()


def counters(rows, text, expected):
    found = {}
    detail = {
        rid: (int(one), int(three))
        for rid, one, three in re.findall(
            r"LoopCache rid=(\S+) [^\n]*? m1_steps=(\d+) m3_steps=(\d+)", text
        )
    }
    for rid, method, steps, n, accepted, verified, graph, peak in old.LOG.findall(text):
        require(
            rid not in found
            and (method == expected or (expected == "auto" and method in ("1", "3"))),
            "method/duplicate",
        )
        if expected == "auto" and rid not in detail:
            raise LookupError("missing method split")
        one, three = detail.get(
            rid,
            (int(steps) if method == "1" else 0, int(steps) if method == "3" else 0),
        )
        require(method == "2" or one + three == int(steps), "tick split")
        found[rid] = {
            "m1_steps": one,
            "m3_steps": three,
            "gamma_per_tick": int(n) / int(steps) if int(steps) else None,
            "depth_equivalent_gamma": 4 * int(n) / int(steps) if int(steps) else None,
            "method": method,
            "steps": int(steps),
            "emitted": int(n),
            "accepted": int(accepted),
            "verified": int(verified),
            "graph_steps": int(graph),
            "peak_batch": int(peak),
        }
    if set(found) != {r["rid"] for r in rows}:
        raise LookupError("missing telemetry")
    for row in rows:
        st = found[row["rid"]]
        require(
            st["steps"] == st["graph_steps"]
            and st["emitted"] == len(row["output_ids"]) - 1,
            "replay/emission",
        )
        row["loopcache"] = st
    return tuple(
        sum(x[k] for x in found.values()) for k in ("steps", "accepted", "verified")
    )


def reference_batch(url, ids, params):
    # One SSE batch preserves the prefill cohort and row order across all
    # reference services. Never used to measure optimized throughput.
    if len(ids) == 1:
        return [BENCH.stream(url, ids[0], params)]
    sent = time.perf_counter()
    rows = [{"sent": sent, "output_ids": [], "events": []} for _ in ids]
    with BENCH.http(
        url, "/generate", {"input_ids": ids, "stream": True, "sampling_params": params}
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            msg = json.loads(data)
            require("error" not in msg, msg.get("error"))
            row = rows[msg["index"]]
            meta = msg["meta_info"]
            require(row.get("rid", meta["id"]) == meta["id"], "changed request")
            n = meta["completion_tokens"]
            tokens = msg.get("output_ids") or []
            row["output_ids"] = (
                tokens if len(tokens) == n else row["output_ids"] + tokens
            )
            require(len(row["output_ids"]) == n, "SSE count")
            row.update(meta=meta, rid=meta["id"])
            if n:
                row["events"].append((time.perf_counter(), n))
    for row in rows:
        require(
            row["events"]
            and row["meta"]["finish_reason"]["type"] in ("length", "stop")
            and row["meta"]["num_retractions"] == 0,
            "finish reason",
        )
    require(len({r["rid"] for r in rows}) == len(rows), "duplicate request")
    return rows


def batch(proc, guard, logs, url, ids, limit, method, stops, *, reference=False):
    if method == "ar" and not reference:
        return old.old.run_batch(
            proc, guard, logs, url, ids, method, False, limit, stops
        )
    params = BENCH.params(False, limit, stops)
    guard.ready()
    if reference:
        rows = reference_batch(url, ids, params)
    else:
        with old.ThreadPoolExecutor(max_workers=len(ids)) as pool:
            rows = list(pool.map(lambda x: BENCH.stream(url, x, params), ids))
    guard.ready()
    if method == "ar":
        result = BENCH.http_metrics(
            rows, len(ids), "ar", BENCH.counts("ar", rows, ""), stops
        )
        BENCH.validate(result, ids, stops, limit)
        result.update(num_retractions=0, sampling_params=params, input_ids=ids)
        return result
    text = logs.read()
    for attempt in range(101):
        try:
            stats = counters(rows, text, method)
            break
        except LookupError:
            if attempt == 100:
                raise
            time.sleep(0.03)
            text += logs.read()
    result = BENCH.http_metrics(rows, len(ids), "loopcache", stats, stops)
    BENCH.validate(result, ids, stops, limit)
    result.update(
        num_retractions=sum(r["meta"]["num_retractions"] for r in rows),
        peak=max(r["loopcache"]["peak_batch"] for r in rows),
        decode_peak_running=max(r["loopcache"]["peak_batch"] for r in rows),
        methods=[r["loopcache"]["method"] for r in rows],
        graph_steps=stats[0],
        sampling_params=params,
        input_ids=ids,
    )
    require(
        not result["num_retractions"] and proc.poll() is None,
        "retractions or server failure",
    )
    return result


def native(args, folder, model, card, inputs):
    profile, method = args.variant.split("-")
    port = BENCH.paired_port(card["index"])
    limit = max(6144, max(max(map(len, c["ids"])) for c in inputs) + args.tokens + 64)
    cmd = BENCH.service_command(
        model, "ar", port, max(len(c["ids"]) for c in inputs), limit
    )
    if method != "ar":
        cmd += ["--speculative-algorithm", "LOOPCACHE", "--loopcache-method", method]
    if profile == "hf":
        cmd[cmd.index("--ouro-decode-profile") + 1] = "hf_reference"
        cmd.remove("--ouro-fused-sandwich")
    if args.full_reduction:
        require(profile == "hf" and args.grid == "audit", "reference audit only")
        cmd[1:3] = [str(HERE / "reference_service.py")]
    url = f"http://127.0.0.1:{port}"
    env = {
        "SGLANG_CACHE_DIR": str(args.output / "cache" / card["uuid"]),
        "SGLANG_RECURRENT_AR_CDB": "0",
        "SPECVQ_REQUIRE_CUDA_GRAPH": "0" if method == "ar" else "1",
    }
    repo = folder / "server"
    with m.devices.supervised(repo, card["index"], port, cmd, extra_env=env) as (
        proc,
        guard,
        pre,
    ):
        require(pre["uuid"] == card["uuid"] and pre["revision"] == args.sha, "device")
        deadline = time.time() + 1200
        path = repo / "service.log"
        while "The server is fired up and ready to roll!" not in path.read_text(
            errors="replace"
        ):
            guard.ready()
            require(
                proc.poll() is None and time.time() < deadline,
                ("server exited", proc.returncode),
            )
            time.sleep(0.5)
        BENCH.listener(proc, port)
        with BENCH.http(url, "/get_server_info", timeout=30) as response:
            info = json.load(response)
        BENCH.verify_info(info, cmd)
        require(
            info["ouro_decode_profile"]
            == ("hf_reference" if profile == "hf" else "optimized"),
            "profile",
        )
        if method != "ar":
            require(
                str(info["loopcache_method"]) == method
                and info["speculative_algorithm"] == "LOOPCACHE",
                "algorithm",
            )
        m.save(repo / "info.json", info)
        with path.open(errors="replace") as logs:
            logs.seek(0, 2)
            for case in inputs:
                ids = case["ids"]
                for rep in range(-1, args.repeats):
                    count = 32 if rep < 0 else args.tokens
                    result = batch(
                        proc,
                        guard,
                        logs,
                        url,
                        ids,
                        count,
                        method,
                        {2} if rep >= 0 and args.natural else set(),
                        reference=profile == "hf" and args.grid == "audit",
                    )
                    result.update(
                        input_hash=case["input_hash"], case=case["case"], rep=rep
                    )
                    out = folder / f"{case['case']}-{rep}.json"
                    m.once(out, result)
                    guard.record(out)
                    if rep >= 0 and args.grid == "stress":
                        require(
                            args.tokens == 2048
                            and not args.natural
                            and len(ids) == 16
                            and result["output_tokens"] == 32768
                            and result["peak"] == 16
                            and result["live_B_seconds"] > 0
                            and all(
                                r["loopcache"]["peak_batch"] == 16
                                for r in result["raw"]
                            ),
                            "incomplete B16 capacity",
                        )
                    print(
                        args.variant,
                        model,
                        case["case"],
                        rep,
                        round(result["whole_decode_tok_s"], 3),
                        result.get("peak"),
                        result.get("methods"),
                        flush=True,
                    )
            guard.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("sha")
    ap.add_argument("index", type=int)
    ap.add_argument("model", choices=["26", "14", "both"])
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--grid", default="all")
    ap.add_argument("--natural", action="store_true")
    ap.add_argument("--full-reduction", action="store_true")
    args = ap.parse_args()
    cmd = m.devices.command
    require(args.index in ACTIVE_CARDS.get(m.HOST, ()), "excluded card")
    require(
        cmd("git", "rev-parse", "HEAD") == args.sha
        and cmd("git", "branch", "--show-current") == "loopspec-test"
        and not cmd("git", "status", "--porcelain")
        and HERE.parents[3] == Path.cwd()
        and os.environ["PYTHONPATH"] == str(Path.cwd() / "python"),
        "checkout",
    )
    os.environ.update(REPO=str(Path.cwd()), ROOT=str(args.output))
    require(m.sha(BASE / "manifest.json") == BASE_HASH, "manifest")
    import sglang

    require(
        Path(sglang.__file__).resolve() == Path.cwd() / "python/sglang/__init__.py",
        "package",
    )
    card = m.devices.inventory(args.index)
    require(m.allowed(card), "reserved UUID")
    args.output.mkdir(parents=True, exist_ok=True)
    print(
        "verified",
        args.sha,
        sglang.__file__,
        card["host"],
        args.index,
        card["uuid"],
        flush=True,
    )
    grid = (
        args.grid
        if args.grid in ("stress", "audit")
        else (
            GRID
            if args.grid == "all"
            else [tuple(map(int, x.split("x"))) for x in args.grid.split(",")]
        )
    )
    with legacy.reservation(BASE, card), m.devices.lease(BASE / "locks" / card["uuid"]):
        require(m.devices.inventory(args.index)["uuid"] == card["uuid"], "race")
        for model in MODELS:
            if args.model != "both" and m.SHORT[model] != "ouro" + args.model:
                continue
            inputs = cases(model, grid)
            for variant in args.variants:
                args.variant = variant
                folder = args.output / m.SHORT[model] / variant
                if (folder / "complete.json").exists():
                    stamp = read(folder / "complete.json")
                    require(
                        stamp["uuid"] == card["uuid"]
                        and stamp["sha"] == args.sha
                        and stamp["config"] == sys.argv[1:],
                        "cannot resume changed conditions",
                    )
                    continue
                folder.mkdir(parents=True, exist_ok=False)
                m.once(folder / "inputs.json", inputs)
                if variant == "kernel":
                    run_kernels(folder, card)
                elif variant == "official":
                    run_official(args, folder, model, card, inputs)
                else:
                    native(args, folder, model, card, inputs)
                m.once(
                    folder / "complete.json",
                    {"uuid": card["uuid"], "sha": args.sha, "config": sys.argv[1:]},
                )
                time.sleep(3)


if __name__ == "__main__":
    main()
