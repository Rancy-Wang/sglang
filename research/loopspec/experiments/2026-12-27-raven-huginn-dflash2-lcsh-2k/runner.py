"""One GPU lease per gate or paired unit. Raw SSE events stay on the cluster."""

import json
import math
import mmap
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import protocol as p
from protocol import HOST, legacy, m, old, once, read, require, save

bench = old.bench
GATES = ("gate0", "gate1", "gate2")


def cli(model, method, b, port, ctx):
    require(
        model in p.MODELS and method in p.METHODS and b in (1, 2, 4, 8, 16), "scope"
    )
    # Track A's paired_draft argument is restricted to Ouro. Reuse the complete
    # native R32 AR command (including its per-model trust setting) for all three.
    args = bench.service_command(model, "ar", port, b, ctx)
    if method != "ar":
        args += [
            "--speculative-algorithm",
            old.ALGO[method],
            "--speculative-draft-model-path",
            str(p.draft(model)),
        ]
        if method == "dflash2":
            args += ["--speculative-dflash-block-size", "8"]
        else:
            args += ["--lcs-draft-variant", "dflash2", "--lcsh-verify-width", "8"]
    return args


def environment(root, job, method):
    return {
        "CXX": "/usr/bin/g++-13",
        "HF_HUB_OFFLINE": "1",
        "SGLANG_RECURRENT_AR_CDB": "0",
        "SGLANG_CACHE_DIR": str(root / "cache" / HOST / job["uuid"]),
        "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER": "0",
        "SGLANG_LCS_PRECAPTURE_SAMPLING": str(
            int(method == "lcsh-dflash2" and job["mode"] == "sampling")
        ),
    }


def metrics(url):
    with bench.http(url, "/metrics", timeout=30) as response:
        txt = response.read().decode()
    return {
        kind: sum(
            float(line.split()[-1])
            for line in txt.splitlines()
            if line.startswith("sglang:cuda_graph_passes_total{")
            and f'mode="decode_{kind}"' in line
        )
        for kind in ("cuda_graph", "none")
    }


@contextmanager
def server(root, path, job, method, b, longest, *, audit=False):
    model = job["model"]
    port = bench.paired_port(job["index"])
    ctx = m.context(model, job["dataset"], longest)
    args = cli(model, method, b, port, ctx)
    env = environment(root, job, method)
    if audit:
        env.update(SGLANG_LCSH_COUNTERS="1")
        if method != "ar":
            args[1:3] = ["-u", str(p.HERE / "graph_audit.py")]
        if job["mode"] == "greedy":
            if method == "ar":
                env["SGLANG_LOOPSPEC_AR_AUDIT"] = str(path / "ar.jsonl")
            else:
                marker = path.with_suffix(".active")
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_bytes(b"\0")
                env["R32_GREEDY_AUDIT"] = str(marker)
    weight = None
    if method != "ar":
        meta = p.verify_draft(model)
        require(meta == p.manifest(root)["models"][model]["draft"], "export drift")
        weight = meta["sha256"]
    url = f"http://127.0.0.1:{port}"
    with p.supervised(root, path, job, port, args, env) as (proc, guard, _):
        save(
            path / "options.json",
            {"pid": proc.pid, "env": env, "context": ctx, "draft_sha256": weight},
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
        require(info.get("speculative_algorithm") == old.ALGO[method], "algorithm")
        if weight:
            require(
                info["speculative_draft_model_path"] == str(p.draft(model)), "draft"
            )
        markers = {
            "ar": ["Capture target decode CUDA graph end"],
            "dflash2": [
                "Capture target verify CUDA graph end",
                "Capture draft verify CUDA graph end",
                "DFLASH selector decode folded",
            ],
            "lcsh-dflash2": [
                f"LCS captured mixed-depth graph BS={size} "
                for size in (1, 2, 4, 8, 16)
                if size <= b
            ],
        }[method]
        for marker in markers:
            require(marker in text, marker)
        print("ready", path, flush=True)
        with log.open(errors="replace") as logs:
            logs.seek(0, os.SEEK_END)

            def run(ids, limit, stops):
                require(
                    len(ids) == b and all(len(x) + limit + 16 <= ctx for x in ids),
                    ("batch/context", b, ctx, limit, list(map(len, ids))),
                )
                try:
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
                except RuntimeError as exc:
                    if re.search(r"""num_retractions['"]?: [1-9]""", str(exc)):
                        raise old.CapacityError(str(exc)[:1500]) from exc
                    raise

            run.url = url
            yield run, guard
        require(proc.poll() is None, "server failed before retirement")
    # Let the driver finish its utilization sampling interval after teardown.
    # The following launch still requires a completely clean new preflight.
    time.sleep(2)


def check_graphs(path, method, rows, before, after):
    log = (path / "service.log").read_text(errors="replace")
    counts = {k: after[k] - before[k] for k in after}
    tail_calls = 0
    rids = {r["rid"] for row in rows for r in row["raw"]}
    if method == "lcsh-dflash2":
        stats = [json.loads(x) for x in re.findall(r"LCS_COUNTERS (\{.*?\})", log)]
        data = [r for r in stats if r["rid"] in rids]
        require(
            len(data) == len(rids)
            and all(r["cycles"] == r["captured"] > 0 for r in data),
            ("LCS counters", data),
        )
        tail_calls = sum(
            int(n)
            for rid, n in re.findall(
                r"LCSH rid=(\S+) variant=dflash2 tail_calls=(\d+)", log
            )
            if rid in rids
        )
        require(tail_calls > 0, "no tail replay")
        counts["lcs_cycles"] = sum(r["cycles"] for r in data)
        for cls in ("R32CycleGraph", "HybridTailGraph"):
            require(f"R32_REPLAY {cls}.replay" in log, cls)
    else:
        require(counts["cuda_graph"] > 0, ("no decode graphs", counts))
        if method == "dflash2":
            for fn in ("_profile_draft_forward", "_profile_target_verify"):
                require("R32_REPLAY DFlashWorkerV2." + fn in log, fn)
    require(counts["none"] == 0, ("decode fallback", counts))
    return {"counts": counts, "tail_calls": tail_calls}


def gate0(root, job, path):
    port = bench.paired_port(job["index"])
    cmd = [
        sys.executable,
        "-u",
        str(p.HERE / "gate0.py"),
        str(path),
        job["model"],
        str(port),
    ]
    env = environment(root, job, "lcsh-dflash2")
    env["R32_ROOT"] = str(root)
    with p.supervised(root, path, job, port, cmd, env) as (proc, guard, _):
        rc = proc.wait(timeout=1800)
        guard.ready()
        require(rc == 0, ("gate0", rc, path))
        guard.record(path / "parity.json")
        guard.finish()
    return read(path / "parity.json")


def parse_scores(path, method, i, rid, prompt, tokens):
    ar = method == "ar"
    source = path / "ar.jsonl" if ar else Path(f"{path}.active.{i + 1}.jsonl")
    # Position zero comes from the shared prefill, not speculative verification.
    trace = [] if ar else [None]
    for line in source.read_text().splitlines():
        pos, winners, ids, values = json.loads(line)
        if ar:
            if pos != [rid]:
                continue
        elif len(trace) < len(tokens):
            require(
                pos == len(prompt) + len(trace) - 1,
                ("position", pos, len(trace), len(prompt)),
            )
        for winner, row, scores in zip(winners, ids, values, strict=True):
            if len(trace) >= len(tokens):
                break
            token = tokens[len(trace)]
            require(
                token == winner
                and token in row
                and scores[row.index(token)] == max(scores),
                ("target argmax", method, i, len(trace), token, winner, row, scores),
            )
            trace.append([row, scores])
    require(
        len(trace) == len(tokens), ("missing logits", method, len(trace), len(tokens))
    )
    return trace


def diagnose(url, path, method, rows, guard):
    sizes = []
    for i, row in enumerate(rows):
        guard.ready()
        ids, out = row["input_ids"][0], row["output_ids"][0]
        if method == "ar":
            r = bench.stream(url, ids, row["sampling_params"], audit=True)
        else:
            with (
                path.with_suffix(".active").open("r+b") as f,
                mmap.mmap(f.fileno(), 1) as marker,
            ):
                marker[0] = i + 1
                try:
                    r = bench.stream(url, ids, row["sampling_params"], audit=True)
                finally:
                    marker[0] = 0
        guard.ready()
        file = path / f"replay-{i}.json"
        save(file, r)
        guard.record(file)
        require(
            r["output_ids"] == out
            and r["meta"]["finish_reason"] == row["raw"][0]["meta"]["finish_reason"],
            ("replay", path, i),
        )
        row["scores"] = parse_scores(path, method, i, r["rid"], ids, out)
        sizes.append(sum(v is not None for v in row["scores"]))
    guard.finish()
    return sizes


def probe(root, job, path, method, prompts, limit, *, audit=False):
    # Only a clean service exit may publish a reusable gate point. No pooling
    # across physical cards, modes, commits, assets or different sized probes.
    key = {
        "job": job,
        "method": method,
        "audit": audit,
        "limit": limit,
        "stops": p.STOPS[job["model"]] if audit else [],
        "prompts": m.digest([r["input_ids"] for r in prompts]),
    }
    cache = (
        root
        / "gate-points"
        / m.SHORT[job["model"]]
        / job["uuid"]
        / (m.digest(key) + ".json")
    )
    if cache.is_file():
        point = read(cache)
        require(
            m.digest(point["key"]) == m.digest(key)
            and m.digest(point["data"]) == point["checksum"],
            "bad gate checkpoint",
        )
        print("resumed", method, job["uuid"], point["data"][0]["service"], flush=True)
        return point["data"]
    data = measure_probe(root, job, path, method, prompts, limit, audit=audit)
    require(read(path / "exit.json")["contested"] is None, "contested service")
    once(cache, {"key": key, "data": data, "checksum": m.digest(data)})
    return data


def measure_probe(root, job, path, method, prompts, limit, *, audit=False):
    ids = [r["input_ids"] for r in prompts]
    n = 1 if audit else len(ids)
    stops = set(p.STOPS[job["model"]]) if audit else set()
    result = {"service": str(path), "method": method, "batch": n, "mode": job["mode"]}
    with server(root, path, job, method, n, max(map(len, ids)), audit=audit) as (
        run,
        guard,
    ):
        warm = run(ids[:n], 32, set())
        save(path / "warm.json", warm)
        before = metrics(run.url) if audit else None
        rows = []
        for i in range(0, len(ids), n):
            row = run(ids[i : i + n], limit, stops)
            out = path / f"probe-{i}.json"
            save(out, row)
            guard.record(out)
            rows.append(row)
        guard.finish()
        if audit:
            result.update(check_graphs(path, method, rows, before, metrics(run.url)))
            if job["mode"] == "greedy":
                result["replayed_argmax"] = diagnose(run.url, path, method, rows, guard)
        else:
            row = rows[0]
            require(
                row["output_tokens"] == limit * n
                and row["live_B_seconds"] > 0
                and row["decode_peak_running"] == n,
                ("saturation", path),
            )
        result.update(old.reduce_rows(rows))
        result.update(
            num_retractions=sum(r["num_retractions"] for r in rows),
            decode_peak_running=max(r["decode_peak_running"] for r in rows),
        )
        require(result["num_retractions"] == 0, "retraction")
    print(method, result, flush=True)
    return result, rows


def margins(trace, first, left, right):
    if first >= len(trace) or trace[first] is None:
        return None
    ids, scores = trace[first]
    report = {"top_ids": ids, "scores": scores, "near": False}
    if left in ids and right in ids:
        a, b = scores[ids.index(left)], scores[ids.index(right)]
        unit = (
            math.ldexp(1.0, max(-126, math.frexp(max(abs(a), abs(b)))[1] - 1) - 7)
            if a or b
            else 2**-133
        )
        report.update(
            gap=abs(a - b),
            bf16_unit=unit,
            near=abs(a - b) <= unit and min(a, b) >= scores[1],
        )
    return report


def greedy_diffs(reference, rows):
    diffs = []
    for i, (a, b) in enumerate(zip(reference, rows, strict=True)):
        require(
            a["input_ids"] == b["input_ids"]
            and a["sampling_params"] == b["sampling_params"],
            "pair",
        )
        x, y = a["output_ids"][0], b["output_ids"][0]
        if x != y or a["stop_reasons"] != b["stop_reasons"]:
            first = next(
                (j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))
            )
            scores = []
            if first < min(len(x), len(y)):
                scores = [
                    margins(r["scores"], first, x[first], y[first]) for r in (a, b)
                ]
            diffs.append(
                {
                    "prompt": i,
                    "first": first,
                    "ar": x[first : first + 1],
                    "observed": y[first : first + 1],
                    "lengths": [len(x), len(y)],
                    "stops": [a["stop_reasons"], b["stop_reasons"]],
                    "scores": scores,
                    "both_near": bool(
                        scores and all(side and side["near"] for side in scores)
                    ),
                }
            )
    return diffs


def gate1(root, job, path, src):
    points = []
    for mode in ("greedy", "sampling"):
        job = p.bind(
            root, p.active()[f"{m.SHORT[job['model']]}-{mode}-MATH-500-b1"], job
        )
        for method in p.METHODS:
            folder = path / mode / method
            result, rows = probe(root, job, folder, method, src[:2], 128, audit=True)
            if method == "ar":
                ar, reference = result, rows
            elif mode == "greedy":
                result["diffs"] = greedy_diffs(reference, rows)
            result["speedup"] = result["whole_decode_tok_s"] / ar["whole_decode_tok_s"]
            points.append(result)
            save(path / "audit.json", points)
    for row in points:
        require(
            all(d["both_near"] for d in row.get("diffs", [])),
            ("inspect first divergence", row.get("diffs")),
        )
        if row["method"] != "ar":
            require(
                1 < row["accept_length"] <= 8
                and 0 < row["accept_rate"] <= 1
                and row["speedup"] > 1,
                ("efficiency", row),
            )
    return points


def gate2(root, job, path, src):
    hug = job["model"] == m.HUG
    n = 8 if hug else 16
    longest = sorted(src, key=lambda r: -len(r["input_ids"]))
    points = []
    for method in p.METHODS:
        points.append(
            probe(root, job, path / f"b{n}" / method, method, longest[:n], 2048)[0]
        )
        save(path / "stress.json", points)
    if hug:
        folder = path / "b16" / "ar"
        try:
            result, _ = probe(root, job, folder, "ar", longest[:16], 2048)
        except old.CapacityError as exc:
            points.append(
                {
                    "batch": 16,
                    "method": "ar",
                    "status": "capacity",
                    "reason": str(exc),
                    "service": str(folder),
                    "dflash2": "blocked_ar",
                    "lcsh": "blocked_ar",
                }
            )
        else:
            points.append(result)
            raise ValueError(
                "Huginn B16 actually completed; investigate capacity assumption"
            )
        for method in p.METHODS:
            points.append(
                probe(root, job, path / "tail" / method, method, src[-4:], 2048)[0]
            )
    return points


def pass_file(root, gate, model):
    return root / "gates" / gate / m.SHORT[model] / "pass.json"


def passed(root, gate):
    for model in p.MODELS:
        row = read(pass_file(root, gate, model))
        require(
            row["gate"] == gate
            and row["model"] == model
            and row["runtime_sha"] == p.revision(root)
            and row["manifest_sha256"] == p.sha(root / "manifest.json")
            and row["host"] == "a13"
            and row["index"] in p.CARDS["a13"]
            and row["result"],
            "gate drift",
        )


def gated(root):
    for gate in GATES:
        passed(root, gate)


def run_gate(root, card, gate, model):
    require(HOST == "a13", "gate host")
    for prior in GATES[: GATES.index(gate)]:
        passed(root, prior)
    dest = pass_file(root, gate, model)
    with legacy.exclusive(dest.parent / "gate.lock"):
        if dest.exists():
            return
        path = dest.parent / str(time.time_ns())
        job = p.bind(root, p.active()[f"{m.SHORT[model]}-greedy-MATH-500-b1"], card)
        spec = p.manifest(root)["models"][model]
        src = p.inputs(spec, model, "MATH-500")
        require(p.verify_draft(model) == spec["draft"], "draft changed")
        print("START", gate, model, path, flush=True)
        if gate == "gate0":
            result = gate0(root, job, path)
        else:
            result = (gate1 if gate == "gate1" else gate2)(root, job, path, src)
        once(
            dest,
            {
                "gate": gate,
                "model": model,
                "runtime_sha": job["runtime_sha"],
                "manifest_sha256": job["manifest_sha256"],
                "host": HOST,
                "index": job["index"],
                "uuid": job["uuid"],
                "service": str(path),
                "result": result,
            },
        )
        print("PASS", gate, model, flush=True)


def formal(root, job):
    gated(root)
    key = job["key"]
    require(
        job == p.bind(root, p.active()[key], job) and job["host"] == HOST,
        "binding drift",
    )
    src = p.inputs(
        p.manifest(root)["models"][job["model"]], job["model"], job["dataset"]
    )
    # Reuse Track A's raw-event, MT history, pairing and reduction protocol.
    with patch.object(old, "service", server):
        for segment in job["segments"]:
            seg = root / "jobs" / key / segment
            for method in p.METHODS:
                dest = root / "points" / f"{key}.{segment}.{method}.json"
                if dest.exists():
                    continue
                path = root / "services" / key / segment / method / str(time.time_ns())
                state = {
                    "key": key,
                    "segment": segment,
                    "method": method,
                    "service": str(path),
                    "uuid": job["uuid"],
                    "runtime_sha": job["runtime_sha"],
                    "time": time.time(),
                }
                save(root / "current" / (key + ".json"), state)
                if (
                    method != "ar"
                    and read(root / "points" / f"{key}.{segment}.ar.json")["status"]
                    == "capacity"
                ):
                    once(dest, dict(**state, status="blocked_ar"))
                    continue
                try:
                    result = old.measure(root, seg, job, segment, method, src, path)
                except old.CapacityError as exc:
                    require(
                        job["model"] == m.HUG
                        and job["batch"] == 16
                        and segment == "full",
                        ("unexpected capacity failure", state),
                    )
                    failure = dict(**state, status="capacity", reason=str(exc))
                    once(seg / method / "failure.json", failure)
                    once(dest, failure)
                else:
                    once(dest, dict(status="complete", **result))
    once(root / "settled" / (key + ".json"), job)


def claim_unit(root, card):
    """Claim only after admission. A partial unit stays tied to its first UUID."""
    pending = legacy.names(root / "bindings") - legacy.names(root / "settled")
    for key in sorted(pending):
        job = read(root / "bindings" / (key + ".json"))
        if job["uuid"] == card["uuid"] and legacy.still_pending(root, job):
            return job
    jobs = p.active()
    # Start long B=1 groups early. Interleave modes and models within a size.
    for key in sorted(
        jobs, key=lambda k: -m.COUNTS[jobs[k]["dataset"]] / jobs[k]["batch"]
    ):
        if key in pending:
            continue
        job = p.bind(root, jobs[key], card)
        if m.claim(root / "bindings" / (key + ".json"), job):
            return job
    return None


def main():
    root = p.workspace()
    op, idx, value = sys.argv[1:]
    card = p.inventory(int(idx))
    with legacy.reservation(p.BASE, card), p.device(root, card):
        if op in GATES:
            model = next(k for k in p.MODELS if m.SHORT[k] == value)
            run_gate(root, card, op, model)
        elif op == "unit":
            gated(root)
            if value != card["uuid"]:
                raise BlockingIOError("UUID changed")
            job = claim_unit(root, card)
            if job:
                print("bound", job, flush=True)
                with legacy.exclusive(root / "locks" / (job["key"] + ".lock")):
                    formal(root, job)
        else:
            raise ValueError(op)


if __name__ == "__main__":
    try:
        main()
    except (BlockingIOError, InterruptedError, FileExistsError) as exc:
        print("DEFER", exc, flush=True)
        sys.exit(75)
