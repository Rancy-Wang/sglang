"""One A13 worker per bound group. Publish only after a clean guard poll."""

import os
import time
from pathlib import Path

from devices import inventory
from paper_matrix import (
    GATE,
    METHODS,
    ROOT,
    M,
    batches,
    binding,
    digest,
    file_hash,
    once,
    read,
    require,
    save,
    tokenizer,
)
from serve import STOPS, bench, server


def filename(i, turn):
    return f"{i:05d}-{turn}.json"


def batch_rows(seg, source, i, turn, b, tok=None):
    import prompts

    if not turn:
        return source[i : i + b]
    first = read(seg / "ar" / "raw" / filename(i, 0))["output_ids"]
    path = seg / "history" / filename(i, 1)
    if not path.exists():
        require(tok is not None and b == 1, "Missing MT-Bench AR history")
        once(path, [prompts.render(tok, M.name, source[i]["turns"], first[0])])
    rows = read(path)
    require(
        [r["history"] for r in rows] == first
        and rows[0]["turns"] == source[i]["turns"],
        "Changed AR history",
    )
    return rows


def check(row, bound, method, segment, rows, i, turn):
    ids = [r["input_ids"] for r in rows]
    require(
        row["binding"] == bound
        and (row["method"], row["segment"], row["position"], row["turn"])
        == (method, segment, i, turn),
        "Mismatched card, source or segment",
    )
    require(
        row["input_hash"] == digest(rows) and row["input_ids"] == ids, "Input changed"
    )
    require(
        row["clock"] == "http-stream"
        and row["sampling_params"]
        == bench.params(bound["mode"] == "sampling", 128, STOPS),
        "Wrong method options",
    )
    require(
        row["prefill_s"] is not None
        and row["prefill_s"] >= 0
        and row["e2e_s"] >= row["decode_s"] >= 0,
        "Timing error",
    )
    bench.validate(row, ids, STOPS, 128)
    require(
        len(row["raw"]) == len(rows)
        and len({r["rid"] for r in row["raw"]}) == len(rows),
        "Request count",
    )
    for raw, inputs, outputs in zip(row["raw"], ids, row["output_ids"], strict=True):
        meta = raw["meta"]
        require(
            raw["output_ids"] == outputs
            and meta["completion_tokens"] == len(outputs)
            and meta["prompt_tokens"] == len(inputs)
            and meta["finish_reason"]["type"] in ("length", "stop")
            and not meta.get("num_retractions", 0),
            "HTTP trace",
        )


def compare(ar, row):
    require(
        all(
            ar[k] == row[k]
            for k in (
                "binding",
                "input_ids",
                "input_hash",
                "position",
                "turn",
                "sampling_params",
                "segment",
            )
        )
        and ar["method"] == "ar",
        "Unpaired measurement",
    )
    if row["binding"]["mode"] == "sampling":
        return []
    errors = []
    for lane, (a, b) in enumerate(
        zip(ar["output_ids"], row["output_ids"], strict=True)
    ):
        stop_diff = ar["stop_reasons"][lane] != row["stop_reasons"][lane] or len(
            a
        ) != len(b)
        if a != b or stop_diff:
            first = next(
                (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
            )
            errors.append(
                {
                    "index": row["position"] + lane,
                    "turn": row["turn"],
                    "first": first,
                    "ar": a[first : first + 1],
                    "observed": b[first : first + 1],
                    "ar_length": len(a),
                    "length": len(b),
                    "stop_diff": stop_diff,
                }
            )
    return errors


def reduce_method(seg, bound, segment, method, source):
    from report import MED, SUM, reduce_rows

    folder = seg / method
    raw = folder / "raw"
    compact, hashes, errors = [], [], []
    seen = set()
    runs = {}
    arhash = []
    expected = list(batches(bound, segment))
    require(
        len(list(raw.glob("*.json"))) == len(expected), ("Incomplete segment", folder)
    )
    for i, turn, b in expected:
        p = raw / filename(i, turn)
        row = read(p)
        rows = batch_rows(seg, source, i, turn, b)
        check(row, bound, method, segment, rows, i, turn)
        for trace in row["raw"]:
            require(trace["rid"] not in seen, "Repeated request")
            seen.add(trace["rid"])
        path = row["service"]
        if path not in runs:
            pre = read(Path(path) / "preflight.json")
            require(
                (pre["host"], pre["index"], pre["uuid"], pre["revision"])
                == (bound["host"], bound["index"], bound["uuid"], bound["runtime_sha"]),
                path,
            )
            runs[path] = file_hash(Path(path) / "command.json")
        if method != "ar":
            baseline = seg / "ar" / "raw" / p.name
            errors.extend(compare(read(baseline), row))
            arhash.append(file_hash(baseline))
        hashes.append(row["input_hash"])
        compact.append({k: row[k] for k in (*SUM, *MED)})
    totals = reduce_rows(compact)
    require(
        all(
            totals[k] is not None and totals[k] > 0
            for k in (
                "decode_s",
                "prefill_s",
                "whole_decode_tok_s",
                "live_B_tok_s",
                "accept_length",
                "e2e_s",
            )
        ),
        folder,
    )
    if method == "ar":
        ar = totals["whole_decode_tok_s"]
    else:
        base = read(seg / "ar" / "result.json")
        require(
            digest(hashes) == base["input_hash"] and digest(arhash) == base["raw_hash"],
            "AR archive drift",
        )
        ar = base["whole_decode_tok_s"]
    lo, hi, b = bound["segments"][segment]
    result = {
        **{k: v for k, v in bound.items() if k != "segments"},
        "model": M.name,
        "loops": 4,
        "kv_mode": "per_loop",
        "gate_sha": GATE,
        "method": method,
        "segment": segment,
        "actual_batch": b,
        "samples": hi - lo,
        "requests": len(seen),
        "batches": len(expected),
        "clock": "http-stream",
        "input_hash": digest(hashes),
        "raw_hash": digest([file_hash(raw / filename(i, t)) for i, t, _ in expected]),
        "ar_whole_decode_tok_s": ar,
        "same_gpu_speedup": totals["whole_decode_tok_s"] / ar,
        "first_diffs": len(errors) if bound["mode"] == "greedy" else None,
        "stop_diffs": sum(e["stop_diff"] for e in errors)
        if bound["mode"] == "greedy"
        else None,
        **totals,
    }
    once(folder / "audit.json", {"service_commands": runs, "errors": errors})
    once(folder / "result.json", result)
    print(
        "settled",
        bound["key"],
        segment,
        method,
        round(totals["whole_decode_tok_s"], 3),
        len(errors),
        flush=True,
    )
    return result


def promote(pending, guard, raw):
    """Do not let interrupted guards publish their last unchecked batches."""
    guard.ready()
    while pending and pending[0][0] <= guard.safe:
        _, p = pending.pop(0)
        os.link(p, raw / p.name)
        p.unlink()


def measure(seg, bound, segment, method, source):
    folder = seg / method
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = list(batches(bound, segment))
    missing = [entry for entry in plan if not (raw / filename(*entry[:2])).exists()]
    if missing:
        attempt = str(time.time_ns())
        logs = (
            ROOT
            / bound["runtime_sha"]
            / "services"
            / bound["key"]
            / segment
            / method
            / attempt
        )
        stage = folder / "unverified" / attempt
        idx = bound["index"]
        expected = (bound["host"], bound["uuid"], bound["runtime_sha"])
        tok = tokenizer() if method == "ar" and bound["dataset"] == "MT-Bench" else None
        sampling = bound["mode"] == "sampling"
        b = plan[0][2]
        pending = []
        with server(logs, idx, method, sampling, max_batch=b, expected=expected) as (
            run,
            guard,
            _,
        ):
            warm = [x["input_ids"] for x in source[plan[0][0] : plan[0][0] + b]]
            save(logs / "warm.json", run(warm, 32, set()))
            for j, (i, turn, b) in enumerate(missing):
                promote(pending, guard, raw)
                if turn and method == "ar":
                    guard.finish()
                    promote(pending, guard, raw)
                rows = batch_rows(seg, source, i, turn, b, tok)
                ids = [x["input_ids"] for x in rows]
                require(
                    len(ids) == b and max(map(len, ids)) + 144 <= 4096,
                    "Invalid or truncated batch",
                )
                data = run(ids)
                data.update(
                    binding=bound,
                    method=method,
                    segment=segment,
                    position=i,
                    turn=turn,
                    input_hash=digest(rows),
                    input_ids=ids,
                    service=str(logs),
                )
                check(data, bound, method, segment, rows, i, turn)
                p = stage / filename(i, turn)
                save(p, data)
                guard.record(p)
                pending.append((len(guard.outputs), p))
                if j % 5 == 0 or j + 1 == len(missing):
                    save(
                        folder / "progress.json",
                        {
                            "committed": len(plan)
                            - len(missing)
                            + j
                            + 1
                            - len(pending),
                            "total": len(plan),
                            "ts": time.time(),
                            "service": str(logs),
                        },
                    )
            guard.finish()
            promote(pending, guard, raw)
            require(not pending, "Unverified batch on retirement")
        time.sleep(3)
    reduce_method(seg, bound, segment, method, source)


def worker(dest, key, verify=False):
    from paper_matrix import matrix

    manifest = read(dest / "manifest.json")
    root = dest / "groups" / key
    bound = read(root / "binding.json")
    require(bound == binding(dest, matrix()[key], bound, manifest), "binding")
    data = dest / "inputs" / (bound["dataset"] + ".json")
    require(file_hash(data) == bound["source_sha256"], "source")
    source = read(data)
    for segment in bound["segments"]:
        seg = root / segment
        for method in METHODS:
            if verify:
                reduce_method(seg, bound, segment, method, source)
            elif not (seg / method / "result.json").exists():
                require(
                    inventory(bound["index"])["uuid"] == bound["uuid"], "GPU changed"
                )
                measure(seg, bound, segment, method, source)
    once(root / "done.json", bound)
