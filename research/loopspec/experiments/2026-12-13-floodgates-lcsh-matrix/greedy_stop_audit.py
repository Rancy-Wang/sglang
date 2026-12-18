"""Replay BBH stop discrepancies on their original GPU, outside the speed table."""

import argparse
import math
import os
import time
from pathlib import Path

import bench
import greedy_paper as g
from campaign import read
from greedy_report import REV, ROOT
from paper_repair_plan import require


def first_step(trace, ar, other, pos):
    """Only report a replay gap at the original shared prefix. Keep stop flags."""
    require(
        0 <= pos < min(len(ar), len(other))
        and ar[:pos] == other[:pos]
        and ar[pos] != other[pos],
        "not the first differing token",
    )
    stream = trace["raw"][0]
    probe = trace["ar_original"][0]
    ids = stream["output_ids"]
    require(
        stream["rid"] == probe["rid"]
        and probe["output_ids"] == ids == trace["output_ids"][0]
        and [s["winner"] for s in probe["steps"]] == ids,
        "replay trace drift",
    )
    if ids[: pos + 1] != ar[: pos + 1]:
        return {"replay_prefix_and_winner": False}
    step = probe["steps"][pos]
    top = dict(zip(step["ids"], step["values"], strict=True))
    require(
        len(top) == 8
        and all(math.isfinite(v) for v in top.values())
        and top.get(ar[pos]) == max(top.values()),
        "incomplete top8",
    )
    result = {"replay_prefix_and_winner": True, "replay_top8": top}
    if other[pos] in top:
        winner = top[ar[pos]]
        ulp = (
            2.0 ** (max(math.frexp(abs(winner))[1] - 1, -126) - 7)
            if winner
            else 2.0**-133
        )
        result["replay_gap_ulp"] = (winner - top[other[pos]]) / ulp
    return result


def replay(row, index):
    sub = ROOT / row["group"] / "full"
    job = read(sub / "job.json")
    require(
        job["env"]["sha"] == REV
        and row["host"] == g.HOST == job["host"]
        and row["uuid"] == job["uuid"]
        and job["limit"] == 128
        and not job["sampling"]
        and row["variant"] == "context"
        and row["input_hash"] == job["input_sha256"] == g.checksum(sub / "cases.json"),
        "source drift",
    )
    name = f"{index}-0-0.json"
    (event,) = [
        e
        for e in read(sub / "audit.json")["first_differences"]
        if not e["same_stop"] and e["file"] == name and e["row"] == 0
    ]
    cases = read(sub / "cases.json")
    prompt = cases[index]["rows"][0]["input_ids"]
    stops = set(cases[index]["stops"])
    size = max(len(c["rows"][0]["input_ids"]) for c in cases)
    limit = job["limit"]
    cap = max(512, ((size + limit + 127) // 64) * 64)
    ar, candidate = read(Path(row["ar_source"]) / name), read(sub / g.V2 / name)
    for data in (ar, candidate):
        bench.validate(data, [prompt], stops, limit)
        require(
            data["uuid"] == row["uuid"]
            and data["host"] == row["host"]
            and data["input_hash"] == row["input_hash"]
            and data["index"] == index,
            "unpaired input",
        )
    x, y = ar["output_ids"][0], candidate["output_ids"][0]
    pos = event["pos"]
    require(
        (len(x) != len(y) or ar["stop_reasons"] != candidate["stop_reasons"])
        and pos < min(len(x), len(y)),
        "not a divergent stop",
    )
    path, sha = g.draft(row["model"], g.V2)
    require(
        sha == candidate["draft_sha256"] == g.checksum(path / "model.safetensors"),
        "draft",
    )
    folder = ROOT / "diagnostics" / row["group"] / str(index) / str(time.time_ns())
    card = row["gpu_index"]
    uuid = row["uuid"]
    result = {
        "diagnostic_only": True,
        "formal": row,
        "event": event,
        "stop_changed": True,
    }
    requests = {"original": (prompt, limit)}
    if pos + 1 < len(y):
        requests["suffix"] = (prompt + y[: pos + 1], limit - pos - 1)
    if y[-1] in stops:
        requests["eos"] = (prompt + y[:-1], 1)
    job = dict(job, stage="stop-diagnostic")
    with g.lease(g.ROOT / "locks" / uuid) as held:
        require(held, "device leased")
        g.exclusive(folder / "requests.json", requests)
        for method in ("ar", "lcsh-dflash2"):
            out = folder / method
            g.prepare(out, job, card)
            os.environ[g.CONTEXT] = "1"
            with (
                g.protect(out, uuid, card) as guard,
                bench.server(
                    out,
                    job,
                    method,
                    cap,
                    size,
                    guard=guard,
                    paired_index=card,
                    paired_draft=None if method == "ar" else path,
                ) as run,
            ):
                run([cases[0]["rows"][0]["input_ids"]], 32, set())
                for key, (ids, count) in requests.items():
                    if method != "ar" and key != "original":
                        continue
                    guard.ready()
                    data = run([ids], count, stops)
                    bench.validate(data, [ids], stops, count)
                    f = out / f"{key}.json"
                    g.exclusive(f, dict(data, diagnostic_only=True))
                    guard.record(f)
                    output = data["output_ids"][0]
                    if key == "original":
                        result[method + "_reproduced"] = output == (
                            x if method == "ar" else y
                        )
                        if method == "ar":
                            result.update(first_step(data, x, y, pos))
                    else:
                        result[key + "_matched"] = output == (
                            y[-1:] if key == "eos" else y[pos + 1 :]
                        )
                guard.finish()
    g.exclusive(folder / "audit.json", result)
    print(folder, {k: v for k, v in result.items() if k != "formal"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=(g.OURO14, g.OURO26))
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    require(ROOT.resolve() == ROOT and not (ROOT / "pause").exists(), "unsafe path")
    (row,) = [
        r
        for r in g.ledger(ROOT)
        if r["model"] == args.model and r["dataset"] == "BBH" and r["batch"] == 1
    ]
    replay(row, args.index)
