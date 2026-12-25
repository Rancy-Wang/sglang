"""Replay a common prefix on its original AR card, outside the timed archive."""

import math
import os
import sys
from pathlib import Path

from certify3 import TREE
from finish3 import MANIFEST, REV, ROOT
from gate import serve
from protocol3 import (
    BASE,
    BENCH,
    LOG,
    MODELS,
    TRACK,
    card,
    command,
    inputs,
    legacy,
    m,
    read,
    require,
    workspace,
)


def scores(event, reference, replay):
    first = event["first"]
    if not event["ar"] or not event["observed"]:
        return {"status": "length_only"}
    if (
        len(replay["output_ids"]) <= first
        or replay["output_ids"][:first] != reference[:first]
    ):
        return {"status": "prefix_not_reproduced"}
    step = replay["steps"][first]
    winner = step["winner"]
    x, y = event["ar"][0], event["observed"][0]
    if winner != x:
        return {"status": "ar_not_reproduced", "replay_winner": winner}
    top = dict(zip(step["ids"], step["values"], strict=True))
    require(x in top and all(math.isfinite(v) for v in top.values()), "AR top scores")
    base = {"replay_winner": winner, "ar_score": top[x]}
    if y not in top:
        return {**base, "status": "outside_top8"}
    gap = top[x] - top[y]
    require(gap >= 0, "replay winner has smaller score")
    unit = 2 ** (max(-126, math.frexp(abs(top[x]))[1] - 1) - 7)
    return {
        **base,
        "status": "tie" if not gap else "scored",
        "other_score": top[y],
        "gap": gap,
        "gap_bf16_ulp": gap / unit,
    }


def sources(job, src):
    key = job["key"]
    root = Path(ROOT)
    seg = root / "jobs" / key / "full"
    sealed = read(root / "settled" / f"{key}.json")
    require(sealed["binding"] == job, "changed binding")
    plan = list(m.batches(job, "full"))
    for method in ("ar", "loopcache"):
        label = f"{key}.full.{method}"
        point = root / "points" / (label + ".json")
        require(m.sha(point) == sealed["points"][label], "sealed point")
        hashes = [m.sha(seg / method / "raw" / TRACK.name(i, t)) for i, t, _ in plan]
        require(m.digest(hashes) == read(point)["raw_hash"], "archived rows")
    events = read(seg / "loopcache" / "audit.json")["errors"]
    seen = set()
    for event in events:
        i, t = event["index"], event["turn"]
        fn = TRACK.name(i, t)
        require(fn not in seen and (i, t, 1) in plan, "duplicate or unknown row")
        seen.add(fn)
        rows = TRACK.batch_rows(seg, src, job, i, t, 1)
        ar = read(seg / "ar" / "raw" / fn)
        lc = read(seg / "loopcache" / "raw" / fn)
        TRACK.check(ar, job, "ar", "full", rows, i, t)
        TRACK.check(lc, job, "loopcache", "full", rows, i, t)
        require(TRACK.compare(ar, lc) == [event], "different first divergence")
        yield fn, event, ar
    require(len(seen) == read(point)["first_diffs"], "missing first differences")


def inspect(tag, index, name, b, ds):
    sha = workspace()
    require(command("git", "rev-parse", "HEAD:python/sglang") == TREE, "runtime")
    require(
        m.HOST == "a13"
        and b == 1
        and (ds == "HumanEval" or (ds == "MT-Bench" and name == "dory")),
        "scope",
    )
    root = Path(ROOT)
    require(m.sha(root / "manifest.json") == MANIFEST, "manifest")
    key = f"{name}-greedy-{ds}-b1"
    job = read(root / "bindings" / (key + ".json"))
    model = MODELS[name]
    gpu = card(index)
    require(
        job["key"] == key
        and job["model"] == model
        and job["runtime_sha"] == REV
        and job["manifest_sha256"] == MANIFEST
        and all(job[k] == gpu[k] for k in gpu),
        "original device",
    )
    src = inputs(model, ds)
    events = list(sources(job, src))
    target = LOG / tag / key
    path = target / "ar"
    trace = path / "top8.jsonl"
    os.environ["SGLANG_LOOPSPEC_AR_AUDIT"] = str(trace)
    longest = max(len(r["input_ids"]) for r in src)
    print("verified", key, len(events), gpu, flush=True)
    with (
        legacy.reservation(BASE, gpu),
        serve(path, model, gpu, b, "ar", sha, ds, longest) as (run, guard),
    ):
        port = read(path / "preflight.json")["port"]
        url = f"http://127.0.0.1:{port}"
        run([src[0]["input_ids"]], 32, set())
        for fn, event, ar in events:
            guard.ready()
            ids = ar["input_ids"][0]
            first = event["first"]
            pos = trace.stat().st_size if trace.exists() else 0
            rec = {}
            if event["ar"] and event["observed"]:
                opts = {**ar["sampling_params"], "max_new_tokens": first + 1}
                row = BENCH.stream(url, ids, opts, audit=True)
                require(row["meta"]["num_retractions"] == 0, "retraction")
                with trace.open() as f:
                    f.seek(pos)
                    rec = BENCH.replay([row], f)[0]
            out = {
                "key": key,
                "runtime_sha": REV,
                "audit_sha": sha,
                "host": gpu["host"],
                "gpu": index,
                "uuid": gpu["uuid"],
                "input_hash": ar["input_hash"],
                "sample": event["index"],
                "turn": event["turn"],
                "first": first,
                "prefix_length": len(ids) + first,
                "ar": next(iter(event["ar"]), None),
                "observed": next(iter(event["observed"]), None),
                "stop_diff": event["stop_diff"],
                **scores(event, ar["output_ids"][0], rec),
            }
            guard.ready()
            dest = target / "scores" / fn
            m.once(dest, out)
            guard.record(dest)
    m.once(target / "done.json", {"rows": len(events), "gpu": gpu, "sha": sha})
    print("done", key, len(events), flush=True)


if __name__ == "__main__":
    inspect(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5])
