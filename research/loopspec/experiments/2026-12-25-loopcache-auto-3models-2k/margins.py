"""Inspect first differences on the gate's original device, outside timing."""

import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from gate import serve
from protocol3 import (
    BASE,
    BENCH,
    LOG,
    MODELS,
    card,
    cases,
    legacy,
    m,
    read,
    require,
    workspace,
)


def audit(tag, index, name, b, source):
    sha = workspace()
    gpu = card(index)
    root = LOG / source / f"{name}-{b}"
    target = LOG / tag / f"{name}-{b}"
    binding = read(root / "card.json")
    require(
        all(gpu[k] == binding[k] for k in gpu)
        and read(root / "done.json")["grid"] == "audit",
        "audit source",
    )
    model = MODELS[name]
    ids_by_key = cases(model, b, "audit")
    longest = max(len(z) for bank in ids_by_key.values() for z in bank)
    path = target / "ar"
    trace = path / "top8.jsonl"
    os.environ["SGLANG_LOOPSPEC_AR_AUDIT"] = str(trace)
    result = []
    with (
        legacy.reservation(BASE, gpu),
        serve(path, model, gpu, b, "ar", sha, "MATH-500", longest) as (run, guard),
    ):
        port = read(path / "preflight.json")["port"]
        url = f"http://127.0.0.1:{port}"
        for key, ids in ids_by_key.items():
            events = [
                (label, e)
                for label in ("1", "2", "auto")
                for e in read(root / label / (key + "-diffs.json"))
            ]
            if not events:
                continue
            ar = read(root / "ar" / (key + ".json"))
            require(ar["input_ids"] == ids, "gate inputs")
            run(ids, 32, set())
            pos = trace.stat().st_size if trace.exists() else 0
            with ThreadPoolExecutor(max_workers=len(ids)) as pool:
                rows = list(
                    pool.map(
                        lambda x, ar=ar: BENCH.stream(
                            url, x, ar["sampling_params"], audit=True
                        ),
                        ids,
                    )
                )
            require(not any(x["meta"]["num_retractions"] for x in rows), "retraction")
            with trace.open() as f:
                f.seek(pos)
                record = BENCH.replay(rows, f)
            for label, event in events:
                lane, first = event["index"], event["first"]
                rec = record[lane]
                require(
                    rec["output_ids"][:first] == ar["output_ids"][lane][:first],
                    "different common prefix",
                )
                anchor = rec["steps"][first]
                top = dict(zip(anchor["ids"], anchor["values"], strict=True))
                x, y = event["ar"][0], event["observed"][0]
                require(
                    x in top
                    and y in top
                    and all(math.isfinite(v) for v in top.values()),
                    "top8",
                )
                unit = 2 ** (max(-126, math.frexp(abs(max(top.values())))[1] - 1) - 7)
                result.append(
                    {
                        "key": key,
                        "method": label,
                        "lane": lane,
                        "first": first,
                        "ar": x,
                        "observed": y,
                        "replay_winner": anchor["winner"],
                        "ar_score": top[x],
                        "other_score": top[y],
                        "gap_bf16_ulp": abs(top[x] - top[y]) / unit,
                    }
                )
            guard.ready()
    m.once(
        target / "done.json", {"source": source, "gpu": gpu, "sha": sha, "rows": result}
    )
    print(result, flush=True)


if __name__ == "__main__":
    audit(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5])
