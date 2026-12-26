"""Reconstruct row-latency and exposure from the signed 2048-token measurements."""

import collections
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

BASE = Path("/homes/ruoxi07/local/lcs/data_for_paper/max2048")
SOURCES = {
    "d10137c0ea0ea5743f51e4e85d2ecda45e2b0571": "aba293f370b811425ad9768f7e7c7770d94dfba4ab09c1a76516676cd07c71bb",
    "dory-dflash2-lcsh-6dbf9f2b457d942716edd130acd6fb00b0c493fc": "939c6ee6fab9dde033e216e328e40c0eb40597aa4f6d9c7e872dded1d3a18bf1",
}


def digest(o):
    return hashlib.sha256(
        json.dumps(
            o,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def audit(root, x):
    folder = root / "jobs" / x["key"] / x["segment"] / x["method"]
    files = sorted((folder / "raw").glob("*.json"))
    rid = set()
    times = 0.0
    counts = collections.Counter()
    raw = []
    inputs = []
    runs = {}
    assert x["dataset"] != "BBH" and x["status"] == "complete"
    assert int(x["max_new_tokens"]) == 2048 and int(x["num_retractions"]) == 0
    for f in files:
        data = f.read_bytes()
        raw.append(hashlib.sha256(data).hexdigest())
        row = json.loads(data)
        a = row["binding"]
        assert all(
            str(a[k]) == x[k] for k in ("uuid", "key", "index", "host", "runtime_sha")
        )
        assert not row["num_retractions"]
        inputs.append([row["input_hash"], row["sampling_params"]])
        for key in (
            "active_row_cycles",
            "whole_decode_tokens",
            "output_tokens",
            "decode_tokens",
        ):
            counts[key] += row[key]
        path = Path(row["service"])
        if path not in runs:
            pre = load(path / "preflight.json")
            assert pre["uuid"] == a["uuid"] and pre["revision"] == a["runtime_sha"]
            command = load(path / "command.json")
            assert command[command.index("--cuda-graph-backend-decode") + 1] == "full"
            env = load(path / "options.json")["env"]
            lines = (path / "service.log").read_text(errors="replace")
            counts["pre_env"] += int(env.get("SGLANG_LCS_PRECAPTURE_SAMPLING") == "1")
            counts["precaptured"] += int("LCS Sampling pre-captured sizes=" in lines)
            counts["profile_env"] += int(env.get("SGLANG_LCS_CYCLE_PROFILE") == "1")
            sizes = set(
                map(int, re.findall(r"LCS captured mixed-depth graph BS=(\d+)", lines))
            )
            counts["has_size"] += int(int(x["actual_batch"]) in sizes)
            for state in ("True", "False"):
                counts["decode_" + state] += len(
                    re.findall(r"Decode batch[^\n]*cuda graph: " + state, lines)
                )
            runs[path] = {
                q: (int(t), int(c))
                for q, t, c in re.findall(
                    r"LCSH rid=(\S+) variant=\S+ tail_calls=(\d+) completed_cycles=(\d+)",
                    lines,
                )
            }
        for r in row["raw"]:
            assert r["rid"] not in rid and not r["meta"]["num_retractions"]
            rid.add(r["rid"])
            events = r["events"]
            times += events[-1][0] - events[0][0]
            if x["method"] == "lcsh-dflash2":
                if len(r["output_ids"]) > 1:
                    calls, n = runs[path][r["rid"]]
                    counts["tail_calls"] += calls
                    counts["logged_cycles"] += n
                else:
                    counts["prefill_only"] += 1
    assert len(rid) == int(x["requests"])
    assert digest(raw) == x["raw_hash"] and digest(inputs) == x["input_hash"]
    for k in (
        "active_row_cycles",
        "whole_decode_tokens",
        "output_tokens",
        "decode_tokens",
    ):
        assert counts[k] == int(x[k])
    n = counts["active_row_cycles"]
    if x["method"] == "lcsh-dflash2":
        assert n == counts["logged_cycles"]
    s = float(x["decode_s"])
    b = int(x["actual_batch"])
    assert math.isclose(counts["decode_tokens"] / n, float(x["accept_length"]))
    assert math.isclose(
        counts["whole_decode_tokens"] / s, float(x["whole_decode_tok_s"])
    )
    keep = [
        "key",
        "model",
        "dataset",
        "mode",
        "batch",
        "segment",
        "actual_batch",
        "method",
        "host",
        "index",
        "uuid",
        "runtime_sha",
        "draft_sha256",
        "input_hash",
        "raw_hash",
        "requests",
        "num_retractions",
        "whole_decode_tok_s",
        "live_B_tok_s",
        "accept_length",
        "active_row_cycles",
        "accepted_draft_tokens",
        "verified_draft_tokens",
        "prefill_s",
        "decode_s",
        "e2e_s",
        "decode_tokens",
        "whole_decode_tokens",
    ]
    out = {k: x[k] for k in keep}
    out.update(
        {
            k: counts[k]
            for k in (
                "pre_env",
                "precaptured",
                "profile_env",
                "has_size",
                "decode_True",
                "decode_False",
                "tail_calls",
                "logged_cycles",
                "prefill_only",
            )
        }
    )
    out.update(
        services=len(runs),
        raw_batches=len(raw),
        summed_active_s=times,
        row_cycle_ms=1000 * times / n,
        effective_batch_ms=1000 * s * b / n,
        active_B=times / s,
        aligned_fraction=counts["whole_decode_tokens"] / counts["decode_tokens"],
    )
    return out


def main(path):
    out = []
    for k, expected in SOURCES.items():
        root = BASE / k
        src = root / "main-summary.csv"
        assert hashlib.sha256(src.read_bytes()).hexdigest() == expected
        for x in csv.DictReader(src.open()):
            if (
                x["key"].split("-")[0] not in ("dory", "ouro14", "ouro26")
                or x["method"] == "loopspec"
            ):
                continue
            try:
                out.append(audit(root, x))
            except Exception:
                print("failed", x["key"], x["segment"], x["method"])
                raise
            if len(out) % 10 == 0:
                print("verified", len(out), flush=True)
    assert len(out) == 468
    with path.open("x") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(len(out), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
