"""Produce archive comparisons without pairing across tracks or devices."""

import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = "1fec14da4ad2f4ad8965fe15a74933e463cc98d005ab45bc5c2749731832d6ae"
NAMES = {"ar": "ar", "lcs": "lcs", "dflash2": "pure", "lcsh-dflash2": "hybrid"}
METRICS = {
    "al": "accept_length",
    "ms": "row_cycle_ms",
    "eq_ms": "effective_batch_ms",
    "whole": "whole_decode_tok_s",
    "live": "live_B_tok_s",
    "active": "active_B",
    "align": "aligned_fraction",
}


def save(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    assert cols
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )


def compare():
    history = ROOT / "history.csv"
    assert hashlib.sha256(history.read_bytes()).hexdigest() == HISTORY
    groups = defaultdict(dict)
    with history.open() as f:
        for z in csv.DictReader(f):
            model = z["key"].split("-")[0]
            g = groups[
                model,
                z["dataset"],
                int(z["batch"]),
                z["segment"],
                int(z["actual_batch"]),
                z["mode"],
            ]
            name = NAMES[z["method"]]
            if name == "ar" and z["runtime_sha"].startswith("6db"):
                name = "ar_inc"
            assert name not in g
            g[name] = z
    tables = {}
    for key, g in groups.items():
        model, d, b, seg, b0, mode = key
        assert len(g) == 4 + (model == "dory")
        x = {
            "model": model,
            "dataset": d,
            "batch": b,
            "segment": seg,
            "actual_batch": b0,
            "mode": mode,
        }
        for name in ("ar", "ar_inc", "lcs", "pure", "hybrid"):
            if name not in g:
                continue
            z = g[name]
            ar = g["ar_inc" if z["runtime_sha"].startswith("6db") else "ar"]
            assert all(
                z[k] == ar[k]
                for k in (
                    "host",
                    "index",
                    "uuid",
                    "runtime_sha",
                    "input_hash",
                    "requests",
                    "num_retractions",
                )
            )
            x[name + "_device"] = z["host"] + ":" + z["index"]
            x[name + "_sha"] = z["runtime_sha"][:10]
            for field, k in METRICS.items():
                x[name + "_" + field] = float(z[k])
            x[name + "_over_paired_ar"] = float(z["whole_decode_tok_s"]) / float(
                ar["whole_decode_tok_s"]
            )
            assert math.isclose(
                x[name + "_whole"],
                1000 * b0 * x[name + "_al"] * x[name + "_align"] / x[name + "_eq_ms"],
            )
        for base in ("lcs", "pure"):
            prefix = "hybrid_over_" + base
            ok = True
            for k in ("uuid", "runtime_sha", "input_hash"):
                same = g["hybrid"][k] == g[base][k]
                x[prefix + "_same_" + k] = int(same)
                ok = ok and same
            x[prefix + "_paired_tps_ratio"] = (
                x["hybrid_whole"] / x[base + "_whole"] if ok else None
            )
            for field in ("al", "ms", "eq_ms", "active", "align"):
                x[prefix + "_" + field] = x["hybrid_" + field] / x[base + "_" + field]
        tables[key] = x
    assert len(tables) == 108
    rows = []
    for k, y in sorted(tables.items()):
        if k[-1] == "greedy":
            continue
        g = tables[(*k[:-1], "greedy")]
        delta = {
            **{
                field: y[field]
                for field in ("model", "dataset", "batch", "segment", "actual_batch")
            }
        }
        for field, v in y.items():
            if isinstance(v, float) and "paired" not in field:
                delta["sampling_minus_greedy_" + field] = v - g[field]
        rows.append(delta)
    save(ROOT / "comparison.csv", [x for k, x in sorted(tables.items())])
    save(ROOT / "sampling-deltas.csv", rows)
    print(len(tables), len(rows))


if __name__ == "__main__":
    compare()
