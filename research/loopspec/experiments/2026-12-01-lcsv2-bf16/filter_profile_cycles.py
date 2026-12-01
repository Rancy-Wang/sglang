"""Extract graph-on LCS decode cycles from a mixed torch profiler trace.

GPU launches are selected by CUPTI correlation, not by overlapping timestamps.
CPU and GPU annotations with the same name are not counted twice. The original
trace remains intact; the filtered artifact is for single-trace triage only.
"""

import argparse
import bisect
import gzip
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def filter_cycles(source, destination, summary_path, decoupled_layers):
    trace = load(source)
    events = trace["traceEvents"]
    cycles = sorted(
        (
            e
            for e in events
            if e.get("cat") == "user_annotation"
            and e.get("name") == "recurrent::lcs_v2.cycle"
        ),
        key=lambda e: e["ts"],
    )
    assert cycles, "No CPU LCS cycle scopes"
    starts = [e["ts"] for e in cycles]

    def inside(e):
        i = bisect.bisect_right(starts, e.get("ts", -1)) - 1
        return i >= 0 and e["ts"] <= starts[i] + cycles[i]["dur"]

    launches = [
        e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and inside(e)
    ]
    correlations = {e.get("args", {}).get("correlation") for e in launches} - {None}
    gpu = [
        e
        for e in events
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        and e.get("args", {}).get("correlation") in correlations
    ]
    kernels = [e for e in gpu if e["cat"] == "kernel"]
    counts = Counter(e["name"] for e in kernels)
    # Four 48-layer ticks plus one extra shallow split per protected layer.
    mq = sum(v for k, v in counts.items() if "_bf16_paged_mq_stage1" in k)
    assert mq == (192 + 3 * decoupled_layers) * len(cycles), (
        mq,
        len(cycles),
        "Incomplete graph correlation",
    )
    groups = defaultdict(lambda: dict(count=0, gpu_ms=0.0))
    for event in kernels:
        name = event["name"].lower()
        if "matmul" in name or "gemm" in name:
            group = "GEMM"
        elif "_bf16_paged_mq_stage1" in name:
            group = "Paged MQ"
        elif "_merge_splits_and_tail_kernel" in name:
            group = "Tail merge"
        elif "allreduce" in name or "all_reduce" in name:
            group = "AllReduce"
        elif "rmsnorm" in name or "rms_norm" in name:
            group = "RMSNorm"
        else:
            group = "Other"
        groups[group]["count"] += 1
        groups[group]["gpu_ms"] += event.get("dur", 0) / 1000
    total = sum(g["gpu_ms"] for g in groups.values())
    for group in groups.values():
        group["share_percent"] = 100 * group["gpu_ms"] / total
    stages = defaultdict(list)
    for e in events:
        if (
            e.get("cat") == "user_annotation"
            and e.get("name", "").startswith("recurrent::lcs_v2.")
            and inside(e)
        ):
            stages[e["name"]].append(e["dur"] / 1000)
    summary = dict(
        source=str(source),
        cycles=len(cycles),
        kernel_count=len(kernels),
        cumulative_kernel_ms=total,
        groups=dict(groups),
        cpu_stages={
            k: dict(
                count=len(v),
                median_ms=statistics.median(v),
                mean_ms=statistics.mean(v),
                max_ms=max(v),
            )
            for k, v in stages.items()
        },
        note="Profiler-instrumented CPU timings; not the independent Host gate. Cumulative GPU time is not wall latency.",
    )
    selected = [
        e
        for e in events
        if e.get("ph") == "M"
        or (
            e.get("cat")
            not in ("kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation")
            and inside(e)
        )
    ]
    trace["traceEvents"] = selected + gpu
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination, "wt", compresslevel=1) as f:
        json.dump(trace, f)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--decoupled-layers", type=int, default=4)
    args = parser.parse_args()
    filter_cycles(args.input, args.output, args.summary, args.decoupled_layers)
