"""Untimed native profiler diagnostics. No benchmark speedups are calculated."""

from collections import Counter
import gzip
import json


def kernel_group(name):
    n = name.lower()
    if any(
        t in n
        for t in (
            "_bsplit_kernel",
            "_combine_kernel",
            "_fwd_kernel_stage",
            "_bf16_paged_mq",
            "_merge_splits_and_tail",
            "decode_attention",
        )
    ):
        return "attention"
    if any(
        t in n
        for t in ("gemm", "gemv", "cutlass", "cublas", "matmul", "s16816", "s1688")
    ):
        return "gemm"
    if any(t in n for t in ("rmsnorm", "rms_norm", "layer_norm", "layernorm")):
        return "norm"
    if any(t in n for t in ("rope", "rotary")):
        return "rope"
    if any(t in n for t in ("silu", "swiglu")):
        return "activation"
    if any(
        t in n
        for t in (
            "commit_verified",
            "publish",
            "store_bank",
            "store_hybrid",
            "cache_kv",
        )
    ):
        return "kv"
    return "other"


def breakdown(events, method):
    kernels = sorted(
        (e for e in events if e.get("cat") == "kernel" and e.get("dur", 0) > 0),
        key=lambda e: e["ts"],
    )
    marker = {
        "ar": "_fwd_kernel_stage1",
        "fg-fixed": "_bsplit_kernel",
        "lcs": "_store_bank_tail",
        "lcsh-dflash2": "_store_bank_tail",
    }[method]
    anchors = [i for i, e in enumerate(kernels) if marker in e["name"]]
    if len(anchors) < 2:
        raise ValueError(
            (
                "Missing decode marker",
                marker,
                len(kernels),
                Counter(e["name"][:90] for e in kernels).most_common(5),
            )
        )
    selected = kernels[anchors[0] : anchors[-1] + 1]
    names, groups, counts = Counter(), Counter(), Counter()
    for e in selected:
        name = e["name"]
        names[name] += e["dur"]
        groups[kernel_group(name)] += e["dur"]
        counts[name] += 1
    return dict(
        marker=marker,
        markers=len(anchors),
        events=len(selected),
        span_ms=(selected[-1]["ts"] + selected[-1]["dur"] - selected[0]["ts"]) * 1e-3,
        sum_ms=sum(groups.values()) * 1e-3,
        group_ms={k: v * 1e-3 for k, v in groups.most_common()},
        top=[
            dict(name=k, calls=counts[k], ms=v * 1e-3) for k, v in names.most_common(24)
        ],
    )


def read_trace(directory, method):
    paths = [
        p
        for p in directory.rglob("*")
        if p.name.endswith((".trace.json.gz", ".trace.json"))
    ]
    if len(paths) != 1:
        raise ValueError(("Expected one TP1 profiler trace", paths))
    path = paths[0]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
        result = breakdown(json.load(stream)["traceEvents"], method)
    return dict(trace=str(path), **result)
