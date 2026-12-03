"""CPU-only CUPTI/stream-event accounting. Preserve unknown kernel attribution.

Kernel cumulative - interval overlap + unoccupied interval = measured interval.
CUDA events are stream intervals, never an exclusive-kernel-time substitute.
"""
import argparse
import bisect
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics


def read_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)["traceEvents"]


def interval_union(intervals):
    total, end = 0., -float("inf")
    for a, b in sorted(intervals):
        total += max(0., b - max(a, end))
        end = max(end, b)
    return total


def category(name):
    n = name.lower()
    if any(x in n for x in ("gemm", "gemv", "matmul")):
        return "GEMM incl lm_head"
    if "splitkreduce" in n:
        return "GEMM split-K reduce"
    if "merge" in n:
        return "Attention merge"
    if any(x in n for x in ("stage1", "_stage_1", "_private_mq_split", "flash_fwd", "attn_fwd")):
        return "Attention prefix/tail scan"
    if "norm" in n or "rms" in n:
        return "Norm"
    if "rope" in n or "rotary" in n:
        return "RoPE (possibly fused store)"
    if "store" in n and any(x in n for x in ("kv", "bank", "cache")):
        return "KV store"
    if any(x in n for x in ("silu", "act_and_mul", "gelu")):
        return "Activation"
    return "Other / unresolved"


def kernels_for_scopes(events, scopes):
    starts = [s["ts"] for s in scopes]
    correlation = {}
    for event in events:
        if event.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        i = bisect.bisect_right(starts, event["ts"]) - 1
        if i >= 0 and event["ts"] <= starts[i] + scopes[i]["dur"]:
            correlation[event.get("args", {}).get("correlation")] = i
    selected = [[] for _ in scopes]
    for event in events:
        if event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        i = correlation.get(event.get("args", {}).get("correlation"))
        if i is not None:
            selected[i].append(event)
    return selected


def gpu_accounting(selected, denominator, interval_ms):
    groups, names, launches = Counter(), Counter(), Counter()
    resources = {}
    for events in selected:
        for e in events:
            group = category(e["name"]) if e["cat"] == "kernel" else e["cat"]
            groups[group] += e["dur"] / 1000 / denominator
            names[e["name"]] += e["dur"] / 1000 / denominator
            launches[group] += 1 / denominator
            if group.startswith("Attention"):
                resources[e["name"]] = {k: v for k, v in e.get("args", {}).items() if k in (
                    "registers per thread", "shared memory", "grid", "block", "occupancy", "est. achieved occupancy %")}
    cumulative = sum(groups.values())
    union = sum(interval_union((e["ts"], e["ts"]+e["dur"]) for e in es) for es in selected) / 1000 / denominator
    return dict(groups_ms=dict(groups), kernel_launches=dict(launches), gpu_cumulative_ms=cumulative,
                gpu_union_ms=union, overlap_ms=cumulative-union, unoccupied_ms=interval_ms-union,
                closure_error_ms=cumulative-(cumulative-union)+(interval_ms-union)-interval_ms,
                kernels_ms=dict(names.most_common()), attention_compiler_estimates=resources)


def standalone(path):
    replays = json.loads((path / "replays.json").read_text())
    result = json.loads((path / "result.json").read_text())
    is_ar = path.name.endswith("-ar")
    n = len(replays) if is_ar else max(r.get("cycle") or 0 for r in replays)
    measured = result["measurements"][0]
    base = dict(cell=str(path), framework="standalone", cycles=n,
                replay_event_sum_ms=sum(r["gpu_stream_ms"] for r in replays)/n,
                hook_result=measured, stop_policy="original aggregate committed threshold")
    trace = path / "trace.json"
    if not trace.exists():
        base["kind"] = "event_only; kernel attribution unavailable"
        return base
    events = read_trace(trace)
    scopes = sorted((e for e in events if e.get("cat") == "user_annotation"
                     and e.get("name", "").startswith("standalone_replay::")), key=lambda e: e["ts"])
    sync = sorted(e["ts"]+e["dur"] for e in events if e.get("name") == "cudaDeviceSynchronize" and "dur" in e)
    start = max(t for t in sync if t <= scopes[0]["ts"])
    end = min(t for t in sync if t >= scopes[-1]["ts"]+scopes[-1]["dur"])
    wall = (end-start)/1000/n
    selected = kernels_for_scopes(events, [dict(ts=start, dur=end-start)])
    return dict(**base, kind="CUPTI", interval="decode synchronization wall", interval_ms=wall,
                **gpu_accounting(selected, n, wall))


def service(path, drop_first=0):
    trace_dir = path / "trace"
    rows = [json.loads(line) for line in next(trace_dir.glob("*recurrent*.jsonl")).read_text().splitlines()]
    b = int(path.name[1:])
    stage = "lcs.cdb_step" if any(r["stage"] == "lcs.cdb_step" for r in rows) else "scheduler.forward"
    records = [r for r in rows if r["stage"] == stage]
    traces = list(trace_dir.glob("*.trace.json*"))
    events = read_trace(traces[0]) if traces else None
    if events is not None:
        scopes = sorted((e for e in events if e.get("cat") == "user_annotation"
                         and e.get("name") == "recurrent::"+stage), key=lambda e: e["ts"])
        assert len(scopes) == len(records), (path, len(scopes), len(records))
    regimes = defaultdict(list)
    phase_histogram = Counter()
    for index, row in enumerate(records):
        meta = row.get("input", {})
        if stage == "scheduler.forward":
            if meta.get("mode") != "DECODE" or len(meta.get("rids", [])) != b:
                continue
            regime, stages = "AR step", 1
        else:
            requests = meta.get("requests", [])
            if len(requests) != b:
                continue
            phases = {r["phase"] for r in requests}
            phase_histogram[str(sorted(Counter(r["phase"] for r in requests).items()))] += 1
            stages = 4 if meta["core_passes"] == 1 else 8
            if phases == {0} and meta.get("coalesce"):
                regime = "aligned full cycle"
            else:
                regime = "mixed-phase tick" if len(phases) > 1 else "homogeneous tick"
        regimes[(regime, stages)].append(index)
    output = []
    children = defaultdict(list)
    for row in rows:
        children[row.get("parent")].append(row)
    for (regime, stages), indices in regimes.items():
        indices = indices[drop_first:]
        if not indices:
            continue
        chosen = [records[i] for i in indices]
        n = len(chosen)
        event_ms = statistics.mean(r["gpu_stream_ms"] for r in chosen)
        cadence = [(records[j]["start_ns"]-records[i]["start_ns"])/1e6
                   for i, j in zip(indices, indices[1:]) if j == i+1]
        scale = stages if regime.endswith("tick") else 1
        first_ns, last_ns = chosen[0]["start_ns"], chosen[-1]["end_ns"]
        host = Counter()
        for row in rows:
            if first_ns <= row["start_ns"] and row["end_ns"] <= last_ns:
                nested = interval_union((c["start_ns"], c["end_ns"]) for c in children[row["id"]]) / 1e6
                host[row["stage"]] += max(0., row["cpu_ms"]-nested)/n
        report = dict(cell=str(path), framework="sglang", B=b, regime=regime, dispatches=n,
                      initial_dispatches_excluded=drop_first,
                      interval="CUDA stream event", interval_ms=event_ms,
                      cycle_equivalent_scale=scale, cycle_equivalent_event_ms=scale*event_ms,
                      cadence_ms=statistics.mean(cadence) if cadence else None,
                      phase_histogram=dict(phase_histogram), host_exclusive_ms_per_dispatch=dict(host),
                      kind="CUPTI" if events is not None else "event_only; kernel attribution unavailable")
        splits = [r for r in rows if r["stage"] == "lcs.split_recurrent_batch"
                  and len(r.get("input", {}).get("rids", [])) == b]
        if splits:
            report["full_batch_metadata_split"] = dict(samples=len(splits),
                cpu_ms=statistics.mean(r["cpu_ms"] for r in splits),
                gpu_stream_ms=statistics.mean(r["gpu_stream_ms"] for r in splits))
        if events is not None:
            selected = kernels_for_scopes(events, [scopes[i] for i in indices])
            report.update(gpu_accounting(selected, n, event_ms))
        output.append(report)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--drop-first-service", type=int, default=0,
                   help="Exclude this many initial diagnostic dispatches per regime; record the exclusion")
    args = p.parse_args()
    reports, errors = [], []
    cells = sorted({p.parent for p in args.root.rglob("replays.json")})
    services = sorted({p.parent.parent for p in args.root.rglob("*recurrent*.jsonl")})
    for cell in cells + services:
        try:
            found = [standalone(cell)] if cell in cells else service(cell, args.drop_first_service)
            reports.extend(found)
            print(str(cell), "OK", len(found), flush=True)
        except Exception as error:
            errors.append(dict(cell=str(cell), error=repr(error)))
            print(str(cell), repr(error), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(reports=reports, errors=errors), indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
