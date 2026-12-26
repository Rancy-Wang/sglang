"""Postprocess the independent, fixed-length replay of the archived commands."""

import hashlib
import json
import math
import re
import statistics as stats
import sys
from collections import Counter, defaultdict
from pathlib import Path

from compare import save

SHA = "6dbf9f2b457d942716edd130acd6fb00b0c493fc"
RUNTIME = "/homes/ruoxi07/repo/sglang-dory-dflash2-lcsh-2k-r3"
TAGS = (
    "AUDIT_PLAY",
    "AUDIT_PURE",
    "AUDIT_ROWS",
    "LCS_GPU_PROFILE",
    "LCS_HOST",
    "AUDIT_SHAPE",
)
EVENTS = re.compile(r"(" + "|".join(TAGS) + r") (\[.*|\{.*)")


def read(file):
    return json.loads(file.read_bytes())


def events(lines):
    for line in lines.splitlines():
        m = EVENTS.search(line)
        if m:
            yield m.group(1), json.JSONDecoder().raw_decode(m.group(2))[0]


def samples(text):
    """One record per host publish. Keep GPU and host intervals separate."""
    out = []
    plays = []
    profiles = []
    rows = []
    pure = defaultdict(list)
    lazy = 0
    for tag, event in events(text):
        if tag == "AUDIT_PLAY":
            plays.append(event)
        elif tag == "AUDIT_SHAPE":
            lazy += 1
        elif tag == "AUDIT_ROWS":
            rows.extend(event)
        elif tag == "AUDIT_PURE":
            k, b, t, graph = event
            pure[k].append((b, t, graph))
        elif tag == "LCS_GPU_PROFILE":
            profiles.append(event)
        elif tag == "LCS_HOST":
            out.append((plays, profiles, rows, event))
            plays, profiles, rows = [], [], []
    assert not rows and not profiles
    return out, pure, lazy


def merge(group):
    counts = Counter()
    for d in group:
        counts.update(d)
    return {k: v / len(group) for k, v in counts.items()}


def trace(base, rows, summary, slots):
    total = len(rows)
    next_widths = Counter()
    widths = Counter()
    data = Counter()
    last = defaultdict(int)
    nxt = defaultdict(lambda: 1)
    details = defaultdict(Counter)
    for rid, cyc, w, n, a, v, emitted, calls, obs in rows:
        assert w == nxt[rid] and 0 <= a <= v and emitted == a + 1
        nxt[rid] = n
        next_widths[n] += 1
        widths[w] += 1
        head = min(v, w - 1)
        ha = min(a, head)
        use = bool(calls - last[rid])
        assert calls - last[rid] in (0, 1)
        last[rid] = calls
        data.update(
            {
                "emitted": emitted,
                "head_accept": ha,
                "head_offered": head,
                "tail_accept": a - ha,
                "tail_offered": v - head,
                "tail_call": int(use),
                "next_reuse": int(n > 1),
                "head_present": int(w > 1),
            }
        )
        data["emitted_with_head" if w > 1 else "emitted_root_only"] += emitted
        if not obs:
            continue
        data.update(
            {"detailed": 1, "reset": int(obs[0] == 1), "pivot": int(obs[1] >= 0)}
        )
        sampling = base["mode"] == "sampling"
        if sampling:
            assert (len(obs) - 3) % 2 == 0
            width = (len(obs) - 3) // 2
            assert width >= v
            data["live_reuse"] += obs[2]
            data["reset_with_pivot"] += int(obs[1] >= 0 and obs[0] == 1)
            data["reset_to_three"] += int(n == 3 and obs[0] == 1)
            data["no_reset_to_four"] += int(n == 4 and obs[0] == 0)
        for j in range(1, v + 1):
            origin = "head" if j <= head else "tail"
            for relative, idx in [
                ("absolute", j),
                ("within_source", j if origin == "head" else j - head),
            ]:
                r = details[relative, origin, idx]
                r["offered"] += 1
                if a < j - 1:
                    continue
                r["reached"] += 1
                r["accepted"] += int(a >= j)
                if sampling:
                    p, q = obs[2 + j], obs[2 + width + j]
                    assert 0 <= p <= 1.0001 and 0 < q <= 1.0001, (j, p, q)
                    r["p0"] += int(p == 0)
                    r["q"] += q
                    r["p"] += p
                    r["reject_prob"] += max(0, 1 - p / q)
    assert data["emitted"] == total + data["head_accept"] + data["tail_accept"]
    assert data["detailed"] == (total if base["probe"] == "detail" else 0)
    info = {
        **base,
        "cycles": total,
        "requests": len(last),
        "al": data["emitted"] / total,
    }
    for key, val in [("head", widths), ("next", next_widths)]:
        for j in range(1, 5):
            info[f"{key}_{j}"] = val[j]
    info["tail_calls"] = data["tail_call"]
    info["al_head"] = (
        data["emitted_with_head"] / data["head_present"]
        if data["head_present"]
        else None
    )
    info["al_root_only"] = data["emitted_root_only"] / widths[1] if widths[1] else None
    for k in (
        "head_offered",
        "head_accept",
        "tail_offered",
        "tail_accept",
        "next_reuse",
        "head_present",
        "tail_call",
        "reset",
        "pivot",
        "live_reuse",
        "reset_with_pivot",
        "reset_to_three",
        "no_reset_to_four",
    ):
        info[k + "_per_cycle"] = data[k] / total if k in data else None
    summary.append(info)
    for (rel, origin, j), r in sorted(details.items()):
        n = r["reached"]
        record = {
            **base,
            "position": rel,
            "source": origin,
            "slot": j,
            "offered": r["offered"],
            "reached": n,
            "rejected": n - r["accepted"],
            "conditional_rejection": 1 - r["accepted"] / n if n else None,
        }
        for k in ("p", "q", "p0", "reject_prob"):
            record[k + "_given_reached"] = r[k] / n if n and k in r else None
        slots.append(record)


def phases(base, cycles, profiles, shapes):
    # Keep only cycles where all B requests run together. Never mix shrunk BS.
    b = base["b"]
    valid = []
    for plays, usage, rows, host in cycles:
        if len(rows) != b or host["bs"] != b or not all(row[1] >= 1 for row in rows):
            continue
        if sorted(
            e["phase"]
            for e in usage
            if e["graph"] != "HybridTailGraph" and e["phase"] is not None
        ) != [0, 1, 2, 3]:
            continue
        if base["method"] == "lcsh-dflash2" and not any(
            e["graph"] == "HybridTailGraph" and e["active_rows"] == b for e in usage
        ):
            continue
        valid.append((plays, usage, rows, host))
    assert valid, base
    blocks = defaultdict(list)
    for _, usage, _, host in valid:
        for item in usage:
            key = item["graph"], item["phase"]
            assert item["active_rows"] == b == item["batch"]
            blocks[key].append(item["ms"])
        blocks["host", None].append(host)
    total = Counter()
    for (graph, phase), items in blocks.items():
        assert len(items) == len(valid)
        averaged = merge(items)
        if "model" in averaged:
            averaged["model_ms"] = averaged.pop("model")
        assert not set(averaged).intersection(base)
        size = shapes.get((graph, phase, b))
        profiles.append(
            {
                **base,
                "graph": graph,
                "phase": phase,
                "n": len(items),
                "rows": size[0] // b if size else None,
                "vocab": size[-1] if size else None,
                **averaged,
            }
        )
        if graph == "host":
            total.update(averaged)
        elif graph == "HybridTailGraph":
            total["tail"] = averaged["replay"]
        else:
            total.update(averaged)
    total["gpu_total"] = total["tail"] + total["replay"]
    total["steady_cycles"] = len(valid)
    total["gpu_median"] = stats.median(
        sum(t["ms"]["replay"] for t in u) for _, u, _, _ in valid
    )
    total["emitted_per_row"] = sum(r[6] for _, _, rows, _ in valid for r in rows) / (
        len(valid) * b
    )
    return {**base, **total}


def process(root, out, supplement=None):
    out.mkdir(parents=True, exist_ok=True)
    binding = read(root / "binding.json")
    files = sorted(root.glob("*/ok.json"))
    if supplement:
        assert read(supplement / "binding.json") == binding
        files.extend(sorted(supplement.glob("*/ok.json")))
    results = []
    trials = []
    profile = []
    costs = []
    slots = []
    reuses = []
    inputs = {}
    for obj in files:
        job = read(obj)
        model, mode, method, kind = job["job"]
        path = Path(job["path"])
        assert path.parent == obj.parent
        pre = read(path / "preflight.json")
        origin = read(path / "origin.json")
        assert origin["job"] == job["job"] and origin["binding"] == binding
        assert pre["revision"] == SHA and all(
            pre[k] == binding[k] for k in ("uuid", "host", "index")
        )
        end = read(path / "exit.json")
        assert not end["contested"] and end["rc"] == 0
        env = origin["env"]
        assert env["SGLANG_LCS_HOST_TIMING"] == env["SGLANG_LCS_CYCLE_PROFILE"] == "1"
        text = (path / "service.log").read_bytes()
        log = text.decode(errors="replace")
        source_b = 1 if obj.parent.parent == supplement else 16
        cmd = read(path / "command.json")
        width = (
            int(cmd[cmd.index("--lcsh-verify-width") + 1])
            if method == "lcsh-dflash2"
            else {"ar": 1, "lcs": 4, "dflash2": 8}[method]
        )
        shapes = {}
        other_shapes = set()
        for graph, phase, b, shape in (v for k, v in events(log) if k == "AUDIT_SHAPE"):
            # Greedy server warmup can create extra B1 graphs AFTER the
            # configured Sampling graphs have already been captured.
            first = shapes.setdefault((graph, phase, b), shape)
            if first != shape:
                other_shapes.add((graph, phase, b))
        if method in ("lcs", "lcsh-dflash2"):
            if mode == "sampling":
                assert "LCS Sampling pre-captured sizes=" in log
            for (graph, phase, bs), shape in shapes.items():
                assert shape[-1] == (131072 if model == "dory" else 49152)
                if mode == "sampling" and phase == 0:
                    assert shape[0] == bs
        for b in (1,) if source_b == 1 else (1, 16):
            base = {
                "model": model,
                "mode": mode,
                "method": method,
                "probe": kind,
                "service_b": source_b,
                "width": width,
                "b": b,
            }
            counts = Counter()
            counts["other_shape_keys_per_service"] = len(other_shapes)
            cycles = []
            pure = defaultdict(list)
            for trial in (0, 1):
                f = path / f"{b}-{trial}.json"
                raw = read(f)
                sp = raw["sampling_params"]
                assert (
                    sp["max_new_tokens"] == 256
                    and sp["ignore_eos"]
                    and sp["temperature"] == (1.0 if mode == "sampling" else 0.0)
                    and sp["top_p"] == (0.7 if mode == "sampling" else 1)
                )
                assert not raw["num_retractions"] and raw["output_tokens"] == 256 * b
                assert len(raw["raw"]) == b and raw["decode_tokens"] == 255 * b
                content = hashlib.sha256(
                    json.dumps(raw["input_ids"]).encode()
                ).hexdigest()
                assert inputs.setdefault((model, b, trial), content) == content
                trials.append(
                    {
                        **base,
                        **binding,
                        "sha": SHA,
                        "attempt": path.name,
                        "trial": trial,
                        "input_sha256": content,
                        "method_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                        **{
                            k: raw[k]
                            for k in (
                                "active_row_cycles",
                                "decode_tokens",
                                "whole_decode_tokens",
                                "prefill_s",
                                "decode_s",
                                "e2e_s",
                                "whole_decode_tok_s",
                                "live_B_tok_s",
                                "accept_length",
                                "num_retractions",
                                "decode_peak_running",
                            )
                        },
                    }
                )
                for k in (
                    "prefill_s",
                    "decode_s",
                    "e2e_s",
                    "whole_decode_tokens",
                    "decode_tokens",
                    "active_row_cycles",
                    "live_B_seconds",
                    "live_B_tokens",
                    "accepted_draft_tokens",
                    "verified_draft_tokens",
                    "num_retractions",
                ):
                    counts[k] += raw[k] or 0
                counts["input_tokens"] += sum(map(len, raw["input_ids"]))
                counts["output_tokens"] += raw["output_tokens"]
                counts["active_s"] += sum(
                    r["events"][-1][0] - r["events"][0][0] for r in raw["raw"]
                )
                lines = text[raw["start"] : raw["end"]].decode(errors="replace")
                for flag in ("True", "False"):
                    counts["decode_log_" + flag] += len(
                        re.findall(r"Decode batch[^\n]*cuda graph: " + flag, lines)
                    )
                items, forward, lazy = samples(lines)
                cycles += items
                counts["shape_events_during_run"] += lazy
                for k, v in forward.items():
                    pure[k].extend(v)
                if method in ("lcs", "lcsh-dflash2"):
                    tokens = Counter()
                    for _, _, rs, _ in items:
                        for r in rs:
                            tokens[r[0]] += r[6]
                    assert tokens == {r["rid"]: 255 for r in raw["raw"]}, (
                        base,
                        trial,
                        len(tokens),
                        tokens,
                    )
            n = counts["active_row_cycles"]
            data = {
                **base,
                **binding,
                "sha": SHA,
                "attempt": path.name,
                **counts,
                "al": counts["decode_tokens"] / n,
                "ms_per_row": 1000 * counts["active_s"] / n,
                "whole": counts["whole_decode_tokens"] / counts["decode_s"],
                "live": counts["live_B_tokens"] / counts["live_B_seconds"],
            }
            if method in ("lcs", "lcsh-dflash2"):
                rows = [r for _, _, group, _ in cycles for r in group]
                assert len(rows) == n
                assert sum(r[4] for r in rows) == counts["accepted_draft_tokens"]
                assert sum(r[5] for r in rows) == counts["verified_draft_tokens"]
                plays = [p for group, _, _, _ in cycles for p in group]
                data.update(
                    graph_calls=len(plays),
                    captured=sum(t[3] and t[4] > 0 for t in plays),
                    cycle_launches=len(cycles),
                    fixed_phases=sum(p[1] is not None for p in plays),
                    tail_graph_calls=sum(p[0] == "HybridTailGraph" for p in plays),
                )
                if kind == "timed":
                    costs.append(phases(base, cycles, profile, shapes))
                if method == "lcsh-dflash2":
                    trace(base, rows, reuses, slots)
            elif method == "dflash2":
                for k in ("draft", "target"):
                    same = [(t, g) for size, t, g in pure[k] if size == b]
                    data[k + "_events"] = len(same)
                    data[k + "_ms"] = stats.mean(t for t, _ in same) if same else None
                    data[k + "_graph_flags"] = sum(g is not None for _, g in same)
                    data[k + "_graph_yes"] = sum(g is True for _, g in same)
            assert math.isfinite(data["whole"])
            results.append(data)
        print("ok", obj.parent.name, flush=True)
    for name, values in (
        ("fixed", results),
        ("trials", trials),
        ("stages", profile),
        ("costs", costs),
        ("reuse", reuses),
        ("slots", slots),
        ("micro", read(root / "tiles.json")),
    ):
        if values:
            save(out / (name + ".csv"), values)
    if (root / "finished.json").exists() and (
        not supplement or (supplement / "finished.json").exists()
    ):
        extra = 4 if supplement else 0
        assert (
            len(results) == 40 + extra
            and len(costs) == 16 + extra // 2
            and len(reuses) == 16 + extra
            and len(files) == 20 + extra
        )
        assert len(slots) > 100 and len(results) * 2 == len(trials)
        assert all(i["model"] in ("dory", "ouro26") for i in [*profile, *costs])
        print("Complete", binding, flush=True)


if __name__ == "__main__":
    process(*map(Path, sys.argv[1:]))
