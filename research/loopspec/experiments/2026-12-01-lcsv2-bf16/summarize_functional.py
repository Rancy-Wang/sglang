"""Summarize complete normal-generation gamma and independent Host timings."""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(root, attempt):
    result = dict(attempt=attempt, gamma={}, host={})
    for phase in ("correctness", "sampling"):
        directory = root / phase / ("lcs-" + attempt)
        execution = json.loads((directory / "execution.json").read_text())
        assert execution["passed"], execution
        log = (directory / "server.log").read_text()
        counters = {}
        for line in log.splitlines():
            if "TP0]" not in line:
                continue
            match = re.search(r"LCS-v2 rid=(\S+) cycles=(\d+) emitted=(\d+)", line)
            if match:
                rid, cycles, emitted = match.groups()
                assert rid not in counters
                counters[rid] = dict(cycles=int(cycles), emitted=int(emitted))
        result["gamma"][phase] = {}
        for bs in (1, 8):
            names = []
            for repeat in (0, 1):
                rows = json.loads((directory / f"b{bs}-r{repeat}.json").read_text())
                assert len(rows) == bs
                for row in rows:
                    assert len(row["output_ids"]) == 128
                    assert all(
                        isinstance(token, int) and token >= 0
                        for token in row["output_ids"]
                    )
                    names.append(row["rid"])
            assert len(names) == len(set(names)) == bs * 2
            cycles = sum(counters[rid]["cycles"] for rid in names)
            emitted = sum(counters[rid]["emitted"] for rid in names)
            assert emitted == 127 * bs * 2
            result["gamma"][phase][str(bs)] = dict(
                requests=len(names),
                cycles=cycles,
                emitted=emitted,
                gamma=emitted / cycles,
            )
        result.setdefault("service_warmup_counters", {})[phase] = {
            rid: row for rid, row in counters.items() if not rid.startswith("lcs-b")
        }
        assert sum(rid.startswith("lcs-b") for rid in counters) == 18
        if phase == "correctness":
            by_rank = defaultdict(lambda: defaultdict(list))
            merged = defaultdict(list)
            for line in log.splitlines():
                match = re.search(r"TP(\d+)\].*LCS_HOST (\{.*\})", line)
                if match:
                    rank, data = match.groups()
                    row = json.loads(data)
                    by_rank[rank][str(row["bs"])].append(row["control_ms"])
                    merged[str(row["bs"])].append(row["control_ms"])

            def stats(values):
                return dict(
                    n=len(values),
                    median_ms=statistics.median(values),
                    mean_ms=statistics.mean(values),
                    max_ms=max(values),
                )

            result["host"]["by_rank_and_active_bs"] = {
                rank: {bs: stats(values) for bs, values in groups.items()}
                for rank, groups in by_rank.items()
            }
            result["host"]["all_ranks_by_active_bs"] = {
                bs: stats(values) for bs, values in merged.items()
            }
            result["host"]["all_cycles"] = stats(
                [value for values in merged.values() for value in values]
            )
            result["host"]["scope"] = (
                "Full worker control interval excluding explicit GPU completion wait; "
                "Profiler and logit tracing disabled; all cycles retained, including "
                "first request and partial batches. Outer scheduler is outside this span."
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.attempt)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
