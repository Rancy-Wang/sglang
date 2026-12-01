"""Build five-system decode and whole-request tables from measured JSON only."""

import argparse
import json
import re
from pathlib import Path

NAMES = dict(
    ar="AR",
    dflash="DFlash",
    loopcache="LoopCache",
    fixed="LoopSpec_fixed",
    lcs="LCS-v2 BF16",
)
ORDER = tuple(NAMES)
GRID = [(length, bs) for length in (2048, 4096) for bs in (1, 2, 4, 8, 16, 32)]
METRICS = (
    "decode_tokens_s",
    "e2e_tokens_s",
    "ttft_ms",
    "tpot_ms",
    "peak_gpu_memory_gib",
)


def compare(baseline, lcs, launch):
    baseline_launches = {
        name: baseline["systems"][name]["launch"] for name in ORDER[:-1]
    }
    pair = set(re.findall(r"GPU-[0-9a-f-]+", launch["gpu"]))
    assert len(pair) == 2, launch["gpu"]
    for other in baseline_launches.values():
        assert set(re.findall(r"GPU-[0-9a-f-]+", other["gpu"])) == pair
        for flag in (
            "--model-path",
            "--tp-size",
            "--dtype",
            "--context-length",
            "--max-running-requests",
            "--mem-fraction-static",
            "--chunked-prefill-size",
            "--random-seed",
            "--stream-interval",
        ):
            assert (
                launch["command"][launch["command"].index(flag) + 1]
                == other["command"][other["command"].index(flag) + 1]
            ), flag
    cells = {(c["system"], c["length"], c["bs"]): c for c in baseline["cells"]}
    assert {(c["length"], c["bs"]) for c in lcs} == set(GRID)
    assert len(lcs) == len(GRID)
    for cell in lcs:
        cells["lcs", cell["length"], cell["bs"]] = cell
    rows, comparisons = [], []
    for length, bs in GRID:
        row = dict(length=length, bs=bs, systems={})
        for system in ORDER:
            cell = cells[system, length, bs]
            if cell["status"] == "ok":
                assert len(cell["repeats"]) == 3
            row["systems"][system] = dict(
                status=cell["status"],
                ranges={
                    metric: [
                        min(repeat[metric] for repeat in cell["repeats"]),
                        max(repeat[metric] for repeat in cell["repeats"]),
                    ]
                    for metric in METRICS
                }
                if cell["status"] == "ok"
                else {},
                **{
                    metric: cell.get(metric + "_median")
                    if cell["status"] == "ok"
                    else None
                    for metric in METRICS
                },
            )
        actual = row["systems"]["lcs"]
        if actual["status"] == "ok":
            for system in ORDER[:-1]:
                other = row["systems"][system]
                if other["status"] == "ok":
                    comparisons.append(
                        dict(
                            length=length,
                            bs=bs,
                            baseline=system,
                            decode_speedup=actual["decode_tokens_s"]
                            / other["decode_tokens_s"],
                            e2e_speedup=actual["e2e_tokens_s"] / other["e2e_tokens_s"],
                        )
                    )
        rows.append(row)
    fixed = [c for c in comparisons if c["baseline"] == "fixed"]
    peak = [c for c in fixed if c["bs"] in (8, 16)]
    return dict(
        source_sha=launch["sha"],
        launch=launch,
        baseline_launches=baseline_launches,
        physical_gpu_pair=sorted(pair),
        rows=rows,
        comparisons=comparisons,
        decode_not_slower_than_fixed=bool(fixed)
        and all(c["decode_speedup"] >= 1 for c in fixed),
        decode_peak_fixed_at_least_1_7=len(peak) == 4
        and all(c["decode_speedup"] >= 1.7 for c in peak),
        slower_decode=[c for c in comparisons if c["decode_speedup"] < 1],
        slower_whole_request=[c for c in comparisons if c["e2e_speedup"] < 1],
        definitions=baseline["definitions"],
    )


def markdown(result):
    lines = [f"Measured source: `{result['source_sha']}`.", ""]
    for metric, title in [
        ("decode_tokens_s", "Decode throughput (tok/s)"),
        ("e2e_tokens_s", "Whole-request E2E throughput (tok/s)"),
    ]:
        lines += [
            "## " + title,
            "",
            "| Lin | BS | " + " | ".join(NAMES.values()) + " |",
            "|" + "---|" * 7,
        ]
        for row in result["rows"]:
            values = []
            for system in ORDER:
                cell = row["systems"][system]
                values.append(
                    f"{cell[metric]:.2f}" if cell["status"] == "ok" else cell["status"]
                )
            lines.append(
                f"| {row['length']} | {row['bs']} | " + " | ".join(values) + " |"
            )
        lines.append("")
    lines += [
        "Decode excludes prefill and uses the client wall interval after every request has its first token. "
        "Whole-request E2E includes prefill and admission. Values are medians of three complete 512-token "
        "measurements following a 512-token warmup. Invalid and OOM cells are never assigned throughput.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--lcs", type=Path, required=True)
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        json.loads(args.baseline.read_text()),
        json.loads(args.lcs.read_text()),
        json.loads(args.launch.read_text()),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "comparison.md").write_text(markdown(result))
