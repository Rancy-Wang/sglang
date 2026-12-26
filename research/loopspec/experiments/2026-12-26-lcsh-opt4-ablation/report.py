"""Build a non-interpolated HumanEval table from one admitted campaign root."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median

MODELS = ("ouro26", "dory")
VERSIONS = ("AR", "LCS", "Baseline", "V1", "V2", "V3")
SIZES = (1, 2, 4, 8, 16)
MODES = ("greedy", "sampling")
FIELDS = """model mode batch version width state prompts host gpu uuid sha gate num_retractions
decode_tok_s speedup_vs_ar speedup_vs_lcs accept_length ms_per_cycle p1_reset_rate
next_width_1 next_width_2 next_width_3 next_width_4 graph_replay_rate graph_samples
graph_source greedy_diffs stop_diffs input_tokens output_tokens decode_tokens active_row_cycles
whole_decode_tokens prefill_s decode_s e2e_s batch_median_tok_s""".split()


def read(p):
    return json.loads(p.read_bytes())


def gate(root, key, mode=None, v=None):
    path = root / f"opt-{key}-gate-8"
    if mode and (path / "checked.json").exists():
        verdicts = read(path / "checked.json")["verdicts"]
        if v:
            return verdicts[v][mode]
        failed = [ver for ver in VERSIONS if verdicts[ver][mode] != "passed"]
        return "passed" if not failed else "different (" + ", ".join(failed) + ")"
    if (path / "pass.json").exists():
        return "passed"
    checks = list(root.glob(f"opt-{key}-check*-8")) + [root / "opt-both-cuda-1"]
    if any(
        (j / "exit.json").exists()
        and read(j / "exit.json")["returncode"] not in (0, 75)
        for j in checks
    ):
        return "failed"
    if any((j / "pid.json").exists() for j in checks):
        return "running"
    if (path / "exit.json").exists():
        return "failed"
    return "running" if (path / "pid.json").exists() else "pending"


def metric(root, model, mode, b, v):
    folder = root / f"opt-{model}-{mode}-{b}"
    path = folder / v
    status = gate(root, model, mode, v)
    row = dict(
        model=model,
        mode=mode,
        batch=b,
        version=v,
        width=1 if v == "AR" else 4 if v == "LCS" else 7 if v == "V3" else 8,
        state="waiting",
        prompts=0,
        gate=status,
    )
    if not (folder / "admission.json").exists():
        return row
    binding = read(folder / "admission.json")
    row.update(
        host=binding["host"],
        gpu=binding["index"],
        uuid=binding["uuid"],
        sha=binding["sha"],
    )
    files = sorted(path.glob("batch-???.json"))
    row["prompts"] = sum(min(b, 164 - int(x.stem.split("-")[1])) for x in files)
    marker = "different.json" if (folder / "different.json").exists() else "pass.json"
    if (
        (folder / "exit.json").exists()
        and read(folder / "exit.json")["returncode"]
        and not (
            marker == "different.json"
            and mode == "greedy"
            and read(folder / "exit.json")["returncode"] == 2
        )
    ):
        row["state"] = (
            "interrupted"
            if read(folder / "exit.json")["returncode"] == 75
            else "aborted"
        )
        return row
    if status not in ("passed", "different") or not (path / "launch.json").exists():
        return row
    if not (folder / marker).exists():
        row["state"] = "collecting" if row["prompts"] < 164 else "awaiting pair"
        return row
    group = read(folder / marker)
    assert group["sha"] == binding["sha"] and group["uuid"] == binding["uuid"]
    summary = root / f"opt-{model}-gate-8"
    assert (
        read(
            summary
            / ("checked.json" if (summary / "checked.json").exists() else "pass.json")
        )["sha"]
        == binding["sha"]
    )
    launch = read(path / "launch.json")
    assert all(
        row[k] == launch[k] for k in ["uuid", "sha", "host", "version", "mode", "model"]
    )
    assert launch["b"] == b
    assert [p.name for p in files] == [f"batch-{s:03}.json" for s in range(0, 164, b)]
    frozen = read(folder / "inputs.json")
    assert len(frozen["ids"]) == 164 and frozen["meta"]["depth"] == 4
    stops = set(frozen["meta"]["stop_token_ids"])
    rows = []
    wrong = stop_wrong = 0
    for f, start in zip(files, range(0, 164, b), strict=True):
        raw = read(f)
        assert raw["ids"] == frozen["ids"][start : start + b] and raw["version"] == v
        assert len(raw["output_ids"]) == len(raw["ids"]) and raw["num_retractions"] == 0
        p = raw["params"]
        assert p["max_new_tokens"] == 2048 and set(p["stop_token_ids"]) == stops
        assert p["temperature"] == int(mode == "sampling") and p["top_p"] == (
            0.7 if mode == "sampling" else 1.0
        )
        assert raw["output_tokens"] == sum(map(len, raw["output_ids"]))
        assert all(
            o
            and len(o) <= 2048
            and not stops.intersection(o[:-1])
            and (o[-1] in stops or len(o) == 2048)
            for o in raw["output_ids"]
        )
        if v != "AR":
            ar = read(folder / "AR" / f.name)
            assert raw["params"] == ar["params"] and raw["ids"] == ar["ids"]
            if mode == "greedy":
                for j, (x, y) in enumerate(
                    zip(ar["output_ids"], raw["output_ids"], strict=True)
                ):
                    stop = (len(x), ar["stop_reasons"][j]) != (
                        len(y),
                        raw["stop_reasons"][j],
                    )
                    wrong += int(x != y or stop)
                    stop_wrong += int(stop)
        rows.append(raw)

    def total(k):
        return sum(r[k] for r in rows)

    cycles = total("active_row_cycles")
    rate = total("whole_decode_tokens") / total("decode_s")
    samples = total("graph_total")
    row.update(
        state="different" if wrong or status != "passed" else "complete",
        num_retractions=total("num_retractions"),
        decode_tok_s=rate,
        accept_length=total("decode_tokens") / cycles,
        ms_per_cycle=1000 * total("lane_seconds") / cycles,
        graph_samples=samples,
        graph_replay_rate=total("graph_hits") / samples if samples else None,
        graph_source="decode logs" if v == "AR" else "verify rows",
        greedy_diffs=wrong if mode == "greedy" else None,
        stop_diffs=stop_wrong if mode == "greedy" else None,
        input_tokens=total("prompt_tokens"),
        output_tokens=total("output_tokens"),
        decode_tokens=total("decode_tokens"),
        active_row_cycles=cycles,
        whole_decode_tokens=total("whole_decode_tokens"),
        decode_s=total("decode_s"),
        prefill_s=total("prefill_s")
        if all(r["prefill_s"] is not None for r in rows)
        else None,
        e2e_s=total("e2e_s"),
        batch_median_tok_s=median(r["whole_decode_tok_s"] for r in rows),
    )
    if v not in ("AR", "LCS"):
        row["p1_reset_rate"] = total("p1_resets") / cycles
        assert sum(sum(r["widths"]) for r in rows) == cycles
        for j in range(4):
            row[f"next_width_{j + 1}"] = sum(r["widths"][j] for r in rows) / cycles
    return row


def build(root, dest):
    records = []
    for key, mode, b in product(MODELS, MODES, SIZES):
        group = {}
        for v in VERSIONS:
            group[v] = metric(root, key, mode, b, v)
        for v, r in group.items():
            if r["state"] == "complete":
                for base in ("AR", "LCS"):
                    if group[base]["state"] == "complete":
                        assert r["uuid"] == group[base]["uuid"]
                        r["speedup_vs_" + base.lower()] = (
                            r["decode_tok_s"] / group[base]["decode_tok_s"]
                        )
            records.append(r)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gates.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "model",
                "version",
                "host",
                "gpu",
                "sha",
                "exit",
                "greedy_diffs",
                "first_diff",
                "sampling_decode",
                "nucleus_exact",
                "num_retractions",
                "graph_hits",
                "graph_total",
                "cycles",
                "p1_resets",
                "widths",
                "audit_rows",
            ]
        )
        for model, v in product(MODELS, VERSIONS):
            f = root / f"opt-{model}-check{v}-8"
            if not (f / "admission.json").exists():
                continue
            admitted = read(f / "admission.json")

            def get(name, default=None):
                return read(f / name) if (f / name).exists() else default

            err = get(v + "/diff.json")
            sample = get(v + "/sampling.json", {})
            greedy = get(v + "/greedy.json", {})
            audit = f / v / "nucleus.jsonl"
            n = len(audit.read_text().splitlines()) if audit.exists() else None
            w.writerow(
                [
                    model,
                    v,
                    admitted["host"],
                    admitted["index"],
                    admitted["sha"],
                    get("exit.json", {}).get("returncode"),
                    len(err) if err is not None else None,
                    json.dumps(err[0], ensure_ascii=False) if err else None,
                    sample.get("decode_tokens"),
                    sample.get("nucleus_exact"),
                    sample.get("num_retractions", 0) + greedy.get("num_retractions", 0)
                    if sample and greedy
                    else None,
                    sample.get("graph_hits"),
                    sample.get("graph_total"),
                    sample.get("active_row_cycles"),
                    sample.get("p1_resets"),
                    sample.get("widths"),
                    n,
                ]
            )
    with (dest / "ablation.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    n = sum(r["state"] == "complete" for r in records)
    md = [
        "# HumanEval · LCSH 消融",
        "",
        f"本次目录 `{root.name}`。120 个方法单元中 {n} 个通过全量核对。V4 因 4b 的 FP32 反例未入队。",
        "",
        "每个配对组均需同卡完成 164 题。短测或全量 Greedy 有差异时标为 different，保留诊断数值，不给加速结论。未完成组的破折号表示无合格结果。",
        "",
        "decode_tok_s 为每批最后首 token 到最后输出期间的总 token 增量除以总时间。AL 为扣除 prefill 的输出 token 数除以活跃请求验证次数。ms/cycle 为逐请求首末事件间隔之和除以活跃行周期数。AR 回放率来自 decode 日志样本，LCS/LCSH 来自验证行。",
        "",
        "批量最后一组保留实际余数。详见 [短测与门禁](gates.csv) 和 [CSV](ablation.csv)，含 SHA、GPU UUID、预填充、解码、端到端、样本数和停止位置差异。",
    ]

    def show(x):
        return "—" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)

    for model, mode in product(MODELS, MODES):
        md += [
            "",
            f"## {model} · {mode} · 门禁 {gate(root, model, mode)}",
            "",
            "| B | 版本 | 状态 | 题数 | tok/s | ×AR | ×LCS | AL | ms/cycle | P1 reset | next width 1/2/3/4 | 回放率 | 回撤 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for row in records:
            if (row["model"], row["mode"]) != (model, mode):
                continue
            width = (
                "/".join(
                    f"{100 * row['next_width_' + str(i)]:.1f}" for i in range(1, 5)
                )
                + "%"
                if "next_width_1" in row
                else None
            )
            cols = [
                row.get(k)
                for k in "batch version state prompts decode_tok_s speedup_vs_ar speedup_vs_lcs accept_length ms_per_cycle p1_reset_rate".split()
            ]
            md.append(
                "| "
                + " | ".join(
                    map(
                        show,
                        cols
                        + [
                            width,
                            row.get("graph_replay_rate"),
                            row.get("num_retractions"),
                        ],
                    )
                )
                + " |"
            )
    (dest / "ablation.md").write_text("\n".join(md) + "\n")
    print(n, "complete", len(records), "planned")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    assert args.root.is_dir()
    build(args.root, args.dest)
