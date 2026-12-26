"""Join pinned per-model reports without mixing paired runs or hiding failed gates."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import report


def write(path, rows, keys=None):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, keys or list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def compare(folder, r):
    """Recompute every first difference, including missing tokens and stop-only differences."""
    b, version = int(r["batch"]), r["version"]
    rows = []
    for start in range(0, 164, b):
        name = f"batch-{start:03}.json"
        ref = report.read(folder / "AR" / name)
        test = report.read(folder / version / name)
        diffs = []
        for i, (x, y) in enumerate(
            zip(ref["output_ids"], test["output_ids"], strict=True)
        ):
            sx, sy = ref["stop_reasons"][i], test["stop_reasons"][i]
            k = next(
                (j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))
            )
            stop = (len(x), sx) != (len(y), sy)
            different = stop or x != y
            if different:
                diffs.append(
                    dict(
                        lane=i,
                        first=k,
                        expected=x[k : k + 1],
                        got=y[k : k + 1],
                        lengths=[len(x), len(y)],
                    )
                )
            rows.append(
                dict(
                    model=r["model"],
                    batch=b,
                    version=version,
                    prompt=start + i,
                    lane=i,
                    different=int(different),
                    first=k if different else "",
                    ar_token=x[k] if k < len(x) else "",
                    token=y[k] if k < len(y) else "",
                    ar_length=len(x),
                    length=len(y),
                    ar_stop=sx,
                    stop=sy,
                    stop_diff=int(stop),
                )
            )
        assert diffs == test["diffs"], (folder, version, name)
    assert len(rows) == 164
    assert sum(d["different"] for d in rows) == int(r["greedy_diffs"])
    assert sum(d["stop_diff"] for d in rows) == int(r["stop_diffs"])
    return rows


def number(v, scale=1, digits=3):
    return f"{float(v) * scale:.{digits}f}" if v != "" else "—"


def snapshot(roots, dest):
    dest.mkdir(parents=True, exist_ok=True)
    records, gates, evidence, short = [], [], [], []
    counts, sections = [], []
    for model, root in roots.items():
        assert root.is_dir()
        with TemporaryDirectory() as tmp:
            report.build(root, Path(tmp))
            with open(Path(tmp) / "gates.csv") as f:
                gates.extend(
                    dict(run=root.name, **r)
                    for r in csv.DictReader(f)
                    if r["model"] == model
                )
            with open(Path(tmp) / "ablation.csv") as f:
                data = [
                    dict(run=root.name, **r)
                    for r in csv.DictReader(f)
                    if r["model"] == model
                ]
        for v in report.VERSIONS:
            path = root / f"opt-{model}-check{v}-8" / v / "diff.json"
            if path.exists():
                for d in report.read(path):
                    short.append(dict(run=root.name, model=model, version=v, **d))
        n = 0
        for mode in report.MODES:
            sections += [
                "",
                f"## {model} · {mode} · {root.name}",
                "",
                "| B | 卡 | 方法 | W | 状态 | tok/s | ×AR | ×LCS | AL | ms/cycle | P1 reset % | next width 1/2/3/4 % | 回放 % | 回撤 | 首差/停止差 |",
                "|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
            for b in report.SIZES:
                group = [r for r in data if r["mode"] == mode and int(r["batch"]) == b]
                assert tuple(r["version"] for r in group) == report.VERSIONS
                folder = root / f"opt-{model}-{mode}-{b}"
                ready = (
                    all(r["decode_tok_s"] for r in group)
                    and (folder / "exit.json").is_file()
                )
                if ready:
                    code = report.read(folder / "exit.json")["returncode"]
                    assert code == 0 or (code == 2 and mode == "greedy")
                    assert len({(r["uuid"], r["sha"], r["host"]) for r in group}) == 1
                    n += 1
                else:
                    sections.append(f"| {b} | — | 全组 | — | 待配对 |" + " — |" * 10)
                for r in group:
                    if not ready:
                        # Do not publish even one early method when the peer set is incomplete.
                        for k in report.FIELDS[
                            report.FIELDS.index("num_retractions") :
                        ]:
                            r[k] = ""
                        if r["state"] in ("different", "complete"):
                            r["state"] = "awaiting pair"
                    for key, base in zip(("raw_vs_ar", "raw_vs_lcs"), group[:2]):
                        r[key] = (
                            float(r["decode_tok_s"]) / float(base["decode_tok_s"])
                            if ready
                            else ""
                        )
                    records.append(r)
                    if not ready:
                        continue
                    if mode == "greedy" and r["version"] != "AR":
                        evidence.extend(compare(folder, r))
                    dist = (
                        "/".join(
                            number(r[f"next_width_{i}"], 100, 1) for i in range(1, 5)
                        )
                        if r["next_width_1"]
                        else "—"
                    )
                    diff = (
                        r["greedy_diffs"] + "/" + r["stop_diffs"]
                        if mode == "greedy"
                        else "—"
                    )
                    cols = [
                        str(b),
                        r["host"] + ":" + r["gpu"],
                        r["version"],
                        r["width"],
                        r["state"],
                        number(r["decode_tok_s"], 1, 2),
                        number(r["raw_vs_ar"]),
                        number(r["raw_vs_lcs"]),
                        number(r["accept_length"]),
                        number(r["ms_per_cycle"]),
                        number(r["p1_reset_rate"], 100, 2),
                        dist,
                        number(r["graph_replay_rate"], 100, 2),
                        r["num_retractions"],
                        diff,
                    ]
                    sections.append("| " + " | ".join(cols) + " |")
        counts.append(f"{model} {n}/10")
    write(dest / "ablation.csv", records)
    write(dest / "gates.csv", gates)
    write(dest / "greedy_pairs.csv", evidence)
    (dest / "gate_diffs.json").write_text(
        json.dumps(short, ensure_ascii=False, indent=2) + "\n"
    )
    lines = [
        "# HumanEval · LCSH 消融",
        "",
        "已采齐 164 题的同卡六方法组为 "
        + "，".join(counts)
        + "。采齐包含有首差的诊断组。V4 未通过 FP32 严格等价校验，未测。",
        "",
        "**×AR、×LCS 均为同组原始吞吐比**。different 表示短测或全量 Greedy 与 AR 有差异，只作性能诊断。仅 [CSV](ablation.csv) 的 speedup_vs_ar 和 speedup_vs_lcs 要求双方门禁通过。待配对不计数。",
        "",
        "Greedy 的两列计数分别为输出或停止不一致的题数、长度或停止原因不同的题数，二者可能重叠。[逐题首差与停止](greedy_pairs.csv) 保留全部比较，题号、lane 和生成 token 位置从 0 起。空 token 表示已结束或无差异。另见 [短测门禁](gates.csv) 和 [全部短测首差](gate_diffs.json)。",
        "",
        "Sampling 使用 T=1、top_p=0.7，门禁检验 nucleus 与接受及残差分布。两种模式均按 2048 上限和原生停止条件生成。Baseline/V1/V2 宽 8，V3 宽 7。",
        "",
        "tok/s 为每批全部首 token 到末输出期间的总 token 增量除以总时间。AL 为扣除 prefill 的输出 token 数除以活跃行验证次数。ms/cycle 为逐请求首末事件间隔之和除以活跃行周期数。AR 回放率取 decode 日志样本，其余取验证行。CSV 含 SHA、UUID、计数与 prefill、decode、端到端时间。",
    ]
    (dest / "ablation.md").write_text("\n".join(lines + sections) + "\n")
    print(*counts, len(evidence), "greedy pairs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ouro26", type=Path)
    p.add_argument("dory", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    snapshot({"ouro26": args.ouro26, "dory": args.dory}, args.dest)
