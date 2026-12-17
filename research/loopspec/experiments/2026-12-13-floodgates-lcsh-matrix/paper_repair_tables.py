"""Compact full-cohort tables. Each row has one physical device and one AR."""

import math
from collections import defaultdict

import paper_follow as p
from paper_repair_plan import ENGINE, SHA, V2, require
from paper_schema import V2_WEIGHT
from sampling_follow import SUMMARY as RETEST

NAMES = {
    "ar": "AR",
    "loopspec": "LoopSpec",
    "lcs": "LCS",
    "fg-fixed": "FG Fixed",
    "fg-cost": "FG Cost",
    "dflash2": "Pure v1",
    "lcsh-dflash2": "LCSH v1",
    "dflash2-v2": "Pure v2",
    V2: "LCSH v2",
}


def same_pair(ar, row):
    require(ar["method"] == "ar" and ar["clock"] == "http-stream", "wrong AR")
    for k in (
        "model",
        "dataset",
        "mode",
        "requested_batch",
        "batch",
        "host",
        "uuid",
        "input_hash",
        "samples",
        "prompt_tokens",
        "clock",
        "cohort",
    ):
        require(row[k] == ar[k], "inconsistent pair " + k)
    require(row.get("history_hash") == ar.get("history_hash"), "chat history changed")
    require(row.get("ar_sha", row["sha"]) == ar["sha"], "wrong AR version")
    speed = float(row["whole_decode_tok_s"]) / float(ar["whole_decode_tok_s"])
    require(
        speed > 0 and math.isclose(speed, float(row["speedup_over_ar"]), rel_tol=1e-10),
        "wrong ratio",
    )
    if row.get("ar_whole_decode_tok_s"):
        require(
            math.isclose(
                float(row["ar_whole_decode_tok_s"]),
                float(ar["whole_decode_tok_s"]),
                rel_tol=1e-10,
            ),
            "wrong AR rate",
        )


def index(rows, group):
    records = defaultdict(dict)
    for row in rows:
        if row["cohort"] != "full":
            continue
        name, tag = group(row), row.get("tag", row["method"])
        require(tag not in records[name], "duplicate full cohort")
        records[name][tag] = row
    return records


def label(ar):
    model = ar["model"].replace("-Thinking", "")
    return f"{model}|{ar['dataset']}|{ar['requested_batch']}|{ar['mode']}|{ar['host']} · {ar['uuid'].removeprefix('GPU-')[:8]}|{ar['sha'][:9]}"


def section(title, columns, rows):
    return [
        "",
        f"### {title}",
        "",
        f"|{'|'.join(columns)}|",
        "|" + "---|" * len(columns),
        *rows,
    ]


def tables(group, matrix, old, fresh):
    heads = ["模型", "数据集", "B", "模式", "机器 · UUID", "AR 版本"]
    primary = []
    extra = []
    sampling = []
    archive = index(old[p.FILES[p.MAIN]], group)
    methods = index(old[p.FILES[p.METHODS]], group)
    legacy = index(old[RETEST], group)
    additional = index(fresh, group)
    expected = {group(r): set(r["methods"].split("|")) for r in old[p.MATRIX]}
    keys = tuple(k for k in NAMES if k != "dflash2-v2")
    for state in matrix:
        name = state["group"]
        origin = state["primary"]
        if origin != "pending":
            run = archive[name] if origin == "archive" else additional[name]
            require(
                {r["method"] for r in run.values()} == expected[name]
                and set(run) <= set(keys),
                "missing primary method",
            )
            ar = run["ar"]
            require(
                (ar["host"], ar["uuid"])
                == (state["primary_host"], state["primary_uuid"]),
                "wrong primary GPU",
            )
            for row in run.values():
                same_pair(ar, row)
            best = max(run, key=lambda k: float(run[k]["whole_decode_tok_s"]))
            rates = "|".join(
                f"{float(run[k]['whole_decode_tok_s']):.2f}" if k in run else "—"
                for k in keys
            )
            primary.append(
                f"|{label(ar)}|{rates}|{NAMES[best]}|{float(run[best]['speedup_over_ar']):.2f}×|"
            )
        if origin == "archive" and state["repair_state"] == "complete":
            run = additional[name]
            require(set(run) <= {"ar", V2, "dflash2-v2", "lcs"}, "unknown comparison")
            ar = run["ar"]
            for row in run.values():
                same_pair(ar, row)
            parts = "|".join(cell(run.get(k)) for k in ("lcs", "dflash2-v2", V2))
            extra.append(f"|{label(ar)}|{float(ar['whole_decode_tok_s']):.2f}|{parts}|")
        if state["mode"] != "sampling":
            continue
        for col, tag, method in (
            ("lcs_sampling", "lcs", "lcs"),
            ("ouro26_lcsh_v2", V2, "lcsh-dflash2"),
        ):
            source = state[col]
            if source not in ("archive", "paired"):
                continue
            if source == "paired":
                row = additional[name][tag]
                ar = additional[name]["ar"]
            else:
                row = legacy[name][method]
                ar = methods[name]["ar"]
            same_pair(ar, row)
            require(
                row["sha"] == ENGINE
                and ar["sha"] == (ENGINE if source == "paired" else SHA),
                "wrong Sampling engine",
            )
            require(
                row["draft_sha256"] == (V2_WEIGHT if tag == V2 else ""),
                "wrong Sampling draft",
            )
            sampling.append(
                f"|{label(ar)}|{NAMES[tag]}|{float(ar['whole_decode_tok_s']):.2f}|{float(row['whole_decode_tok_s']):.2f}|{float(row['speedup_over_ar']):.2f}×|{float(row['accept_length']):.3f}|{100 * float(row['accept_rate']):.2f}|"
            )

    return [
        "",
        "下表只比较同一行内的方法。按整批对齐的解码吞吐计 tok/s。所有倍率都用未舍入值计算。每个方法点须收齐独立尾批才展示，尾批的速度与接受长度详见分段 CSV。破折号表示该卡未测对应版本。",
        "",
        "主表保留原有 108 个完整组，另补 12 组。各行方法与该行 AR 使用相同运行时。Pure 表示 Pure DFlash2，LCSH 使用 DFlash2。重测与换卡对照单列，不替换原行中的方法。",
        *section(
            f"主表整批吞吐（{len(primary)}/120 组）",
            heads + [NAMES[k] for k in keys] + ["最快", "相对 AR"],
            primary,
        ),
        "",
        "以下组已有原始主表结果。新卡对照中每格依次为整批 tok/s、相对本行 AR 的倍率和接受长度。",
        *section(
            f"另行配对的 v2 对照（{len(extra)}/36 组）",
            heads + ["新卡 AR", "LCS", "Pure v2", "LCSH v2"],
            extra,
        ),
        "",
        "Sampling 的 LCS 和 2.6B LCSH v2 均使用 38ef3afe0。原卡重测复用同卡 f4df24412 的 AR，换卡补测使用 38ef3afe0 新测 AR。两套记录都齐全时优先列出本次补测。",
        *section(
            f"新版 Sampling 同卡配对（{len(sampling)}/75 点）",
            heads + ["方法", "AR", "整批 tok/s", "相对 AR", "接受长度", "接受率 %"],
            sampling,
        ),
        "",
        "## 历史实验与分版本明细",
        "",
        "下方的进度、失败和待测状态保留各版归档时的记录。当前覆盖以文首三张表和对应 CSV 为准。",
    ]


def cell(r):
    if not r:
        return "—"
    return f"{float(r['whole_decode_tok_s']):.2f} · {float(r['speedup_over_ar']):.2f}× · {float(r['accept_length']):.3f}"
