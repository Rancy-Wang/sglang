"""Portable validation and reporting for the separate 30-point LCSH comparison."""

import csv
import hashlib
import io
import json
import math
from collections import Counter
from paper_schema import OURO26, V1_26_WEIGHT, V2_WEIGHT, V2_SEGMENT, V2_METHOD
from watch_claims import SHA

STATUS = V2_SEGMENT + "-status-" + SHA[:9] + ".csv"
SUMMARY = V2_SEGMENT + "-summary-" + SHA[:9] + ".csv"
FILES = {STATUS: "status.csv", SUMMARY: "summary.csv"}
START = "<!-- ouro26-v2 -->"
END = "<!-- /ouro26-v2 -->"
HEADERS = {
    STATUS: "group model dataset batch decoding_mode method host gpu_uuid sha draft_sha256 v1_draft_sha256 input_hash tail_input_hash source_sha256 status".split(),
    SUMMARY: (
        "model dataset requested_batch batch mode cohort method host uuid sha stage clock input_hash draft_sha256 v1_draft_sha256 "
        "ar_whole_decode_tok_s v1_whole_decode_tok_s whole_decode_tok_s v1_speedup_over_ar speedup_over_ar speedup_over_v1 "
        "v1_accept_length accept_length v1_accept_rate accept_rate emit_per_row samples prompt_tokens output_tokens "
        "whole_decode_tokens live_B_tokens decode_tokens prefill_s decode_s unaligned_decode_s live_B_seconds e2e_s "
        "live_B_tok_s unaligned_decode_tok_s e2e_tok_s accepted_draft_tokens verified_draft_tokens active_row_cycles verify_cycles"
    ).split()
    + [
        k + "_" + s
        for k in (
            "whole_decode_tok_s",
            "accept_length",
            "accept_rate",
            "ms_per_cycle",
            "draft_ms",
            "verify_ms",
        )
        for s in ("median", "min", "max")
    ],
}


def table(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, HEADERS[name], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def packet(files):
    value = json.dumps(files, sort_keys=True).encode()
    return dict(files=files, sha256=hashlib.sha256(value).hexdigest())


def parse(text):
    return list(csv.DictReader(io.StringIO(text)))


def index(row):
    return (
        row["dataset"],
        row.get("requested_batch", row["batch"]),
        row.get("mode", row.get("decoding_mode")),
    )


def validate(item, ledger, main, previous):
    files = item["files"]
    if set(files) != set(FILES) or item != packet(files):
        raise ValueError("Invalid v2 snapshot")
    status, summary = (parse(files[k]) for k in FILES)
    for name, rows in zip(FILES, (status, summary), strict=True):
        if files[name] != table(name, rows):
            raise ValueError("v2 columns changed")
    base = {index(r): r for r in ledger if r["model"] == OURO26}
    refs = {
        (index(r), r["cohort"], r["method"]): r for r in main if r["model"] == OURO26
    }
    cells = {index(r): r for r in status}
    if (
        len(cells) != 30
        or len(status) != 30
        or cells.keys() != base.keys()
        or Counter(x["host"] for x in status) != {"a12": 14, "a13": 16}
    ):
        raise ValueError("Incomplete v2 matrix")
    expected = set()
    for k, r in cells.items():
        cell = base[k]
        if (
            r["model"] != OURO26
            or r["method"] != V2_METHOD
            or r["sha"] != SHA
            or r["host"] != cell["host"]
            or r["gpu_uuid"] != cell["gpu_uuid"]
            or r["draft_sha256"] != V2_WEIGHT
            or r["v1_draft_sha256"] != V1_26_WEIGHT
            or r["group"] != "__".join(("main", OURO26, *k))
            or r["status"]
            not in ("waiting_for_v1", "queued", "running", "complete", "failed")
            or bool(r["tail_input_hash"]) != bool(int(cell["tail_rows"]))
        ):
            raise ValueError("Incorrect v2 binding")
        for part, field in (("full", "input_hash"), ("tail", "tail_input_hash")):
            if part == "tail" and not int(cell["tail_rows"]):
                continue
            ref = refs.get((k, part, "ar"))
            if len(r[field]) != 64 or (ref and ref["input_hash"] != r[field]):
                raise ValueError("Incorrect v2 input")
            if r["status"] == "complete":
                if not ref or len(r["source_sha256"]) != 64:
                    raise ValueError("Unsettled source")
                expected.add((k, part))
    for old in parse(previous[STATUS]):
        row = cells[index(old)]
        if any(row[f] != v for f, v in old.items() if f != "status" and v):
            raise ValueError("v2 binding changed")
    if (
        len(summary) != len(expected)
        or {(index(r), r["cohort"]) for r in summary} != expected
    ):
        raise ValueError("Missing or duplicate v2 cohort")
    for old in parse(previous[SUMMARY]):
        if old not in summary:
            raise ValueError("Published v2 measurement changed")
    for r in summary:
        k = index(r)
        ar, v1 = (refs[k, r["cohort"], m] for m in ("ar", V2_METHOD))
        if (
            any(
                r[f] != ar[f] or r[f] != v1[f]
                for f in (
                    "host",
                    "uuid",
                    "model",
                    "batch",
                    "sha",
                    "input_hash",
                    "samples",
                    "prompt_tokens",
                    "clock",
                    "stage",
                )
            )
            or r["method"] != V2_METHOD
            or r["draft_sha256"] != V2_WEIGHT
            or r["v1_draft_sha256"] != V1_26_WEIGHT
            or r["clock"] != "http-stream"
            or r["ar_whole_decode_tok_s"] != ar["whole_decode_tok_s"]
            or any(
                r["v1_" + f] != v1[f]
                for f in (
                    "whole_decode_tok_s",
                    "speedup_over_ar",
                    "accept_length",
                    "accept_rate",
                )
            )
        ):
            raise ValueError("Wrong AR or v1 comparison")
        for value, num, den in (
            ("whole_decode_tok_s", "whole_decode_tokens", "decode_s"),
            ("speedup_over_ar", "whole_decode_tok_s", "ar_whole_decode_tok_s"),
            ("speedup_over_v1", "whole_decode_tok_s", "v1_whole_decode_tok_s"),
            ("accept_length", "decode_tokens", "active_row_cycles"),
            ("accept_rate", "accepted_draft_tokens", "verified_draft_tokens"),
        ):
            if not math.isclose(
                float(r[value]), float(r[num]) / float(r[den]), rel_tol=1e-10
            ):
                raise ValueError("Incorrect v2 metric " + value)
    return files


def render(files, *, remote=False):
    status, rows = (parse(files[k]) for k in FILES)
    count = Counter(r["status"] for r in status)
    loc = FILES if remote else {k: k for k in FILES}
    state = (
        f"Ouro-2.6B-Thinking v2 LCSH 完成 {count['complete']}/30 组，"
        f"{count['running']} 组持有任务锁，{count['queued']} 组等待原卡，"
        f"{count['waiting_for_v1']} 组等待原组结算，{count['failed']} 组失败。"
        f"已单列 {sum(r['cohort'] == 'tail' for r in rows)}/8 个尾批。"
    )
    text = [
        START,
        "## Ouro-2.6B-Thinking 的 LCSH 同卡对照",
        "",
        state,
        "",
        f"v2 为 100k on-policy 训练 3 轮的第 4,689 步，权重 SHA256 为 `{V2_WEIGHT}`。v1 为 `{V1_26_WEIGHT}`。",
        f"仅追加 LCSH。原主表保留 720 点。见[原卡与进度]({loc[STATUS]})和[逐组对照]({loc[SUMMARY]})。",
        f"原始结果保存在 `/homes/ruoxi07/local/lcs/data_for_paper/{SHA}/{V2_SEGMENT}/`。",
        "",
    ]
    if rows:
        text.extend(
            [
                "两版均用相同输入、同机同 UUID 的 AR 和 http-stream 整批吞吐计算倍率。尾批独立计算。接受长度为解码 token 数除以活跃行周期。",
                "",
                "|数据集|申请 B|模式|批次与实测 B|原卡|AR tok/s|v1 tok/s|v2 tok/s|v1 / AR|v2 / AR|v1 接受长度|v2 接受长度|",
                "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            text.append(
                f"|{r['dataset']}|{r['requested_batch']}|{r['mode']}|{r['cohort']} {r['batch']}|{r['host']} · {r['uuid'][4:12]}|"
                + "|".join(
                    f"{float(r[c]):.3f}"
                    for c in (
                        "ar_whole_decode_tok_s",
                        "v1_whole_decode_tok_s",
                        "whole_decode_tok_s",
                        "v1_speedup_over_ar",
                        "speedup_over_ar",
                        "v1_accept_length",
                        "accept_length",
                    )
                )
                + "|"
            )
        text.append("")
    return "\n".join([*text, END]), state


def merge(md, files):
    block, state = render(files)
    if START in md:
        return md[: md.index(START)] + block + md[md.index(END) + len(END) :], state
    return md.replace("## 正式队列", block + "\n\n## 正式队列", 1), state
