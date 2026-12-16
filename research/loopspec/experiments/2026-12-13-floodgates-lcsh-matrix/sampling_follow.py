"""Publish validated Sampling snapshots on the existing X5 multiplexed channel."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import re
import sys
import time

import paper_follow as p
from paper_follow import require, parse, group, key, DIR, PAPER, SHA, v2
from paper_schema import OURO26, V2_METHOD, V2_WEIGHT, V1_26_WEIGHT, V2_SEGMENT

ENGINE = "38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e"
BASE = PAPER.parent / ENGINE
STATUS = "sampling-status-" + ENGINE[:9] + ".csv"
SUMMARY = "sampling-summary-" + ENGINE[:9] + ".csv"
FILES = {STATUS: "sampling-status.csv", SUMMARY: "sampling-summary.csv"}
START = "<!-- sampling-retest -->"
END = "<!-- /sampling-retest -->"


def local_files():
    return {
        name: (DIR / name).read_text() if (DIR / name).exists() else ""
        for name in (*p.NAMES, *FILES)
    }


def check_pair(r, ar, history):
    require(r["clock"] == "http-stream" and r["stage"] == "main", "wrong clock")
    for field, n, d in (
        ("whole_decode_tok_s", "whole_decode_tokens", "decode_s"),
        ("live_B_tok_s", "live_B_tokens", "live_B_seconds"),
        ("accept_length", "decode_tokens", "active_row_cycles"),
        ("emit_per_row", "decode_tokens", "active_row_cycles"),
        ("accept_rate", "accepted_draft_tokens", "verified_draft_tokens"),
    ):
        if not float(r[d]) and field in ("accept_rate", "live_B_tok_s"):
            require(r[field] == "" and float(r[n]) == 0, "invalid zero denominator")
        else:
            require(
                math.isclose(float(r[field]), float(r[n]) / float(r[d]), rel_tol=1e-10),
                "changed counts",
            )
    if ar is None:
        require(
            not any(
                r[k]
                for k in (
                    "ar_sha",
                    "speedup_over_ar",
                    "ar_whole_decode_tok_s",
                    "old_sha",
                    "new_over_old",
                )
            )
            and r["cohort"] == "tail",
            "missing AR",
        )
        return
    for old in (ar, history):
        if old:
            require(
                old["sha"] == SHA
                and all(
                    old[k] == r[k]
                    for k in (
                        "batch",
                        "clock",
                        "input_hash",
                        "host",
                        "uuid",
                        "samples",
                        "prompt_tokens",
                    )
                ),
                "wrong pair",
            )
    speed = float(r["whole_decode_tok_s"])
    base = float(ar["whole_decode_tok_s"])
    require(
        r["ar_sha"] == SHA
        and float(r["ar_whole_decode_tok_s"]) == base
        and math.isclose(float(r["speedup_over_ar"]), speed / base, rel_tol=1e-10),
        "wrong speedup",
    )
    if history:
        old = float(history["whole_decode_tok_s"])
        require(
            r["old_sha"] == SHA
            and r["old_draft_sha256"]
            == (V1_26_WEIGHT if r["method"] == V2_METHOD else "")
            and all(
                float(r["old_" + k]) == float(history[k])
                for k in ("whole_decode_tok_s", "accept_length", "accept_rate")
            )
            and math.isclose(float(r["old_speedup_over_ar"]), old / base, rel_tol=1e-10)
            and math.isclose(float(r["new_over_old"]), speed / old, rel_tol=1e-10),
            "invalid historical evidence",
        )
    else:
        require(
            not r["old_sha"] and not r["new_over_old"], "invented previous measurement"
        )


def expected(ledger):
    result = {}
    for row in ledger:
        if row["decoding_mode"] != "sampling":
            continue
        for method in ["lcs", V2_METHOD] if row["model"] == OURO26 else ["lcs"]:
            for part in ["full", "tail"] if int(row["tail_rows"]) else ["full"]:
                result[(*group(row), part, method)] = row
    return result


def validate(files, ledger, archive, previous):
    tasks = expected(ledger)
    cells = parse(files[STATUS])
    require(
        len(tasks) == len(cells) == 95 and set(tasks) == {key(r) for r in cells},
        "bad matrix",
    )
    bykey = {key(r): r for r in archive}
    main = parse(files[SUMMARY])
    rows = {key(r): r for r in main}
    settled = {
        key(r) for r in cells if r["status"] in ("complete", "measured_without_ar")
    }
    require(len(rows) == len(main) and rows.keys() == settled, "inconsistent snapshot")
    for old in parse(previous[SUMMARY]):
        require(old == rows.get(key(old)), "previous measurement changed")
    for r in cells:
        item = key(r)
        mapping = tasks[item]
        ar = bykey.get((*item[:-1], "ar"))
        tail = r["cohort"] == "tail"
        number = 1 if tail else int(mapping["full_batches"])
        require(
            r["source_sha"] == SHA
            and r["sha"] == ENGINE
            and r["draft_sha256"] == (V2_WEIGHT if r["method"] == V2_METHOD else "")
            and r["host"] == mapping["host"]
            and r["uuid"] == mapping["gpu_uuid"]
            and r["batch"] == mapping["tail_rows" if tail else "batch"]
            and r["status"]
            in {
                "ready",
                "running",
                "complete",
                "await_ar",
                "failed",
                "measured_without_ar",
            }
            and re.fullmatch("[0-9a-f]{64}", r["input_hash"])
            and (ar is None or ar["input_hash"] == r["input_hash"])
            and 0
            <= int(r["requests"])
            <= int(r["total_requests"])
            == number * int(mapping["turns"]),
            "version, binding or input drift",
        )
        if item in rows:
            row = rows[item]
            require(
                (ar is not None) == (r["status"] == "complete")
                and r["requests"] == r["total_requests"]
                and int(row["samples"]) == int(r["requests"]) * int(r["batch"])
                and all(
                    row[k] == r[k]
                    for k in (
                        "sha",
                        "host",
                        "uuid",
                        "batch",
                        "draft_sha256",
                        "input_hash",
                    )
                ),
                "incomplete cohort",
            )
            check_pair(row, ar, bykey.get(item))
    return cells, main


def v2_coverage(legacy, states):
    """Count completed groups only. Each input has already passed its own AR checks."""
    greedy = [r for r in legacy if r["decoding_mode"] == "greedy"]
    sampling = [r for r in legacy if r["decoding_mode"] == "sampling"]
    require(
        len(greedy) == len(sampling) == 15
        and len({v2.index(r) for r in legacy}) == len(legacy) == 30
        and all(
            r["model"] == OURO26
            and r["method"] == V2_METHOD
            and r["sha"] == SHA
            and r["draft_sha256"] == V2_WEIGHT
            for r in legacy
        ),
        "invalid v2 legacy coverage",
    )
    expected = {}
    for r in sampling:
        for part, field in (("full", "input_hash"), ("tail", "tail_input_hash")):
            if part == "tail" and not r[field]:
                continue
            expected[v2.index(r), part] = (r["host"], r["gpu_uuid"], r[field])
    parts = defaultdict(list)
    for r in states:
        if r["method"] != V2_METHOD:
            continue
        idx = v2.index(r)
        require(
            r["model"] == OURO26
            and r["sha"] == ENGINE
            and r["source_sha"] == SHA
            and r["draft_sha256"] == V2_WEIGHT
            and expected.pop((idx, r["cohort"]), None)
            == (r["host"], r["uuid"], r["input_hash"]),
            "v2 cohort or binding changed",
        )
        parts[idx].append(r["status"] == "complete")
    require(not expected and len(parts) == 15, "missing v2 cohort")
    g = sum(r["status"] == "complete" for r in greedy)
    s = sum(all(done) for done in parts.values())
    return (
        f"Ouro-2.6B v2 LCSH 已配齐 {g + s}/30 组。Greedy 为 {g}/15（`{SHA[:9]}`），"
        f"Sampling 为 {s}/15（`{ENGINE[:9]}`）。仅合计覆盖数，吞吐和倍率分版本报告。"
        "下方旧版 30 组账本中的 Sampling 已暂停。"
    )


def render(md, states, rows, when, *, coverage=""):
    groups = defaultdict(list)
    for r in states:
        groups[(*group(r), r["method"])].append(r["status"])
    complete = Counter(
        k[-1] for k, v in groups.items() if all(s == "complete" for s in v)
    )
    covered = sum(
        all(s in ("complete", "measured_without_ar") for s in v)
        for v in groups.values()
    )
    count = Counter(r["status"] for r in states)
    state = (
        f"{when} 北京时间，重测已测完 {covered}/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 {complete['lcs']}/60，Ouro-2.6B v2 LCSH 有 {complete[V2_METHOD]}/15。"
        f"按整批和尾批分开计，{count['running']} 个在跑，{count['ready']} 个待派，{count['complete']} 个已配对，"
        f"{count['measured_without_ar']} 个已测但缺 AR，{count['await_ar']} 个等待原 AR，{count['failed']} 个出错。"
    )
    text = [
        START,
        "## Sampling 重测进度",
        "",
        state,
        "",
        *([coverage, ""] if coverage else []),
        f"见[批次与原卡]({STATUS})、[分批实测与同卡对照]({SUMMARY})。原始数据位于 `{BASE}/`。",
        "缺 AR 不报倍率，尾批单列。旧版本表格中的 Sampling 等待项已暂停。Ouro-1.4B 暂不重测 LCSH，Ouro-2.6B 仅测 v2 LCSH 和 LCS。",
        "",
    ]
    if rows:
        text += [
            "|模型|数据集|申请 B|批次|方法|卡号 UUID 前缀|AR|旧 tok/s|新 tok/s|新 / AR|旧接受长度|新接受长度|",
            "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            text.append(
                p.line(
                    r["model"],
                    r["dataset"],
                    r["requested_batch"],
                    r["cohort"],
                    r["method"],
                    r["host"] + " " + r["uuid"][4:12],
                    *(
                        f"{float(r[k]):.3f}" if r[k] else "—"
                        for k in (
                            "ar_whole_decode_tok_s",
                            "old_whole_decode_tok_s",
                            "whole_decode_tok_s",
                            "speedup_over_ar",
                            "old_accept_length",
                            "accept_length",
                        )
                    ),
                )
            )
    text.append(END)
    first, rest = md.split(START)
    _, last = rest.split(END)
    return first + "\n".join(text) + last, state


def collect():
    require(
        p.HOST == "a12"
        and BASE.resolve() == BASE
        and p.read(BASE / "sampling-approval.json")["env"]["sha"] == ENGINE,
        "unapproved source",
    )
    frame = p.read(PAPER / "progress.json")
    frame["survey"] = p.telemetry(time.time())
    frame["ouro26"] = p.read(PAPER / V2_SEGMENT / "progress.json")
    data = {k: (BASE / v).read_text() for k, v in FILES.items()}
    frame["sampling"] = dict(
        files=data,
        sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in data.items()},
        time=(BASE / FILES[SUMMARY]).stat().st_mtime,
    )
    return frame


def send(once):
    last = None
    at = 0
    while True:
        frame = collect()
        block = frame["sampling"]
        _, old, _ = p.unpack(frame)
        changes = (
            block["sha256"][SUMMARY],
            old[p.METHODS],
            frame["ouro26"]["files"][v2.SUMMARY],
            tuple(r["status"] == "failed" for r in parse(block["files"][STATUS])),
        )
        if changes != last or time.time() - at >= 1200:
            print(json.dumps(frame, allow_nan=False), flush=True)
            last = changes
            at = time.time()
        if once:
            return
        time.sleep(20)


def receive(frame, prior):
    info, files, survey = p.unpack(frame)
    old = {k: prior[v] for k, v in p.FILES.items()}
    ledger, main, full = p.verify(info, files, old)
    extra = v2.validate(frame["ouro26"], ledger, main, prior)
    block = frame["sampling"]
    delta = block["files"]
    require(
        set(delta) == set(FILES)
        and all(
            hashlib.sha256(v.encode()).hexdigest() == block["sha256"][k]
            for k, v in delta.items()
        )
        and -15 <= survey["time"] - block["time"] < 180,
        "mixed or stale packets",
    )
    states, rows = validate(delta, ledger, parse(files[p.METHODS]), prior)
    md, note = p.render(
        info, survey, ledger, main, full, old, files, prior["RESULTS.md"]
    )
    md, greedy = v2.merge(md, extra)
    coverage = v2_coverage(parse(extra[v2.STATUS]), states)
    md, state = render(md, states, rows, p.stamp(block["time"]), coverage=coverage)
    note += f"- {coverage}\n"
    note += f"- {greedy}旧运行时仅续跑 Greedy。\n- {state} 新运行时 `{ENGINE}`，重测汇总 SHA256 `{block['sha256'][SUMMARY]}`。\n"
    print(coverage, state, flush=True)
    return {
        **{p.FILES[k]: v for k, v in files.items()},
        **extra,
        **delta,
        "RESULTS.md": md,
        "record.md": prior["record.md"] + note,
    }


def main():
    args = argparse.ArgumentParser()
    actions = args.add_mutually_exclusive_group()
    actions.add_argument("--send", action="store_true")
    actions.add_argument("--publish", action="store_true")
    actions.add_argument("--initial", action="store_true")
    args.add_argument("--once", action="store_true")
    opt = args.parse_args()
    if opt.send:
        send(opt.once)
    else:
        for line in sys.stdin:
            prior = local_files()
            try:
                contents = receive(json.loads(line), prior)
            except ValueError as exc:
                if opt.once or str(exc) != "inconsistent snapshot":
                    raise
                print("waiting for both CSVs", flush=True)
                continue
            if opt.initial:
                require(
                    opt.once and not prior[STATUS] and not prior[SUMMARY],
                    "initial files already present",
                )
                for name, value in contents.items():
                    if prior[name] != value:
                        (DIR / name).write_text(value)
            elif opt.publish and any(
                prior[n] != contents[n] for n in (*p.FILES.values(), *FILES, *v2.FILES)
            ):
                p.publish(contents, prior, sampling=True)
            if opt.once:
                break
        else:
            raise RuntimeError("summary channel closed")


if __name__ == "__main__":
    main()
