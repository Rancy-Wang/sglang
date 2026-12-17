"""Stream verified paper summaries over an existing SSH channel. No GPU actions."""

import argparse
import base64
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from paper_progress import progress_rows
import paper_v2_report as v2
from paper_schema import (
    V2_SEGMENT,
    OURO14,
    POINTS,
    BASE_METHODS,
    METHODS as V1_METHODS,
    V1_LABEL,
    WEIGHT,
)
from watch_claims import A10_CARDS, HOST, PAPER, PAPER_HOSTS, SHA, approved_device, read

DIR = Path(__file__).resolve().parent
REPO = DIR.parents[3]
REF = "refs/heads/loopspec-test"
ORIGIN = "git@github.com:Rancy-Wang/sglang.git"
MATRIX = "matrix-status.csv"
MAIN = "summary.csv"
METHODS = "completed-methods.csv"
FILES = {
    MATRIX: MATRIX,
    MAIN: "main-summary-f4df24412.csv",
    METHODS: "completed-methods-f4df24412.csv",
}
NAMES = (*FILES.values(), "RESULTS.md", "record.md", *v2.FILES)
TITLES = {
    "ar": "AR",
    "loopspec": "LoopSpec",
    "lcs": "LCS",
    "fg-fixed": "FG Fixed",
    "fg-cost": "FG Cost",
    "dflash2": "Pure DFlash2",
    "lcsh-dflash2": "LCSH",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def idle_candidates(state, monitor):
    # Older controller receipts also list devices with 5–32 MiB as idle.
    return {
        u
        for u in set(state["idle"]) - set(monitor["blocked"])
        if 0 <= state["gpus"][u]["memory"] <= 4 and state["gpus"][u]["util"] == 0
    }


def telemetry(now):
    """Only aggregate counts leave NFS. Never ship raw requests or process lists."""
    result = {}
    for host in PAPER_HOSTS:
        if host == "a10" and not (PAPER / "watch-a10").is_dir():
            continue
        monitor = read(PAPER / f"pmon-{host}.json")
        log = (PAPER / f"controller-{host}.log").read_text().splitlines()
        guard = (PAPER / f"guard-{host}.log").read_text().splitlines()
        tick = next(int(s.split()[0]) for s in reversed(log) if s[:1].isdigit())
        pair = read(PAPER / "polls" / str(tick // 360) / f"{tick}-{host}-paired.json")
        require(
            {s["host"] for s in pair} == ({"a10"} if host == "a10" else {"a12", "a13"})
            and len(pair) == (1 if host == "a10" else 2)
            and all(len(s["gpus"]) == 8 for s in pair),
            "missing pair",
        )
        state = next(r for r in pair if r["host"] == host)
        if host == "a13" and (PAPER / "quick-a13.log").is_file():
            log.extend((PAPER / "quick-a13.log").read_text().splitlines())
            guard.extend((PAPER / "guard-quick-a13.log").read_text().splitlines())
        require(not monitor["error"] and monitor["host"] == host, "pmon unavailable")
        free = idle_candidates(state, monitor)
        reaped = (PAPER / f"reap-{host}.log").read_text().count("execute True")
        if host == "a10" and (PAPER / "extra-a10" / "last-a10").is_file():
            more = (PAPER / "controller-extra-a10.log").read_text().splitlines()
            t = next(
                (int(s.split()[0]) for s in reversed(more) if s[:1].isdigit()), None
            )
            if t is not None:
                proof = (
                    PAPER
                    / "extra-a10"
                    / "polls"
                    / str(t // 360)
                    / f"{t}-a10-paired.json"
                )
                (extra,) = read(proof)
                check = read(PAPER / "pmon-extra-a10.json")
                require(
                    extra["host"] == check["host"] == host
                    and len(extra["gpus"]) == 8
                    and all(
                        extra["gpus"][u]["index"] == i for i, u in enumerate(A10_CARDS)
                    )
                    and set(extra["idle"]) <= set(A10_CARDS[4:])
                    and not check["error"]
                    and -5 <= now - check["time"] < 15
                    and -5 <= now - extra["time"] < 60,
                    "invalid A10 extra inventory",
                )
                free.update(idle_candidates(extra, check))
                log.extend(more)
                guard.extend((PAPER / "guard-extra-a10.log").read_text().splitlines())
                reaped += (
                    (PAPER / "reap-extra-a10.log").read_text().count("execute True")
                )
        result[host] = {
            "tick": tick,
            "census": state["time"],
            "pmon": monitor["time"],
            "idle": len(free),
            "dispatch": sum(s.startswith("dispatch ") for s in log),
            "yield": sum(s.startswith("contested ") for s in guard),
            "retry": sum(s.startswith("rearm ") and s.endswith(" 0") for s in guard),
            "reap": reaped,
        }
    return {"time": now, "hosts": result}


def change_key(files):
    """Short leases fluctuate when other work arrives. Never coalesce results."""
    if v2.STATUS not in files:
        return files
    return {**files, v2.STATUS: files[v2.STATUS].replace(",running\n", ",queued\n")}


def send(once):
    require(
        HOST == "a12"
        and PAPER.resolve() == PAPER
        and read(PAPER / "approval.json")["env"]["sha"] == SHA,
        "wrong source",
    )
    previous = last_files = None
    last_sent = 0
    while True:
        path = PAPER / V2_SEGMENT / "progress.json"
        version = read(path) if path.is_file() else None
        frame = read(PAPER / "progress.json")
        signature = (frame["sha256"], version and version["sha256"])
        if signature != previous:
            frame["survey"] = telemetry(time.time())
            # The packet digest includes the scan time. Validate every new
            # packet, but avoid queuing identical CSVs on the shared X5 link.
            info, files, _ = unpack(frame)
            if version:
                frame["ouro26"] = version
                files = {**files, **version["files"]}
            if (
                change_key(files) != change_key(last_files or {})
                or (files != last_files and info["time"] - last_sent >= 300)
                or info["time"] - last_sent >= 3600
                or info["groups"].get("complete") == 120
            ):
                print(json.dumps(frame, allow_nan=False), flush=True)
                last_files = files
                last_sent = info["time"]
            previous = signature
        if once or frame["groups"].get("complete") == 120:
            break
        require(
            all((PAPER / ("watch-" + h)).is_dir() for h in ("a12", "a13")),
            "controller stopped",
        )
        time.sleep(10)


def unpack(frame):
    packed = base64.b64decode(frame["payload"], validate=True)
    require(hashlib.sha256(packed).hexdigest() == frame["sha256"], "broken packet")
    body = json.loads(zlib.decompress(packed))
    info, files = body["info"], body["files"]
    require(
        info["sha"] == SHA and set(files) == set(FILES), "unexpected version or files"
    )
    require(all(frame[k] == v for k, v in info.items()), "changed metadata")
    sample = frame["survey"]
    expected = (
        set(PAPER_HOSTS)
        if any(r["host"] == "a10" for r in parse(files[MATRIX]))
        else {"a12", "a13"}
    )
    require(expected <= set(sample["hosts"]) <= set(PAPER_HOSTS), "missing host")
    for state in sample["hosts"].values():
        require(
            all(type(v) in (float, int) and math.isfinite(v) for v in state.values()),
            "bad telemetry",
        )
        if info["groups"].get("complete") != 120:
            require(
                -5 <= sample["time"] - state["census"] < 60
                and -5 <= sample["time"] - state["pmon"] < 15,
                "stale monitor",
            )
    require(-5 <= sample["time"] - info["time"] < 240, "stale summary")
    return info, files, sample


def parse(text):
    return list(csv.DictReader(io.StringIO(text)))


def group(r):
    if "decoding_mode" in r:
        return r["model"], r["dataset"], r["batch"], r["decoding_mode"]
    return r["model"], r["dataset"], r["requested_batch"], r["mode"]


def key(r):
    return (*group(r), r["cohort"], r["method"])


def check_ledger(old, new):
    rows = {group(r): r for r in new}
    require(
        len(rows) == len(new) == len(old) == 120
        and sum(len(x["methods"].split("|")) for x in new) == POINTS
        and sum(x["model"] == OURO14 for x in new) == 30,
        "wrong matrix",
    )
    for r in old:
        n = rows[group(r)]
        migrating = r["model"] == OURO14 and r["methods"] == "|".join(BASE_METHODS)
        if r["model"] == OURO14:
            require(
                n["methods"] == "|".join(BASE_METHODS + V1_METHODS)
                and n["dflash2"] == V1_LABEL,
                "wrong seven-method contract",
            )
        if migrating:
            r = dict(r, methods=n["methods"], dflash2=V1_LABEL)
        require(
            n["status"] in {"queued", "running", "failed", "complete"}, "unreviewed row"
        )
        require(
            all(
                n[k] == v
                for k, v in r.items()
                if k not in ("host", "gpu_uuid", "status")
            ),
            "matrix changed",
        )
        if r["host"]:
            require(
                (r["host"], r["gpu_uuid"]) == (n["host"], n["gpu_uuid"]), "moved group"
            )
        if r["status"] == "complete":
            require(
                n["status"] == "complete"
                or (migrating and n["status"] in ("running", "failed")),
                "lost settlement",
            )
        if n["status"] != "queued":
            require(
                approved_device(n["host"], n["gpu_uuid"]),
                "bad device",
            )
        else:
            require(not n["host"] and not n["gpu_uuid"], "queued but bound")
    return rows


def check_live_interval(row):
    """No overlapping decode interval exists when a stream stops at TTFT."""
    seconds = float(row["live_B_seconds"])
    tokens = int(row["live_B_tokens"])
    rate = row["live_B_tok_s"]
    require(
        math.isfinite(seconds) and seconds >= 0 and tokens >= 0, "bad live interval"
    )
    if not seconds:
        require(
            tokens == 0 and rate == "", "unexpected throughput without a live interval"
        )
    else:
        require(
            math.isclose(float(rate), tokens / seconds, rel_tol=1e-10), "live_B_tok_s"
        )


def verify(info, files, old):
    ledger, main, methods = (parse(files[f]) for f in (MATRIX, MAIN, METHODS))
    cells = check_ledger(parse(old[MATRIX]), ledger)
    require(info.get("total_points") == POINTS, "stale five-method snapshot")
    by_key = {key(r): r for r in methods}
    require(
        len(by_key) == len(methods) == info["cohorts"] and len(main) == info["summary"],
        "row count",
    )
    require(Counter(r["status"] for r in ledger) == info["groups"], "group count")
    # No migration can retract previously verified observations. This includes
    # full batches whose tail has not yet finished, and both v1 cohorts.
    preserved = parse(old[METHODS]) + parse(
        (DIR / "ouro14-dflash2-summary-f4df24412.csv").read_text()
    )
    for r in preserved:
        require(
            key(r) in by_key
            and all(by_key[key(r)][k] == v for k, v in r.items() if k != "status"),
            "published values changed",
        )
    observed = defaultdict(list)
    for row in methods:
        require(
            row["stage"] == "main" and row["method"] in TITLES, "unrecognized method"
        )
        ar = by_key[(*group(row), row["cohort"], "ar")]
        if row["model"] == OURO14 and row["method"] in V1_METHODS:
            require(
                row.get("draft_sha256") == WEIGHT
                and row["ar_whole_decode_tok_s"] == ar["whole_decode_tok_s"]
                and row["prompt_tokens"] == ar["prompt_tokens"],
                "unpaired v1 checkpoint",
            )
        require(
            row["input_hash"] == ar["input_hash"] and len(row["input_hash"]) == 64,
            "unpaired prompts",
        )
        require(
            all(
                float(row[k]) > 0
                for k in ("prefill_s", "decode_s", "e2e_s", "active_row_cycles")
            ),
            "timing",
        )
        check_live_interval(row)
        for field, n, d in (
            ("whole_decode_tok_s", "whole_decode_tokens", "decode_s"),
            ("unaligned_decode_tok_s", "decode_tokens", "unaligned_decode_s"),
            ("accept_length", "decode_tokens", "active_row_cycles"),
            ("emit_per_row", "decode_tokens", "active_row_cycles"),
            ("accept_rate", "accepted_draft_tokens", "verified_draft_tokens"),
        ):
            if field == "accept_rate" and not row[field] and not int(row[d] or "0"):
                continue
            require(
                math.isclose(
                    float(row[field]), float(row[n]) / float(row[d]), rel_tol=1e-10
                ),
                field,
            )
        require(
            math.isclose(
                float(row["speedup_over_ar"]),
                float(row["whole_decode_tok_s"]) / float(ar["whole_decode_tok_s"]),
                rel_tol=1e-10,
            ),
            "speedup",
        )
        observed[group(row)].append(
            {**row, **{k: int(row[k]) for k in ("batch", "requested_batch", "samples")}}
        )
    require(set(observed) <= set(cells), "unknown group")
    full = []
    expected = set()
    for g, cell in cells.items():
        typed = {
            **cell,
            **{
                k: int(cell[k]) for k in ("batch", "full_batches", "tail_rows", "turns")
            },
        }
        records = observed[g]
        for raw, r in zip(records, progress_rows(typed, records), strict=True):
            require(raw["status"] == r["status"], "tail progress")
            if r["status"] == "method_complete" and r["cohort"] == "full":
                full.append(r)
        if cell["status"] == "complete":
            expected.update(
                key(by_key[(*g, part, m)])
                for m in cell["methods"].split("|")
                for part in (["full", "tail"] if typed["tail_rows"] else ["full"])
            )
    require(
        len(full) == info["points"]
        and len(main) == len(expected)
        and {key(r) for r in main} == expected,
        "missing settlement",
    )
    for r in main:
        compare = by_key[key(r)]
        require(
            all(compare[k] == r[k] for k in r.keys() & compare.keys()), "summary drift"
        )
    return ledger, main, full


def stamp(t):
    return dt.datetime.fromtimestamp(t, dt.timezone(dt.timedelta(hours=8))).strftime(
        "%m 月 %d 日 %H:%M:%S"
    )


def line(*values):
    return "|" + "|".join(str(v) for v in values) + "|"


def render(info, survey, ledger, main, full, old, files, previous):
    count = Counter(x["status"] for x in ledger)
    settled = {group(x) for x in main}
    fresh = settled - {group(r) for r in parse(old[MAIN])}
    paired = [r for r in main if r["cohort"] == "full"]
    pending = sum(
        r["status"] == "full_complete_tail_pending" for r in parse(files[METHODS])
    )
    state = (
        f"已完成 {count['complete']}/120 组，{count['running']} 组执行中或等待原卡，"
        f"{count['failed']} 组处于中断状态，{count['queued']} 组待领取。"
        f"共 {len(full)}/{POINTS} 个完整方法点，包含结算组的 {len(paired)} 个，另有 {pending} 个方法等待尾批。"
    )
    when = stamp(info["time"])
    v1 = [r for r in full if r["model"] == OURO14 and r["method"] in V1_METHODS]
    joined = sum(g[0] == OURO14 for g in settled)
    v1_state = f"Ouro-1.4B-Thinking 七方法已结算 {joined}/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 {len(v1)}/60 点，均计入上述主表。"
    lines = [
        f"## 正式队列，{when} 北京时间",
        "",
        state,
        "",
        v1_state,
        "",
        (
            f"[已结算主表]({FILES[MAIN]}) 共 {len(main)} 行，[方法进度]({FILES[METHODS]}) 共 {info['cohorts']} 行，含独立尾批。"
            f"[分组账本]({MATRIX}) 按主机、UUID 和输入配对。让卡到原卡恢复排队之间可能短暂出现 failed。"
        ),
        "",
        "### 占卡与重试",
        "",
        (
            f"{stamp(survey['time'])} 读取各机巡检。空闲候选取最近设备采样和 pmon 无占用的交集。"
            "派发、竞争告警、恢复排队和 CPU 清理按事件累计，同一组可能多次重试。"
        ),
        "",
        "|主机|已绑定|已结算|空闲候选|派发|竞争告警|自动恢复成功|CPU 清理|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    observations = []
    for h in survey["hosts"]:
        s = survey["hosts"][h]
        here = [r for r in ledger if r["host"] == h]
        n = sum(r["status"] == "complete" for r in here)
        lines.append(
            line(
                h.upper(),
                len(here),
                n,
                s["idle"],
                s["dispatch"],
                s["yield"],
                s["retry"],
                s["reap"],
            )
        )
        observations.append(
            f"{h.upper()} 绑定 {len(here)} 组，结算 {n} 组，累计派发 {s['dispatch']} 次，竞争告警 {s['yield']} 次，自动恢复 {s['retry']} 次"
        )
    lines += [
        "",
        (
            "12 月 17 日 11:34 起，派工要求显存不超过 4 MiB、利用率 0%、无计算进程且 pmon 无占用。此前 32 MiB 口径的实测和准入记录保留。"
            "A12 和 A13 保留原 10 秒配对检查，另设约 2 秒的双机检查，供 A13 快速派发未启动组。A10 独立检查八卡，12 月 15 日获准追加 4–7 号卡，两个控制器分别管理 0–3 和 4–7 号卡。A12 在 12 月 14 日 14:07 有外部作业进入，曾另行核验两组并手动恢复排队。"
            "部分方法曾在让卡前数秒写入批次，边界时间见 [实验记录](record.md)。"
        ),
        "",
        "### 已结算组的整批吞吐",
        "",
        "每行只比较请求批量的 whole_decode_tok_s，倍率以同行同卡 AR 为准。单位为 tok/s。",
        "",
        line(
            "模型",
            "数据集",
            "B",
            "模式",
            "机器 · UUID",
            *TITLES.values(),
            "最快方法",
            "同卡倍率",
        ),
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    winners = []
    for cell in ledger:
        g = group(cell)
        if g not in settled:
            continue
        rates = {r["method"]: r for r in paired if group(r) == g}
        best = max(rates.values(), key=lambda r: float(r["whole_decode_tok_s"]))
        speed = f"{float(best['speedup_over_ar']):.2f}×"
        rates_text = {
            m: f"{float(r['whole_decode_tok_s']):.2f}" for m, r in rates.items()
        }
        label = TITLES[best["method"]]
        unit = cell["host"] + " · " + cell["gpu_uuid"][4:12]
        lines.append(
            line(*g, unit, *(rates_text.get(m, "—") for m in TITLES), label, speed)
        )
        if g in fresh:
            winners.append(
                f"{g[0]} {g[1]} B={g[2]} {g[3]}（{unit}）最快 {label} {rates_text[best['method']]} tok/s，{speed}"
            )
    lines += [
        "",
        "### 完整方法点",
        "",
        (
            "每个方法点覆盖全部原题和轮次。此处只列完整方法点的 full 数据，CSV 另列尾批、耗时与计数。"
            "活跃吞吐仅统计全部行同时解码时段。没有共同解码时段时，活跃时长与计数均为零，吞吐在 CSV 留空，表中以 — 表示。接受长度按 decode_tokens / active_row_cycles 计算，"
            "与 emit_per_row 一致。LoopSpec 可能推进但不提交 token，长度可小于 1。"
        ),
        "",
        "|模型|数据集|B|模式|方法|机器 · UUID|整批请求数|整批 tok/s|活跃 tok/s|接受长度|接受率 %|同卡倍率|",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in full:
        pct = f"{float(r['accept_rate']) * 100:.2f}" if r["accept_rate"] else "—"
        lines.append(
            line(
                *group(r),
                TITLES[r["method"]],
                r["host"] + " · " + r["uuid"][4:12],
                r["samples"],
                *(
                    f"{float(r[k]):.2f}" if r[k] else "—"
                    for k in ("whole_decode_tok_s", "live_B_tok_s", "accept_length")
                ),
                pct,
                f"{float(r['speedup_over_ar']):.2f}",
            )
        )
    lines += [
        "",
        f"正式数据位于 A10、A12、A13 共享的 `{PAPER}`。原始 JSON、任务日志和中断记录均保留在 NFS。",
        "",
    ]
    begin, end = previous.index("## 正式队列，"), previous.index("## 封版冒烟，")
    require(begin < end, "report headings")
    note = [
        f"\n### Stage 2 主表快照，{when} 北京时间",
        "",
        "- " + state,
        "- " + v1_state,
        "- " + "。".join(observations) + "。",
    ]
    if winners:
        note.append("- 新结算组按同卡整批吞吐比较。" + "。".join(winners) + "。")
    signatures = "，".join(
        f"{n} `{hashlib.sha256(files[n].encode()).hexdigest()}`" for n in FILES
    )
    note.append(
        f"- 沿用 {SHA[:9]}，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 {signatures}。"
    )
    prefix = previous[:begin]
    if "**Ouro-1.4B-Thinking 补测**" in prefix:
        prefix = (
            prefix[: prefix.index("**Ouro-1.4B-Thinking 补测**")]
            + (
                f"**Ouro-1.4B-Thinking 已并入七方法主表。** Pure DFlash2 与 LCSH 使用初版 v1（1 epoch，13,961 步），权重 SHA256 为 `{WEIGHT}`。"
                "独立阶段的 [v1 测量](ouro14-dflash2-summary-f4df24412.csv) 和 [原组绑定](ouro14-base-eligibility-f4df24412.csv) 留作追溯。"
                "后续进度统一列在主表，两项均复用原卡 AR、输入及尾批。\n\n"
            )
            + prefix[prefix.index("**Stage 2 已于") :]
        )
        prefix = prefix.replace(
            "未按完整组结算。",
            "未按完整组结算。维持 0.88，保留 OOM，不自动重试这两点。",
        )
    suffix = previous[end:].replace(
        "共 660 个模型、数据集", f"共 {POINTS} 个模型、数据集"
    )
    return prefix + "\n".join(lines) + "\n" + suffix, "\n".join(note) + "\n"


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        text=True,
        cwd=REPO,
        timeout=90,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    ).strip()


def safe_head():
    require(git("symbolic-ref", "HEAD") == REF, "wrong branch")
    require(
        git("remote", "get-url", "origin")
        == git("remote", "get-url", "--push", "--all", "origin")
        == ORIGIN,
        "wrong remote",
    )
    require(not git("status", "--porcelain", "-uno"), "pending tracked changes")
    head = git("rev-parse", "HEAD")
    require(git("ls-remote", "origin", REF).split() == [head, REF], "branch advanced")
    return head


def publish(contents, prior, *, sampling=False, repair=False):
    names = NAMES
    if repair:
        from paper_repair_follow import PUBLISHED

        require(not sampling, "conflicting publishers")
        names = PUBLISHED
    if sampling:
        from sampling_follow import STATUS, SUMMARY

        names = (*NAMES, STATUS, SUMMARY)
    paths = [str((DIR / n).relative_to(REPO)) for n in names]
    require(set(contents) == set(names) == set(prior), "files outside allowlist")
    head = safe_head()
    for name in names:
        p = DIR / name
        require(
            p.is_file() and p.resolve() == p and p.read_text() == prior[name],
            "concurrent edit",
        )
    touched = {
        path
        for name, path in zip(names, paths, strict=True)
        if contents[name] != prior[name]
    }
    require(touched, "no changes")
    for name in names:
        if prior[name] != contents[name]:
            (DIR / name).write_text(contents[name])
    require(
        git("symbolic-ref", "HEAD") == REF and git("rev-parse", "HEAD") == head,
        "branch changed",
    )
    require(
        set(git("diff", "--name-only", "HEAD").splitlines()) == touched,
        "unexpected paths",
    )
    git("diff", "--check", "HEAD", "--", *paths)
    git(
        "commit",
        "--only",
        "-m",
        "Sync verified Stage 2 paper results and host progress",
        "--",
        *paths,
    )
    commit = git("rev-parse", "HEAD")
    require(
        git("rev-parse", commit + "^") == head and git("symbolic-ref", "HEAD") == REF,
        "unexpected history",
    )
    require(
        set(git("diff", "--name-only", head, commit).splitlines()) == touched,
        "unexpected commit",
    )
    for name, path in zip(names, paths, strict=True):
        require(
            git("rev-parse", commit + ":" + path) == git("hash-object", "--", path)
            and (DIR / name).read_text() == contents[name],
            "file content changed",
        )
    require(
        git("remote", "get-url", "--push", "--all", "origin") == ORIGIN
        and git("symbolic-ref", "HEAD") == REF,
        "target changed",
    )
    git("push", "origin", commit + ":" + REF)
    require(
        git("ls-remote", "origin", REF).split() == [commit, REF], "push not confirmed"
    )
    print("published", commit, flush=True)


def receive(pushing):
    last = 0
    for raw in sys.stdin:
        frame = json.loads(raw)
        info, files, survey = unpack(frame)
        prior = {n: (DIR / n).read_text() for n in NAMES}
        old = {k: prior[v] for k, v in FILES.items()}
        ledger, main, full = verify(info, files, old)
        extra = {k: prior[k] for k in v2.FILES}
        if "ouro26" in frame:
            extra = v2.validate(frame["ouro26"], ledger, main, prior)
        changed = any(prior[k] != data for k, data in extra.items())
        print(
            stamp(info["time"]),
            info["groups"],
            "points",
            len(full),
            "rows",
            len(main),
            flush=True,
        )
        if (
            not last
            or changed
            or old[MAIN] != files[MAIN]
            or old[METHODS] != files[METHODS]
            or info["time"] - last >= 3600
        ):
            md, note = render(
                info, survey, ledger, main, full, old, files, prior["RESULTS.md"]
            )
            if "ouro26" in frame:
                md, state = v2.merge(md, extra)
                note += f"- {state}独立快照 SHA256 为 `{frame['ouro26']['sha256']}`。\n"
                print(state, flush=True)
            if pushing:
                contents = {FILES[n]: v for n, v in files.items()}
                contents.update(extra)
                contents.update(
                    {"RESULTS.md": md, "record.md": prior["record.md"] + note}
                )
                publish(contents, prior)
            last = info["time"]
        if info["groups"].get("complete") == 120:
            return
    require(last and not pushing, "stream ended before completion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--send", action="store_true")
    mode.add_argument("--publish", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.send:
        send(args.once)
    else:
        receive(args.publish)
