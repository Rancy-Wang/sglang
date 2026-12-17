"""Validate an independent same-device campaign and publish small paper snapshots."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict

import paper_follow as p
import paper_repair_tables as tables
from paper_repair import CARDS
from paper_repair_plan import (
    BASE,
    OURO14,
    OURO26,
    V2,
    draft,
    engine,
    methods,
    parts,
    plan,
    require,
)
from sampling_follow import STATUS as LEGACY_SAMPLE

STATUS = "paired-status-20261217.csv"
SUMMARY = "paired-summary-20261217.csv"
MATRIX = "paired-coverage-20261217.csv"
PUBLISHED = ("RESULTS.md", "record.md", STATUS, SUMMARY, MATRIX)
START = "<!-- paired-repair -->"
END = "<!-- /paired-repair -->"


def csv_text(rows):
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def group(r):
    return "__".join(
        (
            "main",
            r["model"],
            r["dataset"],
            r.get("requested_batch", r["batch"]),
            r.get("mode", r.get("decoding_mode")),
        )
    )


def read_old():
    return {
        k: p.parse((p.DIR / k).read_text())
        for k in (
            p.MATRIX,
            p.FILES[p.MAIN],
            p.v2.STATUS,
            LEGACY_SAMPLE,
            p.FILES[p.METHODS],
            tables.RETEST,
        )
    }


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10)


def check_counts(row, ar):
    for k in (
        "host",
        "gpu_index",
        "uuid",
        "input_hash",
        "history_hash",
        "sha",
        "cohort",
        "model",
        "dataset",
        "mode",
        "requested_batch",
        "batch",
        "samples",
        "prompt_tokens",
        "clock",
    ):
        require(row[k] == ar[k], f"AR mismatch {k}")
    require(ar["tag"] == "ar" and row["clock"] == "http-stream", "wrong denominator")
    if row["dataset"] == "MT-Bench":
        require(
            re.fullmatch("[0-9a-f]{64}", row["history_hash"]), "missing two-turn proof"
        )
    for field, n, d in (
        ("whole_decode_tok_s", "whole_decode_tokens", "decode_s"),
        ("live_B_tok_s", "live_B_tokens", "live_B_seconds"),
        ("unaligned_decode_tok_s", "decode_tokens", "unaligned_decode_s"),
        ("e2e_tok_s", "output_tokens", "e2e_s"),
        ("accept_length", "decode_tokens", "active_row_cycles"),
        ("emit_per_row", "decode_tokens", "active_row_cycles"),
        ("accept_rate", "accepted_draft_tokens", "verified_draft_tokens"),
    ):
        if float(row[d]) == 0:
            require(not row[field] and not float(row[n]), "invalid zero denominator")
        else:
            require(close(row[field], float(row[n]) / float(row[d])), f"wrong {field}")
    rate = float(ar["whole_decode_tok_s"])
    require(
        rate > 0
        and close(rate, row["ar_whole_decode_tok_s"])
        and close(row["speedup_over_ar"], float(row["whole_decode_tok_s"]) / rate),
        "speedup mismatch",
    )


def validate(states, rows, old, prior):
    work = plan()
    ledger = {r["group"]: r for r in states}
    require(
        len(ledger) == len(states) == 48 and ledger.keys() == work.keys(),
        "coverage drift",
    )
    hashes = {}
    for k in (p.FILES[p.MAIN], LEGACY_SAMPLE, p.v2.STATUS):
        for r in old[k]:
            keys = [(r.get("cohort", "full"), r["input_hash"])]
            if r.get("tail_input_hash"):
                keys.append(("tail", r["tail_input_hash"]))
            for cohort, h in keys:
                require(
                    hashes.setdefault((group(r), cohort), h) == h,
                    "original inputs disagree",
                )
    by_key = {(group(r), r["cohort"], r["tag"]): r for r in rows}
    require(len(by_key) == len(rows), "duplicate measurement")
    for r in p.parse(prior.get(SUMMARY, "")):
        now = by_key.get((group(r), r["cohort"], r["tag"]), {})
        require(
            now and all(now.get(k) == v for k, v in r.items()), "measurement regression"
        )
    for before in p.parse(prior.get(STATUS, "")):
        now = ledger[before["group"]]
        if before["uuid"]:
            require(
                now["uuid"] == before["uuid"] and now["host"] == before["host"],
                "binding changed",
            )
        if before["status"] == "complete":
            require(now == before, "group regressed")
    observed = set()
    for name, s in work.items():
        state = ledger[name]
        require(
            state["status"] in ("bound", "running", "queued", "complete", "failed")
            and state["methods"] == "|".join(methods(s))
            and state["sha"] == engine(s),
            "invalid plan",
        )
        require(
            (
                state["model"],
                state["dataset"],
                int(state["requested_batch"]),
                state["mode"],
            )
            == (
                s["model"],
                s["datasets"][0],
                s["batch"],
                "sampling" if s["sampling"] else "greedy",
            ),
            "state mismatch",
        )
        if state["uuid"]:
            require(
                state["host"] in CARDS
                and 0 <= int(state["gpu_index"]) < 8
                and CARDS[state["host"]][int(state["gpu_index"])] == state["uuid"],
                "unknown physical GPU",
            )
        seen = 0
        for cohort, batch, num in parts(s):
            for tag in methods(s):
                key = name, cohort, tag
                r = by_key.get(key)
                if not r:
                    continue
                require(
                    state["uuid"]
                    and all(
                        r[k] == state[k] for k in ("host", "gpu_index", "uuid", "sha")
                    )
                    and r["input_hash"] == hashes[name, cohort],
                    "wrong input or card",
                )
                require(
                    r["method"] == tag.removesuffix("-v2")
                    and r["draft_sha256"] == (draft(s["model"], tag)[1] or ""),
                    "wrong draft",
                )
                require(
                    int(r["batch"]) == batch
                    and int(r["samples"])
                    == num * batch * (2 if r["dataset"] == "MT-Bench" else 1),
                    "wrong sample count",
                )
                require((name, cohort, "ar") in by_key, "no original AR")
                check_counts(r, by_key[name, cohort, "ar"])
                observed.add(key)
                seen += 1
        total = len(methods(s)) * len(list(parts(s)))
        require(
            int(state["segments"]) == seen
            and int(state["total_segments"]) == total
            and (state["status"] != "complete" or seen == total),
            "inconsistent snapshot",
        )
    require(observed == by_key.keys(), "extra result")
    return ledger, observed


def coverage(ledger, observed, old):
    work = plan()
    old_s = defaultdict(list)
    for row in old[LEGACY_SAMPLE]:
        old_s[group(row), row["method"]].append(row["status"])
    greedy = {
        group(r)
        for r in old[p.v2.STATUS]
        if r["decoding_mode"] == "greedy" and r["status"] == "complete"
    }

    def complete(name, tag):
        return name in work and all(
            (name, cohort, tag) in observed for cohort, _, _ in parts(work[name])
        )

    def available(name, tag):
        if complete(name, V2 if tag == "lcsh-dflash2" else tag):
            return "paired"
        if tag == "lcsh-dflash2" and name in greedy:
            return "archive"
        parts_old = old_s[name, tag]
        return "archive" if parts_old and set(parts_old) == {"complete"} else "pending"

    result = []
    for a in old[p.MATRIX]:
        name = group(a)
        new = ledger.get(name, {})
        archive = a["status"] == "complete"
        done = new.get("status") == "complete"
        model = a["model"]
        paired_h = available(name, "lcsh-dflash2") if model == OURO26 else ""
        if model == OURO26 and complete(name, V2):
            paired_h = "paired"
        result.append(
            {
                "group": name,
                "model": model,
                "dataset": a["dataset"],
                "requested_batch": a["batch"],
                "mode": a["decoding_mode"],
                "primary": "archive" if archive else "paired" if done else "pending",
                "primary_host": a["host"] if archive else new.get("host", ""),
                "primary_uuid": a["gpu_uuid"] if archive else new.get("uuid", ""),
                "repair_state": new.get("status", ""),
                "repair_host": new.get("host", ""),
                "repair_uuid": new.get("uuid", ""),
                "lcs_sampling": available(name, "lcs")
                if a["decoding_mode"] == "sampling"
                else "",
                "ouro26_lcsh_v2": paired_h,
                "ouro14_lcsh_v2": ("paired" if complete(name, V2) else "pending")
                if model == OURO14
                else "",
                "ouro14_pure_v2": (
                    "paired" if complete(name, "dflash2-v2") else "pending"
                )
                if model == OURO14
                else "",
            }
        )
    require(
        len(result) == len({x["group"] for x in result}) == 120,
        "invalid original matrix",
    )
    return result


def render(when, states, rows, old, prior):
    ledger, observed = validate(states, rows, old, prior)
    matrix = coverage(ledger, observed, old)

    def count(k, mode=None):
        return sum(
            r[k] in ("archive", "paired") and (mode is None or r["mode"] == mode)
            for r in matrix
        )

    counts = Counter(r["status"] for r in states)
    lcs, h = count("lcs_sampling"), count("ouro26_lcsh_v2", "sampling")
    note = (
        f"{p.stamp(when)} 北京时间，新增配对队列完成 {counts['complete']}/48 组、{len(rows)}/238 个方法分段，"
        f"{counts['running']} 组持锁、{counts['bound']} 组等待原卡、{counts['queued']} 组待领、{counts['failed']} 组失败。"
        f"主表累计结算 {count('primary')}/120 组。完整同卡 Sampling 配对 {lcs + h}/75，含 LCS {lcs}/60、2.6B v2 LCSH {h}/15。"
        f"2.6B v2 LCSH 共 {count('ouro26_lcsh_v2')}/30，1.4B v2 Pure DFlash2 {count('ouro14_pure_v2')}/30、LCSH {count('ouro14_lcsh_v2')}/30。"
    )
    lines = [
        START,
        "## A10 / A11 同卡补测与主表覆盖",
        "",
        note,
        "",
        f"[120 组覆盖]({MATRIX}) · [新队列]({STATUS}) · [分段实测及同卡倍率]({SUMMARY})",
        "",
        "archive 沿用已结算原组，paired 取同一新 UUID 的完整配对，pending 尚缺数据。每行倍率只引用该组、该分段的实际 AR。原组已结算时，新版对照保留在独立队列。下方历史版本统计单独保留，不能累加。",
        "",
        "原始结果位于 `/homes/ruoxi07/local/lcs/data_for_paper/paired-20261217/`。Greedy 用 `f4df24412`，Sampling 用 `38ef3afe0`。2.6B、1.4B 的 onpolicy100k 草稿分别为 `a93330778835`、`b2be9bfeee9e`。1.4B 同卡新测 AR、Pure DFlash2 和 LCSH。尾批另列，必须包含尾批才计入完整点。",
        "",
        "|新队列|持锁|已结组|已测分段|总分段|",
        "|---|---:|---:|---:|---:|",
    ]
    for model, mode in sorted({(r["model"], r["mode"]) for r in states}):
        x = [r for r in states if r["model"] == model and r["mode"] == mode]
        lines.append(
            f"|{model} {mode}|{sum(r['status'] == 'running' for r in x)}|{sum(r['status'] == 'complete' for r in x)}/{len(x)}|{sum(int(r['segments']) for r in x)}|{sum(int(r['total_segments']) for r in x)}|"
        )
    lines += tables.tables(group, matrix, old, rows)
    lines += ["", END]
    block = "\n".join(lines)
    md = prior["RESULTS.md"]
    if START in md:
        front, rest = md.split(START, 1)
        md = front + block + rest.split(END, 1)[1]
    else:
        lead, rest = md.split("\n", 1)
        md = lead + "\n\n" + block + "\n" + rest
    return {
        "RESULTS.md": md,
        "record.md": prior["record.md"] + "\n- A10/A11 配对快照。" + note + "\n",
        STATUS: csv_text(states),
        SUMMARY: csv_text(rows),
        MATRIX: csv_text(matrix),
    }, note


def collect():
    from paper_repair import snapshot

    states, rows = snapshot()
    require(rows, "no measured rows")
    return {"time": time.time(), "status": csv_text(states), "summary": csv_text(rows)}


def read_snapshot():
    # NFS clients may see done.json before the last method directory refreshes.
    for delay in (5, 15, 45, None):
        try:
            return collect()
        except (FileNotFoundError, ValueError) as exc:
            if delay is None or (
                isinstance(exc, ValueError) and str(exc) != "incomplete settlement"
            ):
                raise
            print(
                f"Snapshot unavailable ({exc}), checking again in {delay}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


def send(once):
    require(
        p.HOST in ("a10", "a11", "a12", "a13") and BASE.resolve() == BASE,
        "unknown report source",
    )
    last = None
    while True:
        packet = read_snapshot()
        body = packet["status"] + packet["summary"]
        sig = hashlib.sha256(body.encode()).hexdigest()
        if sig != last:
            print(json.dumps(packet, allow_nan=False), flush=True)
            last = sig
        if once or all(s["status"] == "complete" for s in p.parse(packet["status"])):
            return
        time.sleep(45)


def receive(initial, publish):
    for line in sys.stdin:
        packet = json.loads(line)
        require(-15 <= time.time() - packet["time"] < 300, "stale snapshot")
        prior = {
            n: (p.DIR / n).read_text() if (p.DIR / n).is_file() else ""
            for n in PUBLISHED
        }
        states, rows = map(p.parse, (packet["status"], packet["summary"]))
        result, note = render(packet["time"], states, rows, read_old(), prior)
        require(
            result[STATUS] == packet["status"] and result[SUMMARY] == packet["summary"],
            "changed transport",
        )
        print(note, flush=True)
        if initial:
            require(
                all(not prior[n] for n in (STATUS, SUMMARY, MATRIX)),
                "already initialized",
            )
            for name, content in result.items():
                (p.DIR / name).write_text(content)
            return
        if publish and (
            any(result[n] != prior[n] for n in (STATUS, SUMMARY, MATRIX))
            or "### 主表整批吞吐（" not in prior["RESULTS.md"]
        ):
            p.publish(result, prior, repair=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--send", action="store_true")
    opts.add_argument("--initial", action="store_true")
    opts.add_argument("--publish", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.send:
        send(args.once)
    else:
        receive(args.initial, args.publish)
