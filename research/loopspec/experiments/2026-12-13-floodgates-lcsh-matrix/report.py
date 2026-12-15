"""Reduce paired raw events. Fail closed on missing rows, drift or cross-card data."""

import argparse
import csv
import fcntl
from collections import Counter, defaultdict
import json
import math
import os
import random
from statistics import median

from campaign import jobs, key, read, matrix, release_jobs
from paper_schema import (
    POINTS,
    SEGMENT,
    WEIGHT,
    BASE_METHODS,
    METHODS,
    base_spec,
    split_group,
)
from prompts import ROOT, digest, save
from safety import identity, run_root
from watch_claims import approved_device

SUM = (
    "prompt_tokens",
    "output_tokens",
    "decode_tokens",
    "whole_decode_tokens",
    "live_B_tokens",
    "prefill_s",
    "decode_s",
    "unaligned_decode_s",
    "live_B_seconds",
    "e2e_s",
    "accepted_draft_tokens",
    "verified_draft_tokens",
    "active_row_cycles",
    "verify_cycles",
)
MED = (
    "whole_decode_tok_s",
    "ms_per_cycle",
    "draft_ms",
    "verify_ms",
    "accept_length",
    "accept_rate",
)


def ratio(a, b):
    return a / b if b and a is not None else None


def files(sub):
    job = read(sub / "job.json")
    for index, case in enumerate(read(sub / "cases.json")):
        for turn in range(1 + int(case["dataset"] == "MT-Bench")):
            for rep in range(job["repeats"]):
                yield case["dataset"], f"{index}-{turn}-{rep}.json"


def classify_first(ar, other, i, pos):
    x, y = ar["output_ids"][i], other["output_ids"][i]
    if len(x) != len(y) or ar["stop_reasons"][i] != other["stop_reasons"][i]:
        return dict(near_tie=False, reason="stop position or reason")
    if pos >= len(x) or not ar.get("ar_original"):
        return dict(near_tie=False, reason="missing timed AR logits")
    trace = ar["ar_original"][i]
    if (
        trace["rid"] != ar["raw"][i]["rid"]
        or trace["output_ids"] != x
        or x[:pos] != y[:pos]
        or pos >= len(trace["steps"])
    ):
        return dict(near_tie=False, reason="timed AR request or prefix mismatch")
    step = trace["steps"][pos]
    top = dict(zip(step["ids"], step["values"], strict=True))
    if (
        len(top) != 8
        or not all(math.isfinite(v) for v in top.values())
        or step["winner"] != x[pos]
        or top.get(x[pos]) != max(top.values())
        or y[pos] not in top
    ):
        return dict(near_tie=False, reason="invalid AR winner or outside top 8")
    winner = top[x[pos]]
    gap = winner - top[y[pos]]
    ulp = (
        2.0 ** (max(math.frexp(abs(winner))[1] - 1, -126) - 7) if winner else 2.0**-133
    )
    return dict(
        exact_tie=gap == 0,
        near_tie=gap <= ulp,
        ar_max=winner,
        gap=gap,
        bf16_ulp=ulp,
        audit_rid=trace["rid"],
    )


def audit_greedy(sub, method):
    result = []
    comparable = 0
    for ds, file in files(sub):
        ar = read(sub / "ar" / file)
        # The independent full-depth replay is a separate comparator. Its
        # logits can never stand in for those of the measured AR request.
        if method == "ar":
            other = dict(
                output_ids=[r["output_ids"] for r in ar["ar_replay"]],
                stop_reasons=ar["replay_stops"],
            )
        else:
            other = read(sub / method / file)
        if len(ar["ar_original"]) != len(ar["output_ids"]):
            raise ValueError("Missing timed AR rows")
        for raw, original, tokens in zip(
            ar["raw"], ar["ar_original"], ar["output_ids"], strict=True
        ):
            if (
                original["rid"] != raw["rid"]
                or original["output_ids"] != tokens
                or raw["output_ids"] != tokens
                or [x["winner"] for x in original["steps"]] != tokens
            ):
                raise ValueError("Timed AR trace does not match the HTTP request")
        if len(ar["ar_replay"]) != len(ar["output_ids"]):
            raise ValueError("Missing independent AR replay")
        for i, (x, y) in enumerate(
            zip(ar["output_ids"], other["output_ids"], strict=True)
        ):
            if x != y or ar["stop_reasons"][i] != other["stop_reasons"][i]:
                pos = next(
                    (j for j, (u, v) in enumerate(zip(x, y)) if u != v),
                    min(len(x), len(y)),
                )
                comparable += min(pos + 1, len(x), len(y))
                decision = classify_first(ar, other, i, pos)
                result.append(
                    dict(
                        dataset=ds,
                        file=file,
                        method=method,
                        row=i,
                        pos=pos,
                        ar=x[pos : pos + 1],
                        candidate=y[pos : pos + 1],
                        source="timed-ar-top8",
                        **decision,
                    )
                )
            else:
                comparable += len(x)
    # Keep the original one-ULP label for comparison with historical CSVs.
    # A small numerical disagreement up to two ULPs is audit-only. Missing
    # evidence and changed stops have no gap and cannot use this exemption.
    issues = [x for x in result if "gap" not in x or x["gap"] > 2 * x["bf16_ulp"]]
    exact = sum(d.get("exact_tie", False) for d in result)
    charged = len(result) - exact
    if not comparable or charged * 100 > comparable:
        issues.append(
            dict(
                method=method,
                why="non-exempt first differences exceed 1%",
                count=charged,
                comparable=comparable,
            )
        )
    return dict(
        method=method,
        comparable=comparable,
        differences=result,
        exact_ties=exact,
        charged=charged,
    ), issues


def differences(sub, method):
    return audit_greedy(sub, method)[0]["differences"]


def permutation(x, y, rounds=1999):
    # Categorical two-sample test. Includes EOS and missing positions.
    if not x or len(x) != len(y):
        raise ValueError("Unpaired sample count")
    n = len(x)
    values = x + y
    totals = Counter(values)

    def statistic(a):
        left = Counter(a)
        return sum(abs(2 * left[k] - v) for k, v in totals.items())

    observed = statistic(x)
    if not observed:
        return 1.0
    rng = random.Random(167)
    hits = 0
    for _ in range(rounds):
        rng.shuffle(values)
        hits += statistic(values[:n]) >= observed
    return (hits + 1) / (rounds + 1)


def distribution(ar, cand):
    if len(ar) != 128 or len(cand) != 128:
        raise ValueError("Missing sampling repeats")
    stats = {}
    for j in (0, 1, 2, 4, 7):

        def position(rows):
            return [r[j] if j < len(r) else -1 for r in rows]

        stats[f"token{j}_p"] = permutation(position(ar), position(cand))
    stats["length_p"] = permutation(list(map(len, ar)), list(map(len, cand)))
    return stats


def reduce_rows(items):
    if not items:
        raise ValueError("No observations")
    out = {}
    for k in SUM:
        arr = [r[k] for r in items]
        out[k] = sum(arr) if None not in arr else None
    for n, t, name in (
        ("whole_decode_tokens", "decode_s", "whole_decode_tok_s"),
        ("live_B_tokens", "live_B_seconds", "live_B_tok_s"),
        ("decode_tokens", "unaligned_decode_s", "unaligned_decode_tok_s"),
        ("output_tokens", "e2e_s", "e2e_tok_s"),
        ("accepted_draft_tokens", "verified_draft_tokens", "accept_rate"),
        ("decode_tokens", "active_row_cycles", "accept_length"),
    ):
        out[name] = ratio(out[n], out[t])
    out["emit_per_row"] = out["accept_length"]
    for k in MED:
        vals = [x[k] for x in items if x.get(k) is not None]
        if vals:
            out.update(
                {
                    k + "_median": median(vals),
                    k + "_min": min(vals),
                    k + "_max": max(vals),
                }
            )
    controls = [row["ar_control_tok_s"] for row in items if row.get("ar_control_tok_s")]
    if controls:
        out["ar_control_tok_s_median"] = median(controls)
        relative = [
            row["whole_decode_tok_s"] / row["ar_control_tok_s"]
            for row in items
            if row.get("ar_control_tok_s") and row.get("whole_decode_tok_s") is not None
        ]
        out["ar_meter_over_control"] = median(relative) if relative else None
    return out


def table(sub, binding):
    job = read(sub / "job.json")
    if (
        any(job[k] != v for k, v in binding.items() if k != "batch")
        or job["requested_batch"] != binding["batch"]
    ):
        raise ValueError("Broken pairing contract")
    if digest((sub / "cases.json").read_bytes()) != job["input_sha256"]:
        raise ValueError("Input hash mismatch")
    problems = []
    rows = []
    samples = {}
    baseline = {}
    ds_files = list(files(sub))
    for method in job["methods"]:
        if read(sub / method / "done.json") != {"ok": True}:
            raise ValueError(method)
        if not job["sampling"] and job["stage"] != "main":
            evidence, unresolved = audit_greedy(sub, method)
            save(sub / method / "greedy-audit.json", evidence)
            problems += unresolved
        official = method in ("ref-fixed", "ref-cost")
        if job["stage"] == "release":
            launch = read(sub / method / "launch.json")
            cmd = launch["command"]
            if (
                launch["host"] != job["host"]
                or launch["uuid"] != job["uuid"]
                or cmd[1:3] != ["-m", "sglang.launch_server"]
                or ("--ouro-fused-sandwich" in cmd) != job["model"].startswith("Ouro")
                or (
                    job["model"].startswith("Ouro")
                    and cmd[cmd.index("--ouro-decode-profile") + 1] != "optimized"
                )
                or (
                    method == "dflash2"
                    and cmd[cmd.index("--speculative-algorithm") + 1] != "DFLASH"
                )
                or (method == "ar" and "--speculative-algorithm" in cmd)
            ):
                raise ValueError("Invalid release service or precision")
        if method in ("fg-fixed", "fg-cost"):
            launch = read(sub / method / "launch.json")
            cmd = launch["command"]
            if (
                launch["host"] != job["host"]
                or launch["uuid"] != job["uuid"]
                or cmd[1:3] != ["-m", "sglang.launch_server"]
                or cmd[cmd.index("--speculative-algorithm") + 1] != "FLOODGATES"
                or cmd[cmd.index("--floodgates-schedule") + 1] != method.split("-")[1]
            ):
                raise ValueError("Missing native FLOODGATES service evidence")
        data = defaultdict(list)
        for ds, file in ds_files:
            row = read(sub / method / file)
            if (row["host"], row["uuid"], row["method"], row["dataset"]) != (
                job["host"],
                job["uuid"],
                method,
                ds,
            ):
                raise ValueError("Result host, UUID, method or dataset drift")
            expected_clock = "official-engine" if official else "http-stream"
            if row["clock"] != expected_clock or (official and job["stage"] == "main"):
                raise ValueError("Non-service results cannot enter SGLang measurements")
            if len(row["output_ids"]) != job["batch"]:
                raise ValueError("Row count mismatch")
            if row["prefill_s"] is None:
                problems.append(
                    dict(dataset=ds, method=method, why="missing prefill", file=file)
                )
            if job["stage"] == "law":
                samples.setdefault(method, []).extend(row["output_ids"])
            data[ds].append(
                {
                    k: v
                    for k, v in row.items()
                    if k
                    not in (
                        "output_ids",
                        "raw",
                        "trace",
                        "calibration",
                        "ar_replay",
                        "ar_original",
                        "ar_control",
                    )
                }
            )
        for ds, items in data.items():
            rec = dict(
                model=job["model"],
                dataset=ds,
                batch=job["batch"],
                requested_batch=job["requested_batch"],
                mode="sampling" if job["sampling"] else "greedy",
                method=method,
                cohort=sub.name,
                host=job["host"],
                uuid=job["uuid"],
                sha=job["env"]["sha"],
                input_hash=job["input_sha256"],
                stage=job["stage"],
                samples=job["batch"] * len(items),
                clock=items[0]["clock"],
                reference=items[0].get("reference"),
                **reduce_rows(items),
            )
            if method == "ar":
                baseline[ds] = rec
            if not job["sampling"] and job["stage"] != "main":
                diffs = [x for x in evidence["differences"] if x["dataset"] == ds]
                rec["strict_first_differences"] = len(diffs)
                rec["exact_ties"] = sum(d.get("exact_tie", False) for d in diffs)
                rec["near_ties"] = sum(d["near_tie"] for d in diffs) - rec["exact_ties"]
                rec["over_one_ulp_within_two"] = sum(
                    "gap" in d and d["bf16_ulp"] < d["gap"] <= 2 * d["bf16_ulp"]
                    for d in diffs
                )
                rec["max_gap_ulp"] = max(
                    (d["gap"] / d["bf16_ulp"] for d in diffs if "gap" in d),
                    default=0.0,
                )
                rec["group_comparable_positions"] = evidence["comparable"]
                rec["group_audit_digest"] = digest(
                    json.dumps(evidence, sort_keys=True).encode()
                )
            rec["speedup_over_ar"] = (
                None
                if official
                else ratio(
                    rec["whole_decode_tok_s"], baseline[ds]["whole_decode_tok_s"]
                )
            )
            if job["stage"] == "law" and method != "ar":
                tests = distribution(samples["ar"], samples[method])
                rec.update(tests)
                if min(tests.values()) < 0.001:
                    problems.append(
                        dict(method=method, why="sampling statistic", tests=tests)
                    )
            rows.append(rec)
    if job["stage"] == "align":
        for ds in job["datasets"]:
            by = {x["method"]: x for x in rows if x["dataset"] == ds}
            for mode in ("fixed", "cost"):
                cand, ref = by["fg-" + mode], by["ref-" + mode]
                expected = (
                    "official-batch+sampling_ops"
                    if job["sampling"] and (job["batch"] > 1 or mode == "cost")
                    else "official-native"
                )
                if ref["reference"] != expected:
                    raise ValueError("Wrong official comparator")
                if not all(
                    x.get(k + "_median") is not None for k in MED for x in (ref, cand)
                ):
                    problems.append(
                        dict(
                            dataset=ds,
                            method=mode,
                            why="incomplete performance diagnostics",
                        )
                    )
                    continue
                # Native official timing is a separate diagnostic. Never divide
                # an engine clock by HTTP or vice versa.
                cand["speedup_median_over_ar"] = ratio(
                    cand["whole_decode_tok_s_median"],
                    by["ar"]["whole_decode_tok_s_median"],
                )
                if not (cand["speedup_median_over_ar"] or 0) > 1:
                    problems.append(
                        dict(dataset=ds, method=mode, why="no paired HTTP speedup")
                    )
                for metric in ("accept_rate", "accept_length"):
                    delta = cand[metric] - ref[metric]
                    cand[metric + "_delta"] = delta
                    limit = 0.05 if metric == "accept_rate" else 0.05 * ref[metric]
                    if abs(delta) > limit:
                        problems.append(
                            dict(
                                dataset=ds,
                                method=mode,
                                why=metric + " gap",
                                delta=delta,
                                limit=limit,
                            )
                        )
            for k in ("whole_decode_tok_s_median", "accept_length_median"):
                by["lcsh-dflash2"][k + "_over_lcs"] = ratio(
                    by["lcsh-dflash2"][k], by["lcs"][k]
                )
            if (
                by["lcsh-dflash2"]["accept_length_median"]
                <= by["lcs"]["accept_length_median"]
            ):
                problems.append(
                    dict(dataset=ds, method="lcsh-dflash2", why="accept_length_median")
                )
    return rows, problems


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp-" + str(os.getpid()))
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(folder, env, *, write=True):
    binding = read(folder / "binding.json")
    if binding["env"] != env:
        raise ValueError("Environment changed")
    rows, issues = [], []
    for sub in (folder / "full", folder / "tail"):
        if not (sub / "job.json").is_file():
            continue
        reduced, bad = table(sub, binding)
        rows.extend(reduced)
        issues.extend(bad)
    if not rows:
        raise ValueError("No measurements")
    summary = dict(binding=binding, rows=rows, issues=issues)
    if write:
        csv_file(folder / "summary.csv", rows)
        save(folder / "result.json", summary)
    return summary


def paper_report(base, rows, *, approved):
    status = list(matrix(base, approved=approved))
    csv_file(base / "matrix-status.csv", status)
    count = Counter(row["status"] for row in status)
    lines = [
        "# LCS 与 LCSH 主表",
        "",
        f"实验提交 `{base.name}`。已完成 {count['complete']}/{len(status)} 组。待复核 {count['needs_review']} 组，失败 {count['failed']} 组。",
        f"主表 {POINTS} 点。Ouro-1.4B-Thinking 的 30 组均测七项，Pure DFlash2 与 LCSH 采用 v1（1 epoch，13,961 步），SHA256 `{WEIGHT}`。原始凭证位于 `{SEGMENT}/`。",
        "MATH-500 和 HumanEval 各测 B=1、2、4、8、16，其他五集只测 B=1。每组固定一台主机和一个 GPU UUID。",
        "",
        "详见 [分组账本](matrix-status.csv)。正式结果按组保留完整 JSON、配对输入、计时与设备信息。",
    ]
    if not approved:
        lines += ["", "Stage 1 尚未通过，未启动主表。"]
    if rows:
        by_group = defaultdict(dict)
        for r in rows:
            if r["cohort"] == "full":
                g = (r["model"], r["dataset"], r["requested_batch"], r["mode"])
                by_group[g][r["method"]] = r
        lines += [
            "",
            "## 已结算组的整批吞吐",
            "",
            "|模型|数据集|B|模式|主机 · UUID|AR|LoopSpec|LCS|FG Fixed|FG Cost|Pure DFlash2|LCSH|最快方法|同卡倍率|",
            "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
        for g, methods in by_group.items():
            ref = methods["ar"]
            best = max(methods.values(), key=lambda r: r["whole_decode_tok_s"])
            rates = [
                f"{methods[m]['whole_decode_tok_s']:.2f}" if m in methods else "—"
                for m in BASE_METHODS + METHODS
            ]
            fields = [
                *g,
                f"{ref['host']} · {ref['uuid'][4:12]}",
                *rates,
                best["method"],
                f"{best['speedup_over_ar']:.2f}×",
            ]
            lines.append("|" + "|".join(map(str, fields)) + "|")
        lines += [
            "",
            "[测量明细](summary.csv) 按实际批量分列尾批。whole 和 live 均为 decode tok/s，接受长度为 decode tokens 除以活跃行轮次。",
            "",
            "|模型|数据集|模式|B|实际 B|方法|whole|live|接受长度|同卡 AR 倍率|",
            "|---|---|---|---:|---:|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            cols = [
                r[k]
                for k in (
                    "model",
                    "dataset",
                    "mode",
                    "requested_batch",
                    "batch",
                    "method",
                )
            ]
            cols.extend(
                f"{r[k]:.4f}" if r[k] is not None else "—"
                for k in (
                    "whole_decode_tok_s",
                    "live_B_tok_s",
                    "accept_length",
                    "speedup_over_ar",
                )
            )
            lines.append("|" + "|".join(map(str, cols)) + "|")
    tmp = base / f"RESULTS.md.tmp-{os.getpid()}"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(base / "RESULTS.md")


def aggregate(env, main=False, strict=False):
    base = run_root(env["sha"], main)
    if main:
        require_gate(env)
        base.mkdir(exist_ok=True)
        # Every completed group publishes, even if another host is writing.
        with (base / ".summary.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _aggregate(base, env, main, strict)
    return _aggregate(base, env, main, strict)


def _aggregate(base, env, main, strict):
    rows = []
    evidence = {}
    issues = []
    for j in jobs(True) if main else release_jobs():
        name = key(j)
        folder = base / name
        path = folder / "result.json"
        if not path.exists() or (main and (folder / "failed.json").exists()):
            if strict:
                raise ValueError("Missing " + name)
            continue
        item = read(path)
        binding = item["binding"]
        if binding["env"] != env or any(
            binding[k] != v for k, v in base_spec(j).items()
        ):
            raise ValueError("Configuration changed")
        if not approved_device(binding["host"], binding["uuid"]):
            raise ValueError("Hardware provenance missing")
        if strict and summarize(folder, env, write=False) != item:
            raise ValueError("Raw results changed")
        group_rows = list(item["rows"])
        fingerprint = digest(path.read_bytes())
        if split_group(j):
            from paper_ouro14 import checked_rows

            extra = base / SEGMENT / name
            if (
                not (extra / "result.json").is_file()
                or (extra / "failed.json").exists()
            ):
                if strict:
                    raise ValueError("Missing v1 " + name)
                continue
            group_rows.extend(checked_rows(folder, item))
            fingerprint = digest(
                (fingerprint + digest((extra / "result.json").read_bytes())).encode()
            )
        rows.extend(group_rows)
        evidence[name] = fingerprint
        if item["issues"]:
            issues.append(name)
    if rows:
        csv_file(base / "summary.csv", rows)
    if main:
        paper_report(base, rows, approved=True)
    return dict(env=env, evidence=evidence, issues=issues)


def require_gate(env):
    base = ROOT / "stage1" / env["sha"]
    gate = read(base / "reviewed.json")
    if (
        gate["env"] != env
        or gate["issues"]
        or set(gate["evidence"]) != {key(j) for j in release_jobs()}
    ):
        raise RuntimeError("Missing or failed Stage 1 gate")
    for name, sha in gate["evidence"].items():
        path = base / name / "result.json"
        if digest(path.read_bytes()) != sha:
            raise RuntimeError("Stage 1 evidence changed")
        item = read(path)
        expected = next(j for j in release_jobs() if key(j) == name)
        if (
            item["issues"]
            or item["binding"]["env"] != env
            or any(item["binding"][k] != v for k, v in expected.items())
            or len(item["rows"]) != len(expected["datasets"]) * len(expected["methods"])
        ):
            raise RuntimeError("Wrong release evidence")
    return gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reviewed-digest")
    args = parser.parse_args()
    env = identity()
    result = aggregate(env, args.main, args.check or bool(args.reviewed_digest))
    token = digest(json.dumps(result, sort_keys=True).encode())
    print(
        "groups",
        len(result["evidence"]),
        "issues",
        result["issues"],
        "review digest",
        token,
    )
    if args.reviewed_digest:
        if args.main or result["issues"] or args.reviewed_digest != token:
            raise ValueError("Stage 1 incomplete or unreviewed")
        save(ROOT / "stage1" / env["sha"] / "reviewed.json", result)
