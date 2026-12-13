"""Reduce paired raw events. Fail closed on missing rows, drift or cross-card data."""

import argparse
import csv
from collections import Counter, defaultdict
import json
import os
import random
from statistics import median

from campaign import jobs, key, read
from prompts import ROOT, digest, save
from safety import identity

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


def differences(sub, method):
    result = []
    for ds, file in files(sub):
        ar = read(sub / "ar" / file)
        other = read(sub / method / file)
        for i, (x, y) in enumerate(
            zip(ar["output_ids"], other["output_ids"], strict=True)
        ):
            if x != y or ar["stop_reasons"][i] != other["stop_reasons"][i]:
                pos = next(
                    (j for j, (u, v) in enumerate(zip(x, y)) if u != v),
                    min(len(x), len(y)),
                )
                result.append(
                    dict(
                        dataset=ds,
                        file=file,
                        method=method,
                        row=i,
                        pos=pos,
                        ar=x[pos : pos + 1],
                        candidate=y[pos : pos + 1],
                    )
                )
    return result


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
        if method == "window":
            continue
        if not job["sampling"] and method != "ar" and job["stage"] != "main":
            problems += differences(sub, method)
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
                    if k not in ("output_ids", "raw", "trace", "calibration")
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
            rec["speedup_over_ar"] = ratio(
                rec["whole_decode_tok_s"], baseline[ds]["whole_decode_tok_s"]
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
                for metric, scale in (
                    ("whole_decode_tok_s", 0.95),
                    ("ms_per_cycle", 1.05),
                ):
                    v = cand[metric + "_median"] / ref[metric + "_median"]
                    cand[metric + "_ratio"] = v
                    if v < scale if scale < 1 else v > scale:
                        problems.append(
                            dict(dataset=ds, method=mode, why=metric, ratio=v)
                        )
                if (
                    mode == "fixed"
                    and abs(cand["accept_rate"] - ref["accept_rate"]) > 0.05
                ):
                    problems.append(
                        dict(dataset=ds, method=mode, why="acceptance gap >5pp")
                    )
            for k in ("whole_decode_tok_s_median", "accept_length_median"):
                if not by["lcsh-dflash2"].get(k, 0) > by["lcs"].get(k, 0):
                    problems.append(dict(dataset=ds, method="lcsh-dflash2", why=k))
    return rows, problems


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp-" + str(os.getpid()))
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(folder, env):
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
    csv_file(folder / "summary.csv", rows)
    summary = dict(binding=binding, rows=rows, issues=issues)
    save(folder / "result.json", summary)
    return summary


def aggregate(env, main=False, strict=False):
    base = ROOT / ("main" if main else "stage1") / env["sha"]
    rows = []
    evidence = {}
    issues = []
    for j in jobs(main):
        name = key(j)
        folder = base / name
        path = folder / "result.json"
        if not path.exists():
            if strict:
                raise ValueError("Missing " + name)
            continue
        item = read(path)
        binding = item["binding"]
        if binding["env"] != env or any(binding[k] != v for k, v in j.items()):
            raise ValueError("Configuration changed")
        if not binding["uuid"].startswith("GPU-") or (
            main and binding["host"] not in ("a12", "a13")
        ):
            raise ValueError("Hardware provenance missing")
        if strict and summarize(folder, env) != item:
            raise ValueError("Raw results changed")
        rows.extend(item["rows"])
        evidence[name] = digest(path.read_bytes())
        if item["issues"]:
            issues.append(name)
    if rows:
        csv_file(base / "summary.csv", rows)
    return dict(env=env, evidence=evidence, issues=issues)


def require_gate(env):
    base = ROOT / "stage1" / env["sha"]
    gate = read(base / "reviewed.json")
    if (
        gate["env"] != env
        or gate["issues"]
        or set(gate["evidence"]) != {key(j) for j in jobs()}
    ):
        raise RuntimeError("Missing or failed Stage 1 gate")
    for name, sha in gate["evidence"].items():
        if digest((base / name / "result.json").read_bytes()) != sha:
            raise RuntimeError("Stage 1 evidence changed")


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
