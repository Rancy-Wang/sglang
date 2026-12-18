"""Verify and export the isolated Ouro-2.6B Pure DFlash2 v2 experiment."""

import argparse
import csv
import tempfile
from collections import Counter
from pathlib import Path

import greedy_report as gr
from campaign import read
from greedy_paper import checksum, history
from paper_ouro26 import V1, verify_export
from paper_repair import read_case
from paper_repair_export import records
from paper_repair_plan import BASE, ENGINE, SHA, V2, parts, require
from paper_repair_plan import PAPER as ORIGINAL
from paper_repair_tables import same_pair
from paper_schema import V1_26_WEIGHT, V2_WEIGHT
from prompts import digest
from pure_evidence import RUNTIME, SPECS, TAG, contract, streams
from pure_paper import PILOTS, ar_for, binding
from report import files
from safety import PAPER

REV = "dcc59dc1c748b0dc6bd72de73d23d3dbbd5a1f08"
ROOT = PAPER / REV
SUMMARY = "pure-dflash2-v2.csv"
REFS = ("dflash2", V2, "fg-fixed", "fg-cost")


def historical(name):
    with (gr.DIR / name).open(newline="") as f:
        return records(csv.DictReader(f))


def original_evidence(key, primary):
    # Some legacy rows lack a recorded weight hash. Validate the actual command
    # without treating the current file checksum as a historical measurement.
    v1 = primary["dflash2"]
    group, cohort = key
    src = BASE if v1["source_csv"] == "paired-summary-20261217.csv" else ORIGINAL
    sub = src / group / cohort
    launch = read(sub / "dflash2/launch.json")
    cmd = launch["command"]
    require(
        launch["host"] == v1["host"]
        and launch["uuid"] == v1["uuid"]
        and cmd[cmd.index("--speculative-algorithm") + 1] == "DFLASH"
        and cmd[cmd.index("--speculative-draft-model-path") + 1] == str(V1)
        and checksum(sub / "cases.json") == v1["input_hash"],
        "wrong historical Pure launch",
    )
    if v1["dataset"] == "MT-Bench":
        cases, job = read(sub / "cases.json"), read(sub / "job.json")
        h = history(sub, len(cases))
        for i, case in enumerate(cases):
            read_case(sub, job, case, i, 1, None)
        for tag in ("ar", "dflash2", "fg-fixed", "fg-cost"):
            r = primary[tag]
            require(r["history_hash"] in ("", h), "old history drift")
            r["history_hash"] = h


def references(audit):
    main = historical("paper-main-20261217.csv")
    sampling = historical("paper-v2-20261217.csv")
    greedy = historical(f"greedy-{gr.REV[:9]}/{gr.SUMMARY}")
    greedy_ar = historical(f"greedy-{gr.REV[:9]}/ar-pairs.csv")
    sources = {
        n: historical(n)
        for n in ("paired-summary-20261217.csv", "completed-methods-f4df24412.csv")
    }
    output = {}
    for n, spec in SPECS.items():
        for part, _, _ in parts(spec):
            k = (n, part)
            m = main[k]
            if audit:
                original_evidence(k, m)
            result = {}
            for tag in REFS:
                if tag != V2:
                    row, ar = m[tag], m["ar"]
                    require(
                        row["method"] == tag and row["sha"] in (SHA, ENGINE),
                        "wrong main method",
                    )
                    if tag == "dflash2":
                        expected = (
                            V1_26_WEIGHT
                            if row["source_csv"] == "paired-summary-20261217.csv"
                            else ""
                        )
                        require(row["draft_sha256"] == expected, "v1 evidence changed")
                elif spec["sampling"]:
                    row = sampling[k][V2]
                    ar = dict(sources[row["ar_source_csv"]][k]["ar"])
                    ar.setdefault("history_hash", "")
                    require(row["sha"] == ENGINE, "wrong Sampling LCSH")
                else:
                    row, ar = greedy[k][V2], greedy_ar[k]["ar"]
                    require(
                        row["variant"] == "context" and row["sha"] == gr.REV,
                        "wrong Greedy LCSH",
                    )
                if tag == V2:
                    require(
                        row["draft_sha256"] == V2_WEIGHT
                        and row["method"] == "lcsh-dflash2",
                        "wrong LCSH",
                    )
                require(row["group"] == n and row["tag"] == tag, "wrong reference")
                same_pair(ar, row)
                result[tag] = row
            output[k] = result
    return output


def compare(row, ref):
    keys = (
        "group",
        "model",
        "dataset",
        "mode",
        "requested_batch",
        "batch",
        "cohort",
        "samples",
        "input_hash",
        "clock",
    )
    require(all(str(row[k]) == ref[k] for k in keys), "reference workload mismatch")
    device = all(row[k] == ref[k] for k in ("host", "uuid"))
    shared = row["history_hash"] == ref["history_hash"] and (
        row["dataset"] != "MT-Bench" or bool(row["history_hash"])
    )
    fields = (
        "tag",
        "sha",
        "draft_sha256",
        "host",
        "gpu_index",
        "uuid",
        "history_hash",
        "ar_sha",
        "ar_whole_decode_tok_s",
        "whole_decode_tok_s",
        "live_B_tok_s",
        "speedup_over_ar",
        "accept_length",
        "accept_rate",
    )
    out = {k: row[k] for k in (*keys, *fields)}
    out.update({"ref_" + k: ref[k] for k in fields})
    out.update(same_device=int(device), same_history=int(shared))
    if shared:
        require(
            str(row["prompt_tokens"]) == ref["prompt_tokens"], "prompt count mismatch"
        )
        out["length_delta"] = row["accept_length"] - float(ref["accept_length"])
        if device:
            out["throughput_ratio"] = row["whole_decode_tok_s"] / float(
                ref["whole_decode_tok_s"]
            )
    return out


def new_service(folder, row):
    if row["tag"] == "ar":
        gr.preflight(folder, row)
        return
    state = read(folder / "preflight.json")
    u, i = row["uuid"], row["gpu_index"]
    card = state["gpus"][u]
    require(
        state["memory_limit_mib"] == 4
        and u in state["idle"]
        and u == state["uuid"]
        and state["host"] == row["host"]
        and i == card["index"]
        and 0 <= card["memory"] <= 4
        and card["util"] == 0
        and all(r[0] != u for r in state["apps"])
        and [r[1:] for r in state["pmon"] if r[0] == str(i)] == [["-", "-"]],
        "invalid admission",
    )
    launch, listener = read(folder / "launch.json"), read(folder / "listener.json")
    cmd = launch["command"]
    log = max(folder.glob("server-*.log")).read_text()
    require(
        launch["pid"] == listener["pid"]
        and f"pid={launch['pid']}," in listener["owner"]
        and listener["index"] == i == listener["port"] % 8
        and listener["port"] == int(cmd[cmd.index("--port") + 1])
        and cmd[cmd.index("--mem-fraction-static") + 1] == "0.88"
        and "Initialized DFLASH draft runner." in log
        and "model=DFlash2DraftModel, block_size=8" in log
        and "DFLASH selector decode folded into the draft cuda graph" in log,
        "wrong listener, model or CUDA graph",
    )


def differences(sub, ar):
    events, details = [], []
    comparable = 0
    for _, file in files(sub):
        a, b = read(ar / file), read(sub / TAG / file)
        for i, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"], strict=True)):
            ax, by = a["stop_reasons"][i], b["stop_reasons"][i]
            stop = (len(x), ax) == (len(y), by)
            j = next(
                (k for k, (t, s) in enumerate(zip(x, y)) if t != s), min(len(x), len(y))
            )
            comparable += min(len(x), len(y), j + 1)
            if not stop or x != y:
                event = {
                    "file": file,
                    "row": i,
                    "pos": j,
                    "ar": x[j : j + 1],
                    TAG: y[j : j + 1],
                    "same_stop": stop,
                }
                events.append(event)
                details.append(
                    dict(
                        group=sub.parent.name,
                        cohort=sub.name,
                        **event,
                        ar_length=len(x),
                        pure_length=len(y),
                        ar_stop=ax,
                        pure_stop=by,
                    )
                )
    changes = sum(not e["same_stop"] for e in events)
    require(
        read(sub / "audit.json")
        == {
            "comparable": comparable,
            "first_differences": events,
            "stop_changes": changes,
        },
        "first difference or stop drift",
    )
    return details


def segment(group, part, b, release, row, seen, events):
    sub = group / part
    result = read(sub / TAG / "result.json")
    sampling = SPECS[group.name]["sampling"]
    require(
        row == read(sub / "paired.json")
        and all(row[k] == v for k, v in result.items())
        and row["cohort"] == part
        and row["sha"] == REV
        and row["tag"] == TAG
        and row["method"] == "dflash2"
        and row["draft_sha256"] == V2_WEIGHT
        and row["global_step"] == 4689
        and row["runtime_base"] == RUNTIME
        and row["cli_algorithm"] == "DFLASH2"
        and row["worker_algorithm"] == "DFLASH"
        and row["draft_architecture"] == "DFlash2DraftModel"
        and row["gpu_index"] == b["index"]
        and row["reused_ar"] == bool(b["original"])
        and (row["temperature"], row["top_k"], row["top_p"])
        == ((1.0, -1, 0.7) if sampling else (0.0, 1, 1.0)),
        "incorrect serving metadata",
    )
    source = Path(b["original"] or group) / part / "ar"
    require(str(source) == row["ar_source"], "unexpected denominator")
    if seen is not None:
        job, cases = contract(group.name, part, b, release["env"])
        require(
            job == read(sub / "job.json") and cases == read(sub / "cases.json"),
            "input drift",
        )
        start = len(seen)
        ar, src = ar_for(group, group.name, part, job, cases, b, seen, attach=False)
        require(src == source, "wrong AR source")
        if not b["original"]:
            new_service(src, ar)
        new_service(sub / TAG, row)
        streams(sub / TAG, job, cases, row, seen)
        require(len(seen) - start == 2 * row["samples"], "request count drift")
        if not sampling:
            events.extend(differences(sub, src))
    else:
        ar = (
            read(sub / "ar-source.json")["result"]
            if b["original"]
            else read(source / "result.json")
        )
    same_pair(ar, row)
    require(ar.get("gpu_index", b["index"]) == b["index"], "AR device changed")
    if not sampling:
        audit = read(sub / "audit.json")
        require(
            row["first_differences"] == len(audit["first_differences"])
            and row["stop_changes"] == audit["stop_changes"]
            and row["comparable"] == audit["comparable"],
            "Greedy audit mismatch",
        )
    return dict(
        ar,
        group=group.name,
        ar_source=str(source),
        gpu_index=b["index"],
        reused_ar=row["reused_ar"],
        paired_sha=REV,
        paired_draft_sha256=V2_WEIGHT,
    )


def coverage(rows, final):
    observed = Counter(
        (r["group"], r["cohort"], r["batch"], r["samples"]) for r in rows
    )
    expected = Counter(
        (n, p, b, b * count * (1 + (s["datasets"] == ["MT-Bench"])))
        for n, s in SPECS.items()
        for p, b, count in parts(s)
        if final or any(row["group"] == n for row in rows)
    )
    require(observed == expected, "missing, extra or invalid segment")
    if final:
        for mode in ("greedy", "sampling"):
            group = [r for r in rows if r["mode"] == mode]
            require(
                len(group) == 19 and sum(r["samples"] for r in group) == 11840,
                "mode coverage",
            )


def generate(audit=False, final=False):
    require(not final or audit, "final export requires raw audit")
    release = read(ROOT / "release.json")
    require(
        ROOT.resolve() == ROOT
        and release["runtime"] == RUNTIME
        and release["env"]["sha"] == REV
        and release["draft_sha256"] == V2_WEIGHT
        and set(release["sources"]) == set(SPECS)
        and read(ROOT / "start.json")
        == {n: checksum(ROOT / n / "done.json") for n in PILOTS},
        "wrong release or invalid pilots",
    )
    if audit:
        verify_export(targets=True)
    refs = references(audit)
    seen = set() if audit else None
    rows, denominators, events, comparison = [], [], [], []
    for n, s in SPECS.items():
        group = ROOT / n
        require(not (group / "failed.json").exists(), "failed " + n)
        if not (group / "done.json").is_file() and not final:
            continue
        done, b = read(group / "done.json"), read(group / "binding.json")
        state = {"host": b["host"], "gpus": {b["uuid"]: {"index": b["index"]}}}
        require(
            group.resolve() == group
            and b == done["binding"] == binding(n, state, b["uuid"], release)
            and done["requests"] == 2 * sum(r["samples"] for r in done["rows"]),
            "inconsistent binding",
        )
        for (part, _, _), row in zip(parts(s), done["rows"], strict=True):
            denominators.append(segment(group, part, b, release, row, seen, events))
            pure = dict(group=n, **row)
            rows.append(pure)
            comparison.extend(compare(pure, r) for r in refs[n, part].values())
        if audit:
            print("verified", n, len(seen), flush=True)
    coverage(rows, final)
    require(
        len(denominators) == len(rows) and len(comparison) == 4 * len(rows),
        "invalid pair count",
    )
    output = {
        SUMMARY: gr.csv_text(rows),
        "ar-pairs.csv": gr.csv_text(denominators),
        "comparison.csv": gr.csv_text(comparison),
    }
    if audit:
        require(
            len(seen) == sum(2 * r["samples"] for r in rows)
            and len(events) == sum(r.get("first_differences", 0) for r in rows),
            "audit totals",
        )
        output["greedy-first-differences.csv"] = gr.csv_text(events)
    return output


def publish(dest, data):
    require(dest.resolve() == dest, "redirected report")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            for name, body in data.items():
                (Path(tmp) / name).write_bytes(body.encode())
            Path(tmp).rename(dest)
    for name, body in data.items():
        require(
            (dest / name).read_bytes() == body.encode(),
            "immutable summary changed " + name,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    data = generate(args.audit, args.final)
    if args.final:
        publish(ROOT / "summary", data)
    for name, body in data.items():
        print(name, len(body.splitlines()) - 1, digest(body.encode()))
