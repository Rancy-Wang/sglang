"""Read-only validation of the Greedy release and its historical comparisons."""

import argparse
import csv
import io
import sys
from pathlib import Path

import bench
import greedy_paper as g
import report
from campaign import read
from paper_repair import read_case
from paper_repair_plan import original, parts, require
from paper_schema import OURO14, OURO26
from prompts import digest

REV = "01ff94f446d5f662a377be691387ce3404c4b409"
ROOT = g.PAPER / REV
DIR = Path(__file__).resolve().parent
ORIGINAL = DIR / "paper-v2-20261217.csv"
SUMMARY = f"greedy-lcsh-{REV[:9]}.csv"


def csv_text(rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def index(rows):
    data = {}
    for r in rows:
        k = (r["group"], r["cohort"], r["tag"])
        require(k not in data, "duplicate row")
        data[k] = r
    return data


def comparison(rows, old):
    seen = set()
    output = []
    for row in rows:
        group, part = row["group"], row["cohort"]
        require(
            (group, part) not in seen
            and row["sha"] == REV
            and row["variant"] == "context"
            and row["mode"] == "greedy"
            and row["tag"] == g.V2,
            "wrong release row",
        )
        seen.add((group, part))
        before = old[group, part, g.V2]
        sampling = old[group.removesuffix("greedy") + "sampling", part, g.V2]
        pure = old.get((group, part, "dflash2-v2"))
        require((pure is not None) == (row["model"] == OURO14), "wrong Pure scope")
        values = {
            k: row[k]
            for k in (
                "group",
                "model",
                "dataset",
                "requested_batch",
                "batch",
                "cohort",
                "host",
                "uuid",
                "input_hash",
                "history_hash",
                "sha",
                "ar_sha",
                "draft_sha256",
                "whole_decode_tok_s",
                "ar_whole_decode_tok_s",
                "speedup_over_ar",
                "accept_length",
            )
        }
        for name, ref in (("old", before), ("sampling", sampling), ("pure", pure)):
            if ref is None:
                continue
            require(
                all(
                    str(row[k]) == ref[k]
                    for k in (
                        "model",
                        "dataset",
                        "requested_batch",
                        "batch",
                        "cohort",
                        "samples",
                        "input_hash",
                        "draft_sha256",
                    )
                ),
                "different source or draft",
            )
            comparable = ref["history_hash"] == row["history_hash"]
            device = all(ref[k] == row[k] for k in ("uuid", "host"))
            for k in (
                "sha",
                "host",
                "uuid",
                "history_hash",
                "whole_decode_tok_s",
                "speedup_over_ar",
                "accept_length",
            ):
                values[name + "_" + k] = ref[k]
            values[name + "_same_device"] = int(device)
            values[name + "_same_history"] = int(comparable)
            if comparable:
                values[name + "_length_delta"] = row["accept_length"] - float(
                    ref["accept_length"]
                )
        output.append(values)
    return output


def inputs(sub, job, cases):
    for i, case in enumerate(cases):
        for turn in range(1 + int(case["dataset"] == "MT-Bench")):
            ids = read_case(sub, job, case, i, turn, None)
            yield i, turn, ids, set(case["stops"])


def preflight(folder, row):
    a = read(folder / "preflight.json")
    u = row["uuid"]
    card = a["gpus"][u]
    i = row["gpu_index"]
    require(
        a["memory_limit_mib"] == 4
        and a["host"] == row["host"]
        and a["uuid"] == u
        and u in a["idle"]
        and card["index"] == i
        and 0 <= card["memory"] <= 4
        and card["util"] == 0
        and all(r[0] != u for r in a["apps"])
        and [r[1:] for r in a["pmon"] if r[0] == str(i)] == [["-", "-"]],
        "invalid preflight",
    )
    launch = read(folder / "launch.json")
    listener = read(folder / "listener.json")
    cmd = launch["command"]
    require(
        launch["uuid"] == u
        and launch["host"] == row["host"]
        and launch["pid"] == listener["pid"]
        and int(cmd[cmd.index("--port") + 1]) == listener["port"]
        and listener["index"] == listener["port"] % 8 == i
        and f"pid={launch['pid']}," in listener["owner"]
        and cmd[cmd.index("--mem-fraction-static") + 1] == "0.88"
        and cmd[cmd.index("--ouro-decode-profile") + 1] == "optimized",
        "wrong service",
    )
    if row["tag"] == g.V2:
        require(
            cmd[cmd.index("--speculative-algorithm") + 1] == "LCSH"
            and cmd[cmd.index("--speculative-draft-model-path") + 1]
            == str(g.draft(row["model"], g.V2)[0]),
            "wrong draft path",
        )
    else:
        require("--speculative-algorithm" not in cmd, "not AR")
    bench.verify_info(read(folder / "info.json"), cmd)


def verify_raw(row, seen):
    sub = ROOT / row["group"] / row["cohort"]
    spec = g.SPECS[row["group"]]
    original_job, cases = original(spec, row["cohort"])
    job = read(sub / "job.json")
    require(
        job["input_sha256"] == row["input_hash"] == original_job["input_sha256"]
        and job["env"]["sha"] == REV
        and not job["sampling"]
        and job["limit"] == 128,
        "job drift",
    )
    if row["dataset"] == "MT-Bench":
        require(
            g.history(sub, len(cases)) == row["history_hash"], "second turn changed"
        )
    ar_folder = Path(row["ar_source"])
    ar = read(ar_folder / "result.json")
    for folder, result in ((ar_folder, ar), (sub / g.V2, row)):
        if result["sha"] == REV:
            preflight(folder, result)
        items = []
        for i, turn, ids, stops in inputs(sub, job, cases):
            data = read(folder / f"{i}-{turn}-0.json")
            require(
                all(
                    data[k] == result[k]
                    for k in (
                        "sha",
                        "method",
                        "host",
                        "uuid",
                        "dataset",
                        "input_hash",
                        "clock",
                        "draft_sha256",
                    )
                )
                and (data["index"], data["turn"], data["rep"]) == (i, turn, 0),
                "request drift",
            )
            bench.validate(data, ids, stops, job["limit"])
            for raw, tokens, prompt in zip(
                data["raw"], data["output_ids"], ids, strict=True
            ):
                require(
                    raw["rid"] not in seen
                    and raw["output_ids"] == tokens
                    and raw["meta"]["prompt_tokens"] == len(prompt)
                    and raw["meta"]["completion_tokens"] == len(tokens),
                    "stream drift",
                )
                seen.add(raw["rid"])
            items.append(data)
        require(
            all(result[k] == v for k, v in report.reduce_rows(items).items()),
            "raw metrics drift",
        )
    audit = read(sub / "audit.json")
    require(
        row["first_differences"] == len(audit["first_differences"])
        and row["comparable"] == audit["comparable"]
        and row["stop_changes"] == audit["stop_changes"],
        "audit drift",
    )


def generate(rows, final):
    with ORIGINAL.open() as f:
        old = index(csv.DictReader(f))
    checks = comparison(rows, old)
    complete = {m: 0 for m in (OURO14, OURO26)}
    for name, s in g.SPECS.items():
        segments = [r for r in rows if r["group"] == name]
        if not segments and not final:
            continue
        require(
            [(r["cohort"], r["batch"]) for r in segments]
            == [(k, b) for k, b, n in parts(s)],
            "missing or invalid cohort",
        )
        complete[s["model"]] += 1
    require(
        len(complete) == 2
        and (not final or (list(complete.values()) == [15, 15] and len(rows) == 38)),
        "incomplete campaign",
    )
    return {SUMMARY: csv_text(rows), "comparison.csv": csv_text(checks)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--show", choices=(SUMMARY, "comparison.csv"))
    args = parser.parse_args()
    data = g.ledger(ROOT)
    files = generate(data, args.final)
    if args.audit:
        seen = set()
        for row in data:
            verify_raw(row, seen)
        print("verified requests", len(seen), file=sys.stderr)
    if args.final:
        require(
            (ROOT / SUMMARY).read_bytes() == files[SUMMARY].encode(),
            "controller CSV drift",
        )
    if args.show:
        sys.stdout.write(files[args.show])
    else:
        for name, body in files.items():
            print(name, len(data), digest(body.encode()))
