"""Build a complete primary table and focused views with explicit AR provenance."""

import argparse
from collections import Counter, defaultdict
from math import isclose

import paper_follow as p
import paper_repair_follow as f
from paper_repair_plan import D14, ENGINE, SHA, V2, require
from paper_repair_tables import RETEST, same_pair
from paper_schema import OURO14, OURO26, V2_WEIGHT

PRIMARY = "paper-main-20261217.csv"
SAMPLING = "paper-sampling-20261217.csv"
DRAFTS = "paper-v2-20261217.csv"
EXPECTED = {PRIMARY: (724, 193), SAMPLING: (75, 20), DRAFTS: (90, 24)}
BASELINE = p.FILES[p.MAIN]
METHODS = p.FILES[p.METHODS]
MEASURES = [
    "whole_decode_tok_s",
    "live_B_tok_s",
    "unaligned_decode_tok_s",
    "e2e_tok_s",
    "accept_length",
    "emit_per_row",
    "accept_rate",
    "accepted_draft_tokens",
    "verified_draft_tokens",
    "verify_cycles",
    "active_row_cycles",
    "prefill_s",
    "decode_s",
    "unaligned_decode_s",
    "live_B_seconds",
    "e2e_s",
    "prompt_tokens",
    "output_tokens",
    "decode_tokens",
    "whole_decode_tokens",
    "live_B_tokens",
    "ms_per_cycle_median",
    "draft_ms_median",
    "verify_ms_median",
]


def read(name):
    return p.parse((p.DIR / name).read_text())


def records(rows):
    result = defaultdict(dict)
    for r in rows:
        key = f.group(r), r["cohort"]
        tag = r.get("tag", r["method"])
        require(tag not in result[key], "duplicate cohort method")
        result[key][tag] = r
    return result


def stats(rows):
    counts = Counter(r["cohort"] for r in rows)
    return counts["full"], counts["tail"]


def checked(row, ar, batch, samples):
    same_pair(ar, row)
    require(
        int(row["batch"]) == batch and int(row["samples"]) == samples,
        "incorrect cohort size",
    )
    require(
        row["sha"] in (SHA, ENGINE) and ar["sha"] in (SHA, ENGINE),
        "wrong serving version",
    )
    for k, n, d in (
        ("whole_decode_tok_s", "whole_decode_tokens", "decode_s"),
        ("live_B_tok_s", "live_B_tokens", "live_B_seconds"),
        ("unaligned_decode_tok_s", "decode_tokens", "unaligned_decode_s"),
        ("e2e_tok_s", "output_tokens", "e2e_s"),
        ("accept_length", "decode_tokens", "active_row_cycles"),
        ("emit_per_row", "decode_tokens", "active_row_cycles"),
        ("accept_rate", "accepted_draft_tokens", "verified_draft_tokens"),
    ):
        if float(row[d]):
            require(
                isclose(float(row[k]), float(row[n]) / float(row[d]), rel_tol=1e-10),
                "metric drift " + k,
            )
        else:
            require(not row[k] and float(row[n]) == 0, "invalid empty " + k)


def assemble():
    old = f.read_old()
    states, rows = read(f.STATUS), read(f.SUMMARY)
    ledger, observed = f.validate(states, rows, old, {})
    matrix = f.coverage(ledger, observed, old)
    require(matrix == read(f.MATRIX), "stale coverage file")
    originals = {f.group(r): r for r in old[p.MATRIX]}
    data = {k: records(old[k]) for k in (BASELINE, METHODS, RETEST)}
    data[f.SUMMARY] = records(rows)
    data[p.v2.SUMMARY] = records(read(p.v2.SUMMARY))
    out = {k: [] for k in EXPECTED}
    for s in matrix:
        name = s["group"]
        src = originals[name]
        base = BASELINE if s["primary"] == "archive" else f.SUMMARY
        tail = int(src["tail_rows"])
        turns = int(src["turns"])
        size = int(src["batch"])
        parts = [("full", size, (int(src["source_rows"]) - tail) * turns)]
        if tail:
            parts.append(("tail", tail, tail * turns))

        def emit(view, source, tag, *, s=s, name=name, parts=parts):
            ar_source = METHODS if source in (RETEST, p.v2.SUMMARY) else source
            lookup = (
                "lcsh-dflash2"
                if source in (RETEST, p.v2.SUMMARY) and tag == V2
                else tag
            )
            first = None
            for cohort, bs, n in parts:
                key = (name, cohort)
                ar = data[ar_source][key]["ar"]
                row = data[source][key][lookup]
                checked(row, ar, bs, n)
                device = (row["host"], row["uuid"])
                if first is None:
                    first = device
                require(first == device, "tail changed GPU")
                if view == PRIMARY:
                    require(
                        device == (s["primary_host"], s["primary_uuid"]),
                        "primary GPU mismatch",
                    )
                if view == SAMPLING or (view == DRAFTS and row["mode"] == "sampling"):
                    require(row["sha"] == ENGINE, "expected optimized Sampling")
                if tag.endswith("-v2"):
                    want = D14 if row["model"] == OURO14 else V2_WEIGHT
                    require(row["draft_sha256"] == want, "v2 weight mismatch")
                out[view].append(
                    {
                        "group": name,
                        **{
                            k: row[k]
                            for k in (
                                "model",
                                "dataset",
                                "mode",
                                "requested_batch",
                                "batch",
                                "cohort",
                                "samples",
                                "method",
                            )
                        },
                        "tag": tag,
                        "source_csv": source,
                        "ar_source_csv": ar_source,
                        **{
                            k: row.get(k, "")
                            for k in (
                                "host",
                                "gpu_index",
                                "uuid",
                                "sha",
                                "ops_sha",
                                "draft_sha256",
                                "input_hash",
                                "history_hash",
                                "clock",
                            )
                        },
                        "ar_sha": ar["sha"],
                        "ar_whole_decode_tok_s": ar["whole_decode_tok_s"],
                        "speedup_over_ar": row["speedup_over_ar"],
                        **{k: row.get(k, "") for k in MEASURES},
                    }
                )

        if s["primary"] != "pending":
            tags = (
                src["methods"].split("|")
                if base == BASELINE
                else ledger[name]["methods"].split("|")
            )
            for tag in tags:
                emit(PRIMARY, base, tag)
        if s["mode"] == "sampling":
            for col, tag in (("lcs_sampling", "lcs"), ("ouro26_lcsh_v2", V2)):
                if s[col] in ("archive", "paired"):
                    emit(SAMPLING, RETEST if s[col] == "archive" else f.SUMMARY, tag)
        if s["model"] == OURO14:
            for col, tag in (("ouro14_pure_v2", "dflash2-v2"), ("ouro14_lcsh_v2", V2)):
                if s[col] == "paired":
                    emit(DRAFTS, f.SUMMARY, tag)
        if s["model"] == OURO26 and s["ouro26_lcsh_v2"] in ("archive", "paired"):
            source = RETEST if s["mode"] == "sampling" else p.v2.SUMMARY
            emit(DRAFTS, source if s["ouro26_lcsh_v2"] == "archive" else f.SUMMARY, V2)
    return out, states


def final_files(out, states):
    require(
        len(states) == 48 and all(r["status"] == "complete" for r in states),
        "campaign incomplete",
    )
    for key, expected in EXPECTED.items():
        rows = out[key]
        require(stats(rows) == expected, "incomplete view " + key)
        require(
            len({(r["group"], r["tag"], r["cohort"]) for r in rows})
            == sum(expected)
            == len(rows),
            "duplicate method",
        )
    require(len({r["group"] for r in out[PRIMARY]}) == 120, "incomplete main table")
    require(
        Counter(r["tag"] for r in out[SAMPLING] if r["cohort"] == "full")
        == {"lcs": 60, V2: 15},
        "missing retest",
    )
    for model, tag in ((OURO14, "dflash2-v2"), (OURO14, V2), (OURO26, V2)):
        require(
            stats([r for r in out[DRAFTS] if r["model"] == model and r["tag"] == tag])
            == (30, 8),
            "missing v2",
        )
    return {key: f.csv_text(rows) for key, rows in out.items()}


def export():
    out, states = assemble()
    for key, rows in out.items():
        print(key, stats(rows))
    return final_files(out, states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    files = export()
    if args.write:
        p.safe_head()
        for name, content in files.items():
            path = p.DIR / name
            if path.exists():
                require(
                    path.read_text() == content,
                    "export already exists with different contents",
                )
            else:
                with path.open("x") as stream:
                    stream.write(content)
