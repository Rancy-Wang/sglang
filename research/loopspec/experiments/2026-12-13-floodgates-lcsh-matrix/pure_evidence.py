"""Pair the two Pure v2 modes with verified AR streams. Never mutate prior runs."""

from pathlib import Path

import bench
from campaign import jobs, key, read
from greedy_paper import history
from greedy_report import ROOT as GREEDY
from paper_ouro14 import checksum
from paper_ouro26 import DRAFT, MODEL, TARGET
from paper_repair import exclusive, read_case
from paper_repair_plan import BASE, ENGINE, PAPER, SHA, original, parts, require
from paper_repair_tables import same_pair
from paper_schema import V2_WEIGHT
from report import reduce_rows

TAG = "dflash2-v2"
RUNTIME = "e6e422b5495e87d2e47e6c6087950acfa9ff1b2b"
SPECS = {key(s): s for s in jobs(True) if s["model"] == MODEL}
require(
    len(SPECS) == 30 and sum(len(list(parts(s))) for s in SPECS.values()) == 38,
    "matrix",
)


def service(folder, job, pure):
    launch = read(folder / "launch.json")
    args = launch["command"]
    info = read(folder / "info.json")
    bench.verify_info(info, args)
    require(
        args[1:3] == ["-m", "sglang.launch_server"]
        and info["model_path"] == str(TARGET)
        and info["ouro_decode_profile"] == "optimized"
        and info["sampling_backend"] == "pytorch"
        and not info["enable_deterministic_inference"]
        and launch["uuid"] == job["uuid"]
        and launch["host"] == job["host"],
        "server, precision or device changed",
    )
    if not pure:
        require(
            "--speculative-algorithm" not in args and not info["speculative_algorithm"],
            "not AR",
        )
        return
    require(
        args.count("--speculative-algorithm") == 1
        and args[args.index("--speculative-algorithm") + 1] == "DFLASH2"
        and args[args.index("--speculative-draft-model-path") + 1] == str(DRAFT)
        and "--lcs-draft-variant" not in args
        and info["speculative_algorithm"] == "DFLASH"
        and info["speculative_draft_model_path"] == str(DRAFT)
        and info["speculative_dflash_block_size"]
        == info["speculative_num_draft_tokens"]
        == 8,
        "wrong DFLASH2 launch, worker or checkpoint",
    )


def pure_service(folder, job):
    service(folder, job, True)


def options(job, stops):
    return bench.params(job["sampling"], job["limit"], stops)


def inspect_item(item, ids, stops, job, row, seen, legacy=False):
    method = row["method"]
    require(
        item["clock"] == "http-stream"
        and all(item[k] == row[k] for k in ("uuid", "host", "dataset", "method"))
        and len(item["raw"]) == job["batch"] == len(ids)
        and method in ("ar", "dflash2"),
        "request metadata",
    )
    if not legacy:
        require(
            item["input_hash"] == row["input_hash"] == job["input_sha256"]
            and item["sha"] == row["sha"]
            and item["draft_sha256"] == (None if method == "ar" else V2_WEIGHT),
            "input, runtime or weight drift",
        )
    if row["sha"] == job["env"]["sha"] and job.get("pure26"):
        require(item["sampling_params"] == options(job, stops), "sampling law changed")
    bench.validate(item, ids, stops, job["limit"])
    for raw, out, prompt in zip(item["raw"], item["output_ids"], ids, strict=True):
        meta = raw["meta"]
        require(
            raw["rid"]
            and raw["rid"] == meta["id"]
            and raw["rid"] not in seen
            and out == raw["output_ids"]
            and raw["events"][-1][1] == meta["completion_tokens"] == len(out)
            and len(prompt) == meta["prompt_tokens"]
            and meta["finish_reason"]["type"] in ("stop", "length")
            and not meta.get("num_retractions", 0),
            "duplicate, partial or invalid HTTP stream",
        )
        seen.add(raw["rid"])
    raw = item["raw"]
    check = bench.http_metrics(
        raw, len(ids), method, bench.counts(method, raw, ""), stops
    )
    bench.validate(check, ids, stops, job["limit"])
    require(
        all(item[k] == v for k, v in check.items()), "HTTP counts or timings changed"
    )
    return {k: v for k, v in check.items() if k not in ("raw", "output_ids")}


def streams(folder, job, cases, row, seen, legacy=False):
    pure = row["method"] == "dflash2"
    service(folder, job, pure)
    chat = row["dataset"] == "MT-Bench"
    require(
        row["model"] == job["model"] == MODEL
        and row["dataset"] == job["datasets"][0]
        and row["mode"] == ("sampling" if job["sampling"] else "greedy")
        and row["clock"] == "http-stream"
        and row["samples"] == len(cases) * job["batch"] * (1 + chat)
        and row["batch"] == job["batch"]
        and row["requested_batch"] == job["requested_batch"]
        and row["host"] == job["host"]
        and row["uuid"] == job["uuid"]
        and row["input_hash"]
        == job["input_sha256"]
        == checksum(folder.parent / "cases.json")
        and row["sha"] == job["env"]["sha"]
        and (not pure or row["draft_sha256"] == V2_WEIGHT)
        and (not chat or row["history_hash"] == history(folder.parent, len(cases))),
        "invalid row or history",
    )
    metrics = []
    for i, c in enumerate(cases):
        for turn in range(1 + chat):
            ids = read_case(folder.parent, job, c, i, turn, None)
            item = read(folder / f"{i}-{turn}-0.json")
            require(
                (item["index"], item["turn"], item["rep"]) == (i, turn, 0),
                "request ordinal",
            )
            metrics.append(
                inspect_item(item, ids, set(c["stops"]), job, row, seen, legacy)
            )
    require(
        len(list(folder.glob("[0-9]*-*-*.json"))) == len(metrics), "extra stream files"
    )
    require(
        all(row[k] == v for k, v in reduce_rows(metrics).items()), "reduction changed"
    )


def sources(name):
    # Most recent original card first. Include both prior candidate trees when available.
    roots = ([GREEDY] if not SPECS[name]["sampling"] else []) + [BASE, PAPER]
    found = []
    for root in roots:
        group = root / name
        proof = group / ("result.json" if root == PAPER else "done.json")
        if not proof.exists():
            continue
        done = read(proof)
        binding = read(group / "binding.json")
        require(binding == done["binding"], "old binding mismatch")
        src = group
        if root == GREEDY:
            src = Path(done["rows"][0]["ar_source"]).parents[1]
            require(src in (group, BASE / name), "invalid Greedy AR")
        require(
            src.resolve() == src and src.parent in (GREEDY, BASE, PAPER),
            "redirected history",
        )
        if any(x["uuid"] == binding["uuid"] for x in found):
            continue
        found.append(
            {"host": binding["host"], "uuid": binding["uuid"], "group": str(src)}
        )
    return found


def source_ar(name, cohort, dest, job, cases, group, seen, *, attach):
    src = group / cohort
    require(
        group.name == name
        and group.parent in (GREEDY, BASE, PAPER)
        and src.resolve() == src,
        "wrong AR path",
    )
    raw = read(src / "job.json")
    old = group.parent == PAPER
    done = read(group / ("result.json" if old else "done.json"))
    b = read(group / "binding.json")
    require(
        b == done["binding"]
        and b["host"] == job["host"]
        and b["uuid"] == job["uuid"]
        and all(
            raw[k] == job[k]
            for k in (
                "model",
                "batch",
                "datasets",
                "sampling",
                "limit",
                "repeats",
                "requested_batch",
                "host",
                "uuid",
                "input_sha256",
            )
        )
        and all(raw["env"][k] == job["env"][k] for k in ("versions", "python"))
        and raw["env"]["sha"] in (SHA, ENGINE, GREEDY.name),
        "original AR contract drift",
    )
    if old:
        require(read(src / "ar/done.json") == {"ok": True}, "incomplete AR")
        (r,) = [
            x for x in done["rows"] if x["cohort"] == cohort and x["method"] == "ar"
        ]
        ar = dict(
            r,
            tag="ar",
            draft_sha256=None,
            history_hash=history(src, len(cases))
            if job["datasets"] == ["MT-Bench"]
            else "",
        )
    else:
        ar = read(src / "ar/result.json")
        if group.parent == GREEDY:
            (peer,) = [x for x in done["rows"] if x["cohort"] == cohort]
            same_pair(ar, peer)
            require(peer["ar_source"] == str(src / "ar"), "wrong previous denominator")
        else:
            require(ar in done["rows"], "uncertified AR")
    require(
        ar["cohort"] == cohort and ar["tag"] == ar["method"] == "ar", "wrong method"
    )
    streams(src / "ar", raw, cases, ar, seen, old)
    if attach:
        if job["datasets"] == ["MT-Bench"]:
            for i in range(len(cases)):
                for f in (f"history-{i}.json", f"ar/{i}-0-0.json"):
                    exclusive(dest / f, read(src / f))
            require(
                history(dest, len(cases)) == ar["history_hash"], "copied chat drift"
            )
        exclusive(dest / "ar-source.json", {"path": str(src / "ar"), "result": ar})
    else:
        require(
            read(dest / "ar-source.json") == {"path": str(src / "ar"), "result": ar},
            "AR source drift",
        )
    return ar, src / "ar"


def contract(name, part, b, env):
    src, cases = original(SPECS[name], part)
    j = dict(
        src, env=env, host=b["host"], uuid=b["uuid"], methods=["ar", TAG], pure26=True
    )
    require(
        j["limit"] == 128 and j["repeats"] == 1 and j["stage"] == "main",
        "protocol drift",
    )
    return j, cases
