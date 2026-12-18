"""Same-card Greedy head ablation. Diagnostic rows never enter the paper table."""

import argparse
import os
import re
import time
from pathlib import Path

import bench
import report
from campaign import jobs, key, read
from dispatch import lease
from paper_ouro14 import checksum
from paper_repair import CARDS, exclusive
from paper_repair_plan import BASE as OLD
from paper_repair_plan import (
    OPS,
    SHA,
    V2,
    check_exports,
    draft,
    environment,
    original,
    require,
)
from paper_schema import OURO14, OURO26
from prompts import ROOT, save
from safety import HOST, NFS, PAPER, REPO, command, fast_env, identity, inventory
from sampling_guard import protect

CONTEXT = "SGLANG_LCSH_GREEDY_HEAD_CONTEXT"
VARIANTS = {"context": "1", "tokens": "0"}
HOSTS = ("a10", "a11", "a12", "a13")


def work():
    result = {
        key(s): s
        for s in jobs(True)
        if s["model"] in (OURO14, OURO26) and not s["sampling"]
    }
    require(len(result) == 30, "bad matrix")
    return result


def current():
    require(
        HOST in HOSTS
        and Path.cwd() == REPO == OPS
        and not os.environ["CUDA_VISIBLE_DEVICES"],
        "wrong controller",
    )
    require(
        command("findmnt", "-n", "-T", str(PAPER), "-o", "SOURCE,FSTYPE").split()
        == [NFS, "nfs4"],
        "wrong NFS",
    )
    env = identity()
    old = environment(SHA)
    require(
        env["sha"] != SHA
        and env["python"] == old["python"]
        and env["versions"] == old["versions"],
        "runtime mismatch",
    )
    dest = PAPER / env["sha"]
    require(
        dest.resolve() == dest and not (dest / "pause").exists(),
        "inactive or redirected archive",
    )
    return env, dest


def scan():
    start = time.time()
    s = inventory()
    require(time.time() - start < 8 and len(s["gpus"]) == 8, "unreliable GPU poll")
    if HOST in CARDS:
        require(
            {g["index"]: u for u, g in s["gpus"].items()}
            == dict(enumerate(CARDS[HOST])),
            "wrong cards",
        )
    return s


def prepare(folder, job, index):
    folder.mkdir(exist_ok=True, parents=True)
    env, uuid = job["env"], job["uuid"]
    require(
        identity(verified=env) == env
        and folder.resolve().is_relative_to(PAPER / env["sha"]),
        "drift",
    )
    info = {
        "memory": command("free", "-h"),
        "listeners": command("ss", "-ltnH"),
        "disk": command("df", "-h", str(PAPER), "/"),
        "processes": command(
            "ps", "-eo", "user,pid,comm,%cpu,%mem", "--sort=-%cpu"
        ).splitlines()[:16],
    }
    for _ in range(6):
        s = scan()
        if (PAPER / env["sha"] / "pause").exists():
            raise InterruptedError("paused")
        if uuid in s["idle"] and s["gpus"][uuid]["index"] == index:
            break
        time.sleep(1)
    else:
        raise InterruptedError("GPU not free")
    save(
        folder / "preflight.json",
        dict(**s, **info, uuid=uuid, env=env, memory_limit_mib=4),
    )
    fast = fast_env(uuid)
    for k in (
        "SGLANG_LCS_CYCLE_PROFILE",
        "SGLANG_LCS_VALIDATE_AR",
        "SGLANG_LOOPSPEC_NUCLEUS_AUDIT",
        "SGLANG_LCS_PRECAPTURE_SAMPLING",
        CONTEXT,
    ):
        fast.pop(k, None)
    os.environ.clear()
    os.environ.update(fast)


def reuse_control(revision, folder, job, cases, tag, weight):
    require(
        bool(re.fullmatch("[0-9a-f]{40}", revision)) and tag in ("ar", "dflash2"),
        "not a control",
    )
    command(
        "git",
        "diff",
        "--quiet",
        revision,
        "HEAD",
        "--",
        "python/sglang",
        ":(exclude)python/sglang/srt/speculative/lcs_info.py",
        ":(exclude)python/sglang/srt/speculative/lcs_utils.py",
    )
    source = PAPER / revision / "ablation" / folder.parent.name
    for result in sorted(source.glob(f"*/{tag}/result.json"), reverse=True):
        row = read(result)
        if (row["uuid"], row["host"], row["input_hash"]) != (
            job["uuid"],
            HOST,
            job["input_sha256"],
        ):
            continue
        require(
            row["tag"] == tag
            and row["draft_sha256"] == weight
            and row["samples"] == len(cases)
            and row["model"] == job["model"]
            and row["dataset"] == job["datasets"][0]
            and row["clock"] == "http-stream"
            and not row["issues"],
            "control mismatch",
        )
        items = []
        for i, c in enumerate(cases):
            f = f"{i}-0-0.json"
            r = read(result.parent / f)
            require(
                all(
                    r[k] == row[k]
                    for k in (
                        "uuid",
                        "host",
                        "input_hash",
                        "sha",
                        "tag",
                        "draft_sha256",
                    )
                )
                and r["index"] == i,
                "incorrect request",
            )
            bench.validate(
                r, [c["rows"][0]["input_ids"]], set(c["stops"]), job["limit"]
            )
            exclusive(folder / tag / f, r)
            if tag == "ar":
                r = r["ar_control"]
            items.append({k: r.get(k) for k in (*report.SUM, *report.MED)})
        require(
            all(row[k] == v for k, v in report.reduce_rows(items).items()),
            "control metric drift",
        )
        audit, issues = report.audit_greedy(folder, tag)
        require(not issues, "control audit")
        exclusive(folder / tag / "audit.json", dict(audit, issues=issues))
        exclusive(
            folder / tag / "source.json",
            {"source": str(result), "hash": checksum(result)},
        )
        exclusive(folder / tag / "result.json", row)
        print("verified control", tag, row["sha"], row["accept_length"], flush=True)
        return row
    return None


def trial(spec, index, samples, controls=None):
    env, root = current()
    check_exports()
    job, cases = original(spec, "full")
    size = max(len(c["rows"][0]["input_ids"]) for c in cases)
    cap = max(512, ((size + job["limit"] + 127) // 64) * 64)
    cases = cases[:samples]
    state = scan()
    (uuid,) = [u for u in state["idle"] if state["gpus"][u]["index"] == index]
    with lease(ROOT / "locks" / uuid) as lock:
        require(lock, "GPU is leased")
        parent = root / "ablation" / key(spec)
        folder = parent / str(time.time_ns())
        path, sha = draft(spec["model"], V2)
        exclusive(folder / "cases.json", cases)
        job = dict(
            job,
            stage="greedy-ablation",
            methods=["ar", "dflash2", *VARIANTS],
            env=env,
            host=HOST,
            uuid=uuid,
            input_sha256=checksum(folder / "cases.json"),
            source_sha256=job["input_sha256"],
        )
        exclusive(folder / "job.json", job)
        print(folder, uuid, flush=True)
        rows = []
        for tag in job["methods"]:
            if controls and tag in ("ar", "dflash2"):
                saved = reuse_control(
                    controls, folder, job, cases, tag, None if tag == "ar" else sha
                )
                if saved is not None:
                    rows.append(saved)
                    continue
            method = tag if tag in ("ar", "dflash2") else "lcsh-dflash2"
            out = folder / tag
            prepare(out, job, index)
            if tag in VARIANTS:
                os.environ[CONTEXT] = VARIANTS[tag]
            stamp = {
                "host": HOST,
                "uuid": uuid,
                "sha": env["sha"],
                "model": job["model"],
                "dataset": spec["datasets"][0],
                "tag": tag,
                "method": method,
                "head_context": os.environ.get(CONTEXT),
                "draft_sha256": None if tag == "ar" else sha,
                "input_hash": job["input_sha256"],
                "clock": "http-stream",
            }
            exclusive(out / "variant.json", stamp)
            items = []
            with (
                protect(out, uuid, index) as guard,
                bench.server(
                    out,
                    job,
                    method,
                    cap,
                    size,
                    guard=guard,
                    paired_index=index,
                    paired_draft=None if tag == "ar" else path,
                ) as run,
            ):
                run([cases[0]["rows"][0]["input_ids"]], 32, set())
                for i, case in enumerate(cases):
                    ids = [case["rows"][0]["input_ids"]]
                    stops = set(case["stops"])
                    data = run(ids, job["limit"], stops)
                    bench.validate(data, ids, stops, job["limit"])
                    f = out / f"{i}-0-0.json"
                    save(f, dict(data, **stamp, index=i))
                    guard.record(f)
                    if tag == "ar":
                        data = data["ar_control"]
                    items.append({k: data.get(k) for k in (*report.SUM, *report.MED)})
                guard.finish()
            audit, issues = report.audit_greedy(folder, tag)
            save(out / "audit.json", dict(audit, issues=issues))
            row = dict(
                stamp,
                **report.reduce_rows(items),
                samples=len(cases),
                issues=len(issues),
                comparable=audit["comparable"],
                first_differences=len(audit["differences"]),
            )
            row["speedup_over_ar"] = (
                row["whole_decode_tok_s"] / (rows or [row])[0]["whole_decode_tok_s"]
            )
            exclusive(out / "result.json", row)
            rows.append(row)
            print(
                tag,
                *(
                    row[k]
                    for k in (
                        "accept_length",
                        "whole_decode_tok_s",
                        "speedup_over_ar",
                        "first_differences",
                        "issues",
                    )
                ),
                flush=True,
            )
        # Same questions from the previous campaign, independent of speedups.
        reference = {}
        for mode in ("greedy", "sampling"):
            src = OLD / key(dict(spec, sampling=mode == "sampling")) / "full"
            require(
                read(src / "cases.json")[:samples] == cases,
                "different historical questions",
            )
            old = [read(src / V2 / f"{i}-0-0.json") for i in range(len(cases))]
            require(
                all(r["draft_sha256"] == sha for r in old), "wrong historical weight"
            )
            reference[mode] = sum(r["decode_tokens"] for r in old) / sum(
                r["active_row_cycles"] for r in old
            )
        print("historical lengths", reference, flush=True)
        exclusive(folder / "done.json", {"rows": rows, "reference": reference})
        require(not any(r["issues"] for r in rows), "inspect AR first differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=(OURO14, OURO26))
    parser.add_argument("dataset", choices=("GSM8K", "MATH-500"))
    parser.add_argument("index", type=int)
    parser.add_argument("--controls")
    parser.add_argument("--samples", type=int, default=32, choices=(32, 64, 128))
    args = parser.parse_args()
    (spec,) = [
        s
        for s in work().values()
        if s["model"] == args.model
        and s["datasets"] == [args.dataset]
        and s["batch"] == 1
    ]
    trial(spec, args.index, args.samples, args.controls)
