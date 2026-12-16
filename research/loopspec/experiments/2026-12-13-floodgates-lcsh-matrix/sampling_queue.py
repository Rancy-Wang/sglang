"""Same-device LCS Sampling retests. Read the old paper tree, write a new SHA only."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import bench
import report
import paper_progress
from campaign import jobs, key, read
from dispatch import lease
from paper_ouro14 import checksum
from paper_ouro26 import cohorts, verify_export
from paper_schema import OURO26, V2_WEIGHT, V1_26_WEIGHT, V2_SEGMENT, base_spec
from prompts import MODELS, ROOT, save
from safety import HOST, REPO, command, fast_env, identity, inventory, run_root
from sampling_trial import contexts, idle, precheck, protect
from watch_claims import A10_CARDS, PAPER, SHA, approved_device

ENGINE = "38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e"
BASE = PAPER.parent / ENGINE
HERE = Path(__file__).resolve()
HYBRID = "lcsh-dflash2"


def plan():
    for s in jobs(True):
        if s["sampling"]:
            if s["model"] == OURO26:
                yield s, HYBRID
            yield s, "lcs"


def tasks():
    old = read(PAPER / "approval.json")["env"]
    work = {}
    for s, method in plan():
        name = key(s)
        binding = read(PAPER / name / "binding.json")
        host, uuid = binding["host"], binding["uuid"]
        if (
            old["sha"] != SHA
            or binding != dict(base_spec(s), host=host, uuid=uuid, env=old)
            or not approved_device(host, uuid)
            or (s["model"] == OURO26 and host not in ("a12", "a13"))
        ):
            raise ValueError(("Wrong paper binding", name))
        tag = V2_SEGMENT if method == HYBRID else "lcs"
        for part, batch, n in cohorts(binding):
            sub = PAPER / name / part
            job = read(sub / "job.json")
            h = job["input_sha256"]
            if job != dict(
                binding, requested_batch=s["batch"], batch=batch, input_sha256=h
            ):
                raise ValueError(("Job drift", sub))
            work[f"{tag}/{name}/{part}"] = dict(
                **dict(job, stage="sampling-retest", methods=[method]),
                method=method,
                cohort=part,
                samples=n * (2 if s["datasets"] == ["MT-Bench"] else 1),
                draft_sha256=V2_WEIGHT if method == HYBRID else None,
            )
    if len({k.rsplit("/", 1)[0] for k in work}) != 75 or len(work) != 95:
        raise ValueError(("Coverage drift", len(work)))
    return work


def environment(*, verified=None):
    if (
        HOST not in ("a10", "a12", "a13")
        or Path.cwd() != REPO
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("LOOPSPEC_ADDENDUM") != "1"
        or run_root(ENGINE, True) != BASE
    ):
        raise RuntimeError("Invalid controller or NFS")
    ops = str(HERE.parents[4])
    if (
        command("git", "-C", ops, "branch", "--show-current") != "loopspec-test"
        or command("git", "--no-optional-locks", "-C", ops, "status", "--porcelain")
        or command(
            "git",
            "-C",
            ops,
            "diff",
            "--name-only",
            ENGINE,
            "HEAD",
            "--",
            "python/sglang",
        )
    ):
        raise ValueError("Operations checkout does not match the approved runtime")
    env = identity(verified=verified)
    original = read(PAPER / "approval.json")["env"]
    if (
        env["sha"] != ENGINE
        or any(env[k] != original[k] for k in ("python", "versions"))
        or original != read(PAPER / ("watch-" + HOST) / "env.json")
    ):
        raise ValueError("Unapproved runtime")
    return env


def original(task):
    src = (
        PAPER
        / key(dict(task, stage="main", batch=task["requested_batch"]))
        / task["cohort"]
    )
    if checksum(src / "cases.json") != task["input_sha256"]:
        raise ValueError(("Input drift", src))
    return src


def paired(result, ar):
    fields = (
        "host",
        "uuid",
        "input_hash",
        "model",
        "dataset",
        "mode",
        "cohort",
        "batch",
        "requested_batch",
        "prompt_tokens",
        "samples",
        "clock",
    )
    if (
        ar["method"] != "ar"
        or ar["sha"] != SHA
        or ar["clock"] != "http-stream"
        or ar["mode"] != "sampling"
        or any(result[k] != ar[k] for k in fields)
    ):
        raise ValueError("Invalid AR evidence or device pairing")
    return result["whole_decode_tok_s"] / ar["whole_decode_tok_s"]


def archived(src, method):
    if not (src / method / "done.json").is_file():
        return None
    old = read(src / "job.json")
    if old["env"]["sha"] != SHA or read(src / method / "done.json") != {"ok": True}:
        raise ValueError("Bad archive")
    summary = src.parent / "result.json"
    if summary.exists():
        data = read(summary)
        if data["issues"] or data["binding"] != read(src.parent / "binding.json"):
            raise ValueError("Archived group not approved")
        (row,) = [
            r for r in data["rows"] if r["cohort"] == src.name and r["method"] == method
        ]
    else:
        row = paper_progress.measure(src, old, method, report)
    launch = read(src / method / "launch.json")
    if (
        any(launch[k] != old[k] or row[k] != old[k] for k in ("host", "uuid"))
        or row["input_hash"] != old["input_sha256"]
        or row["sha"] != SHA
        or launch["command"][1:3] != ["-m", "sglang.launch_server"]
        or (method == "ar") != ("--speculative-algorithm" not in launch["command"])
    ):
        raise ValueError("Wrong original service")
    return row


def compare(result, ar, prev):
    speed = paired(result, ar) if ar else None
    if prev and (not ar or prev["method"] != result["method"] or prev["sha"] != SHA):
        raise ValueError("Wrong history")
    return dict(
        result,
        sha=ENGINE,
        ar_sha=SHA if ar else None,
        ar_whole_decode_tok_s=ar["whole_decode_tok_s"] if ar else None,
        speedup_over_ar=speed,
        old_sha=SHA if prev else None,
        old_draft_sha256=V1_26_WEIGHT if prev and result["method"] == HYBRID else None,
        old_whole_decode_tok_s=prev["whole_decode_tok_s"] if prev else None,
        old_accept_length=prev["accept_length"] if prev else None,
        old_accept_rate=prev["accept_rate"] if prev else None,
        old_speedup_over_ar=paired(prev, ar) if prev else None,
        new_over_old=result["whole_decode_tok_s"] / prev["whole_decode_tok_s"]
        if prev
        else None,
    )


def permitted(task):
    if task["host"] not in ("a10", "a12", "a13"):
        return False
    if not task["sampling"] or task["methods"] != [task["method"]]:
        return False
    if task["method"] == "lcs":
        return task["draft_sha256"] is None and task["model"] in MODELS
    return (
        task["method"] == HYBRID
        and task["model"] == OURO26
        and task["draft_sha256"] == V2_WEIGHT
        and task["host"] in ("a12", "a13")
    )


def same_or_write(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(("Resume mismatch", path))
    else:
        save(path, obj)


def copy_input(path, target):
    if not target.exists():
        tmp = target.with_suffix(".tmp-" + str(os.getpid()))
        tmp.write_bytes(path.read_bytes())
        tmp.replace(target)
    if checksum(target) != checksum(path):
        raise ValueError(("Input changed", path))


def prepare(sub, task, env):
    if not permitted(task) or env["sha"] != ENGINE:
        raise ValueError("Refusing any non-retest work")
    src = original(task)
    method = task["method"]
    job = dict(task, env=env, ar_engine=SHA)
    sub.mkdir(exist_ok=True, parents=True)
    same_or_write(sub / "job.json", job)
    copy_input(src / "cases.json", sub / "cases.json")
    cases = read(sub / "cases.json")
    if task["datasets"] == ["MT-Bench"]:
        for i in range(len(cases)):
            copy_input(src / f"history-{i}.json", sub / f"history-{i}.json")
    if method == HYBRID:
        verify_export()
    return job, cases


def inputs(sub, cases, job):
    for i, case in enumerate(cases):
        for turn in range(1 + int(case["dataset"] == "MT-Bench")):
            rows = read(sub / f"history-{i}.json") if turn else case["rows"]
            ids = [r["input_ids"] for r in rows]
            if (
                not case["stops"]
                or case["dataset"] != job["datasets"][0]
                or len(ids) != job["batch"]
                or job["repeats"] != 1
            ):
                raise ValueError("Batch or stop change")
            yield i, turn, ids, set(case["stops"])


def requests(sub, job, cases, run=None, guard=None):
    method = job["method"]
    missing = 0
    for i, turn, ids, stops in inputs(sub, cases, job):
        path = sub / method / f"{i}-{turn}-0.json"
        tags = dict(
            sha=ENGINE,
            draft_sha256=job["draft_sha256"],
            input_hash=job["input_sha256"],
            host=HOST,
            uuid=job["uuid"],
            method=method,
            dataset=job["datasets"][0],
            index=i,
            turn=turn,
            rep=0,
        )
        if path.exists():
            row = read(path)
            if any(row[k] != v for k, v in tags.items()):
                raise ValueError(("Invalid resumed measurement", path))
        elif run is None:
            missing += 1
            continue
        else:
            row = dict(run(ids, job["limit"], stops), **tags)
        paper_progress.validate(row, job, method)
        bench.validate(row, ids, stops, job["limit"])
        if not path.exists():
            if guard is not None:
                guard.record(path)
            save(path, row)
    return missing


def check_launch(sub, job, cases):
    folder = sub / job["method"]
    launch = read(folder / "launch.json")
    cmd = launch["command"]
    cap, calibration = contexts(cases, job)
    expected = bench.service_command(
        job["model"],
        job["method"],
        int(cmd[cmd.index("--port") + 1]),
        job["batch"],
        cap,
        calibration,
        v2=job["method"] == HYBRID,
    )
    if cmd != expected or any(launch[k] != job[k] for k in ("host", "uuid")):
        raise ValueError("Changed service flags")


def execute(name, task, env, index):
    sub = BASE / name
    method = task["method"]
    folder = sub / method
    uuid = task["uuid"]
    job, cases = prepare(sub, task, env)
    folder.mkdir(exist_ok=True)
    if any(folder.glob("yield-*.json")):
        raise RuntimeError("Unresolved competition marker")
    if requests(sub, job, cases):
        if (sub / "done.json").exists() or (folder / "done.json").exists():
            raise ValueError("Missing completed requests")
        precheck(folder, env, index, uuid)
        cap, calibration = contexts(cases, job)
        if any(
            max(map(len, ids)) + job["limit"] + 16 > cap
            for _, _, ids, _ in inputs(sub, cases, job)
        ):
            raise ValueError("Context overflow")
        clean = fast_env(uuid)
        for name_ in (
            "SGLANG_LCS_CYCLE_PROFILE",
            "SGLANG_LCS_VALIDATE_AR",
            "SGLANG_LOOPSPEC_NUCLEUS_AUDIT",
        ):
            clean.pop(name_, None)
        os.environ.clear()
        os.environ.update(clean)
        for path in ("launch.json", "info.json"):
            file = folder / path
            if file.exists():
                file.rename(file.with_name(str(time.time_ns()) + "-" + path))
        if idle(index) != uuid or (BASE / "pause").exists():
            return
        # The retest independently pins the v2 export. The original v2 checker
        # requires a complete v1 service even on interrupted paper groups.
        service = {k: v for k, v in job.items() if k != "draft_sha256"}
        with (
            protect(folder, uuid, index) as guard,
            bench.server(
                folder,
                service,
                method,
                cap,
                calibration,
                sampling_v2=method == HYBRID,
                guard=guard,
            ) as run,
        ):
            check_launch(sub, job, cases)
            run(
                [r["input_ids"] for r in cases[0]["rows"]], min(32, job["limit"]), set()
            )
            requests(sub, job, cases, run, guard)
            guard.finish()
    if any(folder.glob("yield-*.json")):
        raise RuntimeError("Unresolved competition marker")
    check_launch(sub, job, cases)
    if method == HYBRID:
        verify_export()
    src = original(task)
    if requests(sub, job, cases):
        raise ValueError("Partial requests")
    if job["datasets"] == ["MT-Bench"]:
        for i in range(len(cases)):
            if checksum(src / f"history-{i}.json") != checksum(
                sub / f"history-{i}.json"
            ):
                raise ValueError("MT-Bench history drift")
    same_or_write(folder / "done.json", {"ok": True})
    row = paper_progress.measure(sub, job, method, report)
    row.update(sha=ENGINE, draft_sha256=job["draft_sha256"])
    if row["samples"] != task["samples"]:
        raise ValueError("Incomplete batch")
    ar = archived(src, "ar")
    prev = archived(src, method)
    result = compare(row, ar, prev)
    same_or_write(sub / "result.json", result)
    print(
        "measured",
        name,
        HOST,
        uuid,
        result["whole_decode_tok_s"],
        result["speedup_over_ar"],
        flush=True,
    )


def review():
    root = BASE / "diagnostics"
    proof = {}
    for file in root.glob("main*/*/*/result.json"):
        r = read(file)
        if not (
            r["env"]["sha"] == ENGINE
            and r["nucleus_exact"] > 0
            and r["phases"]
            and r["full_active_warmup"]["samples"]
        ):
            raise ValueError(("Invalid probe", file))
        name = file.parents[2].name
        model = r["model"]
        b = r["batch"]
        d = name.split("__")[2]
        if (
            model == MODELS[3]
            and b == 16
            and (r["host"] != "a10" or r["uuid"] != A10_CARDS[5])
        ):
            continue
        if not any(
            "LCS Sampling pre-captured" in p.read_text(errors="replace")
            for p in file.parent.glob("server-*.log")
        ):
            raise ValueError("No pre-capture")
        proof[model, b, d, r["method"]] = [str(file.relative_to(BASE)), checksum(file)]
    require = {(m, 16, "lcs") for m in MODELS} | {
        (MODELS[3], 8, "lcs"),
        (OURO26, 16, HYBRID),
    }
    seen = {(m, b, method) for m, b, d, method in proof}
    if require - seen or not all(
        (MODELS[3], 16, d, "lcs") in proof for d in ("MATH-500", "HumanEval")
    ):
        raise ValueError(("Missing GPU evidence", require - seen))
    files = []
    for filename, expected in (
        ("a12-official.log", "OK"),
        ("a12-cpu.log", "OK"),
        ("a12-arp.log", "All target laws equal AR 16 128256"),
        ("a12-hybrid.log", "conditional selector OK"),
    ):
        path = root / filename
        if not path.read_text().strip().endswith(expected):
            raise ValueError(filename)
        files.append([str(path.relative_to(BASE)), checksum(path)])
    graphs = [
        p
        for p in root.glob("graph-*/test.log")
        if "Graph replay, bank ownership and top-p OK" in p.read_text()
    ]
    if not graphs:
        raise ValueError("Missing CUDA Graph tests")
    files.append([str(graphs[0].relative_to(BASE)), checksum(graphs[0])])
    return files + list(proof.values())


def approve(env, token):
    if HOST != "a12" or token != ENGINE:
        raise ValueError("Expected exact reviewed runtime")
    files = review()
    verify_export(targets=True)
    for t in tasks().values():
        if not permitted(t):
            raise ValueError("Outside retest scope")
        original(t)
    receipt = dict(
        env=env, old_sha=SHA, points=75, sha256=files, draft_sha256=V2_WEIGHT
    )
    same_or_write(BASE / "sampling-approval.json", receipt)
    print("approved", ENGINE, len(files), "artifacts")


def require(env):
    receipt = read(BASE / "sampling-approval.json")
    if (
        receipt["env"] != env
        or receipt["old_sha"] != SHA
        or receipt["points"] != 75
        or receipt["draft_sha256"] != V2_WEIGHT
        or not receipt["sha256"]
        or any(checksum(BASE / p) != h for p, h in receipt["sha256"])
    ):
        raise ValueError("Unverified Sampling revision")


def state(name, t):
    sub = BASE / name
    if (sub / "result.json").exists():
        return (
            "complete"
            if read(sub / "result.json")["ar_sha"] == SHA
            else "measured_without_ar"
        )
    if (sub / "failure.json").exists():
        return "failed"
    if (BASE / "locks" / name / "owner.json").exists():
        return "running"
    src = PAPER / name.split("/", 1)[1]
    if not (src / "ar/done.json").exists():
        # Preserve independent tail measurements, withhold missing AR ratios.
        if t["cohort"] != "tail" or not (src.parent / "full/ar/done.json").exists():
            return "await_ar"
    return "ready"


def run_one(name):
    gate = read(BASE / "sampling-approval.json")
    env = environment(verified=gate["env"])
    require(env)
    t = tasks()[name]
    if not permitted(t) or t["host"] != HOST or (BASE / "pause").exists():
        raise RuntimeError("Unapproved job")
    uuid = t["uuid"]
    index = inventory()["gpus"][uuid]["index"]
    with lease(ROOT / "locks" / uuid) as device:
        if not device or state(name, t) != "ready" or idle(index) != uuid:
            return
        with lease(BASE / "locks" / name) as mine:
            if not mine or (BASE / name / "result.json").exists():
                return
            sub = BASE / name
            sub.mkdir(parents=True, exist_ok=True)
            print("start", time.time(), name, HOST, uuid, flush=True)
            started = time.time_ns()
            try:
                execute(name, t, env, index)
            except (KeyboardInterrupt, Exception):
                error = traceback.format_exc()
                yielded = any(
                    p.stat().st_mtime_ns >= started - 2_000_000_000
                    for p in (sub / t["method"]).glob("yield-*.json")
                )
                if (
                    ("Sampling service yielded" in error and not yielded)
                    or "Lost idle check" in error
                    or "Card or runtime changed" in error
                ):
                    save(sub / f"deferred-{started}.json", dict(reason=error))
                    print("deferred", name, flush=True)
                    return
                save(sub / "failure.json", dict(reason=error, time=time.time()))
                raise


def priority(name, t):
    return (
        t["method"] != HYBRID,
        not (t["model"] == MODELS[3] and t["requested_batch"] == 16),
        not (PAPER / name.split("/", 1)[1] / "ar/done.json").exists(),
        t["cohort"] != "full",
        t["samples"] // t["batch"],
        name,
    )


def controller(env):
    require(env)
    work = {name: t for name, t in tasks().items() if t["host"] == HOST}
    children = {}
    with lease(BASE / "controllers" / HOST) as active:
        if not active:
            raise RuntimeError("Controller already running")
        print("controller", HOST, len(work), env, flush=True)
        while True:
            try:
                for uuid, p in list(children.items()):
                    if p.poll() is not None:
                        print("exit", p.pid, p.returncode, flush=True)
                        del children[uuid]
                data = inventory()
                save(BASE / f"inventory-{HOST}.json", data)
                if not (BASE / "pause").exists():
                    for uuid in data["idle"]:
                        if uuid in children or (ROOT / "locks" / uuid).exists():
                            continue
                        candidates = [
                            n
                            for n, t in work.items()
                            if t["uuid"] == uuid and state(n, t) == "ready"
                        ]
                        if not candidates:
                            continue
                        name = min(candidates, key=lambda n: priority(n, work[n]))
                        child = subprocess.Popen(
                            [sys.executable, "-u", str(HERE), "--run", name],
                            stdin=subprocess.DEVNULL,
                            start_new_session=True,
                        )
                        children[uuid] = child
                        print(
                            "dispatch", time.time(), name, uuid, child.pid, flush=True
                        )
            except Exception:
                traceback.print_exc()
            time.sleep(4)


def snapshot(work):
    out = []
    states = []
    for name, t in work.items():
        sub = BASE / name
        folder = sub / t["method"]
        status = state(name, t)
        total = t["samples"] // t["batch"]
        written = (
            total
            if status in ("complete", "measured_without_ar")
            else (
                len(list(folder.glob("[0-9]*-[01]-0.json"))) if folder.exists() else 0
            )
        )
        states.append(
            dict(
                model=t["model"],
                dataset=t["datasets"][0],
                requested_batch=t["requested_batch"],
                batch=t["batch"],
                mode="sampling",
                cohort=t["cohort"],
                method=t["method"],
                host=t["host"],
                uuid=t["uuid"],
                sha=ENGINE,
                source_sha=SHA,
                input_hash=t["input_sha256"],
                draft_sha256=t["draft_sha256"],
                status=status,
                requests=written,
                total_requests=total,
            )
        )
        if status in ("complete", "measured_without_ar"):
            r = read(sub / "result.json")
            check = states[-1]
            if any(
                r[k] != v
                for k, v in check.items()
                if k not in ("status", "requests", "total_requests", "source_sha")
            ):
                raise ValueError("Mismatched summary")
            out.append(r)
    return states, out


def publish(work):
    states, rows = snapshot(work)
    grouped = {}
    counts = Counter()
    for r in states:
        group = (r["model"], r["dataset"], r["requested_batch"], r["method"])
        grouped.setdefault(group, []).append(r["status"])
        counts[r["status"]] += 1
    complete = sum(all(s == "complete" for s in parts) for parts in grouped.values())
    measured = sum(
        all(s in ("complete", "measured_without_ar") for s in parts)
        for parts in grouped.values()
    )
    report.csv_file(BASE / "sampling-status.csv", states)
    report.csv_file(BASE / "sampling-summary.csv", rows)
    lines = [
        "# LCS 与 LCSH Sampling 重测",
        "",
        f"运行时 `{ENGINE}`，对照归档 `{SHA}`。",
        f"Ouro-2.6B LCSH 使用 v2 `{V2_WEIGHT}`，旧 LCSH 列为 v1，权重和运行时均变化。",
        f"75 个方法点中，整批及所需尾批已测 {measured}，含完整同卡 AR 的有 {complete}。另有 {counts['running']} 个批组在跑，{counts['failed']} 个出错，{counts['await_ar']} 个等 AR。未配对行不算倍率。",
        "",
        "整批与尾批独立。单位为 tok/s，长度为 decode_tokens / active_row_cycles。",
        "",
        "|模型|数据集|B|批次|方法|主机|AR|旧版|新版|相对 AR|接受长度|",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]

    def fmt(x):
        return f"{x:.3f}" if x is not None else "—"

    for r in rows:
        lines.append(
            "|"
            + "|".join(
                [
                    r["model"],
                    r["dataset"],
                    str(r["requested_batch"]),
                    r["cohort"],
                    r["method"],
                    r["host"],
                    *(
                        fmt(r[k])
                        for k in (
                            "ar_whole_decode_tok_s",
                            "old_whole_decode_tok_s",
                            "whole_decode_tok_s",
                            "speedup_over_ar",
                            "accept_length",
                        )
                    ),
                ]
            )
            + "|"
        )
    tmp = BASE / f".sampling-report-{os.getpid()}"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(BASE / "RESULTS.md")
    print(
        time.time(),
        "paired",
        complete,
        "measured",
        measured,
        "of",
        len(grouped),
        dict(counts),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run")
    group.add_argument("--approve")
    for action in ("inspect", "watch", "report", "check"):
        group.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    if args.run:
        run_one(args.run)
        return
    env = environment()
    if args.approve:
        approve(env, args.approve)
        return
    if args.watch:
        controller(env)
        return
    if args.check:
        require(env)
        print("Sampling release verified", ENGINE)
        return
    work = tasks()
    if args.inspect:
        for t in work.values():
            if not permitted(t):
                raise ValueError("Invalid plan")
            original(t)
        states, rows = snapshot(work)
        print(
            "checked",
            len(work),
            "cohorts",
            len(rows),
            "rows",
            Counter((r["host"], r["status"]) for r in states),
        )
        return
    require(env)
    with lease(BASE / "controllers" / "report") as mine:
        if not mine:
            raise RuntimeError("Already publishing")
        while True:
            publish(work)
            time.sleep(20)


if __name__ == "__main__":
    main()
