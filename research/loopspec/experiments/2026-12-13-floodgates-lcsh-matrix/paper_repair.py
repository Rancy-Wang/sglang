"""Re-pair a whole experiment group on one physical GPU, using the paper HTTP harness."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import bench
import report
from campaign import read
from dispatch import lease
from paper_ouro14 import checksum
from paper_repair_plan import (
    A11,
    BASE,
    ENGINE,
    HOST,
    PAPER,
    RETEST,
    SHA,
    check_exports,
    draft,
    engine,
    environment,
    methods,
    ops,
    original,
    parts,
    plan,
    require,
    runtime,
)
from paper_schema import OURO26, V2_SEGMENT
from prompts import ROOT, digest, render, save, tokenizer
from safety import REPO, command, fast_env, identity, inventory
from sampling_guard import protect
from watch_claims import A10_CARDS

HERE = Path(__file__).resolve()
HANDOFF = {"destination": str(BASE), "reason": "same-card re-pairing, 2026-12-17"}
CARDS = {"a10": A10_CARDS, "a11": A11}


def exclusive(path, data):
    # Link a completely written private file, never replace a binding or evidence.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}-{os.getpid()}-{time.time_ns()}")
    try:
        save(tmp, data)
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(read(path) == data, f"conflict {path}")
    finally:
        tmp.unlink(missing_ok=True)


def available(status, host):
    require(
        status["host"] == host and 0 <= time.time() - status["time"] < 8,
        "stale inventory",
    )
    devices = status["gpus"]
    require(
        {d["index"]: u for u, d in devices.items()} == dict(enumerate(CARDS[host])),
        "changed UUID",
    )
    users = {r[0] for r in status["apps"]}
    return [
        u
        for i, u in enumerate(CARDS[host])
        if u in status["idle"]
        and u not in users
        and 0 <= devices[u]["memory"] <= 4
        and devices[u]["util"] == 0
        and {tuple(row[1:]) for row in status["pmon"] if row[0] == str(i)}
        == {("-", "-")}
    ]


def census():
    start = time.time()
    state = inventory()
    require(time.time() - start <= 7, "slow NVML")
    return state, available(state, HOST)


def probe():
    version = identity()
    require(version == environment(version["sha"]), "runtime/venv drift")
    print(json.dumps(version), flush=True)


def certificate(host, rev):
    # Leave the controller's original proof intact across worker upgrades.
    return BASE / f"verified-{host}-{rev}.json"


def certify():
    rev = ops()
    for ver in (SHA, ENGINE):
        cwd, env = runtime(ver)
        subprocess.run(
            [sys.executable, str(HERE), "probe"],
            cwd=cwd,
            env=env,
            check=True,
            timeout=180,
        )
    check_exports()
    for s in plan().values():
        for part, _, _ in parts(s):
            original(s, part)
    state, free = census()
    require(
        len(state["gpus"]) == 8
        and all(
            "A100-SXM4-80GB" in line
            for line in command(
                "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"
            ).splitlines()
        ),
        "wrong hardware",
    )
    save(
        certificate(HOST, rev),
        dict(
            ops=rev,
            host=HOST,
            time=time.time(),
            state=state,
            free=free,
            versions=[environment(v) for v in (SHA, ENGINE)],
        ),
    )
    print("verified", HOST, rev, len(free), flush=True)


def handoff():
    # Use only existing control paths. No old result, binding or input is written.
    rev = ops()
    for h in CARDS:
        require(read(certificate(h, rev))["ops"] == rev, "missing host verification")
    for name, s in plan().items():
        if s["model"] != OURO26 or s["sampling"]:
            continue
        for root in (PAPER, PAPER / V2_SEGMENT):
            if (root / name / "result.json").is_file():
                continue
            lock = root / "locks" / name
            if lock.exists():
                require(
                    (lock / "repair-hold").exists()
                    and not (lock / "owner.json").exists(),
                    "original group active",
                )
            else:
                lock.mkdir()
            exclusive(lock / "repair-hold", HANDOFF)
    exclusive(RETEST / "pause", HANDOFF)
    require(
        not list((RETEST / "locks").glob("**/owner.json")), "active original retest"
    )
    for name, s in plan().items():
        if s["model"] == OURO26 and s["sampling"]:
            require(
                (PAPER / V2_SEGMENT / "locks" / name / "sampling-hold").exists(),
                "old sampling not paused",
            )
            require(
                (PAPER / name / "result.json").exists()
                or (PAPER / "locks" / name / "sampling-hold").is_file(),
                "old primary not paused",
            )
    exclusive(BASE / "handoff.json", HANDOFF)
    print("handoff", len(plan()), flush=True)


def approved(rev):
    require(
        read(BASE / "handoff.json") == read(RETEST / "pause") == HANDOFF, "handoff lost"
    )
    v = read(certificate(HOST, rev))
    require(
        v["ops"] == rev and v["versions"] == [environment(x) for x in (SHA, ENGINE)],
        "verification drift",
    )


def precheck(folder, uuid, env):
    info = dict(
        memory=command("free", "-h"),
        listeners=command("ss", "-ltnH"),
        disk=command("df", "-h", str(BASE), "/"),
        processes=command(
            "ps", "-eo", "user,pid,comm,%cpu,%mem", "--sort=-%cpu"
        ).splitlines()[:16],
    )
    state, free = census()
    if uuid not in free or (BASE / "pause").exists():
        raise InterruptedError("device no longer idle")
    save(
        folder / "preflight.json",
        dict(**state, **info, uuid=uuid, env=env, memory_limit_mib=4),
    )


def paired(row, ar):
    require(
        ar["method"] == "ar"
        and row["clock"] == "http-stream"
        and all(
            row[k] == ar[k]
            for k in (
                "host",
                "uuid",
                "sha",
                "model",
                "dataset",
                "requested_batch",
                "batch",
                "mode",
                "cohort",
                "input_hash",
                "history_hash",
                "samples",
                "prompt_tokens",
                "clock",
            )
        ),
        "invalid denominator",
    )
    require(
        ar["whole_decode_tok_s"] > 0 and row["whole_decode_tok_s"] > 0,
        "empty throughput",
    )
    return dict(
        row,
        ar_whole_decode_tok_s=ar["whole_decode_tok_s"],
        speedup_over_ar=row["whole_decode_tok_s"] / ar["whole_decode_tok_s"],
    )


def read_case(sub, job, case, i, turn, tok):
    rows = case["rows"]
    if turn:
        first = read(sub / "ar" / f"{i}-0-0.json")["output_ids"]
        history = sub / f"history-{i}.json"
        if tok is not None:
            external = [
                render(tok, job["model"], r["turns"], a)
                for r, a in zip(rows, first, strict=True)
            ]
            exclusive(history, external)
        rows = read(history)
        require([row["history"] for row in rows] == first, "MT second turn drift")
    return [r["input_ids"] for r in rows]


def evidence(folder, job, tag, cases, guard=None, run=None):
    method = tag.removesuffix("-v2")
    dataset = job["datasets"][0]
    chat = dataset == "MT-Bench"
    tok = tokenizer(job["model"]) if run and chat and method == "ar" else None
    items = []
    for i, case in enumerate(cases):
        for turn in range(2 if chat else 1):
            f = folder / f"{i}-{turn}-0.json"
            ids = read_case(folder.parent, job, case, i, turn, tok)
            stops = set(case["stops"])
            stamp = dict(
                host=HOST,
                uuid=job["uuid"],
                sha=job["env"]["sha"],
                input_hash=job["input_sha256"],
                method=method,
                index=i,
                turn=turn,
                rep=0,
                dataset=dataset,
                draft_sha256=job["draft_sha256"],
            )
            if f.is_file():
                row = read(f)
                require(
                    all(row[k] == value for k, value in stamp.items()),
                    "request binding changed",
                )
            else:
                require(run is not None and guard is not None, "missing request")
                guard.ready()
                if (BASE / "pause").exists():
                    raise InterruptedError("paused")
                row = dict(run(ids, job["limit"], stops), **stamp)
                bench.validate(row, ids, stops, job["limit"])
                guard.ready()
                save(f, row)
                guard.outputs.append(f)
                guard.ready()
            require(
                row["clock"] == "http-stream" and len(ids) == job["batch"],
                "wrong batch",
            )
            bench.validate(row, ids, stops, job["limit"])
            items.append({k: row.get(k) for k in (*report.SUM, *report.MED)})
    return items


def measure(sub, binding, part, cases, tag, ops_rev):
    folder = sub / tag
    model = binding["model"]
    method = tag.removesuffix("-v2")
    path, sha = draft(model, tag)
    job = dict(read(sub / "job.json"), draft_sha256=sha)
    uuid = job["uuid"]
    env = job["env"]
    index = binding["index"]
    summary = folder / "result.json"
    if summary.is_file():
        result = read(summary)
        require(
            result["host"] == HOST
            and result["uuid"] == uuid
            and result["sha"] == env["sha"]
            and result["draft_sha256"] == sha
            and result["input_hash"] == job["input_sha256"]
            and result["tag"] == tag,
            "checkpoint changed",
        )
        return result
    folder.mkdir(exist_ok=True)
    if sha:
        source = path or Path.home() / "models" / (model + "-DFlash2")
        require(checksum(source / "model.safetensors") == sha, "weight mismatch")
    size = max(len(r["input_ids"]) for c in cases for r in c["rows"])
    context = max(size, 2048) if job["datasets"] == ["MT-Bench"] else size
    cap = max(512, ((context + job["limit"] + 127) // 64) * 64)
    service = {k: v for k, v in job.items() if k != "draft_sha256"}
    if job["sampling"] and method in ("lcs", "lcsh-dflash2"):
        service["stage"] = "sampling-retest"
    for name in ("launch.json", "info.json", "preflight.json", "listener.json"):
        old = folder / name
        if old.exists():
            old.rename(folder / f"{time.time_ns()}-{name}")
    precheck(folder, uuid, env)
    with (
        protect(folder, uuid, index) as guard,
        bench.server(
            folder,
            service,
            method,
            cap,
            size,
            guard=guard,
            paired_draft=path,
            paired_index=index,
        ) as run,
    ):
        launch = read(folder / "launch.json")
        cmd = launch["command"]
        require(
            launch["uuid"] == uuid
            and launch["host"] == HOST
            and cmd
            == bench.service_command(
                model,
                method,
                int(cmd[cmd.index("--port") + 1]),
                job["batch"],
                cap,
                size,
                paired_draft=path,
            ),
            "launch drift",
        )
        if sha:
            require(
                cmd[cmd.index("--speculative-draft-model-path") + 1] == str(source),
                "wrong draft",
            )
        run([x["input_ids"] for x in cases[0]["rows"]], min(32, job["limit"]), set())
        evidence(folder, job, tag, cases, guard, run)
        guard.finish()
    require(not list(folder.glob("yield-*.json")), "unresolved yield")
    items = evidence(folder, job, tag, cases)
    history_hash = (
        digest(
            b"".join(
                (sub / f"history-{i}.json").read_bytes() for i in range(len(cases))
            )
        )
        if job["datasets"] == ["MT-Bench"]
        else ""
    )
    row = dict(
        model=model,
        dataset=job["datasets"][0],
        mode="sampling" if job["sampling"] else "greedy",
        requested_batch=job["requested_batch"],
        batch=job["batch"],
        cohort=part,
        method=method,
        tag=tag,
        host=HOST,
        gpu_index=index,
        uuid=uuid,
        sha=env["sha"],
        draft_sha256=sha,
        input_hash=job["input_sha256"],
        history_hash=history_hash,
        clock="http-stream",
        samples=job["batch"] * len(items),
        ops_sha=ops_rev,
        **report.reduce_rows(items),
    )
    row = paired(row, row if method == "ar" else read(sub / "ar/result.json"))
    exclusive(summary, row)
    print("measured", sub.parent.name, part, tag, row["whole_decode_tok_s"], flush=True)
    return row


def ready(name, uuid):
    group = BASE / name
    if (
        (group / "done.json").exists()
        or (BASE / "leases" / name).exists()
        or (group / "failed.json").exists()
    ):
        return False
    b = group / "binding.json"
    return not b.exists() or (read(b)["host"], read(b)["uuid"]) == (HOST, uuid)


def worker(name, index):
    rev = ops()
    approved(rev)
    s = plan()[name]
    uuid = CARDS[HOST][index]
    env = environment(engine(s))
    require(REPO == Path.cwd() and identity(verified=env) == env, "runtime mismatch")
    group = BASE / name
    with lease(ROOT / "locks" / uuid) as device:
        if not device or not ready(name, uuid):
            return
        with lease(BASE / "leases" / name) as acquired:
            if (
                not acquired
                or (group / "done.json").exists()
                or (BASE / "pause").exists()
            ):
                return
            state, free = census()
            if uuid not in free:
                return
            binding = dict(
                host=HOST,
                uuid=uuid,
                index=index,
                model=s["model"],
                sha=engine(s),
                name=name,
                methods=list(methods(s)),
                ops=rev,
            )
            b = group / "binding.json"
            if b.exists():
                binding["ops"] = read(b)["ops"]
            exclusive(b, binding)
            print("bound", time.time(), binding, flush=True)
            try:
                if "fg-fixed" in binding["methods"]:
                    import check_assets

                    check_assets.paths(s["model"])
                clean = fast_env(uuid)
                for k in (
                    "SGLANG_LCS_CYCLE_PROFILE",
                    "SGLANG_LCS_VALIDATE_AR",
                    "SGLANG_LOOPSPEC_NUCLEUS_AUDIT",
                    "SGLANG_LCS_PRECAPTURE_SAMPLING",
                ):
                    clean.pop(k, None)
                os.environ.clear()
                os.environ.update(clean)
                rows = []
                for part, batch, n in parts(s):
                    src, cases = original(s, part)
                    sub = group / part
                    job = dict(
                        src, host=HOST, uuid=uuid, env=env, methods=binding["methods"]
                    )
                    exclusive(sub / "job.json", job)
                    exclusive(sub / "cases.json", cases)
                    require(
                        checksum(sub / "cases.json") == src["input_sha256"],
                        "case copy drift",
                    )
                    for tag in methods(s):
                        row = measure(sub, binding, part, cases, tag, rev)
                        require(
                            row["samples"]
                            == batch
                            * n
                            * (2 if job["datasets"] == ["MT-Bench"] else 1),
                            "missing requests",
                        )
                        rows.append(row)
                exclusive(group / "done.json", dict(binding=binding, rows=rows))
                print("settled", name, time.time(), flush=True)
            except InterruptedError as exc:
                print("deferred", name, str(exc), flush=True)
            except Exception:
                save(
                    group / "failed.json",
                    dict(
                        time=time.time(),
                        host=HOST,
                        uuid=uuid,
                        traceback=traceback.format_exc(),
                    ),
                )
                raise


def dispatch(work, state, idle, children):
    # Each controller first resumes its bound UUID. A second NFS group
    # lock in worker() arbitrates simultaneous claims from another host.
    remaining = [name for name in work if not (BASE / name / "done.json").exists()]
    used = {name for name, p in children.values()}
    for u in idle:
        if u in children or (ROOT / "locks" / u).exists():
            continue
        index = state["gpus"][u]["index"]
        unbound = []
        bound = []
        for name in remaining:
            if name in used or not ready(name, u):
                continue
            (bound if (BASE / name / "binding.json").exists() else unbound).append(name)
        # Start opposite sides of the first wave on the two controllers.
        if HOST == "a10":
            unbound = (
                unbound[8:12] + unbound[:8] + unbound[12:]
                if len(unbound) >= 12 and len(remaining) == 48
                else unbound
            )
        if not bound and not unbound:
            continue
        name = (bound or unbound)[0]
        cwd, env = runtime(engine(work[name]))
        log = BASE / "logs" / f"{HOST}-{index}-{time.time_ns()}.log"
        with log.open("x") as dst:
            child = subprocess.Popen(
                [sys.executable, "-u", str(HERE), "worker", name, str(index)],
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=dst,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        children[u] = (name, child)
        used.add(name)
        print("claim", time.time(), name, u, child.pid, log.name, flush=True)


def watch():
    rev = ops()
    approved(rev)
    work = plan()
    children = {}
    (BASE / "logs").mkdir(exist_ok=True)
    with lease(BASE / "controllers" / HOST) as mine:
        require(mine, "duplicate controller")
        while True:
            start = time.time()
            try:
                for u, (name, p) in list(children.items()):
                    if p.poll() is not None:
                        print("exit", name, p.pid, p.returncode, flush=True)
                        del children[u]
                state, idle = census()
                save(
                    BASE / f"pmon-{HOST}-4MiB.json",
                    dict(
                        **state,
                        memory_limit_mib=4,
                        pid=os.getpid(),
                        running={u: [n, p.pid] for u, (n, p) in children.items()},
                    ),
                )
                print(
                    "inventory", time.time(), HOST, len(idle), len(children), flush=True
                )
                if not children and all(
                    (BASE / n / "done.json").exists() for n in work
                ):
                    return
                if idle and not (BASE / "pause").exists():
                    approved(rev)
                    dispatch(work, state, idle, children)
            except Exception:
                traceback.print_exc()
            time.sleep(max(0.25, start + 3 - time.time()))


def snapshot():
    states = []
    summaries = []
    for name, s in plan().items():
        group = BASE / name
        binding = group / "binding.json"
        b = read(binding) if binding.is_file() else {}
        status = "queued" if not b else "bound"
        if (BASE / "leases" / name).exists():
            status = "running"
        if (group / "failed.json").exists():
            status = "failed"
        if (group / "done.json").exists():
            require(read(group / "done.json")["binding"] == b, "changed receipt")
            status = "complete"
        results = []
        for part, batch, n in parts(s):
            sub = group / part
            for tag in methods(s):
                out = sub / tag / "result.json"
                if not out.exists():
                    continue
                row = read(out)
                require(
                    (
                        row["uuid"],
                        row["host"],
                        row["sha"],
                        row["tag"],
                        row["draft_sha256"],
                        row["cohort"],
                        row["batch"],
                        row["input_hash"],
                    )
                    == (
                        b["uuid"],
                        b["host"],
                        engine(s),
                        tag,
                        draft(s["model"], tag)[1],
                        part,
                        batch,
                        read(PAPER / name / part / "job.json")["input_sha256"],
                    ),
                    "evidence mismatch",
                )
                require(row == paired(row, read(sub / "ar/result.json")), "bad speedup")
                results.append(row)
        total = len(list(parts(s))) * len(methods(s))
        if status == "complete":
            require(
                len(results) == total and read(group / "done.json")["rows"] == results,
                "incomplete settlement",
            )
        states.append(
            dict(
                group=name,
                model=s["model"],
                dataset=s["datasets"][0],
                requested_batch=s["batch"],
                mode="sampling" if s["sampling"] else "greedy",
                host=b.get("host"),
                gpu_index=b.get("index"),
                uuid=b.get("uuid"),
                sha=engine(s),
                methods="|".join(methods(s)),
                status=status,
                segments=len(results),
                total_segments=total,
            )
        )
        summaries.extend(results)
    return states, summaries


def publish():
    rows, data = snapshot()
    if data:
        report.csv_file(BASE / "paired-summary.csv", data)
    report.csv_file(BASE / "paired-status.csv", rows)
    completed = sum(r["status"] == "complete" for r in rows)
    msg = f"{completed}/48 groups, {len(data)}/{sum(x['total_segments'] for x in rows)} method cohorts"
    print(time.time(), msg, flush=True)
    report_path = BASE / "RESULTS.md"
    tmp = report_path.with_suffix(".tmp")
    tmp.write_text(
        "# A10 / A11 paired measurements\n\n"
        + msg
        + "\n\n[Status](paired-status.csv) · [Same-GPU results](paired-summary.csv)\n"
    )
    tmp.replace(report_path)
    return completed == len(rows)


def follow():
    with lease(BASE / "controllers" / "report") as active:
        require(active, "duplicate reporter")
        while True:
            try:
                if publish():
                    return
            except Exception:
                traceback.print_exc()
            time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["probe", "certify", "handoff", "watch", "worker", "follow"]
    )
    parser.add_argument("name", nargs="?")
    parser.add_argument("index", type=int, nargs="?", choices=range(8))
    a = parser.parse_args()
    if a.mode == "worker":
        worker(a.name, a.index)
    else:
        globals()[a.mode]()
