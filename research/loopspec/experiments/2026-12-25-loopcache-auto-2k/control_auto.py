"""One lightweight controller per authorized host. One lease per paired unit."""

import argparse
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import paper as p

m, legacy, require, read, HOST = p.m, p.d.legacy, p.require, p.read, p.HOST


def bindings(root, jobs):
    data = {
        k: read(root / "bindings" / (k + ".json"))
        for k in legacy.names(root / "bindings")
    }
    for k, card in data.items():
        require(k in jobs and card == p.binding(root, jobs[k], card), "foreign binding")
    return data


def choose(jobs, bound, settled, card):
    if not p.dispatchable(card):
        return None
    for k, job in bound.items():
        if (
            k in jobs
            and jobs[k]["dataset"] in p.DATASETS
            and k not in settled
            and all(job[t] == card[t] for t in ("host", "index", "uuid"))
        ):
            return k
    return next(
        (
            k
            for k in jobs
            if jobs[k]["dataset"] in p.DATASETS and k not in bound and k not in settled
        ),
        None,
    )


def worker(root, index, uuid):
    require(index in p.ACTIVE_CARDS.get(HOST, ()), "excluded worker")
    # Never delete a foreign lock, even if the owner's heartbeat expires.
    card = m.devices.inventory(index)
    require(card["uuid"] == uuid and p.dispatchable(card), "device changed")
    with legacy.reservation(p.d.BASE, card), m.devices.lease(p.shared_path(card)):
        p.owns(card)
        live = m.devices.inventory(index)
        require(live["uuid"] == uuid, "identity")
        jobs = p.manifest(root)["jobs"]
        # Long B1 pairs go first. No shard or dataset from the parent queue
        # can enter here: all keys and inputs must equal the signed six sets.
        jobs = dict(
            sorted(
                jobs.items(),
                key=lambda x: (
                    -sum(len(list(m.batches(x[1], s))) for s in x[1]["segments"])
                ),
            )
        )
        bound = bindings(root, jobs)
        settled = legacy.names(root / "settled")
        while key := choose(jobs, bound, settled, card):
            job = p.binding(root, jobs[key], card)
            path = root / "bindings" / (key + ".json")
            if key in bound:
                require(bound[key] == job, "pair changed")
                break
            if m.claim(path, job):
                break
            bound[key] = read(path)
        else:
            return
        print("claim", HOST, index, uuid, key, flush=True)
        m.once(
            root / "admissions" / key / f"{time.time_ns()}.json",
            {"pid": os.getpid(), "live": live},
        )
        src = p.inputs(root, job)
        points = {}
        for segment in job["segments"]:
            for method in p.METHODS:
                p.owns(card)
                name = f"{key}.{segment}.{method}"
                stamp = root / "points" / (name + ".json")
                if not stamp.exists():
                    p.formal(root, job, src, segment, method)
                row = read(stamp)
                require(
                    all(row[k] == job[k] for k in job if k != "segments")
                    and row["num_retractions"] == 0
                    and row["status"] == "complete"
                    and row["method"] == method
                    and row["segment"] == segment,
                    "point drift",
                )
                points[name] = m.sha(stamp)
        m.once(root / "settled" / (key + ".json"), {"binding": job, "points": points})


def atomic_text(dest, content):
    tmp = dest.with_suffix(f".{HOST}-{os.getpid()}.tmp")
    tmp.write_text(content)
    tmp.replace(dest)


def export(root):
    jobs = p.manifest(root)["jobs"]
    settled = legacy.names(root / "settled")
    bound = bindings(root, jobs)
    require(settled <= bound.keys(), "foreign settlement")
    rows = []
    matrix = []
    reports = []
    for key, job in jobs.items():
        card = bound.get(key, {})
        info = {k: v for k, v in job.items() if k != "segments"}
        info.update(
            host=card.get("host"),
            index=card.get("index"),
            uuid=card.get("uuid"),
            runtime_sha=root.name.removeprefix("loopcache-auto-"),
        )
        stamps = {}
        for seg, (_, _, actual) in job["segments"].items():
            ar = None
            for method in p.METHODS:
                name = f"{key}.{seg}.{method}"
                path = root / "points" / (name + ".json")
                if path.exists():
                    stamps[name] = m.sha(path)
                    x = read(path)
                    require(
                        card
                        and all(x[k] == v for k, v in info.items())
                        and x["segment"] == seg
                        and x["actual_batch"] == actual
                        and x["method"] == method
                        and x["status"] == "complete"
                        and x["num_retractions"] == 0,
                        "point",
                    )
                    if method == "ar":
                        ar = x
                    else:
                        require(
                            ar
                            and ar["input_hash"] == x["input_hash"]
                            and ar["whole_decode_tok_s"] == x["ar_whole_decode_tok_s"]
                            and x["steps"] == x["graph_steps"]
                            and x["m1_steps"] + x["m3_steps"] == x["steps"],
                            "pair",
                        )
                        reports.append(
                            f"| {m.SHORT[x['model']]} | {x['dataset']} | {x['batch']} | {seg} | {actual} | "
                            f"{x['host']}:{x['index']} | {x['loopcache_method']} | {ar['whole_decode_tok_s']:.2f} | "
                            f"{x['whole_decode_tok_s']:.2f} | {x['same_gpu_speedup']:.3f} | {x['gamma_per_tick']:.3f} | "
                            f"{x['depth_equivalent_gamma']:.3f} | {x['first_diffs']} | {x['stop_diffs']} |"
                        )
                    rows.append(x)
        total = len(job["segments"]) * 2
        if key in settled:
            require(
                len(stamps) == total
                and read(root / "settled" / (key + ".json"))
                == {"binding": card, "points": stamps},
                "seal",
            )
        current = root / "current" / (key + ".json")
        state = read(current) if current.exists() and key not in settled else {}
        matrix.append(
            {
                **info,
                "status": "settled"
                if key in settled
                else "bound"
                if card
                else "queued",
                "complete_points": len(stamps),
                "expected_points": total,
                "current_segment": state.get("segment"),
                "current_method": state.get("method"),
            }
        )
    expected = {
        f"{key}.{seg}.{method}"
        for key, job in jobs.items()
        for seg in job["segments"]
        for method in p.METHODS
    }
    bad = legacy.names(root / "points") - expected
    events = [read(f)["rc"] for f in (root / "controllers").glob("*/event-*.json")]
    require(not bad, ("foreign method segments", bad))
    status = {
        "runtime_sha": root.name.removeprefix("loopcache-auto-"),
        "time": time.time(),
        "units": len(jobs),
        "bound": len(bound),
        "settled": len(settled),
        "method_segments": len(rows),
        "expected_method_segments": 72,
        "paired_segments": len(reports),
        "first_diffs": sum(r["first_diffs"] for r in rows),
        "stop_diffs": sum(r["stop_diffs"] for r in rows),
        "num_retractions": sum(r["num_retractions"] for r in rows),
        "bad": len(bad)
        + sum(
            not r["whole_decode_tok_s"]
            or r["status"] != "complete"
            or r["num_retractions"] != 0
            for r in rows
        ),
        "worker_errors": sum(rc != 75 for rc in events),
        "worker_yields": events.count(75),
    }
    if len(settled) == 28:
        require(
            len(rows) == 72 and len(reports) == 36 and status["bad"] == 0, "incomplete"
        )
    legacy.csv_out(root / "matrix-status.csv", matrix)
    if rows:
        legacy.csv_out(root / "main-summary.csv", rows)
    report = [
        "# Ouro LoopCache auto · 2048 Greedy",
        "",
        f"运行时 `{status['runtime_sha']}`。已结算 {len(settled)}/28 单元、{len(rows)}/72 方法段，完整配对 {len(reports)}/36 段。",
        f"归档 `{root}`。冻结输入来自 {p.BASE_SHA}。仅六集，排除 BBH。仅支持 Greedy，Sampling 不适用。",
        "每段在同一物理 UUID 依次测 AR、auto。MT-Bench 第二轮复用同卡 AR 历史。tail 独立，批量为 4。",
        "吞吐为对齐整批 token 总数除以 decode 总秒数。活跃行、计数、时间与 UUID 见 main-summary.csv。",
        "γ 为 decode tokens / 活跃请求 tick，深度折算为 4γ。1+3 表示该段实际使用过两挡，分挡 tick 和晋级请求数见 CSV。",
        f"已核验配对的首差 {status['first_diffs']}，停止差异 {status['stop_diffs']}，回退 {status['num_retractions']}。",
        "高速差异按请求保留在 audit.json，严格核验另见 gate-audit.csv。",
        "",
        "|模型|数据集|B|分段|实际 B|机器与卡|挡位|AR tok/s|auto tok/s|倍率|γ|4γ|首差|停差|",
        "|---|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *reports,
    ]
    atomic_text(root / "RESULTS.md", "\n".join(report) + "\n")
    m.save(root / "status.json", status)
    return status


def observe(i):
    if i not in p.ACTIVE_CARDS.get(HOST, ()):
        return None
    try:
        card = m.devices.inventory(i)
    except BlockingIOError:
        return None
    except (ValueError, OSError, subprocess.SubprocessError):
        traceback.print_exc()
        return None
    return card if p.dispatchable(card) and not p.shared_path(card).exists() else None


def control(root, identity):
    require(HOST in p.ACTIVE_CARDS, "excluded controller")
    jobs = p.manifest(root)["jobs"]
    children = {}
    wait_until = {}
    run = root / "controllers" / f"{HOST}-{os.getpid()}"
    run.mkdir(parents=True)
    m.once(run / "environment.json", identity)
    while True:
        for index, (child, card, log) in list(children.items()):
            rc = child.poll()
            if rc is None:
                continue
            del children[index]
            print("returned", index, rc, log, flush=True)
            if rc:
                wait_until[index] = time.time() + (5 if rc == 75 else 90)
                m.once(
                    run / f"event-{time.time_ns()}.json",
                    {"rc": rc, "index": index, "log": str(log)},
                )
        settled = legacy.names(root / "settled")
        bound = bindings(root, jobs)
        exported = False
        if HOST == "a12":
            try:
                with legacy.exclusive(root / "locks/export.lock"):
                    exported = export(root)["settled"] == len(jobs)
            except BlockingIOError:
                pass
            except (ValueError, OSError, KeyError):
                # A newly sealed point may become visible before its parent directory on NFS.
                traceback.print_exc()
        if len(settled) < len(jobs):
            candidates = set(p.ACTIVE_CARDS[HOST]) - children.keys()
            if len(bound) == len(jobs):
                candidates &= {
                    x["index"]
                    for k, x in bound.items()
                    if k not in settled and x["host"] == HOST
                }
            ready = [
                i for i in sorted(candidates) if wait_until.get(i, 0) <= time.time()
            ]
            if ready:
                with ThreadPoolExecutor(max_workers=len(ready)) as pool:
                    for card in pool.map(observe, ready):
                        if not card or not choose(jobs, bound, settled, card):
                            continue
                        i = card["index"]
                        log = run / f"gpu{i}-{time.time_ns()}.log"
                        with log.open("x") as fd:
                            argv = [
                                sys.executable,
                                "-u",
                                str(Path(__file__).resolve()),
                                "worker",
                                str(i),
                                card["uuid"],
                            ]
                            child = subprocess.Popen(
                                argv,
                                stdin=subprocess.DEVNULL,
                                stdout=fd,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                        children[i] = (child, card, log)
                        print("candidate", i, child.pid, log, flush=True)
        m.save(
            root / f"heartbeat-{HOST}.json",
            {
                **identity,
                "time": time.time(),
                "pid": os.getpid(),
                "active": {
                    i: {"pid": c.pid, "uuid": card["uuid"], "log": str(log)}
                    for i, (c, card, log) in children.items()
                },
                "settled": len(settled),
            },
        )
        if len(settled) == len(jobs) and not children and (HOST != "a12" or exported):
            return
        time.sleep(3 if len(bound) < len(jobs) else 12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action", choices=["init", "control", "worker", "export", "check", "baseline"]
    )
    ap.add_argument("args", nargs="*")
    opt = ap.parse_args()
    require(HOST in p.ACTIVE_CARDS, "retired host")
    if opt.action == "worker":
        # A child may not inherit a stale driver's ROOT from an earlier run.
        runtime = m.devices.command("git", "rev-parse", "HEAD")
        root = p.path_for(runtime)
        os.environ.update(ROOT=str(root), REPO=str(Path.cwd()))
        require(
            Path.cwd().name.startswith("sglang-01a26ffa-loopcache-auto-r")
            and os.environ["PYTHONPATH"] == str(Path.cwd() / "python"),
            "worker scope",
        )
        try:
            worker(root, int(opt.args[0]), opt.args[1])
        except (BlockingIOError, InterruptedError):
            traceback.print_exc()
            raise SystemExit(75)
        return
    root, identity = p.workspace()
    print(identity, flush=True)
    if opt.action == "init":
        p.initialize(root, identity, opt.args[0])
    elif opt.action == "baseline":
        p.manifest(root)
        table = p.certify.baseline()
        m.once(root / "baseline.json", table)
        legacy.csv_out(root / "baseline.csv", table)
    elif opt.action == "export":
        with legacy.exclusive(root / "locks/export.lock"):
            print(export(root))
    elif opt.action == "control":
        with legacy.exclusive(root / "locks" / (HOST + ".lock")):
            control(root, identity)
    else:
        print(p.manifest(root)["runtime_sha"])


if __name__ == "__main__":
    main()
