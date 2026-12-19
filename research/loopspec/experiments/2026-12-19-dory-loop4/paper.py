"""A13-only controller. Run from the verified repository root under X5."""

import argparse
import csv
import fcntl
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from devices import HERE, VALID, inventory
from paper_jobs import worker
from paper_matrix import (
    GATE,
    METHODS,
    ROOT,
    batches,
    binding,
    matrix,
    once,
    prepare,
    read,
    require,
    save,
    verify_gate,
    workspace,
)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(f".{os.getpid()}.pending")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def export(dest, active=None, strict=False):
    records = []
    status = []
    errors = []
    for key, g in matrix().items():
        root = dest / "groups" / key
        card = read(root / "binding.json") if (root / "binding.json").exists() else {}
        for seg, (_, _, actual) in g["segments"].items():
            n = sum(1 for _ in batches(g, seg))
            for method in METHODS:
                folder = root / seg / method
                item = {
                    "key": key,
                    "mode": g["mode"],
                    "dataset": g["dataset"],
                    "batch": g["batch"],
                    "segment": seg,
                    "actual_batch": actual,
                    "method": method,
                    "host": card.get("host"),
                    "index": card.get("index"),
                    "uuid": card.get("uuid"),
                    "runtime_sha": dest.parent.name,
                    "expected_batches": n,
                }
                state = "bound" if card else "queued"
                count = 0
                if (folder / "result.json").exists():
                    record = read(folder / "result.json")
                    require(
                        all(
                            record[k] == v
                            for k, v in item.items()
                            if k != "expected_batches"
                        )
                        and record["batches"] == n
                        and item["index"] in VALID["a13"],
                        item,
                    )
                    records.append(record)
                    count = n
                    state = "measured"
                    if record["first_diffs"]:
                        state = "greedy_difference"
                        errors.extend(
                            {**item, **{"request_" + k: v for k, v in err.items()}}
                            for err in read(folder / "audit.json")["errors"]
                        )
                elif (folder / "raw").is_dir():
                    progress = folder / "progress.json"
                    progress = read(progress) if progress.exists() else {}
                    count = progress.get("committed", 0)
                    state = "running" if active and key in active else "incomplete"
                status.append({**item, "status": state, "committed_batches": count})
    if records:
        write_csv(dest / "main-summary.csv", records)
    if errors:
        write_csv(dest / "greedy-differences.csv", errors)
    write_csv(dest / "matrix-status.csv", status)
    lines = [
        "# Dory 4B BF16 · 四圈 per_loop",
        "",
        f"测量提交 `{dest.parent.name}`，已验证的运行时代码 `{GATE}`。A13 同 UUID 配对。已测 {len(records)}/114 个方法分段，Greedy 首差 {len(errors)} 行。",
        "",
        "HTTP 流式，预热 32，正式至多 128 个新 token，停止 ID 2 和 11。Greedy 使用 T=0、k=1，Sampling 使用 T=1、p=0.7、k=-1。按最后一行首 token 到最后一行结束计算整批吞吐，活跃吞吐只计所有行同时解码的区间。每行周期发出量为去除各行首 token 后的输出数除以活跃行周期数。LoopSpec 的流水步可以没有提交，LCS 按整块周期计。尾批单独配对，详见 main-summary.csv。",
        "",
        f"原始数据 `{dest}/groups`，服务证据 `{ROOT / dest.parent.name}/services`。",
        "",
        "| 模式 | 数据集 | 设定 B | 分段 | 实际 B | 卡 | 方法 | 整批 tok/s | 同卡倍率 | 每行周期发出 | 首差 |",
        "|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in records:
        diff = r["first_diffs"] if r["mode"] == "greedy" else "—"
        lines.append(
            f"| {r['mode']} | {r['dataset']} | {r['batch']} | {r['segment']} | {r['actual_batch']} | {r['index']} | {r['method']} | {r['whole_decode_tok_s']:.2f} | {r['same_gpu_speedup']:.3f} | {r['accept_length']:.3f} | {diff} |"
        )
    tmp = dest / f".results-{os.getpid()}"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dest / "RESULTS.md")
    total = sum(r["requests"] for r in records)
    if strict:
        require(
            len(status) == len(records) == 114 and total == 71040,
            "Missing measurements",
        )
    return {"segments": len(records), "requests": total, "first_diffs": len(errors)}


def available(index):
    try:
        return inventory(index)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        return {"index": index, "blocked": str(e)[:300]}


def choose(groups, bindings, done, running, card, cooldown):
    """Resume on original UUID first. Start only unbound groups on new UUIDs."""
    if (
        card.get("host") != "a13"
        or card["index"] not in VALID["a13"]
        or "uuid" not in card
    ):
        return None
    candidates = [
        k for k in groups if k not in done and k not in running and k not in cooldown
    ]
    for k in candidates:
        if (
            k in bindings
            and bindings[k]["uuid"] == card["uuid"]
            and bindings[k]["index"] == card["index"]
        ):
            return k
    return next((k for k in candidates if k not in bindings), None)


def control(dest):
    manifest = read(dest / "manifest.json")
    require(
        manifest["gate_files"] == verify_gate()
        and manifest["runtime_sha"] == dest.parent.name,
        "Gate drift",
    )
    groups = matrix()
    require(manifest["matrix"] == groups, "Matrix drift")
    work = ROOT / dest.parent.name
    work.mkdir(parents=True, exist_ok=True)
    bindings = {}
    running = {}
    delays = {}
    failures = {}
    visits = 0
    while True:
        for key, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[key]
            if p.returncode or not (dest / "groups" / key / "done.json").exists():
                failures[key] = failures.get(key, 0) + 1
                delays[key] = time.time() + min(1800, 10 * 2 ** min(8, failures[key]))
            print("exit", time.time(), key, p.returncode, flush=True)
        done = set()
        for key, g in groups.items():
            root = dest / "groups" / key
            if (root / "binding.json").exists():
                b = read(root / "binding.json")
                require(b == binding(dest, g, b, manifest), key)
                bindings[key] = b
            if (root / "done.json").exists():
                require(read(root / "done.json") == bindings[key], key)
                done.add(key)
        if len(done) == len(groups) and not running:
            result = export(dest, strict=True)
            once(dest / "completed.json", result)
            print("Complete", result, flush=True)
            break
        busy = {bindings[k]["index"] for k in running}
        with ThreadPoolExecutor(max_workers=7) as pool:
            cards = list(
                pool.map(available, [i for i in VALID["a13"] if i not in busy])
            )
        for card in cards:
            key = choose(
                groups,
                bindings,
                done,
                running,
                card,
                {k for k, t in delays.items() if time.time() < t},
            )
            if key is None:
                continue
            root = dest / "groups" / key
            b = binding(dest, groups[key], card, manifest)
            once(root / "binding.json", b)
            bindings[key] = b
            run_id = str(time.time_ns())
            save(root / "claims" / (run_id + ".json"), card)
            with (work / (key + ".log")).open("a") as log:
                p = subprocess.Popen(
                    [sys.executable, "-u", str(HERE / "paper.py"), "worker", key],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            running[key] = p
            print("claim", time.time(), key, card["index"], p.pid, flush=True)
        out = export(dest, running)
        state = {
            "time": time.time(),
            "controller": os.getpid(),
            "visits": visits,
            "idle_checks": cards,
            "running": {k: [p.pid, bindings[k]["index"]] for k, p in running.items()},
            "done": sorted(done),
            "failures": failures,
            **out,
        }
        save(dest / "heartbeat.json", state)
        if visits % 30 == 0:
            print("pulse", state["time"], state["running"], out, flush=True)
        visits += 1
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "control", "worker", "verify"])
    parser.add_argument("key", nargs="?", choices=matrix().keys())
    args = parser.parse_args()
    dest = workspace()
    if args.action == "worker":
        require(args.key in matrix(), "Group required")
        with exclusive(dest / "groups" / args.key / "worker.lock"):
            worker(dest, args.key)
    else:
        with exclusive(dest / "controller.lock"):
            if args.action == "prepare":
                prepare(dest)
                export(dest)
            elif args.action == "control":
                control(dest)
            else:
                require((dest / "completed.json").exists(), "Run incomplete")
                prepare(dest)
                for key in matrix():
                    worker(dest, key, verify=True)
                once(dest / "verified.json", export(dest, strict=True))


if __name__ == "__main__":
    main()
