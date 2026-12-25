"""Six frozen datasets, greedy only. A device admission covers a complete pair."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from gate import serve
from protocol3 import (
    BASE,
    CARDS,
    DATA,
    HERE,
    MODELS,
    TRACK,
    card,
    command,
    inputs,
    legacy,
    m,
    manifest,
    matrix,
    read,
    require,
    workspace,
)

HOST = m.HOST
METHODS = ("ar", "loopcache")
TRACKS = {
    "3models": tuple(MODELS),
    "raven-huginn": ("huginn", "raven"),
    "dory": ("dory",),
}


def dataset_jobs(track):
    return {k: v for k, v in matrix().items() if m.SHORT[v["model"]] in TRACKS[track]}


def layout(track):
    import sglang

    sha = workspace()
    require(
        Path(sglang.__file__).resolve() == Path.cwd() / "python/sglang/__init__.py",
        "import",
    )
    require(
        not any(
            os.getenv(k)
            for k in (
                "SGLANG_BATCH_INVARIANT",
                "SGLANG_ENABLE_DETERMINISTIC_INFERENCE",
                "SGLANG_LOOPCACHE_REFERENCE",
                "SPECVQ_INVARIANT_MATH",
                "SGLANG_PLUGINS",
            )
        ),
        "unexpected environment",
    )
    root = BASE.parent / f"loopcache-auto-{track}-{sha}"
    require(
        root.resolve() == root
        and command(
            "findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(root.parent)
        ).split()
        == ["s1-ib:/data_raid5/NFS/home", "nfs4"],
        "NFS",
    )
    return root, sha


def initialize(track):
    root, sha = layout(track)
    from certify3 import certify

    gates = certify(TRACKS[track])
    source = manifest()
    models = {}
    for name in TRACKS[track]:
        model = MODELS[name]
        source_spec = source["models"][model]
        models[model] = dict(
            source_spec, inputs={ds: source_spec["inputs"][ds] for ds in DATA}
        )
        path = BASE / "inputs" / name
        require(
            m.sha(path / "template.json") == source_spec["template_sha256"],
            "template drift",
        )
        require(
            m.tokenizer(model).chat_template
            == read(path / "template.json")["chat_template"],
            "tokenizer drift",
        )
        for ds in DATA:
            require(
                all(0 < len(item["input_ids"]) < 8192 for item in inputs(model, ds)),
                "prompt length outside M1",
            )
        for f in ["template.json", *(ds + ".json" for ds in DATA)]:
            src = path / f
            dst = root / "inputs" / name / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                with dst.open("xb") as output:
                    output.write(src.read_bytes())
            require(m.sha(dst) == m.sha(src), "frozen copy")
    m.once(root / "gates.json", gates)
    for label in ("speed", "capacity", "audits", "margins"):
        legacy.csv_out(root / f"gate-{label}.csv", gates[label])
    data = {
        "runtime_sha": sha,
        "track": track,
        "gates_sha256": m.sha(root / "gates.json"),
        "runtime_tree": command("git", "rev-parse", "HEAD:python/sglang"),
        "models": models,
        "base_sha256": m.sha(BASE / "manifest.json"),
        "jobs": dataset_jobs(track),
        "max_new_tokens": 2048,
        "warmup": 32,
        "methods": list(METHODS),
        "greedy": True,
    }
    m.once(root / "manifest.json", data)
    export(root, data)
    print("initialized", root, len(data["jobs"]), flush=True)


def verified(track):
    root, sha = layout(track)
    data = read(root / "manifest.json")
    require(
        data["runtime_sha"] == sha
        and data["track"] == track
        and data["jobs"] == dataset_jobs(track)
        and data["gates_sha256"] == m.sha(root / "gates.json")
        and data["base_sha256"] == m.sha(BASE / "manifest.json"),
        "manifest",
    )
    return root, data


def counters(result, raw):
    depth = 4 if result["model"] == m.DORY_NAME else 32
    values = []
    for path in raw:
        for entry in read(path)["raw"]:
            s = entry.get("loopcache")
            if s is None:
                require(len(entry["output_ids"]) == 1, "missing telemetry")
                continue
            require(
                s["steps"] == s["graph_steps"] == s["m1_steps"]
                and s["m2_steps"] == s["m3_steps"] == 0
                and s["emitted"] == len(entry["output_ids"]) - 1
                and s["method"] == 1,
                "bad counters",
            )
            values.append(s)
    out = {
        k: sum(x[k] for x in values)
        for k in (
            "steps",
            "graph_steps",
            "m1_steps",
            "m2_steps",
            "m3_steps",
            "emitted",
            "accepted",
            "verified",
        )
    }
    require(
        out["steps"] == result["active_row_cycles"] > 0
        and out["emitted"] == result["decode_tokens"]
        and out["verified"] == result["verified_draft_tokens"]
        and out["accepted"] == result["accepted_draft_tokens"],
        "counter totals",
    )
    out.update(
        peak_batch=max(x["peak_batch"] for x in values),
        loopcache_method="1",
        gamma_per_tick=out["emitted"] / out["steps"],
        depth_equivalent_gamma=depth * out["emitted"] / out["steps"],
        prefill_only=result["requests"] - sum(x["steps"] > 0 for x in values),
        cycle_unit="request tick",
    )
    return out


def run_point(root, job, src, segment, method):
    key = job["key"]
    model = job["model"]
    ds = job["dataset"]
    seg = root / "jobs" / key / segment
    folder = seg / method
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    start, end, b = job["segments"][segment]
    base = {k: v for k, v in job.items() if k != "segments"}
    base.update(
        segment=segment,
        actual_batch=b,
        start=start,
        end=end,
        method=method,
        support="SGLang native extension" if model == m.DORY_NAME else "upstream tuned",
    )
    if method != "ar":
        ar = read(root / "points" / f"{key}.{segment}.ar.json")
        if ar["status"] == "capacity":
            require(model == m.HUG and segment == "full" and b == 16, "capacity scope")
            return {**base, "status": "blocked_ar", "reason": "AR capacity"}
    plan = list(m.batches(job, segment))
    missing = [(i, t, b) for i, t, b in plan if not (raw / TRACK.name(i, t)).exists()]
    if missing:
        path = root / "services" / key / segment / method / str(time.time_ns())
        m.save(
            root / "current" / (key + ".json"),
            {
                "method": method,
                "segment": segment,
                "service": str(path),
                "time": time.time(),
            },
        )
        if ds == "MT-Bench":
            m.tokenizer(model)
        pending = []
        with serve(
            path,
            model,
            job,
            b,
            "ar" if method == "ar" else "auto",
            job["runtime_sha"],
            ds,
            max(len(x["input_ids"]) for x in src),
        ) as (run, guard):
            warm = run([r["input_ids"] for r in src[start : start + b]], 32, set())
            require(warm["output_tokens"] == 32 * b, "warmup")
            m.once(path / "warm.json", warm)
            guard.record(path / "warm.json")
            if method == "ar" and model == m.HUG and b == 16:
                actual = read(path / "info.json")["max_total_num_tokens"]
                minimum = (m.LIMIT - 1) * b + sum(
                    len(x["input_ids"]) for x in src[start : start + b]
                )
                if actual < minimum:
                    require(0 < actual < minimum, "admission")
                    guard.finish()
                    return {
                        **base,
                        "status": "capacity",
                        "service": str(path),
                        "reason": f"AR available {actual} KV tokens, first full batch needs {minimum} at cap",
                    }
            for j, (i, t, b) in enumerate(missing):
                if t and method == "ar":
                    guard.finish()
                TRACK.promote(guard, pending, raw)
                rows = TRACK.batch_rows(seg, src, job, i, t, b, method == "ar")
                ids = [r["input_ids"] for r in rows]
                require(
                    all(0 < len(tokens) < 8192 for tokens in ids),
                    "unexpected long history",
                )
                result = run(
                    ids, m.budget(model, ds, t, len(ids[0])), set(m.STOPS[model])
                )
                result.update(
                    binding=job,
                    method=method,
                    segment=segment,
                    position=i,
                    turn=t,
                    input_hash=m.digest(rows),
                    actual_batch=b,
                    service=str(path),
                    draft_sha256=None,
                )
                TRACK.check(result, job, method, segment, rows, i, t)
                require(
                    b == 1
                    or min(map(len, result["output_ids"])) < 32
                    or result["live_B_seconds"] > 0,
                    "batch overlap",
                )
                out = path / "pending" / TRACK.name(i, t)
                m.once(out, result)
                guard.record(out)
                pending.append((len(guard.outputs), out))
                m.save(
                    folder / "progress.json",
                    {
                        "returned": len(plan) - len(missing) + j + 1,
                        "total": len(plan),
                        "last_tok_s": result["whole_decode_tok_s"],
                        "time": time.time(),
                    },
                )
            guard.finish()
            TRACK.promote(guard, pending, raw)
            require(not pending, "unsupervised output")
    result = TRACK.reduce(seg, job, segment, method, src)
    if method != "ar":
        result.update(counters(result, raw.glob("*.json")))
    return {**base, **result, "status": "complete"}


def key_order(job):
    # Large serial workloads first. Keep a device until every method and tail is sealed.
    work = sum(len(list(m.batches(job, s))) for s in job["segments"])
    scale = {"huginn": 1.6, "raven": 1.0, "dory": 1.9}
    return -work * scale[m.SHORT[job["model"]]]


def choose(jobs, bound, settled, gpu):
    local = [
        k
        for k, b in bound.items()
        if k not in settled and all(gpu[n] == b[n] for n in ("host", "uuid", "index"))
    ]
    keys = local or [k for k in jobs if k not in bound and k not in settled]
    return min(keys, key=lambda k: key_order(jobs[k]), default=None)


def worker(track, index):
    root, data = verified(track)
    gpu = card(index)
    with legacy.reservation(BASE, gpu), m.devices.lease(root / "locks" / gpu["uuid"]):
        require(card(index) == gpu, "changed GPU")
        jobs = data["jobs"]
        with legacy.exclusive(root / "locks" / "queue.lock"):
            bound = {
                k: read(root / "bindings" / f"{k}.json")
                for k in legacy.names(root / "bindings")
            }
            key = choose(jobs, bound, legacy.names(root / "settled"), gpu)
            if key is None:
                return
            job = {
                **jobs[key],
                **gpu,
                "runtime_sha": data["runtime_sha"],
                "manifest_sha256": m.sha(root / "manifest.json"),
            }
            m.once(root / "bindings" / f"{key}.json", job)
        print("owned", key, gpu, flush=True)
        model, ds = job["model"], job["dataset"]
        src = inputs(model, ds)
        require(
            src == read(root / "inputs" / m.SHORT[model] / (ds + ".json")),
            "local frozen data",
        )
        stamp = {}
        for segment in job["segments"]:
            for method in METHODS:
                name = f"{key}.{segment}.{method}"
                path = root / "points" / (name + ".json")
                if not path.exists():
                    require(card(index) == gpu, "device changed")
                    result = run_point(root, job, src, segment, method)
                    m.once(path, result)
                    print(
                        "settled point",
                        name,
                        result["status"],
                        result.get("whole_decode_tok_s"),
                        flush=True,
                    )
                    time.sleep(3)
                row = read(path)
                require(
                    all(row[k] == v for k, v in job.items() if k != "segments")
                    and row["method"] == method
                    and row["segment"] == segment,
                    "paired",
                )
                stamp[name] = m.sha(path)
        m.once(root / "settled" / f"{key}.json", {"binding": job, "points": stamp})


def export(root, data):
    jobs = data["jobs"]
    sealed = legacy.names(root / "settled")
    require(sealed <= jobs.keys(), "unit scope")
    rows = []
    status = []
    for key, job in jobs.items():
        path = root / "bindings" / f"{key}.json"
        binding = read(path) if path.exists() else {}
        if binding:
            require(
                binding["index"] in CARDS.get(binding["host"], ())
                and all(binding[k] == v for k, v in job.items())
                and binding["manifest_sha256"] == m.sha(root / "manifest.json"),
                "foreign binding",
            )
        stamps = {}
        for seg in job["segments"]:
            ar = None
            for method in METHODS:
                name = f"{key}.{seg}.{method}"
                p = root / "points" / (name + ".json")
                if p.exists():
                    x = read(p)
                    require(
                        binding
                        and all(
                            x[k] == v for k, v in binding.items() if k != "segments"
                        )
                        and x["method"] == method
                        and x["segment"] == seg,
                        "point mismatch",
                    )
                    if method == "ar":
                        ar = x
                    elif x["status"] == "complete":
                        require(
                            ar
                            and ar["input_hash"] == x["input_hash"]
                            and ar["whole_decode_tok_s"] == x["ar_whole_decode_tok_s"],
                            "invalid denominator",
                        )
                    stamps[name] = m.sha(p)
                    rows.append(x)
        if key in sealed:
            require(
                len(stamps) == 2 * len(job["segments"])
                and read(root / "settled" / f"{key}.json")
                == {"binding": binding, "points": stamps},
                "broken seal",
            )
        status.append(
            {
                "key": key,
                "state": "settled"
                if key in sealed
                else "bound"
                if binding
                else "queued",
                "host": binding.get("host"),
                "index": binding.get("index"),
                "uuid": binding.get("uuid"),
                "points": len(stamps),
                "expected": 2 * len(job["segments"]),
                "runtime_sha": data["runtime_sha"],
            }
        )
    stats = {
        "runtime_sha": data["runtime_sha"],
        "units": len(jobs),
        "settled": len(sealed),
        "method_segments": len(rows),
        "expected": sum(x["expected"] for x in status),
        "capacity": sum(x["status"] == "capacity" for x in rows),
        "blocked_ar": sum(x["status"] == "blocked_ar" for x in rows),
        "time": time.time(),
    }
    legacy.csv_out(root / "matrix-status.csv", status)
    legacy.csv_out(root / "main-summary.csv", rows)
    by_method = {}
    for r in rows:
        by_method[(r["key"], r["segment"], r["method"])] = r
    pairs = []
    for r in rows:
        if r["method"] == "loopcache":
            ar = by_method[(r["key"], r["segment"], "ar")]
            pairs.append(
                {
                    **r,
                    "ar_status": ar["status"],
                    "ar_whole_decode_tok_s": ar.get("whole_decode_tok_s"),
                    "ar_live_B_tok_s": ar.get("live_B_tok_s"),
                }
            )
    legacy.csv_out(root / "paper-pairs.csv", pairs)
    lines = [
        "# LoopCache auto · Greedy 2048",
        "",
        f"运行提交 `{data['runtime_sha']}`，{len(sealed)}/{len(jobs)} 单元，{len(rows)}/{stats['expected']} 方法段，含 {stats['capacity']} 个 AR 容量不足段。",
        "",
        "六集均按 prompt 长度小于 8192 选用 M1，无批量切换。Huginn 和 Raven 使用官方 tuned M1 参数。Dory 为 SGLang 原生扩展，官方未支持。整批 tok/s 采用总 decode token 与总秒数的商。尾批独立，倍率仅用同 UUID 同输入 AR。",
        "",
        "|单元|段|方法|状态|GPU|tok/s|倍率|M|γ/tick|深度等效 γ|首差|停止差|",
        "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for x in rows:

        def fmt(k, row=x):
            v = row.get(k)
            return "—" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)

        lines.append(
            "|"
            + "|".join(fmt(k) for k in ("key", "segment", "method", "status"))
            + f"|{x['host']}/{x['index']}|"
            + "|".join(
                fmt(k)
                for k in (
                    "whole_decode_tok_s",
                    "same_gpu_speedup",
                    "loopcache_method",
                    "gamma_per_tick",
                    "depth_equivalent_gamma",
                    "first_diffs",
                    "stop_diffs",
                )
            )
            + "|"
        )
    tmp = root / "RESULTS.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "RESULTS.md")
    m.save(root / "status.json", stats)
    return stats


def control(track):
    root, data = verified(track)
    workers = {}
    retry = {}
    with legacy.exclusive(root / "locks" / (HOST + ".lock")):
        while True:
            for index, p in list(workers.items()):
                if p.poll() is not None:
                    print("exit", index, p.pid, p.returncode, flush=True)
                    retry[index] = time.time() + (
                        30 if p.returncode not in (0, 75) else 1
                    )
                    del workers[index]
            settled = legacy.names(root / "settled")
            bound = {
                k: read(root / "bindings" / f"{k}.json")
                for k in legacy.names(root / "bindings")
            }
            unbound = data["jobs"].keys() - bound.keys()
            owned = {
                (v["host"], v["index"]) for k, v in bound.items() if k not in settled
            }
            for index in CARDS[HOST]:
                if (
                    index in workers
                    or time.time() < retry.get(index, 0)
                    or not (unbound or (HOST, index) in owned)
                ):
                    continue
                # This is only a negative filter. The reservation, fresh
                # inventory and live guard in the worker are authoritative.
                try:
                    used, util = command(
                        "nvidia-smi",
                        "-i",
                        str(index),
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ).split(",")
                    if int(used) > (4 if HOST == "a12" else 32) or int(util):
                        continue
                except (OSError, ValueError, subprocess.SubprocessError) as err:
                    print("inventory deferred", index, err, flush=True)
                    continue
                path = root / "controllers" / HOST / f"{index}-{time.time_ns()}.log"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x") as log:
                    p = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(HERE / "campaign3.py"),
                            "worker",
                            track,
                            "--index",
                            str(index),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                workers[index] = p
            m.save(
                root / f"heartbeat-{HOST}.json",
                {
                    "time": time.time(),
                    "pid": os.getpid(),
                    "children": {i: p.pid for i, p in workers.items()},
                },
            )
            if HOST == "a12":
                export(root, data)
            if not workers and len(settled) == len(data["jobs"]):
                return
            time.sleep(4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["init", "control", "worker", "export"])
    p.add_argument("track", choices=TRACKS)
    p.add_argument("--index", type=int)
    a = p.parse_args()
    try:
        if a.op == "init":
            initialize(a.track)
        elif a.op == "worker":
            worker(a.track, a.index)
        elif a.op == "control":
            control(a.track)
        else:
            print(export(*verified(a.track)))
    except (BlockingIOError, InterruptedError) as exc:
        print("deferred", str(exc)[:260], flush=True)
        sys.exit(75)
