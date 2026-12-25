"""Isolated six-set AR/auto pairs. Only validated pending batches become raw."""

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import certify
import diagnose as d
from protocol import BASE_SHA, copy_input, owns, shared_path

m, require, read, bench = d.m, d.require, d.read, d.BENCH
measure = d.old.old
DATASETS = ("AIME25", "MT-Bench", "HumanEval", "MATH-500", "MBPP", "GSM8K")
METHODS = ("ar", "loopcache")
DRIVER = d.HERE.parents[3]
RUNTIME = Path.cwd()
HOST = m.HOST
ACTIVE_CARDS = d.ACTIVE_CARDS


def dispatchable(card):
    return card["index"] in ACTIVE_CARDS.get(card["host"], ()) and m.allowed(card)


def matrix():
    # Positive allowlist. The parent manifest also contains retired shards.
    jobs = {
        k: j
        for k, j in m.matrix().items()
        if j["dataset"] in DATASETS and j["model"] in d.MODELS and j["mode"] == "greedy"
    }
    require(
        len(jobs) == 28 and sum(len(j["segments"]) for j in jobs.values()) == 36,
        "matrix",
    )
    return jobs


def path_for(sha):
    return m.PAPER / "max2048" / ("loopcache-auto-" + sha)


def workspace():
    import sglang

    cmd = m.devices.command
    require(HOST in ACTIVE_CARDS and cmd("hostname", "-f") == HOST + ".mit.edu", "host")
    require(
        os.environ.get("PYTHONPATH") == str(RUNTIME / "python")
        and Path(sglang.__file__).resolve() == RUNTIME / "python/sglang/__init__.py",
        "runtime",
    )
    for repo in {RUNTIME, DRIVER}:
        require(
            cmd("git", "-C", str(repo), "branch", "--show-current") == "loopspec-test"
            and not cmd("git", "-C", str(repo), "status", "--porcelain"),
            "checkout",
        )
    require(
        not any(
            os.getenv(k)
            for k in (
                "SGLANG_BATCH_INVARIANT",
                "SGLANG_ENABLE_DETERMINISTIC_INFERENCE",
                "SPECVQ_INVARIANT_MATH",
                "SGLANG_LOOPSPEC_AR_AUDIT",
                "SGLANG_LOOPSPEC_NUCLEUS_AUDIT",
                "SGLANG_PLUGINS",
            )
        ),
        "unexpected serving override",
    )
    require(
        cmd("git", "-C", str(DRIVER), "rev-parse", "HEAD:python/sglang")
        == cmd("git", "rev-parse", "HEAD:python/sglang"),
        "runtime and driver source drift",
    )
    sha = cmd("git", "rev-parse", "HEAD")
    root = path_for(sha)
    require(
        RUNTIME.name.startswith("sglang-01a26ffa-loopcache-auto-r")
        and root.resolve() == root
        and m.sha(d.BASE / "manifest.json") == d.BASE_HASH,
        "archive",
    )
    os.environ.update(REPO=str(RUNTIME), ROOT=str(root))
    identity = {
        "host": HOST,
        "runtime_sha": sha,
        "runtime": str(RUNTIME),
        "driver_sha": cmd("git", "-C", str(DRIVER), "rev-parse", "HEAD"),
        "driver": str(DRIVER),
        "sglang": sglang.__file__,
        "python": sys.executable,
        "nfs": cmd("findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(root.parent)),
    }
    require(
        identity["nfs"].split() == ["s1-ib:/data_raid5/NFS/home", "nfs4"]
        and (d.BASE / "locks").resolve() == d.BASE / "locks"
        and (d.BASE / "locks").is_dir(),
        "not shared",
    )
    return root, identity


def initialize(root, identity, tag):
    # All gates fail closed before creating the formal archive.
    proof = certify.evidence(identity["runtime_sha"], tag)
    source = read(d.BASE / "manifest.json")
    jobs = matrix()
    require(
        source["runtime_sha"] == BASE_SHA
        and source["max_new_tokens"] == m.LIMIT == 2048
        and source["seed"] == 0
        and source["warmup"] == 32
        and all(j == source["jobs"][k] for k, j in jobs.items()),
        "frozen jobs",
    )
    root.mkdir(exist_ok=True)
    m.once(root / "admission.json", proof)
    m.once(root / "origin.json", identity)
    d.legacy.csv_out(root / "gate-speed.csv", proof["speed"])
    d.legacy.csv_out(root / "gate-capacity.csv", proof["capacity"])
    d.legacy.csv_out(
        root / "gate-audit.csv",
        [{k: v for k, v in a.items() if k != "examples"} for a in proof["audits"]],
    )
    d.legacy.csv_out(root / "gate-selection.csv", proof["switches"])
    models = {}
    for model in d.MODELS:
        spec = source["models"][model]
        d.verify_model(model, spec)
        models[model] = {k: v for k, v in spec.items() if k not in ("inputs", "draft")}
        models[model]["inputs"] = {k: spec["inputs"][k] for k in DATASETS}
        sub = Path("inputs") / m.SHORT[model]
        name = sub / "template.json"
        copy_input(d.BASE / name, root / name, spec["template_sha256"])
        tok = m.tokenizer(model)
        require(
            tok.chat_template == read(root / name)["chat_template"], "chat template"
        )
        for ds in DATASETS:
            name = sub / (ds + ".json")
            copy_input(d.BASE / name, root / name, spec["inputs"][ds]["sha256"])
            rows = read(root / name)
            require(
                len(rows) == m.COUNTS[ds]
                and max(len(x["input_ids"]) for x in rows)
                == spec["inputs"][ds]["longest"]
                and all(m.prompts.render(tok, model, x["turns"]) == x for x in rows),
                ("prompt drift", ds),
            )
    m.once(
        root / "manifest.json",
        {
            "runtime_sha": identity["runtime_sha"],
            "parent_sha": BASE_SHA,
            "parent_manifest_sha256": d.BASE_HASH,
            "gate_sha256": m.sha(root / "admission.json"),
            "models": models,
            "jobs": jobs,
            "methods": list(METHODS),
            "mode": "greedy",
            "loopcache_method": "auto",
            "depth": 4,
            "max_new_tokens": 2048,
            "warmup": 32,
            "seed": 0,
            "lock_dir": str(d.BASE / "locks"),
        },
    )
    print(root, m.sha(root / "manifest.json"), flush=True)


def manifest(root):
    spec = read(root / "manifest.json")
    require(
        root == path_for(spec["runtime_sha"])
        and spec["jobs"] == matrix()
        and spec["parent_manifest_sha256"] == d.BASE_HASH
        and spec["max_new_tokens"] == 2048
        and spec["gate_sha256"] == m.sha(root / "admission.json")
        and spec["loopcache_method"] == "auto"
        and spec["methods"] == list(METHODS),
        "archive drift",
    )
    return spec


def binding(root, job, card):
    require(
        job["dataset"] in DATASETS
        and matrix()[job["key"]] == job
        and m.allowed(card)
        and card["uuid"].startswith("GPU-")
        and "/" not in card["uuid"],
        "job/device",
    )
    return {
        **m.bind(root, job, card),
        "runtime_sha": root.name.removeprefix("loopcache-auto-"),
        "baseline_sha": BASE_SHA,
        "loopcache_policy": "auto",
    }


def inputs(root, job):
    model, ds = job["model"], job["dataset"]
    require(ds in DATASETS, "dataset")
    spec = manifest(root)["models"][model]
    d.verify_model(model, spec)
    sub = Path("inputs") / m.SHORT[model]
    name = sub / (ds + ".json")
    require(
        m.sha(root / name) == spec["inputs"][ds]["sha256"] == m.sha(d.BASE / name)
        and m.sha(root / sub / "template.json") == spec["template_sha256"],
        "frozen input",
    )
    return read(root / name)


@contextmanager
def service(root, path, job, method, size, longest):
    require(job["dataset"] in DATASETS and method in METHODS, "scope")
    require(job["host"] == HOST and dispatchable(job), "retired host or excluded GPU")
    owns(job)
    port = bench.paired_port(job["index"])
    context = m.context(job["model"], job["dataset"], longest)
    cmd = bench.service_command(job["model"], "ar", port, size, context)
    if method == "loopcache":
        cmd += ["--speculative-algorithm", "LOOPCACHE", "--loopcache-method", "auto"]
    env = {
        "SGLANG_CACHE_DIR": str(root / "cache" / HOST / job["uuid"]),
        "SGLANG_RECURRENT_AR_CDB": "0",
        "SPECVQ_REQUIRE_CUDA_GRAPH": "1" if method == "loopcache" else "0",
    }
    url = f"http://127.0.0.1:{port}"
    with m.devices.supervised(path, job["index"], port, cmd, extra_env=env) as (
        proc,
        guard,
        pre,
    ):
        require(
            all(pre[k] == job[k] for k in ("host", "index", "uuid"))
            and pre["revision"] == job["runtime_sha"],
            "preflight",
        )
        m.once(
            path / "options.json",
            {
                "pid": proc.pid,
                "env": env,
                "shared_lock": str(shared_path(job)),
                "driver_sha": m.devices.command(
                    "git", "-C", str(DRIVER), "rev-parse", "HEAD"
                ),
                "draft_sha256": None,
            },
        )
        deadline = time.monotonic() + 1200
        log = path / "service.log"
        while "The server is fired up and ready to roll!" not in log.read_text(
            errors="replace"
        ):
            guard.ready()
            require(
                proc.poll() is None and time.monotonic() < deadline, ("startup", path)
            )
            time.sleep(0.5)
        m.once(
            path / "listener.json", {"port": port, "owner": bench.listener(proc, port)}
        )
        with bench.http(url, "/get_server_info", timeout=30) as response:
            info = json.load(response)
        bench.verify_info(info, cmd)
        require(
            info["ouro_decode_profile"] == "optimized"
            and info["ouro_fused_sandwich"]
            and info["enable_fp32_lm_head"]
            and info["mem_fraction_static"] == 0.88
            and info["triton_attention_num_kv_splits"] == 8
            and info.get("speculative_algorithm")
            == ("LOOPCACHE" if method == "loopcache" else None)
            and (method == "ar" or info["loopcache_method"] == "auto"),
            "profile",
        )
        m.once(path / "info.json", info)
        with log.open(errors="replace") as logs:
            logs.seek(0, os.SEEK_END)

            def run(ids, limit, stops):
                require(
                    proc.poll() is None
                    and len(ids) == size
                    and all(len(x) + limit + 16 <= context for x in ids),
                    "service/context",
                )
                return d.batch(
                    proc,
                    guard,
                    logs,
                    url,
                    ids,
                    limit,
                    "ar" if method == "ar" else "auto",
                    stops,
                )

            yield run, guard
        guard.finish()
        require(proc.poll() is None, "lost server")


def annotate(result, records):
    if result["method"] == "ar":
        result["cycle_unit"] = "AR decode token"
        return result
    one = three = steps = graph = peak = emitted = verified = accepted = promoted = (
        count
    ) = 0
    for row in records:
        for req in row["raw"]:
            stats = req["loopcache"]
            n1, n3 = stats["m1_steps"], stats["m3_steps"]
            require(
                n1 + n3 == stats["steps"] == stats["graph_steps"]
                and stats["emitted"] == len(req["output_ids"]) - 1
                and stats["method"] == ("3" if n3 else "1")
                and 0 <= stats["accepted"] <= stats["verified"] <= stats["emitted"],
                "per-request audit",
            )
            one += n1
            three += n3
            graph += stats["graph_steps"]
            steps += stats["steps"]
            peak = max(peak, stats["peak_batch"])
            emitted += stats["emitted"]
            verified += stats["verified"]
            accepted += stats["accepted"]
            promoted += int(n1 > 0 and n3 > 0)
            count += 1
    require(
        (count, emitted, steps, accepted, verified)
        == (
            result["requests"],
            result["decode_tokens"],
            result["active_row_cycles"],
            result["accepted_draft_tokens"],
            result["verified_draft_tokens"],
        )
        and 0 < steps == graph
        and 0 < peak <= result["actual_batch"],
        "totals",
    )
    return {
        **result,
        "cycle_unit": "active request tick",
        "loopcache_method": "1+3" if one and three else ("3" if three else "1"),
        "m1_steps": one,
        "m3_steps": three,
        "promoted_requests": promoted,
        "steps": steps,
        "emitted": emitted,
        "verified": verified,
        "accepted": accepted,
        "peak_batch": peak,
        "graph_steps": graph,
        "gamma_per_tick": emitted / steps,
        "depth_equivalent_gamma": 4 * emitted / steps,
    }


def formal(root, job, src, segment, method):
    key = job["key"]
    seg = root / "jobs" / key / segment
    folder = seg / method
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = list(m.batches(job, segment))
    missing = [x for x in plan if not (raw / measure.name(*x[:2])).exists()]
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
        start, _, b = plan[0]
        if method == "ar" and job["dataset"] == "MT-Bench":
            m.tokenizer(job["model"])
        pending = []
        with service(
            root, path, job, method, b, max(len(x["input_ids"]) for x in src)
        ) as (run, guard):
            warm = run([r["input_ids"] for r in src[start : start + b]], 32, set())
            m.once(path / "warm.json", warm)
            print("ready", key, segment, method, b, path, flush=True)
            for j, (i, t, b) in enumerate(missing):
                if t and method == "ar":
                    guard.finish()
                measure.promote(guard, pending, raw)
                rows = measure.batch_rows(seg, src, job, i, t, b, method == "ar")
                ids = [x["input_ids"] for x in rows]
                row = run(ids, m.LIMIT, set(m.STOPS[job["model"]]))
                row.update(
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
                measure.check(row, job, method, segment, rows, i, t)
                require(
                    b == 1
                    or min(map(len, row["output_ids"])) < 32
                    or row["live_B_seconds"] > 0,
                    "requested batch did not overlap",
                )
                out = path / "pending" / measure.name(i, t)
                m.once(out, row)
                guard.record(out)
                pending.append((len(guard.outputs), out))
                m.save(
                    folder / "progress.json",
                    {
                        "returned": len(plan) - len(missing) + j + 1,
                        "total": len(plan),
                        "last_tok_s": row["whole_decode_tok_s"],
                        "time": time.time(),
                    },
                )
            guard.finish()
            measure.promote(guard, pending, raw)
            require(not pending, "unverified")
        time.sleep(3)
    result = measure.reduce(seg, job, segment, method, src)
    result = annotate(result, (read(raw / measure.name(i, t)) for i, t, _ in plan))
    m.once(
        root / "points" / f"{key}.{segment}.{method}.json",
        {"status": "complete", **result},
    )
    print(key, segment, method, result["whole_decode_tok_s"], flush=True)
