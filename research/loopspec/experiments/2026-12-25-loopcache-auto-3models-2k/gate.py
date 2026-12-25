"""Guarded SGLang SSE checks and throughput measurements on the same UUID."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from protocol3 import (
    BASE,
    BENCH,
    HERE,
    LOG,
    MODELS,
    TRACK,
    card,
    cases,
    d,
    legacy,
    m,
    manifest,
    read,
    require,
    workspace,
)


def stats(rows, text, method, depth):
    extra = {
        k: tuple(map(int, v))
        for k, *v in re.findall(
            r"LoopCache rid=(\S+).*?m1_steps=(\d+) m3_steps=(\d+) m2_steps=(\d+)", text
        )
    }
    found = {}
    expected = {r["rid"] for r in rows}
    for rid, *values in d.old.LOG.findall(text):
        if rid not in extra:
            raise LookupError(rid)
        which, steps, n, accepted, verified, replay, peak = map(int, values)
        if not steps:
            require(
                n == verified == accepted == peak == replay == 0
                and not any(extra[rid]),
                "invalid prefill-only counts",
            )
            if rid not in expected:
                continue
        one, three, two = extra[rid]
        require(
            which in (1, 2)
            and (method == "auto" or which == int(method))
            and rid not in found,
            "algorithm",
        )
        require(
            steps == replay == one + two
            and three == 0
            and 0 <= accepted <= verified <= n,
            "replay/steps",
        )
        found[rid] = {
            "method": which,
            "steps": steps,
            "emitted": n,
            "accepted": accepted,
            "verified": verified,
            "graph_steps": replay,
            "peak_batch": peak,
            "m1_steps": one,
            "m2_steps": two,
            "m3_steps": three,
            "gamma_per_tick": n / steps if steps else None,
            "depth_equivalent_gamma": depth * n / steps if steps else None,
        }
    for row in rows:
        if row["rid"] not in found:
            if len(row["output_ids"]) == 1:
                continue
            raise LookupError(row["rid"])
        value = found[row["rid"]]
        require(value["emitted"] == len(row["output_ids"]) - 1, "emission")
        row["loopcache"] = value
    require(found.keys() <= {r["rid"] for r in rows}, "stale request")
    return tuple(
        sum(r[k] for r in found.values()) for k in ("steps", "accepted", "verified")
    )


def measure(proc, guard, logs, url, ids, limit, stops, method, depth, strict):
    guard.ready()
    if method == "ar" and not strict:
        return TRACK.run_batch(proc, guard, logs, url, ids, "ar", False, limit, stops)
    opts = BENCH.params(False, limit, stops)
    if strict:
        rows = d.reference_batch(url, ids, opts)
    else:
        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
            rows = list(pool.map(lambda x: BENCH.stream(url, x, opts), ids))
    guard.ready()
    text = logs.read()
    if method == "ar":
        totals = BENCH.counts("ar", rows, text)
    else:
        for retry in range(151):
            try:
                totals = stats(rows, text, method, depth)
                break
            except LookupError:
                if retry == 150:
                    raise
                time.sleep(0.02)
                text += logs.read()
    result = BENCH.http_metrics(
        rows, len(ids), "ar" if method == "ar" else "loopcache", totals, stops
    )
    BENCH.validate(result, ids, stops, limit)
    result.update(
        sampling_params=opts,
        input_ids=ids,
        num_retractions=sum(r["meta"]["num_retractions"] for r in rows),
        decode_peak_running=max(
            r.get("loopcache", {}).get("peak_batch", 0) for r in rows
        ),
    )
    require(
        proc.poll() is None and result["num_retractions"] == 0, "retracted or failed"
    )
    return result


@contextmanager
def serve(path, model, gpu, b, method, sha, ds, longest, strict=False):
    index = gpu["index"]
    port = BENCH.paired_port(index)
    context = m.context(model, ds, longest)
    env = {
        "SPECVQ_REQUIRE_CUDA_GRAPH": "0" if method == "ar" else "1",
        "SGLANG_RECURRENT_AR_CDB": "0",
        "SGLANG_LOOPCACHE_REFERENCE": str(int(strict)),
        "SGLANG_CACHE_DIR": str(LOG / "cache" / gpu["uuid"]),
        "REPO": str(Path.cwd()),
    }
    if model == m.DORY_NAME:
        cmd = TRACK.serve.cli("ar", port, b, context, max(65536, b * (longest + 2176)))
        env.update(
            SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS="1",
            SGLANG_DISABLE_LEAN_ATTENTION="1",
            SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE="1",
        )
    else:
        cmd = BENCH.service_command(model, "ar", port, b, context)
    if strict:
        env.update(
            SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS="1",
            SGLANG_DISABLE_LEAN_ATTENTION="1",
        )
        if "--triton-attention-num-kv-splits" not in cmd:
            cmd += ["--triton-attention-num-kv-splits", "8"]
        cmd[cmd.index("--max-running-requests") + 1] = str(b)
        cmd += ["--bf16-gemm-backend", "torch"]
        i = cmd.index("-m")
        cmd[i : i + 2] = [
            str(HERE.parent / "2026-12-25-loopcache-auto-2k/reference_service.py")
        ]
    if method != "ar":
        cmd += ["--speculative-algorithm", "LOOPCACHE", "--loopcache-method", method]
        if model == m.DORY_NAME and method == "margin":
            cmd[-1] = "1"
            cmd += ["--loopcache-confidence-margin", "0.125"]
            method = "1"
    require(
        cmd[cmd.index("--model-path") + 1] == manifest()["models"][model]["path"],
        "wrong weights",
    )
    url = f"http://127.0.0.1:{port}"
    with m.devices.supervised(path, index, port, cmd, extra_env=env) as (
        proc,
        guard,
        pre,
    ):
        require(
            pre["uuid"] == gpu["uuid"]
            and pre["host"] == gpu["host"]
            and pre["revision"] == sha,
            "binding",
        )
        m.once(
            path / "options.json",
            {"draft_sha256": None, "env": env, "context": context, "pid": proc.pid},
        )
        deadline = time.monotonic() + 1500
        log = path / "service.log"
        while True:
            guard.ready()
            require(
                proc.poll() is None and time.monotonic() < deadline,
                ("server died", path),
            )
            text = log.read_text(errors="replace")
            if "The server is fired up and ready to roll!" in text:
                break
            time.sleep(1)
        BENCH.listener(proc, port)
        with BENCH.http(url, "/get_server_info", timeout=30) as response:
            info = json.load(response)
        m.save(path / "info.json", info)
        BENCH.verify_info(info, cmd)
        if method == "ar":
            require(info.get("speculative_algorithm") is None, "AR")
        else:
            require(
                info["speculative_algorithm"] == "LOOPCACHE"
                and str(info["loopcache_method"]) == method,
                "method",
            )
        if model == m.DORY_NAME:
            require("Loaded 507 Dory checkpoint tensors" in text, "Dory weights")
        print("ready", path, flush=True)
        with log.open(errors="replace") as logs:
            logs.seek(0, 2)

            def run(ids, limit, stops):
                return measure(
                    proc,
                    guard,
                    logs,
                    url,
                    ids,
                    limit,
                    stops,
                    method,
                    4 if model == m.DORY_NAME else 32,
                    strict,
                )

            yield run, guard
        guard.finish()


def main(a):
    sha = workspace()
    require(a.grid in ("speed", "audit", "capacity"), "grid")
    model = MODELS[a.model]
    gpu = card(a.index)
    folder = LOG / a.tag / f"{a.model}-{a.b}"
    all_ids = cases(model, a.b, a.grid)
    if a.grid == "speed" and model != m.DORY_NAME:
        ref = LOG / a.ref / folder.name
        require(
            read(ref / "pass.json") == gpu
            and read(ref / "spec.json")["ids"] == all_ids[f"b{a.b}"],
            "official pairing",
        )
    with legacy.reservation(BASE, gpu):
        m.once(folder / "card.json", {**gpu, "sha": sha})
        for label in a.methods.split(","):
            target = folder / label
            longest = max(len(ids) for values in all_ids.values() for ids in values)
            with serve(
                target / "server",
                model,
                gpu,
                a.b,
                label,
                sha,
                "MATH-500",
                longest,
                a.strict,
            ) as (run, guard):
                for key, ids in all_ids.items():
                    warm = run(ids, 32, set())
                    require(warm["output_tokens"] == 32 * len(ids), "warmup")
                    result = run(
                        ids,
                        a.tokens,
                        set(m.STOPS[model])
                        if a.grid == "audit" and key != "continued"
                        else set(),
                    )
                    out = target / (key + ".json")
                    result.update(
                        method=label,
                        case=key,
                        input_hash=m.digest(ids),
                        binding={**gpu, "mode": "greedy", "runtime_sha": sha},
                        position=0,
                        turn=0,
                        segment="gate",
                        actual_batch=len(ids),
                    )
                    m.once(out, result)
                    guard.record(out)
                    if a.grid == "audit" and label != "ar":
                        errors = TRACK.compare(read(folder / "ar" / out.name), result)
                        m.once(target / (key + "-diffs.json"), errors)
                        print(
                            "diffs",
                            key,
                            len(errors),
                            sum(e["stop_diff"] for e in errors),
                            flush=True,
                        )
                    if a.grid in ("speed", "capacity") and label != "ar":
                        require(
                            result["output_tokens"] == a.tokens * a.b
                            and result["decode_peak_running"] == a.b
                            and (a.b == 1 or result["live_B_seconds"] > 0),
                            "load",
                        )
                    print(
                        label,
                        key,
                        result["output_tokens"],
                        result["whole_decode_tok_s"],
                        result["num_retractions"],
                        flush=True,
                    )
            time.sleep(3)
        m.once(folder / "done.json", vars(a))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("tag", "index", "model", "b", "grid", "tokens", "methods"):
        p.add_argument(arg, type=int if arg in ("index", "b", "tokens") else str)
    p.add_argument("--ref", default="ref2048")
    p.add_argument("--strict", action="store_true")
    main(p.parse_args())
