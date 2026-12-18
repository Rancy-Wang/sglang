"""One method per child process. The caller binds the paired group to one UUID."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen
import uuid

from prompts import DATASETS, MODELS, model_path, render, save, tokenizer
from safety import HOST, REPO, preflight


def http(url, route, payload=None, timeout=1800):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(
        url + route, data=body, headers={"Content-Type": "application/json"}
    )
    return urlopen(request, timeout=timeout)


def params(sampling, limit, stops):
    return dict(
        temperature=1.0 if sampling else 0.0,
        top_k=-1 if sampling else 1,
        top_p=0.7 if sampling else 1.0,
        max_new_tokens=limit,
        stop_token_ids=sorted(stops),
        ignore_eos=not stops,
        no_stop_trim=True,
    )


def stream(url, ids, options, *, audit=False, record=False, nucleus=False):
    rid = ("audit-" if audit else "meter-" if record else "") + uuid.uuid4().hex
    if nucleus:
        rid = "nucleus-" + rid
    start = time.perf_counter()
    events = []
    out = []
    final = None
    with http(
        url,
        "/generate",
        dict(rid=rid, input_ids=ids, stream=True, sampling_params=options),
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            obj = json.loads(raw)
            if "error" in obj:
                raise RuntimeError(obj)
            final = obj["meta_info"]
            n = final["completion_tokens"]
            cur = obj.get("output_ids") or []
            out = cur if len(cur) == n else out + cur
            if n != len(out):
                raise ValueError((rid, len(out), n))
            if n:
                events.append((time.perf_counter(), n))
    if (
        not events
        or not final
        or not final.get("finish_reason")
        or final["finish_reason"]["type"] not in ("stop", "length")
        or final.get("num_retractions", 0)
    ):
        raise RuntimeError((rid, final))
    return dict(rid=rid, sent=start, output_ids=out, events=events, meta=final)


def counts(method, rows, logs):
    decoded = sum(len(r["output_ids"]) - 1 for r in rows)
    if method == "ar":
        return decoded, 0, 0
    cycles = accepted = tested = 0
    for row in rows:
        if len(row["output_ids"]) == 1:
            continue
        rid = re.escape(row["rid"])
        if method == "loopspec":
            m = re.search(
                rf"LoopSpec rid={rid} cycles=(\d+) reused=\d+ restarts=\d+ accepted=\[(\d+), (\d+)\] rejected=\d+ proposed=\[\d+, \d+\] tested=\[(\d+), (\d+)\]",
                logs,
            )
            if not m:
                raise LookupError(row["rid"])
            c, a, b, u, v = map(int, m.groups())
            acc, slots = a + b, u + v
        elif method in ("lcs", "lcsh-dflash2"):
            m = re.search(
                rf"LCS-v2 rid={rid} cycles=(\d+) emitted=(\d+) gamma=[\d.]+ accepted=(\d+) verified=(\d+)",
                logs,
            )
            if not m:
                raise LookupError(row["rid"])
            c, emitted, acc, slots = map(int, m.groups())
            if emitted != len(row["output_ids"]) - 1:
                raise ValueError((row["rid"], emitted, len(row["output_ids"])))
        elif method in ("fg-fixed", "fg-cost"):
            m = re.search(rf"FLOODGATES rid={rid} stats=(\{{[^\n]+\}})", logs)
            if not m:
                raise LookupError(row["rid"])
            record = json.loads(m.group(1))
            if record["emitted"] != len(row["output_ids"]) - 1:
                raise ValueError("FLOODGATES scheduler/worker output mismatch")
            row["fg_cycles"] = record["cycles"]
            c, acc, slots = (
                len(record["cycles"]),
                record["accepted"],
                record["verified"],
            )
        elif method == "dflash2":
            meta = row["meta"]
            c, acc, slots = [
                meta[k]
                for k in (
                    "spec_verify_ct",
                    "spec_num_correct_drafts",
                    "spec_num_proposed_drafts",
                )
            ]
            if slots != 7 * c:
                raise ValueError("Unexpected DFlash width")
        else:
            raise ValueError(method)
        if not 0 <= acc <= slots or c <= 0:
            raise ValueError((c, acc, slots))
        cycles += c
        accepted += acc
        tested += slots
    return cycles, accepted, tested


def http_metrics(rows, batch, method, stats, stops):
    firsts = [r["events"][0][0] for r in rows]
    lasts = [r["events"][-1][0] for r in rows]
    begin = min(r["sent"] for r in rows)
    start, end = max(firsts), max(lasts)

    def at(t):
        return sum(max((n for s, n in r["events"] if s <= t), default=0) for r in rows)

    outs = [r["output_ids"] for r in rows]
    total = sum(map(len, outs))
    decoded = total - len(rows)
    t = end - start
    live = max(0.0, min(lasts) - start) if len(rows) == batch else 0.0
    whole = total - at(start)
    tokens = at(min(lasts)) - at(start) if live else 0
    forward = [r["meta"].get("forward_entry_time") for r in rows]
    prefill = [r["meta"].get("prefill_finished_time") for r in rows]
    scheduler = max(prefill) - min(forward) if all(forward + prefill) else None
    n, acc, verified = stats
    timings = {}
    if method in ("fg-fixed", "fg-cost"):
        for row in rows:
            for cycle, draft_ms, verify_ms in row.get("fg_cycles", []):
                if timings.setdefault(cycle, (draft_ms, verify_ms)) != (
                    draft_ms,
                    verify_ms,
                ):
                    raise ValueError("Conflicting CUDA events for one cycle")
    cycles = len(timings) or (n if batch == 1 else None)
    return dict(
        output_ids=outs,
        stop_reasons=["stop" if o[-1] in stops else "length" for o in outs],
        prefill_s=scheduler,
        prefill_source="scheduler" if scheduler is not None else "unavailable",
        ttft_s=start - begin,
        decode_s=t,
        e2e_s=end - begin,
        prompt_tokens=sum(r["meta"]["prompt_tokens"] for r in rows),
        output_tokens=total,
        decode_tokens=decoded,
        whole_decode_tokens=whole,
        whole_decode_tok_s=whole / t if t else None,
        unaligned_decode_s=end - min(firsts),
        live_B_seconds=live,
        live_B_tokens=tokens,
        live_B_tok_s=tokens / live if live else None,
        verify_cycles=cycles,
        draft_ms=sum(x for x, _ in timings.values()) / cycles if timings else None,
        verify_ms=sum(y for _, y in timings.values()) / cycles if timings else None,
        active_row_cycles=n,
        accepted_draft_tokens=acc,
        verified_draft_tokens=verified,
        accept_rate=acc / verified if verified else None,
        accept_length=decoded / n if n else None,
        emit_per_row=decoded / n if n else None,
        ms_per_cycle=1000 * (end - min(firsts)) / cycles if cycles else None,
        raw=rows,
        clock="http-stream",
        counter_source="scheduler"
        if method == "dflash2"
        else "worker"
        if method != "ar"
        else "decode",
    )


def service_command(
    model,
    method,
    port,
    batch,
    context,
    calibration_length=None,
    *,
    v2=False,
    paired_draft=None,
    greedy_ablation=False,
    pure_v2=False,
):
    draft = Path.home() / "models" / (model + "-DFlash2")
    if pure_v2 and (
        model != MODELS[0] or method != "dflash2" or paired_draft is None
        or greedy_ablation or v2
    ):
        raise ValueError("Expected a paired Ouro-2.6B Pure DFlash2 v2 launch")
    if paired_draft is not None:
        if (
            v2
            or paired_draft != draft.with_name(draft.name + "-onpolicy100k")
            or model not in MODELS[:2]
            or method not in ("dflash2", "lcsh-dflash2")
            or (model == MODELS[0] and method != "lcsh-dflash2" and not (greedy_ablation or pure_v2))
        ):
            raise ValueError("Invalid paired on-policy draft")
        draft = paired_draft
    if v2:
        from paper_ouro26 import DRAFT, MODEL, METHOD

        if model != MODEL or method != METHOD:
            raise ValueError("v2 is restricted to Ouro-2.6B LCSH")
        draft = DRAFT
    if method in ("dflash2", "lcsh-dflash2"):
        if paired_draft is not None:
            if not (draft / "config.json").is_file():
                raise ValueError("Missing verified draft")
        elif model == MODELS[1]:
            from paper_ouro14 import verify_draft

            verify_draft(draft)
        elif model != MODELS[0] or not (draft / "config.json").exists():
            raise RuntimeError("Pending DFlash2 training or missing checkpoint")
    path = model_path(model)
    ouro = model.startswith("Ouro")
    if method not in (
        "ar",
        "loopspec",
        "lcs",
        "lcsh-dflash2",
        "dflash2",
        "fg-fixed",
        "fg-cost",
    ):
        raise ValueError("Unknown service method")
    graph_sizes = sorted({batch, *(1 << n for n in range(batch.bit_length()))})
    # All methods share this serving contract. The datasets supply token IDs.
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(path),
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp-size",
        "1",
        "--dtype",
        "bfloat16",
        "--context-length",
        str(context),
        "--max-running-requests",
        str(batch + 1),
        "--mem-fraction-static",
        "0.88",
        "--disable-radix-cache",
        "--page-size",
        "1",
        "--chunked-prefill-size",
        "4096",
        "--attention-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--disable-overlap-schedule",
        "--return-output-ids",
        "--incremental-streaming-output",
        "--stream-interval",
        "1",
        "--random-seed",
        "0",
        "--cuda-graph-backend-decode",
        "full",
        "--cuda-graph-bs-decode",
        *map(str, graph_sizes),
        "--cuda-graph-backend-prefill",
        "disabled",
    ]
    if ouro:
        cmd += [
            # CUDA BF16 operands with an FP32 output. Avoid collapsing
            # neighboring candidate scores before the top-p threshold.
            "--enable-fp32-lm-head",
            "--ouro-fused-sandwich",
            "--ouro-decode-profile",
            "optimized",
            "--triton-attention-num-kv-splits",
            "8",
        ]
    else:
        overrides = {"recurrent_init_mode": "position"}
        if method == "loopspec":
            overrides["post_kv_repeats"] = 32
        cmd += ["--json-model-override-args", json.dumps(overrides)]
    if method == "loopspec":
        cmd += [
            "--speculative-algorithm",
            "LOOPSPEC",
            "--speculative-draft-depth",
            "1" if ouro else "4",
        ]
    elif method == "lcs":
        cmd += ["--speculative-algorithm", "LCS"]
    elif method == "lcsh-dflash2":
        cmd += [
            "--speculative-algorithm",
            "LCSH",
            "--lcs-draft-variant",
            "dflash2",
            "--lcsh-verify-width",
            "7" if batch >= 8 else "8",
            "--speculative-draft-model-path",
            str(draft),
        ]
    if method in ("fg-fixed", "fg-cost"):
        from check_assets import paths

        target, adapter = paths(model)
        if target != path:
            raise ValueError("Wrong adapter target")
        if not calibration_length or not 0 < calibration_length < context:
            raise ValueError("Missing or invalid actual FLOODGATES prompt length")
        cmd += [
            "--speculative-algorithm",
            "FLOODGATES",
            "--speculative-draft-model-path",
            str(adapter),
            "--floodgates-schedule",
            method.split("-")[1],
            "--floodgates-calibration-length",
            str(calibration_length),
        ]
    if model == MODELS[-1]:
        cmd.remove("--trust-remote-code")
    if method == "dflash2":
        cmd += [
            "--speculative-algorithm",
            "DFLASH2" if pure_v2 else "DFLASH",
            "--speculative-draft-model-path",
            str(draft),
            "--speculative-dflash-block-size",
            "8",
        ]
    return cmd + ["--enable-metrics"]


def replay(rows, events):
    by_rid = {r["rid"]: [] for r in rows}
    if len(by_rid) != len(rows):
        raise ValueError("Duplicate AR request id")
    for line in events:
        rids, winners, ids, vals = json.loads(line)
        for rid, winner, tokens, values in zip(rids, winners, ids, vals, strict=True):
            if rid not in by_rid:
                raise ValueError("Unrelated AR request")
            by_rid[rid].append(dict(winner=winner, ids=tokens, values=values))
    result = []
    for row in rows:
        steps = by_rid[row["rid"]]
        if [s["winner"] for s in steps] != row["output_ids"]:
            raise ValueError("Incomplete AR replay or incorrect request association")
        result.append(dict(rid=row["rid"], output_ids=row["output_ids"], steps=steps))
    return result


def paired_port(index):
    # One device lease per local index. Stay outside the ephemeral range used
    # by outgoing connections and by services from older campaigns.
    if index not in range(8):
        raise ValueError("invalid GPU index")
    low, high = map(
        int, Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()
    )
    for port in range(18000 + index, 26000, 8):
        if low <= port <= high:
            continue
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise InterruptedError("no free device port")


def listener(proc, port):
    lines = subprocess.check_output(
        ["ss", "-Hltnp", f"sport = :{port}"], text=True, timeout=10
    ).splitlines()
    if (
        proc.poll() is not None
        or len(lines) != 1
        or f"127.0.0.1:{port}" not in lines[0].split()
        or set(re.findall(r"pid=(\d+)", lines[0])) != {str(proc.pid)}
    ):
        raise InterruptedError("HTTP listener does not belong to our child")
    return lines[0]


def verify_info(info, cmd):
    for flag, key in (
        ("--port", "port"),
        ("--model-path", "model_path"),
        ("--max-running-requests", "max_running_requests"),
    ):
        if str(info.get(key)) != cmd[cmd.index(flag) + 1]:
            raise ValueError("unexpected server info: " + key)


@contextmanager
def server(
    directory,
    job,
    method,
    context,
    calibration_length,
    *,
    sampling_v2=False,
    profile_sampling=False,
    guard=None,
    paired_draft=None,
    paired_index=None,
    pure_v2=False,
):
    if (sampling_v2 or profile_sampling) and (
        not job["sampling"] or method not in ("lcs", "lcsh-dflash2")
    ):
        raise ValueError("Sampling trial limited to LCS and LCSH")
    if paired_index is not None:
        port = paired_port(paired_index)
    else:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
    cmd = service_command(
        job["model"],
        method,
        port,
        job["batch"],
        context,
        calibration_length,
        v2="draft_sha256" in job or sampling_v2,
        paired_draft=paired_draft,
        greedy_ablation=job["stage"] == "greedy-ablation" and not job["sampling"],
        pure_v2=pure_v2,
    )
    if "draft_sha256" in job:
        from paper_ouro26 import check_command

        check_command(cmd, directory.parent)
    url = f"http://127.0.0.1:{port}"
    path = directory / f"server-{time.time_ns()}.log"
    audit = method == "ar" and not job["sampling"] and job["stage"] != "main"
    env = dict(os.environ)
    if pure_v2:
        from prompts import ROOT

        plugin = ROOT / "pure-cli" / job["env"]["sha"]
        source = Path(__file__).parent / "pure_cli" / "ouro_pure_alias.py"
        if (plugin / source.name).read_bytes() != source.read_bytes():
            raise ValueError("DFLASH2 alias package mismatch")
        env["PYTHONPATH"] = str(plugin) + os.pathsep + env["PYTHONPATH"]
        env["SGLANG_PLUGINS"] = "ouro_pure"
    env.pop("SGLANG_LOOPSPEC_AR_AUDIT", None)
    env.pop("SGLANG_LOOPSPEC_NUCLEUS_AUDIT", None)
    if profile_sampling or job["stage"] == "sampling-retest":
        if not job["sampling"] or method not in ("lcs", "lcsh-dflash2"):
            raise ValueError("Unexpected Sampling service")
        env["SGLANG_LCS_PRECAPTURE_SAMPLING"] = "1"
    if profile_sampling:
        env["SGLANG_LCS_CYCLE_PROFILE"] = "1"
        env["SGLANG_LCS_VALIDATE_AR"] = "1"
        env["SGLANG_LOOPSPEC_NUCLEUS_AUDIT"] = str(directory / "sampling.nucleus.jsonl")
    nucleus = job["stage"] == "nucleus"
    if nucleus:
        from campaign import nucleus_job

        if any(job[k] != v for k, v in nucleus_job().items()):
            raise ValueError("Not a diagnostic request")
        probe_path = path.with_suffix(".nucleus.jsonl")
        probe_path.touch(exist_ok=False)
        env["SGLANG_LOOPSPEC_NUCLEUS_AUDIT"] = str(probe_path)
    trace = path.with_suffix(".jsonl")
    if audit:
        trace.touch(exist_ok=False)
        timed_trace = Path(str(trace) + ".timed")
        timed_trace.touch(exist_ok=False)
        env["SGLANG_LOOPSPEC_AR_AUDIT"] = str(trace)
    with path.open("w") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    try:
        if guard is not None:
            guard.bind(proc)
        save(
            directory / "launch.json",
            dict(command=cmd, pid=proc.pid, host=HOST, uuid=job["uuid"]),
        )
        deadline = time.monotonic() + 1200
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(("Server failed", proc.returncode, path))
            if "The server is fired up and ready to roll!" in path.read_text(
                errors="replace"
            ):
                if paired_index is not None:
                    owner = listener(proc, port)
                with http(url, "/get_server_info", timeout=30) as response:
                    info = json.load(response)
                if paired_index is not None:
                    verify_info(info, cmd)
                    save(
                        directory / "listener.json",
                        dict(index=paired_index, pid=proc.pid, port=port, owner=owner),
                    )
                save(directory / "info.json", info)
                break
            time.sleep(1)
        with path.open(errors="replace") as logs:
            controls = set()

            def run(ids, limit, stops, *, audit_sampling=False):
                if paired_index is not None and proc.poll() is not None:
                    raise InterruptedError("paired server exited before request")
                if guard is not None:
                    guard.ready()
                if audit_sampling and (not profile_sampling or len(ids) != 1):
                    raise ValueError("Single-request Sampling audit only")
                opts = params(job["sampling"], limit, stops)
                with ThreadPoolExecutor(max_workers=len(ids)) as pool:
                    rows = list(
                        pool.map(
                            lambda x: stream(
                                url,
                                x,
                                opts,
                                record=audit,
                                nucleus=(nucleus and bool(stops)) or audit_sampling,
                            ),
                            ids,
                        )
                    )
                if paired_index is not None and proc.poll() is not None:
                    raise InterruptedError("paired server exited during request")
                text = logs.read()
                for attempt in range(101):
                    try:
                        stats = counts(method, rows, text)
                        break
                    except LookupError:
                        if attempt == 100:
                            raise
                        time.sleep(0.02)
                        text += logs.read()
                measured = http_metrics(rows, job["batch"], method, stats, stops)
                if job.get("pure26"):
                    measured["sampling_params"] = opts
                if nucleus and stops:
                    source = {
                        "ar": "ar-reconstructed",
                        "fg-fixed": "floodgates",
                        "fg-cost": "floodgates",
                    }.get(method, method)
                    events = [
                        json.loads(line) for line in probe_path.read_text().splitlines()
                    ]
                    steps = [
                        e
                        for e in events
                        if e["rid"] == rows[0]["rid"] and e["source"] == source
                    ]
                    if len(steps) != len(rows[0]["output_ids"]) - 1:
                        raise RuntimeError(
                            (
                                "Incomplete decode trace",
                                method,
                                len(steps),
                                rows[0]["output_ids"],
                            )
                        )
                    measured["nucleus"] = steps
                    measured["diagnostic_only"] = True
                if audit:
                    # The first independent probe flushes the timed GPU trace.
                    with trace.open() as events, timed_trace.open() as recorded:
                        events.seek(0, os.SEEK_END)
                        recorded.seek(0, os.SEEK_END)
                        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
                            probe = list(
                                pool.map(
                                    lambda x: stream(url, x, opts, audit=True), ids
                                )
                            )
                        measured["ar_original"] = replay(rows, recorded)
                        measured["ar_replay"] = replay(probe, events)
                        measured["replay_stops"] = [
                            "stop" if r["output_ids"][-1] in stops else "length"
                            for r in probe
                        ]
                    # One uninstrumented HTTP observation per distinct batch
                    # for quantifying overhead, never selected as the winner.
                    key = (limit, tuple(sorted(stops)), tuple(map(tuple, ids)))
                    if key not in controls:
                        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
                            clean = list(pool.map(lambda x: stream(url, x, opts), ids))
                        control = http_metrics(
                            clean,
                            job["batch"],
                            method,
                            counts(method, clean, ""),
                            stops,
                        )
                        validate(control, ids, stops, limit)
                        measured["ar_control"] = control
                        measured["ar_control_tok_s"] = control["whole_decode_tok_s"]
                        controls.add(key)
                if job["stage"] == "profile" and stops:
                    from kernel_trace import read_trace

                    trace_dir = directory / f"trace-{time.time_ns()}"
                    trace_dir.mkdir()
                    config = dict(
                        output_dir=str(trace_dir),
                        activities=["GPU"],
                        with_stack=False,
                        record_shapes=False,
                    )
                    with http(url, "/start_profile", config) as response:
                        response.read()
                    try:
                        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
                            traced = list(pool.map(lambda x: stream(url, x, opts), ids))
                    finally:
                        with http(url, "/stop_profile", {}) as response:
                            response.read()
                    save(trace_dir / "requests.json", traced)
                    measured["kernel_profile"] = read_trace(trace_dir, method)
                    measured["diagnostic_only"] = True
                return measured

            yield run
    finally:
        if guard is not None:
            guard.stop.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(
                    timeout=5 if guard is not None and guard.failed.is_set() else 90
                )
            except subprocess.TimeoutExpired:
                if proc.poll() is None and os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=30)


@contextmanager
def engine(directory, job, method, calibration_prompt, capacity):
    if method not in ("ref-fixed", "ref-cost"):
        with server(directory, job, method, capacity, len(calibration_prompt)) as run:
            yield run
        return
    import torch
    from check_assets import paths
    from reference import Reference

    if torch.cuda.device_count() != 1 or str(
        torch.cuda.get_device_properties(0).uuid
    ).lower().removeprefix("gpu-") != job["uuid"].lower().removeprefix("gpu-"):
        raise RuntimeError("CUDA UUID mismatch")
    target, draft = paths(job["model"])
    mode = method.split("-")[1]
    b = job["batch"]
    torch.manual_seed(0)
    with torch.no_grad():
        ref = Reference(
            target, draft, b, calibration_prompt, capacity, job["sampling"], mode
        )

        def run(ids, limit, stops):
            if len(ids) != b:
                raise ValueError("Unexpected partial cohort")
            result = ref.generate(ids, limit, stops)
            result["clock"] = "official-engine"
            return result

        yield run


def validate(result, ids, stops, limit):
    outs = result["output_ids"]
    if (
        len(outs) != len(ids)
        or sum(map(len, ids)) != result["prompt_tokens"]
        or sum(map(len, outs)) != result["output_tokens"]
    ):
        raise ValueError("Input or output length changed")
    for out in outs:
        if (
            not out
            or len(out) > limit
            or stops.intersection(out[:-1])
            or (len(out) < limit and out[-1] not in stops)
        ):
            raise ValueError(("Stop mismatch", out[-4:], len(out), limit))
    result.setdefault("whole_decode_tokens", result["decode_tokens"])
    result.setdefault("unaligned_decode_s", result["decode_s"])
    dt = result["unaligned_decode_s"]
    result["unaligned_decode_tok_s"] = result["decode_tokens"] / dt if dt else None
    if result["decode_tokens"] and (not result["active_row_cycles"] or not dt):
        raise ValueError("Missing decode counters")
    if not 0 <= result["accepted_draft_tokens"] <= result["verified_draft_tokens"]:
        raise ValueError("Inconsistent draft counts")


def measure(job_dir, method):
    job = json.loads((job_dir / "job.json").read_text())
    if "draft_sha256" in job or os.environ.get("LOOPSPEC_OURO26") == "1":
        from paper_ouro26 import check_job

        check_job(job_dir, job, method)
    if (
        job["host"] != HOST
        or job["uuid"] != os.environ["CUDA_VISIBLE_DEVICES"]
        or method not in job["methods"]
    ):
        raise RuntimeError("Mismatched method or lease")
    directory = job_dir / method
    directory.mkdir(exist_ok=True)
    if job["stage"] == "profile":
        from campaign import profile_jobs

        if not any(
            all(job.get(k) == v for k, v in plan.items()) for plan in profile_jobs()
        ):
            raise ValueError("Unknown profile configuration")
    if job["stage"] == "main":
        from report import require_gate

        require_gate(job["env"])
    from prompts import digest

    payload = (job_dir / "cases.json").read_bytes()
    if digest(payload) != job["input_sha256"]:
        raise ValueError("Input contract changed")
    cases = json.loads(payload)
    if not cases or any(c["dataset"] not in DATASETS or not c["stops"] for c in cases):
        raise ValueError("Only paper prompts with checkpoint stops can be served")
    calibration_prompt = max(
        (row["input_ids"] for case in cases for row in case["rows"]), key=len
    )
    max_len = len(calibration_prompt)
    # MT-Bench needs additional room for the AR answer and second question.
    if any(c["dataset"] == "MT-Bench" for c in cases):
        max_len = max(max_len, 2048)
    cap = max(512, ((max_len + job["limit"] + 127) // 64) * 64)
    if job["model"] == MODELS[2] and cap > 4096:
        raise RuntimeError("Huginn context overflow")
    preflight(directory, job["uuid"], job["env"], main=job["stage"] == "main")
    batch = job["batch"]
    with engine(directory, job, method, calibration_prompt, cap) as run:
        warm = [r["input_ids"] for r in cases[0]["rows"]]
        run(warm, min(32, job["limit"]), set())
        if any(c["dataset"] == "MT-Bench" for c in cases) and method == "ar":
            tok = tokenizer(job["model"])
        for i, case in enumerate(cases):
            stops = set(case["stops"])
            for turn in range(1 + int(case["dataset"] == "MT-Bench")):
                rows = case["rows"]
                if turn:
                    path = job_dir / f"history-{i}.json"
                    if method == "ar" and not path.exists():
                        first = json.loads((directory / f"{i}-0-0.json").read_text())[
                            "output_ids"
                        ]
                        save(
                            path,
                            [
                                render(tok, job["model"], r["turns"], out)
                                for r, out in zip(rows, first, strict=True)
                            ],
                        )
                    rows = json.loads(path.read_text())
                ids = [r["input_ids"] for r in rows]
                if len(ids) != batch or max(map(len, ids)) + job["limit"] + 16 > cap:
                    raise ValueError("No truncation or padding permitted")
                for rep in range(job["repeats"]):
                    dst = directory / f"{i}-{turn}-{rep}.json"
                    if dst.exists():
                        continue
                    r = run(ids, job["limit"], stops)
                    validate(r, ids, stops, job["limit"])
                    save(
                        dst,
                        dict(
                            **r,
                            method=method,
                            dataset=case["dataset"],
                            index=i,
                            turn=turn,
                            rep=rep,
                            uuid=job["uuid"],
                            host=HOST,
                            **(
                                {"draft_sha256": job["draft_sha256"]}
                                if "draft_sha256" in job
                                else {}
                            ),
                        ),
                    )
    save(directory / "done.json", dict(ok=True))


if __name__ == "__main__":
    measure(Path(sys.argv[1]), sys.argv[2])
