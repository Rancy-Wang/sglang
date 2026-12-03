"""Isolated paired benchmark for SGLang AR, LoopSpec, LCS, and LCSH at L=2048.

Launches one clean server per (model, method, batch_size) cell after checking
the target GPU is at 0 MiB, captures both whole-cohort and live-B decode
metrics plus exact acceptance and greedy parity against paired SGLang AR.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def http(url, route, payload=None, timeout=1800):
    body = None if payload is None else json.dumps(payload).encode()
    return urlopen(Request(url + route, data=body,
                           headers={"Content-Type": "application/json"}), timeout=timeout)


def gpu_snapshot(gpus):
    fields = "index,uuid,name,memory.used,utilization.gpu"
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpus, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
    )


def require_idle(gpus):
    snapshot = gpu_snapshot(gpus)
    rows = [line.split(",") for line in snapshot.strip().splitlines()]
    if len(rows) != len(gpus.split(",")) or any(int(row[3]) != 0 for row in rows):
        raise RuntimeError(f"Selected GPUs must be 0 MiB before launch:\n{snapshot}")
    return snapshot


def wait_idle(gpus, timeout=90):
    deadline = time.monotonic() + timeout
    while True:
        try:
            return require_idle(gpus)
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)


def classify_failure(log):
    if re.search(r"CUDA out of memory|CUDA error: out of memory|torch\.OutOfMemoryError", log, re.I):
        return "cuda_oom"
    if re.search(r"KV allocation exhausted|KV cache pool is full|Available full tokens:|Out of memory\. Try to lower your batch size", log, re.I):
        return "kv_pool_exhaustion"
    return "error"


def generate_stream(url, case):
    sent = time.perf_counter()
    payload = {"rid": case["rid"], "input_ids": case["input_ids"], "stream": True,
               "sampling_params": case["sampling_params"]}
    output, events, final = [], [], None
    with http(url, "/generate", payload) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            final = json.loads(raw)
            if "error" in final:
                raise RuntimeError(final)
            count = final["meta_info"]["completion_tokens"]
            current = final.get("output_ids", [])
            output = current if len(current) == count else output + current
            if len(output) != count:
                raise AssertionError((case["rid"], len(output), count))
            events.append({"time": time.perf_counter(), "tokens": count})
    if final is None or not events or not final["meta_info"].get("finish_reason"):
        raise AssertionError((case["rid"], "incomplete stream", final))
    if len(output) != case["sampling_params"]["max_new_tokens"]:
        raise AssertionError((case["rid"], "unexpected output length", len(output), case["sampling_params"]["max_new_tokens"]))
    return {**case, "sent": sent, "output_ids": output, "events": events, "meta": final["meta_info"]}


def run_batch(url, chosen, prefix, gen_len):
    cases = [
        {
            "rid": f"{prefix}-{i}",
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0, "top_k": 1, "top_p": 1.0,
                "ignore_eos": True, "max_new_tokens": gen_len,
            },
        }
        for i, ids in enumerate(chosen)
    ]
    with ThreadPoolExecutor(max_workers=len(cases)) as ex:
        futs = [ex.submit(generate_stream, url, c) for c in cases]
        rows = [f.result() for f in futs]
    firsts = [next(e["time"] for e in r["events"] if e["tokens"] > 0) for r in rows]
    whole_start, whole_end = max(firsts), max(r["events"][-1]["time"] for r in rows)
    consumed = [max((e["tokens"] for e in r["events"] if e["time"] <= whole_start), default=0) for r in rows]
    counts = [len(r["output_ids"]) for r in rows]
    valid = whole_end > whole_start and all(0 < n < c for n, c in zip(consumed, counts))
    whole_tokens = sum(counts) - sum(consumed)
    whole_s = whole_end - whole_start
    e2e_s = whole_end - min(r["sent"] for r in rows)

    full_start = whole_start
    full_end = min(r["events"][-1]["time"] for r in rows)
    at = lambda t: sum(max((e["tokens"] for e in r["events"] if e["time"] <= t), default=0) for r in rows)
    live_tokens = at(full_end) - at(full_start)
    live_s = max(0.0, full_end - full_start)

    return {
        "decode_valid": valid,
        "whole_decode_tok_s": whole_tokens / whole_s if valid else None,
        "whole_decode_tokens": whole_tokens,
        "whole_decode_seconds": whole_s,
        "live_B_tok_s": live_tokens / live_s if live_s > 0 else None,
        "live_B_tokens": live_tokens,
        "live_B_seconds": live_s,
        "e2e_tok_s": sum(counts) / e2e_s,
        "e2e_seconds": e2e_s,
        "retractions": sum(r["meta"].get("num_retractions", 0) for r in rows),
    }, rows


def extract_acceptance(rows, method, server_metrics=None):
    decoded = sum(len(r["output_ids"]) - 1 for r in rows)
    if method == "ar":
        return {"gamma": 1.0, "accept_rate_pct": None, "verify_cycles": decoded}
    if method == "loopspec":
        # Prefer loopspec prometheus counters if scraped, else fallback to meta
        if server_metrics:
            tested = server_metrics.get("tested_first", 0)
            accepted_first = server_metrics.get("accepted_first", 0)
            cycles = server_metrics.get("cycles", 0)
            if cycles > 0:
                return {
                    "gamma": decoded / cycles,
                    "accept_rate_pct": 100.0 * accepted_first / tested if tested else None,
                    "verify_cycles": cycles,
                    "loopspec_metrics": server_metrics,
                }
        return {"gamma": None, "accept_rate_pct": None, "verify_cycles": None, "note": "loopspec metrics unavailable via meta"}
    cycles = sum(r["meta"]["spec_verify_ct"] for r in rows)
    accepted = sum(r["meta"]["spec_num_correct_drafts"] for r in rows)
    nominal_slots = sum(r["meta"]["spec_num_proposed_drafts"] for r in rows)
    return {
        "gamma": decoded / cycles if cycles else None,
        "accept_rate_pct": 100.0 * accepted / nominal_slots if nominal_slots else None,
        "verify_cycles": cycles,
        "accepted_draft_tokens": accepted,
        "nominal_proposal_slots": nominal_slots,
        "decoded_tokens_excluding_prefill": decoded,
    }


def scrape_loopspec_metrics(url):
    try:
        with http(url, "/metrics", timeout=10) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
        out = {}
        for m in re.finditer(r'^sglang:loopspec_events\{[^}]*kind="([^"]+)"[^}]*\}\s+([0-9.eE+-]+)', txt, re.M):
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
        return out
    except Exception:
        return None


def parse_server_cycles(log_path, method, rids):
    if method != "loopspec" or not log_path.exists():
        return {}
    txt = log_path.read_text(errors="replace")
    cycles, tested, accepted = 0, 0, 0
    for rid in rids:
        pat = re.compile(rf"LoopSpec rid={re.escape(rid)} cycles=(\d+) reused=(\d+) restarts=(\d+) accepted=\[(\d+), (\d+)\] rejected=(\d+) proposed=\[(\d+), (\d+)\] tested=\[(\d+), (\d+)\]")
        for m in pat.finditer(txt):
            cycles += int(m.group(1))
            accepted += int(m.group(4)) + int(m.group(5))
            tested += int(m.group(9))
    if cycles == 0:
        return {}
    return {"cycles": cycles, "accepted_first": accepted, "tested_first": tested}


def build_command(args, method, batch):
    graph_sizes = sorted({1, batch, *(2**n for n in range(batch.bit_length()) if 2**n <= batch)})
    cmd = [
        args.python, "-m", "sglang.launch_server",
        "--model-path", str(args.model), "--trust-remote-code",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--tp-size", "1", "--dtype", "bfloat16",
        "--context-length", str(args.context_length),
        "--max-running-requests", str(batch + 1),
        "--mem-fraction-static", str(args.memory_fraction),
        "--disable-radix-cache", "--page-size", "1",
        "--chunked-prefill-size", str(args.chunked_prefill_size),
        "--attention-backend", "triton",
        "--sampling-backend", "pytorch",
        "--disable-overlap-schedule",
        "--return-output-ids", "--incremental-streaming-output", "--stream-interval", "1",
        "--random-seed", "0",
        "--cuda-graph-backend-decode", "full",
        "--cuda-graph-bs-decode", *map(str, graph_sizes),
        "--cuda-graph-backend-prefill", "disabled",
    ]
    if args.model_kind == "ouro":
        cmd += ["--ouro-decode-profile", "optimized", "--triton-attention-num-kv-splits", "8"]
    else:
        overrides = {"recurrent_init_mode": args.init_mode}
        if method == "loopspec":
            overrides["post_kv_repeats"] = 32
        cmd += ["--json-model-override-args", json.dumps(overrides)]

    if method == "loopspec":
        depths = args.loopspec_depths if args.loopspec_depths else (["1"] if args.model_kind == "ouro" else ["4"])
        cmd += ["--speculative-algorithm", "LOOPSPEC", "--speculative-draft-depth", *map(str, depths)]
    elif method == "lcs":
        cmd += ["--speculative-algorithm", "LCS"]
    elif method.startswith("lcsh-"):
        cmd += ["--speculative-algorithm", "LCSH", "--lcs-draft-variant", method.split("-", 1)[1]]
        if args.draft_model:
            cmd += ["--speculative-draft-model-path", str(args.draft_model)]
        if args.draft_checkpoint:
            cmd += ["--lcs-draft-checkpoint", str(args.draft_checkpoint)]
    return cmd


def parity_check(ar_rows, cand_rows):
    by_id = {r["rid"]: r for r in ar_rows}
    other = {r["rid"]: r for r in cand_rows}
    if by_id.keys() != other.keys():
        return {"passed": False, "reason": "rid mismatch"}
    mismatches = []
    for rid, ar in by_id.items():
        c = other[rid]
        if ar["output_ids"] != c["output_ids"]:
            first = next((i for i, (a, b) in enumerate(zip(ar["output_ids"], c["output_ids"])) if a != b), None)
            mismatches.append({"rid": rid, "first_diff": first})
    return {"passed": len(mismatches) == 0, "num_requests": len(by_id), "mismatches": mismatches}


def run_cell(args, chosen_prompts, method, batch):
    cell_dir = args.output / args.model_kind / method / f"L{args.length}-B{batch}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    require_idle(args.gpu)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", args.port))
    cmd = build_command(args, method, batch)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=args.gpu,
        OMP_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(args.repo / "python"),
        SGLANG_CACHE_DIR=str(args.cache_dir / f"gpu{args.gpu}"),
        SGLANG_RECURRENT_AR_CDB="0",
    )
    for k in ("SPECVQ_GEMM_FULL_PRECISION", "SPECVQ_INVARIANT_MATH", "SGLANG_LCS_DEBUG_INVARIANT_LINEAR", "SGLANG_LCS_AR_EQUIVALENT_VERIFY"):
        env.pop(k, None)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip()
    save(cell_dir / "launch.json", {"command": cmd, "sha": sha, "gpu": args.gpu, "init_mode": args.init_mode})

    proc = None
    url = f"http://127.0.0.1:{args.port}"
    log_path = cell_dir / "server.log"
    status, error, summaries, outputs = "ok", None, [], []
    try:
        with log_path.open("w") as logf:
            proc = subprocess.Popen(cmd, cwd=args.repo, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 900
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited {proc.returncode}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Server readiness deadline")
            if "The server is fired up and ready to roll!" in log_path.read_text(errors="replace"):
                try:
                    with http(url, "/get_server_info", timeout=5) as resp:
                        server_info = json.load(resp)
                        save(cell_dir / "server-info.json", server_info)
                    break
                except (OSError, ValueError):
                    pass
            time.sleep(1)

        cap = server_info.get("max_total_num_tokens")
        req_toks = batch * (args.length + args.gen_len + 4)
        if cap is not None and cap < req_toks:
            status = "configured_kv_capacity_limit"
            raise RuntimeError(f"KV pool capacity {cap} < required {req_toks}")

        # Warmup
        run_batch(url, chosen_prompts, "warmup", 32)
        all_rows_r0 = None
        for r in range(args.repeats):
            summ, rows = run_batch(url, chosen_prompts, f"rep{r}", args.gen_len)
            acc = extract_acceptance(rows, method)
            summ.update(acc)
            summaries.append(summ)
            if r == 0:
                all_rows_r0 = rows
                outputs = rows
        save(cell_dir / "outputs_rep0.json", [{"rid": x["rid"], "output_ids": x["output_ids"]} for x in outputs])
    except Exception as exc:
        error = repr(exc)
        if status == "ok":
            status = classify_failure(log_path.read_text(errors="replace") if log_path.exists() else "")
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=30)
        try:
            snapshot = wait_idle(args.gpu)
        except RuntimeError as exc:
            save(cell_dir / "gpu-after.json", {"snapshot": gpu_snapshot(args.gpu), "error": repr(exc)})
            raise
        save(cell_dir / "gpu-after.json", {"snapshot": snapshot, "idle_verified": True})

    if status == "ok" and method == "loopspec":
        # Extract cycles from server log LoopSpec lines across rep0..repN-1
        rep_summaries = []
        for r, s in enumerate(summaries):
            rids = [f"rep{r}-{i}" for i in range(batch)]
            ls = parse_server_cycles(log_path, method, rids)
            if ls:
                decoded = batch * (args.gen_len - 1)
                # LoopSpec uses RequestContext pipeline.cycles; on R32 1 cycle = K_first loops (or 1 stage)
                # Note exact LoopSpec cycles -> core passes; decoded / verify_count gives tok/verify-cycle; here compute decoded/cycles
                s["loopspec_pipeline_cycles"] = ls["cycles"]
                s["loopspec_accepted_first"] = ls["accepted_first"]
                s["loopspec_tested_first"] = ls["tested_first"]
                s["accept_rate_pct"] = 100.0 * ls["accepted_first"] / ls["tested_first"] if ls["tested_first"] else None
                # Also compute tokens per full-target equivalent or per LoopSpec pipeline cycle
                s["tok_per_pipeline_step"] = decoded / ls["cycles"] if ls["cycles"] else None
                # Each verified token in LoopSpec goes through one final verification pass; define gamma as accepted+1 per verified token, i.e., 1/(1 - acc_rate) or decoded / num_restarts? Keep both raw & clear!
                s["gamma"] = decoded / ls["cycles"] if ls["cycles"] else None
            rep_summaries.append(s)
        summaries = rep_summaries

    res = {
        "model": args.model_kind, "method": method, "L": args.length, "B": batch,
        "status": status, "error": error, "repeats": summaries,
    }
    if status == "ok" and summaries:
        res["whole_decode_tok_s"] = round(statistics.median(s["whole_decode_tok_s"] for s in summaries if s["whole_decode_tok_s"] is not None), 2)
        res["live_B_tok_s"] = round(statistics.median(s["live_B_tok_s"] for s in summaries if s["live_B_tok_s"] is not None), 2)
        res["e2e_tok_s"] = round(statistics.median(s["e2e_tok_s"] for s in summaries), 2)
        gammas = [s["gamma"] for s in summaries if s.get("gamma") is not None]
        rates = [s["accept_rate_pct"] for s in summaries if s.get("accept_rate_pct") is not None]
        res["gamma"] = round(statistics.median(gammas), 3) if gammas else None
        res["accept_rate_pct"] = round(statistics.median(rates), 2) if rates else None
        if method != "ar":
            ar_out = args.output / args.model_kind / "ar" / f"L{args.length}-B{batch}" / "outputs_rep0.json"
            if ar_out.exists():
                ar_rows = [{"rid": x["rid"].replace("rep0", "rep0"), "output_ids": x["output_ids"]} for x in json.loads(ar_out.read_text())]
                cand_rows = json.loads((cell_dir / "outputs_rep0.json").read_text())
                res["parity"] = parity_check(ar_rows, cand_rows)

    save(cell_dir / "result.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "repeats"}, ensure_ascii=False), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--model-kind", choices=("ouro", "raven", "huginn"), required=True)
    ap.add_argument("--fixture", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--methods", nargs="+", default=["ar", "loopspec", "lcs", "lcsh-dspark"])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--memory-fraction", type=float, default=0.90)
    ap.add_argument("--context-length", type=int, default=4096)
    ap.add_argument("--chunked-prefill-size", type=int, default=8192)
    ap.add_argument("--init-mode", choices=("stream", "position"), default="position")
    ap.add_argument("--loopspec-depths", nargs="+", type=int)
    ap.add_argument("--draft-model", type=Path)
    ap.add_argument("--draft-checkpoint", type=Path)
    args = ap.parse_args()

    fix = json.loads(args.fixture.read_text())
    inputs = fix["input_ids"][str(args.length)]
    all_res = []
    for method in args.methods:
        for b in args.batches:
            chosen = [inputs[i % len(inputs)] for i in range(b)]
            res = run_cell(args, chosen, method, b)
            all_res.append(res)
    save(args.output / f"summary_{args.model_kind}.json", all_res)


if __name__ == "__main__":
    main()
