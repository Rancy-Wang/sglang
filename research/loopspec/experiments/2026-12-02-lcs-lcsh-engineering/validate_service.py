"""Isolated native-service greedy parity with separately recorded BF16 boundary evidence.

Dynamic arrival exercises scheduler lifetimes. It does not, by itself, prove
mixed-depth execution; that separate gate requires execution/profile evidence.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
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
        ["nvidia-smi", "-i", gpus, f"--query-gpu={fields}",
         "--format=csv,noheader,nounits"], text=True)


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


def fixtures(model):
    from sglang.srt.utils.hf_transformers import get_config, get_tokenizer

    config = get_config(str(model), trust_remote_code=True)
    tok = get_tokenizer(str(model), trust_remote_code=True, config=config)
    questions = [
        "Compute 17 times 23 and explain your calculation.",
        "Find the sum of the first 20 positive odd integers.",
        "Explain why there are infinitely many prime numbers.",
        "Solve x squared minus 5x plus 6 equals zero.",
        "Compare the fractions 7/11 and 9/14 using integer arithmetic.",
        "How many ways can three distinct books be ordered on a shelf?",
        "Find the area of a right triangle with legs 9 and 12.",
        "Explain the difference between a necessary and a sufficient condition.",
    ]
    prompts = []
    for question in questions:
        messages = [{"role": "user", "content": question}]
        rendered = (tok.apply_chat_template(messages, tokenize=False,
                    enable_thinking=True, add_generation_prompt=True)
                    if tok.chat_template else f"Question: {question}\nAnswer:")
        if "Ouro-2.6B-Thinking" in str(model) and "<think>" not in rendered:
            raise AssertionError("Thinking prompt missing <think>")
        prompts.append({"messages": messages, "rendered": rendered,
                        "input_ids": tok.encode(rendered, add_special_tokens=not bool(tok.chat_template))})
    eos = config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else []))
    if tok.eos_token_id is not None:
        stop_ids.add(tok.eos_token_id)
    stop_ids.update(getattr(tok, "additional_stop_token_ids", ()) or ())
    return {"model": str(model), "chat_template": tok.chat_template, "stop_token_ids": sorted(stop_ids),
            "enable_thinking": bool(tok.chat_template),
            "prompt_format": "checkpoint_chat_template" if tok.chat_template else "Question: {question}\nAnswer:",
            "prompts": prompts}


def generate(url, case, delay=0, decode_ready=None):
    if delay:
        time.sleep(delay)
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
            if decode_ready is not None and count > 1:
                decode_ready.set()
    if final is None or not events or not final["meta_info"].get("finish_reason"):
        raise AssertionError((case["rid"], "incomplete stream", final))
    if len(output) > case["sampling_params"]["max_new_tokens"]:
        raise AssertionError((case["rid"], "generation budget exceeded"))
    return {**case, "sent": sent, "output_ids": output,
            "events": events, "meta": final["meta_info"]}


def parity(reference, candidate):
    by_id = {row["rid"]: row for row in reference}
    other = {row["rid"]: row for row in candidate}
    if len(by_id) != len(reference) or len(other) != len(candidate):
        raise ValueError("Duplicate request identities in parity input")
    if by_id.keys() != other.keys():
        raise ValueError("Parity inputs do not contain the same requests")
    outcomes = []
    for rid, ar in by_id.items():
        row = other[rid]
        if ar["input_ids"] != row["input_ids"] or ar["sampling_params"] != row["sampling_params"]:
            raise ValueError(f"Unpaired input or sampling parameters: {rid}")
        left, right = ar["output_ids"], row["output_ids"]
        first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
        if first is None and len(left) != len(right):
            first = min(len(left), len(right))
        stop_equal = ar["meta"]["finish_reason"] == row["meta"]["finish_reason"]
        outcomes.append({"rid": rid, "passed": first is None and stop_equal,
                         "first_difference": first, "ar_length": len(left),
                         "candidate_length": len(right), "stop_equal": stop_equal})
    return {"passed": bool(outcomes) and all(row["passed"] for row in outcomes),
            "requests": outcomes, "criterion": "exact token IDs and finish reason"}


def bf16_boundary_evidence(reference, candidate, strict, log_path, stop_token_ids=()):
    """Adjudicate only first divergences on a still-identical generated prefix.

    Never replace the strict parity ledger or infer later-branch equivalence.
    Unknown/prefill divergences and changed stopping reasons remain failures.
    """
    import math
    records = {}
    for line in log_path.read_text(errors="replace").splitlines():
        if "LCS_TARGET " in line:
            record = json.loads(line.split("LCS_TARGET ", 1)[1])
            records.setdefault(record["rid"], []).append(record)
    ar = {r["rid"]: r for r in reference}
    lcs = {r["rid"]: r for r in candidate}
    outcomes = []
    for row in strict["requests"]:
        evidence = dict(row, boundary_accepted=row["passed"])
        index = row["first_difference"]
        if index is not None and index < min(row["ar_length"], row["candidate_length"]):
            for record in records.get(row["rid"], []):
                local = index - record["generated"] - 1
                if not 0 <= local < record["count"]:
                    continue
                ids, values = record["top_ids"][local], record["top_values"][local]
                old, new = ar[row["rid"]]["output_ids"][index], lcs[row["rid"]]["output_ids"][index]
                if old in ids and new in ids and values[ids.index(new)] == values[0] and values[0] != 0:
                    gap = values[0] - values[ids.index(old)]
                    ulp = 2. ** (math.floor(math.log2(abs(values[0]))) - 7)
                    evidence.update(ar_token=old, candidate_token=new, target_top_ids=ids,
                        target_top_values=values, logit_gap=gap, bf16_ulp=ulp,
                        boundary_accepted=0 <= gap <= ulp and row["stop_equal"])
                break
        # Keep the original same-stop gate. Separately prove legal termination
        # on the candidate's own branch after an authorized near-tie divergence.
        branch = lcs[row["rid"]]
        ids = branch["output_ids"]
        params, reason = branch["sampling_params"], branch["meta"]["finish_reason"]
        stops = set(stop_token_ids) | set(params.get("stop_token_ids") or ())
        ignore_eos = params.get("ignore_eos", False)
        no_early_stop = ignore_eos or not any(token in stops for token in ids[:-1])
        stop_proof = None
        if reason.get("type") == "length" and len(ids) == params["max_new_tokens"] and no_early_stop:
            stop_proof = {"kind": "request_token_budget", "length": len(ids)}
        elif (reason.get("type") == "stop" and not ignore_eos and ids and
              ids[-1] in stops and reason.get("matched") == ids[-1] and no_early_stop):
            for record in records.get(row["rid"], []):
                local = len(ids) - 2 - record["generated"]
                if 0 <= local < record["count"]:
                    top_ids, values = record["top_ids"][local], record["top_values"][local]
                    if ids[-1] in top_ids and values[top_ids.index(ids[-1])] == values[0]:
                        stop_proof = {"kind": "verified_target_eos", "token": ids[-1],
                                      "position": len(ids)-1, "target_top_ids": top_ids, "target_top_values": values}
                    break
        within_boundary = ("logit_gap" in evidence and 0 <= evidence["logit_gap"] <= evidence["bf16_ulp"])
        evidence["branch_stop_proof"] = stop_proof
        evidence["branch_aware_accepted"] = evidence["boundary_accepted"] or (within_boundary and stop_proof is not None)
        outcomes.append(evidence)
    total_tokens = sum(len(r["output_ids"]) for r in reference)
    differences = sum(not r["passed"] for r in strict["requests"])
    return {"passed": bool(outcomes) and all(r["boundary_accepted"] for r in outcomes),
        "branch_aware_passed": bool(outcomes) and all(r["branch_aware_accepted"] for r in outcomes),
        "branch_aware_criterion": "same first-divergence BF16 boundary gate; differing termination requires proof of request budget or full-target verified legal EOS on candidate branch; strict stop equality remains separately reported",
        "criterion": "strict match or first divergence on identical prefix within one BF16 logit ULP; unchanged stop reason",
        "strict_passed": strict["passed"], "requests": outcomes,
        "first_divergences": differences, "reference_output_tokens": total_tokens,
        "first_divergences_per_reference_token": differences / max(1, total_tokens),
        "limitation": "Later tokens after a first divergence have different conditioning prefixes; not independently adjudicated."}


def metrics(rows):
    firsts = [next(e["time"] for e in r["events"] if e["tokens"] > 0) for r in rows]
    start, end = max(firsts), max(r["events"][-1]["time"] for r in rows)
    consumed = [max((e["tokens"] for e in r["events"] if e["time"] <= start), default=0)
                for r in rows]
    counts = [len(r["output_ids"]) for r in rows]
    valid = end > start and all(0 < n < total for n, total in zip(consumed, counts))
    e2e = end - min(r["sent"] for r in rows)
    return {"output_tokens": sum(counts), "e2e_seconds": e2e,
            "e2e_tokens_s": sum(counts) / e2e,
            "decode_interval_valid": valid,
            "decode_tokens_s": (sum(counts) - sum(consumed)) / (end - start) if valid else None,
            "tokens_before_decode_interval": consumed,
            "definition": "client wall time; decode starts after every request's first token",
            "request_acceptance": [{k: v for k, v in row["meta"].items() if k.startswith("spec_")}
                                   for row in rows]}


def workload(url, fixture, directory, profile_cdb=False):
    results = []
    # A second wave tests slot reuse after the first dynamic cohort has exited.
    for mode, limits in (("single", [128]), ("static", [128] * 8),
                         ("dynamic", [128, 16, 96, 8, 64, 32, 128, 24]),
                         ("reuse", [32, 8, 64, 16])):
        limits = limits[:fixture.get("quality_concurrency", 8)]
        cases = [{"rid": f"{mode}-{i}", "mode": mode,
                  "input_ids": fixture["prompts"][i]["input_ids"],
                  "sampling_params": {"temperature": 0, "top_k": 1, "top_p": 1,
                                      "ignore_eos": False, "max_new_tokens": limit}}
                 for i, limit in enumerate(limits)]
        profiling = profile_cdb and mode == "dynamic"
        if profiling:
            (directory / "profile").mkdir()
            with http(url, "/start_profile", {"output_dir": str(directory / "profile"),
                      "activities": ["CPU", "GPU"], "profile_id": "cdb",
                      "with_stack": False, "record_shapes": False,
                      "detailed_annotations": True}) as response:
                response.read()
        try:
            with ThreadPoolExecutor(max_workers=len(cases)) as executor:
                if mode == "dynamic" and len(cases) > 1:
                    # Arrival timestamps alone do not prove a late request:
                    # model prefill/profiler latency can align the entire wave.
                    ready = threading.Event()
                    futures = [executor.submit(generate, url, cases[0], 0, ready)]
                    deadline = time.monotonic() + 1800
                    while not ready.wait(.01):
                        if futures[0].done():
                            futures[0].result()
                            raise RuntimeError("Initial request ended before its first decode token")
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Dynamic CDB decode barrier")
                    save(directory / "dynamic-arrival.json", {
                        "initial_rid": cases[0]["rid"], "trigger": "completion_tokens > 1",
                        "barrier_passed_at": time.perf_counter(), "later_rids": [c["rid"] for c in cases[1:]],
                        "later_spacing_seconds": .15})
                    futures += [executor.submit(generate, url, case, i * .15)
                                for i, case in enumerate(cases[1:])]
                else:
                    futures = [executor.submit(generate, url, case,
                                               i * .15 if mode == "reuse" else 0)
                               for i, case in enumerate(cases)]
                rows = [future.result() for future in futures]
        finally:
            if profiling:
                with http(url, "/stop_profile", {}) as response:
                    response.read()
        save(directory / f"{mode}.json", rows)
        save(directory / f"{mode}-metrics.json", {**metrics(rows),
             "diagnostic_profile_enabled": profiling})
        results.extend(rows)
    return results


def cdb_evidence(directory):
    rows, files = [], sorted(directory.glob("*recurrent*.jsonl"))
    for path in files:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["stage"] != "lcs.cdb_step":
                continue
            requests = record.get("input", {}).get("requests", [])
            phases = {r["phase"] for r in requests}
            if len(phases) > 1 and record.get("gpu_stream_ms", 0) > 0:
                rows.append({"file": path.name, "id": record["id"],
                             "requests": requests, "gpu_stream_ms": record["gpu_stream_ms"],
                             "shared_core_pass": record.get("input", {}).get("shared_core_pass", False)})
    return {"mixed_phase_dispatches": len(rows), "examples": rows[:8],
            "trace_files": [str(path) for path in files],
            "execution": "native scheduler dispatch with request-owned phase state",
            "shared_gemm_across_phases": bool(rows) and all(row["shared_core_pass"] for row in rows)}


def command(args, method):
    cmd = [args.python, "-m", "sglang.launch_server", "--model-path", str(args.model),
           "--trust-remote-code", "--host", "127.0.0.1", "--port", str(args.port),
           "--tp-size", str(len(args.gpus.split(","))), "--dtype", "bfloat16",
           "--context-length", str(getattr(args, "context_length", 8192)), "--max-running-requests", str(getattr(args, "batch_size", 8)),
           "--mem-fraction-static", str(getattr(args, "memory_fraction", .80)), "--disable-radix-cache", "--page-size", "1",
           "--chunked-prefill-size", "512", "--attention-backend", "triton",
           "--sampling-backend", "pytorch", "--disable-overlap-schedule",
           "--return-output-ids", "--incremental-streaming-output", "--stream-interval", "1",
           "--random-seed", "0", "--cuda-graph-backend-decode", "disabled" if getattr(args, "eager", False) else "full",
           "--cuda-graph-bs-decode", *map(str, getattr(args, "graph_sizes", [1, 2, 4, 8])),
           "--cuda-graph-backend-prefill", "disabled"]
    if getattr(args, "fp32_lm_head", False):
        cmd += ["--enable-fp32-lm-head"]
    overrides = {}
    if getattr(args, "recurrent_init_mode", None):
        overrides["recurrent_init_mode"] = args.recurrent_init_mode
    if getattr(args, "model_max_position_embeddings", None):
        overrides["max_position_embeddings"] = args.model_max_position_embeddings
    if overrides:
        cmd += ["--json-model-override-args", json.dumps(overrides)]
    if getattr(args, "max_total_tokens", None) is not None:
        cmd += ["--max-total-tokens", str(args.max_total_tokens)]
    if "Ouro" in str(args.model):
        cmd += ["--ouro-decode-profile", "optimized", "--triton-attention-num-kv-splits", "8"]
    if method == "lcs":
        cmd += ["--speculative-algorithm", "LCS"]
    elif method.startswith("lcsh-"):
        if not getattr(args, "draft_model", None) and not getattr(args, "draft_checkpoint", None):
            raise ValueError("LCSH requires --draft-model or --draft-checkpoint")
        cmd += ["--speculative-algorithm", "LCSH", "--lcs-draft-variant", method.split("-", 1)[1]]
        if getattr(args, "draft_model", None):
            cmd += ["--speculative-draft-model-path", str(args.draft_model)]
        if getattr(args, "draft_checkpoint", None):
            cmd += ["--lcs-draft-checkpoint", str(args.draft_checkpoint)]
    elif method != "ar":
        raise ValueError(f"No validated service adapter for {method}")
    return cmd


def run(args, method, fixture, workload_fn=workload):
    directory = args.output / method
    directory.mkdir(parents=True, exist_ok=False)
    snapshot = require_idle(args.gpus)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, OMP_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(args.repo / "python"),
               SGLANG_CACHE_DIR=str(args.output / "cache"))
    if args.invariant:
        raise ValueError("Invariant GEMM is prohibited by the corrected measurement protocol")
    for name in ("SPECVQ_GEMM_FULL_PRECISION", "SPECVQ_INVARIANT_MATH", "SGLANG_LCS_DEBUG_INVARIANT_LINEAR", "SGLANG_LCS_AR_EQUIVALENT_VERIFY"):
        env.pop(name, None)
    if method != "ar" and getattr(args, "bf16_gate", False):
        env["SGLANG_LCS_TRACE_LOGITS"] = "1"
    if getattr(args, "colocated", False):
        env["SGLANG_ENABLE_COLOCATED_BATCH_GEN"] = "1"
    env["SGLANG_RECURRENT_AR_CDB"] = "1" if method == "ar" and getattr(args, "cdb_ar", False) else "0"
    profiling = ((args.profile_cdb and method != "ar") or
                 (getattr(args, "profile_ar", False) and method == "ar"))
    if profiling:
        env.update(SGLANG_RECURRENT_TRACE="1", SGLANG_PROFILE_V2="0")
    cmd = command(args, method)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip()
    save(directory / "launch.json", {"command": cmd, "sha": sha, "gpu": snapshot,
         "host": socket.gethostname(), "env": {k: env.get(k) for k in
         ("PYTHONPATH", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "CUDA_HOME",
          "SGLANG_CACHE_DIR", "SPECVQ_GEMM_FULL_PRECISION", "SPECVQ_INVARIANT_MATH",
          "SGLANG_RECURRENT_TRACE", "SGLANG_PROFILE_V2", "SGLANG_RECURRENT_AR_CDB")},
         "weights": {"target": str(args.model), "draft":
             str(getattr(args, "draft_checkpoint", None) or getattr(args, "draft_model", None)) if method.startswith("lcsh-") else None,
             "draft_variant": method.split("-", 1)[1] if method.startswith("lcsh-") else None, "floodgate": None}})
    process = None
    url = f"http://127.0.0.1:{args.port}"
    try:
        with (directory / "server.log").open("w") as log:
            process = subprocess.Popen(cmd, cwd=args.repo, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        save(directory / "process.json", {"pid": process.pid})
        deadline = time.monotonic() + 1800
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"Server exited {process.returncode}; see {directory / 'server.log'}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Server readiness deadline exceeded")
            if "The server is fired up and ready to roll!" in (directory / "server.log").read_text(errors="replace"):
                try:
                    with http(url, "/get_server_info", timeout=5) as response:
                        save(directory / "server-info.json", json.load(response))
                    break
                except (OSError, ValueError):
                    pass
            time.sleep(1)
        rows = workload_fn(url, fixture, directory, profile_cdb=profiling)
        save(directory / "outputs.json", rows)
        evidence = cdb_evidence(directory / "profile")
        save(directory / "cdb-evidence.json", evidence)
        save(directory / "execution.json", {"completed": True, "sha": sha,
             "mixed_depth_execution_verified": evidence["mixed_phase_dispatches"] > 0})
        return rows
    except Exception as error:
        save(directory / "execution.json", {"completed": False, "error": repr(error), "sha": sha})
        raise
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
        try:
            snapshot = wait_idle(args.gpus)
        except RuntimeError as exc:
            save(directory / "gpu-after.json", {"snapshot": gpu_snapshot(args.gpus), "error": repr(exc)})
            raise
        save(directory / "gpu-after.json", {"snapshot": snapshot, "idle_verified": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--port", type=int, default=31561)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--invariant", action="store_true")
    parser.add_argument("--method", choices=("lcs", "lcsh-dflash", "lcsh-dspark"), default="lcs")
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--draft-checkpoint", type=Path)
    parser.add_argument("--profile-cdb", action="store_true")
    parser.add_argument("--fp32-lm-head", action="store_true", help="Optional FP32 output diagnostic; native BF16 output is default")
    parser.add_argument("--recurrent-init-mode", choices=("stream", "position"), help="Explicit paired-test latent policy; omitted preserves model default")
    parser.add_argument("--bf16-gate", action="store_true", help="Quality only: record first-divergence BF16 boundary evidence")
    parser.add_argument("--cdb-ar", action="store_true", help="Explicit diagnostic CDB AR comparator")
    parser.add_argument("--full-graph-ar", action="store_true", help="Use ordinary full-depth graph for AR comparator")
    parser.add_argument("--profile-ar", action="store_true", help="Diagnostic only: profile AR dynamic workload")
    parser.add_argument("--eager", action="store_true", help="Diagnostic only: disable decode graph capture")
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--model-max-position-embeddings", type=int, help="Explicit runtime RoPE table extension; checkpoint files are unchanged")
    parser.add_argument("--reference-fixture", type=Path)
    parser.add_argument("--prompt-length", type=int, choices=(2048, 4096))
    parser.add_argument("--quality-concurrency", type=int, choices=(1, 2, 4, 8), default=8)
    args = parser.parse_args()
    if args.profile_cdb and args.quality_concurrency < 2:
        parser.error("--profile-cdb requires at least two requests for mixed-depth evidence")
    if any(int(gpu) not in (0, 1, 2, 3, 6) for gpu in args.gpus.split(",")):
        parser.error("This task only allocates physical GPUs 0,1,2,3,6")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = fixtures(args.model)
    fixture["quality_concurrency"] = args.quality_concurrency
    if args.reference_fixture:
        raw = args.reference_fixture.read_bytes()
        reference_fixture = json.loads(raw)
        if reference_fixture["model_path"] != str(args.model) or args.prompt_length is None:
            parser.error("Reference fixture must match model and specify --prompt-length")
        inputs = reference_fixture["input_ids"][str(args.prompt_length)]
        fixture["prompts"] = [{"input_ids": inputs[i % len(inputs)]} for i in range(8)]
        fixture["prompt_format"] = "exact_reference_token_ids_no_second_chat_template"
        fixture["reference_fixture"] = str(args.reference_fixture)
        fixture["reference_sha256"] = hashlib.sha256(raw).hexdigest()
    save(args.output / "fixture.json", fixture)
    save(args.output / "fixture-sha.json", {"sha256": hashlib.sha256(
        (args.output / "fixture.json").read_bytes()).hexdigest()})
    reference = run(args, "ar", fixture)
    candidate = run(args, args.method, fixture)
    result = parity(reference, candidate)
    result["mixed_depth_execution_verified"] = cdb_evidence(
        args.output / args.method / "profile")["mixed_phase_dispatches"] > 0
    save(args.output / "parity.json", result)
    print(json.dumps(result, indent=2))
    accepted = result["passed"]
    if args.bf16_gate:
        boundary = bf16_boundary_evidence(reference, candidate, result, args.output / args.method / "server.log", fixture["stop_token_ids"])
        save(args.output / "bf16-boundary.json", boundary)
        accepted = boundary["branch_aware_passed"]
    if args.profile_cdb:
        accepted = accepted and result["mixed_depth_execution_verified"]
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
