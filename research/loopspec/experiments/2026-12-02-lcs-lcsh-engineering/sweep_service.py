"""Isolated per-cell native service measurement, retaining real failure evidence."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from validate_service import parity, run, save

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("batch_measure", HERE.parent / "2026-12-01-lcsv2-bf16/run_service.py")
batch_measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch_measure)


class AdmissionLimit(RuntimeError):
    pass


def classify_failure(log):
    if re.search(r"CUDA out of memory|CUDA error: out of memory|torch\.OutOfMemoryError", log, re.I):
        return "cuda_oom"
    if re.search(r"KV allocation exhausted|KV cache pool is full|Available full tokens:|Out of memory\. Try to lower your batch size", log, re.I):
        return "kv_pool_exhaustion"
    return "error"


def has_retractions(rows):
    if not rows or any("num_retractions" not in row["meta"] for row in rows):
        raise ValueError("Missing request retraction ledger")
    return any(row["meta"]["num_retractions"] > 0 for row in rows)


def acceptance(rows, method):
    if method == "ar":
        return {"gamma": 1.0, "accept_rate_pct": None}
    cycles = sum(row["meta"]["spec_verify_ct"] for row in rows)
    accepted = sum(row["meta"]["spec_num_correct_drafts"] for row in rows)
    capacity = sum(row["meta"]["spec_num_proposed_drafts"] for row in rows)
    decoded = sum(len(row["output_ids"]) - 1 for row in rows)
    if decoded != cycles + accepted:
        raise AssertionError(("Acceptance ledger mismatch", decoded, cycles, accepted))
    return {"gamma": decoded / cycles, "accept_rate_pct": 100 * accepted / capacity if capacity else None,
            "verify_cycles": cycles, "accepted_draft_tokens": accepted,
            "nominal_proposal_slots": capacity, "decoded_tokens_excluding_prefill": decoded,
            "definition": "gamma=(output tokens minus one prefill token per request)/verify cycles; rate=accepted drafts/nominal draft slots, as exposed by SGLang; actual non-padding proposal rate is not exposed"}


def measure_cell(args, fixture, method, length, batch):
    cell = args.output / method / f"L{length}-B{batch}"
    inputs = fixture["input_ids"][str(length)]
    # Repeated prompts are explicit for capacities beyond the fixed fixture.
    chosen = [inputs[i % len(inputs)] for i in range(batch)]
    if any(len(ids) != length for ids in chosen):
        raise AssertionError("Fixture length mismatch")
    graph_sizes = sorted({1, batch, *(2**n for n in range(batch.bit_length()) if 2**n <= batch)})
    launch = SimpleNamespace(**{**vars(args), "output": cell, "batch_size": batch + 1,
        "graph_sizes": graph_sizes, "max_total_tokens": None,
        "profile_cdb": False, "colocated": True})
    summaries = []

    def workload(url, unused_fixture, directory, profile_cdb=False):
        server = json.loads((directory / "server-info.json").read_text())
        capacity = server.get("max_total_num_tokens")
        required = batch * (length + args.gen_len + 4)
        if capacity is not None and capacity < required:
            save(directory / "admission-limit.json", {"full_depth_token_capacity": capacity,
                 "required_for_full_batch": required, "batch": batch, "length": length})
            raise AdmissionLimit(f"Configured full-depth KV capacity {capacity} < {required}; no full-B throughput claimed")
        state = SimpleNamespace(url=url, gpus=args.gpus, phase="matrix", system=method)
        batch_measure.measure(state, chosen, "warmup", 32, directory)
        output = []
        for repeat in range(args.repeats):
            label = f"repeat-{repeat}"
            summary = batch_measure.measure(state, chosen, label, args.gen_len, directory)
            rows = json.loads((directory / f"{label}.json").read_text())
            for i, row in enumerate(rows):
                row.update(rid=f"L{length}-B{batch}-r{repeat}-{i}", input_ids=chosen[i],
                           sampling_params=dict(temperature=0, top_k=1, top_p=1., ignore_eos=True, max_new_tokens=args.gen_len))
            summary.update(acceptance(rows, method))
            full_start = max(next(e["time"] for e in row["events"] if e["tokens"] > 0) for row in rows)
            full_end = min(row["events"][-1]["time"] for row in rows)
            at = lambda t: sum(max((e["tokens"] for e in row["events"] if e["time"] <= t), default=0) for row in rows)
            full_tokens = at(full_end) - at(full_start)
            summary.update(full_batch_decode_tokens_s=full_tokens / (full_end - full_start) if full_end > full_start else None,
                full_batch_decode_tokens=full_tokens, full_batch_decode_seconds=max(0., full_end - full_start),
                full_batch_definition="client live-B window: all first tokens received until first request finishes; whole-cohort decode and E2E are reported separately")
            summaries.append(summary)
            output.extend(rows)
        save(directory / "measurements.json", summaries)
        return output

    status, error, measured_rows = "ok", None, []
    try:
        measured_rows = run(launch, method, fixture, workload_fn=workload)
    except Exception as failure:
        error = repr(failure)
        log = cell / method / "server.log"
        status = ("configured_kv_capacity_limit" if isinstance(failure, AdmissionLimit) else
                  classify_failure(log.read_text(errors="replace") if log.exists() else ""))
    log_path = cell / method / "server.log"
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    if status == "ok":
        if has_retractions(measured_rows):
            status = "retraction_concurrency_invalid"
        elif not all(summary["decode_valid"] for summary in summaries):
            status = "invalid_decode_interval"
    result = {"method": method, "length": length, "batch": batch, "status": status,
              "measurements": summaries, "error": error, "directory": str(cell / method),
              "failure_phase": None if status == "ok" else
                  "workload" if (cell / method / "server-info.json").exists() else "initialization",
              "unique_prompts": len({tuple(ids) for ids in chosen}),
              "target_only": method in ("ar", "lcs")}
    reference = args.output / "ar" / f"L{length}-B{batch}" / "ar/outputs.json"
    candidate = cell / method / "outputs.json"
    if method != "ar" and reference.exists() and candidate.exists():
        result["parity"] = parity(json.loads(reference.read_text()), json.loads(candidate.read_text()))
        if not result["parity"]["passed"]:
            result["status"] = "parity_failure"
    save(cell / "result.json", result)
    return result


def matrix_fixture(args):
    if args.fixture.exists():
        return args.fixture.read_bytes()
    if args.dataset is None:
        raise ValueError("A new model fixture requires --dataset; existing fixtures remain immutable")
    from sglang.srt.utils.hf_transformers import get_config, get_tokenizer
    config = get_config(str(args.model), trust_remote_code=True)
    tok = get_tokenizer(str(args.model), trust_remote_code=True, config=config)
    raw = args.dataset.read_bytes()
    source = [json.loads(line) for line in raw.splitlines() if line.strip()]
    marker = "TASK_CONTEXT_MARKER"
    template = (tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                enable_thinking=True, add_generation_prompt=True) if tok.chat_template else
                "Question: " + marker + "\nAnswer:")
    prefix, suffix = template.split(marker)
    p = tok.encode(prefix, add_special_tokens=not bool(tok.chat_template))
    tail = tok.encode(suffix, add_special_tokens=False)
    inputs = {}
    for length in (2048, 4096):
        rows = []
        for index in range(32):
            texts = [str(source[(index+j) % len(source)].get("problem", source[(index+j) % len(source)].get("question", "")))
                     for j in range(len(source))]
            if not all(texts):
                raise ValueError("Fixture dataset contains an empty question")
            body = tok.encode(f"Document {index+1}. Read the following mathematics problems and explain a useful general solution approach.\n\n" + "\n\n".join(texts * 3), add_special_tokens=False)
            ids = p + body[:length-len(p)-len(tail)] + tail
            if len(ids) != length:
                raise ValueError("Insufficient source tokens for requested fixture length")
            rows.append(ids)
        inputs[str(length)] = rows
    save(args.fixture, {"model_path": str(args.model), "chat_template": tok.chat_template,
         "rendered_template": template, "prefix_ids": p, "suffix_ids": tail,
         "dataset": str(args.dataset), "dataset_sha256": hashlib.sha256(raw).hexdigest(),
         "input_ids": inputs, "enable_thinking": bool(tok.chat_template)})
    return args.fixture.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Source dataset only when creating a new model fixture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--port", type=int, default=31574)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--methods", nargs="+", choices=["ar", "lcs", "lcsh-dflash", "lcsh-dspark"], default=["ar", "lcs"])
    parser.add_argument("--lengths", nargs="+", type=int, default=[2048, 4096])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16, 24, 32, 48, 64, 96])
    parser.add_argument("--extend-to-oom", action="store_true")
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--memory-fraction", type=float, default=.85)
    parser.add_argument("--invariant", action="store_true")
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--draft-checkpoint", type=Path)
    parser.add_argument("--full-graph-ar", action="store_true")
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--model-max-position-embeddings", type=int, help="Explicit runtime RoPE table extension, paired across methods")
    args = parser.parse_args()
    if any(int(gpu) not in (0, 1, 2, 3, 6) for gpu in args.gpus.split(",")):
        parser.error("Only physical GPUs0,1,2,3,6 are authorized for this task")
    if not args.batches or min(args.batches) < 1 or args.repeats < 1:
        parser.error("Positive batches and repetitions required")
    if args.invariant:
        parser.error("Invariant GEMM is prohibited in performance measurements")
    raw = matrix_fixture(args)
    fixture = json.loads(raw)
    if fixture["model_path"] != str(args.model):
        parser.error("Fixture model mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "fixture.json", fixture)
    save(args.output / "fixture-sha.json", {"sha256": hashlib.sha256(raw).hexdigest()})
    results = []
    for method in args.methods:
        for length in args.lengths:
            batches = sorted(set(args.batches))
            while batches:
                batch = batches.pop(0)
                result = measure_cell(args, fixture, method, length, batch)
                results.append(result)
                save(args.output / "results.json", results)
                print(json.dumps({key: result[key] for key in ("method", "length", "batch", "status")}), flush=True)
                if result["status"] in ("error", "parity_failure"):
                    return 1
                if result["status"] in ("cuda_oom", "configured_kv_capacity_limit", "kv_pool_exhaustion"):
                    # Report the actual boundary; never manufacture an empty-graph OOM by doubling admission failures.
                    break
                if not batches and args.extend_to_oom and length == 2048:
                    batches.append(batch * 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
