# SPDX-License-Identifier: Apache-2.0
"""F07: perturbed F02 CTA phase clocks, separate from paired reader latency.

Uses the existing snapshot/INT4 oracle and graph timer. Clock samples are
diagnostic CTA residence intervals, not additive device latency or NCU counters.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FLAGS = [
    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
    "-DVQPLUS_THREADS=256", "-DVQPLUS_UNROLL=1", "-DVQPLUS_GLOBAL=1",
    "-DVQPLUS_ASYNC=0", "-DVQPAGE_LAYOUT=2", "-DVQPAGE_COOP=0",
    "-DVQPAGE_SCALAR=0", "-gencode=arch=compute_80,code=sm_80",
]


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"F07 source anchor changed ({source.count(before)}): {before!r}")
    return source.replace(before, after)


def instrumented_source():
    """Four historical clock positions; unchanged F02 arithmetic/barriers."""
    from consume_source import source_for

    source = source_for(256)
    source = replace_once(source, "float* OUT, float* LSE,",
                          "float* OUT, float* LSE, unsigned long long* CLOCKS,")
    source = replace_once(source, "torch::Tensor lse, int64_t offset",
                          "torch::Tensor lse, torch::Tensor clocks, int64_t offset")
    source = replace_once(source, "lse.data_ptr<float>(), q.size(1)",
        "lse.data_ptr<float>(), reinterpret_cast<unsigned long long*>(clocks.data_ptr<int64_t>()), q.size(1)")
    source = replace_once(source, "    // Two tokens per warp,",
                          "    if (!tid) CLOCKS[dst * 4] = clock64();\n    // Two tokens per warp,")
    source = replace_once(source, "    __syncthreads();\n#if VQPLUS_ASYNC\n    // No QK",
        "    __syncthreads();\n    if (!tid) CLOCKS[dst * 4 + 1] = clock64();\n#if VQPLUS_ASYNC\n    // No QK")
    source = replace_once(source, "    // Four tokens per warp,",
                          "    if (!tid) CLOCKS[dst * 4 + 2] = clock64();\n    // Four tokens per warp,")
    source = replace_once(source, "        OUT[dst * 128 + tid] = total / stats[1];\n    }",
        "        OUT[dst * 128 + tid] = total / stats[1];\n    }\n    if (!tid) CLOCKS[dst * 4 + 3] = clock64();")
    return source.replace("consume_stage1", "phase_stage1")


def prepare_instrumented(device):
    from torch.utils.cpp_extension import load_inline

    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compile F07 phase module before capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F07 targets the current SM80 implementation")
        extension = load_inline(
            name="vq3_f07_phase_consume_t256_logical512_clock4",
            cpp_sources="#include <torch/extension.h>\nvoid residual_init();\n"
            "int64_t residual_capacity();\nvoid residual_cuda("
            + ",".join(["torch::Tensor"] * 17) + ",int64_t,double,int64_t);",
            cuda_sources=instrumented_source(),
            functions=["residual_init", "residual_capacity", "residual_cuda"],
            extra_cuda_cflags=FLAGS,
        )
        extension.residual_init()
        return extension, extension.residual_capacity()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        raise AssertionError("Bit-pattern comparison requires matching tensors")
    bits = torch.int16 if left.dtype == torch.bfloat16 else torch.int32
    mismatches = int((left.contiguous().view(bits) != right.contiguous().view(bits)).sum())
    return {"mismatched_elements": mismatches, "elements": left.numel()}


def run(args, result, persist):
    sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
    from run_isolated import bootstrap, OLD

    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    from consume_source import prepare as prepare_consume, source_for
    from sglang.kernels.ops.loopvq.residual_attention import ResidualAttention
    from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _SOURCE

    if not 4 <= args.batch <= 16 or not 0 <= args.loop < 4:
        raise ValueError("F07 uses payload B4..16 and loop0..3")
    if args.repeats < 1 or args.clock_samples < 1:
        raise ValueError("Sample counts must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest_path = args.snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    n = manifest["length"]
    if n != args.expected_length or not 80 <= n <= 32768 or n % 8:
        raise ValueError("Expected a full, page8-aligned snapshot of the requested length")
    if manifest["full_loops"] != 4:
        raise ValueError("F07 requires the complete four-loop teacher capture")
    rows, identities = [], []
    entries = sorted((r for r in manifest["files"] if r["layer"] == args.layer),
                     key=lambda r: r["request"])
    for item in entries[:args.batch]:
        path = args.snapshot / item["path"]
        if digest(path) != item["sha256"]:
            raise AssertionError(f"Snapshot hash mismatch: {path}")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if any(row[k].shape != (4, n, 8, 128) for k in ("k", "v")) or row["q"].shape != (4, 8, 128):
            raise ValueError("Unexpected captured shapes")
        rows.append(row)
        identities.append(item)
    if len(rows) != args.batch:
        raise ValueError("Not enough distinct captured requests; no replication in F07")
    tables, book_hashes = {}, {}
    for kind, filename in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
        path = args.book / filename
        book_hashes[filename] = digest(path)
        if book_hashes[filename] != manifest["book_hashes"][filename]:
            raise AssertionError(f"Codebook hash mismatch: {path}")
        blob = torch.load(path, map_location="cpu", weights_only=True)
        h0 = manifest["tp_rank"] * 8
        tables[kind] = reference.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, 128)[
            args.layer, h0:h0 + 8].contiguous()
        del blob
    rope_path = args.snapshot / "rope.pt"
    rope = torch.load(rope_path, map_location="cpu", weights_only=True).cuda()
    if rope.shape != (n, 128) or rope.dtype != torch.float32:
        raise ValueError("Expected complete FP32 NeoX RoPE table")
    result.update({
        "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": digest(__file__), "manifest": manifest,
        "manifest_sha256": digest(manifest_path), "input_files": identities,
        "book_hashes": book_hashes, "rope_sha256": digest(rope_path),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "batch": args.batch, "length": n, "layer": args.layer, "loop": args.loop,
        "loc_bits": 64, "fixed_policy_capacity": 324, "instrumented_cuda_flags": FLAGS,
        "generated_source_sha256": {name: hashlib.sha256(source.encode()).hexdigest()
            for name, source in (("production", _SOURCE), ("consume256", source_for(256)),
                                 ("consume256_clock", instrumented_source()))},
    })
    persist("inputs_verified")
    pool, raw, queries, ptr, loc = reference.make_pool(rows, tables)
    page, _, _, _, _ = reference.make_pool(rows, tables, paged=2)
    loc = loc.long()
    q = queries[args.loop]
    k, v = reference.materialize(pool, raw, args.loop, rope, loc, n)
    expected = reference.oracle(q, k, v, ptr, loc)
    expected_lse = []
    for request in range(args.batch):
        slots = loc[int(ptr[request]):int(ptr[request + 1])]
        score = torch.einsum("hd,nhd->hn", q[request].float(), k[slots].float()) * 128**-.5
        expected_lse.append(torch.logsumexp(score, -1))
    expected_lse = torch.stack(expected_lse)
    readers = {name: ResidualAttention(page, max_batch=args.batch, max_context_len=32768,
                                      global_table=True, layout=2, adaptive=False)
               for name in ("production", "consume256", "consume256_clock")}
    if not all(reader.use_payload(args.batch) for reader in readers.values()):
        raise AssertionError("This probe requires the retained production payload regime")
    consume, consume_capacity = prepare_consume(torch.device("cuda"), threads=256)
    instrument, instrument_capacity = prepare_instrumented(torch.device("cuda"))
    clocks = torch.zeros(args.batch, 8, 32, 4, dtype=torch.int64, device="cuda")

    def instrument_launch(*operands):
        if len(operands) != 19:
            raise AssertionError("Residual reader ABI changed")
        return instrument.residual_cuda(*operands[:16], clocks, *operands[16:])

    readers["consume256"].payload_extension = consume
    readers["consume256_clock"].payload_extension = SimpleNamespace(residual_cuda=instrument_launch)
    result["actual_capacities"] = {"production": readers["production"].payload_capacity,
                                   "consume256": consume_capacity, "consume256_clock": instrument_capacity}
    for name in ("consume256", "consume256_clock"):
        readers[name].payload_capacity = 324
    calls, outputs, checks = {}, {}, {}
    for name, reader in readers.items():
        fn = lambda reader=reader: reader.forward(q, args.loop, ptr, loc, rope, 128**-.5)
        reader.partial.fill_(float("nan"))
        reader.lse.fill_(float("nan"))
        got = fn()
        torch.testing.assert_close(got, expected, atol=.002, rtol=.01)
        lse = reader.lse[:args.batch].logsumexp(-1)
        torch.testing.assert_close(lse, expected_lse, atol=2e-5, rtol=2e-5)
        if not torch.isfinite(reader.partial[:args.batch]).all():
            raise AssertionError(f"{name}: partial output is not finite")
        outputs[name] = (got.clone(), reader.partial[:args.batch].clone(), reader.lse[:args.batch].clone())
        checks[name] = {"output": reference.metrics(got, expected),
                        "lse_max_abs": float((lse - expected_lse).abs().max())}
        calls[name] = fn
    for name in ("consume256", "consume256_clock"):
        checks[name]["exact_production"] = {key: exact(x, y)
            for key, x, y in zip(("output", "partial", "lse"), outputs[name], outputs["production"])}
    checks["consume256_clock"]["exact_consume256"] = {key: exact(x, y)
        for key, x, y in zip(("output", "partial", "lse"), outputs["consume256_clock"], outputs["consume256"])}
    result["correctness"] = checks
    persist("correctness_checked")
    if any(item["mismatched_elements"] for name in ("consume256", "consume256_clock")
           for item in checks[name]["exact_production"].values()):
        raise AssertionError("Instrumented or uninstrumented F02 differs bitwise from production")
    result["timing"] = reference.paired(calls, args.repeats, 32)
    clean_ms = result["timing"]["consume256"]["median_ms"]
    clock_ms = result["timing"]["consume256_clock"]["median_ms"]
    result["instrumentation_overhead"] = {"median_us": (clock_ms - clean_ms) * 1000,
                                           "fraction_of_uninstrumented_f02": clock_ms / clean_ms - 1}
    persist("paired_timing_complete")
    raw_samples, summary_samples = [], []
    active_reference = torch.isfinite(outputs["consume256_clock"][2]).cpu()
    for sample in range(args.clock_samples):
        clocks.zero_()
        calls["consume256_clock"]()
        stamps = clocks.cpu()
        active = stamps[..., 3] != 0
        if not torch.equal(active, active_reference) or not (stamps[~active] == 0).all():
            raise AssertionError("Clock writes do not match active split/LSE cells")
        intervals = stamps[..., 1:] - stamps[..., :-1]
        values = intervals[active].double()
        if not len(values) or not (stamps[active] > 0).all() or not (values >= 0).all():
            raise AssertionError("Invalid or negative active CTA clock interval")
        raw_samples.append(stamps)
        summary_samples.append({"sample": sample, "active_ctas": int(active.sum()),
            "mean_cycles": values.mean(0).tolist(), "median_cycles": values.median(0).values.tolist(),
            "min_cycles": values.min(0).values.tolist(), "max_cycles": values.max(0).values.tolist()})
    raw_path = args.output.with_suffix(".clocks.pt")
    if raw_path.exists():
        raise FileExistsError(raw_path)
    raw_clocks = torch.stack(raw_samples)
    torch.save({"clocks": raw_clocks, "active_mask": active_reference,
                "axis_order": ["sample", "batch", "head", "split", "timestamp"],
                "stage_order": result["stage_order"], "source_sha": result["source_sha"],
                "generated_source_sha256": result["generated_source_sha256"]["consume256_clock"]}, raw_path)
    result["raw_clock_artifact"] = {"path": str(raw_path), "sha256": digest(raw_path),
                                    "shape": list(raw_clocks.shape), "dtype": "int64"}
    result["cta_cycle_samples"] = summary_samples
    result["median_of_sample_mean_cycles"] = [statistics.median(row["mean_cycles"][i]
                                                                for row in summary_samples) for i in range(3)]
    persist("clock_samples_complete")
    print(json.dumps({"timing_us": {name: item["median_ms"] * 1000 for name, item in result["timing"].items()},
                      "actual_capacities": result["actual_capacities"],
                      "instrumentation_overhead": result["instrumentation_overhead"],
                      "median_of_sample_mean_cycles": result["median_of_sample_mean_cycles"],
                      "raw_clock_artifact": result["raw_clock_artifact"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--expected-length", type=int, default=2048)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--loop", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--clock-samples", type=int, default=30)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or args.output.with_suffix(".clocks.pt").exists():
        raise FileExistsError("Do not overwrite phase evidence or its raw clock artifact")
    result = {"status": "starting", "passed": False,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "stage_order": ["QK", "softmax", "PV_and_tid0_partial_store"],
        "timing_protocol": "Existing rotating/reversed paired CUDA graphs, 32 launches/graph; setup excluded; hot-cache replay",
        "clock_protocol": "Separate single-launch samples with zeroed clock buffers; copy to CPU synchronizes each sample",
        "notes": ["CTA residence cycles are not additive device latency and cannot be summed across CTAs.",
                  "Clock instrumentation perturbs registers, scheduling and stores; paired overhead is reported.",
                  "Four thread0 stamps reuse existing barriers; the final stamp follows thread0's own partial store, not an extra CTA barrier.",
                  "The first timestamp excludes initial query/table setup; final attention merge is outside all clock intervals.",
                  "No hardware performance counters or HBM/stall measurements are claimed.",
                  "Actual occupancy capacity is diagnostic; both F02 variants use the unchanged policy capacity324."]}

    def persist(stage):
        result["stage"] = stage
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)

    try:
        with torch.inference_mode():
            run(args, result, persist)
        result["status"], result["passed"] = "complete", True
        persist("complete")
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        persist("incomplete")
        raise


if __name__ == "__main__":
    main()
