# SPDX-License-Identifier: Apache-2.0
"""F19 two-gate probe: exact standalone32-slot merge, then last-CTA replay.

This is a task-only direct-launch fixture. It does not install a service hook
or claim production dispatch, sanitizer, or full-model acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

from lowbit_kernel_probe import digest, exact, partition_oracle


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BATCH, LENGTH, HEADS, DIM, SPLITS = 16, 2048, 8, 128, 32


def require_exact(left, right, label):
    result = exact(left, right)
    if result["mismatched_elements"]:
        delta = (left.float() - right.float()).abs()
        raise AssertionError(f"{label}: {result}; max_abs={float(delta.nan_to_num().max())}")
    return result


def standalone_gate(extension, reference, result, persist, repeats):
    from sglang.kernels.ops.loopvq.official_reduce import official_reduce, _official_reduce_kernel
    torch.manual_seed(20261130)
    cases = []
    last = None
    for style in ("random", "wide_finite", "signed_zero", "cancellation"):
        for count in (0, 1, 5, 16, 31, 32):
            partial = torch.randn(BATCH, HEADS, SPLITS, DIM, device="cuda")
            lse = torch.randn(BATCH, HEADS, SPLITS, device="cuda") * 25
            order = torch.randperm(SPLITS, device="cuda")
            valid = torch.zeros(SPLITS, device="cuda", dtype=torch.bool)
            valid[order[:count]] = True
            if style == "wide_finite":
                partial *= 1e30
                lse *= 40
            elif style == "signed_zero":
                partial.zero_()
                partial[..., 1::2] = -0.0
                lse.zero_()
            elif style == "cancellation":
                partial.fill_(1e20)
                partial[:, :, 1::2] *= -1
                partial[:, :, ::5, ::3] = 1.0
                lse.zero_()
            # Poison excluded data: masking must precede partial use.
            partial[:, :, ~valid] = float("nan")
            lse[:, :, ~valid] = -float("inf")
            expected = torch.empty(BATCH, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
            expected_fp32 = torch.empty_like(expected, dtype=torch.float32)
            output, debug = torch.empty_like(expected), torch.empty_like(expected_fp32)
            official_reduce(partial, lse, expected)
            # Same unmodified JIT source, only the destination type changes
            # to expose a stricter diagnostic before the final BF16 rounding.
            compiled = _official_reduce_kernel[(BATCH, HEADS)](
                partial, lse, expected_fp32, *partial.stride()[:3],
                expected_fp32.stride(0), expected_fp32.stride(1),
                TOTAL_SPLITS=SPLITS, BLOCK_S=SPLITS, BLOCK_DV=DIM, Lv=DIM,
                num_warps=4, num_stages=2)
            extension.merge_cuda(partial, lse, output, debug)
            row = {"style": style, "valid_count": count,
                   "bf16": require_exact(output, expected, "standalone BF16"),
                   "fp32": require_exact(debug, expected_fp32, "standalone FP32")}
            cases.append(row)
            ptx = compiled.asm["ptx"]
            result["reference_fp32_merge_ptx_sha256"] = hashlib.sha256(ptx.encode()).hexdigest()
            result["reference_fp32_merge_instruction_counts"] = {
                op: ptx.count(op) for op in ("fma.rn.f32", "ex2.approx.f32", "div.full.f32")}
            last = partial, lse, expected, output, debug
    partial, lse, expected, output, debug = last
    result["standalone_gate"] = {"passed": True, "cases": cases,
        "fp32_reference": "Unmodified official Triton JIT function with a diagnostic FP32 destination"}
    persist("standalone_exact_passed")
    result["standalone_diagnostic_timing"] = reference.paired({
        "official_merge": lambda: official_reduce(partial, lse, expected),
        "cuda_merge_with_extra_fp32_store": lambda: extension.merge_cuda(partial, lse, output, debug),
    }, repeats, 32)
    result["standalone_diagnostic_timing_note"] = (
        "CUDA diagnostic writes an additional FP32 output; this is not a fair speed claim. "
        "The official merge timing estimates the maximum removable separate-merge work.")
    persist("standalone_timing_complete")


def load_inputs(args, result, reference):
    manifest_path = args.snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["length"] != LENGTH or manifest["full_loops"] != 4:
        raise ValueError("F19 integrates only the actual B16/N2048/R4 fixture")
    entries = sorted((x for x in manifest["files"] if x["layer"] == args.layer),
                     key=lambda x: x["request"])[:BATCH]
    if len(entries) != BATCH or len({x["request"] for x in entries}) != BATCH:
        raise ValueError("F19 requires16 distinct captured requests")
    rows, input_hashes = [], []
    for entry in entries:
        path = args.snapshot / entry["path"]
        if digest(path) != entry["sha256"]:
            raise AssertionError(f"Snapshot mismatch: {path}")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if any(row[k].shape != (4, LENGTH, HEADS, DIM) for k in ("k", "v")) or row["q"].shape != (4, HEADS, DIM):
            raise ValueError("Unexpected captured geometry")
        input_hashes.append(hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest())
        rows.append(row)
    if len(set(input_hashes)) != BATCH:
        raise AssertionError("Duplicated input requests")
    books, original_books, hashes = {}, {}, {"residual": {}, "original": {}}
    h0 = manifest["tp_rank"] * HEADS
    for label, folder, target in (("residual", args.book, books), ("original", args.original_book, original_books)):
        for kind, filename in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
            path = folder / filename
            hashes[label][filename] = digest(path)
            if label == "residual" and hashes[label][filename] != manifest["book_hashes"][filename]:
                raise AssertionError("Residual book differs from capture")
            blob = torch.load(path, map_location="cpu", weights_only=True)
            target[kind] = reference.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, DIM)[
                args.layer, h0:h0 + HEADS].contiguous()
    if hashes["residual"] == hashes["original"]:
        raise AssertionError("Original VQ must use its separately trained book")
    rope_path = args.snapshot / "rope.pt"
    rope = torch.load(rope_path, map_location="cpu", weights_only=True).cuda()
    if rope.shape != (LENGTH, DIM) or rope.dtype != torch.float32:
        raise ValueError("Expected FP32 NeoX RoPE cache")
    result.update({"manifest": manifest, "manifest_sha256": digest(manifest_path), "input_files": entries,
                   "input_ids_sha256": input_hashes, "book_hashes": hashes, "rope_sha256": digest(rope_path)})
    return rows, books, original_books, rope


def fused_fixture(extension, page, query, loop, ptr, loc, rope):
    partial = torch.empty(BATCH, HEADS, SPLITS, DIM, device="cuda", dtype=torch.float32)
    lse = torch.empty(BATCH, HEADS, SPLITS, device="cuda")
    output = torch.empty(BATCH, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    counters = torch.zeros(BATCH, HEADS, device="cuda", dtype=torch.int32)
    def call():
        extension.fused_cuda(query, page.k_indices, page.v_indices,
            page.k_book.cb16[loop], page.v_book.cb16[loop], page.k_residual[loop], page.v_residual[loop],
            page.k_residual_scale[loop], page.v_residual_scale[loop], page.hp_k[loop], page.hp_v[loop],
            ptr, loc, rope, partial, lse, output, counters, page.hp_global_offset, DIM ** -.5, -324)
        return output
    return call, partial, lse, output, counters


def check_counters(counters):
    if bool(counters.any()):
        raise AssertionError("F19 completed invocation left nonzero counters")


def graph_stress(extension, page, query, ptr, loc, rope, control):
    original_ptr, original_loc = ptr.clone(), loc.clone()
    fn, partial, lse, output, counters = fused_fixture(extension, page, query, 0, ptr, loc, rope)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    check_counters(counters)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    cases = []
    try:
        lengths = ([LENGTH] * BATCH, [0] * BATCH, [79] * BATCH, [1024] * BATCH,
                   [LENGTH if b % 2 == 0 else 683 for b in range(BATCH)], [LENGTH] * BATCH)
        for replay in range(3):
            for ns in lengths:
                host_ptr = [0]
                pieces = []
                for b, n in enumerate(ns):
                    pieces.append(original_loc[b * LENGTH:b * LENGTH + n])
                    host_ptr.append(host_ptr[-1] + n)
                ptr.copy_(torch.tensor(host_ptr, device=ptr.device, dtype=ptr.dtype))
                if host_ptr[-1]:
                    loc[:host_ptr[-1]].copy_(torch.cat(pieces))
                partial.fill_(float("nan")); lse.fill_(float("nan"))
                graph.replay()
                expected = control.forward(query, 0, ptr, loc, rope, DIM ** -.5)
                require_exact(output, expected, "Graph output")
                require_exact(partial, control.partial, "Graph partial")
                require_exact(lse, control.lse, "Graph LSE")
                check_counters(counters)
                cases.append({"repeat": replay, "lengths": ns})
        # Dummy replay must overwrite a prior nonempty output.
        ptr.copy_(original_ptr); loc.zero_(); graph.replay()
        expected = control.forward(query, 0, ptr, loc, rope, DIM ** -.5)
        require_exact(output, expected, "Graph dummy output")
        require_exact(partial, control.partial, "Graph dummy partial")
        require_exact(lse, control.lse, "Graph dummy LSE")
        check_counters(counters)
    finally:
        torch.cuda.synchronize()
        graph.reset()
        ptr.copy_(original_ptr); loc.copy_(original_loc)
    # Concurrent launches use disjoint output, counter and partial storage.
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    fixtures = [fused_fixture(extension, page, query, 0, ptr, loc, rope) for _ in streams]
    current = torch.cuda.current_stream()
    for stream in streams:
        stream.wait_stream(current)
    for stream, fixture in zip(streams, fixtures):
        with torch.cuda.stream(stream):
            for _ in range(20):
                fixture[0]()
    for stream in streams:
        current.wait_stream(stream)
    expected = control.forward(query, 0, ptr, loc, rope, DIM ** -.5)
    for _, partial, lse, output, counters in fixtures:
        require_exact(output, expected, "Concurrent independent output")
        require_exact(partial, control.partial, "Concurrent independent partial")
        require_exact(lse, control.lse, "Concurrent independent LSE")
        check_counters(counters)
    return {"dynamic_graph_cases": cases, "dummy_replay": "bit_exact", "separate_streams": 2,
            "concurrent_launches_per_stream": 20, "workspace_sharing_between_streams": False,
            "counter_resets": "inside last CTA; all post-completion counts zero"}


def run(args, result, persist):
    sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
    from run_isolated import bootstrap, OLD
    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    from merge_source import prepare, source_for
    from scale_source import prepare as prepare_scale
    from combined_source import prepare as prepare_combined
    from sglang.kernels.ops.loopvq.residual_attention import ResidualAttention
    from sglang.kernels.ops.loopvq.residual_attention_paged_cuda import page_unpack
    from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _split_policy
    from sglang.kernels.ops.loopvq.official_attention import OfficialAttention
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    sources = {name: HERE / name for name in ("merge_source.py", "merge_kernel_probe.py", "scale_source.py",
        "combined_source.py", "bfround_source.py", "metadata_source.py", "consume_source.py", "topology_source.py",
        "lowbit_kernel_probe.py")}
    for name in ("residual_attention.py", "residual_attention_payload_cuda.py", "residual_context.py", "official_reduce.py"):
        sources[name] = ROOT / "python/sglang/kernels/ops/loopvq" / name
    sources["diagnose_paged.py"] = OLD / "diagnose_paged.py"
    result.update({"source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_hashes": {name: digest(path) for name, path in sources.items()},
        "generated_source_sha256": hashlib.sha256(source_for(args.parent).encode()).hexdigest(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "policy_capacity": 324, "logical_splits": 32, "parent": args.parent})
    extension, capacity = prepare(torch.device("cuda"), args.parent)
    result["fused_actual_capacity"] = capacity
    persist("extension_prepared")
    standalone_gate(extension, reference, result, persist, args.repeats)
    if args.phase == "standalone":
        return
    rows, tables, original_tables, rope = load_inputs(args, result, reference)
    pool, raw, queries, ptr, loc = reference.make_pool(rows, tables)
    page, _, _, _, _ = reference.make_pool(rows, tables, paged=2)
    loc = loc.long() if args.loc_bits == 64 else loc
    for kind in ("k", "v"):
        for suffix in ("indices", "residual", "residual_scale"):
            left, right = getattr(page, f"{kind}_{suffix}"), getattr(pool, f"{kind}_{suffix}")
            if suffix == "indices":
                assert torch.equal(page_unpack(left, layout=2), right)
            else:
                for loop in range(4):
                    assert torch.equal(page_unpack(left[loop], layout=2), right[loop])
    original_pool, _, oq, optr, oloc = reference.make_pool(rows, original_tables)
    assert torch.equal(queries, oq) and torch.equal(ptr, optr) and torch.equal(loc.long(), oloc.long())
    original_pool.layer_num, original_pool.hp_prefix_tokens, original_pool.hp_recent_tokens = 192, 8, 64
    for kind in ("k", "v"):
        enc = original_tables[kind].cuda()
        getattr(original_pool, kind + "_book").cb16 = torch.stack([enc[..., u::4] for u in range(4)]).half().contiguous()
    original_pool.get_hp_key_buffer = lambda slot: original_pool.hp_k[slot // 48]
    original_pool.get_hp_value_buffer = lambda slot: original_pool.hp_v[slot // 48]
    official = OfficialAttention(original_pool, max_batch=BATCH, max_context_len=LENGTH)
    official.k_books = [original_pool.k_book.cb16[slot // 48] for slot in range(192)]
    official.v_books = [original_pool.v_book.cb16[slot // 48] for slot in range(192)]
    official.metadata.update(ptr, loc, BATCH)
    readers = {name: ResidualAttention(page, max_batch=BATCH, max_context_len=32768,
        global_table=True, layout=2, adaptive=False) for name in ("current", "f12_pv", "f18_vector")}
    for name, (ext, cap) in {"f12_pv": prepare_combined(torch.device("cuda"), "pv"),
                             "f18_vector": prepare_scale(torch.device("cuda"), "vector")}.items():
        readers[name].payload_extension, readers[name].payload_capacity = ext, 324
        result.setdefault("control_actual_capacities", {})[name] = cap
    assert all(reader.use_payload(BATCH) for reader in readers.values())
    result["control_actual_capacities"]["current"] = readers["current"].payload_capacity
    persist("real_fixtures_ready")
    for loop in range(4):
        query = queries[loop]
        k, v = reference.materialize(pool, raw, loop, rope, loc, LENGTH)
        expected = reference.oracle(query, k, v, ptr, loc)
        oracle_partial, oracle_lse, partition = partition_oracle(query, k, v, loc, _split_policy)
        calls, outputs, checks = {}, {}, {}
        for name, reader in readers.items():
            fn = lambda reader=reader, query=query, loop=loop: reader.forward(query, loop, ptr, loc, rope, DIM ** -.5)
            reader.partial.fill_(float("nan")); reader.lse.fill_(float("nan"))
            got = fn()
            torch.testing.assert_close(got, expected, atol=.002, rtol=.01)
            torch.testing.assert_close(reader.partial, oracle_partial, atol=.002, rtol=.01)
            torch.testing.assert_close(reader.lse, oracle_lse, atol=2e-5, rtol=2e-5)
            outputs[name] = got.clone(), reader.partial.clone(), reader.lse.clone()
            checks[name] = {"output_oracle": reference.metrics(got, expected)}
            calls[name] = fn
        for name in ("f12_pv", "f18_vector"):
            checks[name]["exact_current"] = {label: require_exact(x, y, name + " " + label)
                for label, x, y in zip(("output", "partial", "lse"), outputs[name], outputs["current"])}
        fn, partial, lse, output, counters = fused_fixture(extension, page, query, loop, ptr, loc, rope)
        partial.fill_(float("nan")); lse.fill_(float("nan")); fn()
        checks["f19_fused"] = {label: require_exact(x, y, "fused " + label)
            for label, x, y in zip(("output", "partial", "lse"), (output, partial, lse), outputs["current"])}
        check_counters(counters)
        # Recheck the port on actual partials before any fused timing.
        merged, debug = torch.empty_like(output), torch.empty_like(output, dtype=torch.float32)
        extension.merge_cuda(partial, lse, merged, debug)
        require_exact(merged, outputs["current"][0], "actual standalone merge")
        calls["f19_fused"] = fn
        calls["original_vq"] = lambda query=query, loop=loop: official.forward(
            query, args.layer + loop * 48, ptr, loc, rope, DIM ** -.5)
        original = calls["original_vq"]()
        assert torch.isfinite(original).all()
        record = {"loop": loop, "partition": partition, "correctness": checks}
        result["cases"].append(record)
        persist(f"loop{loop}_exact_passed")
        if loop == 0:
            result["graph_and_stream_stress"] = graph_stress(extension, page, query, ptr, loc, rope, readers["current"])
            persist("graph_and_stream_stress_passed")
        record["paired"] = reference.paired(calls, args.repeats, 32)
        check_counters(counters)
        original_ms = record["paired"]["original_vq"]["median_ms"]
        record["overhead_vs_original_vq"] = {name: timing["median_ms"] / original_ms - 1
            for name, timing in record["paired"].items()}
        persist(f"loop{loop}_timing_complete")
        print(json.dumps({"loop": loop, "median_us": {name: item["median_ms"] * 1000
            for name, item in record["paired"].items()}, "counter_nonzero": int(counters.count_nonzero())}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("standalone", "all"), default="all")
    p.add_argument("--parent", choices=("f18_vector", "f12_pv"), default="f18_vector")
    for name in ("snapshot", "book", "original-book"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--layer", type=int, default=23)
    p.add_argument("--loc-bits", type=int, choices=(32, 64), default=64)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--wall-seconds", type=int, default=2400)
    args = p.parse_args()
    if args.phase == "all" and any(getattr(args, key) is None for key in ("snapshot", "book", "original_book")):
        p.error("--phase all requires --snapshot, --book and --original-book")
    if args.repeats < 1 or args.wall_seconds < 1:
        p.error("Positive repeat count and wall budget required")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "cases": [],
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "limitations": ["F19 task-only direct launch;no production fallback/cache/service dispatch",
            "B16/N2048/four-loop measured fixture;short/uneven lengths only correctness stress",
            "Same workspace must not overlap across streams or concurrent graph executions",
            "Aborted kernel invalidates its counter workspace;no automatic retry with dirty counters",
            "Original slot23 excludes once-per-forward metadata refresh, consistent with fixed_probe",
            "Independent memory/synchronization sanitizer and full-service validation remain pending"]}
    def persist(stage):
        result["stage"], result["elapsed_seconds"] = stage, time.monotonic() - started
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output)
    def alarm(signum, frame):
        raise TimeoutError("F19 wall budget exhausted")
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(args.wall_seconds)
    try:
        with torch.inference_mode():
            run(args, result, persist)
        result["passed"] = True
        result["status"] = "standalone_complete" if args.phase == "standalone" else "complete"
        persist(result["status"])
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        persist("incomplete")
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
