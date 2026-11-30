# SPDX-License-Identifier: Apache-2.0
"""C08: C06's exact fitted codec with hot-slot and four-loop reader replay.

No fitting, production dispatch, or full-model accuracy claim. Child encoding
is measured as setup, never hidden inside the reader speed result.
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

import offline_rvq_screen as common
import offline_conditional_screen as codec
from lowbit_kernel_probe import exact, partition_oracle


HERE = Path(__file__).resolve().parent
BATCH, LENGTH, HEADS, DIM, SPLITS = 16, 2048, 8, 128, 32


def footprint(parents, children):
    pp = codec.parent_rows(parents).long()
    address = torch.arange(256, device=pp.device)[:, None] * 4096 + (pp << 4) + children.long()
    entries = torch.unique(address).numel()
    sectors = torch.unique(address // 4).numel()  # eight bytes per BF16x4 entry
    return {"unique_vector_entries": entries, "unique_vector_bytes": entries * 8,
        "unique_32byte_address_sectors": sectors, "sector_address_bytes": sectors * 32,
        "allocated_table_bytes": 8 << 20,
        "interpretation": "Observed compressed-entry addresses, not cache misses, traffic or NCU counters"}


def run(args, result, persist):
    if args.repeats < 1 or args.wall_seconds < 1:
        raise ValueError("Positive repeat count and wall budget required")
    quality = json.loads(args.quality_json.read_text())
    if quality.get("status") != "complete" or not quality.get("passed") or quality.get("format") != codec.FORMAT:
        raise AssertionError("A completed matching C06 quality evidence file is required")
    table_hash = common.digest(args.tables)
    if table_hash != quality["table_artifact"]["sha256"]:
        raise AssertionError("Fitted table artifact hash differs from completed C06 evidence")
    if common.digest(codec.__file__) != quality["environment"]["script_sha256"]:
        raise AssertionError("C06 selection/packing helper changed since fitting/quality evaluation")
    artifact = torch.load(args.tables, map_location="cpu", weights_only=True)
    if not artifact.get("complete") or artifact.get("format") != codec.FORMAT:
        raise AssertionError("Complete C06 precomposed table artifact required")
    if artifact["arguments"]["layer"] != args.layer or quality["arguments"]["layer"] != args.layer:
        raise AssertionError("C08 layer must match C06 tables and quality evidence")
    args.train_requests = list(artifact["arguments"]["train_requests"])
    args.eval_requests = list(artifact["arguments"]["eval_requests"])
    if args.train_requests != list(range(8)) or args.eval_requests != list(range(8, 16)):
        raise AssertionError("C08 only supports the original C06 train0..7/heldout8..15 fixture")
    sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
    from run_isolated import bootstrap, OLD
    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    from consume_source import prepare as prepare_consume
    from metadata_source import prepare as prepare_metadata
    from combined_source import prepare as prepare_combined
    from conditional_source import PARENTS, prepare as prepare_conditional, source_for
    from sglang.kernels.ops.loopvq.residual_attention import ResidualAttention
    from sglang.kernels.ops.loopvq.residual_attention_paged_cuda import page_pack, page_unpack
    from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _split_policy
    from sglang.kernels.ops.loopvq.official_attention import OfficialAttention
    from sglang.kernels.ops.loopvq.official_reduce import official_reduce
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(min(1., (8 << 30) / torch.cuda.get_device_properties(0).total_memory))
    manifest, rows, tables, original_tables, rope = codec.read_inputs(args, result, reference)
    if manifest["length"] != LENGTH or len(rows) != BATCH:
        raise ValueError("Only the actual B16/N2048 C06 fixture is integrated")
    if result["provenance"] != artifact["provenance"] or result["provenance"] != quality["provenance"]:
        raise AssertionError("Artifact, quality and current snapshot/book provenance differ")
    wanted = {f"{kind}/loop{loop}" for kind in ("k", "v") for loop in range(4)}
    if set(artifact["tables"]) != wanted:
        raise AssertionError("Expected exactly eight kind/loop precomposed tables")
    learned = {}
    for key, table in artifact["tables"].items():
        if table.shape != (256, 256, 16, 4) or table.dtype != torch.bfloat16 or not torch.isfinite(table).all():
            raise AssertionError(f"Invalid BF16 precomposed table: {key}")
        learned[key] = table.contiguous().cuda()
    held_hashes = {(x["kind"], x["loop"]): x["packed_sha256"] for x in quality["packing"]}
    paths = {name: HERE / name for name in ("conditional_kernel_probe.py", "conditional_source.py",
        "offline_conditional_screen.py", "offline_rvq_screen.py", "offline_lut_screen.py", "lowbit_kernel_probe.py",
        "consume_source.py", "metadata_source.py", "combined_source.py", "bfround_source.py", "topology_source.py")}
    for name in ("residual_attention.py", "residual_attention_payload_cuda.py", "residual_context.py",
                 "official_attention.py", "official_quant_cuda.py", "official_hp.py", "official_reduce.py"):
        paths[name] = common.SRC / "kernels/ops/loopvq" / name
    paths["diagnose_paged.py"] = OLD / "diagnose_paged.py"
    result.update({"source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=common.ROOT, text=True).strip(),
        "source_hashes": {name: common.digest(path) for name, path in paths.items()},
        "generated_source_hashes": {name: hashlib.sha256(source_for(name).encode()).hexdigest() for name in PARENTS},
        "table_artifact": {"path": str(args.tables), "sha256": table_hash},
        "quality_json": {"path": str(args.quality_json), "sha256": common.digest(args.quality_json)},
        "quality_gates_from_c06": quality["gates"], "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "policy_capacity": 324, "batch": BATCH, "length": LENGTH, "layer": args.layer,
        "all_four_loop_table_allocation_bytes": 64 << 20, "active_slot_table_allocation_bytes": 16 << 20})
    persist("artifact_and_inputs_verified")
    pool, raw, queries, ptr, loc = reference.make_pool(rows, tables)
    page, _, _, _, _ = reference.make_pool(rows, tables, paged=2)
    loc = loc.long() if args.loc_bits == 64 else loc
    for kind in ("k", "v"):
        if not torch.equal(page_unpack(getattr(page, kind + "_indices"), layout=2), getattr(pool, kind + "_indices")):
            raise AssertionError("Unchanged parent-index page2 layout mismatch")
        for loop in range(4):
            parent = getattr(page, kind + "_book").cb16[loop].reshape(256, 256, 4)
            if not torch.equal(learned[f"{kind}/loop{loop}"][:, :, 0], parent):
                raise AssertionError("C06 zero child differs from the frozen BF16 parent")
            for name in ("residual", "residual_scale"):
                if not torch.equal(page_unpack(getattr(page, kind + "_" + name)[loop], layout=2),
                                   getattr(pool, kind + "_" + name)[loop]):
                    raise AssertionError("Unchanged INT4 page2 control mismatch")
    original_pool, _, oq, optr, oloc = reference.make_pool(rows, original_tables)
    if not (torch.equal(queries, oq) and torch.equal(ptr, optr) and torch.equal(loc.long(), oloc.long())):
        raise AssertionError("Original-VQ control changed Q or HP/coded locations")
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
                                      global_table=True, layout=2, adaptive=False)
               for name in ("current_int4", "f02_int4", "f05_int4", "f12_pv_int4")}
    if not all(reader.use_payload(BATCH) for reader in readers.values()):
        raise AssertionError("Expected existing payload regime")
    result["actual_capacities"] = {"current_int4": readers["current_int4"].payload_capacity}
    control_extensions = {"f02_int4": prepare_consume(torch.device("cuda"), threads=256),
        "f05_int4": prepare_metadata(torch.device("cuda"), "loc_only"),
        "f12_pv_int4": prepare_combined(torch.device("cuda"), "pv")}
    for name, (extension, capacity) in control_extensions.items():
        readers[name].payload_extension, readers[name].payload_capacity = extension, 324
        result["actual_capacities"][name] = capacity
    extensions = {name: prepare_conditional(torch.device("cuda"), name) for name in PARENTS}
    result["actual_capacities"].update({f"conditional_{name}": pair[1] for name, pair in extensions.items()})
    persist("fixtures_and_extensions_ready")

    def direct_call(extension, q, loop, kchildren, vchildren):
        partial = torch.empty(BATCH, HEADS, SPLITS, DIM, device=q.device)
        lse = torch.empty(BATCH, HEADS, SPLITS, device=q.device)
        kt, vt = learned[f"k/loop{loop}"], learned[f"v/loop{loop}"]
        def call():
            out = torch.empty_like(q)
            extension.residual_cuda(q, page.k_indices, page.v_indices, kt, vt, kchildren, vchildren,
                page.k_residual_scale[loop], page.v_residual_scale[loop],  # unused ABI placeholders
                page.hp_k[loop], page.hp_v[loop], ptr, loc, rope, partial, lse,
                page.hp_global_offset, DIM ** -.5, -324)
            return official_reduce(partial, lse, out)
        return call, partial, lse

    loop_calls = []
    for loop in range(4):
        q = queries[loop]
        current_k, current_v = reference.materialize(pool, raw, loop, rope, loc, LENGTH)
        current_out = reference.oracle(q, current_k, current_v, ptr, loc)
        current_partial, current_lse, partition = partition_oracle(q, current_k, current_v, loc, _split_policy)
        calls, checks, outputs = {}, {}, {}
        for name, reader in readers.items():
            fn = lambda reader=reader, q=q, loop=loop: reader.forward(q, loop, ptr, loc, rope, DIM ** -.5)
            reader.partial.fill_(float("nan")); reader.lse.fill_(float("nan"))
            got = fn()
            torch.testing.assert_close(got, current_out, atol=.002, rtol=.01)
            torch.testing.assert_close(reader.partial, current_partial, atol=.002, rtol=.01)
            torch.testing.assert_close(reader.lse, current_lse, atol=2e-5, rtol=2e-5)
            outputs[name] = (got.clone(), reader.partial.clone(), reader.lse.clone())
            checks[name] = {"output": reference.metrics(got, current_out),
                           "partial": reference.metrics(reader.partial, current_partial)}
            calls[name] = fn
        for name in control_extensions:
            comparison = {label: exact(x, y) for label, x, y in zip(("output", "partial", "lse"),
                outputs[name], outputs["current_int4"])}
            if any(item["mismatched_elements"] for item in comparison.values()):
                raise AssertionError(f"INT4 control changed numerics: {name}")
            checks[name]["exact_current"] = comparison
        torch.cuda.synchronize()
        started = time.monotonic()
        child_buffers, dense, encoding = {}, {}, {}
        for kind in ("k", "v"):
            actual = raw[kind][loop].reshape(BATCH, LENGTH, HEADS, DIM)
            ids = getattr(pool, kind + "_indices")[8:].reshape(BATCH, LENGTH, HEADS, 32)
            table = learned[f"{kind}/loop{loop}"]
            coded_actual, coded_ids = actual[:, 8:LENGTH - 64], ids[:, 8:LENGTH - 64]
            children = (codec.select_k(coded_actual, coded_ids, table, rope[8:LENGTH - 64]) if kind == "k"
                        else codec.select_v(coded_actual, coded_ids, table))
            reconstructed, stats = codec.packed_decode(children, coded_ids, table, coded_actual.shape)
            child_codes = codec.child_layout(children, coded_actual.shape)
            packed = child_codes[..., ::2] | (child_codes[..., 1::2] << 4)
            held_hash = hashlib.sha256(packed[8:].contiguous().cpu().numpy().tobytes()).hexdigest()
            if held_hash != held_hashes[(kind, loop)]:
                raise AssertionError("C08 held-out child bytes do not reproduce C06's measured codec")
            token_codes = torch.zeros(BATCH, LENGTH, HEADS, 16, device=q.device, dtype=torch.uint8)
            token_codes[:, 8:LENGTH - 64] = packed
            slots = torch.zeros(pool.hp_global_offset, HEADS, 16, device=q.device, dtype=torch.uint8)
            slots[8:] = token_codes.reshape(-1, HEADS, 16)
            child_buffers[kind] = page_pack(slots, layout=2)
            if not torch.equal(page_unpack(child_buffers[kind], layout=2), slots):
                raise AssertionError("Child-nibble page2 roundtrip failed")
            value = actual.float().clone()
            value[:, 8:LENGTH - 64] = reconstructed.float()
            served = common.rotate(value, rope) if kind == "k" else value.bfloat16()
            dense[kind] = torch.zeros_like(current_k)
            dense[kind][loc.long()] = served.reshape(-1, HEADS, DIM)
            hp = loc >= pool.hp_global_offset
            old_dense = current_k if kind == "k" else current_v
            if not torch.equal(dense[kind][loc[hp].long()], old_dense[loc[hp].long()]):
                raise AssertionError("C08 changed HP values")
            encoding[kind] = {**stats, "heldout_c06_bytes": "bit_exact", "page2_roundtrip": "bit_exact",
                              "footprint": footprint(coded_ids, children)}
        torch.cuda.synchronize()
        setup_seconds = time.monotonic() - started
        expected = reference.oracle(q, dense["k"], dense["v"], ptr, loc)
        partial_oracle, lse_oracle, new_partition = partition_oracle(q, dense["k"], dense["v"], loc, _split_policy)
        if new_partition != partition:
            raise AssertionError("Child codec changed logical partition policy")
        for parent, (extension, _) in extensions.items():
            name = "conditional_" + parent
            fn, partial, lse = direct_call(extension, q, loop, child_buffers["k"], child_buffers["v"])
            partial.fill_(float("nan")); lse.fill_(float("nan"))
            got = fn()
            torch.testing.assert_close(got, expected, atol=.002, rtol=.01)
            torch.testing.assert_close(partial, partial_oracle, atol=.002, rtol=.01)
            torch.testing.assert_close(lse, lse_oracle, atol=2e-5, rtol=2e-5)
            outputs[name] = (got.clone(), partial.clone(), lse.clone())
            checks[name] = {"output": reference.metrics(got, expected), "partial": reference.metrics(partial, partial_oracle)}
            calls[name] = fn
        comparison = {label: exact(x, y) for label, x, y in zip(("output", "partial", "lse"),
            outputs["conditional_consume256"], outputs["conditional_loc_only"])}
        if any(item["mismatched_elements"] for item in comparison.values()):
            raise AssertionError("F02/F05 child readers disagree on codec numerics")
        checks["conditional_loc_only"]["exact_conditional_f02"] = comparison
        original_fn = lambda q=q, loop=loop: official.forward(q, args.layer + loop * 48, ptr, loc, rope, DIM ** -.5)
        original_out = original_fn()
        common.check_finite(original_out, "Original-VQ production output")
        calls["original_vq"] = original_fn
        # Report quality of the actual reader outputs on held-out requests,
        # against exactly C06/C04's teacher arithmetic, at this B16 partition.
        teacher_k = common.rotate(raw["k"][loop].reshape(BATCH, LENGTH, HEADS, DIM), rope)
        teacher_v = raw["v"][loop].reshape(BATCH, LENGTH, HEADS, DIM).bfloat16()
        scores = torch.einsum("bhd,bnhd->bhn", q.float(), teacher_k.float()) / math.sqrt(DIM)
        probabilities = scores.log_softmax(-1).exp()
        teacher_out = torch.einsum("bhn,bnhd->bhd", probabilities, teacher_v.float()).bfloat16()
        actual_rmse = {name: float((values[0][8:].float() - teacher_out[8:].float()).square().mean().sqrt())
                       for name, values in outputs.items()}
        actual_rmse["original_vq"] = float((original_out[8:].float() - teacher_out[8:].float()).square().mean().sqrt())
        quality_actual = {name: {"output_rmse_bf16": actual_rmse[name],
            "A_output_proxy_vs_actual_original_vq": actual_rmse[name] < actual_rmse["original_vq"],
            "B_output_only_proxy_vs_actual_int4": actual_rmse[name] <= actual_rmse["current_int4"],
            "ratio_vs_original_vq": actual_rmse[name] / actual_rmse["original_vq"],
            "ratio_vs_current_int4": actual_rmse[name] / actual_rmse["current_int4"]}
            for name in ("conditional_consume256", "conditional_loc_only")}
        record = {"loop": loop, "partition": partition, "correctness": checks, "encoding": encoding,
                  "untimed_encoding_and_validation_seconds": setup_seconds,
                  "actual_reader_heldout_quality": quality_actual, "actual_output_rmse_bf16": actual_rmse}
        result["cases"].append(record)
        persist(f"loop{loop}_correctness_passed")
        record["hot_slot_timing"] = reference.paired(calls, args.repeats, 32)
        original_ms = record["hot_slot_timing"]["original_vq"]["median_ms"]
        record["hot_slot_overhead_vs_original"] = {name: item["median_ms"] / original_ms - 1
            for name, item in record["hot_slot_timing"].items()}
        loop_calls.append(calls)
        persist(f"loop{loop}_hot_timing_complete")
        print(json.dumps({"loop": loop, "timing_us": {name: item["median_ms"] * 1000
              for name, item in record["hot_slot_timing"].items()}, "quality": quality_actual}), flush=True)
    sequences = {}
    for name in loop_calls[0]:
        functions = tuple(calls[name] for calls in loop_calls)
        def sequence(functions=functions):
            result = None
            for function in functions:
                result = function()
            return result
        sequences[name] = sequence
    timing = reference.paired(sequences, args.repeats, 32)
    original_ms = timing["original_vq"]["median_ms"]
    result["four_loop_rotation"] = {"sequence": [0, 1, 2, 3], "raw_sequence_timing": timing,
        "per_attention_median_ms": {name: item["median_ms"] / 4 for name, item in timing.items()},
        "overhead_vs_original_vq": {name: item["median_ms"] / original_ms - 1 for name, item in timing.items()},
        "conditional_allocated_table_bytes": 64 << 20,
        "conditional_observed_sector_address_bytes": sum(
            case["encoding"][kind]["footprint"]["sector_address_bytes"] for case in result["cases"] for kind in ("k", "v")),
        "working_set_note": "Allocated64MiB is not the same as the observed address footprint or measured cache residency"}
    torch.cuda.synchronize()
    persist("four_loop_rotation_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "book", "original-book", "tables", "quality-json", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--loc-bits", type=int, choices=[32, 64], default=64)
    parser.add_argument("--wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "cases": [],
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "timing_protocol": "Paired rotating/reversed CUDA graphs;32 launches/graph;hot individual slots then loop0..3 sequence",
        "limitations": ["Task-only B16/N2048 single-layer reader;no production fallback/cache planner/service integration",
            "Existing C06 codec passes A and fails B on held-out final-query attention;not model accuracy",
            "All16 real requests enter timing/correctness;actual reader quality separately uses held-out8..15",
            "Encoding/packing is measured setup, excluded from reader replay",
            "Original slot23 timing excludes once-per-forward metadata refresh",
            "Four-loop allocated64MiB is not a claim of64MiB actual cache working set or full-model behavior"]}
    def persist(stage):
        result["stage"], result["elapsed_seconds"] = stage, time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        common.atomic_json(args.output, result)
    def alarm(signum, frame):
        raise TimeoutError(f"C08 wall budget exceeded: {args.wall_seconds}s")
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(args.wall_seconds)
    try:
        with torch.inference_mode():
            run(args, result, persist)
        result["status"], result["passed"] = "complete", True
        persist("complete")
    except BaseException as error:
        result["status"] = "timeout" if isinstance(error, TimeoutError) else "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        persist("incomplete")
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
