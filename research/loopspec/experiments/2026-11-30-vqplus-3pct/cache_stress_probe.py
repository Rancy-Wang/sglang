# SPDX-License-Identifier: Apache-2.0
"""C10: unchanged readers under 48-core-layer table-address pressure.

Every layer uses a distinct allocation containing the same layer23 table.
KV/HP/Q payloads are reused: this is neither full-model quality nor throughput.
The existing paired evaluator is imported unchanged; no eviction work is hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

import offline_conditional_screen as codec
import offline_rvq_screen as common
from conditional_kernel_probe import footprint
from lowbit_kernel_probe import exact, partition_oracle


HERE = Path(__file__).resolve().parent
BATCH, LENGTH, HEADS, DIM, SPLITS, CORES = 16, 2048, 8, 128, 32, 48
MEMORY_LIMIT = 16 << 30
FORMAT = "loopvq-c10-table-only-48-core-address-stress-v1"


def sequence_order(cores):
    """Ouro forward: loop/depth outside the physical-core-layer iteration."""
    return [(loop, core) for loop in range(4) for core in range(cores)]


def assert_exact(left, right, label):
    result = exact(left, right)
    if result["mismatched_elements"]:
        raise AssertionError(f"{label}: {result}")
    return result


def memory_sample(stage):
    """Outside timing only; allocator plus the current PID's CUDA context."""
    torch.cuda.synchronize()
    sample = {"stage": stage, "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits"], text=True, timeout=15)
    usages = []
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) == 2 and fields[0] == str(os.getpid()):
            usages.append(int(fields[1]) * (1 << 20))
    if not usages:
        raise RuntimeError("Cannot verify this process's GPU memory against the16GiB cap")
    sample["process_gpu_bytes"] = sum(usages)
    if max(sample["process_gpu_bytes"], sample["peak_reserved_bytes"]) > MEMORY_LIMIT:
        raise MemoryError(f"C10 exceeded16GiB: {sample}")
    return sample


def clone_table_sets(base, result):
    """Retain48 separate allocations per kind/loop/arm, never shared views."""
    replicas, ranges, receipts = {}, [], {}
    for arm, loop_tables in base.items():
        replicas[arm], receipts[arm] = [], []
        for loop, pair in enumerate(loop_tables):
            copied_pairs = []
            for core in range(CORES):
                copies = tuple(table.clone() for table in pair)
                copied_pairs.append(copies)
                for kind, original, copied in zip(("k", "v"), pair, copies):
                    if not copied.is_contiguous() or copied.storage_offset() != 0:
                        raise AssertionError("Table replica must own a contiguous allocation")
                    if not torch.equal(copied.view(torch.int16), original.view(torch.int16)):
                        raise AssertionError("Table replica changed raw16-bit words")
                    address, nbytes = copied.data_ptr(), copied.numel() * copied.element_size()
                    ranges.append((address, address + nbytes, arm, loop, core, kind))
                    receipts[arm].append({"loop": loop, "core": core, "kind": kind,
                        "data_ptr": address, "storage_ptr": copied.untyped_storage().data_ptr(),
                        "bytes": nbytes, "shape": list(copied.shape), "dtype": str(copied.dtype)})
            replicas[arm].append(copied_pairs)
    ordered = sorted(ranges)
    if len({entry[0] for entry in ordered}) != len(ordered):
        raise AssertionError("Table clones alias an allocation")
    for left, right in zip(ordered, ordered[1:]):
        if left[1] > right[0]:
            raise AssertionError("Table replica byte ranges overlap")
    result["table_replicas"] = {"core_count": CORES, "all_raw_words_bit_exact": True,
        "independent_nonoverlapping_allocations": len(ranges), "addresses": receipts,
        "bytes_by_arm": {arm: sum(x["bytes"] for x in entries) for arm, entries in receipts.items()},
        "total_bytes": sum(end - begin for begin, end, *_ in ranges),
        "base_and_other_fixture_allocations_excluded_from_table_total": True}
    return replicas


def run(args, result, persist):
    if args.layer != 23 or args.repeats < 1 or args.wall_seconds < 1:
        raise ValueError("C10 is the fixed layer23 B16/N2048 screen with positive budgets")
    quality = json.loads(args.quality_json.read_text())
    if quality.get("status") != "complete" or not quality.get("passed") or quality.get("format") != codec.FORMAT:
        raise AssertionError("Completed C06 quality evidence required")
    table_hash = common.digest(args.tables)
    if table_hash != quality["table_artifact"]["sha256"]:
        raise AssertionError("C06 table artifact hash changed")
    if common.digest(codec.__file__) != quality["environment"]["script_sha256"]:
        raise AssertionError("C06 encoder helper changed since the quality evaluation")
    artifact = torch.load(args.tables, map_location="cpu", weights_only=True)
    if not artifact.get("complete") or artifact.get("format") != codec.FORMAT:
        raise AssertionError("Complete C06 table artifact required")
    if artifact["arguments"]["layer"] != args.layer or quality["arguments"]["layer"] != args.layer:
        raise AssertionError("Layer differs from fitted C06 fixture")
    args.train_requests = list(artifact["arguments"]["train_requests"])
    args.eval_requests = list(artifact["arguments"]["eval_requests"])
    if args.train_requests != list(range(8)) or args.eval_requests != list(range(8, 16)):
        raise AssertionError("Expected unchanged train0..7/heldout8..15 split")
    wanted = {f"{kind}/loop{loop}" for kind in ("k", "v") for loop in range(4)}
    if set(artifact["tables"]) != wanted:
        raise AssertionError("Expected all eight kind/loop tables")
    for key, table in artifact["tables"].items():
        if table.shape != (256, 256, 16, 4) or table.dtype != torch.bfloat16 or not torch.isfinite(table).all():
            raise AssertionError(f"Invalid C06 table: {key}")
    compact_cpu, maps_cpu, census = {}, {}, None
    if args.include_c09:
        from compact_conditional_probe import compact_tables_cpu
        compact_cpu, maps_cpu, census = compact_tables_cpu(artifact["tables"], lambda key, row: None)
        result["c09_cpu_conversion"] = census
    sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
    from run_isolated import bootstrap, OLD
    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    from conditional_source import prepare as prepare_conditional, source_for
    from sglang.kernels.ops.loopvq.residual_attention import ResidualAttention
    from sglang.kernels.ops.loopvq.residual_attention_paged_cuda import page_pack, page_unpack
    from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _split_policy
    from sglang.kernels.ops.loopvq.official_attention import OfficialAttention
    from sglang.kernels.ops.loopvq.official_hp import official_hp_attention
    from sglang.kernels.ops.loopvq.official_quant_cuda import official_quant_attention
    from sglang.kernels.ops.loopvq.official_reduce import official_reduce
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(min(1., (14 << 30) / torch.cuda.get_device_properties(0).total_memory))
    manifest, rows, tables, original_tables, rope = codec.read_inputs(args, result, reference)
    if manifest["length"] != LENGTH or len(rows) != BATCH:
        raise ValueError("Expected actual B16/N2048 fixture")
    if result["provenance"] != artifact["provenance"] or result["provenance"] != quality["provenance"]:
        raise AssertionError("Current inputs, C06 artifact and quality provenance differ")
    learned = {key: table.contiguous().cuda() for key, table in artifact["tables"].items()}
    compact = {key: table.cuda() for key, table in compact_cpu.items()}
    maps = {key: table.cuda() for key, table in maps_cpu.items()}
    held_hashes = {(x["kind"], x["loop"]): x["packed_sha256"] for x in quality["packing"]}
    paths = {name: HERE / name for name in ("cache_stress_probe.py", "conditional_kernel_probe.py",
        "conditional_source.py", "offline_conditional_screen.py", "offline_rvq_screen.py", "lowbit_kernel_probe.py",
        "consume_source.py", "metadata_source.py", "bfround_source.py", "topology_source.py")}
    if args.include_c09:
        paths.update({name: HERE / name for name in ("compact_conditional_probe.py", "compact_conditional_source.py")})
    for name in ("residual_attention.py", "residual_attention_payload_cuda.py", "residual_context.py",
                 "official_attention.py", "official_quant_cuda.py", "official_hp.py", "official_reduce.py"):
        paths[name] = common.SRC / "kernels/ops/loopvq" / name
    paths["diagnose_paged.py"] = OLD / "diagnose_paged.py"
    paths["ouro.py"] = common.SRC / "srt/models/ouro.py"
    result.update({"source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=common.ROOT, text=True).strip(),
        "source_hashes": {name: common.digest(path) for name, path in paths.items()},
        "generated_c08_source_sha256": hashlib.sha256(source_for("consume256").encode()).hexdigest(),
        "table_artifact": {"path": str(args.tables), "sha256": table_hash},
        "quality_json": {"path": str(args.quality_json), "sha256": common.digest(args.quality_json)},
        "quality_gates_from_c06": quality["gates"], "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "policy_capacity": 324, "batch": BATCH, "length": LENGTH,
        "memory_limit_bytes": MEMORY_LIMIT, "pytorch_allocator_cap_bytes": 14 << 30,
        "metadata_scope": "One explicit original metadata refresh before both protocols; timed calls exclude refresh"})
    persist("artifact_and_inputs_verified")

    pool, raw, queries, ptr, loc = reference.make_pool(rows, tables)
    page, _, _, _, _ = reference.make_pool(rows, tables, paged=2)
    loc = loc.long() if args.loc_bits == 64 else loc
    for kind in ("k", "v"):
        if not torch.equal(page_unpack(getattr(page, kind + "_indices"), layout=2), getattr(pool, kind + "_indices")):
            raise AssertionError("Unchanged parent page2 layout mismatch")
        for loop in range(4):
            parent = getattr(page, kind + "_book").cb16[loop].reshape(256, 256, 4)
            if not torch.equal(learned[f"{kind}/loop{loop}"][:, :, 0].view(torch.int16), parent.view(torch.int16)):
                raise AssertionError("C06 zero-child bits differ from frozen parent")
            for field in ("residual", "residual_scale"):
                if not torch.equal(page_unpack(getattr(page, kind + "_" + field)[loop], layout=2),
                                   getattr(pool, kind + "_" + field)[loop]):
                    raise AssertionError("Unchanged INT4 control page2 mismatch")
    original_pool, _, oq, optr, oloc = reference.make_pool(rows, original_tables)
    if not (torch.equal(queries, oq) and torch.equal(ptr, optr) and torch.equal(loc.long(), oloc.long())):
        raise AssertionError("Original VQ changed Q or locations")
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
    current = ResidualAttention(page, max_batch=BATCH, max_context_len=32768, global_table=True, layout=2, adaptive=False)
    if not current.use_payload(BATCH) or current.payload_capacity != 324:
        raise AssertionError("Current INT4 must use the unchanged payload policy324")
    conditional_extension, conditional_capacity = prepare_conditional(torch.device("cuda"), "consume256")
    compact_extension = None
    result["actual_capacities"] = {"current_int4": current.payload_capacity, "conditional_consume256": conditional_capacity}
    if args.include_c09:
        from compact_conditional_source import prepare as prepare_compact, source_for as compact_source_for
        compact_extension, capacity = prepare_compact(torch.device("cuda"))
        result["actual_capacities"]["compact_uint16"] = capacity
        result["generated_c09_source_sha256"] = hashlib.sha256(compact_source_for().encode()).hexdigest()
    base = {
        "current_int4": [(page.k_book.cb16[loop], page.v_book.cb16[loop]) for loop in range(4)],
        "original_vq": [(original_pool.k_book.cb16[loop], original_pool.v_book.cb16[loop]) for loop in range(4)],
        "conditional_consume256": [(learned[f"k/loop{loop}"], learned[f"v/loop{loop}"]) for loop in range(4)]}
    if args.include_c09:
        base["compact_uint16"] = [(compact[f"k/loop{loop}"], compact[f"v/loop{loop}"]) for loop in range(4)]
    replicas = clone_table_sets(base, result)
    result["memory_samples"].append(memory_sample("table_replicas_ready"))
    persist("all_table_addresses_verified")

    def make_calls(arm, q, loop, children, direct):
        """Each closure owns table pointers; scratch is reused serially per loop/arm."""
        splits = 60 if arm == "original_vq" else SPLITS
        partial = torch.empty(BATCH, HEADS, splits, DIM, device=q.device)
        lse = torch.empty(BATCH, HEADS, splits, device=q.device)
        functions = []
        for kt, vt in replicas[arm][loop]:
            if arm == "original_vq":
                def call(kt=kt, vt=vt):
                    # Same launches/slices as OfficialAttention.forward, with pre-refreshed metadata.
                    m, p, slot = official.metadata, original_pool, args.layer + loop * CORES
                    lse.fill_(-float("inf"))
                    official_quant_attention(q, p.get_key_buffer(slot), kt, p.get_value_buffer(slot), vt,
                        m.quant_indptr[:BATCH + 1], m.quant_indices, m.quant_splits[:BATCH],
                        partial[:, :, 12:], lse[:, :, 12:], rope, DIM ** -.5,
                        pos_offset=p.hp_prefix_tokens, group_size=2, max_splits=48)
                    official_hp_attention(q, p.get_hp_key_buffer(slot), p.get_hp_value_buffer(slot),
                        rope, m.full_seq_len[:BATCH], partial[:, :, :12], lse[:, :, :12],
                        m.hp_indptr[:BATCH + 1], m.hp_indices, m.hp_splits[:BATCH],
                        max_splits=12, sm_scale=DIM ** -.5, prefix_tokens=p.hp_prefix_tokens)
                    return official_reduce(partial, lse, torch.empty_like(q))
            elif arm == "compact_uint16":
                def call(kt=kt, vt=vt):
                    compact_extension.residual_cuda(q, direct["k"], direct["v"], kt, vt,
                        page.hp_k[loop], page.hp_v[loop], ptr, loc, rope, partial, lse,
                        page.hp_global_offset, DIM ** -.5, -324)
                    return official_reduce(partial, lse, torch.empty_like(q))
            else:
                extension = current.payload_extension if arm == "current_int4" else conditional_extension
                kr = page.k_residual[loop] if arm == "current_int4" else children["k"]
                vr = page.v_residual[loop] if arm == "current_int4" else children["v"]
                def call(kt=kt, vt=vt):
                    extension.residual_cuda(q, page.k_indices, page.v_indices, kt, vt, kr, vr,
                        page.k_residual_scale[loop], page.v_residual_scale[loop],
                        page.hp_k[loop], page.hp_v[loop], ptr, loc, rope, partial, lse,
                        page.hp_global_offset, DIM ** -.5, -324)
                    return official_reduce(partial, lse, torch.empty_like(q))
            functions.append(call)
        return functions, partial, lse

    loop_calls = []
    for loop in range(4):
        q = queries[loop]
        current_k, current_v = reference.materialize(pool, raw, loop, rope, loc, LENGTH)
        current_oracle = reference.oracle(q, current_k, current_v, ptr, loc)
        current_partial, current_lse, partition = partition_oracle(q, current_k, current_v, loc, _split_policy)
        current_out = current.forward(q, loop, ptr, loc, rope, DIM ** -.5).clone()
        current_reference = (current_out, current.partial.clone(), current.lse.clone())
        torch.testing.assert_close(current_out, current_oracle, atol=.002, rtol=.01)
        torch.testing.assert_close(current.partial, current_partial, atol=.002, rtol=.01)
        torch.testing.assert_close(current.lse, current_lse, atol=2e-5, rtol=2e-5)
        original_out = official.forward(q, args.layer + loop * CORES, ptr, loc, rope, DIM ** -.5).clone()
        original_reference = (original_out, official.partial.clone(), official.lse.clone())
        common.check_finite(original_out, "Original VQ output")
        torch.cuda.synchronize()
        started = time.monotonic()
        children_buffers, direct_buffers, dense, encoding = {}, {}, {}, {}
        for kind in ("k", "v"):
            key = f"{kind}/loop{loop}"
            actual = raw[kind][loop].reshape(BATCH, LENGTH, HEADS, DIM)
            ids = getattr(pool, kind + "_indices")[8:].reshape(BATCH, LENGTH, HEADS, 32)
            coded_actual, coded_ids = actual[:, 8:LENGTH - 64], ids[:, 8:LENGTH - 64]
            children = (codec.select_k(coded_actual, coded_ids, learned[key], rope[8:LENGTH - 64]) if kind == "k"
                        else codec.select_v(coded_actual, coded_ids, learned[key]))
            reconstructed, stats = codec.packed_decode(children, coded_ids, learned[key], coded_actual.shape)
            child_codes = codec.child_layout(children, coded_actual.shape)
            packed = child_codes[..., ::2] | (child_codes[..., 1::2] << 4)
            held_hash = hashlib.sha256(packed[8:].contiguous().cpu().numpy().tobytes()).hexdigest()
            if held_hash != held_hashes[(kind, loop)]:
                raise AssertionError("Selected held-out child bytes differ from completed C06")
            tokens = torch.zeros(BATCH, LENGTH, HEADS, 16, device=q.device, dtype=torch.uint8)
            tokens[:, 8:LENGTH - 64] = packed
            slots = torch.zeros(pool.hp_global_offset, HEADS, 16, device=q.device, dtype=torch.uint8)
            slots[8:] = tokens.reshape(-1, HEADS, 16)
            children_buffers[kind] = page_pack(slots, layout=2)
            if not torch.equal(page_unpack(children_buffers[kind], layout=2), slots):
                raise AssertionError("C08 child payload page2 roundtrip failed")
            encoding[kind] = {**stats, "heldout_c06_bytes": "bit_exact", "footprint": footprint(coded_ids, children)}
            if args.include_c09:
                from compact_conditional_probe import direct_footprint
                gg = torch.arange(256, device=q.device)[:, None]
                direct_ids = maps[key][gg, codec.parent_rows(coded_ids).long(), children.long()]
                counts = torch.tensor(census["tables"][key]["group_unique_counts"], device=q.device)[:, None]
                if not bool(((direct_ids >= 0) & (direct_ids < counts)).all()):
                    raise AssertionError("C09 direct ID exceeds compact group bounds")
                layout_ids = codec.child_layout(direct_ids, coded_actual.shape)
                id_tokens = torch.zeros(BATCH, LENGTH, HEADS, 32, device=q.device, dtype=torch.int16)
                id_tokens[:, 8:LENGTH - 64] = layout_ids
                id_slots = torch.zeros(pool.hp_global_offset, HEADS, 32, device=q.device, dtype=torch.int16)
                id_slots[8:] = id_tokens.reshape(-1, HEADS, 32)
                direct_buffers[kind] = page_pack(id_slots, layout=2)
                unpacked = page_unpack(direct_buffers[kind], layout=2)
                if not torch.equal(unpacked, id_slots):
                    raise AssertionError("C09 direct-ID page2 roundtrip failed")
                actual_ids = unpacked[8:].reshape(BATCH, LENGTH, HEADS, 32)[:, 8:LENGTH - 64]
                decoded = common.ungroup_rows(compact[key][gg, codec.parent_rows(actual_ids).long()], coded_actual.shape)
                bit_check = assert_exact(decoded, reconstructed, "C09 actual page vectors vs C08")
                encoding[kind]["compact"] = {"vectors_exact_c08": bit_check,
                    "footprint": direct_footprint(direct_ids, census["tables"][key]["pitch"])}
            value = actual.float().clone()
            value[:, 8:LENGTH - 64] = reconstructed.float()
            served = common.rotate(value, rope) if kind == "k" else value.bfloat16()
            dense[kind] = torch.zeros_like(current_k)
            dense[kind][loc.long()] = served.reshape(-1, HEADS, DIM)
            hp = loc >= pool.hp_global_offset
            assert_exact(dense[kind][loc[hp].long()], (current_k if kind == "k" else current_v)[loc[hp].long()], "HP unchanged")
        torch.cuda.synchronize()
        setup_seconds = time.monotonic() - started
        expected = reference.oracle(q, dense["k"], dense["v"], ptr, loc)
        expected_partial, expected_lse, new_partition = partition_oracle(q, dense["k"], dense["v"], loc, _split_policy)
        if new_partition != partition:
            raise AssertionError("Codec changed split policy")
        calls, checks, outputs = {}, {}, {}
        for arm in base:
            functions, partial, lse = make_calls(arm, q, loop, children_buffers, direct_buffers)
            partial.fill_(float("nan")); lse.fill_(float("nan"))
            got = functions[0]()
            first = (got.clone(), partial.clone(), lse.clone())
            if arm == "original_vq":
                ref = original_reference
                valid = torch.isfinite(ref[2])
                checks[arm] = {"exact_official_output": assert_exact(got, ref[0], "Official output"),
                    "exact_official_lse": assert_exact(lse, ref[2], "Official LSE"),
                    "exact_official_valid_partial": assert_exact(partial[valid], ref[1][valid], "Official live partial")}
            else:
                oracle = current_oracle if arm == "current_int4" else expected
                po = current_partial if arm == "current_int4" else expected_partial
                lo = current_lse if arm == "current_int4" else expected_lse
                torch.testing.assert_close(got, oracle, atol=.002, rtol=.01)
                torch.testing.assert_close(partial, po, atol=.002, rtol=.01)
                torch.testing.assert_close(lse, lo, atol=2e-5, rtol=2e-5)
                checks[arm] = {"output_oracle": reference.metrics(got, oracle), "partial_oracle": reference.metrics(partial, po)}
                ref = current_reference if arm == "current_int4" else outputs.get("conditional_consume256")
                if ref is not None:
                    checks[arm]["exact_reference"] = {label: assert_exact(x, y, arm + label)
                        for label, x, y in zip(("output", "partial", "lse"), first, ref)}
            last = functions[-1]()
            last_partial, first_partial = partial, first[1]
            if arm == "original_vq":
                valid = torch.isfinite(first[2])
                last_partial, first_partial = partial[valid], first[1][valid]
            checks[arm]["last_core_exact_first_core"] = {
                "output": assert_exact(last, first[0], arm + "last-core output"),
                "partial": assert_exact(last_partial, first_partial, arm + "last-core partial"),
                "lse": assert_exact(lse, first[2], arm + "last-core LSE")}
            outputs[arm], calls[arm] = first, functions
        teacher_k = common.rotate(raw["k"][loop].reshape(BATCH, LENGTH, HEADS, DIM), rope)
        teacher_v = raw["v"][loop].reshape(BATCH, LENGTH, HEADS, DIM).bfloat16()
        scores = torch.einsum("bhd,bnhd->bhn", q.float(), teacher_k.float()) / math.sqrt(DIM)
        probabilities = scores.log_softmax(-1).exp()
        teacher_out = torch.einsum("bhn,bnhd->bhd", probabilities, teacher_v.float()).bfloat16()
        rmse = {name: float((values[0][8:].float() - teacher_out[8:].float()).square().mean().sqrt())
                for name, values in outputs.items()}
        actual_quality = {name: {"output_rmse_bf16": rmse[name],
            "A_output_proxy_vs_actual_original_vq": rmse[name] < rmse["original_vq"],
            "B_output_only_proxy_vs_actual_int4": rmse[name] <= rmse["current_int4"],
            "ratio_vs_original_vq": rmse[name] / rmse["original_vq"],
            "ratio_vs_current_int4": rmse[name] / rmse["current_int4"]}
            for name in base if name not in ("current_int4", "original_vq")}
        result["cases"].append({"loop": loop, "partition": partition, "correctness": checks,
            "encoding": encoding, "untimed_encoding_validation_seconds": setup_seconds,
            "actual_reader_heldout_quality": actual_quality, "actual_output_rmse_bf16": rmse})
        loop_calls.append(calls)
        result["memory_samples"].append(memory_sample(f"loop{loop}_verified"))
        persist(f"loop{loop}_correctness_passed")

    def protocol(cores):
        order = sequence_order(cores)
        sequences = {}
        for arm in base:
            functions = tuple(loop_calls[loop][arm][core] for loop, core in order)
            def sequence(functions=functions):
                out = None
                for function in functions:
                    out = function()
                return out
            sequences[arm] = sequence
        timing = reference.paired(sequences, args.repeats, 1)
        denominator = len(order)
        original_ms = timing["original_vq"]["median_ms"]
        return {"order_loop_core": order, "attentions_per_sequence": denominator,
            "graph_inner": 1, "raw_sequence_timing": timing,
            "per_attention_median_ms": {name: item["median_ms"] / denominator for name, item in timing.items()},
            "overhead_vs_original_vq": {name: item["median_ms"] / original_ms - 1 for name, item in timing.items()},
            "within_three_percent_reader_latency": {name: item["median_ms"] <= 1.03 * original_ms for name, item in timing.items()}}
    result["warm_four_loop"] = protocol(1)
    result["memory_samples"].append(memory_sample("warm_complete"))
    persist("warm_four_loop_complete")
    result["stress_48_core"] = protocol(CORES)
    result["memory_samples"].append(memory_sample("stress_complete"))
    result["observed_table_address_sectors"] = {
        "conditional_warm_bytes": sum(case["encoding"][kind]["footprint"]["sector_address_bytes"]
            for case in result["cases"] for kind in ("k", "v")),
        "note": "Distinct32-byte entry-address sectors, not cache misses or measured traffic; stress replicates addresses48times"}
    result["observed_table_address_sectors"]["conditional_stress_bytes"] = CORES * result["observed_table_address_sectors"]["conditional_warm_bytes"]
    if args.include_c09:
        warm = sum(case["encoding"][kind]["compact"]["footprint"]["sector_address_bytes"]
            for case in result["cases"] for kind in ("k", "v"))
        result["observed_table_address_sectors"].update({"compact_warm_bytes": warm, "compact_stress_bytes": CORES * warm})
    print(json.dumps({name: {"per_attention_us": {arm: value * 1000 for arm, value in result[name]["per_attention_median_ms"].items()},
        "overhead_vs_original_vq": result[name]["overhead_vs_original_vq"]} for name in ("warm_four_loop", "stress_48_core")}), flush=True)
    persist("stress_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "book", "original-book", "tables", "quality-json", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--include-c09", action="store_true")
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--loc-bits", type=int, choices=[32, 64], default=64)
    parser.add_argument("--wall-seconds", type=int, default=2400)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "format": FORMAT, "cases": [], "memory_samples": [],
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "timing_protocol": "Unchanged paired rotating/reversed graphs;inner1 warm4 versus stress192;10replays/sample;no eviction",
        "limitations": ["Replicated layer23 tables at48independent core addresses;not48layer accuracy or full-model throughput",
            "KV/HP/Q payloads are reused across cores;weights/MLP/other-layer distributions and cache traffic are absent",
            "All table replicas coexist for every arm;timing includes every attention but excludes allocation/encoding setup",
            "Original metadata refreshed once before both measurements;timings exclude once-per-forward refresh as C08 does",
            "C06 passes A and fails B;C09 exact reindexing cannot restore INT4 fidelity",
            "All16requests enter timing;reported actual-reader quality uses unchanged heldout8..15 and C06 teacher arithmetic",
            "Warm4 and stress192 both useinner1;do not splice absolute timings with C08inner32 without this distinction",
            "Table sector-address counts are address sets,not hardware cache residency/miss/traffic counters",
            "16GiB cap includes process memory samples;PyTorch allocator is capped at14GiB;no service codec or planner integration"]}
    def persist(stage):
        result["stage"], result["elapsed_seconds"] = stage, time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        common.atomic_json(args.output, result)
    def alarm(signum, frame):
        raise TimeoutError(f"C10 wall budget exceeded: {args.wall_seconds}s")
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
