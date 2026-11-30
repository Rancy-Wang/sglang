# SPDX-License-Identifier: Apache-2.0
"""C09: exact C08 table reindexing with direct uint16/group4 IDs.

All C08 arithmetic and fitted vectors are retained. Conversion, child selection
and remapping are measured setup, excluded from reader timings. This is not
production dispatch, full-model accuracy or an INT4-fidelity claim.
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

import numpy as np
import torch

import offline_rvq_screen as common
import offline_conditional_screen as codec
from lowbit_kernel_probe import exact, partition_oracle


HERE = Path(__file__).resolve().parent
BATCH, LENGTH, HEADS, DIM, SPLITS = 16, 2048, 8, 128, 32


from conditional_kernel_probe import footprint

FORMAT = "loopvq-c09-c06-exact-bitunique-u16-g4-k544-v512-v1"


def canonicalize_words(words):
    """Pure NumPy raw-word deduplication, canonical order = first occurrence."""
    if words.dtype != np.uint16 or words.ndim != 2 or words.shape[1] != 4:
        raise ValueError("Expected raw uint16[:,4] records")
    unique, first, inverse = np.unique(words, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    old_to_new = np.empty(len(order), dtype=np.uint16)
    old_to_new[order] = np.arange(len(order), dtype=np.uint16)
    canonical, mapping = unique[order], old_to_new[inverse]
    if not np.array_equal(canonical[mapping], words):
        raise AssertionError("All-entry raw-bit reconstruction failed")
    return canonical, mapping


def compact_tables_cpu(tables, persist_row):
    started = time.monotonic()
    signed_probe = np.array([[0, 0, 0, 0], [32768, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint16)
    signed_unique, signed_map = canonicalize_words(signed_probe)
    if len(signed_unique) != 2 or signed_map.tolist() != [0, 1, 0]:
        raise AssertionError("Signed zeros lost bit identity")
    compact, mappings, summaries = {}, {}, {}
    for key in sorted(tables):
        table = tables[key]
        if table.shape != (256, 256, 16, 4) or table.dtype != torch.bfloat16 or not torch.isfinite(table).all():
            raise AssertionError(f"Invalid C06 table: {key}")
        pitch = 544 if key.startswith("k/") else 512
        source = table.contiguous().view(torch.int16).numpy().view(np.uint16).reshape(256, 4096, 4)
        packed = np.zeros((256, pitch, 4), dtype=np.uint16)
        mapping = np.empty((256, 256, 16), dtype=np.uint16)
        counts = []
        tight_digest = hashlib.sha256()
        for group, words in enumerate(source):
            unique, inverse = canonicalize_words(words)
            count = len(unique)
            if count > pitch:
                raise AssertionError(f"Predeclared pitch exceeded: {key} group{group} {count}>{pitch}")
            packed[group, :count] = unique
            mapping[group] = inverse.reshape(256, 16)
            counts.append(count)
            tight_digest.update(np.asarray([count], dtype="<u4").tobytes())
            tight_digest.update(unique.astype("<u2", copy=False).tobytes())
        compact[key] = torch.from_numpy(packed.view(np.int16)).view(torch.bfloat16)
        mappings[key] = torch.from_numpy(mapping.view(np.int16))
        summaries[key] = {"group_unique_counts": counts, "total_unique_vectors": sum(counts),
            "min_unique": min(counts), "max_unique": max(counts),
            "unique_quantiles": np.quantile(counts, [0, .5, .9, .99, 1]).tolist(),
            "pitch": pitch, "tight_vector_bytes": sum(counts) * 8,
            "uniform_table_bytes": packed.nbytes, "map_bytes": mapping.nbytes,
            "all_source_vector_entries_bit_exact": source.shape[0] * source.shape[1],
            "negative_zero_word_count": int(np.count_nonzero(source == 32768)),
            "compact_padded_bits_sha256": hashlib.sha256(packed.astype("<u2", copy=False).tobytes()).hexdigest(),
            "compact_tight_count_prefixed_sha256": tight_digest.hexdigest(),
            "mapping_u16_sha256": hashlib.sha256(mapping.astype("<u2", copy=False).tobytes()).hexdigest()}
        persist_row(key, summaries[key])
    summary = {"algorithm": "Per-HG raw-u16-row NumPy unique reordered by first occurrence; no cross-group sharing",
        "format": FORMAT, "signed_zero_synthetic_check": "bit_exact", "tables": summaries,
        "all_entries_bit_exact": sum(x["all_source_vector_entries_bit_exact"] for x in summaries.values()),
        "source_table_bytes": 64 << 20,
        "compact_uniform_table_bytes": sum(x["uniform_table_bytes"] for x in summaries.values()),
        "tight_vector_bytes": sum(x["tight_vector_bytes"] for x in summaries.values()),
        "optional_variable_offsets_bytes": 8 * 257 * 4,
        "encoder_mapping_bytes": sum(x["map_bytes"] for x in summaries.values()),
        "cpu_conversion_seconds": time.monotonic() - started, "numpy": np.__version__}
    return compact, mappings, summary


def direct_footprint(ids, pitch):
    address = torch.arange(256, device=ids.device)[:, None] * pitch + ids.long()
    entries = torch.unique(address).numel()
    sectors = torch.unique(address // 4).numel()
    return {"unique_vector_entries": entries, "unique_vector_bytes": entries * 8,
        "unique_32byte_address_sectors": sectors, "sector_address_bytes": sectors * 32,
        "allocated_table_bytes": 256 * pitch * 8,
        "interpretation": "Observed compact addresses, not cache misses, traffic or NCU counters"}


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
        raise AssertionError("C09 layer must match C06 tables and quality evidence")
    args.train_requests = list(artifact["arguments"]["train_requests"])
    args.eval_requests = list(artifact["arguments"]["eval_requests"])
    if args.train_requests != list(range(8)) or args.eval_requests != list(range(8, 16)):
        raise AssertionError("C09 only supports the original C06 train0..7/heldout8..15 fixture")
    wanted = {f"{kind}/loop{loop}" for kind in ("k", "v") for loop in range(4)}
    if set(artifact["tables"]) != wanted:
        raise AssertionError("Expected exactly eight kind/loop precomposed tables")
    def progress(key, row):
        result.setdefault("cpu_conversion_progress", {})[key] = row
        persist("cpu_compact_" + key.replace("/", "_"))
    compact_cpu, maps_cpu, census = compact_tables_cpu(artifact["tables"], progress)
    result["cpu_conversion"] = census
    if args.compact_artifact is not None:
        if args.compact_artifact.exists():
            raise FileExistsError(args.compact_artifact)
        args.compact_artifact.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"complete": True, "format": FORMAT, "c06_table_sha256": table_hash,
            "c06_provenance": artifact["provenance"], "tables": compact_cpu, "maps": maps_cpu,
            "cpu_conversion": census}, args.compact_artifact)
        result["compact_artifact"] = {"path": str(args.compact_artifact), "sha256": common.digest(args.compact_artifact)}
    persist("cpu_all_entries_bit_exact")
    sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
    from run_isolated import bootstrap, OLD
    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    from consume_source import prepare as prepare_consume
    from metadata_source import prepare as prepare_metadata
    from combined_source import prepare as prepare_combined
    from conditional_source import PARENTS, prepare as prepare_conditional, source_for
    from compact_conditional_source import prepare as prepare_compact, source_for as compact_source_for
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
    compact = {key: value.cuda() for key, value in compact_cpu.items()}
    maps = {key: value.cuda() for key, value in maps_cpu.items()}
    learned = {}
    for key, table in artifact["tables"].items():
        if table.shape != (256, 256, 16, 4) or table.dtype != torch.bfloat16 or not torch.isfinite(table).all():
            raise AssertionError(f"Invalid BF16 precomposed table: {key}")
        learned[key] = table.contiguous().cuda()
    held_hashes = {(x["kind"], x["loop"]): x["packed_sha256"] for x in quality["packing"]}
    paths = {name: HERE / name for name in ("compact_conditional_probe.py", "compact_conditional_source.py",
        "conditional_kernel_probe.py", "conditional_source.py",
        "offline_conditional_screen.py", "offline_rvq_screen.py", "offline_lut_screen.py", "lowbit_kernel_probe.py",
        "consume_source.py", "metadata_source.py", "combined_source.py", "bfround_source.py", "topology_source.py")}
    for name in ("residual_attention.py", "residual_attention_payload_cuda.py", "residual_context.py",
                 "official_attention.py", "official_quant_cuda.py", "official_hp.py", "official_reduce.py"):
        paths[name] = common.SRC / "kernels/ops/loopvq" / name
    paths["diagnose_paged.py"] = OLD / "diagnose_paged.py"
    result.update({"source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=common.ROOT, text=True).strip(),
        "source_hashes": {name: common.digest(path) for name, path in paths.items()},
        "generated_source_hashes": {**{name: hashlib.sha256(source_for(name).encode()).hexdigest() for name in PARENTS},
            "compact_uint16": hashlib.sha256(compact_source_for().encode()).hexdigest()},
        "table_artifact": {"path": str(args.tables), "sha256": table_hash},
        "quality_json": {"path": str(args.quality_json), "sha256": common.digest(args.quality_json)},
        "quality_gates_from_c06": quality["gates"], "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "policy_capacity": 324, "batch": BATCH, "length": LENGTH, "layer": args.layer,
        "c08_all_four_loop_table_allocation_bytes": 64 << 20, "c08_active_slot_table_allocation_bytes": 16 << 20,
        "c09_all_four_loop_table_allocation_bytes": census["compact_uniform_table_bytes"],
        "c09_active_slot_table_allocation_bytes": census["compact_uniform_table_bytes"] // 4,
        "format_accounting": {"units": "coded KV per token/head/loop; excludes HP, allocator, metadata and table/map storage",
            "c09_stored_bytes": 128, "c09_logical_read_bytes": 128, "c09_total_bits_per_value": 4,
            "c08_stored_bytes": 48, "c08_logical_read_bytes": 96,
            "current_int4_stored_bytes": 160, "current_int4_logical_read_bytes": 208,
            "c09_extra_payload_vs_c08_all_fixture_loops_bytes": 31616 * 8 * 4 * 80,
            "c09_cache_plus_decode_table_delta_vs_c08_bytes": 31616 * 8 * 4 * 80 + census["compact_uniform_table_bytes"] - (64 << 20),
            "encoder_map_residency_separate_bytes": census["encoder_mapping_bytes"],
            "fixture_keeps_all_control_buffers_and_maps": True}})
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
    compact_extension, compact_capacity = prepare_compact(torch.device("cuda"))
    result["actual_capacities"]["compact_uint16"] = compact_capacity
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

    def compact_call(q, loop, kids, vids):
        partial = torch.empty(BATCH, HEADS, SPLITS, DIM, device=q.device)
        lse = torch.empty(BATCH, HEADS, SPLITS, device=q.device)
        kt, vt = compact[f"k/loop{loop}"], compact[f"v/loop{loop}"]
        def call():
            out = torch.empty_like(q)
            compact_extension.residual_cuda(q, kids, vids, kt, vt, page.hp_k[loop], page.hp_v[loop],
                ptr, loc, rope, partial, lse, page.hp_global_offset, DIM ** -.5, -324)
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
        child_buffers, direct_buffers, dense, encoding = {}, {}, {}, {}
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
            # The persisted format is only direct uint16 IDs. Parent/child
            # buffers remain here solely for independently timed C08 controls.
            key = f"{kind}/loop{loop}"
            gg = torch.arange(256, device=q.device)[:, None]
            pp = codec.parent_rows(coded_ids).long()
            direct_ids = maps[key][gg, pp, children.long()]
            counts = torch.tensor(census["tables"][key]["group_unique_counts"], device=q.device)[:, None]
            if not bool(((direct_ids >= 0) & (direct_ids < counts)).all()):
                raise AssertionError("Direct ID exceeds its group unique-count bound")
            layout_ids = codec.child_layout(direct_ids, coded_actual.shape)
            token_ids = torch.zeros(BATCH, LENGTH, HEADS, 32, device=q.device, dtype=torch.int16)
            token_ids[:, 8:LENGTH - 64] = layout_ids
            id_slots = torch.zeros(pool.hp_global_offset, HEADS, 32, device=q.device, dtype=torch.int16)
            id_slots[8:] = token_ids.reshape(-1, HEADS, 32)
            direct_buffers[kind] = page_pack(id_slots, layout=2)
            unpacked = page_unpack(direct_buffers[kind], layout=2)
            if not torch.equal(unpacked, id_slots):
                raise AssertionError("Direct uint16 ID page2 roundtrip failed")
            actual_ids = unpacked[8:].reshape(BATCH, LENGTH, HEADS, 32)[:, 8:LENGTH - 64]
            decoded_rows = compact[key][gg, codec.parent_rows(actual_ids).long()]
            decoded = common.ungroup_rows(decoded_rows, coded_actual.shape)
            bit_check = exact(decoded, reconstructed)
            if bit_check["mismatched_elements"]:
                raise AssertionError("Actual compact page payload differs from C08 BF16 vectors")
            samples = layout_ids.reshape(-1, 32)[[0, layout_ids.numel() // 64, layout_ids.numel() // 32 - 1]].cpu().numpy()
            for row in samples:
                byte_reference = b"".join(int(x).to_bytes(2, "little") for x in row)
                if byte_reference != row.astype("<i2", copy=False).tobytes():
                    raise AssertionError("uint16 packed bytes differ from independent integer packing")
            compact_stats = {"page2_roundtrip": "bit_exact", "decoded_vectors_exact_c08": bit_check,
                "backing_dtype": "torch.int16, nonnegative IDs interpreted as uint16 by CUDA",
                "heldout_direct_ids_sha256": hashlib.sha256(layout_ids[8:].contiguous().cpu().numpy().tobytes()).hexdigest(),
                "python_integer_pack_rows": len(samples),
                "footprint": direct_footprint(direct_ids, census["tables"][key]["pitch"])}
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
                              "footprint": footprint(coded_ids, children), "compact": compact_stats}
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
        fn, partial, lse = compact_call(q, loop, direct_buffers["k"], direct_buffers["v"])
        partial.fill_(float("nan")); lse.fill_(float("nan"))
        got = fn()
        torch.testing.assert_close(got, expected, atol=.002, rtol=.01)
        torch.testing.assert_close(partial, partial_oracle, atol=.002, rtol=.01)
        torch.testing.assert_close(lse, lse_oracle, atol=2e-5, rtol=2e-5)
        comparison = {label: exact(x, y) for label, x, y in zip(("output", "partial", "lse"),
            (got, partial, lse), outputs["conditional_consume256"])}
        if any(item["mismatched_elements"] for item in comparison.values()):
            raise AssertionError("C09 output/partial/LSE changed C08 numerical contract")
        outputs["compact_uint16"] = got.clone(), partial.clone(), lse.clone()
        checks["compact_uint16"] = {"output": reference.metrics(got, expected),
            "partial": reference.metrics(partial, partial_oracle), "exact_c08_consume256": comparison}
        calls["compact_uint16"] = fn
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
            for name in ("conditional_consume256", "conditional_loc_only", "compact_uint16")}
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
        "compact_allocated_table_bytes": census["compact_uniform_table_bytes"],
        "compact_observed_sector_address_bytes": sum(case["encoding"][kind]["compact"]["footprint"]["sector_address_bytes"]
            for case in result["cases"] for kind in ("k", "v")),
        "conditional_observed_sector_address_bytes": sum(
            case["encoding"][kind]["footprint"]["sector_address_bytes"] for case in result["cases"] for kind in ("k", "v")),
        "working_set_note": "Allocated64MiB is not the same as the observed address footprint or measured cache residency"}
    torch.cuda.synchronize()
    persist("four_loop_rotation_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "book", "original-book", "tables", "quality-json", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--compact-artifact", type=Path, help="Optional new exact compact table+encoder map artifact")
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--loc-bits", type=int, choices=[32, 64], default=64)
    parser.add_argument("--wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "format": FORMAT, "cases": [],
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "timing_protocol": "Paired rotating/reversed CUDA graphs;32 launches/graph;hot individual slots then loop0..3 sequence",
        "limitations": ["Task-only B16/N2048 single-layer reader;no production fallback/cache planner/service integration",
            "Existing C06 codec passes A and fails B on held-out final-query attention;not model accuracy",
            "All16 real requests enter timing/correctness;actual reader quality separately uses held-out8..15",
            "Conversion/encoding/remapping/validation are measured setup, excluded from reader replay",
            "Direct uint16 codec has4 total bits/value, not1 residual bit/value",
            "Exact reindexing preserves failed B criterion;it does not improve C06 quality",
            "K544/V512 compact pitches are verified for layer23 only",
            "Fixture retains old control tables/buffers plus maps;peak allocation is not deployable codec memory",
            "Original slot23 timing excludes once-per-forward metadata refresh",
            "Four-loop allocated64MiB is not a claim of64MiB actual cache working set or full-model behavior"]}
    def persist(stage):
        result["stage"], result["elapsed_seconds"] = stage, time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        common.atomic_json(args.output, result)
    def alarm(signum, frame):
        raise TimeoutError(f"C09 wall budget exceeded: {args.wall_seconds}s")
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
