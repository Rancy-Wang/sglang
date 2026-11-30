# SPDX-License-Identifier: Apache-2.0
"""C05 task-only B16/N2048/four-loop reader test; no production codec dispatch.

Independent C04 packing and materialization are setup work, excluded from the
reader timer. New V buffers are passed directly to their dedicated extension;
the unchanged production pool/readers remain K4/V4 controls throughout.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BATCH, LENGTH, HEADS, DIM, SPLITS = 16, 2048, 8, 128, 32


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        raise AssertionError("Bit-pattern comparison requires matching tensors")
    bits = torch.int16 if left.dtype == torch.bfloat16 else torch.int32
    mismatches = int((left.contiguous().view(bits) != right.contiguous().view(bits)).sum())
    return {"mismatched_elements": mismatches, "elements": left.numel()}


def partition_oracle(q, k, v, loc, split_policy):
    """Independent FP32 materialized per-partition output and LSE reference."""
    kk = k[loc.long()].reshape(BATCH, LENGTH, HEADS, DIM)
    vv = v[loc.long()].reshape_as(kk)
    score = torch.einsum("bhd,bnhd->bhn", q.float(), kk.float()) / math.sqrt(DIM)
    chunks = (LENGTH + 1023) // 1024
    requested = split_policy(BATCH, chunks)
    active = min(SPLITS, max(chunks, min(requested, max(1, (LENGTH + 63) // 64))))
    per = (LENGTH + active - 1) // active
    partial = torch.zeros(BATCH, HEADS, SPLITS, DIM, device=q.device, dtype=torch.float32)
    lse = torch.full((BATCH, HEADS, SPLITS), -float("inf"), device=q.device)
    for split in range(SPLITS):
        begin, end = split * per, min(LENGTH, (split + 1) * per)
        if begin >= end:
            continue
        logits = score[..., begin:end]
        partial[:, :, split] = torch.einsum(
            "bhn,bnhd->bhd", logits.softmax(-1), vv[:, begin:end].float())
        lse[:, :, split] = torch.logsumexp(logits, -1)
    return partial, lse, {"requested": requested, "active": active, "per": per}


def run(args, result, persist):
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
    from run_isolated import bootstrap, OLD
    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    from consume_source import prepare as prepare_consume
    from metadata_source import prepare as prepare_metadata
    from lowbit_source import VARIANTS, prepare as prepare_lowbit, source_for
    from offline_lowbit_screen import quantize, accounting
    from sglang.kernels.ops.loopvq.residual_attention import ResidualAttention
    from sglang.kernels.ops.loopvq.residual_attention_paged_cuda import page_pack, page_unpack
    from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _split_policy
    from sglang.kernels.ops.loopvq.official_attention import OfficialAttention
    from sglang.kernels.ops.loopvq.official_reduce import official_reduce

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    manifest_path = args.snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["length"] != LENGTH or manifest["full_loops"] != 4:
        raise ValueError("C05 only integrates the full B16/N2048/four-loop capture")
    entries = sorted((x for x in manifest["files"] if x["layer"] == args.layer),
                     key=lambda x: x["request"])[:BATCH]
    if len(entries) != BATCH or len({x["request"] for x in entries}) != BATCH:
        raise ValueError("C05 requires16 distinct captured requests, with no replication")
    rows, token_hashes = [], []
    for item in entries:
        path = args.snapshot / item["path"]
        if digest(path) != item["sha256"]:
            raise AssertionError(f"Snapshot hash mismatch: {path}")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if any(row[k].shape != (4, LENGTH, HEADS, DIM) for k in ("k", "v")) or row["q"].shape != (4, HEADS, DIM):
            raise ValueError("Unexpected captured geometry")
        token_hashes.append(hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest())
        rows.append(row)
    if len(set(token_hashes)) != BATCH:
        raise AssertionError("C05 input prompts are not distinct")
    tables, original_tables, hashes = {}, {}, {"residual": {}, "original": {}}
    h0 = manifest["tp_rank"] * HEADS
    for label, book, target in (("residual", args.book, tables), ("original", args.original_book, original_tables)):
        for kind, filename in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
            path = book / filename
            hashes[label][filename] = digest(path)
            if label == "residual" and hashes[label][filename] != manifest["book_hashes"][filename]:
                raise AssertionError(f"Manifest-matched residual book required: {path}")
            blob = torch.load(path, map_location="cpu", weights_only=True)
            target[kind] = reference.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, DIM)[
                args.layer, h0:h0 + HEADS].contiguous()
            del blob
    if hashes["residual"] == hashes["original"]:
        raise AssertionError("Actual original VQ requires its separate original-trained book")
    rope_path = args.snapshot / "rope.pt"
    rope = torch.load(rope_path, map_location="cpu", weights_only=True).cuda()
    if rope.shape != (LENGTH, DIM) or rope.dtype != torch.float32:
        raise ValueError("Expected complete FP32 NeoX RoPE table")
    source_paths = {name: HERE / name for name in (
        "lowbit_kernel_probe.py", "lowbit_source.py", "consume_source.py", "metadata_source.py",
        "topology_source.py", "offline_lowbit_screen.py", "offline_lut_screen.py", "offline_rvq_screen.py")}
    payload_root = ROOT / "python/sglang/kernels/ops/loopvq"
    source_paths.update({name: payload_root / name for name in (
        "residual_attention.py", "residual_attention_payload_cuda.py", "residual_context.py",
        "official_attention.py", "official_quant_cuda.py", "official_hp.py", "official_reduce.py")})
    source_paths["diagnose_paged.py"] = OLD / "diagnose_paged.py"
    result.update({"source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_hashes": {name: digest(path) for name, path in source_paths.items()},
        "generated_source_hashes": {variant: hashlib.sha256(source_for(variant, args.parent).encode()).hexdigest()
                                    for variant in args.variants},
        "manifest": manifest, "manifest_sha256": digest(manifest_path), "input_files": entries,
        "input_ids_sha256": token_hashes, "book_hashes": hashes, "rope_sha256": digest(rope_path),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "batch": BATCH, "length": LENGTH, "layer": args.layer, "loc_bits": args.loc_bits,
        "candidate_parent": args.parent, "policy_capacity": 324,
        "accounting": {variant: accounting((4, 32), VARIANTS[variant]) for variant in args.variants}})
    persist("inputs_verified")
    pool, raw, queries, ptr, loc = reference.make_pool(rows, tables)
    page, _, _, _, _ = reference.make_pool(rows, tables, paged=2)
    loc = loc.long() if args.loc_bits == 64 else loc
    if not torch.equal(ptr[1:] - ptr[:-1], torch.full_like(ptr[:-1], LENGTH)):
        raise AssertionError("C05 only integrates equal N2048 requests")
    # Both fixtures are genuine unchanged K4/V4 pools. New V buffers never
    # replace their attributes and never enter ResidualAttention dispatch.
    for kind in ("k", "v"):
        if not torch.equal(page_unpack(getattr(page, kind + "_indices"), layout=2), getattr(pool, kind + "_indices")):
            raise AssertionError("Parent-index page layout mismatch")
        for name in ("residual", "residual_scale"):
            for loop in range(4):
                if not torch.equal(page_unpack(getattr(page, kind + "_" + name)[loop], layout=2),
                                   getattr(pool, kind + "_" + name)[loop]):
                    raise AssertionError("Existing INT4 page layout mismatch")
    original_pool, _, original_q, original_ptr, original_loc = reference.make_pool(rows, original_tables)
    if not (torch.equal(queries, original_q) and torch.equal(ptr, original_ptr) and torch.equal(loc.long(), original_loc.long())):
        raise AssertionError("Original-VQ fixture changed Q or HP/coded locations")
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
               for name in ("current_int4", "f02_int4", "f05_loc_int4")}
    if not all(reader.use_payload(BATCH) for reader in readers.values()):
        raise AssertionError("C05 requires the existing production payload regime")
    consume, ccap = prepare_consume(torch.device("cuda"), threads=256)
    metadata, mcap = prepare_metadata(torch.device("cuda"), "loc_only")
    for name, ext in (("f02_int4", consume), ("f05_loc_int4", metadata)):
        readers[name].payload_extension, readers[name].payload_capacity = ext, 324
    extensions = {variant: prepare_lowbit(torch.device("cuda"), variant, parent=args.parent)
                  for variant in args.variants}
    result["actual_capacities"] = {"current_int4": readers["current_int4"].payload_capacity,
        "f02_int4": ccap, "f05_loc_int4": mcap, **{name: pair[1] for name, pair in extensions.items()}}
    persist("fixtures_and_extensions_ready")

    def direct_call(extension, q, loop, packed_v, scales_v):
        partial = torch.empty(BATCH, HEADS, SPLITS, DIM, device=q.device, dtype=torch.float32)
        lse = torch.empty(BATCH, HEADS, SPLITS, device=q.device, dtype=torch.float32)
        def call():
            out = torch.empty_like(q)
            extension.residual_cuda(q, page.k_indices, page.v_indices,
                page.k_book.cb16[loop], page.v_book.cb16[loop],
                page.k_residual[loop], packed_v, page.k_residual_scale[loop], scales_v,
                page.hp_k[loop], page.hp_v[loop], ptr, loc, rope, partial, lse,
                page.hp_global_offset, DIM**-.5, -324)
            return official_reduce(partial, lse, out)
        return call, partial, lse

    for loop in range(4):
        q = queries[loop]
        k, v = reference.materialize(pool, raw, loop, rope, loc, LENGTH)
        expected = reference.oracle(q, k, v, ptr, loc)
        expected_partial, expected_lse, partition = partition_oracle(q, k, v, loc, _split_policy)
        calls, checks, control_outputs, setup = {}, {}, {}, {}
        for name, reader in readers.items():
            fn = lambda reader=reader, q=q, loop=loop: reader.forward(q, loop, ptr, loc, rope, DIM**-.5)
            reader.partial.fill_(float("nan")); reader.lse.fill_(float("nan"))
            got = fn()
            torch.testing.assert_close(got, expected, atol=.002, rtol=.01)
            torch.testing.assert_close(reader.partial, expected_partial, atol=.002, rtol=.01)
            torch.testing.assert_close(reader.lse, expected_lse, atol=2e-5, rtol=2e-5)
            control_outputs[name] = (got.clone(), reader.partial.clone(), reader.lse.clone())
            checks[name] = {"output": reference.metrics(got, expected), "partial": reference.metrics(reader.partial, expected_partial)}
            calls[name] = fn
        for name in ("f02_int4", "f05_loc_int4"):
            checks[name]["exact_current"] = {label: exact(x, y) for label, x, y in zip(
                ("output", "partial", "lse"), control_outputs[name], control_outputs["current_int4"])}
            if any(x["mismatched_elements"] for x in checks[name]["exact_current"].values()):
                raise AssertionError(f"INT4 control {name} changed numerics")
        actual = raw["v"][loop].reshape(BATCH, LENGTH, HEADS, DIM)
        base = reference.centers(pool.v_indices[8:], pool.v_book.cb16[loop]).reshape_as(actual)
        _, old_packed, old_scales, _ = quantize(actual, base, 4, 32)
        if not (torch.equal(old_packed.reshape_as(pool.v_residual[loop, 8:]), pool.v_residual[loop, 8:])
                and torch.equal(old_scales.reshape_as(pool.v_residual_scale[loop, 8:]), pool.v_residual_scale[loop, 8:])):
            raise AssertionError("C04 quantizer does not reproduce the production INT4 control")
        for variant, (extension, _) in extensions.items():
            torch.cuda.synchronize()
            started = time.monotonic()
            bits, group = VARIANTS[variant]
            value, packed, scales, pack_stats = quantize(actual, base, bits, group)
            width, scale_count = DIM * bits // 8, DIM // group
            token_packed = torch.zeros(pool.hp_global_offset, HEADS, width, device=q.device, dtype=torch.uint8)
            token_scales = torch.full((pool.hp_global_offset, HEADS, scale_count), torch.finfo(torch.float16).tiny,
                                      device=q.device, dtype=torch.float16)
            token_packed[8:] = packed.reshape(-1, HEADS, width)
            token_scales[8:] = scales.reshape(-1, HEADS, scale_count)
            page_packed, page_scales = page_pack(token_packed, layout=2), page_pack(token_scales, layout=2)
            if not (torch.equal(page_unpack(page_packed, layout=2), token_packed)
                    and torch.equal(page_unpack(page_scales, layout=2), token_scales)):
                raise AssertionError("New-codec page8 roundtrip failed")
            value[:, :8] = actual[:, :8].float()
            value[:, -64:] = actual[:, -64:].float()
            materialized_v = torch.zeros_like(v)
            materialized_v[loc.long()] = value.bfloat16().reshape(-1, HEADS, DIM)
            hp = loc >= pool.hp_global_offset
            if not torch.equal(materialized_v[loc[hp].long()], v[loc[hp].long()]):
                raise AssertionError("C05 changed HP values")
            oracle = reference.oracle(q, k, materialized_v, ptr, loc)
            partial_oracle, lse_oracle, new_partition = partition_oracle(q, k, materialized_v, loc, _split_policy)
            if new_partition != partition or not torch.equal(lse_oracle, expected_lse):
                raise AssertionError("Changing only V changed the native QK/LSE reference")
            fn, partial, lse = direct_call(extension, q, loop, page_packed, page_scales)
            partial.fill_(float("nan")); lse.fill_(float("nan"))
            got = fn()
            torch.testing.assert_close(got, oracle, atol=.002, rtol=.01)
            torch.testing.assert_close(partial, partial_oracle, atol=.002, rtol=.01)
            torch.testing.assert_close(lse, expected_lse, atol=2e-5, rtol=2e-5)
            lse_exact = exact(lse, control_outputs["current_int4"][2])
            if lse_exact["mismatched_elements"]:
                raise AssertionError(f"{variant} changed K4/QK/softmax LSE")
            checks[variant] = {"output": reference.metrics(got, oracle),
                "partial": reference.metrics(partial, partial_oracle), "exact_current_lse": lse_exact,
                "packing": pack_stats, "page_roundtrip": "bit_exact", "hp_unchanged": True}
            calls[variant] = fn
            torch.cuda.synchronize()
            setup[variant] = time.monotonic() - started
        raw_k, raw_v = reference.materialize(pool, raw, loop, rope, loc, LENGTH, original=True)
        raw_output = reference.oracle(q, raw_k, raw_v, ptr, loc)
        original_fn = lambda q=q, loop=loop: official.forward(q, args.layer + loop * 48, ptr, loc, rope, DIM**-.5)
        original_output = original_fn()
        if not torch.isfinite(original_output).all():
            raise AssertionError("Original-VQ control is nonfinite")
        calls["original_vq"] = original_fn
        checks["original_vq"] = {"finite": True, "quality_vs_raw_bf16": reference.metrics(original_output, raw_output),
            "reference": "unchanged actual original-trained FP16 OfficialAttention; distinct codec/math"}
        record = {"loop": loop, "partition": partition, "correctness": checks,
                  "untimed_setup_and_validation_seconds": setup}
        result["cases"].append(record)
        persist(f"loop{loop}_correctness_passed")
        record["timing"] = reference.paired(calls, args.repeats, 32)
        original_ms = record["timing"]["original_vq"]["median_ms"]
        parent_name = "f05_loc_int4" if args.parent == "loc_only" else "f02_int4"
        parent_ms = record["timing"][parent_name]["median_ms"]
        record["latency_ratios"] = {variant: {
            "overhead_vs_original_vq": record["timing"][variant]["median_ms"] / original_ms - 1,
            "change_vs_same_int4_parent": record["timing"][variant]["median_ms"] / parent_ms - 1}
            for variant in args.variants}
        persist(f"loop{loop}_timing_complete")
        print(json.dumps({"loop": loop, "timing_us": {name: x["median_ms"] * 1000 for name, x in record["timing"].items()},
                          "latency_ratios": record["latency_ratios"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--original-book", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--parent", choices=["consume256", "loc_only"], default="loc_only")
    parser.add_argument("--variants", nargs="+", choices=["v2g32", "v2g16", "v3g32"], default=["v2g32", "v2g16", "v3g32"])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--loc-bits", type=int, choices=[32, 64], default=64)
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants):
        parser.error("Variants must be unique")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "cases": [],
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "timing_protocol": "Rotating/reversed paired CUDA graphs;32 launches/graph;default30 samples;setup/JIT excluded",
        "limitations": ["Only B16/N2048/H8/D128/four-loop task-local direct launches;no production mixed-codec dispatch",
            "Actual encoder/flush, fallback readers, memory planner and full service are not integrated or timed",
            "Single-layer hot graph replay is not a service result",
            "All16 captured requests serve timing/correctness;C04 held-out quality gates remain the quality evidence",
            "Original slot23 timing excludes once-per-forward metadata refresh;full service must include it",
            "Low-bit V passes original-VQ output proxy A and fails current-INT4 retention B in C04"]}
    def persist(stage):
        result["stage"], result["elapsed_seconds"] = stage, time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)
    try:
        with torch.inference_mode():
            run(args, result, persist)
        result["status"], result["passed"] = "complete", True
        persist("complete")
    except BaseException as error:
        result["status"], result["error"] = "failed", {"type": type(error).__name__, "message": str(error)}
        persist("incomplete")
        raise


if __name__ == "__main__":
    main()
