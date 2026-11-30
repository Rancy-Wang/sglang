"""C04: packed residual rate/distortion screen with actual original-VQ output.

No new codec is installed in production. The original VQ control uses its
unchanged official reader and separately supplied original-trained book.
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
from offline_lut_screen import scalar_int4_reference


CANDIDATES = {
    "k4_v2_g32": ((4, 32), (2, 32)),
    "k4_v3_g32": ((4, 32), (3, 32)),
    "k4_v2_g16": ((4, 32), (2, 16)),
    "k3_v3_g32": ((3, 32), (3, 32)),
}


def bit_pack(codes, bits):
    """Little-endian continuous bitstream within each channel group."""
    unsigned = codes.int() & ((1 << bits) - 1)
    expanded = ((unsigned[..., None] >> torch.arange(bits, device=codes.device)) & 1).flatten(-2)
    lanes = expanded.reshape(*expanded.shape[:-1], expanded.shape[-1] // 8, 8)
    return (lanes << torch.arange(8, device=codes.device)).sum(-1).byte()


def bit_unpack(packed, bits, group_size):
    """Read each code from its byte offset, joining the next byte if required."""
    columns = torch.arange(group_size, device=packed.device)
    offset = columns * bits
    first_byte, shift = offset // 8, offset % 8
    low = packed[..., first_byte].int()
    # Padding is explicit: the final code must never read beyond its group.
    padded = torch.cat((packed, torch.zeros_like(packed[..., :1])), -1)
    high = padded[..., first_byte + 1].int()
    unsigned = ((low | (high << 8)) >> shift) & ((1 << bits) - 1)
    return torch.where(unsigned >= (1 << (bits - 1)), unsigned - (1 << bits), unsigned)


def python_pack_check(codes, packed, bits):
    rows = codes.reshape(-1, codes.shape[-1])
    stored = packed.reshape(-1, packed.shape[-1])
    positions = sorted(set((0, 1, len(rows) // 3, len(rows) // 2, len(rows) - 2, len(rows) - 1)))
    reference_rows = rows[positions].cpu().tolist()
    actual_rows = stored[positions].cpu().tolist()
    for source, actual in zip(reference_rows, actual_rows):
        integer = 0
        for i, value in enumerate(source):
            integer |= (int(value) & ((1 << bits) - 1)) << (i * bits)
        expected = list(integer.to_bytes(len(actual), "little"))
        if actual != expected:
            raise AssertionError("Packed payload differs from independent Python bitstream")
    return len(positions)


def quantize(actual, base, bits, group_size):
    qmax = (1 << (bits - 1)) - 1
    error = (actual.float() - base.float()).reshape(*actual.shape[:-1], 128 // group_size, group_size)
    scales = (error.abs().amax(-1) / qmax).half().clamp_min(torch.finfo(torch.float16).tiny)
    codes = (error / scales.float()[..., None]).round().clamp(-qmax, qmax).int()
    packed = bit_pack(codes, bits)
    decoded = bit_unpack(packed, bits, group_size)
    if not torch.equal(decoded, codes):
        raise AssertionError(f"Actual packed {bits}bit/group{group_size} roundtrip failed")
    samples = python_pack_check(codes, packed, bits)
    reconstructed = base.float() + (decoded.float() * scales.float()[..., None]).flatten(-2)
    common.check_finite(reconstructed, "low-bit reconstruction")
    stats = {"bits": bits, "group_size": group_size, "qmin": -qmax, "qmax": qmax,
        "packed_roundtrip": "bit_exact", "python_integer_pack_groups_checked": samples,
        "fixture_packed_bytes": packed.numel(), "fixture_scale_bytes": scales.numel() * scales.element_size(),
        "fixture_includes_unused_hp_encodings": True,
        "packed_sha256": hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest()}
    return reconstructed, packed.flatten(-2), scales, stats


def accounting(k_config, v_config):
    result = {}
    for kind, (bits, group) in (("k", k_config), ("v", v_config)):
        code_bytes, scale_bytes = 128 * bits // 8, 128 // group * 2
        result[kind] = {"residual_bits": bits, "scale_group": group,
            "code_bytes_per_vector": code_bytes, "scale_bytes_per_vector": scale_bytes,
            "amortized_base_index_bytes": 8, "single_loop_base_index_read_bytes": 32,
            "stored_bytes_per_loop_vector": 8 + code_bytes + scale_bytes,
            "single_loop_payload_read_bytes": 32 + code_bytes + scale_bytes}
    result["kv_stored_bytes"] = sum(result[k]["stored_bytes_per_loop_vector"] for k in ("k", "v"))
    result["kv_single_loop_payload_read_bytes"] = sum(result[k]["single_loop_payload_read_bytes"] for k in ("k", "v"))
    result["mean_total_stored_bits_per_value"] = result["kv_stored_bytes"] / 32
    result["exclusions"] = "Centroid/RoPE/location loads, HP windows, allocation padding, transactions; not measured bandwidth"
    return result


def run(args, result, persist):
    if not torch.cuda.is_available():
        raise RuntimeError("Selected GPU environment required")
    if len(set(args.eval_requests)) != len(args.eval_requests) or not args.eval_requests:
        raise ValueError("Evaluation request IDs must be unique and nonempty")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    profile_task = common.ROOT / "research/loopspec/experiments/2026-11-27-residualquant-profile"
    sys.path.insert(0, str(profile_task))
    from run_isolated import bootstrap, OLD
    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    from sglang.kernels.ops.loopvq.official_attention import OfficialAttention

    source_paths = {
        "pack": common.SRC / "srt/mem_cache/loopvq_pack.py",
        "encoder": common.SRC / "kernels/ops/loopvq/encode.py",
        "residual_encoder": common.SRC / "kernels/ops/loopvq/residual_encode.py",
        "official_attention": common.SRC / "kernels/ops/loopvq/official_attention.py",
        "official_quant": common.SRC / "kernels/ops/loopvq/official_quant_cuda.py",
        "official_hp": common.SRC / "kernels/ops/loopvq/official_hp.py",
        "official_reduce": common.SRC / "kernels/ops/loopvq/official_reduce.py",
        "materialized_reference": OLD / "diagnose_paged.py"}
    result["environment"] = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(), "tf32": False,
        "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=common.ROOT, text=True).strip(),
        "script_sha256": common.digest(__file__), "metric_helper_sha256": common.digest(common.__file__),
        "int4_helper_sha256": common.digest(Path(__file__).with_name("offline_lut_screen.py")),
        "source_hashes": {key: common.digest(path) for key, path in source_paths.items()}}
    manifest_path = args.snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    n = manifest["length"]
    if n < 80 or n % 8 or manifest["full_loops"] != 4:
        raise ValueError("Expected page8 R4 HP8+64 capture")
    entries = {x["request"]: x for x in manifest["files"] if x["layer"] == args.layer}
    rows, hashes = [], []
    result["provenance"] = {"manifest": manifest, "manifest_sha256": common.digest(manifest_path),
                            "files": [], "residual_book": {}, "original_book": {}}
    for request in args.eval_requests:
        entry = entries[request]
        path = args.snapshot / entry["path"]
        if common.digest(path) != entry["sha256"]:
            raise AssertionError(f"Snapshot hash mismatch: {path}")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if any(row[k].shape != (4, n, 8, 128) for k in ("k", "v")) or row["q"].shape != (4, 8, 128):
            raise ValueError("Unexpected tensor shape")
        token_hash = hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest()
        hashes.append(token_hash)
        result["provenance"]["files"].append({**entry, "input_ids_sha256": token_hash})
        rows.append(row)
    if len(set(hashes)) != len(hashes):
        raise AssertionError("Duplicate evaluation prompts")
    tables, original_tables = {}, {}
    h0 = manifest["tp_rank"] * 8
    for kind, filename in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
        for book_root, destination, label in ((args.book, tables, "residual_book"),
                                              (args.original_book, original_tables, "original_book")):
            path = book_root / filename
            actual_hash = common.digest(path)
            if label == "residual_book" and actual_hash != manifest["book_hashes"][filename]:
                raise AssertionError(f"Residual book mismatch: {path}")
            result["provenance"][label][filename] = actual_hash
            blob = torch.load(path, map_location="cpu", weights_only=True)
            destination[kind] = reference.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, 128)[
                args.layer, h0:h0 + 8].contiguous()
            del blob
    if result["provenance"]["original_book"] == result["provenance"]["residual_book"]:
        raise AssertionError("Original-VQ control must use its separately trained book")
    rope_path = args.snapshot / "rope.pt"
    result["provenance"]["rope_sha256"] = common.digest(rope_path)
    rope = torch.load(rope_path, map_location="cpu", weights_only=True).cuda()
    if rope.shape != (n, 128):
        raise ValueError("Unexpected rope shape")
    pool, raw, queries, ptr, loc = reference.make_pool(rows, tables)
    original_pool, _, original_queries, original_ptr, original_loc = reference.make_pool(rows, original_tables)
    if not (torch.equal(queries, original_queries) and torch.equal(ptr, original_ptr) and torch.equal(loc, original_loc)):
        raise AssertionError("Original-VQ control changed queries or HP/coded locations")
    original_pool.layer_num = 192
    original_pool.hp_prefix_tokens, original_pool.hp_recent_tokens = 8, 64
    for kind in ("k", "v"):
        enc = original_tables[kind].cuda()
        getattr(original_pool, kind + "_book").cb16 = torch.stack([enc[..., u::4] for u in range(4)]).half().contiguous()
    original_pool.get_hp_key_buffer = lambda slot: original_pool.hp_k[slot // 48]
    original_pool.get_hp_value_buffer = lambda slot: original_pool.hp_v[slot // 48]
    batch = len(rows)
    official = OfficialAttention(original_pool, max_batch=batch, max_context_len=n)
    official.k_books = [original_pool.k_book.cb16[slot // 48] for slot in range(192)]
    official.v_books = [original_pool.v_book.cb16[slot // 48] for slot in range(192)]
    official.metadata.update(ptr, loc, batch)
    result["accounting"] = {name: accounting(*config) for name, config in
                            {"int4": ((4, 32), (4, 32)), **CANDIDATES}.items()}
    result["accounting"]["original_vq"] = {"kv_amortized_index_bytes": 16,
        "kv_single_loop_index_bytes": 64, "mean_stored_bits_per_value": 0.5,
        "exclusions": "Codebooks, HP, metadata, transactions"}
    persist("inputs_and_original_reader_ready")
    for loop in range(4):
        variants = {}
        for kind in ("k", "v"):
            actual = raw[kind][loop].reshape(batch, n, 8, 128)
            idx = getattr(pool, kind + "_indices")[8:8 + batch * n]
            base = reference.centers(idx, getattr(pool, kind + "_book").cb16[loop]).reshape_as(actual)
            old_bytes, old_scales, old_value = scalar_int4_reference(actual, base)
            torch.testing.assert_close(getattr(pool, kind + "_residual")[loop, 8:8 + batch * n].reshape_as(old_bytes),
                                       old_bytes, rtol=0, atol=0)
            torch.testing.assert_close(getattr(pool, kind + "_residual_scale")[loop, 8:8 + batch * n].reshape_as(old_scales),
                                       old_scales, rtol=0, atol=0)
            options = {(4, 32)} | {value[0 if kind == "k" else 1] for value in CANDIDATES.values()}
            variants[kind] = {}
            truth = common.rotate(actual, rope) if kind == "k" else actual.bfloat16()
            variants[kind]["bf16"] = truth
            for bits, group_size in sorted(options):
                value, packed, scales, pack_stats = quantize(actual, base, bits, group_size)
                if (bits, group_size) == (4, 32):
                    if not (torch.equal(packed, old_bytes) and torch.equal(scales, old_scales)
                            and torch.equal(value, old_value)):
                        raise AssertionError("Generic packed INT4 control differs from current codec")
                value[:, :8] = actual[:, :8].float()
                value[:, n - 64:] = actual[:, n - 64:].float()
                served = common.rotate(value, rope) if kind == "k" else value.bfloat16()
                variants[kind][(bits, group_size)] = served
                result["packing"].append({"kind": kind, "loop": loop, **pack_stats})
                result["reconstruction"].append({"kind": kind, "loop": loop, "bits": bits,
                    "group_size": group_size, "request_order": args.eval_requests, "head_order": manifest["heads"],
                    "served_coded": common.error_by_head(served[:, 8:n - 64], truth[:, 8:n - 64])})
        # Independently confirm the current materialized control against the pre-existing oracle.
        dense_k, dense_v = reference.materialize(pool, raw, loop, rope, loc, n)
        if not (torch.equal(dense_k[loc.long()].reshape(batch, n, 8, 128), variants["k"][(4, 32)])
                and torch.equal(dense_v[loc.long()].reshape(batch, n, 8, 128), variants["v"][(4, 32)])):
            raise AssertionError("Current INT4 served values differ from existing materialization oracle")
        # Use exactly common.attention_metrics' teacher arithmetic for both A-gate sides.
        teacher_score = torch.einsum("rhd,rnhd->rhn", queries[loop].float(), variants["k"]["bf16"].float()) / math.sqrt(128)
        teacher_probability = teacher_score.log_softmax(-1).exp()
        teacher_out = torch.einsum("rhn,rnhd->rhd", teacher_probability, variants["v"]["bf16"].float()).bfloat16()
        original_out = official.forward(queries[loop], args.layer + loop * 48, ptr, loc, rope, 128 ** -.5)
        common.check_finite(original_out, "Actual original-VQ production output")
        delta = original_out.float() - teacher_out.float()
        original_rmse = float(delta.square().mean().sqrt())
        result["original_vq"].append({"loop": loop, "request_order": args.eval_requests,
            "head_order": manifest["heads"], "output_dtype": str(original_out.dtype),
            "reader": "unchanged OfficialAttention", "parent_dtype": "FP16 original-trained book",
            "aggregate_output_rmse_bf16": original_rmse,
            "output_rmse_bf16": delta.square().mean(-1).sqrt().cpu().tolist(),
            "output_max_abs_bf16": delta.abs().amax(-1).cpu().tolist(),
            "qk_and_softmax_kl": "not_observed", "fp32_precast_output": "not_observed"})
        current = None
        for name, (kconf, vconf) in {"int4": ((4, 32), (4, 32)), **CANDIDATES}.items():
            item = common.attention_metrics(queries[loop], variants["k"][kconf], variants["v"][vconf],
                                           variants["k"]["bf16"], variants["v"]["bf16"])
            if name == "int4":
                current = item
            result["attention"].append({"loop": loop, "method": name, "request_order": args.eval_requests,
                "head_order": manifest["heads"], **item})
            result["gates"].append({"loop": loop, "method": name,
                "A_output_proxy_vs_actual_original_vq": item["aggregate_output_rmse_bf16"] < original_rmse,
                "B_output_and_kl_vs_current_int4": (item["aggregate_output_rmse_bf16"] <= current["aggregate_output_rmse_bf16"]
                    and item["aggregate_softmax_kl"] <= current["aggregate_softmax_kl"]),
                "request_head_output_regressions_vs_int4": sum(
                    got > ref for grow, rrow in zip(item["attention_output_rmse_bf16"], current["attention_output_rmse_bf16"])
                    for got, ref in zip(grow, rrow)),
                "request_head_kl_regressions_vs_int4": sum(
                    got > ref for grow, rrow in zip(item["softmax_kl_teacher_to_candidate"], current["softmax_kl_teacher_to_candidate"])
                    for got, ref in zip(grow, rrow)),
                "output_rmse_ratio_vs_original_vq": item["aggregate_output_rmse_bf16"] / original_rmse if original_rmse else None,
                "output_rmse_ratio_vs_int4": item["aggregate_output_rmse_bf16"] / current["aggregate_output_rmse_bf16"],
                "softmax_kl_ratio_vs_int4": item["aggregate_softmax_kl"] / current["aggregate_softmax_kl"]})
        persist(f"loop{loop}_complete")
        print(json.dumps({"loop": loop, "original_vq_output_rmse_bf16": original_rmse,
                          "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
    result["validation"] = {"current_int4_bytes_scales_reconstruction": "bit_exact",
        "existing_int4_materialized_oracle": "bit_exact", "all_lowbit_packed_roundtrips": "bit_exact",
        "independent_python_integer_packing": "passed", "original_vq": "actual production output, finite"}
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--original-book", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--eval-requests", type=int, nargs="+", default=list(range(8, 16)))
    parser.add_argument("--wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    result = {"status": "starting", "passed": False,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "limitations": ["No fitting; held-out teacher histories, one layer/final query only",
            "A is an attention-output proxy, not full-model quality", "B is stronger than A and reported separately",
            "Original VQ scores/KL and FP32 precast output are unobserved",
            "Candidate codecs are offline packed simulations, not production kernels or measured speedups"],
        "packing": [], "reconstruction": [], "attention": [], "original_vq": [], "gates": []}

    def persist(stage):
        result["stage"] = stage
        result["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        common.atomic_json(args.output, result)

    def alarm(signum, frame):
        raise TimeoutError(f"C04 wall budget exceeded: {args.wall_seconds}s")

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
