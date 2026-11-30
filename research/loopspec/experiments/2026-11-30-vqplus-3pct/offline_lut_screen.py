"""C03: fixed INT4 grid plus 31 FP16 refinements, with exact legacy fallback.

This is an offline codec screen on captured teacher projections. It is not a
production codec, model-accuracy evaluation, or kernel-speed benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import signal
import subprocess
import time

import torch

import offline_rvq_screen as common


FORMAT_VERSION = "int4-g32-fp16scale-byte-lut-fp16x2-v1"


def byte_grid(device):
    codes = torch.arange(256, device=device, dtype=torch.int64)
    lo, hi = codes & 15, codes >> 4
    valid = (lo != 8) & (hi != 8)
    grid = torch.stack((torch.where(lo >= 8, lo - 16, lo),
                        torch.where(hi >= 8, hi - 16, hi)), -1).half()
    extra = codes[~valid]
    assert int(valid.sum()) == 225 and len(extra) == 31
    return grid, valid, extra


def reconstruct(base, packed, scales, table):
    pairs = table[packed.long()].float()
    pair_scale = scales.float().repeat_interleave(16, -1)
    return base.float() + (pairs * pair_scale[..., None]).flatten(-2)


def scalar_int4_reference(actual, base):
    error = (actual.float() - base.float()).reshape(*actual.shape[:-1], 4, 32)
    scales = (error.abs().amax(-1) / 7).half().clamp_min(torch.finfo(torch.float16).tiny)
    codes = (error / scales.float()[..., None]).round().clamp(-7, 7).int().flatten(-2)
    packed = ((codes[..., ::2] & 15) | ((codes[..., 1::2] & 15) << 4)).byte()
    value = base.float() + codes.float() * scales.float().repeat_interleave(32, -1)
    return packed, scales, value


def weighted_fit(x, weights, iterations, seed, progress):
    """Keep 225 entries immutable; assign over the union and update only 31."""
    table, valid, extra = byte_grid(x.device)
    fixed = table.clone()
    weights = weights.float() / weights.float().mean()
    nearest_grid = x.round().clamp(-7, 7)
    distance = (x - nearest_grid).square().sum(-1)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    # Weighted D2 initialization against both the fixed grid and earlier extras.
    for code in extra.tolist():
        mass = weights * distance.clamp_min(0)
        if float(mass.sum()) == 0:
            index = 0
        else:
            index = int(torch.multinomial(mass, 1, generator=generator))
        table[code] = x[index].half()
        distance = torch.minimum(distance, (x - table[code].float()).square().sum(-1))
    for iteration in range(iterations):
        center = table.float()
        distances = x.square().sum(-1, keepdim=True) + center.square().sum(-1)[None]
        distances -= 2 * (x @ center.T)
        assignment = distances.argmin(-1)
        sums = torch.zeros(256, 2, device=x.device)
        counts = torch.zeros(256, device=x.device)
        sums.scatter_add_(0, assignment[:, None].expand(-1, 2), x * weights[:, None])
        counts.scatter_add_(0, assignment, weights)
        updated = (sums / counts.clamp_min(torch.finfo(torch.float32).tiny)[:, None]).half()
        update_mask = (~valid) & (counts > 0)
        table[update_mask] = updated[update_mask]
        table[valid] = fixed[valid]
        common.check_finite(table, "exported FP16 lookup table")
        if not torch.equal(table[valid], fixed[valid]):
            raise AssertionError("Legacy grid changed during fitting")
        actual_loss = ((x - table[assignment].float()).square().sum(-1) * weights).mean()
        progress(iteration + 1, float(actual_loss))
    return table, valid, extra


def choose_codes(labels, original, extra):
    return torch.where(labels == 0, original.long(), extra[(labels - 1).clamp_min(0)]).byte()


def v_select(raw, base, original, scales, table, extra):
    """Choose on actual served BF16 V, old code first for exact tie fallback."""
    shape = raw.shape
    x = raw.float().reshape(-1, 64, 2)
    b = base.float().reshape(-1, 64, 2)
    old = original.reshape(-1, 64)
    scale = scales.float().repeat_interleave(16, -1).reshape(-1, 64)
    output = torch.empty_like(old)
    count, max_gain = 0, 0.0
    for first in range(0, len(x), 512):
        xx, bb, ss, oc = x[first:first + 512], b[first:first + 512], scale[first:first + 512], old[first:first + 512]
        legacy = bb + table[oc.long()].float() * ss[..., None]
        refinements = bb[:, :, None] + table[extra].float()[None, None] * ss[:, :, None, None]
        candidates = torch.cat((legacy[:, :, None], refinements), 2).bfloat16().float()
        loss = (candidates - xx[:, :, None]).square().sum(-1)
        labels = loss.argmin(-1)
        selected = loss.gather(2, labels[..., None]).squeeze(2)
        if not (selected <= loss[..., 0]).all():
            raise AssertionError("V local served loss increased")
        output[first:first + len(xx)] = choose_codes(labels, oc, extra)
        count += int((labels != 0).sum())
        max_gain = max(max_gain, float((loss[..., 0] - selected).max()))
    return output.reshape_as(original), {"extra_codes": count, "total_codes": original.numel(),
        "extra_fraction": count / original.numel(), "max_pair_sse_improvement": max_gain}


def rope_pair_loss(low, high, c, s, target_low, target_high):
    # Inputs [row, 32, candidate, 2]; operations match the explicit served RoPE.
    out_low = (low * c + (-high) * s).bfloat16().float()
    out_high = (high * c + low * s).bfloat16().float()
    return ((out_low - target_low).square() + (out_high - target_high).square()).sum(-1)


def k_select(raw, base, original, scales, table, extra, rope):
    """Coordinate selection of adjacent bytes paired across the two RoPE halves."""
    r, n, h, d = raw.shape
    b = base.float().reshape(-1, 64, 2)
    old = original.reshape(-1, 64)
    scale = scales.float().repeat_interleave(16, -1).reshape(-1, 64)
    target = common.rotate(raw, rope).float().reshape(-1, 64, 2)
    c = rope[:, :64][None, :, None].expand(r, n, h, 64).reshape(-1, 32, 2)
    s = rope[:, 64:][None, :, None].expand(r, n, h, 64).reshape(-1, 32, 2)
    output = torch.empty_like(old)
    count, max_gain = 0, 0.0
    for first in range(0, len(b), 512):
        bb, ss, oc = b[first:first + 512], scale[first:first + 512], old[first:first + 512]
        cc, sn = c[first:first + len(bb), :, None], s[first:first + len(bb), :, None]
        tl = target[first:first + len(bb), :32, None]
        th = target[first:first + len(bb), 32:, None]
        legacy = bb + table[oc.long()].float() * ss[..., None]
        old_low, old_high = legacy[:, :32], legacy[:, 32:]
        refinements_low = bb[:, :32, None] + table[extra].float()[None, None] * ss[:, :32, None, None]
        low_candidates = torch.cat((old_low[:, :, None], refinements_low), 2)
        low_loss = rope_pair_loss(low_candidates, old_high[:, :, None], cc, sn, tl, th)
        low_labels = low_loss.argmin(-1)
        selected_low = low_candidates.gather(2, low_labels[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        first_loss = low_loss.gather(2, low_labels[..., None]).squeeze(2)
        if not (first_loss <= low_loss[..., 0]).all():
            raise AssertionError("K low coordinate increased deployed loss")
        refinements_high = bb[:, 32:, None] + table[extra].float()[None, None] * ss[:, 32:, None, None]
        high_candidates = torch.cat((old_high[:, :, None], refinements_high), 2)
        high_loss = rope_pair_loss(selected_low[:, :, None], high_candidates, cc, sn, tl, th)
        if not torch.equal(high_loss[..., 0], first_loss):
            raise AssertionError("K coordinate state changed between selection steps")
        high_labels = high_loss.argmin(-1)
        final_loss = high_loss.gather(2, high_labels[..., None]).squeeze(2)
        if not (final_loss <= first_loss).all():
            raise AssertionError("K high coordinate increased deployed loss")
        output[first:first + len(bb), :32] = choose_codes(low_labels, oc[:, :32], extra)
        output[first:first + len(bb), 32:] = choose_codes(high_labels, oc[:, 32:], extra)
        count += int((low_labels != 0).sum() + (high_labels != 0).sum())
        max_gain = max(max_gain, float((low_loss[..., 0] - final_loss).max()))
    return output.reshape_as(original), {"extra_codes": count, "total_codes": original.numel(),
        "extra_fraction": count / original.numel(), "max_rope_pair_sse_improvement": max_gain}


def load_inputs(args, result):
    manifest_path = args.snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    n = manifest["length"]
    if n < 80 or n % 8 or manifest["full_loops"] != 4:
        raise ValueError("Expected page8 R4 snapshot with HP8+64")
    train_ids, eval_ids = args.train_requests, args.eval_requests
    ids = train_ids + eval_ids
    if not train_ids or not eval_ids or len(set(ids)) != len(ids):
        raise ValueError("Request IDs must be nonempty, unique and disjoint")
    files = {item["request"]: item for item in manifest["files"] if item["layer"] == args.layer}
    rows, hashes = [], {}
    evidence = {"manifest": manifest, "manifest_sha256": common.digest(manifest_path), "files": [], "books": {}}
    for filename in ("codebook.pt", "vq_v_codebook.pt"):
        value = common.digest(args.book / filename)
        if value != manifest["book_hashes"][filename]:
            raise AssertionError(f"Book hash mismatch: {filename}")
        evidence["books"][filename] = value
    for request in ids:
        item = files[request]
        path = args.snapshot / item["path"]
        if common.digest(path) != item["sha256"]:
            raise AssertionError(f"Snapshot hash mismatch: {path}")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if any(row[k].shape != (4, n, 8, 128) for k in ("k", "v")) or row["q"].shape != (4, 8, 128):
            raise ValueError("Unexpected captured shape")
        token_hash = hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest()
        hashes[request] = token_hash
        evidence["files"].append({**item, "input_ids_sha256": token_hash})
        rows.append(row)
    if len(set(hashes.values())) != len(hashes):
        raise AssertionError("Duplicate prompt token IDs across chosen requests")
    rope_path = args.snapshot / "rope.pt"
    rope = torch.load(rope_path, map_location="cpu", weights_only=True).cuda()
    if rope.shape != (n, 128):
        raise ValueError("Unexpected rope shape")
    evidence["rope_sha256"] = common.digest(rope_path)
    result["provenance"] = evidence
    return manifest, rows, rope


def run(args, result, persist):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU environment required")
    if args.max_train_pairs < 256 or args.lloyd_iters < 1:
        raise ValueError("Invalid fitting budget")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    paths = {"pack": common.SRC / "srt/mem_cache/loopvq_pack.py",
             "encoder": common.SRC / "kernels/ops/loopvq/encode.py",
             "residual_encoder": common.SRC / "kernels/ops/loopvq/residual_encode.py"}
    pack = common.module_from_file("c03_pack", paths["pack"])
    encoder = common.module_from_file("c03_encoder", paths["encoder"])
    residual_encoder = common.module_from_file("c03_residual_encoder", paths["residual_encoder"])
    result["environment"] = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(), "tf32": False,
        "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=common.ROOT, text=True).strip(),
        "script_sha256": common.digest(__file__), "helper_sha256": common.digest(common.__file__),
        "source_hashes": {k: common.digest(v) for k, v in paths.items()}}
    manifest, rows, rope = load_inputs(args, result)
    n, train_count = manifest["length"], len(args.train_requests)
    result["split"] = {"train_requests": args.train_requests, "eval_requests": args.eval_requests,
                       "coded_interval": [8, n - 64], "query": "final captured token only"}
    query = torch.stack([row["q"] for row in rows[train_count:]], 1).cuda()
    grid, valid, extra = byte_grid("cuda")
    states, samples, weights = {}, [], []
    result["training_strata"] = []
    for kind_index, (kind, filename) in enumerate((("k", "codebook.pt"), ("v", "vq_v_codebook.pt"))):
        blob = torch.load(args.book / filename, map_location="cpu", weights_only=True)
        h0 = manifest["tp_rank"] * 8
        enc = pack.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, 128)[args.layer, h0:h0 + 8].contiguous().cuda()
        del blob
        raw = torch.stack([row[kind] for row in rows], 1).cuda()
        flat = raw.flatten(1, 2)
        location = torch.arange(flat.shape[1], dtype=torch.int32, device="cuda")
        indices = torch.empty(flat.shape[1], 8, 32, dtype=torch.uint8, device="cuda")
        encoder.encode_steps(list(flat.unbind()), enc, indices, location)
        cb = torch.stack([enc[..., loop::4] for loop in range(4)]).bfloat16().contiguous()
        packed = torch.empty(4, flat.shape[1], 8, 64, dtype=torch.uint8, device="cuda")
        scales = torch.empty(4, flat.shape[1], 8, 4, dtype=torch.float16, device="cuda")
        residual_encoder.encode_residual_steps(list(flat.unbind()), indices, cb, packed, scales, location, 0)
        states[kind] = []
        for loop in range(4):
            h = torch.arange(8, device="cuda")[None, :, None]
            g = torch.arange(32, device="cuda")[None, None]
            base = cb[loop][h, g, indices.long()].flatten(-2).float().reshape_as(raw[loop])
            expected_bytes, expected_scale, old_values = scalar_int4_reference(raw[loop], base)
            production_bytes = packed[loop].reshape_as(expected_bytes)
            production_scales = scales[loop].reshape_as(expected_scale)
            torch.testing.assert_close(production_bytes, expected_bytes, rtol=0, atol=0)
            torch.testing.assert_close(production_scales, expected_scale, rtol=0, atol=0)
            if not valid[production_bytes.long()].all():
                raise AssertionError("Production INT4 encoder used a reserved refinement byte")
            if not torch.equal(reconstruct(base, production_bytes, production_scales, grid), old_values):
                raise AssertionError("Legacy LUT decode differs from current INT4 reconstruction")
            train_error = (raw[loop, :train_count, 8:n - 64].float() - base[:train_count, 8:n - 64]).reshape(-1, 2)
            train_scales = production_scales[:train_count, 8:n - 64].float().repeat_interleave(16, -1).reshape(-1)
            limit = min(args.max_train_pairs // 8, len(train_error))
            selection = random.Random(args.seed + kind_index * 1009 + loop * 101).sample(range(len(train_error)), limit)
            selected = torch.tensor(selection, dtype=torch.int64, device="cuda")
            samples.append((train_error[selected] / train_scales[selected, None]).clone())
            weights.append(train_scales[selected].square().clone())
            result["training_strata"].append({"kind": kind, "loop": loop, "available_pairs": len(train_error),
                "selected_pairs": limit, "selected_index_sha256": hashlib.sha256(
                    selected.cpu().numpy().tobytes()).hexdigest()})
            states[kind].append({"raw": raw[loop, train_count:].clone(), "base": base[train_count:].clone(),
                "bytes": production_bytes[train_count:].clone(), "scales": production_scales[train_count:].clone()})
            persist(f"inputs:{kind}/loop{loop}")
        del raw, flat, packed, scales, indices, cb, enc
    train_x, train_w = torch.cat(samples), torch.cat(weights)
    common.check_finite(train_x, "normalized training residuals")
    common.check_finite(train_w, "training weights")
    result["fit_history"] = []

    def progress(iteration, loss):
        result["fit_history"].append({"iteration": iteration, "weighted_pair_sse": loss})
        persist("fitting_shared_lut")

    table, valid, extra = weighted_fit(train_x, train_w, args.lloyd_iters, args.seed, progress)
    if not torch.equal(table[valid], grid[valid]):
        raise AssertionError("Final LUT does not preserve every valid legacy byte")
    lut_path = args.output.with_suffix(".lut.pt")
    if lut_path.exists():
        raise FileExistsError(lut_path)
    torch.save({"format_version": FORMAT_VERSION, "table": table.cpu(), "extra_codes": extra.cpu(),
        "old_reader_compatible": False, "table_bytes": 1024, "scope": "shared over K,V,loop,head,group",
        "scale_contract": "unchanged FP16 group32 absmax/7 with minimum normal floor",
        "train_requests": args.train_requests, "eval_requests": args.eval_requests,
        "manifest_sha256": result["provenance"]["manifest_sha256"]}, lut_path)
    result["lut_artifact"] = {"path": str(lut_path), "sha256": common.digest(lut_path),
        "table_bytes": table.numel() * table.element_size(), "reserved_codes": extra.cpu().tolist(),
        "extra_values": table[extra].float().cpu().tolist()}
    persist("lut_exported")
    served = {kind: {name: [] for name in ("bf16", "int4", "lut")} for kind in ("k", "v")}
    for kind in ("k", "v"):
        for loop, state in enumerate(states[kind]):
            raw, base, original, sc = (state[k] for k in ("raw", "base", "bytes", "scales"))
            coded = slice(8, n - 64)
            old_values = reconstruct(base, original, sc, grid)
            if not torch.equal(reconstruct(base, original, sc, table), old_values):
                raise AssertionError("Trained table no longer provides exact legacy fallback")
            if kind == "k":
                new_bytes, stats = k_select(raw[:, coded], base[:, coded], original[:, coded], sc[:, coded],
                                           table, extra, rope[coded])
            else:
                new_bytes, stats = v_select(raw[:, coded], base[:, coded], original[:, coded], sc[:, coded], table, extra)
            all_bytes = original.clone()
            all_bytes[:, coded] = new_bytes
            new_values = reconstruct(base, all_bytes, sc, table)
            old_values[:, :8] = new_values[:, :8] = raw[:, :8].float()
            old_values[:, n - 64:] = new_values[:, n - 64:] = raw[:, n - 64:].float()
            truth = common.rotate(raw, rope) if kind == "k" else raw.bfloat16()
            old_served = common.rotate(old_values, rope) if kind == "k" else old_values.bfloat16()
            new_served = common.rotate(new_values, rope) if kind == "k" else new_values.bfloat16()
            old_error = (old_served[:, coded].float() - truth[:, coded].float()).square()
            new_error = (new_served[:, coded].float() - truth[:, coded].float()).square()
            if kind == "k":
                old_pair = (old_error[..., :64] + old_error[..., 64:]).reshape(*old_error.shape[:-1], 32, 2).sum(-1)
                new_pair = (new_error[..., :64] + new_error[..., 64:]).reshape(*new_error.shape[:-1], 32, 2).sum(-1)
            else:
                old_pair = old_error.reshape(*old_error.shape[:-1], 64, 2).sum(-1)
                new_pair = new_error.reshape(*new_error.shape[:-1], 64, 2).sum(-1)
            if not (new_pair <= old_pair).all():
                raise AssertionError(f"Independent deployed {kind} pair loss increased")
            stats.update({"verified_pairs": new_pair.numel(), "strictly_improved_pair_fraction":
                float((new_pair < old_pair).float().mean()), "max_pair_sse_increase": float((new_pair - old_pair).max()),
                "selected_bytes_sha256": hashlib.sha256(new_bytes.cpu().numpy().tobytes()).hexdigest(),
                "legacy_fallback_fp32": "bit_exact"})
            result["selection"].append({"kind": kind, "loop": loop, **stats})
            for name, y in (("bf16", truth), ("int4", old_served), ("lut", new_served)):
                served[kind][name].append(y)
                result["reconstruction"].append({"kind": kind, "loop": loop, "method": name,
                    "request_order": args.eval_requests, "head_order": manifest["heads"],
                    "served_coded": common.error_by_head(y[:, coded], truth[:, coded])})
            persist(f"selection:{kind}/loop{loop}")
            print(json.dumps({"kind": kind, "loop": loop, **stats}), flush=True)
    for loop in range(4):
        for name, kmethod, vmethod in (("bf16", "bf16", "bf16"), ("int4", "int4", "int4"),
            ("lut_both", "lut", "lut"), ("lut_k_only", "lut", "int4"), ("lut_v_only", "int4", "lut"),
            ("lut_k_bf16_v", "lut", "bf16"), ("bf16_k_lut_v", "bf16", "lut")):
            item = common.attention_metrics(query[loop], served["k"][kmethod][loop], served["v"][vmethod][loop],
                                           served["k"]["bf16"][loop], served["v"]["bf16"][loop])
            result["attention"].append({"loop": loop, "method": name, "request_order": args.eval_requests,
                "head_order": manifest["heads"], **item})
        persist(f"attention:loop{loop}")
    result["legacy_checks"] = {"valid_byte_entries": 225, "reserved_byte_entries": 31,
        "production_bytes_and_scales": "bit_exact", "trained_table_legacy_reconstruction": "bit_exact",
        "served_k_pair_monotonic": True, "served_v_pair_monotonic": True}
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--train-requests", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--eval-requests", type=int, nargs="+", default=list(range(8, 16)))
    parser.add_argument("--max-train-pairs", type=int, default=65536)
    parser.add_argument("--lloyd-iters", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "format_version": FORMAT_VERSION,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "limitations": ["Teacher-history one-layer screen, final-token query only",
            "No full-model quality or speed claim", "Residual-ft book, not original-VQ-trained book",
            "One shared FP16 LUT; old readers are incompatible with refinement bytes",
            "Token-major offline fixture preserves adjacent-byte order; production page integration untested",
            "Fixed seed; FP32 scatter_add last bits may be nondeterministic"],
        "reconstruction": [], "attention": [], "selection": []}

    def persist(stage):
        result["stage"] = stage
        result["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        common.atomic_json(args.output, result)

    def alarm(signum, frame):
        raise TimeoutError(f"C03 wall budget exceeded: {args.wall_seconds}s")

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
