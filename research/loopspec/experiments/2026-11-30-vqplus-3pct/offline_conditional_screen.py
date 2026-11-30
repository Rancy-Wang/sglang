"""C06: held-out parent-conditioned BF16 child4/G4 codec screening.

This is an offline packed-code simulation, not a production reader or speed
measurement. Parent assignments are frozen; only training requests fit tables.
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


FORMAT = "shared-parent8-child4-g4-bf16-precomposed-v1"


def parent_rows(indices):
    # [request, token, head, group4] -> [head*group4, request*token]
    return indices.permute(2, 3, 0, 1).flatten(0, 1).flatten(1).contiguous()


def child_layout(children, shape):
    r, n, h, d = shape
    return children.reshape(h, d // 4, r, n).permute(2, 3, 0, 1).contiguous()


def support_census(train_indices, eval_indices, minimum_tokens, minimum_requests):
    parents = parent_rows(train_indices).long()
    counts = torch.zeros(256, 256, dtype=torch.int64, device=parents.device)
    counts.scatter_add_(1, parents, torch.ones_like(parents))
    requests = torch.zeros_like(counts)
    for row in train_indices:
        p = parent_rows(row[None]).long()
        seen = torch.zeros_like(counts)
        seen.scatter_add_(1, p, torch.ones_like(p))
        requests += seen > 0
    eligible = (counts >= minimum_tokens) & (requests >= minimum_requests)
    ep = parent_rows(eval_indices).long()
    ec = torch.zeros_like(counts)
    ec.scatter_add_(1, ep, torch.ones_like(ep))
    summary = {
        "training_vectors_per_head_group": parents.shape[1],
        "arithmetic_mean_tokens_per_parent": parents.shape[1] / 256,
        "parent_slots": counts.numel(), "eligible_slots": int(eligible.sum()),
        "unseen_slots": int((counts == 0).sum()),
        "seen_but_ineligible_slots": int(((counts > 0) & ~eligible).sum()),
        "tokens_per_parent_quantiles": torch.quantile(counts.float(), torch.tensor(
            [0., .25, .5, .75, .9, .99, 1.], device=parents.device)).cpu().tolist(),
        "distinct_request_histogram": torch.bincount(requests.flatten(), minlength=len(train_indices) + 1).cpu().tolist(),
        "train_eligible_token_fraction": float(counts[eligible].sum() / counts.sum()),
        "eval_eligible_token_fraction": float(ec[eligible].sum() / ec.sum()),
        "eval_unseen_parent_token_fraction": float(ec[counts == 0].sum() / ec.sum()),
        "eval_seen_but_ineligible_token_fraction": float(ec[(counts > 0) & ~eligible].sum() / ec.sum()),
        "minimum_tokens": minimum_tokens, "minimum_distinct_requests": minimum_requests,
    }
    return counts, requests, eligible, summary


def fit_conditional(actual, parent_index, parent_table, eligible, iterations, seed, progress):
    """Vectorized parent/child Lloyd, fixed zero, assignment after BF16 export."""
    xrows = common.group_rows(actual.float(), 4)
    prows = parent_rows(parent_index).long()
    base_table = parent_table.reshape(256, 256, 4).float()
    output = torch.empty(256, 256, 16, 4, dtype=torch.bfloat16, device=actual.device)
    duplicate_slots = 0
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for first in range(0, 256, 8):
        x, p, b = xrows[first:first + 8], prows[first:first + 8], base_table[first:first + 8]
        groups, samples = p.shape
        gg = torch.arange(groups, device=actual.device)[:, None]
        residual = x - b[gg, p]
        counts = torch.zeros(groups, 256, dtype=torch.int64, device=actual.device)
        counts.scatter_add_(1, p, torch.ones_like(p))
        offsets = counts.cumsum(-1) - counts
        # One seeded permutation per HG chunk; sorting by parent, then random
        # rank selects distinct samples for each supported parent without a
        # CUDA launch per parent. Ineligible seeds are subsequently discarded.
        ranks = torch.randperm(samples, generator=generator).to(actual.device)
        order = (p * samples + ranks[None]).argsort(-1)
        positions = (offsets[..., None] + torch.arange(15, device=actual.device)).clamp_max(samples - 1)
        selected = order.gather(1, positions.flatten(1)).reshape(groups, 256, 15)
        centers = torch.zeros(groups, 256, 16, 4, device=actual.device)
        centers[:, :, 1:] = residual[gg[..., None], selected]
        allowed = eligible[first:first + groups]
        centers *= allowed[..., None, None]
        for _ in range(iterations):
            exported = (b[:, :, None] + centers).bfloat16()
            exported[:, :, 0] = b.bfloat16()
            candidate = exported[gg, p].float()
            loss = (candidate - x[:, :, None]).square().sum(-1)
            child = loss.argmin(-1)
            key = p * 16 + child
            sums = torch.zeros(groups, 4096, 4, device=actual.device)
            used = torch.zeros(groups, 4096, device=actual.device)
            sums.scatter_add_(1, key[..., None].expand(-1, -1, 4), residual)
            used.scatter_add_(1, key, torch.ones_like(key, dtype=torch.float32))
            means = (sums / used.clamp_min(1)[..., None]).reshape(groups, 256, 16, 4)
            centers = torch.where(used.reshape(groups, 256, 16, 1) > 0, means, centers)
            centers *= allowed[..., None, None]
            centers[:, :, 0].zero_()
        exported = (b[:, :, None] + centers).bfloat16()
        exported[:, :, 0] = b.bfloat16()
        common.check_finite(exported, "conditional exported table")
        if not torch.equal(exported[:, :, 0], b.bfloat16()):
            raise AssertionError("Zero child differs from BF16 parent")
        if not torch.equal(exported[~allowed], b[~allowed, None].expand(-1, 16, -1).bfloat16()):
            raise AssertionError("Unsupported parent did not fall back to fixed parent")
        same = (exported[:, :, :, None] == exported[:, :, None, :]).all(-1)
        earlier = torch.tril(torch.ones(16, 16, dtype=torch.bool, device=actual.device), diagonal=-1)
        duplicate_slots += int((same & earlier).any(-1).sum())
        output[first:first + groups] = exported
        progress(first + groups, 256, duplicate_slots)
    return output, {"duplicate_exported_child_slots": duplicate_slots,
                    "total_child_slots": output.numel() // 4}


def select_v(actual, parents, table):
    x, p = common.group_rows(actual.bfloat16().float(), 4), parent_rows(parents).long()
    children = torch.empty_like(p, dtype=torch.uint8)
    for first in range(0, 256, 8):
        gg = torch.arange(first, first + 8, device=x.device)[:, None]
        for begin in range(0, x.shape[1], 512):
            pp = p[first:first + 8, begin:begin + 512]
            candidates = table[gg, pp].float()
            loss = (candidates - x[first:first + 8, begin:begin + 512, None]).square().sum(-1)
            labels = loss.argmin(-1)
            if not (loss.gather(-1, labels[..., None]).squeeze(-1) <= loss[..., 0]).all():
                raise AssertionError("V selector lost its zero fallback")
            children[first:first + 8, begin:begin + 512] = labels.byte()
    return children


def select_k(actual, parents, table, rope):
    """Exact 16x16 search for four RoPE pairs, with (zero,zero) first."""
    r, n, _, _ = actual.shape
    target = common.group_rows(common.rotate(actual, rope).float(), 4)
    p = parent_rows(parents).long()
    children = torch.empty_like(p, dtype=torch.uint8)
    pair = torch.arange(128, device=actual.device)
    low_groups = (pair // 16) * 32 + pair % 16
    cos, sin = rope.chunk(2, -1)
    cos, sin = cos.repeat(r, 1), sin.repeat(r, 1)
    for first in range(0, 128, 8):
        low, high = low_groups[first:first + 8], low_groups[first:first + 8] + 16
        dims = ((low % 32) * 4)[:, None] + torch.arange(4, device=actual.device)[None]
        for begin in range(0, p.shape[1], 256):
            end = min(begin + 256, p.shape[1])
            lo = table[low[:, None], p[low, begin:end]].float()
            hi = table[high[:, None], p[high, begin:end]].float()
            c = cos[begin:end, dims].permute(1, 0, 2)[:, :, None, None]
            s = sin[begin:end, dims].permute(1, 0, 2)[:, :, None, None]
            # Explicit addition with negated high matches common.rotate.
            served_lo = (lo[:, :, :, None] * c + (-hi[:, :, None, :]) * s).bfloat16().float()
            served_hi = (hi[:, :, None, :] * c + lo[:, :, :, None] * s).bfloat16().float()
            dl = served_lo - target[low, begin:end, None, None]
            dh = served_hi - target[high, begin:end, None, None]
            loss = (dl.square().sum(-1) + dh.square().sum(-1)).flatten(-2)
            chosen = loss.argmin(-1)
            if not (loss.gather(-1, chosen[..., None]).squeeze(-1) <= loss[..., 0]).all():
                raise AssertionError("K selector lost its zero-pair fallback")
            children[low, begin:end] = (chosen // 16).byte()
            children[high, begin:end] = (chosen % 16).byte()
    return children


def packed_decode(children, parents, table, shape):
    codes = child_layout(children, shape)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    decoded_codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    if not torch.equal(decoded_codes, codes):
        raise AssertionError("Child nibble roundtrip failed")
    flat_codes, flat_bytes = codes.reshape(-1, 32), packed.reshape(-1, 16)
    checks = sorted(set((0, len(flat_codes) // 3, len(flat_codes) // 2, len(flat_codes) - 1)))
    for row, stored in zip(flat_codes[checks].cpu().tolist(), flat_bytes[checks].cpu().tolist()):
        integer = sum(int(code) << (4 * i) for i, code in enumerate(row))
        if list(integer.to_bytes(16, "little")) != stored:
            raise AssertionError("Child nibble bytes differ from Python-integer reference")
    cp = parent_rows(decoded_codes).long()
    pp = parent_rows(parents).long()
    gg = torch.arange(256, device=table.device)[:, None]
    direct = table[gg, pp, cp]
    combined = (pp << 4) | cp
    reconstructed = table.flatten(1, 2)[gg, combined]
    if not torch.equal(direct, reconstructed):
        raise AssertionError("Combined 12-bit lookup differs from direct table indexing")
    stats = {"child_counts": torch.bincount(cp.flatten(), minlength=16).cpu().tolist(),
        "child_zero_fraction": float((cp == 0).float().mean()),
        "packed_bytes": packed.numel(), "packed_roundtrip": "bit_exact",
        "combined_lookup": "bit_exact", "python_integer_pack_rows": len(checks),
        "packed_sha256": hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest()}
    return common.ungroup_rows(reconstructed, shape), stats


def local_check(served, parent_served, teacher, kind):
    shape = (*served.shape[:-1], 32, 4)
    candidate = (served.float() - teacher.float()).reshape(shape).square().sum(-1)
    reference = (parent_served.float() - teacher.float()).reshape(shape).square().sum(-1)
    if kind == "k":
        candidate = candidate[..., :16] + candidate[..., 16:]
        reference = reference[..., :16] + reference[..., 16:]
    if not (candidate <= reference).all():
        raise AssertionError(f"Independent served {kind.upper()} group SSE check failed")
    return {"local_sse_no_worse_than_same_parent": True,
        "max_local_sse_improvement": float((reference - candidate).max()),
        "local_groups_checked": candidate.numel()}


def read_inputs(args, result, reference):
    manifest_path = args.snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    n = manifest["length"]
    if n < 80 or n % 8 or manifest["full_loops"] != 4:
        raise ValueError("Expected page8 R4 HP8+64 capture")
    entries = {x["request"]: x for x in manifest["files"] if x["layer"] == args.layer}
    rows, hashes = [], []
    result["provenance"] = {"manifest": manifest, "manifest_sha256": common.digest(manifest_path),
                            "files": [], "residual_book": {}, "original_book": {}}
    for request in args.train_requests + args.eval_requests:
        entry = entries[request]
        path = args.snapshot / entry["path"]
        if common.digest(path) != entry["sha256"]:
            raise AssertionError(f"Snapshot hash mismatch: {path}")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if any(row[k].shape != (4, n, 8, 128) for k in ("k", "v")) or row["q"].shape != (4, 8, 128):
            raise ValueError("Unexpected captured tensor shape")
        token_hash = hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest()
        hashes.append(token_hash)
        result["provenance"]["files"].append({**entry, "input_ids_sha256": token_hash})
        rows.append(row)
    if len(set(hashes)) != len(hashes):
        raise AssertionError("Duplicate token-ID hash across training/evaluation inputs")
    tables, original_tables = {}, {}
    h0 = manifest["tp_rank"] * 8
    for kind, filename in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
        for book_root, destination, label in ((args.book, tables, "residual_book"),
                                              (args.original_book, original_tables, "original_book")):
            path = book_root / filename
            digest = common.digest(path)
            if label == "residual_book" and digest != manifest["book_hashes"][filename]:
                raise AssertionError(f"Residual book mismatch: {path}")
            result["provenance"][label][filename] = digest
            blob = torch.load(path, map_location="cpu", weights_only=True)
            destination[kind] = reference.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, 128)[
                args.layer, h0:h0 + 8].contiguous()
    if result["provenance"]["original_book"] == result["provenance"]["residual_book"]:
        raise AssertionError("Original VQ must use its separately trained book")
    rope_path = args.snapshot / "rope.pt"
    result["provenance"]["rope_sha256"] = common.digest(rope_path)
    rope = torch.load(rope_path, map_location="cpu", weights_only=True).cuda()
    if rope.shape != (n, 128):
        raise ValueError("Unexpected RoPE shape")
    return manifest, rows, tables, original_tables, rope


def run(args, result, persist):
    if not torch.cuda.is_available():
        raise RuntimeError("Selected GPU environment required")
    train_count, eval_count = len(args.train_requests), len(args.eval_requests)
    ids = args.train_requests + args.eval_requests
    if not train_count or not eval_count or len(set(ids)) != len(ids):
        raise ValueError("Request IDs must be unique with nonempty disjoint train/eval splits")
    if args.min_parent_tokens < 16 or not 1 <= args.min_parent_requests <= train_count or args.lloyd_iters < 1:
        raise ValueError("Invalid predeclared fit/support settings")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    # Hard allocator cap applies to PyTorch allocations; also report peak usage.
    torch.cuda.set_per_process_memory_fraction(min(1., (8 << 30) / torch.cuda.get_device_properties(0).total_memory))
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
        "source_hashes": {name: common.digest(path) for name, path in source_paths.items()}}
    manifest, rows, tables, original_tables, rope = read_inputs(args, result, reference)
    n, batch = manifest["length"], len(rows)
    result["split"] = {"train_requests": args.train_requests, "eval_requests": args.eval_requests,
        "coded_interval": [8, n - 64], "query": "captured final token only"}
    pool, raw, all_queries, all_ptr, all_loc = reference.make_pool(rows, tables)
    queries = all_queries[:, train_count:]
    original_pool, _, original_queries, ptr, loc = reference.make_pool(rows[train_count:], original_tables)
    if not torch.equal(queries, original_queries):
        raise AssertionError("Original-VQ query differs from candidate query")
    original_pool.layer_num = 192
    original_pool.hp_prefix_tokens, original_pool.hp_recent_tokens = 8, 64
    for kind in ("k", "v"):
        enc = original_tables[kind].cuda()
        getattr(original_pool, kind + "_book").cb16 = torch.stack([enc[..., u::4] for u in range(4)]).half().contiguous()
    original_pool.get_hp_key_buffer = lambda slot: original_pool.hp_k[slot // 48]
    original_pool.get_hp_value_buffer = lambda slot: original_pool.hp_v[slot // 48]
    official = OfficialAttention(original_pool, max_batch=eval_count, max_context_len=n)
    official.k_books = [original_pool.k_book.cb16[slot // 48] for slot in range(192)]
    official.v_books = [original_pool.v_book.cb16[slot // 48] for slot in range(192)]
    official.metadata.update(ptr, loc, eval_count)
    fitted, supports, support_artifacts = {}, {}, {}
    for kind in ("k", "v"):
        ids = getattr(pool, kind + "_indices")[8:8 + batch * n].reshape(batch, n, 8, 32)
        counts, request_counts, eligible, summary = support_census(
            ids[:train_count, 8:n - 64], ids[train_count:, 8:n - 64],
            args.min_parent_tokens, args.min_parent_requests)
        supports[kind] = eligible
        support_artifacts[kind] = {"tokens": counts.cpu(), "requests": request_counts.cpu(), "eligible": eligible.cpu()}
        result["support"][kind] = summary
    result["accounting"] = {"residual_bits_per_value": 1., "total_stored_bits_per_value": 1.5,
        "kv_stored_bytes_per_token_head_loop": 48, "kv_payload_read_bytes_per_token_head_loop": 96,
        "one_kind_loop_rank_table_bytes": 8 << 20, "active_slot_kv_table_bytes": 16 << 20,
        "one_layer_all_loops_table_bytes": 64 << 20, "full_48_layer_rank_table_bytes": 3 << 30,
        "exclusions": "HP, table read transactions, metadata, RoPE, encoder cost; not measured bandwidth"}
    persist("inputs_and_support_ready")
    artifact_path = args.output.with_suffix(".tables.pt")
    partial_path = args.output.with_suffix(".tables.partial.pt")

    def save_tables(complete):
        destination = artifact_path if complete else partial_path
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save({"format": FORMAT, "complete": complete, "tables": fitted,
            "supports": support_artifacts, "arguments": result["arguments"],
            "provenance": result["provenance"], "layout": "[head*group4, parent256, child16, dim4]"}, temporary)
        temporary.replace(destination)

    for loop in range(4):
        variants = {}
        for kind in ("k", "v"):
            actual = raw[kind][loop].reshape(batch, n, 8, 128)
            ids = getattr(pool, kind + "_indices")[8:8 + batch * n].reshape(batch, n, 8, 32)
            parent_table = getattr(pool, kind + "_book").cb16[loop]
            base = reference.centers(ids.flatten(0, 1), parent_table).reshape_as(actual)
            old_bytes, old_scales, old_value = scalar_int4_reference(actual, base)
            torch.testing.assert_close(getattr(pool, kind + "_residual")[loop, 8:8 + batch * n].reshape_as(old_bytes), old_bytes, rtol=0, atol=0)
            torch.testing.assert_close(getattr(pool, kind + "_residual_scale")[loop, 8:8 + batch * n].reshape_as(old_scales), old_scales, rtol=0, atol=0)
            key = f"{kind}/loop{loop}"

            def progress(done, total, duplicates):
                result["fit_progress"][key] = {"groups_done": done, "groups_total": total,
                    "duplicate_child_slots_so_far": duplicates}
                persist("fitting:" + key)

            table, fit_stats = fit_conditional(actual[:train_count, 8:n - 64], ids[:train_count, 8:n - 64],
                parent_table, supports[kind], args.lloyd_iters, args.seed + loop * 101 + (kind == "v") * 1009, progress)
            fitted[key] = table.cpu()
            eval_actual = actual[train_count:]
            target = common.rotate(eval_actual, rope) if kind == "k" else eval_actual.bfloat16()
            selector = select_k if kind == "k" else select_v
            extra = (rope[8:n - 64],) if kind == "k" else ()
            children = selector(eval_actual[:, 8:n - 64], ids[train_count:, 8:n - 64], table, *extra)
            decoded, pack_stats = packed_decode(children, ids[train_count:, 8:n - 64], table,
                                                 eval_actual[:, 8:n - 64].shape)
            options = {"bf16_parent": base[train_count:].clone(), "int4": old_value[train_count:].clone(),
                       "conditional_child4": eval_actual.float().clone()}
            options["conditional_child4"][:, 8:n - 64] = decoded.float()
            variants[kind] = {"bf16": target}
            for name, value in options.items():
                value[:, :8] = eval_actual[:, :8].float()
                value[:, n - 64:] = eval_actual[:, n - 64:].float()
                served = common.rotate(value, rope) if kind == "k" else value.bfloat16()
                variants[kind][name] = served
                result["reconstruction"].append({"kind": kind, "loop": loop, "method": name,
                    "request_order": args.eval_requests, "head_order": manifest["heads"],
                    "served_coded": common.error_by_head(served[:, 8:n - 64], target[:, 8:n - 64])})
            guarantee = local_check(variants[kind]["conditional_child4"][:, 8:n - 64],
                variants[kind]["bf16_parent"][:, 8:n - 64], target[:, 8:n - 64], kind)
            ep = parent_rows(ids[train_count:, 8:n - 64]).long()
            eligible_tokens = supports[kind].gather(1, ep)
            if (children[~eligible_tokens] != 0).any():
                raise AssertionError("Ineligible parent selected a nonzero child despite exact tie fallback")
            pack_stats["eligible_token_child_zero_fraction"] = (
                float((children[eligible_tokens] == 0).float().mean()) if eligible_tokens.any() else None)
            result["packing"].append({"kind": kind, "loop": loop, **pack_stats, **guarantee, **fit_stats})
            save_tables(False)
            persist("reconstruction:" + key)
            del table, children, decoded, options, old_value, old_bytes, old_scales
        dense_k, dense_v = reference.materialize(pool, raw, loop, rope, all_loc, n)
        if not (torch.equal(dense_k[all_loc.long()].reshape(batch, n, 8, 128)[train_count:], variants["k"]["int4"])
                and torch.equal(dense_v[all_loc.long()].reshape(batch, n, 8, 128)[train_count:], variants["v"]["int4"])):
            raise AssertionError("INT4 differs from existing materialized oracle")
        teacher_score = torch.einsum("rhd,rnhd->rhn", queries[loop].float(), variants["k"]["bf16"].float()) / math.sqrt(128)
        teacher_p = teacher_score.log_softmax(-1).exp()
        teacher_out = torch.einsum("rhn,rnhd->rhd", teacher_p, variants["v"]["bf16"].float()).bfloat16()
        original_out = official.forward(queries[loop], args.layer + loop * 48, ptr, loc, rope, 128 ** -.5)
        common.check_finite(original_out, "Original-VQ output")
        delta = original_out.float() - teacher_out.float()
        original_rmse = float(delta.square().mean().sqrt())
        result["original_vq"].append({"loop": loop, "aggregate_output_rmse_bf16": original_rmse,
            "request_order": args.eval_requests, "head_order": manifest["heads"],
            "output_rmse_bf16": delta.square().mean(-1).sqrt().cpu().tolist(),
            "reader": "unchanged OfficialAttention", "parent_dtype": "FP16 original-trained book",
            "qk_and_softmax_kl": "not_observed", "fp32_precast_output": "not_observed"})
        current = None
        for name in ("int4", "bf16_parent", "conditional_child4"):
            item = common.attention_metrics(queries[loop], variants["k"][name], variants["v"][name],
                                           variants["k"]["bf16"], variants["v"]["bf16"])
            if name == "int4":
                current = item
            result["attention"].append({"loop": loop, "method": name, "request_order": args.eval_requests,
                "head_order": manifest["heads"], **item})
            result["gates"].append({"loop": loop, "method": name,
                "A_output_proxy_vs_actual_original_vq": item["aggregate_output_rmse_bf16"] < original_rmse,
                "B_output_and_kl_vs_current_int4": (item["aggregate_output_rmse_bf16"] <= current["aggregate_output_rmse_bf16"]
                    and item["aggregate_softmax_kl"] <= current["aggregate_softmax_kl"]),
                "request_head_output_regressions_vs_int4": sum(a > b for aa, bb in zip(item["attention_output_rmse_bf16"], current["attention_output_rmse_bf16"]) for a, b in zip(aa, bb)),
                "request_head_kl_regressions_vs_int4": sum(a > b for aa, bb in zip(item["softmax_kl_teacher_to_candidate"], current["softmax_kl_teacher_to_candidate"]) for a, b in zip(aa, bb)),
                "output_rmse_ratio_vs_original_vq": item["aggregate_output_rmse_bf16"] / original_rmse if original_rmse else None,
                "output_rmse_ratio_vs_int4": item["aggregate_output_rmse_bf16"] / current["aggregate_output_rmse_bf16"],
                "softmax_kl_ratio_vs_int4": item["aggregate_softmax_kl"] / current["aggregate_softmax_kl"]})
        persist(f"loop{loop}_complete")
        print(json.dumps({"loop": loop, "elapsed_seconds": result["elapsed_seconds"],
                          "peak_allocated_bytes": result["peak_allocated_bytes"]}), flush=True)
        del variants, dense_k, dense_v
    save_tables(True)
    result["table_artifact"] = {"path": str(artifact_path), "sha256": common.digest(artifact_path)}
    result["validation"] = {"production_int4_bytes_scales": "bit_exact", "materialized_int4": "bit_exact",
        "child_pack_and_combined_lookup": "bit_exact", "same_parent_local_served_error": "nonincreasing",
        "train_eval_input_hashes": "disjoint", "original_vq": "actual production output, finite"}
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--original-book", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--train-requests", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--eval-requests", type=int, nargs="+", default=list(range(8, 16)))
    parser.add_argument("--min-parent-tokens", type=int, default=64)
    parser.add_argument("--min-parent-requests", type=int, default=4)
    parser.add_argument("--lloyd-iters", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.output, args.output.with_suffix(".tables.pt"), args.output.with_suffix(".tables.partial.pt")):
        if path.exists():
            raise FileExistsError(path)
    if args.wall_seconds < 1:
        raise ValueError("Positive wall budget required")
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "format": FORMAT,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "limitations": ["One layer/final query on teacher histories; no compressed rollout or model accuracy",
            "A is output error versus actual original VQ; B separately preserves current INT4 proxy quality",
            "No production child codec, encoder cost or reader speed measured",
            "CUDA FP32 scatter reductions can have nondeterministic last-bit fit differences",
            "Support fallback limits conclusions to this training sample and predeclared procedure"],
        "support": {}, "fit_progress": {}, "packing": [], "reconstruction": [],
        "attention": [], "original_vq": [], "gates": []}

    def persist(stage):
        result["stage"] = stage
        result["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        common.atomic_json(args.output, result)

    def alarm(signum, frame):
        raise TimeoutError(f"C06 wall budget exceeded: {args.wall_seconds}s")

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
