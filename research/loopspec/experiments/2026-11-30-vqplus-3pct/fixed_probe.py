"""Fixed-codec replay: unchanged oracle, exact topology diagnostic, paired graphs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
from run_isolated import bootstrap, OLD, ROOT

bootstrap()
sys.path.insert(0, str(OLD))
import diagnose_paged as reference
from sglang.kernels.ops.loopvq.residual_attention import ResidualAttention
from topology_source import prepare as prepare_topology


def exact(a, b):
    bits = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    mismatch = (a.contiguous().view(bits) != b.contiguous().view(bits)).sum().item()
    return {"mismatched_elements": mismatch, "elements": a.numel()}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--book", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[16])
    p.add_argument("--loops", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--threads", type=int, nargs="+", default=[256])
    p.add_argument("--modes", nargs="+", choices=["topology", "consume", "resource", "lut", "metadata", "halfdecode", "compact_grid", "bfround", "address", "qk_warp", "combined", "prefetch", "grouped_consume", "gated", "scale", "bank", "producer_max", "row64", "heads8", "centroid", "residual_word", "bank_base", "grid_order", "empty"], default=["topology"])
    p.add_argument("--prefetch-variants", nargs="+", default=["centers_L1", "centers_L2", "all_L2"])
    p.add_argument("--combined-variants", nargs="+", default=["qk", "pv", "both"])
    p.add_argument("--address-variants", nargs="+", default=["row32", "rope32", "both"])
    p.add_argument("--bfround-variants", nargs="+", default=["qk", "pv", "both"])
    p.add_argument("--grid-z", type=int, nargs="+", default=[6, 8, 16])
    p.add_argument("--halfdecode-variants", nargs="+", default=["qk", "pv", "both"])
    p.add_argument("--metadata-variants", nargs="+", default=["loc_only", "qk_unroll2", "combined"])
    p.add_argument("--lut-variants", nargs="+", default=["global", "shared"])
    p.add_argument("--resource-variants", nargs="+", default=["b4", "b5", "b6", "b7", "b8", "restrict_b6"])
    p.add_argument("--original-book", type=Path)
    p.add_argument("--length", type=int)
    p.add_argument("--layer", type=int, default=23)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--loc-bits", type=int, choices=[32, 64], default=64)
    p.add_argument("--repeat-requests", action="store_true")
    a = p.parse_args()
    assert all(4 <= b <= 16 for b in a.batches), "F01 uses the retained payload regime"
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((a.snapshot / "manifest.json").read_text())
    n = a.length or manifest["length"]
    assert 80 <= n <= manifest["length"] and n % 8 == 0
    rows = []
    entries = sorted((x for x in manifest["files"] if x["layer"] == a.layer), key=lambda x: x["request"])
    for item in entries[:max(a.batches)]:
        path = a.snapshot / item["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        row = torch.load(path, map_location="cpu", weights_only=True)
        if a.length:
            row = dict(row)
            for kind in ("k", "v"):
                row[kind] = row[kind][:, :n].contiguous()
        rows.append(row)
    unique = len(rows)
    if unique < max(a.batches):
        assert a.repeat_requests
        rows = (rows * ((max(a.batches) + unique - 1) // unique))[:max(a.batches)]
    tables = {}
    for kind, name in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
        path = a.book / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["book_hashes"][name]
        blob = torch.load(path, map_location="cpu", weights_only=True)
        h0 = manifest["tp_rank"] * 8
        tables[kind] = reference.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, 128)[a.layer, h0:h0+8].contiguous()
        del blob
    rope = torch.load(a.snapshot / "rope.pt", weights_only=True)[:n].cuda()
    extensions = {}
    for mode in a.modes:
        if mode == "empty":
            from empty_source import prepare as prepare_empty
            extensions["empty"] = prepare_empty(torch.device("cuda"))
            continue
        if mode == "residual_word":
            from residual_word_source import prepare as prepare_word
            extensions["residual_word"] = prepare_word(torch.device("cuda"))
            continue
        if mode == "bank_base":
            from bank_base_source import prepare as prepare_bank_base
            extensions["bank_base"] = prepare_bank_base(torch.device("cuda"))
            continue
        if mode == "grid_order":
            from grid_order_source import prepare as prepare_grid_order, VARIANTS
            for variant in VARIANTS:
                extensions[f"grid_order_{variant}"] = prepare_grid_order(torch.device("cuda"), variant)
            continue
        if mode == "centroid":
            from centroid_source import prepare as prepare_centroid, VARIANTS
            for variant in VARIANTS:
                extensions[f"centroid_{variant}"] = prepare_centroid(torch.device("cuda"), variant)
            continue
        if mode == "heads8":
            from heads_source import prepare as prepare_heads
            extensions["heads8"] = prepare_heads(torch.device("cuda"))
            continue
        if mode == "producer_max":
            from max_source import prepare as prepare_max
            extensions["producer_max"] = prepare_max(torch.device("cuda"))
            continue
        if mode == "row64":
            from row64_source import prepare as prepare_row64
            extensions["row64"] = prepare_row64(torch.device("cuda"))
            continue
        if mode == "bank":
            from bank_source import prepare as prepare_bank
            extensions["bank_pv"] = prepare_bank(torch.device("cuda"))
            continue
        if mode == "scale":
            from scale_source import prepare as prepare_scale
            for variant in ("vector", "broadcast"):
                extensions[f"scale_{variant}"] = prepare_scale(torch.device("cuda"), variant=variant)
            continue
        if mode == "gated":
            from gated_source import prepare as prepare_gated
            extensions["gated"] = prepare_gated(torch.device("cuda"))
            continue
        if mode == "grouped_consume":
            from grouped_consume_source import prepare as prepare_grouped_consume
            extensions["grouped_consume"] = prepare_grouped_consume(torch.device("cuda"))
            continue
        if mode == "prefetch":
            from prefetch_source import prepare as prepare_prefetch
            for variant in a.prefetch_variants:
                extensions[f"prefetch_{variant}"] = prepare_prefetch(torch.device("cuda"), variant=variant)
            continue
        if mode == "combined":
            from combined_source import prepare as prepare_combined
            for variant in a.combined_variants:
                extensions[f"combined_{variant}"] = prepare_combined(torch.device("cuda"), variant=variant)
            continue
        if mode == "address":
            from address_source import prepare as prepare_address
            for variant in a.address_variants:
                extensions[f"address_{variant}"] = prepare_address(torch.device("cuda"), variant=variant)
            continue
        if mode == "bfround":
            from bfround_source import prepare as prepare_bfround
            for variant in a.bfround_variants:
                extensions[f"bfround_{variant}"] = prepare_bfround(torch.device("cuda"), variant=variant)
            continue
        if mode == "compact_grid":
            from compact_grid_source import prepare as prepare_compact_grid
            for grid_z in a.grid_z:
                extensions[f"compact_grid_z{grid_z}"] = prepare_compact_grid(torch.device("cuda"), grid_z=grid_z)
            continue
        if mode == "halfdecode":
            from halfdecode_source import prepare as prepare_halfdecode
            for variant in a.halfdecode_variants:
                extensions[f"halfdecode_{variant}"] = prepare_halfdecode(torch.device("cuda"), variant=variant)
            continue
        if mode == "metadata":
            from metadata_source import prepare as prepare_metadata
            for variant in a.metadata_variants:
                extensions[f"metadata_{variant}"] = prepare_metadata(torch.device("cuda"), variant=variant)
            continue
        if mode == "lut":
            from lut_source import prepare as prepare_lut
            for variant in a.lut_variants:
                extensions[f"lut_{variant}"] = prepare_lut(torch.device("cuda"), variant=variant)
            continue
        if mode == "resource":
            from resource_source import prepare as prepare_resource
            for variant in a.resource_variants:
                extensions[f"resource_{variant}"] = prepare_resource(torch.device("cuda"), variant=variant)
            continue
        if mode == "consume":
            from consume_source import prepare as prepare_mode
        elif mode == "qk_warp":
            from qk_warp_source import prepare as prepare_mode
        else:
            prepare_mode = prepare_topology
        for t in a.threads:
            extensions[f"{mode}{t}"] = prepare_mode(torch.device("cuda"), threads=t)
    original_tables, original_hashes = {}, {}
    if a.original_book:
        from sglang.kernels.ops.loopvq.official_attention import OfficialAttention
        for kind, name in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
            path = a.original_book/name
            original_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            blob = torch.load(path, map_location="cpu", weights_only=True)
            original_tables[kind] = reference.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, 128)[a.layer, h0:h0+8].contiguous()
            del blob
    result = dict(source_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  manifest=manifest, length=n, unique_requests=unique, repeated_requests=a.repeat_requests,
                  layer=a.layer, loc_bits=a.loc_bits, capacities={k:v[1] for k,v in extensions.items()},
                  timing="rotating/reversed paired CUDA graphs; 30 samples by default; 32 launches/graph; setup excluded; hot-cache single-layer replay",
                  original_book=str(a.original_book), original_book_hashes=original_hashes,
                  cases=[], passed=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for b in a.batches:
        pool, raw, queries, ptr, loc = reference.make_pool(rows[:b], tables)
        page, _, _, _, _ = reference.make_pool(rows[:b], tables, paged=2)
        loc = loc.long() if a.loc_bits == 64 else loc
        official = None
        if a.original_book:
            plain_pool, _, _, _, _ = reference.make_pool(rows[:b], original_tables)
            plain_pool.layer_num, plain_pool.hp_prefix_tokens, plain_pool.hp_recent_tokens = 192, 8, 64
            for kind in ("k", "v"):
                enc = original_tables[kind].cuda()
                getattr(plain_pool, kind+"_book").cb16 = torch.stack([enc[...,u::4] for u in range(4)]).half().contiguous()
            plain_pool.get_hp_key_buffer = lambda slot: plain_pool.hp_k[slot//48]
            plain_pool.get_hp_value_buffer = lambda slot: plain_pool.hp_v[slot//48]
            official = OfficialAttention(plain_pool, max_batch=b, max_context_len=n)
            official.k_books = [plain_pool.k_book.cb16[slot//48] for slot in range(192)]
            official.v_books = [plain_pool.v_book.cb16[slot//48] for slot in range(192)]
            official.metadata.update(ptr, loc, b)
        readers = {name: ResidualAttention(page, max_batch=b, max_context_len=32768,
                                           global_table=True, layout=2, adaptive=False)
                   for name in ["control", *extensions]}
        assert readers["control"].use_payload(b)
        centroid_cache = None
        if any(name.startswith("centroid_") for name in extensions):
            from centroid_source import CentroidCache
            # This fixture's selected real layer is represented by four loop slots.
            centroid_cache = CentroidCache(page, a.loops, kinds=("k", "v"))
            centroid_cache.assert_unchanged()
            result.setdefault("static_centroid_caches", []).append(
                {"batch": b, "cache": centroid_cache.receipt})
        for name, (ext, capacity) in extensions.items():
            readers[name].payload_extension = (
                centroid_cache.wrap(ext, name.removeprefix("centroid_"))
                if name.startswith("centroid_") else ext)
            # The policy is frozen to the baseline; actual capacity is reported only.
            readers[name].payload_capacity = 324
        for loop in a.loops:
            q = queries[loop]
            k, v = reference.materialize(pool, raw, loop, rope, loc, n)
            expected = reference.oracle(q, k, v, ptr, loc)
            lses = []
            for req in range(b):
                slots = loc[int(ptr[req]):int(ptr[req+1])].long()
                scores = torch.einsum("hd,nhd->hn", q[req].float(), k[slots].float()) * 128**-.5
                lses.append(torch.logsumexp(scores, -1))
            expected_lse = torch.stack(lses)
            calls, checks, outputs = {}, {}, {}
            for name, reader in readers.items():
                fn = lambda reader=reader: reader.forward(q, loop, ptr, loc, rope, 128**-.5)
                reader.partial.fill_(float("nan"))
                reader.lse.fill_(float("nan"))
                got = fn()
                torch.testing.assert_close(got, expected, atol=.002, rtol=.01)
                torch.testing.assert_close(reader.lse[:b].logsumexp(-1), expected_lse, atol=2e-5, rtol=2e-5)
                assert torch.isfinite(reader.partial[:b]).all()
                outputs[name] = (got.clone(), reader.partial[:b].clone(), reader.lse[:b].clone())
                checks[name] = dict(output=reference.metrics(got, expected), lse_max_abs=float((reader.lse[:b].logsumexp(-1)-expected_lse).abs().max()))
                calls[name] = fn
            for name in extensions:
                checks[name]["exact_control"] = {key: exact(x, y) for key,x,y in zip(("output", "partial", "lse"), outputs[name], outputs["control"])}
            # Same reconstructed values isolate reader overhead from compression quality.
            native = reference.NativeAttention(k, v, q, ptr, loc, max_splits=8, dynamic=True)
            torch.testing.assert_close(native(), expected, atol=.002, rtol=.01)
            calls["bf16_reconstructed"] = native
            original_k, original_v = reference.materialize(pool, raw, loop, rope, loc, n, original=True)
            original_expected = reference.oracle(q, original_k, original_v, ptr, loc)
            original_native = reference.NativeAttention(original_k, original_v, q, ptr, loc, max_splits=8, dynamic=True)
            torch.testing.assert_close(original_native(), original_expected, atol=.002, rtol=.01)
            calls["bf16_original"] = original_native
            if official:
                # Actual slot23 does not include once-per-forward metadata work;
                # the service benchmark includes all192slots and that overhead.
                plain_fn = lambda: official.forward(q, a.layer+loop*48, ptr, loc, rope, 128**-.5)
                plain_got = plain_fn()
                assert torch.isfinite(plain_got).all()
                calls["original_vq"] = plain_fn
                checks["original_vq"] = {"finite": True, "reference": "unchanged official production reader; distinct codec/numerical contract",
                                          "quality_vs_raw_bf16": reference.metrics(plain_got, original_expected)}
            if centroid_cache is not None:
                centroid_cache.assert_unchanged()
            timing = reference.paired(calls, a.repeats, 32)
            if centroid_cache is not None:
                centroid_cache.assert_unchanged()
            record = dict(batch=b, loop=loop, correctness=checks, timing=timing)
            result["cases"].append(record)
            a.output.write_text(json.dumps(result, indent=2)+"\n")
            print(json.dumps(dict(batch=b, loop=loop, checks=checks, timing_us={key:value["median_ms"]*1000 for key,value in timing.items()})), flush=True)
        del readers, pool, raw, queries, page, official, centroid_cache
    result["passed"] = True
    result["bitwise_control_passed"] = all(v["mismatched_elements"] == 0 for c in result["cases"] for name in extensions for v in c["correctness"][name]["exact_control"].values())
    a.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
