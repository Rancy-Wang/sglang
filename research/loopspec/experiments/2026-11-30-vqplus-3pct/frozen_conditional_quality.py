# SPDX-License-Identifier: Apache-2.0
"""C11 frozen C06 codec: held-out final-query quality at1K/4K/8K contexts.

No fit or kernel change. Candidate output is the independent materialized
codec proxy; original VQ and auxiliary INT4 outputs use production readers.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import torch

import offline_rvq_screen as common
import offline_conditional_screen as codec
from offline_lut_screen import scalar_int4_reference

HERE = Path(__file__).resolve().parent
LENGTHS = (1024, 4096, 8192)
EVAL_REQUESTS = list(range(8, 16))


def prefix_length(a, b):
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


def check_training_overlap(evaluation, training):
    records = []
    for request, tokens in evaluation.items():
        for train_request, train_tokens in training.items():
            shared = prefix_length(tokens, train_tokens)
            shorter = min(len(tokens), len(train_tokens))
            records.append({"eval_request": request, "train_request": train_request,
                "common_prefix_tokens": shared, "shorter_length": shorter})
            if shorter == 0 or shared == shorter:
                raise AssertionError(f"Held-out request{request} is equal to/a full prefix of training request{train_request}")
    return records


def training_identity(args, quality):
    manifest_path = args.training_snapshot / "manifest.json"
    if common.digest(manifest_path) != quality["provenance"]["manifest_sha256"]:
        raise AssertionError("Training snapshot is not the exact C06 provenance manifest")
    manifest = json.loads(manifest_path.read_text())
    entries = {x["request"]: x for x in quality["provenance"]["files"]}
    tokens = {}
    for request in range(8):
        entry = entries[request]
        path = args.training_snapshot / entry["path"]
        if common.digest(path) != entry["sha256"]:
            raise AssertionError("Training identity file hash changed")
        # CPU-only identity audit: these KV tensors are neither fitted nor sent to GPU.
        row = torch.load(path, map_location="cpu", weights_only=True)
        ids = row["input_ids"]
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if digest != entry["input_ids_sha256"] or len(ids) != manifest["length"]:
            raise AssertionError("Training token identity changed")
        tokens[request] = ids
        del row
    rope_path = args.training_snapshot / "rope.pt"
    if common.digest(rope_path) != quality["provenance"]["rope_sha256"]:
        raise AssertionError("Training RoPE hash changed")
    return tokens, torch.load(rope_path, map_location="cpu", weights_only=True)


def original_reader(rows, original_tables, n, reference):
    from sglang.kernels.ops.loopvq.official_attention import OfficialAttention
    pool, raw, queries, ptr, loc = reference.make_pool(rows, original_tables)
    del raw
    pool.layer_num, pool.hp_prefix_tokens, pool.hp_recent_tokens = 192, 8, 64
    for kind in ("k", "v"):
        enc = original_tables[kind].cuda()
        getattr(pool, kind + "_book").cb16 = torch.stack([enc[..., u::4] for u in range(4)]).half().contiguous()
    pool.get_hp_key_buffer = lambda slot: pool.hp_k[slot // 48]
    pool.get_hp_value_buffer = lambda slot: pool.hp_v[slot // 48]
    reader = OfficialAttention(pool, max_batch=8, max_context_len=n)
    reader.k_books = [pool.k_book.cb16[slot // 48] for slot in range(192)]
    reader.v_books = [pool.v_book.cb16[slot // 48] for slot in range(192)]
    reader.metadata.update(ptr, loc, 8)
    return reader, queries, ptr, loc


def page_control(pool, n, reference):
    from sglang.kernels.ops.loopvq.residual_attention import ResidualAttention
    from sglang.kernels.ops.loopvq.residual_attention_paged_cuda import page_pack, page_unpack
    page = copy.copy(pool)
    for kind in ("k", "v"):
        for suffix in ("indices", "residual", "residual_scale"):
            source = getattr(pool, kind + "_" + suffix)
            packed = page_pack(source, layout=2) if suffix == "indices" else torch.stack(
                [page_pack(item, layout=2) for item in source])
            recovered = page_unpack(packed, layout=2) if suffix == "indices" else torch.stack(
                [page_unpack(item, layout=2) for item in packed])
            if not torch.equal(recovered, source):
                raise AssertionError("INT4 page2 roundtrip changed production bytes")
            setattr(page, kind + "_" + suffix, packed)
    reference.bind(page)
    return ResidualAttention(page, max_batch=8, max_context_len=n,
        global_table=True, layout=2, adaptive=False)


def output_errors(output, target):
    common.check_finite(output, "Production reader output")
    delta = output.float() - target.float()
    return {"aggregate_output_rmse_bf16": float(delta.square().mean().sqrt()),
        "output_rmse_bf16": delta.square().mean(-1).sqrt().cpu().tolist(),
        "qk_and_softmax_kl": "not_observed", "fp32_precast_output": "not_observed"}


def context_run(args, snapshot, quality, artifact, learned, training_tokens, training_rope, reference, record, persist):
    input_args = SimpleNamespace(snapshot=snapshot, book=args.book, original_book=args.original_book,
        layer=23, train_requests=[], eval_requests=EVAL_REQUESTS)
    manifest, rows, tables, original_tables, rope = codec.read_inputs(input_args, record, reference)
    n = manifest["length"]
    if n not in LENGTHS or len(rows) != 8 or rope.dtype != torch.float32:
        raise ValueError("Expected the declared eight-request FP32-RoPE context fixture")
    old_manifest = quality["provenance"]["manifest"]
    for name in ("source_sha", "model", "tp_rank", "heads", "full_loops", "trajectory", "book_hashes"):
        if manifest.get(name) != old_manifest.get(name):
            raise AssertionError(f"Capture contract changed at field{name}")
    for name in ("residual_book", "original_book"):
        if record["provenance"][name] != quality["provenance"][name]:
            raise AssertionError(f"Frozen C06 {name} identity changed")
    overlap = min(n, len(training_rope))
    if not torch.equal(rope[:overlap].cpu().view(torch.int32), training_rope[:overlap].view(torch.int32)):
        raise AssertionError("New context RoPE prefix changed its frozen C06 arithmetic inputs")
    tokens = {request: row["input_ids"] for request, row in zip(EVAL_REQUESTS, rows)}
    if any(len(ids) != n for ids in tokens.values()):
        raise AssertionError("Captured token length differs from manifest")
    record["training_prefix_audit"] = check_training_overlap(tokens, training_tokens)
    record["split"] = {"fitting_requests": [], "frozen_fit_requests": list(range(8)),
        "eval_requests": EVAL_REQUESTS, "coded_interval": [8, n - 64], "query": "captured final token only"}
    pool, raw, queries, ptr, loc = reference.make_pool(rows, tables)
    official, oq, optr, oloc = original_reader(rows, original_tables, n, reference)
    if not (torch.equal(queries, oq) and torch.equal(ptr, optr) and torch.equal(loc, oloc)):
        raise AssertionError("Original and residual controls differ in query/HP locations")
    current_reader = page_control(pool, n, reference)
    record["current_int4_dispatch"] = {"payload": current_reader.use_payload(8),
        "grouped": current_reader.use_grouped(8), "payload_capacity": current_reader.payload_capacity}
    record["loops"] = []
    persist(f"context{n}_inputs_verified")
    for loop in range(4):
        variants = {}
        item = {"loop": loop, "reconstruction": [], "packing": {}, "attention": {}, "gates": {}}
        record["loops"].append(item)
        for kind in ("k", "v"):
            actual = raw[kind][loop].reshape(8, n, 8, 128)
            indices = getattr(pool, kind + "_indices")[8:].reshape(8, n, 8, 32)
            parent_table = getattr(pool, kind + "_book").cb16[loop]
            table = learned[f"{kind}/loop{loop}"]
            if not torch.equal(table[:, :, 0].view(torch.int16), parent_table.reshape(256, 256, 4).view(torch.int16)):
                raise AssertionError("Frozen zero child changed the BF16 parent")
            base = reference.centers(indices.flatten(0, 1), parent_table).reshape_as(actual)
            packed, scales, old_value = scalar_int4_reference(actual, base)
            if not torch.equal(packed, getattr(pool, kind + "_residual")[loop, 8:].reshape_as(packed)):
                raise AssertionError("Production INT4 bytes differ from independent scalar reference")
            if not torch.equal(scales.view(torch.int16), getattr(pool, kind + "_residual_scale")[loop, 8:].reshape_as(scales).view(torch.int16)):
                raise AssertionError("Production INT4 scale bits differ from independent scalar reference")
            coded_actual, coded_ids = actual[:, 8:n - 64], indices[:, 8:n - 64]
            children = (codec.select_k(coded_actual, coded_ids, table, rope[8:n - 64]) if kind == "k"
                        else codec.select_v(coded_actual, coded_ids, table))
            decoded, packing = codec.packed_decode(children, coded_ids, table, coded_actual.shape)
            candidate = actual.float().clone()
            candidate[:, 8:n - 64] = decoded.float()
            options = {"int4": old_value, "bf16_parent": base, "conditional_child4": candidate}
            target = common.rotate(actual, rope) if kind == "k" else actual.bfloat16()
            variants[kind] = {"bf16": target}
            for name, values in options.items():
                values[:, :8] = actual[:, :8].float()
                values[:, n - 64:] = actual[:, n - 64:].float()
                served = common.rotate(values, rope) if kind == "k" else values.bfloat16()
                variants[kind][name] = served
                item["reconstruction"].append({"kind": kind, "method": name,
                    "request_order": EVAL_REQUESTS, "head_order": manifest["heads"],
                    "served_coded": common.error_by_head(served[:, 8:n - 64], target[:, 8:n - 64])})
            guarantee = codec.local_check(variants[kind]["conditional_child4"][:, 8:n - 64],
                variants[kind]["bf16_parent"][:, 8:n - 64], target[:, 8:n - 64], kind)
            parents = codec.parent_rows(coded_ids).long()
            eligible = artifact["supports"][kind]["eligible"].cuda().gather(1, parents)
            if bool((children[~eligible] != 0).any()):
                raise AssertionError("Frozen unsupported parent lost zero-child tie fallback")
            item["packing"][kind] = {**packing, **guarantee,
                "eligible_token_fraction": float(eligible.float().mean()),
                "eligible_token_child_zero_fraction": float((children[eligible] == 0).float().mean()) if bool(eligible.any()) else None,
                "production_int4_bytes_and_scales": "bit_exact"}
            del options, old_value, packed, scales, base, candidate, decoded, children, parents, eligible
            persist(f"context{n}_loop{loop}_{kind}_decoded")
        dense_k, dense_v = reference.materialize(pool, raw, loop, rope, loc, n)
        for kind, dense in (("k", dense_k), ("v", dense_v)):
            if not torch.equal(dense[loc.long()].reshape(8, n, 8, 128).view(torch.int16), variants[kind]["int4"].view(torch.int16)):
                raise AssertionError("Independent INT4 materialization differs from current deployed codec")
        q = queries[loop]
        teacher_score = torch.einsum("rhd,rnhd->rhn", q.float(), variants["k"]["bf16"].float()) / math.sqrt(128)
        teacher_p = teacher_score.log_softmax(-1).exp()
        teacher_out = torch.einsum("rhn,rnhd->rhd", teacher_p, variants["v"]["bf16"].float()).bfloat16()
        original_out = official.forward(q, 23 + loop * 48, ptr, loc, rope, 128 ** -.5)
        current_out = current_reader.forward(q, loop, ptr, loc, rope, 128 ** -.5)
        torch.testing.assert_close(current_out, reference.oracle(q, dense_k, dense_v, ptr, loc), atol=.002, rtol=.01)
        item["original_vq"] = {**output_errors(original_out, teacher_out),
            "reader": "unchanged OfficialAttention", "book": "actual original-trained FP16"}
        item["current_int4_actual_reader"] = {**output_errors(current_out, teacher_out),
            "reader": "unchanged page2 ResidualAttention", "role": "auxiliary output-only control; B remains C06 materialized definition"}
        current = None
        for name in ("int4", "bf16_parent", "conditional_child4"):
            metrics = common.attention_metrics(q, variants["k"][name], variants["v"][name],
                variants["k"]["bf16"], variants["v"]["bf16"])
            item["attention"][name] = {"request_order": EVAL_REQUESTS, "head_order": manifest["heads"], **metrics}
            if name == "int4":
                current = metrics
            original_rmse = item["original_vq"]["aggregate_output_rmse_bf16"]
            candidate_rmse = metrics["aggregate_output_rmse_bf16"]
            item["gates"][name] = {
                "A_output_proxy_vs_actual_original_vq": candidate_rmse < original_rmse,
                "B_output_and_kl_vs_materialized_int4": candidate_rmse <= current["aggregate_output_rmse_bf16"] and
                    metrics["aggregate_softmax_kl"] <= current["aggregate_softmax_kl"],
                "output_rmse_ratio_vs_original_vq": candidate_rmse / original_rmse if original_rmse else None,
                "output_rmse_ratio_vs_materialized_int4": candidate_rmse / current["aggregate_output_rmse_bf16"] if current["aggregate_output_rmse_bf16"] else None,
                "softmax_kl_ratio_vs_materialized_int4": metrics["aggregate_softmax_kl"] / current["aggregate_softmax_kl"] if current["aggregate_softmax_kl"] else None,
                "request_head_output_regressions_vs_int4": sum(a > b for aa, bb in zip(metrics["attention_output_rmse_bf16"], current["attention_output_rmse_bf16"]) for a, b in zip(aa, bb)),
                "request_head_output_regressions_vs_original": sum(a > b for aa, bb in zip(metrics["attention_output_rmse_bf16"], item["original_vq"]["output_rmse_bf16"]) for a, b in zip(aa, bb)),
                "request_head_kl_regressions_vs_int4": sum(a > b for aa, bb in zip(metrics["softmax_kl_teacher_to_candidate"], current["softmax_kl_teacher_to_candidate"]) for a, b in zip(aa, bb))}
        item["complete"] = True
        persist(f"context{n}_loop{loop}_complete")
        print(json.dumps({"length": n, "loop": loop, "candidate": item["gates"]["conditional_child4"]}), flush=True)
        del variants, dense_k, dense_v, current_out, original_out, teacher_score, teacher_p, teacher_out
    record["complete"] = True
    torch.cuda.synchronize()
    return tokens


def run(args, result, persist):
    quality = json.loads(args.quality_json.read_text())
    if quality.get("status") != "complete" or not quality.get("passed") or quality.get("format") != codec.FORMAT:
        raise AssertionError("Complete matching C06 evidence required")
    if quality["arguments"]["layer"] != 23 or quality["arguments"]["train_requests"] != list(range(8)) or quality["arguments"]["eval_requests"] != EVAL_REQUESTS:
        raise AssertionError("C11 requires the unchanged C06 layer23/train0..7/eval8..15 split")
    expected_helpers = {codec.__file__: quality["environment"]["script_sha256"],
        common.__file__: quality["environment"]["metric_helper_sha256"],
        HERE / "offline_lut_screen.py": quality["environment"]["int4_helper_sha256"]}
    for path, expected in expected_helpers.items():
        if common.digest(path) != expected:
            raise AssertionError(f"Frozen C06 helper changed: {path}")
    if common.digest(args.tables) != quality["table_artifact"]["sha256"]:
        raise AssertionError("C06 table artifact hash mismatch")
    artifact = torch.load(args.tables, map_location="cpu", weights_only=True)
    if not artifact.get("complete") or artifact.get("format") != codec.FORMAT or artifact["provenance"] != quality["provenance"]:
        raise AssertionError("Frozen C06 artifact provenance mismatch")
    training_tokens, training_rope = training_identity(args, quality)
    snapshots = {}
    for folder in args.snapshots:
        manifest = json.loads((folder / "manifest.json").read_text())
        n = manifest["length"]
        if n in snapshots or n not in LENGTHS:
            raise ValueError("Exactly one each of1024,4096,8192 is required")
        snapshots[n] = folder
    if set(snapshots) != set(LENGTHS):
        raise ValueError("All three predeclared contexts are required")
    sys.path.insert(0, str(HERE.parent / "2026-11-27-residualquant-profile"))
    from run_isolated import bootstrap, OLD
    bootstrap()
    sys.path.insert(0, str(OLD))
    import diagnose_paged as reference
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("C11 requires the existing supported SM80 GPU environment")
    source_paths = {"pack": common.SRC / "srt/mem_cache/loopvq_pack.py",
        "encoder": common.SRC / "kernels/ops/loopvq/encode.py",
        "residual_encoder": common.SRC / "kernels/ops/loopvq/residual_encode.py",
        "official_attention": common.SRC / "kernels/ops/loopvq/official_attention.py",
        "official_quant": common.SRC / "kernels/ops/loopvq/official_quant_cuda.py",
        "official_hp": common.SRC / "kernels/ops/loopvq/official_hp.py",
        "official_reduce": common.SRC / "kernels/ops/loopvq/official_reduce.py",
        "materialized_reference": OLD / "diagnose_paged.py"}
    source_hashes = {name: common.digest(path) for name, path in source_paths.items()}
    if source_hashes != quality["environment"]["source_hashes"]:
        raise AssertionError("Frozen C06 encoder/official reader/materialized helper source changed")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(min(1., (16 << 30) / torch.cuda.get_device_properties(0).total_memory))
    wanted = {f"{kind}/loop{loop}" for kind in ("k", "v") for loop in range(4)}
    if set(artifact["tables"]) != wanted:
        raise AssertionError("C06 needs all eight frozen tables")
    learned = {}
    for name, table in artifact["tables"].items():
        if table.shape != (256, 256, 16, 4) or table.dtype != torch.bfloat16 or not bool(torch.isfinite(table).all()):
            raise AssertionError("Invalid frozen BF16 table")
        learned[name] = table.contiguous().cuda()
    result["environment"] = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "sm": list(torch.cuda.get_device_capability()),
        "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=common.ROOT, text=True).strip(),
        "script_sha256": common.digest(__file__), "source_hashes": source_hashes,
        "current_int4_reader_sha256": common.digest(common.SRC / "kernels/ops/loopvq/residual_attention.py"),
        "tf32": False, "allocator_cap_bytes": 16 << 30}
    result["frozen_artifact"] = {"table_sha256": common.digest(args.tables),
        "quality_json_sha256": common.digest(args.quality_json), "format": codec.FORMAT,
        "selector_sha256": common.digest(codec.__file__), "metric_sha256": common.digest(common.__file__),
        "refit": False, "training_snapshot_manifest_sha256": quality["provenance"]["manifest_sha256"]}
    previous_tokens = {}
    for n in LENGTHS:
        record = {"length": n, "snapshot": str(snapshots[n]), "complete": False}
        result["contexts"].append(record)
        tokens = context_run(args, snapshots[n], quality, artifact, learned, training_tokens, training_rope, reference, record, persist)
        for old_n, old_tokens in previous_tokens.items():
            result["same_request_context_prefix_relations"].extend({"request": request,
                "lengths": [old_n, n], "common_prefix_tokens": prefix_length(old_tokens[request], tokens[request]),
                "complete_shorter_prefix": prefix_length(old_tokens[request], tokens[request]) == min(old_n, n)}
                for request in EVAL_REQUESTS)
        previous_tokens[n] = tokens
        gc.collect()
        torch.cuda.empty_cache()
        persist(f"context{n}_complete")
    candidates = [loop["gates"]["conditional_child4"] for record in result["contexts"] for loop in record["loops"]]
    if len(candidates) != 12 or not all(record["complete"] for record in result["contexts"]):
        raise AssertionError("Incomplete predeclared context/loop matrix")
    result["summary"] = {"context_loop_cases": 12, "final_query_instances": 3 * 4 * 8,
        "A_passed_cases": sum(x["A_output_proxy_vs_actual_original_vq"] for x in candidates),
        "B_passed_cases": sum(x["B_output_and_kl_vs_materialized_int4"] for x in candidates),
        "independence": "Shared requests/prefixes across context lengths can be correlated;96 query instances are not96 independent prompts"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, nargs=3, required=True)
    for name in ("training-snapshot", "book", "original-book", "tables", "quality-json", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--wall-seconds", type=int, default=900)
    args = parser.parse_args()
    if not 1 <= args.wall_seconds <= 900:
        parser.error("C11 wall budget must be1..900seconds")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "starting", "passed": False, "contexts": [], "same_request_context_prefix_relations": [],
        "arguments": {key: [str(p) for p in value] if isinstance(value, list) else str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()},
        "limitations": ["Layer23 final queries on BF16 teacher histories;not full-model accuracy or compressed rollout",
            "Frozen C06 codec and selection;no refit or training updates",
            "Materialized candidate metrics;C08/C09 B16N2048 reader is not generalized by this test",
            "A compares with actual original VQ output;B separately compares materialized current INT4 output and KL",
            "Production INT4 output is auxiliary;original/INT4 internal QK and KL not observed",
            "Contexts and prompt prefixes may be correlated;no statistical independence claim",
            "No kernel speed measurement;allocator cap excludes driver/extension memory"]}
    started = time.monotonic()
    def persist(stage):
        result["stage"], result["elapsed_seconds"] = stage, time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        common.atomic_json(args.output, result)
    def alarm(signum, frame):
        raise TimeoutError("C11 15minute wall budget exhausted")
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
