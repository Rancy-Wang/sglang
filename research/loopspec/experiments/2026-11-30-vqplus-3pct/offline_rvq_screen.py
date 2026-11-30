"""Held-out codec screening on captured teacher KV; not model accuracy or timing.

No model is loaded. Parent assignment and the INT4 control use unchanged
production encoders. Residual dictionaries are fitted only on training requests.
The FP16-parent control uses the same materialized attention arithmetic as the
other controls, not official_quant_cuda's Q/RoPE rearrangement.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "python/sglang"
METHODS = ("bf16", "vq_bf16_parent", "vq_fp16_matched_reference", "int4",
           "rvq4_g4_bf16_composed", "rvq8_g2_fp32_composed")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_finite(x, label):
    if not torch.isfinite(x).all():
        raise AssertionError(f"Nonfinite tensor: {label}")


def rotate(x, rope):
    # x: [requests, tokens, heads, 128], coefficients are FP32.
    c, s = rope.chunk(2, -1)
    c = c.repeat(1, 2)[None, :, None, :]
    s = s.repeat(1, 2)[None, :, None, :]
    x = x.float()
    return (x * c + torch.cat((-x[..., 64:], x[..., :64]), -1) * s).bfloat16()


def error_by_head(x, reference):
    # Returns arrays [request, head]; both inputs [request, token, head, dim].
    delta = x.float() - reference.float()
    check_finite(delta, "reconstruction error")
    mse = delta.square().mean((1, 3))
    ref_mse = reference.float().square().mean((1, 3))
    return {"mse": mse.cpu().tolist(),
            "rmse": mse.sqrt().cpu().tolist(),
            "max_abs": delta.abs().amax((1, 3)).cpu().tolist(),
            "reference_rms": ref_mse.sqrt().cpu().tolist(),
            "aggregate_rmse": float(mse.mean().sqrt())}


def group_rows(x, group_size):
    # [request, token, head, dim] -> [head * group, request * token, group_size]
    r, n, h, d = x.shape
    return x.reshape(r * n, h, d // group_size, group_size).permute(1, 2, 0, 3).reshape(
        h * (d // group_size), r * n, group_size).contiguous()


def ungroup_rows(x, shape):
    r, n, h, d = shape
    width = x.shape[-1]
    return x.reshape(h, d // width, r * n, width).permute(2, 0, 1, 3).reshape(shape)


def nearest_residual(x, centers):
    # [group, sample, dim] and [group, centroid, dim], FP32 distances.
    distances = x.square().sum(-1, keepdim=True)
    distances = distances + centers.square().sum(-1)[:, None, :]
    distances = distances - 2 * torch.bmm(x, centers.transpose(1, 2))
    return distances.argmin(-1)


def fit_dictionary(errors, clusters, iterations, seed, progress):
    """Chunked Lloyd fit; zero is immutable, empty clusters keep their old value."""
    groups, samples, width = errors.shape
    if samples < clusters:
        raise ValueError("Need at least as many training samples as centroids")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randperm(samples, generator=generator)[:clusters - 1].to(errors.device)
    result = torch.zeros(groups, clusters, width, dtype=torch.float32, device=errors.device)
    for first in range(0, groups, 16):
        x = errors[first:first + 16].float()
        centers = torch.cat((torch.zeros_like(x[:, :1]), x[:, initial]), 1).bfloat16().float()
        for iteration in range(iterations):
            labels = nearest_residual(x, centers)
            sums = torch.zeros_like(centers)
            counts = torch.zeros(centers.shape[:2], device=x.device)
            sums.scatter_add_(1, labels[..., None].expand(-1, -1, width), x)
            counts.scatter_add_(1, labels, torch.ones_like(labels, dtype=torch.float32))
            means = sums / counts.clamp_min(1)[..., None]
            centers = torch.where((counts > 0)[..., None], means, centers).bfloat16().float()
            centers[:, 0].zero_()
        check_finite(centers, "trained dictionary")
        result[first:first + 16] = centers
        progress(first + len(x), groups)
    return result.bfloat16()


def decode_dictionary(actual, base, dictionary, group_size, bf16_composed):
    """Select on exact composed pre-RoPE error, including a zero fallback.

    For the 16-entry table enumerate actual BF16-composed candidates. The
    256-entry table first uses residual distances, then checks the selected
    reconstruction against the zero choice using the actual FP32 composition.
    Thus numerical cancellation in the norm expansion cannot lose the zero
    baseline. This is not a guarantee about post-RoPE or full-model error.
    """
    shape = actual.shape
    x = group_rows(actual.float(), group_size)
    b = group_rows(base.float(), group_size)
    output = torch.empty_like(x)
    chosen = torch.empty(x.shape[:2], dtype=torch.uint8, device=x.device)
    zero_fallbacks = 0
    for first in range(0, x.shape[0], 16):
        table = dictionary[first:first + 16].float()
        for begin in range(0, x.shape[1], 1024):
            xx = x[first:first + 16, begin:begin + 1024]
            bb = b[first:first + 16, begin:begin + 1024]
            if bf16_composed:
                candidates = (bb[:, :, None] + table[:, None]).bfloat16().float()
                labels = (candidates - xx[:, :, None]).square().sum(-1).argmin(-1)
                decoded = candidates.gather(2, labels[..., None, None].expand(
                    -1, -1, 1, group_size)).squeeze(2)
            else:
                labels = nearest_residual(xx - bb, table)
                residual = table.gather(1, labels[..., None].expand(-1, -1, group_size))
                decoded = bb + residual
            base_loss = (xx - bb).square().sum(-1)
            selected_loss = (xx - decoded).square().sum(-1)
            worse = selected_loss > base_loss
            zero_fallbacks += int(worse.sum())
            decoded = torch.where(worse[..., None], bb, decoded)
            labels = torch.where(worse, 0, labels)
            if not ((xx - decoded).square().sum(-1) <= base_loss).all():
                raise AssertionError("Zero candidate reconstruction guarantee failed")
            output[first:first + 16, begin:begin + 1024] = decoded
            chosen[first:first + 16, begin:begin + 1024] = labels.byte()
    return ungroup_rows(output, shape), {"zero_fallbacks": zero_fallbacks,
        "zero_fraction": float((chosen == 0).float().mean()),
        "indices_sha256": hashlib.sha256(chosen.cpu().numpy().tobytes()).hexdigest()}


def attention_metrics(q, k, v, teacher_k, teacher_v):
    # q [request,head,dim], k/v [request,token,head,dim].
    score = torch.einsum("rhd,rnhd->rhn", q.float(), k.float()) / math.sqrt(128)
    truth = torch.einsum("rhd,rnhd->rhn", q.float(), teacher_k.float()) / math.sqrt(128)
    lp, lt = score.log_softmax(-1), truth.log_softmax(-1)
    p, pt = lp.exp(), lt.exp()
    out = torch.einsum("rhn,rnhd->rhd", p, v.float())
    target = torch.einsum("rhn,rnhd->rhd", pt, teacher_v.float())
    delta = score - truth
    out_delta = out - target
    out_bf16_delta = out.bfloat16().float() - target.bfloat16().float()
    raw_kl = (pt * (lt - lp)).sum(-1)
    for name, tensor in (("score", score), ("output", out), ("softmax KL", raw_kl)):
        check_finite(tensor, name)
    return {"qk_rmse": delta.square().mean(-1).sqrt().cpu().tolist(),
        "qk_max_abs": delta.abs().amax(-1).cpu().tolist(),
        "softmax_kl_teacher_to_candidate": raw_kl.clamp_min(0).cpu().tolist(),
        "softmax_kl_raw_min": float(raw_kl.min()),
        "attention_output_rmse_fp32": out_delta.square().mean(-1).sqrt().cpu().tolist(),
        "attention_output_max_abs_fp32": out_delta.abs().amax(-1).cpu().tolist(),
        "attention_output_rmse_bf16": out_bf16_delta.square().mean(-1).sqrt().cpu().tolist(),
        "aggregate_qk_rmse": float(delta.square().mean().sqrt()),
        "aggregate_softmax_kl": float(raw_kl.clamp_min(0).mean()),
        "aggregate_output_rmse_fp32": float(out_delta.square().mean().sqrt()),
        "aggregate_output_rmse_bf16": float(out_bf16_delta.square().mean().sqrt())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--train-requests", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--eval-requests", type=int, nargs="+", default=list(range(8, 16)))
    parser.add_argument("--max-train-tokens", type=int, default=4096)
    parser.add_argument("--lloyd-iters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Do not overwrite existing evidence: {args.output}")
    started = time.monotonic()
    result = {"status": "starting", "passed": False, "arguments": vars(args).copy(),
        "limitations": ["One captured teacher layer; no compressed autoregressive rollout",
                        "Only final-token query from each captured request",
                        "No full-model accuracy, final-output KL, or runtime speed claim",
                        "FP16 parent uses matched materialized attention, not official CUDA arithmetic",
                        "Parent-only controls use the manifest-matching book, not a separate original-VQ-trained book"],
        "reconstruction": [], "attention": [], "fit_progress": {}}
    result["arguments"] = {k: str(v) if isinstance(v, Path) else v
                           for k, v in result["arguments"].items()}

    def persist(stage):
        result["stage"] = stage
        result["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized():
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        atomic_json(args.output, result)

    def timeout_handler(signum, frame):
        raise TimeoutError(f"C01 wall budget exceeded: {args.wall_seconds}s")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(args.wall_seconds)
    try:
        with torch.inference_mode():
            run(args, result, persist)
        result["status"] = "complete"
        result["passed"] = True  # Harness completion, not algorithmic quality promotion.
        persist("complete")
    except BaseException as error:
        result["status"] = "timeout" if isinstance(error, TimeoutError) else "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        persist("incomplete")
        raise
    finally:
        signal.alarm(0)


def run(args, result, persist):
    if not torch.cuda.is_available():
        raise RuntimeError("This screen requires the selected GPU environment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    if args.lloyd_iters < 1 or args.max_train_tokens < 256 or args.wall_seconds < 1:
        raise ValueError("Invalid fit/budget settings")
    train_ids, eval_ids = args.train_requests, args.eval_requests
    if not train_ids or not eval_ids or set(train_ids) & set(eval_ids):
        raise ValueError("Training and validation requests must be nonempty and disjoint")
    if len(set(train_ids)) != len(train_ids) or len(set(eval_ids)) != len(eval_ids):
        raise ValueError("Duplicate request IDs")
    manifest_path = args.snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    n = manifest["length"]
    if n < 80 or n % 8 or manifest["full_loops"] != 4:
        raise ValueError("Expected page8, R4, HP8+64 snapshot")
    paths = {
        "pack": SRC / "srt/mem_cache/loopvq_pack.py",
        "encoder": SRC / "kernels/ops/loopvq/encode.py",
        "residual_encoder": SRC / "kernels/ops/loopvq/residual_encode.py"}
    pack = module_from_file("c01_pack", paths["pack"])
    encoder = module_from_file("c01_encoder", paths["encoder"])
    residual_encoder = module_from_file("c01_residual_encoder", paths["residual_encoder"])
    result["environment"] = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
        "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_hashes": {k: digest(v) for k, v in paths.items()},
        "script_sha256": digest(__file__), "tf32": False}
    result["provenance"] = {"manifest_sha256": digest(manifest_path), "manifest": manifest,
        "rope_sha256": digest(args.snapshot / "rope.pt"), "files": [], "books": {}}
    for filename in ("codebook.pt", "vq_v_codebook.pt"):
        actual_hash = digest(args.book / filename)
        if actual_hash != manifest["book_hashes"][filename]:
            raise AssertionError(f"Book does not match capture manifest: {args.book / filename}")
        result["provenance"]["books"][filename] = actual_hash
    files = {row["request"]: row for row in manifest["files"] if row["layer"] == args.layer}
    if any(i not in files for i in train_ids + eval_ids):
        raise ValueError("Missing requested layer/request in snapshot")
    rows, token_hashes = [], {}
    for request in train_ids + eval_ids:
        item = files[request]
        path = args.snapshot / item["path"]
        if digest(path) != item["sha256"]:
            raise AssertionError(f"Snapshot hash mismatch: {path}")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if any(row[k].shape != (4, n, 8, 128) for k in ("k", "v")) or row["q"].shape != (4, 8, 128):
            raise ValueError("Unexpected captured tensor shape")
        token_hash = hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest()
        token_hashes[request] = token_hash
        result["provenance"]["files"].append({**item, "input_ids_sha256": token_hash})
        rows.append(row)
    if {token_hashes[i] for i in train_ids} & {token_hashes[i] for i in eval_ids}:
        raise AssertionError("Training/validation input token IDs overlap")
    if len(set(token_hashes.values())) != len(token_hashes):
        raise AssertionError("Duplicate prompt token IDs within the selected snapshot")
    train_count, eval_count = len(train_ids), len(eval_ids)
    result["split"] = {"train_requests": train_ids, "eval_requests": eval_ids,
        "coded_interval": [8, n - 64], "query": "captured final token only"}
    result["fit_reproducibility"] = (
        "Seed fixes sample selection and initialization; CUDA scatter_add FP32 "
        "reductions may have nondeterministic last-bit differences")
    rope = torch.load(args.snapshot / "rope.pt", map_location="cpu", weights_only=True).cuda()
    if rope.shape != (n, 128):
        raise ValueError("Unexpected RoPE table")
    query = torch.stack([r["q"] for r in rows[train_count:]], 1).cuda()
    served, dictionaries = {}, {}
    result["codec_contracts"] = {
        "rvq4_g4_bf16_composed": "BF16(BF16_parent + BF16_residual), then FP32 K RoPE and BF16",
        "rvq8_g2_fp32_composed": "FP32(BF16_parent + BF16_residual), then FP32 K RoPE and BF16",
        "int4": "Unchanged production INT4[-7,7]/group32/FP16-scale with FP32 composition",
        "vq_fp16_matched_reference": "FP16 parents, same explicit materialized RoPE/BF16 as other controls"}
    persist("inputs_verified")
    for kind, filename in (("k", "codebook.pt"), ("v", "vq_v_codebook.pt")):
        book_path = args.book / filename
        book_hash = digest(book_path)
        if book_hash != manifest["book_hashes"][filename]:
            raise AssertionError(f"Book does not match capture manifest: {book_path}")
        result["provenance"]["books"][filename] = book_hash
        blob = torch.load(book_path, map_location="cpu", weights_only=True)
        h0 = manifest["tp_rank"] * 8
        enc = pack.build_coupled_codebook(blob["codebooks"], 48, 4, 4, 4, 16, 128)[
            args.layer, h0:h0 + 8].contiguous().cuda()
        del blob
        raw = torch.stack([r[kind] for r in rows], 1).cuda()  # [loop, request, token, head, dim]
        raw_flat = raw.flatten(1, 2)
        total_tokens = raw_flat.shape[1]
        loc = torch.arange(total_tokens, dtype=torch.int32, device="cuda")
        indices = torch.empty(total_tokens, 8, 32, dtype=torch.uint8, device="cuda")
        encoder.encode_steps(list(raw_flat.unbind()), enc, indices, loc)
        cb = torch.stack([enc[..., u::4] for u in range(4)]).bfloat16().contiguous()
        packed = torch.empty(4, total_tokens, 8, 64, dtype=torch.uint8, device="cuda")
        scales = torch.empty(4, total_tokens, 8, 4, dtype=torch.float16, device="cuda")
        residual_encoder.encode_residual_steps(list(raw_flat.unbind()), indices, cb, packed, scales, loc, 0)
        served[kind] = {method: [] for method in METHODS}
        for loop in range(4):
            h = torch.arange(8, device="cuda")[None, :, None]
            g = torch.arange(32, device="cuda")[None, None, :]
            base = cb[loop][h, g, indices.long()].flatten(-2).float().reshape_as(raw[loop])
            fp16_parent = enc[..., loop::4][h, g, indices.long()].flatten(-2).float().reshape_as(raw[loop])
            error = (raw[loop].float() - base).reshape(-1, 8, 4, 32)
            expected_scale = (error.abs().amax(-1) / 7).half().clamp_min(torch.finfo(torch.float16).tiny)
            codes = (error / expected_scale.float()[..., None]).round().clamp(-7, 7).int().flatten(-2)
            expected_packed = ((codes[..., ::2] & 15) | ((codes[..., 1::2] & 15) << 4)).byte()
            torch.testing.assert_close(scales[loop], expected_scale, rtol=0, atol=0)
            torch.testing.assert_close(packed[loop], expected_packed, rtol=0, atol=0)
            int4 = base + (codes.float() * expected_scale.float().repeat_interleave(32, -1)).reshape_as(base)
            valid_raw = raw[loop, train_count:].float()
            valid_base = base[train_count:]
            candidates = {"bf16": valid_raw, "vq_bf16_parent": valid_base,
                "vq_fp16_matched_reference": fp16_parent[train_count:], "int4": int4[train_count:]}
            for name, width, clusters, composed in (
                ("rvq4_g4_bf16_composed", 4, 16, True),
                ("rvq8_g2_fp32_composed", 2, 256, False)):
                train_errors = group_rows(raw[loop, :train_count, 8:n - 64].float()
                                          - base[:train_count, 8:n - 64], width)
                generator = torch.Generator().manual_seed(args.seed)
                sample_idx = torch.randperm(train_errors.shape[1], generator=generator)[
                    :args.max_train_tokens].to("cuda")
                train_errors = train_errors[:, sample_idx].contiguous()
                fit_key = f"{kind}/loop{loop}/{name}"

                def progress(done, total):
                    result["fit_progress"][fit_key] = {"groups_done": done, "groups_total": total,
                        "training_samples_per_group": train_errors.shape[1]}
                    persist("fitting:" + fit_key)

                dictionary = fit_dictionary(train_errors, clusters, args.lloyd_iters,
                                            args.seed + loop * 101 + (kind == "v") * 1009, progress)
                decoded, encoding_stats = decode_dictionary(valid_raw[:, 8:n - 64],
                    valid_base[:, 8:n - 64], dictionary, width, composed)
                x = valid_raw.clone()
                x[:, 8:n - 64] = decoded
                candidates[name] = x
                dictionaries[fit_key] = dictionary.cpu()
                result["fit_progress"][fit_key].update(encoding_stats)
                result["fit_progress"][fit_key]["dictionary_shape"] = list(dictionary.shape)
                del train_errors, dictionary, decoded
            target_served = rotate(valid_raw, rope) if kind == "k" else valid_raw.bfloat16()
            for name, x in candidates.items():
                x = x.clone()
                x[:, :8] = valid_raw[:, :8]
                x[:, n - 64:] = valid_raw[:, n - 64:]
                y = rotate(x, rope) if kind == "k" else x.bfloat16()
                served[kind][name].append(y)
                result["reconstruction"].append({"kind": kind, "loop": loop, "method": name,
                    "request_order": eval_ids, "head_order": manifest["heads"],
                    "pre_rope_coded": error_by_head(x[:, 8:n - 64], valid_raw[:, 8:n - 64]),
                    "served_coded": error_by_head(y[:, 8:n - 64], target_served[:, 8:n - 64])})
            persist(f"reconstruction:{kind}/loop{loop}")
            partial_path = args.output.with_suffix(".dictionaries.partial.pt")
            temporary_path = partial_path.with_suffix(".tmp")
            torch.save({"dictionaries": dictionaries, "complete": False,
                        "train_requests": train_ids, "eval_requests": eval_ids,
                        "snapshot_manifest_sha256": result["provenance"]["manifest_sha256"],
                        "contracts": result["codec_contracts"]}, temporary_path)
            temporary_path.replace(partial_path)
            print(json.dumps({"kind": kind, "loop": loop, "stage": "reconstruction_complete",
                              "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
        del raw, raw_flat, packed, scales, indices, cb, enc
    for loop in range(4):
        for name in METHODS:
            item = attention_metrics(query[loop], served["k"][name][loop], served["v"][name][loop],
                                     served["k"]["bf16"][loop], served["v"]["bf16"][loop])
            result["attention"].append({"loop": loop, "method": name, "request_order": eval_ids,
                "head_order": manifest["heads"], **item})
        persist(f"attention:loop{loop}")
    dictionary_path = args.output.with_suffix(".dictionaries.pt")
    if dictionary_path.exists():
        raise FileExistsError(f"Do not overwrite trained dictionaries: {dictionary_path}")
    torch.save({"dictionaries": dictionaries, "train_requests": train_ids, "eval_requests": eval_ids,
                "snapshot_manifest_sha256": result["provenance"]["manifest_sha256"],
                "contracts": result["codec_contracts"], "arguments": result["arguments"]}, dictionary_path)
    result["dictionary_artifact"] = {"path": str(dictionary_path), "sha256": digest(dictionary_path)}
    result["int4_production_equivalence"] = {"packed_codes": "bit_exact", "fp16_scales": "bit_exact",
        "kinds": 2, "loops": 4, "requests": train_count + eval_count, "tokens_per_request": n}
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
