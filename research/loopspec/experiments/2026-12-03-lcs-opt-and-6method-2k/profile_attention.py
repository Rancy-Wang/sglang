"""Same-value attention microbench; source AST extraction never loads weights.

Timings use repeated captured calls and synchronized CUDA events. Metadata is
compiler resource usage, not a measurement of achieved occupancy. AR performs
one query over the shared prefix; MQ additionally evaluates causal tail rows.
"""
import argparse
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import types

LB = Path("/homes/ruoxi07/experiments/loopburst-20261201/scripts")


def original_kernel(filename, name):
    path = LB / filename
    source = path.read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = types.ModuleType(f"profile_original_{name}")
    module.__file__ = str(path)
    module.__dict__.update(torch=torch, triton=triton, tl=tl)
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), module.__dict__)
    return getattr(module, name)


def resources(kernel):
    if kernel is None:
        return None
    cubin = kernel.asm.get("cubin")
    artifact = None
    if cubin:
        artifact = ASSEMBLY / (hashlib.sha256(cubin).hexdigest()[:20] + ".cubin")
        artifact.write_bytes(cubin)
    return {"name": kernel.name, "n_regs": getattr(kernel, "n_regs", None),
            "n_spills": getattr(kernel, "n_spills", None),
            "shared_bytes": kernel.metadata.shared, "num_warps": kernel.metadata.num_warps,
            "num_stages": kernel.metadata.num_stages, "cubin": str(artifact) if artifact else None}


def timed(call):
    compiled = call()
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(32):
            call()
    values = []
    for _ in range(3):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / 640)
    return {"ms": statistics.median(values), "samples_ms": values,
            "resources": resources(compiled) if hasattr(compiled, "metadata") else None}


def shape(kind, batch, layout, output):
    h, kh, d, width = {"ouro": (16, 16, 128, 4), "raven": (32, 8, 64, 8),
                       "huginn": (55, 55, 96, 8)}[kind]
    b, length, rows = batch, 2048, width + 1
    pad = triton.next_power_of_2(d)
    torch.manual_seed(20261203)
    q = torch.randn((b, rows, h, d), device="cuda", dtype=torch.bfloat16)
    keys = torch.randn((b, length + 2 * width, kh, d), device="cuda", dtype=torch.bfloat16)
    vals = torch.randn_like(keys)
    # Standalone keeps eight sink tokens outside its contiguous prefix.
    kp, vp = [x[:, 8:length].permute(0, 2, 1, 3).contiguous() for x in (keys, vals)]
    sinkk, sinkv = [x[:, :8].permute(0, 2, 1, 3).contiguous() for x in (keys, vals)]
    vk, vv = [x[:, length:length + width].contiguous() for x in (keys, vals)]
    sk, sv = [x[:, length + width:].contiguous() for x in (keys, vals)]
    standalone_vk, standalone_vv, standalone_sk, standalone_sv = [
        torch.zeros((b, kh, 16, d), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    for target, source in zip((standalone_vk, standalone_vv, standalone_sk, standalone_sv), (vk, vv, sk, sv)):
        target[:, :, :width].copy_(source.permute(0, 2, 1, 3))
    mask = torch.zeros((b, rows, 2 * width), device="cuda", dtype=torch.int8)
    for r in range(rows):
        mask[:, r, :min(r + 1, width)] = 1
    mask[:, -1, width:width + 2] = 1
    oldmask = torch.zeros((b, rows, 40 if kind != "ouro" else 28), device="cuda", dtype=torch.int8)
    oldmask[:, :, :8] = 1
    oldmask[:, :, 8:8 + width] = mask[:, :, :width]
    oldmask[:, :, 24:24 + (width if kind != "ouro" else 4)] = mask[:, :, width:]
    count = b * (length + 2 * width)
    logical = torch.arange(count, device="cuda", dtype=torch.int64).view(b, -1)
    mapping = torch.randperm(count, device="cuda") if layout == "shuffled" else logical.flatten()
    k = torch.empty((count, kh, d), device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    k[mapping] = keys.reshape(count, kh, d)
    v[mapping] = vals.reshape(count, kh, d)
    table = torch.cat((torch.zeros_like(logical[:1]), logical), 0).int()
    owners = torch.arange(1, b + 1, device="cuda", dtype=torch.int64)
    depth_map = mapping.unsqueeze(0).repeat(4, 1).int()
    depths = torch.zeros((b, rows), device="cuda", dtype=torch.int64)
    lengths = torch.full((b,), length, device="cuda", dtype=torch.int32)
    old_lengths = lengths - 8
    tail = logical[:, length:].contiguous().int()
    out = torch.empty_like(q)
    oldout = torch.empty_like(q)
    # FP32 mathematical attention for error reporting, outside all timed regions.
    ref = []
    for r in range(rows):
        allowed = torch.cat((torch.ones((b, length), device="cuda", dtype=torch.bool), mask[:, r].bool()), 1)
        expandedk = keys.repeat_interleave(h // kh, dim=2).permute(0, 2, 1, 3).float()
        expandedv = vals.repeat_interleave(h // kh, dim=2).permute(0, 2, 1, 3).float()
        scores = torch.einsum("bhd,bhld->bhl", q[:, r].float(), expandedk) * d ** -.5
        probs = scores.masked_fill(~allowed[:, None], -float("inf")).softmax(-1)
        ref.append(torch.einsum("bhl,bhld->bhd", probs, expandedv))
    reference = torch.stack(ref, 1)
    del expandedk, expandedv, ref
    records = []

    def record(name, call, answer=None, **config):
        result = {"kind": kind, "B": b, "L": length, "rows": rows, "H": h, "KVH": kh,
                  "D": d, "layout": layout, "name": name, **config, **timed(call)}
        if answer is not None:
            error = answer.float() - reference
            result.update(max_abs_error=error.abs().max().item(), rms_error=error.square().mean().sqrt().item())
        records.append(result)
        output.write(json.dumps(result) + "\n")
        output.flush()

    old_stage = original_kernel("p7_e2e_48layer_benchmark.py", "_bf16_mq_lptr_stage1") if kind == "ouro" else original_kernel("p10_r32_all_methods_bf16.py", "_r32_mq_gqa_stage1")
    old_merge = original_kernel("p12_hybrid_v2_ouro.py", "_ouro_merge_splits_hybrid_v2_kernel") if kind == "ouro" else original_kernel("p12_hybrid_v2_r32.py", "_r32_merge_hybrid_s16_v2_kernel")
    for splits in (1, 2, 4, 8, 16):
        po = torch.empty((b, rows, h, splits, d), device="cuda", dtype=torch.float32)
        pl = torch.empty((b, rows, h, splits), device="cuda", dtype=torch.float32)
        def contiguous_stage():
            args = (q, kp, vp, old_lengths, po, pl, *q.stride(), *kp.stride(), *po.stride(), *pl.stride())
            if kind == "ouro":
                return old_stage[(b, h, splits)](*args, rows, d ** -.5, 16, 32, splits, d, num_warps=4, num_stages=2)
            return old_stage[(b, h, splits)](*args, rows, h // kh, 0, d ** -.5, 16, 32, splits, d, pad, num_warps=4, num_stages=2)
        def contiguous_merge():
            args = (po, pl, q, sinkk, sinkv, standalone_vk, standalone_vv, standalone_sk, standalone_sv, oldmask, oldout,
                    *po.stride(), *pl.stride(), *q.stride(), *sinkk.stride(), *standalone_vk.stride(), *standalone_sk.stride(), *oldmask.stride(), *oldout.stride())
            if kind == "ouro":
                return old_merge[(b, rows * h)](*args, 0, rows, width, h, splits, d, d ** -.5)
            return old_merge[(b, rows * h)](*args, 0, rows, width, h, h // kh, splits, d, pad, d ** -.5, True)
        def contiguous_pair():
            contiguous_stage()
            contiguous_merge()
        record("standalone_stage1", contiguous_stage, splits=splits, BN=32, stages=2)
        record("standalone_merge", contiguous_merge, splits=splits)
        record("standalone_combined", contiguous_pair, oldout, splits=splits)
        for bn, warps, stages in ((32, 4, 2), (64, 4, 3), (64, 4, 2), (64, 8, 2), (32, 4, 3)):
            if kind == "ouro":
                def stage():
                    return lcs._bf16_paged_mq_stage1[(b, h, splits)](
                        q, k, v, table, owners, depth_map, depths[:, 0], lengths, po, pl,
                        *q.stride()[:3], *k.stride()[:2], table.stride(0), rows, h, kh, d,
                        width, splits, d ** -.5, depth_map.stride(0), BN=bn, num_warps=warps, num_stages=stages)
                def merge():
                    return lcs._merge_splits_and_tail_kernel[(b, rows * h)](
                        q, po, pl, vk, vv, sk, sv, mask, out, None, None, False, 0, vk.stride(0), sk.stride(0),
                        *q.stride()[:3], *out.stride()[:3], *mask.stride()[:2], rows, h, kh, d, width, splits, d ** -.5, num_warps=4)
            else:
                private_po = torch.empty((b, h, splits, rows, d), device="cuda", dtype=torch.float32)
                private_pl = torch.empty((b, h, splits, rows), device="cuda", dtype=torch.float32)
                def stage():
                    return lcs._private_mq_split[(b, h, splits)](
                        q, k, v, table, owners, depth_map, depths, lengths, tail, mask, private_po, private_pl,
                        rows, h, kh, d, pad, splits, table.shape[1], depth_map.stride(0),
                        *q.stride()[:3], *depths.stride(), tail.stride(0), *mask.stride()[:2],
                        2 * width, *k.stride()[:2], d ** -.5, 4, BN=bn, num_warps=warps, num_stages=stages)
                def merge():
                    return lcs._private_mq_merge[(b, h, rows)](private_po, private_pl, out, rows, h, d, pad, splits, splits, num_warps=4)
            def combined():
                stage()
                merge()
            record("sglang_stage1", stage, splits=splits, BN=bn, warps=warps, stages=stages)
            record("sglang_merge", merge, splits=splits, BN=bn, warps=warps, stages=stages)
            record("sglang_combined", combined, out, splits=splits, BN=bn, warps=warps, stages=stages)
    # Actual SGLang AR Triton entrypoint, one query on exactly the common prefix.
    aq = q[:, 0].contiguous()
    ao = torch.empty_like(aq)
    ptr = torch.arange(0, (b + 1) * length, length, device="cuda", dtype=torch.int32)
    indices = mapping[logical[:, :length]].flatten().int()
    for splits in (1, 2, 4, 8, 16):
        logits = torch.empty((b, h, splits, d), device="cuda", dtype=torch.float32)
        alse = torch.empty((b, h, splits), device="cuda", dtype=torch.float32)
        ns = torch.full((b,), splits, device="cuda", dtype=torch.int32)
        def ar():
            decode_attention_fwd(aq, k, v, ao, ptr, indices, logits, alse, ns, splits, d ** -.5, 1., 1.)
        record("ar_prefix_only", ar, splits=splits, query_rows=1, tail_tokens=0)
    # Tail-store overhead measured independently from attention.
    bankk = torch.empty((4, b + 1, width, kh, d), device="cuda", dtype=torch.bfloat16)
    bankv = torch.empty_like(bankk)
    spec_k = torch.empty((b + 1, width, kh, d), device="cuda", dtype=torch.bfloat16)
    spec_v = torch.empty_like(spec_k)
    tailqk, tailqv = (torch.randn((b, rows, kh, d), device="cuda", dtype=torch.bfloat16) for _ in range(2))
    phases = torch.ones((b,), device="cuda", dtype=torch.int64)
    record("store_bank_tail", lambda: store_bank_tail(tailqk, tailqv, bankk, bankv, spec_k, spec_v, owners, phases, 0))
    return records


def standalone_ar(batch, output):
    """Unchanged Q1 source: isolate the measured Torch/Triton environment delta."""
    torch.manual_seed(20261203)
    b, h, d, length = batch, 16, 128, 2048
    q = torch.randn((b, h, d), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((b, h, length, d), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    lengths = torch.full((b,), length, device="cuda", dtype=torch.int32)
    kernel = original_kernel("p7_e2e_48layer_benchmark.py", "_bf16_q1_lptr_stage1")
    for splits in (1, 2, 4, 8, 16):
        po = torch.empty((b, h, splits, d), device="cuda", dtype=torch.float32)
        pl = torch.empty((b, h, splits), device="cuda", dtype=torch.float32)
        for bn in (32, 64):
            def call():
                return kernel[(b, h, splits)](q, k, v, lengths, po, pl,
                    *q.stride(), *k.stride(), *po.stride(), *pl.stride(),
                    d ** -.5, bn, splits, d, num_warps=4, num_stages=2)
            record = dict(kind="ouro", B=b, L=length, name="standalone_ar_stage1",
                          splits=splits, BN=bn, cache_policy="same input reused; B16 KV exceeds A100 L2",
                          **timed(call))
            output.write(json.dumps(record) + "\n")
            output.flush()


def main():
    global torch, triton, tl, lcs, decode_attention_fwd, store_bank_tail, ASSEMBLY
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["ouro", "raven", "huginn"])
    p.add_argument("--layouts", nargs="+", default=["contiguous", "shuffled"])
    p.add_argument("--batches", nargs="+", type=int)
    p.add_argument("--standalone-ar-only", action="store_true", help="Works without SGLang imports under the original Torch environment")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ASSEMBLY = args.output / "assembly"
    ASSEMBLY.mkdir()
    snapshot = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=uuid,name,memory.used", "--format=csv,noheader,nounits"], text=True)
    if any(int(row.split(",")[-1]) for row in snapshot.strip().splitlines()):
        raise RuntimeError(snapshot)
    # Importing SGLang kernels can create a CUDA context. Inspect ownership first.
    import torch
    import triton
    import triton.language as tl
    if not args.standalone_ar_only:
        from sglang.kernels.ops.attention import lcs_v2 as lcs
        from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
        from sglang.kernels.ops.kvcache.recurrent_tail import store_bank_tail
    (args.output / "provenance.json").write_text(json.dumps({"command": sys.argv, "torch": torch.__version__,
        "triton": triton.__version__, "gpu": snapshot,
        "sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in LB.glob("p*.py")}}, indent=2))
    with torch.inference_mode(), (args.output / "results.jsonl").open("w") as stream:
        if args.standalone_ar_only:
            for batch in args.batches or [1, 16]:
                standalone_ar(batch, stream)
            return
        for kind in args.models:
            for batch in args.batches or ([1, 4] if kind == "huginn" else [1, 16]):
                for layout in args.layouts:
                    shape(kind, batch, layout, stream)
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
