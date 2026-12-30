"""Standalone A100 Roofline microbench for Huginn-3.5B BF16 primitives."""

import json
import statistics
import sys
from pathlib import Path

import torch
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd_normal
from sglang.kernels.ops.attention.lcs_v2 import private_mq_attention
from sglang.srt.speculative.lcs_utils import probabilities

A100_BF16_TFLOPS = 312.0
A100_HBM_GBS = 2039.0


def measure_graph(op, warmup=5, groups=9, iters=30):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            out = op()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = op()
        graph.replay()
        times = []
        for _ in range(groups):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / iters)
    return out, statistics.median(times), min(times), max(times)


@torch.inference_mode()
def bench_gemms(dev):
    rows = []
    shapes = [
        ("adapter", 10560, 5280, 32),
        ("qkv", 5280, 15840, 132),
        ("o_proj", 5280, 5280, 132),
        ("gate_up", 5280, 35840, 132),
        ("down", 17920, 5280, 132),
        ("lm_head", 5280, 65536, 1),
    ]
    ms_list = (1, 8, 9, 16, 32, 64, 72, 128)
    for name, k, n, per_cycle in shapes:
        w = torch.randn((k, n), device=dev, dtype=torch.bfloat16)
        for m in ms_list:
            x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)

            def op(x=x, w=w):
                return torch.matmul(x, w)

            out, ms, lo, hi = measure_graph(op)
            assert torch.isfinite(out).all()
            flops = 2.0 * m * k * n
            bytes_io = 2.0 * (m * k + k * n + m * n)
            tflops = flops / (ms * 1e-3) / 1e12
            gbs = bytes_io / (ms * 1e-3) / 1e9
            rows.append(
                {
                    "test": "gemm",
                    "op": name,
                    "m": m,
                    "k": k,
                    "n": n,
                    "per_cycle_ref": per_cycle,
                    "ms": ms,
                    "lo": lo,
                    "hi": hi,
                    "flops": flops,
                    "bytes": bytes_io,
                    "ai_flops_per_byte": flops / bytes_io,
                    "tflops": tflops,
                    "pct_peak_tflops": 100.0 * tflops / A100_BF16_TFLOPS,
                    "gbs": gbs,
                    "pct_peak_gbs": 100.0 * gbs / A100_HBM_GBS,
                }
            )
    return rows


@torch.inference_mode()
def bench_attention(dev):
    rows = []
    h, kv, d = 55, 55, 96
    bf = torch.bfloat16
    scale = d**-0.5
    for b in (1, 8):
        stride = 2080
        table = torch.arange((b + 1) * stride, device=dev, dtype=torch.int32).view(
            b + 1, -1
        )
        owners = torch.arange(1, b + 1, device=dev)
        mapping = torch.randperm(table.numel(), device=dev).view(1, -1)
        k_buf = torch.randn((mapping.numel(), kv, d), device=dev, dtype=bf)
        v_buf = torch.randn((mapping.numel(), kv, d), device=dev, dtype=bf)
        for length in (256, 2048):
            lens = torch.full((b,), length, device=dev, dtype=torch.int64)
            # 1) private_mq_attention (LCS / LCSH path)
            for r in (1, 8, 9):
                w = 8
                slots = table[1:, -2 * w :].long().contiguous()
                mask = torch.zeros((b, r, 2 * w), device=dev, dtype=torch.bool)
                if r == 1:
                    mask[:, 0, 0] = True
                else:
                    mask[:, : min(r, w), :w] = torch.ones(
                        (min(r, w), w), device=dev, dtype=torch.bool
                    ).tril()
                    if r == 9:
                        mask[:, 8, : w + 1] = True
                depths = torch.zeros((b, r), device=dev, dtype=torch.long)
                q = torch.randn((b, r, h, d), device=dev, dtype=bf)
                out = torch.empty_like(q)
                for sp in (4, 8, 16):
                    for bn in (32, 64):
                        partial = torch.empty((b, h, sp, r, d), device=dev, dtype=torch.float32)
                        lse = torch.empty((b, h, sp, r), device=dev, dtype=torch.float32)

                        def op(
                            q=q,
                            k_buf=k_buf,
                            v_buf=v_buf,
                            table=table,
                            owners=owners,
                            mapping=mapping,
                            depths=depths,
                            lens=lens,
                            slots=slots,
                            mask=mask,
                            partial=partial,
                            lse=lse,
                            out=out,
                        ):
                            return private_mq_attention(
                                q,
                                k_buf,
                                v_buf,
                                table,
                                owners,
                                mapping,
                                depths,
                                lens,
                                slots,
                                mask,
                                partial,
                                lse,
                                out,
                                4,
                                bn=bn,
                                warps=4,
                                stages=3,
                            )

                        kernel, ms, lo, hi = measure_graph(op)
                        assert torch.isfinite(out).all()
                        kv_bytes = 2.0 * 2.0 * b * length * kv * d
                        gbs = kv_bytes / (ms * 1e-3) / 1e9
                        rows.append(
                            {
                                "test": "attn_private_mq",
                                "b": b,
                                "r": r,
                                "length": length,
                                "splits": sp,
                                "bn": bn,
                                "ms": ms,
                                "lo": lo,
                                "hi": hi,
                                "kv_bytes": kv_bytes,
                                "gbs": gbs,
                                "pct_peak_gbs": 100.0 * gbs / A100_HBM_GBS,
                                "regs": kernel.n_regs,
                                "spills": kernel.n_spills,
                            }
                        )
            # 2) Native Triton decode_attention_fwd_normal (AR / Pure comparison)
            for r in (1, 8):
                count = b * r
                sp = 8
                sizes = torch.full((count,), length, device=dev, dtype=torch.int32)
                indptr = torch.zeros(count + 1, device=dev, dtype=torch.int32)
                indptr[1:] = sizes.cumsum(0)
                idx_list = []
                for bi in range(b):
                    phys = mapping[0, table[bi + 1, :length].long()].to(torch.int64)
                    for _ in range(r):
                        idx_list.append(phys)
                indices = torch.cat(idx_list).contiguous()
                q_n = torch.randn((count, h, d), device=dev, dtype=bf)
                o_n = torch.empty_like(q_n)
                partial_n = torch.empty((count, h, sp, d), device=dev, dtype=torch.float32)
                lse_n = torch.empty((count, h, sp), device=dev, dtype=torch.float32)
                split_counts = torch.full((count,), sp, device=dev, dtype=torch.int32)

                def op_n(
                    q_n=q_n,
                    k_buf=k_buf,
                    v_buf=v_buf,
                    o_n=o_n,
                    indptr=indptr,
                    indices=indices,
                    partial_n=partial_n,
                    lse_n=lse_n,
                    split_counts=split_counts,
                ):
                    decode_attention_fwd_normal(
                        q_n,
                        k_buf,
                        v_buf,
                        o_n,
                        indptr,
                        indices,
                        partial_n,
                        lse_n,
                        split_counts,
                        sp,
                        scale,
                        1.0,
                    )
                    return o_n

                _, ms, lo, hi = measure_graph(op_n)
                assert torch.isfinite(o_n).all()
                kv_bytes = 2.0 * 2.0 * b * length * kv * d
                gbs = kv_bytes / (ms * 1e-3) / 1e9
                rows.append(
                    {
                        "test": "attn_native_triton",
                        "b": b,
                        "r": r,
                        "length": length,
                        "splits": sp,
                        "bn": 0,
                        "ms": ms,
                        "lo": lo,
                        "hi": hi,
                        "kv_bytes": kv_bytes,
                        "gbs": gbs,
                        "pct_peak_gbs": 100.0 * gbs / A100_HBM_GBS,
                        "regs": None,
                        "spills": None,
                    }
                )
    return rows


@torch.inference_mode()
def bench_probabilities(dev):
    rows = []
    v = 65536
    for b in (1, 8):
        t = torch.ones((b, 1, 1), device=dev)
        p = t * 0.7
        for r in (1, 8, 9):
            x = torch.randn((b, r, v), device=dev, dtype=torch.float32)
            for draft in (False, True):

                def op(x=x, t=t, p=p, draft=draft):
                    return probabilities(x, t, p, draft=draft)

                z, ms, lo, hi = measure_graph(op)
                assert torch.isfinite(z).all()
                rows.append(
                    {
                        "test": "prob",
                        "kind": "q" if draft else "p",
                        "b": b,
                        "v": v,
                        "r": r,
                        "ms": ms,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return rows


def main(out_path):
    assert torch.cuda.device_count() == 1
    cap = torch.cuda.get_device_capability()
    props = torch.cuda.get_device_properties(0)
    torch.manual_seed(71)
    dev = "cuda"
    data = {
        "device": {"name": props.name, "capability": list(cap), "total_mem_gb": props.total_memory / 2**30},
        "torch": torch.__version__,
        "rows": [],
    }
    data["rows"].extend(bench_gemms(dev))
    data["rows"].extend(bench_attention(dev))
    data["rows"].extend(bench_probabilities(dev))
    Path(out_path).write_text(json.dumps(data, indent=2))
    print(f"Wrote {len(data['rows'])} microbench rows to {out_path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
