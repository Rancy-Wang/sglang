"""Bitwise and CUDA-graph comparison to the frozen invariant GEMM."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import triton

from sglang.kernels.ops.gemm.lcs_v2 import matmul
from sglang.srt.batch_invariant_ops.batch_invariant_ops import _matmul_persistent_triton
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.lcs_v2.linear import LMHeadMethod


def check():
    torch.manual_seed(5815)
    results = []
    shapes = [(2048, 3072), (1024, 2048), (2048, 5632), (2816, 2048), (2048, 24576)]
    for k, n in shapes:
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / k**0.5
        for m in (4, 5, 8, 10, 16, 20, 32, 40, 64, 80, 128, 160):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            for dtype in (torch.bfloat16, torch.float32):
                ref = _matmul_persistent_triton(x, weight.T, dtype)
                actual = matmul(x, weight.T, dtype)
                different = (ref != actual).sum().item()
                error = (ref.float() - actual.float()).abs().max().item()
                assert different == 0, (m, k, n, str(dtype), different, error)
                results.append(
                    dict(
                        m=m,
                        k=k,
                        n=n,
                        dtype=str(dtype),
                        different=different,
                        max_error=error,
                    )
                )
    # Mutation replay and a nonzero bias exercise graph-owned outputs.
    x = torch.randn((40, 2048), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((3072, 2048), device="cuda", dtype=torch.bfloat16) / 45
    bias = torch.randn(3072, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            matmul(x, weight.T, torch.bfloat16, bias)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = matmul(x, weight.T, torch.bfloat16, bias)
    torch.cuda.current_stream().wait_stream(stream)
    x.normal_()
    graph.replay()
    assert torch.equal(
        out, _matmul_persistent_triton(x, weight.T, torch.bfloat16, bias)
    )
    # The head keeps FP32 output only in the LCS forward scope. Nested ordinary
    # forwards must restore the original path without leakage.
    calls = []

    def original(hidden, head, bias):
        calls.append(True)
        return _matmul_persistent_triton(hidden, head.weight.T, torch.float32, bias)

    head = SimpleNamespace(weight=weight)
    compute = LMHeadMethod(original, True)
    reference = original(x, head, bias)
    calls.clear()
    with forward_context(ForwardContext(None, use_lcs_v2_linear=True)):
        assert torch.equal(compute(x, head, bias), reference) and not calls
        with forward_context(ForwardContext(None)):
            assert torch.equal(compute(x, head, bias), reference) and len(calls) == 1
        assert torch.equal(compute(x, head, bias), reference) and len(calls) == 1
    assert torch.equal(compute(x, head, bias), reference) and len(calls) == 2
    timings = dict(
        kind="hot standalone CUDA graph, not serving throughput",
        baseline_ms=triton.testing.do_bench_cudagraph(
            lambda: _matmul_persistent_triton(x, weight.T, torch.bfloat16), rep=100
        ),
        small_rows_ms=triton.testing.do_bench_cudagraph(
            lambda: matmul(x, weight.T, torch.bfloat16), rep=100
        ),
    )
    return dict(
        passed=True, cases=results, graph_mutation=True, bias=True, timings=timings
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = check()
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                passed=result["passed"],
                cases=len(result["cases"]),
                timings=result["timings"],
            ),
            indent=2,
        )
    )
