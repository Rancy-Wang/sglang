"""Measure LCS BF16 GEMM tiles while enforcing the frozen FP32 result.

Standalone hot CUDA graphs diagnose tile selection, not serving throughput.
The K tile/order is fixed; changing M/N must preserve every FP32 output bit.
"""
import argparse
import json
from pathlib import Path

import torch
import triton

from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
    _matmul_persistent_triton,
    matmul_kernel_persistent,
)
from sglang.srt.utils import get_device_core_count


def launch(x, weight, out, bm, bn):
    m, k = x.shape
    n = weight.shape[0]
    b = weight.T
    sms = get_device_core_count()
    matmul_kernel_persistent[(min(sms, triton.cdiv(m, bm)*triton.cdiv(n, bn)),)](
        x, b, out, None, m, n, k, *x.stride(), *b.stride(), *out.stride(),
        NUM_SMS=sms, A_LARGE=False, B_LARGE=False, C_LARGE=False,
        HAS_BIAS=False, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_stages=3, num_warps=4)


def sweep(path):
    torch.manual_seed(5815)
    rows = []
    configs = [(16, 64), (16, 32), (16, 128), (32, 32), (32, 64),
               (32, 128), (64, 32), (64, 64), (64, 128)]
    for k, n in [(2048, 3072), (1024, 2048), (2048, 5632),
                 (2816, 2048), (2048, 24576)]:
        weight = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)/k**.5
        for m in (4, 5, 8, 10, 16, 20, 32, 40, 64, 80, 128, 160):
            x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
            ref = _matmul_persistent_triton(x, weight.T, torch.float32)
            candidates = []
            for bm, bn in configs:
                if bm > max(16, triton.next_power_of_2(m)):
                    continue
                out = torch.empty_like(ref)
                launch(x, weight, out, bm, bn)
                different = int((out != ref).sum())
                if different:
                    candidates.append(dict(bm=bm, bn=bn, different=different,
                                           max_error=float((out-ref).abs().max()),
                                           status='numerical_mismatch'))
                    continue
                # Match the actual BF16 core output store, except the FP32 head.
                out = torch.empty((m, n), device='cuda',
                                  dtype=torch.float32 if n == 24576 else torch.bfloat16)
                fn = lambda: launch(x, weight, out, bm, bn)
                timings = [triton.testing.do_bench_cudagraph(fn, rep=30)
                           for _ in range(3)]
                candidates.append(dict(bm=bm, bn=bn, different=0, status='ok',
                                       ms=sorted(timings)[1], repeats_ms=timings))
            good = [c for c in candidates if c['status'] == 'ok']
            row = dict(m=m, k=k, n=n, candidates=candidates,
                       best=min(good, key=lambda c: c['ms']))
            rows.append(row)
            path.write_text(json.dumps(dict(kind='hot_standalone_not_serving',
                                            rows=rows), indent=2)+'\n')
            print(json.dumps(dict(m=m, k=k, n=n, best=row['best'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    sweep(parser.parse_args().output)
