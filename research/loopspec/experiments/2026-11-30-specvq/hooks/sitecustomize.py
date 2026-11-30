"""Explicit experiment-only CUDA math configuration, inherited by TP workers."""
import os
import sys

if os.environ.get('SPECVQ_GEMM_FULL_PRECISION') == '1':
    import torch
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    print('SpecVQ math audit: BF16 reduced-precision reduction disabled',file=sys.stderr,flush=True)

if os.environ.get('SPECVQ_INVARIANT_MATH') == '1':
    # Fail closed: Python normally swallows a sitecustomize exception.
    try:
        import torch
        os.environ['SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM'] = '0'
        os.environ['SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT'] = '0'
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import _matmul_persistent_triton

        def _mm(a, b):
            return _matmul_persistent_triton(a, b, a.dtype)

        def _addmm(bias, a, b, *, beta=1, alpha=1):
            if beta != 1 or alpha != 1:
                raise ValueError('SpecVQ invariant GEMM requires alpha=beta=1')
            return _matmul_persistent_triton(a, b, a.dtype, bias=bias)

        def _mm_dtype(a, b, out_dtype):
            # Preserve b's transpose stride: no per-step weight copy.
            return _matmul_persistent_triton(a, b, out_dtype)

        _gemm_library = torch.library.Library('aten', 'IMPL')
        _gemm_library.impl('aten::mm', _mm, 'CUDA')
        _gemm_library.impl('aten::addmm', _addmm, 'CUDA')
        _gemm_library.impl('aten::mm.dtype', _mm_dtype, 'CUDA')
        print('SpecVQ math audit: invariant Triton mm/addmm/mm.dtype installed',file=sys.stderr,flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(78)
