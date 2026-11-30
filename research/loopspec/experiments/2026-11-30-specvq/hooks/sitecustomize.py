"""Explicit experiment-only CUDA math configuration, inherited by TP workers."""
import os
import sys

if os.environ.get('SPECVQ_GEMM_FULL_PRECISION') == '1':
    import torch
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    print('SpecVQ math audit: BF16 reduced-precision reduction disabled',file=sys.stderr,flush=True)
