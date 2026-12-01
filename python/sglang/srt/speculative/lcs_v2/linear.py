"""Small-row BF16 GEMM for the captured LCS core, with invariant K order."""
from contextlib import contextmanager

import torch
import triton

from sglang.srt.batch_invariant_ops.batch_invariant_ops import matmul_kernel_persistent
from sglang.srt.utils import get_device_core_count

_active = False


def matmul(a, b, out_dtype, bias=None):
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or a.ndim != 2 or b.ndim != 2:
        raise ValueError('LCS small-row GEMM requires BF16 matrices')
    m,k = a.shape
    kb,n = b.shape
    assert k == kb
    c = torch.empty((m,n),device=a.device,dtype=out_dtype)
    sms = get_device_core_count()
    matmul_kernel_persistent[(min(sms,triton.cdiv(m,16)*triton.cdiv(n,64)),)](
        a,b,c,bias,m,n,k,*a.stride(),*b.stride(),*c.stride(),
        NUM_SMS=sms,A_LARGE=a.numel()>2**31,B_LARGE=b.numel()>2**31,
        C_LARGE=c.numel()>2**31,HAS_BIAS=bias is not None,
        BLOCK_SIZE_M=16,BLOCK_SIZE_N=64,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,
        num_stages=3,num_warps=4)
    return c


class LinearMethod:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original,name)

    def apply(self, layer, x, bias=None):
        if _active:
            return matmul(x,layer.weight.T,x.dtype,bias)
        return self.original.apply(layer,x,bias)


@contextmanager
def decode_linear():
    global _active
    old,_active = _active,True
    try:
        yield
    finally:
        _active = old


def install(model):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    for module in model.modules():
        method = getattr(module,'quant_method',None)
        if type(method) is UnquantizedLinearMethod:
            module.quant_method = LinearMethod(method)
