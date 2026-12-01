"""Small-row BF16 GEMM for the captured LCS core, with invariant K order."""
import torch
import triton

from sglang.srt.batch_invariant_ops.batch_invariant_ops import matmul_kernel_persistent
from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
from sglang.srt.utils import get_device_core_count


def _tiles(m, n, sms):
    # A100 TP2 shapes, measured with lcs_v2_linear_tiles.py. All candidates
    # retain BK64 and match the frozen invariant GEMM's FP32 result bitwise.
    # Unknown devices/shapes retain the previously validated small-row tile.
    if sms != 108 or m not in (4,5,8,10,16,20,32,40,64,80,128,160):
        return 16,64
    if n in (5632,24576):
        bm = {20:32,32:32,40:64,64:64,80:32,128:64,160:64}.get(m,16)
        if n == 5632 and m == 160:
            bm = 32
        bn = 64 if n == 5632 and m in (32,64) else 128
        return bm,bn
    if n == 3072:
        return {20:(16,128),32:(32,32),40:(16,128),64:(32,64),
                80:(32,128),128:(64,64),160:(64,128)}.get(m,(16,64))
    if n == 2048:
        return {32:(32,32),64:(64,32),80:(16,128),128:(64,64),
                160:(32,128)}.get(m,(16,64))
    return 16,64


def _active():
    return has_forward_context() and get_forward_context().use_lcs_v2_linear


def matmul(a, b, out_dtype, bias=None):
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or a.ndim != 2 or b.ndim != 2:
        raise ValueError('LCS small-row GEMM requires BF16 matrices')
    m,k = a.shape
    kb,n = b.shape
    assert k == kb
    c = torch.empty((m,n),device=a.device,dtype=out_dtype)
    sms = get_device_core_count()
    bm,bn = _tiles(m,n,sms)
    matmul_kernel_persistent[(min(sms,triton.cdiv(m,bm)*triton.cdiv(n,bn)),)](
        a,b,c,bias,m,n,k,*a.stride(),*b.stride(),*c.stride(),
        NUM_SMS=sms,A_LARGE=a.numel()>2**31,B_LARGE=b.numel()>2**31,
        C_LARGE=c.numel()>2**31,HAS_BIAS=bias is not None,
        BLOCK_SIZE_M=bm,BLOCK_SIZE_N=bn,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,
        num_stages=3,num_warps=4)
    return c


class LinearMethod:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original,name)

    def apply(self, layer, x, bias=None):
        if _active():
            return matmul(x,layer.weight.T,x.dtype,bias)
        return self.original.apply(layer,x,bias)


class LMHeadMethod:
    """Keep the standard logits gather/softcap and only specialize its GEMM."""
    def __init__(self, original, fp32_output):
        self.original = original
        self.fp32_output = fp32_output

    def __call__(self, hidden, head, bias=None):
        if _active():
            dtype = torch.float32 if self.fp32_output else hidden.dtype
            return matmul(hidden,head.weight.T,dtype,bias)
        return self.original(hidden,head,bias)


def install(model):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    for module in model.modules():
        method = getattr(module,'quant_method',None)
        if type(method) is UnquantizedLinearMethod:
            module.quant_method = LinearMethod(method)
    processor = model.logits_processor
    processor._compute_lm_head = LMHeadMethod(processor._compute_lm_head,
                                               processor.use_fp32_lm_head)
