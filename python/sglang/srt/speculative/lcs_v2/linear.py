"""Small-row BF16 GEMM for the captured LCS core, with invariant K order."""

import torch

from sglang.kernels.ops.gemm.lcs_v2 import matmul
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)


def _active():
    return has_forward_context() and get_forward_context().use_lcs_v2_linear


class LinearMethod:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def apply(self, layer, x, bias=None):
        if _active():
            return matmul(x, layer.weight.T, x.dtype, bias)
        return self.original.apply(layer, x, bias)


class LMHeadMethod:
    """Keep the standard logits gather/softcap and only specialize its GEMM."""

    def __init__(self, original, fp32_output):
        self.original = original
        self.fp32_output = fp32_output

    def __call__(self, hidden, head, bias=None):
        if _active():
            dtype = torch.float32 if self.fp32_output else hidden.dtype
            return matmul(hidden, head.weight.T, dtype, bias)
        return self.original(hidden, head, bias)


def install(model):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if type(method) is UnquantizedLinearMethod:
            module.quant_method = LinearMethod(method)
    processor = model.logits_processor
    processor._compute_lm_head = LMHeadMethod(
        processor._compute_lm_head, processor.use_fp32_lm_head
    )
