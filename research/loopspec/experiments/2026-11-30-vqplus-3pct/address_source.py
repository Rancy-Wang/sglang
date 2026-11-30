# SPDX-License-Identifier: Apache-2.0
"""F10: guarded narrow intermediates in F02 payload address arithmetic.

Only pair8_dot/pv16 row indices and/or the stage's RoPE offset are narrowed.
Pointer values remain native-width; the codec and FP32 arithmetic are intact.
The experimental entry point rejects oversized buffers. A production version
would need a retained wide-address fallback instead of narrowing the API.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


VARIANTS = ("row32", "rope32", "both")
_ROW_EDITS = (
    ("const long row = ((long)(loc >> 3) * heads + head) * 8 + (loc & 7);",
     "const int row = ((loc >> 3) * heads + head) * 8 + (loc & 7);"),
    ("const long row = (long)(loc - offset) * heads + head;",
     "const int row = (loc - offset) * heads + head;"),
)
_ROPE_EDIT = (
    "const float* rope = ROPE + (long)(start + n) * 128 + g * 4;",
    "const float* rope = ROPE + (start + n) * 128 + g * 4;",
)
_GUARDED_TENSORS = ("ki", "vi", "kr", "vr", "ks", "vs", "hk", "hv")
_BOUNDS_CHECK = "".join(
    f'    TORCH_CHECK({name}.numel() <= 2147483647LL, '
    f'"F10 experimental address bound: {name}.numel() must be <= INT_MAX");\n'
    for name in _GUARDED_TENSORS
)


def source_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F10 variant must be one of {VARIANTS}")
    source = consume_source_for(256)
    if variant in ("row32", "both"):
        for begin, end in (
            ("__device__ __forceinline__ float pair8_dot(",
             "__device__ __forceinline__ void pv16("),
            ("__device__ __forceinline__ void pv16(",
             "__device__ __forceinline__ void copy_table"),
        ):
            if source.count(begin) != 1 or source.count(end) != 1:
                raise RuntimeError("Re-audit the F10 payload helper boundaries")
            start = source.index(begin)
            stop = source.index(end, start)
            helper = source[start:stop]
            for old, new in _ROW_EDITS:
                helper = _replace_once(helper, old, new)
            source = source[:start] + helper + source[stop:]
    if variant in ("rope32", "both"):
        source = _replace_once(source, *_ROPE_EDIT)
    # Under the existing valid-LOC/contiguous-pool contract, each complete
    # referenced element offset is below its tensor.numel(). Nonnegative row
    # products/intermediates cannot exceed that final offset. Restricting every
    # addressed sidecar and HP tensor therefore excludes signed-int overflow.
    # This check is host metadata only and does not copy tensor values.
    source = _replace_once(
        source,
        "torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n",
        "torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n"
        + _BOUNDS_CHECK,
    )
    return source.replace("consume_stage1", "address_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, variant, max_context_len=32768):
    """Return extension and actual resident capacity; leave split policy intact."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F10 address variant before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F10 address variants currently target SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f10_address_t256_{variant}" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\n"
                "int64_t residual_capacity();\nvoid residual_cuda("
                + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_THREADS=256", "-DVQPLUS_UNROLL=1",
                    "-DVQPLUS_GLOBAL=1", "-DVQPLUS_ASYNC=0", "-DVQPAGE_LAYOUT=2",
                    "-DVQPAGE_COOP=0", "-DVQPAGE_SCALAR=0",
                    "-gencode=arch=compute_80,code=sm_80",
                ],
            )
        device_key = (key, torch.cuda.current_device())
        extension = _EXTENSIONS[key]
        if device_key not in _CAPACITIES:
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]
