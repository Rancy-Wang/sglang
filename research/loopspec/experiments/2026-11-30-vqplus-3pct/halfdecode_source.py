# SPDX-License-Identifier: Apache-2.0
"""F06: exact signed INT4 pairs through FP16 mantissa construction.

Half arithmetic only subtracts 1032 from the exact integers 1024..1039.
Every subsequent scale multiply/add, RoPE operation, and accumulator remains
the original FP32 expression. This does not perform FP16 residual recovery.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


VARIANTS = ("qk", "pv", "both")

_DECODE = r'''
__device__ __forceinline__ float2 signed_int4_pair(unsigned packed_byte) {
    const unsigned expanded = (packed_byte & 15u) | ((packed_byte & 240u) << 12);
    const unsigned biased_bits = (expanded ^ 0x00080008u) | 0x64006400u;
    const __half2 biased = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(biased_bits)),
        __ushort_as_half(static_cast<unsigned short>(biased_bits >> 16)));
    const unsigned offset_bits = 0x64086408u;
    const __half2 offset = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(offset_bits)),
        __ushort_as_half(static_cast<unsigned short>(offset_bits >> 16)));
    return __half22float2(__hsub2(biased, offset));
}
'''

_QK_OLD = r'''#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = (int)(z0 << (28 - j * 4)) >> 28;
            const int r1 = (int)(z1 << (28 - j * 4)) >> 28;
            const float low = fmaf(scale0, (float)r0, __bfloat162float(v0[j]));
            const float high = fmaf(scale1, (float)r1, __bfloat162float(v1[j]));

            float kl = bf(low * c[j] - high * s[j]);
            float kh = bf(high * c[j] + low * s[j]);
            dot += fmaf(kl, qlo[j], kh * qhi[j]);

        }'''

_QK_NEW = r'''#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const float2 decoded0 = signed_int4_pair(z0 >> (pair * 8));
            const float2 decoded1 = signed_int4_pair(z1 >> (pair * 8));
#pragma unroll
            for (int element = 0; element < 2; ++element) {
                const int j = pair * 2 + element;
                const float r0 = element ? decoded0.y : decoded0.x;
                const float r1 = element ? decoded1.y : decoded1.x;
                const float low = fmaf(scale0, (float)r0, __bfloat162float(v0[j]));
                const float high = fmaf(scale1, (float)r1, __bfloat162float(v1[j]));
                float kl = bf(low * c[j] - high * s[j]);
                float kh = bf(high * c[j] + low * s[j]);
                dot += fmaf(kl, qlo[j], kh * qhi[j]);
            }
        }'''

_PV_OLD = r'''#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (int)(z << (28 - j * 4)) >> 28;
                const float value = fmaf(scale, (float)r, __bfloat162float(cv[j]));
                acc[group * 4 + j] = fmaf(p, bf(value), acc[group * 4 + j]);
            }'''

_PV_NEW = r'''#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const float2 decoded = signed_int4_pair(z >> (pair * 8));
#pragma unroll
                for (int element = 0; element < 2; ++element) {
                    const int j = pair * 2 + element;
                    const float r = element ? decoded.y : decoded.x;
                    const float value = fmaf(scale, (float)r, __bfloat162float(cv[j]));
                    acc[group * 4 + j] = fmaf(p, bf(value), acc[group * 4 + j]);
                }
            }'''


def source_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F06 variant must be one of {VARIANTS}")
    source = consume_source_for(256)
    source = _replace_once(
        source,
        "__device__ __forceinline__ float pair8_dot(",
        _DECODE + "\n__device__ __forceinline__ float pair8_dot(",
    )
    if variant in ("qk", "both"):
        source = _replace_once(source, _QK_OLD, _QK_NEW)
    if variant in ("pv", "both"):
        source = _replace_once(source, _PV_OLD, _PV_NEW)
    return source.replace("consume_stage1", "halfdecode_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, variant, max_context_len=32768):
    """Return (extension, resident capacity); preserve the existing partitions."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F06 half decode before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F06 half decode currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f06_halfdecode_t256_{variant}" + context_suffix(max_context_len),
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
