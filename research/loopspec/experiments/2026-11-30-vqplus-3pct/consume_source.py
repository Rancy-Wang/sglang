# SPDX-License-Identifier: Apache-2.0
"""F02: consume each reconstructed RoPE pair before constructing the next.

This is a source-lifetime experiment, not a different residual codec or dot
product. Both branches preserve FP32 reconstruction, the separate RoPE
products/additions, BF16 rounding, and the original ordered dot expression.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import (
    _SOURCE,
    _replace_once,
)

from topology_source import source_for as topology_source_for


_ROPE_LOAD = r'''
        const float4 co = __ldg(reinterpret_cast<const float4*>(rope));
        const float4 si = __ldg(reinterpret_cast<const float4*>(rope + 64));
        const float* c = reinterpret_cast<const float*>(&co);
        const float* s = reinterpret_cast<const float*>(&si);
'''

_CONSUME = r'''
            float kl = bf(low * c[j] - high * s[j]);
            float kh = bf(high * c[j] + low * s[j]);
            dot += fmaf(kl, qlo[j], kh * qhi[j]);
'''

_PAIR8_DOT = r'''
__device__ __forceinline__ float pair8_dot(const uint8_t* idx, const __nv_bfloat16* table,
    const uint8_t* residual, const __half* scales, const __nv_bfloat16* hp,
    int loc, int offset, int heads, int head, int group,
    const float* rope, const float* qlo, const float* qhi) {
    float dot = 0;
    if (loc < offset) {
        const long row = ((long)(loc >> 3) * heads + head) * 8 + (loc & 7);
        const int code0 = __ldg(idx + row * 32 + group);
        const int code1 = __ldg(idx + row * 32 + group + 16);
        const unsigned z0 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2));
        const unsigned z1 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2 + 32));
        const float scale0 = __half2float(__ldg(scales + row * 4 + group / 8));
        const float scale1 = __half2float(__ldg(scales + row * 4 + group / 8 + 2));
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(table + (group * 256 + code0) * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(table + ((group + 16) * 256 + code1) * 4));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);
''' + _ROPE_LOAD + r'''
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = (int)(z0 << (28 - j * 4)) >> 28;
            const int r1 = (int)(z1 << (28 - j * 4)) >> 28;
            const float low = fmaf(scale0, (float)r0, __bfloat162float(v0[j]));
            const float high = fmaf(scale1, (float)r1, __bfloat162float(v1[j]));
''' + _CONSUME + r'''
        }
    } else {
        const long row = (long)(loc - offset) * heads + head;
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(hp + row * 128 + group * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(hp + row * 128 + group * 4 + 64));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);
''' + _ROPE_LOAD + r'''
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float low = __bfloat162float(v0[j]);
            const float high = __bfloat162float(v1[j]);
''' + _CONSUME + r'''
        }
    }
    return dot;
}
'''


def source_for(threads=512):
    if threads not in (256, 512):
        raise ValueError("F02 supports 256 or 512 physical threads")
    source = _SOURCE if threads == 512 else topology_source_for(threads)
    start = source.index("__device__ __forceinline__ void pair8(")
    end = source.index("__device__ __forceinline__ void pv16(", start)
    source = source[:start] + _PAIR8_DOT + "\n" + source[end:]
    source = _replace_once(
        source,
        """            float low[4], high[4];
            pair8(KI, table, KR, KS, HK, (int)LOC[begin + start + n], offset, H, h, g, low, high);
            const float* rope = ROPE + (long)(start + n) * 128 + g * 4;
            float4 co = __ldg(reinterpret_cast<const float4*>(rope));
            float4 si = __ldg(reinterpret_cast<const float4*>(rope + 64));
            const float* c = reinterpret_cast<const float*>(&co);
            const float* s = reinterpret_cast<const float*>(&si);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float kl = bf(low[j] * c[j] - high[j] * s[j]);
                float kh = bf(high[j] * c[j] + low[j] * s[j]);
                dot += fmaf(kl, qlo[j], kh * qhi[j]);
            }""",
        """            const float* rope = ROPE + (long)(start + n) * 128 + g * 4;
            dot = pair8_dot(KI, table, KR, KS, HK, (int)LOC[begin + start + n],
                            offset, H, h, g, rope, qlo, qhi);""",
    )
    return source.replace("payload_stage1", "consume_stage1").replace(
        "topology_stage1", "consume_stage1"
    )


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, threads=512, max_context_len=32768):
    """Return (extension, resident CTA capacity); preserve baseline splits."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(threads), max_context_len)
    key = (threads, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F02 consume before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F02 consume currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f02_consume_t{threads}_logical512" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\n"
                "int64_t residual_capacity();\nvoid residual_cuda("
                + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    f"-DVQPLUS_THREADS={threads}", "-DVQPLUS_UNROLL=1",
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
