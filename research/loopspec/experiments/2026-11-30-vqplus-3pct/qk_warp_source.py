# SPDX-License-Identifier: Apache-2.0
"""F11: one warp per QK token with the original ordered four-term dot.

Each half-warp owns two of the original four terms for every channel group.
Both upper terms cross to the lower half before the latter performs the exact
0+t0+t1+t2+t3 sequence and unchanged width-16 reduction. PV is untouched.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


_HELPERS = r'''
__device__ __forceinline__ float qk_rope_term(float low, float high,
    float cosine, float sine, float qlo, float qhi) {
    const float kl = bf(low * cosine - high * sine);
    const float kh = bf(high * cosine + low * sine);
    return fmaf(kl, qlo, kh * qhi);
}

__device__ __forceinline__ float2 qk_two_terms(const uint8_t* idx,
    const __nv_bfloat16* table, const uint8_t* residual, const __half* scales,
    const __nv_bfloat16* hp, int loc, int offset, int heads, int head,
    int group, int jbase, const float* rope, float2 qlo, float2 qhi) {
    if (loc < offset) {
        const long row = ((long)(loc >> 3) * heads + head) * 8 + (loc & 7);
        const int code0 = __ldg(idx + row * 32 + group);
        const int code1 = __ldg(idx + row * 32 + group + 16);
        const unsigned z0 = __ldg(residual + row * 64 + group * 2 + jbase / 2);
        const unsigned z1 = __ldg(residual + row * 64 + group * 2 + 32 + jbase / 2);
        const float scale0 = __half2float(__ldg(scales + row * 4 + group / 8));
        const float scale1 = __half2float(__ldg(scales + row * 4 + group / 8 + 2));
        const unsigned c0 = __ldg(reinterpret_cast<const unsigned*>(
            table + (group * 256 + code0) * 4 + jbase));
        const unsigned c1 = __ldg(reinterpret_cast<const unsigned*>(
            table + ((group + 16) * 256 + code1) * 4 + jbase));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);
        const float2 co = __ldg(reinterpret_cast<const float2*>(rope));
        const float2 si = __ldg(reinterpret_cast<const float2*>(rope + 64));

        const int r00 = (int)(z0 << 28) >> 28;
        const int r10 = (int)(z1 << 28) >> 28;
        const float low0 = fmaf(scale0, (float)r00, __bfloat162float(v0[0]));
        const float high0 = fmaf(scale1, (float)r10, __bfloat162float(v1[0]));
        const float term0 = qk_rope_term(low0, high0, co.x, si.x, qlo.x, qhi.x);

        const int r01 = (int)(z0 << 24) >> 28;
        const int r11 = (int)(z1 << 24) >> 28;
        const float low1 = fmaf(scale0, (float)r01, __bfloat162float(v0[1]));
        const float high1 = fmaf(scale1, (float)r11, __bfloat162float(v1[1]));
        const float term1 = qk_rope_term(low1, high1, co.y, si.y, qlo.y, qhi.y);
        return make_float2(term0, term1);
    } else {
        const long row = (long)(loc - offset) * heads + head;
        const unsigned c0 = __ldg(reinterpret_cast<const unsigned*>(
            hp + row * 128 + group * 4 + jbase));
        const unsigned c1 = __ldg(reinterpret_cast<const unsigned*>(
            hp + row * 128 + group * 4 + 64 + jbase));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);
        const float2 co = __ldg(reinterpret_cast<const float2*>(rope));
        const float2 si = __ldg(reinterpret_cast<const float2*>(rope + 64));
        const float low0 = __bfloat162float(v0[0]);
        const float high0 = __bfloat162float(v1[0]);
        const float term0 = qk_rope_term(low0, high0, co.x, si.x, qlo.x, qhi.x);
        const float low1 = __bfloat162float(v0[1]);
        const float high1 = __bfloat162float(v1[1]);
        const float term1 = qk_rope_term(low1, high1, co.y, si.y, qlo.y, qhi.y);
        return make_float2(term0, term1);
    }
}
'''

_QK_LOOP = r'''    // One token per warp; each half-warp owns two original terms.
    const int g = lane & 15;
    const int jbase = (lane >> 4) * 2;
    const float2 qlo = *reinterpret_cast<const float2*>(query + g * 4 + jbase);
    const float2 qhi = *reinterpret_cast<const float2*>(query + 64 + g * 4 + jbase);
    #pragma unroll (UNROLL)
    for (int n = warp; n < count; n += THREADS / 32) {
        const float* rope = ROPE + (long)(start + n) * 128 + g * 4 + jbase;
        const float2 terms = qk_two_terms(KI, table, KR, KS, HK,
            (int)LOC[begin + start + n], offset, H, h, g, jbase, rope, qlo, qhi);
        // All 32 lanes execute these transfers before half-warp selection.
        const float term2 = __shfl_down_sync(0xffffffff, terms.x, 16, 32);
        const float term3 = __shfl_down_sync(0xffffffff, terms.y, 16, 32);
        float dot = 0;
        if (lane < 16) {
            dot += terms.x;
            dot += terms.y;
            dot += term2;
            dot += term3;
        }
        for (int d = 8; d; d >>= 1) dot += __shfl_down_sync(0xffffffff, dot, d, 16);
        if (g == 0 && lane < 16) prob[n] = dot * scale;
    }
'''


def source_for(threads=256):
    if threads not in (256, 512):
        raise ValueError("F11 supports 256 or 512 physical threads")
    source = consume_source_for(threads)
    begin = source.index("__device__ __forceinline__ float pair8_dot(")
    end = source.index("__device__ __forceinline__ void pv16(", begin)
    source = source[:begin] + _HELPERS + "\n" + source[end:]
    begin = source.index("    // Two tokens per warp,")
    end = source.index("    __syncthreads();\n#if VQPLUS_ASYNC", begin)
    old_qk = source[begin:end]
    if old_qk.count("dot = pair8_dot(") != 1 or old_qk.count("prob[n] = dot * scale;") != 1:
        raise RuntimeError("Re-audit F02 QK-only replacement boundary")
    source = _replace_once(source, old_qk, _QK_LOOP)
    return source.replace("consume_stage1", "qk_warp_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, threads=256, max_context_len=32768):
    """Return (extension, measured resident capacity), preserving original splits."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(threads), max_context_len)
    key = (threads, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F11 QK mapping before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F11 QK mapping currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f11_qk_warp_t{threads}" + context_suffix(max_context_len),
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
