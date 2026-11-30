# SPDX-License-Identifier: Apache-2.0
"""F04: exact packed INT4 byte to FP16-pair lookup on F02 consume256.

All 256 bytes retain their signed-nibble meanings, including -8. No learned
refinement or new codec is enabled. The global and shared variants differ only
in where their identical 1 KiB decode table is read.
"""

import struct

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


def packed_pair_words():
    """Low/high halfwords hold the low/high signed INT4 values exactly."""
    words = []
    for byte in range(256):
        low, high = byte & 15, byte >> 4
        low = low - 16 if low >= 8 else low
        high = high - 16 if high >= 8 else high
        words.append(struct.unpack("<I", struct.pack("<ee", low, high))[0])
    return tuple(words)


_WORDS = packed_pair_words()
_TABLE = "__device__ const unsigned INT4_PAIR_LUT[256] = {\n" + ",\n".join(
    "    " + ", ".join(f"0x{word:08x}u" for word in _WORDS[first:first + 8])
    for first in range(0, 256, 8)
) + "\n};\n"

_QK_OLD = r'''
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = (int)(z0 << (28 - j * 4)) >> 28;
            const int r1 = (int)(z1 << (28 - j * 4)) >> 28;
            const float low = fmaf(scale0, (float)r0, __bfloat162float(v0[j]));
            const float high = fmaf(scale1, (float)r1, __bfloat162float(v1[j]));

            float kl = bf(low * c[j] - high * s[j]);
            float kh = bf(high * c[j] + low * s[j]);
            dot += fmaf(kl, qlo[j], kh * qhi[j]);

        }
'''

_QK_NEW = r'''
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const float2 r0 = int4_pair(correction_lut, (z0 >> (pair * 8)) & 255u);
            const float2 r1 = int4_pair(correction_lut, (z1 >> (pair * 8)) & 255u);
#pragma unroll
            for (int component = 0; component < 2; ++component) {
                const int j = pair * 2 + component;
                const float low = fmaf(scale0, component ? r0.y : r0.x, __bfloat162float(v0[j]));
                const float high = fmaf(scale1, component ? r1.y : r1.x, __bfloat162float(v1[j]));
                float kl = bf(low * c[j] - high * s[j]);
                float kh = bf(high * c[j] + low * s[j]);
                dot += fmaf(kl, qlo[j], kh * qhi[j]);
            }
        }
'''

_PV_OLD = r'''
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (int)(z << (28 - j * 4)) >> 28;
                const float value = fmaf(scale, (float)r, __bfloat162float(cv[j]));
                acc[group * 4 + j] = fmaf(p, bf(value), acc[group * 4 + j]);
            }
'''

_PV_NEW = r'''
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const float2 r = int4_pair(correction_lut, (z >> (pair * 8)) & 255u);
#pragma unroll
                for (int component = 0; component < 2; ++component) {
                    const int j = pair * 2 + component;
                    const float value = fmaf(scale, component ? r.y : r.x, __bfloat162float(cv[j]));
                    acc[group * 4 + j] = fmaf(p, bf(value), acc[group * 4 + j]);
                }
            }
'''


def source_for(variant="global"):
    if variant not in ("global", "shared"):
        raise ValueError("F04 supports global or shared pair LUT")
    source = consume_source_for(256)
    load = "__ldg(correction_lut + byte)" if variant == "global" else "correction_lut[byte]"
    helper = _TABLE + r'''
__device__ __forceinline__ float2 int4_pair(const unsigned* correction_lut, unsigned byte) {
    const unsigned packed = ''' + load + r''';
    return __half22float2(*reinterpret_cast<const __half2*>(&packed));
}
'''
    source = _replace_once(source, "__device__ __forceinline__ float pair8_dot(",
                           helper + "\n__device__ __forceinline__ float pair8_dot(")
    source = _replace_once(source,
        "    const float* rope, const float* qlo, const float* qhi) {",
        "    const float* rope, const float* qlo, const float* qhi, const unsigned* correction_lut) {")
    source = _replace_once(source,
        "    int loc, int offset, int heads, int head, int group16, float p, float* acc) {",
        "    int loc, int offset, int heads, int head, int group16, float p, float* acc, const unsigned* correction_lut) {")
    source = _replace_once(source, _QK_OLD, _QK_NEW)
    source = _replace_once(source, _PV_OLD, _PV_NEW)
    source = _replace_once(source,
        "                            offset, H, h, g, rope, qlo, qhi);",
        "                            offset, H, h, g, rope, qlo, qhi, correction_lut);")
    source = _replace_once(source,
        "            pv16(VI, table, VR, VS, HV, (int)LOC[begin + start + n], offset, H, h, vgroup, p, acc);",
        "            pv16(VI, table, VR, VS, HV, (int)LOC[begin + start + n], offset, H, h, vgroup, p, acc, correction_lut);")
    if variant == "shared":
        initialization = r'''
    __shared__ unsigned correction_lut_storage[256];
    for (int i = tid; i < 256; i += THREADS)
        correction_lut_storage[i] = __ldg(INT4_PAIR_LUT + i);
    const unsigned* correction_lut = correction_lut_storage;
'''
    else:
        initialization = "\n    const unsigned* correction_lut = INT4_PAIR_LUT;\n"
    # The existing wait_table() before QK contains __syncthreads(). The shared
    # table is never overwritten, so PV reuses the initialized table as well.
    source = _replace_once(source, "    extern __shared__ __align__(16) char raw[];",
                           "    extern __shared__ __align__(16) char raw[];" + initialization)
    return source.replace("consume_stage1", "lut_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, variant="global", max_context_len=32768):
    """Return (extension, measured CTA capacity); do not change split policy."""
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F04 pair LUT before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F04 pair LUT currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f04_lut_{variant}_t256_logical512" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\n"
                "int64_t residual_capacity();\nvoid residual_cuda("
                + ",".join(["torch::Tensor"] * 16) + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_THREADS=256", "-DVQPLUS_UNROLL=1", "-DVQPLUS_GLOBAL=1",
                    "-DVQPLUS_ASYNC=0", "-DVQPAGE_LAYOUT=2", "-DVQPAGE_COOP=0",
                    "-DVQPAGE_SCALAR=0", "-gencode=arch=compute_80,code=sm_80",
                ],
            )
        device_key = (key, torch.cuda.current_device())
        extension = _EXTENSIONS[key]
        if device_key not in _CAPACITIES:
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]
