# SPDX-License-Identifier: Apache-2.0
"""F09: packed BF16 conversion with unchanged FP32 arithmetic and topology.

PTX cvt.rn.bf16x2.f32 places its first source in the upper halfword and its
second source in the lower halfword. The helper's argument order is low, high,
so the assembly deliberately receives high, low. HP branches are unchanged.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


VARIANTS = ("qk", "pv", "both")

_PAIR = r'''
__device__ __forceinline__ float2 round_bf_pair(float low, float high) {
    unsigned packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
        : "=r"(packed) : "f"(high), "f"(low));
    return make_float2(__uint_as_float(packed << 16),
                      __uint_as_float(packed & 0xffff0000u));
}
'''

_QK_OLD = r'''            float kl = bf(low * c[j] - high * s[j]);
            float kh = bf(high * c[j] + low * s[j]);
            dot += fmaf(kl, qlo[j], kh * qhi[j]);'''

_QK_NEW = r'''            const float rotated_low = low * c[j] - high * s[j];
            const float rotated_high = high * c[j] + low * s[j];
            const float2 rounded = round_bf_pair(rotated_low, rotated_high);
            const float kl = rounded.x, kh = rounded.y;
            dot += fmaf(kl, qlo[j], kh * qhi[j]);'''

_PV_OLD = r'''#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (int)(z << (28 - j * 4)) >> 28;
                const float value = fmaf(scale, (float)r, __bfloat162float(cv[j]));
                acc[group * 4 + j] = fmaf(p, bf(value), acc[group * 4 + j]);
            }'''

_PV_NEW = r'''#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int r0 = (int)(z << (28 - j * 4)) >> 28;
                const int r1 = (int)(z << (24 - j * 4)) >> 28;
                const float value0 = fmaf(scale, (float)r0, __bfloat162float(cv[j]));
                const float value1 = fmaf(scale, (float)r1, __bfloat162float(cv[j + 1]));
                const float2 rounded = round_bf_pair(value0, value1);
                acc[group * 4 + j] = fmaf(p, rounded.x, acc[group * 4 + j]);
                acc[group * 4 + j + 1] = fmaf(p, rounded.y, acc[group * 4 + j + 1]);
            }'''

_CHECK = r'''
#include <c10/cuda/CUDAGuard.h>
#include <vector>

// Force a distinct scalar instruction for the comparison, rather than asking
// the compiler to recognize or repack adjacent scalar conversion intrinsics.
__device__ __forceinline__ float check_scalar_bf(float value) {
    unsigned short bits;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

__global__ void bfround_check_kernel(const float* input, float* scalar,
                                    float* packed, int64_t n) {
    const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= n) return;
    const float low = input[i];
    const float high = i + 1 < n ? input[i + 1] : 0.f;
    const float2 pair = round_bf_pair(low, high);
    scalar[i] = check_scalar_bf(low);
    packed[i] = pair.x;
    if (i + 1 < n) {
        scalar[i + 1] = check_scalar_bf(high);
        packed[i + 1] = pair.y;
    }
}

std::vector<torch::Tensor> rounding_check(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat && input.is_contiguous(),
                "rounding_check requires a contiguous CUDA FP32 tensor");
    const c10::cuda::CUDAGuard guard(input.device());
    auto scalar = torch::empty_like(input);
    auto packed = torch::empty_like(input);
    if (input.numel()) {
        bfround_check_kernel<<<(input.numel() + 511) / 512, 256, 0,
                               c10::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(), scalar.data_ptr<float>(), packed.data_ptr<float>(),
            input.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {scalar, packed};
}
'''


def source_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F09 variant must be one of {VARIANTS}")
    source = consume_source_for(256)
    source = _replace_once(
        source,
        "__device__ __forceinline__ float pair8_dot(",
        _PAIR + "\n__device__ __forceinline__ float pair8_dot(",
    )
    if variant in ("qk", "both"):
        begin = source.index("__device__ __forceinline__ float pair8_dot(")
        end = source.index("    } else {", begin)
        compressed_qk = _replace_once(source[begin:end], _QK_OLD, _QK_NEW)
        source = source[:begin] + compressed_qk + source[end:]
    if variant in ("pv", "both"):
        source = _replace_once(source, _PV_OLD, _PV_NEW)
    return source.replace("consume_stage1", "bfround_stage1") + _CHECK


def verify_rounding(extension, device):
    """Run boundary/tie/sign checks; NaN classification, not payload, must match.

    Every 16-bit BF16 pattern seeds an FP32 bit pattern. Probe each exact
    boundary and both sides of its midpoint, plus neighboring FP32 ULPs.
    Pair each value with the opposite sign to detect reversed PTX operands.
    """
    base = torch.arange(65536, dtype=torch.int64) << 16
    offsets = torch.tensor((-1, 0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF), dtype=torch.int64)
    bits = ((base[:, None] + offsets[None, :]) & 0xFFFFFFFF).reshape(-1)
    paired_bits = torch.stack((bits, bits ^ 0x80000000), dim=-1).reshape(-1)
    values = paired_bits.to(torch.int32).view(torch.float32).to(device=device)
    scalar, packed = extension.rounding_check(values)
    nan = torch.isnan(values)
    mismatch = (~nan) & (scalar.view(torch.int32) != packed.view(torch.int32))
    mismatches = int(torch.count_nonzero(mismatch).item())
    nan_mismatches = int(torch.count_nonzero(
        nan & (~torch.isnan(scalar) | ~torch.isnan(packed))
    ).item())
    if mismatches or nan_mismatches:
        raise RuntimeError(
            f"F09 packed BF16 rounding mismatch: bits={mismatches}, NaN classes={nan_mismatches}"
        )
    # Exercise the public checker's masked last pair as well.
    tail = values[:7].contiguous()
    tail_scalar, tail_packed = extension.rounding_check(tail)
    tail_valid = ~torch.isnan(tail)
    if bool(torch.any(tail_valid & (
        tail_scalar.view(torch.int32) != tail_packed.view(torch.int32)
    )).item()):
        raise RuntimeError("F09 odd-size packed rounding mismatch")
    result = dict(
        bf16_seed_patterns=65536,
        input_values=values.numel(),
        non_nan_values=int(torch.count_nonzero(~nan).item()),
        bit_mismatches=mismatches,
        nan_class_mismatches=nan_mismatches,
        odd_tail_checked=True,
    )
    print(f"F09 rounding check: {result}", flush=True)
    return result


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, variant, max_context_len=32768):
    """Compile, verify rounding once per device, then return (extension, capacity)."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F09 packed rounding before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F09 packed rounding currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f09_bfround_t256_{variant}" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\n#include <vector>\n"
                "void residual_init();\nint64_t residual_capacity();\n"
                "std::vector<torch::Tensor> rounding_check(torch::Tensor);\n"
                "void residual_cuda(" + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda", "rounding_check"],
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
            _ROUNDING_RESULTS[device_key] = verify_rounding(
                extension, torch.device("cuda", torch.cuda.current_device())
            )
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]
