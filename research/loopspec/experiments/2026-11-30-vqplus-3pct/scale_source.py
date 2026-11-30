# SPDX-License-Identifier: Apache-2.0
"""F18: two exact QK scale-load alternatives on the unchanged F12 PV reader.

The vector form reads the existing aligned four-half row. The broadcast form
uses each token's complete eight-lane scale group, excluding the other token
from its shuffle mask. Neither form changes the subsequent FP32 arithmetic.
Actual instruction selection and speed remain GPU measurement questions.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from combined_source import source_for as combined_source_for


VARIANTS = ("vector", "broadcast")
_SCALE_OLD = r'''        const float scale0 = __half2float(__ldg(scales + row * 4 + group / 8));
        const float scale1 = __half2float(__ldg(scales + row * 4 + group / 8 + 2));'''

_SCALE_VECTOR = r'''        const uint2 scale_words = __ldg(reinterpret_cast<const uint2*>(scales + row * 4));
        const unsigned scale_shift = (group / 8) * 16;
        const float scale0 = __half2float(__ushort_as_half(
            static_cast<unsigned short>(scale_words.x >> scale_shift)));
        const float scale1 = __half2float(__ushort_as_half(
            static_cast<unsigned short>(scale_words.y >> scale_shift)));'''

_SCALE_BROADCAST = r'''        float scale0 = 0.f, scale1 = 0.f;
        const unsigned scale_members = 0xffu << (threadIdx.x & 24);
        if ((group & 7) == 0) {
            scale0 = __half2float(__ldg(scales + row * 4 + group / 8));
            scale1 = __half2float(__ldg(scales + row * 4 + group / 8 + 2));
        }
        scale0 = __shfl_sync(scale_members, scale0, 0, 8);
        scale1 = __shfl_sync(scale_members, scale1, 0, 8);'''


def scale_block_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F18 variant must be one of {VARIANTS}")
    return _SCALE_VECTOR if variant == "vector" else _SCALE_BROADCAST


def source_for(variant):
    source = combined_source_for("pv")
    begin = source.index("__device__ __forceinline__ float pair8_dot(")
    end = source.index("    } else {", begin)
    compressed_qk = _replace_once(source[begin:end], _SCALE_OLD, scale_block_for(variant))
    source = source[:begin] + compressed_qk + source[end:]
    return source.replace("combined_stage1", "scale_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, variant, max_context_len=32768):
    """Return (extension, resident capacity); the caller retains policy324."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F18 QK scale variants before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F18 QK scale variants currently target SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f18_scale_t256_{variant}" + context_suffix(max_context_len),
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
