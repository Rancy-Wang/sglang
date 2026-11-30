# SPDX-License-Identifier: Apache-2.0
"""F13: bounded next-token QK prefetch hints on the unchanged F02 reader.

The next location and code indices are read only to form hint addresses; no
decoded value replaces a current-token load. Volatile PTX with a memory
clobber keeps the hints ahead of subsequent source-level loads, at a possible
compiler scheduling cost that must be measured rather than assumed harmless.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


VARIANTS = ("centers_L1", "centers_L2", "all_L2")


def helpers_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F13 variant must be one of {VARIANTS}")
    level = "L1" if variant == "centers_L1" else "L2"
    rope_parameter = ", const float* rope" if variant == "all_L2" else ""
    extra_payload = r'''
        vq3_qk_prefetch_hint(residual + row * 64 + group * 2);
        vq3_qk_prefetch_hint(residual + row * 64 + group * 2 + 32);
        vq3_qk_prefetch_hint(scales + row * 4 + group / 8);
        vq3_qk_prefetch_hint(scales + row * 4 + group / 8 + 2);
''' if variant == "all_L2" else ""
    extra_rope = r'''
    vq3_qk_prefetch_hint(rope);
    vq3_qk_prefetch_hint(rope + 64);
''' if variant == "all_L2" else ""
    return r'''
__device__ __forceinline__ void vq3_qk_prefetch_hint(const void* address) {
    asm volatile("prefetch.global.''' + level + r''' [%0];" :: "l"(address) : "memory");
}

__device__ __forceinline__ void vq3_prefetch_qk_token(const uint8_t* idx,
    const __nv_bfloat16* table, const uint8_t* residual, const __half* scales,
    const __nv_bfloat16* hp, int loc, int offset, int heads, int head,
    int group''' + rope_parameter + r''') {
    if (loc < offset) {
        const long row = ((long)(loc >> 3) * heads + head) * 8 + (loc & 7);
        const int code0 = __ldg(idx + row * 32 + group);
        const int code1 = __ldg(idx + row * 32 + group + 16);
        vq3_qk_prefetch_hint(table + (group * 256 + code0) * 4);
        vq3_qk_prefetch_hint(table + ((group + 16) * 256 + code1) * 4);
''' + extra_payload + r'''
    } else {
        const long row = (long)(loc - offset) * heads + head;
        vq3_qk_prefetch_hint(hp + row * 128 + group * 4);
        vq3_qk_prefetch_hint(hp + row * 128 + group * 4 + 64);
    }
''' + extra_rope + r'''
}
'''


def prefetch_block_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F13 variant must be one of {VARIANTS}")
    rope_argument = (
        ", ROPE + (long)(start + next_n) * 128 + g * 4"
        if variant == "all_L2" else ""
    )
    return r'''        const int next_n = n + PHYSICAL_WARPS * 2;
        if (next_n < count) {
            vq3_prefetch_qk_token(KI, table, KR, KS, HK,
                (int)LOC[begin + start + next_n], offset, H, h, g''' + rope_argument + r''');
        }
'''


def source_for(variant):
    source = consume_source_for(256)
    source = _replace_once(
        source,
        "__device__ __forceinline__ float pair8_dot(",
        helpers_for(variant) + "\n__device__ __forceinline__ float pair8_dot(",
    )
    source = _replace_once(
        source,
        "        const int n = n0 + lane / 16;\n        float dot = 0;",
        "        const int n = n0 + lane / 16;\n" + prefetch_block_for(variant)
        + "        float dot = 0;",
    )
    return source.replace("consume_stage1", "prefetch_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, variant, max_context_len=32768):
    """Return (extension, measured capacity); all current loads remain F02's."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F13 prefetch before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F13 prefetch currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f13_prefetch_t256_{variant}" + context_suffix(max_context_len),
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
