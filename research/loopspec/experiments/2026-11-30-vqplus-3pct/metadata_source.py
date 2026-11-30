# SPDX-License-Identifier: Apache-2.0
"""F05: shared location metadata and isolated shallow QK loop unrolling.

All variants derive from F02 consume256 and retain its codec, split policy,
logical reduction topology, and arithmetic. The location prepass uses the
existing pre-QK barrier; its appended scratch follows the context's CAP.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


VARIANTS = ("loc_only", "qk_unroll2", "combined")


def source_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F05 variant must be one of {VARIANTS}")
    source = consume_source_for(256)
    if variant in ("loc_only", "combined"):
        location = "(int)LOC[begin + start + n]"
        if source.count(location) != 2:
            raise RuntimeError("Re-audit the F02 QK and PV location loads")
        source = source.replace(location, "loc_s[n]")
        source = _replace_once(
            source,
            "constexpr int SMEM = TABLE_SMEM + 128 * 4 + CAP * 4 + WARPS * 128 * 4 + WARPS * 4 + 8;",
            "constexpr int SMEM = TABLE_SMEM + 128 * 4 + CAP * 4 + WARPS * 128 * 4 + WARPS * 4 + 8 + CAP * 4;",
        )
        source = _replace_once(
            source,
            "    float* stats = reduce + WARPS;",
            "    float* stats = reduce + WARPS;\n"
            "    int* loc_s = reinterpret_cast<int*>(stats + 2);",
        )
        source = _replace_once(
            source,
            "    if (tid < 128) query[tid] = __bfloat162float(Q[b * qs + h * qh + tid]);",
            "    if (tid < 128) query[tid] = __bfloat162float(Q[b * qs + h * qh + tid]);\n"
            "    for (int n = tid; n < count; n += THREADS)\n"
            "        loc_s[n] = (int)LOC[begin + start + n];",
        )
    if variant in ("qk_unroll2", "combined"):
        source = _replace_once(
            source,
            "    #pragma unroll (UNROLL)\n"
            "    for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2)",
            "    #pragma unroll 2\n"
            "    for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2)",
        )
    return source.replace("consume_stage1", "metadata_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, variant, max_context_len=32768):
    """Return (extension, measured resident capacity), preserving all splits."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F05 metadata variant before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F05 metadata variants currently target SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f05_metadata_t256_{variant}" + context_suffix(max_context_len),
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
