# SPDX-License-Identifier: Apache-2.0
"""F21: a bijective PV shared-scratch permutation on exact F18 vector math.

Only the two internal scratch address sites change. Per-lane accumulations,
warp shuffles, all sixteen logical partial rows and their final addition
order remain the F18 source. Query storage and the public cache stay intact.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


_COORD = r'''
__device__ __forceinline__ int pv_bank_coord(int coord) {
    return coord ^ (coord >> 5);
}
'''

_STORE_OLD = "values[logical_warp * 128 + vgroup * 16 + j] = acc[j];"
_STORE_NEW = "values[logical_warp * 128 + pv_bank_coord(vgroup * 16 + j)] = acc[j];"
_LOAD_OLD = "for (int w = 0; w < WARPS; ++w) total += values[w * 128 + tid];"
_LOAD_NEW = "for (int w = 0; w < WARPS; ++w) total += values[w * 128 + pv_bank_coord(tid)];"


def source_for():
    source = scale_source_for("vector")
    source = _replace_once(
        source,
        "__device__ __forceinline__ float pair8_dot(",
        _COORD + "\n__device__ __forceinline__ float pair8_dot(",
    )
    source = _replace_once(source, _STORE_OLD, _STORE_NEW)
    source = _replace_once(source, _LOAD_OLD, _LOAD_NEW)
    return source.replace("scale_stage1", "bank_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, max_context_len=32768):
    """Return (extension, actual resident capacity); retain logical policy324."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(), max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F21 PV bank permutation before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F21 PV bank permutation currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name="vq3_f21_pv_bank_t256" + context_suffix(max_context_len),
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
