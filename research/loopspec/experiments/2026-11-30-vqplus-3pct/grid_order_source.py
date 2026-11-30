# SPDX-License-Identifier: Apache-2.0
"""F29: two CTA-axis permutations of the unchanged F18 vector reader.

Only logical block coordinates, the host grid, and the batch-axis policy
references change. All B*H*32 blocks and their original output slots remain.
Grid enumeration is not a promise about CUDA's block-to-SM scheduling.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


VARIANTS = ("head_fast", "head_outer")
_COORDINATES = "    const int b = blockIdx.x, h = blockIdx.y, split = blockIdx.z;"
_GRID = "    dim3 grid(q.size(0), q.size(1), SPLITS);"
_ASSERT = "    CUDA_KERNEL_ASSERT(active_target >= 0 || (gridDim.x >= 4 && gridDim.x <= 16));"
_POLICY = "PAYLOAD_SPLITS[gridDim.x - 4]"


def edits(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F29 grid order must be one of {VARIANTS}")
    if variant == "head_fast":
        coordinates = "    const int b = blockIdx.y, h = blockIdx.x, split = blockIdx.z;"
        grid = "    dim3 grid(q.size(1), q.size(0), SPLITS);"
    else:
        coordinates = "    const int b = blockIdx.y, h = blockIdx.z, split = blockIdx.x;"
        grid = "    dim3 grid(SPLITS, q.size(0), q.size(1));"
    return (
        (_COORDINATES, coordinates),
        (_GRID, grid),
        (_ASSERT, "    CUDA_KERNEL_ASSERT(active_target >= 0 || (gridDim.y >= 4 && gridDim.y <= 16));"),
        (_POLICY, "PAYLOAD_SPLITS[gridDim.y - 4]"),
    )


def source_for(variant):
    source = scale_source_for("vector")
    # Assert the complete current batch-axis usage before changing coordinates.
    # Do not rewrite the separate bfround_check_kernel's blockIdx.x.
    if source.count("gridDim.x") != 3 or "gridDim.y" in source or "gridDim.z" in source:
        raise RuntimeError("F29 requires a re-audit of F18 grid-dimension uses")
    for before, after in edits(variant):
        source = _replace_once(source, before, after)
    if "gridDim.x" in source or source.count("gridDim.y") != 3:
        raise RuntimeError("F29 failed to preserve the batch-axis policy contract")
    return source.replace("scale_stage1", "grid_order_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, variant, max_context_len=32768):
    """Return extension/actual capacity; the caller keeps R13 policy324."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F29 grid-order variants before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F29 grid-order variants currently target SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f29_grid_order_t256_{variant}" + context_suffix(max_context_len),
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
