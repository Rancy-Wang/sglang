# SPDX-License-Identifier: Apache-2.0
"""F08: fewer physical CTAs, preserving all 32 logical split identities.

Each CTA walks one residue class of logical split indices. Empty splits still
write zero/-infinity; active splits retain F02's complete computation. The
added uniform barrier protects shared storage before the next active split.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for


GRID_SIZES = (6, 8, 16)


def source_for(grid_z):
    if grid_z not in GRID_SIZES:
        raise ValueError(f"F08 physical grid z must be one of {GRID_SIZES}")
    source = consume_source_for(256)
    source = _replace_once(
        source,
        "    const int b = blockIdx.x, h = blockIdx.y, split = blockIdx.z;",
        "    const int b = blockIdx.x, h = blockIdx.y;",
    )
    source = _replace_once(
        source,
        "    const int start = split * per, count = max(0, min(per, length - start));",
        "    // SPLITS remains 32: physical grid size does not change partitions.\n"
        "#pragma unroll 1\n"
        "    for (int split = blockIdx.z; split < SPLITS; split += gridDim.z) {\n"
        "    const int start = split * per, count = max(0, min(per, length - start));",
    )
    source = _replace_once(
        source,
        "        if (!tid) LSE[dst] = -INFINITY;\n        return;",
        "        if (!tid) LSE[dst] = -INFINITY;\n"
        "        continue; // count is CTA-uniform; no shared data was touched",
    )
    source = _replace_once(
        source,
        "        OUT[dst * 128 + tid] = total / stats[1];\n    }\n}",
        "        OUT[dst * 128 + tid] = total / stats[1];\n    }\n"
        "    __syncthreads(); // all output consumers finish before shared reuse\n"
        "    } // next logical split\n}",
    )
    source = _replace_once(
        source,
        "    dim3 grid(q.size(0), q.size(1), SPLITS);",
        f"    dim3 grid(q.size(0), q.size(1), {grid_z});",
    )
    return source.replace("consume_stage1", "compact_grid_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, grid_z, max_context_len=32768):
    """Return (extension, resident capacity), leaving logical splits at 32."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(grid_z), max_context_len)
    key = (grid_z, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F08 compact grid before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F08 compact grid currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f08_compact_grid_t256_z{grid_z}" + context_suffix(max_context_len),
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
