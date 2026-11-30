# SPDX-License-Identifier: Apache-2.0
"""F30: publish original empty outputs before the per-split integer division.

Every B*H*32 CTA still launches. The original partition/assert/count-zero path
remains for all CTAs not rejected by the proven-empty condition.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


_DESTINATION = "    const long dst = ((long)b * H + h) * SPLITS + split;\n"
_PER = "    const int per = (length + active - 1) / active;"
_EARLY = r'''    if (!length || split >= active) {
        if (tid < 128) OUT[dst * 128 + tid] = 0;
        if (!tid) LSE[dst] = -INFINITY;
        return;
    }
'''


def source_for():
    source = scale_source_for("vector")
    source = _replace_once(source, _DESTINATION, "")
    source = _replace_once(source, _PER, _DESTINATION + _EARLY + _PER)
    return source.replace("scale_stage1", "empty_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, max_context_len=32768):
    """Return extension/capacity; SASS must show division bypass before timing."""
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix

    source = context_source(source_for(), max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F30 empty-CTA reader before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F30 empty-CTA reader currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name="vq3_f30_empty_before_per_t256" + context_suffix(max_context_len),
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
