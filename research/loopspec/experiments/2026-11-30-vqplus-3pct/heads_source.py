# SPDX-License-Identifier: Apache-2.0
"""F26: specialize the existing F18 payload address arithmetic for H8.

All row and pointer arithmetic remains native 64-bit. The private extension
rejects other head counts before launch; callers must retain their original
reader outside the H8 selection rather than treating this as a generic kernel.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


_SIGNATURE_OLD = "    int H, int offset, long qs, long qh, float scale, int active_target) {"
_SIGNATURE_NEW = (
    "    int runtime_heads, int offset, long qs, long qh, float scale, int active_target) {\n"
    "    constexpr int H = 8;"
)
_HOST_ENTRY = "torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n"
_HEAD_GUARD = (
    '    TORCH_CHECK(q.size(1) == 8, "F26 private reader requires H8; '
    'select the original reader for other head counts");\n'
)


def source_for():
    source = scale_source_for("vector")
    source = _replace_once(source, _SIGNATURE_OLD, _SIGNATURE_NEW)
    source = _replace_once(source, _HOST_ENTRY, _HOST_ENTRY + _HEAD_GUARD)
    return source.replace("scale_stage1", "heads_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, max_context_len=32768):
    """Return H8 extension and actual capacity; caller retains policy324."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(), max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F26 H8 specialization before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F26 H8 specialization currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name="vq3_f26_heads8_t256" + context_suffix(max_context_len),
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
