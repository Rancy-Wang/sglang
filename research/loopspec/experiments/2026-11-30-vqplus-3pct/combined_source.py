# SPDX-License-Identifier: Apache-2.0
"""F12: combine F05 location staging with F09 packed BF16 conversion.

The variants are experiments: independently measured improvements need not
compose. Reuse F09's exact conversion helper and GPU verification, while the
location prepass, scratch layout, and numerical topology remain F05 loc_only.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import (
    _CHECK,
    _PAIR,
    _PV_NEW,
    _PV_OLD,
    _QK_NEW,
    _QK_OLD,
    verify_rounding,
)
from metadata_source import source_for as metadata_source_for


VARIANTS = ("qk", "pv", "both")


def source_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F12 variant must be one of {VARIANTS}")
    source = metadata_source_for("loc_only")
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
    return source.replace("metadata_stage1", "combined_stage1") + _CHECK


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, variant, max_context_len=32768):
    """Verify the compiled conversion, then return (extension, actual capacity)."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F12 combined variant before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F12 combined variants currently target SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f12_combined_t256_{variant}" + context_suffix(max_context_len),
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
