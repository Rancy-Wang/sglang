# SPDX-License-Identifier: Apache-2.0
"""F03: launch-bound and no-alias ablations of the exact F02 consume256 path.

Only compiler resource constraints or stage-1 pointer qualifiers change.
The restrict variant requires OUT and LSE to be disjoint from each other and
all read inputs, as in the existing reader's separately allocated buffers.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import prepare as prepare_consume
from consume_source import source_for as consume_source_for


VARIANTS = ("b4", "b5", "b6", "b7", "b8", "restrict_b6")


def source_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F03 variant must be one of {VARIANTS}")
    source = consume_source_for(256)
    if variant == "b6":
        return source
    if variant == "restrict_b6":
        start = source.index("void consume_stage1(")
        end = source.index("    int H,", start)
        parameters = source[start:end]
        if parameters.count("* ") != 16 or "__restrict__" in parameters:
            raise RuntimeError("Re-audit F02 stage-1 tensor pointer parameters")
        source = _replace_once(
            source, parameters, parameters.replace("* ", "* __restrict__ ")
        )
    else:
        source = _replace_once(
            source,
            "__launch_bounds__(THREADS, 6)",
            f"__launch_bounds__(THREADS, {int(variant[1:])})",
        )
    return source.replace("consume_stage1", "resource_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, variant, max_context_len=32768):
    """Return (extension, measured resident capacity), without retuning splits.

    The b6 control delegates to F02's original compilation and cache identity.
    """
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(variant), max_context_len)
    if variant == "b6":
        return prepare_consume(device, threads=256, max_context_len=max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F03 resource variant before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F03 resource variants currently target SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f03_resource_t256_{variant}" + context_suffix(max_context_len),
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
