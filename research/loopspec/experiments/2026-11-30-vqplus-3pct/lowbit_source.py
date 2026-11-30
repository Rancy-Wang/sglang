# SPDX-License-Identifier: Apache-2.0
"""C05 isolated B16/N2K mixed K4/V2-or-V3 reader, not production dispatch.

The default parent is F05 LOC-only, itself derived from F02 consume256.
Only V's packed recovery/scale address changes. K4, FP32 arithmetic after
recovery, BF16 rounding and reduction topology remain the parent's contract.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from consume_source import source_for as consume_source_for
from metadata_source import source_for as metadata_source_for


VARIANTS = {"v2g32": (2, 32), "v2g16": (2, 16), "v3g32": (3, 32)}
PARENTS = ("consume256", "loc_only")
_PV_START = "__device__ __forceinline__ void pv16("
_PV_END = "__device__ __forceinline__ void copy_table"
_OLD_LOAD = """        const uint2 packed = __ldg(reinterpret_cast<const uint2*>(residual + row * 64 + group16 * 8));
        const float scale = __half2float(__ldg(scales + row * 4 + group16 / 2));"""
_OLD_GROUP = "            const unsigned z = (group < 2 ? packed.x : packed.y) >> ((group & 1) * 16);"
_OLD_SIGN = "const int r = (int)(z << (28 - j * 4)) >> 28;"
_HOST_ANCHOR = "torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n"


def parent_source(parent):
    if parent not in PARENTS:
        raise ValueError(f"C05 parent must be one of {PARENTS}")
    return consume_source_for(256) if parent == "consume256" else metadata_source_for("loc_only")


def host_guards(variant):
    bits, group = VARIANTS[variant]
    width, scales = 128 * bits // 8, 128 // group
    return (
        '    TORCH_CHECK(q.dim() == 3 && q.size(0) == 16 && q.size(1) == 8 && q.size(2) == 128, '
        '"C05 experiment supports only B16/H8/D128; other dispatch is not integrated");\n'
        '    TORCH_CHECK(ptr.numel() == 17 && loc.numel() == 32768, '
        '"C05 experiment requires the B16/N2048 fixture");\n'
        f'    TORCH_CHECK(vr.dim() == 3 && vr.size(1) == 8 && vr.size(2) == {width}, '
        '"C05 V packed width does not match the selected codec");\n'
        f'    TORCH_CHECK(vs.dim() == 3 && vs.size(1) == 8 && vs.size(2) == {scales}, '
        '"C05 V scale width does not match the selected codec");\n'
        '    TORCH_CHECK(kr.dim() == 3 && kr.size(2) == 64 && ks.dim() == 3 && ks.size(2) == 4, '
        '"C05 retains K4 group32");\n'
    )


def pv_edits(variant):
    if variant not in VARIANTS:
        raise ValueError(f"C05 variant must be one of {tuple(VARIANTS)}")
    bits, group = VARIANTS[variant]
    if bits == 2:
        scale_count = 128 // group
        scale_group = "group16 / 2" if group == 32 else "group16"
        load = (
            "        const unsigned packed = __ldg(reinterpret_cast<const unsigned*>(residual + row * 32 + group16 * 4));\n"
            f"        const float scale = __half2float(__ldg(scales + row * {scale_count} + {scale_group}));"
        )
        group_extract = "            const unsigned z = packed >> (group * 8);"
        sign = "const int r = (int)(z << (30 - j * 2)) >> 30;"
    else:
        load = """        const uint8_t* payload = residual + row * 48 + group16 * 6;
        const unsigned w0 = __ldg(reinterpret_cast<const uint16_t*>(payload));
        const unsigned w1 = __ldg(reinterpret_cast<const uint16_t*>(payload + 2));
        const unsigned w2 = __ldg(reinterpret_cast<const uint16_t*>(payload + 4));
        const float scale = __half2float(__ldg(scales + row * 4 + group16 / 2));"""
        # Four 12-bit groups cover the same continuous48-bit C04 bitstream.
        # All loads are2-byte aligned; no64-bit shift or row overread is needed.
        group_extract = """            const unsigned z = group == 0 ? w0
                : group == 1 ? (w0 >> 12) | (w1 << 4)
                : group == 2 ? (w1 >> 8) | (w2 << 8) : w2 >> 4;"""
        sign = "const int r = (int)(z << (29 - j * 3)) >> 29;"
    return ((_OLD_LOAD, load), (_OLD_GROUP, group_extract), (_OLD_SIGN, sign))


def source_for(variant, parent="loc_only"):
    edits = pv_edits(variant)
    source = parent_source(parent)
    if source.count(_PV_START) != 1 or source.count(_PV_END) != 1:
        raise RuntimeError("Re-audit C05 PV helper boundaries")
    start, stop = source.index(_PV_START), source.index(_PV_END)
    pv = source[start:stop]
    for old, new in edits:
        pv = _replace_once(pv, old, new)
    source = source[:start] + pv + source[stop:]
    source = _replace_once(source, _HOST_ANCHOR, _HOST_ANCHOR + host_guards(variant))
    old_kernel = "consume_stage1" if parent == "consume256" else "metadata_stage1"
    return source.replace(old_kernel, "lowbit_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, variant, max_context_len=32768, *, parent="loc_only"):
    """Return the task-only extension and actual capacity, not a dispatch flag."""
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix

    if max_context_len < 2048:
        raise ValueError("C05's isolated fixture requires N2048 capacity")
    source = context_source(source_for(variant, parent), max_context_len)
    key = (variant, parent, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare C05 low-bit module before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("C05 targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_c05_lowbit_{variant}_{parent}" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\n"
                "int64_t residual_capacity();\nvoid residual_cuda("
                + ",".join(["torch::Tensor"] * 16) + ",int64_t,double,int64_t);",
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
