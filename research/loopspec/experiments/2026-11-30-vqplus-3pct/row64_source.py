# SPDX-License-Identifier: Apache-2.0
"""F24: share exact 64-bit payload rows between F18's QK and PV helpers.

Nonnegative metadata is a compressed page/head row. Negative metadata is
-(HP row + 1), preserving HP row zero without narrowing either address path.
Only row computation moves; all payload addresses and floating-point math
after it retain their original expressions and order.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


_COMPRESSED_ROW = "const long row = ((long)(loc >> 3) * heads + head) * 8 + (loc & 7);"
_HP_ROW = "const long row = (long)(loc - offset) * heads + head;"
_SMEM_OLD = (
    "constexpr int SMEM = TABLE_SMEM + 128 * 4 + CAP * 4 + WARPS * 128 * 4 "
    "+ WARPS * 4 + 8 + CAP * 4;"
)
_SMEM_NEW = _SMEM_OLD[:-len("CAP * 4;")] + "CAP * 8;"
_META_OLD = """    for (int n = tid; n < count; n += THREADS)
        loc_s[n] = (int)LOC[begin + start + n];"""
_META_NEW = """    for (int n = tid; n < count; n += THREADS) {
        const int loc = (int)LOC[begin + start + n];
        if (loc < offset) {
            row_s[n] = ((long)(loc >> 3) * H + h) * 8 + (loc & 7);
        } else {
            const long row = (long)(loc - offset) * H + h;
            row_s[n] = -row - 1;
        }
    }"""
_CALL_EDITS = (
    (
        "pair8_dot(KI, table, KR, KS, HK, loc_s[n],\n"
        "                            offset, H, h, g, rope, qlo, qhi);",
        "pair8_dot(KI, table, KR, KS, HK, row_s[n],\n"
        "                            g, rope, qlo, qhi);",
    ),
    (
        "pv16(VI, table, VR, VS, HV, loc_s[n], offset, H, h, vgroup, p, acc);",
        "pv16(VI, table, VR, VS, HV, row_s[n], vgroup, p, acc);",
    ),
)


def _row_helper(helper, group):
    helper = _replace_once(
        helper,
        f"int loc, int offset, int heads, int head, int {group},",
        f"long tagged_row, int {group},",
    )
    helper = _replace_once(helper, "if (loc < offset) {", "if (tagged_row >= 0) {")
    helper = _replace_once(helper, _COMPRESSED_ROW, "const long row = tagged_row;")
    return _replace_once(helper, _HP_ROW, "const long row = -tagged_row - 1;")


def source_for():
    source = scale_source_for("vector")
    for begin, end, group in (
        ("__device__ __forceinline__ float pair8_dot(",
         "__device__ __forceinline__ void pv16(", "group"),
        ("__device__ __forceinline__ void pv16(",
         "__device__ __forceinline__ void copy_table", "group16"),
    ):
        if source.count(begin) != 1 or source.count(end) != 1:
            raise RuntimeError("Re-audit F24 active payload helper boundaries")
        start = source.index(begin)
        stop = source.index(end, start)
        source = source[:start] + _row_helper(source[start:stop], group) + source[stop:]
    source = _replace_once(source, _SMEM_OLD, _SMEM_NEW)
    source = _replace_once(
        source,
        "    int* loc_s = reinterpret_cast<int*>(stats + 2);",
        "    static_assert(sizeof(long) == 8, \"F24 requires 64-bit long\");\n"
        "    static_assert((SMEM - CAP * 8) % 8 == 0, \"F24 row alignment\");\n"
        "    long* row_s = reinterpret_cast<long*>(stats + 2);",
    )
    source = _replace_once(source, _META_OLD, _META_NEW)
    for old, new in _CALL_EDITS:
        source = _replace_once(source, old, new)
    if "loc_s" in source:
        raise RuntimeError("F24 retained an unaudited INT32 metadata consumer")
    return source.replace("scale_stage1", "row64_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}


def prepare(device, max_context_len=32768):
    """Return extension and actual capacity, retaining logical policy324."""
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(), max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F24 shared row64 before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F24 shared row64 currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name="vq3_f24_row64_t256" + context_suffix(max_context_len),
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
