# SPDX-License-Identifier: Apache-2.0
"""F01: smaller physical CTAs with the retained 512-thread reduction tree.

The baseline source, codec, split policy, and final split merge remain controls.
Only independent QK token ownership and physical scheduling of logical warps
change. Negative targets retain the baseline payload policy's B4..16 domain;
positive targets permit explicit, already-established baseline partitions.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import (
    _SOURCE,
    _replace_once,
)


def source_for(threads=256):
    if threads not in (128, 256):
        raise ValueError("F01 supports 128 or 256 physical threads")
    source = _replace_once(
        _SOURCE,
        "constexpr int THREADS = VQPLUS_THREADS, WARPS = THREADS / 32, TABLE = 32 * 256 * 4;",
        "constexpr int THREADS = VQPLUS_THREADS, WARPS = 16, TABLE = 32 * 256 * 4;\n"
        "constexpr int PHYSICAL_WARPS = THREADS / 32, LOGICAL_THREADS = WARPS * 32;",
    )
    source = _replace_once(
        source,
        "__launch_bounds__(THREADS, 3)",
        f"__launch_bounds__(THREADS, {1536 // threads})",
    )
    source = _replace_once(
        source,
        "    const int requested = active_target < 0",
        "    CUDA_KERNEL_ASSERT(active_target >= 0 || (gridDim.x >= 4 && gridDim.x <= 16));\n"
        "    const int requested = active_target < 0",
    )
    # Each token's QK expression and width-16 shuffle tree are independent of
    # which warp evaluates it. Keep the original expression byte-for-byte.
    source = _replace_once(
        source,
        "for (int n0 = warp * 2; n0 < count; n0 += WARPS * 2)",
        "for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2)",
    )
    source = _replace_once(
        source,
        """    float mx = -INFINITY;
    for (int n = tid; n < count; n += THREADS) mx = fmaxf(mx, prob[n]);
    mx = warp_max(mx);
    if (!lane) reduce[warp] = mx;""",
        """    float mx = -INFINITY;
#pragma unroll 1
    for (int logical_warp = warp; logical_warp < WARPS; logical_warp += PHYSICAL_WARPS) {
        const int logical_tid = logical_warp * 32 + lane;
        mx = -INFINITY;
        for (int n = logical_tid; n < count; n += LOGICAL_THREADS) mx = fmaxf(mx, prob[n]);
        mx = warp_max(mx);
        if (!lane) reduce[logical_warp] = mx;
    }""",
    )
    source = _replace_once(
        source,
        """    float sum = 0;
    for (int n = tid; n < count; n += THREADS) {
        float p = __expf(prob[n] - stats[0]); prob[n] = p; sum += p;
    }
    sum = warp_sum(sum);
    if (!lane) reduce[warp] = sum;""",
        """    float sum = 0;
#pragma unroll 1
    for (int logical_warp = warp; logical_warp < WARPS; logical_warp += PHYSICAL_WARPS) {
        const int logical_tid = logical_warp * 32 + lane;
        sum = 0;
        for (int n = logical_tid; n < count; n += LOGICAL_THREADS) {
            float p = __expf(prob[n] - stats[0]); prob[n] = p; sum += p;
        }
        sum = warp_sum(sum);
        if (!lane) reduce[logical_warp] = sum;
    }""",
    )
    # Finish one logical warp's entire PV accumulation before reusing its
    # registers for the next. All sixteen partial rows retain their identities.
    start = source.index("    // Four tokens per warp,")
    end = source.index("    __syncthreads();\n    if (tid < 128)", start)
    original_pv = source[start:end]
    virtual_pv = _replace_once(
        original_pv,
        "    float acc[16] = {};",
        "#pragma unroll 1\n"
        "    for (int logical_warp = warp; logical_warp < WARPS; logical_warp += PHYSICAL_WARPS) {\n"
        "    float acc[16] = {};",
    )
    virtual_pv = _replace_once(
        virtual_pv,
        "for (int n0 = warp * 4; n0 < count; n0 += WARPS * 4)",
        "for (int n0 = logical_warp * 4; n0 < count; n0 += WARPS * 4)",
    )
    virtual_pv = _replace_once(
        virtual_pv,
        "values[warp * 128 + vgroup * 16 + j]",
        "values[logical_warp * 128 + vgroup * 16 + j]",
    )
    source = source[:start] + virtual_pv + "    }\n" + source[end:]
    return source.replace("payload_stage1", "topology_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}


def prepare(device, threads=256, max_context_len=32768):
    """Return (extension, measured resident CTA capacity), before capture.

    Capacity is diagnostic: do not substitute it into the baseline split
    policy. The CUDA negative-target lookup still uses the unchanged R13 LUT.
    """
    from sglang.kernels.ops.loopvq.residual_context import (
        context_source,
        context_suffix,
    )

    source = context_source(source_for(threads), max_context_len)
    key = (threads, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F01 topology before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F01 topology currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f01_topology_t{threads}_logical512" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\n"
                "int64_t residual_capacity();\nvoid residual_cuda("
                + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    f"-DVQPLUS_THREADS={threads}", "-DVQPLUS_UNROLL=1",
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
