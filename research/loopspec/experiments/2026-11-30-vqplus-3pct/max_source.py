# SPDX-License-Identifier: Apache-2.0
"""F23: produce the maximum while publishing unchanged F18 QK logits.

Only max ownership and its publication barrier change. All sum trees, FP32
reconstruction/RoPE, BF16 boundaries, partition and attention ABI stay intact.
The isolated bit-pattern gate runs before the extension is returned for use.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


_GUARD = r'''
#if !VQPLUS_GLOBAL || VQPLUS_ASYNC || VQPLUS_THREADS != 256
#error "F23 requires GLOBAL=1, ASYNC=0 and THREADS=256"
#endif
'''

_QK_START = "    #pragma unroll (UNROLL)\n    for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2)"
_STORE_OLD = "        if (g == 0 && n < count) prob[n] = dot * scale;"
_STORE_NEW = r'''        if (g == 0 && n < count) {
            const float logit = dot * scale;
            prob[n] = logit;
            qk_mx = fmaxf(qk_mx, logit);
        }'''

_SCAN_OLD = r'''    float mx = -INFINITY;
#pragma unroll 1
    for (int logical_warp = warp; logical_warp < WARPS; logical_warp += PHYSICAL_WARPS) {
        const int logical_tid = logical_warp * 32 + lane;
        mx = -INFINITY;
        for (int n = logical_tid; n < count; n += LOGICAL_THREADS) mx = fmaxf(mx, prob[n]);
        mx = warp_max(mx);
        if (!lane) reduce[logical_warp] = mx;
    }'''

_MAX_OLD = r'''    __syncthreads();
#if VQPLUS_ASYNC
    // No QK thread still reads the K table; softmax uses separate smem.
    copy_table(table, VC + h * TABLE);
#endif
''' + _SCAN_OLD

_MAX_NEW = r'''    float mx = warp_max(qk_mx);
    if (!lane) {
        reduce[warp] = mx;
        reduce[warp + PHYSICAL_WARPS] = -INFINITY;
    }'''

_BLOCK_MAX = r'''    __syncthreads();
    if (!warp) {
        mx = warp_max(lane < WARPS ? reduce[lane] : -INFINITY);
        if (!lane) output[blockIdx.x] = __float_as_int(mx);
    }'''

# Raw INT32 input prevents CPU float conversions from quieting signaling NaNs
# or normalizing their payloads. The two kernels cannot be folded together.
_CHECK_PREFIX = r'''

__global__ __launch_bounds__(THREADS, 6) void f23_old_max_check(
    const int* bits, const int* counts, int* output) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int count = counts[blockIdx.x];
    CUDA_KERNEL_ASSERT(count >= 0 && count <= CAP);
    const int* row = bits + static_cast<int64_t>(blockIdx.x) * CAP;
    __shared__ float prob[CAP];
    __shared__ float reduce[WARPS];
    // Identical token ownership and masked publication to the QK producer.
    for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2) {
        const int n = n0 + lane / 16;
        if ((lane & 15) == 0 && n < count) prob[n] = __int_as_float(row[n]);
    }
    __syncthreads();
'''

_CHECK_NEW_PREFIX = r'''
}

__global__ __launch_bounds__(THREADS, 6) void f23_new_max_check(
    const int* bits, const int* counts, int* output) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int count = counts[blockIdx.x];
    CUDA_KERNEL_ASSERT(count >= 0 && count <= CAP);
    const int* row = bits + static_cast<int64_t>(blockIdx.x) * CAP;
    __shared__ float prob[CAP];
    __shared__ float reduce[WARPS];
    float qk_mx = -INFINITY;
    for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2) {
        const int n = n0 + lane / 16;
        if ((lane & 15) == 0 && n < count) {
            const float logit = __int_as_float(row[n]);
            prob[n] = logit;
            qk_mx = fmaxf(qk_mx, logit);
        }
    }
'''

_CHECK_SUFFIX = r'''
}

std::vector<torch::Tensor> max_semantics_check(torch::Tensor bits, torch::Tensor counts) {
    TORCH_CHECK(bits.is_cuda() && bits.scalar_type() == at::kInt && bits.is_contiguous()
                && bits.dim() == 2 && bits.size(1) == CAP,
                "F23 bits must be contiguous CUDA INT32 [cases,CAP]");
    TORCH_CHECK(counts.is_cuda() && counts.scalar_type() == at::kInt
                && counts.is_contiguous() && counts.dim() == 1
                && counts.numel() == bits.size(0) && counts.device() == bits.device(),
                "F23 counts must be matching contiguous CUDA INT32 [cases]");
    TORCH_CHECK(bits.size(0) <= 2147483647, "F23 checker case grid exceeds INT32");
    const c10::cuda::CUDAGuard guard(bits.device());
    auto old_result = torch::empty_like(counts);
    auto new_result = torch::empty_like(counts);
    if (counts.numel()) {
        const int cases = static_cast<int>(counts.numel());
        const auto stream = c10::cuda::getCurrentCUDAStream();
        f23_old_max_check<<<cases, THREADS, 0, stream>>>(
            bits.data_ptr<int>(), counts.data_ptr<int>(), old_result.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        f23_new_max_check<<<cases, THREADS, 0, stream>>>(
            bits.data_ptr<int>(), counts.data_ptr<int>(), new_result.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {old_result, new_result};
}
'''


def checker_source():
    return (_CHECK_PREFIX + _SCAN_OLD + "\n" + _BLOCK_MAX
            + _CHECK_NEW_PREFIX + _MAX_NEW + "\n" + _BLOCK_MAX + _CHECK_SUFFIX)


def source_for():
    source = scale_source_for("vector")
    source = _replace_once(source, _QK_START, "    float qk_mx = -INFINITY;\n" + _QK_START)
    source = _replace_once(source, _STORE_OLD, _STORE_NEW)
    source = _replace_once(source, _MAX_OLD, _MAX_NEW)
    # Defaults and includes precede this guard; reject unsupported compilation.
    source = _replace_once(source, "constexpr int THREADS =", _GUARD + "\nconstexpr int THREADS =")
    return source.replace("scale_stage1", "max_stage1") + checker_source()


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}
_SEMANTICS_RESULTS = {}


def prepare(device, max_context_len=32768):
    """Return (verified extension, actual capacity), retaining policy324."""
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix

    from max_semantics_probe import verify_max_semantics

    source = context_source(source_for(), max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F23 producer max before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F23 producer max currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name="vq3_f23_producer_max_t256" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\n#include <vector>\n"
                "void residual_init();\nint64_t residual_capacity();\n"
                "std::vector<torch::Tensor> rounding_check(torch::Tensor);\n"
                "std::vector<torch::Tensor> max_semantics_check(torch::Tensor,torch::Tensor);\n"
                "void residual_cuda(" + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda",
                           "rounding_check", "max_semantics_check"],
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
            check_device = torch.device("cuda", torch.cuda.current_device())
            _ROUNDING_RESULTS[device_key] = verify_rounding(extension, check_device)
            _SEMANTICS_RESULTS[device_key] = verify_max_semantics(
                extension, check_device, 1280 if key else 1024,
            )
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]
