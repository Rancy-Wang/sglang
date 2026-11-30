# SPDX-License-Identifier: Apache-2.0
"""F19 task-only exact32-slot merge and last-contributing-CTA experiment.

No production dispatch is changed. Every concurrent invocation must own its
partial/LSE/output/counters. Completed sequential replays reset counters in
the last CTA, so there is no per-replay reset kernel hidden from timing.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once
from combined_source import source_for as combined_source_for
from scale_source import source_for as scale_source_for
from bfround_source import verify_rounding


PARENTS = ("f18_vector", "f12_pv")


MERGE = r'''
// Arithmetic matches the inspected SM80/Triton3.8 TOTAL_SPLITS=32 kernel.
// Explicit PTX is needed: div.full is not CUDA's default IEEE division.
__device__ __forceinline__ float f19_exp(float value) {
    const float scaled = __fmul_rn(value, __int_as_float(0x3fb8aa3b));
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(scaled));
    return result;
}
__device__ __forceinline__ float f19_div(float x, float y) {
    float result;
    asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
    return result;
}
__device__ __forceinline__ float f19_max(float x, float y) {
    float result;
    asm("max.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
    return result;
}

__device__ __forceinline__ float f19_partial(
    const volatile float* partial, unsigned valid, int split, int dim) {
    // Mask using validity, not weight!=0: an underflowed weight can still
    // multiply a negative finite value and must retain its signed zero.
    return (valid & (1u << split)) ? partial[split * 128 + dim] : 0.f;
}

__device__ __forceinline__ void f19_merge_body(
    const volatile float* partial, const volatile float* lse,
    __nv_bfloat16* output, float* debug_output, float* scratch,
    int logical_nonempty) {
    const int tid = threadIdx.x;
    if (tid < 32) {
        const float value = tid < logical_nonempty ? lse[tid] : -INFINITY;
        const bool valid = value > -INFINITY;
        float maximum = value;
#pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            maximum = f19_max(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
        const float safe_maximum = maximum > -INFINITY ? maximum : 0.f;
        const float weight = valid ? f19_exp(__fsub_rn(value, safe_maximum)) : 0.f;
        scratch[tid] = weight;
        float denominator = weight;
#pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            denominator = __fadd_rn(denominator, __shfl_xor_sync(0xffffffff, denominator, delta));
        const unsigned valid_bits = __ballot_sync(0xffffffff, valid);
        if (!tid) {
            scratch[32] = denominator;
            reinterpret_cast<unsigned*>(scratch)[33] = valid_bits;
        }
    }
    __syncthreads();
    if (tid < 128) {
        const unsigned valid = reinterpret_cast<unsigned*>(scratch)[33];
        float group_sum[4];
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            const float a = __fmaf_rn(scratch[group], f19_partial(partial, valid, group, tid),
                __fmul_rn(scratch[group + 4], f19_partial(partial, valid, group + 4, tid)));
            const float b = __fmaf_rn(scratch[group + 8], f19_partial(partial, valid, group + 8, tid),
                __fmul_rn(scratch[group + 12], f19_partial(partial, valid, group + 12, tid)));
            const float c = __fmaf_rn(scratch[group + 16], f19_partial(partial, valid, group + 16, tid),
                __fmul_rn(scratch[group + 20], f19_partial(partial, valid, group + 20, tid)));
            const float d = __fmaf_rn(scratch[group + 24], f19_partial(partial, valid, group + 24, tid),
                __fmul_rn(scratch[group + 28], f19_partial(partial, valid, group + 28, tid)));
            group_sum[group] = __fadd_rn(__fadd_rn(a, b), __fadd_rn(c, d));
        }
        const float numerator = __fadd_rn(__fadd_rn(group_sum[0], group_sum[2]),
                                        __fadd_rn(group_sum[1], group_sum[3]));
        const float denominator = scratch[32];
        const float divided = f19_div(numerator, denominator > 0.f ? denominator : 1.f);
        const float result = denominator > 0.f ? divided : 0.f;
        output[tid] = __float2bfloat16_rn(result);
        if (debug_output) debug_output[tid] = result;
    }
}

__device__ __forceinline__ void f19_publish_and_merge(
    volatile float* partial, volatile float* lse, __nv_bfloat16* output,
    int* counter, char* raw, int logical_nonempty) {
    const int tid = threadIdx.x;
    // All128 output writers publish; fencing only the leader is insufficient.
    if (tid < 128) __threadfence();
    __syncthreads();
    int* is_last = reinterpret_cast<int*>(raw + SMEM - sizeof(int));
    if (!tid) {
        const int participants = max(1, logical_nonempty);
        const int arrived = atomicAdd(counter, 1);
        CUDA_KERNEL_ASSERT(arrived >= 0 && arrived < participants);
        *is_last = arrived == participants - 1;
    }
    __syncthreads();
    if (*is_last) {
        // The flag lives beyond the merge scratch, so no warp can overwrite
        // it before another warp has evaluated this uniform branch.
        f19_merge_body(partial, lse, output, nullptr,
                       reinterpret_cast<float*>(raw), logical_nonempty);
        if (tid < 128) __threadfence();
        __syncthreads();
        if (!tid) atomicExch(counter, 0);
    }
}

__global__ void f19_standalone_merge(const float* partial, const float* lse,
    __nv_bfloat16* output, float* debug_output, int heads) {
    __shared__ float scratch[34];
    const int row = blockIdx.x * heads + blockIdx.y;
    f19_merge_body(partial + row * 32 * 128, lse + row * 32,
                   output + row * 128, debug_output + row * 128, scratch, 32);
}

void merge_cuda(torch::Tensor partial, torch::Tensor lse, torch::Tensor output,
                torch::Tensor debug_output) {
    TORCH_CHECK(partial.is_cuda() && lse.device() == partial.device() &&
        output.device() == partial.device() && debug_output.device() == partial.device(),
        "F19 merge operands must share a CUDA device");
    TORCH_CHECK(partial.dim() == 4 && partial.size(2) == 32 && partial.size(3) == 128 &&
        partial.scalar_type() == at::kFloat && partial.is_contiguous() &&
        lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
        lse.dim() == 3 && lse.size(0) == partial.size(0) &&
        lse.size(1) == partial.size(1) && lse.size(2) == 32,
        "F19 merge requires contiguous FP32[B,H,32,128]/[B,H,32]");
    TORCH_CHECK(output.dim() == 3 && output.size(0) == partial.size(0) &&
        output.size(1) == partial.size(1) && output.size(2) == 128 &&
        output.scalar_type() == at::kBFloat16 && output.is_contiguous() &&
        debug_output.sizes() == output.sizes() && debug_output.scalar_type() == at::kFloat &&
        debug_output.is_contiguous(), "F19 merge output geometry/dtype mismatch");
    const c10::cuda::CUDAGuard guard(partial.device());
    f19_standalone_merge<<<dim3(partial.size(0), partial.size(1)), 128, 0,
        c10::cuda::getCurrentCUDAStream()>>>(partial.data_ptr<float>(), lse.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), debug_output.data_ptr<float>(),
        partial.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''


def parent_source(parent):
    if parent not in PARENTS:
        raise ValueError(f"F19 parent must be one of {PARENTS}")
    return scale_source_for("vector") if parent == "f18_vector" else combined_source_for("pv")


def edits():
    return (
        ("const int* PTR, const IT* LOC, const float* ROPE, float* OUT, float* LSE,",
         "const int* PTR, const IT* LOC, const float* ROPE, volatile float* OUT, volatile float* LSE,\n"
         "    __nv_bfloat16* FINAL, int* COUNTERS,"),
        ("""    if (!count) {
        if (tid < 128) OUT[dst * 128 + tid] = 0;
        if (!tid) LSE[dst] = -INFINITY;
        return;
    }
    extern __shared__ __align__(16) char raw[];""",
         """    extern __shared__ __align__(16) char raw[];
    if (!count) {
        if (tid < 128) OUT[dst * 128 + tid] = 0;
        if (!tid) LSE[dst] = -INFINITY;
        // Unused slots retain their original writes but cannot hold up the
        // contributing-CTA merge. An empty request has one publisher.
        if (length || split) return;
    } else {"""),
        ("""        OUT[dst * 128 + tid] = total / stats[1];
    }
}

void residual_init()""",
         """        OUT[dst * 128 + tid] = total / stats[1];
    }
    }
    const int logical_nonempty = length ? (length + per - 1) / per : 0;
    const long row = (long)b * H + h;
    f19_publish_and_merge(OUT + row * 32 * 128, LSE + row * 32,
                          FINAL + row * 128, COUNTERS + row, raw, logical_nonempty);
}

void residual_init()"""),
        ("void residual_cuda(torch::Tensor q, torch::Tensor ki, torch::Tensor vi,",
         "void fused_cuda(torch::Tensor q, torch::Tensor ki, torch::Tensor vi,"),
        ("torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n",
         "torch::Tensor lse, torch::Tensor final, torch::Tensor counters,\n"
         "    int64_t offset, double scale, int64_t target) {\n"
         "    TORCH_CHECK(q.dim() == 3 && q.size(0) == 16 && q.size(1) == 8 && q.size(2) == 128,\n"
         '        "F19 fused prototype supports only B16/H8/D128");\n'
         "    TORCH_CHECK(ptr.numel() == 17 && loc.numel() == 32768 && target == -324,\n"
         '        "F19 fused prototype requires B16/N2048 storage and frozen policy324");\n'
         "    TORCH_CHECK(final.sizes() == q.sizes() && final.scalar_type() == at::kBFloat16 &&\n"
         "        final.is_contiguous() && final.device() == q.device() &&\n"
         "        counters.scalar_type() == at::kInt && counters.numel() == 128 &&\n"
         "        counters.is_contiguous() && counters.device() == q.device(),\n"
         '        "F19 final output/counter workspace mismatch");\n'
         "    const c10::cuda::CUDAGuard f19_guard(q.device());\n"),
        ("rope.data_ptr<float>(), out.data_ptr<float>(), lse.data_ptr<float>(), q.size(1),",
         "rope.data_ptr<float>(), out.data_ptr<float>(), lse.data_ptr<float>(), \\\n"
         "    reinterpret_cast<__nv_bfloat16*>(final.data_ptr()), counters.data_ptr<int>(), q.size(1),"),
    )


def source_for(parent="f18_vector"):
    source = parent_source(parent)
    for old, new in edits():
        source = _replace_once(source, old, new)
    source = _replace_once(source, "template<typename IT>", MERGE + "\ntemplate<typename IT>")
    source = _replace_once(source, "#include <torch/extension.h>",
                           "#include <torch/extension.h>\n#include <c10/cuda/CUDAGuard.h>")
    kernel = "scale_stage1" if parent == "f18_vector" else "combined_stage1"
    return source.replace(kernel, "f19_stage1")


_EXTENSIONS, _CAPACITIES = {}, {}


def prepare(device, parent="f18_vector", max_context_len=32768):
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix
    source = context_source(source_for(parent), max_context_len)
    key = (parent, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F19 before capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F19 targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline
            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f19_merge_{parent}" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\n#include <vector>\n"
                    "void residual_init();\nint64_t residual_capacity();\n"
                    "std::vector<torch::Tensor> rounding_check(torch::Tensor);\n"
                    "void merge_cuda(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);\n"
                    "void fused_cuda(" + ",".join(["torch::Tensor"] * 18) + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "rounding_check", "merge_cuda", "fused_cuda"],
                extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_THREADS=256", "-DVQPLUS_UNROLL=1", "-DVQPLUS_GLOBAL=1", "-DVQPLUS_ASYNC=0",
                    "-DVQPAGE_LAYOUT=2", "-DVQPAGE_COOP=0", "-DVQPAGE_SCALAR=0",
                    "-gencode=arch=compute_80,code=sm_80"],
            )
        device_key = (key, torch.cuda.current_device())
        if device_key not in _CAPACITIES:
            extension = _EXTENSIONS[key]
            verify_rounding(extension, torch.device("cuda", torch.cuda.current_device()))
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return _EXTENSIONS[key], _CAPACITIES[device_key]
