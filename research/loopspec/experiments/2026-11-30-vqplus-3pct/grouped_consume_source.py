# SPDX-License-Identifier: Apache-2.0
"""F16: two-request RoPE reuse with R13-exact per-request partitions/trees.

512 physical and logical threads, sequential request PV,32 output slots.
This is an experimental extension, not production dispatch. Actual capacity
is diagnostic and does not replace the unchanged R13 split policy.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_grouped_cuda import _SRC as _GROUPED
from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _POLICY, _replace_once

from consume_source import _PAIR8_DOT, _ROPE_LOAD, source_for as consume_source_for


_OLD_PARTITION = """    int active = min(SPLITS, max((longest + CAP - 1) / CAP,
        min(target, max(1, (longest + 63) / 64))));
    const int per = (longest + active - 1) / active, start = split * per;
    CUDA_KERNEL_ASSERT(per <= CAP);
    int nmax = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        count[r] = max(0, min(per, length[r] - start));
        nmax = max(nmax, count[r]);
    }"""
_NEW_PARTITION = """    int start[R], nmax = 0;
    CUDA_KERNEL_ASSERT(B >= 4 && B <= 16 && H == 8);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int length = lengths[r];
        // B is the actual request count, not the halved gridDim.x.
        const int requested = target < 0
            ? PAYLOAD_SPLITS[B - 4][min(SPLITS, (length + CAP - 1) / CAP)]
            : target;
        const int active = requested ? min(SPLITS, max((length + CAP - 1) / CAP,
            min(requested, max(1, (length + 63) / 64)))) : SPLITS;
        const int per = (length + active - 1) / active;
        start[r] = split * per;
        CUDA_KERNEL_ASSERT(per <= CAP);
        count[r] = max(0, min(per, length - start[r]));
        nmax = max(nmax, count[r]);
    }"""
_OLD_QK = """        float4 co = {}, si = {};
        if (n < nmax) {
            const float* rope = ROPE + (long)(start + n) * 128 + g * 4;
            co = __ldg(reinterpret_cast<const float4*>(rope));
            si = __ldg(reinterpret_cast<const float4*>(rope + 64));
        }
        const float* c = reinterpret_cast<const float*>(&co);
        const float* s = reinterpret_cast<const float*>(&si);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float dot = 0;
            if (n < count[r]) {
                float low[4], high[4];
                int loc = (int)LOC[begin[r] + start + n];
                row4(KI, table, KR, KS, HK, loc, offset, H, h, g, low);
                row4(KI, table, KR, KS, HK, loc, offset, H, h, g + 16, high);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float kl = bf(low[j] * c[j] - high[j] * s[j]);
                    float kh = bf(high[j] * c[j] + low[j] * s[j]);
                    dot += fmaf(kl, qlo[r][j], kh * qhi[r][j]);
                }
            }"""
_NEW_QK = """        const bool same_position = start[0] == start[1];
        float4 co = {}, si = {};
        // An active request proves this shared position is in bounds.
        if (same_position && n < nmax) {
            const float* rope = ROPE + (long)(start[0] + n) * 128 + g * 4;
            co = __ldg(reinterpret_cast<const float4*>(rope));
            si = __ldg(reinterpret_cast<const float4*>(rope + 64));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float dot = 0;
            if (n < count[r]) {
                float4 request_co = co, request_si = si;
                if (!same_position) {
                    const float* rope = ROPE + (long)(start[r] + n) * 128 + g * 4;
                    request_co = __ldg(reinterpret_cast<const float4*>(rope));
                    request_si = __ldg(reinterpret_cast<const float4*>(rope + 64));
                }
                const int loc = (int)LOC[begin[r] + start[r] + n];
                dot = pair8_dot_coeff(KI, table, KR, KS, HK, loc, offset, H, h, g,
                                     request_co, request_si, qlo[r], qhi[r]);
            }"""
_OLD_PV = """#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    float v[4];
                    row4(VI, table, VR, VS, HV, loc, offset, H, h, vg * 4 + group, v);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[group * 4 + j] = fmaf(p, bf(v[j]), acc[group * 4 + j]);
                }"""
_NEW_PV = "                pv16(VI, table, VR, VS, HV, loc, offset, H, h, vg, p, acc);"
_HOST_GUARD = """    TORCH_CHECK(q.dim() == 3 && q.size(0) >= 4 && q.size(0) <= 16 &&
                q.size(1) == 8 && q.size(2) == 128,
                "F16 grouped payload requires B4..16/H8/D128; retain original fallback elsewhere");
    TORCH_CHECK(out.dim() == 4 && out.size(2) == 32 && lse.dim() == 3 && lse.size(2) == 32,
                "F16 retains R13's32 partial/LSE slots");
"""


def coefficient_helper():
    """F02 math verbatim, with externally loaded RoPE coefficients."""
    helper = _replace_once(_PAIR8_DOT, "float pair8_dot(", "float pair8_dot_coeff(")
    helper = _replace_once(helper, "const float* rope, const float* qlo, const float* qhi)",
                           "const float4 co, const float4 si, const float* qlo, const float* qhi)")
    if helper.count(_ROPE_LOAD) != 2:
        raise RuntimeError("Re-audit F02 compressed/HP RoPE helper anchors")
    return helper.replace(_ROPE_LOAD, """
        const float* c = reinterpret_cast<const float*>(&co);
        const float* s = reinterpret_cast<const float*>(&si);
""")


def source_for():
    source = _replace_once(_GROUPED, "constexpr int CAP = 512, SPLITS = 64, R = 2;",
                           "constexpr int CAP = 1024, SPLITS = 32, R = 2;")
    source = _replace_once(source, _OLD_PARTITION, _NEW_PARTITION)
    source = _replace_once(source, "int begin[R], length[R], count[R];", "int begin[R], lengths[R], count[R];")
    source = _replace_once(source, "    int longest = 0;\n", "")
    source = _replace_once(source, "        longest = max(longest, length[r]);\n", "")
    source = source.replace("length[r]", "lengths[r]")
    source = _replace_once(source, _OLD_QK, _NEW_QK)
    source = _replace_once(source, _OLD_PV, _NEW_PV)
    # The only remaining scalar-start use belongs to PV's request-local LOC.
    source = _replace_once(source, "LOC[begin[r] + start + n]", "LOC[begin[r] + start[r] + n]")
    consume = consume_source_for(512)
    begin = consume.index("__device__ __forceinline__ void pv16(")
    end = consume.index("__device__ __forceinline__ void copy_table", begin)
    helpers = coefficient_helper() + "\n" + consume[begin:end]
    source = _replace_once(source, "__device__ __forceinline__ void copy_table",
                           helpers + "\n__device__ __forceinline__ void copy_table")
    source = _replace_once(source, "template<typename IT>", _POLICY + "template<typename IT>")
    source = _replace_once(source, "torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n",
        "torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n" + _HOST_GUARD)
    source = source.replace("residual_grouped_stage1", "grouped_consume_stage1")
    source = source.replace("void grouped_init()", "void residual_init()")
    source = source.replace("void grouped_cuda(", "void residual_cuda(")
    source += r'''
int64_t residual_capacity() {
    int device = 0, blocks32 = 0, blocks64 = 0, sm_count = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks32, grouped_consume_stage1<int>, THREADS, SMEM));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks64, grouped_consume_stage1<int64_t>, THREADS, SMEM));
    return std::min(blocks32, blocks64) * sm_count;
}
'''
    return source


def build(max_context_len=32768):
    from sglang.kernels.ops.loopvq.residual_context import context_source
    # This grouped reader intentionally uses R13's per-request CAP, not the
    # old grouped reader's512/640 capacity or longest-request partition.
    return context_source(source_for(), max_context_len, grouped=False)


_EXTENSIONS = {}
_CAPACITIES = {}


def get_extension(device, max_context_len=32768):
    """Return (extension, actual grouped CTA capacity), with16-tensor ABI."""
    from sglang.kernels.ops.loopvq.residual_context import context_suffix

    source = build(max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F16 grouped consume before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F16 grouped consume targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline
            _EXTENSIONS[key] = load_inline(
                name="vq3_f16_grouped_consume_r2_t512_exact32" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\n"
                "int64_t residual_capacity();\nvoid residual_cuda("
                + ",".join(["torch::Tensor"] * 16) + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_THREADS=512", "-DVQPLUS_UNROLL=1", "-DVQPLUS_GLOBAL=1",
                    "-DVQPLUS_ASYNC=0", "-DVQPAGE_LAYOUT=2", "-DVQPAGE_COOP=0",
                    "-DVQPAGE_SCALAR=0", "-gencode=arch=compute_80,code=sm_80",
                ],
            )
        device_key = (key, torch.cuda.current_device())
        extension = _EXTENSIONS[key]
        if device_key not in _CAPACITIES:
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]


def prepare(device, max_context_len=32768):
    """Alias matching the fixed_probe experimental extension interface."""
    return get_extension(device, max_context_len=max_context_len)
