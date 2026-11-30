#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#ifndef VQPLUS_ASYNC
#define VQPLUS_ASYNC 0
#endif
#ifndef VQPLUS_GLOBAL
#define VQPLUS_GLOBAL 0
#endif

constexpr int THREADS = VQPLUS_THREADS, WARPS = 16, TABLE = 32 * 256 * 4;
constexpr int PHYSICAL_WARPS = THREADS / 32, LOGICAL_THREADS = WARPS * 32;
constexpr int CAP = 1024, SPLITS = 32, UNROLL = VQPLUS_UNROLL;
constexpr int TABLE_SMEM = VQPLUS_GLOBAL ? 0 : TABLE * 2;
constexpr int SMEM = TABLE_SMEM + 128 * 4 + CAP * 4 + WARPS * 128 * 4 + WARPS * 4 + 8 + CAP * 4;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_down_sync(0xffffffff, x, d));
    return x;
}
// One group of four channels, center loaded as one aligned 64-bit word.

__device__ __forceinline__ void row4(const uint8_t* idx, const __nv_bfloat16* table,
    const uint8_t* residual, const __half* scales, const __nv_bfloat16* hp,
    int loc, int offset, int heads, int head, int group, float* x, bool qk=false) {
    if (loc < offset) {
        const long row = VQPAGE_LAYOUT == 2 ? ((long)(loc >> 3) * heads + head) * 8 + (loc & 7) : (long)loc * heads + head;
        const long pg = (((long)(loc >> 3) * heads + head) * 4 + group / 8) * 8 + (loc & 7);
        const long io = VQPAGE_LAYOUT == 1 ? pg * 8 + group % 8 : row * 32 + group;
        const long ro = VQPAGE_LAYOUT == 1 ? pg * 16 + (group % 8) * 2 : row * 64 + group * 2;
        const long so = VQPAGE_LAYOUT == 1 ? pg : row * 4 + group / 8;
        uint2 center = {};
#if !VQPAGE_SCALAR
        int code = __ldg(idx + io);
        center = __ldg(reinterpret_cast<const uint2*>(table + (group * 256 + code) * 4));
#endif
        const auto* cv = reinterpret_cast<const __nv_bfloat16*>(&center);
        unsigned z = *reinterpret_cast<const uint16_t*>(residual + ro);
        float scale = 0.f;
#if VQPAGE_COOP
        const int lane = threadIdx.x & 31;
        // QK: 8 lanes/group32. PV: two lanes/group32, each owns 16 channels.
        const int leader = qk ? (lane & ~7) : (lane & ~1);
        if (lane == leader) scale = __half2float(__ldg(scales + so));
        scale = __shfl_sync(__activemask(), scale, leader);
#else
        scale = __half2float(__ldg(scales + so));
#endif
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int v = (int)(z << (28 - j * 4)) >> 28;
            x[j] = fmaf(scale, (float)v, __bfloat162float(cv[j]));
        }
    } else {
        const long row = (long)(loc - offset) * heads + head;
        uint2 value = *reinterpret_cast<const uint2*>(hp + row * 128 + group * 4);
        const auto* v = reinterpret_cast<const __nv_bfloat16*>(&value);
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(v[j]);
    }
}





__device__ __forceinline__ float2 round_bf_pair(float low, float high) {
    unsigned packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
        : "=r"(packed) : "f"(high), "f"(low));
    return make_float2(__uint_as_float(packed << 16),
                      __uint_as_float(packed & 0xffff0000u));
}

__device__ __forceinline__ float pair8_dot(const uint8_t* idx, const __nv_bfloat16* table,
    const uint8_t* residual, const __half* scales, const __nv_bfloat16* hp,
    int loc, int offset, int heads, int head, int group,
    const float* rope, const float* qlo, const float* qhi) {
    float dot = 0;
    if (loc < offset) {
        const long row = ((long)(loc >> 3) * heads + head) * 8 + (loc & 7);
        const int code0 = __ldg(idx + row * 32 + group);
        const int code1 = __ldg(idx + row * 32 + group + 16);
        const unsigned z0 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2));
        const unsigned z1 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2 + 32));
        const uint2 scale_words = __ldg(reinterpret_cast<const uint2*>(scales + row * 4));
        const unsigned scale_shift = (group / 8) * 16;
        const float scale0 = __half2float(__ushort_as_half(
            static_cast<unsigned short>(scale_words.x >> scale_shift)));
        const float scale1 = __half2float(__ushort_as_half(
            static_cast<unsigned short>(scale_words.y >> scale_shift)));
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(table + (group * 256 + code0) * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(table + ((group + 16) * 256 + code1) * 4));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);

        const float4 co = __ldg(reinterpret_cast<const float4*>(rope));
        const float4 si = __ldg(reinterpret_cast<const float4*>(rope + 64));
        const float* c = reinterpret_cast<const float*>(&co);
        const float* s = reinterpret_cast<const float*>(&si);

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = (int)(z0 << (28 - j * 4)) >> 28;
            const int r1 = (int)(z1 << (28 - j * 4)) >> 28;
            const float low = fmaf(scale0, (float)r0, __bfloat162float(v0[j]));
            const float high = fmaf(scale1, (float)r1, __bfloat162float(v1[j]));

            float kl = bf(low * c[j] - high * s[j]);
            float kh = bf(high * c[j] + low * s[j]);
            dot += fmaf(kl, qlo[j], kh * qhi[j]);

        }
    } else {
        const long row = (long)(loc - offset) * heads + head;
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(hp + row * 128 + group * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(hp + row * 128 + group * 4 + 64));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);

        const float4 co = __ldg(reinterpret_cast<const float4*>(rope));
        const float4 si = __ldg(reinterpret_cast<const float4*>(rope + 64));
        const float* c = reinterpret_cast<const float*>(&co);
        const float* s = reinterpret_cast<const float*>(&si);

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float low = __bfloat162float(v0[j]);
            const float high = __bfloat162float(v1[j]);

            float kl = bf(low * c[j] - high * s[j]);
            float kh = bf(high * c[j] + low * s[j]);
            dot += fmaf(kl, qlo[j], kh * qhi[j]);

        }
    }
    return dot;
}

__device__ __forceinline__ void pv16(const uint8_t* idx, const __nv_bfloat16* table,
    const uint8_t* residual, const __half* scales, const __nv_bfloat16* hp,
    int loc, int offset, int heads, int head, int group16, float p, float* acc) {
    if (loc < offset) {
        const long row = ((long)(loc >> 3) * heads + head) * 8 + (loc & 7);
        const unsigned codes = __ldg(reinterpret_cast<const unsigned*>(idx + row * 32 + group16 * 4));
        const uint2 packed = __ldg(reinterpret_cast<const uint2*>(residual + row * 64 + group16 * 8));
        const float scale = __half2float(__ldg(scales + row * 4 + group16 / 2));
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            const unsigned z = (group < 2 ? packed.x : packed.y) >> ((group & 1) * 16);
            const int code = (codes >> (group * 8)) & 255;
            const uint2 center = __ldg(reinterpret_cast<const uint2*>(table + ((group16 * 4 + group) * 256 + code) * 4));
            const auto* cv = reinterpret_cast<const __nv_bfloat16*>(&center);
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int r0 = (int)(z << (28 - j * 4)) >> 28;
                const int r1 = (int)(z << (24 - j * 4)) >> 28;
                const float value0 = fmaf(scale, (float)r0, __bfloat162float(cv[j]));
                const float value1 = fmaf(scale, (float)r1, __bfloat162float(cv[j + 1]));
                const float2 rounded = round_bf_pair(value0, value1);
                acc[group * 4 + j] = fmaf(p, rounded.x, acc[group * 4 + j]);
                acc[group * 4 + j + 1] = fmaf(p, rounded.y, acc[group * 4 + j + 1]);
            }
        }
    } else {
        const long row = (long)(loc - offset) * heads + head;
        const uint4 c0 = __ldg(reinterpret_cast<const uint4*>(hp + row * 128 + group16 * 16));
        const uint4 c1 = __ldg(reinterpret_cast<const uint4*>(hp + row * 128 + group16 * 16 + 8));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = fmaf(p, bf(__bfloat162float(v0[j])), acc[j]);
            acc[j + 8] = fmaf(p, bf(__bfloat162float(v1[j])), acc[j + 8]);
        }
    }
}

__device__ __forceinline__ void copy_table(__nv_bfloat16* dst, const __nv_bfloat16* src) {
#if !VQPLUS_GLOBAL
    for (int i = threadIdx.x; i < TABLE / 8; i += THREADS) {
#if VQPLUS_ASYNC
        unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst + i * 8));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(src + i * 8) : "memory");
#else
        reinterpret_cast<int4*>(dst)[i] = __ldg(reinterpret_cast<const int4*>(src) + i);
#endif
    }
#if VQPLUS_ASYNC
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
#endif
}
__device__ __forceinline__ void wait_table() {
#if VQPLUS_ASYNC
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

__device__ __constant__ unsigned char PAYLOAD_SPLITS[13][33] = {
{10,10,10,10,10,10,10,10,10,10,10,20,20,20,20,20,20,20,20,20,20,30,30,30,30,30,30,30,30,30,30,32,32},
{8,8,8,8,8,8,8,8,8,16,16,16,16,16,16,16,16,24,24,24,24,24,24,24,24,32,32,32,32,32,32,32,32},
{6,6,13,13,13,13,13,13,13,13,13,13,13,13,20,20,20,20,20,20,20,27,27,27,27,27,27,27,32,32,32,32,32},
{5,5,11,11,11,11,11,11,11,11,11,11,17,17,17,17,17,17,23,23,23,23,23,23,28,28,28,28,28,32,32,32,32},
{5,5,5,5,5,5,10,10,10,10,10,15,15,15,15,15,20,20,20,20,20,25,25,25,25,25,30,30,30,30,30,32,32},
{4,4,9,9,9,9,9,9,9,9,13,13,13,13,18,18,18,18,18,22,22,22,22,27,27,27,27,27,31,31,31,31,32},
{4,4,4,4,4,8,8,8,8,12,12,12,12,16,16,16,16,20,20,20,20,24,24,24,24,28,28,28,28,32,32,32,32},
{3,3,7,7,7,7,7,7,11,11,11,11,14,14,14,18,18,18,18,22,22,22,22,25,25,25,29,29,29,29,32,32,32},
{3,3,6,6,10,10,10,10,10,10,10,13,13,13,16,16,16,20,20,20,20,23,23,23,27,27,27,27,30,30,30,32,32},
{3,3,3,3,6,6,6,9,9,9,12,12,12,15,15,15,18,18,18,21,21,21,24,24,24,28,28,28,28,31,31,31,32},
{2,2,5,8,8,8,8,8,8,11,11,11,14,14,14,17,17,17,20,20,20,23,23,23,26,26,26,28,28,31,31,31,32},
{2,2,5,5,5,5,8,8,8,10,10,13,13,13,16,16,16,18,18,21,21,21,24,24,24,27,27,27,29,29,32,32,32},
{2,2,5,5,5,5,7,7,10,10,10,12,12,15,15,15,17,17,20,20,20,22,22,25,25,25,27,27,30,30,30,32,32}
};
template<typename IT>
__global__ __launch_bounds__(THREADS, 6) void grid_order_stage1(
    const __nv_bfloat16* Q, const uint8_t* KI, const uint8_t* VI,
    const __nv_bfloat16* KC, const __nv_bfloat16* VC,
    const uint8_t* KR, const uint8_t* VR, const __half* KS, const __half* VS,
    const __nv_bfloat16* HK, const __nv_bfloat16* HV,
    const int* PTR, const IT* LOC, const float* ROPE, float* OUT, float* LSE,
    int H, int offset, long qs, long qh, float scale, int active_target) {
    const int b = blockIdx.y, h = blockIdx.x, split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int begin = PTR[b];
    int length = PTR[b + 1] - begin;
    if (length && LOC[begin] == 0) length = 0; // graph dummy request
    CUDA_KERNEL_ASSERT(active_target >= 0 || (gridDim.y >= 4 && gridDim.y <= 16));
    const int requested = active_target < 0
        ? PAYLOAD_SPLITS[gridDim.y - 4][min(SPLITS, (length + CAP - 1) / CAP)]
        : active_target;
    const int active = requested ? min(SPLITS, max((length + CAP - 1) / CAP,
        min(requested, max(1, (length + 63) / 64)))) : SPLITS;
    const int per = (length + active - 1) / active;
    const int start = split * per, count = max(0, min(per, length - start));
    const long dst = ((long)b * H + h) * SPLITS + split;
    CUDA_KERNEL_ASSERT(per <= CAP);
    if (!count) {
        if (tid < 128) OUT[dst * 128 + tid] = 0;
        if (!tid) LSE[dst] = -INFINITY;
        return;
    }
    extern __shared__ __align__(16) char raw[];
    auto* table = reinterpret_cast<__nv_bfloat16*>(raw);
#if VQPLUS_GLOBAL
    table = const_cast<__nv_bfloat16*>(KC + h * TABLE);
#endif
    float* query = reinterpret_cast<float*>(raw + TABLE_SMEM);
    float* prob = query + 128;
    float* values = prob + CAP;
    float* reduce = values + WARPS * 128;
    float* stats = reduce + WARPS;
    int* loc_s = reinterpret_cast<int*>(stats + 2);
    if (tid < 128) query[tid] = __bfloat162float(Q[b * qs + h * qh + tid]);
    for (int n = tid; n < count; n += THREADS)
        loc_s[n] = (int)LOC[begin + start + n];
    copy_table(table, KC + h * TABLE);
    wait_table();
    // Two tokens per warp, one lane owns four low/high RoPE channel pairs.
    const int g = lane & 15;
    float qlo[4], qhi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { qlo[j] = query[g * 4 + j]; qhi[j] = query[64 + g * 4 + j]; }
    #pragma unroll (UNROLL)
    for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2) {
        const int n = n0 + lane / 16;
        float dot = 0;
        if (n < count) {
            const float* rope = ROPE + (long)(start + n) * 128 + g * 4;
            dot = pair8_dot(KI, table, KR, KS, HK, loc_s[n],
                            offset, H, h, g, rope, qlo, qhi);
        }
        for (int d = 8; d; d >>= 1) dot += __shfl_down_sync(0xffffffff, dot, d, 16);
        if (g == 0 && n < count) prob[n] = dot * scale;
    }
    __syncthreads();
#if VQPLUS_ASYNC
    // No QK thread still reads the K table; softmax uses separate smem.
    copy_table(table, VC + h * TABLE);
#endif
    float mx = -INFINITY;
#pragma unroll 1
    for (int logical_warp = warp; logical_warp < WARPS; logical_warp += PHYSICAL_WARPS) {
        const int logical_tid = logical_warp * 32 + lane;
        mx = -INFINITY;
        for (int n = logical_tid; n < count; n += LOGICAL_THREADS) mx = fmaxf(mx, prob[n]);
        mx = warp_max(mx);
        if (!lane) reduce[logical_warp] = mx;
    }
    __syncthreads();
    if (!warp) {
        mx = warp_max(lane < WARPS ? reduce[lane] : -INFINITY);
        if (!lane) stats[0] = mx;
    }
    __syncthreads();
    float sum = 0;
#pragma unroll 1
    for (int logical_warp = warp; logical_warp < WARPS; logical_warp += PHYSICAL_WARPS) {
        const int logical_tid = logical_warp * 32 + lane;
        sum = 0;
        for (int n = logical_tid; n < count; n += LOGICAL_THREADS) {
            float p = __expf(prob[n] - stats[0]); prob[n] = p; sum += p;
        }
        sum = warp_sum(sum);
        if (!lane) reduce[logical_warp] = sum;
    }
    __syncthreads();
    if (!warp) {
        sum = warp_sum(lane < WARPS ? reduce[lane] : 0.f);
        if (!lane) { stats[1] = sum; LSE[dst] = stats[0] + logf(sum); }
    }
    // Replace the K table after every QK consumer has finished.
#if VQPLUS_GLOBAL
    table = const_cast<__nv_bfloat16*>(VC + h * TABLE);
#endif
#if !VQPLUS_ASYNC
    copy_table(table, VC + h * TABLE);
#endif
    wait_table();
    // Four tokens per warp, eight lanes per token; 16 output channels per lane.
    const int vgroup = lane & 7;
#pragma unroll 1
    for (int logical_warp = warp; logical_warp < WARPS; logical_warp += PHYSICAL_WARPS) {
    float acc[16] = {};
    #pragma unroll (UNROLL)
    for (int n0 = logical_warp * 4; n0 < count; n0 += WARPS * 4) {
        const int n = n0 + lane / 8;
        if (n < count) {
            float p = prob[n];
            pv16(VI, table, VR, VS, HV, loc_s[n], offset, H, h, vgroup, p, acc);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc[j] += __shfl_down_sync(0xffffffff, acc[j], 16);
        acc[j] += __shfl_down_sync(0xffffffff, acc[j], 8);
        if (lane < 8) values[logical_warp * 128 + vgroup * 16 + j] = acc[j];
    }
    }
    __syncthreads();
    if (tid < 128) {
        float total = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) total += values[w * 128 + tid];
        OUT[dst * 128 + tid] = total / stats[1];
    }
}

void residual_init() {
    C10_CUDA_CHECK(cudaFuncSetAttribute(grid_order_stage1<int>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(grid_order_stage1<int64_t>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
}
void residual_cuda(torch::Tensor q, torch::Tensor ki, torch::Tensor vi,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor kr, torch::Tensor vr,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor hk, torch::Tensor hv,
    torch::Tensor ptr, torch::Tensor loc, torch::Tensor rope, torch::Tensor out,
    torch::Tensor lse, int64_t offset, double scale, int64_t target) {
    dim3 grid(q.size(1), q.size(0), SPLITS);
#define RUN(IT) grid_order_stage1<IT><<<grid, THREADS, SMEM, c10::cuda::getCurrentCUDAStream()>>>( \
    reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), ki.data_ptr<uint8_t>(), vi.data_ptr<uint8_t>(), \
    reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr()), \
    kr.data_ptr<uint8_t>(), vr.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ks.data_ptr()), \
    reinterpret_cast<const __half*>(vs.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(hk.data_ptr()), \
    reinterpret_cast<const __nv_bfloat16*>(hv.data_ptr()), ptr.data_ptr<int>(), loc.data_ptr<IT>(), \
    rope.data_ptr<float>(), out.data_ptr<float>(), lse.data_ptr<float>(), q.size(1), offset, q.stride(0), q.stride(1), scale, target)
    if (loc.scalar_type() == at::kLong) { RUN(int64_t); } else { RUN(int); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#undef RUN
}

int64_t residual_capacity() {
    int device = 0, blocks32 = 0, blocks64 = 0;
    int sm_count = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks32, grid_order_stage1<int>, THREADS, SMEM));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks64, grid_order_stage1<int64_t>, THREADS, SMEM));
    return std::min(blocks32, blocks64) * sm_count;
}

#include <c10/cuda/CUDAGuard.h>
#include <vector>

// Force a distinct scalar instruction for the comparison, rather than asking
// the compiler to recognize or repack adjacent scalar conversion intrinsics.
__device__ __forceinline__ float check_scalar_bf(float value) {
    unsigned short bits;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

__global__ void bfround_check_kernel(const float* input, float* scalar,
                                    float* packed, int64_t n) {
    const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= n) return;
    const float low = input[i];
    const float high = i + 1 < n ? input[i + 1] : 0.f;
    const float2 pair = round_bf_pair(low, high);
    scalar[i] = check_scalar_bf(low);
    packed[i] = pair.x;
    if (i + 1 < n) {
        scalar[i + 1] = check_scalar_bf(high);
        packed[i + 1] = pair.y;
    }
}

std::vector<torch::Tensor> rounding_check(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat && input.is_contiguous(),
                "rounding_check requires a contiguous CUDA FP32 tensor");
    const c10::cuda::CUDAGuard guard(input.device());
    auto scalar = torch::empty_like(input);
    auto packed = torch::empty_like(input);
    if (input.numel()) {
        bfround_check_kernel<<<(input.numel() + 511) / 512, 256, 0,
                               c10::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(), scalar.data_ptr<float>(), packed.data_ptr<float>(),
            input.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {scalar, packed};
}
