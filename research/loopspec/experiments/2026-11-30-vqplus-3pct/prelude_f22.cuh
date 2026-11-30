// SPDX-License-Identifier: Apache-2.0
// F22: reuse the production query arithmetic; store unrotated raw K/V.
// This header is loaded only by the task-local standalone prototype.
#include "elementwise/rope.cuh"

#include <cassert>
#include <cstdint>
#include <limits>

namespace sglang {

struct F22PreludeParams {
  bf16_t* q;
  const bf16_t* k;
  const bf16_t* v;
  bf16_t* hp_k;
  bf16_t* hp_v;
  const float* rope;
  const void* positions;
  const void* locations;
  int64_t qs, ks, vs, hp_offset, hp_size, rope_rows;
  uint32_t tokens;
};

template <typename PosType, typename LocType>
__global__ void f22_prelude_kernel(const __grid_constant__ F22PreludeParams p) {
  constexpr uint32_t kHeads = 8, kDim = 128, kWorkers = 8, kThreads = 16;
  // Exactly the production BF16/NeoX/D128 helper instantiation.
  constexpr int64_t kVec = next_pow2(kDim, 2 * kThreads * 2);
  static_assert(kVec == 2);
  const uint32_t lane = threadIdx.x % kThreads;
  const uint32_t worker = (blockIdx.x * kBlockSize + threadIdx.x) / kThreads;
  const uint32_t workers = gridDim.x * kWorkers;
  for (uint32_t work = worker; work < p.tokens * (2 * kHeads); work += workers) {
    const uint32_t token = work / (2 * kHeads);
    const uint32_t head = work % (2 * kHeads);
    if (head < kHeads) {
      const int64_t pos = static_cast<const PosType*>(p.positions)[token];
      assert(pos >= 0 && pos < p.rope_rows);
      rope_rotate_head<bf16_t, true, kDim, kVec>(
          p.q + token * p.qs + head * kDim,
          p.rope + pos * kDim, p.rope + pos * kDim + 64, lane);
    } else {
      // Raw K is NOT pre-offset like FusedRopeParams::k_ptr. Use local KV head.
      const uint32_t kv_head = head - kHeads;
      const int64_t loc = static_cast<const LocType*>(p.locations)[token];
      // Test before subtracting, so negative/extreme invalid locations cannot
      // overflow the signed local offset. Invalid HP locations do not skip Q.
      if (loc >= p.hp_offset && loc < p.hp_offset + p.hp_size) {
        const int64_t local = loc - p.hp_offset;
        const int64_t channel = kv_head * kDim + lane * 8;
        const uint4 kval = *reinterpret_cast<const uint4*>(p.k + token * p.ks + channel);
        const uint4 vval = *reinterpret_cast<const uint4*>(p.v + token * p.vs + channel);
        *reinterpret_cast<uint4*>(p.hp_k + local * (kHeads * kDim) + channel) = kval;
        *reinterpret_cast<uint4*>(p.hp_v + local * (kHeads * kDim) + channel) = vval;
      }
    }
  }
}

struct F22Prelude {
  struct Span { uintptr_t begin, end; };
  static Span span(const tvm::ffi::TensorView x, int64_t rows, int64_t stride) {
    const auto begin = reinterpret_cast<uintptr_t>(x.data_ptr());
    return {begin, begin + (rows ? ((rows - 1) * stride + 1024) * 2 : 0)};
  }
  static bool overlap(Span a, Span b) {
    return a.begin < b.end && b.begin < a.end;
  }

  template <typename PosType, typename LocType>
  static void launch(const F22PreludeParams& p, DLDevice device) {
    if (!p.tokens) return;
    constexpr auto kernel = f22_prelude_kernel<PosType, LocType>;
    // Match the existing RoPE work-per-block policy; no extra math flags.
    static const uint32_t occupancy = host::runtime::get_blocks_per_sm(kernel, kBlockSize);
    const uint32_t max_blocks = occupancy * host::runtime::get_sm_count(device.device_id);
    const uint32_t blocks = std::min(max_blocks, host::div_ceil(p.tokens * 16u, 8u));
    host::LaunchKernel(blocks, kBlockSize, device)(kernel, p);
  }

  static void run(const tvm::ffi::TensorView q, const tvm::ffi::TensorView k,
                  const tvm::ffi::TensorView v, const tvm::ffi::TensorView hp_k,
                  const tvm::ffi::TensorView hp_v, const tvm::ffi::TensorView rope,
                  const tvm::ffi::TensorView positions, const tvm::ffi::TensorView locations,
                  int64_t hp_offset) {
    using namespace host;
    auto n = SymbolicSize{"tokens"}, hs = SymbolicSize{"hp_size"}, nr = SymbolicSize{"rope_rows"};
    auto qs = SymbolicSize{"q_stride"}, ks = SymbolicSize{"k_stride"}, vs = SymbolicSize{"v_stride"};
    auto device = SymbolicDevice{};
    auto pos_type = SymbolicDType{}, loc_type = SymbolicDType{};
    device.set_options<kDLCUDA>();
    TensorMatcher({n, 8, 128}).with_strides({qs, 128, 1}).with_dtype<bf16_t>().with_device(device).verify(q);
    TensorMatcher({n, 8, 128}).with_strides({ks, 128, 1}).with_dtype<bf16_t>().with_device(device).verify(k);
    TensorMatcher({n, 8, 128}).with_strides({vs, 128, 1}).with_dtype<bf16_t>().with_device(device).verify(v);
    TensorMatcher({hs, 8, 128}).with_strides({1024, 128, 1}).with_dtype<bf16_t>().with_device(device).verify(hp_k);
    TensorMatcher({hs, 8, 128}).with_strides({1024, 128, 1}).with_dtype<bf16_t>().with_device(device).verify(hp_v);
    TensorMatcher({nr, 128}).with_strides({128, 1}).with_dtype<float>().with_device(device).verify(rope);
    TensorMatcher({n}).with_strides({1}).with_dtype<int32_t, int64_t>(pos_type).with_device(device).verify(positions);
    TensorMatcher({n}).with_strides({1}).with_dtype<int32_t, int64_t>(loc_type).with_device(device).verify(locations);
    const int64_t rows = n.unwrap(), hp_rows = hs.unwrap();
    RuntimeCheck(rows >= 0 && rows <= 64 && hp_rows > 0 && nr.unwrap() > 0,
                 "F22 requires 0..64 tokens and nonempty HP/RoPE buffers");
    RuntimeCheck(hp_offset >= 0 && hp_offset <= std::numeric_limits<int64_t>::max() - hp_rows,
                 "F22 HP interval overflows signed64");
    for (const auto stride : {qs.unwrap(), ks.unwrap(), vs.unwrap()})
      RuntimeCheck(stride >= 1024 && stride % 8 == 0, "F22 QKV rows must be aligned and nonoverlapping");
    for (const auto x : {q, k, v, hp_k, hp_v})
      RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "F22 requires16-byte data alignment");
    const auto qspan = span(q, rows, qs.unwrap()), kspan = span(k, rows, ks.unwrap());
    const auto vspan = span(v, rows, vs.unwrap());
    const auto hkspan = span(hp_k, hp_rows, 1024), hvspan = span(hp_v, hp_rows, 1024);
    const bool packed_qkv = qs.unwrap() == ks.unwrap() && qs.unwrap() == vs.unwrap()
        && qs.unwrap() >= 3072 && kspan.begin == qspan.begin + 2048 && vspan.begin == kspan.begin + 2048;
    RuntimeCheck(packed_qkv || (!overlap(qspan, kspan) && !overlap(qspan, vspan)),
                 "F22 Q may alias K/V only as canonical disjoint QKV projection rows");
    RuntimeCheck(!overlap(hkspan, hvspan), "F22 HP K/V must not alias");
    for (const auto x : {qspan, kspan, vspan})
      RuntimeCheck(!overlap(x, hkspan) && !overlap(x, hvspan), "F22 inputs must not alias HP outputs");
    const F22PreludeParams p{
        static_cast<bf16_t*>(q.data_ptr()), static_cast<const bf16_t*>(k.data_ptr()),
        static_cast<const bf16_t*>(v.data_ptr()), static_cast<bf16_t*>(hp_k.data_ptr()),
        static_cast<bf16_t*>(hp_v.data_ptr()), static_cast<const float*>(rope.data_ptr()),
        positions.data_ptr(), locations.data_ptr(), qs.unwrap(), ks.unwrap(), vs.unwrap(),
        hp_offset, hp_rows, nr.unwrap(), static_cast<uint32_t>(rows)};
    if (pos_type.is_type<int32_t>()) {
      if (loc_type.is_type<int32_t>()) launch<int32_t, int32_t>(p, device.unwrap());
      else launch<int32_t, int64_t>(p, device.unwrap());
    } else {
      if (loc_type.is_type<int32_t>()) launch<int64_t, int32_t>(p, device.unwrap());
      else launch<int64_t, int64_t>(p, device.unwrap());
    }
  }
};
}  // namespace sglang
